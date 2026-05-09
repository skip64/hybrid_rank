
#include <cuda.h>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cassert>
#include <fstream>  // Include fstream for file input
#include <chrono>
#include <algorithm>
#include <string>
#include <sstream>
#include <iomanip>
#include "include/CLI11.hpp"
#include "matrices.h"
#include "cuda_helpers.h"
#include "wdmfiles.h"


typedef int32_t my_int;

using namespace std;


bool is_prime(my_int n) {
    // Prime numbers must be greater than 1.
    if (n <= 1) {
        return false;
    }

    // Check for divisibility from 2 up to the square root of n.
    for (my_int i = 2; i * i <= n; ++i) {
        if (n % i == 0) {
            // If n is divisible by any number in this range, it's not prime.
            return false;
        }
    }

    // If no divisors were found, n is prime.
    return true;
}


// silent versions without cuda synchronize
auto stic_start_time= std::chrono::high_resolution_clock::now();
inline void stic() 
{
    // Start the timer
    stic_start_time = std::chrono::high_resolution_clock::now();
}
inline long long stoc() 
{
    // Stop the timer
    auto end_time = std::chrono::high_resolution_clock::now();
    // Calculate the elapsed time in milliseconds
    auto elapsed_time = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - stic_start_time).count();
    return elapsed_time;
}



inline void compute_and_push_bigsp2(CudaDenseMatrix<my_int> &B, CudaDenseMatrix<my_int> &C, my_int* dBigSp, size_t &seq_position, my_int prime) {
    
    // computes the upper tringular part of B^T * C and stores the result in dBigSp, at position seq_position
    B.mTm_tri(C, dBigSp, seq_position, prime);

    seq_position++;
}




std::vector<my_int> save_all_data(
    const std::string& filename,
    size_t n_rows,
    size_t n_cols,
    size_t n_dense_cols,
    my_int theprime,
    const std::vector<my_int>& row_precond,
    const std::vector<my_int>& col_precond,
    const std::vector<my_int>& initial_B,
    const my_int* dB,
    const my_int* dBigSp,
    size_t seq_position
) 
{

    std::cout << "Saving data to " << filename << "..." << std::endl;

    // read data from cuda buffer
    std::vector<my_int> hB(n_cols * n_dense_cols);
    CHECK_CUDA(cudaMemcpy(hB.data(), dB, n_cols * n_dense_cols * sizeof(my_int), cudaMemcpyDeviceToHost));
    
    // extract the sequence from dBigSp
    // std::cout << "Extracting the sequence from dBigSp" << std::endl;
    size_t effectivesize = seq_position * n_dense_cols * n_dense_cols;
    std::vector<my_int> hBigSp(effectivesize);
    CHECK_CUDA(cudaMemcpy(hBigSp.data(), dBigSp, effectivesize * sizeof(my_int), cudaMemcpyDeviceToHost));
    //std::cout << "Done.";

    // translate into vector of vectors
    std::vector<std::vector<my_int>> cur_B = reshape_to_vector_of_vectors(hB, n_cols);
    std::vector<std::vector<my_int>> ini_B = reshape_to_vector_of_vectors(initial_B, n_cols);
    std::vector<std::vector<my_int>> sp_list = reshape_to_vector_of_vectors(hBigSp, seq_position); //n_dense_cols*n_dense_cols);
    // select upper triangular part of sp_list
    // int nlen = seq_position; 
    std::vector<std::vector<my_int>> sp_list_upper;
    for (size_t i = 0; i < n_dense_cols; ++i) {
        for (size_t j = i; j < n_dense_cols; ++j) {
            sp_list_upper.push_back(sp_list[i + n_dense_cols * j]);
        }
    }

    // first save to .tmp 
    // Motivation: this ensures that we do not end up with a corrupted file if the code crashes while writing
    string filename_tmp = filename + ".tmp";

    save_wdm_file_sym(
        filename_tmp,
        n_rows,
        n_cols,
        theprime,
        row_precond,
        col_precond,
        ini_B,
        cur_B,
        sp_list_upper
    );

    // If write to .tmp is successfull we rename it to the normal wdm filename
    // This will overwrite the destination file if it exists.
    try {
        std::filesystem::rename(filename_tmp, filename);
        std::cout << "renamed tmp file to: " << filename << std::endl;
    } catch (const std::filesystem::filesystem_error& e) {
        std::cerr << "error renaming file: " << e.what() << std::endl;
        throw;
    }

    return sp_list_upper[0];
}



void report_progress(
    const long long elapsed,
    long long& last_report,
    size_t & last_nlen,
    const size_t nlen,
    const size_t max_nlen,
    const size_t num_v,
    const std::string& suffix = ""
) {

    double speed = static_cast<double>(nlen - last_nlen) / (elapsed - last_report) * 1000;
    double remaining = static_cast<double>(max_nlen - nlen) / speed;

    std::cout << "\rProgress: " << nlen << "/" << max_nlen
              << " | Elapsed: " << (elapsed/1000) << "s"
              << " | Throughput: " << speed << "/s (total " << speed * num_v << "/s)"
              << " | Remaining: " << remaining << "s"
              << " | " << suffix << "           " << std::flush;

    last_nlen = nlen;
    last_report = elapsed;
}

int main(int argc, char* argv[]) {
    CLI::App app{"Wiedemann sequence computation"};

    std::string sms_filename, wdm_filename;
    bool overwrite = false;
    size_t save_after = 200;
    size_t num_v = 1;
    int cuda_device_id = 0;
    my_int prime = 0;

    app.add_option("filename", sms_filename, "The SMS file containing the sparse matrix")
        ->required();
    app.add_option("-f", wdm_filename, "The WDM file for saving the result. If existing, progress will be loaded from there, unless -o is specified.")
        ->default_val("");
    app.add_flag("-o,--overwrite", overwrite, "Overwrite existing files");

    app.add_option("-d,--d", cuda_device_id, "Selects a CUDA device to use. Default is 0.")
        ->default_val(0);

    app.add_option("-s,--saveafter", save_after, "Trigger automatic saves each s seconds.")
        ->default_val(200);

    app.add_option("-v", num_v, "The number of vectors v. The output will consist of symmetric matrices of size v x v.")
        ->default_val(1);

    app.add_option("-p,--prime", prime, "The prime number to use for modular arithmetic")
        ->default_val(0); // 0 means: choose prime automatically


    CLI11_PARSE(app, argc, argv);

    if (wdm_filename.empty()) {
        wdm_filename = sms_filename + "_" + std::to_string(num_v) + ".wdm";
    }


    if (!std::filesystem::exists(sms_filename)) {
        std::cerr << "Matrix file " << sms_filename << " does not exist. Exiting." << std::endl;
        return -1;
    }

    CHECK_CUDA(cudaSetDevice(cuda_device_id));
    

    std::vector<my_int> row_precond, col_precond;
    std::vector<my_int> v, seq;
    std::vector<std::vector<my_int>> seq_list, v_list, curv_list;
    size_t tm=0, tn=0;

    bool loading_previous_state = std::filesystem::exists(wdm_filename) && !overwrite;

    if (loading_previous_state) {
        std::cout << "Loading state from file " << wdm_filename << "..." << std::endl;

        uint32_t tprime=0;
        size_t tnum_v;

        std::tie(tprime, tm, tn, tnum_v) = load_wdm_file_sym(
            wdm_filename, row_precond, col_precond, v_list, curv_list, seq_list
        );

        std::cout << "preLoaded state from file " << wdm_filename << " with " 
                  << (seq_list.empty() ? 0 : seq_list[0].size()) 
                  << "tprime " << tprime << ", matrix size "
                    << tm << "x" << tn << ", num_v " << tnum_v
                  << std::endl;

        prime = static_cast<my_int>(tprime);
        num_v = tnum_v;

        // flatten lists 
        v.resize(tn * num_v);
        size_t nlen = (seq_list.empty() ? 0 : seq_list[0].size());
        seq.resize(num_v * num_v * nlen);
        std::cout << "A";
        for (size_t i=0;i<tn;i++) {
            for (size_t j=0;j<num_v;j++) {
                v[i*num_v+j] = v_list[j][i];
            }
        }
        size_t ii = 0;
        for (size_t i=0;i<num_v;i++) {
            for (size_t j=i;j<num_v;j++) {
                // std::cout << i << " " << j << std::endl;
                for (size_t k=0;k<nlen;k++) {
                    seq[k*num_v*num_v+j*num_v + i] = seq_list[ii][k];
                    seq[k*num_v*num_v+i*num_v + j] = seq[k*num_v*num_v+j*num_v + i];
                }
                ii++;
            }
        }
                        

        std::cout << "File data: prime " << prime << ", matrix size " 
                  << tm << "x" << tn << ", num_v " << tnum_v << "." << std::endl;
        std::cout << "seq_list len = " << seq_list.size() << std::endl;
        if (!seq.empty()) {
            std::cout << "seq_list[0].len() = " << seq_list[0].size() << std::endl;
        }

        std::cout << "Loaded state from file " << wdm_filename << " with " 
                  << (seq.empty() ? 0 : seq_list[0].size()) 
                  << " entries. Note: parameters in WDM file take precedence over those passed via command line." 
                  << std::endl;
    }

    if (num_v <= 0) {
        std::cerr << "Number of vectors must be > 0. Exiting." << std::endl;
        return -1;
    }


    // read matrix from file and convert it to csr
    CooMatrix<my_int> cooA = CooMatrix<my_int>::from_sms_file(sms_filename, prime);
    CsrMatrix<my_int> A = cooA.to_csr();

    std::cout << A.numRows <<"x" << A.numCols << " matrix loaded from file: " << argv[1] << " with nnz=" << A.values.size() << std::endl;    

    CsrMatrix<my_int> AT = A.transpose();

    if (A.numCols > A.numRows) {
        std::cout << "Matrix has more columns than rows. Swapping A and AT for less neccessary GPU memory." << std::endl;
        std::swap(A, AT);
    }

    
    // check result
    assert(A.is_csr_valid() && "CSR matrix A is invalid.");
    assert(AT.is_csr_valid() && "CSR matrix AT is invalid.");
    assert(A.numCols <= A.numRows);

    // check that the number of nnz does not excees unsigned int limits
    if (A.values.size() >= std::numeric_limits<unsigned int>::max()) {
        std::cerr << "Number of non-zero entries of the matrix exceeds maximum supported size (2^32-1). Exiting." << std::endl;
        exit(-1);
    }

    // maximum required sequence length to compute the rank of the matrix AT*A 
    // with dimensions A.numCols x A.numCols plus a buffer of 50
    size_t max_nlen = (2 * A.numCols) / num_v + 50;

    if (loading_previous_state) {
        assert(tm == A.numRows && tn == A.numCols);
        assert(tn == AT.numRows && tm == AT.numCols);
    }
    
    auto [max_row_nnz, max_col_nnz] = A.max_nnzs();
    std::cout << "Max row nnz: " << max_row_nnz << " Max col nnz: " << max_col_nnz << std::endl;
    
    // if we do not already have a prime given from a previous state, we compute the largest prime which does not result in overflows.
    if (!loading_previous_state) {
        double max_const = std::max({max_row_nnz, max_col_nnz, (unsigned int) DOT_CHUNK_SIZE});
        double max_val = std::numeric_limits<my_int>::max() - 1;

        my_int max_prime_1 = static_cast<my_int>(std::floor(std::sqrt(max_val / max_const)));
        my_int max_prime_2 = max_val / (A.numRows / DOT_CHUNK_SIZE + 1);
        if (prime == 0) {
            prime = std::min(max_prime_1, max_prime_2) - 1;

            while (true) {
                prime--;
                if (is_prime(prime)) {
                    break;
                }

            }
        } else {
            if (!is_prime(prime)) {
                std::cerr << "Error: the provided prime " << prime << " is not a prime number. Exiting." << std::endl;
                exit(1);
            }
            if (prime >= std::min(max_prime_1, max_prime_2)) {
                std::cerr << "Error: the provided prime " << prime << " may be too large and result in overflows. Consider using a prime smaller than " << std::min(max_prime_1, max_prime_2) << "." << std::endl;
                exit(1);
            }
        }
    }

    std::cout << "Chosen prime number: " << prime << std::endl;

    // ensure that prime is valid
    if ((long long)max_row_nnz*prime*prime < std::numeric_limits<my_int>::max() - 1
            && (long long)max_col_nnz*prime*prime < std::numeric_limits<my_int>::max() -1 
            && (long long) DOT_CHUNK_SIZE * prime * prime < std::numeric_limits<my_int>::max() -1 
            && (long long) (A.numRows / DOT_CHUNK_SIZE + 1)* prime < std::numeric_limits<my_int>::max() -1
            && prime > 1 && is_prime(prime)) {
        std::cout << "Prime number " << prime << " is valid for sequence computation, no overflows expected." << std::endl;
    } else {
        std::cerr << "Prime number " << prime << " is not valid, may result in overflows. Exiting..." << std::endl;
        exit(1);
    }

    if (!loading_previous_state) {
        row_precond = generate_random_vector(A.numRows, prime, true);
        col_precond = generate_random_vector(A.numCols, prime, true);
        v = generate_random_vector(A.numCols * num_v, prime);
    }

    // Rescale the csr matrices
    A.csr_rowrescale(row_precond, prime);
    A.csr_columnrescale(col_precond, prime);
    AT.csr_rowrescale(col_precond, prime);
    

    auto to_mib = [](long long bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };

    std::cout << "Loading A onto GPU: " << std::fixed << std::setprecision(2) << to_mib(A.get_memory_size()) << " MiB" << std::endl;
    CudaCsrMatrix<my_int> cuA = CudaCsrMatrix<my_int>::from_host(A);

    std::cout << "Loading A^T onto GPU: " << std::fixed << std::setprecision(2) << to_mib(AT.get_memory_size()) << " MiB" << std::endl;
    CudaCsrMatrix<my_int> cuAT = CudaCsrMatrix<my_int>::from_host(AT);

    size_t mem_B = A.numCols * num_v * sizeof(my_int);
    std::cout << "Loading v onto GPU: " << std::fixed << std::setprecision(2) << to_mib(mem_B) << " MiB" << std::endl;
    CudaDenseMatrix<my_int> cuB = CudaDenseMatrix<my_int>::from_host(v, A.numCols, num_v);

    size_t mem_C = A.numRows * num_v * sizeof(my_int);
    std::cout << "Allocating GPU memory for cuC: " << std::fixed << std::setprecision(2) << to_mib(mem_C) << " MiB" << std::endl;
    CudaDenseMatrix<my_int> cuC = CudaDenseMatrix<my_int>::allocate(A.numRows, num_v);
    
    size_t mem_D = A.numCols * num_v * sizeof(my_int);
    std::cout << "Allocating GPU memory for cuD: " << std::fixed << std::setprecision(2) << to_mib(mem_D) << " MiB" << std::endl;
    CudaDenseMatrix<my_int> cuD = CudaDenseMatrix<my_int>::allocate(A.numCols, num_v);

    

    // buffer for holding the whole sequence
    my_int *dBigSp;
    size_t Sp_size = num_v * num_v;
    size_t bigSp_len = max_nlen+5; // +5 to be safe (multiples sequence-elements are computed in a single iteration)
    size_t mem_bigSp = bigSp_len * Sp_size * sizeof(my_int);
    std::cout << "Allocating GPU memory for Krylov sequence: " << std::fixed << std::setprecision(2) << to_mib(mem_bigSp) << " MiB" << std::endl;
    CudaDenseMatrix<my_int> cuBigSp = CudaDenseMatrix<my_int>::allocate(bigSp_len, Sp_size);
    if (!seq.empty() && seq.size() > 0) {
        // copy the sequence from the file to the device
        std::cout << "Copying previously computed sequence to GPU" << std::endl;
        CHECK_CUDA(cudaMemcpy(cuBigSp.d_data, &seq[0], seq.size() * sizeof(my_int), cudaMemcpyHostToDevice));
    }


    dBigSp = cuBigSp.d_data;
    size_t seq_position = seq.size()/Sp_size; // the current write position into the output sequence buffer dBigSp

    if (seq_position > 0) {
        std::cout << "Resuming from position " << seq_position << std::endl;
    } else {
        std::cout << "Starting from scratch." << std::endl;
        // add first sequence item: v^T * v
        compute_and_push_bigsp2(cuB, cuB, dBigSp, seq_position, prime);
        std::cout << "Computed initial sequence element." << std::endl;
    }
    


    auto computationStart = std::chrono::high_resolution_clock::now();
    long long lastSave = 0;
    long long lastReport = 0;
    long long reportInterval = 1000;
    size_t last_nlen = 0;


    // each iteration computes four new elements of the Krylov sequence
    assert(max_nlen >= seq_position);
    size_t to_be_computed = max_nlen-seq_position;
    for (size_t round=0;round<to_be_computed/4;round++){

        // Check for stop signal file
        string stop_filename = wdm_filename + ".stop";
        ifstream stop_file(stop_filename);
        if (stop_file.good()) {
            stop_file.close();

            try { std::filesystem::remove(stop_filename); } 
            catch (const std::filesystem::filesystem_error& e) {
                std::cerr << "Error deleting stop file: " << e.what() << std::endl;
            }
            
            // only break if the stop signal hasn't been left over from the last iteration
            if (round > 0) {
                cout << "Stop signal file found. Terminating." << endl;
                break; // Exit the loop
            }
        }

        auto now = std::chrono::high_resolution_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - computationStart).count();

        if (elapsed-lastSave > save_after*1000) {
            std::cout << "Saving data after " << elapsed/1000 << " s" << std::endl;
            save_all_data(wdm_filename, A.numRows, A.numCols, num_v, prime, row_precond, col_precond, v, cuB.d_data, dBigSp, seq_position);
            lastSave = elapsed; // reset the timer
        }
        if (elapsed-lastReport > reportInterval) {
            report_progress(
                elapsed,
                lastReport,
                last_nlen,
                seq_position,
                max_nlen,
                num_v
            );
        }


        // computing the next 4 Krylov sequence elements ---
        // cuB contains the current sequence vectors u_i = (AT * A)^2k * v_i
        
        // compute (AT*A) * u_i
        cuA.spmm(cuB, cuC, prime); // cuC = (..., A * u_i, ...)
        cuAT.spmm(cuC, cuD, prime); // cuD = (..., (AT*A) * u_i, ...)
        //cuA.spmm_with_verification(A, cuB, cuC, prime, "M1"); // cuC = (..., A * u_i, ...)
        //cuAT.spmm_with_verification(AT, cuC, cuD, prime, "M2"); // cuD = (..., (AT*A) * u_i, ...)

        // Compute and write two new Krylov sequence elements to dBigSp
        compute_and_push_bigsp2(cuB, cuD, dBigSp, seq_position, prime); // (cuB^T*cuD)_ij = (..., u_i^T * (AT*A) * u_j, ...) 
        compute_and_push_bigsp2(cuD, cuD, dBigSp, seq_position, prime); // (cuD^T*cuD)_ij = (..., u_i^T * (AT*A)^2 * u_j, ...) 
        
        // compute (AT*A)^2 * u_i
        cuA.spmm(cuD, cuC, prime); // cuC = (..., A*(AT*A) * u_i, ...)
        cuAT.spmm(cuC, cuB, prime); // cuB = (..., (AT*A)^2 * u_i, ...)
        //cuA.spmm_with_verification(A, cuD, cuC, prime, "M3"); // cuC = (..., A*(AT*A) * u_i, ...)
        //cuAT.spmm_with_verification(AT, cuC, cuB, prime, "M4"); // cuB = (..., (AT*A)^2 * u_i, ...)


        // Compute and write two new Krylov sequence elements to dBigSp
        compute_and_push_bigsp2(cuB, cuD, dBigSp, seq_position, prime); // (cuB^T*cuD)_ij = (..., u_i^T * (AT*A)^3 * u_j, ...)
        compute_and_push_bigsp2(cuB, cuB, dBigSp, seq_position, prime); // (cuB^T*cuB)_ij = (..., u_i^T * (AT*A)^4 * u_j, ...)
        
    }
    

    CHECK_CUDA(cudaDeviceSynchronize());

    auto computationStop = std::chrono::high_resolution_clock::now();
    auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(computationStop - computationStart).count();
    std::cout << "SpMM operation runtime: " << milliseconds << " ms" << std::endl;
    std::cout << "Total throughput: " << seq_position * num_v * 1e3 / milliseconds  << "/s." << std::endl;


    std::vector<my_int> first_seq = save_all_data(
        wdm_filename,
        A.numRows,
        A.numCols,
        num_v,
        prime,
        row_precond,
        col_precond,
        v,
        cuB.d_data,
        dBigSp,
        seq_position
    );

   
    //--------------------------------------------------------------------------
    // device memory deallocation

    cuA.release();
    cuAT.release();
    cuB.release();
    cuC.release();
    cuD.release();
    cuBigSp.release();

    return 0;
}


