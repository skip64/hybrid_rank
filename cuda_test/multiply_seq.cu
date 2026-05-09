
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

// function to compute the inverse mod p
my_int mod_inverse(my_int a, my_int p) {
    my_int m0 = p, t, q;
    my_int x0 = 0, x1 = 1;

    if (p == 1)
        return 0;

    // Apply extended Euclid Algorithm
    while (a > 1) {
        // q is quotient
        q = a / p;
        t = p;

        // m is remainder now, process same as Euclid's algo
        p = a % p, a = t;
        t = x0;

        x0 = x1 - q * x0;
        x1 = t;
    }

    // Make x1 positive
    if (x1 < 0)
        x1 += m0;

    return x1;
}

void report_progress(
    const long long elapsed,
    long long& last_report,
    size_t & last_nlen,
    const size_t nlen,
    const size_t max_nlen,
    const std::string& suffix = ""
) {

    double speed = static_cast<double>(nlen - last_nlen) / (elapsed - last_report) * 1000;
    double remaining = static_cast<double>(max_nlen - nlen) / speed;

    std::cout << "\rProgress: " << nlen << "/" << max_nlen
              << " | Elapsed: " << (elapsed/1000) << "s"
              << " | Throughput: " << speed << "/s (total " << speed << "/s)"
              << " | Remaining: " << remaining << "s"
              << " | " << suffix << "           " << std::flush;

    last_nlen = nlen;
    last_report = elapsed;
}

int main(int argc, char* argv[]) {
    CLI::App app{"Wiedemann sequence computation"};

    std::string sms_filename, wdm_filename;
    bool do_tests = false;
    size_t num_v = 1;
    int cuda_device_id = 0;
    my_int prime = 0;

    app.add_option("filename", sms_filename, "The SMS file containing the sparse matrix")
        ->required();
    app.add_option("-f", wdm_filename, "The WDM file (say X.wdm) containing the initialization data. We assume that the generators are stored in X_generators.txt")
        ->required();

    app.add_flag("-t,--tests", do_tests, "Performs extended tests ensuring that the computed nullvectors are indeed nullvectors of the matrix.");

    app.add_option("-d,--d", cuda_device_id, "Selects a CUDA device to use. Default is 0.")
        ->default_val(0);



    CLI11_PARSE(app, argc, argv);

    // the generators file is obtained from the wdm filename by replacing the extension .wdm by _generators.txt
    std::string generators_filename;
    {
        size_t pos = wdm_filename.rfind(".wdm");
        if (pos != std::string::npos) {
            generators_filename = wdm_filename.substr(0, pos) + "_generators.txt";
        } else {
            generators_filename = wdm_filename + "_generators.txt";
        }
    }

    // output file, nullvectors for preconditioned matrix
    std::string nullvectors_filename_1 = wdm_filename + "_nullvectors_1.txt";
    // ... and for original matrix
    std::string nullvectors_filename_2 = wdm_filename + "_nullvectors_2.txt";


    // check for existence of matrix file, wdm file and generators file
    if (!std::filesystem::exists(sms_filename)) {
        std::cerr << "Matrix file " << sms_filename << " does not exist. Exiting." << std::endl;
        return -1;
    }
    if (!std::filesystem::exists(wdm_filename)) {
        std::cerr << "WDM file " << wdm_filename << " does not exist. Exiting." << std::endl;
        return -1;
    }
    if (!std::filesystem::exists(generators_filename)) {
        std::cerr << "Generators file " << generators_filename << " does not exist. Exiting." << std::endl;
        return -1;
    }


    CHECK_CUDA(cudaSetDevice(cuda_device_id));
    

    std::vector<my_int> row_precond, col_precond;
    std::vector<my_int> v, seq;
    std::vector<std::vector<my_int>> seq_list, v_list, curv_list;
    size_t tm=0, tn=0;

    // load wdm file
    std::cout << "Loading wdm file " << wdm_filename << "..." << std::endl;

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

    // flatten lists  -- TODO: it seems we are using the wrong order here (row vs column major)
    v.resize(tn * num_v);
    size_t nlen = (seq_list.empty() ? 0 : seq_list[0].size());
    seq.resize(num_v * num_v * nlen);
    std::cout << "A";
    for (size_t i=0;i<tn;i++) {
        for (size_t j=0;j<num_v;j++) {
            v[i*num_v+j] = v_list[j][i]; // original
            // v[j*tn+i] = v_list[j][i]; // new
        }
    }
                    

    std::cout << "File data: prime " << prime << ", matrix size " 
                << tm << "x" << tn << ", num_v " << tnum_v << "." << std::endl;

    std::cout << "Loaded state from file " << wdm_filename
                << std::endl;
    

    if (num_v <= 0) {
        std::cerr << "Number of vectors must be > 0. Exiting." << std::endl;
        return -1;
    }

    // load generators from generators file. There is one num_vxnum_v matrix per row, stored in rowwise order
    std::vector<std::vector<my_int>> generators;
    std::cout << "Loading generators from file " << generators_filename << "..." << std::endl;
    {
        std::ifstream gen_file(generators_filename);
        if (!gen_file.is_open()) {
            std::cerr << "Failed to open generators file: " << generators_filename << std::endl;
            return -1;
        }
        std::string line;
        while (std::getline(gen_file, line)) {
            std::istringstream iss(line);
            std::vector<my_int> gen_matrix(num_v * num_v);
            for (size_t i = 0; i < num_v * num_v; ++i) {
                if (!(iss >> gen_matrix[i])) {
                    std::cerr << "Error reading generator matrix from file." << std::endl;
                    return -1;
                }
            }
            generators.push_back(gen_matrix);
        }
    }
    // flatten generators into a single vector
    std::vector<my_int> flat_generators;
    for (const auto& gen_matrix : generators) {
        flat_generators.insert(flat_generators.end(), gen_matrix.begin(), gen_matrix.end());
    }
    size_t n_generators = generators.size();
    std::cout << "Loaded " << n_generators << " generators from file." << std::endl;
    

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

    
    assert(tm == A.numRows && tn == A.numCols);
    assert(tn == AT.numRows && tm == AT.numCols);
    
    
    auto [max_row_nnz, max_col_nnz] = A.max_nnzs();
    std::cout << "Max row nnz: " << max_row_nnz << " Max col nnz: " << max_col_nnz << std::endl;

    std::cout << "Chosen prime number: " << prime << std::endl;

    // ensure that prime is valid
    if ((long long)max_row_nnz*prime*prime < std::numeric_limits<my_int>::max()
            && (long long)max_col_nnz*prime*prime < std::numeric_limits<my_int>::max()
            && (long long) DOT_CHUNK_SIZE * prime * prime < std::numeric_limits<my_int>::max()
            && (long long) (A.numRows / DOT_CHUNK_SIZE + 1)* prime < std::numeric_limits<my_int>::max()
            && prime > 1 && is_prime(prime)) {
        std::cout << "Prime number " << prime << " is valid for sequence computation, no overflows expected." << std::endl;
    } else {
        std::cerr << "Prime number " << prime << " is not valid, may result in overflows. Exiting..." << std::endl;
        exit(1);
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
    
    // D will hold the output after multiplication with generators
    size_t mem_D = A.numCols * num_v * sizeof(my_int);
    std::cout << "Allocating GPU memory for cuD: " << std::fixed << std::setprecision(2) << to_mib(mem_D) << " MiB" << std::endl;
    CudaDenseMatrix<my_int> cuD = CudaDenseMatrix<my_int>::allocate(A.numCols, num_v);

    // the generators
    size_t mem_G = n_generators * num_v * num_v * sizeof(my_int);
    std::cout << "Loading generators onto GPU: " << std::fixed << std::setprecision(2) << to_mib(mem_G) << " MiB" << std::endl;
    CudaDenseMatrix<my_int> cuG = CudaDenseMatrix<my_int>::from_host(flat_generators, num_v * num_v, n_generators ); 



    auto computationStart = std::chrono::high_resolution_clock::now();
    // long long lastSave = 0;
    long long lastReport = 0;
    long long reportInterval = 1000;
    size_t last_round = 0;

;
    for (size_t round=0;round<n_generators;round++){

        auto now = std::chrono::high_resolution_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - computationStart).count();

        if (elapsed-lastReport > reportInterval) {
            report_progress(
                elapsed,
                lastReport,
                last_round,
                round,
                n_generators
            );
        }


        // Step 1: multiply current vectors (in B) by the next generator, result will be added to D
        cuB.gemm_slice(cuG, cuD, round, prime);


        // check nullness of D buffer
        // if (round > n_generators-4) {
        //     CHECK_CUDA(cudaDeviceSynchronize());
        //     std::vector<my_int> hDx(cuD.numRows * cuD.numCols);
        //     CHECK_CUDA(cudaMemcpy(hDx.data(), cuD.d_data, cuD.numRows * cuD.numCols * sizeof(my_int), cudaMemcpyDeviceToHost));
        //     // check if all zero
        //     bool all_zero = std::all_of(hDx.begin(), hDx.end(), [](my_int x) { return x == 0; });
        //     if (all_zero) {
        //         std::cout << "Round " << round << " D result is all zero." << std::endl;
        //     } else {
        //         std::cout << "Round " << round << " D result is not all zero." << std::endl;
        //         // display first 10 entries
        //         // std::cout << "First 10 entries of result:" << std::endl;
        //         // for (size_t i = 0; i < std::min(static_cast<size_t>(10), hCx.size()); ++i) {
        //         //     std::cout << hCx[i] << " ";
        //         // }
        //         // std::cout << std::endl;
        //     }
        // }

        // Step 2: compute (AT*A) * u_i
        cuA.spmm(cuB, cuC, prime); // cuC = (..., A * u_i, ...)
        cuAT.spmm(cuC, cuB, prime); // cuD = (..., (AT*A) * u_i, ...)

        
    }

    // Step 3: (once after computation finishes): Multiply with A to check we have nullvectors
    cuA.spmm(cuD, cuC, prime);

    // ensure all operations are finished
    CHECK_CUDA(cudaDeviceSynchronize());

    auto computationStop = std::chrono::high_resolution_clock::now();
    auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(computationStop - computationStart).count();
    std::cout << "SpMM operation runtime: " << milliseconds << " ms" << std::endl;
    std::cout << "Total throughput: " << n_generators * 1e3 / milliseconds  << "/s." << std::endl;


    // validate result (should be all zero)
    std::cout << "Checking nullness..." << std::endl;

    // read data from cuda buffer
    std::vector<my_int> hC(A.numRows * num_v);
    CHECK_CUDA(cudaMemcpy(hC.data(), cuC.d_data, A.numRows * num_v * sizeof(my_int), cudaMemcpyDeviceToHost));
    // check if all zero
    bool all_zero = std::all_of(hC.begin(), hC.end(), [](my_int x) { return x == 0; });
    if (all_zero) {
        std::cout << "Result is all zero, nullspace check passed." << std::endl;
    } else {
        std::cout << "Warning: Result is not all zero, nullspace check failed!" << std::endl;
        // display first 10 entries
        std::cout << "First 10 entries of result:" << std::endl;
        for (size_t i = 0; i < std::min(static_cast<size_t>(10), hC.size()); ++i) {
            std::cout << hC[i] << " ";
        }
        std::cout << std::endl;
    }
    
    // final save of nullvectors
    std::vector<my_int> hD(cuD.numRows * cuD.numCols);
    CHECK_CUDA(cudaMemcpy(hD.data(), cuD.d_data, cuD.numRows * cuD.numCols * sizeof(my_int), cudaMemcpyDeviceToHost));
    
    // check whether we produced nonzero nullvectors
    bool all_zero2 = std::all_of(hD.begin(), hD.end(), [](my_int x) { return x == 0; });
    if (all_zero2) {
        std::cout << "Warning: Final nullvectors all zero (i.e., we failed)." << std::endl;
    } else {
        std::cout << "Success: Final D result is not all zero." << std::endl;
        // display first 10 entries
        // std::cout << "First 10 entries of result:" << std::endl;
        // for (size_t i = 0; i < std::min(static_cast<size_t>(10), hD.size()); ++i) {
        //     std::cout << hD[i] << " ";
        // }
        // std::cout << std::endl;
    }

    // save hD to file, A.numCols entries per row
    std::cout << "Saving nullvectors to files..." << std::endl;
    std::ofstream nullvectors_file_1(nullvectors_filename_1);
    for (size_t i = 0; i < num_v; ++i) {
        for (size_t j = 0; j < cuD.numRows; ++j) {
            // nullvectors_file_1 << hD[i * cuD.numRows + j] << " ";
            nullvectors_file_1 << hD[j * cuD.numCols + i] << " ";
        }
        nullvectors_file_1 << "\n";
    }
    nullvectors_file_1.close();
    std::cout << "Saved nullvectors of preconditioned matrix to " << nullvectors_filename_1 << std::endl;

    // for the original matrices nullvectors, we have to rescale them by the column preconditioner
    std::ofstream nullvectors_file_2(nullvectors_filename_2);
    for (size_t i = 0; i < num_v; ++i) {
        for (size_t j = 0; j < cuD.numRows; ++j) {
            nullvectors_file_2 << (hD[j * cuD.numCols + i] * col_precond[j]) % prime << " ";
            // nullvectors_file_2 << (hD[i * A.numCols + j] * col_precond_inv[j]) % prime << " ";
        }
        nullvectors_file_2 << "\n";
    }
    nullvectors_file_2.close();
    std::cout << "Saved nullvectors of original matrix to " << nullvectors_filename_2 << std::endl;

    // final check: do a manual matrix-vector product of A with the nullvectors to ensure they are indeed nullvectors
    if (do_tests) {
        std::cout << "Performing final check of nullvectors on CPU..." << std::endl;
        // read matrix from file and convert it to csr (again, without preconditioning)
        CooMatrix<my_int> cooA2 = CooMatrix<my_int>::from_sms_file(sms_filename, prime);
        CsrMatrix<my_int> A2 = cooA2.to_csr();
        // CsrMatrix<my_int> A2_res = cooA2.to_csr();


        // transpose if needed
        if (A2.numCols > A2.numRows) {
            A2 = A2.transpose();
            // A2_res = A2_res.transpose();
        }

        // A2_res.csr_columnrescale(col_precond, prime);
        // A2_res.csr_columnrescale(col_precond_inv, prime);
        // A2_res.csr_columnrescale(col_precond, prime);

        // std::cout << "Col precond size: " << col_precond.size() << std::endl;
        // std::cout << "Col precond inv size: " << col_precond_inv.size() << std::endl;
        // std::cout << "A2 size: " << A2.numRows << "x" << A2.numCols << std::endl;

        for (size_t i = 0; i < num_v; ++i) {
            // extract i-th nullvector
            std::vector<my_int> nullvector(A.numCols);
            std::vector<my_int> nullvector_rescaled(A.numCols);
            std::cout << "Checking nullvector " << i << "..." << std::endl;
            int nnz = 0;
            for (size_t j = 0; j < A.numCols; ++j) {
                nullvector[j] = (hD[j * cuD.numCols + i] * col_precond[j]) % prime;
                nullvector_rescaled[j] = hD[j * cuD.numCols + i];
        
                if (nullvector[j] != 0) {
                    // std::cout <<  j << ",";
                    nnz++;
                }
            }
            std::cout << " (nnz = " << nnz << ")" << std::endl;
            // compute A * nullvector
            std::vector<my_int> test_result = A2.multiply(nullvector, prime);
            std::vector<my_int> test_result_rescaled = A.multiply(nullvector_rescaled, prime);
            // check if result is all zero
            bool is_nullvector = std::all_of(test_result.begin(), test_result.end(), [](my_int x) { return x == 0; });
            if (is_nullvector) {
                std::cout << "Nullvector " << i << " passed the check." << std::endl;
            } else {
                std::cout << "Warning: Nullvector " << i << " failed the check!" << std::endl;
                // show first 10 entries of result
                std::cout << "First 10 nonzero entries of A * nullvector:" << std::endl;
                int nnz_count = 0;
                for (size_t j = 0; j < test_result.size(); ++j) {
                    if (test_result[j] != 0) {
                        std::cout << "Index " << j << ": " << test_result[j] << std::endl;
                        nnz_count++;
                        if (nnz_count >= 10) {
                            break;
                        }
                    }
                }
                std::cout << std::endl;
            }
            // check if rescaled result is all zero
            bool is_nullvector_rescaled = std::all_of(test_result_rescaled.begin(), test_result_rescaled.end(), [](my_int x) { return x == 0; });
            if (is_nullvector_rescaled) {
                std::cout << "Rescaled nullvector " << i << " passed the check." << std::endl;
            } else {
                std::cout << "Warning: Rescaled nullvector " << i << " failed the check!" << std::endl;
            }   
        }
    }
   
    //--------------------------------------------------------------------------
    // device memory deallocation

    cuA.release();
    cuAT.release();
    cuB.release();
    cuC.release();
    cuD.release();
    cuG.release();
    // cuBigSp.release();

    return 0;
}


