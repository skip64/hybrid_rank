
#ifndef CUDA_HELPERS_H
#define CUDA_HELPERS_H

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <iostream>
#include <stdexcept>
#include <vector>

const size_t DOT_CHUNK_SIZE = 64;

#define CHECK_CUDA(func)                                                       \
{                                                                              \
    cudaError_t status = (func);                                               \
    if (status != cudaSuccess) {                                               \
        printf("CUDA API failed at line %d with error: %s (%d)\n",             \
               __LINE__, cudaGetErrorString(status), status);                  \
        throw std::runtime_error("CUDA error");                                \
    }                                                                          \
}



template<typename T>
__global__ void csr_spmm(
    size_t M, size_t N,
    const unsigned int *__restrict__ csr_row_ptr,
    const unsigned int *__restrict__ csr_col_idx,
    const T *__restrict__ csr_val,
    const T *__restrict__ B, // [K x N]
    T *__restrict__ C        // [M x N]
) {
    // we assume here that row and col are in unsigned int range
    size_t row = blockIdx.x * blockDim.x + threadIdx.x;
    size_t col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M || col >= N) return;

    T sum = 0;
    size_t start = csr_row_ptr[row];
    size_t end = csr_row_ptr[row + 1];

    for (size_t idx = start; idx < end; idx++) {
        size_t k = csr_col_idx[idx];
        T a = csr_val[idx];
        T b = B[k * N + col]; // column-major access of B
        sum += a * b;
    }

    C[row * N + col] = sum;
}

template<typename T>
__global__ void modp_kernel(T *device_matrix, size_t matrix_size, size_t offset, T p) {
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index < matrix_size) {
        index += offset;
        device_matrix[index] = device_matrix[index] % p;
    }
}

template<typename T>
__global__ void dense_gemm_TN_chunked3D_offset(size_t n, size_t k,  // n = n_dense_vectors, k = n_veclen
    const T* __restrict__ A,  // Transposed: A^T [n x k]
    const T* __restrict__ B,  // B [k x n]
    T* C,                    // Output: [n x n] slice of C at position offset
    size_t offset, // offset in C, in units of myfloat
    size_t chunk_size, T prime)
{
    size_t chunk = blockIdx.x;
    size_t row = (size_t) blockIdx.y * blockDim.y + threadIdx.y;
    size_t col = (size_t) blockIdx.z * blockDim.z + threadIdx.z;

    // TODO : check it is the correct order (not <)
    // we only need to compute half the matrix
    // We waste a bit of buffer, though
    if (row > col) {
        return;
    }

    size_t chunk_start = chunk * chunk_size;
    size_t chunk_end = min(chunk_start + chunk_size, k);

    if (row < n && col < n) {
        T acc = 0;
        for (size_t i = chunk_start; i < chunk_end; ++i) {
            // Explicitly cast to size_t to prevent 32-bit integer overflow on the index calculation
            size_t index = (size_t)i * n;
            acc += A[index + row] * B[index + col];  
        }

        // Accumulate the result into global memory (C[row + col * n])
        atomicAdd(&C[(size_t)row + (size_t)col * n + offset], acc % prime);
    }
}

template<typename T>
__global__ void dense_gemm_with_row(size_t M, // number of rows in A and C
    size_t NA,  // number of columns in A
    size_t NC,  // number of columns in C
    const T* __restrict__ A,  // A [M x NA]
    const T* __restrict__ B,  // B [NA*NC x ?]
    T* C,                    // Output: C [M x NC] -- the result is added to C, it does not replace C
    size_t offset // the column of B that contains the matrix to multiply with A from the right to build C
    )
{
    size_t row = blockIdx.x * blockDim.x + threadIdx.x;
    size_t col = blockIdx.y * blockDim.y + threadIdx.y;

    // we are computing the (row, col) entry of C

    if (row >= M || col >= NC) return;

    size_t NB = NA * NC; // number of rows in B
    size_t total_offset = NB * offset; // offset in B

    T sum = 0;

    for (size_t i = 0; i < NA; ++i) {
        T a = A[row * NA + i];
        T b = B[total_offset + col * NA + i]; // multiply with the transpose of the matrix stored in B
        // T b = B[total_offset + i * NC + col]; // column-major access of B
        sum += a * b;
    }

    C[row * NC + col] += sum;

}

template<typename T>
struct CudaDenseMatrix;

template<typename T>
struct CudaCsrMatrix {
    size_t numRows;
    size_t numCols;
    size_t nnz;
    unsigned int* d_rowOffsets;
    unsigned int* d_colIndices;
    T* d_values;

    static CudaCsrMatrix<T> from_host(const CsrMatrix<T>& host_matrix) {
        CudaCsrMatrix<T> cuda_matrix;
        cuda_matrix.numRows = host_matrix.numRows;
        cuda_matrix.numCols = host_matrix.numCols;
        cuda_matrix.nnz = host_matrix.values.size();

        size_t size_rowOffsets = static_cast<size_t>(host_matrix.numRows + 1) * sizeof(unsigned int);
        size_t size_colIndices = host_matrix.values.size() * sizeof(unsigned int);
        size_t size_values = host_matrix.values.size() * sizeof(T);

        CHECK_CUDA(cudaMalloc((void**)&cuda_matrix.d_rowOffsets, size_rowOffsets));
        CHECK_CUDA(cudaMalloc((void**)&cuda_matrix.d_colIndices, size_colIndices));
        CHECK_CUDA(cudaMalloc((void**)&cuda_matrix.d_values, size_values));

        CHECK_CUDA(cudaMemcpy(cuda_matrix.d_rowOffsets, host_matrix.rowOffsets.data(), size_rowOffsets, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(cuda_matrix.d_colIndices, host_matrix.colIndices.data(), size_colIndices, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(cuda_matrix.d_values, host_matrix.values.data(), size_values, cudaMemcpyHostToDevice));

        return cuda_matrix;
    }

    void release() {
        CHECK_CUDA(cudaFree(d_rowOffsets));
        CHECK_CUDA(cudaFree(d_colIndices));
        CHECK_CUDA(cudaFree(d_values));
    }

    // produces the product this * B and stores the result in C
    inline void spmm(const CudaDenseMatrix<T>& B, CudaDenseMatrix<T>& C, T prime = 0) {
        // Check if the dimensions are compatible
        if (numCols != B.numRows) {
            throw std::runtime_error("Matrix dimensions do not match for SpMM.");
        }
        if (C.numRows != numRows || C.numCols != B.numCols) {
            throw std::runtime_error("Result matrix dimensions do not match.");
        }
        dim3 blockDim(16, 32);
        dim3 gridDim((numRows + blockDim.x - 1) / blockDim.x,
                    (B.numCols + blockDim.y - 1) / blockDim.y);

        //CHECK_CUDA(
            csr_spmm<<<gridDim, blockDim>>>(
            numRows,B.numCols, d_rowOffsets, d_colIndices, d_values,
            B.d_data, C.d_data);
            auto err = cudaGetLastError();
            if (err != cudaSuccess) {
                fprintf(stderr, "SpMM: Error in kernel launch: %s\n", cudaGetErrorString(err));
            }
        // std::cout << "SpMM kernel launched, result:" << std::endl;
        //);
        if (prime != 0) {
            C.modp(prime);
        }
    }

    inline void spmm_with_verification(const CsrMatrix<T>& host_matrix, const CudaDenseMatrix<T>& B, CudaDenseMatrix<T>& C, T prime = 0, const std::string& debug_str = "") {
        // do sparse matrix multiplication
        spmm(B, C, prime);

        // now load the buffers B and C back to host and verify the result, 
        // doing a manual matrix multiplication on the CPU
        std::vector<T> host_B = B.copy_to_host();
        std::vector<T> host_C = C.copy_to_host();

        // verify that host buffers have entries between 0 and prime-1
        for (size_t i=0;i<host_B.size();i++) {
            if (host_B[i] <= -prime || host_B[i] >= prime) {
                if (!debug_str.empty()) {
                    std::cerr << debug_str << std::endl;
                }
                std::cerr << "Error: host_B has entry out of range: " << host_B[i] << std::endl;
                exit(-1);
            }
        }
        for (size_t i=0;i<host_C.size();i++) {
            if (host_C[i] <= -prime || host_C[i] >= prime) {
                if (!debug_str.empty()) {
                    std::cerr << debug_str << std::endl;
                }
                std::cerr << "Error: host_C has entry out of range: " << host_C[i] << std::endl;
                exit(-1);
            }
        }

        // Now multiply host_matrix with host_B and compare with host_C
        for (size_t row = 0; row < host_matrix.numRows; ++row) {
            for (size_t col = 0; col < B.numCols; ++col) {
                T expected = 0;
                unsigned int start = host_matrix.rowOffsets[row];
                unsigned int end = host_matrix.rowOffsets[row + 1];
                for (unsigned int idx = start; idx < end; ++idx) {
                    unsigned int k = host_matrix.colIndices[idx];
                    T val = host_matrix.values[idx];
                    expected = (expected + val * host_B[k * B.numCols + col]) % prime;
                }

                if ( (expected - host_C[row * B.numCols + col]) % prime != 0) {
                    if (!debug_str.empty()) {
                        std::cerr << debug_str << std::endl;
                    }
                    std::cerr << "Error: Mismatch at (" << row << ", " << col << "): expected " << expected << ", got " << host_C[row * B.numCols + col] << std::endl;
                    exit(-1);
                }
            }
        }
    }
    
};




template<typename T>
struct CudaDenseMatrix {
    size_t numRows;
    size_t numCols;
    T* d_data;

    static CudaDenseMatrix<T> allocate(size_t rows, size_t cols, T default_value = 0) {
        CudaDenseMatrix<T> cuda_matrix;
        cuda_matrix.numRows = rows;
        cuda_matrix.numCols = cols;

        size_t size_data = static_cast<size_t>(rows) * cols * sizeof(T);
        CHECK_CUDA(cudaMalloc((void**)&cuda_matrix.d_data, size_data));
        CHECK_CUDA(cudaMemset(cuda_matrix.d_data, default_value, size_data));

        return cuda_matrix;
    }

    static CudaDenseMatrix<T> from_host(const std::vector<T>& host_matrix, size_t rows, size_t cols) {
        CudaDenseMatrix<T> cuda_matrix;
        cuda_matrix.numRows = rows;
        cuda_matrix.numCols = cols;

        size_t size_data = static_cast<size_t>(rows) * cols * sizeof(T);
        CHECK_CUDA(cudaMalloc((void**)&cuda_matrix.d_data, size_data));
        CHECK_CUDA(cudaMemcpy(cuda_matrix.d_data, host_matrix.data(), size_data, cudaMemcpyHostToDevice));

        return cuda_matrix;
    }

    void release() {
        CHECK_CUDA(cudaFree(d_data));
    }

    inline void modp(T prime) {
        size_t size = numRows * numCols;
        //CHECK_CUDA(
            modp_kernel<<<((size + 255) / 256), 256>>>(d_data, size, 0, prime);
            CHECK_CUDA(cudaGetLastError());
        //);
    }

    // computes the upper tringular part of this^T* B and stores the desult in dC, at position position
    inline void mTm_tri(const CudaDenseMatrix<T>& B, T* dC, size_t seq_position, T prime) {
        // Check if the dimensions are compatible
        if (numRows != B.numRows || numCols != B.numCols) {
            throw std::runtime_error("Matrix dimensions do not match for M^T * B.\n");
        }
        size_t n_veclen = numRows;
        size_t n_dense_vectors = numCols;
        size_t Sp_size = n_dense_vectors * n_dense_vectors;

        size_t num_chunks = (n_veclen + DOT_CHUNK_SIZE - 1) / DOT_CHUNK_SIZE;
        dim3 blockDim(1, 16, 16);  // Define a 3D block (x, y, z)
        dim3 gridDim(num_chunks,
                     (n_dense_vectors + blockDim.y - 1) / blockDim.y,
                     (n_dense_vectors + blockDim.z - 1) / blockDim.z);
        
        size_t offset = seq_position * Sp_size; // offset in units of myfloat
        
        dense_gemm_TN_chunked3D_offset<<<gridDim, blockDim>>>(
        n_dense_vectors, n_veclen, d_data, B.d_data, dC, offset, DOT_CHUNK_SIZE, prime);
        CHECK_CUDA(cudaGetLastError());
    

        modp_kernel<T><<<((Sp_size + 255) / 256), 256>>>(dC, Sp_size, offset, prime);

        CHECK_CUDA(cudaGetLastError());

    }

    inline void gemm_slice(const CudaDenseMatrix<T>& G, CudaDenseMatrix<T>& D, size_t slice_index, T prime) {
        // does a matrix multiplication of this (A) with the slice_index's row of G, interpreted as a matrix.
        // adds the result to D
        if ( numRows != D.numRows) {
            throw std::runtime_error("Matrix dimensions do not match for GEMM slice.\n");
        }

        dim3 blockDim(16, 16);
        dim3 gridDim((numRows + blockDim.x - 1) / blockDim.x,
                     (D.numCols + blockDim.y - 1) / blockDim.y);
        
        dense_gemm_with_row<<<gridDim, blockDim>>>(
            numRows, numCols, D.numCols,
            d_data, G.d_data, D.d_data, slice_index);
        CHECK_CUDA(cudaGetLastError());

        // reduce result mod p
        D.modp(prime);
    }

    inline std::vector<T> copy_to_host() const {
        size_t size_data = static_cast<size_t>(numRows) * numCols * sizeof(T);
        std::vector<T> host_matrix(numRows * numCols);
        // wait for GPU to finish
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(host_matrix.data(), d_data, size_data, cudaMemcpyDeviceToHost));
        return host_matrix;
    }

};



#endif // CUDA_HELPERS_H