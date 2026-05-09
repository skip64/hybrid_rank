#ifndef MATRICES_H
#define MATRICES_H

#include <vector>
#include <iostream>
#include <fstream>
#include <random>
#include <string>


template<typename T>
struct CooMatrix;

template<typename T>
struct CsrMatrix {
    size_t numRows;
    size_t numCols;
    std::vector<unsigned int> rowOffsets;
    std::vector<unsigned int> colIndices;
    std::vector<T> values;

    CsrMatrix(size_t rows, size_t cols, const std::vector<unsigned int>& offsets, const std::vector<unsigned int>& indices, const std::vector<T>& vals)
        : numRows(rows), numCols(cols), rowOffsets(offsets), colIndices(indices), values(vals) {}

    size_t get_memory_size() const {
        size_t size = 0;
        size += rowOffsets.size() * sizeof(unsigned int);
        size += colIndices.size() * sizeof(unsigned int);
        size += values.size() * sizeof(T);
        return size;
    }

    void csr_columnrescale(
        // int numRows,
        // int numCols,
        // const std::vector<int>& csrOffsets,
        // const std::vector<int>& csrColumns,
        // std::vector<myfloat>& csrValues,
        const std::vector<T>& scale_factors, T p) 
    {
        if (scale_factors.size() != numCols) {
            std::cerr << "Error: scale_factors size does not match number of columns." << std::endl;
            return;
        }
        size_t nnz = values.size();
        for (size_t i=0;i<nnz;i++) {
            values[i] = (values[i] * scale_factors[colIndices[i]]) % p;
        }
    }
    void csr_rowrescale(
        // int numRows,
        // int numCols,
        // const std::vector<int>& csrOffsets,
        // const std::vector<int>& csrColumns,
        // std::vector<myfloat>& csrValues,
        const std::vector<T>& scale_factors,
        T p) 
    {
        if (scale_factors.size() != numRows) {
            std::cerr << "Error: scale_factors size does not match number of rows." << std::endl;
            return;
        }
        for (size_t row=0;row<numRows;row++) {
            unsigned int start = rowOffsets[row];
            unsigned int end = rowOffsets[row + 1];
            T scale = scale_factors[row];
            for (unsigned int idx = start; idx < end; ++idx) {
                values[idx] = (values[idx] * scale) % p;
            }
        }
    }

    bool is_csr_valid() { //int numRows, int numCols, const std::vector<int>& csrOffsets, const std::vector<int>& csrColumns, const std::vector<myfloat>& csrValues) {
        // Check if the CSR format is valid
        if (rowOffsets.size() != numRows + 1) {
            std::cerr << "Invalid CSR offsets size." << std::endl;
            return false;
        }
        if (rowOffsets[0] != 0) {
            std::cerr << "Invalid CSR offsets: first element should be 0." << std::endl;
            return false;
        }
        for (size_t i = 1; i <= numRows; ++i) {
            if (rowOffsets[i] < rowOffsets[i - 1]) {
                std::cerr << "Invalid CSR offsets: non-decreasing property violated." << std::endl;
                return false;
            }
        }
        for (size_t i = 0; i < values.size(); ++i) {
            if (colIndices[i] >= numCols) {
                std::cerr << "Invalid CSR columns: out of bounds." << std::endl;
                return false;
            }
        }
        if (values.size() != colIndices.size()) {
            std::cerr << "Invalid CSR values: size mismatch." << std::endl;
            return false;
        }
        return true;
    }

    CsrMatrix<T> transpose(){
        // const std::vector<int>& row_ptr,
        // const std::vector<int>& col_indices,
        // const std::vector<myfloat>& values,
        // int n_rows,
        // int n_cols,
        std::vector<unsigned int> row_ptr_t;
        std::vector<unsigned int> col_indices_t;
        std::vector<T> values_t;
    
        // Step 1: Count non-zero elements per column
        std::vector<unsigned int> nnz_per_col(numCols, 0);
        size_t nnzc = colIndices.size();
        for (size_t i = 0; i < nnzc; ++i) {
            unsigned int col = colIndices[i];
            // if (col <0 || col >= n_cols) {
            //     std::cerr << "Error: Column index out of bounds." <<col<< " vs " <<i << " vs "<< n_cols  << std::endl;
            //     exit(-1);
            // }
            nnz_per_col[col]++;
        }
    
        // Step 2: Compute row_ptr for transposed matrix
        std::vector<unsigned int> tmprow_ptr_t(numCols+1, 0);
        // row_ptr_t.resize(n_cols + 1, 0);
        for (size_t i = 0; i < numCols; ++i) {
            tmprow_ptr_t[i + 1] = tmprow_ptr_t[i] + nnz_per_col[i];
        }
    
        // Step 3: Prepare space for transposed values and indices
        size_t nnz = values.size();
        values_t.resize(nnz,0);
        col_indices_t.resize(nnz,0);
    
        std::vector<unsigned int> next_insert_pos = tmprow_ptr_t;
    
        // Step 4: Populate the transposed matrix
        for (size_t row = 0; row < numRows; ++row) {
            unsigned int start = rowOffsets[row];
            unsigned int end = rowOffsets[row + 1];
    
            for (unsigned int idx = start; idx < end; ++idx) {
                unsigned int col = colIndices[idx];
                T val = values[idx];
    
                unsigned int insert_pos = next_insert_pos[col];
                values_t[insert_pos] = val;
                col_indices_t[insert_pos] = row;
                next_insert_pos[col]++;
            }
        }
    
        row_ptr_t = std::move(tmprow_ptr_t);

        return CsrMatrix<T>(numCols, numRows, row_ptr_t, col_indices_t, values_t);
    }

    static CsrMatrix<T> from_sms_file(const std::string& filename, T prime) {
        return CooMatrix<T>::from_sms_file(filename, prime).to_csr();
    }

    std::pair<unsigned int, unsigned int> max_nnzs() const {
        // Compute row and column nnz
        std::vector<unsigned int> row_nnz(numRows, 0);
        std::vector<unsigned int> col_nnz(numCols, 0);

        // Precompute row_nnz
        for (size_t row = 0; row < numRows; ++row) {
            row_nnz[row] = rowOffsets[row + 1] - rowOffsets[row];
        }

        // Precompute col_nnz
        for (const unsigned int col : colIndices) {
            col_nnz[col]++;
        }

        // Find the maximum nnz in rows and columns
        unsigned int max_row_nnz = *std::max_element(row_nnz.begin(), row_nnz.end());
        unsigned int max_col_nnz = *std::max_element(col_nnz.begin(), col_nnz.end());

        return {max_row_nnz, max_col_nnz};
    }

    std::vector<T> multiply(const std::vector<T>& x, T prime) const {
        if (x.size() != numCols) {
            throw std::invalid_argument("Input vector size does not match number of columns.");
        }

        std::vector<T> result(numRows, 0);

        for (size_t row = 0; row < numRows; ++row) {
            unsigned int start = rowOffsets[row];
            unsigned int end = rowOffsets[row + 1];

            T sum = 0;
            for (unsigned int idx = start; idx < end; ++idx) {
                unsigned int col = colIndices[idx];
                T val = values[idx];
                sum = (sum + val * x[col]) % prime;
            }
            result[row] = sum;
        }

        return result;
    }
};

template<typename T>
struct CooMatrix {
    size_t numRows;
    size_t numCols;
    std::vector<unsigned int> rowIndices;
    std::vector<unsigned int> colIndices;
    std::vector<T> values;

    CooMatrix(size_t rows, size_t cols, const std::vector<unsigned int>& rIndices, const std::vector<unsigned int>& cIndices, const std::vector<T>& vals)
        : numRows(rows), numCols(cols), rowIndices(rIndices), colIndices(cIndices), values(vals) {}

    CsrMatrix<T> to_csr() {
        std::vector<unsigned int> csrOffsets(numRows + 1, 0);

        std::vector<unsigned int> rowCount(numRows, 0);
        for (size_t i = 0; i < rowIndices.size(); ++i) {
            rowCount[rowIndices[i]]++;
        }

        csrOffsets[0] = 0;
        for (size_t i = 1; i <= numRows; ++i) {
            csrOffsets[i] = csrOffsets[i - 1] + rowCount[i - 1];
        }

        return CsrMatrix<T>(numRows, numCols, csrOffsets, colIndices, values);
    }

    CooMatrix<T> transpose() {
        CooMatrix<T> ret = CooMatrix<T>(numCols, numRows, colIndices, rowIndices, values);
        ret.sort();
        return ret;
    }

    void sort() {
        std::vector<unsigned int> indices(rowIndices.size());
        for (size_t i = 0; i < rowIndices.size(); ++i) {
            indices[i] = i;
        }

        std::sort(indices.begin(), indices.end(), [this](unsigned int a, unsigned int b) {
            if (rowIndices[a] != rowIndices[b]) {
                return rowIndices[a] < rowIndices[b];
            }
            return colIndices[a] < colIndices[b];
        });

        std::vector<unsigned int> sortedRowIndices(rowIndices.size());
        std::vector<unsigned int> sortedColIndices(colIndices.size());
        std::vector<T> sortedValues(values.size());

        for (size_t i = 0; i < indices.size(); ++i) {
            sortedRowIndices[i] = rowIndices[indices[i]];
            sortedColIndices[i] = colIndices[indices[i]];
            sortedValues[i] = values[indices[i]];
        }

        rowIndices = std::move(sortedRowIndices);
        colIndices = std::move(sortedColIndices);
        values = std::move(sortedValues);
    }

    

    static CooMatrix<T> from_sms_file(const std::string& filename, T prime) {
        std::ifstream file(filename);  // Make sure to include <fstream>
        if (!file) {
            std::cerr << "Failed to open file: " << filename << std::endl;
            exit(-1);
        }
    
        std::string dummy;
        size_t numRows, numCols;
        file >> numRows >> numCols >> dummy;

        // we use unsigned int for the indexing for now
        assert(numRows < std::numeric_limits<unsigned int>::max());
        assert(numCols < std::numeric_limits<unsigned int>::max());
    
        std::vector<unsigned int> tempRowIndices;
        std::vector<unsigned int> tempColIndices;
        std::vector<T> tempValues;
    
        size_t row, col;
        int value;
        while (file >> row >> col >> value) {
            if (row>0 && col>0) {
                tempRowIndices.push_back(row-1); // sms file is 1-based, we use 0-base
                tempColIndices.push_back(col-1);
                if (value >=0 || prime ==0) 
                {
                    tempValues.push_back((T) value);
                }
                else {
                    tempValues.push_back((T) (((value % prime) + prime)%prime));
                }
            }
        }
    
        // int nnz = tempRowIndices.size();
        // rowIndices = std::move(tempRowIndices);
        // colIndices = std::move(tempColIndices);
        // values = std::move(tempValues);
    
        file.close();

        return CooMatrix<T>(numRows, numCols, std::move(tempRowIndices), std::move(tempColIndices), std::move(tempValues));
    }
};




template<typename T>
std::vector<std::vector<T>> reshape_to_vector_of_vectors(const std::vector<T>& input, size_t N) {
    // the output is a vector of N-vectors x_1, x_2, ..., x_k, with k = input.size()/N
    // the input vector is x_{11}, x_{21}, ....
    if (input.size() % N != 0) {
        throw std::invalid_argument("Input size is not divisible by N");
    }

    size_t num_vectors = input.size() / N;
    std::vector<std::vector<T>> result(num_vectors, std::vector<T>(N));

    for (size_t i = 0; i < num_vectors; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result[i][j] = input[j * num_vectors + i];
        }
    }

    return result;
}


template<typename T>
std::vector<T> generate_random_vector(size_t size, T prime, bool only_nonzero=false) {
    std::vector<T> random_vector(size);
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<T> dis(only_nonzero? 1 : 0, prime - 1);

    for (size_t i = 0; i < size; ++i) {
        random_vector[i] = dis(gen);
    }

    return random_vector;
}


template <typename T>
std::vector<T> prettify_vect(const std::vector<T>& vec, T theprime) {
    std::vector<T> result(vec.size());
    for (size_t i = 0; i < vec.size(); ++i) {
        result[i] = (vec[i] % theprime + theprime) % theprime;
    }
    return result;
}

template<typename T>
void display_vector(const std::vector<T>& vec, T prime, size_t max_elements = 10) {
    std::cout << "Vector: ";
    for (size_t i = 0; i < std::min(max_elements, vec.size()); ++i) {
        std::cout << (vec[i]>=0?vec[i]:vec[i]+prime) << " ";
    }
    std::cout << std::endl;
}


#endif // MATRICES_H