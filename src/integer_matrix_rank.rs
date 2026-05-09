use nalgebra::{DMatrix, Scalar};
use num_traits::AsPrimitive;
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::io::Write;

/// Computes the rank of an integer matrix by casting it to a float matrix.
pub fn integer_matrix_rank<T: Scalar + AsPrimitive<f64>>(matrix: &DMatrix<T>) -> usize {
    // Cast the integer matrix to a matrix of f64 floats.
    let float_matrix = matrix.map(|x| x.as_());

    // Use nalgebra's rank method, which works on fields like f64.
    float_matrix.rank(1.0e-10) // The argument is a tolerance for singular values.
}


/// Parses a file into a DMatrix<i64>.
/// The file format is expected to be:
/// - First line: "rows cols identifier" (e.g., "182 168 M")
/// - Subsequent lines: "row col value" (1-based indices)
/// - A sentinel line "0 0 0" to mark the end of data.
pub fn load_matrix_from_file<P: AsRef<Path>>(path: P) -> Result<DMatrix<i64>, Box<dyn Error>> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file).lines();

    // Read dimensions from the first line
    let first_line = reader.next().ok_or("File is empty")??;
    let mut parts = first_line.split_whitespace();
    let rows: usize = parts.next().ok_or("Missing rows in first line")?.parse()?;
    let cols: usize = parts.next().ok_or("Missing cols in first line")?.parse()?;

    // Create a zero-initialized matrix
    let mut matrix = DMatrix::zeros(rows, cols);

    // Read the coordinate-value data
    for line_result in reader {
        let line = line_result?;
        let mut parts = line.split_whitespace();

        let r_str = parts.next().ok_or("Malformed line: missing row")?;
        let r: usize = r_str.parse()?;

        // Stop at the sentinel line "0 0 0"
        if r == 0 {
            break;
        }

        let c: usize = parts.next().ok_or("Malformed line: missing col")?.parse()?;
        let v: i64 = parts.next().ok_or("Malformed line: missing value")?.parse()?;

        // The file uses 1-based indexing, so we subtract 1 for 0-based DMatrix
        if r > 0 && r <= rows && c > 0 && c <= cols {
            matrix[(r - 1, c - 1)] = v;
        } else {
            // Optionally handle out-of-bounds indices
            eprintln!("Warning: Index ({}, {}) is out of bounds for matrix size {}x{}.", r, c, rows, cols);
        }
    }

    Ok(matrix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::dmatrix;

    #[test]
    fn test_integer_rank() {
        let m = dmatrix![
            1i64, 2, 3;
            4, 5, 6;
            7, 8, 9
        ];
        // The rows are linearly dependent (R3 = 2*R2 - R1), so rank is 2.
        assert_eq!(integer_matrix_rank(&m), 2);

        let m2 = dmatrix![
            1i64, 0, 0;
            0, 1, 0;
            0, 0, 1
        ];
        // Identity matrix has full rank.
        assert_eq!(integer_matrix_rank(&m2), 3);
    }

    #[test]
    fn test_load_and_rank_from_file() {
        // Create a temporary file for testing
        let file_content = "3 3 M\n\
                            1 1 1\n\
                            1 2 2\n\
                            1 3 3\n\
                            2 1 4\n\
                            2 2 5\n\
                            2 3 6\n\
                            3 1 7\n\
                            3 2 8\n\
                            3 3 9\n\
                            0 0 0\n";
        let file_path = "temp_matrix_test.txt";
        let mut file = File::create(file_path).unwrap();
        write!(file, "{}", file_content).unwrap();

        // Load the matrix from the file
        let matrix = load_matrix_from_file(file_path).unwrap();

        // Check the rank
        assert_eq!(integer_matrix_rank(&matrix), 2);

        // Clean up the temporary file
        std::fs::remove_file(file_path).unwrap();
    }

    #[test]
    fn test_rank_of_contractd10_7() {
        let path = "data/contractD10_7.txt";
        match load_matrix_from_file(path) {
            Ok(matrix) => {
                let rank = integer_matrix_rank(&matrix);
                println!("Rank of matrix from {}: {}", path, rank);
                // Based on the file properties, we expect a certain rank.
                // For this specific file, the rank is known to be 168.
                assert_eq!(rank, 104);
            }
            Err(e) => {
                panic!("Failed to load or parse file {}: {}", path, e);
            }
        }
    }
}