
use crate::{modular_linalg::{lsp_decomposition, matrix_inverse}};
use crate::{poly_mat_mul::{poly_mat_mul_red_adaptive}};
use nalgebra::DMatrix;
use rayon::iter::PanicFuse;
use std::{io::Write, vec};
use crate::modular_linalg::{modular_determinant};
use std::cmp::min;

type Matrix<T> = DMatrix<T>;


/*
Inputs: 
- g: input polynomial matrix
- prime: we compute everything modulo p

Output: 
- mat: sigma-basis m[:][:][0] + m[:][:][1]*x + m[:][:][2]*x^2 + ...
    for a polynomial-matrix construced from the matrix sequence seq such that it encodes the rank of the original matrix A
    m = poly_mat.len()
    n = poly_mat[0].len
- delta: encodes "degrees" of the rows of the sigma-basis (?)
*/
pub fn pm_basis(g : &Vec<Vec<Vec<u64>>>, d: usize, delta : &Vec<u64>, prime : u64, progress : &mut ProgressData) -> (Vec<Vec<Vec<u64>>>, Vec<u64>) {

    let n = g.len();

    if d == 0 {
        (unit_mat(n), delta.clone())
    } 
    else if d == 1 as usize {
        progress.progress_tick();
        basis(g, delta, prime)
        //m_basis(g, d, delta, prime, progress)

    } else {
        let d_ = d / 2; // d'
        let d__ = d - d_; // d''
        assert!(d_ >= 1 && d__>=1);

        // M', delta' = BlockSigmaBasis(G, d')
        let (mat_, delta_) = pm_basis(g, d_, delta, prime, progress);

        // G' = x^(-d') M * G  mod x^(d'')
        let mut g_ = poly_mat_mul_red_adaptive(&mat_, &g, prime, 0, d);
        shift_trunc_in(&mut g_, d_, d__);

        // M'', delta'' = BlockSigmaBasis(G', d'')
        let (mat__, delta__) = pm_basis(&g_, d__, &delta_, prime, progress);

        // M = M'' * M'
        (poly_mat_mul_red_adaptive(&mat__ ,&mat_, prime, 0, mat_[0][0].len()), delta__)

    }
}

pub fn process_input_sequence(
    seq: &Vec<Vec<u32>>
) -> (Vec<Vec<Vec<u64>>>, usize, usize) {

    // find dimension (num_v) of the elements of the Krylov-sequence using the condition: num_v * (num_v + 1) / 2 == seq[0].len()
    let num_entries = seq.len(); // number of integer entries per Krylov-sequence element
    let seq_len = seq[0].len(); // length of the Krylov-sequence
    let mut num_v=0; // dimension of 
    for i in 0..=num_entries {
        if i*(i+1)/2 == num_entries {
            num_v = i;
        }
    }
    assert!(num_v*(num_v+1)/2 == num_entries, "number of integer entries does not match square matrix size");


    // compute largest d for the given sequence length
    // the sequence length has already been chosen minimally with some buffer

    // prepare input data. Also add a unit matrix of size nxn below the matrix
    let mut g = vec![vec![vec![0; seq_len]; num_v]; 2*num_v];
    let mut ii = 0;
    for i in 0..num_v {
        for j in i..num_v {
            for k in 0..seq_len {
                g[i][j][k] = seq[ii][k].into();
                g[j][i][k] = g[i][j][k];
            }
            ii += 1;
        }
    }
    for i in 0..num_v{
        g[num_v+i][i][0] = 1;
    }

    (g, num_v, seq_len)

}





pub fn check_output(basis : &Vec<Vec<Vec<u64>>>, min_mat_gen : &Vec<DMatrix<u64>>, g: &Vec<Vec<Vec<u64>>>, delta : &Vec<u64>, p:u64) {
    // checks if the computed order-basis satisfies theoretical guarantees
    // extracts the corresponding minimal matrix generator
    // checks if this minimal matrix generator satisfies theoretical guarantees


    let n = basis.len();
    assert_eq!(n, basis[0].len(), "Matrix of basis vectors must be square");
    let seq_len = basis[0][0].len();
    assert!(n % 2 == 0, "Expected an even matrix size (2m x 2m) for s-row-degree split");
    let m = n / 2;

    // check that the entries of delta correspond to the s-row-degree of the corresponding rows
    let s_row_degs = compute_and_check_s_row_degs(basis, delta, p);
    println!("entries of delta correspond to the s-row-degrees ✓");

    // check the s-row-reducedness of the order-basis
    check_s_row_reducedness(basis, &s_row_degs, p);

    // check that the first m rows have minimal s-row-degree
    assert!(
        delta.windows(2).all(|w| w[0] <= w[1]),
        "delta must be non-decreasing (increasingly ordered)"
    );
    println!("first m rows have minimal s-row-degree ✓");

    // Check that the heads of the m rows with minimal s-row-degree are nonzero
    for i in 0..m {
        let has_nonzero_head = (0..m).any(|j| basis[i][j][0] % p != 0);
        assert!(
            has_nonzero_head,
            "row {} has zero head in first m columns at degree 0",
            i
        );
    }
    println!("heads of first m rows are nonzero ✓");

    // check the column-reducedness of the extracted minimal matrix generator
    check_column_reducedness(&min_mat_gen, p);

    // check the order-basis property, i.e. that it eliminates the sequence for the full sequence with NTT
    check_order_basis_eliminates_sequence(basis, g, p);

    // check the order-basis property, i.e. that it eliminates the sequence without NTT up to order 1000
    check_order_basis_eliminates_sequence_no_ntt(basis, g, p, 2000);

    // check that the minimal matrix generator, generates the matrix sequence
    if !check_generator_list(&min_mat_gen, &g, p) {
        panic!("minimal matrix generator does not generate the matrix sequence");
    }
    println!("minimal matrix generator generates the matrix sequence ✓");

}



/// Computes the s-row-degrees for all rows of `basis`, where the shift vector is
/// s = (0, …, 0, 1, …, 1) with m zeros followed by m ones (n = 2m).
/// Also asserts that the provided `delta` vector matches the computed degrees.
/// Returns the computed s-row-degrees as `Vec<usize>`.
pub fn compute_and_check_s_row_degs(basis: &Vec<Vec<Vec<u64>>>, delta: &Vec<u64>, p: u64) -> Vec<usize> {
    let n = basis.len();
    assert_eq!(n, basis[0].len(), "Matrix of basis vectors must be square");
    let seq_len = basis[0][0].len();
    assert_eq!(delta.len(), n, "delta must have one entry per basis row");
    assert!(n % 2 == 0, "Expected an even matrix size (2m x 2m) for s-row-degree split");
    let m = n / 2;

    let mut s_row_degs = vec![0usize; n];

    for i in 0..n {
        let mut left_max_k: usize = 0;
        let mut right_max_k: usize = 0;
        let mut left_has_nonzero = false;
        let mut right_has_nonzero = false;

        for j in 0..m {
            for k in 0..seq_len {
                if basis[i][j][k] % p != 0 {
                    left_has_nonzero = true;
                    if k > left_max_k {
                        left_max_k = k;
                    }
                }
            }
        }
        for j in m..(2 * m) {
            for k in 0..seq_len {
                if basis[i][j][k] % p != 0 {
                    right_has_nonzero = true;
                    if k > right_max_k {
                        right_max_k = k;
                    }
                }
            }
        }
        // s-row-degree = max(deg of left entries, deg of right entries + 1)
        let left_degree = if left_has_nonzero { left_max_k } else { 0 };
        let right_degree = if right_has_nonzero { right_max_k + 1 } else { 0 };
        let s_row_degree = left_degree.max(right_degree);
        s_row_degs[i] = s_row_degree;

        assert_eq!(
            delta[i] as usize,
            s_row_degree,
            "delta mismatch in row {}: delta[i] = {}, computed s-row-degree = {}",
            i,
            delta[i],
            s_row_degree
        );
    }

    s_row_degs
}

/// Checks the order-basis property without NTT, up to the first `max_check` coefficient layers.
/// Uses a plain O(n²) schoolbook polynomial multiply — no external crates, no NTT — so it
/// is a fully independent cross-check of the NTT-based `check_order_basis_eliminates_sequence`.
/// Asserts that every coefficient in layers 0..check_up_to of `basis * g` is zero mod `p`.
pub fn check_order_basis_eliminates_sequence_no_ntt(
    basis: &Vec<Vec<Vec<u64>>>,
    g: &Vec<Vec<Vec<u64>>>,
    p: u64,
    max_check: usize,
) {
    let basis_rows = basis.len();
    let inner     = basis[0].len(); // == g.len()
    let g_cols    = g[0].len();
    let basis_len = basis[0][0].len();
    let seq_len   = g[0][0].len();
    assert_eq!(inner, g.len(), "basis columns must equal g rows");

    let check_up_to = seq_len.min(max_check);

    // Schoolbook polynomial matrix multiply, accumulating only coefficients 0..check_up_to.
    let mut failed = false;
    'outer: for i in 0..basis_rows {
        for j in 0..g_cols {
            // Accumulate the (i,j) entry of the product into a small buffer.
            let mut entry = vec![0u64; check_up_to];
            for r in 0..inner {
                let a_poly = &basis[i][r];  // length basis_len
                let b_poly = &g[r][j];      // length seq_len
                // Plain schoolbook convolution, only for output indices < check_up_to.
                for ka in 0..basis_len {
                    if a_poly[ka] == 0 { continue; }
                    let a_coeff = a_poly[ka] % p;
                    let kb_max = (check_up_to - ka.min(check_up_to)).min(seq_len);
                    for kb in 0..kb_max {
                        // output index = ka + kb
                        entry[ka + kb] = (entry[ka + kb] + a_coeff * (b_poly[kb] % p)) % p;
                    }
                }
            }
            // Check all accumulated coefficients.
            for k in 0..check_up_to {
                if entry[k] != 0 {
                    println!(
                        "ERROR: order-basis (no-NTT check) does not eliminate sequence: \
                         (basis*g)[{}][{}][{}] = {} ≠ 0 mod {}",
                        i, j, k, entry[k], p
                    );
                    failed = true;
                    break 'outer;
                }
            }
        }
    }
    if failed {
        println!("by the results in the Skipness-Masters-Thesis this is impossible if the code was correct");
        panic!("order-basis does not eliminate the sequence (no-NTT check)");
    }
    println!(
        "order-basis eliminates the sequence without NTT (checked {} coefficient layers of a {}x{} product matrix) ✓",
        check_up_to, basis_rows, g_cols
    );
}

/// Checks the order-basis property: `basis * g ≡ 0 mod x^d` where `d = g[0][0].len()`.
/// Concretely computes the full product via NTT and asserts every coefficient is zero mod `p`.
pub fn check_order_basis_eliminates_sequence(
    basis: &Vec<Vec<Vec<u64>>>,
    g: &Vec<Vec<Vec<u64>>>,
    p: u64,
) {
    let seq_len = g[0][0].len();
    // product = basis * g, keeping coefficients 0..seq_len
    let product = poly_mat_mul_red_adaptive(basis, g, p, 0, seq_len);

    let out_rows = product.len();
    let out_cols = product[0].len();
    let out_len  = product[0][0].len();

    // Every coefficient of every entry must be zero mod p.
    // We can check up to min(out_len, seq_len) coefficients; a proper order basis
    // guarantees the first seq_len coefficients of (basis * g) are zero.
    let check_len = out_len.min(seq_len);
    let mut failed = false;
    'outer: for i in 0..out_rows {
        for j in 0..out_cols {
            for k in 0..check_len {
                if product[i][j][k] % p != 0 {
                    println!(
                        "ERROR: order-basis does not eliminate sequence: \
                         (basis*g)[{}][{}][{}] = {} ≠ 0 mod {}",
                        i, j, k, product[i][j][k], p
                    );
                    failed = true;
                    break 'outer;
                }
            }
        }
    }
    if failed {
        println!("by the results in the Skipness-Masters-Thesis this is impossible if the code was correct");
        panic!("order-basis does not eliminate the sequence");
    }
    println!(
        "order-basis eliminates the sequence (checked {} coefficient layers of a {}x{} product matrix) ✓",
        check_len, out_rows, out_cols
    );
}

/// Checks that `basis` is s-row-reduced for shift s = (0,…,0, 1,…,1) (m zeros, m ones).
/// This is done by constructing the leading s-row coefficient matrix and verifying
/// that its determinant is nonzero mod `p`.
///
/// For row i with s-row-degree d_i the leading coefficient row is:
///   - left  block (j in 0..m):    coefficient of x^{d_i}   in basis[i][j]
///   - right block (j in m..2m):   coefficient of x^{d_i-1} in basis[i][j]  (shift = 1)
pub fn check_s_row_reducedness(basis: &Vec<Vec<Vec<u64>>>, s_row_degs: &Vec<usize>, p: u64) {
    let n = basis.len();
    assert_eq!(n, basis[0].len(), "Matrix of basis vectors must be square");
    let seq_len = basis[0][0].len();
    assert!(n % 2 == 0, "Expected an even matrix size (2m x 2m) for s-row-degree split");
    let m = n / 2;
    assert_eq!(s_row_degs.len(), n, "s_row_degs must have one entry per basis row");

    let mut leading_mat = DMatrix::<u64>::zeros(n, n);

    for i in 0..n {
        let d = s_row_degs[i];

        // Left block: take the coefficient of x^d.
        // If d >= seq_len the entries are implicitly 0 (already initialised).
        if d < seq_len {
            for j in 0..m {
                leading_mat[(i, j)] = basis[i][j][d] % p;
            }
        }

        // Right block (shift = 1): take the coefficient of x^{d-1}.
        // If d == 0 the contributions are 0 (already initialised).
        if d > 0 {
            let d_right = d - 1; // guaranteed < seq_len because right_max_k <= seq_len-1
            for j in m..(2 * m) {
                leading_mat[(i, j)] = basis[i][j][d_right] % p;
            }
        }
    }

    let det = modular_determinant(&leading_mat, p);
    if det != 0 {
        println!("order-basis is s-row-reduced ✓");
    } else {
        println!("ERROR: order-basis is not s-row-reduced");
        println!("by the results in the Skipness-Masters-Thesis this is impossible if the code was correct");
        println!("Leading s-row coefficient matrix:");
        println!("{}", leading_mat);
        panic!("order-basis is not s-row-reduced");
    }
}

pub fn check_column_reducedness(poly: &Vec<Matrix<u64>>, p: u64) {
    if poly.is_empty() {
        panic!("recieved empty matrix generator");
    }

    let nrows = poly[0].nrows();
    let ncols = poly[0].ncols();
    let mut leading_col_coeff_matrix = Matrix::<u64>::zeros(nrows, ncols);

    // 1. For each column j, find the maximal degree among all entries in that column.
    let mut col_degrees = Vec::with_capacity(ncols);
    for j in 0..ncols {
        let mut col_deg = 0;
        for i in 0..nrows {
            // degree of entry (i,j) is highest d with nonzero coefficient
            let mut entry_deg = 0;
            for d in (0..poly.len()).rev() {
                if poly[d][(i, j)] % p != 0 {
                    entry_deg = d;
                    break;
                }
            }
            if entry_deg > col_deg {
                col_deg = entry_deg;
            }
        }
        col_degrees.push(col_deg);
    }

    // 2. Construct the leading column coefficient matrix.
    for j in 0..ncols {
        let col_deg_j = col_degrees[j];
        let coeff_matrix_for_col = &poly[col_deg_j];
        for i in 0..nrows {
            leading_col_coeff_matrix[(i, j)] = coeff_matrix_for_col[(i, j)];
        }
    }

    let det_l_col_coeff = modular_determinant(&leading_col_coeff_matrix, p);
    if det_l_col_coeff != 0 {
        println!("minimal matrix generator is column-reduced ✓");
    } else {
        println!("ERROR: minimal matrix generator is not column-reduced");
        println!("by the results in the Skipness-Masters-Thesis this is impossible if the code was correct");
        println!("Leading Column Coefficient Matrix [P]_c:");
        println!("{}", leading_col_coeff_matrix);
        panic!("minimal matrix generator is not column-reduced")
    }
}



pub fn order_basis_to_generator_matrixlist(
    basis : &Vec<Vec<Vec<u64>>>,
    delta : &Vec<u64>,
) -> Vec<DMatrix<u64>> {
    // extract reversed basis for original sequence, composed of the upper left block (I hope)
    let n = basis.len();
    assert_eq!(n, basis[0].len(), "Matrix of basis vectors must be square");
    let seq_len = basis[0][0].len();
    let m = n/2;
    let mut basisrev = vec![vec![vec![0; seq_len]; m]; m];
    let mut maxdel = 0;
    for i in 0..m {
        let del = delta[i] as usize;
        if del > maxdel {
            maxdel = del;
        }
        for j in 0..m {
            for k in 0..=del {
                basisrev[i][j][k] = basis[i][j][del-k];
            }
        }
    }

    // Note that we transpose to get the minimal matrix generator as defined in the Skipness-Thesis
    let mut min_mat_gen = vec![DMatrix::zeros(m,m); maxdel+1];
    let mut maxdeg = 0;
    for i in 0..m {
        for j in 0..m {
            for k in 0..=maxdel {
                min_mat_gen[k][(j,i)] = basisrev[i][j][k];
                if basisrev[j][i][k] != 0 && k> maxdeg {
                    maxdeg = k;
                }
            }
        }
    }
    min_mat_gen.resize(maxdeg+1, DMatrix::zeros(m,m));
    min_mat_gen
}


pub fn pm_basis_to_matrixlist(
    basis : &Vec<Vec<Vec<u64>>>,
    delta : &Vec<u64>,
) -> Vec<DMatrix<u64>> {
    // extract reversed basis for original sequence, composed of the upper left block (I hope)
    let n = basis.len();
    assert_eq!(n, basis[0].len(), "Matrix of basis vectors must be square");
    let seq_len = basis[0][0].len();
    let m = n;
    let mut basisrev = vec![vec![vec![0; seq_len]; m]; m];
    let mut maxdel = 0;
    for i in 0..m {
        let del = delta[i] as usize;
        if del > maxdel {
            maxdel = del;
        }
        for j in 0..m {
            for k in 0..=del {
                basisrev[i][j][k] = basis[i][j][del-k];
            }
        }
    }


    let mut min_mat_gen = vec![DMatrix::zeros(m,m); maxdel+1];
    let mut maxdeg = 0;
    for i in 0..m {
        for j in 0..m {
            for k in 0..=maxdel {
                min_mat_gen[k][(i,j)] = basisrev[i][j][k];
                if basisrev[i][j][k] != 0 && k> maxdeg {
                    maxdeg = k;
                }
            }
        }
    }
    min_mat_gen.resize(maxdeg+1, DMatrix::zeros(m,m));
    min_mat_gen
}

pub fn save_generator_list(
    basis : &Vec<Vec<Vec<u64>>>,
    delta : &Vec<u64>,
    filepath : &str
) {
    // extract reversed basis for original sequence
    let min_mat_gen = order_basis_to_generator_matrixlist(basis, delta);    

    // save to file. Every line of the file is one matrix in the sequence.
    // Every matrix is stored row-wise, i.e., first row 0, then row 1, etc, with all entries separated by spaces.
    let mut file = std::fs::File::create(filepath).expect("Failed to create file.");
    let m = min_mat_gen[0].nrows();
    for k in 0..min_mat_gen.len() {
        for i in 0..m {
            for j in 0..m {
                 // Note: since the min_mat_gen computation was transposed, we again transpose when writing to keep it compatible downstream
                write!(file, "{} ", min_mat_gen[k][(j,i)]).expect("Failed to write to file.");
            }
        }
        writeln!(file).expect("Failed to write to file.");
    }
}

pub fn seq_to_dmatrix_list(
    sequence : &Vec<Vec<Vec<u64>>>,
    halfsize: bool,
) -> Vec<DMatrix<u64>> {
    let m = if halfsize { sequence.len() / 2 } else { sequence.len() };
    let n = sequence[0].len();
    let seq_len = sequence[0][0].len();
    let mut seq_dmats = Vec::with_capacity(seq_len);
    for k in 0..seq_len {
        let mut mat = DMatrix::zeros(m,n);
        for i in 0..m {
            for j in 0..n {
                mat[(i,j)] = sequence[i][j][k];
            }
        }
        seq_dmats.push(mat);
    }
    seq_dmats
}

pub fn check_pmbasis_for_saving_generators(
    basis : &Vec<Vec<Vec<u64>>>,
    delta : &Vec<u64>,
    sequence : &Vec<Vec<Vec<u64>>>,
    p : u64,
) -> bool {
    let mut B = seq_to_dmatrix_list(basis,true);
    let S = seq_to_dmatrix_list(sequence,false);

    // truncate zero entries from B
    while let Some(last) = B.last() {
        if last.iter().all(|&x| x == 0) {
            B.pop();
        } else {
            break;
        }
    }

    let Blen = B.len();
    let max_offset = sequence[0][0].len() - Blen;
    let m = B[0].nrows();
    let n = S[0].ncols();
    println!("Checking pm-basis ... Basis size: {} matrices of size {} x {}, Sequence size: {} matrices of size {} x {}", Blen, B[0].nrows(), B[0].ncols(), S.len(), S[0].nrows(), S[0].ncols());
    // let mm = B[0].ncols();
    for offset in 0..=max_offset {
        let mut accu = DMatrix::zeros(m,n);
        for (k, ge) in B.iter().enumerate() {
            accu = accu + &(ge * &S[offset + Blen - 1 - k]);
            for i in 0..m {
                for j in 0..n {
                    accu[(i,j)] = accu[(i,j)] % p;
                }
            }
        }
        if !accu.iter().all(|&x| x == 0) {
            println!("Basis check failed at offset {} for prime {}", offset, p);
            println!("Resulting matrix: \n{}", accu);
            return false;
        }
    }
    true
}

pub fn check_generator_list(min_mat_gen : &Vec<DMatrix<u64>>, sequence : &Vec<Vec<Vec<u64>>>, p : u64) -> bool {
    // check whether min_mat_gen are actually a generator for the sequence provided.
    // min_mat_gen[k] is the k-th coefficient matrix of the minimal matrix generator P(x),
    // stored in the convention used by order_basis_to_generator_matrixlist.  
    // The generator condition is therefore sum_k  S_{j+k} * min_mat_gen[k]  =  0   for all j >= 0
    //println!("Sequence size: {} x {} x {}", sequence.len(), sequence[0].len(), sequence[0][0].len());
    //println!("Generator list size: {} matrices of size {} x {}", min_mat_gen.len(), min_mat_gen[0].nrows(), min_mat_gen[0].ncols());
    let n = min_mat_gen[0].nrows();
    assert_eq!(n, min_mat_gen[0].ncols(), "Generator matrices must be square");

    let seq_matrices = seq_to_dmatrix_list(sequence, true);
    let max_offset = sequence[0][0].len() - min_mat_gen.len();
    for offset in 1..=min(max_offset,100) {
        let mut accu = DMatrix::zeros(n, n);
        for (k, ge) in min_mat_gen.iter().enumerate() {
            accu = accu + &(&seq_matrices[offset + k] * ge);
            for i in 0..n {
                for j in 0..n {
                    accu[(i, j)] = accu[(i, j)] % p;
                }
            }
        }
        if !accu.iter().all(|&x| x == 0) {
            println!("Generator check failed at offset {} for prime {}", offset, p);
            println!("Resulting matrix: \n{}", accu);
            return false;
        }
    }
    true
}


pub struct ProgressData {
    total : usize,
    current : usize,
    start_time : std::time::Instant,
}
impl ProgressData {
    pub fn new(total : usize) -> Self {
        ProgressData {
            total,
            current : 0,
            start_time : std::time::Instant::now(),
        }
    }
    #[inline(always)]
    fn progress_tick(&mut self) {
        self.current += 1;
        if self.current % 100 == 0 {
            let elapsed_time = self.start_time.elapsed();
            let percent = (self.current as f64 / self.total as f64) * 100.0;
            print!("\rSigma basis progress: {:.2}% ({} of {}), Time elapsed: {:?}    ", percent, self.current, self.total, elapsed_time);
            std::io::stdout().flush().unwrap();
        }
    }
}



// creates unit (polynomial) matrix
pub fn unit_mat(n : usize) -> Vec<Vec<Vec<u64>>> {
    let mut mat = vec![vec![vec![0]; n]; n];
    for i in 0..n {
        mat[i][i][0] = 1;
    }
    mat
}


/*
Input: matrix-polynomial M = mat[:][:][0] + mat[:][:][1]*x^1 + mat[:][:][2]*x^2 ...
Output: ( x^(-shiftd) * M ) mod x^truncd

Example: 
shiftd = 1
tuncd = 2
1 + 2x + 3x^2 + 4x^3 --> 2 + 3x 
*/
pub fn shift_trunc_in(mat : &mut Vec<Vec<Vec<u64>>>, shiftd: usize, truncd:usize) {
    let m = mat.len();
    let n = mat[0].len();
    for i in 0..m {
        for j in 0..n {
            for k in 0..truncd {
                mat[i][j][k] = mat[i][j][k+shiftd];
            }
            mat[i][j].resize(truncd, 0);
        }
    } 
}



pub fn basis(g : &Vec<Vec<Vec<u64>>>, delta : &Vec<u64>, prime : u64) -> (Vec<Vec<Vec<u64>>>, Vec<u64>) {
    //println!("running basis -----");
    let m = g.len();
    assert!(m>0, "Must have #rows > 0");
    let n = g[0].len();
    assert!(m>=n, "Must have #rows >= #cols");
    let mut delta = delta.clone(); 


    // sort delta in descending order and remember the permutation
    let mut perm = (0..m).collect::<Vec<_>>();
    //perm.sort_by(|&a, &b| delta[a].cmp(&delta[b]).reverse());
    //delta.sort_by(|a, b| b.cmp(a));
    perm.sort_by(|&a, &b| delta[a].cmp(&delta[b]));
    delta.sort_by(|a, b| a.cmp(b));
    //println!("{:?}", perm);
    //println!("{:?}", delta);

    let mut pi_m = DMatrix::zeros(m, m);
    for i in 0..m {
        pi_m[(i, perm[i])] = 1;
    }
    // let mut Gk_inv = pi_m.clone();
    // Gk_inv = Gk_inv.try_inverse().unwrap();

    // delta.sort_by(|a, b| b.cmp(a));

    // let Delta0 = Gk_inv * M * (G[k-1].clone());
    let mut delta_matrix = DMatrix::from_fn(m,n,|i,j| g[i][j][0]);
    delta_matrix = &pi_m * &delta_matrix;
    let mut delta_aug = DMatrix::zeros(m,m);
    for i in 0..m {
        for j in 0..n {
            delta_aug[(i,j)] = delta_matrix[(i,j)];
        }
    }

    //println!("{:?}", delta_matrix);
    //println!("{:?}", delta_aug);
    
    let (l,s,_p) = lsp_decomposition(&delta_aug, prime);
    let linv = matrix_inverse(&l, prime);

    // D = D2 + x Dx
    let mut d1 = DMatrix::zeros(m, m); 
    let mut dx = DMatrix::zeros(m, m); 
    for i in 0..m {
        if s.row(i).iter().all(|&x| x == 0) {
            d1[(i,i)]=1;
        } else {
            dx[(i,i)]=1;
        }
    }
    
    let m1 = &d1 * &linv * &pi_m;
    let mx = &dx * &linv * &pi_m;

    // fill output again in vects
    let mut ret = vec![vec![vec![0; 2]; m]; m];
    for i in 0..m {
        for j in 0..m {
            ret[i][j][0] = m1[(i,j)];
            ret[i][j][1] = mx[(i,j)];
        }
    }


    for i in 0..m {
        // delta[i] += Dx[(i,i)] as i128;
        //delta[i] -= if dx[(i,i)] == 1 { 1 } else { 0 };
        delta[i] += if dx[(i,i)] == 1 { 1 } else { 0 };
    }


    (ret, delta)
}



// orders the values of delta and computes the distance between the smaller half and the bigger half
pub fn analyze_delta(delta : &Vec<u64>) -> (u64, u64){

    // sort delta in ascending order
    let mut delta = delta.clone();
    delta.sort_by(|&a, &b| a.cmp(&b));

    // compute distance between blocks
    let len = delta.len();
    assert!(len % 2 == 0);
    assert!(delta[len/2] >= delta[len/2 - 1]);
    let dist = delta[len/2] - delta[len/2 - 1];
    let rank_lower_bound = delta.iter().take(len / 2).sum();
    (dist, rank_lower_bound)
}


