mod wdm_files;
mod sigma_basis;
mod poly_mat_mul;
mod ntt;
mod modular_linalg;
mod integer_matrix_rank;

use core::panic;
use clap::{Arg, Command};
use wdm_files::{load_wdm_file_sym};
use sigma_basis::{save_generator_list, check_generator_list, order_basis_to_generator_matrixlist, check_pmbasis_for_saving_generators};
use sigma_basis::{check_output, process_input_sequence, unit_mat, ProgressData, shift_trunc_in, analyze_delta, pm_basis};
use poly_mat_mul::is_prime_valid_ntt;
use std::thread;
use std::time::{Duration};
use std::path::Path;
use crate::{poly_mat_mul::{poly_mat_mul_red_adaptive}};
use std::{vec, fs::File, io::Write};
use std::cmp::min;
use integer_matrix_rank::{load_matrix_from_file, integer_matrix_rank};

const PM_BASIS_STOPPING_THRESHOLD: u32 = 10;

fn main() {
    
    // Parse command line arguments.
    let matches = Command::new("Wiedemann sequence and rank computation")
        .version("1.0")
        .author("Thomas Willwacher")
        .about("Processes sparse matrices in SMS format")
        .arg(
            Arg::new("filename")
                .help("The WDM file containing the computed Krylov-Sequence")
                .required(true)
                .index(1),
        )
        .arg(
            Arg::new("generator")
            .short('g')
            .long("generator")
            .help("Save the generator matrices to file.")
            .action(clap::ArgAction::SetTrue)
        )
        .arg(
            Arg::new("num_threads")
                .short('t')
                .long("threads")
                .help("Size of shared threadpool to use (excluding the worker threads)")
                .value_parser(clap::value_parser!(usize))
                .value_name("NUM")
                .default_value("4"),
        )
        .get_matches();
    

    let filename = matches.get_one::<String>("filename").expect("Filename is required");
    let wdm_filepath = filename.to_string();
    let generator_output_enabled = matches.get_flag("generator");
    let num_threads: usize = *matches.get_one::<usize>("num_threads").expect("Invalid number of threads");
    
    // set up global thread pool for rayon
    if num_threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build_global()
            .expect("Failed to create thread pool");
    }

    // intial read of the file ---

    // wait until a wdm file exists
    println!("waiting for file to be created: {} ...", wdm_filepath);
    while ! Path::new(&wdm_filepath).exists() {
        thread::sleep(Duration::from_millis(1000))
    }

    // initialize data which then gets overwritten with the actual data from the wdm file

    // preconditioners for the matrix
    let mut row_precond: Vec<u32> = vec![];
    let mut col_precond: Vec<u32> = vec![];
    // the initial vector A^kv_0
    let mut v: Vec<Vec<u32>> = vec![];
    // the current vector A^kv_0
    let mut curv: Vec<Vec<u32>> = vec![];
    // the sequence of dot products
    let mut seq: Vec<Vec<u32>> = vec![];


    println!("Loading state from file {}...", &wdm_filepath);
    // remember file size to check later if new data has been written to the file
    let mut last_file_size = std::fs::metadata(&wdm_filepath).expect("Failed to read file metadata").len();
    let (prime, m, n, num_v) = load_wdm_file_sym(&wdm_filepath, &mut row_precond, &mut col_precond, &mut v, &mut curv, &mut seq).unwrap();

    // We skip the first sequence element of every sequence in seq
    for s in seq.iter_mut() {
        if !s.is_empty() {
            s.remove(0);
        } else {
            panic!("Sequence is empty, we expect at least one element in sequence.");
        }
    }
    

    println!("File data: prime {}, matrix size {}x{}, num_v {}.", prime, m, n, num_v);

    println!("Loaded state from file {} with {} entries. ", &wdm_filepath, seq[0].len());


    // check if prime is valid for NTT
    let prime = prime as u64;
    //let min_dim = min(m, n) as f32;
    let max_nlen = (2 * min(m, n)) / num_v + 40;
    //max_nlen = 2 * min(cooA.numRows, cooA.numCols)/num_v + 10; 
    //let max_nlen = (2.0 * min_dim/(num_v as f32) + 50.0).floor() as usize;
    if is_prime_valid_ntt::<u64>(prime, max_nlen, num_v) {
        println!("Prime number {} is valid for NTT, no overflows expected.", prime);
    }
    else {
        panic!("Prime number {} is not valid for NTT, overflows may occur.", prime);
    }


    //let mut delta: Vec<u64> = vec![0; 2*num_v];
    let mut delta: Vec<u64> = (std::iter::repeat(0).take(num_v)).chain(std::iter::repeat(1).take(num_v)).collect();
    let mut mat = unit_mat(2*num_v);
    let mut progress = ProgressData::new(max_nlen);

    let mut d_prev: usize = 0;
    let mut is_first_iteration: bool = true;
    //let mut input_sequence : Vec<Vec<Vec<u64>>> = vec![];
    let mut delta_spread: u64 = 0;
    let mut rank_lower_bound: u64 = 0;
    let mut g = Vec::new();
    let mut _num_v : usize;
    let mut d : usize;


    while delta_spread < PM_BASIS_STOPPING_THRESHOLD.into() && rank_lower_bound <= min(m, n) as u64 && d_prev < max_nlen{

        if ! is_first_iteration {
            
            println!("Actively checking for new data from file {}...", &wdm_filepath);
            while seq.is_empty() || seq[0].len() <= d_prev {
                let sleeptime = 2000; 
                thread::sleep(Duration::from_millis(sleeptime));

                // check if file size has changed, if so reload the file, otherwise keep waiting
                let current_file_size = std::fs::metadata(&wdm_filepath).expect("Failed to read file metadata").len();
                if current_file_size != last_file_size {
                    println!("Detected change in file size: {} -> {}. Reloading file...", last_file_size, current_file_size);
                    last_file_size = current_file_size;
                    let (_prime, _m, _n, _num_v) = load_wdm_file_sym(&wdm_filepath, &mut row_precond, &mut col_precond, &mut v, &mut curv, &mut seq).unwrap();
                    // We skip the first sequence element again...
                    for s in seq.iter_mut() {
                        if !s.is_empty() {
                            s.remove(0);
                        } else {
                            panic!("Sequence is empty, we expect at least one element in sequence.");
                        }
                    }
                }
            }
            println!("recived new data from file {} !", &wdm_filepath);
        }
        
        (g, _num_v, d) = process_input_sequence(&seq);
        //input_sequence = g.clone(); // store for possible later use
        seq = Vec::new(); // free the memory of seq
        
        assert!(d >= d_prev);
        let d_new = d - d_prev;

        // BlockSigmaBasis-step for d'=d_prev and d''=d_new
        let mut g_ = poly_mat_mul_red_adaptive(&mat, &g, prime.into(), 0, d_prev+d_new);
                
        shift_trunc_in(&mut g_, d_prev, d_new);

        let (mat_, new_delta) = pm_basis(&g_, d_new, &delta, prime.into(), &mut progress);
        delta = new_delta;

        (delta_spread, rank_lower_bound) = analyze_delta(&delta);

        mat = poly_mat_mul_red_adaptive(&mat_, &mat, prime.into(), 0, mat[0][0].len());

        if is_first_iteration {is_first_iteration = false;}
        d_prev += d_new;

        //println!("delta={:?}, delta_spread={}", delta, delta_spread);
        
    }

    println!("\nCOMPUTATION FINISHED {}", "-".repeat(50));

    // Signal the Cuda process to terminate by creating a .stop file.
    let stop_filepath = format!("{}.stop", wdm_filepath);
    println!("Signaling Cuda process to stop by creating file: {}", stop_filepath);
    File::create(&stop_filepath).expect("Failed to create stop signal file.");

    if delta_spread >= PM_BASIS_STOPPING_THRESHOLD.into() {
        println!("Stop condition met:  delta={:?}, delta_spread={}", delta, delta_spread);
        println!("\x1b[1;32mFinal rank-lower-bound estimate: {}\x1b[0m", rank_lower_bound);
        
    } else if rank_lower_bound > min(m, n) as u64 {
        println!("ERROR: rank-lower-bound estimate is larger than the matrix dimensions");
        println!("rank_lower_bound={}, m={}, n={}", rank_lower_bound, m, n);
        println!("By the results in the Skipness-Masters-Thesis this is impossible if the code was correct,
        the error is probably due to some overflow in the sequence computation or polynomial matrix multiplications using NTT.");
        println!("Try rerunning the code (cuda and rust) using a signifianctly smaller prime to prevent overflows.");
        std::process::exit(1);

    } else if d_prev <= max_nlen {
        println!("ERROR: computed sequence length was not sufficient");
        std::process::exit(1);

    } else {
        println!("UNKNOWN ERROR");
        std::process::exit(1);
    }
    
    println!("running final checks that everything was computed correctly:");

    // check theoretically guarantueed properties of the computed order basis
    let min_mat_gen = order_basis_to_generator_matrixlist(&mat, &delta);

    check_output(&mat, &min_mat_gen, &g, &delta, prime);

    // Construct the result filename and write the rank to it.
    let result_filepath = wdm_filepath.replace(".wdm", "_result.txt");
    let mut result_file = File::create(&result_filepath).expect("Failed to create result file.");
    writeln!(result_file, "Rank: {}", rank_lower_bound).expect("Failed to write rank to file.");

    
    // code for saving the minimal matrix generator for computing kernel-vectors
    // check basis
    // if !check_pmbasis_for_saving_generators(&mat, &delta, &input_sequence, prime.into()) {
    //     panic!("Basis check failed!");
    // }
    // println!("Basis check passed.");

    // check correctness of generator list
    // println!("Checking correctness of generator list...");
    // let generator_list = pm_basis_to_generator_matrixlist(&mat, &delta);
    
    // if !check_generator_list(&generator_list, &input_sequence, prime.into()) {
    //     panic!("Generator list check failed!");
    // }
    // println!("Generator list check passed.");

    // print first 3 generator matrices
    // for (i, g) in generator_list.iter().enumerate().take(3) {
    //     println!("Generator matrix {}:\n{}", i, g);
    // }
    //print last three generator matrices
    // let genlen = generator_list.len();
    // for (i, g) in generator_list.iter().enumerate().skip(genlen.saturating_sub(3)) {
    //     println!("Generator matrix {}:\n{}", i, g);
    // }
    // // print delta
    // println!("Delta vector: {:?}", delta);

    // Optionally save the generator matrices if a filepath was provided.
    if generator_output_enabled {
        let generator_filepath = wdm_filepath.replace(".wdm", "_generators.txt");
        println!("Writing generator matrices to file: {}", generator_filepath);
        save_generator_list(&mat, &delta, &generator_filepath);
    }


    // for comparison compute rank of the integer matrix using nalgebra
    // If the matrix is sufficiently small we can compute the rank of the integer matrix using nalgebra and compare
    if m + n <= 10000 {
        let matrix_filepath: String =
            wdm_filepath.find(".txt").map(|pos| {
                let end_of_txt = pos + ".txt".len();
                wdm_filepath[..end_of_txt].to_string()
            }).expect("Filename must contain '.txt' to identify the base matrix file.");
        
        let path = &matrix_filepath;
        match load_matrix_from_file(&path) {
            Ok(matrix) => {
                let rank_check: usize = integer_matrix_rank(&matrix);
                assert!(rank_lower_bound <= rank_check as u64);
                println!("computed rank is a lower bound for the rank computed with nalgebra using float-representation: {} ✓", rank_check);
            }
            Err(e) => {
                panic!("Failed to load or parse file {}: {}", path, e);
            }
        }
    }


    // Construct the result filename and write the rank to it.
    let result_filepath = wdm_filepath.replace(".wdm", "_result.txt");
    println!("Writing rank to file: {}", result_filepath);
    let mut result_file = File::create(&result_filepath).expect("Failed to create result file.");
    writeln!(result_file, "Rank: {}", rank_lower_bound).expect("Failed to write rank to file.");


}


