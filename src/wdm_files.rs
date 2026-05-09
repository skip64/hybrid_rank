use std::fs::File;
use std::io::{self, BufRead};
use std::fmt::Display;
use std::str::FromStr;
// use std::process::Output;


/// This module contains code to read and write .wdm files.
/// These are text files used to store progress in the computation of the Wiedemann sequence, that is,
/// the sequence u^T (A^TA)^k v for k=1,2,3....
/// Structure of a .wdm file
/// 1. First line: m n p N num_v -- with m,n matrix size, p the prime number, Nlen the length of the Wiedemann sequence num_u and num_v the number of columns in the U and V matrix
/// 2. Second line: row_precond -- the row preconditioner
/// 3. Third line: col_precond -- the column preconditioner
/// 5. Next num_v lines: v's -- the v vectors, i.e., columns of the V matrix.
/// 6. Next num_v lines: curv -- the current V matrix (A^TA)^{N} V
/// 7. Next num_v x (num_v+1)/2 lines: seq -- the Wiedemann sequence M_k = V^T(A^TA)^{k} V for k=1,2,3...,N. 


pub fn load_wdm_file_sym<T>(
    wdm_filename: &str,
    row_precond: &mut Vec<T>,
    col_precond: &mut Vec<T>,
    v_list: &mut Vec<Vec<T>>,
    curv_list: &mut Vec<Vec<T>>,
    seq_list: &mut Vec<Vec<T>>,
) -> Result<(u32, usize, usize, usize), Box<dyn std::error::Error>> 
where T: Display + std::ops::Add<Output=T> + Copy + std::ops::Mul<Output=T> + std::ops::AddAssign + std::ops::Rem<Output=T>  + std::str::FromStr,
<T as FromStr>::Err: std::error::Error + 'static
{
    let file = File::open(wdm_filename)?;
    let mut reader = io::BufReader::new(file);

    // Read the first line: m n p Nlen num_u num_v
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let m: usize = parts.next().ok_or("Missing m")?.parse()?;
    let n: usize = parts.next().ok_or("Missing n")?.parse()?;
    let p: u32 = parts.next().ok_or("Missing p")?.parse()?;
    let nlen: usize = parts.next().ok_or("Missing Nlen")?.parse()?;
    let num_v: usize = parts.next().ok_or("Missing num_v")?.parse()?;

//println!("First line ok m,n,p,Nlen,num_v: {} {} {} {} {}", m, n, p, nlen, num_v);

    // Read row_precond
    line.clear();
    reader.read_line(&mut line)?;
    *row_precond = line
        .split_whitespace()
        .map(|x| x.parse::<T>())
        .collect::<Result<Vec<_>, _>>()?;

        //println!("Row precond ok");

    // Read col_precond
    line.clear();
    reader.read_line(&mut line)?;
    *col_precond = line
        .split_whitespace()
        .map(|x| x.parse::<T>())
        .collect::<Result<Vec<_>, _>>()?;
        //println!("Col precond ok");
    // Read v_list
    v_list.clear();
    for _ in 0..num_v {
        line.clear();
        reader.read_line(&mut line)?;
        let v = line
            .split_whitespace()
            .map(|x| x.parse::<T>())
            .collect::<Result<Vec<_>, _>>()?;
        if v.len() != n {
            return Err("v vector length does not match matrix columns".into());
        }
        v_list.push(v);
    }
    //println!("V list ok");

    // Read curv_list
    curv_list.clear();
    for _ in 0..num_v {
        line.clear();
        reader.read_line(&mut line)?;
        let curv = line
            .split_whitespace()
            .map(|x| x.parse::<T>())
            .collect::<Result<Vec<_>, _>>()?;
        if curv.len() != n {
            return Err("curv vector length does not match matrix columns".into());
        }
        curv_list.push(curv);
    }
    //println!("Curv list ok");
    // Read seq_list
    seq_list.clear();
    for _ in 0..(num_v * (num_v+1)/2) {
        line.clear();
        reader.read_line(&mut line)?;
        let seq = line
            .split_whitespace()
            .take(nlen)
            .map(|x| x.parse::<T>())
            .collect::<Result<Vec<_>, _>>()?;
        if seq.len() != nlen {
            return Err("seq vector length does not match expected sequence length".into());
        }
        seq_list.push(seq);
    }
    //println!("Seq list ok");

    // Ensure all vectors are of the correct size   
    if row_precond.len() != m {
        return Err("Row preconditioner length does not match matrix rows".into());
    }
    if col_precond.len() != n {
        return Err("Column preconditioner length does not match matrix columns".into());
    }

    Ok((p,m,n, num_v)) // Return the prime as the only return value
}

