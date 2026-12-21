//! The kernels of `c/k3q_kernels.cu` on the GPU against the exact-arithmetic vector file,
//! and with `--bench` the bandwidth and launch-overhead timings: K1's, the read ceiling and K3PDA's, and the dense sweep:
//! per token, K1 a launch a token against K1M, K1C and K1D at 18 lengths from 1 to 128 (each side of every boundary) on
//! three shapes, their dots compared (a "DENSE" line a shape and T). The exact set's K2 and K3 records are
//! the qualification's (`--qualify`: K2M, K3A, K3PDA, K3PDAM), not this mode's.
//!
//! ```text
//! kanonic-gpu-check --ptx k3q_kernels.ptx --vectors exact_vectors.bin [--mid mid_vectors.bin] [--bench]
//!   --mid  kernel K5 (the MoE middle) on the M vectors, every record of one width in ONE launch (one
//!          block an expert, as the backend launches it); a "K5:" verdict line, its fails counted in the exit code
//!   --kda  kernel K6 (a KDA head's recurrence step) on the R vectors, every record of one shape in ONE
//!          launch (a block a head); a "K6:" verdict line, its fails counted in the exit code
//!   --af1b kernel K2B (the batched AF1 store) on the K2B vectors, each batch in ONE launch (a block a
//!          vector, as the backend launches it); a "K2B:" verdict line, its fails counted in the exit code
//!   --norm kernel K8 (the KDA head norm and gate) on the norm vectors' N records, two heads a launch; "K8:"
//!   --dense kernel K5D (the dense middle) and the grids kernel on the D vectors; "K5D:"
//!   --af1m kernel K2M (one vector's AF1 store over G blocks, three launches) on the K2B vectors, the file
//!          `--af1b` takes, vector by vector at G = 1, 2, 7 and 64; "K2M:"
//!   --densem the multi-block dense middle on the D vectors, the file `--dense` takes, at the same G; "K5M:"
//!   --qualify DIR  the load-time qualification on this card, alone: the nine vector sets under DIR authenticated against
//!          the compiled manifest, every set through the device's own kernels, the coverage held to the card's
//!          pins; a "QUALIFY_COVERAGE set kernel count" line a kernel and "GPU_QUALIFIED". With
//!          --wrong-readback N the wrong-answer control: the N-th buffer readback from the card is altered by
//!          one bit before it is compared, and the run must exit 1 naming the kernel and the record (exit 0 is
//!          impossible with it: a control that found nothing differing did not run on the card)
//!   --fp64-lifetime DIR  an FP64 backend's whole lifetime, twice in this process, alone (it needs K3Q_GPU_FP64=1): the
//!          card opened and qualified on DIR's sets, one eligible product through cuBLAS compared with the integer
//!          ALU's, the backend released and dropped; an "FP64_LIFETIME round N" line a round. With
//!          K3Q_GPU_LIFETIME=1 the driver's return code of each creation and destruction is on stderr
//!   exit 0  every output equals the machine's (and the benchmarks ran)
//!   exit 1  an output differs
//!   exit 2  refused: an argument is not one of the above, or a combination or precondition is not met (never a
//!           verdict)
//!   exit 3  this machine could not run it: the driver, the device, the PTX or a vector file is unusable, or a family
//!           that was asked for checked nothing (never a verdict)
//! ```
//!
//! Each family flag takes the file `tests/exact.rs` writes for it: `--vectors exact_vectors.bin`, `--mid
//! mid_vectors.bin`, `--kda kda_vectors.bin`, `--af1b` and `--af1m af1b_vectors.bin`, `--norm norm_vectors.bin`,
//! `--dense` and `--densem dense_vectors.bin`. The exact and the AF1 files are read and parsed before the device is
//! opened, so a wrong one is refused with no card.

use std::time::Instant;
use kanonic_gpu::backend::K5_THREADS;
use kanonic_gpu::cuda::{arg, Cuda, DevPtr};
use kanonic_gpu::vectors::{read, read_af1b, Af1Batch, Record};

const THREADS: u32 = 256;
/// The kernels' tiling: K3/K3P put a warp on each row, so a 256-thread block takes 8 rows.
const K3_ROWS: usize = THREADS as usize / 32;

/// K1C's grid: 32 rows x 32 tokens a block (its tile is a compile-time constant).
fn k1c_grid(rows: usize, t: usize) -> u32 {
    (rows.div_ceil(32) * t.div_ceil(32)) as u32
}

/// This machine could not run the check: the driver, the card, the PTX or a vector file (exit 3, never a verdict).
fn die(what: String) -> ! {
    eprintln!("GPU_CHECK_UNUSABLE: {what}");
    std::process::exit(3)
}

/// The call is wrong: an argument, a combination this tool does not take, or a precondition of the run (exit 2).
fn refuse(what: String) -> ! {
    eprintln!("GPU_CHECK_REFUSED: {what}");
    std::process::exit(2)
}

/// The flags that take a value (a file, a directory or a number), and `--bench`, which takes nothing.
const FILE_FLAGS: [&str; 12] = ["--ptx", "--vectors", "--mid", "--kda", "--af1b", "--norm", "--dense", "--af1m", "--densem", "--qualify", "--wrong-readback", "--fp64-lifetime"];

/// Every argument is a known flag, given once, a file flag with its file: an argument this does not read would
/// otherwise skip the family its writer meant and leave the exit code 0.
fn known_arguments(a: &[String]) -> Result<(), String> {
    let mut seen: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < a.len() {
        let flag = a[i].as_str();
        if seen.contains(&flag) {
            return Err(format!("{flag} is given twice"));
        }
        if FILE_FLAGS.contains(&flag) {
            match a.get(i + 1) {
                Some(v) if !v.starts_with("--") => i += 2,
                _ => return Err(format!("{flag} takes a file")),
            }
        } else if flag == "--bench" {
            i += 1;
        } else {
            return Err(format!("unknown argument {flag}"));
        }
        seen.push(flag);
    }
    Ok(())
}

/// A family that was asked for and compared nothing has no verdict: its `0 fail` is not a pass.
fn checked_something(family: &str, checked: u64) -> Result<(), String> {
    if checked == 0 {
        return Err(format!("{family} checked nothing: its vectors hold no record of it"));
    }
    Ok(())
}

/// The AF1-store vectors of `flag`, parsed, or exit 3 naming the flag and the file.
fn af1_batches(flag: &str, path: &str) -> Vec<Af1Batch> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| die(format!("{path}: {e}")));
    read_af1b(&bytes).unwrap_or_else(|e| die(format!("{flag} {path}: not the AF1 store's vectors: {e}")))
}

/// `--qualify DIR`: the load-time qualification on this card, and nothing else (it takes no family flag). Exit 0
/// qualified; 1 a value differs (the refusal names the set, the kernel and the record); 2 anything that is not a
/// verdict on the kernels: the corpus, the PTX, the driver, a device failure, a coverage other than the pinned one.
fn qualify_card(a: &[String], ptx_path: &str, dir: &str, wrong: Option<String>) -> ! {
    if let Some(other) = a.iter().find(|x| x.starts_with("--") && !["--ptx", "--qualify", "--wrong-readback"].contains(&x.as_str())) {
        refuse(format!("--qualify runs alone: {other} is another run's"));
    }
    let wrong = wrong.map(|n| n.parse::<u64>().unwrap_or_else(|_| refuse(format!("--wrong-readback {n}: a readback's number, counted from 1"))));
    let ptx = std::fs::read_to_string(ptx_path).unwrap_or_else(|e| die(format!("{ptx_path}: {e}")));
    match kanonic_gpu::qualify::check_ptx(&ptx, std::path::Path::new(dir), wrong) {
        Ok(q) => {
            for c in &q.coverage {
                println!("QUALIFY_COVERAGE {} {} {}", c.set, c.kernel, c.compared);
            }
            println!("GPU_QUALIFIED: {} | manifest {} | {} sets | {} buffer readbacks compared | {:.2} s",
                     q.device, kanonic_gpu::qualify::MANIFEST_VERSION, kanonic_gpu::qualify::MANIFEST.len(), q.readbacks, q.seconds);
            std::process::exit(0)
        }
        Err(e) if e.contains(": kernel ") && e.contains("the device's") => {
            println!("GPU_NOT_QUALIFIED: {e}");
            std::process::exit(1)
        }
        Err(e) => die(format!("--qualify {dir}: {e}")),
    }
}

/// `--fp64-lifetime DIR`: an FP64 backend's whole lifetime, TWICE in this process, and nothing else. Each round opens
/// the card and qualifies it on DIR's sets, builds the backend with the FP64 route (`K3Q_GPU_FP64=1`, which this mode
/// requires), runs ONE product the route is eligible for (512 activations, its threshold) and compares every dot and
/// grid with the integer ALU's, releases the backend and drops it: the cuBLAS handle, then the context. With
/// `K3Q_GPU_LIFETIME=1` the driver's return code of each creation and destruction is on stderr. Exit 0 when both rounds
/// matched THROUGH cuBLAS; 1 when a value differed; 2 when the route was not there or the product took another route
/// (a match that proves nothing of FP64).
fn fp64_lifetime(a: &[String], ptx_path: &str, dir: &str) -> ! {
    use kanonic_machine::model::MatmulBackend;
    if let Some(other) = a.iter().find(|x| x.starts_with("--") && !["--ptx", "--fp64-lifetime"].contains(&x.as_str())) {
        refuse(format!("--fp64-lifetime runs alone: {other} is another run's"));
    }
    if !std::env::var_os("K3Q_GPU_FP64").is_some_and(|v| v == "1") {
        refuse("--fp64-lifetime needs K3Q_GPU_FP64=1: the route it exercises is opt-in".into());
    }
    let ptx = std::fs::read_to_string(ptx_path).unwrap_or_else(|e| die(format!("{ptx_path}: {e}")));
    // One product inside the route's exactness bound: 15-bit weights, 21-bit activations, 256 columns.
    let (t, rows, cols) = (512usize, 64usize, 256usize);
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move |m: i64| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % (2 * m as u64 + 1)) as i64 - m
    };
    let w = kanonic_load::weights::Int16Tensor {
        shape: vec![rows, cols],
        rows,
        cols,
        q: (0..rows * cols).map(|_| next(32767) as i16).collect(),
        e_rows: (0..rows).map(|r| -((r % 7) as i32)).collect(),
        per_tensor: false,
    };
    let xs: Vec<kanonic_machine::ops::Af1> =
        (0..t).map(|k| kanonic_machine::ops::Af1 { vals: (0..cols).map(|_| next((1 << 21) - 1) as i32).collect(), e: -((k % 5) as i32) }).collect();
    for round in 1..=2 {
        // The route this run exercises, and (TESTING) the lifetime lines, passed down: the libraries read no environment.
        let say = std::env::var_os("K3Q_GPU_LIFETIME").is_some_and(|v| v == "1");
        let copts = kanonic_gpu::cuda::CudaOptions { say_lifetime: say, ..Default::default() };
        let dev = kanonic_gpu::backend::CudaDevice::open_with(&ptx, std::path::Path::new(dir), copts).unwrap_or_else(|e| die(format!("--fp64-lifetime {dir}: round {round}: {e}")));
        let b = kanonic_gpu::backend::GpuBackend::build(dev, kanonic_gpu::backend::GpuOptions { fp64: true, say_lifetime: say, ..Default::default() });
        let stats = b.stats();
        if !stats.fp64_enabled.get() {
            die(format!("--fp64-lifetime: round {round}: this device has no FP64 route (no FP64 on the card, or no cuBLAS beside the driver)"));
        }
        let got = b.bf16_many("fp64-lifetime", &w, &xs).unwrap_or_else(|| die(format!("--fp64-lifetime: round {round}: the backend declined the product")));
        let differ = xs
            .iter()
            .zip(&got)
            .filter(|(x, rr)| {
                let alu = kanonic_machine::ops::matmul_bf16(&w, x);
                rr.dots != alu.dots || rr.grids != alu.grids
            })
            .count();
        let (dgemms, check) = (stats.fp64_dgemms.get(), stats.fp64_checked.get());
        b.release();
        drop(b);
        println!(
            "FP64_LIFETIME round {round}: {t} activations x {rows} rows x {cols} columns: {differ} of {t} differ from the integer ALU; {dgemms} DGEMM call(s); first-use check {}; released and dropped",
            match check {
                Some(true) => "passed",
                Some(false) => "REFUSED",
                None => "not reached",
            }
        );
        if differ != 0 || got.len() != t {
            println!("FP64_LIFETIME_FAILS: {differ} (of {} returned)", got.len());
            std::process::exit(1);
        }
        if dgemms == 0 || check != Some(true) {
            die(format!("--fp64-lifetime: round {round}: the product did not go through cuBLAS: its match is another route's"));
        }
    }
    println!("FP64_LIFETIME: 2 rounds in one process, each exact through cuBLAS, released and dropped");
    std::process::exit(0)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    known_arguments(&a).unwrap_or_else(|e| refuse(format!("{e}; usage: --ptx FILE --vectors FILE [--mid|--kda|--af1b|--norm|--dense|--af1m|--densem FILE] [--bench]")));
    let get = |k: &str| a.iter().position(|x| x == k).and_then(|i| a.get(i + 1)).cloned();
    let ptx_path = get("--ptx").unwrap_or_else(|| refuse("usage: --ptx FILE --vectors FILE [--bench]".into()));
    if let Some(dir) = get("--qualify") {
        qualify_card(&a, &ptx_path, &dir, get("--wrong-readback"));
    }
    if let Some(dir) = get("--fp64-lifetime") {
        fp64_lifetime(&a, &ptx_path, &dir);
    }
    if get("--wrong-readback").is_some() {
        refuse("--wrong-readback goes with --qualify DIR".into());
    }
    let vec_path = get("--vectors").unwrap_or_else(|| refuse("usage: --ptx FILE --vectors FILE [--bench]".into()));
    let bench = a.iter().any(|x| x == "--bench");
    // The files this can judge without a device are judged before one is opened: a wrong file is the file's fault.
    let records = read(&std::fs::read(&vec_path).unwrap_or_else(|e| die(format!("{vec_path}: {e}"))))
        .unwrap_or_else(|e| die(format!("--vectors {vec_path}: not the exact vectors: {e}")));
    let af1b = get("--af1b").map(|p| af1_batches("--af1b", &p));
    let af1m = get("--af1m").map(|p| af1_batches("--af1m", &p));

    let cu = Cuda::open().unwrap_or_else(|e| die(e));
    let peak = cu.peak_bandwidth().unwrap_or_else(|e| die(e));
    println!("device: {} (peak memory bandwidth {:.0} GB/s from the driver's clock and bus width)", cu.device_name().unwrap_or_default(), peak / 1e9);
    let ptx = std::fs::read_to_string(&ptx_path).unwrap_or_else(|e| die(format!("{ptx_path}: {e}")));
    let m = cu.module(&ptx).unwrap_or_else(|e| die(e));
    let f = |n: &str| cu.function(m, n).unwrap_or_else(|e| die(e));
    let (k1, k2b, noop) = (f("k3q_k1_dense"), f("k3q_k2b_to_af1"), f("k3q_noop"));
    let (k1c, k1d) = (f("k3q_k1c_dense"), f("k3q_k1d_dense"));

    // Index 1 K1 (the others unused).
    let (mut checked, mut fails) = ([0u64; 6], [0u64; 6]);
    let mut shown = 0;
    let mut note = |k: usize, what: &str, i: usize, got: i64, want: i64| {
        fails[k] += 1;
        if shown < 8 {
            println!("MISMATCH K{k} {what} at {i}: got {got} want {want}");
            shown += 1;
        }
    };
    let t0 = Instant::now();
    let run = |r: Result<(), String>| r.unwrap_or_else(|e| die(e));
    for rec in &records {
        match rec {
            Record::K1(v) => {
                let (mut q, mut x) = (cu.upload(&v.q).unwrap_or_else(|e| die(e)), cu.upload(&v.x).unwrap_or_else(|e| die(e)));
                let mut d: DevPtr = cu.zeros(8 * v.rows).unwrap_or_else(|e| die(e));
                let (mut rows, mut cols) = (v.rows as i32, v.cols as i32);
                run(cu.launch(k1, v.rows.div_ceil(K3_ROWS) as u32, THREADS, &mut [arg(&mut q), arg(&mut x), arg(&mut rows), arg(&mut cols), arg(&mut d)]));
                run(cu.sync());
                let got: Vec<i64> = cu.download(d, v.rows).unwrap_or_else(|e| die(e));
                for r in 0..v.rows {
                    checked[1] += 1;
                    if got[r] != v.dots[r] {
                        note(1, "dot", r, got[r], v.dots[r]);
                    }
                    if v.e_rows[r] + v.x_e != v.grids[r] {
                        note(1, "grid", r, (v.e_rows[r] + v.x_e) as i64, v.grids[r] as i64);
                    }
                }
                for p in [q, x, d] {
                    run(cu.free(p));
                }
            }
            Record::K2(_) => {}
            Record::K3(_) => {}
        }
    }
    // Each family that was asked for: (its name, what it compared, what differed).
    let mut families: Vec<(&str, u64, u64)> = Vec::new();
    if let Some(p) = get("--mid") {
        let (c, x) = check_k5(&cu, cu.function(m, "k3q_k5_moe_middle").unwrap_or_else(|e| die(e)), &p);
        families.push(("K5 (--mid)", c, x));
    }
    if let Some(p) = get("--kda") {
        let (c, x) = check_k6(&cu, cu.function(m, "k3q_k6_kda_heads").unwrap_or_else(|e| die(e)), &p);
        families.push(("K6 (--kda)", c, x));
    }
    if let Some(b) = &af1b {
        let (c, x) = check_k2b(&cu, cu.function(m, "k3q_k2b_to_af1").unwrap_or_else(|e| die(e)), b);
        families.push(("K2B (--af1b)", c, x));
    }
    if let Some(p) = get("--norm") {
        let (c, x) = check_k8(&cu, cu.function(m, "k3q_k8_kda_norm_gate").unwrap_or_else(|e| die(e)), &p);
        families.push(("K8 (--norm)", c, x));
    }
    if let Some(p) = get("--dense") {
        let (c, x) = check_k5d(&cu, cu.function(m, "k3q_k5d_dense_middle").unwrap_or_else(|e| die(e)),
                               cu.function(m, "k3q_grids_from_base").unwrap_or_else(|e| die(e)), &p);
        families.push(("K5D (--dense)", c, x));
    }
    if let Some(b) = &af1m {
        let (c, x) = check_k2m(&cu, [f("k3q_k2m_grid"), f("k3q_k2m_amax"), f("k3q_k2m_encode")], b);
        families.push(("K2M (--af1m)", c, x));
    }
    if let Some(p) = get("--densem") {
        let (c, x) = check_mid_multi(&cu, [f("k3q_k2m_grid"), f("k3q_k2m_amax"), f("k3q_k2m_encode")], [f("k3q_mid_act"), f("k3q_mid_store")], &p);
        families.push(("K5M (--densem)", c, x));
    }
    println!("K1: {} rows checked, {} fail", checked[1], fails[1]);
    // No verdict over a family that compared nothing: the exact file's five and every family asked for.
    for (family, n) in [("K1", checked[1])]
        .into_iter()
        .chain(families.iter().map(|&(family, c, _)| (family, c)))
    {
        checked_something(family, n).unwrap_or_else(|e| die(e));
    }
    let mut total = fails[1] + families.iter().map(|&(_, _, x)| x).sum::<u64>();
    println!("GPU_EXACT_FAILS: {total} ({:.1} s)", t0.elapsed().as_secs_f64());

    if bench {
        // K1 over a >= 1 GB int16 matrix at width 7,168, best of 20 launches.
        let cols = 7168usize;
        let rows = (1usize << 30).div_ceil(2 * cols);
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let q: Vec<i16> = (0..rows * cols).map(|_| rnd() as i16).collect();
        let x: Vec<i32> = (0..cols).map(|_| (rnd() % 8_388_351) as i32 - 4_194_175).collect();
        let (mut qd, mut xd) = (cu.upload(&q).unwrap_or_else(|e| die(e)), cu.upload(&x).unwrap_or_else(|e| die(e)));
        let mut d = cu.zeros(8 * rows).unwrap_or_else(|e| die(e));
        let (mut r, mut c) = (rows as i32, cols as i32);
        let mut best = f64::INFINITY;
        for _ in 0..21 {
            let ms = cu
                .time(|| cu.launch(k1, rows.div_ceil(K3_ROWS) as u32, THREADS, &mut [arg(&mut qd), arg(&mut xd), arg(&mut r), arg(&mut c), arg(&mut d)]))
                .unwrap_or_else(|e| die(e));
            best = best.min(ms);
        }
        let bytes = (rows * cols * 2 + cols * 4 + rows * 8) as f64;
        let bw = bytes / (best / 1e3);
        println!(
            "K1 over {:.2} GB ({rows} x {cols}): best {best:.3} ms = {:.0} GB/s = {:.1} % of peak {:.0} GB/s",
            bytes / 1e9,
            bw / 1e9,
            100.0 * bw / peak,
            peak / 1e9
        );
        for p in [qd, xd, d] {
            run(cu.free(p));
        }
        // 186 launches, 93 layers of a minimal K1 and K2B (one vector), then 186 empty launches for reference.
        let small_q: Vec<i16> = vec![1; 32];
        let small_x: Vec<i32> = vec![1; 32];
        let (mut sq, mut sx) = (cu.upload(&small_q).unwrap_or_else(|e| die(e)), cu.upload(&small_x).unwrap_or_else(|e| die(e)));
        let mut sd = cu.zeros(8).unwrap_or_else(|e| die(e));
        let mut sg = cu.upload(&[0i32]).unwrap_or_else(|e| die(e));
        let (mut out, mut base, mut sat, mut err) =
            (cu.zeros(4).unwrap(), cu.zeros(4).unwrap(), cu.zeros(8).unwrap(), cu.zeros(4).unwrap());
        let (mut lo, mut hi, mut gmin) = (cu.zeros(8).unwrap(), cu.zeros(8).unwrap(), cu.zeros(4).unwrap());
        let (mut one, mut n32) = (1i32, 32i32);
        let ms = cu
            .time(|| {
                for _ in 0..93 {
                    cu.launch(k1, 1, THREADS, &mut [arg(&mut sq), arg(&mut sx), arg(&mut one), arg(&mut n32), arg(&mut sd)])?;
                    cu.launch(k2b, 1, THREADS, &mut [arg(&mut sd), arg(&mut sg), arg(&mut one), arg(&mut out), arg(&mut base), arg(&mut sat), arg(&mut lo), arg(&mut hi), arg(&mut gmin), arg(&mut err)])?;
                }
                Ok(())
            })
            .unwrap_or_else(|e| die(e));
        let mut np: DevPtr = 0;
        let ms0 = cu
            .time(|| {
                for _ in 0..186 {
                    cu.launch(noop, 1, 1, &mut [arg(&mut np)])?;
                }
                Ok(())
            })
            .unwrap_or_else(|e| die(e));
        println!("launch overhead: 186 launches (93 x K1 + K2B, minimal) {ms:.3} ms; 186 empty launches {ms0:.3} ms");

        // The K3PDA microbenchmark: the expert matmul
        // against a pure read of the same bytes. Random codes, scales and digits: the time does not depend on values.
        let (kread, k3pda) = (f("k3q_bench_read"), f("k3q_k3pda_mxfp4"));
        let read_grid = |bytes: usize| ((bytes / 16).div_ceil(THREADS as usize)).clamp(1, 8192) as u32;
        let mut sink = cu.zeros(4).unwrap_or_else(|e| die(e));
        let mut read_ms = |buf: DevPtr, bytes: usize| -> f64 {
            let (mut b, mut n16) = (buf, (bytes / 16) as i64);
            cu.time(|| cu.launch(kread, read_grid(bytes), THREADS, &mut [arg(&mut b), arg(&mut n16), arg(&mut sink)])).unwrap_or_else(|e| die(e))
        };
        // B0: the read ceiling over 1 GB, best of 11.
        let gb = 1usize << 30;
        let big: Vec<u8> = (0..gb).map(|_| rnd() as u8).collect();
        let bigd = cu.upload(&big).unwrap_or_else(|e| die(e));
        let best0 = (0..11).map(|_| read_ms(bigd, gb)).fold(f64::INFINITY, f64::min);
        println!("B0 read ceiling over 1.07 GB: best {best0:.3} ms = {:.0} GB/s = {:.1} % of peak", gb as f64 / (best0 / 1e3) / 1e9, 100.0 * gb as f64 / (best0 / 1e3) / peak);
        // One K3PDA matrix: packed codes, scales, the activation's planes and scales, its outputs.
        struct Mat {
            rows: usize,
            cols: usize,
            codes: DevPtr,
            wse: DevPtr,
            planes: DevPtr,
            xse: DevPtr,
            dots: DevPtr,
            eacc: DevPtr,
        }
        let mut mk = |rows: usize, cols: usize| -> Mat {
            let codes: Vec<u8> = (0..rows * cols / 2).map(|_| rnd() as u8).collect();
            let wse: Vec<i16> = (0..rows * cols / 32).map(|_| -4 - (rnd() % 4) as i16).collect();
            let planes: Vec<u32> = (0..3 * cols / 4).map(|_| rnd() as u32).collect();
            let xse: Vec<i16> = (0..cols / 32).map(|_| -8 - (rnd() % 4) as i16).collect();
            Mat {
                rows,
                cols,
                codes: cu.upload(&codes).unwrap_or_else(|e| die(e)),
                wse: cu.upload(&wse).unwrap_or_else(|e| die(e)),
                planes: cu.upload(&planes).unwrap_or_else(|e| die(e)),
                xse: cu.upload(&xse).unwrap_or_else(|e| die(e)),
                dots: cu.zeros(8 * rows).unwrap_or_else(|e| die(e)),
                eacc: cu.zeros(4 * rows).unwrap_or_else(|e| die(e)),
            }
        };
        let (mut spr, mut hit) = (cu.zeros(4).unwrap_or_else(|e| die(e)), cu.zeros(8).unwrap_or_else(|e| die(e)));
        let mat_bytes = |m: &Mat| (m.rows * m.cols / 2 + m.rows * m.cols / 16 + 12 * m.rows) as f64;
        let mut launch_pda = |m: &Mat| -> Result<(), String> {
            let (mut c, mut w, mut p, mut x, mut d, mut e) = (m.codes, m.wse, m.planes, m.xse, m.dots, m.eacc);
            let (mut r, mut n) = (m.rows as i32, m.cols as i32);
            cu.launch(k3pda, m.rows.div_ceil(K3_ROWS) as u32, THREADS, &mut [arg(&mut c), arg(&mut w), arg(&mut p), arg(&mut x), arg(&mut r), arg(&mut n),
                arg(&mut d), arg(&mut e), arg(&mut spr), arg(&mut hit)])
        };
        // B1: K3PDA over >= 1 GB at width 7,168, best of 11.
        let m1 = mk(gb.div_ceil(7168 / 2), 7168);
        let best1 = (0..11).map(|_| cu.time(|| launch_pda(&m1)).unwrap_or_else(|e| die(e))).fold(f64::INFINITY, f64::min);
        let b1 = mat_bytes(&m1);
        println!("B1 K3PDA over {:.2} GB ({} x 7168 packed): best {best1:.3} ms = {:.0} GB/s = {:.1} % of peak", b1 / 1e9, m1.rows, b1 / (best1 / 1e3) / 1e9, 100.0 * b1 / (best1 / 1e3) / peak);
        // B2: one token's 16 experts: w1, w3 (3,072 x 7,168), w2 (7,168 x 3,072); 48 matrices, one launch each.
        let mats: Vec<Mat> = (0..16).flat_map(|_| [(3072, 7168), (3072, 7168), (7168, 3072)]).map(|(r, c)| mk(r, c)).collect();
        let b2: f64 = mats.iter().map(&mat_bytes).sum();
        let best2 = (0..5)
            .map(|_| cu.time(|| { for m in &mats { launch_pda(m)?; } Ok(()) }).unwrap_or_else(|e| die(e)))
            .fold(f64::INFINITY, f64::min);
        println!("B2 K3PDA, one token's 16 experts (48 launches, {:.0} MB): best {best2:.3} ms = {:.0} GB/s = {:.1} % of peak", b2 / 1e6, b2 / (best2 / 1e3) / 1e9, 100.0 * b2 / (best2 / 1e3) / peak);
        // B3: the read ceiling over the same 48 code arrays, one launch each; B4: as one launch over 1 GB's first 528 MB.
        let code_bytes = |m: &Mat| (m.rows * m.cols / 2) / 16 * 16;
        let mut sink2 = cu.zeros(4).unwrap_or_else(|e| die(e));
        let b3: usize = mats.iter().map(code_bytes).sum();
        // timed as ONE sequence, like B2 (the launch gaps included)
        let best3 = (0..5)
            .map(|_| {
                cu.time(|| {
                    for m in &mats {
                        let (mut b, mut n16) = (m.codes, (code_bytes(m) / 16) as i64);
                        cu.launch(kread, read_grid(code_bytes(m)), THREADS, &mut [arg(&mut b), arg(&mut n16), arg(&mut sink2)])?;
                    }
                    Ok(())
                })
                .unwrap_or_else(|e| die(e))
            })
            .fold(f64::INFINITY, f64::min);
        let best4 = (0..5).map(|_| read_ms(bigd, b3)).fold(f64::INFINITY, f64::min);
        println!(
            "B3 read ceiling over the 48 code arrays, one launch each as one sequence ({:.0} MB): best {best3:.3} ms = {:.0} GB/s; B4 the same bytes in ONE launch: {best4:.3} ms = {:.0} GB/s",
            b3 as f64 / 1e6, b3 as f64 / (best3 / 1e3) / 1e9, b3 as f64 / (best4 / 1e3) / 1e9
        );
        println!("B2/B3: K3PDA takes {:.2}x the per-launch read ceiling; B2/B4: {:.2}x one fused read", best2 / best3, best2 / best4);

        // K19 (the DSA scores) at K3.1's shape, 32 index heads of 128, over 2,048 and 8,192 cached positions,
        // best of 11 (the host's: 30 ms at 2,048, 120 ms at 8,192).
        let k19 = f("k3q_k19_dsa_scores");
        let (dh, dd) = (32usize, 128usize);
        let kf19 = |r: u64, x: u64| -> i32 { ((r % 65535) as i32 - 32767) << (x % 8) };
        let dq: Vec<i32> = (0..dh * dd).map(|_| kf19(rnd(), rnd())).collect();
        let dw: Vec<i32> = (0..dh).map(|_| kf19(rnd(), rnd())).collect();
        let (mut dqd, mut dwd) = (cu.upload(&dq).unwrap_or_else(|e| die(e)), cu.upload(&dw).unwrap_or_else(|e| die(e)));
        for &np in &[2048usize, 8192] {
            let keys: Vec<i32> = (0..np * dd).map(|_| kf19(rnd(), rnd())).collect();
            let mut kd = cu.upload(&keys).unwrap_or_else(|e| die(e));
            let (mut sd, mut ed) = (cu.zeros(8 * np).unwrap_or_else(|e| die(e)), cu.zeros(8).unwrap_or_else(|e| die(e)));
            let (mut ni, mut hi, mut di) = (np as i32, dh as i32, dd as i32);
            let best = (0..11)
                .map(|_| {
                    cu.time(|| {
                        cu.launch(k19, np.div_ceil(K3_ROWS) as u32, THREADS, &mut [arg(&mut dqd), arg(&mut dwd), arg(&mut kd), arg(&mut ni), arg(&mut hi), arg(&mut di),
                            arg(&mut sd), arg(&mut ed)])
                    })
                    .unwrap_or_else(|e| die(e))
                })
                .fold(f64::INFINITY, f64::min);
            println!("B5 K19 DSA scores, {np} positions x {dh} heads of {dd}: best {best:.4} ms (the host's: 30 ms at 2,048, 120 ms at 8,192)");
            for p in [kd, sd, ed] {
                run(cu.free(p));
            }
        }
        for p in [dqd, dwd] {
            run(cu.free(p));
        }
        for m in mats.iter().chain(std::iter::once(&m1)) {
            for p in [m.codes, m.wse, m.planes, m.xse, m.dots, m.eacc] {
                run(cu.free(p));
            }
        }
        for p in [bigd, sink, sink2, spr, hit] {
            run(cu.free(p));
        }

        // The dense sweep: per token, K1 a launch a token against each batched kernel over the same T activations, on
        // three shapes of the model's dense products (q, k, v, g: 12,288 x 7,168; 7,168 x 6,144; the router's 896 x
        // 7,168), the best of 5 a kernel. K1M runs in launches of at most 16 activations (K1 for a last single one),
        // K1C and K1D in one launch. Every batched kernel's dots are compared with K1's, token by token.
        let k1m = f("k3q_k1m_dense");
        for &(brows, bcols) in &[(12288usize, 7168usize), (7168, 6144), (896, 7168)] {
            let bq: Vec<i16> = (0..brows * bcols).map(|_| rnd() as i16).collect();
            let mut bqd = cu.upload(&bq).unwrap_or_else(|e| die(e));
            let (mut br, mut bc) = (brows as i32, bcols as i32);
            let k1_grid = brows.div_ceil(K3_ROWS) as u32;
            for &tk in &[1usize, 2, 3, 4, 6, 8, 12, 15, 16, 17, 24, 32, 33, 47, 48, 64, 96, 128] {
                let xs: Vec<i32> = (0..tk * bcols).map(|_| (rnd() % 8_388_351) as i32 - 4_194_175).collect();
                let xsd = cu.upload(&xs).unwrap_or_else(|e| die(e));
                let o1 = cu.zeros(8 * tk * brows).unwrap_or_else(|e| die(e));
                let best5 = |body: &mut dyn FnMut() -> Result<(), String>| {
                    (0..5).map(|_| cu.time(&mut *body).unwrap_or_else(|e| die(e))).fold(f64::INFINITY, f64::min)
                };
                // K1, a launch a token (the reference dots).
                let ms_1 = best5(&mut || {
                    for k in 0..tk {
                        let (mut xk, mut ok) = (xsd + (4 * bcols * k) as DevPtr, o1 + (8 * brows * k) as DevPtr);
                        cu.launch(k1, k1_grid, THREADS, &mut [arg(&mut bqd), arg(&mut xk), arg(&mut br), arg(&mut bc), arg(&mut ok)])?;
                    }
                    Ok(())
                });
                let want: Vec<i64> = cu.download(o1, tk * brows).unwrap_or_else(|e| die(e));
                // Each batched kernel writes its own zeroed buffer: one that wrote nothing differs from K1's dots, never
                // passes on another kernel's output.
                let (obm, obc, obd) = (
                    cu.zeros(8 * tk * brows).unwrap_or_else(|e| die(e)),
                    cu.zeros(8 * tk * brows).unwrap_or_else(|e| die(e)),
                    cu.zeros(8 * tk * brows).unwrap_or_else(|e| die(e)),
                );
                let mut mism = 0u64;
                let mut cmp_out = |name: &str, ob: DevPtr| {
                    let got: Vec<i64> = cu.download(ob, tk * brows).unwrap_or_else(|e| die(e));
                    let n = got.iter().zip(&want).filter(|(a, b)| a != b).count() as u64;
                    if n > 0 {
                        println!("MISMATCH {name} {brows}x{bcols} T {tk}: {n} dots differ from K1's");
                    }
                    mism += n;
                };
                let mut row = format!("DENSE {brows}x{bcols} T {tk}: ms a token K1xT {:.4}", ms_1 / tk as f64);
                let mut fastest = ("K1xT", ms_1);
                if tk >= 2 {
                    let ms_m = best5(&mut || {
                        let mut base = 0usize;
                        while base < tk {
                            let n = (tk - base).min(16);
                            let (mut xb, mut obk, mut t32) = (xsd + (4 * bcols * base) as DevPtr, obm + (8 * brows * base) as DevPtr, n as i32);
                            if n == 1 {
                                cu.launch(k1, k1_grid, THREADS, &mut [arg(&mut bqd), arg(&mut xb), arg(&mut br), arg(&mut bc), arg(&mut obk)])?;
                            } else {
                                cu.launch(k1m, k1_grid, THREADS, &mut [arg(&mut bqd), arg(&mut xb), arg(&mut br), arg(&mut bc), arg(&mut t32), arg(&mut obk)])?;
                            }
                            base += n;
                        }
                        Ok(())
                    });
                    cmp_out("K1M", obm);
                    row += &format!(" K1M {:.4}", ms_m / tk as f64);
                    if ms_m < fastest.1 {
                        fastest = ("K1M", ms_m);
                    }
                } else {
                    row += " K1M -";
                }
                let (mut xsd_m, mut obc_m, mut obd_m, mut t32) = (xsd, obc, obd, tk as i32);
                let ms_c = best5(&mut || cu.launch(k1c, k1c_grid(brows, tk), THREADS, &mut [arg(&mut bqd), arg(&mut xsd_m), arg(&mut br), arg(&mut bc), arg(&mut t32), arg(&mut obc_m)]));
                cmp_out("K1C", obc);
                let ms_d = best5(&mut || cu.launch(k1d, brows.div_ceil(32) as u32, THREADS, &mut [arg(&mut bqd), arg(&mut xsd_m), arg(&mut br), arg(&mut bc), arg(&mut t32), arg(&mut obd_m)]));
                cmp_out("K1D", obd);
                for (name, ms) in [("K1C", ms_c), ("K1D", ms_d)] {
                    if ms < fastest.1 {
                        fastest = (name, ms);
                    }
                }
                total += mism;
                println!("{row} K1C {:.4} K1D {:.4}; fastest {}; dots differing {mism}", ms_c / tk as f64, ms_d / tk as f64, fastest.0);
                for p in [xsd, o1, obm, obc, obd] {
                    run(cu.free(p));
                }
            }
            run(cu.free(bqd));
        }
        println!("GPU_EXACT_FAILS_WITH_BENCH: {total}");
    }
    std::process::exit(if total == 0 { 0 } else { 1 });
}

/// One M record of `mid_vectors.bin` (tests/exact.rs `mid_record`).
struct Mid {
    n: usize,
    gd: Vec<i64>,
    gg: Vec<i32>,
    ud: Vec<i64>,
    ug: Vec<i32>,
    ahat: Vec<i32>,
    se: Vec<i16>,
    sat: u64,
    fixed: u64,
    clamp: u64,
    store: Option<u64>,
    q69: Option<u64>,
}

/// A vector file's bytes, the read position and the file's path (for the refusal).
struct Rd<'a>(&'a [u8], usize, &'a str);
impl Rd<'_> {
    fn take(&mut self, n: usize) -> &[u8] {
        let end = self.1.checked_add(n).unwrap_or(usize::MAX);
        let s = self.0.get(self.1..end).unwrap_or_else(|| die(format!("{}: truncated at byte {}", self.2, self.1)));
        self.1 += n;
        s
    }
    fn u8(&mut self) -> u8 { self.take(1)[0] }
    fn u32(&mut self) -> u32 { u32::from_le_bytes(self.take(4).try_into().unwrap()) }
    fn u64(&mut self) -> u64 { u64::from_le_bytes(self.take(8).try_into().unwrap()) }
    fn i64s(&mut self, n: usize) -> Vec<i64> { self.take(8 * n).chunks(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect() }
    fn i32s(&mut self, n: usize) -> Vec<i32> { self.take(4 * n).chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect() }
    fn i16s(&mut self, n: usize) -> Vec<i16> { self.take(2 * n).chunks(2).map(|c| i16::from_le_bytes(c.try_into().unwrap())).collect() }
    fn u16s(&mut self, n: usize) -> Vec<u16> { self.take(2 * n).chunks(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect() }
}

/// `k3q_mid_stats`' C layout: three u64 counters, three {lo, hi} amaxes from byte 24, three i32 grids from 72, two
/// i64 at 88; 104 bytes.
const MID_STATS: usize = 104;

/// K5 on the M vectors: returns the records compared and the failing ones (and prints the "K5:" line).
fn check_k5(cu: &Cuda, k5: *mut std::ffi::c_void, path: &str) -> (u64, u64) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| die(format!("{path}: {e}")));
    let mut r = Rd(&bytes, 0, path);
    if r.take(8) != b"K3QMV1\0\0" || r.u8() != b'L' {
        die(format!("{path}: not an M vectors file"));
    }
    let tanh4 = r.i16s(65536);
    let sig = r.u16s(65536);
    let tanh25 = r.i16s(65536);
    let mut recs: Vec<Mid> = Vec::new();
    loop {
        match r.u8() {
            0 => break,
            b'M' => {}
            t => die(format!("{path}: unknown record {t}")),
        }
        let n = r.u32() as usize;
        let (gd, gg, ud, ug) = (r.i64s(n), r.i32s(n), r.i64s(n), r.i32s(n));
        let (ahat, se) = (r.i32s(n), r.i16s(n / 32));
        let (sat, fixed, clamp) = (r.u64(), r.u64(), r.u64());
        let store = { let seen = r.u8(); let b = r.u64(); (seen == 1).then_some(b) };
        let q69 = { let seen = r.u8(); let b = r.u64(); (seen == 1).then_some(b) };
        recs.push(Mid { n, gd, gg, ud, ug, ahat, se, sat, fixed, clamp, store, q69 });
    }
    let run = |r: Result<(), String>| r.unwrap_or_else(|e| die(e));
    let (mut t4, mut sg, mut t25) = (cu.upload(&tanh4).unwrap(), cu.upload(&sig).unwrap(), cu.upload(&tanh25).unwrap());
    let mut widths: Vec<usize> = recs.iter().map(|m| m.n).collect();
    widths.sort();
    widths.dedup();
    let (mut checked, mut fails, mut shown) = (0u64, 0u64, 0);
    for n in widths {
        let group: Vec<&Mid> = recs.iter().filter(|m| m.n == n).collect();
        let e = group.len();
        let cat64 = |f: &dyn Fn(&Mid) -> &Vec<i64>| group.iter().flat_map(|m| f(m).iter().copied()).collect::<Vec<i64>>();
        let cat32 = |f: &dyn Fn(&Mid) -> &Vec<i32>| group.iter().flat_map(|m| f(m).iter().copied()).collect::<Vec<i32>>();
        let (mut gd, mut gg) = (cu.upload(&cat64(&|m| &m.gd)).unwrap(), cu.upload(&cat32(&|m| &m.gg)).unwrap());
        let (mut ud, mut ug) = (cu.upload(&cat64(&|m| &m.ud)).unwrap(), cu.upload(&cat32(&|m| &m.ug)).unwrap());
        let z = |b: usize| cu.zeros(b * e * n).unwrap_or_else(|er| die(er));
        let (mut ga, mut ua, mut aa, mut ah) = (z(4), z(4), z(4), z(4));
        let (mut g9, mut u9, mut act) = (z(2), z(2), z(8));
        let mut se = cu.zeros(2 * e * (n / 32)).unwrap_or_else(|er| die(er));
        let mut st = cu.zeros(MID_STATS * e).unwrap_or_else(|er| die(er));
        let mut er = cu.zeros(4 * e).unwrap_or_else(|er| die(er));
        let mut ni = n as i32;
        run(cu.launch(k5, e as u32, K5_THREADS, &mut [
            arg(&mut gd), arg(&mut gg), arg(&mut ud), arg(&mut ug), arg(&mut ni), arg(&mut t4), arg(&mut sg), arg(&mut t25),
            arg(&mut ga), arg(&mut ua), arg(&mut g9), arg(&mut u9), arg(&mut act), arg(&mut aa), arg(&mut ah), arg(&mut se),
            arg(&mut st), arg(&mut er),
        ]));
        run(cu.sync());
        let got_ahat: Vec<i32> = cu.download(ah, e * n).unwrap();
        let got_se: Vec<i16> = cu.download(se, e * (n / 32)).unwrap();
        let got_st: Vec<u8> = cu.download(st, MID_STATS * e).unwrap();
        let got_er: Vec<i32> = cu.download(er, e).unwrap();
        for (k, m) in group.iter().enumerate() {
            let s = &got_st[k * MID_STATS..(k + 1) * MID_STATS];
            let u64at = |o: usize| u64::from_le_bytes(s[o..o + 8].try_into().unwrap());
            let i32at = |o: usize| i32::from_le_bytes(s[o..o + 4].try_into().unwrap());
            // The maxima exactly as the host's Sites computes them (observe_amax, observe_amax_int).
            let mut store: Option<f64> = None;
            for j in 0..3 {
                let amax = (u64at(24 + 16 * j) as u128) | ((u64at(32 + 16 * j) as u128) << 64);
                if amax == 0 {
                    continue;
                }
                let v = amax as f64 * (i32at(72 + 4 * j) as f64).exp2();
                store = Some(store.map_or(v, |w| if v > w { v } else { w }));
            }
            let q69 = (0..2).map(|j| (u64at(88 + 8 * j) as i64).unsigned_abs() as f64 * (-9f64).exp2()).fold(0.0f64, |a, v| if v > a { v } else { a });
            let mut why = String::new();
            if got_er[k] != 0 {
                why = "a bound the machine asserts was hit".into();
            } else if got_ahat[k * n..(k + 1) * n] != m.ahat[..] {
                let i = (0..n).find(|&i| got_ahat[k * n + i] != m.ahat[i]).unwrap();
                why = format!("ahat[{i}] {} machine {}", got_ahat[k * n + i], m.ahat[i]);
            } else if got_se[k * (n / 32)..(k + 1) * (n / 32)] != m.se[..] {
                why = "scale_exps differ".into();
            } else if (u64at(0), u64at(8), u64at(16)) != (m.sat, m.fixed, m.clamp) {
                why = format!("counters {:?} machine {:?}", (u64at(0), u64at(8), u64at(16)), (m.sat, m.fixed, m.clamp));
            } else if store.map(f64::to_bits) != m.store {
                why = format!("af1_store max {store:?} machine bits {:?}", m.store);
            } else if Some(q69.to_bits()) != m.q69 {
                why = format!("af1_q69_preclamp max {q69} machine bits {:?}", m.q69);
            }
            checked += 1;
            if !why.is_empty() {
                fails += 1;
                if shown < 5 {
                    println!("MISMATCH K5 width {n} record {k}: {why}");
                    shown += 1;
                }
            }
        }
        for p in [gd, gg, ud, ug, ga, ua, aa, ah, g9, u9, act, se, st, er] {
            run(cu.free(p));
        }
    }
    for p in [t4, sg, t25] {
        run(cu.free(p));
    }
    println!("K5: {checked} records checked, {fails} fail");
    (checked, fails)
}

/// One R record of `kda_vectors.bin` (tests/exact.rs `kda_record`).
struct Kda {
    dk: usize,
    dv: usize,
    sk_rshr: u32,
    v_align: u32,
    st: Vec<i32>,
    alpha: Vec<u16>,
    beta: u16,
    k: Vec<i16>,
    q: Vec<i16>,
    v: Vec<i32>,
    want_st: Vec<i32>,
    want_o: Vec<i64>,
    want_sat: u64,
    want_amax: i64,
}

/// K6 on the R vectors: every record of one (dk, dv, shifts) in ONE launch, a block a head. Returns the records compared and the failing ones.
fn check_k6(cu: &Cuda, k6: *mut std::ffi::c_void, path: &str) -> (u64, u64) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| die(format!("{path}: {e}")));
    let mut r = Rd(&bytes, 0, path);
    if r.take(8) != b"K3QRV1\0\0" {
        die(format!("{path}: not an R vectors file"));
    }
    let mut recs: Vec<Kda> = Vec::new();
    loop {
        match r.u8() {
            0 => break,
            b'R' => {}
            t => die(format!("{path}: unknown record {t}")),
        }
        let (dk, dv) = (r.u32() as usize, r.u32() as usize);
        let (sk_rshr, v_align) = (r.u32(), r.u32());
        let st = r.i32s(dk * dv);
        let alpha = r.u16s(dk);
        let beta = r.u16s(1)[0];
        let (k, q) = (r.i16s(dk), r.i16s(dk));
        let v = r.i32s(dv);
        let want_st = r.i32s(dk * dv);
        let want_o = r.i64s(dv);
        let want_sat = r.u64();
        let want_amax = r.i64s(1)[0];
        recs.push(Kda { dk, dv, sk_rshr, v_align, st, alpha, beta, k, q, v, want_st, want_o, want_sat, want_amax });
    }
    let run = |r: Result<(), String>| r.unwrap_or_else(|e| die(e));
    let mut shapes: Vec<(usize, usize, u32, u32)> = recs.iter().map(|x| (x.dk, x.dv, x.sk_rshr, x.v_align)).collect();
    shapes.sort();
    shapes.dedup();
    let (mut checked, mut fails, mut shown) = (0u64, 0u64, 0);
    for (dk, dv, skr, va) in shapes {
        let group: Vec<&Kda> = recs.iter().filter(|x| (x.dk, x.dv, x.sk_rshr, x.v_align) == (dk, dv, skr, va)).collect();
        let h = group.len();
        let st: Vec<i32> = group.iter().flat_map(|x| x.st.iter().copied()).collect();
        let alpha: Vec<u16> = group.iter().flat_map(|x| x.alpha.iter().copied()).collect();
        let beta: Vec<u16> = group.iter().map(|x| x.beta).collect();
        let k: Vec<i16> = group.iter().flat_map(|x| x.k.iter().copied()).collect();
        let q: Vec<i16> = group.iter().flat_map(|x| x.q.iter().copied()).collect();
        let v: Vec<i32> = group.iter().flat_map(|x| x.v.iter().copied()).collect();
        let (mut ds, mut da, mut db) = (cu.upload(&st).unwrap(), cu.upload(&alpha).unwrap(), cu.upload(&beta).unwrap());
        let (mut dkk, mut dq, mut dvv) = (cu.upload(&k).unwrap(), cu.upload(&q).unwrap(), cu.upload(&v).unwrap());
        let mut o = cu.zeros(8 * h * dv).unwrap_or_else(|e| die(e));
        let mut am = cu.zeros(8 * h).unwrap_or_else(|e| die(e));
        let mut sa = cu.zeros(8 * h).unwrap_or_else(|e| die(e));
        let (mut dki, mut dvi, mut s1, mut s2) = (dk as i32, dv as i32, skr, va);
        let block = (dv.next_power_of_two() as u32).min(THREADS);
        run(cu.launch(k6, h as u32, block, &mut [
            arg(&mut ds), arg(&mut dki), arg(&mut dvi), arg(&mut da), arg(&mut db), arg(&mut dkk), arg(&mut dq), arg(&mut dvv),
            arg(&mut s1), arg(&mut s2), arg(&mut o), arg(&mut am), arg(&mut sa),
        ]));
        run(cu.sync());
        let got_st: Vec<i32> = cu.download(ds, h * dk * dv).unwrap();
        let got_o: Vec<i64> = cu.download(o, h * dv).unwrap();
        let got_am: Vec<i64> = cu.download(am, h).unwrap();
        let got_sa: Vec<u64> = cu.download(sa, h).unwrap();
        for (i, x) in group.iter().enumerate() {
            let n = dk * dv;
            let why = if got_st[i * n..(i + 1) * n] != x.want_st[..] {
                let e = (0..n).find(|&e| got_st[i * n + e] != x.want_st[e]).unwrap();
                format!("state[{e}] {} machine {}", got_st[i * n + e], x.want_st[e])
            } else if got_o[i * dv..(i + 1) * dv] != x.want_o[..] {
                "o differs".to_string()
            } else if (got_sa[i], got_am[i]) != (x.want_sat, x.want_amax) {
                format!("sat/amax {:?} machine {:?}", (got_sa[i], got_am[i]), (x.want_sat, x.want_amax))
            } else {
                String::new()
            };
            checked += 1;
            if !why.is_empty() {
                fails += 1;
                if shown < 5 {
                    println!("MISMATCH K6 shape {dk}x{dv} head {i}: {why}");
                    shown += 1;
                }
            }
        }
        for p in [ds, da, db, dkk, dq, dvv, o, am, sa] {
            run(cu.free(p));
        }
    }
    println!("K6: {checked} records checked, {fails} fail");
    (checked, fails)
}

/// K2B on the K2B vectors (`tests/exact.rs` writes them from the machine's `RawRows::to_af1`;
/// `c/check_af1b.c` documents the format), each batch in one launch, a block a vector.
fn check_k2b(cu: &Cuda, k2b: *mut std::ffi::c_void, batches: &[Af1Batch]) -> (u64, u64) {
    let run = |r: Result<(), String>| r.unwrap_or_else(|e| die(e));
    let (mut checked, mut fails, mut shown) = (0u64, 0u64, 0);
    for (b, batch) in batches.iter().enumerate() {
        let Af1Batch { vecs, n, dots, grids, want, obs: wobs } = batch;
        let (vecs, n) = (*vecs, *n);
        let (mut dd, mut dg) = (cu.upload(dots).unwrap(), cu.upload(grids).unwrap());
        let z = |bytes: usize| cu.zeros(bytes).unwrap_or_else(|e| die(e));
        let (mut out, mut base, mut sat, mut lo, mut hi, mut gm, mut er) =
            (z(4 * vecs * n), z(4 * vecs), z(8 * vecs), z(8 * vecs), z(8 * vecs), z(4 * vecs), z(4 * vecs));
        let mut ni = n as i32;
        run(cu.launch(k2b, vecs as u32, THREADS, &mut [
            arg(&mut dd), arg(&mut dg), arg(&mut ni), arg(&mut out), arg(&mut base), arg(&mut sat), arg(&mut lo),
            arg(&mut hi), arg(&mut gm), arg(&mut er),
        ]));
        run(cu.sync());
        let got: Vec<i32> = cu.download(out, vecs * n).unwrap();
        let gb: Vec<i32> = cu.download(base, vecs).unwrap();
        let gs: Vec<u64> = cu.download(sat, vecs).unwrap();
        let (gl, gh): (Vec<u64>, Vec<u64>) = (cu.download(lo, vecs).unwrap(), cu.download(hi, vecs).unwrap());
        let gg: Vec<i32> = cu.download(gm, vecs).unwrap();
        let ge: Vec<i32> = cu.download(er, vecs).unwrap();
        for k in 0..vecs {
            let ok = got[k * n..(k + 1) * n] == want[k * n..(k + 1) * n] && (gb[k], gs[k], gl[k], gh[k], gg[k]) == wobs[k] && ge[k] == 0;
            checked += 1;
            if !ok {
                fails += 1;
                if shown < 5 {
                    println!("MISMATCH K2B batch {b} vector {k} (n {n}): got base/sat/lo/hi/gmin {:?} err {} machine {:?}",
                             (gb[k], gs[k], gl[k], gh[k], gg[k]), ge[k], wobs[k]);
                    shown += 1;
                }
            }
        }
        for p in [dd, dg, out, base, sat, lo, hi, gm, er] {
            run(cu.free(p));
        }
    }
    println!("K2B: {checked} vectors checked, {fails} fail");
    (checked, fails)
}

/// K8 on the norm vectors' N records (`tests/exact.rs` writes them from the machine's own `rmsnorm`;
/// `c/check_norm.c` documents the format), each launched as TWO heads (a unit gate, then varied gates with every 7th far
/// out of range), as the emulated check does. Head 1's gated values are checked against the MACHINE's own
/// `kf19_scale_q115` of the machine's normed values. G and Q records are the header's functions alone: the CPU checks them.
fn check_k8(cu: &Cuda, k8: *mut std::ffi::c_void, path: &str) -> (u64, u64) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| die(format!("{path}: {e}")));
    let mut r = Rd(&bytes, 0, path);
    if r.take(8) != b"K3QNV1\0\0" {
        die(format!("{path}: not a norm vectors file"));
    }
    let run = |x: Result<(), String>| x.unwrap_or_else(|e| die(e));
    let (mut checked, mut fails, mut shown, mut rec) = (0u64, 0u64, 0, 0u64);
    loop {
        match r.u8() {
            0 => break,
            b'G' => {
                r.take(4 + 8 + 4 + 8);
                continue;
            }
            b'Q' => {
                r.take(32);
                continue;
            }
            b'N' => {}
            t => die(format!("{path}: unknown record {t}")),
        }
        rec += 1;
        let n = r.u32() as usize;
        let (e, e_w, out_grid, eps_e_min) = (r.i32s(1)[0], r.i32s(1)[0], r.i32s(1)[0], r.i32s(1)[0]);
        let eps_den = r.u64();
        let vals = r.i64s(n);
        let w = r.i16s(n);
        let want = r.i32s(n);
        let (floor_w, vlo, vhi) = (r.u64(), r.u64(), r.u64());
        let _bits = r.u32();
        let sat_w = r.u64();
        let amax_present = r.u8();
        let amax_bits = r.u64();
        let o: Vec<i64> = vals.iter().chain(&vals).copied().collect();
        let gate: Vec<i64> = (0..n)
            .map(|_| 32768i64)
            .chain((0..n).map(|i| if i % 7 == 3 { 1i64 << 40 } else { ((i as u64 * 2654435761 + rec * 40503) % 32769) as i64 }))
            .collect();
        let (mut d_o, mut d_w, mut d_g) = (cu.upload(&o).unwrap(), cu.upload(&w).unwrap(), cu.upload(&gate).unwrap());
        let z = |b: usize| cu.zeros(b).unwrap_or_else(|e| die(e));
        let (mut on, mut gated, mut obs, mut errs) = (z(8 * n), z(8 * n), z(128), z(8));
        let (mut dvi, mut ei, mut ewi, mut og, mut emin, mut den) = (n as i32, e, e_w, out_grid, eps_e_min, eps_den);
        let block = (n.next_power_of_two() as u32).min(THREADS);
        run(cu.launch(k8, 2, block, &mut [
            arg(&mut d_o), arg(&mut dvi), arg(&mut ei), arg(&mut d_w), arg(&mut ewi), arg(&mut og), arg(&mut emin), arg(&mut den),
            arg(&mut d_g), arg(&mut on), arg(&mut gated), arg(&mut obs), arg(&mut errs),
        ]));
        run(cu.sync());
        let g_on: Vec<i32> = cu.download(on, 2 * n).unwrap();
        let g_gt: Vec<i32> = cu.download(gated, 2 * n).unwrap();
        let g_ob: Vec<u64> = cu.download(obs, 16).unwrap();
        let g_er: Vec<i32> = cu.download(errs, 2).unwrap();
        let mut why = String::new();
        for h in 0..2 {
            let ob = &g_ob[h * 8..(h + 1) * 8];
            let mut gsat = 0u64;
            let want_gt: Vec<i32> = (0..n).map(|i| kanonic_machine::ops::kf19_scale_q115(want[i], gate[h * n + i], &mut gsat)).collect();
            let amax_f = (ob[4] as f64 * (out_grid as f64).exp2()).to_bits();
            why = if g_er[h] != 0 {
                format!("head {h}: a bound the machine asserts was hit")
            } else if g_on[h * n..(h + 1) * n] != want[..] {
                format!("head {h}: the normed values")
            } else if g_gt[h * n..(h + 1) * n] != want_gt[..] {
                format!("head {h}: the gated values")
            } else if (ob[0], ob[1], ob[2], ob[3]) != (floor_w, vlo, vhi, sat_w) {
                format!("head {h}: floor/v/rms_out {:?} machine {:?}", (ob[0], ob[1], ob[2], ob[3]), (floor_w, vlo, vhi, sat_w))
            } else if ob[5] != amax_present as u64 || (amax_present == 1 && amax_f != amax_bits) {
                format!("head {h}: the amax observation")
            } else if ob[6] != gsat {
                format!("head {h}: gate saturations {} machine {gsat}", ob[6])
            } else {
                String::new()
            };
            if !why.is_empty() {
                break;
            }
        }
        checked += 1;
        if !why.is_empty() {
            fails += 1;
            if shown < 5 {
                println!("MISMATCH K8 record {rec} (n {n}, e {e}): {why}");
                shown += 1;
            }
        }
        for p in [d_o, d_w, d_g, on, gated, obs, errs] {
            run(cu.free(p));
        }
    }
    println!("K8: {checked} records checked, {fails} fail");
    (checked, fails)
}

/// K5D (the dense middle) on the D vectors (`tests/exact.rs` writes them from the machine's own `mlp_bf16`
/// conversions; `c/check_mid.c` documents the format), one launch a record; then the grids kernel on the record's base.
fn check_k5d(cu: &Cuda, k5d: *mut std::ffi::c_void, kgr: *mut std::ffi::c_void, path: &str) -> (u64, u64) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| die(format!("{path}: {e}")));
    let mut r = Rd(&bytes, 0, path);
    if r.take(8) != b"K3QDV1\0\0" || r.u8() != b'L' {
        die(format!("{path}: not a D vectors file with tables"));
    }
    let tanh4 = r.i16s(65536);
    let sig = r.u16s(65536);
    let tanh25 = r.i16s(65536);
    let run = |x: Result<(), String>| x.unwrap_or_else(|e| die(e));
    let (mut t4, mut sg, mut t25) = (cu.upload(&tanh4).unwrap(), cu.upload(&sig).unwrap(), cu.upload(&tanh25).unwrap());
    let (mut checked, mut fails, mut shown) = (0u64, 0u64, 0);
    loop {
        match r.u8() {
            0 => break,
            b'D' => {}
            t => die(format!("{path}: unknown record {t}")),
        }
        let n = r.u32() as usize;
        let (gd, gg) = (r.i64s(n), r.i32s(n));
        let (ud, ug) = (r.i64s(n), r.i32s(n));
        let want = r.i32s(n);
        let want_base = r.i32s(1)[0];
        let (want_sat, want_fixed) = (r.u64(), r.u64());
        let store_w = if r.u8() == 1 { Some(r.u64()) } else { r.u64(); None };
        let q69_w = if r.u8() == 1 { Some(r.u64()) } else { r.u64(); None };
        let z = |b: usize| cu.zeros(b).unwrap_or_else(|e| die(e));
        let (mut dgd, mut dgg, mut dud, mut dug) = (cu.upload(&gd).unwrap(), cu.upload(&gg).unwrap(), cu.upload(&ud).unwrap(), cu.upload(&ug).unwrap());
        let (mut ga, mut ua, mut g9, mut u9, mut act, mut aa) = (z(4 * n), z(4 * n), z(2 * n), z(2 * n), z(8 * n), z(4 * n));
        let (mut ab, mut st, mut er) = (z(4), z(MID_STATS), z(4));
        let mut ni = n as i32;
        run(cu.launch(k5d, 1, K5_THREADS, &mut [
            arg(&mut dgd), arg(&mut dgg), arg(&mut dud), arg(&mut dug), arg(&mut ni), arg(&mut t4), arg(&mut sg), arg(&mut t25),
            arg(&mut ga), arg(&mut ua), arg(&mut g9), arg(&mut u9), arg(&mut act), arg(&mut aa), arg(&mut ab), arg(&mut st),
            arg(&mut er),
        ]));
        // The grids kernel on a probe of row exponents, against this record's base.
        let er_rows: Vec<i32> = (0..n as i32).map(|x| x % 61 - 30).collect();
        let (mut d_er, mut d_gr) = (cu.upload(&er_rows).unwrap(), z(4 * n));
        run(cu.launch(kgr, 1, THREADS, &mut [arg(&mut d_er), arg(&mut ab), arg(&mut ni), arg(&mut d_gr)]));
        run(cu.sync());
        let got: Vec<i32> = cu.download(aa, n).unwrap();
        let got_base: Vec<i32> = cu.download(ab, 1).unwrap();
        let s: Vec<u8> = cu.download(st, MID_STATS).unwrap();
        let got_er: Vec<i32> = cu.download(er, 1).unwrap();
        let got_gr: Vec<i32> = cu.download(d_gr, n).unwrap();
        let u64at = |o: usize| u64::from_le_bytes(s[o..o + 8].try_into().unwrap());
        let i32at = |o: usize| i32::from_le_bytes(s[o..o + 4].try_into().unwrap());
        let mut store: Option<f64> = None;
        for j in 0..3 {
            let amax = (u64at(24 + 16 * j) as u128) | ((u64at(32 + 16 * j) as u128) << 64);
            if amax != 0 {
                let v = amax as f64 * (i32at(72 + 4 * j) as f64).exp2();
                store = Some(store.map_or(v, |w| if v > w { v } else { w }));
            }
        }
        let q69 = (0..2).map(|j| (u64at(88 + 8 * j) as i64).unsigned_abs() as f64 * (-9f64).exp2()).fold(0.0f64, |a, v| if v > a { v } else { a });
        let why = if got_er[0] != 0 {
            "a bound the machine asserts was hit".to_string()
        } else if got != want {
            "the activation's AF1 values".to_string()
        } else if got_base[0] != want_base {
            format!("base {} machine {want_base}", got_base[0])
        } else if (u64at(0), u64at(8)) != (want_sat, want_fixed) {
            format!("counters {:?} machine {:?}", (u64at(0), u64at(8)), (want_sat, want_fixed))
        } else if store.map(f64::to_bits) != store_w || Some(q69.to_bits()) != q69_w {
            "the observed maxima".to_string()
        } else if (0..n).any(|i| got_gr[i] != er_rows[i] + want_base) {
            "the grids kernel".to_string()
        } else {
            String::new()
        };
        checked += 1;
        if !why.is_empty() {
            fails += 1;
            if shown < 5 {
                println!("MISMATCH K5D record {checked} (n {n}): {why}");
                shown += 1;
            }
        }
        for p in [dgd, dgg, dud, dug, ga, ua, g9, u9, act, aa, ab, st, er, d_er, d_gr] {
            run(cu.free(p));
        }
    }
    for p in [t4, sg, t25] {
        run(cu.free(p));
    }
    println!("K5D: {checked} records checked, {fails} fail");
    (checked, fails)
}

/// The block counts every multi-block check runs at: one block (equal to the single-block kernel), two, seven (does not
/// divide the vector widths), and 64 (real use).
const MULTI_G: [usize; 4] = [1, 2, 7, 64];

/// K2M (one vector over G blocks, three launches) on the K2B vectors, vector by vector at every G of
/// `MULTI_G`, against the machine's own `RawRows::to_af1` (the values, the base, the saturations, the observation).
fn check_k2m(cu: &Cuda, k: [*mut std::ffi::c_void; 3], batches: &[Af1Batch]) -> (u64, u64) {
    let run = |r: Result<(), String>| r.unwrap_or_else(|e| die(e));
    let (mut checked, mut fails, mut shown) = (0u64, 0u64, 0);
    for (b, batch) in batches.iter().enumerate() {
        let Af1Batch { vecs, n, dots, grids, want, obs: wobs } = batch;
        let (vecs, n) = (*vecs, *n);
        for v in 0..vecs {
            let (mut dd, mut dg) = (cu.upload(&dots[v * n..(v + 1) * n]).unwrap(), cu.upload(&grids[v * n..(v + 1) * n]).unwrap());
            for g in MULTI_G {
                let z = |bytes: usize| cu.zeros(bytes).unwrap_or_else(|e| die(e));
                let (mut pf, mut pg, mut pl, mut ph) = (z(4 * g), z(4 * g), z(8 * g), z(8 * g));
                let (mut out, mut base, mut lo, mut hi, mut gm, mut sat, mut er) = (z(4 * n), z(4), z(8), z(8), z(4), z(8), z(4));
                let (mut ni, mut gi) = (n as i32, g as i32);
                run(cu.launch(k[0], g as u32, THREADS, &mut [arg(&mut dd), arg(&mut dg), arg(&mut ni), arg(&mut gi), arg(&mut pf), arg(&mut pg)]));
                run(cu.launch(k[1], g as u32, THREADS, &mut [
                    arg(&mut dd), arg(&mut dg), arg(&mut ni), arg(&mut gi), arg(&mut pf), arg(&mut pg), arg(&mut pl), arg(&mut ph), arg(&mut er),
                ]));
                run(cu.launch(k[2], g as u32, THREADS, &mut [
                    arg(&mut dd), arg(&mut dg), arg(&mut ni), arg(&mut gi), arg(&mut pf), arg(&mut pg), arg(&mut pl), arg(&mut ph), arg(&mut out),
                    arg(&mut base), arg(&mut lo), arg(&mut hi), arg(&mut gm), arg(&mut sat), arg(&mut er),
                ]));
                run(cu.sync());
                let got: Vec<i32> = cu.download(out, n).unwrap();
                let gobs = (
                    cu.download::<i32>(base, 1).unwrap()[0],
                    cu.download::<u64>(sat, 1).unwrap()[0],
                    cu.download::<u64>(lo, 1).unwrap()[0],
                    cu.download::<u64>(hi, 1).unwrap()[0],
                    cu.download::<i32>(gm, 1).unwrap()[0],
                );
                let ge = cu.download::<i32>(er, 1).unwrap()[0];
                checked += 1;
                if got[..] != want[v * n..(v + 1) * n] || gobs != wobs[v] || ge != 0 {
                    fails += 1;
                    if shown < 5 {
                        println!("MISMATCH K2M batch {b} vector {v} (n {n}) at G = {g}: got base/sat/lo/hi/gmin {gobs:?} err {ge} machine {:?}", wobs[v]);
                        shown += 1;
                    }
                }
                for p in [pf, pg, pl, ph, out, base, lo, hi, gm, sat, er] {
                    run(cu.free(p));
                }
            }
            for p in [dd, dg] {
                run(cu.free(p));
            }
        }
    }
    println!("K2M: {checked} vector-launches checked (G = {MULTI_G:?}), {fails} fail");
    (checked, fails)
}

/// The multi-block dense middle on the D records at every G of `MULTI_G`, chained as the backend chains it:
/// K2M (g), K2M (u), the element-wise pass, the activation's store. Checked against the machine's own conversions (the
/// D record: the activation's values and base, the counters, the observed maxima), as `check_k5d` checks K5D.
fn check_mid_multi(cu: &Cuda, k2m: [*mut std::ffi::c_void; 3], kmid: [*mut std::ffi::c_void; 2], path: &str) -> (u64, u64) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| die(format!("{path}: {e}")));
    let mut r = Rd(&bytes, 0, path);
    if r.take(8) != b"K3QDV1\0\0" || r.u8() != b'L' {
        die(format!("{path}: not a D vectors file with tables"));
    }
    let tanh4 = r.i16s(65536);
    let sig = r.u16s(65536);
    let tanh25 = r.i16s(65536);
    let run = |x: Result<(), String>| x.unwrap_or_else(|e| die(e));
    let (mut t4, mut sg, mut t25) = (cu.upload(&tanh4).unwrap(), cu.upload(&sig).unwrap(), cu.upload(&tanh25).unwrap());
    let (mut checked, mut fails, mut shown, mut rec) = (0u64, 0u64, 0, 0u64);
    loop {
        match r.u8() {
            0 => break,
            b'D' => {}
            t => die(format!("{path}: unknown record {t}")),
        }
        rec += 1;
        let n = r.u32() as usize;
        let (gd, gg) = (r.i64s(n), r.i32s(n));
        let (ud, ug) = (r.i64s(n), r.i32s(n));
        let want = r.i32s(n);
        let want_base = r.i32s(1)[0];
        let (want_sat, want_fixed) = (r.u64(), r.u64());
        let store_w = if r.u8() == 1 { Some(r.u64()) } else { r.u64(); None };
        let q69_w = if r.u8() == 1 { Some(r.u64()) } else { r.u64(); None };
        let (mut dgd, mut dgg, mut dud, mut dug) = (cu.upload(&gd).unwrap(), cu.upload(&gg).unwrap(), cu.upload(&ud).unwrap(), cu.upload(&ug).unwrap());
        for g in MULTI_G {
            let z = |b: usize| cu.zeros(b).unwrap_or_else(|e| die(e));
            let (pf, pg, pl, ph) = (z(4 * g), z(4 * g), z(8 * g), z(8 * g));
            // Per store: values, base, amax lo, amax hi, gmin, sat; one error flag for all.
            let mut st: Vec<[u64; 6]> = Vec::new();
            let mut er = z(4);
            let (mut ga, mut ua) = (z(4 * n), z(4 * n));
            let (mut ni, mut gi) = (n as i32, g as i32);
            let mut k2m_run = |dots: &mut u64, grids: &mut u64, out: &mut u64| -> [u64; 5] {
                let (mut pf2, mut pg2, mut pl2, mut ph2) = (pf, pg, pl, ph);
                let (mut base, mut lo, mut hi, mut gm, mut sat) = (z(4), z(8), z(8), z(4), z(8));
                run(cu.launch(k2m[0], g as u32, THREADS, &mut [arg(dots), arg(grids), arg(&mut ni), arg(&mut gi), arg(&mut pf2), arg(&mut pg2)]));
                run(cu.launch(k2m[1], g as u32, THREADS, &mut [
                    arg(dots), arg(grids), arg(&mut ni), arg(&mut gi), arg(&mut pf2), arg(&mut pg2), arg(&mut pl2), arg(&mut ph2), arg(&mut er),
                ]));
                run(cu.launch(k2m[2], g as u32, THREADS, &mut [
                    arg(dots), arg(grids), arg(&mut ni), arg(&mut gi), arg(&mut pf2), arg(&mut pg2), arg(&mut pl2), arg(&mut ph2), arg(out),
                    arg(&mut base), arg(&mut lo), arg(&mut hi), arg(&mut gm), arg(&mut sat), arg(&mut er),
                ]));
                [base, lo, hi, gm, sat]
            };
            let og = k2m_run(&mut dgd, &mut dgg, &mut ga);
            let ou = k2m_run(&mut dud, &mut dug, &mut ua);
            let (mut act, mut part, mut qs, mut aa, mut ab) = (z(8 * n), z(48 * g), z(8), z(4 * n), z(4));
            let (mut qa, mut alo, mut ahi, mut agr, mut asat) = (z(16), z(8), z(8), z(4), z(8));
            let (mut gb, mut ubb) = (og[0], ou[0]);
            run(cu.launch(kmid[0], g as u32, THREADS, &mut [
                arg(&mut ga), arg(&mut gb), arg(&mut ua), arg(&mut ubb), arg(&mut ni), arg(&mut gi), arg(&mut t4), arg(&mut sg),
                arg(&mut t25), arg(&mut act), arg(&mut part), arg(&mut qs), arg(&mut er),
            ]));
            run(cu.launch(kmid[1], g as u32, THREADS, &mut [
                arg(&mut act), arg(&mut ni), arg(&mut gi), arg(&mut part), arg(&mut aa), arg(&mut ab), arg(&mut qa), arg(&mut alo),
                arg(&mut ahi), arg(&mut agr), arg(&mut asat), arg(&mut er),
            ]));
            run(cu.sync());
            let u1 = |b: u64| cu.download::<u64>(b, 1).unwrap()[0];
            let i1 = |b: u64| cu.download::<i32>(b, 1).unwrap()[0];
            for o in [og, ou] {
                st.push([u1(o[1]), u1(o[2]), i1(o[3]) as i64 as u64, u1(o[4]), 0, 0]);
            }
            st.push([u1(alo), u1(ahi), i1(agr) as i64 as u64, u1(asat), 0, 0]);
            let got: Vec<i32> = cu.download(aa, n).unwrap();
            let got_base = i1(ab);
            let ge = i1(er);
            let sat_sum = st.iter().map(|s| s[3]).sum::<u64>();
            let q69_sat = u1(qs);
            // The observed maxima as `check_k5d` reads them: the largest store amax in real units; the larger Q6.9 amax.
            let mut store: Option<f64> = None;
            for s in &st {
                let amax = (s[0] as u128) | ((s[1] as u128) << 64);
                if amax != 0 {
                    let v = amax as f64 * (s[2] as i64 as i32 as f64).exp2();
                    store = Some(store.map_or(v, |w| if v > w { v } else { w }));
                }
            }
            let qv: Vec<i64> = cu.download(qa, 2).unwrap();
            let q69 = qv.iter().map(|&v| v.unsigned_abs() as f64 * (-9f64).exp2()).fold(0.0f64, |a, v| if v > a { v } else { a });
            let why = if ge != 0 {
                "a bound the machine asserts was hit".to_string()
            } else if got != want {
                "the activation's AF1 values".to_string()
            } else if got_base != want_base {
                format!("base {got_base} machine {want_base}")
            } else if (sat_sum, q69_sat) != (want_sat, want_fixed) {
                format!("counters {:?} machine {:?}", (sat_sum, q69_sat), (want_sat, want_fixed))
            } else if store.map(f64::to_bits) != store_w || Some(q69.to_bits()) != q69_w {
                "the observed maxima".to_string()
            } else {
                String::new()
            };
            checked += 1;
            if !why.is_empty() {
                fails += 1;
                if shown < 5 {
                    println!("MISMATCH K5M record {rec} (n {n}) at G = {g}: {why}");
                    shown += 1;
                }
            }
            for p in [pf, pg, pl, ph, er, ga, ua, act, part, qs, aa, ab, qa, alo, ahi, agr, asat] {
                run(cu.free(p));
            }
            for o in [og, ou] {
                for p in o {
                    run(cu.free(p));
                }
            }
        }
        for p in [dgd, dgg, dud, dug] {
            run(cu.free(p));
        }
    }
    for p in [t4, sg, t25] {
        run(cu.free(p));
    }
    println!("K5M: {checked} record-launches checked (G = {MULTI_G:?}), {fails} fail");
    (checked, fails)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn every_argument_is_a_known_flag_given_once_with_its_file() {
        assert_eq!(known_arguments(&args(&["--ptx", "p", "--vectors", "v"])), Ok(()));
        let all: Vec<&str> = FILE_FLAGS.iter().flat_map(|f| [*f, "file"]).chain(["--bench"]).collect();
        assert_eq!(known_arguments(&args(&all)), Ok(()), "every flag at once");
        assert_eq!(known_arguments(&args(&["--bench", "--ptx", "p"])), Ok(()), "the order is free");
        // The first and the last position, and each way an argument is not read.
        assert_eq!(known_arguments(&args(&["--afm1", "x", "--ptx", "p"])), Err("unknown argument --afm1".into()));
        assert_eq!(known_arguments(&args(&["--ptx", "p", "stray"])), Err("unknown argument stray".into()));
        assert_eq!(known_arguments(&args(&["--ptx", "p", "--densem"])), Err("--densem takes a file".into()));
        assert_eq!(known_arguments(&args(&["--ptx", "--vectors", "v"])), Err("--ptx takes a file".into()));
        assert_eq!(known_arguments(&args(&["--mid", "a", "--mid", "b"])), Err("--mid is given twice".into()));
        assert_eq!(known_arguments(&args(&["--bench", "--bench"])), Err("--bench is given twice".into()));
        for flag in FILE_FLAGS {
            assert_eq!(known_arguments(&args(&[flag])), Err(format!("{flag} takes a file")), "{flag} alone");
        }
    }

    #[test]
    fn a_family_that_compared_nothing_has_no_verdict() {
        assert!(checked_something("K5 (--mid)", 0).unwrap_err().contains("K5 (--mid) checked nothing"));
        assert_eq!(checked_something("K5 (--mid)", 1), Ok(()));
        assert_eq!(checked_something("K1", u64::MAX), Ok(()));
    }
}
