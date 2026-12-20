//! The C header's K1, K2 and K3 against the Rust machine.
//!
//! The vectors are written by the machine's OWN functions (`matmul_bf16`, `RawRows::to_af1`, `matmul_mxfp4`), from the
//! fixture's real tensors and from random and adversarial inputs. The hard cases are counted here, independently of
//! the C code. The checker is compiled with the installed `gcc` and run as a separate process. Opt-in (`--ignored`):
//! it needs a C compiler.

use std::path::{Path, PathBuf};
use std::process::Command;
use kanonic_load::weights::{Int16Tensor, Mxfp4Tensor, Operand};
use kanonic_machine::model::Model;
use kanonic_machine::ops::{
    af1_store_i64, af1_to_mxfp8, af1_to_q69, kda_head_step, matmul_bf16, matmul_mxfp4, regrid_i128, situ_glu, Af1,
    Mxfp8Vec, RawRows, SK_RSHR, V_TO_SK_ALIGN,
};
use kanonic_machine::sites::Sites;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % ((hi - lo + 1) as u64)) as i64
    }
}

#[derive(Default)]
struct Hard {
    k2_zero_rows: u64,
    k2_carry: u64,
    k2_sat: u64,
    k2_e_max: u64,
    k2_e_min: u64,
    k3_ties: u64,
    k3_clamped: u64,
}

struct Out(Vec<u8>);
impl Out {
    fn u8(&mut self, v: u8) { self.0.push(v); }
    fn u32(&mut self, v: u32) { self.0.extend_from_slice(&v.to_le_bytes()); }
    fn i32(&mut self, v: i32) { self.0.extend_from_slice(&v.to_le_bytes()); }
    fn i64(&mut self, v: i64) { self.0.extend_from_slice(&v.to_le_bytes()); }
    fn u64(&mut self, v: u64) { self.0.extend_from_slice(&v.to_le_bytes()); }
    fn i16s(&mut self, v: &[i16]) { v.iter().for_each(|x| self.0.extend_from_slice(&x.to_le_bytes())); }
    fn i32s(&mut self, v: &[i32]) { v.iter().for_each(|x| self.0.extend_from_slice(&x.to_le_bytes())); }
}

/// A K1 record and the K2 record of its output.
fn k1_and_k2(o: &mut Out, h: &mut Hard, w: &Int16Tensor, x: &Af1, rows: usize) {
    let w = Int16Tensor { shape: vec![rows, w.cols], rows, cols: w.cols, q: w.q[..rows * w.cols].to_vec(), e_rows: w.e_rows[..rows].to_vec(), per_tensor: false };
    let raw = matmul_bf16(&w, x);
    o.u8(1);
    o.u32(rows as u32);
    o.u32(w.cols as u32);
    o.i32(x.e);
    o.i32s(&x.vals);
    for r in 0..rows {
        o.i32(w.e_rows[r]);
        o.i16s(&w.q[r * w.cols..(r + 1) * w.cols]);
        o.i64(raw.dots[r]);
        o.i32(raw.grids[r]);
    }
    k2(o, h, &raw);
}

/// A K2 record: the machine's own `to_af1`, and the hard cases it hit, counted from the exact values.
fn k2(o: &mut Out, h: &mut Hard, raw: &RawRows) {
    let mut sites = Sites::new();
    let a = raw.to_af1(&mut sites);
    o.u8(2);
    o.u32(raw.dots.len() as u32);
    raw.dots.iter().for_each(|&d| o.i64(d));
    o.i32s(&raw.grids);
    o.i32s(&a.vals);
    o.i32(a.e);
    o.u64(sites.af1_store_sat);
    h.k2_sat += sites.af1_store_sat;
    h.k2_zero_rows += raw.dots.iter().filter(|&&d| d == 0).count() as u64;
    if raw.dots.iter().any(|&d| d != 0) {
        let e = a.e + 7;
        h.k2_e_max += (e == 24) as u64;
        h.k2_e_min += (e == -40) as u64;
        let gmin = raw.dots.iter().zip(&raw.grids).filter(|(d, _)| **d != 0).map(|(_, g)| *g).min().unwrap();
        for (&d, &g) in raw.dots.iter().zip(&raw.grids) {
            if d == 0 {
                continue;
            }
            let v = (d as i128) << (g - gmin) as u32;
            // The carry: some exponent's rounding of the exact value lands on exactly 2^15, so the next one is used.
            for x in 0..7 {
                let q = regrid_i128(v, gmin, a.e + x);
                if q.unsigned_abs() == 1 << 15 {
                    h.k2_carry += 1;
                    break;
                }
                if q.unsigned_abs() < 1 << 15 {
                    break;
                }
            }
        }
    }
}

/// A K3 record over `rows` rows of `w` against `x`.
fn k3(o: &mut Out, h: &mut Hard, w: &Mxfp4Tensor, x: &Mxfp8Vec, rows: usize) {
    let nb = w.cols / 32;
    let w = Mxfp4Tensor::from_doubled(vec![rows, w.cols], rows, w.cols, w.code_range(0, rows * w.cols).into_owned(), w.scale_exps[..rows * nb].to_vec());
    let mut sites = Sites::new();
    let raw = matmul_mxfp4(&w, x, &mut sites);
    h.k3_clamped += sites.align_clamp_hits;
    o.u8(3);
    o.u32(rows as u32);
    o.u32(w.cols as u32);
    o.i32s(&x.ahat);
    o.i16s(&x.scale_exps);
    for r in 0..rows {
        w.code_range(r * w.cols, (r + 1) * w.cols).iter().for_each(|&c| o.u8(c as u8));
        o.i16s(&w.scale_exps[r * nb..(r + 1) * nb]);
        o.i64(raw.dots[r]);
        o.i32(raw.grids[r]);
        // RNE ties on the right shifts, counted from the block sums.
        if raw.dots[r] == 0 && raw.grids[r] == 0 {
            continue;
        }
        for b in 0..nb {
            let s: i64 = (0..32).map(|j| w.code(r * w.cols + b * 32 + j) as i64 * x.ahat[b * 32 + j] as i64).sum();
            if s == 0 {
                continue;
            }
            let g = (w.scale_exps[r * nb + b] as i32 - 1) + (x.scale_exps[b] as i32 - 9);
            let sh = g - raw.grids[r];
            if sh < 0 && sh > -63 {
                let m = 1i64 << (-sh);
                if s.rem_euclid(m) == m / 2 {
                    h.k3_ties += 1;
                }
            }
        }
    }
}

fn random_af1(rng: &mut Lcg, n: usize, bits: i64) -> Af1 {
    let raw: Vec<i64> = (0..n).map(|_| rng.range(-(1 << bits), 1 << bits)).collect();
    af1_store_i64(&raw, -16, &mut Sites::new())
}

fn write_vectors(model: &Model, path: &Path) -> Hard {
    let mut o = Out(b"K3QXV1\0\0".to_vec());
    let mut h = Hard::default();
    let mut rng = Lcg(0x2611_2100_6b33_7167);

    // K1 + K2 on the fixture's real dense tensors: every 2-D int16 tensor of layer 1 (KDA), layer 3 (MLA), and the
    // head's first rows, against a real-magnitude activation of the right width.
    let mut real = 0usize;
    for (name, op) in model.weights.tensors.iter() {
        let Operand::Int16(t) = op else { continue };
        let wanted = name.starts_with("model.layers.1.") || name.starts_with("model.layers.3.") || name == "lm_head.weight";
        if !wanted || t.rows < 2 || t.per_tensor {
            continue;
        }
        let x = random_af1(&mut rng, t.cols, 22);
        k1_and_k2(&mut o, &mut h, t, &x, t.rows.min(2048));
        real += 1;
    }
    assert!(real >= 10, "only {real} real dense tensors");

    // K1 + K2 at K3.1's width with random rows, then extremes.
    let cols = 7168;
    let mk = |q: Vec<i16>, e_rows: Vec<i32>| Int16Tensor { shape: vec![e_rows.len(), cols], rows: e_rows.len(), cols, q, e_rows, per_tensor: false };
    let q: Vec<i16> = (0..64 * cols).map(|_| rng.range(-32768, 32767) as i16).collect();
    let e: Vec<i32> = (0..64).map(|_| rng.range(-40, 10) as i32).collect();
    let x = random_af1(&mut rng, cols, 30);
    k1_and_k2(&mut o, &mut h, &mk(q, e), &x, 64);
    let xmax = Af1 { vals: vec![4_194_176; cols], e: -20 };
    let xmin = Af1 { vals: (0..cols).map(|j| if j % 2 == 0 { -4_194_176 } else { 4_194_176 }).collect(), e: -20 };
    let qx: Vec<i16> = (0..4 * cols).map(|j| if (j / cols) % 2 == 0 { -32768 } else { 32767 }).collect();
    k1_and_k2(&mut o, &mut h, &mk(qx.clone(), vec![-5, 3, -14, 0]), &xmax, 4);
    k1_and_k2(&mut o, &mut h, &mk(qx, vec![7, -9, 0, 2]), &xmin, 4);

    // K2 alone: zero vectors, grid spreads, values on the KF19 carry, both exponent clamps and the rail.
    k2(&mut o, &mut h, &RawRows { dots: vec![0; 16], grids: (0..16).collect() });
    for case in 0..400 {
        let n = 1 + (case % 9) as usize;
        let mut dots = Vec::with_capacity(n);
        let mut grids = Vec::with_capacity(n);
        for i in 0..n {
            let k = rng.range(16, 48);
            let d: i64 = match (case + i) % 6 {
                0 => 0,
                // (2^16 − 1)·2^(k−16): RNE to 2^15 at the exponent that would just fit, a carry.
                1 => ((1i64 << 16) - 1) << (k - 16),
                2 => (1i64 << k) - rng.range(0, 3),
                3 => -((((1i64 << 16) - 1) << (k - 16)) + rng.range(0, 1)),
                _ => rng.range(-(1i64 << k), 1i64 << k),
            };
            dots.push(d);
            grids.push(rng.range(-30, 30) as i32);
        }
        k2(&mut o, &mut h, &RawRows { dots, grids });
    }
    k2(&mut o, &mut h, &RawRows { dots: vec![1 << 40, -(1 << 39), 7], grids: vec![30, 31, 0] }); // e clamps at 24: the rail
    k2(&mut o, &mut h, &RawRows { dots: vec![5, -3, 0], grids: vec![-60, -61, 0] }); // e clamps at −40
    k2(&mut o, &mut h, &RawRows { dots: vec![(1 << 40) - 1, 1], grids: vec![-10, 50] }); // a wide grid spread

    // K3 on the fixture's real packed experts, against an MXFP8 activation of the right width.
    let lazy = model.weights.lazy.as_ref().expect("the fixture's experts are packed");
    let mut names: Vec<&String> = lazy.names().collect();
    names.sort();
    for name in names.iter().take(6) {
        let w = lazy.get(name).expect("an expert");
        let x = af1_to_mxfp8(&random_af1(&mut rng, w.cols, 24), &mut Sites::new());
        k3(&mut o, &mut h, &w, &x, w.rows.min(512));
    }
    // K3 synthetic: random codes, scales spread past Δmax, zero blocks, ties.
    let codes = [0i8, 1, -1, 2, -2, 3, -3, 4, -4, 6, -6, 8, -8, 12, -12];
    for case in 0..6 {
        let cols = 7168usize;
        let nb = cols / 32;
        let rows = 64usize;
        let doubled: Vec<i8> = (0..rows * cols)
            .map(|j| if (j / 32) % 17 == case { 0 } else { codes[rng.range(0, 14) as usize] })
            .collect();
        let spread = [2i64, 10, 30, 60, 90, 120][case];
        let scale_exps: Vec<i16> = (0..rows * nb).map(|_| rng.range(-spread, spread) as i16).collect();
        let ahat: Vec<i32> = (0..cols).map(|j| if (j / 32) % 13 == case { 0 } else { rng.range(-229_376, 229_376) as i32 }).collect();
        let xse: Vec<i16> = (0..nb).map(|b| if b % 13 == case { -127 } else { rng.range(-20, 20) as i16 }).collect();
        let w = Mxfp4Tensor::from_doubled(vec![rows, cols], rows, cols, doubled, scale_exps);
        k3(&mut o, &mut h, &w, &Mxfp8Vec { ahat, scale_exps: xse }, rows);
    }
    o.u8(0);
    std::fs::write(path, &o.0).expect("write the vectors");
    h
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the repository root")
}

/// `cuda_shim.cu` built in HOST mode (`-DK3Q_SHIM_HOST`: the CUDA runtime over host memory, the launch as the
/// emulator's), once per test binary, warnings as errors. The shim is what a card's run links the checkers against; built so, its
/// plumbing (every entry point's sizes, copies and arguments) runs here, before any GPU.
fn shim_host_object() -> PathBuf {
    static OBJ: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    OBJ.get_or_init(|| {
        let out = root().join("out/gpu-shim-host");
        std::fs::create_dir_all(&out).expect("its directory");
        let o = out.join(format!("cuda_shim_host_{}.o", std::process::id()));
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
        let s = Command::new("g++")
            .args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-x", "c++", "-DK3Q_SHIM_HOST", "-c", "-o"])
            .arg(&o)
            .arg(dir.join("cuda_shim.cu"))
            .status()
            .expect("run g++");
        assert!(s.success(), "the CUDA shim's host build (-DK3Q_SHIM_HOST) failed");
        o
    })
    .clone()
}

/// Whether the host-mode shim's RUNS are asked for: `K3Q_SHIM_HOST=1`. They are opt-in because they add minutes
/// (`check_exact` alone took 147 s at 32 threads and 487 s at 256). The shim is still BUILT and LINKED in every run,
/// which costs seconds.
fn shim_host_runs() -> bool {
    std::env::var("K3Q_SHIM_HOST").is_ok_and(|v| v == "1")
}

/// The checker object `co` (built with `-DK3Q_EMULATE`), linked against the host-mode shim instead of the emulator's
/// entry points, run on the same `vectors` at 32 and 256 threads a block: it must give the same `verdict`. Without
/// `K3Q_SHIM_HOST=1` the shim is built and linked and the runs are skipped, by name.
fn shim_host_check(co: &Path, exe: &Path, vectors: &Path, verdict: &str) {
    let s = Command::new("g++").arg("-pthread").arg("-o").arg(exe).arg(co).arg(shim_host_object()).arg("-lm").status().expect("link");
    assert!(s.success(), "{}: the link against the host-mode shim failed", exe.display());
    if !shim_host_runs() {
        println!("SHIM_HOST {}: built and linked; its runs skipped (K3Q_SHIM_HOST=1 runs them)", exe.display());
        return;
    }
    for threads in ["32", "256"] {
        let run = Command::new(exe).arg(vectors).env("K3Q_EMU_THREADS", threads).output().expect("run the checker through the shim");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("through the host-mode CUDA shim, {threads} threads a block:\n{text}");
        assert!(text.contains(verdict) && run.status.success(), "{}: through the host-mode shim at {threads} threads: {text}{}", exe.display(), String::from_utf8_lossy(&run.stderr));
    }
}

#[test]
#[ignore = "needs gcc and g++: the CPU check of the GPU header and of the kernels emulated"]
fn the_c_header_matches_the_machine() {
    let model = kanonic_dispute::honest::load_model_rooted();
    let out = root().join("out/gpu");
    std::fs::create_dir_all(&out).expect("out/gpu");
    let vectors = out.join("exact_vectors.bin");
    let h = write_vectors(&model, &vectors);
    let c = Path::new(env!("CARGO_MANIFEST_DIR")).join("c/check_exact.c");
    let exe = out.join("check_exact");
    let cc = Command::new("gcc")
        .args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-o"])
        .arg(&exe)
        .arg(&c)
        .status()
        .expect("run gcc");
    assert!(cc.success(), "gcc failed");
    let run = Command::new(&exe).arg(&vectors).output().expect("run the checker");
    let text = String::from_utf8_lossy(&run.stdout);
    println!("{text}");
    eprintln!("{}", String::from_utf8_lossy(&run.stderr));
    println!(
        "K2/K3 hard cases: K2 zero rows {}, carries {}, saturated {}, e at 24 {}, e at -40 {}; K3 ties {}, clamped blocks {}",
        h.k2_zero_rows, h.k2_carry, h.k2_sat, h.k2_e_max, h.k2_e_min, h.k3_ties, h.k3_clamped
    );
    assert!(text.contains("EXACT_FAILS: 0"), "the C header differs from the machine");
    assert!(run.status.success());

    // The CUDA kernels themselves, emulated on the CPU (threads and barriers), on the same vectors.
    let emu = out.join("check_emu");
    let (eo, co) = (out.join("emu_kernels.o"), out.join("check_emu.o"));
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
    let ok = |s: std::process::ExitStatus, what: &str| assert!(s.success(), "{what} failed");
    ok(Command::new("g++").args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&eo).arg(dir.join("emu_kernels.cpp")).status().expect("run g++"), "g++");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DK3Q_EMULATE", "-c", "-o"]).arg(&co).arg(&c).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&emu).arg(&co).arg(&eo).status().expect("link"), "the link");
    let run = Command::new(&emu).arg(&vectors).env("K3Q_EMU_THREADS", "32").output().expect("run the emulated kernels");
    let text = String::from_utf8_lossy(&run.stdout);
    println!("emulated kernels, 32 threads a block:\n{text}");
    assert!(text.contains("EXACT_FAILS: 0") && run.status.success(), "the emulated kernels differ from the machine");
    // The same checker through the CUDA shim built in host mode.
    shim_host_check(&co, &out.join("check_exact_shim"), &vectors, "EXACT_FAILS: 0");
    for (what, n) in [("zero rows", h.k2_zero_rows), ("carries", h.k2_carry), ("saturated", h.k2_sat), ("e at 24", h.k2_e_max), ("e at -40", h.k2_e_min), ("K3 ties", h.k3_ties), ("K3 clamped", h.k3_clamped)] {
        assert!(n > 0, "K2/K3: no {what} in the vectors");
    }
}

// ---- the MoE middle -------------------------------------------------------

/// The hard cases the M vectors hit, counted here from the machine's own results (not from the C code).
#[derive(Default, Debug)]
struct MidHard {
    zero_vectors: u64,
    zero_blocks: u64,
    q69_sat: u64,
    lut_rails: u64,
    records: u64,
}

/// One M record: `g` and `u` (batch 1's rows of one expert) through the machine's own middle, in moe_step's order
/// (to_af1 g, to_af1 u, af1_to_q69 g, af1_to_q69 u, situ_glu, af1_store_i64 at -21, af1_to_mxfp8), with a FRESH
/// Sites, and what it recorded.
fn mid_record(o: &mut Out, h: &mut MidHard, model: &Model, g: &RawRows, u: &RawRows) {
    assert_eq!(g.dots.len(), u.dots.len());
    let n = g.dots.len();
    assert!(n.is_multiple_of(32), "an M record's width is a multiple of 32");
    let mut s = Sites::new();
    let ga = g.to_af1(&mut s);
    let ua = u.to_af1(&mut s);
    let g9 = af1_to_q69(&ga, &mut s);
    let u9 = af1_to_q69(&ua, &mut s);
    let act = situ_glu(&g9, &u9, &model.luts);
    let a8 = af1_to_mxfp8(&af1_store_i64(&act, -21, &mut s), &mut s);
    o.u8(b'M');
    o.u32(n as u32);
    for raw in [g, u] {
        raw.dots.iter().for_each(|&d| o.i64(d));
        o.i32s(&raw.grids);
    }
    o.i32s(&a8.ahat);
    o.i16s(&a8.scale_exps);
    o.u64(s.af1_store_sat);
    o.u64(s.fixed_grid_sat);
    o.u64(s.e4m3_clamp);
    for site in ["af1_store", "af1_q69_preclamp"] {
        match s.amax.get(site) {
            Some(v) => {
                o.u8(1);
                o.u64(v.to_bits());
            }
            None => {
                o.u8(0);
                o.u64(0);
            }
        }
    }
    h.records += 1;
    h.zero_vectors += u64::from(act.iter().all(|&v| v == 0));
    h.zero_blocks += a8.scale_exps.iter().filter(|&&e| e == kanonic_load::weights::ZERO_BLOCK_SCALE_EXP).count() as u64;
    h.q69_sat += s.fixed_grid_sat;
    h.lut_rails += g9.iter().chain(&u9).filter(|&&v| v == i16::MIN || v == i16::MAX).count() as u64;
}

/// Random batch-1 rows of width n: dots of `bits` bits on grids spread over `spread` around `g0`, with `zero_every`
/// rows forced to 0 (0 = none).
fn random_rows(rng: &mut Lcg, n: usize, bits: i64, g0: i64, spread: i64, zero_every: usize) -> RawRows {
    RawRows {
        dots: (0..n).map(|i| if zero_every > 0 && i % zero_every == 0 { 0 } else { rng.range(-(1 << bits), 1 << bits) }).collect(),
        grids: (0..n).map(|_| rng.range(g0 - spread, g0 + spread) as i32).collect(),
    }
}

fn write_mid_vectors(model: &Model, path: &Path) -> MidHard {
    let mut o = Out(b"K3QMV1\0\0".to_vec());
    let mut h = MidHard::default();
    let mut rng = Lcg(0x6535_6132_2611_2201);
    // The three tables, from the machine's own accessors over every u16 bit pattern.
    o.u8(b'L');
    for x in 0..=u16::MAX {
        o.0.extend_from_slice(&model.luts.tanh4(x as i16).to_le_bytes());
    }
    for x in 0..=u16::MAX {
        o.0.extend_from_slice(&model.luts.sig(x as i16).to_le_bytes());
    }
    for x in 0..=u16::MAX {
        o.0.extend_from_slice(&model.luts.tanh25(x as i16).to_le_bytes());
    }
    // Real: the fixture's experts, w1 and w3 against one random MXFP8 activation each.
    let lazy = model.weights.lazy.as_ref().expect("the fixture's experts are packed");
    let mut names: Vec<&String> = lazy.names().filter(|n| n.ends_with(".w1.weight")).collect();
    names.sort();
    for name in names.iter().take(8) {
        let w1 = lazy.get(name).expect("w1");
        let w3 = lazy.get(&name.replace(".w1.weight", ".w3.weight")).expect("w3");
        let x = af1_to_mxfp8(&random_af1(&mut rng, w1.cols, 24), &mut Sites::new());
        let g = matmul_mxfp4(&w1, &x, &mut Sites::new());
        let u = matmul_mxfp4(&w3, &x, &mut Sites::new());
        if g.dots.len().is_multiple_of(32) {
            mid_record(&mut o, &mut h, model, &g, &u);
        }
    }
    // Synthetic: magnitudes from tiny to saturating Q6.9 (|value| >= 64), grid spreads, zero rows and zero blocks.
    for (bits, g0, spread, zero_every) in
        [(20, -30, 4, 0), (30, -24, 10, 0), (40, -30, 2, 7), (12, -9, 0, 0), (50, -36, 20, 3), (24, -14, 6, 32)]
    {
        for n in [32usize, 256, 3584] {
            let g = random_rows(&mut rng, n, bits, g0, spread, zero_every);
            let u = random_rows(&mut rng, n, bits, g0 + 2, spread, zero_every);
            mid_record(&mut o, &mut h, model, &g, &u);
        }
    }
    // Edges: an all-zero expert; g zero and u not (and the reverse); one nonzero row at each end; the Q6.9 rails.
    let z = RawRows { dots: vec![0; 256], grids: vec![-20; 256] };
    let r = random_rows(&mut rng, 256, 20, -24, 3, 0);
    mid_record(&mut o, &mut h, model, &z, &z);
    mid_record(&mut o, &mut h, model, &z, &r);
    mid_record(&mut o, &mut h, model, &r, &z);
    for at in [0usize, 255] {
        let mut one = z.clone();
        one.dots[at] = 12_345;
        mid_record(&mut o, &mut h, model, &one, &r);
        mid_record(&mut o, &mut h, model, &r, &one);
    }
    let rail = |v: i64| RawRows { dots: vec![v; 64], grids: vec![-9; 64] }; // Q6.9 units: ±32767 and beyond
    for (a, b) in [(32_767, -32_768), (40_000, -40_000), (-32_769, 32_768), (1, -1)] {
        mid_record(&mut o, &mut h, model, &rail(a), &rail(b));
    }
    o.u8(0);
    std::fs::write(path, &o.0).expect("write the M vectors");
    h
}

#[test]
#[ignore = "needs gcc: the CPU check of the header's MoE middle"]
fn the_moe_middle_matches_the_machine() {
    let model = kanonic_dispute::honest::load_model_rooted();
    let out = root().join("out/gpu");
    std::fs::create_dir_all(&out).expect("out/gpu");
    let vectors = out.join("mid_vectors.bin");
    let h = write_mid_vectors(&model, &vectors);
    let c = Path::new(env!("CARGO_MANIFEST_DIR")).join("c/check_mid.c");
    let exe = out.join("check_mid");
    let cc = Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-o"]).arg(&exe).arg(&c).arg("-lm").status().expect("run gcc");
    assert!(cc.success(), "gcc failed");
    let run = Command::new(&exe).arg(&vectors).output().expect("run the checker");
    let text = String::from_utf8_lossy(&run.stdout);
    println!("{text}");
    eprintln!("{}", String::from_utf8_lossy(&run.stderr));
    println!("MoE middle hard cases: {h:?}");
    assert!(text.contains("MID_FAILS: 0") && run.status.success(), "the header's MoE middle differs from the machine");

    // Kernel K5 itself, emulated on the CPU (threads and barriers), each record launched as TWO experts.
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
    let (eo, co, emu) = (out.join("emu_k5.o"), out.join("check_mid_emu.o"), out.join("check_mid_emu"));
    let ok = |s: std::process::ExitStatus, what: &str| assert!(s.success(), "{what} failed");
    ok(Command::new("g++").args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&eo).arg(dir.join("emu_kernels.cpp")).status().expect("run g++"), "g++");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DK3Q_EMULATE", "-c", "-o"]).arg(&co).arg(&c).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&emu).arg(&co).arg(&eo).arg("-lm").status().expect("link"), "the link");
    for threads in ["32", "256"] {
        let run = Command::new(&emu).arg(&vectors).env("K3Q_EMU_THREADS", threads).output().expect("run the emulated K5");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("emulated K5, {threads} threads a block:\n{text}");
        assert!(text.contains("MID_FAILS: 0") && run.status.success(), "the emulated K5 differs from the machine");
    }
    for (what, n) in [("zero vectors", h.zero_vectors), ("zero blocks", h.zero_blocks), ("Q6.9 saturations", h.q69_sat), ("Q6.9 rails", h.lut_rails)] {
        assert!(n > 0, "MoE middle: no {what} in the M vectors");
    }
}

// ---- one KDA head's recurrence step -----------------------------------------

#[derive(Default, Debug)]
struct KdaHard {
    records: u64,
    zero_states: u64,
    nonzero_states: u64,
    saturations: u64,
}

/// One R record: a head's state and inputs through the machine's OWN ops::kda_head_step (no-op fault hooks), and its
/// results. The shifts are written from the machine's derived constants, which the C checker passes to the header.
#[allow(clippy::too_many_arguments)]
fn kda_record(o: &mut Out, h: &mut KdaHard, dk: usize, dv: usize, st: &[i32], alpha: &[u16], beta: u16, k: &[i16], q: &[i16], v: &[i32]) {
    let mut s = st.to_vec();
    let mut sat = 0u64;
    let (out, amax) = kda_head_step(&mut s, dk, dv, alpha, beta, k, q, v, &mut |_: &mut [i32]| {}, &mut |_: &mut [i64]| {}, &mut sat);
    o.u8(b'R');
    o.u32(dk as u32);
    o.u32(dv as u32);
    o.u32(SK_RSHR);
    o.u32(V_TO_SK_ALIGN);
    o.i32s(st);
    alpha.iter().for_each(|&a| o.0.extend_from_slice(&a.to_le_bytes()));
    o.0.extend_from_slice(&beta.to_le_bytes());
    o.i16s(k);
    o.i16s(q);
    o.i32s(v);
    o.i32s(&s);
    out.iter().for_each(|&x| o.i64(x));
    o.u64(sat);
    o.i64(amax);
    h.records += 1;
    if st.iter().all(|&x| x == 0) {
        h.zero_states += 1;
    } else {
        h.nonzero_states += 1;
    }
    h.saturations += sat;
}

fn write_kda_vectors(path: &Path) -> KdaHard {
    let mut o = Out(b"K3QRV1\0\0".to_vec());
    let mut h = KdaHard::default();
    let mut rng = Lcg(0x6535_6232_2611_2203);
    for (dk, dv) in [(128usize, 128usize), (32, 32), (16, 48)] {
        for case in 0..10 {
            let n = dk * dv;
            // States: zero (a stream's first token), small, large, and at the i32 rails (saturating updates).
            let st: Vec<i32> = match case {
                0 => vec![0; n],
                1 => (0..n).map(|_| rng.range(-1 << 16, 1 << 16) as i32).collect(),
                2 | 3 | 4 => (0..n).map(|_| rng.range(-(1 << 30), 1 << 30) as i32).collect(),
                5 => (0..n).map(|i| if i % 2 == 0 { i32::MAX } else { i32::MIN }).collect(),
                6 => (0..n).map(|_| rng.range(i32::MAX as i64 - 1000, i32::MAX as i64) as i32).collect(),
                _ => (0..n).map(|_| rng.range(i32::MIN as i64, i32::MAX as i64) as i32).collect(),
            };
            let alpha: Vec<u16> = (0..dk).map(|i| match case { 3 => 0, 4 => u16::MAX, _ => if i == 0 || i == dk - 1 { u16::MAX } else { rng.range(0, 65535) as u16 } }).collect();
            let beta: u16 = match case { 3 => 0, 4 | 5 | 6 => 32768, _ => rng.range(0, 32768) as u16 };
            let k: Vec<i16> = (0..dk).map(|_| rng.range(-32768, 32767) as i16).collect();
            let q: Vec<i16> = (0..dk).map(|_| rng.range(-32768, 32767) as i16).collect();
            let v: Vec<i32> = (0..dv).map(|j| if case == 5 { if j % 2 == 0 { 32767 } else { -32768 } } else { rng.range(-32768, 32767) as i32 }).collect();
            kda_record(&mut o, &mut h, dk, dv, &st, &alpha, beta, &k, &q, &v);
        }
    }
    o.u8(0);
    std::fs::write(path, &o.0).expect("write the R vectors");
    h
}

#[test]
#[ignore = "needs gcc: the CPU check of the header's KDA head step"]
fn the_kda_head_step_matches_the_machine() {
    let out = root().join("out/gpu");
    std::fs::create_dir_all(&out).expect("out/gpu");
    let vectors = out.join("kda_vectors.bin");
    let h = write_kda_vectors(&vectors);
    let c = Path::new(env!("CARGO_MANIFEST_DIR")).join("c/check_kda.c");
    let exe = out.join("check_kda");
    let cc = Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-o"]).arg(&exe).arg(&c).status().expect("run gcc");
    assert!(cc.success(), "gcc failed");
    let run = Command::new(&exe).arg(&vectors).output().expect("run the checker");
    let text = String::from_utf8_lossy(&run.stdout);
    println!("{text}");
    eprintln!("{}", String::from_utf8_lossy(&run.stderr));
    println!("KDA recurrence hard cases: {h:?}");
    assert!(text.contains("KDA_FAILS: 0") && run.status.success(), "the header's KDA head step differs from the machine");

    // Kernel K6 itself, emulated on the CPU (threads and barriers), each record launched as TWO heads.
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
    let (eo, co, emu) = (out.join("emu_k6.o"), out.join("check_kda_emu.o"), out.join("check_kda_emu"));
    let ok = |s: std::process::ExitStatus, what: &str| assert!(s.success(), "{what} failed");
    ok(Command::new("g++").args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&eo).arg(dir.join("emu_kernels.cpp")).status().expect("run g++"), "g++");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DK3Q_EMULATE", "-c", "-o"]).arg(&co).arg(&c).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&emu).arg(&co).arg(&eo).status().expect("link"), "the link");
    for threads in ["32", "256"] {
        let run = Command::new(&emu).arg(&vectors).env("K3Q_EMU_THREADS", threads).output().expect("run the emulated K6");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("emulated K6, {threads} threads a block:\n{text}");
        assert!(text.contains("KDA_FAILS: 0") && run.status.success(), "the emulated K6 differs from the machine");
    }
    // K6P (several threads a state column) on the same records: at 32 threads a block it loops over the
    // columns (P = 1), at 256 and 512 (the card's block) each column has 2 or 4 threads at dv = 128, 10 or 5 at dv = 48
    // (whose pairs do not fill the block), 8 or 16 at dv = 32.
    for threads in ["32", "256", "512"] {
        let k6p = if threads == "512" { "512" } else { "1" };
        let run = Command::new(&emu).arg(&vectors).env("K3Q_EMU_THREADS", threads).env("K3Q_EMU_K6P", k6p).output().expect("run the emulated K6P");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("emulated K6P, {threads} threads a block:\n{text}");
        assert!(text.contains("KDA_FAILS: 0") && run.status.success(), "the emulated K6P differs from the machine");
    }
    for (what, n) in [("zero states", h.zero_states), ("nonzero states", h.nonzero_states), ("saturations", h.saturations)] {
        assert!(n > 0, "KDA recurrence: no {what} in the R vectors");
    }
}

// ---- the batched AF1 store (K2B) ---------------------------------------------

#[derive(Default, Debug)]
struct Af1bHard {
    batches: u64,
    vectors: u64,
    zero_first: u64,
    nonzero_first_row_only: u64,
    nonzero_last_row_only: u64,
    sat_last: u64,
    e_max: u64,
    e_min: u64,
    single: u64,
}

/// One vector's expected outputs: the machine's own `RawRows::to_af1` (values, base, saturations), and the store's
/// observation (the aligned amax, the finest nonzero grid) from its definition, ASSERTED equal to what the machine's
/// own `Sites` recorded for `af1_store` (amax·2^g), so the observation is anchored to the machine, not to this writer.
fn af1b_vector(raw: &RawRows) -> (Af1, u64, u128, i32) {
    let mut sites = Sites::new();
    let a = raw.to_af1(&mut sites);
    let gmin = raw.dots.iter().zip(&raw.grids).filter(|(d, _)| **d != 0).map(|(_, g)| *g).min();
    let (amax, g) = match gmin {
        None => (0u128, 0),
        Some(g) => {
            let m = raw.dots.iter().zip(&raw.grids).filter(|(d, _)| **d != 0)
                .map(|(&d, &gr)| ((d as i128) << (gr - g) as u32).unsigned_abs()).max().unwrap();
            (m, g)
        }
    };
    let recorded = sites.amax.get("af1_store").copied();
    if amax == 0 {
        assert_eq!(recorded, None, "an all-zero vector: the machine observes nothing");
    } else {
        assert_eq!(recorded, Some(amax as f64 * (g as f64).exp2()), "the observation is the machine's own");
    }
    (a, sites.af1_store_sat, amax, g)
}

fn af1b_batch(o: &mut Out, h: &mut Af1bHard, vecs: &[RawRows]) {
    let n = vecs[0].dots.len();
    assert!(vecs.iter().all(|v| v.dots.len() == n && v.grids.len() == n), "one width a batch");
    o.u32(vecs.len() as u32);
    o.u32(n as u32);
    vecs.iter().for_each(|v| v.dots.iter().for_each(|&d| o.i64(d)));
    vecs.iter().for_each(|v| o.i32s(&v.grids));
    let outs: Vec<_> = vecs.iter().map(af1b_vector).collect();
    outs.iter().for_each(|(a, ..)| o.i32s(&a.vals));
    for (k, (a, sat, amax, g)) in outs.iter().enumerate() {
        o.i32(a.e);
        o.u64(*sat);
        o.u64(*amax as u64);
        o.u64((*amax >> 64) as u64);
        o.i32(*g);
        let nz: Vec<usize> = (0..n).filter(|&i| vecs[k].dots[i] != 0).collect();
        h.zero_first += (k == 0 && nz.is_empty()) as u64;
        h.nonzero_first_row_only += (nz == [0]) as u64;
        h.nonzero_last_row_only += (nz == [n - 1] && n > 1) as u64;
        h.sat_last += (k == vecs.len() - 1 && *sat > 0) as u64;
        if !nz.is_empty() {
            h.e_max += (a.e + 7 == 24) as u64;
            h.e_min += (a.e + 7 == -40) as u64;
        }
    }
    h.batches += 1;
    h.vectors += vecs.len() as u64;
    h.single += (vecs.len() == 1) as u64;
}

/// The K2B batches: the FIRST vector all zero, the LAST holding the hard cases (the rail: a saturation with the base
/// clamped at its top, its large row LAST), random vectors between, at the w2 width (7,168) and at 32; vectors with one
/// nonzero row, first and last; the base clamped at its bottom; a batch of one; a realistic batch of 16.
fn write_af1b_vectors(path: &Path) -> Af1bHard {
    let mut rng = Lcg(0x6a1_0001);
    let mut h = Af1bHard::default();
    let mut o = Out(Vec::new());
    let n = 7168;
    let mut batches: Vec<Vec<RawRows>> = Vec::new();
    // 1: 16 experts' w2 outputs: zero first, the rail last.
    let mut b1 = vec![RawRows { dots: vec![0; n], grids: (0..n as i32).map(|i| i % 7 - 3).collect() }];
    for k in 1..15 {
        b1.push(random_rows(&mut rng, n, 20 + k as i64, -20, 6, 0));
    }
    let mut rail = random_rows(&mut rng, n, 12, 0, 2, 0);
    rail.dots[n - 2] = -(1 << 39);
    rail.grids[n - 2] = 31;
    rail.dots[n - 1] = 1 << 40;
    rail.grids[n - 1] = 30;
    b1.push(rail);
    batches.push(b1);
    // 2: width 32: one nonzero FIRST row; the base clamped at the bottom; one nonzero LAST row.
    let mut first = RawRows { dots: vec![0; 32], grids: vec![0; 32] };
    first.dots[0] = 12345;
    first.grids[0] = -9;
    let mut low = RawRows { dots: vec![0; 32], grids: vec![0; 32] };
    low.dots[3] = 5;
    low.grids[3] = -60;
    low.dots[4] = -3;
    low.grids[4] = -61;
    let mut last = RawRows { dots: vec![0; 32], grids: vec![0; 32] };
    last.dots[31] = -77777;
    last.grids[31] = 4;
    batches.push(vec![first, low, last]);
    // 3: a batch of one.
    batches.push(vec![random_rows(&mut rng, n, 30, -16, 10, 5)]);
    // 4: a realistic batch: 16 random vectors with zero rows sprinkled in.
    batches.push((0..16).map(|k| random_rows(&mut rng, n, 24 + (k % 9) as i64, -24, 8, 11)).collect());
    o.u32(batches.len() as u32);
    for b in &batches {
        af1b_batch(&mut o, &mut h, b);
    }
    std::fs::write(path, &o.0).expect("write the K2B vectors");
    h
}

/// K24 (check_blake3.c): BLAKE3 of a prefix and int32 values read in place, the state's leaves on the card, emulated,
/// against the TREE's own rule: kanonic-tree's `value_leaf` (BLAKE3 of TREE_LEAF and the value) for the
/// TREE_LEAF prefix, the blake3 crate for the others (no prefix, 3 bytes, 64). Lengths on each side of the chunk
/// boundaries at 1, 2, 3, 4, 8, 16, 64, 65 and 127 chunks (the subtree stack's shapes), 0 bytes, and K3.1's head (64 KiB).
#[test]
#[ignore = "needs gcc and g++: the CPU check of K24"]
fn the_state_leaf_hash_matches_the_tree() {
    let out = root().join("out/gpu");
    std::fs::create_dir_all(&out).expect("out/gpu");
    let path = out.join("blake3_vectors.bin");
    let mut x: u64 = 0xD1B5_4A32_D192_ED03;
    let mut next = || {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (x >> 32) as u32 as i32
    };
    let tag: &[u8] = kanonic_tags::TREE_LEAF;
    let prefixes: [&[u8]; 4] = [tag, b"", b"abc", &[0x5Au8; 64]];
    let mut recs: Vec<(Vec<u8>, Vec<i32>)> = Vec::new();
    for (pi, prefix) in prefixes.iter().enumerate() {
        let mut lens: Vec<usize> = vec![prefix.len(), prefix.len() + 4];
        for k in [1usize, 2, 3, 4, 8, 16, 64, 65, 127] {
            for d in [-4i64, 0, 4] {
                let len = (1024 * k) as i64 + d;
                if len >= prefix.len() as i64 && (len - prefix.len() as i64) % 4 == 0 {
                    lens.push(len as usize);
                }
            }
        }
        if pi == 0 {
            lens.push(prefix.len() + 4 * 128 * 128);
        }
        for len in lens {
            let elems = (len - prefix.len()) / 4;
            recs.push((prefix.to_vec(), (0..elems).map(|_| next()).collect()));
        }
    }
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(&(recs.len() as u32).to_le_bytes());
    for (prefix, vals) in &recs {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let want: [u8; 32] = if prefix.as_slice() == tag {
            kanonic_tree::rules::value_leaf(&bytes)
        } else {
            let mut h = blake3::Hasher::new();
            h.update(prefix);
            h.update(&bytes);
            *h.finalize().as_bytes()
        };
        buf.extend_from_slice(&(prefix.len() as u32).to_le_bytes());
        buf.extend_from_slice(prefix);
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        buf.extend_from_slice(&bytes);
        buf.extend_from_slice(&want);
    }
    std::fs::write(&path, &buf).expect("write the BLAKE3 vectors");
    println!("K24 records: {}", recs.len());
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
    let ok = |s: std::process::ExitStatus, what: &str| assert!(s.success(), "{what} failed");
    let (eo, co, exe) = (out.join("emu_blake3.o"), out.join("check_blake3.o"), out.join("check_blake3"));
    ok(Command::new("g++").args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&eo).arg(dir.join("emu_kernels.cpp")).status().expect("run g++"), "g++");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&co).arg(dir.join("check_blake3.c")).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&exe).arg(&co).arg(&eo).status().expect("link"), "the link");
    for threads in ["32", "256"] {
        let run = Command::new(&exe).arg(&path).env("K3Q_EMU_THREADS", threads).output().expect("run the K24 check");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("K24, {threads} threads a block:\n{text}");
        eprintln!("{}", String::from_utf8_lossy(&run.stderr));
        assert!(text.contains(" 0 fail") && run.status.success(), "K24 differs from the tree's hash");
    }
}

/// K23 (check_gate.c): the MLA gate (`ops::sig_gate_q115`: AF1 to Q6.9, the sigmoid LUT), the header's sequential form
/// and the emulated kernel at 1, 3 and 64 blocks, against vectors the MACHINE writes here: its outputs and the two Sites
/// the conversion records (the "af1_q69" saturations, the "af1_q69_preclamp" maximum), through the fixture's LUT.
/// Records: lengths 1, 7, 256 and 12,288 (K3.1's h_n·dvh), bases from -40 to 40 (past 2^63 on the Q6.9 grid: the cap),
/// values to the i32 rails, an all-zero record.
#[test]
#[ignore = "needs gcc and g++: the CPU check of K23"]
fn the_mla_gate_matches_the_machine() {
    let model = kanonic_dispute::honest::load_model_rooted();
    let out = root().join("out/gpu");
    std::fs::create_dir_all(&out).expect("out/gpu");
    let path = out.join("gate_vectors.bin");
    let mut buf: Vec<u8> = Vec::new();
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        x >> 11
    };
    let mut recs: Vec<(Vec<i32>, i32)> = Vec::new();
    for &n in &[1usize, 7, 256, 12_288] {
        for &e in &[-40i32, -30, -21, -13, -9, -2, 0, 9, 20, 40] {
            let vals: Vec<i32> = (0..n).map(|_| {
                let bits = (next() % 32) as u32;
                let m = if bits == 0 { 0 } else { (next() as i64 >> (64 - bits - 11)) as i32 };
                if next() & 1 == 1 { m } else { m.wrapping_neg() }
            }).collect();
            recs.push((vals, e));
        }
    }
    recs.push((vec![i32::MAX, i32::MIN, 0, -1, 1], -9));
    recs.push((vec![0; 64], -13));
    buf.extend_from_slice(&(recs.len() as u32).to_le_bytes());
    for v in 0..=u16::MAX {
        buf.extend_from_slice(&model.luts.sig(v as i16).to_le_bytes());
    }
    let (mut saturated, mut capped) = (0usize, 0usize);
    for (vals, e) in &recs {
        let mut sites = Sites::new();
        let want = kanonic_machine::ops::sig_gate_q115(&kanonic_machine::ops::Af1 { vals: vals.clone(), e: *e }, &model.luts, &mut sites);
        let sat = sites.fixed_grid_by_site.get("af1_q69").copied().unwrap_or(0);
        let amax = *sites.amax.get("af1_q69_preclamp").expect("the conversion observes its maximum");
        saturated += usize::from(sat > 0);
        capped += usize::from(amax == (i64::MAX as f64) * (-9f64).exp2());
        buf.extend_from_slice(&(vals.len() as u32).to_le_bytes());
        buf.extend_from_slice(&e.to_le_bytes());
        for v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for w in &want {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        buf.extend_from_slice(&sat.to_le_bytes());
        buf.extend_from_slice(&amax.to_le_bytes());
    }
    std::fs::write(&path, &buf).expect("write the gate vectors");
    println!("K23 records: {} ({saturated} with saturations, {capped} at the i64 cap)", recs.len());
    assert!(saturated > 0 && capped > 0, "the premise: the records reach the saturation and the cap");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
    let ok = |s: std::process::ExitStatus, what: &str| assert!(s.success(), "{what} failed");
    let (eo, co, exe) = (out.join("emu_gate.o"), out.join("check_gate.o"), out.join("check_gate"));
    ok(Command::new("g++").args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&eo).arg(dir.join("emu_kernels.cpp")).status().expect("run g++"), "g++");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&co).arg(dir.join("check_gate.c")).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&exe).arg(&co).arg(&eo).arg("-lm").status().expect("link"), "the link");
    for threads in ["32", "256"] {
        let run = Command::new(&exe).arg(&path).env("K3Q_EMU_THREADS", threads).output().expect("run the K23 check");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("K23, {threads} threads a block:\n{text}");
        eprintln!("{}", String::from_utf8_lossy(&run.stderr));
        assert!(text.contains(" 0 fail") && run.status.success(), "K23 or the header differs from the machine");
    }
}

/// K22 (check_kvstore.c): the MLA cache's fixed-base KF19 stores (the cache row, k_pass and v), emulated at 1, 3 and 64
/// blocks, against the header's encode and the machine's own pre-clamp formula, value by value.
#[test]
#[ignore = "needs gcc and g++: the CPU check of K22"]
fn the_mla_cache_stores_match_the_header() {
    let out = root().join("out/gpu");
    std::fs::create_dir_all(&out).expect("out/gpu");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
    let ok = |s: std::process::ExitStatus, what: &str| assert!(s.success(), "{what} failed");
    let (eo, co, exe) = (out.join("emu_kvstore.o"), out.join("check_kvstore.o"), out.join("check_kvstore"));
    ok(Command::new("g++").args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&eo).arg(dir.join("emu_kernels.cpp")).status().expect("run g++"), "g++");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&co).arg(dir.join("check_kvstore.c")).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&exe).arg(&co).arg(&eo).arg("-lm").status().expect("link"), "the link");
    for threads in ["32", "256"] {
        let run = Command::new(&exe).env("K3Q_EMU_THREADS", threads).output().expect("run the K22 check");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("K22, {threads} threads a block:\n{text}");
        eprintln!("{}", String::from_utf8_lossy(&run.stderr));
        assert!(text.contains(" 0 fail") && run.status.success(), "K22 differs from the header");
    }
}

/// K3PDAS (check_k3pdas.c): an expert batch whose items come from the router's ids and the layer's resident table on the
/// device, both batches, both forms in one table, an id out of range, against the header's sequential row dot.
#[test]
#[ignore = "needs gcc and g++: the CPU check of K3PDAS"]
fn the_routed_expert_batch_matches_the_header() {
    let out = root().join("out/gpu");
    std::fs::create_dir_all(&out).expect("out/gpu");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
    let ok = |s: std::process::ExitStatus, what: &str| assert!(s.success(), "{what} failed");
    let (eo, co, exe) = (out.join("emu_k3pdas.o"), out.join("check_k3pdas.o"), out.join("check_k3pdas"));
    ok(Command::new("g++").args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&eo).arg(dir.join("emu_kernels.cpp")).status().expect("run g++"), "g++");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&co).arg(dir.join("check_k3pdas.c")).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&exe).arg(&co).arg(&eo).status().expect("link"), "the link");
    for threads in ["32", "256"] {
        let run = Command::new(&exe).env("K3Q_EMU_THREADS", threads).output().expect("run the K3PDAS check");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("K3PDAS, {threads} threads a block:\n{text}");
        eprintln!("{}", String::from_utf8_lossy(&run.stderr));
        assert!(text.contains(" 0 fail") && run.status.success(), "K3PDAS differs from the header");
    }
}

/// K3PDA's two-plane form (check_k3dp8.c): a group of 32 blocks whose every Â is a multiple of 8, marked by k3q_planes and
/// summed on two planes, against the header's sequential row dot, emulated at two block sizes. The checker counts the
/// marked groups from the planes, so a build that never marks cannot pass.
#[test]
#[ignore = "needs gcc and g++: the CPU check of K3PDA's two-plane form"]
fn the_two_plane_expert_dot_matches_the_header() {
    let out = root().join("out/gpu");
    std::fs::create_dir_all(&out).expect("out/gpu");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
    let ok = |s: std::process::ExitStatus, what: &str| assert!(s.success(), "{what} failed");
    let (eo, co, exe) = (out.join("emu_k3dp8.o"), out.join("check_k3dp8.o"), out.join("check_k3dp8"));
    ok(Command::new("g++").args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&eo).arg(dir.join("emu_kernels.cpp")).status().expect("run g++"), "g++");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&co).arg(dir.join("check_k3dp8.c")).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&exe).arg(&co).arg(&eo).status().expect("link"), "the link");
    for threads in ["32", "256"] {
        let run = Command::new(&exe).env("K3Q_EMU_THREADS", threads).output().expect("run the two-plane check");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("K3PDA's two-plane form, {threads} threads a block:\n{text}");
        eprintln!("{}", String::from_utf8_lossy(&run.stderr));
        assert!(text.contains(" 0 fail") && run.status.success(), "K3PDA's two-plane form differs from the header");
    }
}

#[test]
#[ignore = "needs gcc and g++: the CPU check of the batched AF1 store K2B, sequential and emulated"]
fn the_batched_af1_store_matches_the_machine() {
    let out = root().join("out/gpu");
    std::fs::create_dir_all(&out).expect("out/gpu");
    let vectors = out.join("af1b_vectors.bin");
    let h = write_af1b_vectors(&vectors);
    println!("AF1 store hard cases: {h:?}");
    // The GPU checker's reader takes the file just written, whole: its batches and vectors are the ones written here.
    let parsed = kanonic_gpu::vectors::read_af1b(&std::fs::read(&vectors).expect("read the K2B vectors")).expect("the checker's reader on the K2B vectors");
    let shapes: Vec<(usize, usize)> = parsed.iter().map(|b| (b.vecs, b.n)).collect();
    println!("AF1_VECTORS: {} batches, {} vectors {shapes:?}", parsed.len(), shapes.iter().map(|s| s.0).sum::<usize>());
    assert_eq!((parsed.len(), shapes.iter().map(|s| s.0).sum::<usize>()), (4, 36), "the batches and the vectors of the K2B file");
    for (what, n) in [("an all-zero FIRST vector", h.zero_first), ("a vector nonzero only in its first row", h.nonzero_first_row_only),
                      ("a vector nonzero only in its last row", h.nonzero_last_row_only), ("a saturation in the LAST vector", h.sat_last),
                      ("a base clamped at the top", h.e_max), ("a base clamped at the bottom", h.e_min), ("a batch of one", h.single)] {
        assert!(n > 0, "AF1 store: no {what} in the K2B vectors");
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
    let c = dir.join("check_af1b.c");
    let ok = |s: std::process::ExitStatus, what: &str| assert!(s.success(), "{what} failed");
    // The header's sequential reference, vector by vector.
    let exe = out.join("check_af1b");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-o"]).arg(&exe).arg(&c).status().expect("run gcc"), "gcc");
    let run = Command::new(&exe).arg(&vectors).output().expect("run the checker");
    let text = String::from_utf8_lossy(&run.stdout);
    println!("sequential:\n{text}");
    eprintln!("{}", String::from_utf8_lossy(&run.stderr));
    assert!(text.contains("AF1B_FAILS: 0") && run.status.success(), "the header's AF1 store differs from the machine");
    // Kernel K2B itself, emulated: a block per vector, at two block sizes.
    let (eo, co, emu) = (out.join("emu_k2b.o"), out.join("check_af1b_emu.o"), out.join("check_af1b_emu"));
    ok(Command::new("g++").args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&eo).arg(dir.join("emu_kernels.cpp")).status().expect("run g++"), "g++");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DK3Q_EMULATE", "-c", "-o"]).arg(&co).arg(&c).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&emu).arg(&co).arg(&eo).status().expect("link"), "the link");
    for threads in ["32", "256"] {
        let run = Command::new(&emu).arg(&vectors).env("K3Q_EMU_THREADS", threads).output().expect("run the emulated K2B");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("emulated K2B, {threads} threads a block:\n{text}");
        eprintln!("{}", String::from_utf8_lossy(&run.stderr));
        assert!(text.contains("AF1B_FAILS: 0") && run.status.success(), "the emulated K2B differs from the machine");
    }
    // Kernel K2M, ONE vector over G = 1, 2, 7 and 64 blocks (three launches), every vector.
    let (mo, memu) = (out.join("check_af1b_multi.o"), out.join("check_af1b_multi"));
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DK3Q_EMULATE_MULTI", "-c", "-o"]).arg(&mo).arg(&c).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&memu).arg(&mo).arg(&eo).status().expect("link"), "the link");
    // The same vectors through K2F, ONE launch (K3Q_EMU_K2F=1), through K2FR (its grids as row exponents and a base,
    // K3Q_EMU_K2F=2), and through K2M's three.
    for (k2f, name) in [("0", "K2M"), ("1", "K2F"), ("2", "K2FR")] {
        for threads in ["32", "256"] {
            let run = Command::new(&memu).arg(&vectors).env("K3Q_EMU_THREADS", threads).env("K3Q_EMU_K2F", k2f).output().expect("run the emulated store");
            let text = String::from_utf8_lossy(&run.stdout);
            println!("emulated {name} (G = 1, 2, 7, 64), {threads} threads a block:\n{text}");
            eprintln!("{}", String::from_utf8_lossy(&run.stderr));
            assert!(text.contains("AF1B_FAILS: 0") && run.status.success(), "the emulated {name} differs from the machine");
        }
    }
    // Each batch through K2MB (vecs·G blocks) at G = 1, 2, 7, 64, outputs poisoned.
    let (bo, bemu) = (out.join("check_af1b_multib.o"), out.join("check_af1b_multib"));
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DK3Q_EMULATE_MULTIB", "-c", "-o"]).arg(&bo).arg(&c).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&bemu).arg(&bo).arg(&eo).status().expect("link"), "the link");
    for (k2f, name) in [("0", "K2MB"), ("1", "K2FB")] {
        for threads in ["32", "256"] {
            let run = Command::new(&bemu).arg(&vectors).env("K3Q_EMU_THREADS", threads).env("K3Q_EMU_K2F", k2f).output().expect("run the emulated batched store");
            let text = String::from_utf8_lossy(&run.stdout);
            println!("emulated {name} (G = 1, 2, 7, 64), {threads} threads a block:\n{text}");
            eprintln!("{}", String::from_utf8_lossy(&run.stderr));
            assert!(text.contains("AF1B_FAILS: 0") && run.status.success(), "the emulated {name} differs from the machine");
        }
    }
    // K2F against K2M where the machine's vectors cannot reach: the device's alignment limit (check_k2f.c). The same
    // error flag in the same vectors, and every word equal where it is clear.
    let (ko, kemu) = (out.join("check_k2f.o"), out.join("check_k2f"));
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&ko).arg(dir.join("check_k2f.c")).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&kemu).arg(&ko).arg(&eo).status().expect("link"), "the link");
    for threads in ["32", "256"] {
        let run = Command::new(&kemu).env("K3Q_EMU_THREADS", threads).output().expect("run the K2F edge check");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("K2F against K2M at the alignment limit, {threads} threads a block:\n{text}");
        eprintln!("{}", String::from_utf8_lossy(&run.stderr));
        assert!(text.contains(" 0 fail") && run.status.success(), "K2F and K2M part at the alignment limit");
    }
}

// ---- RMSNorm and the KDA gate -----------------------------------------------------------

#[derive(Default, Debug)]
struct NormHard {
    norms: u64,
    floor_fired: u64,
    zero_scale: u64,
    k_negative: u64,
    rms_out_sat: u64,
    near_bound: u64,
    single_first: u64,
    single_last: u64,
    head_width: u64,
    layer_width: u64,
    gates: u64,
    gate_sat: u64,
    isqrts: u64,
    perfect_squares: u64,
}

const NORM_SITE: &str = "rms_out_kda_head";

/// An N record: the machine's OWN `ops::rmsnorm` (values, and its Sites: rms_eps_floor, norm_isqrt_bits, the
/// `rms_out` saturations, the observed amax), and v from its OWN `ops::rms_scale_arg` on the values the norm-input rule
/// gives. The constants are the machine's, written into the record for the header to take as parameters.
fn norm_record(o: &mut Out, h: &mut NormHard, vals: &[i64], e: i32, w: &Int16Tensor) {
    use kanonic_machine::ops::{regrid_i64, rms_scale_arg, rmsnorm, RMS_EPS_DEN, RMS_EPS_E_MIN, RMS_OUT_GRID};
    let n = vals.len();
    let mut sites = Sites::new();
    let out = rmsnorm(vals, e, w, NORM_SITE, &mut sites);
    let (vin, ein): (Vec<i64>, i32) = if e < RMS_EPS_E_MIN {
        (vals.iter().map(|&x| regrid_i64(x, e, RMS_EPS_E_MIN)).collect(), RMS_EPS_E_MIN)
    } else {
        (vals.to_vec(), e)
    };
    let (s, _, v) = rms_scale_arg(&vin, ein, RMS_EPS_DEN, &mut Sites::new());
    o.u8(b'N');
    o.u32(n as u32);
    o.i32(e);
    o.i32(w.e_rows[0]);
    o.i32(RMS_OUT_GRID);
    o.i32(RMS_EPS_E_MIN);
    o.u64(RMS_EPS_DEN as u64);
    vals.iter().for_each(|&x| o.i64(x));
    w.q.iter().for_each(|&q| o.0.extend_from_slice(&q.to_le_bytes()));
    o.i32s(&out);
    o.u64(sites.rms_eps_floor);
    o.u64(v as u64);
    o.u64((v >> 64) as u64);
    o.u32(sites.norm_isqrt_bits.get(NORM_SITE).copied().unwrap_or(0));
    let sat = sites.fixed_grid_by_site.get("rms_out").copied().unwrap_or(0);
    o.u64(sat);
    match sites.amax.get(NORM_SITE) {
        Some(a) => {
            o.u8(1);
            o.u64(a.to_bits());
        }
        None => {
            o.u8(0);
            o.u64(0);
        }
    }
    h.norms += 1;
    h.floor_fired += sites.rms_eps_floor;
    h.zero_scale += (s == 0) as u64;
    h.k_negative += (w.e_rows[0] + 10 - RMS_OUT_GRID < 0) as u64;
    h.rms_out_sat += sat;
    h.near_bound += (vin.iter().map(|&x| (x as i128 * x as i128) as u128).sum::<u128>() >= 1u128 << 98) as u64;
    let nz: Vec<usize> = (0..n).filter(|&i| vals[i] != 0).collect();
    h.single_first += (nz == [0]) as u64;
    h.single_last += (nz == [n - 1] && n > 1) as u64;
    h.head_width += (n == 128) as u64;
    h.layer_width += (n == 7168) as u64;
}

/// A G record: the machine's OWN `kf19_scale_q115` (the KDA gate).
fn gate_record(o: &mut Out, h: &mut NormHard, w: i32, g: i64) {
    let mut sat = 0u64;
    let out = kanonic_machine::ops::kf19_scale_q115(w, g, &mut sat);
    o.u8(b'G');
    o.i32(w);
    o.i64(g);
    o.i32(out);
    o.u64(sat);
    h.gates += 1;
    h.gate_sat += sat;
}

/// A Q record: the machine's OWN `fx::isqrt_u128`.
fn isqrt_record(o: &mut Out, h: &mut NormHard, v: u128) {
    let r = kanonic_machine::fx::isqrt_u128(v);
    o.u8(b'Q');
    o.u64(v as u64);
    o.u64((v >> 64) as u64);
    o.u64(r as u64);
    o.u64((r >> 64) as u64);
    h.isqrts += 1;
    h.perfect_squares += (r * r == v) as u64;
}

fn per_tensor(q: Vec<i16>, e: i32) -> Int16Tensor {
    let n = q.len();
    Int16Tensor { shape: vec![n], rows: 1, cols: n, q, e_rows: vec![e], per_tensor: true }
}

fn write_norm_vectors(model: &Model, path: &Path) -> NormHard {
    let mut rng = Lcg(0x6a2_0001);
    let mut h = NormHard::default();
    let mut o = Out(Vec::new());
    o.0.extend_from_slice(b"K3QNV1\0\0");
    // The fixture's REAL KDA head-norm weight (layer 1), against random head outputs on grid -24.
    let real = model.tf("model.layers.1.self_attn.o_norm.weight").into_owned();
    let dv = real.cols;
    for _ in 0..8 {
        let vals: Vec<i64> = (0..dv).map(|_| rng.range(-(1 << 40), 1 << 40)).collect();
        norm_record(&mut o, &mut h, &vals, -24, &real);
    }
    // Edges at the head width (128) and the layer width (7,168).
    for &n in &[128usize, 7168] {
        let w = per_tensor((0..n).map(|_| rng.range(-32768, 32767) as i16).collect(), -14);
        let rand = |rng: &mut Lcg, bits: i64| -> Vec<i64> { (0..n).map(|_| rng.range(-(1 << bits), 1 << bits)).collect() };
        let v = rand(&mut rng, 30);
        norm_record(&mut o, &mut h, &v, -28, &w); // the floor's edge: does not fire
        norm_record(&mut o, &mut h, &v, -29, &w); // fires
        norm_record(&mut o, &mut h, &v, -40, &w); // fires
        norm_record(&mut o, &mut h, &vec![0; n], 11, &w); // eps_hat 0 at e > 10: s = 0, the zero vector, nothing observed
        norm_record(&mut o, &mut h, &vec![0; n], -24, &w); // zero values, eps alone
        let mut first = vec![0i64; n];
        first[0] = rng.range(1, 1 << 40);
        norm_record(&mut o, &mut h, &first, -24, &w);
        let mut last = vec![0i64; n];
        last[n - 1] = -rng.range(1, 1 << 40);
        norm_record(&mut o, &mut h, &last, -24, &w);
        // Σx² near the 2^100 bound: every |x| = 2^b with n·2^2b just under 2^100.
        let b = (99 - (n as f64).log2().ceil() as i64) / 2;
        let big: Vec<i64> = (0..n).map(|i| if i % 2 == 0 { 1i64 << b } else { -(1i64 << b) }).collect();
        norm_record(&mut o, &mut h, &big, -24, &w);
        // k < 0: a weight grid below -23.
        let wneg = per_tensor(w.q.clone(), -30);
        norm_record(&mut o, &mut h, &rand(&mut rng, 36), -20, &wneg);
        // An rms_out saturation: one spike against tiny values, with a coarse weight grid.
        let mut spike: Vec<i64> = (0..n).map(|_| rng.range(-3, 3)).collect();
        spike[n / 2] = 1 << 40;
        let wbig = per_tensor(vec![32767; n], -5);
        norm_record(&mut o, &mut h, &spike, -24, &wbig);
        for _ in 0..6 {
            let bits = rng.range(8, 44);
            let e = rng.range(-40, 4) as i32;
            norm_record(&mut o, &mut h, &rand(&mut rng, bits), e, &w);
        }
    }
    // The gate: g in [0, 2^15] (a Q1.15 sigmoid), w across KF19's range and its rails. In range the store cannot
    // saturate (|w·g·2^-15| <= |w| <= the rail), so g = 65,535 and 2^20 are added: the FUNCTION's counter is part of its
    // contract, and only out-of-range records can reach it (named: unreachable on real data).
    let ws = [0, 1, -1, 32767, -32768, 32767 << 7, -(32767 << 7), 123456, -987654];
    let gs = [0i64, 1, 16384, 32767, 32768, 65535, 1 << 20];
    for &w in &ws {
        for &g in &gs {
            gate_record(&mut o, &mut h, w, g);
        }
    }
    for _ in 0..200 {
        let x = rng.range(0, 7) as u32;
        let w = (rng.range(-32767, 32767) as i32) << x;
        gate_record(&mut o, &mut h, w, rng.range(0, 32768));
    }
    // isqrt: 0..3, perfect squares and their neighbours, and large arguments up to 2^120.
    for v in [0u128, 1, 2, 3, 4, 8, 9, 15, 16, 24, 25] {
        isqrt_record(&mut o, &mut h, v);
    }
    for _ in 0..40 {
        let m = (rng.next() as u128) << rng.range(0, 30);
        for v in [m * m, m * m - 1, m * m + 2 * m, m * m + 2 * m + 1] {
            isqrt_record(&mut o, &mut h, v);
        }
    }
    for _ in 0..40 {
        let v = ((rng.next() as u128) << 64 | rng.next() as u128) >> rng.range(8, 100);
        isqrt_record(&mut o, &mut h, v);
    }
    o.u8(0);
    std::fs::write(path, &o.0).expect("write the norm vectors");
    h
}

#[test]
#[ignore = "needs gcc: the CPU check of the header's RMSNorm, the KDA gate and isqrt"]
fn the_rmsnorm_matches_the_machine() {
    let model = kanonic_dispute::honest::load_model_rooted();
    let out = root().join("out/gpu");
    std::fs::create_dir_all(&out).expect("out/gpu");
    let vectors = out.join("norm_vectors.bin");
    let h = write_norm_vectors(&model, &vectors);
    println!("norm hard cases: {h:?}");
    for (what, n) in [("a fired norm-input floor", h.floor_fired), ("s = 0", h.zero_scale), ("k < 0", h.k_negative),
                      ("an rms_out saturation", h.rms_out_sat), ("a sum of squares near 2^100", h.near_bound),
                      ("a single first element", h.single_first), ("a single last element", h.single_last),
                      ("the head width", h.head_width), ("the layer width", h.layer_width), ("a gate saturation", h.gate_sat),
                      ("a perfect square", h.perfect_squares)] {
        assert!(n > 0, "norm: no {what} in the norm vectors");
    }
    let c = Path::new(env!("CARGO_MANIFEST_DIR")).join("c/check_norm.c");
    let exe = out.join("check_norm");
    let cc = Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-o"]).arg(&exe).arg(&c).arg("-lm").status().expect("run gcc");
    assert!(cc.success(), "gcc failed");
    let run = Command::new(&exe).arg(&vectors).output().expect("run the checker");
    let text = String::from_utf8_lossy(&run.stdout);
    println!("{text}");
    eprintln!("{}", String::from_utf8_lossy(&run.stderr));
    assert!(text.contains("NORM_FAILS: 0") && run.status.success(), "the header's RMSNorm differs from the machine");

    // Kernel K8 itself, emulated (threads and barriers), each N record launched as TWO heads.
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
    let (eo, co, emu) = (out.join("emu_k8.o"), out.join("check_norm_emu.o"), out.join("check_norm_emu"));
    let ok = |s: std::process::ExitStatus, what: &str| assert!(s.success(), "{what} failed");
    ok(Command::new("g++").args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&eo).arg(dir.join("emu_kernels.cpp")).status().expect("run g++"), "g++");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DK3Q_EMULATE", "-c", "-o"]).arg(&co).arg(&c).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&emu).arg(&co).arg(&eo).arg("-lm").status().expect("link"), "the link");
    for threads in ["32", "256"] {
        let run = Command::new(&emu).arg(&vectors).env("K3Q_EMU_THREADS", threads).output().expect("run the emulated K8");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("emulated K8, {threads} threads a block:\n{text}");
        eprintln!("{}", String::from_utf8_lossy(&run.stderr));
        assert!(text.contains("NORM_FAILS: 0") && run.status.success(), "the emulated K8 differs from the machine");
    }
    // The same checker through the CUDA shim built in host mode.
    shim_host_check(&co, &out.join("check_norm_shim"), &vectors, "NORM_FAILS: 0");
}

// ---- the dense middle (the shared expert's mlp_bf16) ----------------------------------------------------------

#[derive(Default, Debug)]
struct DenseHard {
    records: u64,
    real: u64,
    zero_act: u64,
    q69_sat: u64,
    lut_rails: u64,
    odd_width: u64,
}

/// A D record: the machine's OWN conversions of mlp_bf16 from g and u (to_af1, af1_to_q69, situ_glu,
/// af1_store_i64 at -21), the activation's AF1 values and base expected, and the Sites they recorded.
fn dense_record(o: &mut Out, h: &mut DenseHard, model: &Model, g: &RawRows, u: &RawRows) {
    assert_eq!(g.dots.len(), u.dots.len());
    let n = g.dots.len();
    let mut s = Sites::new();
    let ga = g.to_af1(&mut s);
    let ua = u.to_af1(&mut s);
    let g9 = af1_to_q69(&ga, &mut s);
    let u9 = af1_to_q69(&ua, &mut s);
    let act = situ_glu(&g9, &u9, &model.luts);
    let a = af1_store_i64(&act, -21, &mut s);
    o.u8(b'D');
    o.u32(n as u32);
    for raw in [g, u] {
        raw.dots.iter().for_each(|&d| o.i64(d));
        o.i32s(&raw.grids);
    }
    o.i32s(&a.vals);
    o.i32(a.e);
    o.u64(s.af1_store_sat);
    o.u64(s.fixed_grid_sat);
    for site in ["af1_store", "af1_q69_preclamp"] {
        match s.amax.get(site) {
            Some(v) => {
                o.u8(1);
                o.u64(v.to_bits());
            }
            None => {
                o.u8(0);
                o.u64(0);
            }
        }
    }
    h.records += 1;
    h.zero_act += u64::from(act.iter().all(|&v| v == 0));
    h.q69_sat += s.fixed_grid_sat;
    h.lut_rails += g9.iter().chain(&u9).filter(|&&v| v == i16::MIN || v == i16::MAX).count() as u64;
    h.odd_width += u64::from(!n.is_multiple_of(32));
}

fn write_dense_vectors(model: &Model, path: &Path) -> DenseHard {
    let mut o = Out(b"K3QDV1\0\0".to_vec());
    let mut h = DenseHard::default();
    let mut rng = Lcg(0x6a3_0001);
    o.u8(b'L');
    for x in 0..=u16::MAX {
        o.0.extend_from_slice(&model.luts.tanh4(x as i16).to_le_bytes());
    }
    for x in 0..=u16::MAX {
        o.0.extend_from_slice(&model.luts.sig(x as i16).to_le_bytes());
    }
    for x in 0..=u16::MAX {
        o.0.extend_from_slice(&model.luts.tanh25(x as i16).to_le_bytes());
    }
    // Real: the fixture's shared experts (gate, up) at every MoE layer, against random AF1 inputs.
    for l in 0..model.cfg.num_hidden_layers {
        let pre = format!("model.layers.{l}.block_sparse_moe.shared_experts.");
        if model.tensor_shape(&format!("{pre}gate_proj.weight")).is_none() {
            continue; // a dense layer: no shared expert
        }
        let gw = model.tf(&format!("{pre}gate_proj.weight")).into_owned();
        let uw = model.tf(&format!("{pre}up_proj.weight")).into_owned();
        for bits in [18, 26] {
            let x = random_af1(&mut rng, gw.cols, bits);
            dense_record(&mut o, &mut h, model, &matmul_bf16(&gw, &x), &matmul_bf16(&uw, &x));
            h.real += 1;
        }
    }
    // Synthetic, as the MoE middle's (magnitudes from tiny to saturating Q6.9, grid spreads, zero rows), plus an odd width: the
    // dense middle has no MXFP8 blocks, so its width need not be a multiple of 32.
    for (bits, g0, spread, zero_every) in [(20, -30, 4, 0), (30, -24, 10, 0), (40, -30, 2, 7), (50, -36, 20, 3)] {
        for n in [32usize, 1000, 3584] {
            let g = random_rows(&mut rng, n, bits, g0, spread, zero_every);
            let u = random_rows(&mut rng, n, bits, g0 + 2, spread, zero_every);
            dense_record(&mut o, &mut h, model, &g, &u);
        }
    }
    // Edges: an all-zero vector; g zero and u not; one nonzero row at each end; the Q6.9 rails.
    let z = RawRows { dots: vec![0; 256], grids: vec![-20; 256] };
    let r = random_rows(&mut rng, 256, 20, -24, 3, 0);
    dense_record(&mut o, &mut h, model, &z, &z);
    dense_record(&mut o, &mut h, model, &z, &r);
    for at in [0usize, 255] {
        let mut one = z.clone();
        one.dots[at] = 12_345;
        dense_record(&mut o, &mut h, model, &one, &r);
    }
    let rail = |v: i64| RawRows { dots: vec![v; 64], grids: vec![-9; 64] };
    for (a, b) in [(32_767, -32_768), (40_000, -40_000), (-32_769, 32_768)] {
        dense_record(&mut o, &mut h, model, &rail(a), &rail(b));
    }
    o.u8(0);
    std::fs::write(path, &o.0).expect("write the D vectors");
    h
}

#[test]
#[ignore = "needs gcc and g++: the CPU check of the dense middle, sequential and emulated K5D"]
fn the_dense_middle_matches_the_machine() {
    let model = kanonic_dispute::honest::load_model_rooted();
    let out = root().join("out/gpu");
    std::fs::create_dir_all(&out).expect("out/gpu");
    let vectors = out.join("dense_vectors.bin");
    let h = write_dense_vectors(&model, &vectors);
    println!("dense hard cases: {h:?}");
    for (what, n) in [("a real shared expert", h.real), ("an all-zero activation", h.zero_act), ("a Q6.9 saturation", h.q69_sat),
                      ("a Q6.9 rail", h.lut_rails), ("a width not a multiple of 32", h.odd_width)] {
        assert!(n > 0, "dense: no {what} in the D vectors");
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
    let c = dir.join("check_mid.c");
    let ok = |s: std::process::ExitStatus, what: &str| assert!(s.success(), "{what} failed");
    let exe = out.join("check_mid_d");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-o"]).arg(&exe).arg(&c).arg("-lm").status().expect("run gcc"), "gcc");
    let run = Command::new(&exe).arg(&vectors).output().expect("run the checker");
    let text = String::from_utf8_lossy(&run.stdout);
    println!("sequential:\n{text}");
    assert!(text.contains("MID_FAILS: 0") && run.status.success(), "the header's dense middle differs from the machine");
    let (eo, co, emu) = (out.join("emu_k5d.o"), out.join("check_mid_d_emu.o"), out.join("check_mid_d_emu"));
    ok(Command::new("g++").args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&eo).arg(dir.join("emu_kernels.cpp")).status().expect("run g++"), "g++");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DK3Q_EMULATE", "-c", "-o"]).arg(&co).arg(&c).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&emu).arg(&co).arg(&eo).arg("-lm").status().expect("link"), "the link");
    for threads in ["32", "256"] {
        let run = Command::new(&emu).arg(&vectors).env("K3Q_EMU_THREADS", threads).output().expect("run the emulated K5D");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("emulated K5D, {threads} threads a block:\n{text}");
        assert!(text.contains("MID_FAILS: 0") && run.status.success(), "the emulated K5D differs from the machine");
    }
    // The dense middle over G = 1, 2, 7 and 64 blocks (K2M, K2M, the element-wise pass, the store).
    let (mo, memu) = (out.join("check_mid_d_multi.o"), out.join("check_mid_d_multi"));
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DK3Q_EMULATE_MULTI", "-c", "-o"]).arg(&mo).arg(&c).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&memu).arg(&mo).arg(&eo).arg("-lm").status().expect("link"), "the link");
    for threads in ["32", "256"] {
        let run = Command::new(&memu).arg(&vectors).env("K3Q_EMU_THREADS", threads).output().expect("run the multi-block middle");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("emulated multi-block middle (G = 1, 2, 7, 64), {threads} threads a block:\n{text}");
        assert!(text.contains("MID_FAILS: 0") && run.status.success(), "the multi-block middle differs from the machine");
    }
}

// ---- the KDA prep (conv + SiLU, the head L2-norm, the decay, β) ---------------------------------------------

#[derive(Default, Debug)]
struct KprepHard {
    conv_records: u64,
    conv_zero_windows: u64,
    conv_wide_spread: u64,
    conv_lut_clamps: u64,
    conv_v_sats: u64,
    l2_zero_heads: u64,
    l2_renorm_shifts: u64,
    l2_round_sats: u64,
    l2_grid_edges: u64,
    decay_a: u64,
    decay_b: u64,
    decay_clamps: u64,
    beta_clamps: u64,
    /// v channels whose KF19 store from the EXACT product differs from a store of the product already rounded to the
    /// base (the double rounding the machine avoids): the seed KS7's edge.
    v_double_rounding: u64,
    /// α's clamp boundaries hit exactly: branch (a) `mulh_rne(z, ea, 11) = ±32768` and `32767`, branch (b)
    /// `−rshr(ea·sp(z), 10) = −32768` and `−32769`: the seed KS3's edge.
    alpha_bound_exact: u64,
}

fn obs(o: &mut Out, sites: &Sites, key: &str) {
    match sites.amax.get(key) {
        Some(v) => {
            o.u8(1);
            o.u64(v.to_bits());
        }
        None => {
            o.u8(0);
            o.u64(0);
        }
    }
}

fn i128_out(o: &mut Out, v: i128) {
    o.u64(v as u64);
    o.u64((v >> 64) as u64);
}

/// One conv record: the machine's own `conv4_silu_exact` (`exact`) or `conv4_silu` on these four entries and taps.
fn conv_record(o: &mut Out, h: &mut KprepHard, luts: &kanonic_machine::lut::Luts, entries: [&Af1; 4], taps: &Int16Tensor, exact: bool) {
    use kanonic_machine::ops::{conv4_silu, conv4_silu_exact};
    let d = entries[3].vals.len();
    let window = [entries[0].clone(), entries[1].clone(), entries[2].clone()];
    o.u8(b'C');
    o.u32(d as u32);
    o.u8(exact as u8);
    for e in entries {
        o.i32(e.e);
    }
    o.i32(taps.e_rows[0]);
    for e in entries {
        o.i32s(&e.vals);
    }
    o.i16s(&taps.q);
    let mut sites = Sites::new();
    if exact {
        let (vals, g) = conv4_silu_exact(&window, entries[3], taps, luts, &mut sites);
        o.i32(g);
        for v in vals {
            i128_out(o, v);
        }
        o.u64(sites.lut_domain_clamp);
    } else {
        let vals = conv4_silu(&window, entries[3], taps, luts, &mut sites);
        o.i32s(&vals);
        // The double-rounding edge, from the machine's own functions: the exact product, stored from itself and from
        // its rounding to the base.
        let (p, g) = conv4_silu_exact(&window, entries[3], taps, luts, &mut Sites::new());
        let base = kanonic_machine::ops::CONV_SILU_GRID;
        h.v_double_rounding += p
            .iter()
            .filter(|&&v| {
                let (mut a, mut b) = (0, 0);
                let r = kanonic_machine::ops::regrid_i128(v, g, base);
                kanonic_machine::ops::kf19_encode_i128(v, g, base, &mut a) != kanonic_machine::ops::kf19_encode_i128(r, base, base, &mut b)
            })
            .count() as u64;
        let sat = sites.fixed_grid_by_site.get("kda_v").copied().unwrap_or(0);
        o.u64(sat);
        o.u64(sites.lut_domain_clamp);
        obs(o, &sites, "conv_preact_q69");
        obs(o, &sites, "kda_v_preclamp");
        h.conv_v_sats += sat;
    }
    h.conv_records += 1;
    h.conv_lut_clamps += sites.lut_domain_clamp;
    let (lo, hi) = (entries.iter().map(|e| e.e).min().unwrap(), entries.iter().map(|e| e.e).max().unwrap());
    if entries[..3].iter().all(|e| e.vals.iter().all(|&v| v == 0)) {
        h.conv_zero_windows += 1;
    }
    if hi - lo >= 40 {
        h.conv_wide_spread += 1;
    }
}

/// One head's L2-norm record: the machine's own `l2norm_q015_exact`, then (when `scale` ≠ 0) the q scale `mulh_rne`.
fn l2_record(o: &mut Out, h: &mut KprepHard, x: &[i128], g: i32, scale: i64) {
    use kanonic_machine::ops::l2norm_q015_exact;
    let mut sites = Sites::new();
    let out = l2norm_q015_exact(x, g, &mut sites);
    let out: Vec<i16> = if scale != 0 { out.iter().map(|&q| kanonic_machine::fx::mulh_rne(q as i64, scale, 15) as i16).collect() } else { out };
    o.u8(b'L');
    o.u32(x.len() as u32);
    o.i32(g);
    o.i64(scale);
    for &v in x {
        i128_out(o, v);
    }
    o.i16s(&out);
    o.u64(sites.l2norm_round_sat);
    obs(o, &sites, "l2norm_sh");
    obs(o, &sites, "l2norm_neg_g2");
    obs(o, &sites, "l2norm_zero_head");
    h.l2_round_sats += sites.l2norm_round_sat;
    h.l2_zero_heads += sites.amax.contains_key("l2norm_zero_head") as u64;
    h.l2_renorm_shifts += (sites.amax.get("l2norm_sh").copied().unwrap_or(0.0) > 0.0) as u64;
    h.l2_grid_edges += (g == 0 || g == -120) as u64;
}

/// One layer's decay record: the machine's own `kda_z9` and `kda_alpha` on these f_b rows, `dt_bias` and `exp(A_log)`.
fn decay_record(o: &mut Out, h: &mut KprepHard, luts: &kanonic_machine::lut::Luts, zraw: &RawRows, dt: &Int16Tensor, exp_a: &[i16], h_n: usize, dk: usize, branch_a: bool) {
    use kanonic_machine::ops::{kda_alpha, kda_z9};
    let mut sites = Sites::new();
    let z9 = kda_z9(zraw, dt, &mut sites);
    let alpha = kda_alpha(&z9, exp_a, h_n, dk, branch_a, luts, &mut sites);
    o.u8(b'Z');
    o.u32(h_n as u32);
    o.u32(dk as u32);
    o.u8(branch_a as u8);
    o.i32(dt.e_rows[0]);
    for (d, g) in zraw.dots.iter().zip(&zraw.grids) {
        o.i64(*d);
        o.i32(*g);
    }
    o.i16s(&dt.q);
    o.i16s(exp_a);
    o.i16s(&z9);
    alpha.iter().for_each(|a| o.0.extend_from_slice(&a.to_le_bytes()));
    o.u64(sites.lut_domain_clamp);
    h.decay_clamps += sites.lut_domain_clamp;
    if branch_a { h.decay_a += 1 } else { h.decay_b += 1 }
}

fn beta_record(o: &mut Out, h: &mut KprepHard, luts: &kanonic_machine::lut::Luts, braw: &RawRows) {
    use kanonic_machine::ops::kda_beta;
    let mut sites = Sites::new();
    let beta = kda_beta(braw, braw.dots.len(), luts, &mut sites);
    o.u8(b'B');
    o.u32(braw.dots.len() as u32);
    for (d, g) in braw.dots.iter().zip(&braw.grids) {
        o.i64(*d);
        o.i32(*g);
    }
    beta.iter().for_each(|a| o.0.extend_from_slice(&a.to_le_bytes()));
    o.u64(sites.lut_domain_clamp);
    h.beta_clamps += sites.lut_domain_clamp;
}

/// One whole layer's prep ('K', for kernel K9): every input, and the expected outputs from the machine's own functions
/// composed as `Model::kda_step` composes them (the convs, z and α, β, the per-head L2-norms with the q scale, the gate,
/// the `kda_v_stored` observation, the window push), all counters in ONE `Sites`.
#[allow(clippy::too_many_arguments)]
fn kprep_layer_record(o: &mut Out, model: &Model, rng: &mut Lcg, layer: usize, branch_a: bool, ring: u32, first_token: bool, bits: i64, variant: u8) {
    use kanonic_machine::ops::{conv4_silu, conv4_silu_exact, kda_alpha, kda_beta, kda_z9, l2norm_q015_exact, sig_gate_q115};
    let luts = &model.luts;
    let pre = format!("model.layers.{layer}.self_attn.");
    let (h_n, dk) = (model.cfg.linear_attn.num_heads, model.cfg.linear_attn.head_dim);
    let d = h_n * dk;
    let mut taps: Vec<Int16Tensor> = ["q_conv1d", "k_conv1d", "v_conv1d"].iter().map(|n| model.tf(&format!("{pre}{n}.weight")).into_owned()).collect();
    let dt = model.tf(&format!("{pre}dt_bias")).into_owned();
    let exp_a = model.exp_a_log[&layer].clone();
    let zero = Af1 { vals: vec![0; d], e: kanonic_machine::ops::AF1_ZERO_BASE };
    let win: Vec<[Af1; 3]> = (0..3)
        .map(|_| if first_token { [zero.clone(), zero.clone(), zero.clone()] } else { [random_af1(rng, d, bits), random_af1(rng, d, bits), random_af1(rng, d, bits)] })
        .collect();
    let mut cur: Vec<Af1> = (0..3).map(|_| random_af1(rng, d, bits)).collect();
    let mut win = win;
    match variant {
        // k on bases far below q's: its L2 grid (and −g2) differ from q's, so a k normed on q's grid shows.
        1 => {
            cur[1].e -= 30;
            for e in win[1].iter_mut() {
                e.e -= 30;
            }
        }
        // An all-zero k head on a coarse grid (synthetic taps at 2^2, every base at 10: the L2 grid is −3, inside the
        // machine's asserted range, and ε̂ = 0 there), so s = 0. The fixture's own taps cannot reach this branch.
        2 => {
            taps[1].e_rows = vec![2];
            cur[1].e = 10;
            for e in win[1].iter_mut() {
                e.e = 10;
            }
            for e in std::iter::once(&mut cur[1]).chain(win[1].iter_mut()) {
                e.vals[..dk].iter_mut().for_each(|v| *v = 0);
            }
        }
        _ => {}
    }
    let rows = |rng: &mut Lcg, n: usize| RawRows {
        dots: (0..n).map(|_| rng.range(-(1 << 40), 1 << 40) >> (rng.next() % 40)).collect(),
        grids: (0..n).map(|_| -((rng.next() % 50) as i32)).collect(),
    };
    let zraw = rows(rng, d);
    let braw = rows(rng, h_n);
    let g = random_af1(rng, d, bits + 4);
    let q_scale = kanonic_machine::ops::inv_sqrt_q15(dk);
    // The machine's composition.
    let mut sites = Sites::new();
    let (q_ex, gq) = conv4_silu_exact(&win[0], &cur[0], &taps[0], luts, &mut sites);
    let (k_ex, gk) = conv4_silu_exact(&win[1], &cur[1], &taps[1], luts, &mut sites);
    let v = conv4_silu(&win[2], &cur[2], &taps[2], luts, &mut sites);
    let z9 = kda_z9(&zraw, &dt, &mut sites);
    let alpha = kda_alpha(&z9, &exp_a, h_n, dk, branch_a, luts, &mut sites);
    let beta = kda_beta(&braw, h_n, luts, &mut sites);
    let (mut qn, mut kn) = (vec![0i16; d], vec![0i16; d]);
    for h in 0..h_n {
        let qh = l2norm_q015_exact(&q_ex[h * dk..(h + 1) * dk], gq, &mut sites);
        let kh = l2norm_q015_exact(&k_ex[h * dk..(h + 1) * dk], gk, &mut sites);
        for j in 0..dk {
            qn[h * dk + j] = kanonic_machine::fx::mulh_rne(qh[j] as i64, q_scale, 15) as i16;
            kn[h * dk + j] = kh[j];
        }
    }
    sites.observe_amax_int("kda_v_stored", v.iter().map(|x| x.unsigned_abs() as i64).max().unwrap_or(0), kanonic_machine::ops::CONV_SILU_GRID);
    let gate = sig_gate_q115(&g, luts, &mut sites);
    o.u8(b'K');
    o.u32(h_n as u32);
    o.u32(dk as u32);
    o.u32(ring);
    o.u8(branch_a as u8);
    o.i32(dt.e_rows[0]);
    for t in &taps {
        o.i32(t.e_rows[0]);
    }
    o.i64(q_scale);
    for c in &cur {
        o.i32s(&c.vals);
    }
    for c in &cur {
        o.i32(c.e);
    }
    for w in &win {
        for e in w {
            o.i32s(&e.vals);
        }
    }
    for w in &win {
        for e in w {
            o.i32(e.e);
        }
    }
    for t in &taps {
        o.i16s(&t.q);
    }
    for (dd, gg) in zraw.dots.iter().zip(&zraw.grids) {
        o.i64(*dd);
        o.i32(*gg);
    }
    o.i16s(&dt.q);
    o.i16s(&exp_a);
    for (dd, gg) in braw.dots.iter().zip(&braw.grids) {
        o.i64(*dd);
        o.i32(*gg);
    }
    o.i32s(&g.vals);
    o.i32(g.e);
    // Expected.
    alpha.iter().for_each(|a| o.0.extend_from_slice(&a.to_le_bytes()));
    beta.iter().for_each(|a| o.0.extend_from_slice(&a.to_le_bytes()));
    o.i16s(&qn);
    o.i16s(&kn);
    o.i32s(&v);
    gate.iter().for_each(|a| o.0.extend_from_slice(&a.to_le_bytes()));
    o.u64(sites.lut_domain_clamp);
    o.u64(sites.fixed_grid_by_site.get("kda_v").copied().unwrap_or(0));
    o.u64(sites.l2norm_round_sat);
    o.u64(sites.fixed_grid_by_site.get("af1_q69").copied().unwrap_or(0));
    for key in ["conv_preact_q69", "kda_v_preclamp", "l2norm_sh", "l2norm_neg_g2", "l2norm_zero_head", "af1_q69_preclamp", "kda_v_stored"] {
        obs(o, &sites, key);
    }
}

fn write_kprep_vectors(model: &Model, path: &Path) -> KprepHard {
    let mut o = Out(b"K3QKP1\0\0".to_vec());
    let mut h = KprepHard::default();
    let luts = &model.luts;
    // The tables, once: σ, expg, sp, exp, each 65,536 entries indexed by the u16 pattern of the i16 argument.
    o.u8(b'T');
    for i in 0..=u16::MAX {
        o.0.extend_from_slice(&luts.sig(i as i16).to_le_bytes());
    }
    for i in 0..=u16::MAX {
        o.0.extend_from_slice(&luts.expg(i as i16).to_le_bytes());
    }
    for i in 0..=u16::MAX {
        o.0.extend_from_slice(&luts.sp(i as i16).to_le_bytes());
    }
    for i in 0..=u16::MAX {
        o.0.extend_from_slice(&luts.exp(i as i16).to_le_bytes());
    }
    let mut rng = Lcg(0x6a6_0001);
    let kda_layer = (0..model.cfg.num_hidden_layers).find(|&l| model.cfg.layer_kind(l) == kanonic_load::config::LayerKind::Kda).expect("a KDA layer");
    let pre = format!("model.layers.{kda_layer}.self_attn.");
    let (h_n, dk) = (model.cfg.linear_attn.num_heads, model.cfg.linear_attn.head_dim);
    let d = h_n * dk;
    // Conv: the fixture's own taps (q, k, v) and random entries; the first token (zero windows), a wide base spread,
    // values large enough to clamp σ's argument and to saturate the v store, the base extremes.
    for (pi, proj) in ["q_conv1d", "k_conv1d", "v_conv1d"].iter().enumerate() {
        let taps = model.tf(&format!("{pre}{proj}.weight")).into_owned();
        for case in 0..(if pi == 2 { 14 } else { 8 }) {
            let zero = Af1 { vals: vec![0; d], e: kanonic_machine::ops::AF1_ZERO_BASE };
            let mut ent: Vec<Af1> = (0..4).map(|_| random_af1(&mut rng, d, 15)).collect();
            match case {
                0 => {
                    for e in ent.iter_mut().take(3) {
                        *e = zero.clone();
                    }
                }
                1 => {
                    ent[0].e = -40;
                    ent[3].e = 17;
                }
                2 => {
                    for e in ent.iter_mut() {
                        e.e = 10;
                        e.vals.iter_mut().for_each(|v| *v = if *v < 0 { -(1 << 21) } else { 1 << 21 });
                    }
                }
                3 => {
                    for e in ent.iter_mut() {
                        e.e = -40;
                    }
                }
                4 => {
                    ent[1].vals.iter_mut().for_each(|v| *v = 0);
                    ent[3].vals[0] = (1 << 21) + 3;
                    ent[3].vals[d - 1] = -(1 << 21) - 5;
                }
                // Moderate magnitudes (the v store between its base and its rail, where x ≥ 1 and the double
                // rounding can differ), over a range of bases.
                8..=13 => {
                    for e in ent.iter_mut() {
                        e.e = -16 + 2 * (case as i32 - 8);
                    }
                }
                _ => {}
            }
            let r: [&Af1; 4] = [&ent[0], &ent[1], &ent[2], &ent[3]];
            conv_record(&mut o, &mut h, luts, r, &taps, pi < 2);
            if pi < 2 {
                conv_record(&mut o, &mut h, luts, r, &taps, false);
            }
        }
    }
    // L2: heads of the exact conv output's range, the all-zero head, one nonzero element (x/s = 1: a round
    // saturation), values past 2^46 (a renorm shift), the grid's ends, and the q scale.
    let scale = kanonic_machine::ops::inv_sqrt_q15(dk);
    for case in 0..12 {
        // ε̂ = RNE(2^(−2·g2) / 10^6) is 0 only for g2 > −10, so the all-zero head (s = 0) and the round saturation
        // (one nonzero element: x/s = 1 exactly, 2^15) need a grid near 0.
        let g = match case {
            0 => 0,
            1 => -120,
            2 => -3,
            3 => -5,
            _ => -((rng.next() % 100) as i32) - 10,
        };
        let mut x: Vec<i128> = (0..dk).map(|_| (rng.range(-(1 << 40), 1 << 40) as i128) << (rng.next() % 30)).collect();
        match case {
            2 => x.iter_mut().for_each(|v| *v = 0),
            3 => {
                x.iter_mut().for_each(|v| *v = 0);
                x[0] = 12345;
            }
            4 => {
                x.iter_mut().for_each(|v| *v = 0);
                x[dk - 1] = -(1i128 << 90);
            }
            5 => x.iter_mut().for_each(|v| *v = (*v).signum()),
            _ => {}
        }
        l2_record(&mut o, &mut h, &x, g, 0);
        l2_record(&mut o, &mut h, &x, g, scale);
    }
    // Decay and β: the fixture's dt_bias and exp(A_log), random rows on varied grids, both branches; dots large
    // enough to clamp z (and α's argument), and grids far from dt's.
    let dt = model.tf(&format!("{pre}dt_bias")).into_owned();
    let exp_a = model.exp_a_log[&kda_layer].clone();
    for case in 0..6 {
        let rows = |rng: &mut Lcg, n: usize| RawRows {
            dots: (0..n).map(|_| rng.range(-(1 << 40), 1 << 40) >> (rng.next() % 40)).collect(),
            grids: (0..n).map(|_| -((rng.next() % 50) as i32) + if case == 1 { 30 } else { 0 }).collect(),
        };
        let mut zraw = rows(&mut rng, d);
        if case == 2 {
            zraw.dots[0] = i64::MAX >> 2;
            zraw.grids[0] = 10;
            zraw.dots[d - 1] = -(i64::MAX >> 2);
            zraw.grids[d - 1] = 10;
        }
        for branch_a in [true, false] {
            decay_record(&mut o, &mut h, luts, &zraw, &dt, &exp_a, h_n, dk, branch_a);
        }
        let mut braw = rows(&mut rng, h_n);
        if case == 2 {
            braw.dots[0] = i64::MAX >> 2;
            braw.grids[0] = 5;
        }
        beta_record(&mut o, &mut h, luts, &braw);
    }
    // Whole layers for K9: the first token (zero windows) and later ones, both decay branches, every ring position.
    for (branch_a, ring, first, bits, variant) in [
        (false, 0u32, true, 15i64, 0u8),
        (true, 1, false, 15, 0),
        (false, 2, false, 20, 0),
        (true, 0, false, 21, 0),
        (true, 2, true, 12, 0),
        (true, 1, false, 15, 1),
        (false, 2, false, 10, 2),
    ] {
        kprep_layer_record(&mut o, model, &mut rng, kda_layer, branch_a, ring, first, bits, variant);
    }
    // α's clamp boundaries, hit exactly. A synthetic dt (q = 0, base −9) makes z = the dot on grid −9, so z is chosen
    // directly; per head an ea and a z are SEARCHED (from the machine's own tables and fx) whose argument lands on
    // the boundary, and on one past it.
    let dt0 = Int16Tensor { shape: vec![d], rows: 1, cols: d, q: vec![0; d], e_rows: vec![-9], per_tensor: true };
    for branch_a in [true, false] {
        let target = |ea: i64, z: i64| -> i64 {
            if branch_a {
                kanonic_machine::fx::mulh_rne(z, ea, 11)
            } else {
                -kanonic_machine::fx::rshr(ea * luts.sp(z as i16) as i64, 10)
            }
        };
        let wanted: Vec<i64> = if branch_a { vec![32768, 32767, -32768, -32769] } else { vec![-32768, -32769, -32767] };
        let mut exp_a_e = vec![1i16; h_n];
        let mut zs = vec![0i64; d];
        let mut hits = 0u64;
        for (k, &want) in wanted.iter().enumerate().take(h_n) {
            'search: for ea in (1i64..32767).rev().step_by(7) {
                for z in -32768i64..=32767 {
                    if target(ea, z) == want {
                        exp_a_e[k] = ea as i16;
                        zs[k * dk] = z;
                        hits += 1;
                        break 'search;
                    }
                }
            }
        }
        let zraw = RawRows { dots: zs, grids: vec![-9; d] };
        decay_record(&mut o, &mut h, luts, &zraw, &dt0, &exp_a_e, h_n, dk, branch_a);
        h.alpha_bound_exact += hits;
    }
    o.u8(0);
    std::fs::write(path, &o.0).expect("write the KDA prep vectors");
    h
}

#[test]
#[ignore = "needs gcc: the CPU check of the header's KDA prep"]
fn the_kda_prep_matches_the_machine() {
    let model = kanonic_dispute::honest::load_model_rooted();
    let out = root().join("out/gpu");
    std::fs::create_dir_all(&out).expect("out/gpu");
    let vectors = out.join("kprep_vectors.bin");
    let h = write_kprep_vectors(&model, &vectors);
    let c = Path::new(env!("CARGO_MANIFEST_DIR")).join("c/check_kprep.c");
    let exe = out.join("check_kprep");
    let cc = Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-o"]).arg(&exe).arg(&c).arg("-lm").status().expect("run gcc");
    assert!(cc.success(), "gcc failed");
    let run = Command::new(&exe).arg(&vectors).output().expect("run the checker");
    let text = String::from_utf8_lossy(&run.stdout);
    println!("{text}");
    eprintln!("{}", String::from_utf8_lossy(&run.stderr));
    println!("whole-layer hard cases: {h:?}");
    assert!(text.contains("KPREP_FAILS: 0") && run.status.success(), "the header's KDA prep differs from the machine");
    // Kernel K9 (+ K9b) itself, emulated on the CPU (threads and barriers), on the whole-layer records.
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
    let (eo, co, emu) = (out.join("emu_k9.o"), out.join("check_kprep_emu.o"), out.join("check_kprep_emu"));
    let ok = |s: std::process::ExitStatus, what: &str| assert!(s.success(), "{what} failed");
    ok(Command::new("g++").args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&eo).arg(dir.join("emu_kernels.cpp")).status().expect("run g++"), "g++");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DK3Q_EMULATE", "-c", "-o"]).arg(&co).arg(&c).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&emu).arg(&co).arg(&eo).arg("-lm").status().expect("link"), "the link");
    for threads in ["32", "256"] {
        let run = Command::new(&emu).arg(&vectors).env("K3Q_EMU_THREADS", threads).output().expect("run the emulated K9");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("emulated K9, {threads} threads a block:\n{text}");
        assert!(text.contains("(the header and the emulated K9)") && text.contains("KPREP_FAILS: 0") && run.status.success(), "the emulated K9 differs from the machine");
    }
    // The same checker through the CUDA shim built in host mode.
    shim_host_check(&co, &out.join("check_kprep_shim"), &vectors, "KPREP_FAILS: 0");
    for (what, n) in [
        ("zero windows", h.conv_zero_windows),
        ("wide base spreads", h.conv_wide_spread),
        ("conv σ clamps", h.conv_lut_clamps),
        ("kda_v saturations", h.conv_v_sats),
        ("all-zero heads", h.l2_zero_heads),
        ("renorm shifts", h.l2_renorm_shifts),
        ("L2 round saturations", h.l2_round_sats),
        ("grid edges", h.l2_grid_edges),
        ("branch (a) records", h.decay_a),
        ("branch (b) records", h.decay_b),
        ("decay clamps", h.decay_clamps),
        ("β clamps", h.beta_clamps),
        ("v double-rounding channels", h.v_double_rounding),
        ("exact α clamp boundaries", h.alpha_bound_exact),
    ] {
        assert!(n > 0, "whole-layer: no {what} in the vectors");
    }
}

// ---- the AttnRes mix and the residual add ----------------------------------------------------------

#[derive(Default, Debug)]
struct MixHard {
    mixes: u64,
    single_entry: u64,
    max_entries: u64,
    zero_entry: u64,
    softmax_clamps: u64,
    adds: u64,
    zero_first: u64,
    add_sats: u64,
    left_shift: u64,
    right_shift: u64,
}

fn write_mix_vectors(model: &Model, path: &Path) -> MixHard {
    let mut o = Out(b"K3QMX1\0\0".to_vec());
    let mut h = MixHard::default();
    let luts = &model.luts;
    o.u8(b'T');
    for i in 0..=u16::MAX {
        o.0.extend_from_slice(&luts.exp(i as i16).to_le_bytes());
    }
    let n = model.cfg.hidden_size;
    let mut rng = Lcg(0x6a6_2001);
    let den = kanonic_machine::ops::RMS_EPS_DEN as u64;
    // Mixes: both pair kinds of several layers; 1 to 9 entries (K3.1's most: 8 snapshots and p) and 16 (the kernel's
    // bound); an all-zero entry; entries aligned with the weight and against it (scores far apart: the softmax clamp).
    for (case, nent) in [1usize, 2, 3, 5, 9, 16, 2, 4, 9].into_iter().enumerate() {
        let l = case % model.cfg.num_hidden_layers;
        let pair = if case % 2 == 0 { format!("model.layers.{l}.self_attention_res_combined") } else { format!("model.layers.{l}.mlp_res_combined") };
        let w = model.tf(&pair).into_owned();
        let mut ent: Vec<Vec<i64>> = (0..nent).map(|_| (0..n).map(|_| rng.range(-(1 << 24), 1 << 24) >> (rng.next() % 20)).collect()).collect();
        if case == 6 {
            ent[0].iter_mut().for_each(|v| *v = 0);
            h.zero_entry += 1;
        }
        if case >= 7 {
            let big = (1i64 << 30) - 1;
            for (i, e) in ent.iter_mut().enumerate() {
                for (x, &wq) in e.iter_mut().zip(&w.q) {
                    let s = if wq >= 0 { 1 } else { -1 };
                    *x = if i == 0 { s * big } else if i % 2 == 1 { -s * big } else { 0 };
                }
            }
        }
        let (b, p) = (ent[..nent - 1].to_vec(), ent[nent - 1].clone());
        let mut sites = Sites::new();
        let out = model.mix(&p, &b, &pair, &mut sites);
        o.u8(b'M');
        o.u32(nent as u32);
        o.u32(n as u32);
        o.i32(w.e_rows[0]);
        o.u64(den);
        for e in &b {
            e.iter().for_each(|&x| o.i64(x));
        }
        p.iter().for_each(|&x| o.i64(x));
        o.i16s(&w.q);
        out.iter().for_each(|&x| o.i64(x));
        o.u64(sites.p_grid_sat);
        o.u64(sites.lut_domain_clamp);
        h.mixes += 1;
        h.single_entry += (nent == 1) as u64;
        h.max_entries += (nent == 16) as u64;
        h.softmax_clamps += sites.lut_domain_clamp;
    }
    // Residual adds: af1_to_p (from zero) and add_af1_into_p; a base above P (a left shift) and below it (RNE); sums
    // past the i32 rails.
    for case in 0..6 {
        let mut a = random_af1(&mut rng, n, 15);
        let mut p: Vec<i64> = (0..n).map(|_| rng.range(-(1 << 30), 1 << 30)).collect();
        match case {
            1 => a.e = -30,
            2 => a.e = 0,
            3 => {
                p[0] = i32::MAX as i64 - 3;
                a.vals[0] = 1 << 15;
                a.e = 0;
                p[n - 1] = i32::MIN as i64 + 3;
                a.vals[n - 1] = -(1 << 15);
            }
            _ => {}
        }
        let zero_first = case == 0 || case == 4;
        let mut sites = Sites::new();
        let got = if zero_first {
            Model::af1_to_p(&a, &mut sites)
        } else {
            let mut q = p.clone();
            Model::add_af1_into_p(&mut q, &a, &mut sites);
            q
        };
        o.u8(b'P');
        o.u32(n as u32);
        o.u8(zero_first as u8);
        o.i32(a.e);
        p.iter().for_each(|&x| o.i64(x));
        o.i32s(&a.vals);
        got.iter().for_each(|&x| o.i64(x));
        o.u64(sites.p_grid_sat);
        obs(&mut o, &sites, "attnres_p");
        h.adds += 1;
        h.zero_first += zero_first as u64;
        h.add_sats += sites.p_grid_sat;
        h.left_shift += (a.e > kanonic_machine::state::P_GRID) as u64;
        h.right_shift += (a.e < kanonic_machine::state::P_GRID) as u64;
    }
    o.u8(0);
    std::fs::write(path, &o.0).expect("write the mix vectors");
    h
}

#[test]
#[ignore = "needs gcc: the CPU check of the header's AttnRes mix and residual add"]
fn the_mix_and_the_residual_add_match_the_machine() {
    let model = kanonic_dispute::honest::load_model_rooted();
    let out = root().join("out/gpu");
    std::fs::create_dir_all(&out).expect("out/gpu");
    let vectors = out.join("mix_vectors.bin");
    let h = write_mix_vectors(&model, &vectors);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
    let c = dir.join("check_mix.c");
    let exe = out.join("check_mix");
    let ok = |s: std::process::ExitStatus, what: &str| assert!(s.success(), "{what} failed");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-o"]).arg(&exe).arg(&c).arg("-lm").status().expect("run gcc"), "gcc");
    let run = Command::new(&exe).arg(&vectors).output().expect("run the checker");
    let text = String::from_utf8_lossy(&run.stdout);
    println!("{text}");
    println!("mix hard cases: {h:?}");
    assert!(text.contains("MIX_FAILS: 0") && run.status.success(), "the header's mix or residual add differs from the machine");
    let (eo, co, emu) = (out.join("emu_k11.o"), out.join("check_mix_emu.o"), out.join("check_mix_emu"));
    ok(Command::new("g++").args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&eo).arg(dir.join("emu_kernels.cpp")).status().expect("run g++"), "g++");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DK3Q_EMULATE", "-c", "-o"]).arg(&co).arg(&c).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&emu).arg(&co).arg(&eo).arg("-lm").status().expect("link"), "the link");
    for threads in ["32", "256"] {
        let run = Command::new(&emu).arg(&vectors).env("K3Q_EMU_THREADS", threads).output().expect("run the emulated K11/K12");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("emulated K11/K12, {threads} threads a block:\n{text}");
        assert!(text.contains("(the header and the emulated kernels)") && text.contains("MIX_FAILS: 0") && run.status.success(), "the emulated K11/K12 differ from the machine");
    }
    // The same checker through the CUDA shim built in host mode.
    shim_host_check(&co, &out.join("check_mix_shim"), &vectors, "MIX_FAILS: 0");
    for (what, n) in [
        ("single-entry mixes", h.single_entry),
        ("16-entry mixes", h.max_entries),
        ("all-zero entries", h.zero_entry),
        ("softmax clamps", h.softmax_clamps),
        ("af1_to_p adds", h.zero_first),
        ("residual saturations", h.add_sats),
        ("left shifts", h.left_shift),
        ("right shifts", h.right_shift),
    ] {
        assert!(n > 0, "mix: no {what} in the vectors");
    }
}

// ---- the MoE glue (the router, the aggregation, the tail's combination) ---------------------------

#[derive(Default, Debug)]
struct MoeHard {
    routers: u64,
    router_ties_at_k: u64,
    router_clamps: u64,
    aggs: u64,
    agg_zero_all: u64,
    agg_zero_some: u64,
    agg_align_clamps: u64,
    agg_store_sats: u64,
    combines: u64,
    combine_zero_side: u64,
    combine_align_clamps: u64,
    norm_floors: u64,
    mxfp8_zero_blocks: u64,
}

fn af1_out(o: &mut Out, a: &Af1) {
    o.i32(a.e);
    o.i32s(&a.vals);
}

fn store_obs(o: &mut Out, s: &Sites) {
    o.u64(s.af1_store_sat);
    obs(o, s, "af1_store");
    o.u64(s.agg_align_clamp);
}

fn write_moe_vectors(model: &Model, path: &Path) -> MoeHard {
    use kanonic_machine::ops::{moe_aggregate, moe_combine, router_score, router_select, router_weights};
    let mut o = Out(b"K3QMO1\0\0".to_vec());
    let mut h = MoeHard::default();
    let luts = &model.luts;
    o.u8(b'T');
    for i in 0..=u16::MAX {
        o.0.extend_from_slice(&luts.sig(i as i16).to_le_bytes());
    }
    let mut rng = Lcg(0x6a6_3001);
    // Router: the fixture's size and K3.1's (896 experts, top 16); ties at the k-th place (the lower index wins); dots
    // large enough to clamp σ's argument; both renormalizations.
    for (case, (n, k, renorm)) in [(8usize, 2usize, true), (896, 16, true), (896, 16, false), (64, 16, true), (896, 16, true), (8, 1, true)].into_iter().enumerate() {
        let dots: Vec<i64> = (0..n).map(|_| rng.range(-(1 << 40), 1 << 40) >> (rng.next() % 30)).collect();
        let grids: Vec<i32> = (0..n).map(|_| -((rng.next() % 40) as i32) + if case == 4 { 20 } else { 0 }).collect();
        let mut bias: Vec<i64> = (0..n).map(|_| rng.range(-2000, 2000)).collect();
        let mut s = Sites::new();
        let mut r: Vec<i64> = (0..n).map(|i| {
            let (ri, c) = router_score(dots[i], grids[i], luts);
            s.lut_domain_clamp += c as u64;
            ri
        }).collect();
        if case == 3 {
            // A tie straddling the k-th place: equal keys at indices 5 and 40, both at the boundary.
            let order = router_select(&r, &bias, n);
            let (a, b) = (order[k - 1], order[k]);
            bias[b] = r[a] + bias[a] - r[b];
            let _ = &mut r;
            h.router_ties_at_k += 1;
        }
        let sel = router_select(&r, &bias, k);
        let w = router_weights(&r, &sel, renorm);
        o.u8(b'R');
        o.u32(n as u32);
        o.u32(k as u32);
        o.u8(renorm as u8);
        for i in 0..n {
            o.i64(dots[i]);
            o.i32(grids[i]);
        }
        bias.iter().for_each(|&b| o.i64(b));
        r.iter().for_each(|&x| o.i64(x));
        sel.iter().for_each(|&i| o.u32(i as u32));
        w.iter().for_each(|&x| o.i64(x));
        o.u64(s.lut_domain_clamp);
        h.routers += 1;
        h.router_clamps += s.lut_domain_clamp;
    }
    // Aggregation: K3.1's 16 experts over the latent width (fixture's and K3.1's 3,584); some outputs zero, all zero;
    // bases spread past AGG_ALIGN_DMAX (right alignments of nonzero values); values at the KF19 rail.
    let dim_fx = model.cfg.routed_expert_hidden_size.unwrap_or(512);
    for case in 0..8 {
        let (k, dim) = if case % 2 == 0 { (16usize, 3584usize) } else { (2, dim_fx) };
        let mut outs: Vec<Af1> = (0..k)
            .map(|_| {
                let bits = 15 + (rng.next() % 7) as i64;
                random_af1(&mut rng, dim, bits)
            })
            .collect();
        let mut w: Vec<i64> = (0..k).map(|_| rng.range(0, 32768)).collect();
        match case {
            1 => outs.iter_mut().for_each(|a| a.vals.iter_mut().for_each(|v| *v = 0)),
            2 => {
                outs[3].vals.iter_mut().for_each(|v| *v = 0);
                outs[0].e = -40;
                outs[1].e = 10;
            }
            4 => {
                for a in outs.iter_mut() {
                    a.vals.iter_mut().for_each(|v| *v = if *v < 0 { -(32767 << 7) } else { 32767 << 7 });
                    a.e = 17;
                }
                w.iter_mut().for_each(|x| *x = 32767);
            }
            // The edges: the extreme at the LAST element (the last thread of any block size that divides the width owns
            // it), then at the first.
            6 | 7 => {
                let at = if case == 6 { dim - 1 } else { 0 };
                for a in outs.iter_mut() {
                    a.vals.iter_mut().for_each(|v| *v /= 64);
                }
                outs[0].vals[at] = 32767 << 7;
            }
            _ => {}
        }
        let mut s = Sites::new();
        let agg = moe_aggregate(&w, &outs, dim, &mut s);
        o.u8(b'A');
        o.u32(k as u32);
        o.u32(dim as u32);
        w.iter().for_each(|&x| o.i64(x));
        for a in &outs {
            af1_out(&mut o, a);
        }
        af1_out(&mut o, &agg);
        store_obs(&mut o, &s);
        // The aggregation's two histograms: one entry each per call (absent when every output was zero).
        let one = |m: &std::collections::BTreeMap<u32, u64>| -> (u8, u32) { m.keys().next().map_or((0, 0), |&d| (1, d)) };
        let (sp, spv) = one(&s.agg_spread_hist);
        let (bp, bpv) = one(&s.agg_acc_bits_hist);
        o.u8(sp);
        o.u32(spv);
        o.u8(bp);
        o.u32(bpv);
        h.aggs += 1;
        h.agg_zero_all += (case == 1) as u64;
        h.agg_zero_some += (case == 2) as u64;
        h.agg_align_clamps += s.agg_align_clamp;
        h.agg_store_sats += s.af1_store_sat;
    }
    // The tail's combination: routed and shared, either side zero, bases far apart.
    for case in 0..5 {
        let dim = model.cfg.hidden_size;
        let mut a = random_af1(&mut rng, dim, 15);
        let mut b = random_af1(&mut rng, dim, 18);
        match case {
            1 => a.vals.iter_mut().for_each(|v| *v = 0),
            2 => b.vals.iter_mut().for_each(|v| *v = 0),
            3 => {
                a.e = -40;
                b.e = 12;
            }
            _ => {}
        }
        let mut s = Sites::new();
        let out = moe_combine(&a, &b, &mut s);
        o.u8(b'X');
        o.u32(dim as u32);
        af1_out(&mut o, &a);
        af1_out(&mut o, &b);
        af1_out(&mut o, &out);
        store_obs(&mut o, &s);
        h.combines += 1;
        h.combine_zero_side += (case == 1 || case == 2) as u64;
        h.combine_align_clamps += s.agg_align_clamp;
    }
    // The latent's AF1-input norm (`rmsnorm_af1`, the fixture's own routed_expert_norm weight; the width K3.1's 3,584 as
    // well), at an ordinary base, a base so fine the floor fires, a coarse base, and the zero vector.
    let lw_name = format!("model.layers.1.block_sparse_moe.routed_expert_norm.weight");
    let lw = model.tf(&lw_name).into_owned();
    for (case, base) in [-20i32, -45, 8, -20, -20].into_iter().enumerate() {
        let n = if case == 3 { 3584 } else { lw.q.len() };
        let w = if n == lw.q.len() { lw.clone() } else {
            let q: Vec<i16> = (0..n).map(|_| rng.range(-20000, 20000) as i16).collect();
            Int16Tensor { shape: vec![n], rows: 1, cols: n, q, e_rows: lw.e_rows.clone(), per_tensor: true }
        };
        let mut x = random_af1(&mut rng, n, 15);
        x.e = base;
        if case == 4 {
            x.vals.iter_mut().for_each(|v| *v = 0);
        }
        let mut s = Sites::new();
        let out = kanonic_machine::ops::rmsnorm_af1(&x, &w, &lw_name, "rms_out_moe_latent", &mut s);
        o.u8(b'N');
        o.u32(n as u32);
        o.i32(x.e);
        o.i32(w.e_rows[0]);
        o.i32(kanonic_machine::ops::RMS_OUT_GRID);
        o.i32(kanonic_machine::ops::RMS_EPS_E_MIN);
        o.u64(kanonic_machine::ops::RMS_EPS_DEN as u64);
        o.i32s(&x.vals);
        o.i16s(&w.q);
        o.i32s(&out);
        o.u64(s.rms_eps_floor);
        o.u32(s.norm_isqrt_bits.get("rms_out_moe_latent").copied().unwrap_or(0));
        o.u64(s.fixed_grid_by_site.get("rms_out").copied().unwrap_or(0));
        obs(&mut o, &s, "rms_out_moe_latent");
        h.norm_floors += s.rms_eps_floor;
    }
    // The latent's MXFP8 conversion (`af1_to_mxfp8`): both widths; an all-zero block; extremes in the first and last
    // blocks.
    for case in 0..4 {
        let n = if case % 2 == 0 { 3584 } else { 512 };
        let mut x = random_af1(&mut rng, n, 15);
        if case == 2 {
            x.vals[..32].iter_mut().for_each(|v| *v = 0);
            x.vals[n - 1] = 32767 << 7;
            x.vals[0] = 0;
        }
        if case == 3 {
            x.vals[0] = -(32767 << 7);
        }
        let mut s = Sites::new();
        let m = af1_to_mxfp8(&x, &mut s);
        o.u8(b'F');
        o.u32(n as u32);
        o.i32(x.e);
        o.i32s(&x.vals);
        o.i32s(&m.ahat);
        o.i16s(&m.scale_exps);
        o.u64(s.e4m3_clamp);
        h.mxfp8_zero_blocks += m.scale_exps.iter().filter(|&&e| e == -127).count() as u64;
    }
    o.u8(0);
    std::fs::write(path, &o.0).expect("write the MoE vectors");
    h
}

#[test]
#[ignore = "needs gcc: the CPU check of the header's MoE glue"]
fn the_moe_glue_matches_the_machine() {
    let model = kanonic_dispute::honest::load_model_rooted();
    let out = root().join("out/gpu");
    std::fs::create_dir_all(&out).expect("out/gpu");
    let vectors = out.join("moe_vectors.bin");
    let h = write_moe_vectors(&model, &vectors);
    let c = Path::new(env!("CARGO_MANIFEST_DIR")).join("c/check_moe.c");
    let exe = out.join("check_moe");
    assert!(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-o"]).arg(&exe).arg(&c).arg("-lm").status().expect("run gcc").success(), "gcc failed");
    let run = Command::new(&exe).arg(&vectors).output().expect("run the checker");
    let text = String::from_utf8_lossy(&run.stdout);
    println!("{text}");
    println!("MoE glue hard cases: {h:?}");
    assert!(text.contains("MOE_FAILS: 0") && run.status.success(), "the header's MoE glue differs from the machine");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
    let (eo, co, emu) = (out.join("emu_k13.o"), out.join("check_moe_emu.o"), out.join("check_moe_emu"));
    let ok = |s: std::process::ExitStatus, what: &str| assert!(s.success(), "{what} failed");
    ok(Command::new("g++").args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&eo).arg(dir.join("emu_kernels.cpp")).status().expect("run g++"), "g++");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DK3Q_EMULATE", "-c", "-o"]).arg(&co).arg(&c).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&emu).arg(&co).arg(&eo).arg("-lm").status().expect("link"), "the link");
    // K3Q_EMU_K13F=1: the multi-block router through K13F's one launch (the rows form) instead of K13M's three.
    for (k13f, name) in [("0", "K13M"), ("1", "K13F")] {
        for threads in ["32", "256"] {
            let run = Command::new(&emu).arg(&vectors).env("K3Q_EMU_THREADS", threads).env("K3Q_EMU_K13F", k13f).output().expect("run the emulated K13/K14/K15");
            let text = String::from_utf8_lossy(&run.stdout);
            println!("emulated K13/K14/K15 (the multi-block router as {name}), {threads} threads a block:\n{text}");
            assert!(text.contains("(the header and the emulated kernels)") && text.contains("MOE_FAILS: 0") && run.status.success(), "the emulated MoE kernels ({name}) differ from the machine");
        }
    }
    // K13F against K13M where the machine's records are few: sizes, top k, ties across groups (check_k13f.c).
    let (ko, kemu) = (out.join("check_k13f.o"), out.join("check_k13f"));
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&ko).arg(dir.join("check_k13f.c")).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&kemu).arg(&ko).arg(&eo).status().expect("link"), "the link");
    for threads in ["32", "256"] {
        let run = Command::new(&kemu).env("K3Q_EMU_THREADS", threads).output().expect("run the K13F edge check");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("K13F against K13M, {threads} threads a block:\n{text}");
        eprintln!("{}", String::from_utf8_lossy(&run.stderr));
        assert!(text.contains(" 0 fail") && run.status.success(), "K13F and K13M part");
    }
    // The same checker through the CUDA shim built in host mode.
    shim_host_check(&co, &out.join("check_moe_shim"), &vectors, "MOE_FAILS: 0");
    for (what, n) in [
        ("ties at the k-th place", h.router_ties_at_k),
        ("router σ clamps", h.router_clamps),
        ("all-zero aggregations", h.agg_zero_all),
        ("aggregations with a zero expert", h.agg_zero_some),
        ("aggregation right alignments", h.agg_align_clamps),
        ("aggregation store saturations", h.agg_store_sats),
        ("combinations with a zero side", h.combine_zero_side),
        ("combination right alignments", h.combine_align_clamps),
        ("latent-norm floors", h.norm_floors),
        ("all-zero MXFP8 blocks", h.mxfp8_zero_blocks),
    ] {
        assert!(n > 0, "MoE glue: no {what} in the vectors");
    }
}

// ---- the MLA attention core ---------------------------------------------------------------------------------

#[derive(Default, Debug)]
struct MlaHard {
    cores: u64,
    single_position: u64,
    gapped_sets: u64,
    tied_logits: u64,
    softmax_clamps: u64,
    gated_sats: u64,
    k31_shaped: u64,
    left_shift: u64,
}

/// A KF19 value: a 15-bit mantissa times 2^x, x in 0..=7 (the cache's and q's stores).
fn kf19_rand(rng: &mut Lcg, mag: u32) -> i32 {
    let m = rng.range(-32767, 32768) as i32;
    let x = (rng.next() % (mag as u64 + 1)) as u32;
    m << x
}

/// One C record: the expected outputs are the machine's OWN `ops::mla_attention_core` (moved verbatim out of
/// `Model::mla_step`), with a fresh Sites for its softmax clamps.
#[allow(clippy::too_many_arguments)]
fn mla_record(o: &mut Out, h: &mut MlaHard, luts: &kanonic_machine::lut::Luts, scale: i64, dims: (usize, usize, usize, usize),
              att: &[usize], q_e: i32, q: &[i32], kp: &[Vec<i32>], kr: &[Vec<i32>], v: &[Vec<i32>], gate: &[u16]) {
    use kanonic_machine::ops::{mla_attention_core, MlaCoreIn};
    let (h_n, dn, dr, dvh) = dims;
    let p = kp.len();
    let mut sites = Sites::new();
    let x = MlaCoreIn { q, q_e, att, k_pass: kp, k_rot: kr, v, gate };
    let (gated, sat, amax) = mla_attention_core(&x, dims, scale, luts, &mut sites);
    o.u8(b'C');
    for d in [h_n, dn, dr, dvh, att.len(), p] {
        o.u32(d as u32);
    }
    o.i32(q_e);
    o.i64(scale);
    o.i32s(q);
    o.i32s(&att.iter().map(|&a| a as i32).collect::<Vec<_>>());
    kp.iter().for_each(|r| o.i32s(r));
    kr.iter().for_each(|r| o.i32s(r));
    v.iter().for_each(|r| o.i32s(r));
    gate.iter().for_each(|g| o.0.extend_from_slice(&g.to_le_bytes()));
    o.i32s(&gated);
    o.u64(sat);
    o.i64(amax);
    o.u64(sites.lut_domain_clamp);
    h.cores += 1;
    h.single_position += (att.len() == 1) as u64;
    h.gapped_sets += att.windows(2).any(|w| w[1] > w[0] + 1) as u64;
    h.softmax_clamps += sites.lut_domain_clamp;
    h.gated_sats += sat;
    h.left_shift += (15 - (q_e + kanonic_machine::state::MLA_KPASS_GRID + 10) < 0) as u64;
}

fn write_mla_vectors(model: &Model, path: &Path) -> MlaHard {
    let mut o = Out(b"K3QML1\0\0".to_vec());
    let mut h = MlaHard::default();
    let luts = &model.luts;
    o.u8(b'T');
    for i in 0..=u16::MAX {
        o.0.extend_from_slice(&luts.exp(i as i16).to_le_bytes());
    }
    let scale = model.mla_scale();
    let cfg = &model.cfg;
    let fixture = (cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim);
    let mut rng = Lcg(0x6a9b_0001);
    // (dims, positions, the set: every k-th position from `first`, q's exponent range, the cache's, a case)
    let cases: Vec<((usize, usize, usize, usize), usize, usize, usize, u32, u32, &str)> = vec![
        (fixture, 20, 1, 0, 3, 5, "all"),
        (fixture, 1, 1, 0, 3, 5, "one"),
        (fixture, 40, 3, 2, 3, 5, "gaps"),
        (fixture, 16, 1, 0, 0, 0, "ties"),
        (fixture, 30, 1, 0, 7, 7, "clamp"),
        (fixture, 12, 1, 0, 2, 7, "sat"),
        (fixture, 10, 1, 0, 0, 2, "left"),
        ((8, 128, 64, 128), 300, 1, 3, 3, 6, "k31"),
    ];
    for (dims, p, step, first, qmag, kmag, case) in cases {
        let (h_n, dn, dr, dvh) = dims;
        let att: Vec<usize> = (first..p).step_by(step).collect();
        let q_e = match case {
            "left" => 20,
            "clamp" => -14,
            _ => -24 - (rng.next() % 6) as i32,
        };
        let mut q: Vec<i32> = (0..h_n * (dn + dr)).map(|_| kf19_rand(&mut rng, qmag) >> 4).collect();
        if case == "ties" {
            q.iter_mut().for_each(|x| *x = 0);
            h.tied_logits += 1;
        }
        if case == "left" {
            q.iter_mut().for_each(|x| *x >>= 12);
        }
        let mut kp: Vec<Vec<i32>> = (0..p).map(|_| (0..h_n * dn).map(|_| kf19_rand(&mut rng, kmag)).collect()).collect();
        let kr: Vec<Vec<i32>> = (0..p).map(|_| (0..dr).map(|_| kf19_rand(&mut rng, kmag)).collect()).collect();
        // "sat": every v at the KF19 rail, one sign, so the aggregate (a convex combination) sits at the rail and a gate above
        // 1.0 saturates the gated store
        let v: Vec<Vec<i32>> = (0..p)
            .map(|_| (0..h_n * dvh).map(|_| if case == "sat" { 32767 << 7 } else { kf19_rand(&mut rng, 4) }).collect())
            .collect();
        if case == "clamp" {
            // one position aligned with q (its logits far above the others): the rest hit the LUT's floor
            for hh in 0..h_n {
                for d in 0..dn {
                    kp[att[0]][hh * dn + d] = q[hh * (dn + dr) + d].signum() * (32767 << 7);
                }
            }
        }
        let gate: Vec<u16> = (0..h_n * dvh)
            .map(|i| match (case, i % 5) {
                // the gate's rail (u16 max, beyond the sigmoid's 1.0): the aggregate is a convex combination of KF19
                // values, so only a gate above 1.0 can saturate the gated store
                ("sat", _) => 65535,
                (_, 0) => 0,
                (_, 1) => 32768,
                _ => (rng.next() % 32769) as u16,
            })
            .collect();
        if case == "k31" {
            h.k31_shaped += 1;
        }
        mla_record(&mut o, &mut h, luts, scale, dims, &att, q_e, &q, &kp, &kr, &v, &gate);
    }
    o.u8(0);
    std::fs::write(path, &o.0).expect("write the MLA vectors");
    h
}

#[test]
#[ignore = "needs gcc and g++: the CPU check of the MLA attention core, the header and the emulated K18"]
fn the_mla_core_matches_the_machine() {
    let model = kanonic_dispute::honest::load_model_rooted();
    let out = root().join("out/gpu");
    std::fs::create_dir_all(&out).expect("out/gpu");
    let vectors = out.join("mla_vectors.bin");
    let h = write_mla_vectors(&model, &vectors);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
    let c = dir.join("check_mla.c");
    let exe = out.join("check_mla");
    let ok = |s: std::process::ExitStatus, what: &str| assert!(s.success(), "{what} failed");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-o"]).arg(&exe).arg(&c).arg("-lm").status().expect("run gcc"), "gcc");
    let run = Command::new(&exe).arg(&vectors).output().expect("run the checker");
    let text = String::from_utf8_lossy(&run.stdout);
    println!("{text}");
    eprintln!("{}", String::from_utf8_lossy(&run.stderr));
    println!("MLA core hard cases: {h:?}");
    assert!(text.contains("MLA_FAILS: 0") && run.status.success(), "the header's MLA core differs from the machine");
    let (eo, co, emu) = (out.join("emu_k18.o"), out.join("check_mla_emu.o"), out.join("check_mla_emu"));
    ok(Command::new("g++").args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&eo).arg(dir.join("emu_kernels.cpp")).status().expect("run g++"), "g++");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DK3Q_EMULATE", "-c", "-o"]).arg(&co).arg(&c).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&emu).arg(&co).arg(&eo).arg("-lm").status().expect("link"), "the link");
    for threads in ["32", "256"] {
        let run = Command::new(&emu).arg(&vectors).env("K3Q_EMU_THREADS", threads).output().expect("run the emulated K18");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("emulated K18, {threads} threads a block:\n{text}");
        eprintln!("{}", String::from_utf8_lossy(&run.stderr));
        assert!(text.contains("MLA_FAILS: 0") && run.status.success(), "the emulated K18 differs from the machine");
    }
    // The same checker through the CUDA shim built in host mode.
    shim_host_check(&co, &out.join("check_mla_shim"), &vectors, "MLA_FAILS: 0");
    for (what, n) in [
        ("single-position sets", h.single_position),
        ("gapped sets", h.gapped_sets),
        ("tied logits", h.tied_logits),
        ("softmax clamps", h.softmax_clamps),
        ("gated saturations", h.gated_sats),
        ("K3.1-shaped cores", h.k31_shaped),
        ("left shifts (sh < 0)", h.left_shift),
    ] {
        assert!(n > 0, "MLA core: no {what} in the vectors");
    }
}

// ---- the DSA indexer's scores -----------------------------------------------------------------------------

#[derive(Default, Debug)]
struct DsaHard {
    sets: u64,
    single_position: u64,
    all_dots_negative: u64,
    tied_scores: u64,
    rail_fits: u64,
    rail_flagged: u64,
    k31_shaped: u64,
    /// The §11 boundary's keys, each in a record of its own.
    one_row_boundary: u64,
}

/// One S record: the expected scores are the machine's OWN `ops::dsa_score_arith` over a key INSIDE the §11 domain,
/// and 0 with the flag set for one outside it — what the machine's checked scorer and the device both do. The raw
/// arithmetic is used only to distinguish the i64 rail in the dedicated record.
fn dsa_record(o: &mut Out, h: &mut DsaHard, heads: usize, d: usize, q: &[i32], w: &[i32], keys: &[Vec<i32>]) {
    use kanonic_machine::ops::{dsa_key_in_domain, dsa_score_arith};
    let wide = |v: &[i32]| v.iter().map(|&x| x as i64).collect::<Vec<i64>>();
    let (qw, ww) = (wide(q), wide(w));
    let raw: Vec<Option<i64>> = keys.iter().map(|k| dsa_score_arith(&qw, &ww, &wide(k), heads, d)).collect();
    let bad: Vec<bool> = keys.iter().map(|k| k.iter().any(|&v| !dsa_key_in_domain(v as i64, heads, d))).collect();
    o.u8(b'S');
    for v in [heads, d, keys.len()] {
        o.u32(v as u32);
    }
    o.i32s(q);
    o.i32s(w);
    keys.iter().for_each(|k| o.i32s(k));
    raw.iter().zip(&bad).for_each(|(g, b)| o.i64(if *b { 0 } else { g.unwrap_or(0) }));
    raw.iter().zip(&bad).for_each(|(g, b)| o.u8((*b || g.is_none()) as u8));
    h.sets += 1;
    h.single_position += (keys.len() == 1) as u64;
    h.rail_flagged += raw.iter().zip(&bad).filter(|(g, b)| **b || g.is_none()).count() as u64;
    h.k31_shaped += (heads == 32 && d == 128 && keys.len() >= 2048) as u64;
}

fn write_dsa_vectors(model: &Model, path: &Path) -> DsaHard {
    let mut o = Out(b"K3QDS1\0\0".to_vec());
    let mut h = DsaHard::default();
    let mut rng = Lcg(0x6a9b_2002);
    // A floating-base KF19 wide value (|v| <= 32767 * 2^7): the stores q, w and k come from.
    let kf19 = |rng: &mut Lcg| -> i32 { (rng.range(-32767, 32768) << (rng.next() % 8)) as i32 };
    let fixture = model.cfg.dsa.as_ref().map_or((8, 32, 2), |c| (c.index_num_heads, c.index_head_dim, c.index_topk));
    let (vh, vd, vk) = fixture;
    // random sets at the fixture's shape: 1 position, k, k + 1, 40
    for n in [1usize, vk, vk + 1, 40] {
        let q: Vec<i32> = (0..vh * vd).map(|_| kf19(&mut rng)).collect();
        let w: Vec<i32> = (0..vh).map(|_| kf19(&mut rng)).collect();
        let keys: Vec<Vec<i32>> = (0..n).map(|_| (0..vd).map(|_| kf19(&mut rng)).collect()).collect();
        dsa_record(&mut o, &mut h, vh, vd, &q, &w, &keys);
    }
    // every head's dot negative (q > 0, k < 0): every term is max(0, .) = 0
    {
        let q: Vec<i32> = (0..vh * vd).map(|_| kf19(&mut rng).abs().max(128)).collect();
        let w: Vec<i32> = (0..vh).map(|_| kf19(&mut rng)).collect();
        let keys: Vec<Vec<i32>> = (0..6).map(|_| (0..vd).map(|_| -kf19(&mut rng).abs().max(1)).collect()).collect();
        dsa_record(&mut o, &mut h, vh, vd, &q, &w, &keys);
        h.all_dots_negative += 1;
    }
    // ties: identical keys, equal scores
    {
        let q: Vec<i32> = (0..vh * vd).map(|_| kf19(&mut rng)).collect();
        let w: Vec<i32> = (0..vh).map(|_| kf19(&mut rng)).collect();
        let k: Vec<i32> = (0..vd).map(|_| kf19(&mut rng)).collect();
        dsa_record(&mut o, &mut h, vh, vd, &q, &w, &vec![k; 5]);
        h.tied_scores += 1;
    }
    // the i64 rail, both sides and both signs (2 heads of 128; key all i32::MAX):
    //   head 0: q16 = 2^24 at every j (q = i32::MAX), dot 2^62 - 2^31, w16 = +-2: term +-(2^63 - 2^32)
    //   head 1: q16 = 1 at j0 (fits: dot 2^31 - 1, term 2^32 - 2, the score 2^63 - 2) or at j0 and j1 (over: 2^63 + 2^32 - 4)
    for (over, sign) in [(false, 1i32), (true, 1), (false, -1), (true, -1)] {
        let (rh, rd) = (2usize, 128usize);
        let mut q = vec![i32::MAX; rd];
        q.extend((0..rd).map(|j| if j == 0 || (over && j == 1) { 128 } else { 0 }));
        let w = vec![256 * sign, 256 * sign];
        let keys = vec![vec![i32::MAX; rd]];
        let before = h.rail_flagged;
        dsa_record(&mut o, &mut h, rh, rd, &q, &w, &keys);
        assert_eq!(h.rail_flagged - before, 1, "the rail key is outside the domain (over = {over}, sign = {sign})");
        // The RAW arithmetic still distinguishes the i64 rail; the device's flag covers the domain.
        let wide = |v: &[i32]| v.iter().map(|&x| x as i64).collect::<Vec<i64>>();
        let raw = kanonic_machine::ops::dsa_score_arith(&wide(&q), &wide(&w), &wide(&keys[0]), rh, rd);
        assert_eq!(raw.is_none(), over, "the raw i64 rail (over = {over}, sign = {sign})");
        h.rail_fits += !over as u64;
    }
    // The §11 domain boundary at K3.1's shape: a ZERO score that is a REFUSAL and one that is
    // valid. The device must flag the first and not the second — the raw vector hash alone did not distinguish them.
    {
        let (kh, kd) = (32usize, 128usize);
        let q = vec![0i32; kh * kd];
        let w = vec![0i32; kh];
        let mut outside = vec![0i32; kd];
        outside[0] = 1 << 21; // |k| * H * d * 2^30 = 2^63: outside the strict bound
        let inside = vec![1 << 16; kd];
        let before = h.rail_flagged;
        dsa_record(&mut o, &mut h, kh, kd, &q, &w, &vec![outside.clone(), inside.clone()]);
        assert_eq!(h.rail_flagged - before, 1, "the boundary record: exactly one domain refusal");
        // ONE-ROW records: K19 exposes one error count per launch, so in the pair above a
        // device that flagged the INSIDE key instead counts 1 as well (a swapped-attribution control passes it).
        // Alone, each key's launch count is that key's flag: 1 for the outside key, 0 for the inside one.
        let before = h.rail_flagged;
        dsa_record(&mut o, &mut h, kh, kd, &q, &w, std::slice::from_ref(&outside));
        assert_eq!(h.rail_flagged - before, 1, "the outside key alone: one refusal");
        let before = h.rail_flagged;
        dsa_record(&mut o, &mut h, kh, kd, &q, &w, std::slice::from_ref(&inside));
        assert_eq!(h.rail_flagged - before, 0, "the inside key alone: none");
        h.one_row_boundary += 2;
    }
    // K3.1's shape: 32 heads of 128, 2,048 positions
    {
        let (kh, kd) = (32usize, 128usize);
        let q: Vec<i32> = (0..kh * kd).map(|_| kf19(&mut rng)).collect();
        let w: Vec<i32> = (0..kh).map(|_| kf19(&mut rng)).collect();
        let keys: Vec<Vec<i32>> = (0..2048).map(|_| (0..kd).map(|_| kf19(&mut rng)).collect()).collect();
        dsa_record(&mut o, &mut h, kh, kd, &q, &w, &keys);
    }
    o.u8(0);
    std::fs::write(path, &o.0).expect("write the DSA vectors");
    h
}

#[test]
#[ignore = "needs gcc and g++: the CPU check of the DSA indexer's scores, the header and the emulated K19"]
fn the_dsa_scores_match_the_machine() {
    let model = kanonic_dispute::honest::load_model_rooted();
    let out = root().join("out/gpu");
    std::fs::create_dir_all(&out).expect("out/gpu");
    let vectors = out.join("dsa_vectors.bin");
    let h = write_dsa_vectors(&model, &vectors);
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("c");
    let c = dir.join("check_dsa.c");
    let exe = out.join("check_dsa");
    let ok = |s: std::process::ExitStatus, what: &str| assert!(s.success(), "{what} failed");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-o"]).arg(&exe).arg(&c).arg("-lm").status().expect("run gcc"), "gcc");
    let run = Command::new(&exe).arg(&vectors).output().expect("run the checker");
    let text = String::from_utf8_lossy(&run.stdout);
    println!("{text}");
    eprintln!("{}", String::from_utf8_lossy(&run.stderr));
    println!("DSA scores hard cases: {h:?}");
    assert!(text.contains("DSA_FAILS: 0") && run.status.success(), "the header's DSA scores differ from the machine");
    let (eo, co, emu) = (out.join("emu_k19.o"), out.join("check_dsa_emu.o"), out.join("check_dsa_emu"));
    ok(Command::new("g++").args(["-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-c", "-o"]).arg(&eo).arg(dir.join("emu_kernels.cpp")).status().expect("run g++"), "g++");
    ok(Command::new("gcc").args(["-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-DK3Q_EMULATE", "-c", "-o"]).arg(&co).arg(&c).status().expect("run gcc"), "gcc");
    ok(Command::new("g++").arg("-pthread").arg("-o").arg(&emu).arg(&co).arg(&eo).arg("-lm").status().expect("link"), "the link");
    for threads in ["32", "256"] {
        let run = Command::new(&emu).arg(&vectors).env("K3Q_EMU_THREADS", threads).output().expect("run the emulated K19");
        let text = String::from_utf8_lossy(&run.stdout);
        println!("emulated K19, {threads} threads a block:\n{text}");
        eprintln!("{}", String::from_utf8_lossy(&run.stderr));
        assert!(text.contains("DSA_FAILS: 0") && run.status.success(), "the emulated K19 differs from the machine");
    }
    // The same checker through the CUDA shim built in host mode.
    shim_host_check(&co, &out.join("check_dsa_shim"), &vectors, "DSA_FAILS: 0");
    for (what, n) in [
        ("single-position sets", h.single_position),
        ("all-negative dots", h.all_dots_negative),
        ("tied scores", h.tied_scores),
        ("rail records that fit", h.rail_fits),
        ("flagged rail records", h.rail_flagged),
        ("K3.1-shaped sets", h.k31_shaped),
        ("one-row boundary records", h.one_row_boundary),
    ] {
        assert!(n > 0, "DSA scores: no {what} in the vectors");
    }
}

/// The nine sets a device is qualified on, written by the machine into `dir`.
fn write_corpus(model: &Model, dir: &Path) {
    write_vectors(model, &dir.join("exact_vectors.bin"));
    write_af1b_vectors(&dir.join("af1b_vectors.bin"));
    write_norm_vectors(model, &dir.join("norm_vectors.bin"));
    write_dense_vectors(model, &dir.join("dense_vectors.bin"));
    write_kprep_vectors(model, &dir.join("kprep_vectors.bin"));
    write_mix_vectors(model, &dir.join("mix_vectors.bin"));
    write_moe_vectors(model, &dir.join("moe_vectors.bin"));
    write_mla_vectors(model, &dir.join("mla_vectors.bin"));
    write_dsa_vectors(model, &dir.join("dsa_vectors.bin"));
}

/// The source tree's own copy of the corpus (`k3q/gpu-test-vectors`, what `--gpu-test-vectors` is given) is the
/// manifest's: the folder holds the manifest's nine files and no other, each of its length and of its digest. The test
/// below holds the WRITERS to the same manifest, so the writers, the manifest and the committed files cannot drift
/// apart. Nothing here writes into that folder.
#[test]
fn the_tree_holds_the_corpus_of_the_manifest() {
    use kanonic_gpu::qualify::{Corpus, CORPUS_DIR, MANIFEST};
    let dir = root().join(CORPUS_DIR);
    let mut held: Vec<String> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.expect("a directory entry").file_name().to_string_lossy().into_owned())
        .collect();
    held.sort();
    let mut named: Vec<String> = MANIFEST.iter().map(|e| format!("{}_vectors.bin", e.set)).collect();
    named.sort();
    assert_eq!(held, named, "{} does not hold exactly the manifest's nine files", dir.display());
    if let Err(e) = Corpus::open(&dir) {
        panic!("the tree's corpus is not the manifest's: {e}");
    }
}

/// What the host device compares: the card's pins less the two batched dense kernels it does not have.
fn host_pins() -> Vec<(&'static str, &'static str, u64)> {
    kanonic_gpu::qualify::PINS.iter().copied().filter(|p| !kanonic_gpu::qualify::BATCHED_DENSE.contains(&p.1)).collect()
}

/// The qualification's corpus and runner on the host device: the manifest is the corpus the machine writes (so it
/// cannot drift from the writers); a set that is absent, cut, padded or changed by one byte is refused by name before
/// anything is parsed; the runner passes on the machine's own kernels with the pinned counts; and a value altered on
/// its way back from the device fails the run at its own kernel and record.
#[test]
fn a_device_is_qualified_on_the_corpus_the_machine_writes() {
    use kanonic_gpu::backend::HostDevice;
    use kanonic_gpu::qualify::{admit, open_qualified, qualify, qualify_sets, Corpus, MANIFEST, PINS};
    let host_pins = host_pins();
    let model = kanonic_dispute::honest::load_model_rooted();
    let dir = root().join(format!("out/gpu-qualify-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    write_corpus(&model, &dir);
    let mut wrong: Vec<String> = Vec::new();
    let corpus = Corpus::open(&dir).unwrap_or_else(|e| panic!("the machine-written corpus is not the manifest's: {e}"));

    // The corpus controls, on a copy with ONE set altered: the first and the last set, at the first and the last byte.
    let scratch = dir.join("altered");
    let reason = |set: &str, alter: &dyn Fn(&mut Vec<u8>) -> bool| -> String {
        let _ = std::fs::remove_dir_all(&scratch);
        std::fs::create_dir(&scratch).expect("the scratch corpus");
        for e in &MANIFEST {
            let name = format!("{}_vectors.bin", e.set);
            let mut bytes = std::fs::read(dir.join(&name)).expect("a set of the corpus");
            if e.set != set || alter(&mut bytes) {
                std::fs::write(scratch.join(&name), &bytes).expect("write the scratch set");
            }
        }
        match Corpus::open(&scratch) {
            Ok(_) => "ACCEPTED".into(),
            Err(e) => e,
        }
    };
    for set in ["exact", "moe", "dsa"] {
        let cases: [(&str, &dyn Fn(&mut Vec<u8>) -> bool, &str); 6] = [
            ("its first byte changed", &|b| { b[0] ^= 1; true }, "digest"),
            ("its last byte changed", &|b| { *b.last_mut().unwrap() ^= 0x80; true }, "digest"),
            ("a byte appended", &|b| { b.push(0); true }, "bytes, the manifest's set is"),
            ("its last byte cut", &|b| { b.pop(); true }, "bytes, the manifest's set is"),
            ("emptied", &|b| { b.clear(); true }, "bytes, the manifest's set is"),
            ("absent", &|_| false, "missing"),
        ];
        for (what, alter, want) in cases {
            let got = reason(set, alter);
            if !(got.contains(&format!("the {set} vectors")) && got.contains(want)) {
                wrong.push(format!("{set} {what}: {got}"));
            }
        }
    }
    if reason("none", &|_| true) != "ACCEPTED" {
        wrong.push("the unaltered copy of the corpus is refused (the control of the controls)".into());
    }
    // The open path. The corpus comes first: with a set missing, the refusal is the set's, whatever the loader would
    // have said, and the loader is not called. That holds for the card's own entry too (on a box with no card the
    // driver's refusal would otherwise come first).
    let _ = reason("mla", &|_| false);
    let loaded = std::cell::Cell::new(false);
    let load = || {
        loaded.set(true);
        Ok(HostDevice::default())
    };
    match open_qualified(&scratch, load, &host_pins) {
        Err(e) if e.contains("the mla vectors") && e.contains("missing") && !loaded.get() => {}
        other => wrong.push(format!("the open path with a set missing (loader called: {}): {:?}", loaded.get(), other.err())),
    }
    match kanonic_gpu::backend::CudaDevice::open("not a PTX", &scratch) {
        Err(e) if e.contains("the mla vectors") && e.contains("missing") => {}
        other => wrong.push(format!("the card's open with a set missing: {:?}", other.err())),
    }
    match kanonic_gpu::backend::CudaDevice::open("not a PTX", &dir) {
        Err(e) if !e.contains("vectors") => println!("QUALIFY_OPEN past the corpus, refused by the driver or the PTX: {e}"),
        other => wrong.push(format!("the card's open with the whole corpus and no PTX: {:?}", other.err())),
    }
    let _ = std::fs::remove_dir_all(&scratch);
    // With the corpus whole, the open path returns the device only when it is admitted: on its own pins yes; on the
    // card's pins no; failing under the runner no; and a loader's refusal is the path's refusal.
    if let Err(e) = open_qualified(&dir, || Ok(HostDevice::default()), &host_pins) {
        wrong.push(format!("the open path on the host device and its pins: {e}"));
    }
    match open_qualified(&dir, || Ok(HostDevice::default()), &PINS) {
        Err(e) if e.contains("K1C compared nothing") => {}
        other => wrong.push(format!("the open path on the host device and the card's pins: {:?}", other.err())),
    }
    let faulty = || {
        let dev = HostDevice::default();
        dev.get_one_shot_fault_slot().set(Some(1));
        Ok(dev)
    };
    match open_qualified(&dir, faulty, &host_pins) {
        Err(e) if e.contains("the device failed during qualification") => {}
        other => wrong.push(format!("the open path on a device that fails under the runner: {:?}", other.err())),
    }
    match open_qualified::<HostDevice>(&dir, || Err("the loader's refusal".into()), &host_pins) {
        Err(e) if e == "the loader's refusal" => {}
        other => wrong.push(format!("the open path with a loader that refuses: {:?}", other.err())),
    }

    // The runner alone, the digest out of the way. The last record a kernel ran in each set holds its expected values
    // and observations last: a bit changed in any of the bytes just before that record's end must be refused by the
    // comparison it lands in. On the host device this is the only place an observation's comparison is seen to refuse:
    // the wrong-answer control alters what is read back from the device, and the host device hands its observations
    // back as `Sites`, not as readbacks. (The exact set's records end with one row's dot and grid, 12 bytes; a bit
    // changed further back is an INPUT, and an input multiplied by a zero changes no output: 19 of the 27 bytes before
    // those 12 are such, measured.)
    for e in &MANIFEST {
        let honest = std::fs::read(dir.join(format!("{}_vectors.bin", e.set))).expect("a set of the corpus");
        let ends = match kanonic_gpu::qualify::run_unauthenticated_set(&HostDevice::default(), e.set, &honest) {
            Ok((_, ends)) if !ends.is_empty() => ends,
            Ok(_) => {
                wrong.push(format!("{}: the runner alone reports no kernel record", e.set));
                continue;
            }
            Err(why) => {
                wrong.push(format!("{}: the unaltered set through the runner alone: {why}", e.set));
                continue;
            }
        };
        let end = *ends.last().unwrap();
        let tail = if e.set == "exact" { 12 } else { 40 };
        // The norm record's sum of squares (two words, 22 to 37 bytes before its end) reaches a host device's `Sites`
        // only as its bit length, which the record also holds: a change of a low bit there is one the host device
        // cannot see (a card's two words are compared whole). Those 16 bytes are left out for it, by name.
        let unseen_on_host = |k: usize| e.set == "norm" && (22..=37).contains(&k);
        let accepted: Vec<usize> = (1..=tail)
            .filter(|&k| !unseen_on_host(k))
            .filter(|&k| {
                let mut b = honest.clone();
                b[end - k] ^= 1;
                kanonic_gpu::qualify::run_unauthenticated_set(&HostDevice::default(), e.set, &b).is_ok()
            })
            .collect();
        let altered = (1..=tail).filter(|&k| !unseen_on_host(k)).count();
        println!("QUALIFY_TAIL {}: {altered} of the {tail} bytes before byte {end} of {} altered one at a time, {} refused", e.set, honest.len(), altered - accepted.len());
        if !accepted.is_empty() {
            wrong.push(format!("{}: a bit changed {accepted:?} bytes before the end of its last kernel record is not refused by the runner", e.set));
        }
        // Every kernel record, not only the last (at most 40 of them, the first and the last among them): the byte
        // just before its end, the fourth and the eighth are expected values or observations, and each must be refused.
        let step = ends.len().div_ceil(40).max(1);
        let sample: Vec<usize> = ends.iter().copied().step_by(step).chain([end]).collect();
        let slipped: Vec<(usize, usize)> = sample
            .iter()
            .flat_map(|&at| [1usize, 4, 8].map(|k| (at, k)))
            .filter(|&(at, k)| !(e.set == "norm" && k > 21) && {
                let mut b = honest.clone();
                b[at - k] ^= 1;
                kanonic_gpu::qualify::run_unauthenticated_set(&HostDevice::default(), e.set, &b).is_ok()
            })
            .collect();
        println!("QUALIFY_RECORD_ENDS {}: {} kernel records, {} sampled, 3 bytes before each end altered one at a time, {} accepted", e.set, ends.len(), sample.len(), slipped.len());
        if !slipped.is_empty() {
            wrong.push(format!("{}: a bit changed (record end, bytes before it) {slipped:?} is not refused by the runner", e.set));
        }
    }
    if kanonic_gpu::qualify::run_unauthenticated_set(&HostDevice::default(), "mid", &[]).is_ok() {
        wrong.push("a set that is not of the manifest runs".into());
    }

    // The runner on the host device, the whole manifest.
    let sets: Vec<&'static str> = MANIFEST.iter().map(|e| e.set).collect();
    match qualify(&HostDevice::default(), &corpus) {
        Err(e) => wrong.push(format!("the host device is not qualified: {e}")),
        Ok(q) => {
            println!("QUALIFIED: {} | {} readbacks | {:.2} s", q.device, q.readbacks, q.seconds);
            for c in &q.coverage {
                println!("QUALIFY_COVERAGE {} {} {}", c.set, c.kernel, c.compared);
            }
            if let Err(e) = q.require(&host_pins) {
                wrong.push(format!("the host device's coverage is not the pinned one: {e}"));
            }
            // A pin one off, a pin for a kernel that did not run, and a kernel left unpinned are each refused.
            let mut off = host_pins.clone();
            off[0].2 += 1;
            let mut last_off = host_pins.clone();
            last_off.last_mut().unwrap().2 -= 1;
            for (what, pins, want) in [("the first count one over", &off[..], "exact: kernel K1 compared 14664, 14665 pinned"),
                                       ("the last count one under", &last_off[..], "dsa: kernel K19 compared 10301, 10300 pinned"),
                                       ("the card's pins on a device with no batched dense kernel", &PINS[..], "exact: kernel K1C compared nothing"),
                                       ("a kernel left unpinned", &host_pins[..host_pins.len() - 1], "dsa: kernel K19 compared 10301 and is not pinned")] {
                match q.require(pins) {
                    Err(e) if e.contains(want) => {}
                    other => wrong.push(format!("the coverage check on {what}: {other:?}")),
                }
            }
            // The wrong-answer control at the first readback, the last, and one in each quarter of the run: each must
            // fail at a kernel and a record, and the first is K1's first record's first dot.
            let n = q.readbacks;
            for k in [1, 2, n / 4, n / 2, 3 * n / 4, n - 1, n] {
                match qualify_sets(&HostDevice::default(), &corpus, &sets, Some(k)) {
                    Err(e) if e.contains(": kernel K") && e.contains(", record ") && e.contains("the device's") && (k != 1 || e.starts_with("exact: kernel K1, record 0, dot 0:")) => {}
                    other => wrong.push(format!("the wrong-answer control at readback {k} of {n}: {other:?}")),
                }
            }
            for k in [0, n + 1] {
                match qualify_sets(&HostDevice::default(), &corpus, &sets, Some(k)) {
                    Err(e) if e.contains(&format!("there is no readback {k}")) => {}
                    other => wrong.push(format!("the wrong-answer control at a readback that does not exist ({k}): {other:?}")),
                }
            }
        }
    }
    // Admission: the device comes back only when the whole manifest ran with exactly the pins it is held to. The host
    // device is admitted on its own pins and never on the card's; a device that fails while the runner is on it (its
    // first memory call, one in the middle, its last) is refused, which also shows the runner is what admission runs.
    match admit(HostDevice::default(), &corpus, &host_pins) {
        Ok((dev, q)) if q.coverage.len() == host_pins.len() => {
            let m = dev.memory();
            println!("QUALIFY_LEFT_ON_DEVICE {} bytes live after admission (peak {} bytes)", m.live.get(), m.peak.get());
            if m.live.get() != 0 {
                wrong.push(format!("the qualification left {} bytes live on the device", m.live.get()));
            }
        }
        other => wrong.push(format!("the host device on its own pins: {:?}", other.map(|(_, q)| q))),
    }
    match admit(HostDevice::default(), &corpus, &PINS) {
        Err(e) if e.contains("K1C compared nothing") => {}
        other => wrong.push(format!("the host device on the card's pins: {:?}", other.map(|(_, q)| q))),
    }
    let calls = {
        let dev = HostDevice::default();
        let counter = dev.calls();
        admit(dev, &corpus, &host_pins).expect("the honest admission");
        counter.get()
    };
    for at in [1, calls / 2, calls] {
        let dev = HostDevice::default();
        dev.get_one_shot_fault_slot().set(Some(at));
        match admit(dev, &corpus, &host_pins) {
            Err(e) if e.contains("the device failed during qualification") && e.contains("the seeded one-shot fault") => {}
            other => wrong.push(format!("a device failing at memory call {at} of {calls}: {:?}", other.map(|(_, q)| q))),
        }
    }
    std::fs::remove_dir_all(&dir).expect("remove the test's corpus");
    assert!(wrong.is_empty(), "{} cases:\n{}", wrong.len(), wrong.join("\n"));
}

