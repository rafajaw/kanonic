//! Where a MoE layer's routed-expert path spends one
//! token's time, phase by phase, through the machine's own public functions.
//!
//! For the given experts of one layer (in practice the 16 routed at one token), each of `w1`, `w3` and `w2` is:
//! - READ: the packed bytes and the scales, one `SafeTensorsFile::read_raw` each, one tensor after another, as
//!   `LazyExperts::decode_uncached` reads them (the shard files are opened before the clock starts);
//! - UNPACKED: `mxfp4_unpack`, the unpacked (`Doubled`) form;
//! - MULTIPLIED: `matmul_mxfp4` against a fixed MXFP8 activation of the tensor's width, once on the unpacked form
//!   (MATMUL_DOUBLED) and once on the read bytes kept packed (MATMUL_PACKED, what `decode_uncached` builds since 7a).
//!
//! Each phase is timed on its own, over all the tensors. The passes repeat everything, so with the page cache dropped
//! for the shard before the run (the driver's job), pass 1 reads cold and pass 2 warm. The checksum folds every dot
//! and grid, so the matmuls cannot be skipped. It must be equal between the two forms and across passes.
//!
//! Opt-in (`--ignored`): it needs a real sharded checkpoint.
//! ```text
//! K3Q_SHARD_DIR=<dir with config.json, the index and the layer's shard> K3Q_LAYER=1 K3Q_EXPERTS=e0,e1,... \
//!   cargo test --release -p kanonic-machine --test expert_path_timing -- --ignored --nocapture
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Instant;
use kanonic_load::config::K3Config;
use kanonic_load::safetensors_io::SafeTensorsFile;
use kanonic_load::weights::{load_weights_with, mxfp4_scale_exps, mxfp4_unpack, LoadOptions, Mxfp4Codes, Mxfp4Tensor, Operand};
use kanonic_machine::ops::{af1_to_mxfp8, matmul_bf16, matmul_mxfp4, Af1, Mxfp8Vec};
use kanonic_machine::sites::Sites;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
}

/// A fixed activation of width `n`: values in ±30,000 on grid 2^-14, encoded as the machine encodes one.
fn activation(n: usize, seed: u64) -> Mxfp8Vec {
    let mut r = Lcg(seed);
    let vals: Vec<i32> = (0..n).map(|_| (r.next() % 60_001) as i32 - 30_000).collect();
    af1_to_mxfp8(&Af1 { vals, e: -14 }, &mut Sites::new())
}

/// The first index where two slices differ (or where one ends), for an assertion that must not print whole tensors:
/// a failed `assert_eq!` on a 5.5 MB slice wrote a 49 MB log.
fn first_diff<T: PartialEq>(a: &[T], b: &[T]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x != y).or(if a.len() == b.len() { None } else { Some(a.len().min(b.len())) })
}

fn env(k: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| panic!("{k} is not set (see the module doc)"))
}

#[test]
#[ignore]
fn expert_path_timing() {
    let dir = PathBuf::from(env("K3Q_SHARD_DIR"));
    let layer: usize = env("K3Q_LAYER").parse().expect("K3Q_LAYER");
    let experts: Vec<usize> = env("K3Q_EXPERTS").split(',').map(|s| s.trim().parse().expect("K3Q_EXPERTS")).collect();
    let passes: usize = std::env::var("K3Q_PASSES").ok().map_or(2, |s| s.parse().expect("K3Q_PASSES"));
    let cfg = K3Config::from_file(&dir.join("config.json")).expect("config.json");
    let opts = LoadOptions { layers: Some(BTreeSet::from([layer])), globals: kanonic_load::weights::Globals::None, expert_cache: 1, ..Default::default() };
    let t = Instant::now();
    let weights = load_weights_with(&dir, &cfg, &opts).expect("load the layer");
    println!("EXPERT_PATH load {:.2} s (the layer's non-expert weights; not part of any phase)", t.elapsed().as_secs_f64());
    let lazy = weights.lazy.as_ref().expect("the layer has no packed experts");
    let infos: Vec<_> = experts
        .iter()
        .flat_map(|e| ["w1", "w3", "w2"].map(|w| format!("model.layers.{layer}.block_sparse_moe.experts.{e}.{w}.weight")))
        .map(|n| lazy.info(&n).unwrap_or_else(|| panic!("no packed expert `{n}`")).clone())
        .collect();
    let mut files: BTreeMap<String, SafeTensorsFile> = BTreeMap::new();
    for i in &infos {
        if !files.contains_key(&i.file) {
            files.insert(i.file.clone(), SafeTensorsFile::open(&dir.join(&i.file)).expect("open the shard"));
        }
    }
    let mut acts: BTreeMap<usize, Mxfp8Vec> = BTreeMap::new();
    for i in &infos {
        acts.entry(i.cols).or_insert_with(|| activation(i.cols, 2026_11_21 + i.cols as u64));
    }
    println!(
        "EXPERT_PATH layer {layer} experts {} tensors {} threads {} shards {}",
        experts.len(),
        infos.len(),
        kanonic_load::par::threads(),
        files.len()
    );
    let mut first_checksum = None;
    for pass in 1..=passes {
        let t = Instant::now();
        let mut raws = Vec::with_capacity(infos.len());
        let mut bytes = 0usize;
        for i in &infos {
            let st = files.get_mut(&i.file).expect("opened above");
            let (_, packed) = st.read_raw(&i.raw_packed).expect("read packed");
            let (_, scales) = st.read_raw(&i.raw_scale).expect("read scales");
            bytes += packed.len() + scales.len();
            raws.push((packed, scales));
        }
        let t_read = t.elapsed().as_secs_f64();

        let t = Instant::now();
        let doubled: Vec<Mxfp4Tensor> = raws
            .iter()
            .zip(&infos)
            .map(|((p, s), i)| {
                let (d, scale_exps) = mxfp4_unpack(p, s, i.rows, i.cols).expect("unpack");
                Mxfp4Tensor::from_doubled(vec![i.rows, i.cols], i.rows, i.cols, d, scale_exps)
            })
            .collect();
        let t_unpack = t.elapsed().as_secs_f64();
        let unpacked: usize = doubled.iter().map(|w| w.rows * w.cols).sum();
        let macs = unpacked;

        let multiply = |tensors: &[Mxfp4Tensor]| -> (u64, f64) {
            let t = Instant::now();
            let mut sites = Sites::new();
            let mut checksum = 0u64;
            for w in tensors {
                let r = matmul_mxfp4(w, &acts[&w.cols], &mut sites);
                for (&d, &g) in r.dots.iter().zip(&r.grids) {
                    checksum = checksum.rotate_left(7) ^ (d as u64) ^ ((g as u64) << 48);
                }
            }
            (checksum, t.elapsed().as_secs_f64())
        };
        let (sum_doubled, t_matmul_doubled) = multiply(&doubled);
        drop(doubled);

        // The packed form: the read bytes kept as they are, with the scale exponents.
        let t = Instant::now();
        let packed: Vec<Mxfp4Tensor> = raws
            .into_iter()
            .zip(&infos)
            .map(|((p, s), i)| {
                let scale_exps = mxfp4_scale_exps(p.len(), &s, i.rows, i.cols).expect("scales");
                Mxfp4Tensor::from_packed(vec![i.rows, i.cols], i.rows, i.cols, p, scale_exps)
            })
            .collect();
        let t_pack = t.elapsed().as_secs_f64();
        let (sum_packed, t_matmul_packed) = multiply(&packed);
        println!(
            "EXPERT_PATH pass {pass} READ {bytes} B {t_read:.3} s ({:.2} GB/s) UNPACK {unpacked} values {t_unpack:.3} s \
             MATMUL_DOUBLED {macs} MACs {t_matmul_doubled:.3} s KEEP_PACKED {t_pack:.3} s MATMUL_PACKED {t_matmul_packed:.3} s \
             SUM_DOUBLED {:.3} s SUM_PACKED {:.3} s CHECKSUM {sum_doubled:016x} {sum_packed:016x}",
            bytes as f64 / t_read / 1e9,
            t_read + t_unpack + t_matmul_doubled,
            t_read + t_pack + t_matmul_packed
        );
        assert_eq!(sum_doubled, sum_packed, "the packed and the doubled forms give different dots");
        match first_checksum {
            None => first_checksum = Some(sum_packed),
            Some(c) => assert_eq!(c, sum_packed, "the matmuls' checksum moved between passes"),
        }
    }
}

/// The rest of a MoE layer and the two overheads.
/// - DENSE: every 2-D int16 tensor of the layer with at least 64 rows and 256 columns through `matmul_bf16` once,
///   against a fixed activation of its width: the non-expert matmul time of one token, as an upper bound.
/// - SPAWN: `par_chunks` over 3,072 rows with an empty body, 2,000 calls: the thread spawn and join per call.
/// - BANDWIDTH: a 1 GiB `i16` array summed through `par_chunks` and on one thread, best of 3.
/// ```text
/// K3Q_SHARD_DIR=<dir> K3Q_LAYER=1 cargo test --release -p kanonic-machine --test expert_path_timing \
///   dense_and_overhead_timing -- --ignored --nocapture
/// ```
#[test]
#[ignore]
fn dense_and_overhead_timing() {
    let dir = PathBuf::from(env("K3Q_SHARD_DIR"));
    let layer: usize = env("K3Q_LAYER").parse().expect("K3Q_LAYER");
    let cfg = K3Config::from_file(&dir.join("config.json")).expect("config.json");
    let opts = LoadOptions { layers: Some(BTreeSet::from([layer])), globals: kanonic_load::weights::Globals::None, expert_cache: 1, ..Default::default() };
    let weights = load_weights_with(&dir, &cfg, &opts).expect("load the layer");
    let threads = kanonic_load::par::threads();

    let mut rng = Lcg(2026_11_22);
    let mut total_bytes = 0usize;
    let mut total_s = 0f64;
    let mut n = 0usize;
    let mut checksum = 0u64;
    let mut rows_of: Vec<(f64, String, usize, usize)> = Vec::new();
    for (name, op) in &weights.tensors {
        let Operand::Int16(w) = op else { continue };
        if w.rows < 64 || w.cols < 256 {
            continue;
        }
        let vals: Vec<i32> = (0..w.cols).map(|_| (rng.next() % 60_001) as i32 - 30_000).collect();
        let x = Af1 { vals, e: -14 };
        let t = Instant::now();
        let r = matmul_bf16(w, &x);
        let s = t.elapsed().as_secs_f64();
        for &d in &r.dots {
            checksum = checksum.rotate_left(5) ^ d as u64;
        }
        total_bytes += w.q.len() * 2;
        total_s += s;
        n += 1;
        rows_of.push((s, name.clone(), w.rows, w.cols));
    }
    rows_of.sort_by(|a, b| b.0.partial_cmp(&a.0).expect("finite"));
    println!(
        "LAYER_COST layer {layer} threads {threads} DENSE {n} tensors {total_bytes} B {total_s:.3} s ({:.2} GB/s) CHECKSUM {checksum:016x}",
        total_bytes as f64 / total_s / 1e9
    );
    for (s, name, r, c) in rows_of.iter().take(6) {
        println!("LAYER_COST   {s:.4} s {r}x{c} {name}");
    }

    let calls = 2000;
    let t = Instant::now();
    let mut sink = 0usize;
    for _ in 0..calls {
        sink += kanonic_load::par::par_chunks(3072, |rg| rg.len()).len();
    }
    let per = t.elapsed().as_secs_f64() / calls as f64;
    println!(
        "LAYER_COST SPAWN par_chunks(3072) {} chunks: {:.1} us per call ({sink} chunks run)",
        kanonic_load::par::chunks(3072).len(),
        per * 1e6
    );

    let len = 1usize << 29; // 2^29 i16 = 1 GiB
    let buf: Vec<i16> = (0..len).map(|i| (i as i16).wrapping_mul(7)).collect();
    let rows = 1usize << 16;
    let cols = len / rows;
    let mut best_par = f64::MAX;
    let mut best_one = f64::MAX;
    let mut sums = (0i64, 0i64);
    for _ in 0..3 {
        let t = Instant::now();
        let parts = kanonic_load::par::par_chunks(rows, |rg| {
            buf[rg.start * cols..rg.end * cols].iter().map(|&v| v as i64).sum::<i64>()
        });
        sums.0 = parts.iter().sum();
        best_par = best_par.min(t.elapsed().as_secs_f64());
        let t = Instant::now();
        sums.1 = buf.iter().map(|&v| v as i64).sum();
        best_one = best_one.min(t.elapsed().as_secs_f64());
    }
    assert_eq!(sums.0, sums.1, "the two sums differ");
    let gb = (len * 2) as f64 / 1e9;
    println!(
        "LAYER_COST BANDWIDTH 1 GiB i16 sum: {threads} threads {:.2} GB/s, one thread {:.2} GB/s",
        gb / best_par,
        gb / best_one
    );
}

/// Follow-up: the expert fetch inside the layer (0.13–0.33 s for 48 tensors) was 2–4× the harness's warm
/// read of the same bytes. This repeats the layer's ORDER, fetch then matmul per tensor through
/// `LazyExperts::decode_uncached` (what `LazyExperts::get` calls on a miss), beside all fetches first and all matmuls
/// after, in one process, alternating, three times each.
/// ```text
/// K3Q_SHARD_DIR=<dir> K3Q_LAYER=1 K3Q_EXPERTS=e0,e1,... cargo test --release -p kanonic-machine --test expert_path_timing \
///   fetch_order_timing -- --ignored --nocapture
/// ```
#[test]
#[ignore]
fn fetch_order_timing() {
    let dir = PathBuf::from(env("K3Q_SHARD_DIR"));
    let layer: usize = env("K3Q_LAYER").parse().expect("K3Q_LAYER");
    let experts: Vec<usize> = env("K3Q_EXPERTS").split(',').map(|s| s.trim().parse().expect("K3Q_EXPERTS")).collect();
    let cfg = K3Config::from_file(&dir.join("config.json")).expect("config.json");
    let opts = LoadOptions { layers: Some(BTreeSet::from([layer])), globals: kanonic_load::weights::Globals::None, expert_cache: 1, ..Default::default() };
    let weights = load_weights_with(&dir, &cfg, &opts).expect("load the layer");
    let lazy = weights.lazy.as_ref().expect("the layer has no packed experts");
    let names: Vec<String> = experts
        .iter()
        .flat_map(|e| ["w1", "w3", "w2"].map(|w| format!("model.layers.{layer}.block_sparse_moe.experts.{e}.{w}.weight")))
        .collect();
    let t = Instant::now();
    let first = lazy.decode_uncached(&names[0]).expect("decode");
    println!("FETCH_ORDER first fetch (opens the shard, parses its header) {:.4} s", t.elapsed().as_secs_f64());
    let mut acts: BTreeMap<usize, Mxfp8Vec> = BTreeMap::new();
    for c in [first.cols, first.rows] {
        acts.entry(c).or_insert_with(|| activation(c, 2026_11_21 + c as u64));
    }
    drop(first);
    for rep in 1..=3 {
        // The layer's order: fetch, multiply, next.
        let (mut fetch, mut mm, mut sum1) = (0f64, 0f64, 0u64);
        let mut keep = Vec::with_capacity(names.len());
        for n in &names {
            let t = Instant::now();
            let w = lazy.decode_uncached(n).expect("decode");
            fetch += t.elapsed().as_secs_f64();
            let t = Instant::now();
            let r = matmul_mxfp4(&w, &acts[&w.cols], &mut Sites::new());
            mm += t.elapsed().as_secs_f64();
            sum1 = sum1.rotate_left(3) ^ r.dots.iter().fold(0u64, |a, &d| a.rotate_left(1) ^ d as u64);
            keep.push(w); // the LRU keeps them, so keep them here too
        }
        drop(keep);
        // All fetches first, then all multiplies.
        let t = Instant::now();
        let ws: Vec<Mxfp4Tensor> = names.iter().map(|n| lazy.decode_uncached(n).expect("decode")).collect();
        let fetch2 = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut sum2 = 0u64;
        for w in &ws {
            let r = matmul_mxfp4(w, &acts[&w.cols], &mut Sites::new());
            sum2 = sum2.rotate_left(3) ^ r.dots.iter().fold(0u64, |a, &d| a.rotate_left(1) ^ d as u64);
        }
        let mm2 = t.elapsed().as_secs_f64();
        drop(ws);
        assert_eq!(sum1, sum2, "the two orders give different dots");
        println!(
            "FETCH_ORDER rep {rep}: interleaved fetch {fetch:.4} s matmul {mm:.4} s | fetch-first fetch {fetch2:.4} s matmul {mm2:.4} s"
        );
    }
}

/// The mapped decode against the read one, on the experts
/// routed at one token. Every tensor must come back `Mapped`, with the same packed bytes, the same scale exponents and
/// the same dots as its read twin. Then the fetch is timed both ways in the layer's order (fetch, multiply, next),
/// alternating, three times each.
/// ```text
/// K3Q_SHARD_DIR=<dir> K3Q_LAYER=1 K3Q_EXPERTS=e0,e1,... cargo test --release -p kanonic-machine --test expert_path_timing \
///   mapped_vs_read -- --ignored --nocapture
/// ```
#[test]
#[ignore]
fn mapped_vs_read() {
    let dir = PathBuf::from(env("K3Q_SHARD_DIR"));
    let layer: usize = env("K3Q_LAYER").parse().expect("K3Q_LAYER");
    let experts: Vec<usize> = env("K3Q_EXPERTS").split(',').map(|s| s.trim().parse().expect("K3Q_EXPERTS")).collect();
    let cfg = K3Config::from_file(&dir.join("config.json")).expect("config.json");
    let opts = LoadOptions { layers: Some(BTreeSet::from([layer])), globals: kanonic_load::weights::Globals::None, expert_cache: 1, ..Default::default() };
    let weights = load_weights_with(&dir, &cfg, &opts).expect("load the layer");
    let lazy = weights.lazy.as_ref().expect("the layer has no packed experts");
    let names: Vec<String> = experts
        .iter()
        .flat_map(|e| ["w1", "w3", "w2"].map(|w| format!("model.layers.{layer}.block_sparse_moe.experts.{e}.{w}.weight")))
        .collect();
    let mut acts: BTreeMap<usize, Mxfp8Vec> = BTreeMap::new();
    let mut bytes = 0usize;
    for n in &names {
        let m = lazy.decode_uncached(n).expect("mapped decode");
        let r = lazy.decode_read(n).expect("read decode");
        assert!(matches!(m.codes(), Mxfp4Codes::Mapped(_)), "{n}: not mapped");
        assert!(matches!(r.codes(), Mxfp4Codes::Packed(_)), "{n}: not read");
        let (pm, pr) = (m.packed().expect("mapped"), r.packed().expect("read"));
        assert!(pm == pr, "{n}: the packed bytes differ, first at byte {:?}", first_diff(pm, pr));
        assert!(m.scale_exps == r.scale_exps, "{n}: the scale exponents differ, first at {:?}", first_diff(&m.scale_exps, &r.scale_exps));
        let x = acts.entry(m.cols).or_insert_with(|| activation(m.cols, 2026_11_21 + m.cols as u64));
        let (dm, dr) = (matmul_mxfp4(&m, x, &mut Sites::new()), matmul_mxfp4(&r, x, &mut Sites::new()));
        assert!(dm.dots == dr.dots && dm.grids == dr.grids, "{n}: the dots differ, first at row {:?}", first_diff(&dm.dots, &dr.dots).or(first_diff(&dm.grids, &dr.grids)));
        bytes += m.packed().expect("packed").len();
    }
    println!("MAPPED_VS_READ layer {layer}: {} tensors, {bytes} packed bytes, mapped = read byte for byte and dot for dot; {} mapped decodes", names.len(), lazy.mapped_decodes.get());
    for rep in 1..=3 {
        for mapped in [true, false] {
            let (mut fetch, mut mm) = (0f64, 0f64);
            let mut keep = Vec::with_capacity(names.len());
            for n in &names {
                let t = Instant::now();
                let w = if mapped { lazy.decode_uncached(n) } else { lazy.decode_read(n) }.expect("decode");
                fetch += t.elapsed().as_secs_f64();
                let t = Instant::now();
                let _ = matmul_mxfp4(&w, &acts[&w.cols], &mut Sites::new());
                mm += t.elapsed().as_secs_f64();
                keep.push(w);
            }
            drop(keep);
            println!(
                "MAPPED_VS_READ rep {rep} {}: fetch {fetch:.4} s matmul {mm:.4} s sum {:.4} s",
                if mapped { "mapped" } else { "read  " },
                fetch + mm
            );
        }
    }
}

/// What batching a replay's matmuls would buy. Prototype
/// kernels (test code only) read each weight row once and accumulate T tokens' dots; they must give exactly today's
/// dots. Timed against T calls of today's `matmul_bf16` / `matmul_mxfp4`, for T ∈ {1, 8, 32, 128}.
/// ```text
/// K3Q_SHARD_DIR=<dir> K3Q_LAYER=1 K3Q_EXPERTS=e0,... cargo test --release -p kanonic-machine --test expert_path_timing \
///   batched_matmul_timing -- --ignored --nocapture
/// ```
#[test]
#[ignore]
fn batched_matmul_timing() {
    use kanonic_load::weights::Int16Tensor;
    use kanonic_machine::ops::{mxfp4_align, mxfp4_block_grid, MXFP4_DMAX, MXFP8_BLOCK};
    let dir = PathBuf::from(env("K3Q_SHARD_DIR"));
    let layer: usize = env("K3Q_LAYER").parse().expect("K3Q_LAYER");
    let expert: usize = env("K3Q_EXPERTS").split(',').next().expect("an expert").trim().parse().expect("K3Q_EXPERTS");
    let cfg = K3Config::from_file(&dir.join("config.json")).expect("config.json");
    let opts = LoadOptions { layers: Some(BTreeSet::from([layer])), globals: kanonic_load::weights::Globals::None, expert_cache: 4, ..Default::default() };
    let weights = load_weights_with(&dir, &cfg, &opts).expect("load the layer");
    let dense_name = format!("model.layers.{layer}.self_attn.q_proj.weight");
    let Some(Operand::Int16(dense)) = weights.tensors.get(&dense_name) else { panic!("no {dense_name}") };
    let lazy = weights.lazy.as_ref().expect("the layer has no packed experts");
    let w1 = lazy.decode_uncached(&format!("model.layers.{layer}.block_sparse_moe.experts.{expert}.w1.weight")).expect("w1");

    // The prototypes.
    fn bf16_batch(w: &Int16Tensor, xs: &[Af1]) -> Vec<Vec<i64>> {
        let t = xs.len();
        let parts = kanonic_load::par::par_chunks(w.rows, |rg| {
            let mut out = vec![0i64; rg.len() * t];
            for (ri, r) in rg.clone().enumerate() {
                let row = &w.q[r * w.cols..(r + 1) * w.cols];
                for (k, x) in xs.iter().enumerate() {
                    let mut acc: i64 = 0;
                    for (a, b) in row.iter().zip(&x.vals) {
                        acc += (*a as i64) * (*b as i64);
                    }
                    out[ri * t + k] = acc;
                }
            }
            (rg.len(), out)
        });
        let mut dots = vec![Vec::with_capacity(w.rows); t];
        for (n, out) in parts {
            for ri in 0..n {
                for (k, d) in dots.iter_mut().enumerate() {
                    d.push(out[ri * t + k]);
                }
            }
        }
        dots
    }
    fn mxfp4_batch(w: &Mxfp4Tensor, xs: &[Mxfp8Vec]) -> Vec<(Vec<i64>, Vec<i32>)> {
        let t = xs.len();
        let nb = w.cols / MXFP8_BLOCK;
        let parts = kanonic_load::par::par_chunks(w.rows, |rg| {
            let mut out: Vec<Vec<(i64, i32)>> = vec![Vec::with_capacity(rg.len()); t];
            let mut bsums = vec![vec![0i64; nb]; t];
            let mut bgrids = vec![vec![0i32; nb]; t];
            let mut codes = [0i8; MXFP8_BLOCK];
            for r in rg.clone() {
                for b in 0..nb {
                    let base = r * w.cols + b * MXFP8_BLOCK;
                    for (j, c) in codes.iter_mut().enumerate() {
                        *c = w.code(base + j);
                    }
                    for (k, x) in xs.iter().enumerate() {
                        let a = &x.ahat[b * MXFP8_BLOCK..(b + 1) * MXFP8_BLOCK];
                        let mut s: i64 = 0;
                        for j in 0..MXFP8_BLOCK {
                            s += (codes[j] as i64) * (a[j] as i64);
                        }
                        bsums[k][b] = s;
                        bgrids[k][b] = mxfp4_block_grid(w.scale_exps[r * nb + b], x.scale_exps[b]);
                    }
                }
                for k in 0..t {
                    out[k].push(mxfp4_align(&bsums[k], &bgrids[k], MXFP4_DMAX, &mut Sites::new()));
                }
            }
            out
        });
        let mut res = vec![(Vec::with_capacity(w.rows), Vec::with_capacity(w.rows)); t];
        for part in parts {
            for (k, rows) in part.into_iter().enumerate() {
                for (d, g) in rows {
                    res[k].0.push(d);
                    res[k].1.push(g);
                }
            }
        }
        res
    }

    let mut rng = Lcg(2026_11_22);
    for &t in &[1usize, 8, 32, 128] {
        let xs: Vec<Af1> = (0..t)
            .map(|_| Af1 { vals: (0..dense.cols).map(|_| (rng.next() % 60_001) as i32 - 30_000).collect(), e: -14 })
            .collect();
        let s0 = Instant::now();
        let today: Vec<Vec<i64>> = xs.iter().map(|x| matmul_bf16(dense, x).dots).collect();
        let t_today = s0.elapsed().as_secs_f64();
        let s0 = Instant::now();
        let batched = bf16_batch(dense, &xs);
        let t_batch = s0.elapsed().as_secs_f64();
        for (k, (a, b)) in today.iter().zip(&batched).enumerate() {
            assert!(a == b, "dense T = {t}, token {k}: the batched dots differ, first at row {:?}", first_diff(a, b));
        }
        println!(
            "BATCH dense {}x{} T {t}: today {:.2} ms/token, batched {:.2} ms/token ({:.1}x)",
            dense.rows, dense.cols, 1e3 * t_today / t as f64, 1e3 * t_batch / t as f64, t_today / t_batch
        );

        let ms: Vec<Mxfp8Vec> = (0..t).map(|k| activation(w1.cols, 7 + k as u64 + 1000 * t as u64)).collect();
        let s0 = Instant::now();
        let today: Vec<(Vec<i64>, Vec<i32>)> = ms.iter().map(|x| {
            let r = matmul_mxfp4(&w1, x, &mut Sites::new());
            (r.dots, r.grids)
        }).collect();
        let t_today = s0.elapsed().as_secs_f64();
        let s0 = Instant::now();
        let batched = mxfp4_batch(&w1, &ms);
        let t_batch = s0.elapsed().as_secs_f64();
        for (k, (a, b)) in today.iter().zip(&batched).enumerate() {
            assert!(a == b, "expert T = {t}, token {k}: the batched dots differ, first at row {:?}", first_diff(&a.0, &b.0).or(first_diff(&a.1, &b.1)));
        }
        println!(
            "BATCH expert {}x{} T {t}: today {:.2} ms/token, batched {:.2} ms/token ({:.1}x)",
            w1.rows, w1.cols, 1e3 * t_today / t as f64, 1e3 * t_batch / t as f64, t_today / t_batch
        );
    }
}
