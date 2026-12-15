//! A referee's two halves on REAL K3.1 Pro weights (opt-in: `--ignored`; this repository ships no weights). One real
//! layer (1, a KDA + MoE layer) loaded per HALF through the facade's own `load_verifier_model`, the loader a game's
//! referee uses.
//!
//! - **D3a:** the attention and FFN loads partition the whole layer's load, name for name and operand for operand.
//! - **D4:** what one half costs: its tensors, their bytes, the load time, the peak resident memory, and the time of
//!   ONE token through that half. A cost measurement only: the inputs are stand-in vectors, not committed values.
//!
//! The environment: `K3Q_K31_CKPT` (a directory holding K3.1 Pro's `config.json`, its index and the shards of the
//! layers asked for); one half per process (`K3Q_K31_HALF` = `attn` or `ffn`), each
//! half per process so that the peak memory is that half's.

use kanonic_api::{load_verifier_model, LayerHalf, Model, Needs, VerifierPaths};
use kanonic_load::weights::Operand;
use kanonic_machine::sites::Sites;
use std::path::PathBuf;
use std::time::Instant;

const LAYER: usize = 1;

fn paths() -> VerifierPaths {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k} (see the module doc)"));
    VerifierPaths {
        checkpoint: PathBuf::from(var("K3Q_K31_CKPT")),
    }
}

fn load(half: Option<LayerHalf>) -> (Model, f64) {
    let t = Instant::now();
    let m = load_verifier_model(&paths(), &Needs { layers: vec![LAYER], globals: kanonic_api::Globals::None, half }).expect("a layer-1 load");
    (m, t.elapsed().as_secs_f64())
}

/// The bytes of a model's eager operands (int16 values and their exponents; an eager MXFP4 operand's codes and scales).
fn eager_bytes(m: &Model) -> usize {
    m.weights
        .tensors
        .values()
        .map(|op| match op {
            Operand::Int16(t) => 2 * t.q.len() + 4 * t.e_rows.len(),
            Operand::Mxfp4(t) => t.rows * t.cols / 2 + t.scale_exps.len() * 2,
        })
        .sum()
}

fn peak_rss_mb() -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find_map(|l| l.strip_prefix("VmHWM:")).and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok()).map_or(0, |kb| kb / 1024)
}

/// A deterministic stand-in residual on the machine's grid (values about ±2 at 2^-16).
fn standin(seed: u64, n: usize) -> Vec<i64> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % (1 << 18)) as i64 - (1 << 17)
        })
        .collect()
}

/// D3a on layer 1: disjoint halves whose union is the whole load, every int16 operand equal; the experts all in the
/// FFN half; each half its own marker.
#[test]
#[ignore = "needs K3.1 Pro's layer-1 shard (K3Q_K31_CKPT)"]
fn k31_layer1_halves_partition() {
    let (full, _) = load(None);
    let (attn, _) = load(Some(LayerHalf::Attn));
    let (ffn, _) = load(Some(LayerHalf::Ffn));
    let same = |a: &Operand, b: &Operand| match (a, b) {
        (Operand::Int16(x), Operand::Int16(y)) => x.shape == y.shape && x.q == y.q && x.e_rows == y.e_rows && x.per_tensor == y.per_tensor,
        (Operand::Mxfp4(x), Operand::Mxfp4(y)) => x.shape == y.shape && x.doubled() == y.doubled() && x.scale_exps == y.scale_exps,
        _ => false,
    };
    for (name, op) in attn.weights.tensors.iter().chain(&ffn.weights.tensors) {
        assert!(full.weights.tensors.get(name).is_some_and(|f| same(f, op)), "`{name}` differs from the whole load");
    }
    assert!(attn.weights.tensors.keys().all(|k| !ffn.weights.tensors.contains_key(k)), "the halves are disjoint");
    assert_eq!(attn.weights.tensors.len() + ffn.weights.tensors.len(), full.weights.tensors.len(), "the union is the whole load");
    let lazy = |m: &Model| m.weights.lazy.as_ref().map_or(0, |z| z.names().count());
    assert_eq!((lazy(&attn), lazy(&ffn)), (0, lazy(&full)), "every expert is in the FFN half");
    assert!(lazy(&full) > 0, "K3.1's experts are packed and lazy");
    assert!(attn.weights.tensors.contains_key(&kanonic_load::weights::attn_marker(LAYER)) && !attn.weights.tensors.contains_key(&kanonic_load::weights::ffn_marker(LAYER)));
    assert!(ffn.weights.tensors.contains_key(&kanonic_load::weights::ffn_marker(LAYER)) && !ffn.weights.tensors.contains_key(&kanonic_load::weights::attn_marker(LAYER)));
    println!(
        "D3a K3.1 layer {LAYER}: whole {} operands ({} B), attention {} ({} B), FFN {} ({} B), {} lazy experts in the FFN half",
        full.weights.tensors.len(),
        eager_bytes(&full),
        attn.weights.tensors.len(),
        eager_bytes(&attn),
        ffn.weights.tensors.len(),
        eager_bytes(&ffn),
        lazy(&ffn)
    );
}

/// One half of layer 1 per process (`K3Q_K31_HALF`): its load and one token through it.
#[test]
#[ignore = "needs K3.1 Pro's layer-1 shard (K3Q_K31_CKPT) and K3Q_K31_HALF"]
fn k31_layer1_one_half() {
    let half = match std::env::var("K3Q_K31_HALF").as_deref() {
        Ok("attn") => LayerHalf::Attn,
        Ok("ffn") => LayerHalf::Ffn,
        other => panic!("K3Q_K31_HALF must be attn or ffn, not {other:?}"),
    };
    let (model, load_s) = load(Some(half));
    let after_load = peak_rss_mb();
    let width = model.cfg.hidden_size;
    let mut sites = Sites::new();
    let v0 = standin(1, width);
    let t = Instant::now();
    let out = match half {
        LayerHalf::Attn => {
            let mut st = model.new_state();
            let mut p = standin(2, width);
            let mut b_list = vec![v0];
            model.layer_attn_half(LAYER, 0, &mut p, &mut b_list, &mut st.layers[LAYER], &mut sites, None)
        }
        LayerHalf::Ffn => model.layer_ffn_half(LAYER, 0, standin(3, width), &[v0], &mut sites),
    };
    let token_s = t.elapsed().as_secs_f64();
    assert_eq!(out.len(), width);
    let decodes = model.weights.lazy.as_ref().map_or(0, |z| z.decodes.get());
    println!(
        "D4 K3.1 layer {LAYER} {half:?}: {} operands, {} B eager, load {load_s:.2} s, one token {token_s:.3} s, {decodes} expert decodes, peak RSS {} MB after the load and {} MB at the end",
        model.weights.tensors.len(),
        eager_bytes(&model),
        after_load,
        peak_rss_mb()
    );
}
