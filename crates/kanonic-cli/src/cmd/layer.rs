//! ONE real layer, from a synthetic residual, for N tokens: the full-width runner. It loads only that layer from a
//! sharded checkpoint (`LoadOptions::layers`), drives `Model::layer_body` (the SAME per-layer code `step_chunk`
//! runs), records the typed boundary channel per token, and dumps the layer's operands plus every expert the run
//! touched. A second implementation can then run the identical layer on the identical input and be compared at every
//! boundary, at full width, with real weights, on one machine.
//!
//! ```text
//! kanonic-tools layer --model DIR --layer L --out DIR [--tokens N] [--seed S] [--dsa-topk K]
//!           [--routed-experts all|none]
//!   exit 0  the layer's boundaries and operands are written
//!   exit 2  refused: a flag is missing or refused, or a value does not parse: nothing is written
//!   A file it reads or writes that fails (the model, an output) stops it with a panic (exit 101): it runs on its
//!   operator's own files.
//! ```
//! `--routed-experts none`: the RUN is unchanged (the MoE still runs), but
//! the dump carries no routed expert, so it serves only a comparison of the attention half. Over T > 2048
//! tokens nearly every expert of a layer is touched, which a dump cannot hold.
//! `--dsa-topk K` (Kimi K3.1 only) overrides `dsa_config.index_topk` for this
//! run. Its use is a COMPARISON of two implementations of one spec: at 4
//! tokens and K3.1's k = 2048 every position is selected and the selection
//! path never runs, so the layer check runs once at k = 2048 and once at a
//! k below the token count. The constants
//! dump carries the overridden k, so a second implementation runs the same selection.
//! The input residual `p` (P grid) and the AttnRes snapshot are drawn per
//! token from a seeded LCG at a K3-plausible magnitude (|p| < 2^20 on the
//! 2^-16 grid, i.e. under 16 in value — the fixture's measured P amax is
//! 36); every token's input is written beside its boundaries.

use kanonic_load::config::K3Config;
use kanonic_load::weights::{load_weights_with, LoadOptions};
use kanonic_machine::dump::{constants, write_operands};
use kanonic_machine::lut::Luts;
use kanonic_machine::model::Model;
use kanonic_machine::sites::Sites;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

fn parse_args() -> BTreeMap<String, String> {
    crate::parse_flags(1)
}

/// Knuth MMIX LCG — deterministic, dependency-free; the input is a fixture,
/// not a sample.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0
    }
    fn p_vec(&mut self, n: usize, bits: u32) -> Vec<i64> {
        (0..n).map(|_| ((self.next() >> 11) as i64 & ((1i64 << bits) - 1)) - (1i64 << (bits - 1))).collect()
    }
}

pub fn main() {
    let args = parse_args();
    kanonic_dispute::honest::refuse_flags_not_in(&args, &[&["dsa-topk", "layer", "model", "out", "routed-experts", "seed", "tokens"][..], crate::RUN_FLAGS].concat(), "kanonic-tools layer");
    crate::apply_run_flags(&args, "kanonic-tools layer");
    let get = |k: &str| -> String {
        args.get(k).cloned().unwrap_or_else(|| {
            eprintln!("usage: kanonic-tools layer --model DIR --layer L --out DIR [--tokens N] [--seed S] [--dsa-topk K] [--routed-experts all|none]");
            std::process::exit(2);
        })
    };
    let ckpt = PathBuf::from(get("model"));
    let _ = get("layer");
    let layer: usize = crate::require_flag(&args, "kanonic-tools layer", "layer", "a layer index");
    let out = PathBuf::from(get("out"));
    let n_tokens: usize = crate::get_flag(&args, "kanonic-tools layer", "tokens", "a count of tokens").unwrap_or(4);
    let seed: u64 = crate::get_flag(&args, "kanonic-tools layer", "seed", "an unsigned integer").unwrap_or(2026_09_06);
    let topk: Option<usize> = crate::get_flag(&args, "kanonic-tools layer", "dsa-topk", "a count of positions");
    let dump_routed = match args.get("routed-experts").map(String::as_str).unwrap_or("all") {
        "all" => true,
        "none" => false,
        other => {
            eprintln!("--routed-experts: `{other}` is neither `all` nor `none`");
            std::process::exit(2);
        }
    };

    let mut cfg = K3Config::from_file(&ckpt.join("config.json")).expect("config");
    assert!(layer < cfg.num_hidden_layers, "layer out of range");
    if let Some(k) = topk {
        let d = cfg.dsa.as_mut().expect("--dsa-topk on a config without dsa_config");
        d.index_topk = k;
        eprintln!("dsa_config.index_topk OVERRIDDEN to {} for this comparison", d.index_topk);
    }
    let opts = LoadOptions { layers: Some(BTreeSet::from([layer])), globals: kanonic_load::weights::Globals::None, expert_cache: 128, ..Default::default() };
    eprintln!("loading layer {layer} of {} ...", ckpt.display());
    let t0 = std::time::Instant::now();
    let weights = load_weights_with(&ckpt, &cfg, &opts).expect("partial load");
    eprintln!("  {} BF16-side operands, {} lazy experts, {:.1}s", weights.tensors.len(),
              weights.lazy.as_ref().map_or(0, |l| l.names().count()), t0.elapsed().as_secs_f64());
    let luts = Luts::from_spec();
    let model = Model::new(cfg, weights, luts).expect("model");
    let cfg = &model.cfg;

    std::fs::create_dir_all(out.join("boundaries")).expect("out dir");
    std::fs::copy(ckpt.join("config.json"), out.join("config.json")).expect("copy config");
    let mut st = model.new_state();
    let mut sites = Sites::new();
    let mut rng = Lcg(seed);
    let mut touched: BTreeSet<String> = BTreeSet::new();
    let d = cfg.hidden_size;
    for t in 0..n_tokens {
        // A fresh residual and, when the layer is not a block boundary, one
        // AttnRes snapshot (the block start's residual) — the shape the loop
        // would hand this layer at this depth.
        let mut p = rng.p_vec(d, 21);
        let mut b_list: Vec<Vec<i64>> = if layer % cfg.attn_res_block_size == 0 { Vec::new() } else { vec![rng.p_vec(d, 21)] };
        let p_in = p.clone();
        let b_in = b_list.clone();
        *model.bnd.borrow_mut() = Some(Vec::new());
        let t1 = std::time::Instant::now();
        model.layer_body(layer, 0, &mut p, &mut b_list, &mut st.layers[layer], &mut sites, None);
        let wall = t1.elapsed().as_secs_f64();
        let bnd = model.bnd.borrow_mut().take().expect("boundary capture");
        for b in &bnd {
            if b.label.ends_with("B4_moe_r_sel") {
                for &e in &b.vals {
                    for w in ["w1", "w2", "w3"] {
                        touched.insert(format!("model.layers.{layer}.block_sparse_moe.experts.{e}.{w}.weight"));
                    }
                }
            }
        }
        let obj = serde_json::json!({
            "position": t, "layer": layer,
            "p_in": p_in, "b_list_in": b_in, "p_out": p, "b_list_out": b_list,
            "boundaries": bnd.iter().map(|b| serde_json::json!({"label": b.label, "grid": b.grid, "vals": b.vals})).collect::<Vec<_>>(),
            "wall_s": wall,
        });
        std::fs::write(out.join(format!("boundaries/pos{t}.json")), serde_json::to_string(&obj).unwrap()).expect("write boundaries");
        eprintln!("pos {t}: {} boundaries, {wall:.2}s", bnd.len());
    }
    let n_touched = touched.len();
    let experts: Vec<String> = if dump_routed { touched.into_iter().collect() } else { Vec::new() };
    if dump_routed {
        eprintln!("dumping operands + {n_touched} touched experts ...");
    } else {
        eprintln!("routed experts dumped: 0 of {n_touched} touched (attention-only dump: --routed-experts none)");
    }
    let index = write_operands(&model, &out.join("operands"), &experts);
    std::fs::write(out.join("constants.json"), serde_json::to_string_pretty(&constants(&model)).unwrap()).expect("constants");
    // The site counters and the pre-clamp amax survey, per run: the calibration
    // record. Instrument only.
    std::fs::write(out.join("sites.json"), serde_json::to_string_pretty(&sites.to_json()).unwrap()).expect("sites.json");
    eprintln!("{} operands written; forbidden sites silent: {}; lazy decodes {}", index.len(), sites.forbidden_silent(),
              model.weights.lazy.as_ref().map_or(0, |l| l.decodes.get()));
}
