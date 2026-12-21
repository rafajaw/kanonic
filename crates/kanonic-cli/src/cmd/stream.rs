//! The K3-Q reference machine over a model too large for this box, ONE LAYER AT A TIME.
//! Layer-major over a chunk of T tokens, exactly as
//! [`Model::step_chunk`] is: each subcommand is one process, and the residual stream (each token's
//! `p` and its AttnRes block list `b_list`) passes between them in a state file. The embedding and
//! the head are `Model::embed_chunk` / `Model::head_one`, the code `step_chunk` itself calls.
//!
//!   kanonic-tools stream embed --model DIR --tokens JSON --n T --state-out S0
//!   kanonic-tools stream layer --model DIR --layer L --state-in S --state-out S' --stats OUT.json
//!                    [--routing-out R.json]   the router's choice per token: the selected expert ids, in order, and
//!                    their Q1.15 weights, read from the `l<L>.B4_moe_r_sel` / `_w` boundaries this binary already
//!                    captures. A layer without MoE writes empty lists.
//!                    [--chunk N]   the tokens in consecutive chunks of N through `Model::step_layer_chunk`, the body of
//!                    `step_chunk_with`'s layer loop (the check's form: a KDA + MoE or MLA layer takes its chunked step on
//!                    a device); the last chunk takes the rest. N = 1, the default, is one token a call (the generation's
//!                    form). N > 1 needs `--capture 0`: a capture declines every chunked step.
//!   kanonic-tools stream head  --model DIR --tokens JSON --state-in S --out OUT.json
//!                    [--chunk N]   N = 1 (the default): `Model::head_one` per position, the generation's head; N > 1:
//!                    `Model::head_chunk` over consecutive chunks of N, the check's head (one batched `lm_head` product
//!                    where the backend has one: on an unsharded card from 2 positions).
//!                    [--gpu PTX|host --gpu-test-vectors DIR]   the head's products on a device, as `layer`.
//!                    [--warmup 1]   the head run once over the first chunk first, its outputs discarded, so a device's
//!                    uploads of the head's weights are not in the timed calls (`warm_s` apart).
//!                    [--temp τ --top-p p]   each position's logits drawn by the sampler (`claim`'s fields; σ = 32 zero
//!                    bytes, a tool's: the draw's cost does not depend on it), one draw a call at N = 1 as the
//!                    generation draws, in parallel over each chunk at N > 1 as `check-tokens` draws.
//!
//!   exit 0  the state file or the output is written
//!   exit 2  refused: no subcommand, a flag is missing or refused, or a value does not parse
//!   exit 3  this machine failed: the card asked for does not open or qualify
//!   A file it reads or writes that fails (the model, a state, the token list, an output) stops it with a panic
//!   (exit 101): it runs on its operator's own files.
//!
//! `layer` also records, per layer, the site counters and pre-clamp amax survey, and the peak of the
//! input and the post-attention RMSNorm outputs SEPARATELY (the machine pools both under one site
//! name), computed from the captured norm inputs (`B1_x_attn_in`, `B3_x_ffn_in`) and each norm's γ.
use kanonic_load::config::K3Config;
use kanonic_load::weights::{load_weights_with, LoadOptions};
use kanonic_machine::lut::Luts;
use kanonic_machine::model::{argmax, Model};
use kanonic_machine::sampler::{sample, SamplerParams};
use kanonic_machine::sites::Sites;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"K3QSTRM1";
/// The sampler's σ for `stream head --temp/--top-p`: a tool's, fixed (a draw's cost does not depend on σ).
const DRAW_SIGMA: [u8; 32] = [0; 32];
const P_SCALE: f64 = 1.0 / 65536.0; // P grid 2^-16

fn parse_args() -> (String, BTreeMap<String, String>) {
    let mut it = crate::args().skip(1);
    let cmd = it.next().unwrap_or_else(|| {
        eprintln!("usage: kanonic-tools stream embed|layer|head --model DIR ...");
        std::process::exit(2)
    });
    (cmd, crate::parse_flags(2))
}

fn need<'a>(a: &'a BTreeMap<String, String>, k: &str) -> &'a str {
    a.get(k).map(String::as_str).unwrap_or_else(|| {
        eprintln!("missing --{k}");
        std::process::exit(2)
    })
}

struct Stream {
    ps: Vec<Vec<i64>>,
    bl: Vec<Vec<Vec<i64>>>,
}

fn write_state(path: &Path, s: &Stream) {
    let n = s.ps.len();
    let d = if n > 0 { s.ps[0].len() } else { 0 };
    let tmp = path.with_extension("tmp");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp).expect("state create"));
    f.write_all(MAGIC).unwrap();
    f.write_all(&(n as u64).to_le_bytes()).unwrap();
    f.write_all(&(d as u64).to_le_bytes()).unwrap();
    for t in 0..n {
        assert_eq!(s.ps[t].len(), d);
        f.write_all(&(s.bl[t].len() as u64).to_le_bytes()).unwrap();
        for v in s.ps[t].iter().chain(s.bl[t].iter().flatten()) {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    f.flush().unwrap();
    drop(f);
    std::fs::rename(&tmp, path).expect("state rename"); // atomic: a crash never leaves a half state
}

fn read_state(path: &Path) -> Stream {
    let mut b = Vec::new();
    std::fs::File::open(path).expect("state open").read_to_end(&mut b).unwrap();
    assert_eq!(&b[..8], MAGIC, "not a kanonic-tools stream state file");
    let rd = |o: &mut usize| -> u64 {
        let v = u64::from_le_bytes(b[*o..*o + 8].try_into().unwrap());
        *o += 8;
        v
    };
    let mut o = 8;
    let n = rd(&mut o) as usize;
    let d = rd(&mut o) as usize;
    let (mut ps, mut bl) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for _ in 0..n {
        let nb = rd(&mut o) as usize;
        let row = |o: &mut usize| -> Vec<i64> { (0..d).map(|_| rd(o) as i64).collect() };
        ps.push(row(&mut o));
        bl.push((0..nb).map(|_| row(&mut o)).collect());
    }
    assert_eq!(o, b.len(), "state file has trailing bytes");
    Stream { ps, bl }
}

fn tokens_of(path: &str) -> Vec<usize> {
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).expect("tokens")).expect("tokens json");
    v["ids"].as_array().expect("tokens: ids").iter().map(|x| x.as_u64().unwrap() as usize).collect()
}

fn load(a: &BTreeMap<String, String>, layers: BTreeSet<usize>, globals: bool) -> Model {
    let ckpt = PathBuf::from(need(a, "model"));
    let cfg = K3Config::from_file(&ckpt.join("config.json")).expect("config");
    let globals = if globals { kanonic_load::weights::Globals::All } else { kanonic_load::weights::Globals::None };
    let opts = LoadOptions { layers: Some(layers), globals, expert_cache: 128, ..Default::default() };
    let weights = load_weights_with(&ckpt, &cfg, &opts).expect("partial load");
    let luts = Luts::from_spec();
    Model::new(cfg, weights, luts).expect("model")
}

/// max_i |γ_i · x_i| / rms(x), x on the P grid, as the RMSNorm's pre-clamp output magnitude (f64; the
/// machine's own rounding is below this statistic's interest). Returns (peak, channel).
fn norm_peak(x: &[i64], g_q: &[i16], g_e: i32) -> (f64, usize) {
    let xs: Vec<f64> = x.iter().map(|&v| v as f64 * P_SCALE).collect();
    let rms = (xs.iter().map(|v| v * v).sum::<f64>() / xs.len() as f64 + 1e-5).sqrt();
    let gs = (g_e as f64).exp2();
    let mut best = (0.0, 0);
    for (i, (&xv, &gq)) in xs.iter().zip(g_q).enumerate() {
        let m = (gq as f64 * gs * xv).abs() / rms;
        if m > best.0 {
            best = (m, i);
        }
    }
    best
}

/// `--gpu <ptx>` runs the model's products on a card (its test vectors checked first), `--gpu host` on the host device
/// that checks the backend's bookkeeping; none: the CPU. `--gpu-shard N` splits the products by rows over N of them,
/// and `--gpu-w2-placed LIST` places w2 whole, as for `claim` ([`super::gpu::install_device`]). Returns the device's
/// name and its counters (the home card's on a row split).
fn open_gpu(a: &BTreeMap<String, String>, model: &mut Model, cmd: &str) -> Option<(String, std::rc::Rc<kanonic_gpu::backend::GpuStats>)> {
    super::gpu::install_device(a, model, &format!("kanonic-tools stream {cmd}")).map(|d| d.home())
}

/// A `--name value` that must parse as a finite number, else refused by name (exit 2).
fn get_number(a: &BTreeMap<String, String>, cmd: &str, name: &str, default: f64) -> f64 {
    crate::get_flag_with(a, &format!("kanonic-tools stream {cmd}"), name, "a number", |x: &f64| x.is_finite()).unwrap_or(default)
}

/// The kernel timer (`--kernel-times 1`) emptied just before the timed calls, so its rows count them alone: not the
/// card's qualification at open, the preload or the warm-up. On a row split, the home card's timer.
fn reset_ktime(gpu: &Option<(String, std::rc::Rc<kanonic_gpu::backend::GpuStats>)>) {
    let t = gpu.as_ref().and_then(|(_, st)| st.ktime.borrow().clone());
    if let Some(t) = t {
        t.reset().unwrap_or_else(|e| panic!("--kernel-times: {e}"));
    }
}

/// The per-kernel device time (`--kernel-times 1`), one line a kernel on stderr and the rows for the stats;
/// `null` when the timer is off.
fn ktime_rows(st: &kanonic_gpu::backend::GpuStats, tokens: usize) -> serde_json::Value {
    let Some(t) = st.ktime.borrow().clone() else { return serde_json::Value::Null };
    let rows = t.report().unwrap_or_else(|e| panic!("--kernel-times: {e}"));
    let tok = tokens.max(1) as f64;
    let total: f64 = rows.iter().map(|r| r.2).sum();
    for (n, c, ms) in &rows {
        eprintln!("KTIME {n}: {c} launches, {:.4} ms/token, {:.4} ms/launch", ms / tok, ms / (*c).max(1) as f64);
    }
    eprintln!("KTIME total: {:.4} ms/token of kernel time over {tokens} tokens", total / tok);
    serde_json::Value::Array(
        rows.iter().map(|(n, c, ms)| serde_json::json!({"kernel": n, "launches": c, "ms": ms, "ms_per_token": ms / tok})).collect(),
    )
}

pub fn main() {
    let (cmd, a) = parse_args();
    // Each subcommand refuses a flag it does not read (an unknown subcommand is refused below, by its own name).
    let known: Option<&[&str]> = match cmd.as_str() {
        "embed" => Some(&["model", "n", "state-out", "tokens"]),
        "layer" => Some(&["capture", "chunk", "model", "gpu", "gpu-shard", "gpu-test-vectors", "gpu-w2-placed", "layer", "preload", "routing-out", "state-in", "state-out", "stats", "warmup"]),
        "head" => Some(&["chunk", "model", "gpu", "gpu-shard", "gpu-test-vectors", "gpu-w2-placed", "logits-out", "out", "state-in", "temp", "tokens", "top-p", "warmup"]),
        _ => None,
    };
    if let Some(known) = known {
        let device: &[&str] = if cmd == "embed" { &[] } else { super::gpu::DEVICE_FLAGS };
        kanonic_dispute::honest::refuse_flags_not_in(&a, &[known, crate::RUN_FLAGS, device].concat(), &format!("kanonic-tools stream {cmd}"));
        crate::apply_run_flags(&a, &format!("kanonic-tools stream {cmd}"));
    }
    if cmd == "layer" || cmd == "head" {
        super::gpu::refuse_vectors_without_a_ptx(&a, &format!("kanonic-tools stream {cmd}"));
        super::gpu::require_vectors_with_a_ptx(&a, &format!("kanonic-tools stream {cmd}"));
    }
    // `--chunk N`, refused before anything loads: a positive integer, and N > 1 only without the capture,
    // which declines every chunked step (`device_hooks_ok`), so a chunked run with it would time the one-token path.
    let chunk: usize = crate::get_flag_with(&a, &format!("kanonic-tools stream {cmd}"), "chunk", "a positive integer", |&n: &usize| n >= 1).unwrap_or(1);
    if cmd == "layer" && chunk > 1 && a.get("capture").map(String::as_str) != Some("0") {
        eprintln!("kanonic-tools stream layer: --chunk {chunk} needs --capture 0 (a capture declines every chunked step)");
        std::process::exit(2);
    }
    // `--gpu-shard N` likewise: a capture declines the device's layer step, and the step it falls back to makes each
    // selected expert resident whole on the first card, so the run would time neither the split nor its memory.
    if cmd == "layer" && a.contains_key("gpu-shard") && a.get("capture").map(String::as_str) != Some("0") {
        eprintln!("kanonic-tools stream layer: --gpu-shard needs --capture 0 (a capture declines the split's layer step)");
        std::process::exit(2);
    }
    let t0 = std::time::Instant::now();
    match cmd.as_str() {
        "embed" => {
            let toks = tokens_of(need(&a, "tokens"));
            let n: usize = crate::require_flag(&a, "kanonic-tools stream embed", "n", "a count of tokens");
            assert!(toks.len() >= n, "token stream shorter than --n");
            let model = load(&a, BTreeSet::new(), true);
            let mut sites = Sites::new();
            let ps = model.embed_chunk(&toks[..n], &mut sites);
            let s = Stream { bl: vec![Vec::new(); n], ps };
            write_state(Path::new(need(&a, "state-out")), &s);
            eprintln!("embed: {n} tokens, d = {}, {:.1}s", s.ps[0].len(), t0.elapsed().as_secs_f64());
        }
        "layer" => {
            let l: usize = crate::require_flag(&a, "kanonic-tools stream layer", "layer", "a layer index");
            let mut s = read_state(Path::new(need(&a, "state-in")));
            let mut model = load(&a, BTreeSet::from([l]), false);
            // `--gpu <ptx>` runs every matmul on the GPU, `--gpu host` on the host device that checks
            // the backend's bookkeeping. The run then says how many products the device served.
            let gpu = open_gpu(&a, &mut model, "layer");
            // The per-token capture below reads B1, B3 and B4 only, so it skips the state boundaries (a KDA
            // layer's whole state, twice a token), which no decode pays.
            model.bnd_state.set(false);
            let model = model;
            // `--preload 1` makes every routed expert tensor of this layer resident on the device before
            // the timed tokens, so the per-token times measure the decode, not the test's first-touch uploads. Its
            // own time is reported apart (and counted in `load_s`).
            let (preloaded, preload_s) = if a.get("preload").map(String::as_str) == Some("1") {
                let tp = std::time::Instant::now();
                let n = model.preload_experts(l);
                (n, tp.elapsed().as_secs_f64())
            } else {
                (0, 0.0)
            };
            if preloaded > 0 {
                eprintln!("submitted {preloaded} expert tensors for preload in {preload_s:.1} s");
            }
            // The warm-up: `--warmup 1` runs the first chunk's inputs (token 0's alone at `--chunk 1`) through this
            // layer ONCE on a scratch copy of the stream and a fresh state, its outputs discarded, so the timed tokens
            // start warm. Its time is reported apart (and counted in `load_s`).
            let warm_s = if a.get("warmup").map(String::as_str) == Some("1") && !s.ps.is_empty() {
                let tw = std::time::Instant::now();
                let m = chunk.min(s.ps.len());
                let (mut wp, mut wb) = (s.ps[..m].to_vec(), s.bl[..m].to_vec());
                let mut ws = model.new_state();
                model.step_layer_chunk(l, &mut wp, &mut wb, &mut ws.layers[l], &mut Sites::new(), None, None);
                let w = tw.elapsed().as_secs_f64();
                eprintln!("warm-up chunk of {m} token(s) in {:.1} ms", w * 1e3);
                w
            } else {
                0.0
            };
            let tl = t0.elapsed().as_secs_f64();
            reset_ktime(&gpu);
            let mut st = model.new_state();
            let mut sites = Sites::new();
            let gi = model.tf(&format!("model.layers.{l}.input_layernorm.weight")).into_owned();
            let gp = model.tf(&format!("model.layers.{l}.post_attention_layernorm.weight")).into_owned();
            let (mut pin, mut ppost) = ((0.0f64, 0usize, 0usize), (0.0f64, 0usize, 0usize));
            // The router's choice per token, from the B4 boundaries (values untouched: they are captured anyway).
            let (lsel, lw) = (format!("l{l}.B4_moe_r_sel"), format!("l{l}.B4_moe_r_w"));
            let (mut rsel, mut rw): (Vec<Vec<i64>>, Vec<Vec<i64>>) = (Vec::new(), Vec::new());
            // Each call's own time (`chunk_s`; at `--chunk 1` also `token_s`, one a token): a device's first calls also
            // pay its weight uploads, so the steady state is read from the later ones.
            let mut token_s: Vec<f64> = Vec::with_capacity(s.ps.len());
            let mut chunk_s: Vec<f64> = Vec::new();
            // `--capture 0` skips the per-token boundary capture (the norm peaks and the router's choice
            // then read empty): the whole-layer device step (the default; `--gpu-off layer` declines it) declines whenever
            // boundaries are captured, so a GPU A/B of the layer step against the hybrid runs both sides with `--capture 0`.
            let capture = a.get("capture").map(String::as_str) != Some("0");
            let n_tok = s.ps.len();
            let mut base = 0;
            while base < n_tok {
                let len = chunk.min(n_tok - base);
                // With the capture on, `len` is 1 (refused above otherwise): the boundaries below are token `base`'s.
                let t = base;
                if capture {
                    *model.bnd.borrow_mut() = Some(Vec::new());
                }
                let tt = std::time::Instant::now();
                model.step_layer_chunk(l, &mut s.ps[base..base + len], &mut s.bl[base..base + len], &mut st.layers[l], &mut sites, None, None);
                let dt = tt.elapsed().as_secs_f64();
                chunk_s.push(dt);
                if chunk == 1 {
                    token_s.push(dt);
                }
                base += len;
                let bnd = if capture { model.bnd.borrow_mut().take().expect("boundary capture") } else { Vec::new() };
                for b in &bnd {
                    if b.label.ends_with("B1_x_attn_in") {
                        let (m, c) = norm_peak(&b.vals, &gi.q, gi.e_rows[0]);
                        if m > pin.0 { pin = (m, c, t); }
                    } else if b.label.ends_with("B3_x_ffn_in") {
                        let (m, c) = norm_peak(&b.vals, &gp.q, gp.e_rows[0]);
                        if m > ppost.0 { ppost = (m, c, t); }
                    } else if b.label == lsel {
                        rsel.push(b.vals.clone());
                    } else if b.label == lw {
                        rw.push(b.vals.clone());
                    }
                }
            }
            // A device-held KDA state comes back before anything reads it, and its final value is hashed
            // into the stats (through the accessor, which panics on a state still on the device), so a GPU run and a
            // CPU run can be compared on the STATE, not only on the residual stream they write.
            model.sync_state(&mut st);
            let kda_state_blake3 = match &st.layers[l] {
                kanonic_machine::state::LayerState::Kda(k) => {
                    let mut b = Vec::new();
                    k.serialize_s_into(&mut b);
                    Some(kanonic_machine::hash::blake3_hex(&b))
                }
                _ => None,
            };
            let device = gpu.as_ref().map(|(name, st)| {
                eprintln!(
                    "GPU {name}: {} dense and {} expert products served, {} declined; {} tensors, {} bytes uploaded; {} MoE middles ({} host fetches); {} KDA steps ({} state uploads, {} syncs); {} KDA norms; {} dense MLPs chained; {} chained-call transfers; {} whole KDA attentions; {} whole-layer steps; {} FFN-half steps; {} MLA cores ({} mirror rows uploaded); {} DSA score sets ({} key rows uploaded); {} dp4a expert products; {} chunked layer steps ({} token-layers, {} grouped expert pairs); {} chunked FFN halves ({} token-layers)",
                    st.dense_calls.get(), st.expert_calls.get(), st.declined.get(), st.tensors_uploaded.get(), st.bytes_uploaded.get(),
                    st.mid_calls.get(), st.host_fetches.get(), st.kda_calls.get(), st.kda_uploads.get(), st.kda_syncs.get(), st.norm_calls.get(), st.shared_calls.get(), st.transfers.get(),
                    st.katt_calls.get(), st.layer_calls.get(), st.ffn_calls.get(), st.mla_calls.get(), st.mla_rows.get(), st.dsa_calls.get(), st.dsa_rows.get(), st.dp4a_products.get(),
                    st.chunk_calls.get(), st.chunk_tokens.get(), st.grouped_pairs.get(),
                    st.ffn_chunk_calls.get(), st.ffn_chunk_tokens.get()
                );
                super::gpu::report_levers(st);
                if let Some(l) = st.fp64_line() {
                    eprintln!("{l}");
                }
                serde_json::json!({"device": name, "dense_calls": st.dense_calls.get(), "expert_calls": st.expert_calls.get(),
                    "k3pdam_calls": st.k3pdam_calls.get(), "k3pdam_items": st.k3pdam_items.get(), "bf16_groups": st.bf16_groups.get(), "bf16_stored": st.bf16_stored.get(),
                    "mid_calls": st.mid_calls.get(), "declined": st.declined.get(),
                    "host_fetches": st.host_fetches.get(), "kda_calls": st.kda_calls.get(), "kda_uploads": st.kda_uploads.get(), "kda_syncs": st.kda_syncs.get(), "norm_calls": st.norm_calls.get(), "shared_calls": st.shared_calls.get(), "transfers": st.transfers.get(),
                    "tensors_uploaded": st.tensors_uploaded.get(), "bytes_uploaded": st.bytes_uploaded.get(),
                    "katt_calls": st.katt_calls.get(), "layer_calls": st.layer_calls.get(), "ffn_calls": st.ffn_calls.get(),
                    "mla_calls": st.mla_calls.get(), "mla_rows": st.mla_rows.get(), "dsa_calls": st.dsa_calls.get(), "dsa_rows": st.dsa_rows.get(),
                    "dp4a_products": st.dp4a_products.get(),
                    "chunk_calls": st.chunk_calls.get(), "chunk_tokens": st.chunk_tokens.get(), "grouped_pairs": st.grouped_pairs.get(),
                    "ffn_chunk_calls": st.ffn_chunk_calls.get(), "ffn_chunk_tokens": st.ffn_chunk_tokens.get(),
                    "shard_products": st.shard_products.get(), "shard_expert_batches": st.shard_expert_batches.get(),
                    "w2_placed_slots": st.w2_placed_slots.get(), "w2_second_slots": st.w2_second_slots.get(),
                    "fp64_dgemms": st.fp64_dgemms.get(), "ktime": ktime_rows(st, s.ps.len())})
            });
            // Opt-in phase timing (`--section-times 1`, `kanonic_machine::timing`): empty unless enabled.
            let timing = kanonic_machine::timing::take();
            for (name, tt) in &timing {
                eprintln!("TIMING {name} {:.4} s (self {:.4} s) {} calls", tt.incl_s, tt.self_s, tt.calls);
            }
            if let Some(p) = a.get("routing-out") {
                // One selection and one weight vector per token, or none at all (a dense layer): anything else is a
                // capture defect, and a routing file that silently dropped tokens would read as data.
                let n = s.ps.len();
                assert!(rsel.len() == rw.len() && (rsel.is_empty() || rsel.len() == n),
                        "routing capture: {} selections, {} weight vectors, {} tokens", rsel.len(), rw.len(), n);
                let r = serde_json::json!({"layer": l, "n": n, "sel": rsel, "w": rw});
                std::fs::write(p, serde_json::to_string(&r).unwrap()).expect("routing-out");
            }
            write_state(Path::new(need(&a, "state-out")), &s);
            let pmax = s.ps.iter().flatten().map(|v| v.unsigned_abs()).max().unwrap_or(0);
            let out = serde_json::json!({
                "layer": l, "kind": format!("{:?}", model.cfg.layer_kind(l)), "n": s.ps.len(),
                "load_s": tl, "wall_s": t0.elapsed().as_secs_f64(),
                "input_norm_peak": {"value": pin.0, "channel": pin.1, "token": pin.2},
                "post_attention_norm_peak": {"value": ppost.0, "channel": ppost.1, "token": ppost.2},
                "residual_abs_max": pmax as f64 * P_SCALE,
                "kda_state_blake3": kda_state_blake3,
                "preloaded": preloaded,
                "preload_s": preload_s,
                "warm_s": warm_s,
                "timing": timing.iter().map(|(n, tt)| serde_json::json!({"span": n, "s": tt.incl_s, "self_s": tt.self_s, "calls": tt.calls})).collect::<Vec<_>>(),
                "gpu": device,
                "capture": capture,
                "chunk": chunk,
                "chunk_s": chunk_s,
                "token_s": token_s,
                "sites": sites.to_json(),
            });
            std::fs::write(need(&a, "stats"), serde_json::to_string_pretty(&out).unwrap()).expect("stats");
            eprintln!("layer {l}: {} tokens, load {tl:.1}s, total {:.1}s; norm peaks in {:.3} post {:.3}; forbidden silent: {}",
                      s.ps.len(), t0.elapsed().as_secs_f64(), pin.0, ppost.0, sites.forbidden_silent());
        }
        "head" => {
            // The sampler's fields, read (and refused by name) before anything loads.
            let params = if a.contains_key("temp") || a.contains_key("top-p") {
                let tau = get_number(&a, "head", "temp", 1.0);
                let top_p = get_number(&a, "head", "top-p", 1.0);
                let (tq, pq) = ((tau * 4096.0).round(), (top_p * 65536.0).round());
                let p = if (0.0..=u64::MAX as f64).contains(&tq) && (0.0..=u64::MAX as f64).contains(&pq) {
                    SamplerParams::from_request(tq as u64, pq as u64)
                } else {
                    Err("a negative or oversized value")
                };
                Some(p.unwrap_or_else(|e| {
                    eprintln!("kanonic-tools stream head: --temp {tau} --top-p {top_p}: {e}");
                    std::process::exit(2)
                }))
            } else {
                None
            };
            // Every required flag before any file is read.
            let (tokens_p, state_p, out_p) = (need(&a, "tokens"), need(&a, "state-in"), need(&a, "out"));
            let toks = tokens_of(tokens_p);
            let s = read_state(Path::new(state_p));
            let mut model = load(&a, BTreeSet::new(), true);
            let gpu = open_gpu(&a, &mut model, "head");
            let model = model;
            let mut sites = Sites::new();
            let n = s.ps.len();
            let (mut correct, mut nll, mut scored) = (0usize, 0f64, 0usize);
            let mut preds = Vec::with_capacity(n);
            // `--logits-out`: k3q_run's `logits_f32.bin` format ([n, vocab] f32 LE, the dequantized Q9.6
            // logits), so the streaming split can be compared byte for byte with the token-major runner.
            let mut lo = a.get("logits-out").map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("logits-out")));
            // `--warmup 1`: the head once over the first chunk, its logits and Sites discarded (the head holds no state),
            // so the timed calls do not pay a device's first uploads.
            let warm_s = if a.get("warmup").map(String::as_str) == Some("1") && n > 0 {
                let tw = std::time::Instant::now();
                let m = chunk.min(n);
                let mut ws = Sites::new();
                if chunk == 1 {
                    let _ = model.head_one(0, 0, &s.ps[0], &s.bl[0], &mut ws);
                } else {
                    let _ = model.head_chunk(&s.ps[..m], &s.bl[..m], 0, &mut ws);
                }
                tw.elapsed().as_secs_f64()
            } else {
                0.0
            };
            reset_ktime(&gpu);
            // Per call: the head's time and the draws' time; the drawn ids in position order.
            let (mut head_s, mut draw_s, mut drawn): (Vec<f64>, Vec<f64>, Vec<usize>) = (Vec::new(), Vec::new(), Vec::new());
            let mut base = 0;
            while base < n {
                let len = chunk.min(n - base);
                let th = std::time::Instant::now();
                let lgs: Vec<Vec<i64>> = if chunk == 1 {
                    vec![model.head_one(base, base as u64, &s.ps[base], &s.bl[base], &mut sites)]
                } else {
                    model.head_chunk(&s.ps[base..base + len], &s.bl[base..base + len], base as u64, &mut sites)
                };
                head_s.push(th.elapsed().as_secs_f64());
                assert_eq!(lgs.len(), len, "the head returned the wrong number of positions");
                if let Some(params) = &params {
                    let td = std::time::Instant::now();
                    let luts = &model.luts;
                    // Each position's draw reads its own logits and its own counter (the position), so a chunk's run in
                    // parallel, each with its own Sites, merged in position order (`Sites::merge` is order-free).
                    let ds: Vec<(usize, Sites)> = if chunk == 1 {
                        let mut ss = Sites::new();
                        let d = sample(&lgs[0], params, &DRAW_SIGMA, base as u64, luts, &mut ss).expect("a stream's position is below 2^32").token;
                        vec![(d, ss)]
                    } else {
                        kanonic_load::par::par_chunks_min(len, 1, |rg| {
                            rg.map(|i| {
                                let mut ss = Sites::new();
                                (sample(&lgs[i], params, &DRAW_SIGMA, (base + i) as u64, luts, &mut ss).expect("a stream's position is below 2^32").token, ss)
                            })
                            .collect::<Vec<_>>()
                        })
                        .into_iter()
                        .flatten()
                        .collect()
                    };
                    draw_s.push(td.elapsed().as_secs_f64());
                    for (d, ss) in ds {
                        drawn.push(d);
                        sites.merge(ss);
                    }
                }
                for (i, lg) in lgs.iter().enumerate() {
                    let t = base + i;
                    if let Some(w) = lo.as_mut() {
                        for &v in lg.iter() {
                            w.write_all(&((v as f32) / 64.0).to_le_bytes()).unwrap();
                        }
                    }
                    let am = argmax(&lg);
                    preds.push(am);
                    if t + 1 < toks.len() {
                        let tgt = toks[t + 1];
                        let xs: Vec<f64> = lg.iter().map(|&v| v as f64 / 64.0).collect();
                        let mx = xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        let lse = mx + xs.iter().map(|v| (v - mx).exp()).sum::<f64>().ln();
                        nll += lse - xs[tgt];
                        correct += (am == tgt) as usize;
                        scored += 1;
                    }
                }
                base += len;
            }
            if let Some(w) = lo.as_mut() {
                w.flush().expect("logits-out");
            }
            let device = gpu.as_ref().map(|(name, st)| {
                eprintln!(
                    "GPU {name}: {} dense products served, {} declined; {} tensors, {} bytes uploaded; {} FP64 DGEMMs",
                    st.dense_calls.get(), st.declined.get(), st.tensors_uploaded.get(), st.bytes_uploaded.get(), st.fp64_dgemms.get()
                );
                super::gpu::report_levers(st);
                if let Some(l) = st.fp64_line() {
                    eprintln!("{l}");
                }
                serde_json::json!({"device": name, "dense_calls": st.dense_calls.get(), "declined": st.declined.get(),
                    "tensors_uploaded": st.tensors_uploaded.get(), "bytes_uploaded": st.bytes_uploaded.get(),
                    "fp64_dgemms": st.fp64_dgemms.get(), "shard_products": st.shard_products.get(), "ktime": ktime_rows(st, n)})
            });
            let timing = kanonic_machine::timing::take();
            for (name, tt) in &timing {
                eprintln!("TIMING {name} {:.4} s (self {:.4} s) {} calls", tt.incl_s, tt.self_s, tt.calls);
            }
            let out = serde_json::json!({
                "n": n, "scored": scored, "top1_correct": correct,
                "top1_accuracy": correct as f64 / scored.max(1) as f64,
                "mean_nll": nll / scored.max(1) as f64, "argmax": preds,
                "chunk": chunk, "warm_s": warm_s, "head_s": head_s, "draw_s": draw_s,
                "drawn": params.as_ref().map(|_| drawn), "gpu": device,
                "timing": timing.iter().map(|(n, tt)| serde_json::json!({"span": n, "s": tt.incl_s, "self_s": tt.self_s, "calls": tt.calls})).collect::<Vec<_>>(),
                "sites": sites.to_json(), "wall_s": t0.elapsed().as_secs_f64(),
            });
            std::fs::write(out_p, serde_json::to_string_pretty(&out).unwrap()).expect("out");
            eprintln!("head: top-1 {correct}/{scored}, mean NLL {:.4}", nll / scored.max(1) as f64);
        }
        other => {
            eprintln!("unknown subcommand `{other}`");
            std::process::exit(2);
        }
    }
}
