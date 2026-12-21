//! `kanonic-tools stream layer --chunk N` and `kanonic-tools stream head --chunk N`: the real-model speed instrument.
//!
//! A chunked run must write the one-token run's values: the state file, the KDA state's BLAKE3 and the Sites, and for
//! the head its logits and its draws. It must ALSO have taken the chunk: a run that declined to the one-token path writes
//! the same values, so only the device's chunk counters tell the two apart. The fixture's 8 layers are checked (the test
//! reads their kinds from the config and requires every kind: dense, KDA + MoE, KDA + MoE at a block start, MLA), over 7
//! positions, through the host device. Chunk 3 leaves a one-token tail, 7 is the whole stream and 9 is longer than it.
//! Run from the repository root, like every binary here.

mod common;

use kanonic_load::config::{K3Config, LayerKind};
use std::path::{Path, PathBuf};
use std::process::Command;

const OUT: &str = "out/stream-chunk";
const N: usize = 7;
const CHUNKS: [usize; 3] = [3, 7, 9];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the repository root")
}

fn kanonic(args: &[&str]) -> (i32, String) {
    let mut c = Command::new(common::TOOLS_BIN);
    c.args(args).current_dir(root());
    // No switch inherited from the environment the tests run in (the TESTING ones: `kanonic-tools` reads them).
    for (k, _) in std::env::vars_os() {
        if k.to_str().is_some_and(|k| k.starts_with("K3Q_")) {
            c.env_remove(k);
        }
    }
    let out = c.output().expect("run kanonic");
    (out.status.code().unwrap_or(-1), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

fn read_json(p: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).expect("json")
}

/// The device's counter `k` in a run's stats (0 when the run had no device).
fn counter(st: &serde_json::Value, k: &str) -> u64 {
    st["gpu"][k].as_u64().unwrap_or(0)
}

/// How many chunks of two tokens or more, and their tokens, `chunk` makes of `n` (a one-token tail takes no chunk).
fn expected_chunks(n: usize, chunk: usize) -> (u64, u64) {
    let (mut calls, mut toks, mut base) = (0, 0, 0);
    while base < n {
        let len = chunk.min(n - base);
        if len >= 2 {
            calls += 1;
            toks += len as u64;
        }
        base += len;
    }
    (calls, toks)
}

#[test]
fn a_chunked_stream_is_the_one_token_stream_and_takes_the_chunk() {
    let fx = kanonic_dispute::honest::ensure_fixture();
    let cfg = K3Config::from_file(&fx.join("config.json")).expect("the fixture's config");
    let fx = fx.to_str().expect("utf-8").to_string();
    let base = root().join(OUT);
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("the test's directory");
    let p = |n: &str| base.join(n).to_str().expect("utf-8").to_string();
    let mut fails: Vec<String> = Vec::new();

    let (rc, log) = kanonic(&["stream", "embed", "--model", &fx, "--tokens", "spec/tokens1000.json", "--n", &N.to_string(), "--state-out", &p("s0.bin")]);
    assert_eq!(rc, 0, "stream embed: {log}");

    // The premise, checked: the fixture holds every kind of layer the chunk paths distinguish.
    let kinds: Vec<(&str, bool)> = (0..cfg.num_hidden_layers)
        .map(|l| match cfg.layer_kind(l) {
            LayerKind::Kda if cfg.is_moe(l) => ("kda+moe", l % cfg.attn_res_block_size == 0),
            LayerKind::Kda => ("dense", l % cfg.attn_res_block_size == 0),
            LayerKind::Mla => ("mla", l % cfg.attn_res_block_size == 0),
        })
        .collect();
    for want in [("dense", true), ("kda+moe", false), ("kda+moe", true), ("mla", false)] {
        assert!(kinds.contains(&want), "the fixture has no {want:?} layer: {kinds:?}");
    }

    for (l, (kind, _)) in kinds.iter().enumerate() {
        let (sin, sout) = (p(&format!("s{l}.bin")), p(&format!("s{}.bin", l + 1)));
        let ls = l.to_string();
        let run = |chunk: usize, out: &str, stats: &str, extra: &[&str], gpu: bool| {
            let c = chunk.to_string();
            let mut args = vec!["stream", "layer", "--model", &fx, "--layer", &ls, "--state-in", &sin, "--state-out", out, "--stats", stats, "--capture", "0"];
            if gpu {
                args.extend(["--gpu", "host"]);
            }
            if chunk != 1 {
                args.extend(["--chunk", &c]);
            }
            args.extend(extra);
            kanonic(&args)
        };
        let st1p = p(&format!("st{l}-c1.json"));
        let (rc, log) = run(1, &sout, &st1p, &[], true);
        assert_eq!(rc, 0, "layer {l} at chunk 1: {log}");
        let st1 = read_json(Path::new(&st1p));
        if counter(&st1, "chunk_calls") + counter(&st1, "mla_chunk_calls") != 0 {
            fails.push(format!("layer {l}: a chunk counted at --chunk 1"));
        }
        let want = std::fs::read(&sout).expect("the one-token state");
        let mut cases: Vec<(String, usize, Vec<&str>, bool)> = CHUNKS.iter().map(|&c| (format!("chunk {c}"), c, vec![], true)).collect();
        // The warm-up runs the first chunk on a scratch state: the job's state must not see it.
        cases.push(("chunk 3, warm-up".into(), 3, vec!["--warmup", "1"], true));
        // No device, no chunk: the same values through the one-token path.
        cases.push(("chunk 3, CPU".into(), 3, vec![], false));
        for (name, chunk, extra, gpu) in cases {
            let (outp, stp) = (p(&format!("o{l}.bin")), p(&format!("st{l}-x.json")));
            let (rc, log) = run(chunk, &outp, &stp, &extra, gpu);
            if rc != 0 {
                fails.push(format!("layer {l} {name}: exit {rc}: {log}"));
                continue;
            }
            let st = read_json(Path::new(&stp));
            if std::fs::read(&outp).expect("the chunked state") != want {
                fails.push(format!("layer {l} ({kind}) {name}: the state file differs from --chunk 1's"));
            }
            if st["kda_state_blake3"] != st1["kda_state_blake3"] {
                fails.push(format!("layer {l} ({kind}) {name}: the KDA state differs: {} vs {}", st["kda_state_blake3"], st1["kda_state_blake3"]));
            }
            if st["sites"] != st1["sites"] {
                fails.push(format!("layer {l} ({kind}) {name}: the Sites differ"));
            }
            if st["chunk"].as_u64() != Some(chunk as u64) || st["chunk_s"].as_array().map(Vec::len) != Some(N.div_ceil(chunk)) {
                fails.push(format!("layer {l} {name}: chunk {} with {:?} call times", st["chunk"], st["chunk_s"].as_array().map(Vec::len)));
            }
            // The chunk TAKEN: by kind, through the device's counters (a declined chunk writes the same values). The
            // warm-up's own chunk is counted too: it warms the chunked kernels the timed calls take.
            let (mut calls, mut toks) = if gpu { expected_chunks(N, chunk) } else { (0, 0) };
            if gpu && extra.contains(&"--warmup") {
                let (wc, wt) = expected_chunks(chunk.min(N), chunk);
                calls += wc;
                toks += wt;
            }
            let (kc, kt, mc, mt) = match *kind {
                "kda+moe" => (calls, toks, 0, 0),
                "mla" => (0, 0, calls, toks),
                _ => (0, 0, 0, 0),
            };
            let got = (counter(&st, "chunk_calls"), counter(&st, "chunk_tokens"), counter(&st, "mla_chunk_calls"), counter(&st, "mla_chunk_tokens"));
            if got != (kc, kt, mc, mt) {
                fails.push(format!("layer {l} ({kind}) {name}: chunk counters (layer calls, tokens, MLA calls, tokens) {got:?}, expected {:?}", (kc, kt, mc, mt)));
            }
            // An MLA layer's FFN halves run over the chunk with its attention half (the fixture's are MoE).
            let ffn = (counter(&st, "ffn_chunk_calls"), counter(&st, "ffn_chunk_tokens"));
            if ffn != (mc, mt) {
                fails.push(format!("layer {l} ({kind}) {name}: FFN chunk counters {ffn:?}, expected {:?}", (mc, mt)));
            }
        }
    }

    // The head over the last layer's stream: the logits and the draws at every chunk size equal the one-token run's.
    let last = p(&format!("s{}.bin", cfg.num_hidden_layers));
    let head = |chunk: usize, extra: &[&str]| {
        let (outp, lgp) = (p(&format!("h{chunk}.json")), p(&format!("lg{chunk}.bin")));
        let c = chunk.to_string();
        let mut args = vec!["stream", "head", "--model", &fx, "--tokens", "spec/tokens1000.json", "--state-in", &last, "--out", &outp, "--logits-out", &lgp, "--gpu", "host", "--chunk", &c];
        args.extend(extra);
        let (rc, log) = kanonic(&args);
        assert_eq!(rc, 0, "stream head --chunk {chunk}: {log}");
        (read_json(Path::new(&outp)), std::fs::read(&lgp).expect("the logits"))
    };
    let sampled = ["--temp", "0.7", "--top-p", "0.9"];
    let (h1, lg1) = head(1, &sampled);
    let drawn1 = h1["drawn"].as_array().expect("the draws").clone();
    if drawn1.len() != N || h1["head_s"].as_array().map(Vec::len) != Some(N) || h1["draw_s"].as_array().map(Vec::len) != Some(N) {
        fails.push(format!("head chunk 1: {} draws, {:?} head calls, {:?} draw calls", drawn1.len(), h1["head_s"].as_array().map(Vec::len), h1["draw_s"].as_array().map(Vec::len)));
    }
    for chunk in CHUNKS {
        let (h, lg) = head(chunk, &sampled);
        if lg != lg1 {
            fails.push(format!("head chunk {chunk}: the logits differ from --chunk 1's"));
        }
        if h["drawn"].as_array() != Some(&drawn1) {
            fails.push(format!("head chunk {chunk}: drawn {} vs {:?}", h["drawn"], drawn1));
        }
        if h["sites"] != h1["sites"] {
            fails.push(format!("head chunk {chunk}: the Sites differ"));
        }
        if h["head_s"].as_array().map(Vec::len) != Some(N.div_ceil(chunk)) {
            fails.push(format!("head chunk {chunk}: {:?} head calls", h["head_s"].as_array().map(Vec::len)));
        }
    }
    // The warm-up runs the head once on the first chunk and keeps nothing: the logits and the draws are unchanged.
    let (hw, lgw) = head(3, &["--temp", "0.7", "--top-p", "0.9", "--warmup", "1"]);
    if lgw != lg1 || hw["drawn"].as_array() != Some(&drawn1) || hw["sites"] != h1["sites"] {
        fails.push("head chunk 3 with --warmup 1: the logits, the draws or the Sites differ from --chunk 1's".into());
    }
    // Greedy: the draws are the argmax.
    let (hg, _) = head(3, &["--temp", "0"]);
    if hg["drawn"] != hg["argmax"] {
        fails.push(format!("head greedy: drawn {} vs argmax {}", hg["drawn"], hg["argmax"]));
    }
    // A draw is position-dependent (its counter): at least two positions must draw apart from their argmax or each
    // other, or the sampled comparison above could not see a wrong counter.
    let distinct: std::collections::BTreeSet<u64> = drawn1.iter().filter_map(serde_json::Value::as_u64).collect();
    if drawn1 == h1["argmax"].as_array().cloned().unwrap_or_default() || distinct.len() < 2 {
        fails.push(format!("head: the sampled draws {drawn1:?} cannot tell a wrong counter (argmax {})", h1["argmax"]));
    }
    assert!(fails.is_empty(), "{} failure(s):\n{}", fails.len(), fails.join("\n"));
}

/// `--chunk` is refused by name (exit 2) before anything loads: not a positive integer, or N > 1 with the capture on
/// (it declines every chunked step, so the run would time the one-token path under the chunk's name); `--gpu-shard`
/// with the capture on likewise (the fallback holds the experts whole on the first card). `stream head`'s sampler
/// fields likewise.
#[test]
fn a_bad_chunk_or_sampler_field_is_refused_by_name() {
    let cases: [(&[&str], &str); 9] = [
        (&["stream", "layer", "--chunk", "0"], "kanonic-tools stream layer: --chunk `0` is not a positive integer"),
        (&["stream", "layer", "--chunk", "x"], "kanonic-tools stream layer: --chunk `x` is not a positive integer"),
        (&["stream", "layer", "--chunk", "-1"], "kanonic-tools stream layer: --chunk `-1` is not a positive integer"),
        (&["stream", "layer", "--chunk", "2"], "kanonic-tools stream layer: --chunk 2 needs --capture 0"),
        (&["stream", "layer", "--chunk", "2", "--capture", "1"], "kanonic-tools stream layer: --chunk 2 needs --capture 0"),
        (&["stream", "layer", "--gpu-shard", "2"], "kanonic-tools stream layer: --gpu-shard needs --capture 0"),
        (&["stream", "layer", "--gpu-shard", "2", "--capture", "1"], "kanonic-tools stream layer: --gpu-shard needs --capture 0"),
        (&["stream", "head", "--chunk", "0"], "kanonic-tools stream head: --chunk `0` is not a positive integer"),
        (&["stream", "head", "--temp", "warm"], "kanonic-tools stream head: --temp `warm` is not a number"),
    ];
    let mut fails = Vec::new();
    for (args, want) in cases {
        let (rc, log) = kanonic(args);
        if rc != 2 || !log.contains(want) {
            fails.push(format!("{args:?}: exit {rc}, expected 2 with `{want}`: {log}"));
        }
    }
    // A sampler field outside the request's domain: refused by name, exit 2.
    let (rc, log) = kanonic(&["stream", "head", "--top-p", "2"]);
    if rc != 2 || !log.contains("kanonic-tools stream head: --temp 1 --top-p 2") {
        fails.push(format!("--top-p 2: exit {rc}: {log}"));
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
