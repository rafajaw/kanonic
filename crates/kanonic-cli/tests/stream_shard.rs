//! `kanonic-tools stream layer` and `stream head` with `--gpu-shard N` (and `--gpu-w2-placed LIST`): the products split
//! by rows over N host devices.
//!
//! A sharded run must write the one-device run's values: the state file, the KDA state's BLAKE3 and the Sites, and for
//! the head its logits and its draws. It must ALSO have split the products: a run on one device writes the same values,
//! so only the device's shard counters tell the two apart. The fixture's 8 layers (every kind) over 7 positions.
//! Run from the repository root, like every binary here.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

const OUT: &str = "out/stream-shard";
const N: usize = 7;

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

/// The device's counter `k` in a run's stats (0 when the run had no device or the stats lack it).
fn counter(st: &serde_json::Value, k: &str) -> u64 {
    st["gpu"][k].as_u64().unwrap_or(0)
}

#[test]
fn a_sharded_stream_is_the_one_device_stream_and_splits_the_products() {
    let fx = kanonic_dispute::honest::ensure_fixture();
    let cfg = kanonic_load::config::K3Config::from_file(&fx.join("config.json")).expect("the fixture's config");
    let fx = fx.to_str().expect("utf-8").to_string();
    let base = root().join(OUT);
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("the test's directory");
    let p = |n: &str| base.join(n).to_str().expect("utf-8").to_string();
    let mut fails: Vec<String> = Vec::new();

    let (rc, log) = kanonic(&["stream", "embed", "--model", &fx, "--tokens", "spec/tokens1000.json", "--n", &N.to_string(), "--state-out", &p("s0.bin")]);
    assert_eq!(rc, 0, "stream embed: {log}");
    // The premise, checked: the fixture has routed-expert layers (the expert batches and the w2 placement run there).
    assert!((0..cfg.num_hidden_layers).any(|l| cfg.is_moe(l)), "the fixture has no MoE layer");

    for l in 0..cfg.num_hidden_layers {
        let (sin, sout) = (p(&format!("s{l}.bin")), p(&format!("s{}.bin", l + 1)));
        let ls = l.to_string();
        let run = |out: &str, stats: &str, extra: &[&str]| {
            let mut args = vec!["stream", "layer", "--model", &fx, "--layer", &ls, "--state-in", &sin, "--state-out", out, "--stats", stats, "--capture", "0", "--gpu", "host"];
            args.extend(extra);
            kanonic(&args)
        };
        let st1p = p(&format!("st{l}-one.json"));
        let (rc, log) = run(&sout, &st1p, &[]);
        assert_eq!(rc, 0, "layer {l} on one device: {log}");
        let st1 = read_json(Path::new(&st1p));
        if counter(&st1, "shard_products") + counter(&st1, "shard_expert_batches") != 0 {
            fails.push(format!("layer {l}: one device counted a split"));
        }
        let want = std::fs::read(&sout).expect("the one-device state");
        let moe = cfg.is_moe(l);
        let mut cases: Vec<(&str, Vec<&str>)> = vec![
            ("2 cards", vec!["--gpu-shard", "2"]),
            ("3 cards", vec!["--gpu-shard", "3"]),
            // The split turns the chunked steps off: a chunked run takes the one-token step.
            ("2 cards, chunk 3", vec!["--gpu-shard", "2", "--chunk", "3"]),
        ];
        if moe {
            cases.push(("2 cards, w2 placed", vec!["--gpu-shard", "2", "--gpu-w2-placed", "none"]));
        }
        for (name, extra) in cases {
            let (outp, stp) = (p(&format!("o{l}.bin")), p(&format!("st{l}-x.json")));
            let (rc, log) = run(&outp, &stp, &extra);
            if rc != 0 {
                fails.push(format!("layer {l} {name}: exit {rc}: {log}"));
                continue;
            }
            let st = read_json(Path::new(&stp));
            if std::fs::read(&outp).expect("the sharded state") != want {
                fails.push(format!("layer {l} {name}: the state file differs from one device's"));
            }
            if st["kda_state_blake3"] != st1["kda_state_blake3"] {
                fails.push(format!("layer {l} {name}: the KDA state differs: {} vs {}", st["kda_state_blake3"], st1["kda_state_blake3"]));
            }
            if st["sites"] != st1["sites"] {
                fails.push(format!("layer {l} {name}: the Sites differ"));
            }
            // The split RAN, by the counters (a one-device run writes the same values).
            if counter(&st, "shard_products") == 0 {
                fails.push(format!("layer {l} {name}: no dense product was split"));
            }
            if moe && counter(&st, "shard_expert_batches") == 0 {
                fails.push(format!("layer {l} {name}: no routed expert batch was split"));
            }
            if extra.contains(&"--gpu-w2-placed") && counter(&st, "w2_placed_slots") == 0 {
                fails.push(format!("layer {l} {name}: no w2 batch ran on a placement"));
            }
            if counter(&st, "chunk_calls") + counter(&st, "mla_chunk_calls") + counter(&st, "ffn_chunk_calls") != 0 {
                fails.push(format!("layer {l} {name}: a chunked step was taken on the split"));
            }
        }
    }

    // The head over the last layer's stream: one device against two, sampled.
    let last = p(&format!("s{}.bin", cfg.num_hidden_layers));
    let head = |tag: &str, extra: &[&str]| {
        let (outp, lgp) = (p(&format!("h-{tag}.json")), p(&format!("lg-{tag}.bin")));
        let mut args = vec!["stream", "head", "--model", &fx, "--tokens", "spec/tokens1000.json", "--state-in", &last, "--out", &outp, "--logits-out", &lgp, "--gpu", "host", "--temp", "0.7", "--top-p", "0.9"];
        args.extend(extra);
        let (rc, log) = kanonic(&args);
        assert_eq!(rc, 0, "stream head {tag}: {log}");
        (read_json(Path::new(&outp)), std::fs::read(&lgp).expect("the logits"))
    };
    let (h1, lg1) = head("one", &[]);
    let (h2, lg2) = head("two", &["--gpu-shard", "2"]);
    if lg2 != lg1 {
        fails.push("head on 2 cards: the logits differ from one device's".into());
    }
    if h2["drawn"] != h1["drawn"] || h2["sites"] != h1["sites"] {
        fails.push(format!("head on 2 cards: drawn {} vs {}, or the Sites differ", h2["drawn"], h1["drawn"]));
    }
    if counter(&h1, "shard_products") != 0 || counter(&h2, "shard_products") == 0 {
        fails.push(format!("head: split products, one device {} and 2 cards {}", counter(&h1, "shard_products"), counter(&h2, "shard_products")));
    }

    // Refused by name: the split without a device, and a subcommand that has no device.
    for (args, want) in [
        (vec!["stream", "layer", "--model", fx.as_str(), "--layer", "0", "--state-in", &p("s0.bin"), "--state-out", &p("r.bin"), "--capture", "0", "--gpu-shard", "2"], "--gpu-shard needs --gpu"),
        (vec!["stream", "embed", "--gpu-shard", "2"], "kanonic-tools stream embed: unknown flag --gpu-shard"),
    ] {
        let (rc, log) = kanonic(&args);
        if rc != 2 || !log.contains(want) {
            fails.push(format!("{args:?}: exit {rc}, expected 2 with `{want}`: {log}"));
        }
    }
    assert!(fails.is_empty(), "{} failure(s):\n{}", fails.len(), fails.join("\n"));
}
