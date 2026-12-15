//! The four tools no other test runs (`fixture`, `lutgen`, `dump`, `layer`): a smoke test each.
//!
//! Each is a thin driver over crates that have their own tests; what this file adds is that the PRODUCTION path
//! runs and produces what it promises: a checkpoint with the fixture's commitment definition, the eight spec tables
//! byte-identical to the ones the spec root pins, a dump with its tag and config, and one full-width layer from a
//! synthetic residual. Run from the repository root, like every binary here.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

const OUT: &str = "out/tools";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the repository root")
}

fn kanonic(args: &[&str]) -> (i32, String) {
    let out = Command::new(common::TOOLS_BIN).args(args).current_dir(root()).output().expect("run kanonic");
    (out.status.code().unwrap_or(-1), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

#[test]
fn the_four_tools_run_on_the_fixture() {
    kanonic_dispute::honest::ensure_fixture();
    let base = root().join(OUT);
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("the test's directory");

    // `fixture`: a checkpoint written from a seed, with its commitment beside it.
    let dir = base.join("fixture");
    let (rc, log) = kanonic(&["fixture", "7", dir.to_str().expect("utf-8")]);
    assert_eq!(rc, 0, "the fixture tool: {log}");
    assert!(dir.join("config.json").is_file(), "the fixture wrote its config");
    assert!(dir.join("model.safetensors").is_file(), "the fixture wrote its weights");
    assert!(dir.join("model.safetensors.index.json").is_file(), "the fixture wrote its tensor index");

    // `lutgen`: the eight tables, computed exactly, byte-identical to the ones the spec root pins.
    let luts = base.join("luts");
    let (rc, log) = kanonic(&["lutgen", luts.to_str().expect("utf-8")]);
    assert_eq!(rc, 0, "the lutgen tool: {log}");
    for name in ["L_sig.bin", "L_silu.bin", "L_exp.bin", "L_tanh4.bin", "L_tanh25.bin", "L_expg.bin", "L_sp.bin", "L_alog.bin"] {
        let generated = std::fs::read(luts.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let pinned = std::fs::read(root().join("spec/luts").join(name)).unwrap_or_else(|e| panic!("{name} of the spec: {e}"));
        assert_eq!(generated, pinned, "{name}: the generator's table differs from the one the spec root pins");
    }

    // `dump`: the operands and the typed boundaries of the fixture, with the dump's tag and the config beside them.
    let dump = base.join("dump");
    let (rc, log) = kanonic(&[
        "dump",
        "--model",
        kanonic_machine::fixture::DIR,
        "--tokens",
        "spec/tokens1000.json",
        "--out",
        dump.to_str().expect("utf-8"),
        "--positions",
        "2",
    ]);
    assert_eq!(rc, 0, "the dump tool: {log}");
    assert!(dump.join("spec_hash.txt").is_file(), "the dump wrote its tag");
    assert!(dump.join("config.json").is_file(), "the dump copied the config");
    assert!(dump.join("boundaries").is_dir(), "the dump wrote its boundaries");

    // `layer`: one full-width layer from a synthetic residual, its operands and every expert it touched.
    let layer = base.join("layer");
    let (rc, log) = kanonic(&[
        "layer",
        "--model",
        kanonic_machine::fixture::DIR,
        "--layer",
        "0",
        "--out",
        layer.to_str().expect("utf-8"),
        "--tokens",
        "2",
    ]);
    assert_eq!(rc, 0, "the layer tool: {log}");
    assert!(layer.is_dir(), "the layer tool wrote its dump");
}

/// `fixture` and `lutgen` take positional arguments and no flag. Another count of arguments, an argument that starts
/// with `--`, or a seed that is not a number is refused (exit 2, the usage or the reason on stderr, no panic), and
/// the directory named is not written. (`lutgen` once took its first argument and ignored the rest.)
#[test]
fn the_positional_tools_refuse_what_they_do_not_read() {
    let base = root().join("out/tools-refusals");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("the test's directory");
    let d = |n: &str| base.join(n).to_str().expect("utf-8").to_string();
    let (l1, l2, f1, f2) = (d("luts-two"), d("luts-flag"), d("fx-three"), d("fx-seed"));
    // A directory whose name is a flag's: relative to the repository root, where the binary runs.
    let flag_dir = "--kanonic-refused-out";
    let (lu, fu) = ("usage: kanonic-tools lutgen <out-dir>", "usage: kanonic-tools fixture <seed> <out-dir>");
    let cases: Vec<(&str, Vec<&str>, &str, Vec<PathBuf>)> = vec![
        ("lutgen, no argument", vec!["lutgen"], lu, vec![]),
        ("lutgen, a second argument", vec!["lutgen", &l1, "extra"], lu, vec![PathBuf::from(&l1)]),
        ("lutgen, a flag after its directory", vec!["lutgen", &l2, "--bogus", "1"], lu, vec![PathBuf::from(&l2)]),
        ("lutgen, a flag for its directory", vec!["lutgen", flag_dir], lu, vec![root().join(flag_dir)]),
        ("fixture, no argument", vec!["fixture"], fu, vec![]),
        ("fixture, one argument", vec!["fixture", "7"], fu, vec![]),
        ("fixture, a third argument", vec!["fixture", "7", &f1, "extra"], fu, vec![PathBuf::from(&f1)]),
        ("fixture, a flag", vec!["fixture", "--bogus", "1"], fu, vec![]),
        ("fixture, a seed that is not a number", vec!["fixture", "seven", &f2], "the seed `seven` is not an unsigned integer", vec![PathBuf::from(&f2)]),
        ("fixture, a flag for its directory", vec!["fixture", "7", flag_dir], fu, vec![root().join(flag_dir)]),
    ];
    let mut bad = Vec::new();
    for (what, args, needle, unwritten) in &cases {
        let (rc, log) = kanonic(args);
        let written: Vec<&PathBuf> = unwritten.iter().filter(|p| p.exists()).collect();
        if rc != 2 || !log.contains(needle) || !written.is_empty() || log.contains("panicked") {
            bad.push(format!("{what}: exit {rc} (want 2), written {written:?}, {}", log.lines().last().unwrap_or("")));
        }
        for p in written {
            let _ = std::fs::remove_dir_all(p);
        }
    }
    assert!(bad.is_empty(), "{} case(s) failed:\n{}", bad.len(), bad.join("\n"));
}
