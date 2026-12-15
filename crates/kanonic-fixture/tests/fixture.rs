//! The fixture regenerates byte-identically from its seed, the
//! K3.1 load path accepts it (real bf16 / f32 / MXFP4-packed storage), and the machine runs it.

use std::path::{Path, PathBuf};

fn tmp(tag: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("k3q-fixture-{tag}-{}", std::process::id()))
}

fn files(d: &Path) -> Vec<(String, Vec<u8>)> {
    ["config.json", "model.safetensors", "model.safetensors.index.json"]
        .iter()
        .map(|f| (f.to_string(), std::fs::read(d.join(f)).expect("a fixture file")))
        .collect()
}

#[test]
fn the_fixture_regenerates_byte_identically() {
    let (a, b, c) = (tmp("a"), tmp("b"), tmp("c"));
    kanonic_fixture::write_fixture(1, &a).unwrap();
    kanonic_fixture::write_fixture(1, &b).unwrap();
    kanonic_fixture::write_fixture(2, &c).unwrap();
    assert!(files(&a) == files(&b), "seed 1 twice must give the same bytes");
    assert!(files(&a)[1].1 != files(&c)[1].1, "seeds 1 and 2 must differ (the seed reaches the weights)");
    for d in [a, b, c] {
        std::fs::remove_dir_all(d).unwrap();
    }
}

#[test]
fn the_k31_loader_accepts_the_fixture_and_the_machine_runs_it() {
    let d = tmp("run");
    kanonic_fixture::write_fixture(1, &d).unwrap();
    let cfg_json: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("config.json")).unwrap()).unwrap();
    let cfg = kanonic_load::config::K3Config::from_json(&cfg_json).expect("the K3.1 config parses");
    assert!(cfg.dsa.is_some(), "a K3.1 (DSA) config");
    let weights = kanonic_load::weights::load_weights(&d, &cfg).expect("the K3.1 load path accepts the fixture");
    let luts = kanonic_machine::lut::Luts::from_spec();
    let model = kanonic_machine::model::Model::new(cfg, weights, luts).expect("the model builds");
    let mut st = model.new_state();
    let mut sites = kanonic_machine::sites::Sites::new();
    let mut distinct = 0usize;
    for (i, tok) in [1usize, 5000, 42, 163_000, 7, 99_999, 3, 12345].into_iter().enumerate() {
        let logits = model.step(&mut st, tok, &mut sites);
        let (mn, mx) = (logits.iter().min().unwrap(), logits.iter().max().unwrap());
        assert!(mn < mx, "position {i}: every logit equal ({mn}): the fixture's activations collapsed");
        distinct += 1;
    }
    eprintln!("FIXTURE RUN: 8 positions, sites {sites:?}");
    assert_eq!(distinct, 8);
    std::fs::remove_dir_all(d).unwrap();
}
