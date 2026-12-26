//! An accepted start, end to end through the binary (the user's own file, which no command edits). A prefix
//! claim saves its final state; `start-root` prints that state's `HEX POSITION` line and the user (this test) writes it
//! into the `--accepted-starts` file; a claim made from it replays with no divergence under the file, and without it
//! it is refused by name; a fault in such a claim's first trench is convicted by the game. The file is byte-identical
//! after every command. Run from the repository root, like every binary here.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

const OUT: &str = "out/start-roots";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the repository root")
}

fn kanonic(args: &[&str]) -> (i32, String) {
    common::both_ways(args, &run_once)
}

fn run_once(args: &[&str]) -> (i32, String) {
    let out = Command::new(common::bin_path(args)).args(common::explicit(args)).current_dir(root()).output().expect("run kanonic");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (out.status.code().unwrap_or(-1), text)
}

/// Every file of a directory, by name.
fn files(dir: &str) -> std::collections::BTreeMap<String, Vec<u8>> {
    std::fs::read_dir(root().join(dir))
        .unwrap_or_else(|e| panic!("{dir}: {e}"))
        .map(|e| {
            let e = e.expect("an entry");
            (e.file_name().into_string().expect("utf-8"), std::fs::read(e.path()).expect("read"))
        })
        .collect()
}

#[test]
fn an_authorized_start_end_to_end() {
    kanonic_dispute::honest::ensure_fixture();
    let _ = std::fs::remove_dir_all(root().join(OUT));
    std::fs::create_dir_all(root().join(OUT)).expect("the test's directory");
    let (state, set) = (format!("{OUT}/prefix.state"), format!("{OUT}/accepted-starts"));
    let (rc, log) = kanonic(&["claim", "--positions", "3", "--save-final-state", &state, "--posts", &format!("{OUT}/prefix")]);
    assert_eq!(rc, 0, "the prefix claim: {log}");
    // A supplied --start-state on a claim from the empty start is bounded by the empty state's exact
    // §8.2 length too (the known position is zero), not read to EOF.
    let bad = format!("{OUT}/empty-len.state");
    std::fs::write(root().join(&bad), vec![0u8; 1]).expect("write the short empty state");
    let (rc, log) = kanonic(&["challenge", "--posts", &format!("{OUT}/prefix"), "--start-state", &bad]);
    assert!(rc == 2 && log.contains("an authorized start at this position is exactly"), "the empty start's supplied file: {log}");
    let (rc, log) = kanonic(&["start-root", "--state", &state]);
    assert!(rc == 0 && log.contains("NOT private"), "start-root prints the line and the disclaimer: {log}");
    let line = log.lines().find(|l| l.len() > 64 && l.split_whitespace().count() == 2).expect("the `HEX POSITION` line").to_string();
    assert!(line.ends_with(" 3"), "the line names the counter: {line}");
    // The user's file, written by the user: a note, then the line.
    std::fs::write(root().join(&set), format!("# a 3-token prefix\n{line}\n")).expect("the user's file");
    let written = std::fs::read(root().join(&set)).expect("the file");
    // The same root twice is refused by its line, by the reader.
    let twice = format!("{OUT}/twice");
    std::fs::write(root().join(&twice), format!("{line}\n{line}\n")).expect("the doubled file");
    let (rc, log) = kanonic(&["challenge", "--posts", &format!("{OUT}/prefix"), "--accepted-starts", &twice]);
    assert!(rc == 2 && log.contains("line 2: root"), "a root listed twice: {log}");
    // The same state with its position counter moved (its cache still three rows) fails the row
    // check. `add` refuses it by name and the set is unchanged; a `--start-state` reader refuses it too.
    let bytes = std::fs::read(root().join(&state)).expect("the prefix state");
    let at = bytes.len() - 16;
    for pos in [2u64, 4] {
        let mut moved = bytes.clone();
        moved[at..at + 8].copy_from_slice(&pos.to_le_bytes());
        let bad = format!("{OUT}/moved-{pos}.state");
        std::fs::write(root().join(&bad), &moved).expect("write the moved state");
        let (rc, log) = kanonic(&["start-root", "--state", &bad]);
        assert!(rc == 2 && log.contains("refused: Rows") && log.contains(&format!("rows: 3, expected: {pos}")), "position {pos}, three rows: {log}");
        // The prefix claim starts from the EMPTY state, so the known position is zero and a
        // supplied file is bound by the empty state's exact §8.2 length before it is parsed (never read to its end).
        let (rc, log) = kanonic(&["challenge", "--posts", &format!("{OUT}/prefix"), "--start-state", &bad]);
        assert!(rc == 2 && log.contains("an authorized start at this position is exactly"), "position {pos}: a --start-state reader: {log}");
    }
    // The same prefix state with ONE KDA convolution window base set to 500 (rows and position intact) passes the row
    // check; authorized, it would make every rule of that KDA layer void. `add` and a `--start-state` reader refuse it
    // by the window-base check; the set is unchanged.
    let model = kanonic_dispute::honest::load_model_rooted();
    let dims = kanonic_dispute::honest::dims_from_config(&model.cfg);
    let mut crafted = kanonic_machine::state::State::from_serialized(&bytes, &dims).expect("the prefix state parses");
    let layer = crafted.layers.iter().position(|l| matches!(l, kanonic_machine::state::LayerState::Kda(_))).expect("a KDA layer");
    if let kanonic_machine::state::LayerState::Kda(k) = &mut crafted.layers[layer] {
        k.conv_mut()[0][0].e = 500;
    }
    let crafted = crafted.serialize();
    assert!(crafted.len() == bytes.len() && crafted != bytes, "the premise: one base changed, the length kept");
    let bad = format!("{OUT}/window-base-500.state");
    std::fs::write(root().join(&bad), &crafted).expect("write the crafted state");
    let (rc, log) = kanonic(&["start-root", "--state", &bad]);
    assert!(rc == 2 && log.contains(&format!("WindowBase {{ layer: {layer}, base: 500 }}")), "a window base of 500: {log}");
    // On the empty start the crafted state is refused on its length before the window base is read.
    let (rc, log) = kanonic(&["challenge", "--posts", &format!("{OUT}/prefix"), "--start-state", &bad]);
    assert!(rc == 2 && log.contains("an authorized start at this position is exactly"), "a window base of 500: the empty start's length: {log}");
    // A claim from the authorized start, on the CPU machine and on the GPU engine's host device: the same posts and the
    // same kept digests, byte for byte.
    let claim = |name: &str, extra: &[&str]| -> (i32, String) {
        let (posts, kept) = (format!("{OUT}/{name}"), format!("{OUT}/{name}-op"));
        let mut args = vec!["claim", "--prompt", "4", "--generate", "4", "--temp", "1.0", "--top-p", "0.9", "--state-commit-interval", "4", "--start-state", &state, "--posts", &posts, "--trenches-dir", &kept];
        args.extend(extra);
        kanonic(&args)
    };
    let (rc, log) = claim("cont", &[]);
    assert_eq!(rc, 0, "the claim from the authorized start: {log}");
    let (rc, log) = claim("cont-gpu", &["--gpu", "host"]);
    assert_eq!(rc, 0, "the GPU-host claim from the authorized start: {log}");
    assert_eq!(files(&format!("{OUT}/cont-gpu")), files(&format!("{OUT}/cont")), "GPU host = CPU from a start: the posts");
    assert_eq!(files(&format!("{OUT}/cont-gpu-op")), files(&format!("{OUT}/cont-op")), "GPU host = CPU from a start: the kept digests");
    let cont = format!("{OUT}/cont");
    let under: [&str; 4] = ["--accepted-starts", &set, "--start-state", &state];
    let (rc, log) = kanonic(&[&["challenge", "--posts", &cont][..], &under[..]].concat());
    assert!(rc == 0 && log.contains("NO DIVERGENCE"), "the challenger replays it under the set: {log}");
    // A registered start's supplied state passes the length (3 rows) and is refused by the window-base check.
    let (rc, log) = kanonic(&[&["challenge", "--posts", &cont][..], &["--accepted-starts", &set, "--start-state", &bad][..]].concat());
    assert!(rc == 2 && log.contains("WindowBase"), "a window base of 500, a registered start's --start-state reader: {log}");
    // A file whose length is not the authorized start's exact §8.2 length is refused on its
    // length (before parsing), and the same file one byte too long / one too short never reaches the decoder.
    for (name, bad_bytes) in [
        ("short", bytes[..bytes.len() - 1].to_vec()),
        ("long", {
            let mut v = bytes.clone();
            v.push(0);
            v
        }),
    ] {
        let bad = format!("{OUT}/len-{name}.state");
        std::fs::write(root().join(&bad), &bad_bytes).expect("write the wrong-length state");
        let (rc, log) = kanonic(&[&["challenge", "--posts", &cont][..], &["--accepted-starts", &set, "--start-state", &bad][..]].concat());
        assert!(
            rc == 2 && log.contains("an authorized start at this position is exactly"),
            "{name} length: not refused on the length: {log}"
        );
    }
    let (rc, log) = kanonic(&["challenge", "--posts", &cont]);
    assert!(rc == 2 && log.contains("StartRoot") && log.contains("--accepted-starts"), "without the set: refused by name: {log}");
    let (rc, log) = kanonic(&["dispute", "--posts", &cont, "--operator", &format!("{OUT}/cont-op")]);
    assert!(rc == 2 && log.contains("StartRoot"), "no game on a request the referee does not admit: {log}");
    // A fault in the first trench of a claim from the start (the operator's real state changed after pass 1, a prompt
    // pass): the game convicts it at the next pass's attention, whose rule replays from the AUTHORIZED start's state.
    let (rc, log) = claim("bad", &["--seed-fraud", "hidden-state:2"]);
    assert_eq!(rc, 0, "the seeded claim is published: {log}");
    let (rc, log) = kanonic(&[&["dispute", "--posts", &format!("{OUT}/bad"), "--operator", &format!("{OUT}/bad-op")][..], &under[..]].concat());
    assert!(rc == 1 && log.contains("FRAUD: trench 1, Node(Mid(2, ") && log.contains("the layer's state at the trench's start"), "a fault after an authorized start: {log}");
    // A lying challenger against the honest claim from the start: refuted.
    let (rc, log) = kanonic(&[&["dispute", "--posts", &cont, "--operator", &format!("{OUT}/cont-op"), "--force-token", "4"][..], &under[..]].concat());
    assert!(rc == 0 && log.contains("REFUTED: trench 2, Token(4)"), "a forced token challenge from an authorized start: {log}");
    // No command edited the user's file.
    assert_eq!(std::fs::read(root().join(&set)).expect("the file"), written, "the user's file after every command: unchanged");
}
