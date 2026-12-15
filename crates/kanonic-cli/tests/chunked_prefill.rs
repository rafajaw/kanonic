//! A chunked prompt prefill (spec §9) is the SAME claim. The honest run's prompt passes go through
//! `Model::step_chunk`'s layer-major order; `kanonic-tools claim --prefill 0` (a TESTING flag) selects the token-at-a-time path. Every post, every kept
//! trench and every snapshot must be byte for byte the same — the loop order changed, not a value.
//!
//! Run from the repository root, like every binary here.

mod common;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

const OUT: &str = "out/chunked-prefill";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the repository root")
}

/// Drafting through the binaries: a drafted claim writes the plain claim's posts, kept trenches, snapshots and Sites digest,
/// byte for byte, greedy and sampled. The fixture's generated tokens never recur, so prompt lookup (`kanonic claim
/// --draft 4`) proposes nothing on it; the drafting itself runs through `kanonic-tools claim --draft 4 --draft-tokens
/// FILE`: the plain run's own tokens (an oracle: every proposal kept) and a copy with every third reply token replaced
/// (rejections, rollbacks). The premises are checked: proposals made, kept and (spoiled) rejected.
#[test]
fn a_drafted_claim_posts_the_plain_claims_bytes() {
    kanonic_dispute::honest::ensure_fixture();
    let r = root();
    let base = format!("{OUT}-draft");
    let _ = std::fs::remove_dir_all(r.join(&base));
    std::fs::create_dir_all(r.join(&base)).expect("the test's directory");
    const PROMPT: usize = 10;
    let go = |bin: &str, tag: &str, extra: &[&str]| -> (BTreeMap<String, Vec<u8>>, String) {
        let d = format!("{base}/{tag}");
        let mut c = Command::new(bin);
        // The run's own flags (`extra`) go through `explicit` with the rest, so a sampler field the run names is not
        // also filled in with the tests' default.
        let mut args: Vec<String> = [
            "claim",
            "--prompt", &PROMPT.to_string(),
            "--generate", "24",
            "--state-commit-interval", "5",
            "--snapshot-every", "7",
            "--sites-digest", "1",
            "--snapshots-dir", &format!("{d}/states"),
            "--posts", &format!("{d}/posts"),
            "--trenches-dir", &format!("{d}/trenches"),
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        args.extend(extra.iter().map(|s| s.to_string()));
        c.args(common::explicit(&args));
        let out = c.current_dir(&r).output().expect("run kanonic");
        let log = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success(), "{tag}: {log}");
        let mut files = BTreeMap::new();
        for sub in ["posts", "trenches", "states"] {
            for e in std::fs::read_dir(r.join(&d).join(sub)).expect("a directory") {
                let e = e.expect("entry");
                files.insert(format!("{sub}/{}", e.file_name().into_string().expect("utf-8")), std::fs::read(e.path()).expect("read"));
            }
        }
        let sites = log.lines().find(|l| l.starts_with("SITES ")).expect("a SITES line").to_string();
        files.insert("SITES".into(), sites.into_bytes());
        (files, log)
    };
    let counts = |log: &str| -> (usize, usize, usize) {
        let line = log.lines().find(|l| l.starts_with("DRAFT: ")).unwrap_or("");
        let n: Vec<usize> = line.split_whitespace().filter_map(|w| w.parse().ok()).collect();
        (n.first().copied().unwrap_or(0), n.get(1).copied().unwrap_or(0), n.get(2).copied().unwrap_or(0))
    };
    let ids: Vec<usize> = {
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(r.join("spec/tokens1000.json")).expect("tokens")).expect("json");
        v["ids"].as_array().expect("ids").iter().map(|x| x.as_u64().expect("id") as usize).collect()
    };
    let mut fails = Vec::new();
    for (name, sampler) in [("greedy", vec!["--temp", "0"]), ("sampled", vec!["--temp", "0.8", "--top-p", "0.9"])] {
        let (plain, log) = go(env!("CARGO_BIN_EXE_kanonic"), &format!("{name}-plain"), &sampler);
        // The plain run's whole sequence: its input, then its reply (the `gen` lines).
        let mut seq: Vec<usize> = ids[..PROMPT].to_vec();
        seq.extend(log.lines().filter(|l| l.starts_with("gen ")).map(|l| l.split_whitespace().nth(3).expect("a token").parse::<usize>().expect("an id")));
        assert!(seq.len() > PROMPT + 8, "{name}: the premise, a reply of more than 8 tokens ({} tokens)", seq.len() - PROMPT);
        let mut spoiled = seq.clone();
        for (k, t) in spoiled.iter_mut().enumerate().skip(PROMPT) {
            if (k - PROMPT) % 3 == 1 {
                *t = if *t == ids[0] { ids[1] } else { ids[0] };
            }
        }
        let mut runs = vec![];
        for (what, s) in [("oracle", &seq), ("spoiled", &spoiled)] {
            let f = r.join(&base).join(format!("{name}-{what}.json"));
            std::fs::write(&f, serde_json::json!({ "ids": s }).to_string()).expect("write the ids");
            let mut args = sampler.clone();
            let fs = f.to_str().expect("utf-8").to_string();
            args.extend(["--draft", "4", "--draft-tokens", &fs]);
            let (files, log) = go(common::TOOLS_BIN, &format!("{name}-{what}"), &args);
            runs.push((what, files, counts(&log)));
        }
        let mut lookup_args = sampler.clone();
        lookup_args.extend(["--draft", "4"]);
        let (files, log) = go(env!("CARGO_BIN_EXE_kanonic"), &format!("{name}-lookup"), &lookup_args);
        runs.push(("prompt lookup", files, counts(&log)));
        for (what, files, (proposed, kept, chunks)) in &runs {
            match *what {
                "oracle" if !(proposed > &0 && kept == proposed && chunks > &0) => {
                    fails.push(format!("{name} {what}: proposed {proposed}, kept {kept}, chunks {chunks}: an oracle's proposals are all kept"))
                }
                "spoiled" if !(proposed > &0 && kept < proposed) => {
                    fails.push(format!("{name} {what}: proposed {proposed}, kept {kept}: a spoiled replay must be rejected somewhere"))
                }
                _ => {}
            }
            if plain.keys().collect::<Vec<_>>() != files.keys().collect::<Vec<_>>() {
                fails.push(format!("{name} {what}: the drafted claim wrote other files than the plain claim"));
            }
            for (f, a) in &plain {
                if files.get(f) != Some(a) {
                    fails.push(format!("{name} {what}: {f}: the claim drafted by {what} differs from the plain claim"));
                }
            }
        }
    }
    assert!(fails.is_empty(), "{} failure(s):\n{}", fails.len(), fails.join("\n"));
}

#[test]
fn a_chunked_prompt_posts_the_same_claim_as_the_token_at_a_time_path() {
    kanonic_dispute::honest::ensure_fixture();
    let r = root();
    let _ = std::fs::remove_dir_all(r.join(OUT));
    std::fs::create_dir_all(r.join(OUT)).expect("the test's directory");
    // 12 prompt passes with K = 4: three chunk boundaries, so the chunked path really is one (not degenerate). Three
    // generated passes and a snapshot every two positions make the commitment and the snapshot paths run too.
    let go = |tag: &str, chunked: bool| -> BTreeMap<String, Vec<u8>> {
        let d = format!("{OUT}/{tag}");
        let mut c = Command::new(if chunked { env!("CARGO_BIN_EXE_kanonic") } else { common::TOOLS_BIN });
        c.args(common::explicit(&[
            "claim",
            "--prompt", "12",
            "--generate", "3",
            "--state-commit-interval", "4",
            "--snapshot-every", "2",
            "--snapshots-dir", &format!("{d}/states"),
            "--posts", &format!("{d}/posts"),
            "--trenches-dir", &format!("{d}/trenches"),
        ]));
        if !chunked {
            c.args(["--prefill", "0"]);
        }
        let out = c.current_dir(&r).output().expect("run kanonic");
        assert!(
            out.status.success(),
            "{tag}: {} {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let mut files = BTreeMap::new();
        for sub in ["posts", "trenches", "states"] {
            let dir = r.join(&d).join(sub);
            for e in std::fs::read_dir(&dir).expect("a directory") {
                let e = e.expect("entry");
                let name = e.file_name().into_string().expect("utf-8");
                files.insert(format!("{sub}/{name}"), std::fs::read(e.path()).expect("read"));
            }
        }
        files
    };
    let chunked = go("chunked", true);
    let per_pass = go("per-pass", false);
    assert!(chunked.keys().any(|n| n.starts_with("posts/post-2.bin")), "the premise: the prompt spans more than one trench");
    assert!(chunked.keys().any(|n| n.starts_with("states/")), "the premise: snapshots were written");
    assert_eq!(chunked.keys().collect::<Vec<_>>(), per_pass.keys().collect::<Vec<_>>(), "the two runs wrote different files");
    for (name, a) in &chunked {
        let b = per_pass.get(name).expect("the same file");
        assert!(a == b, "{name}: the chunked prompt's bytes differ from the token-at-a-time path's");
    }
}
