//! The token check through the binary. `kanonic check-tokens` runs the request's input and an output once, in chunks of
//! its own, and compares each pass's draw with the next id: it must name the first id that is not the machine's, at
//! every chunk size, on the CPU and on the host device, and it must call nothing a match that it did not check.
//! `kanonic challenge --gpu` runs the replay on a device, to the CPU's verdicts. Run from the repository root, like
//! every binary here.
//!
//! The vehicle is one sampled claim on the fixture (4 prompt ids, 8 drawn, K = 4, temperature 1.0: the pass counter
//! matters to every draw) and its seeded twins. What anchors a "drawn" id is the HONEST claim's own id at that place.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

const OUT: &str = "out/check-tokens";
const INPUT: usize = 4;
const DRAWN: usize = 8;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the repository root")
}

/// Run the binary from the repository root: its exit code, its stdout and its stderr.
fn kanonic(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(common::bin_path(args)).args(common::explicit(args)).current_dir(root()).output().expect("run kanonic");
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// The first line of `text` that starts with `prefix`, or a marker that there is none.
fn line(text: &str, prefix: &str) -> String {
    text.lines().find(|l| l.starts_with(prefix)).map(str::to_string).unwrap_or_else(|| format!("(no line starting `{prefix}`)"))
}

/// A fresh directory for one test, and the sampled claim published in `<dir>/<name>` (seeded when `fraud` is given).
fn fresh(test: &str) -> String {
    kanonic_dispute::honest::ensure_fixture();
    let dir = format!("{OUT}/{test}");
    let _ = std::fs::remove_dir_all(root().join(&dir));
    std::fs::create_dir_all(root().join(&dir)).expect("the test's directory");
    dir
}

fn claim(dir: &str, name: &str, fraud: Option<&str>) -> String {
    let posts = format!("{dir}/{name}");
    let (prompt, generate) = (INPUT.to_string(), DRAWN.to_string());
    let mut args = vec!["claim", "--prompt", &prompt, "--generate", &generate, "--temp", "1.0", "--top-p", "0.9", "--state-commit-interval", "4", "--posts", &posts];
    if let Some(f) = fraud {
        args.extend(["--seed-fraud", f]);
    }
    let (rc, out, err) = kanonic(&args);
    assert_eq!(rc, 0, "the premise: the claim `{name}` is published: {out}{err}");
    posts
}

/// The ids a claim's posts carry, in order.
fn output_of(posts: &str) -> Vec<usize> {
    let d = root().join(posts);
    let mut ids = Vec::new();
    let mut j = 1;
    while let Ok(b) = std::fs::read(d.join(format!("post-{j}.bin"))) {
        ids.extend(kanonic_dispute::wire::decode_post(&b).expect("a post decodes").tokens);
        j += 1;
    }
    ids
}

/// Write `ids` as a token file (`{"ids": [...]}`) and return its path.
fn list(dir: &str, name: &str, ids: &[usize]) -> String {
    let path = format!("{dir}/{name}.json");
    let body = ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
    std::fs::write(root().join(&path), format!("{{\"ids\": [{body}]}}\n")).expect("write a token file");
    path
}

/// A directory holding post 0 of `posts` and nothing else: the request alone.
fn request_only(dir: &str, posts: &str) -> String {
    let only = format!("{dir}/request-only");
    std::fs::create_dir_all(root().join(&only)).expect("a directory");
    std::fs::copy(root().join(posts).join("post-0.bin"), root().join(&only).join("post-0.bin")).expect("copy post 0");
    only
}

/// The fixture's stop token and vocabulary, from its own config.
fn stop_and_vocab() -> (usize, usize) {
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(kanonic_dispute::honest::ensure_fixture().join("config.json")).expect("the fixture's config")).expect("json");
    let t = &cfg["text_config"];
    (t["eos_token_id"].as_u64().expect("the stop token") as usize, t["vocab_size"].as_u64().expect("the vocabulary") as usize)
}

/// An id that is not `id`, not the stop token, and inside the vocabulary.
fn another(id: usize, stop: usize, vocab: usize) -> usize {
    (1..4).map(|d| id ^ d).find(|&x| x != stop && x < vocab).expect("an id beside it")
}

fn mismatch_line(place: usize, posted: usize, drawn: usize) -> String {
    format!("TOKEN MISMATCH at pass {} (output token {place}, counted from 0): posted {posted}, the machine draws {drawn}", INPUT - 1 + place)
}

/// One sampled claim, its ids checked alone: as posts and as a list, whole and as a prefix, at three chunk sizes; a
/// wrong id named at the first, a middle and the last place, and at a chunk's last and first pass; the first of two.
/// And the limit, said by a test: right ids under a wrong root are a match here, and a divergence for the replay.
#[test]
fn the_output_tokens_are_checked_with_no_regard_for_trenches() {
    let dir = fresh("tokens");
    let (stop, vocab) = stop_and_vocab();
    let honest = claim(&dir, "honest", None);
    let h = output_of(&honest);
    assert_eq!(h.len(), DRAWN, "the premise: {DRAWN} drawn ids");
    let (rc, out, _) = kanonic(&["challenge", "--posts", &honest]);
    assert!(rc == 0 && out.contains("NO DIVERGENCE"), "the premise: the vehicle is an honest claim: {out}");
    let whole = format!("TOKENS MATCH: {DRAWN} drawn token(s) checked over {} pass(es); the ids end a reply", INPUT + DRAWN - 1);
    let bad: std::cell::RefCell<Vec<String>> = std::cell::RefCell::new(Vec::new());
    let expect = |what: &str, got: (i32, String, String), rc: i32, want: &str, prefix: &str| {
        let l = line(&got.1, prefix);
        if got.0 != rc || l != want {
            bad.borrow_mut().push(format!("{what}: exit {} (want {rc}), `{l}` (want `{want}`) | {}", got.0, got.2.lines().last().unwrap_or("")));
        }
    };

    // The honest posts, at the default chunk and at 1 and 3: one line.
    expect("the honest posts", kanonic(&["check-tokens", "--posts", &honest]), 0, &whole, "TOKENS");
    for c in ["1", "3"] {
        expect(&format!("the honest posts in chunks of {c}"), kanonic(&["check-tokens", "--posts", &honest, "--chunk", c]), 0, &whole, "TOKENS");
    }

    // A substituted id at output place 2 (position 6, drawn by pass 5): the posted id, and the honest claim's as drawn.
    let token = claim(&dir, "token", Some("token:6"));
    let t = output_of(&token);
    assert!(t[..2] == h[..2] && t[2] != h[2], "the premise: the seeded claim's ids differ first at place 2");
    expect("a substituted id in the posts", kanonic(&["check-tokens", "--posts", &token]), 1, &mismatch_line(2, t[2], h[2]), "TOKEN MISMATCH");
    let (rc, out, _) = kanonic(&["challenge", "--posts", &token]);
    if rc != 1 || !out.contains("DIVERGENCE Token { trench: 2, pass: 5") {
        bad.borrow_mut().push(format!("the replay names another pass than the check: exit {rc}, {}", line(&out, "DIVERGENCE")));
    }

    // THE LIMIT: a garbage state root under right ids is a match for the check and a divergence for the replay.
    let garbage = claim(&dir, "garbage", Some("garbage-root:8"));
    assert_eq!(output_of(&garbage), h, "the premise: the garbage-root claim's ids are the honest ones");
    expect("right ids under a wrong root", kanonic(&["check-tokens", "--posts", &garbage]), 0, &whole, "TOKENS");
    let (rc, out, _) = kanonic(&["challenge", "--posts", &garbage]);
    if rc != 1 || !out.contains("DIVERGENCE Ops { trench: 2") {
        bad.borrow_mut().push(format!("the premise of the limit: the replay does not report the wrong root: exit {rc}, {}", line(&out, "DIVERGENCE")));
    }

    // A published prefix: the last post not there yet. 5 ids over 8 passes, and the line says the reply has not ended.
    let partial = format!("{dir}/partial");
    std::fs::create_dir_all(root().join(&partial)).expect("a directory");
    for f in ["post-0.bin", "post-1.bin", "post-2.bin"] {
        std::fs::copy(root().join(&honest).join(f), root().join(&partial).join(f)).expect("copy a post");
    }
    expect("a published prefix", kanonic(&["check-tokens", "--posts", &partial]), 0, "TOKENS MATCH: 5 drawn token(s) checked over 8 pass(es); the reply has not ended", "TOKENS");
    let (rc, _, err) = kanonic(&["challenge", "--posts", &partial]);
    if rc != 2 || !err.contains("INCOMPLETE POSTS") {
        bad.borrow_mut().push(format!("the premise: the replay refuses the prefix: exit {rc}, {err}"));
    }

    // The ids as a LIST, against the request alone (a directory with post 0 and no trench post).
    let only = request_only(&dir, &honest);
    let run = |what: &str, ids: &[usize], extra: &[&str], rc: i32, want: &str, prefix: &str| {
        let file = list(&dir, &what.replace(' ', "-"), ids);
        let mut args = vec!["check-tokens", "--posts", &only, "--output-tokens", &file];
        args.extend_from_slice(extra);
        expect(what, kanonic(&args), rc, want, prefix);
    };
    run("the honest list", &h, &[], 0, &whole, "TOKENS");
    // One id altered: the first place, a middle one, the last (whose pass is the last one run).
    for place in [0, 3, DRAWN - 1] {
        let mut ids = h.clone();
        ids[place] = another(h[place], stop, vocab);
        run(&format!("place {place} altered"), &ids, &[], 1, &mismatch_line(place, ids[place], h[place]), "TOKEN MISMATCH");
    }
    // In chunks of 3 the passes are [0,1,2] [3,4,5] [6,7,8] [9,10]: place 2 is drawn by pass 5, a chunk's LAST pass,
    // and place 3 by pass 6, a chunk's FIRST. In chunks of 1 every pass is both.
    for (place, c) in [(2, "3"), (3, "3"), (2, "1"), (3, "1")] {
        let mut ids = h.clone();
        ids[place] = another(h[place], stop, vocab);
        run(&format!("place {place} altered in chunks of {c}"), &ids, &["--chunk", c], 1, &mismatch_line(place, ids[place], h[place]), "TOKEN MISMATCH");
    }
    // Two altered ids: the FIRST is the one reported.
    let mut two = h.clone();
    two[2] = another(h[2], stop, vocab);
    two[5] = another(h[5], stop, vocab);
    run("places 2 and 5 altered", &two, &[], 1, &mismatch_line(2, two[2], h[2]), "TOKEN MISMATCH");
    // Prefixes of the list: any length is checked, and none of them ends a reply.
    run("a prefix of 1", &h[..1], &[], 0, &format!("TOKENS MATCH: 1 drawn token(s) checked over {INPUT} pass(es); the reply has not ended"), "TOKENS");
    run("a prefix of 5", &h[..5], &[], 0, "TOKENS MATCH: 5 drawn token(s) checked over 8 pass(es); the reply has not ended", "TOKENS");

    // With a list, no trench post is read: a directory whose post 1 is junk answers the list, and refuses as posts.
    let junk = format!("{dir}/request-and-junk");
    std::fs::create_dir_all(root().join(&junk)).expect("a directory");
    std::fs::copy(root().join(&honest).join("post-0.bin"), root().join(&junk).join("post-0.bin")).expect("copy post 0");
    std::fs::write(root().join(&junk).join("post-1.bin"), b"junk").expect("a junk post");
    let file = list(&dir, "beside-junk", &h);
    expect("a list beside a junk post", kanonic(&["check-tokens", "--posts", &junk, "--output-tokens", &file]), 0, &whole, "TOKENS");
    let (rc, _, err) = kanonic(&["check-tokens", "--posts", &junk]);
    if rc != 2 || !err.contains("MALFORMED POSTS") {
        bad.borrow_mut().push(format!("the junk post is not refused when the posts are the output: exit {rc}, {err}"));
    }
    let bad = bad.into_inner();
    assert!(bad.is_empty(), "{} case(s) failed:\n{}", bad.len(), bad.join("\n"));
}

/// What cannot be checked is refused (exit 2), and nothing is called a match: no id, an id the vocabulary does not
/// hold, more ids than the request allows, an id after the stop token, a file that is not a token file, a decision
/// claim, a chunk outside its bounds, an unknown flag, and a device that is asked for wrongly. A device that does not
/// open is this machine failing (exit 3), with no match either.
#[test]
fn what_cannot_be_checked_is_refused() {
    let dir = fresh("refusals");
    let (stop, vocab) = stop_and_vocab();
    let honest = claim(&dir, "honest", None);
    let h = output_of(&honest);
    let only = request_only(&dir, &honest);
    let bad: std::cell::RefCell<Vec<String>> = std::cell::RefCell::new(Vec::new());
    let refused = |what: &str, got: (i32, String, String), needle: &str| {
        let verdict = got.1.lines().any(|l| l.starts_with("TOKENS") || l.starts_with("TOKEN MISMATCH") || l.contains("DIVERGENCE"));
        if got.0 != 2 || !got.2.contains(needle) || verdict {
            bad.borrow_mut().push(format!("{what}: exit {} (want 2), a verdict printed: {verdict}, stderr lacks `{needle}`: {}", got.0, got.2.lines().last().unwrap_or("")));
        }
    };
    let with = |name: &str, ids: &[usize]| -> (i32, String, String) {
        let file = list(&dir, name, ids);
        kanonic(&["check-tokens", "--posts", &only, "--output-tokens", &file])
    };
    refused("the empty list", with("empty", &[]), "no output token");
    refused("the request alone, as posts", kanonic(&["check-tokens", "--posts", &only]), "no output token");
    refused("an id outside the vocabulary", with("vocab", &[h[0], vocab]), &format!("output token 1 (counted from 0) is {vocab}, outside the vocabulary"));
    let mut nine = h.clone();
    nine.push(h[0]);
    refused("one id more than the request allows", with("nine", &nine), &format!("{} output tokens, and the request allows {DRAWN}", DRAWN + 1));
    refused("an id after the stop token", with("after-stop", &[h[0], stop, h[2]]), "output token 1 (counted from 0) is the stop token and more follow it");
    for (name, body, needle) in [("not-json", "ids: 1, 2", "not JSON"), ("no-ids", "[1, 2]", "no `ids` array"), ("not-an-id", "{\"ids\": [1, -2]}", "is not a token id")] {
        let path = format!("{dir}/{name}.json");
        std::fs::write(root().join(&path), body).expect("write a file");
        refused(&format!("a token file that is {name}"), kanonic(&["check-tokens", "--posts", &only, "--output-tokens", &path]), needle);
    }
    refused("a token file that is not there", kanonic(&["check-tokens", "--posts", &only, "--output-tokens", &format!("{dir}/none.json")]), "--output-tokens");
    // A decision claim posts a score, not tokens.
    let decision = format!("{dir}/decision");
    let (rc, out, err) = kanonic(&["claim", "--options", "7,11", "--prompt", "6", "--state-commit-interval", "3", "--temp", "1.0", "--posts", &decision]);
    assert_eq!(rc, 0, "the premise: a decision claim is published: {out}{err}");
    refused("a decision claim's posts", kanonic(&["check-tokens", "--posts", &decision]), "post 0 is a decision request");
    for c in ["0", "2049", "x"] {
        refused(&format!("--chunk {c}"), kanonic(&["check-tokens", "--posts", &honest, "--chunk", c]), &format!("--chunk `{c}` is not a number of passes from 1 to 2048"));
    }
    refused("an unknown flag", kanonic(&["check-tokens", "--posts", &honest, "--bogus", "1"]), "unknown flag --bogus");
    refused("no posts", kanonic(&["check-tokens"]), "usage: kanonic check-tokens");
    // A device: asked for wrongly, or not opening. Both commands stop; neither finishes on the CPU.
    for tool in ["check-tokens", "challenge"] {
        refused(&format!("{tool}: a PTX with no test vectors"), kanonic(&[tool, "--posts", &honest, "--gpu", "out/check-tokens-none.ptx"]), "needs --gpu-test-vectors DIR");
        refused(&format!("{tool}: test vectors with the host device"), kanonic(&[tool, "--posts", &honest, "--gpu", "host", "--gpu-test-vectors", "out/check-tokens-none"]), "goes with --gpu <ptx>");
        refused(&format!("{tool}: test vectors with no device"), kanonic(&[tool, "--posts", &honest, "--gpu-test-vectors", "out/check-tokens-none"]), "goes with --gpu <ptx>");
        // The flag given is the flag read: the refusal is the PTX's, not "the flag is missing", and there is no verdict.
        let got = kanonic(&[tool, "--posts", &honest, "--gpu", "out/check-tokens-none.ptx", "--gpu-test-vectors", "out/check-tokens-none"]);
        if got.2.contains("needs --gpu-test-vectors") {
            bad.borrow_mut().push(format!("{tool}: --gpu-test-vectors was given and not read: {}", got.2));
        }
        let verdict = got.1.lines().any(|l| l.starts_with("TOKENS") || l.starts_with("TOKEN MISMATCH") || l.contains("DIVERGENCE"));
        if got.0 != 3 || !got.2.contains("--gpu: out/check-tokens-none.ptx: ") || verdict {
            bad.borrow_mut().push(format!("{tool}: a card that does not open: exit {} (want 3), a verdict printed: {verdict}: {}", got.0, got.2.lines().last().unwrap_or("")));
        }
    }
    // The stated limit: the game played in one process takes no device.
    refused("dispute --gpu", kanonic(&["dispute", "--posts", &honest, "--gpu", "host"]), "unknown flag --gpu");
    let bad = bad.into_inner();
    assert!(bad.is_empty(), "{} case(s) failed:\n{}", bad.len(), bad.join("\n"));
}

/// The numbers of a `GPU <device>: ...` line, in its order (whole-layer steps first, KDA syncs last).
fn device_counts(stderr: &str) -> Option<Vec<u64>> {
    let l = stderr.lines().find(|l| l.starts_with("GPU host"))?;
    let after = l.split_once(": ")?.1;
    Some(after.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty()).map(|s| s.parse().expect("a count")).collect())
}

/// On the host device (the engine's bookkeeping on this CPU) the check and the replay print the CPU's verdicts, and
/// the device did the work: the check runs one pass fewer than the replay, and the replay brings the device's KDA
/// states back before it hashes a state (it panicked there before it did).
#[test]
fn the_host_device_runs_the_check_and_the_replay_to_the_cpus_verdicts() {
    let dir = fresh("device");
    let honest = claim(&dir, "honest", None);
    let token = claim(&dir, "token", Some("token:6"));
    let garbage = claim(&dir, "garbage", Some("garbage-root:8"));
    let bad: std::cell::RefCell<Vec<String>> = std::cell::RefCell::new(Vec::new());
    let mut steps = std::collections::BTreeMap::new();
    for (tool, posts, prefix, want_rc) in [
        ("check-tokens", &honest, "TOKENS", 0),
        ("check-tokens", &token, "TOKEN MISMATCH", 1),
        ("challenge", &honest, "NO DIVERGENCE", 0),
        ("challenge", &token, "DIVERGENCE", 1),
        ("challenge", &garbage, "DIVERGENCE", 1),
    ] {
        let cpu = kanonic(&[tool, "--posts", posts]);
        let dev = kanonic(&[tool, "--posts", posts, "--gpu", "host"]);
        let (a, b) = (line(&cpu.1, prefix), line(&dev.1, prefix));
        if cpu.0 != want_rc || dev.0 != want_rc || a != b || !a.starts_with(prefix) {
            bad.borrow_mut().push(format!("{tool} {posts}: CPU exit {} `{a}`, host device exit {} `{b}` (want exit {want_rc}, one line) | {}", cpu.0, dev.0, dev.2.lines().last().unwrap_or("")));
        }
        if cpu.2.contains("GPU ") {
            bad.borrow_mut().push(format!("{tool} {posts}: the CPU run prints a device line"));
        }
        match device_counts(&dev.2) {
            Some(c) if c.len() == 9 && c[0] > 0 && c[5] > 0 && c[6] > 0 && c[7] == 0 => {
                if tool == "challenge" && c[8] == 0 {
                    bad.borrow_mut().push(format!("{tool} {posts}: the replay on a device counted no KDA sync: {c:?}"));
                }
                steps.insert((tool, posts.clone()), c[0]);
            }
            other => bad.borrow_mut().push(format!("{tool} {posts}: the device line shows no work, or declined some: {other:?}")),
        }
    }
    // The check does not run the last id's own pass: 11 passes to the replay's 12, on the same layers.
    if let (Some(&c), Some(&r)) = (steps.get(&("check-tokens", honest.clone())), steps.get(&("challenge", honest.clone()))) {
        if c * (INPUT + DRAWN) as u64 != r * (INPUT + DRAWN - 1) as u64 {
            bad.borrow_mut().push(format!("whole-layer steps: the check {c}, the replay {r}: not {} passes to {}", INPUT + DRAWN - 1, INPUT + DRAWN));
        }
    }
    // A decision claim's replay on the device: its own loop, its own sync.
    let decision = format!("{dir}/decision");
    let (rc, out, err) = kanonic(&["claim", "--options", "7,11", "--prompt", "6", "--state-commit-interval", "3", "--temp", "1.0", "--posts", &decision]);
    assert_eq!(rc, 0, "the premise: a decision claim is published: {out}{err}");
    let cpu = kanonic(&["challenge", "--posts", &decision]);
    let dev = kanonic(&["challenge", "--posts", &decision, "--gpu", "host"]);
    let (a, b) = (line(&cpu.1, "NO DIVERGENCE"), line(&dev.1, "NO DIVERGENCE"));
    if cpu.0 != 0 || dev.0 != 0 || a != b || device_counts(&dev.2).is_none_or(|c| c[0] == 0 || c[8] == 0) {
        bad.borrow_mut().push(format!("a decision claim's replay: CPU exit {} `{a}`, host device exit {} `{b}`, device {:?} | {}", cpu.0, dev.0, device_counts(&dev.2), dev.2.lines().last().unwrap_or("")));
    }
    let bad = bad.into_inner();
    assert!(bad.is_empty(), "{} case(s) failed:\n{}", bad.len(), bad.join("\n"));
}

/// The `GPU host` lines of a run (one a device), each line's counts.
fn every_device_counts(stderr: &str) -> Vec<Vec<u64>> {
    stderr
        .lines()
        .filter(|l| l.starts_with("GPU host"))
        .filter_map(|l| l.split_once("): ").or_else(|| l.split_once(": ")))
        .map(|(_, after)| after.split(|c: char| !c.is_ascii_digit()).filter(|s| !s.is_empty()).map(|s| s.parse().expect("a count")).collect())
        .collect()
}

/// A device line's counts show work, of any kind (a device holding one layer runs only that layer's kind: the dense
/// layer's KDA attention, an MLA layer's FFN halves and cores), and nothing declined (the eighth count).
fn did_work(c: &[u64]) -> bool {
    c.len() == 9 && c.iter().sum::<u64>() > 0 && c[7] == 0
}

/// Every file of a claim's posts directory, by name, with its bytes.
fn posts_bytes(posts: &str) -> Vec<(String, Vec<u8>)> {
    let mut v: Vec<(String, Vec<u8>)> = std::fs::read_dir(root().join(posts))
        .expect("a posts directory")
        .map(|e| {
            let e = e.expect("an entry");
            (e.file_name().to_string_lossy().into_owned(), std::fs::read(e.path()).expect("a post"))
        })
        .collect();
    v.sort();
    v
}

/// **w2 placed whole on the cards** (`--gpu-w2-placed`): a token claim on 3 host devices with w2 placed and
/// a few experts given a second placement is the CPU's posts byte for byte; the flag without `--gpu-shard N` (N of 2 or
/// more) and a LIST that is not ids are refused before anything runs.
#[test]
fn a_claim_with_w2_placed_on_the_cards_is_the_cpus() {
    let dir = fresh("w2-placed");
    let honest = claim(&dir, "honest", None);
    let (prompt, generate) = (INPUT.to_string(), DRAWN.to_string());
    let placed = format!("{dir}/placed");
    let args = ["claim", "--prompt", &prompt, "--generate", &generate, "--temp", "1.0", "--top-p", "0.9", "--state-commit-interval", "4",
                "--posts", &placed, "--gpu", "host", "--gpu-shard", "3", "--gpu-w2-placed", "0,1,2"];
    let (rc, out, err) = kanonic(&args);
    assert_eq!(rc, 0, "the claim with w2 placed is published: {out}{err}");
    assert_eq!(posts_bytes(&placed), posts_bytes(&honest), "the claim with w2 placed is not the CPU's posts");
    let slots: u64 = line(&err, "W2 PLACED: ").trim_start_matches("W2 PLACED: ").split_whitespace().next().and_then(|x| x.parse().ok()).unwrap_or(0);
    assert!(slots > 0, "the premise: the claim's w2 batches ran placed ({})", line(&err, "W2 PLACED: "));
    let refused = |extra: &[&str], want: &str| {
        let mut a = vec!["check-tokens", "--posts", honest.as_str(), "--gpu", "host"];
        a.extend(extra);
        let (rc, out, err) = kanonic(&a);
        assert!(rc == 2 && err.contains(want), "refused with `{want}`: exit {rc} {out}{err}");
    };
    refused(&["--gpu-w2-placed", "none"], "needs --gpu-shard N with N of 2 or more");
    refused(&["--gpu-shard", "2", "--gpu-w2-placed", "x,1"], "is neither `none` nor expert ids");
}

/// **A commit every token on the device**: at `--state-commit-interval 1` a token claim on the host
/// device is the CPU's posts byte for byte, with the KDA heads hashed where the states are at its commits
/// (`STATE LEAVES:`), the states left on the device and only the windows brought back. The commits where the rebuilt-root
/// check is due (the last one at least; every second one with `--check-every 2`, the chunked prompt's included) sync the
/// state and hash it on the host, as before.
#[test]
fn a_claim_committing_every_token_hashes_its_heads_on_the_device_and_is_the_cpus() {
    let dir = fresh("k1-device");
    let (prompt, generate) = (INPUT.to_string(), DRAWN.to_string());
    let (cpu_posts, dev_posts) = (format!("{dir}/cpu"), format!("{dir}/dev"));
    let base = |posts: &str| -> Vec<String> {
        ["claim", "--prompt", &prompt, "--generate", &generate, "--temp", "1.0", "--top-p", "0.9", "--state-commit-interval", "1", "--posts", posts]
            .iter()
            .map(|s| s.to_string())
            .collect()
    };
    let cpu_args = base(&cpu_posts);
    let (rc, out, err) = kanonic(&cpu_args.iter().map(String::as_str).collect::<Vec<_>>());
    assert_eq!(rc, 0, "the premise: the CPU's claim is published: {out}{err}");
    let mut dev_args = base(&dev_posts);
    dev_args.extend(["--gpu".to_string(), "host".to_string()]);
    let (rc, out, err) = kanonic(&dev_args.iter().map(String::as_str).collect::<Vec<_>>());
    assert_eq!(rc, 0, "the device's claim is published: {out}{err}");
    assert_eq!(posts_bytes(&dev_posts), posts_bytes(&cpu_posts), "the device's claim at K = 1 is not the CPU's posts");
    // With the rebuilt-root check every 2 positions (inside the chunked prompt too), the commits alternate: the heads
    // hashed on the device, then the state synced and checked on the host, then re-uploaded; still the CPU's posts.
    let checked = format!("{dir}/dev-check2");
    let mut check_args = base(&checked);
    check_args.extend(["--gpu".to_string(), "host".to_string(), "--check-every".to_string(), "2".to_string()]);
    let (rc2, out2, err2) = kanonic(&check_args.iter().map(String::as_str).collect::<Vec<_>>());
    assert_eq!(rc2, 0, "the device's claim checked every 2 positions is published: {out2}{err2}");
    assert_eq!(posts_bytes(&checked), posts_bytes(&cpu_posts), "the device's claim checked every 2 positions is not the CPU's posts");
    let leaves = line(&err, "STATE LEAVES: ");
    let hashed: u64 = leaves.trim_start_matches("STATE LEAVES: ").split_whitespace().next().and_then(|x| x.parse().ok()).unwrap_or(0);
    assert!(hashed > 0, "the premise: the heads were hashed on the device at the commits ({leaves} | {})", err.lines().filter(|l| l.starts_with("GPU ") || l.starts_with("MLA") || l.starts_with("CHUNKED")).collect::<Vec<_>>().join(" | "));
}

/// **The products sharded by rows over cards** (`--gpu-shard N`): on N host devices (2, 3 and 8)
/// a token claim is the CPU's posts byte for byte, and the check and the replay print the CPU's verdicts on an honest
/// claim and a seeded one. Each run reports ONE device line (the home card), with work done; the flag's edges are
/// refused (no `--gpu`, 0, together with `--gpu-devices` or with `--gpu-expert-budget-mb`). Where a product's rows are
/// computed changes no byte: every dot is the machine's integer sum.
#[test]
fn the_cards_sharded_by_rows_give_the_cpus_bytes_and_verdicts() {
    let dir = fresh("shards");
    let honest = claim(&dir, "honest", None);
    let token = claim(&dir, "token", Some("token:6"));
    let (prompt, generate) = (INPUT.to_string(), DRAWN.to_string());
    let mut bad = Vec::new();
    for n in ["2", "3", "8"] {
        let dev = ["--gpu", "host", "--gpu-shard", n];
        let sharded = format!("{dir}/honest-sharded-{n}");
        let mut args = vec!["claim", "--prompt", &prompt, "--generate", &generate, "--temp", "1.0", "--top-p", "0.9", "--state-commit-interval", "4", "--posts", &sharded];
        args.extend(dev);
        let (rc, _, err) = kanonic(&args);
        let counts = every_device_counts(&err);
        if rc != 0 || posts_bytes(&sharded) != posts_bytes(&honest) {
            bad.push(format!("N = {n}: the token claim (exit {rc}) is not the CPU's posts | {}", err.lines().last().unwrap_or("")));
        }
        if counts.len() != 1 || counts.iter().any(|c| !did_work(c)) {
            bad.push(format!("N = {n}: the claim's device lines {counts:?}: want 1 (the home card), with work and nothing declined"));
        }
        // The premise: the products ran split over the cards, the dense ones and the routed experts both.
        let sharded: Vec<u64> = line(&err, "SHARDED: ").split(|c: char| !c.is_ascii_digit()).filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect();
        if sharded.len() != 2 || sharded.iter().any(|&x| x == 0) {
            bad.push(format!("N = {n}: the claim's SHARDED line {sharded:?}: want dense products and expert batches split over the cards"));
        }
        for (tool, posts, prefix, want_rc) in [
            ("check-tokens", &honest, "TOKENS", 0),
            ("check-tokens", &token, "TOKEN MISMATCH", 1),
            ("challenge", &honest, "NO DIVERGENCE", 0),
            ("challenge", &token, "DIVERGENCE", 1),
        ] {
            let cpu = kanonic(&[tool, "--posts", posts]);
            let mut args = vec![tool, "--posts", posts.as_str()];
            args.extend(dev);
            let on = kanonic(&args);
            let (a, b) = (line(&cpu.1, prefix), line(&on.1, prefix));
            if cpu.0 != want_rc || on.0 != want_rc || a != b {
                bad.push(format!("N = {n}: {tool} {posts}: CPU exit {} `{a}`, sharded exit {} `{b}` | {}", cpu.0, on.0, on.2.lines().last().unwrap_or("")));
            }
        }
    }
    for (args, want) in [
        (vec!["check-tokens", "--posts", honest.as_str(), "--gpu-shard", "2"], "needs --gpu"),
        (vec!["check-tokens", "--posts", honest.as_str(), "--gpu", "host", "--gpu-shard", "0"], "is not a count of devices"),
        (vec!["check-tokens", "--posts", honest.as_str(), "--gpu", "host", "--gpu-shard", "2", "--gpu-devices", "2"], "split the model two ways"),
        (vec!["check-tokens", "--posts", honest.as_str(), "--gpu", "host", "--gpu-shard", "2", "--gpu-expert-budget-mb", "64"], "do not go together"),
    ] {
        let (rc, out, err) = kanonic(&args);
        if rc != 2 || !err.contains(want) {
            bad.push(format!("{args:?}: exit {rc}, want 2 and `{want}` | {out}{err}"));
        }
    }
    assert!(bad.is_empty(), "the sharded runs:\n{}", bad.join("\n"));
}

/// **The engine across several devices** (`--gpu-devices N`, split by layers): on N
/// host devices (the fixture has 8 layers: N = 2, N = 3 uneven, N = 8 one layer a device) a token claim and a decision
/// claim are the CPU's posts byte for byte; the check and the replay print the CPU's verdicts on an honest claim and a
/// seeded one; each run reports N devices and every device did work; and the flag's edges are refused (no `--gpu`, 0,
/// more devices than layers). The placement of a layer changes no byte: the device's arithmetic is the machine's.
#[test]
fn the_devices_split_by_layers_give_the_cpus_bytes_and_verdicts() {
    let dir = fresh("devices");
    let honest = claim(&dir, "honest", None);
    let token = claim(&dir, "token", Some("token:6"));
    let (prompt, generate) = (INPUT.to_string(), DRAWN.to_string());
    let decision_cpu = format!("{dir}/decision-cpu");
    let (rc, out, err) = kanonic(&["claim", "--options", "7,11", "--prompt", "6", "--state-commit-interval", "3", "--temp", "1.0", "--posts", &decision_cpu]);
    assert_eq!(rc, 0, "the premise: a decision claim is published: {out}{err}");
    let mut bad = Vec::new();
    for n in ["2", "3", "8"] {
        let want: usize = n.parse().unwrap();
        let dev = ["--gpu", "host", "--gpu-devices", n];
        // The token claim across n devices: the CPU's posts.
        let split = format!("{dir}/honest-on-{n}");
        let mut args = vec!["claim", "--prompt", &prompt, "--generate", &generate, "--temp", "1.0", "--top-p", "0.9", "--state-commit-interval", "4", "--posts", &split];
        args.extend(dev);
        let (rc, _, err) = kanonic(&args);
        let counts = every_device_counts(&err);
        if rc != 0 || posts_bytes(&split) != posts_bytes(&honest) {
            bad.push(format!("N = {n}: the token claim (exit {rc}) is not the CPU's posts | {}", err.lines().last().unwrap_or("")));
        }
        if counts.len() != want || counts.iter().any(|c| !did_work(c)) {
            bad.push(format!("N = {n}: the claim's device lines {counts:?}: want {want}, each with work and nothing declined"));
        }
        // The decision claim across n devices.
        let dsplit = format!("{dir}/decision-on-{n}");
        let mut args = vec!["claim", "--options", "7,11", "--prompt", "6", "--state-commit-interval", "3", "--temp", "1.0", "--posts", &dsplit];
        args.extend(dev);
        let (rc, _, err) = kanonic(&args);
        if rc != 0 || posts_bytes(&dsplit) != posts_bytes(&decision_cpu) {
            bad.push(format!("N = {n}: the decision claim (exit {rc}) is not the CPU's posts | {}", err.lines().last().unwrap_or("")));
        }
        // The check and the replay across n devices: the CPU's verdicts.
        for (tool, posts, prefix, want_rc) in [
            ("check-tokens", &honest, "TOKENS", 0),
            ("check-tokens", &token, "TOKEN MISMATCH", 1),
            ("challenge", &honest, "NO DIVERGENCE", 0),
            ("challenge", &token, "DIVERGENCE", 1),
        ] {
            let cpu = kanonic(&[tool, "--posts", posts]);
            let mut args = vec![tool, "--posts", posts.as_str()];
            args.extend(dev);
            let on = kanonic(&args);
            let (a, b) = (line(&cpu.1, prefix), line(&on.1, prefix));
            let counts = every_device_counts(&on.2);
            if cpu.0 != want_rc || on.0 != want_rc || a != b || counts.len() != want || counts.iter().any(|c| !did_work(c)) {
                bad.push(format!("N = {n}: {tool} {posts}: CPU exit {} `{a}`, devices exit {} `{b}`, device lines {counts:?} | {}", cpu.0, on.0, on.2.lines().last().unwrap_or("")));
            }
        }
    }
    // The KDA heads and their norm as SEPARATE calls (the whole-layer step and the whole KDA attention off): the norm
    // reads the heads' outputs on the device that computed them, and the posts are still the CPU's.
    let ops = format!("{dir}/honest-on-3-ops");
    let mut args = vec!["claim", "--prompt", &prompt, "--generate", &generate, "--temp", "1.0", "--top-p", "0.9", "--state-commit-interval", "4", "--posts", &ops];
    args.extend(["--gpu", "host", "--gpu-devices", "3", "--gpu-off", "layer,katt"]);
    let (rc, _, err) = kanonic(&args);
    let counts = every_device_counts(&err);
    if rc != 0 || posts_bytes(&ops) != posts_bytes(&honest) {
        bad.push(format!("N = 3, layer and katt off: the token claim (exit {rc}) is not the CPU's posts | {}", err.lines().last().unwrap_or("")));
    }
    if counts.len() != 3 || counts.iter().any(|c| !did_work(c) || c[0] != 0 || c[2] != 0) {
        bad.push(format!("N = 3, layer and katt off: device lines {counts:?}: want 3, each with work, no whole-layer step, no whole KDA attention"));
    }
    // The edges: the flag needs --gpu; a count is 1 or more; no more devices than layers.
    for (args, want) in [
        (vec!["check-tokens", "--posts", honest.as_str(), "--gpu-devices", "2"], "needs --gpu"),
        (vec!["check-tokens", "--posts", honest.as_str(), "--gpu", "host", "--gpu-devices", "0"], "is not a count of devices"),
        (vec!["check-tokens", "--posts", honest.as_str(), "--gpu", "host", "--gpu-devices", "9"], "the model has 8 layers"),
    ] {
        let (rc, out, err) = kanonic(&args);
        if rc != 2 || !err.contains(want) {
            bad.push(format!("{args:?}: exit {rc}, want 2 and `{want}` | {out}{err}"));
        }
    }
    assert!(bad.is_empty(), "{} case(s) failed:\n{}", bad.len(), bad.join("\n"));
}

/// A run says where its time went: with `--section-times 1`, `claim`, `check-tokens` and `challenge` each print the
/// machine's sections (`TIMING layer ...` among them), and with a device the memory it was given; without the flag, no
/// section; on the CPU, no device line. The verdicts do not change with the flag. (The per-kernel `KTIME` lines need
/// a card's timer: the host device has none.)
#[test]
fn a_run_says_where_its_time_went() {
    let dir = fresh("timing");
    let honest = claim(&dir, "honest", None);
    let run = |args: &[&str], timing: bool| -> (i32, String, String) {
        let mut c = Command::new(common::bin_path(args));
        let mut v: Vec<&str> = args.to_vec();
        if timing {
            v.extend(["--section-times", "1"]);
        }
        c.args(common::explicit(&v)).current_dir(root());
        let out = c.output().expect("run kanonic");
        (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    let timed_posts = format!("{dir}/timed");
    let plain_posts = format!("{dir}/plain");
    let claim_args = |posts: &str| -> Vec<String> {
        ["claim", "--prompt", "4", "--generate", "8", "--temp", "1.0", "--top-p", "0.9", "--state-commit-interval", "4", "--gpu", "host", "--posts", posts]
            .iter()
            .map(|s| s.to_string())
            .collect()
    };
    let as_str = |v: &[String]| -> Vec<String> { v.to_vec() };
    let ca_t = as_str(&claim_args(&timed_posts));
    let ca_p = as_str(&claim_args(&plain_posts));
    let cases: Vec<(&str, Vec<&str>, Vec<&str>, &str)> = vec![
        ("claim", ca_t.iter().map(String::as_str).collect(), ca_p.iter().map(String::as_str).collect(), "claim:"),
        ("check-tokens", vec!["check-tokens", "--posts", &honest, "--gpu", "host"], vec!["check-tokens", "--posts", &honest, "--gpu", "host"], "TOKENS"),
        ("challenge", vec!["challenge", "--posts", &honest, "--gpu", "host"], vec!["challenge", "--posts", &honest, "--gpu", "host"], "NO DIVERGENCE"),
    ];
    let mut bad: Vec<String> = Vec::new();
    for (what, timed, plain, verdict) in &cases {
        let t = run(timed, true);
        let p = run(plain, false);
        let sections: Vec<&str> = t.2.lines().filter(|l| l.starts_with("TIMING ")).collect();
        if t.0 != 0 || p.0 != 0 {
            bad.push(format!("{what}: exit {} timed, {} plain (want 0) | {}", t.0, p.0, t.2.lines().last().unwrap_or("")));
        }
        if !sections.iter().any(|l| l.starts_with("TIMING layer ")) {
            bad.push(format!("{what}: with --section-times 1 no `TIMING layer` line ({} TIMING lines)", sections.len()));
        }
        if p.2.lines().any(|l| l.starts_with("TIMING ")) {
            bad.push(format!("{what}: without --section-times a TIMING line is printed"));
        }
        if !t.2.lines().any(|l| l.starts_with("DEVICE MEMORY: ")) || !p.2.lines().any(|l| l.starts_with("DEVICE MEMORY: ")) {
            bad.push(format!("{what}: a run on the host device prints no `DEVICE MEMORY:` line"));
        }
        if *what == "claim" {
            // The claim's line names its own directory: its posts are what must not change.
            let posts = |d: &str| -> Vec<Vec<u8>> { (0..4).map(|j| std::fs::read(root().join(d).join(format!("post-{j}.bin"))).unwrap_or_default()).collect() };
            if posts(&timed_posts) != posts(&plain_posts) || posts(&plain_posts).iter().any(Vec::is_empty) {
                bad.push(format!("{what}: the posts change with the switch, or a post is missing"));
            }
        } else if line(&t.1, verdict) != line(&p.1, verdict) || !line(&t.1, verdict).starts_with(verdict) {
            bad.push(format!("{what}: the verdict changes with the switch: `{}` / `{}`", line(&t.1, verdict), line(&p.1, verdict)));
        }
    }
    let (rc, _, err) = run(&["check-tokens", "--posts", &honest], true);
    if rc != 0 || err.lines().any(|l| l.starts_with("DEVICE MEMORY: ")) || !err.lines().any(|l| l.starts_with("TIMING layer ")) {
        bad.push(format!("check-tokens on the CPU with --section-times 1: exit {rc}, a device line or no sections | {}", err.lines().last().unwrap_or("")));
    }
    let bad = bad;
    assert!(bad.is_empty(), "{} case(s) failed:\n{}", bad.len(), bad.join("\n"));
}

/// The Sites digest: with `--sites-digest 1` the check prints `SITES <hex>`, and the CPU, the host device
/// chunked and the host device with the chunk switched off (`--gpu-off chunk`) print the same one, which is not an
/// empty run's; without the flag, no line. The verdicts are the same.
#[test]
fn the_sites_digest_is_the_same_chunked_and_not() {
    let dir = fresh("sites");
    let honest = claim(&dir, "honest", None);
    let run = |extra: &[&str], flags: &[&str]| -> (i32, String, String) {
        let mut c = Command::new(env!("CARGO_BIN_EXE_kanonic"));
        c.args(["check-tokens", "--posts", &honest]).args(extra).args(flags).args(common::fixture_flags()).current_dir(root());
        let out = c.output().expect("run kanonic");
        (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    let digest = |r: &(i32, String, String)| r.2.lines().find(|l| l.starts_with("SITES ")).map(|l| l.to_string());
    let on = ["--sites-digest", "1"];
    let cpu = run(&[], &on);
    let chunked = run(&["--gpu", "host"], &on);
    let unchunked = run(&["--gpu", "host"], &["--sites-digest", "1", "--gpu-off", "chunk"]);
    let plain = run(&["--gpu", "host"], &[]);
    let empty = format!("SITES {}", kanonic_dispute::posts::sites_digest(&kanonic_machine::sites::Sites::new()).iter().map(|b| format!("{b:02x}")).collect::<String>());
    let mut bad = Vec::new();
    for (what, r) in [("cpu", &cpu), ("chunked", &chunked), ("unchunked", &unchunked), ("plain", &plain)] {
        if r.0 != 0 || line(&r.1, "TOKENS") != line(&cpu.1, "TOKENS") {
            bad.push(format!("{what}: exit {} `{}`", r.0, line(&r.1, "TOKENS")));
        }
    }
    match (digest(&cpu), digest(&chunked), digest(&unchunked)) {
        (Some(a), Some(b), Some(c)) if a == b && b == c && a != empty => {}
        other => bad.push(format!("the digests: {other:?} (an empty run's {empty})")),
    }
    if digest(&plain).is_some() {
        bad.push("a SITES line without the switch".into());
    }
    for what in ["CHUNKED LAYER STEPS:", "CHUNKED FFN HALVES:"] {
        if !chunked.2.contains(what) || unchunked.2.contains(what) {
            bad.push(format!("`{what}` taken chunked and not unchunked: {:?} / {:?}", chunked.2.lines().find(|l| l.starts_with(what)), unchunked.2.lines().find(|l| l.starts_with(what))));
        }
    }
    assert!(bad.is_empty(), "{} case(s) failed:\n{}", bad.len(), bad.join("\n"));
}

/// The check's draws run in parallel across a chunk's passes and are compared in pass order. A chunk of one
/// pass draws one at a time (the serial order); on the honest claim every chunk size prints the same verdict and the
/// same Sites digest as that, on the CPU and on the host device.
#[test]
fn the_parallel_draws_are_the_serial_ones() {
    let dir = fresh("parallel");
    let honest = claim(&dir, "honest", None);
    let run = |extra: &[&str]| -> (i32, String, String) {
        let mut c = Command::new(env!("CARGO_BIN_EXE_kanonic"));
        c.args(["check-tokens", "--posts", &honest, "--sites-digest", "1"]).args(extra).args(common::fixture_flags()).current_dir(root());
        let out = c.output().expect("run kanonic");
        (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    let digest = |r: &(i32, String, String)| r.2.lines().find(|l| l.starts_with("SITES ")).map(|l| l.to_string());
    let serial = run(&["--chunk", "1"]);
    assert_eq!(serial.0, 0, "the premise: the honest check passes one pass a chunk: {}", serial.2);
    let mut bad = Vec::new();
    for extra in [&["--chunk", "2"][..], &["--chunk", "5"], &["--chunk", "64"], &["--gpu", "host"], &["--gpu", "host", "--chunk", "3"]] {
        let r = run(extra);
        if r.0 != 0 || line(&r.1, "TOKENS") != line(&serial.1, "TOKENS") || digest(&r) != digest(&serial) || digest(&r).is_none() {
            bad.push(format!("{extra:?}: exit {} `{}` {:?} against the serial `{}` {:?}", r.0, line(&r.1, "TOKENS"), digest(&r), line(&serial.1, "TOKENS"), digest(&serial)));
        }
    }
    assert!(bad.is_empty(), "{} case(s) failed:\n{}", bad.len(), bad.join("\n"));
}
