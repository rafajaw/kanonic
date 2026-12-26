//! The request and the stop rule through the binary, on the posts: what a verifier refuses BY NAME before any replay,
//! and the client's own check that post 0 is its request. Each seeded claim is posted by the operator
//! (`kanonic claim --posts`), and `kanonic challenge --posts` reads it out of process. Run from the repository root,
//! like every binary here.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

const NONCE_A: &str = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
const NONCE_B: &str = "ffeeddccbbaa99887766554433221100ffeeddccbbaa99887766554433221100";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the repository root")
}

fn kanonic(args: &[&str]) -> (i32, String) {
    common::both_ways(args, &run_once)
}

fn run_once(args: &[&str]) -> (i32, String) {
    let out = Command::new(common::bin_path(args)).args(common::explicit(args)).current_dir(root()).output().expect("run kanonic");
    (out.status.code().unwrap_or(-1), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

/// [`kanonic`] with environment variables (the fixture witness).
fn run_env(args: &[&str], env: &[(&str, &str)]) -> (i32, String) {
    let mut cmd = Command::new(common::bin_path(args));
    cmd.args(common::explicit(args)).current_dir(root());
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("run kanonic");
    (out.status.code().unwrap_or(-1), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

/// A directory claimed EXCLUSIVELY for this test (`create_dir` fails if it exists), under the system temp dir: a test
/// removes only what it created, never a fixed path a previous run (or another invocation) may own.
fn fresh_dir(tag: &str) -> PathBuf {
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).expect("a clock").as_nanos();
    let dir = std::env::temp_dir().join(format!("kanonic-test-{}-{stamp}-{tag}", std::process::id()));
    std::fs::create_dir(&dir).expect("a fresh temp dir");
    dir
}

/// The operator posts a claim into `root_dir/<name>` (each test's OWN fresh directory); the challenger's exit code and
/// output on those posts.
fn posted(root_dir: &Path, name: &str, claim: &[&str], challenge: &[&str]) -> (String, i32, String) {
    let dir = root_dir.join(name);
    let dir_s = dir.to_str().expect("utf-8");
    let mut args = vec!["claim"];
    args.extend(claim);
    args.extend(["--posts", dir_s]);
    let (rc, operator) = kanonic(&args);
    assert_eq!(rc, 0, "{name}: the operator posts the claim: {operator}");
    let mut args = vec!["challenge", "--posts", dir_s];
    args.extend(challenge);
    let (rc, log) = kanonic(&args);
    (operator, rc, log)
}

#[test]
fn malformed_requests_and_replies_are_refused_by_name() {
    kanonic_dispute::honest::ensure_fixture();
    let dir = fresh_dir("requests");
    let generate: [&str; 8] = ["--prompt", "4", "--generate", "4", "--temp", "1.0", "--top-p", "0.9"];

    // A media token in the PROMPT: the request is refused before anything is replayed. The operator's own line shows
    // the seed placed it.
    let (operator, rc, log) = posted(&dir, "media", &["--prompt", "4", "--seed-fraud", "media:1"], &[]);
    assert!(operator.contains("SEED media:1: prompt token 1 is now 163605"), "the seed placed <|media_pad|>: {operator}");
    assert!(operator.contains("SEEDED media: the posted request is malformed by design: MediaToken { position: 1, id: 163605 }"), "the operator's own check names it: {operator}");
    assert!(rc == 2 && log.contains("post 0 (the request) is refused: MediaToken { position: 1, id: 163605 }"), "a media token in the prompt: {log}");

    // A TRUNCATED reply: the request binds max_output_tokens 6, four ids are posted and no stop token. Pass 7 owes a
    // draw (two are left), and its post carries none.
    let (operator, rc, log) = posted(&dir, "truncated", &[&generate[..], &["--seed-fraud", "truncate:2"][..]].concat(), &[]);
    assert!(rc == 2 && log.contains("post 8 is refused: Count { index: 8, want: 1, got: 0 }"), "a truncated reply: {log}");
    assert!(operator.contains("SEEDED truncate: the posted reply is malformed by design: Count { index: 8, want: 1, got: 0 }"), "the operator's own check names it: {operator}");
    // An EMPTY reply to a request that asked for tokens: the last prompt pass owes the first draw.
    let (_, rc, log) = posted(&dir, "empty", &["--prompt", "4", "--generate", "0", "--temp", "1.0", "--top-p", "0.9", "--seed-fraud", "truncate:2"], &[]);
    assert!(rc == 2 && log.contains("post 4 is refused: Count { index: 4, want: 1, got: 0 }"), "an empty reply: {log}");
    // An OVERRUN: the stop token, then one more id. One pass a trench: the id arrives after the end. Four passes a
    // trench: it follows the stop token inside one post.
    let (operator, rc, log) = posted(&dir, "overrun", &[&generate[..], &["--seed-fraud", "overrun:1"][..]].concat(), &[]);
    assert!(rc == 2 && log.contains("post 7 is refused: Count { index: 7, want: 0, got: 1 }"), "an id after the end: {log}");
    assert!(operator.contains("SEEDED overrun: the posted reply is malformed by design: Count { index: 7, want: 0, got: 1 }"), "the operator's own check names it: {operator}");
    let (_, rc, log) = posted(&dir, "overrun-k4", &[&generate[..], &["--seed-fraud", "overrun:1", "--state-commit-interval", "4"][..]].concat(), &[]);
    assert!(rc == 2 && log.contains("post 2 is refused: AfterStop { index: 2 }"), "an id after the stop token: {log}");
    // The honest reply, for contrast: accepted, complete, and it replays.
    let (_, rc, log) = posted(&dir, "honest", &generate, &[]);
    assert!(rc == 0 && log.contains("complete") && log.contains("NO DIVERGENCE"), "the honest reply: {log}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_client_checks_that_post_0_is_its_request() {
    kanonic_dispute::honest::ensure_fixture();
    let dir = fresh_dir("client");
    let served = |nonce: &'static str| -> Vec<&'static str> { vec!["--prompt", "4", "--generate", "4", "--max-output-tokens", "4", "--temp", "1.0", "--top-p", "0.9", "--nonce", nonce] };
    // The operator serves the request's nonce: another nonce is another request, another sampler seed, other posts.
    let (_, rc, log) = posted(&dir, "a", &served(NONCE_A), &[]);
    assert!(rc == 0 && log.contains("request: not checked"), "a third party replays without the client's record: {log}");
    let (_, rc, _) = posted(&dir, "b", &served(NONCE_B), &[]);
    assert_eq!(rc, 0, "the posts for nonce B replay");
    let post0 = |n: &str| std::fs::read(dir.join(n).join("post-0.bin")).expect("post 0");
    assert_ne!(post0("a"), post0("b"), "the nonce is a field of the request");
    // The client's record of its own request, in the request's exact encodings (τ = 1 → 4096; p = 0.9 → 58982). The
    // start defaults to the checker's own spec, weights and empty state.
    let toks: Vec<u64> = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(root().join("spec/tokens1000.json")).expect("the token stream")).expect("json")["ids"]
        .as_array()
        .expect("ids")
        .iter()
        .map(|v| v.as_u64().expect("a token id"))
        .collect();
    let base = serde_json::json!({
        "input_tokens": &toks[..4], "client_nonce": NONCE_A, "temperature_q12": 4096, "top_p_q16": 58982,
        "max_output_tokens": 4, "state_commit_interval": 1,
    });
    let write = |name: &str, v: &serde_json::Value| -> String {
        let p = dir.join(format!("request-{name}.json"));
        std::fs::write(&p, v.to_string()).expect("a request file");
        p.to_str().expect("utf-8").to_string()
    };
    let ok = write("ok", &base);
    let posts = dir.join("a");
    let posts = posts.to_str().expect("utf-8");
    let (rc, log) = kanonic(&["challenge", "--posts", posts, "--expect-request", &ok]);
    assert!(rc == 0 && log.contains("request: post 0 is the client's request") && log.contains("NO DIVERGENCE"), "the client's own record: {log}");
    let mut bumped = toks[..3].to_vec();
    bumped.push(toks[3] + 1);
    for (name, field, val) in [
        ("temp", "temperature_q12", serde_json::json!(0)),
        ("topp", "top_p_q16", serde_json::json!(65536)),
        ("max", "max_output_tokens", serde_json::json!(5)),
        ("cadence", "state_commit_interval", serde_json::json!(4)),
        ("prompt", "input_tokens", serde_json::json!(bumped)),
        ("nonce", "client_nonce", serde_json::json!(NONCE_B)),
    ] {
        let mut r = base.clone();
        r[field] = val;
        let (rc, log) = kanonic(&["challenge", "--posts", posts, "--expect-request", &write(name, &r)]);
        assert!(rc == 2 && log.contains(&format!("FOREIGN POSTS: post 0 answers another request: its {field} is not the client's")), "a {name} mismatch: {log}");
    }
    // A record that is not a request is refused as such, never read as a match.
    let (rc, log) = kanonic(&["challenge", "--posts", posts, "--expect-request", &write("broken", &serde_json::json!({"input_tokens": "none"}))]);
    assert!(rc == 2 && log.contains("--expect-request"), "a broken record: {log}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The wire's prompt bound is refused BEFORE the model, the token file and any output: with an
/// explicit length (`--prompt`, `--positions`) the refusal must not need a readable token stream or a loaded model, and
/// it names the wire's own constant. Both publication paths are covered (the token claim's two modes and the decision
/// claim). The codec guard cannot establish this ordering; this one does it by giving the run no token file at all.
#[test]
fn a_prompt_above_the_wire_bound_is_refused_before_the_model_or_the_token_file() {
    let over = (kanonic_dispute::wire::MAX_CLAIM_POSITIONS + 1).to_string();
    let max = kanonic_dispute::wire::MAX_CLAIM_POSITIONS.to_string();
    for mode in ["--prompt", "--positions"] {
        let (rc, log) = kanonic(&["claim", mode, &over, "--tokens", "/nonexistent/tokens.json"]);
        assert_eq!(rc, 2, "{mode} above the wire bound is refused: {log}");
        assert!(log.contains("REFUSED: the prompt is") && log.contains(&max), "{mode}: the refusal names the wire bound: {log}");
        assert!(!log.contains("prompt tokens from"), "{mode}: nothing read the token file: {log}");
    }
    let (rc, log) = kanonic(&["claim", "--options", "1,2", "--prompt", &over, "--tokens", "/nonexistent/tokens.json"]);
    assert_eq!(rc, 2, "the decision claim's prompt above the wire bound is refused: {log}");
    assert!(log.contains("REFUSED: the prompt is") && log.contains(&max), "decision: the refusal names the wire bound: {log}");
    assert!(!log.contains("prompt tokens from"), "decision: nothing read the token file: {log}");
}

/// The explicit prompt count is refused BEFORE the machine flags are read: exit 2 and
/// the NUMERIC bound, with a token file and a model that do not exist (a run that read them first would stop on them).
/// No command prepares a fixture, so there is no preparation to witness; a decision claim is covered too.
#[test]
fn an_oversized_prompt_is_refused_before_fixture_preparation() {
    let over = (kanonic_dispute::wire::MAX_CLAIM_POSITIONS + 1).to_string();
    let max = kanonic_dispute::wire::MAX_CLAIM_POSITIONS.to_string();
    for args in [
        vec!["claim", "--prompt", over.as_str(), "--tokens", "/nonexistent/tokens.json"],
        vec!["claim", "--prompt", over.as_str(), "--model", "/nonexistent", "--commitment", "/nonexistent", "--model-root", "0000000000000000000000000000000000000000000000000000000000000000"],
        vec!["claim", "--options", "1,2", "--prompt", over.as_str()],
    ] {
        let (rc, log) = run_env(&args, &[]);
        assert_eq!(rc, 2, "{args:?}: the refusal precedes the machine: {log}");
        assert!(log.contains("REFUSED: the prompt is") && log.contains(&max), "{args:?}: names the numeric bound: {log}");
        assert!(!log.contains("--commitment /nonexistent") && !log.contains("kanonic claim: missing --"), "{args:?}: the bound check answers before the machine flags are read: {log}");
    }
}

/// **Decision mode reads a fixed list of flags; every other one is refused as a class**. These
/// were accepted and ignored. Each is refused with exit 2 before any fixture preparation, and a flag the mode DOES
/// read (`--nonce`) passes the allowlist, so the refusal is the list's and not the mode's.
#[test]
fn decision_mode_refuses_every_flag_it_does_not_read() {
    for (flag, value) in [
        ("check-every", "4"),
        ("snapshot-every", "1"),
        ("save-final-state", "/nonexistent/s.bin"),
        ("seed-fraud", "x"),
        ("snapshots-dir", "/nonexistent/states"),
        ("timing", "/nonexistent/t.json"),
    ] {
        let f = format!("--{flag}");
        let (rc, log) = run_env(&["claim", "--options", "1,2", "--prompt", "7", &f, value, "--tokens", "/nonexistent/tokens.json"], &[]);
        assert_eq!(rc, 2, "{f}: refused: {log}");
        assert!(log.contains(&format!("unknown flag {f}")), "{f}: by the allowlist: {log}");
    }
    let (_, log) = run_env(&["claim", "--options", "1,2", "--prompt", "7", "--nonce", "00", "--tokens", "/nonexistent/tokens.json"], &[]);
    assert!(!log.contains("unknown flag"), "--nonce is read by the decision claim: {log}");
    // A decision claim keeps its trenches as a token claim does (its defender reveals them).
    let (_, log) = run_env(&["claim", "--options", "1,2", "--prompt", "7", "--trenches-dir", "/nonexistent/trenches", "--tokens", "/nonexistent/tokens.json"], &[]);
    assert!(!log.contains("unknown flag"), "--trenches-dir is read by the decision claim: {log}");
    // A decision claim runs on a device.
    let (_, log) = run_env(&["claim", "--options", "1,2", "--prompt", "7", "--gpu", "host", "--gpu-off", "chunk", "--tokens", "/nonexistent/tokens.json"], &[]);
    assert!(!log.contains("unknown flag"), "--gpu and the device flags are read by the decision claim: {log}");
}

/// The length, generation and sampler flags are MODE-SPECIFIC (never accepted and ignored, `--temp`/`--top-p`
/// included), and the pass counter's TWO boundaries are checked BEFORE the machine paths:
/// each mode refuses what it cannot honour BY NAME; an overflowing sum and its +1 slot refuse with the fixture witness
/// silent and no posts directory created; a small plan runs in a fresh dir and publishes post 0.
#[test]
fn the_length_flags_are_mode_specific_and_the_pass_counter_is_checked() {
    for (args, what) in [
        (vec!["claim", "--options", "1,2", "--positions", "7", "--tokens", "/nonexistent/tokens.json"], "--positions is the token claim's"),
        (vec!["claim", "--options", "1,2", "--prompt", "7", "--generate", "1", "--tokens", "/nonexistent/tokens.json"], "--generate belongs to the token claim's decoding mode"),
        (vec!["claim", "--prompt", "4", "--positions", "4", "--tokens", "/nonexistent/tokens.json"], "--prompt and --positions are two lengths"),
        (vec!["claim", "--positions", "7", "--generate", "1", "--tokens", "/nonexistent/tokens.json"], "--generate belongs to the decoding mode"),
        (vec!["claim", "--positions", "7", "--temp", "2", "--tokens", "/nonexistent/tokens.json"], "--temp/--top-p belong to the decoding mode"),
        // The teacher-forced guard's other flag.
        (vec!["claim", "--positions", "7", "--top-p", "0.5", "--tokens", "/nonexistent/tokens.json"], "--temp/--top-p belong to the decoding mode"),
        (vec!["claim", "--options", "1,2", "--prompt", "7", "--top-p", "0.5", "--tokens", "/nonexistent/tokens.json"], "--top-p belongs to the token claim's sampler"),
        (vec!["claim", "--options", "1,2", "--prompt", "7", "--max-output-tokens", "4", "--tokens", "/nonexistent/tokens.json"], "--max-output-tokens belongs to the token claim"),
    ] {
        let (rc, log) = kanonic(&args);
        assert_eq!(rc, 2, "{what}: refused: {log}");
        assert!(log.contains(what), "{what}: by name: {log}");
    }
    let max = usize::MAX;
    for (what, generate) in [("the sum", max), ("the +1 slot", max - 1)] {
        let dir = fresh_dir("overflow");
        let posts = dir.join("posts");
        let posts_s = posts.to_str().expect("utf-8");
        let gen = generate.to_string();
        let (rc, log) = run_env(&["claim", "--prompt", "1", "--generate", &gen, "--posts", posts_s], &[]);
        assert_eq!(rc, 2, "{what}: an unrepresentable pass count is refused: {log}");
        assert!(log.contains("overflow"), "{what}: by name: {log}");
        assert!(!posts.exists(), "{what}: no posts directory is created: {log}");
        let _ = std::fs::remove_dir_all(&dir);
    }
    let dir = fresh_dir("small");
    let posts = dir.join("posts");
    let posts_s = posts.to_str().expect("utf-8");
    let (rc, log) = kanonic(&["claim", "--prompt", "1", "--generate", "1", "--posts", posts_s]);
    assert_eq!(rc, 0, "the small control still runs: {log}");
    assert!(posts.join("post-0.bin").is_file(), "the control published post 0: {log}");
    let _ = std::fs::remove_dir_all(&dir);
}
