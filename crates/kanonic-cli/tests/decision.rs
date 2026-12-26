//! The decision claim (spec §8.8) through the binary: `kanonic claim --options` posts a prompt-only claim whose last
//! post carries the score, and `kanonic challenge --posts` replays every trench and the score. A forged score is a
//! divergence at the post that carries it. Run from the repository root, like every binary here.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

const OUT: &str = "out/decision";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the repository root")
}

fn kanonic(args: &[&str]) -> (i32, String) {
    common::both_ways(args, &|args| kanonic_env(args, &[]))
}

/// The binary with every inherited `K3Q_*` switch removed, then `env` applied.
fn kanonic_env(args: &[&str], env: &[(&str, &str)]) -> (i32, String) {
    let (code, out, err) = kanonic_split(args, env);
    (code, format!("{out}{err}"))
}

/// The binary with status, stdout and stderr separate (the markers are counted on stderr, never stdout).
fn kanonic_split(args: &[&str], env: &[(&str, &str)]) -> (i32, String, String) {
    // A TESTING switch is read by `kanonic-tools` only.
    let mut cmd = Command::new(if env.is_empty() { common::bin_path(args) } else { common::TOOLS_BIN });
    cmd.args(common::explicit(args)).current_dir(root());
    for (k, _) in std::env::vars_os() {
        if k.to_str().is_some_and(|k| k.starts_with("K3Q_")) {
            cmd.env_remove(k);
        }
    }
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("run kanonic");
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

fn marker_count(log: &str, name: &str) -> usize {
    log.lines().filter(|l| *l == name).count()
}

#[test]
fn a_decision_claim_is_posted_and_a_forged_score_is_convicted() {
    kanonic_dispute::honest::ensure_fixture();
    let _ = std::fs::remove_dir_all(root().join(OUT));
    std::fs::create_dir_all(root().join(OUT)).expect("the test's directory");
    // 6 input tokens at K = 3: two posts, the second carrying the score.
    let (rc, log) = kanonic(&[
        "claim",
        "--options",
        "7,11",
        "--prompt",
        "6",
        "--state-commit-interval",
        "3",
        "--temp",
        "1.0",
        "--posts",
        OUT,
    ]);
    assert_eq!(rc, 0, "the decision claim is published: {log}");
    assert!(log.contains("DECISION: 2 options"), "the score is printed: {log}");
    let d = root().join(OUT);
    let request = kanonic_dispute::wire::decode_decision_request(&std::fs::read(d.join("post-0.bin")).expect("post 0"))
        .expect("post 0 is the decision request");
    assert_eq!((request.input_tokens.len(), request.options.clone(), request.state_commit_interval), (6, vec![7, 11], 3), "the request asked for");
    let last = kanonic_dispute::wire::decode_decision_post(&std::fs::read(d.join("post-2.bin")).expect("post 2"))
        .expect("post 2 is the score");
    assert_eq!((last.index, last.score.len()), (2, 2), "the score is in the last post, one entry per option");
    assert_eq!(last.score.iter().sum::<u32>(), 65_536, "the premise: the honest score sums to one");
    let (rc, log) = kanonic(&["challenge", "--posts", OUT]);
    assert!(rc == 0 && log.contains("NO DIVERGENCE"), "the honest decision claim replays: {log}");

    // **The decision empty-start guard:** a decision claim from the empty start accepts --start-state, and a
    // wrong-length file is refused on the empty state's exact §8.2 length BEFORE it is parsed (the rule
    // `start_roots.rs` checks for token claims).
    let bad = root().join(OUT).join("short.state");
    std::fs::write(&bad, vec![0u8; 1]).expect("write the short empty state");
    let (rc, log) = kanonic(&["challenge", "--posts", OUT, "--start-state", bad.to_str().expect("utf-8")]);
    assert!(rc == 2 && log.contains("an authorized start at this position is exactly"), "the decision empty start's supplied file: {log}");

    // Forge the score: one probability +1 and the next -1, the sum kept, the request and every root honest.
    let mut score = last.score.clone();
    score[0] += 1;
    score[1] -= 1;
    let forged = kanonic_dispute::posts::DecisionPost { score, ..last.clone() };
    std::fs::write(d.join("post-2.bin"), kanonic_dispute::wire::encode_decision_post(&forged).expect("encodes")).expect("write the forged score");
    let (rc, log) = kanonic(&["challenge", "--posts", OUT]);
    assert!(rc == 1 && log.contains("DIVERGENCE Score { post: 2"), "a forged score is a divergence at its post: {log}");

    // The option ORDER is bound: the same options in another order are another request, and another score.
    let (rc, log) = kanonic(&[
        "claim",
        "--options",
        "11,7",
        "--prompt",
        "6",
        "--state-commit-interval",
        "3",
        "--temp",
        "1.0",
        "--posts",
        "out/decision-swapped",
    ]);
    assert_eq!(rc, 0, "{log}");
    let swapped = kanonic_dispute::wire::decode_decision_request(&std::fs::read(root().join("out/decision-swapped/post-0.bin")).expect("post 0"))
        .expect("the swapped request");
    assert_ne!(swapped.root(), request.root(), "the option order is inside the request root");
    let swapped_last = kanonic_dispute::wire::decode_decision_post(&std::fs::read(root().join("out/decision-swapped/post-2.bin")).expect("post 2"))
        .expect("the swapped score");
    assert_eq!(last.score[0], swapped_last.score[1], "the same option keeps its mass under the permutation");
    let _ = std::fs::remove_dir_all(root().join("out/decision-swapped"));
}

#[test]
fn a_decision_score_disputes_and_its_transcript_verifies() {
    kanonic_dispute::honest::ensure_fixture();
    let dir = "out/decision-dispute";
    let _ = std::fs::remove_dir_all(root().join(dir));
    std::fs::create_dir_all(root().join(dir)).expect("the test's directory");
    let (rc, log) = kanonic(&["claim", "--options", "7,11", "--prompt", "6", "--state-commit-interval", "3", "--temp", "1.0", "--posts", dir]);
    assert_eq!(rc, 0, "the claim is published: {log}");
    // The honest claim: a forced challenge is refuted, and its transcript replays out of process to the same ruling.
    // The forced challenge names the SCORE's pass: the claim's last (6 input passes at K = 3 -> pass 5).
    let (rc, log) = kanonic(&["dispute", "--posts", dir, "--operator", dir, "--force-score", "0", "--transcript", "out/decision-dispute/wrong-pass.bin"]);
    assert!(rc == 2 && log.contains("the score is at the claim's LAST pass"), "a forced pass that is not the claim's last is refused: {log}");
    let (rc, log) = kanonic(&["dispute", "--posts", dir, "--operator", dir, "--force-score", "5", "--transcript", "out/decision-dispute/honest.bin"]);
    common::no_room(&["challenge", "--posts", dir], &|args| kanonic_env(args, &[]));
    common::no_room(&["dispute", "--posts", dir, "--operator", dir, "--force-score", "5"], &|args| kanonic_env(args, &[]));
    assert!(rc == 0 && log.contains("REFUTED"), "an honest forced challenge is refuted: {log}");
    let (rc, log) = kanonic(&["verify", "--posts", dir, "--transcript", "out/decision-dispute/honest.bin"]);
    assert!(rc == 0 && log.contains("REFUTED") && log.contains("holds the head only"), "the transcript replays with the head only, no embedding: {log}");
    // Forge the score: the replay finds it, the game rules fraud, and the transcript convicts out of process.
    let path = root().join(dir).join("post-2.bin");
    let post = kanonic_dispute::wire::decode_decision_post(&std::fs::read(&path).expect("post 2")).expect("the score");
    let mut score = post.score.clone();
    score[0] += 1;
    score[1] -= 1;
    let forged = kanonic_dispute::posts::DecisionPost { score, ..post };
    std::fs::write(&path, kanonic_dispute::wire::encode_decision_post(&forged).expect("encodes")).expect("write the forged score");
    let (rc, log) = kanonic(&["dispute", "--posts", dir, "--operator", dir, "--transcript", "out/decision-dispute/forged.bin"]);
    assert!(rc == 1 && log.contains("FRAUD: trench 2, Score(5)"), "a forged score is fraud at its rule point: {log}");
    let (rc, log) = kanonic(&["verify", "--posts", dir, "--transcript", "out/decision-dispute/forged.bin"]);
    assert!(rc == 1 && log.contains("FRAUD: trench 2, Score(5)"), "the transcript convicts out of process: {log}");
    // A transcript whose last move has the wrong length is refused BEFORE any model is loaded.
    let t = std::fs::read(root().join("out/decision-dispute/honest.bin")).expect("the honest transcript");
    std::fs::write(root().join("out/decision-dispute/truncated.bin"), &t[..t.len() - 1]).expect("the truncated transcript");
    let (rc, log) = kanonic(&["verify", "--posts", dir, "--transcript", "out/decision-dispute/truncated.bin"]);
    assert!(rc == 4 && log.contains("VOID TRANSCRIPT"), "a truncated transcript is void: {log}");
    assert!(!log.contains("verifier: holds"), "and NO model was loaded: {log}");
}

#[test]
fn the_decision_challenger_checks_the_clients_expected_request() {
    kanonic_dispute::honest::ensure_fixture();
    let dir = "out/decision-expect";
    let _ = std::fs::remove_dir_all(root().join(dir));
    std::fs::create_dir_all(root().join(dir)).expect("the test's directory");
    let (rc, log) = kanonic(&["claim", "--options", "7,11", "--prompt", "6", "--state-commit-interval", "3", "--posts", dir]);
    assert_eq!(rc, 0, "the claim is published: {log}");
    let req = kanonic_dispute::wire::decode_decision_request(&std::fs::read(root().join(dir).join("post-0.bin")).expect("post 0"))
        .expect("the decision request");
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let expect = root().join(dir).join("expected.json");
    // The client's own request, with its own nonce: a foreign one must be refused by name.
    let foreign = serde_json::json!({
        "input_tokens": req.input_tokens,
        "options": req.options,
        "temperature_q12": req.temperature_q12,
        "client_nonce": hex(&[0u8; 32]),
        "state_commit_interval": req.state_commit_interval,
    });
    std::fs::write(&expect, serde_json::to_vec(&foreign).unwrap()).expect("write the foreign request");
    let (rc, log) = kanonic(&["challenge", "--posts", dir, "--expect-request", expect.to_str().expect("utf-8")]);
    assert!(rc == 2 && log.contains("FOREIGN POSTS"), "a foreign expected request is refused by name: rc {rc}, {log}");
    // The client's own request (the same fields and nonce) is accepted.
    let own = serde_json::json!({
        "input_tokens": req.input_tokens,
        "options": req.options,
        "temperature_q12": req.temperature_q12,
        "client_nonce": hex(&req.client_nonce),
        "state_commit_interval": req.state_commit_interval,
    });
    std::fs::write(&expect, serde_json::to_vec(&own).unwrap()).expect("write the client's request");
    let (rc, log) = kanonic(&["challenge", "--posts", dir, "--expect-request", expect.to_str().expect("utf-8")]);
    assert!(rc == 0 && log.contains("post 0 is the client's decision request"), "the client's own request is checked: rc {rc}, {log}");
}

#[test]
fn a_decision_claim_accepts_the_operators_authorized_start_roots() {
    kanonic_dispute::honest::ensure_fixture();
    let dir = "out/decision-authstarts";
    let _ = std::fs::remove_dir_all(root().join(dir));
    std::fs::create_dir_all(root().join(dir)).expect("the test's directory");
    // The producer reads `accepted-starts` (its admission does); the flag must not be refused. The user's file: a note.
    let set = root().join(dir).join("accepted-starts");
    std::fs::write(&set, b"# no start but the empty one\n").expect("write the set");
    let (rc, log) = kanonic(&[
        "claim",
        "--options",
        "7,11",
        "--prompt",
        "6",
        "--posts",
        dir,
        "--accepted-starts",
        set.to_str().expect("utf-8"),
    ]);
    assert_eq!(rc, 0, "the decision claim accepts the flag: {log}");
    let (rc, log) = kanonic(&["challenge", "--posts", dir]);
    assert!(rc == 0 && log.contains("NO DIVERGENCE"), "and it replays: {log}");
}

#[test]
fn a_decision_claims_tree_is_a_dispute() {
    kanonic_dispute::honest::ensure_fixture();
    let dir = "out/decision-tree";
    let _ = std::fs::remove_dir_all(root().join(dir));
    std::fs::create_dir_all(root().join(dir)).expect("the test's directory");
    let (rc, log) = kanonic(&["claim", "--options", "7,11", "--prompt", "6", "--state-commit-interval", "3", "--posts", dir]);
    assert_eq!(rc, 0, "the claim is published: {log}");
    // Forge the last post's operations root: its tree has no reveal the game accepts, so a DEFENDER reveal is owed and
    // the embedder's deadline ends it. (The RULING on such a tree is `the_decision_trench_game_convicts_a_forged_position`:
    // a forged position against the claim's own committed tree is Fraud.)
    let path = root().join(dir).join("post-2.bin");
    let bytes = std::fs::read(&path).expect("post 2");
    let post = kanonic_dispute::wire::decode_decision_post(&bytes).expect("the premise: post 2 is the decision post");
    let mut ops_root = post.ops_root;
    ops_root[0] ^= 0xFF;
    let forged = kanonic_dispute::posts::DecisionPost { ops_root, ..post };
    std::fs::write(&path, kanonic_dispute::wire::encode_decision_post(&forged).expect("encodes")).expect("write the forged root");
    let (rc, log) = kanonic(&["dispute", "--posts", dir, "--operator", dir]);
    assert!(rc == 5 && log.contains("opened at a decision trench") && log.contains("NO VALID REVEAL"), "a decision claim's tree is a dispute, and its defender owes a reveal: rc {rc}, {log}");
}

/// **The decision dispute honours its forced targets, and refuses the wrong ones before any load.** The parsed
/// `--force-trench` was dropped for a decision claim (its replay found nothing and the dispute ended), and an incomplete
/// `--force-score` was refused only after the model and the start state were loaded.
#[test]
fn the_decision_dispute_honours_its_forced_targets_before_any_load() {
    kanonic_dispute::honest::ensure_fixture();
    let dir = "out/decision-forced";
    let _ = std::fs::remove_dir_all(root().join(dir));
    std::fs::create_dir_all(root().join(dir)).expect("the test's directory");
    let (rc, log) = kanonic(&["claim", "--options", "7,11", "--prompt", "6", "--state-commit-interval", "3", "--posts", dir]);
    assert_eq!(rc, 0, "the claim is published: {log}");
    assert!(root().join(dir).join("post-2.bin").exists() && !root().join(dir).join("post-3.bin").exists(), "the premise: two trenches");
    // The first and the last trench, forced on the honest claim: each is a game at THAT trench, refuted.
    for j in ["1", "2"] {
        let (rc, log) = kanonic(&["dispute", "--posts", dir, "--operator", dir, "--force-trench", j]);
        assert!(
            rc == 0 && log.contains(&format!("FORCED: a challenge of Trench({j})")) && log.contains(&format!("GAME: trench {j},")) && log.contains(&format!("REFUTED: trench {j}")),
            "--force-trench {j} on the honest decision claim: rc {rc}, {log}"
        );
    }
    // A decision claim draws no tokens; a trench and the score exclude each other.
    let (rc, log) = kanonic(&["dispute", "--posts", dir, "--operator", dir, "--force-token", "3"]);
    assert!(rc == 2 && log.contains("draws no tokens"), "--force-token on a decision claim: rc {rc}, {log}");
    // The verifier's tag-1 token target: nine bytes, refused before any load, and the ONLY verifier event is the
    // preflight. The tag-0 positive control is the same claim's first forced honest trench.
    let target = format!("{dir}/verify-token-target.bin");
    std::fs::write(root().join(&target), kanonic_dispute::transcript::encode_target(kanonic_dispute::game::Target::Token(3))).expect("encode the target");
    let (rc, out, err) = kanonic_split(&["verify", "--posts", dir, "--transcript", &target], &[("K3Q_VERIFY_COUNTS", "1")]);
    assert!(rc == 4 && out.contains("VOID TRANSCRIPT") && out.contains("Refused(Target(Token(3)))"), "the verifier's tag-1 target: {out}{err}");
    assert!(marker_count(&err, "VERIFY_PREFLIGHT") == 1 && marker_count(&err, "VERIFY_MODEL_LOAD") == 0 && marker_count(&err, "VERIFY_ADJUDICATION") == 0 && !out.contains("VERIFY_"), "only the preflight, on stderr: {out}{err}");
    // The release binary reads no TESTING switch: the same verify through `kanonic`, the switch set, says
    // so and prints no marker (its ruling is the same).
    let mut c = Command::new(env!("CARGO_BIN_EXE_kanonic"));
    c.args(common::explicit(&["verify", "--posts", dir, "--transcript", &target])).current_dir(root()).env("K3Q_VERIFY_COUNTS", "1");
    let o = c.output().expect("run kanonic");
    let (rrc, rout, rerr) = (o.status.code().unwrap_or(-1), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned());
    assert!(rrc == 4 && rout.contains("Refused(Target(Token(3)))"), "the release binary's ruling: {rout}{rerr}");
    assert!(marker_count(&rerr, "VERIFY_PREFLIGHT") == 0 && rerr.contains("K3Q_VERIFY_COUNTS is set: a TESTING switch, read by kanonic-tools, not by this binary"), "no marker from the release binary: {rerr}");
    let trench = format!("{dir}/verify-trench.bin");
    let (rc, log) = kanonic(&["dispute", "--posts", dir, "--operator", dir, "--force-trench", "1", "--transcript", &trench]);
    assert!(rc == 0 && log.contains("REFUTED: trench 1"), "the tag-0 control's dispute: {log}");
    let (rc, out, err) = kanonic_split(&["verify", "--posts", dir, "--transcript", &trench], &[("K3Q_VERIFY_COUNTS", "1")]);
    assert!(rc == 0 && out.contains("REFUTED: trench 1"), "the verifier's tag-0 control: {out}{err}");
    assert!(marker_count(&err, "VERIFY_PREFLIGHT") == 1 && marker_count(&err, "VERIFY_MODEL_LOAD") == 1 && marker_count(&err, "VERIFY_ADJUDICATION") == 1 && !out.contains("VERIFY_"), "one preflight, load and adjudication, on stderr: {out}{err}");
    let (rc, log) = kanonic(&["dispute", "--posts", dir, "--operator", dir, "--force-score", "5", "--force-trench", "1"]);
    assert!(rc == 2 && log.contains("exclude each other"), "--force-score with --force-trench: rc {rc}, {log}");
    // The score is not published (post 2 withheld), and the machine's weights cannot load (its directory holds the
    // config and the index, no weights; the fixture's own commitment). The refusal must come BEFORE the load: after it,
    // the load fails first (a panic, exit 101).
    let prefix = "out/decision-forced-prefix";
    let _ = std::fs::remove_dir_all(root().join(prefix));
    std::fs::create_dir_all(root().join(prefix)).expect("the prefix's directory");
    for f in ["post-0.bin", "post-1.bin"] {
        std::fs::copy(root().join(dir).join(f), root().join(prefix).join(f)).expect("copy a post");
    }
    let fixture = kanonic_dispute::honest::MachinePaths::fixture();
    let noweights = root().join("out/decision-forced-noweights");
    let _ = std::fs::remove_dir_all(&noweights);
    std::fs::create_dir_all(&noweights).expect("the weightless directory");
    for f in ["config.json", "model.safetensors.index.json"] {
        std::fs::copy(root().join(&fixture.ckpt).join(f), noweights.join(f)).expect("copy a small file");
    }
    let commitment = root().join(&fixture.commitment).display().to_string();
    let ckpt = noweights.display().to_string();
    let root_hex = common::root_hex_of(std::path::Path::new(&commitment));
    // The premise, checked: this machine admits the posts (the same model root) and cannot load its weights.
    let (rc, log) = kanonic(&["dispute", "--model", &ckpt, "--commitment", &commitment, "--model-root", &root_hex, "--posts", prefix, "--operator", prefix]);
    assert!(rc == 101 && log.contains("posts: 1 of 2"), "the premise: admitted, then the load fails: rc {rc}, {log}");
    let (rc, log) = kanonic(&["dispute", "--model", &ckpt, "--commitment", &commitment, "--model-root", &root_hex, "--posts", prefix, "--operator", prefix, "--force-score", "5"]);
    assert!(rc == 2 && log.contains("--force-score: the claim is not ended"), "an incomplete --force-score is refused before any load: rc {rc}, {log}");
    let _ = std::fs::remove_dir_all(&noweights);
}

/// **A decision trencher is disputed as it is published** (the reader required the complete stream, so
/// a published trench could not be adjudicated while the final post was outstanding). With the score's post deleted and
/// the FIRST trench forged, `kanonic dispute` finds the divergence in the prefix and opens the tree game on it. Before
/// the fix this exited 2 with "the decision claim is incomplete".
#[test]
fn a_decision_prefix_is_disputed_before_the_score_is_published() {
    kanonic_dispute::honest::ensure_fixture();
    let dir = "out/decision-prefix";
    let _ = std::fs::remove_dir_all(root().join(dir));
    std::fs::create_dir_all(root().join(dir)).expect("the test's directory");
    let (rc, log) = kanonic(&["claim", "--options", "7,11", "--prompt", "6", "--state-commit-interval", "3", "--posts", dir]);
    assert_eq!(rc, 0, "the claim is published: {log}");
    // The premise, checked: two trenches, post 1 ordinary and post 2 the score.
    let d = root().join(dir);
    assert!(d.join("post-2.bin").exists() && d.join("post-1.bin").exists(), "the premise: two posts");
    // Forge the FIRST trench's operations root, and withhold the score.
    let bytes = std::fs::read(d.join("post-1.bin")).expect("post 1");
    let mut post = kanonic_dispute::wire::decode_post(&bytes).expect("the premise: post 1 is an ordinary trench post");
    post.ops_root[0] ^= 0xFF;
    std::fs::write(d.join("post-1.bin"), kanonic_dispute::wire::encode_post(&post).expect("encodes")).expect("write the forged root");
    std::fs::remove_file(d.join("post-2.bin")).expect("withhold the score");
    let (rc, log) = kanonic(&["dispute", "--posts", dir, "--operator", dir]);
    // The tree game opens ON THE PREFIX (1 of 2 trenches posted); the defender replays the claim's input, so it owes a
    // reveal it cannot produce from a forged root — the same outcome as a forged last post (embedder's deadline).
    assert!(
        rc == 5
            && log.contains("posts: 1 of 2")
            && log.contains("DIVERGENCE Ops { post: 1 }")
            && log.contains("opened at a decision trench")
            && log.contains("NO VALID REVEAL"),
        "a forged trench inside the published prefix is a divergence, and the tree game opens on it: rc {rc}, {log}"
    );
    // An honest prefix has nothing to dispute, and says the score is not published yet (exit 0, not 2).
    let _ = std::fs::remove_dir_all(root().join("out/decision-prefix-honest"));
    let (rc, log) = kanonic(&["claim", "--options", "7,11", "--prompt", "6", "--state-commit-interval", "3", "--posts", "out/decision-prefix-honest"]);
    assert_eq!(rc, 0, "the honest claim is published: {log}");
    let h = root().join("out/decision-prefix-honest");
    std::fs::remove_file(h.join("post-2.bin")).expect("withhold the score");
    let (rc, log) = kanonic(&["dispute", "--posts", "out/decision-prefix-honest", "--operator", "out/decision-prefix-honest"]);
    assert!(rc == 0 && log.contains("NO DIVERGENCE") && log.contains("not published"), "an honest prefix: nothing to dispute, rc {rc}, {log}");
}

/// **The transcript's bound is the size the GAME derives, not a constant** (a 1 GiB
/// ceiling refused evidence the layout itself derives — an MLA pre-state crosses it at 642,191 positions — and a
/// metadata check does not bound the bytes consumed). The refusal names the derived length; the file is never read
/// whole, and no model is loaded.
#[test]
fn a_transcript_is_bounded_by_the_size_the_game_derives() {
    kanonic_dispute::honest::ensure_fixture();
    let dir = "out/decision-oversize";
    let _ = std::fs::remove_dir_all(root().join(dir));
    std::fs::create_dir_all(root().join(dir)).expect("the test's directory");
    let (rc, log) = kanonic(&["claim", "--options", "7,11", "--prompt", "6", "--state-commit-interval", "3", "--posts", dir]);
    assert_eq!(rc, 0, "the claim is published: {log}");
    // A real transcript of this claim (the score's forced challenge), which is REFUTED out of process.
    let (rc, log) = kanonic(&["dispute", "--posts", dir, "--operator", dir, "--force-score", "5", "--transcript", "out/decision-oversize/honest.bin"]);
    assert!(rc == 0 && log.contains("REFUTED"), "the honest transcript is produced: {log}");
    let honest = std::fs::read(root().join(dir).join("honest.bin")).expect("the transcript");
    // The derived length of that transcript, computed the way the CLI computes it: the moves, then the evidence.
    let request = kanonic_dispute::wire::decode_decision_request(&std::fs::read(root().join(dir).join("post-0.bin")).expect("post 0"))
        .expect("the decision request");
    let model_root_t = request.start.model_root;   // the request binds the model it is about (admission checked it)
    let mut stream = kanonic_dispute::posts::DecisionStream::new(request).expect("an admitted cadence");
    for j in 1..3u64 {
        let bytes = std::fs::read(root().join(dir).join(format!("post-{j}.bin"))).expect("a post");
        if kanonic_dispute::wire::is_decision_post(&bytes) {
            stream.accept_last(kanonic_dispute::wire::decode_decision_post(&bytes).expect("the score")).expect("accepted");
        } else {
            stream.accept(kanonic_dispute::wire::decode_post(&bytes).expect("a trench")).expect("accepted");
        }
    }
    let cfg_path = root().join(kanonic_dispute::honest::MachinePaths::fixture().ckpt.join("config.json"));
    let cfg = kanonic_load::config::K3Config::from_file(&cfg_path).expect("the config");
    let authorized = kanonic_dispute::start_roots::AuthorizedStartRoots::default();
    let (_, _, _, expected, left) = kanonic_dispute::transcript::needs_decision_with_size(&stream, &model_root_t, &cfg, &authorized, &honest).expect("the referee does not fail").expect("the moves derive");
    let derived = (honest.len() - left) as u64 + expected;
    assert_eq!(derived, honest.len() as u64, "the premise: the derived size IS this transcript's length");
    // The same transcript, extended (sparsely) to 2 GiB: refused by the DERIVED length, before the tail is read.
    let big = root().join(dir).join("huge.bin");
    std::fs::write(&big, &honest).expect("the copy");
    let f = std::fs::OpenOptions::new().write(true).open(&big).expect("the copy");
    f.set_len(2 << 30).expect("extend sparsely");
    drop(f);
    let (rc, log) = kanonic(&["verify", "--posts", dir, "--transcript", &big.display().to_string()]);
    assert!(
        rc == 4 && log.contains(&format!("the game derives {}", derived)) && log.contains("Refused before reading the rest"),
        "the file's length is compared with the size the game DERIVES ({derived}), not with a constant: rc {rc}, {log}"
    );
    assert!(!log.contains("verifier: holds"), "and NO model was loaded: {log}");
    std::fs::remove_file(&big).expect("clean up");
}

/// **An unreadable published post is an I/O failure, never a shorter prefix** (the reader
/// ended its loop on ANY read error, so a permission error on a published post read as "the reply ended here").
#[cfg(unix)]
#[test]
fn an_unreadable_published_post_is_reported_not_read_as_the_prefix_end() {
    kanonic_dispute::honest::ensure_fixture();
    let dir = "out/decision-unreadable";
    let _ = std::fs::remove_dir_all(root().join(dir));
    std::fs::create_dir_all(root().join(dir)).expect("the test's directory");
    let (rc, log) = kanonic(&["claim", "--options", "7,11", "--prompt", "9", "--state-commit-interval", "3", "--posts", dir]);
    assert_eq!(rc, 0, "the claim is published: {log}");
    let d = root().join(dir);
    assert!(d.join("post-1.bin").exists(), "the premise: trench 1 is published");
    // Take the read permission away from the PUBLISHED post (the process runs as its owner, so this is EACCES).
    use std::os::unix::fs::PermissionsExt;
    let mut p = std::fs::metadata(d.join("post-1.bin")).expect("metadata").permissions();
    p.set_mode(0o000);
    std::fs::set_permissions(d.join("post-1.bin"), p).expect("chmod");
    let (rc, log) = kanonic(&["dispute", "--posts", dir, "--operator", dir]);
    assert!(
        rc == 2 && log.contains("post 1 cannot be read") && !log.contains("NO DIVERGENCE"),
        "an unreadable published post is an error naming it, not a prefix that ends there: rc {rc}, {log}"
    );
    // Restore the mode so the test's temporary directory can be removed.
    let mut p = std::fs::metadata(d.join("post-1.bin")).expect("metadata").permissions();
    p.set_mode(0o644);
    std::fs::set_permissions(d.join("post-1.bin"), p).expect("chmod back");
}

/// **A decision claim runs on a device**, and its posts are the CPU's, byte for byte: the same request on the
/// CPU, on the host device, and on the host device with its chunked steps turned off (`--gpu-off chunk`, a device flag
/// the decision claim reads), each to its own folder. The device's report says it did the work (tensors uploaded),
/// so a run that fell back to the CPU cannot pass.
#[test]
fn a_decision_claim_on_the_device_posts_the_cpus_bytes() {
    kanonic_dispute::honest::ensure_fixture();
    let dir = "out/decision-gpu";
    let _ = std::fs::remove_dir_all(root().join(dir));
    std::fs::create_dir_all(root().join(dir)).expect("the test's directory");
    let files = |sub: &str| -> Vec<(String, Vec<u8>)> {
        let mut v: Vec<(String, Vec<u8>)> = std::fs::read_dir(root().join(dir).join(sub))
            .expect("the posts' folder")
            .flatten()
            .map(|e| (e.file_name().to_string_lossy().into_owned(), std::fs::read(e.path()).expect("a post")))
            .collect();
        v.sort();
        v
    };
    let base = ["claim", "--options", "7,11,13", "--prompt", "6", "--state-commit-interval", "3"];
    let (rc, log) = kanonic(&[&base[..], &["--posts", &format!("{dir}/cpu")]].concat());
    assert!(rc == 0 && log.contains("DECISION: 3 options"), "the CPU's decision claim: {log}");
    assert!(!log.contains("GPU "), "the premise: the CPU run reports no device: {log}");
    let cpu = files("cpu");
    assert!(cpu.len() >= 3, "the premise: post 0, a trench, the score: {cpu:?}", cpu = cpu.iter().map(|f| &f.0).collect::<Vec<_>>());
    for (sub, extra) in [("host", vec!["--gpu", "host"]), ("host-unchunked", vec!["--gpu", "host", "--gpu-off", "chunk"])] {
        let (rc, log) = kanonic(&[&base[..], &["--posts", &format!("{dir}/{sub}")], &extra[..]].concat());
        assert!(rc == 0 && log.contains("DECISION: 3 options"), "{sub}: the decision claim on the device: {log}");
        let uploaded: usize = log
            .lines()
            .find_map(|l| l.strip_prefix("DEVICE MEMORY: ")?.split(' ').next()?.parse().ok())
            .unwrap_or_else(|| panic!("{sub}: the device's report: {log}"));
        assert!(log.lines().any(|l| l.starts_with("GPU ")) && uploaded > 0, "{sub}: the device did the work ({uploaded} tensors): {log}");
        assert!(files(sub) == cpu, "{sub}: the posts are the CPU's, byte for byte");
        // The device flag reached the backend: the chunked steps ran, or with `--gpu-off chunk` none did.
        let chunked = log.contains("CHUNKED LAYER STEPS: ");
        assert!(chunked == (sub == "host"), "{sub}: chunked steps {chunked}, the device flag read: {log}");
    }
}
