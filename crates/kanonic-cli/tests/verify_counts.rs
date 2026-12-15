//! **The verifier counters:** one preflight, one model load and one adjudication for a transcript that reaches a
//! ruling — on the token-trench, token-finish, decision-trench and decision-score fixtures — and only the preflight
//! for a refused decision token target or a short evidence. `K3Q_VERIFY_COUNTS=1` makes `kanonic-dispute` print one
//! exact stderr marker per operation; the counts are read from the child's own stderr, so they survive `process::exit`.
//! The helper keeps stdout and stderr separate: a marker on stdout would be a defect, not a count. Run from the
//! repository root, like every binary here.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

const OUT: &str = "out/verify-counts";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the repository root")
}

/// The binary with every inherited `K3Q_*` switch removed, then `env` applied; status, stdout and stderr separately.
fn kanonic(args: &[&str], env: &[(&str, &str)]) -> (i32, String, String) {
    // The markers are a TESTING switch: `kanonic-tools` reads it.
    let mut cmd = Command::new(common::TOOLS_BIN);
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

fn count(err: &str, name: &str) -> usize {
    err.lines().filter(|l| *l == name).count()
}

/// The three markers in order on STDERR, and exactly one of each; stdout has none.
fn one_each(out: &str, err: &str) -> bool {
    let v: Vec<&str> = err.lines().filter(|l| l.starts_with("VERIFY_")).collect();
    v == ["VERIFY_PREFLIGHT", "VERIFY_MODEL_LOAD", "VERIFY_ADJUDICATION"] && !out.lines().any(|l| l.starts_with("VERIFY_"))
}

/// A token claim whose trench 2's mid digest is forged (`mid:6`), posted with its operator state and kept digests.
fn token_claim(name: &str, fraud: &str) -> (PathBuf, PathBuf) {
    let posts = root().join(format!("{OUT}/{name}"));
    let op = root().join(format!("{OUT}/{name}-op"));
    let (rc, out, err) = kanonic(&[
        "claim", "--prompt", "4", "--generate", "8", "--temp", "1.0", "--top-p", "0.9", "--state-commit-interval", "4",
        "--posts", posts.to_str().expect("utf-8"), "--snapshot-every", "4", "--snapshots-dir", op.to_str().expect("utf-8"),
        "--trenches-dir", op.to_str().expect("utf-8"), "--seed-fraud", fraud,
    ], &[]);
    assert_eq!(rc, 0, "the seeded claim is published: {out}{err}");
    (posts, op)
}

fn dispute(posts: &Path, op: &Path, extra: &[&str]) -> (i32, String, String) {
    let mut args = vec!["dispute", "--posts", posts.to_str().expect("utf-8"), "--operator", op.to_str().expect("utf-8")];
    args.extend(extra);
    kanonic(&args, &[])
}

fn verify(posts: &Path, transcript: &Path, counts: bool) -> (i32, String, String) {
    let env: &[(&str, &str)] = if counts { &[("K3Q_VERIFY_COUNTS", "1")] } else { &[] };
    verify_env(posts, transcript, env)
}

fn verify_env(posts: &Path, transcript: &Path, env: &[(&str, &str)]) -> (i32, String, String) {
    kanonic(&["verify", "--posts", posts.to_str().expect("utf-8"), "--transcript", transcript.to_str().expect("utf-8")], env)
}

#[test]
fn the_verifier_counts_one_preflight_one_load_and_one_adjudication() {
    kanonic_dispute::honest::ensure_fixture();
    let _ = std::fs::remove_dir_all(root().join(OUT));
    std::fs::create_dir_all(root().join(OUT)).expect("the test's directory");

    // The token-trench branch: a forged mid digest at layer 1, pass 5, trench 2.
    let (posts, op) = token_claim("mid", "mid:6");
    let t = root().join(format!("{OUT}/mid.transcript"));
    let (rc, out, err) = dispute(&posts, &op, &["--transcript", t.to_str().expect("utf-8")]);
    assert_eq!(rc, 1, "the forged mid is fraud: {out}{err}");
    let (rc, out, err) = verify(&posts, &t, true);
    assert!(rc == 1 && out.contains("FRAUD: trench 2") && one_each(&out, &err), "token-trench: rc {rc}, {out}{err}");
    // The switch unset: the same ruling and exit, and zero markers on either stream.
    let (rc, out, err) = verify(&posts, &t, false);
    assert!(rc == 1 && out.contains("FRAUD: trench 2") && !out.contains("VERIFY_") && !err.contains("VERIFY_"), "token-trench, unset: {out}{err}");

    // The token-finish branch: a substituted token drawn by pass 5.
    let (posts, op) = token_claim("token", "token:6");
    let t = root().join(format!("{OUT}/token.transcript"));
    let (rc, out, err) = dispute(&posts, &op, &["--transcript", t.to_str().expect("utf-8")]);
    assert_eq!(rc, 1, "the substituted token is fraud: {out}{err}");
    let (rc, out, err) = verify(&posts, &t, true);
    assert!(rc == 1 && out.contains("Token(") && one_each(&out, &err), "token-finish: rc {rc}, {out}{err}");

    // The decision claim: its score game (tag 2) and its first trench (tag 0), both honest and refuted.
    let dir = root().join(format!("{OUT}/decision"));
    let (rc, out, err) = kanonic(&["claim", "--options", "7,11", "--prompt", "6", "--state-commit-interval", "3", "--temp", "1.0", "--posts", dir.to_str().expect("utf-8")], &[]);
    assert_eq!(rc, 0, "the decision claim is published: {out}{err}");
    let mut trench_transcript = None;
    for (name, extra) in [("score", vec!["--force-score", "5"]), ("trench", vec!["--force-trench", "1"])] {
        let t = root().join(format!("{OUT}/decision-{name}.bin"));
        if name == "trench" {
            trench_transcript = Some(t.clone());
        }
        let mut args = vec!["dispute", "--posts", dir.to_str().expect("utf-8"), "--operator", dir.to_str().expect("utf-8")];
        args.extend(extra);
        args.extend(["--transcript", t.to_str().expect("utf-8")]);
        let (rc, out, err) = kanonic(&args, &[]);
        assert_eq!(rc, 0, "the honest decision {name} is refuted: {out}{err}");
        let (rc, out, err) = verify(&dir, &t, true);
        assert!(rc == 0 && out.contains("REFUTED") && one_each(&out, &err), "decision {name}: rc {rc}, {out}{err}");
    }

    // A short evidence: only the preflight, never a load.
    let whole = std::fs::read(trench_transcript.as_ref().expect("the trench transcript")).expect("the trench transcript");
    let short = root().join(format!("{OUT}/decision-trench-short.bin"));
    std::fs::write(&short, &whole[..whole.len() - 1]).expect("the short transcript");
    let (rc, out, err) = verify(&dir, &short, true);
    assert!(rc == 2 && out.contains("VOID TRANSCRIPT") && count(&err, "VERIFY_PREFLIGHT") == 1
        && count(&err, "VERIFY_MODEL_LOAD") == 0 && count(&err, "VERIFY_ADJUDICATION") == 0, "a short evidence: {out}{err}");

    // A refused decision token target: the nine-byte target alone, only the preflight.
    let target = root().join(format!("{OUT}/decision-token-target.bin"));
    std::fs::write(&target, kanonic_dispute::transcript::encode_target(kanonic_dispute::game::Target::Token(3))).expect("encode");
    let (rc, out, err) = verify(&dir, &target, true);
    assert!(rc == 2 && out.contains("VOID TRANSCRIPT") && out.contains("Refused(Target(Token(3)))")
        && count(&err, "VERIFY_PREFLIGHT") == 1 && count(&err, "VERIFY_MODEL_LOAD") == 0 && count(&err, "VERIFY_ADJUDICATION") == 0,
        "a decision token target: {out}{err}");

    // The marker switch is exact: `0` and the empty string enable nothing and keep the ruling. The general switch
    // announcement names `K3Q_VERIFY_COUNTS` on stderr, so count the exact marker lines rather than the substring
    // `VERIFY_` (the announcement is not a marker).
    let no_markers = |out: &str, err: &str| {
        ["VERIFY_PREFLIGHT", "VERIFY_MODEL_LOAD", "VERIFY_ADJUDICATION"].iter().all(|m| count(out, m) == 0 && count(err, m) == 0)
    };
    for v in ["0", ""] {
        let (rc, out, err) = verify_env(&posts, &t, &[("K3Q_VERIFY_COUNTS", v)]);
        assert!(rc == 1 && out.contains("FRAUD: trench 2") && no_markers(&out, &err), "K3Q_VERIFY_COUNTS={v:?} is not `1`: {out}{err}");
    }
}
