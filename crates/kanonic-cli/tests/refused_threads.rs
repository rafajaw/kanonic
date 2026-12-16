//! **A referee short of threads still rules.** `kanonic verify` under `ulimit -u 1` (`RLIMIT_NPROC`: the OS refuses
//! every new thread of the process) gives the same ruling and the same exit as with its threads: a worker the OS
//! refuses runs its chunk on the calling thread (`kanonic_load::par`). Root is exempt from the limit, so the test first
//! checks that it does not run as root, and that under the same limit a shell cannot start one more task while without
//! it the same shell can (the limit counts every task of the user, threads included): the refusal the verifier's runs
//! rely on is observed. The cases, each at `--threads 4`: a fraud (a forged mid digest at trench 2, whose rule holds
//! layer 1's attention) and a refutation (the first draw of trench 1, honest, disputed by force, whose rule holds the
//! head). Both pieces' products are split across threads (`par_chunks`); the test checks which piece the verifier
//! holds, so a rule that runs serially (an embedding row) cannot stand in.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

const OUT: &str = "out/refused-threads";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the repository root")
}

/// The binary `args` name (made explicit), under `ulimit -u limit` when one is given, with every inherited `K3Q_*`
/// switch removed; the exit status, stdout and stderr.
fn kanonic(args: &[&str], limit: Option<u32>) -> (i32, String, String) {
    let args = common::explicit(args);
    let bin = common::bin_path(&args);
    let mut cmd = match limit {
        None => Command::new(bin),
        Some(n) => {
            let mut c = Command::new("bash");
            c.args(["-c", &format!("ulimit -u {n} && exec \"$@\""), "kanonic", bin]);
            c
        }
    };
    cmd.args(&args).current_dir(root());
    for (k, _) in std::env::vars_os() {
        if k.to_str().is_some_and(|k| k.starts_with("K3Q_")) {
            cmd.env_remove(k);
        }
    }
    let out = cmd.output().expect("run kanonic");
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// This process's effective user id, from `/proc/self/status`.
fn get_effective_uid() -> u32 {
    let status = std::fs::read_to_string("/proc/self/status").expect("/proc/self/status");
    let line = status.lines().find(|l| l.starts_with("Uid:")).expect("a Uid line");
    line.split_whitespace().nth(2).and_then(|u| u.parse().ok()).expect("the effective uid")
}

/// Whether a shell is refused one more task (`sh -c 'true & wait'` must fork once), under `ulimit -u limit` when one is
/// given.
fn is_a_task_refused(limit: Option<u32>) -> bool {
    let prefix = limit.map_or(String::new(), |n| format!("ulimit -u {n} && "));
    let out = Command::new("bash")
        .args(["-c", &format!("{prefix}exec \"$@\""), "control", "sh", "-c", "true & wait"])
        .output()
        .expect("run the control");
    !out.status.success()
}

/// The verdict line `kanonic verify` prints (`FRAUD: …` or `REFUTED: …`).
fn get_verdict(out: &str) -> Option<&str> {
    out.lines().find(|l| l.starts_with("FRAUD:") || l.starts_with("REFUTED:"))
}

#[test]
fn a_verifier_whose_threads_are_all_refused_rules_the_same() {
    assert_ne!(get_effective_uid(), 0, "the premise: root is exempt from RLIMIT_NPROC, so no thread would be refused; run as a user");
    assert!(!is_a_task_refused(None), "the control: without the limit the shell starts its task");
    assert!(is_a_task_refused(Some(1)), "the premise: under `ulimit -u 1` this user can start no new task, so every thread the verifier asks for is refused");
    kanonic_dispute::honest::ensure_fixture();
    let _ = std::fs::remove_dir_all(root().join(OUT));
    std::fs::create_dir_all(root().join(OUT)).expect("the test's directory");
    let (posts, op) = (root().join(format!("{OUT}/posts")), root().join(format!("{OUT}/op")));
    let (p, o) = (posts.to_str().expect("utf-8"), op.to_str().expect("utf-8"));
    let (rc, out, err) = kanonic(&[
        "claim", "--prompt", "4", "--generate", "8", "--temp", "1.0", "--top-p", "0.9", "--state-commit-interval", "4",
        "--posts", p, "--snapshot-every", "4", "--snapshots-dir", o, "--trenches-dir", o, "--seed-fraud", "mid:6",
    ], None);
    assert_eq!(rc, 0, "the seeded claim is published: {out}{err}");
    for (name, extra, want_rc, want, holds) in [
        ("fraud", vec![], 1, "FRAUD: trench 2", "verifier: holds layer 1's attention"),
        ("refuted", vec!["--force-token", "3"], 0, "REFUTED: trench 1", "verifier: holds the head"),
    ] {
        let t = root().join(format!("{OUT}/{name}.transcript"));
        let ts = t.to_str().expect("utf-8");
        let mut args = vec!["dispute", "--posts", p, "--operator", o, "--transcript", ts];
        args.extend(extra);
        let (rc, out, err) = kanonic(&args, None);
        assert_eq!(rc, want_rc, "{name}: the dispute: {out}{err}");
        let verify = ["verify", "--posts", p, "--transcript", ts, "--threads", "4"];
        let (rc, out, err) = kanonic(&verify, None);
        assert!(rc == want_rc && get_verdict(&out).is_some_and(|v| v.starts_with(want)), "{name}, with threads: rc {rc}: {out}{err}");
        assert!(out.contains(holds), "{name}: the premise: the rule holds a piece whose products are split ({holds:?}): {out}");
        let with_threads = get_verdict(&out).map(str::to_string);
        let (rc, out, err) = kanonic(&verify, Some(1));
        assert_eq!(rc, want_rc, "{name}, every thread refused: rc {rc}: {out}{err}");
        assert_eq!(get_verdict(&out).map(str::to_string), with_threads, "{name}, every thread refused: the same verdict: {out}{err}");
    }
}
