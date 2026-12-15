//! The files a party hands over, and the files an operator keeps, through the binary.
//!
//! - A kept trench that does not fold to its posted root (damaged, truncated, an earlier run's, or not a regular file)
//!   is set aside and the trench replayed: an honest operator does not lose its claim at the deadline for its disk.
//! - A decision claim keeps its trenches as a token claim does, and its defender reveals them: a FALSE decision tree
//!   ends in FRAUD through the binary (before, the defender always replayed, so it ended "no valid reveal").
//! - `kanonic claim` refuses a directory holding an earlier run's files, and leaves no partial file.
//! - A named pipe where a post, a transcript or a start state belongs is refused, never waited on.
//!
//! Run from the repository root, like every binary here.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

fn get_repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the repository root")
}

/// `kanonic` with a deadline: a run still going after `secs` is killed and the test fails ("hung"), so a reader that
/// waits on a pipe is a failure, never a test that never ends.
fn run_kanonic(args: &[&str], secs: u64) -> (i32, String) {
    let out_dir = get_repo_root().join("out/operator-files-logs");
    std::fs::create_dir_all(&out_dir).expect("the log directory");
    let log = out_dir.join(format!("{}-{}.log", std::process::id(), take_unique_tag()));
    let f = std::fs::File::create(&log).expect("a log file");
    let mut child = Command::new(common::bin_path(args))
        .args(common::explicit(args))
        .current_dir(get_repo_root())
        .stdout(f.try_clone().expect("the log"))
        .stderr(f)
        .spawn()
        .expect("run kanonic");
    let deadline = Instant::now() + Duration::from_secs(secs);
    let status = loop {
        if let Some(s) = child.try_wait().expect("wait") {
            break s;
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("kanonic {args:?} HUNG past {secs} s: {}", std::fs::read_to_string(&log).unwrap_or_default());
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let text = std::fs::read_to_string(&log).unwrap_or_default();
    let _ = std::fs::remove_file(&log);
    (status.code().unwrap_or(-1), text)
}

/// A number no other run of this process has taken (each run's log file is its own).
fn take_unique_tag() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    N.fetch_add(1, Ordering::Relaxed)
}

fn make_fresh_dir(dir: &str) -> PathBuf {
    let d = get_repo_root().join(dir);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("the test's directory");
    d
}

/// A named pipe at `path` (the system's `mkfifo`): the premise of the pipe legs, checked.
fn make_fifo(path: &Path) {
    let _ = std::fs::remove_file(path);
    let ok = Command::new("mkfifo").arg(path).status().expect("mkfifo runs").success();
    assert!(ok, "the premise: mkfifo made {}", path.display());
    use std::os::unix::fs::FileTypeExt;
    assert!(std::fs::symlink_metadata(path).expect("the pipe").file_type().is_fifo(), "the premise: {} is a pipe", path.display());
}

/// The game's ruling line in a log.
fn find_ruling(log: &str) -> &str {
    log.lines().find(|l| l.starts_with("FRAUD: ") || l.starts_with("REFUTED: ")).unwrap_or_else(|| panic!("no ruling in: {log}"))
}

#[test]
fn a_kept_trench_that_does_not_fold_to_its_post_is_set_aside_and_the_trench_replayed() {
    kanonic_dispute::honest::ensure_fixture();
    let base = "out/operator-files-kept";
    make_fresh_dir(base);
    let (posts, op) = (format!("{base}/posts"), format!("{base}/op"));
    let (rc, log) = run_kanonic(
        &["claim", "--prompt", "4", "--generate", "8", "--temp", "1.0", "--top-p", "0.9", "--state-commit-interval", "4", "--posts", &posts, "--trenches-dir", &op],
        600,
    );
    assert_eq!(rc, 0, "the honest claim: {log}");
    let kept = get_repo_root().join(&op).join("trench-1.bin");
    let honest = std::fs::read(&kept).expect("the operator keeps trench 1");
    let force = ["dispute", "--posts", posts.as_str(), "--operator", op.as_str(), "--force-trench", "1"];
    // The control: the kept file folds to the posted root, and the defender answers from it.
    let (rc, log) = run_kanonic(&force, 600);
    assert!(rc == 0 && log.contains("defender: trench 1 from") && find_ruling(&log).starts_with("REFUTED: trench 1"), "the kept file: {log}");
    // A damaged file (its last digest's last byte flipped: it still parses), a truncated one, and a pipe.
    let mut flipped = honest.clone();
    *flipped.last_mut().expect("bytes") ^= 0x01;
    // Every leg is checked to its end, its failures collected: one leg's first failing check does not hide another's.
    let mut fails: Vec<String> = Vec::new();
    for (what, write, says) in [
        ("a flipped byte", Some(flipped), "does not fold to the posted root: set aside"),
        ("a truncated file", Some(honest[..10].to_vec()), "does not parse: set aside"),
        ("a pipe", None, "cannot be read"),
    ] {
        match write {
            Some(bytes) => {
                let _ = std::fs::remove_file(&kept);
                std::fs::write(&kept, bytes).expect("write the damaged file");
            }
            None => make_fifo(&kept),
        }
        let (rc, log) = run_kanonic(&force, 600);
        if !log.contains(says) {
            fails.push(format!("{what}: the defender does not say why it set the file aside ({says})"));
        }
        let ruled = log.lines().find(|l| l.starts_with("FRAUD: ") || l.starts_with("REFUTED: ")).unwrap_or("no ruling");
        if !(rc == 0 && log.contains("defender: trench 1 by a replay") && ruled.starts_with("REFUTED: trench 1")) {
            fails.push(format!("{what}: the honest claim is not defended by a replay: rc {rc}, ruling `{ruled}`"));
        }
    }
    assert!(fails.is_empty(), "{} leg check(s) failed:\n{}", fails.len(), fails.join("\n"));
}

#[test]
fn a_decision_claim_keeps_its_trenches_and_a_false_tree_ends_in_fraud_through_the_binary() {
    use kanonic_machine::model::WeightFault;
    kanonic_dispute::honest::ensure_fixture();
    let base = "out/operator-files-decision";
    let d = make_fresh_dir(base);
    let (rc, log) = run_kanonic(&["claim", "--options", "7,11", "--prompt", "6", "--state-commit-interval", "3", "--posts", base, "--trenches-dir", base], 600);
    assert_eq!(rc, 0, "the honest decision claim: {log}");
    for j in 1..=2 {
        assert!(d.join(format!("trench-{j}.bin")).exists(), "a decision claim keeps trench {j}'s digests");
    }
    // The honest tree, challenged by force: the defender answers from its kept file, and the challenge is refuted. Its
    // failures are collected, so the false tree's leg below runs whatever this one found.
    let mut fails: Vec<String> = Vec::new();
    let (rc, log) = run_kanonic(&["dispute", "--posts", base, "--operator", base, "--force-trench", "1"], 600);
    let ruled = log.lines().find(|l| l.starts_with("FRAUD: ") || l.starts_with("REFUTED: ")).unwrap_or("no ruling").to_string();
    if !(rc == 0 && log.contains("defender: trench 1 from") && ruled.starts_with("REFUTED: trench 1")) {
        fails.push(format!("the honest tree: rc {rc}, kept file read: {}, ruling `{ruled}`", log.contains("defender: trench 1 from")));
    }

    // A FALSE tree: the same request run by the fixture with one dense-FFN weight perturbed (a fraudulent operator
    // running the real machine), its posts and kept trenches written over the honest ones, as `kanonic claim` writes
    // them.
    let request = kanonic_dispute::wire::decode_decision_request(&std::fs::read(d.join("post-0.bin")).expect("post 0")).expect("the decision request");
    let honest_post1 = std::fs::read(d.join("post-1.bin")).expect("post 1");
    let model = kanonic_dispute::honest::load_model_rooted();
    let start = model.new_state();
    // The control: this process's model reproduces the binary's honest posts byte for byte (the same machine).
    let (hp, hl) = kanonic_dispute::posts::decision_posts(&model, &request, &start).expect("the honest run");
    assert_eq!(kanonic_dispute::wire::encode_post(&hp[0]).expect("encodes"), honest_post1, "the control: the same model as the binary's");
    assert_eq!(kanonic_dispute::wire::encode_decision_post(&hl).expect("encodes"), std::fs::read(d.join("post-2.bin")).expect("post 2"), "the control: the same score");
    *model.fault.borrow_mut() = Some(WeightFault { tensor: "model.layers.0.mlp.down_proj.weight".into(), row: 3, col: 5, delta: 900 });
    model.reset_fault_effect();
    let mut kept = Vec::new();
    let (posts, last) = kanonic_dispute::posts::compute_decision_posts_with_trenches(&model, &request, &start, &mut |j, t| kept.push((j, t))).expect("the faulted run");
    let effective = model.fault_effect().is_effective();
    *model.fault.borrow_mut() = None;
    assert!(effective, "the premise: the seed changed a value");
    let post1 = kanonic_dispute::wire::encode_post(&posts[0]).expect("encodes");
    assert_ne!(post1, honest_post1, "the premise: the fault moves trench 1's root");
    std::fs::write(d.join("post-1.bin"), &post1).expect("the false post 1");
    std::fs::write(d.join("post-2.bin"), kanonic_dispute::wire::encode_decision_post(&last).expect("encodes")).expect("the false post 2");
    for (j, t) in &kept {
        std::fs::write(d.join(format!("trench-{j}.bin")), t.to_bytes()).expect("the false kept trench");
    }
    let (rc, log) = run_kanonic(&["dispute", "--posts", base, "--operator", base], 600);
    if !(log.contains("opened at a decision trench") && log.contains("defender: trench 1 from")) {
        fails.push("the false tree: its defender does not reveal its own kept tree".to_string());
    }
    let ruled = log.lines().find(|l| l.starts_with("FRAUD: ") || l.starts_with("REFUTED: ")).unwrap_or("no ruling");
    if !(rc == 1 && ruled.starts_with("FRAUD: trench 1")) {
        let reveal = if log.contains("NO VALID REVEAL") { " (NO VALID REVEAL)" } else { "" };
        fails.push(format!("the false tree does not end in FRAUD through the binary: rc {rc}, ruling `{ruled}`{reveal}"));
    }
    assert!(fails.is_empty(), "{} check(s) failed:\n{}", fails.len(), fails.join("\n"));
}

#[test]
fn a_claim_refuses_a_directory_holding_an_earlier_runs_files_and_leaves_no_partial_file() {
    kanonic_dispute::honest::ensure_fixture();
    let base = "out/operator-files-reuse";
    let d = make_fresh_dir(base);
    for (kind, args) in [
        ("token", vec!["claim", "--prompt", "4", "--generate", "2", "--temp", "0", "--state-commit-interval", "4"]),
        ("decision", vec!["claim", "--options", "7,11", "--prompt", "6", "--state-commit-interval", "3"]),
    ] {
        let dir = format!("{base}/{kind}");
        let mut run = args.clone();
        run.extend(["--posts", dir.as_str(), "--trenches-dir", dir.as_str()]);
        let (rc, log) = run_kanonic(&run, 600);
        assert_eq!(rc, 0, "{kind}: the first claim: {log}");
        let names: Vec<String> = std::fs::read_dir(d.join(kind)).expect("the directory").flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        assert!(names.iter().any(|n| n == "post-0.bin") && names.iter().any(|n| n == "trench-1.bin"), "{kind}: the premise: posts and kept trenches written: {names:?}");
        assert!(!names.iter().any(|n| n.ends_with(".partial")), "{kind}: no partial file is left: {names:?}");
        let (rc, log) = run_kanonic(&run, 600);
        assert!(rc == 2 && log.contains("already holds `post-"), "{kind}: a second claim into the same directory is refused: rc {rc}, {log}");
        // The kept-trench directory is checked on its own: fresh posts, the old trenches.
        let fresh_posts = format!("{base}/{kind}-posts2");
        let mut run = args.clone();
        run.extend(["--posts", fresh_posts.as_str(), "--trenches-dir", dir.as_str()]);
        let (rc, log) = run_kanonic(&run, 600);
        assert!(rc == 2 && log.contains("--trenches-dir") && log.contains("already holds `trench-"), "{kind}: kept trenches of an earlier run are refused: rc {rc}, {log}");
    }
}

#[test]
fn a_pipe_where_a_post_a_transcript_or_a_start_state_belongs_is_refused_not_waited_on() {
    kanonic_dispute::honest::ensure_fixture();
    let base = "out/operator-files-pipes";
    let d = make_fresh_dir(base);
    // A post 0 that is a pipe.
    std::fs::create_dir_all(d.join("posts")).expect("the posts directory");
    make_fifo(&d.join("posts/post-0.bin"));
    let posts = format!("{base}/posts");
    let (rc, log) = run_kanonic(&["challenge", "--posts", &posts], 120);
    assert!(rc == 2 && log.contains("not a regular file"), "a pipe as post 0: refused by name: rc {rc}, {log}");
    // A transcript that is a pipe, over honest posts.
    let honest = format!("{base}/honest");
    let (rc, log) = run_kanonic(&["claim", "--prompt", "4", "--generate", "2", "--temp", "0", "--state-commit-interval", "4", "--posts", &honest], 600);
    assert_eq!(rc, 0, "the premise: an honest claim: {log}");
    make_fifo(&d.join("transcript.bin"));
    let transcript = format!("{base}/transcript.bin");
    let (rc, log) = run_kanonic(&["verify", "--posts", &honest, "--transcript", &transcript], 120);
    assert!(rc == 2 && log.contains("not a regular file"), "a pipe as the transcript: refused by name: rc {rc}, {log}");
    // A start state that is a pipe.
    make_fifo(&d.join("start.bin"));
    let start = format!("{base}/start.bin");
    let (rc, log) = run_kanonic(&["claim", "--prompt", "4", "--generate", "2", "--temp", "0", "--start-state", &start, "--posts", &format!("{base}/s")], 120);
    assert!(rc == 2 && log.contains("not a regular file"), "a pipe as the start state: refused by name: rc {rc}, {log}");
}
