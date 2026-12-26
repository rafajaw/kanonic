//! The posts through the binary. `kanonic claim --posts DIR` writes post 0 (the request) and one post per trench, and
//! `kanonic challenge --posts DIR` checks them as a chain would and replays them with no divergence. A seeded garbage
//! state root is reported at its trench, and a substituted token at its pass. Run from the repository root, like every
//! binary here.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

const OUT: &str = "out/posts";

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

/// The posts in `dir`: post 0 decoded as the request, then posts 1, 2, … until one is missing.
fn posts_in(dir: &str) -> (kanonic_dispute::request::InferenceRequest, Vec<kanonic_dispute::posts::TrenchPost>) {
    let d = root().join(dir);
    let request = kanonic_dispute::wire::decode_request(&std::fs::read(d.join("post-0.bin")).expect("post 0")).expect("the request decodes");
    let mut posts = Vec::new();
    while let Ok(b) = std::fs::read(d.join(format!("post-{}.bin", posts.len() + 1))) {
        posts.push(kanonic_dispute::wire::decode_post(&b).expect("a post decodes"));
    }
    (request, posts)
}

#[test]
fn the_posts_are_written_by_trench_and_replay() {
    kanonic_dispute::honest::ensure_fixture();
    let _ = std::fs::remove_dir_all(root().join(OUT));
    std::fs::create_dir_all(root().join(OUT)).expect("the test's directory");
    let run = |name: &str, fraud: Option<&str>| -> (i32, String) {
        let dir = format!("{OUT}/{name}");
        let mut args = vec!["claim", "--prompt", "4", "--generate", "8", "--temp", "1.0", "--top-p", "0.9", "--state-commit-interval", "4", "--posts", &dir];
        if let Some(f) = fraud {
            args.extend(["--seed-fraud", f]);
        }
        kanonic(&args)
    };
    let (rc, log) = run("honest", None);
    assert_eq!(rc, 0, "the honest claim: {log}");
    let (request, posts) = posts_in(&format!("{OUT}/honest"));
    assert_eq!((request.input_tokens.len(), request.max_output_tokens, request.state_commit_interval), (4, 8, 4), "post 0 is the request asked for");
    assert_eq!(posts.len(), 3, "the premise: 12 passes at K = 4");
    assert_eq!(posts.iter().map(|p| p.index).collect::<Vec<_>>(), vec![1, 2, 3], "one post per trench, in order");
    // Pass 3 is the first to draw: trench 1 posts one id, trench 2 four, trench 3 the last three (its last pass draws
    // nothing).
    assert_eq!(posts.iter().map(|p| p.tokens.len()).collect::<Vec<_>>(), vec![1, 4, 3], "the ids each trench's passes draw");
    let (rc, log) = kanonic(&["challenge", "--posts", &format!("{OUT}/honest")]);
    assert!(rc == 0 && log.contains("NO DIVERGENCE"), "the honest posts replay: {log}");
    // A garbage state root at position 8, the end of trench 2.
    let (rc, log) = run("garbage", Some("garbage-root:8"));
    assert_eq!(rc, 0, "the seeded claim is published: {log}");
    let (rc, log) = kanonic(&["challenge", "--posts", &format!("{OUT}/garbage")]);
    assert!(rc == 1 && log.contains("DIVERGENCE Ops { trench: 2"), "a garbage state root at its trench: {log}");
    // A substituted token at position 6 (drawn by pass 5, in trench 2); the run continues from it.
    let (rc, log) = run("token", Some("token:6"));
    assert_eq!(rc, 0, "the seeded claim is published: {log}");
    let (rc, log) = kanonic(&["challenge", "--posts", &format!("{OUT}/token")]);
    assert!(rc == 1 && log.contains("DIVERGENCE Token { trench: 2, pass: 5"), "a substituted token at its pass: {log}");
    // A post removed from the middle: the stream is refused at the gap, by name.
    std::fs::remove_file(root().join(format!("{OUT}/honest/post-2.bin"))).expect("remove post 2");
    let (rc, log) = kanonic(&["challenge", "--posts", &format!("{OUT}/honest")]);
    assert!(rc == 2 && log.contains("INCOMPLETE POSTS: 1 post(s) accepted"), "a missing post: {log}");
}
