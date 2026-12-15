//! Concurrent FIRST generation of one fixture, from threads of one process (what a test binary run with more
//! than one thread does on a fresh clone). Every caller must get the same complete fixture.

use std::path::PathBuf;
use std::sync::{Arc, Barrier};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("repo root")
}

#[test]
fn concurrent_first_generation_gives_every_caller_the_same_fixture() {
    let root = repo_root().join("out/fixture-race-test");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("out")).expect("a fresh root");
    let n = 4;
    let gate = Arc::new(Barrier::new(n));
    let threads: Vec<_> = (0..n)
        .map(|_| {
            let (root, gate) = (root.clone(), gate.clone());
            std::thread::spawn(move || {
                gate.wait(); // all four find the fixture missing at the same moment
                kanonic_fixture::ensure(&root, kanonic_fixture::Experts::Packed, true)
            })
        })
        .collect();
    let dirs: Vec<PathBuf> = threads.into_iter().map(|t| t.join().expect("no generation panicked")).collect();
    assert!(dirs.iter().all(|d| *d == dirs[0]), "every caller gets the same directory: {dirs:?}");
    let got = std::fs::read(dirs[0].join("commit.json")).expect("commit.json exists");

    // The control: a serial generation in another fresh root commits to the same root.
    let serial = repo_root().join("out/fixture-race-test-serial");
    let _ = std::fs::remove_dir_all(&serial);
    std::fs::create_dir_all(serial.join("out")).expect("a fresh root");
    let want = std::fs::read(kanonic_fixture::ensure(&serial, kanonic_fixture::Experts::Packed, true).join("commit.json"))
        .expect("serial commit.json");
    assert_eq!(got, want, "the concurrent fixture's commitment equals a serial generation's");
    let leftovers: Vec<_> = std::fs::read_dir(root.join("out"))
        .expect("out")
        .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
        .filter(|n| n.contains(".tmp-"))
        .collect();
    assert!(leftovers.is_empty(), "no temporary directory is left behind: {leftovers:?}");
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&serial);
}
