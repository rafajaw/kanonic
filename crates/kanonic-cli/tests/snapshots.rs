//! The operator's snapshots through the binary. `kanonic claim --snapshot-every 2 --snapshots-dir D` writes one
//! snapshot per even position. Each one's pass matches its name, and every trench recomputed from a snapshot at or
//! before its start is the trench the operator kept and posted. Run from the repository root, like every binary here.

mod common;

use kanonic_dispute::layout::{Node, Shape, TrenchDigests};
use kanonic_dispute::play::trench_from;
use kanonic_dispute::posts::PostStream;
use kanonic_dispute::play::Snapshot;
use std::path::{Path, PathBuf};
use std::process::Command;

const OUT: &str = "out/snapshots";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the repository root")
}

#[test]
fn the_claim_writes_its_snapshots() {
    kanonic_dispute::honest::ensure_fixture();
    let _ = std::fs::remove_dir_all(root().join(OUT));
    std::fs::create_dir_all(root().join(OUT)).expect("the test's directory");
    let (states, posts, kept) = (format!("{OUT}/states"), format!("{OUT}/posts"), format!("{OUT}/kept"));
    let out = Command::new(env!("CARGO_BIN_EXE_kanonic"))
        .args(common::explicit(&["claim", "--positions", "9", "--state-commit-interval", "4", "--snapshot-every", "2", "--snapshots-dir", &states, "--posts", &posts, "--trenches-dir", &kept]))
        .current_dir(root())
        .output()
        .expect("run kanonic");
    assert!(out.status.success(), "the claim: {}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let model = kanonic_dispute::honest::load_model_rooted();
    let dims = kanonic_dispute::honest::dims_from_config(&model.cfg);
    // The posts, accepted as a chain would accept them.
    let read = |dir: &str, name: String| std::fs::read(root().join(dir).join(name));
    let request = kanonic_dispute::wire::decode_request(&read(&posts, "post-0.bin".into()).expect("post 0")).expect("the request decodes");
    let mut stream = PostStream::new(request, model.cfg.eos_token_id, model.cfg.vocab_size as u64).expect("an admitted cadence");
    while let Ok(b) = read(&posts, format!("post-{}.bin", stream.posts().len() + 1)) {
        stream.accept(kanonic_dispute::wire::decode_post(&b).expect("a post decodes")).expect("an honest post");
    }
    assert!(stream.is_complete() && stream.passes() == Some(9) && stream.posts().len() == 3, "the premise: nine passes in three trenches");
    // One snapshot per even position, each named by its pass.
    let want: Vec<u64> = (0..=9).filter(|t| t % 2 == 0).collect();
    let mut names: Vec<String> = std::fs::read_dir(root().join(&states)).expect("the states").map(|e| e.expect("entry").file_name().into_string().expect("utf-8")).collect();
    names.sort_by_key(|s| s.trim_start_matches("snapshot-").trim_end_matches(".bin").parse::<u64>().unwrap_or(u64::MAX));
    assert_eq!(names, want.iter().map(|t| format!("snapshot-{t}.bin")).collect::<Vec<_>>(), "one snapshot per even position");
    let snapshots: Vec<Snapshot> = want
        .iter()
        .map(|t| {
            let raw = read(&states, format!("snapshot-{t}.bin")).expect("read");
            let s = Snapshot::from_bytes(&raw, &dims).expect("parses");
            assert_eq!(s.pass, *t, "snapshot-{t}.bin holds pass {}", s.pass);
            assert_eq!(raw.len(), 8 + s.state.serialize().len(), "snapshot-{t}.bin is pass and state only");
            assert!(Snapshot::from_bytes(&raw[..raw.len() - 1], &dims).is_none(), "snapshot-{t}.bin one byte short must be refused");
            assert!(Snapshot::from_bytes(&[raw.as_slice(), &[0u8]].concat(), &dims).is_none(), "snapshot-{t}.bin with a trailing byte must be refused");
            s
        })
        .collect();
    // Every trench, recomputed from every snapshot at or before its start, is the kept one, whose root is the post's.
    let mut recomputed = 0usize;
    for post in stream.posts() {
        let j = post.index;
        let passes = stream.trench_passes(j).expect("an accepted trench");
        let mine = TrenchDigests::from_bytes(&read(&kept, format!("trench-{j}.bin")).expect("the kept trench")).expect("parses");
        let shape = Shape { passes: passes.end - passes.start, layers: model.cfg.num_hidden_layers as u32, block: model.cfg.attn_res_block_size };
        assert!(mine.fits(&shape), "trench {j}: the kept digests are of its shape");
        assert_eq!(shape.digest(&mine.data(), Node::Ops), post.ops_root, "trench {j}: the kept digests hash to the posted root");
        for s in snapshots.iter().filter(|s| s.pass <= passes.start) {
            let (_, got) = trench_from(&model, &stream, s.pass, &s.state, j).expect("a trench from a snapshot at or before its start");
            assert_eq!(got, mine, "trench {j} from snapshot {}", s.pass);
            recomputed += 1;
        }
    }
    assert_eq!(recomputed, 1 + 3 + 5, "the premise: trench 1 from snapshot 0; trench 2 from 0, 2, 4; trench 3 from 0 … 8");
}
