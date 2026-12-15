//! **An honest early stop, end to end through the binary.** A reply that ends at the stop token before
//! `max_output_tokens` is a complete claim. `kanonic claim` must post it: one pass per consumed token, no token after
//! the stop, a last post with no id where the stop token is drawn on a trench's last pass, and the challenger must
//! replay it exactly.
//!
//! The synthetic fixture's untrained weights never draw the stop token, so the test builds a VARIANT checkpoint. It is
//! a COPY of the fixture whose `lm_head` row for the stop token is exactly twice the row of the token the fixture
//! draws greedily after the prompt. Doubling a bf16 value is exact: its exponent moves by one. The stop token's logit
//! is then about twice the maximum, so the honest greedy draw after the prompt IS the stop token, and everything else
//! is the fixture. The variant is checked to draw it (a premise), not assumed to.
//!
//! The fixture's files are hard-linked across output directories, so they are copied, never written in place. Run
//! from the repository root, like every binary here.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

const OUT: &str = "out/early-stop";
const PROMPT: &str = "4";

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the repository root")
}

/// One `kanonic` subcommand from the repository root, stdout and stderr to `log`; its exit code.
fn kanonic(root: &Path, args: &[&str], log: &Path) -> i32 {
    let f = std::fs::File::create(log).unwrap_or_else(|e| panic!("{}: {e}", log.display()));
    Command::new(common::bin_path(args))
        .args(common::explicit(args))
        .current_dir(root)
        .stdout(f.try_clone().expect("clone the log"))
        .stderr(f)
        .status()
        .unwrap_or_else(|e| panic!("kanonic {args:?}: {e}"))
        .code()
        .unwrap_or(-1)
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

/// The posts in `dir`: post 0 decoded as the request, then posts 1, 2, … until one is missing.
fn posts_in(dir: &Path) -> (kanonic_dispute::request::InferenceRequest, Vec<kanonic_dispute::posts::TrenchPost>) {
    let request = kanonic_dispute::wire::decode_request(&std::fs::read(dir.join("post-0.bin")).expect("post 0")).expect("the request decodes");
    let mut posts = Vec::new();
    while let Ok(b) = std::fs::read(dir.join(format!("post-{}.bin", posts.len() + 1))) {
        posts.push(kanonic_dispute::wire::decode_post(&b).expect("a post decodes"));
    }
    (request, posts)
}

/// Exactly 2·x for a finite bf16 word: zero stays zero, a subnormal's mantissa shifts (into the first normal binade
/// when it carries), a normal's exponent moves by one.
fn bf16_double(w: u16) -> u16 {
    let (sign, exp, mant) = (w & 0x8000, (w >> 7) & 0xFF, w & 0x7F);
    match exp {
        0 => {
            let m = mant << 1;
            sign | if m & 0x80 != 0 { (1 << 7) | (m & 0x7F) } else { m }
        }
        1..=253 => sign | ((exp + 1) << 7) | mant,
        _ => panic!("bf16 word {w:#06x} would overflow, or is not finite"),
    }
}

#[test]
fn bf16_doubling_is_exact() {
    for w in [0x0000u16, 0x8000, 0x0001, 0x0040, 0x007F, 0x3F80, 0xBF80, 0x3FC0, 0x7EFF] {
        let x = f32::from_bits((w as u32) << 16);
        let y = f32::from_bits((bf16_double(w) as u32) << 16);
        assert_eq!(y, 2.0 * x, "{w:#06x}: {x} doubled is {y}");
    }
}

#[test]
fn an_honest_early_stop_is_published_and_replays() {
    let root = repo_root();
    kanonic_dispute::honest::ensure_fixture();
    let out = root.join(OUT);
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&out).expect("the test's output directory");
    let fixture = root.join(kanonic_machine::fixture::DIR);
    let cfg = kanonic_load::config::K3Config::from_file(&fixture.join("config.json")).expect("the fixture's config");
    let stop = cfg.eos_token_id.expect("the fixture names a stop token");

    // 1. The token the FIXTURE draws greedily after the prompt.
    let rc = kanonic(&root, &["claim", "--prompt", PROMPT, "--generate", "1", "--temp", "0", "--posts", &format!("{OUT}/first")], &out.join("first.log"));
    assert_eq!(rc, 0, "the fixture's own claim: {}", read(&out.join("first.log")));
    let drawn: Vec<usize> = posts_in(&out.join("first")).1.iter().flat_map(|p| p.tokens.clone()).collect();
    assert_eq!(drawn.len(), 1, "the premise: one generated token");
    let g = drawn[0];
    assert_ne!(g, stop, "the premise: the fixture itself does not stop here");

    // 2. The variant, a COPY: the stop token's head row is twice row g.
    let variant = out.join("ckpt");
    std::fs::create_dir_all(&variant).expect("the variant's directory");
    for name in ["config.json", "model.safetensors", "model.safetensors.index.json"] {
        std::fs::copy(fixture.join(name), variant.join(name)).unwrap_or_else(|e| panic!("copy {name}: {e}"));
    }
    let shard = variant.join("model.safetensors");
    let mut bytes = std::fs::read(&shard).expect("the variant's shard");
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + header_len]).expect("the safetensors header");
    // The raw name carries the publisher's prefix (the loader strips it): exactly one entry is the head.
    let heads: Vec<&String> = header.as_object().expect("the header").keys().filter(|k| *k == "lm_head.weight" || k.ends_with(".lm_head.weight")).collect();
    assert_eq!(heads.len(), 1, "the premise: one head tensor, got {heads:?}");
    let t = &header[heads[0].as_str()];
    assert_eq!(t["dtype"], "BF16", "the premise: the head is stored as bf16");
    let cols = t["shape"][1].as_u64().expect("the head's width") as usize;
    let base = 8 + header_len + t["data_offsets"][0].as_u64().expect("the head's offset") as usize;
    let row = |r: usize| base + r * cols * 2;
    for j in 0..cols {
        let w = u16::from_le_bytes([bytes[row(g) + 2 * j], bytes[row(g) + 2 * j + 1]]);
        bytes[row(stop) + 2 * j..row(stop) + 2 * j + 2].copy_from_slice(&bf16_double(w).to_le_bytes());
    }
    std::fs::write(&shard, &bytes).expect("write the variant's shard");
    let commit = format!("{OUT}/ckpt-commit.json");
    let nodes = format!("{OUT}/ckpt-merkle-nodes.bin");
    let rc = kanonic(&root, &["model-root", &format!("{OUT}/ckpt"), "--out", &commit, "--nodes", &nodes], &out.join("commit.log"));
    assert_eq!(rc, 0, "the variant's commitment: {}", read(&out.join("commit.log")));
    // The Merkle nodes file the binary wrote passes the referee's first-load check against the commitment it
    // wrote: its magic, its root, its length, and every file's nodes folding to the committed hash.
    let c = kanonic_commit::CheckpointCommitment::read_json(&root.join(&commit)).expect("the variant's commitment");
    let node_bytes = std::fs::read(root.join(&nodes)).expect("the variant's Merkle nodes file");
    kanonic_commit::parse_merkle_nodes(&c, &c.model_root, &node_bytes).expect("the binary's Merkle nodes file checks against its commitment");
    let ckpt = format!("{OUT}/ckpt");
    let root_hex = common::root_hex_of(&root.join(&commit));
    let machine: [&str; 6] = ["--model", &ckpt, "--commitment", &commit, "--model-root", &root_hex];

    // 3. The honest claim on the variant: up to 4 generated tokens, greedy. The first draw is the stop token. At K = 1
    // every pass is a trench: five posts, the fourth holding the stop token and the fifth, the pass that consumes it,
    // nothing. At K = 4 the stop token is drawn on trench 1's last pass, so post 2 carries no id. At K = 3 it is drawn
    // mid-trench, in trench 2.
    for (k, want) in [("1", vec![vec![], vec![], vec![], vec![stop], vec![]]), ("4", vec![vec![stop], vec![]]), ("3", vec![vec![], vec![stop]])] {
        let dir = format!("{OUT}/posts-{k}");
        let mut args = vec!["claim", "--prompt", PROMPT, "--generate", "4", "--temp", "0", "--state-commit-interval", k, "--posts", &dir];
        args.extend(machine.iter().copied());
        let rc = kanonic(&root, &args, &out.join(format!("posts-{k}.log")));
        assert_eq!(rc, 0, "K = {k}: kanonic claim on an honest early stop must post it:\n{}", read(&out.join(format!("posts-{k}.log"))));
        let (request, posts) = posts_in(&root.join(&dir));
        assert_eq!(request.max_output_tokens, 4, "K = {k}: the client's bound stays the requested one");
        let ids: Vec<Vec<usize>> = posts.iter().map(|p| p.tokens.clone()).collect();
        assert_eq!(ids, want, "K = {k}: one generated token, the stop token, in its drawing pass's trench, and nothing after it");
        // 4. The challenger accepts the posts as complete and replays them exactly.
        let mut args = vec!["challenge", "--posts", &dir];
        args.extend(machine.iter().copied());
        let rc = kanonic(&root, &args, &out.join(format!("posts-{k}-challenge.log")));
        let log = read(&out.join(format!("posts-{k}-challenge.log")));
        assert!(rc == 0 && log.contains("complete") && log.contains("NO DIVERGENCE"), "K = {k}: the posts at the stop replay: {log}");
    }
}
