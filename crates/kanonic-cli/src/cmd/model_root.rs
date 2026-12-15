//! The weight commitment (spec §3.5): every file the machine reads (`config.json`, the index, every `*.safetensors`)
//! committed by its plain BLAKE3 hash (what `b3sum` prints), its name and its length; `model_root` is the list of
//! those entries in byte-wise name order. Raw stored bytes are committed: no safetensors parsing.
//!
//! With `--nodes FILE` it also writes the model's Merkle nodes file (`kanonic_commit::merkle_nodes_file`: the magic, the
//! model root, the node count, then each weight file's 1 MiB nodes), from the same pass that hashes the files. A referee that keeps no
//! weights loads it once beside `commit.json` and checks every byte it fetches against it.
//!
//! Usage: kanonic model-root <checkpoint-dir> [--out <commit.json>] [--nodes <merkle-nodes.bin>]

use std::fs;
use std::path::PathBuf;

use kanonic_commit::commit_checkpoint_with_nodes;

pub fn main() {
    let usage = "usage: kanonic model-root <checkpoint-dir> [--out <commit.json>] [--nodes <merkle-nodes.bin>]";
    let dir = PathBuf::from(crate::args().nth(1).filter(|d| !d.starts_with("--")).unwrap_or_else(|| {
        eprintln!("{usage}");
        std::process::exit(2)
    }));
    let a = crate::parse_flags(2);
    kanonic_dispute::honest::refuse_unknown_flags(&a, &[&["nodes", "out"][..], crate::RUN_FLAGS].concat(), "kanonic model-root");
    crate::apply_run_flags(&a, "kanonic model-root");
    let (out, nodes_out) = (a.get("out").map(PathBuf::from), a.get("nodes").map(PathBuf::from));

    let t0 = std::time::Instant::now();
    let (commitment, nodes) = commit_checkpoint_with_nodes(&dir).expect("commit checkpoint");
    for file in &commitment.files {
        println!(
            "{}  {}  ({} bytes, {:.1}s)",
            file.blake3.to_hex(),
            file.name,
            file.bytes,
            t0.elapsed().as_secs_f32()
        );
    }
    println!(
        "model_root {}  ({} files)",
        blake3::Hash::from_bytes(commitment.model_root).to_hex(),
        commitment.files.len()
    );

    if let Some(out) = out {
        fs::write(&out, serde_json::to_string_pretty(&commitment.to_json()).unwrap()).expect("write roots");
        println!("wrote {}", out.display());
    }
    if let Some(path) = nodes_out {
        fs::write(&path, &nodes).expect("write the Merkle nodes file");
        println!("wrote {} ({} bytes)", path.display(), nodes.len());
    }
}
