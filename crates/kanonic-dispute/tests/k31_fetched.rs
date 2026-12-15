//! What a referee that keeps no weights FETCHES at K3.1 Pro's scale (opt-in: `--ignored`; this repository
//! ships no weights). One piece per process, so that the peak memory is that piece's.
//!
//! The environment:
//! - `K3Q_K31_FETCH`: a directory holding K3.1 Pro's `config.json`, its index, the shards of the pieces asked for, and
//!   a commitment of exactly those files with its Merkle nodes file (`kanonic model-root DIR --out DIR/commit.json --nodes
//!   DIR/merkle-nodes.bin`). The measurement pins that commitment's root: a partial commitment, made locally.
//! - `K3Q_K31_PIECE`: `attn:L`, `ffn:L` (its eager tensors, then 16 experts spread over the layer's, each decoded),
//!   `head`, or `row:T` (one embedding row).
//! - `K3Q_K31_KEEP` (optional): a keep directory. Its first run keeps the package and the small files;
//!   a later run fetches only the piece's weights.
//!
//! It prints, for the piece: the first load's time (the nodes folded and checked), the bytes of the tensors it reads,
//! the bytes fetched for them (1 MiB groups, each checked) and their ratio, the bytes of the model's own small files
//! (the config and the index) fetched once, the load's time and the peak resident memory. Every piece but the head
//! is also loaded from the directory and compared, operand for operand (the head's two copies would double its 4.7 GB
//! peak).

use std::collections::BTreeSet;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use kanonic_commit::{CheckpointCommitment, DirSource, VerifiedFiles, COMMITMENT_FILE};
use kanonic_load::config::K3Config;
use kanonic_load::safetensors_io::SafeTensorsFile;
use kanonic_load::weights::{canonical_name, layer_half, layer_index, load_weights_from, load_weights_with, Globals, LayerHalf, LoadOptions, Operand, WeightStore, EMBED_TOKENS};

fn peak_rss_mb() -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find_map(|l| l.strip_prefix("VmHWM:")).and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok()).map_or(0, |kb| kb / 1024)
}

fn same(a: &WeightStore, b: &WeightStore) -> bool {
    let op = |x: &Operand, y: &Operand| match (x, y) {
        (Operand::Int16(x), Operand::Int16(y)) => x.shape == y.shape && x.q == y.q && x.e_rows == y.e_rows && x.per_tensor == y.per_tensor,
        (Operand::Mxfp4(x), Operand::Mxfp4(y)) => x.shape == y.shape && x.doubled() == y.doubled() && x.scale_exps == y.scale_exps,
        _ => false,
    };
    a.tensors.len() == b.tensors.len()
        && a.tensors.iter().all(|(k, x)| b.tensors.get(k).is_some_and(|y| op(x, y)))
        && a.embed_rows.as_ref().map(|r| &r.rows) == b.embed_rows.as_ref().map(|r| &r.rows)
}

#[test]
#[ignore = "needs K3.1 Pro's shards and a local commitment of them (K3Q_K31_FETCH, K3Q_K31_PIECE)"]
fn k31_one_piece_fetched() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k} (see the module doc)"));
    let dir = std::path::PathBuf::from(var("K3Q_K31_FETCH"));
    let piece = var("K3Q_K31_PIECE");
    let cfg = K3Config::from_file(&dir.join("config.json")).expect("the config");
    let c = CheckpointCommitment::read_json(&dir.join(COMMITMENT_FILE)).expect("the local commitment");
    let nodes: u64 = c.files.iter().filter(|f| f.bytes > kanonic_commit::MERKLE_NODES_GROUP).map(|f| f.bytes.div_ceil(kanonic_commit::MERKLE_NODES_GROUP)).sum();

    let t = Instant::now();
    let keep = std::env::var_os("K3Q_K31_KEEP");
    let sources: Vec<Box<dyn kanonic_commit::WeightSource>> = vec![Box::new(DirSource(dir.clone()))];
    let vf = Arc::new(match &keep {
        Some(k) => VerifiedFiles::first_load_kept(&c.model_root, k, sources),
        None => VerifiedFiles::first_load(&c.model_root, sources),
    }.expect("the first load"));
    let first_load_s = t.elapsed().as_secs_f64();
    let fetched = || vf.fetched_bytes.load(Ordering::Relaxed);
    // The small files (the config, the index) once: a load that holds nothing.
    let _ = load_weights_from(vf.clone(), &cfg, &LoadOptions { layers: Some(BTreeSet::new()), globals: Globals::None, ..Default::default() }).expect("the small files");
    let small = fetched();

    let (layers, globals, half, experts) = match piece.split_once(':') {
        Some(("attn", l)) => (BTreeSet::from([l.parse::<usize>().expect("a layer")]), Globals::None, Some(LayerHalf::Attn), false),
        Some(("ffn", l)) => (BTreeSet::from([l.parse::<usize>().expect("a layer")]), Globals::None, Some(LayerHalf::Ffn), true),
        Some(("row", t)) => (BTreeSet::new(), Globals::EmbedRows([t.parse::<usize>().expect("a row")].into()), None, false),
        None if piece == "head" => (BTreeSet::new(), Globals::Head, None, false),
        _ => panic!("K3Q_K31_PIECE: attn:L, ffn:L, head or row:T, not {piece:?}"),
    };
    let opts = LoadOptions { layers: Some(layers.clone()), globals: globals.clone(), half, ..Default::default() };

    // The bytes of the stored tensors the piece reads (an expert's only when it is decoded, below).
    let index: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json")).expect("the index")).expect("json");
    let map = index["weight_map"].as_object().expect("a weight map");
    let mut shards: BTreeSet<String> = BTreeSet::new();
    let mut tensor_bytes = 0u64;
    for (raw, file) in map {
        let Some(canon) = canonical_name(raw) else { continue };
        let wanted = match layer_index(&canon) {
            Some(l) => layers.contains(&l) && half.is_none_or(|h| layer_half(&canon) == Some(h)) && !canon.contains(".experts."),
            None => match &globals {
                Globals::Head => canon != EMBED_TOKENS,
                _ => false,
            },
        };
        if wanted {
            let file = file.as_str().expect("a file");
            tensor_bytes += SafeTensorsFile::open(&dir.join(file)).expect("its shard").byte_range(raw).expect("its bytes").1.len() as u64;
            shards.insert(file.to_string());
        }
    }
    if let Globals::EmbedRows(rows) = &globals {
        tensor_bytes += rows.len() as u64 * cfg.hidden_size as u64 * 2;
        let raw = map.keys().find(|k| canonical_name(k).as_deref() == Some(EMBED_TOKENS)).expect("the table");
        shards.insert(map[raw].as_str().expect("a file").to_string());
    }

    let t = Instant::now();
    let store = load_weights_from(vf.clone(), &cfg, &opts).expect("the fetched piece");
    let load_s = t.elapsed().as_secs_f64();
    let eager_fetched = fetched() - small;
    let after_load = peak_rss_mb();

    let (mut expert_bytes, mut expert_fetched, mut decoded) = (0u64, 0u64, 0usize);
    if experts {
        let lazy = store.lazy.as_ref().expect("K3.1's experts are packed and lazy");
        let n = cfg.num_experts;
        let pick: BTreeSet<usize> = (0..16).map(|i| i * n / 16).collect();
        let names: Vec<String> = lazy
            .names()
            .filter(|k| k.split(".experts.").nth(1).and_then(|r| r.split('.').next()).and_then(|e| e.parse::<usize>().ok()).is_some_and(|e| pick.contains(&e)))
            .cloned()
            .collect();
        assert_eq!(names.len(), 16 * 3, "16 experts, three matrices each: {names:?}");
        let local = load_weights_with(&dir, &cfg, &opts).expect("the local piece");
        let before = fetched();
        for name in &names {
            let info = lazy.info(name).expect("its info").clone();
            let shard = SafeTensorsFile::open(&dir.join(&info.file)).expect("its shard");
            expert_bytes += [&info.raw_packed, &info.raw_scale].iter().map(|r| shard.byte_range(r).expect("its bytes").1.len() as u64).sum::<u64>();
            let got = lazy.decode_uncached(name).expect("the fetched decode");
            let want = local.lazy.as_ref().expect("local experts").decode_uncached(name).expect("the local decode");
            assert!(got.doubled() == want.doubled() && got.scale_exps == want.scale_exps, "{name}: the fetched expert differs");
            decoded += 1;
        }
        expert_fetched = fetched() - before;
    }
    if piece != "head" {
        let local = load_weights_with(&dir, &cfg, &opts).expect("the local piece");
        assert!(same(&store, &local), "{piece}: the fetched piece differs from the local one");
    }
    // Each shard's header: its 8-byte length and the JSON it gives.
    let header_bytes: u64 = shards
        .iter()
        .map(|f| {
            let mut b = [0u8; 8];
            std::io::Read::read_exact(&mut std::fs::File::open(dir.join(f)).expect("its shard"), &mut b).expect("its length");
            8 + u64::from_le_bytes(b)
        })
        .sum();
    let ratio = |f: u64, b: u64| if b == 0 { 0.0 } else { f as f64 / b as f64 };
    // The index is held for the process after its first read, so the piece's load fetches only its weights
    // and its shard's header; `small_fetched` is the config and the index (0 when they come from a keep directory).
    let net = eager_fetched;
    println!(
        "K31FETCH piece={piece} kept={} nodes={nodes} first_load_s={first_load_s:.3} small_fetched={small} shards={} header_bytes={header_bytes} tensor_bytes={tensor_bytes} eager_fetched={eager_fetched} net_fetched={net} net_ratio={:.4} experts={decoded} expert_bytes={expert_bytes} expert_fetched={expert_fetched} expert_ratio={:.4} load_s={load_s:.2} peak_mb_after_load={after_load} peak_mb={}",
        keep.is_some(),
        shards.len(),
        ratio(net, tensor_bytes),
        ratio(expert_fetched, expert_bytes),
        peak_rss_mb()
    );
}
