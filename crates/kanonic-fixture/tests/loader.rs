//! The loader on the synthetic K3.1 fixture:
//!
//! - the index path equals the single-file path, including the LAZY packed experts.
//! - the lazy expert source's LRU, counted, on the fixture's packed experts (K3.1's storage).
//! - **`A_log`**: the loader keeps each KDA layer's raw words, and the model refuses a non-finite one by name.
//! - a load by HALF: the two halves of a layer partition its whole load, and a per-layer
//!   family neither half names is refused.

use kanonic_load::config::{K3Config, LayerKind};
use kanonic_load::safetensors_io::{write_subset, SafeTensorsFile};
use kanonic_load::weights::{attn_marker, ffn_marker, layer_half, load_weights, load_weights_from, load_weights_with, LayerHalf, LoadOptions, Operand};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("repo root")
}

/// A tiny checkpoint for the inventory seeds: the fixture's config, shards holding the named one-element BF16
/// tensors, and an index mapping `map` (name -> file). Only the inventory is under test: the load stops there.
fn tiny_checkpoint(dir: &Path, shards: &[(&str, &[&str])], map: &[(&str, &str)]) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).expect("the tiny checkpoint's directory");
    std::fs::copy(fixture().join("config.json"), dir.join("config.json")).expect("the config");
    for (file, names) in shards {
        let mut header = serde_json::Map::new();
        for (i, n) in names.iter().enumerate() {
            header.insert(n.to_string(), serde_json::json!({"dtype": "BF16", "shape": [1], "data_offsets": [2 * i, 2 * i + 2]}));
        }
        let h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
        bytes.extend(&h);
        bytes.extend(vec![0u8; 2 * names.len()]);
        std::fs::write(dir.join(file), bytes).expect("a tiny shard");
    }
    let wm: serde_json::Map<String, serde_json::Value> = map.iter().map(|(n, f)| (n.to_string(), serde_json::json!(f))).collect();
    std::fs::write(dir.join("model.safetensors.index.json"), serde_json::to_vec(&serde_json::json!({"metadata": {}, "weight_map": wm})).unwrap())
        .expect("the index");
}

/// The checkpoint's inventory is checked before any tensor is read, and each defect is refused BY NAME: the index
/// naming a file outside the directory; two raw names loading as one logical operand (with and without the
/// publisher's prefix; a plain expert weight beside its packed twin); a shard header holding a tensor the index does not
/// map to it; the index mapping a tensor to a shard whose header lacks it; and a scale with no packed twin, a
/// second scale of one operand, a packed tensor with no scale, a scale in another shard than its tensor. Each case
/// breaks ONE rule (a test never pins which of several failing rules is named: the orderless rule).
#[test]
fn the_inventory_refuses_each_defect_by_name() {
    let cfg = K3Config::from_file(&fixture().join("config.json")).expect("config");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../out/loader-inventory");
    let norm = "model.norm.weight";
    let w1 = "model.layers.1.block_sparse_moe.experts.0.w1.weight";
    let w1p = "model.layers.1.block_sparse_moe.experts.0.w1.weight_packed";
    let w1s = "model.layers.1.block_sparse_moe.experts.0.w1.weight_scale";
    let w1s_prefixed = "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_scale";
    let cases: Vec<(&str, Vec<(&str, Vec<&str>)>, Vec<(&str, &str)>, &str)> = vec![
        ("outside the directory", vec![("a.safetensors", vec![norm])], vec![(norm, "../a.safetensors")], "not a safetensors file of the checkpoint's directory"),
        ("a path, not a name", vec![("a.safetensors", vec![norm])], vec![(norm, "sub/a.safetensors")], "not a safetensors file of the checkpoint's directory"),
        ("prefixed and bare", vec![("a.safetensors", vec![norm, "language_model.model.norm.weight"])],
            vec![(norm, "a.safetensors"), ("language_model.model.norm.weight", "a.safetensors")], "which both load as `model.norm.weight`"),
        ("plain beside packed", vec![("a.safetensors", vec![w1, w1p, w1s])], vec![(w1, "a.safetensors"), (w1p, "a.safetensors"), (w1s, "a.safetensors")], "which both load as"),
        // The scales, which the inventory read past.
        ("a scale of no tensor", vec![("a.safetensors", vec![norm, w1s])], vec![(norm, "a.safetensors"), (w1s, "a.safetensors")], "a scale of no tensor"),
        ("a second scale of one operand", vec![("a.safetensors", vec![w1p, w1s, w1s_prefixed])],
            vec![(w1p, "a.safetensors"), (w1s, "a.safetensors"), (w1s_prefixed, "a.safetensors")], "a scale of no tensor"),
        ("a packed tensor with no scale", vec![("a.safetensors", vec![w1p])], vec![(w1p, "a.safetensors")], "weight_scale` beside it"),
        ("a scale in another shard", vec![("a.safetensors", vec![w1p]), ("b.safetensors", vec![w1s])],
            vec![(w1p, "a.safetensors"), (w1s, "b.safetensors")], "lie in one shard"),
        ("a header holds more", vec![("a.safetensors", vec![norm, "model.extra.weight"])], vec![(norm, "a.safetensors")], "which the index does not map to it"),
        ("the index maps more", vec![("a.safetensors", vec![norm])], vec![(norm, "a.safetensors"), ("model.layers.0.input_layernorm.weight", "a.safetensors")], "whose header lacks it"),
    ];
    for (i, (what, shards, map, want)) in cases.iter().enumerate() {
        let dir = root.join(format!("case{i}"));
        let shards: Vec<(&str, &[&str])> = shards.iter().map(|(f, n)| (*f, n.as_slice())).collect();
        tiny_checkpoint(&dir, &shards, map);
        let err = load_weights(&dir, &cfg).err().unwrap_or_else(|| panic!("{what}: the load was accepted"));
        assert!(err.contains(want), "{what}: refused, but not by name: {err}");
    }
    let _ = std::fs::remove_dir_all(&root);
}

fn fixture() -> PathBuf {
    kanonic_fixture::ensure(&repo_root(), kanonic_fixture::Experts::Packed, true)
}

fn same_operand(a: &Operand, b: &Operand) -> bool {
    match (a, b) {
        (Operand::Int16(x), Operand::Int16(y)) => {
            x.shape == y.shape && x.rows == y.rows && x.cols == y.cols && x.q == y.q && x.e_rows == y.e_rows && x.per_tensor == y.per_tensor
        }
        (Operand::Mxfp4(x), Operand::Mxfp4(y)) => {
            x.shape == y.shape && x.rows == y.rows && x.cols == y.cols && x.doubled() == y.doubled() && x.scale_exps == y.scale_exps
        }
        _ => false,
    }
}

/// A fresh directory holding `files` hard-linked (copied across devices) from `from`, and `config.json`.
fn dir_with(name: &str, from: &Path, files: &[&str]) -> PathBuf {
    let out = repo_root().join("out").join(name);
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&out).expect("dir");
    for f in files.iter().chain(&["config.json"]) {
        if std::fs::hard_link(from.join(f), out.join(f)).is_err() {
            std::fs::copy(from.join(f), out.join(f)).expect("copy");
        }
    }
    out
}

/// The tensors of a packed expert travel as a PAIR (`weight_packed` + `weight_scale`), as in K3.1 Pro's own index (0 of
/// its 247,296 packed tensors sit in another shard than their scale, at revision `d9e99b0`). The shard key keeps the pair
/// together; every other tensor is its own unit.
fn unit(name: &str) -> &str {
    name.strip_suffix("_packed").or_else(|| name.strip_suffix("_scale")).unwrap_or(name)
}

/// The fixture's single file, cut into 5 shards round-robin by unit (so the two halves of an AttnRes pair land in
/// different files, and packed pairs do not) plus an index, loads to operands identical to the single-file load: the
/// eager operands, the `exp(A_log)` tables and EVERY lazy packed expert, decoded on both sides.
#[test]
fn index_path_equals_single_file_path_on_the_fixture() {
    let fx = fixture();
    let cfg = K3Config::from_file(&fx.join("config.json")).expect("config");
    // The single-file path: no index beside the file (the fixture itself ships a one-file index).
    let single_dir = dir_with("fixture-loader-single", &fx, &["model.safetensors"]);
    assert!(!single_dir.join("model.safetensors.index.json").exists());
    let out = repo_root().join("out/fixture-loader-split");
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&out).expect("split dir");
    let mut src = SafeTensorsFile::open(&fx.join("model.safetensors")).expect("open");
    let names: Vec<String> = src.names().map(String::from).collect();
    let mut units: Vec<&str> = names.iter().map(|n| unit(n)).collect();
    units.dedup(); // `shard_of` takes a unit's FIRST position, so a pair shares a shard even if not adjacent
    const N: usize = 5;
    let shard_of = |n: &str| units.iter().position(|u| *u == unit(n)).expect("a unit") % N;
    let mut map = serde_json::Map::new();
    for i in 0..N {
        let mine: Vec<&str> = names.iter().filter(|n| shard_of(n) == i).map(|n| n.as_str()).collect();
        let fname = format!("model-{:05}-of-{:06}.safetensors", i + 1, N);
        write_subset(&mut src, &mine, &out.join(&fname)).expect("write shard");
        for n in mine {
            map.insert(n.to_string(), serde_json::Value::String(fname.clone()));
        }
    }
    std::fs::write(
        out.join("model.safetensors.index.json"),
        serde_json::to_string(&serde_json::json!({ "metadata": {"total_size": 0}, "weight_map": map })).unwrap(),
    )
    .expect("index");
    std::fs::copy(fx.join("config.json"), out.join("config.json")).expect("config copy");
    // The split is real, not assumed: at least one AttnRes pair is separated, and every packed pair is not.
    let split_pairs = names
        .iter()
        .filter(|n| n.ends_with("_res_norm.weight"))
        .filter(|n| map.get(*n) != map.get(&n.replace("_res_norm.weight", "_res_proj.weight")))
        .count();
    assert!(split_pairs > 0, "the split must separate at least one AttnRes pair across shards");
    let packed: Vec<&String> = names.iter().filter(|n| n.ends_with(".weight_packed")).collect();
    assert!(!packed.is_empty(), "the fixture stores packed experts");
    let shards_used: BTreeSet<&str> = packed.iter().map(|n| map[n.as_str()].as_str().expect("a file name")).collect();
    assert!(shards_used.len() > 1, "the packed experts must spread over several shards");

    let single = load_weights(&single_dir, &cfg).expect("single-file load");
    let sharded = load_weights(&out, &cfg).expect("index load");
    assert_eq!(single.tensors.len(), sharded.tensors.len(), "operand count");
    assert_eq!(single.a_log_words, sharded.a_log_words, "the raw A_log words");
    for (name, a) in &single.tensors {
        let b = sharded.tensors.get(name).unwrap_or_else(|| panic!("index load lacks `{name}`"));
        assert!(same_operand(a, b), "operand `{name}` differs between the single-file and index loads");
    }
    let (ls, lx) = (single.lazy.as_ref().expect("lazy experts"), sharded.lazy.as_ref().expect("lazy experts"));
    let (ns, nx): (Vec<&String>, Vec<&String>) = (ls.names().collect(), lx.names().collect());
    assert_eq!(ns, nx, "the two loads name different lazy experts");
    assert_eq!(ns.len(), packed.len(), "one lazy operand per packed tensor");
    for name in &ns {
        let (a, b) = (ls.decode_uncached(name).expect("decode"), lx.decode_uncached(name).expect("decode"));
        assert!(
            same_operand(&Operand::Mxfp4(a.into()), &Operand::Mxfp4(b.into())),
            "lazy expert `{name}` differs between the single-file and index loads"
        );
    }
    println!(
        "P2: {} eager operands and {} lazy experts identical across {N} shards ({split_pairs} AttnRes pairs split)",
        single.tensors.len(),
        ns.len()
    );

    // THE PREMISE, AS A NEGATIVE: a checkpoint that separates one packed expert from its scale is REFUSED, by name. The
    // lazy source reads both from one file, so a split pair must never load. The split is CONSISTENT: the scale really
    // moves into another shard's file (that shard's header holds it and the index maps it there), so the checkpoint's
    // inventory agrees with itself and only the packed-pair rule can refuse it.
    let files: Vec<String> = (1..=N).map(|i| format!("model-{i:05}-of-{N:06}.safetensors")).collect();
    let scale = packed[0].replace(".weight_packed", ".weight_scale");
    let home = map[&scale].as_str().expect("a file name").to_string();
    let other = files.iter().find(|f| **f != home).expect("another shard").clone();
    let bad = repo_root().join("out/fixture-loader-refused");
    let _ = std::fs::remove_dir_all(&bad);
    std::fs::create_dir_all(&bad).expect("the refused split's directory");
    let mut bad_map = map.clone();
    bad_map.insert(scale.clone(), serde_json::Value::String(other.clone()));
    for f in &files {
        if *f == home || *f == other {
            let mine: Vec<&str> = bad_map.iter().filter(|(_, v)| v.as_str() == Some(f.as_str())).map(|(k, _)| k.as_str()).collect();
            write_subset(&mut src, &mine, &bad.join(f)).expect("rewrite a shard");
        } else if std::fs::hard_link(out.join(f), bad.join(f)).is_err() {
            std::fs::copy(out.join(f), bad.join(f)).expect("copy a shard");
        }
    }
    std::fs::copy(fx.join("config.json"), bad.join("config.json")).expect("config copy");
    std::fs::write(
        bad.join("model.safetensors.index.json"),
        serde_json::to_string(&serde_json::json!({ "metadata": {"total_size": 0}, "weight_map": bad_map })).unwrap(),
    )
    .expect("index");
    // Not `expect_err`: on a seeded success it would print the whole store through `Debug` (2.4 GB, measured).
    let err = match load_weights(&bad, &cfg) {
        Ok(_) => panic!("a split packed pair must be refused"),
        Err(e) => e,
    };
    // One rule (a packed tensor and its scale lie in one shard), refused where it is first checked: the inventory, from
    // the index's names, else the load. Which of the two names it is not pinned (the orderless rule).
    assert!(
        err.contains("lie in one shard") || err.contains("packed and scale tensors in different shards"),
        "refused for another reason: {err}"
    );
}

/// The LRU evicts, counted; the cached path equals an uncached decode. On the fixture's layer 1 (8 packed experts).
#[test]
fn lazy_experts_evict_by_count_and_match_an_uncached_decode() {
    let fx = fixture();
    let cfg = K3Config::from_file(&fx.join("config.json")).expect("config");
    let opts = LoadOptions { layers: Some(BTreeSet::from([1usize])), globals: kanonic_load::weights::Globals::None, expert_cache: 4, ..Default::default() };
    let store = load_weights_with(&fx, &cfg, &opts).expect("layer-1 partial load");
    let lazy = store.lazy.as_ref().expect("lazy");
    let name = |e: usize| format!("model.layers.1.block_sparse_moe.experts.{e}.w1.weight");
    for e in 0..6 {
        let _ = store.mxfp4(&name(e)).expect("expert");
    }
    assert_eq!(lazy.decodes.get(), 6, "six distinct experts decode six times");
    assert_eq!(lazy.cached(), 4, "capacity 4 holds four");
    let again = store.mxfp4(&name(0)).expect("expert 0 again");
    assert_eq!(lazy.decodes.get(), 7, "expert 0 was evicted and decodes again — the cache EVICTS");
    let _ = store.mxfp4(&name(5)).expect("expert 5 is still cached");
    assert_eq!(lazy.decodes.get(), 7, "a cached expert does not decode again");
    let fresh = lazy.decode_uncached(&name(0)).expect("uncached decode");
    assert_eq!(again.doubled(), fresh.doubled());
    assert_eq!(again.scale_exps, fresh.scale_exps);
    assert_eq!((again.rows, again.cols), (cfg.moe_intermediate_size, cfg.routed_expert_hidden_size.expect("latent width")));
    // The partial load kept the layer's BF16-side operands and nothing else.
    assert!(store.tensors.contains_key("model.layers.1.self_attn.q_proj.weight"));
    assert!(!store.tensors.contains_key("model.embed_tokens.weight"), "globals are off");
    assert!(store.tensors.keys().all(|k| k.starts_with("model.layers.1.")), "only layer 1");
    println!(
        "layer 1: {} BF16-side operands, {} packed experts lazy, {} decodes",
        store.tensors.len(),
        lazy.names().count(),
        lazy.decodes.get()
    );
}

/// **A lazy expert the store HAS but cannot read** (the referee's own files failing after the load,
/// through a reader with no local path, so nothing is mapped) is the referee's failure: `mxfp4` unwinds with
/// `Unavailable` naming the expert and the error, so the referee could not rule. A `None` there would become a string
/// panic in the machine: a defect at the referee (`Unexpected`), where it could not rule. A name the store does not
/// have is still `None`, and before the failure the same expert reads.
#[test]
fn a_lazy_expert_that_cannot_be_read_is_unavailable_never_none() {
    use kanonic_load::files::{CheckpointFiles, Dir, Unavailable};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    struct Failing {
        inner: Dir,
        fail: Arc<AtomicBool>,
    }
    impl CheckpointFiles for Failing {
        fn has(&self, file: &str) -> bool {
            self.inner.has(file)
        }
        fn len(&self, file: &str) -> kanonic_load::Result<u64> {
            if self.fail.load(Ordering::SeqCst) { Err(format!("{file}: the disk failed")) } else { self.inner.len(file) }
        }
        fn read(&self, file: &str, start: u64, len: u64) -> kanonic_load::Result<Vec<u8>> {
            if self.fail.load(Ordering::SeqCst) { Err(format!("{file}: the disk failed")) } else { self.inner.read(file, start, len) }
        }
    }
    let fx = fixture();
    let cfg = K3Config::from_file(&fx.join("config.json")).expect("config");
    let opts = LoadOptions { layers: Some(BTreeSet::from([1usize])), globals: kanonic_load::weights::Globals::None, expert_cache: 4, ..Default::default() };
    let fail = Arc::new(AtomicBool::new(false));
    let store = load_weights_from(Arc::new(Failing { inner: Dir(fx.clone()), fail: fail.clone() }), &cfg, &opts).expect("layer-1 partial load");
    let name = |e: usize| format!("model.layers.1.block_sparse_moe.experts.{e}.w1.weight");
    assert!(store.lazy.is_some() && store.has_mxfp4(&name(1)), "the premise: a lazy expert of layer 1");
    assert!(store.mxfp4(&name(0)).is_some(), "the control: before the failure an expert reads");
    fail.store(true, Ordering::SeqCst);
    // Not `expect`/`{:?}` on the store: its Debug is gigabytes.
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| store.mxfp4(&name(1)).is_some())) {
        Ok(read) => panic!("a lazy expert that cannot be read returned (Some: {read}); owed Unavailable"),
        Err(p) => match p.downcast_ref::<Unavailable>() {
            Some(u) => assert!(u.0.contains(&name(1)) && u.0.contains("the disk failed"), "Unavailable, but naming {}", u.0),
            None => panic!("a lazy expert that cannot be read unwound with another payload; owed Unavailable"),
        },
    }
    assert!(store.mxfp4("model.layers.1.block_sparse_moe.experts.99999.w1.weight").is_none(), "a name the store does not have");
}

/// exp(A_log) is derived through the spec's `L_alog` from the checkpoint's OWN words: every KDA layer carries one
/// raw word per head, and a non-finite word is refused by the model's constructor, by name: never a panic, never a
/// value. Seeded at the edges: the first layer's first head (NaN) and the last layer's last head (+inf, then -inf).
#[test]
fn a_log_words_are_the_checkpoints_and_a_non_finite_one_is_refused() {
    let fx = fixture();
    let cfg = K3Config::from_file(&fx.join("config.json")).expect("config");
    let kda: Vec<usize> = (0..cfg.num_hidden_layers).filter(|&l| cfg.layer_kind(l) == LayerKind::Kda).collect();
    assert!(!kda.is_empty(), "the fixture has KDA layers");
    let store = load_weights(&fx, &cfg).expect("weights");
    assert_eq!(store.a_log_words.keys().copied().collect::<Vec<_>>(), kda, "every KDA layer carries its A_log words");
    for &l in &kda {
        assert_eq!(store.a_log_words[&l].len(), cfg.linear_attn.num_heads, "layer {l}: one word per head");
    }
    drop(store);
    let (first, last, heads) = (kda[0], *kda.last().unwrap(), cfg.linear_attn.num_heads);
    for (l, h, word) in [(first, 0usize, 0x7FC0u16), (last, heads - 1, 0x7F80), (last, heads - 1, 0xFF80)] {
        let mut store = load_weights(&fx, &cfg).expect("weights");
        let honest = store.a_log_words[&l][h];
        store.a_log_words.get_mut(&l).unwrap()[h] = word;
        assert_ne!(honest, word, "the seed changed the word");
        let err = kanonic_machine::model::Model::new(cfg.clone(), store, kanonic_machine::lut::Luts::from_spec())
            .err()
            .unwrap_or_else(|| panic!("layer {l} head {h}: a non-finite A_log word 0x{word:04x} was accepted"));
        assert!(err.contains("not finite") && err.contains(&format!("layer {l} head {h}")), "{err}");
    }
}

/// On every fixture layer, the Attn and Ffn loads are disjoint and their union is the whole layer's
/// load, name for name and operand for operand, the lazy experts included (all in the FFN half). Each half holds its
/// own marker and not the other's. The fixture's layers cover a dense FFN (0), block starts (0, 4), MLA (3, 7) and KDA.
#[test]
fn the_halves_partition_a_layer() {
    let fx = fixture();
    let cfg = K3Config::from_file(&fx.join("config.json")).expect("config");
    let load = |l: usize, half: Option<LayerHalf>| {
        let opts = LoadOptions { layers: Some(BTreeSet::from([l])), globals: kanonic_load::weights::Globals::None, half, ..Default::default() };
        load_weights_with(&fx, &cfg, &opts).expect("a layer load")
    };
    let lazy_names = |s: &kanonic_load::weights::WeightStore| -> BTreeSet<String> {
        s.lazy.as_ref().map(|z| z.names().map(String::from).collect()).unwrap_or_default()
    };
    let (mut attn_n, mut ffn_n) = (0usize, 0usize);
    for l in 0..cfg.num_hidden_layers {
        let (full, attn, ffn) = (load(l, None), load(l, Some(LayerHalf::Attn)), load(l, Some(LayerHalf::Ffn)));
        assert!(!attn.tensors.is_empty() && !ffn.tensors.is_empty(), "layer {l}: both halves hold tensors");
        for (name, op) in &attn.tensors {
            assert!(!ffn.tensors.contains_key(name), "layer {l}: `{name}` in both halves");
            assert!(full.tensors.get(name).is_some_and(|f| same_operand(f, op)), "layer {l}: `{name}` differs from the full load");
        }
        for (name, op) in &ffn.tensors {
            assert!(full.tensors.get(name).is_some_and(|f| same_operand(f, op)), "layer {l}: `{name}` differs from the full load");
        }
        let union: BTreeSet<&String> = attn.tensors.keys().chain(ffn.tensors.keys()).collect();
        assert_eq!(union, full.tensors.keys().collect::<BTreeSet<_>>(), "layer {l}: the halves' union is the full load");
        assert_eq!(lazy_names(&attn), BTreeSet::new(), "layer {l}: no expert in the attention half");
        assert_eq!(lazy_names(&ffn), lazy_names(&full), "layer {l}: every expert in the FFN half");
        assert_eq!(attn.a_log_words, full.a_log_words, "layer {l}: the A_log words are the attention half's");
        assert!(ffn.a_log_words.is_empty(), "layer {l}: no A_log in the FFN half");
        assert!(attn.tensors.contains_key(&attn_marker(l)) && !attn.tensors.contains_key(&ffn_marker(l)), "layer {l}: Attn markers");
        assert!(ffn.tensors.contains_key(&ffn_marker(l)) && !ffn.tensors.contains_key(&attn_marker(l)), "layer {l}: Ffn markers");
        attn_n += attn.tensors.len();
        ffn_n += ffn.tensors.len() + lazy_names(&ffn).len();
    }
    println!("P5: {} layers partitioned: {attn_n} attention operands, {ffn_n} FFN operands (lazy experts included)", cfg.num_hidden_layers);
}

/// The classifier places each half's families and nothing else, and a load by half REFUSES a
/// per-layer tensor of an unknown family (here a copy of layer 1's input norm under another name, in a second shard),
/// where a whole-layer load keeps it.
#[test]
fn a_load_by_half_refuses_an_unknown_family() {
    assert_eq!(layer_half("model.layers.3.self_attn.indexer.wk.weight"), Some(LayerHalf::Attn));
    assert_eq!(layer_half("model.layers.3.self_attention_res_combined"), Some(LayerHalf::Attn));
    assert_eq!(layer_half("model.layers.3.mlp_res_combined"), Some(LayerHalf::Ffn));
    assert_eq!(layer_half("model.layers.0.mlp.down_proj.weight"), Some(LayerHalf::Ffn));
    assert_eq!(layer_half("model.layers.3.block_sparse_moe.gate.weight"), Some(LayerHalf::Ffn));
    assert_eq!(layer_half("model.layers.3.mystery_norm.weight"), None);
    assert_eq!(layer_half("model.layers.3.mlpx.weight"), None, "a prefix of a family name is not the family");
    assert_eq!(layer_half("lm_head.weight"), None);
    let fx = fixture();
    let cfg = K3Config::from_file(&fx.join("config.json")).expect("config");
    let dir = dir_with("fixture-loader-unknown-family", &fx, &["model.safetensors"]);
    // A second shard holding one tensor under an unknown per-layer family, written by hand (safetensors: an 8-byte
    // header length, the JSON header, the data).
    let mut src = SafeTensorsFile::open(&fx.join("model.safetensors")).expect("open");
    let (info, raw) = src.read_raw("language_model.model.layers.1.input_layernorm.weight").expect("layer 1's input norm");
    let alien = "language_model.model.layers.1.mystery_norm.weight";
    let header = serde_json::json!({ alien: { "dtype": "BF16", "shape": info.shape, "data_offsets": [0, raw.len()] } });
    let mut h = serde_json::to_vec(&header).unwrap();
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&h);
    bytes.extend_from_slice(&raw);
    std::fs::write(dir.join("extra.safetensors"), &bytes).expect("the extra shard");
    let mut map = serde_json::Map::new();
    for n in src.names() {
        map.insert(n.to_string(), serde_json::Value::String("model.safetensors".into()));
    }
    map.insert(alien.to_string(), serde_json::Value::String("extra.safetensors".into()));
    std::fs::write(dir.join("model.safetensors.index.json"), serde_json::to_string(&serde_json::json!({ "weight_map": map })).unwrap()).expect("index");
    let load = |half: Option<LayerHalf>| {
        load_weights_with(&dir, &cfg, &LoadOptions { layers: Some(BTreeSet::from([1usize])), globals: kanonic_load::weights::Globals::None, half, ..Default::default() })
    };
    let whole = load(None).expect("a whole-layer load keeps the unknown family");
    assert!(whole.tensors.contains_key("model.layers.1.mystery_norm.weight"), "the alien tensor is really in the checkpoint");
    for half in [LayerHalf::Attn, LayerHalf::Ffn] {
        match load(Some(half)) {
            Ok(_) => panic!("a load by {half:?} kept or dropped an unknown family unseen"),
            Err(e) => assert!(e.contains("neither half"), "{half:?} refused for another reason: {e}"),
        }
    }
    // Another layer's load by half never reads layer 1's names, so the alien does not reach it.
    let other = load_weights_with(&dir, &cfg, &LoadOptions { layers: Some(BTreeSet::from([2usize])), globals: kanonic_load::weights::Globals::None, half: Some(LayerHalf::Ffn), ..Default::default() });
    assert!(other.is_ok(), "{:?}", other.err());
}

/// A small checkpoint for the weight exponent bound: the tensors of `from`'s single file whose stored name contains
/// one of `holds`, written to `out/loader-bound/<case>/`, with `edits` applied (a canonical tensor name, a byte offset
/// inside the tensor, the bytes written there). Every edit must change a byte.
fn bound_checkpoint(from: &Path, case: &str, holds: &[&str], edits: &[(&str, usize, Vec<u8>)]) -> PathBuf {
    let out = repo_root().join("out/loader-bound").join(case);
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&out).expect("dir");
    std::fs::copy(from.join("config.json"), out.join("config.json")).expect("config");
    let mut src = SafeTensorsFile::open(&from.join("model.safetensors")).expect("the fixture's file");
    let names: Vec<String> = src.names().filter(|n| holds.iter().any(|h| n.contains(h))).map(str::to_string).collect();
    let file = out.join("model.safetensors");
    write_subset(&mut src, &names.iter().map(String::as_str).collect::<Vec<_>>(), &file).expect("the subset");
    let st = SafeTensorsFile::open(&file).expect("the subset opens");
    let mut bytes = std::fs::read(&file).expect("read");
    for (canon, at, new) in edits {
        let raw = names.iter().find(|n| n.strip_prefix("language_model.").unwrap_or(n) == *canon).unwrap_or_else(|| panic!("{case}: no tensor `{canon}`"));
        let (_, range) = st.byte_range(raw).expect("the tensor's bytes");
        assert!(at + new.len() <= range.len(), "{case}: the edit leaves `{canon}`");
        let slot = &mut bytes[range.start + at..range.start + at + new.len()];
        assert_ne!(&slot[..], &new[..], "{case}: the edit changes nothing in `{canon}`");
        slot.copy_from_slice(new);
    }
    std::fs::write(&file, bytes).expect("write");
    out
}

/// `n` BF16 words of the value `2^k`.
fn pow2_words(k: i32, n: usize) -> Vec<u8> {
    let w = (((k + 127) as u16) << 7).to_le_bytes();
    (0..n).flat_map(|_| w).collect()
}

/// **The weight exponent bound (spec §11) is checked on every operand a load builds, at both ends and at the first and
/// the last row.** Each case alters ONE thing in a copy of fixture layer 1 and is loaded through `load_weights_with`:
/// a row at `MAX + 1` and at `MIN − 1` is refused by name, a row AT `MAX` and AT `MIN` is admitted (the edges), an
/// all-zero row is admitted, a 1-D tensor is one row, the AttnRes product is checked as the operand it is (both halves
/// inside the bound, their product one below it), an eagerly mapped expert's block is checked, and the one embedding
/// row a referee's partial load holds is checked while another row of the same table loads.
#[test]
fn a_checkpoint_outside_the_weight_exponent_bound_is_refused_at_load() {
    use kanonic_load::weights::{Globals, EMBED_TOKENS, WEIGHT_EXP_MAX as MAX, WEIGHT_EXP_MIN as MIN, ZERO_ROW_EXP};
    let fx = fixture();
    let cfg = K3Config::from_file(&fx.join("config.json")).expect("config");
    let layer1 = LoadOptions { layers: Some(BTreeSet::from([1usize])), globals: Globals::None, ..Default::default() };
    let (w, rows, cols) = ("model.layers.1.self_attn.q_proj.weight", 256usize, 1024usize);
    let norm1d = "model.layers.1.input_layernorm.weight";
    let (rn, rp, combined) = ("model.layers.1.mlp_res_norm.weight", "model.layers.1.mlp_res_proj.weight", "model.layers.1.mlp_res_combined");
    let row = |r: usize, e: i32| (w, r * cols * 2, pow2_words(e + 14, cols));
    // The product's exponent is (a + b) − 14 for halves of 2^a and 2^b: both halves sit near the middle of the bound.
    let (a_lo, b_lo) = ((MIN - 1 + 14) / 2, (MIN - 1 + 14) - (MIN - 1 + 14) / 2);
    let product = |a: i32, b: i32| vec![(rn, 0usize, pow2_words(a, 1024)), (rp, 0usize, pow2_words(b, 1024))];
    // (case, edits, the refusal's two marks or None for "loads", an operand and row whose exponent is then asserted).
    type Case<'a> = (&'a str, Vec<(&'a str, usize, Vec<u8>)>, Option<(String, String)>, Option<(&'a str, usize, i32)>);
    let refusal = |name: &str, what: &str, i: usize, e: i32| Some((format!("`{name}`: {what} {i} has exponent {e},"), "the weight exponent bound".to_string()));
    let cases: Vec<Case> = vec![
        ("honest", vec![], None, None),
        ("first-row-above", vec![row(0, MAX + 1)], refusal(w, "row", 0, MAX + 1), None),
        ("last-row-below", vec![row(rows - 1, MIN - 1)], refusal(w, "row", rows - 1, MIN - 1), None),
        ("first-row-at-max", vec![row(0, MAX)], None, Some((w, 0, MAX))),
        ("last-row-at-min", vec![row(rows - 1, MIN)], None, Some((w, rows - 1, MIN))),
        ("last-row-above", vec![row(rows - 1, MAX + 1)], refusal(w, "row", rows - 1, MAX + 1), None),
        ("zero-row", vec![(w, 0, vec![0u8; cols * 2])], None, Some((w, 0, ZERO_ROW_EXP))),
        ("one-d-above", vec![(norm1d, 2 * 1023, pow2_words(MAX + 1 + 14, 1))], refusal(norm1d, "row", 0, MAX + 1), None),
        // A norm gain at exponent −140: admitted, it would load, and a pass would then panic in the norm's division
        // for some inputs.
        ("norm-gain-at-minus-140", vec![(norm1d, 0, pow2_words(-140 + 14, 1024))], refusal(norm1d, "row", 0, -140), None),
        ("product-below", product(a_lo, b_lo), refusal(combined, "row", 0, MIN - 1), None),
        ("product-at-min", product(a_lo, b_lo + 1), None, Some((combined, 0, MIN))),
    ];
    let mut bad = Vec::new();
    for (case, edits, want, then) in &cases {
        let dir = bound_checkpoint(&fx, case, &[".layers.1."], edits);
        match (load_weights_with(&dir, &cfg, &layer1), want) {
            (Ok(store), None) => {
                if let Some((name, r, e)) = then {
                    match store.tensors.get(*name) {
                        Some(Operand::Int16(t)) if t.e_rows[*r] == *e => {}
                        Some(Operand::Int16(t)) => bad.push(format!("{case}: `{name}` row {r} has exponent {}, the case set {e}", t.e_rows[*r])),
                        _ => bad.push(format!("{case}: no int16 operand `{name}`")),
                    }
                }
            }
            (Ok(_), Some((m, _))) => bad.push(format!("{case}: loaded; owed a refusal holding `{m}`")),
            (Err(e), None) => bad.push(format!("{case}: refused ({e}); owed a load")),
            (Err(e), Some((m1, m2))) => {
                if !(e.contains(m1.as_str()) && e.contains(m2.as_str())) {
                    bad.push(format!("{case}: refused with `{e}`, which does not hold `{m1}` and `{m2}`"));
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
    // A halves-inside premise for the product case: each half alone is admitted (the two "at-min" halves above loaded).
    assert!((MIN..=MAX).contains(&(a_lo - 14)) && (MIN..=MAX).contains(&(b_lo - 14)), "the product case's halves are inside the bound");

    // An eagerly mapped expert (a BF16-stored checkpoint): a block of 2^k has the fake-quant exponent k − 2.
    let dense = kanonic_fixture::ensure(&repo_root(), kanonic_fixture::Experts::DenseBf16, true);
    let ex = "model.layers.1.block_sparse_moe.experts.0.w1.weight";
    for (case, k, block, refused) in [("eager-block-above", MAX + 1 + 2, 0usize, true), ("eager-block-at-max", MAX + 2, 0, false), ("eager-last-block-below", MIN - 1 + 2, 256 * 16 - 1, true)] {
        let dir = bound_checkpoint(&dense, case, &[".layers.1."], &[(ex, block * 32 * 2, pow2_words(k, 32))]);
        match (load_weights_with(&dir, &cfg, &layer1), refused) {
            (Err(e), true) if e.contains(&format!("`{ex}`: block {block} has exponent {},", k - 2)) => {}
            (Ok(store), false) if matches!(store.tensors.get(ex), Some(Operand::Mxfp4(t)) if i32::from(t.scale_exps[block]) == k - 2) => {}
            (r, _) => bad.push(format!("{case}: {}", r.map(|_| "loaded, or its block's exponent is not the case's".to_string()).unwrap_or_else(|e| e))),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    // The embedding row of a referee's partial load: the row it holds is checked; another row of the same table loads.
    let (vocab, width, r_bad) = (cfg.vocab_size, 1024usize, cfg.vocab_size - 1);
    let dir = bound_checkpoint(&fx, "embed-row", &["embed_tokens"], &[(EMBED_TOKENS, r_bad * width * 2, pow2_words(MAX + 1 + 14, width))]);
    let one_row = |r: usize| LoadOptions { layers: Some(BTreeSet::new()), globals: Globals::EmbedRows(BTreeSet::from([r])), ..Default::default() };
    match load_weights_with(&dir, &cfg, &one_row(r_bad)) {
        Err(e) if e.contains(&format!("`{EMBED_TOKENS}`: row {r_bad} has exponent {},", MAX + 1)) => {}
        r => bad.push(format!("embed-row: the last row (of {vocab}) at MAX + 1: {}", r.map(|_| "loaded".to_string()).unwrap_or_else(|e| e))),
    }
    if let Err(e) = load_weights_with(&dir, &cfg, &one_row(0)) {
        bad.push(format!("embed-row: row 0 of the same table was refused ({e}); a load is checked on what it holds"));
    }
    let _ = std::fs::remove_dir_all(&dir);

    // An `lm_head` row at exponent 38 (a weight of 2^52): admitted, it would load, and the head's logit conversion
    // would then panic for some tokens. The head's own partial load refuses it.
    let head = LoadOptions { layers: Some(BTreeSet::new()), globals: Globals::Head, ..Default::default() };
    assert!(load_weights_with(&fx, &cfg, &head).is_ok(), "the premise: the fixture's head loads alone");
    let dir = bound_checkpoint(&fx, "head-row-38", &["lm_head", "model.norm", "output_attn_res"], &[("lm_head.weight", r_bad * width * 2, pow2_words(38 + 14, width))]);
    match load_weights_with(&dir, &cfg, &head) {
        Err(e) if e.contains(&format!("`lm_head.weight`: row {r_bad} has exponent 38,")) => {}
        r => bad.push(format!("head-row-38: {}", r.map(|_| "loaded".to_string()).unwrap_or_else(|e| e))),
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(bad.is_empty(), "{} case(s) failed:\n{}", bad.len(), bad.join("\n"));
}

/// **A packed expert is checked when it is decoded** (its scale bytes are not read at load): by both decode paths (the
/// mapped one and the read one), at the first block of the first expert and the last block of the last, at both ends
/// of the bound. An all-zero block (scale byte 0, every code 0) is admitted; scale byte 0 over nonzero codes is a
/// block of magnitude near 2^−125 and is refused. Through the store a refused expert is `Unavailable` (the party's own
/// model is outside the bound: it could not compute), never a `None` and never a value.
#[test]
fn a_packed_expert_outside_the_weight_exponent_bound_is_refused_when_decoded() {
    use kanonic_load::files::Unavailable;
    use kanonic_load::weights::{Globals, WEIGHT_EXP_MAX as MAX, WEIGHT_EXP_MIN as MIN, ZERO_BLOCK_SCALE_EXP};
    let fx = fixture();
    let cfg = K3Config::from_file(&fx.join("config.json")).expect("config");
    let layer1 = LoadOptions { layers: Some(BTreeSet::from([1usize])), globals: Globals::None, expert_cache: 4, ..Default::default() };
    let honest = load_weights_with(&fx, &cfg, &layer1).expect("the honest layer");
    let lazy = honest.lazy.as_ref().expect("packed experts");
    let mut w1: Vec<String> = lazy.names().filter(|n| n.ends_with(".w1.weight")).cloned().collect();
    w1.sort_by_key(|n| n.split('.').nth(5).and_then(|e| e.parse::<usize>().ok()).expect("an expert index"));
    let (first, last) = (w1[0].clone(), w1.last().expect("experts").clone());
    let (blocks, last_block) = (256 * 16, 256 * 16 - 1);
    let t = lazy.decode_uncached(&last).expect("the honest expert");
    assert_eq!(t.scale_exps.len(), blocks, "the premise: w1 is 256 x 512, 16 blocks a row");
    assert!(t.code_range(last_block * 32, blocks * 32).iter().any(|&c| c != 0), "the premise: the last block holds a nonzero code");
    drop(honest);
    let scale = |n: &str| format!("{}_scale", n);
    let packed = |n: &str| format!("{}_packed", n);
    let byte = |e: i32| vec![(e + 127) as u8];
    // (case, the expert, the block, edits, refused with this exponent or admitted).
    let (f, l) = (first.as_str(), last.as_str());
    let (fs, ls, lp) = (scale(f), scale(l), packed(l));
    let cases: Vec<(&str, &str, usize, Vec<(&str, usize, Vec<u8>)>, Option<i32>)> = vec![
        ("first-block-above", f, 0, vec![(fs.as_str(), 0, byte(MAX + 1))], Some(MAX + 1)),
        ("last-block-below", l, last_block, vec![(ls.as_str(), last_block, byte(MIN - 1))], Some(MIN - 1)),
        ("first-block-at-max", f, 0, vec![(fs.as_str(), 0, byte(MAX))], None),
        ("last-block-at-min", l, last_block, vec![(ls.as_str(), last_block, byte(MIN))], None),
        ("zero-byte-nonzero-codes", l, last_block, vec![(ls.as_str(), last_block, vec![0u8])], Some(i32::from(ZERO_BLOCK_SCALE_EXP))),
        ("zero-block", l, last_block, vec![(ls.as_str(), last_block, vec![0u8]), (lp.as_str(), last_block * 16, vec![0u8; 16])], None),
    ];
    let mut bad = Vec::new();
    for (case, name, block, edits, want) in &cases {
        let dir = bound_checkpoint(&fx, case, &[".layers.1."], edits);
        let store = match load_weights_with(&dir, &cfg, &layer1) {
            Ok(s) => s,
            Err(e) => {
                bad.push(format!("{case}: the LOAD was refused ({e}); a packed expert is checked at its decode"));
                continue;
            }
        };
        let lazy = store.lazy.as_ref().expect("packed experts");
        for (path, got) in [("mapped", lazy.decode_uncached(name)), ("read", lazy.decode_read(name))] {
            match (got, want) {
                (Err(e), Some(x)) if e.contains(&format!("`{name}`: block {block} has exponent {x},")) && e.contains("the weight exponent bound") => {}
                (Ok(t), None) if i32::from(t.scale_exps[*block]) == i32::from(edits[0].2[0]) - 127 => {}
                (r, _) => bad.push(format!("{case} ({path}): {}", r.map(|_| "decoded, or not to the case's exponent".to_string()).unwrap_or_else(|e| e))),
            }
        }
        if want.is_some() {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| store.mxfp4(name).is_some())) {
                Err(p) if p.downcast_ref::<Unavailable>().is_some_and(|u| u.0.contains("the weight exponent bound")) => {}
                Err(_) => bad.push(format!("{case}: the store unwound with another payload; owed Unavailable naming the bound")),
                Ok(some) => bad.push(format!("{case}: the store returned (Some: {some}); owed Unavailable")),
            }
        } else if store.mxfp4(name).is_none() {
            bad.push(format!("{case}: the store does not hand out the admitted expert"));
        }
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }
    assert!(bad.is_empty(), "{} case(s) failed:\n{}", bad.len(), bad.join("\n"));
}
