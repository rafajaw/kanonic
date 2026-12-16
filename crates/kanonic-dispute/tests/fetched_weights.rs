//! At the loader's level on the fixture: a model piece loaded through `kanonic_commit::VerifiedFiles` (the
//! fixture's raw files served as an untrusted source, every byte checked against the commitment and the Merkle nodes)
//! equals the same piece loaded from the directory, operand for operand and expert for expert. A lie inside an expert's
//! packed bytes is passed over when an honest source follows, and leaves the read `Unavailable` when none does.
//! Run from the repository root.

use std::collections::BTreeMap;
use std::sync::Arc;

use kanonic_commit::{commit_checkpoint_with_nodes, CheckpointCommitment, DirSource, VerifiedFiles, WeightSource, COMMITMENT_FILE, MERKLE_NODES_FILE};
use kanonic_load::config::K3Config;
use kanonic_load::files::Unavailable;
use kanonic_load::safetensors_io::SafeTensorsFile;
use kanonic_load::weights::{load_weights_from, load_weights_with, Globals, LayerHalf, LoadOptions, Mxfp4Tensor, Operand, WeightStore, EMBED_TOKENS};

/// The package (`commit.json`, the nodes file) from memory, the weights from a directory: one untrusted source.
struct Package {
    files: BTreeMap<String, Vec<u8>>,
    weights: DirSource,
    /// One byte of the weights, (file, offset), served flipped.
    flip: Option<(String, u64)>,
}

impl WeightSource for Package {
    fn name(&self) -> String {
        format!("package{}", if self.flip.is_some() { " (lying)" } else { "" })
    }
    fn len(&self, file: &str) -> Result<u64, String> {
        match self.files.get(file) {
            Some(b) => Ok(b.len() as u64),
            None => self.weights.len(file),
        }
    }
    fn read(&self, file: &str, start: u64, len: u64) -> Result<Vec<u8>, String> {
        if let Some(b) = self.files.get(file) {
            return Ok(b[start as usize..(start + len) as usize].to_vec());
        }
        let mut b = self.weights.read(file, start, len)?;
        if let Some((f, at)) = &self.flip {
            if f == file && (start..start + len).contains(at) {
                b[(at - start) as usize] ^= 0x01;
            }
        }
        Ok(b)
    }
}

fn package(dir: &std::path::Path, flip: Option<(String, u64)>) -> (CheckpointCommitment, Package) {
    let (c, nodes) = commit_checkpoint_with_nodes(dir).expect("commit the fixture");
    let files = [(COMMITMENT_FILE.to_string(), serde_json::to_vec(&c.to_json()).unwrap()), (MERKLE_NODES_FILE.to_string(), nodes)].into();
    (c, Package { files, weights: DirSource(dir.to_path_buf()), flip })
}

fn hash_mxfp4(h: &mut blake3::Hasher, t: &Mxfp4Tensor) {
    h.update(format!("{:?} {} {}", t.shape, t.rows, t.cols).as_bytes());
    h.update(&t.doubled().iter().map(|&v| v as u8).collect::<Vec<u8>>());
    h.update(&t.scale_exps.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
}

/// Every operand's fields, every `A_log` word, and every lazily decoded expert, as one digest per name.
fn digests(store: &WeightStore) -> BTreeMap<String, blake3::Hash> {
    let mut out = BTreeMap::new();
    for (name, op) in &store.tensors {
        let mut h = blake3::Hasher::new();
        match op {
            Operand::Int16(t) => {
                h.update(format!("int16 {:?} {} {} {}", t.shape, t.rows, t.cols, t.per_tensor).as_bytes());
                h.update(&t.q.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
                h.update(&t.e_rows.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
            }
            Operand::Mxfp4(t) => hash_mxfp4(&mut h, t),
        }
        out.insert(name.clone(), h.finalize());
    }
    for (l, words) in &store.a_log_words {
        out.insert(format!("A_log {l}"), blake3::hash(&words.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()));
    }
    if let Some(rows) = &store.embed_rows {
        for (r, (q, e)) in &rows.rows {
            let mut h = blake3::Hasher::new();
            h.update(format!("row {r} of {} x {} e {e}", rows.vocab, rows.cols).as_bytes());
            h.update(&q.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
            out.insert(format!("embed row {r}"), h.finalize());
        }
    }
    if let Some(lazy) = &store.lazy {
        for name in lazy.names().cloned().collect::<Vec<_>>() {
            let mut h = blake3::Hasher::new();
            hash_mxfp4(&mut h, &lazy.decode_uncached(&name).expect("an expert decodes"));
            out.insert(format!("expert {name}"), h.finalize());
        }
    }
    out
}

/// Every piece a referee loads (each layer's attention half and FFN half, and the globals), through fetched and
/// checked bytes, equals the piece from the directory.
#[test]
fn a_piece_loaded_through_verified_files_equals_the_piece_from_the_directory() {
    let dir = kanonic_dispute::honest::ensure_fixture();
    let cfg = K3Config::from_file(&dir.join("config.json")).expect("config");
    let (c, source) = package(&dir, None);
    let vf = Arc::new(VerifiedFiles::first_load(&c.model_root, vec![Box::new(source)]).expect("the first load"));
    let mut pieces: Vec<(String, LoadOptions)> = Vec::new();
    for l in 0..cfg.num_hidden_layers {
        for half in [LayerHalf::Attn, LayerHalf::Ffn] {
            pieces.push((format!("layer {l} {half:?}"), LoadOptions { layers: Some([l].into()), globals: kanonic_load::weights::Globals::None, half: Some(half), ..Default::default() }));
        }
    }
    pieces.push(("the globals".into(), LoadOptions { layers: Some(Default::default()), globals: kanonic_load::weights::Globals::All, ..Default::default() }));
    let (mut operands, mut experts) = (0usize, 0usize);
    for (what, opts) in &pieces {
        let local = digests(&load_weights_with(&dir, &cfg, opts).expect("the local piece"));
        let fetched = digests(&load_weights_from(vf.clone(), &cfg, opts).expect("the fetched piece"));
        assert!(!local.is_empty(), "{what}: the premise: the piece holds operands");
        assert_eq!(local, fetched, "{what}: the fetched piece differs from the local one");
        operands += local.len();
        experts += local.keys().filter(|k| k.starts_with("expert ")).count();
    }
    assert!(experts > 0, "the premise: some piece holds packed experts (they take the read path when fetched)");
    let fetched = vf.fetched_bytes.load(std::sync::atomic::Ordering::Relaxed);
    eprintln!("{} pieces, {operands} operands ({experts} experts) equal; {fetched} bytes fetched, {} reads", pieces.len(), vf.fetches.load(std::sync::atomic::Ordering::Relaxed));
}

/// A lie inside a packed expert's bytes (the path a mapping would otherwise take): passed over when an honest source
/// follows; with none, the decode unwinds with `Unavailable`, never a value.
#[test]
fn a_lie_inside_an_expert_is_passed_over_or_leaves_the_read_unavailable() {
    let dir = kanonic_dispute::honest::ensure_fixture();
    let cfg = K3Config::from_file(&dir.join("config.json")).expect("config");
    let l = (0..cfg.num_hidden_layers).find(|&l| cfg.is_moe(l)).expect("the premise: an MoE layer");
    let opts = LoadOptions { layers: Some([l].into()), globals: kanonic_load::weights::Globals::None, half: Some(LayerHalf::Ffn), ..Default::default() };
    let local = load_weights_with(&dir, &cfg, &opts).expect("the local piece");
    let lazy = local.lazy.as_ref().expect("the premise: packed experts");
    let name = lazy.names().next().expect("an expert").clone();
    let info = lazy.info(&name).expect("its info").clone();
    let (_, range) = SafeTensorsFile::open(&dir.join(&info.file)).expect("the shard").byte_range(&info.raw_packed).expect("its bytes");
    let at = (range.start + range.len() / 2) as u64;
    let want = lazy.decode_uncached(&name).expect("the local decode");

    let (c, liar) = package(&dir, Some((info.file.clone(), at)));
    let (_, honest) = package(&dir, None);
    let vf = Arc::new(VerifiedFiles::first_load(&c.model_root, vec![Box::new(liar), Box::new(honest)]).expect("the first load"));
    let store = load_weights_from(vf, &cfg, &opts).expect("the fetched piece");
    let got = store.lazy.as_ref().expect("experts").decode_uncached(&name).expect("the fetched decode");
    assert_eq!((got.doubled(), &got.scale_exps), (want.doubled(), &want.scale_exps), "{name}: the lie was passed over");

    // Alone: the load or the decode unwinds with `Unavailable`. A check covers a whole 1 MiB group, and in the fixture
    // a group holds several tensors, so the lie also taints the eager tensors that share its group.
    let (c, liar) = package(&dir, Some((info.file.clone(), at)));
    let vf = Arc::new(VerifiedFiles::first_load(&c.model_root, vec![Box::new(liar)]).expect("the first load"));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let store = load_weights_from(vf, &cfg, &opts).expect("a load that is not Unavailable");
        store.lazy.as_ref().expect("experts").decode_uncached(&name)
    }));
    let payload = r.err().unwrap_or_else(|| panic!("{name}: a lying source alone was believed"));
    let u = payload.downcast_ref::<Unavailable>().unwrap_or_else(|| panic!("{name}: not Unavailable"));
    assert!(u.0.contains(&info.file), "{}", u.0);
    eprintln!("{name}: a flipped byte at {at} of {} passed over; alone, Unavailable", info.file);
}

/// At the loader: ONE embedding row, loaded alone (from the directory and through `VerifiedFiles`), equals
/// that row of the whole mapped table (its int16 values and its grid exponent) at the FIRST row, a row inside one 1 MiB
/// group, a row straddling a group boundary and the LAST row; a row's load fetches at most four groups (the shard's
/// header twice, the row's one or two). The head's load holds no embedding and fetches the head's span, not the table.
#[test]
fn an_embedding_row_alone_equals_that_row_of_the_table() {
    let dir = kanonic_dispute::honest::ensure_fixture();
    let cfg = K3Config::from_file(&dir.join("config.json")).expect("config");
    const G: u64 = kanonic_commit::MERKLE_NODES_GROUP;
    let all = load_weights_with(&dir, &cfg, &LoadOptions { layers: Some(Default::default()), globals: Globals::All, ..Default::default() }).expect("the globals");
    let Some(Operand::Int16(table)) = all.tensors.get(EMBED_TOKENS) else { panic!("the premise: an int16 table") };
    let (vocab, cols) = (table.rows, table.cols);
    // Where the table's rows lie in its file: a row inside one group, and a row straddling two.
    let index: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json")).expect("the index")).expect("json");
    let (file, raw) = index["weight_map"].as_object().expect("a weight map").iter().find(|(k, _)| k.ends_with("embed_tokens.weight")).map(|(k, v)| (v.as_str().expect("a file").to_string(), k.clone())).expect("the table's file");
    let (_, range) = SafeTensorsFile::open(&dir.join(&file)).expect("the shard").byte_range(&raw).expect("its bytes");
    let row_bytes = (range.len() / vocab) as u64;
    let groups_of = |r: usize| {
        let s = range.start as u64 + r as u64 * row_bytes;
        (s / G, (s + row_bytes - 1) / G)
    };
    let inside = (1..vocab).find(|&r| { let (a, b) = groups_of(r); a == b && a > groups_of(0).0 }).expect("a row inside one group");
    let straddling = (0..vocab).find(|&r| { let (a, b) = groups_of(r); a != b }).expect("a row straddling two groups");
    let rows = [0, inside, straddling, vocab - 1];
    let (c, source) = package(&dir, None);
    let vf = Arc::new(VerifiedFiles::first_load(&c.model_root, vec![Box::new(source)]).expect("the first load"));
    let fetched = || vf.fetched_bytes.load(std::sync::atomic::Ordering::Relaxed);
    let _ = load_weights_from(vf.clone(), &cfg, &LoadOptions { layers: Some(Default::default()), globals: Globals::None, ..Default::default() }).expect("the small files, once");
    for r in rows {
        let want = (table.q[r * cols..(r + 1) * cols].to_vec(), table.e_rows[r]);
        let opts = LoadOptions { layers: Some(Default::default()), globals: Globals::EmbedRows([r].into()), ..Default::default() };
        let before = fetched();
        for (how, store) in [("from the directory", load_weights_with(&dir, &cfg, &opts)), ("fetched", load_weights_from(vf.clone(), &cfg, &opts))] {
            let store = store.unwrap_or_else(|e| panic!("row {r} {how}: {e}"));
            assert!(store.tensors.is_empty(), "row {r} {how}: the load holds tensors: {:?}", store.tensors.keys().collect::<Vec<_>>());
            let held = store.embed_rows.as_ref().unwrap_or_else(|| panic!("row {r} {how}: no rows"));
            assert_eq!((held.vocab, held.cols, held.rows.len()), (vocab, cols, 1), "row {r} {how}: the shape");
            assert!(held.rows.get(&r) == Some(&want), "row {r} {how}: not that row of the table");
        }
        let (a, b) = groups_of(r);
        let delta = fetched() - before;
        assert!(delta <= 4 * G, "row {r} (groups {a}..={b}): {delta} bytes fetched");
        eprintln!("row {r}: groups {a}..={b}, equal to the table's; {delta} bytes fetched");
    }
    // The head alone: no embedding, its tensors equal the whole load's, and its fetch is the head's span, not the table.
    let head_opts = LoadOptions { layers: Some(Default::default()), globals: Globals::Head, ..Default::default() };
    let before = fetched();
    let head = load_weights_from(vf.clone(), &cfg, &head_opts).expect("the head");
    let delta = fetched() - before;
    assert!(!head.tensors.contains_key(EMBED_TOKENS) && head.embed_rows.is_none(), "the head holds the embedding");
    let mut whole = digests(&all);
    whole.remove(EMBED_TOKENS);
    assert_eq!(digests(&head), whole, "the head is the whole load less the table");
    let table_bytes = range.len() as u64;
    // The head's raw tensors: every global but the table (the AttnRes pair's precombination is derived, not stored).
    let head_span: u64 = index["weight_map"].as_object().expect("a weight map").iter()
        .filter(|(k, _)| !k.contains(".layers.") && !k.ends_with("embed_tokens.weight"))
        .map(|(k, v)| SafeTensorsFile::open(&dir.join(v.as_str().expect("a file"))).expect("its shard").byte_range(k).expect("its bytes").1.len() as u64)
        .sum();
    // A head load fetches its span, the groups at its tensors' edges and the shard's header (the fixture: 8 MiB more);
    // the table would add its whole size.
    assert!(delta < head_span + table_bytes / 2, "the head fetched the table: {delta} bytes for a {head_span}-byte head");
    eprintln!("the head: {delta} bytes fetched for its {head_span} bytes (the table, {table_bytes} bytes, not fetched)");
}

// ---------------------------------------------------------------------------------------------------------------
// The referee KEEPS the model's package (`commit.json`, the nodes file, `config.json`, the index), checked
// at every use.
// ---------------------------------------------------------------------------------------------------------------

/// A source of the weight shards ONLY: every other file is refused. A second "process" that needs a kept file it does
/// not hold cannot get it here.
struct ShardsOnly(Package);

impl WeightSource for ShardsOnly {
    fn name(&self) -> String {
        "shards only".into()
    }
    fn len(&self, file: &str) -> Result<u64, String> {
        if file.ends_with(".safetensors") { self.0.len(file) } else { Err(format!("{file}: not served")) }
    }
    fn read(&self, file: &str, start: u64, len: u64) -> Result<Vec<u8>, String> {
        if file.ends_with(".safetensors") { self.0.read(file, start, len) } else { Err(format!("{file}: not served")) }
    }
}

const INDEX: &str = "model.safetensors.index.json";
const KEPT: [&str; 4] = [COMMITMENT_FILE, MERKLE_NODES_FILE, "config.json", INDEX];

/// An empty path for a keep directory under `out/` (not created: the first load creates it).
fn fresh(dir: &std::path::Path, name: &str) -> std::path::PathBuf {
    let p = dir.parent().expect("out/").join(name);
    let _ = std::fs::remove_dir_all(&p);
    let _ = std::fs::remove_file(&p);
    p
}

/// The two small files a referee reads, through `vf`.
fn small(vf: &VerifiedFiles) -> Vec<Vec<u8>> {
    use kanonic_load::files::CheckpointFiles;
    ["config.json", INDEX].iter().map(|f| vf.read(f, 0, vf.len(f).expect("committed")).expect("read")).collect()
}

fn local_small(dir: &std::path::Path) -> Vec<Vec<u8>> {
    ["config.json", INDEX].iter().map(|f| std::fs::read(dir.join(f)).expect("the local file")).collect()
}

fn names_in(keep: &std::path::Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(keep).map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).collect()).unwrap_or_default();
    v.sort();
    v
}

/// The pieces K1 loads: an attention half, the head, two embedding rows (one straddling a 1 MiB group).
fn some_pieces() -> Vec<(String, LoadOptions)> {
    vec![
        ("layer 0 Attn".into(), LoadOptions { layers: Some([0].into()), globals: Globals::None, half: Some(LayerHalf::Attn), ..Default::default() }),
        ("the head".into(), LoadOptions { layers: Some(Default::default()), globals: Globals::Head, ..Default::default() }),
        ("rows 0 and 473".into(), LoadOptions { layers: Some(Default::default()), globals: Globals::EmbedRows([0, 473].into()), ..Default::default() }),
    ]
}

/// K1: a first load into an empty keep directory keeps exactly the four files, each equal to the committed bytes. A
/// second first load (a new process) over that directory, with a source that serves ONLY the shards, reads the same
/// config and index and loads every piece equal to the directory's. Without the kept package, that source alone loads
/// nothing.
#[test]
fn a_kept_package_is_reused_and_the_sources_serve_only_the_weights() {
    let dir = kanonic_dispute::honest::ensure_fixture();
    let cfg = K3Config::from_file(&dir.join("config.json")).expect("config");
    let keep = fresh(&dir, "fetched-keep-k1");
    let (c, source) = package(&dir, None);
    let honest = source.files.clone();
    assert!(VerifiedFiles::first_load_kept(&c.model_root, &keep, vec![Box::new(ShardsOnly(package(&dir, None).1))]).is_err(), "the premise: the shards alone load no package");
    let _ = std::fs::remove_dir_all(&keep);
    let vf = VerifiedFiles::first_load_kept(&c.model_root, &keep, vec![Box::new(source)]).expect("the first load");
    assert_eq!(small(&vf), local_small(&dir), "the first load's small files");
    let mut want: Vec<String> = KEPT.iter().map(|s| s.to_string()).collect();
    want.sort();
    assert_eq!(names_in(&keep), want, "the keep directory holds exactly the package and the small files");
    for f in [COMMITMENT_FILE, MERKLE_NODES_FILE] {
        assert!(std::fs::read(keep.join(f)).ok().as_ref() == honest.get(f), "{f}: kept as served");
    }
    for (f, b) in ["config.json", INDEX].iter().zip(local_small(&dir)) {
        assert!(std::fs::read(keep.join(f)).ok() == Some(b), "{f}: kept as committed");
    }
    drop(vf);
    let vf = Arc::new(VerifiedFiles::first_load_kept(&c.model_root, &keep, vec![Box::new(ShardsOnly(package(&dir, None).1))]).expect("the kept package"));
    assert_eq!(small(&vf), local_small(&dir), "the kept small files");
    for (what, opts) in some_pieces() {
        let local = digests(&load_weights_with(&dir, &cfg, &opts).expect("the local piece"));
        assert_eq!(digests(&load_weights_from(vf.clone(), &cfg, &opts).expect("the piece from the kept package")), local, "{what}");
    }
    // After the shard was read through the keep directory, it still holds exactly the four files: a weight is never kept.
    assert_eq!(names_in(&keep), want, "the keep directory after the pieces: a shard was kept");
    eprintln!("kept {want:?}; a second load from the shards alone read the same small files and {} equal pieces", some_pieces().len());
}

/// K2: a bad kept file is never believed. For each kept file: one byte flipped, one byte short, a byte appended, and
/// another model's copy; and the whole directory another model's. With a source of the shards only: the first load is
/// refused or the read is `Unavailable`, never a value. With an honest source: the file is fetched again and REWRITTEN
/// (the kept copy equals the committed bytes) and a piece loads equal.
#[test]
fn a_bad_kept_file_is_never_believed() {
    let dir = kanonic_dispute::honest::ensure_fixture();
    let cfg = K3Config::from_file(&dir.join("config.json")).expect("config");
    let (c, source) = package(&dir, None);
    let template = fresh(&dir, "fetched-keep-k2-template");
    let _ = small(&VerifiedFiles::first_load_kept(&c.model_root, &template, vec![Box::new(source)]).expect("the template"));
    let good: BTreeMap<&str, Vec<u8>> = KEPT.iter().map(|f| (*f, std::fs::read(template.join(f)).expect("kept"))).collect();
    // Another model: the same weights, its config and index each one space longer.
    let other_dir = fresh(&dir, "fetched-keep-k2-other");
    std::fs::create_dir_all(&other_dir).expect("its directory");
    std::os::unix::fs::symlink(std::fs::canonicalize(dir.join("model.safetensors")).expect("the shard"), other_dir.join("model.safetensors")).expect("link the shard");
    for f in ["config.json", INDEX] {
        let mut b = std::fs::read(dir.join(f)).expect("the file");
        let brace = b.iter().position(|&x| x == b'{').expect("JSON");
        b.insert(brace + 1, b' ');
        std::fs::write(other_dir.join(f), b).expect("the other model's file");
    }
    let (oc, onodes) = commit_checkpoint_with_nodes(&other_dir).expect("commit the other model");
    assert_ne!(oc.model_root, c.model_root, "the premise: another model");
    let other: BTreeMap<&str, Vec<u8>> = [
        (COMMITMENT_FILE, serde_json::to_vec(&oc.to_json()).unwrap()),
        (MERKLE_NODES_FILE, onodes),
        ("config.json", std::fs::read(other_dir.join("config.json")).unwrap()),
        (INDEX, std::fs::read(other_dir.join(INDEX)).unwrap()),
    ]
    .into();
    type Damage = Box<dyn Fn(&str, &mut Vec<u8>)>;
    let damages: Vec<(&str, Damage)> = vec![
        ("one byte flipped", Box::new(|_, b: &mut Vec<u8>| { let i = b.len() / 2; b[i] ^= 0x01; })),
        ("one byte short", Box::new(|_, b: &mut Vec<u8>| { b.pop(); })),
        ("a byte appended", Box::new(|_, b: &mut Vec<u8>| b.push(b'x'))),
        ("another model's copy", Box::new(move |f: &str, b: &mut Vec<u8>| *b = other[f].clone())),
    ];
    let mut cases: Vec<(String, Vec<&str>, &Damage)> = Vec::new();
    for (what, d) in &damages {
        for f in KEPT {
            cases.push((format!("{f}: {what}"), vec![f], d));
        }
    }
    cases.push(("the whole directory: another model's".into(), KEPT.to_vec(), &damages[3].1));
    let opts = LoadOptions { layers: Some(Default::default()), globals: Globals::EmbedRows([0].into()), ..Default::default() };
    let local_row = digests(&load_weights_with(&dir, &cfg, &opts).expect("the local row"));
    let mut failures = Vec::new();
    for (i, (what, files, damage)) in cases.iter().enumerate() {
        let keep = fresh(&dir, &format!("fetched-keep-k2-{i}"));
        std::fs::create_dir_all(&keep).expect("the keep directory");
        for f in KEPT {
            let mut b = good[f].clone();
            if files.contains(&f) {
                damage(f, &mut b);
                assert_ne!(b, good[f], "{what}: the premise: the damage changed {f}");
            }
            std::fs::write(keep.join(f), b).expect("the kept file");
        }
        // The shards alone: refused or unavailable, never a value.
        let alone = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            VerifiedFiles::first_load_kept(&c.model_root, &keep, vec![Box::new(ShardsOnly(package(&dir, None).1))]).map(|vf| small(&vf))
        }));
        match alone {
            Ok(Err(_)) => {}
            Err(p) if p.is::<Unavailable>() => {}
            Ok(Ok(_)) => failures.push(format!("{what}: believed (a value from a damaged kept file)")),
            Err(_) => failures.push(format!("{what}: a panic that is not Unavailable")),
        }
        // An honest source: fetched again, rewritten, and a piece loads equal. Any panic or error is a FAILURE of this
        // case, collected, so every case is reported.
        let honest = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut bad = Vec::new();
            let (_, source) = package(&dir, None);
            match VerifiedFiles::first_load_kept(&c.model_root, &keep, vec![Box::new(source)]) {
                Ok(vf) => {
                    let vf = Arc::new(vf);
                    if small(&vf) != local_small(&dir) {
                        bad.push("the small files differ".to_string());
                    }
                    match load_weights_from(vf.clone(), &cfg, &opts) {
                        Ok(store) if digests(&store) == local_row => {}
                        Ok(_) => bad.push("the row differs".to_string()),
                        Err(e) => bad.push(format!("the row did not load: {e}")),
                    }
                    for f in files {
                        if std::fs::read(keep.join(f)).ok().as_ref() != Some(&good[f]) {
                            bad.push(format!("{f} was not rewritten"));
                        }
                    }
                }
                Err(e) => bad.push(format!("an honest source did not load: {e}")),
            }
            bad
        }));
        match honest {
            Ok(bad) => failures.extend(bad.into_iter().map(|b| format!("{what}: {b}"))),
            Err(_) => failures.push(format!("{what}: a panic with an honest source")),
        }
    }
    assert!(failures.is_empty(), "{} of {} cases:\n{}", failures.len(), cases.len(), failures.join("\n"));
    eprintln!("{} damaged keep directories: never believed alone; fetched again and rewritten with an honest source", cases.len());
}

/// K3 and K4: a keep directory that cannot be written costs nothing but the fetch (the load and the piece are the
/// same, nothing is kept); a lying first source's bytes are never kept, and with the liar alone nothing of its is.
#[test]
fn an_unwritable_keep_directory_or_a_lying_source_keeps_nothing_wrong() {
    let dir = kanonic_dispute::honest::ensure_fixture();
    let cfg = K3Config::from_file(&dir.join("config.json")).expect("config");
    let opts = LoadOptions { layers: Some(Default::default()), globals: Globals::EmbedRows([0].into()), ..Default::default() };
    let local_row = digests(&load_weights_with(&dir, &cfg, &opts).expect("the local row"));
    // K3: the keep path is a FILE.
    let keep = fresh(&dir, "fetched-keep-k3");
    std::fs::write(&keep, b"not a directory").expect("a file in the way");
    let (c, source) = package(&dir, None);
    let vf = Arc::new(VerifiedFiles::first_load_kept(&c.model_root, &keep, vec![Box::new(source)]).expect("a load that keeps nothing"));
    assert_eq!(small(&vf), local_small(&dir), "K3: the small files");
    assert_eq!(digests(&load_weights_from(vf, &cfg, &opts).expect("the row")), local_row, "K3: the row");
    assert_eq!(std::fs::read(&keep).ok().as_deref(), Some(&b"not a directory"[..]), "K3: nothing written");
    // K4: a liar first (its config.json one byte off), an honest source second: only the honest bytes are kept.
    let at = 100u64;
    let keep = fresh(&dir, "fetched-keep-k4");
    let (c, liar) = package(&dir, Some(("config.json".into(), at)));
    let (_, honest) = package(&dir, None);
    let vf = VerifiedFiles::first_load_kept(&c.model_root, &keep, vec![Box::new(liar), Box::new(honest)]).expect("the load");
    assert_eq!(small(&vf), local_small(&dir), "K4: the small files");
    assert_eq!(std::fs::read(keep.join("config.json")).ok(), Some(local_small(&dir)[0].clone()), "K4: the kept config is the honest one");
    // The liar alone: the config is unavailable, and no config is kept.
    let keep = fresh(&dir, "fetched-keep-k4-alone");
    let (c, liar) = package(&dir, Some(("config.json".into(), at)));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let vf = VerifiedFiles::first_load_kept(&c.model_root, &keep, vec![Box::new(liar)]).expect("the package itself is honest");
        small(&vf)
    }));
    assert!(r.err().is_some_and(|p| p.is::<Unavailable>()), "K4: the liar's config alone is unavailable");
    assert!(!keep.join("config.json").exists(), "K4: the liar's config was kept");
    eprintln!("K3: an unwritable keep path changes nothing; K4: a liar's config is never kept");
}

/// **A first load that fails unwinds with `Unavailable`** (the referee could not rule) and leaves the
/// process's package cache usable. A referee that keeps running and tries again (`SECURITY_CONSIDERATIONS.md` §4) gets
/// `Unavailable` again, never another payload: a failure that unwound while the cache's lock was held would poison it,
/// so every later load would panic with a string: a raw panic outside any ruling (a load runs before the guard; exit
/// 101 in `verify`), where the referee could not rule.
#[test]
fn a_failed_first_load_leaves_the_next_one_unavailable_not_poisoned() {
    let root = kanonic_dispute::honest::repo_root().join("out");
    std::fs::create_dir_all(&root).expect("out/");
    let anchor = root.join("fetched-poison-anchor");
    let (src, keep) = (fresh(&anchor, "fetched-poison-source"), fresh(&anchor, "fetched-poison-keep"));
    std::fs::create_dir_all(&src).expect("an empty source");
    let commitment = root.join("fetched-poison-commit.json");
    let c = CheckpointCommitment { files: Vec::new(), model_root: [5; 32] };
    std::fs::write(&commitment, serde_json::to_vec(&c.to_json()).expect("json")).expect("the trusted commitment");
    let paths = kanonic_dispute::honest::MachinePaths { keep: Some(keep), ..kanonic_dispute::honest::MachinePaths::fetched(c.model_root, src.clone()) };
    let mut failures = Vec::new();
    for attempt in 1..=3 {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(paths.verified()))) {
            Ok(()) => failures.push(format!("attempt {attempt}: a source with no package loaded")),
            Err(p) => {
                if p.downcast_ref::<Unavailable>().is_none() {
                    let what = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                    failures.push(format!("attempt {attempt}: unwound with another payload ({what}); owed Unavailable"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "the first load:\n  {}", failures.join("\n  "));
}

/// **A process's fetched-model cache never outlives the pin.** Revision 1 of a model (a config and a
/// 3 MiB shard, its `commit.json` and Merkle nodes beside them) is served from a directory and pinned in a trusted file;
/// the reader's commitment is revision 1's. Then the SAME two paths hold revision 2 (one byte of the shard changed) and
/// its pin: a new verification's reader is revision 2's, never the cached revision 1's, while the first value keeps
/// reading its own snapshot of the pin. A different keep directory at the same paths is a load of its own (its
/// directory receives the package).
#[test]
fn a_rotated_pin_at_the_same_paths_is_a_new_load_not_a_stale_hit() {
    use kanonic_dispute::honest::{decode_root_at, MachinePaths};
    let out = kanonic_dispute::honest::repo_root().join("out");
    std::fs::create_dir_all(&out).expect("out/");
    let anchor = out.join("fetched-rotate-anchor");
    let (w, k1, k2) = (fresh(&anchor, "fetched-rotate-weights"), fresh(&anchor, "fetched-rotate-keep1"), fresh(&anchor, "fetched-rotate-keep2"));
    let pin = out.join("fetched-rotate-commit.json");
    let revision = |salt: u8| -> [u8; 32] {
        std::fs::create_dir_all(&w).expect("the weights directory");
        std::fs::write(w.join("config.json"), format!("{{\"revision\": {salt}}}")).expect("config");
        let shard: Vec<u8> = (0..3u32 << 20).map(|i| (i % 251) as u8 ^ if i == 1_000_000 { salt } else { 0 }).collect();
        std::fs::write(w.join("a.safetensors"), shard).expect("shard");
        let (c, nodes) = commit_checkpoint_with_nodes(&w).expect("commit");
        let json = serde_json::to_vec(&c.to_json()).expect("json");
        std::fs::write(w.join(COMMITMENT_FILE), &json).expect("commit.json");
        std::fs::write(w.join(MERKLE_NODES_FILE), nodes).expect("nodes");
        std::fs::write(&pin, &json).expect("the pin");
        c.model_root
    };
    // The trusted root is a VALUE (`--model-root`, was a pin file read at first use): each verification names
    // the root it trusts.
    let at = |keep: &std::path::Path, root: [u8; 32]| MachinePaths { keep: Some(keep.to_path_buf()), ..MachinePaths::fetched(root, w.clone()) };
    let mut failures = Vec::new();
    let r1 = revision(1);
    let p1 = at(&k1, r1);
    if p1.verified().commitment().model_root != r1 {
        failures.push("revision 1: the reader is not revision 1's".to_string());
    }
    let r2 = revision(2);
    assert_ne!(r1, r2, "the premise: two revisions");
    if at(&k1, r2).verified().commitment().model_root != r2 {
        failures.push("revision 2 at the same paths: the reader is the CACHED revision 1's".to_string());
    }
    if decode_root_at(&p1) != r1 {
        failures.push("the first verification's snapshot of the pin moved with the file".to_string());
    }
    let _ = at(&k2, r2).verified();
    if !k2.join(COMMITMENT_FILE).exists() {
        failures.push("another keep directory at the same paths: a cache hit, nothing kept there".to_string());
    }
    assert!(failures.is_empty(), "the pin's lifetime:\n  {}", failures.join("\n  "));
}
