//! What every tool and test shares, built ONCE: which machine a tool runs (`MachinePaths`), the fixture and its
//! model, the token stream, and the flag checks. A second consumer built by copying would drift from the first, so
//! it lives here once.

use kanonic_load::config::K3Config;
use kanonic_load::weights::load_weights;
use kanonic_machine::lut::Luts;
use kanonic_machine::model::Model;
use serde_json::Value;
use std::path::Path;

/// The gate fixture, relative to the repository root, named in ONE place: `kanonic_machine::fixture`.
pub(crate) const CKPT: &str = kanonic_machine::fixture::DIR;
pub const COMMITMENT: &str = kanonic_machine::fixture::COMMITMENT;
pub const TOKENS: &str = "spec/tokens1000.json";

/// WHICH machine a role's tool runs: the checkpoint and its TRUSTED checkpoint commitment (the tool's own copy, never
/// the claim's). A tool names it with the machine flags; [`MachinePaths::fixture`] is the tests' fixture.
///
/// With `weights` (a referee that keeps no weights), `ckpt` is not read: the model package and every byte of
/// the weights come from that untrusted directory, checked against the trusted commitment's root
/// ([`MachinePaths::verified`]). The package and the small files are KEPT in `keep` when one is given (there is no
/// default location).
///
/// **One trusted root per value**: the trusted commitment's root is read ONCE, at its first use, and
/// every later use of the same `MachinePaths` (admission, the package's selection, the load) sees that snapshot, never
/// a later rewrite of the file.
#[derive(Clone, Debug)]
pub struct MachinePaths {
    pub ckpt: std::path::PathBuf,
    pub commitment: std::path::PathBuf,
    pub weights: Option<std::path::PathBuf>,
    pub keep: Option<std::path::PathBuf>,
    /// The trusted root, read at its first use ([`decode_root_at`]).
    pub root: std::sync::OnceLock<[u8; 32]>,
}

/// Two machines are the same machine when they name the same files; whether either has read its root yet is not part
/// of what it is.
impl PartialEq for MachinePaths {
    fn eq(&self, o: &MachinePaths) -> bool {
        (&self.ckpt, &self.commitment, &self.weights, &self.keep) == (&o.ckpt, &o.commitment, &o.weights, &o.keep)
    }
}


/// The three machine flags: `--model DIR` (the checkpoint), `--commitment FILE` (its commitment) and
/// `--model-root HEX` (the root the user trusts, which the commitment must carry). No command has a default model.
pub(crate) const MACHINE_FLAGS: [&str; 3] = ["model", "commitment", "model-root"];

impl MachinePaths {
    /// The gate fixture (relative to the repository root).
    pub fn fixture() -> Self {
        ensure_fixture();
        MachinePaths { ckpt: CKPT.into(), commitment: COMMITMENT.into(), weights: None, keep: None, root: Default::default() }
    }

    /// From a tool's flags: ALL THREE machine flags, each refused by name when missing (exit 2), and the
    /// commitment's model root equal to `--model-root`, else stopped by name (exit 3: this machine's model does not
    /// check, as a commitment file that does not read): the root is the user's trust anchor, and a commitment file that
    /// carries another root (another model, a stale file) is never loaded.
    pub fn from_args(a: &std::collections::BTreeMap<String, String>, tool: &str) -> Self {
        let missing: Vec<String> = MACHINE_FLAGS.iter().filter(|k| !a.contains_key(**k)).map(|k| format!("--{k}")).collect();
        if !missing.is_empty() {
            eprintln!(
                "{tool}: missing {} (the model: --model DIR, its commitment --commitment FILE, and the root you trust \
                 --model-root HEX)",
                missing.join(", ")
            );
            std::process::exit(2);
        }
        let trusted = parse_hex32(&a["model-root"]).unwrap_or_else(|| {
            eprintln!("{tool}: --model-root `{}` is not 64 hex characters", a["model-root"]);
            std::process::exit(2)
        });
        let commitment: std::path::PathBuf = a["commitment"].clone().into();
        let carried = read_root_checked(&commitment).unwrap_or_else(|e| {
            eprintln!("{tool}: --commitment {}: {e}", commitment.display());
            std::process::exit(3)
        });
        if carried != trusted {
            eprintln!(
                "{tool}: --commitment {} carries the model root {}, not --model-root {}",
                commitment.display(),
                hex32(&carried),
                hex32(&trusted)
            );
            std::process::exit(3);
        }
        let p = MachinePaths { ckpt: a["model"].clone().into(), commitment, weights: None, keep: None, root: Default::default() };
        let _ = p.root.set(trusted);
        p
    }

    /// One line for a tool's log: which machine it runs.
    pub fn describe(&self) -> String {
        match &self.weights {
            None => format!("machine: ckpt {} | trusted commitment {}", self.ckpt.display(), self.commitment.display()),
            Some(w) => format!(
                "machine: weights fetched from {} and checked | the package kept in {} | trusted model root {}",
                w.display(),
                self.keep_dir().map_or("nothing (no --keep)".to_string(), |k| k.display().to_string()),
                hex32(&decode_root_at(self))
            ),
        }
    }

    /// A referee that keeps no weights: the package and the weights from the untrusted directory `weights`, checked
    /// against `root`, the model root the referee trusts (`--model-root`).
    pub fn fetched(root: [u8; 32], weights: std::path::PathBuf) -> Self {
        let p = MachinePaths { ckpt: std::path::PathBuf::new(), commitment: std::path::PathBuf::new(), weights: Some(weights), keep: None, root: Default::default() };
        let _ = p.root.set(root);
        p
    }
    /// The directory the fetched mode keeps the model's package in: `--keep DIR`, or none (no default
    /// location; was `$XDG_CACHE_HOME/kanonic/<root>`).
    pub fn keep_dir(&self) -> Option<std::path::PathBuf> {
        self.keep.clone()
    }

    /// The fetched weights' files ([`kanonic_commit::VerifiedFiles`]), made once per process per IDENTITY by the first
    /// load against the trusted root: the identity is the weights directory, the root ([`decode_root_at`], this value's
    /// snapshot) and the keep directory, so a rotated pin or another keep location is a new load, never a stale hit.
    /// The cache's lock is held only to look up and to insert, never across the load: a load runs
    /// beside another model's, and a failed one, which unwinds with [`kanonic_load::files::Unavailable`] (the referee
    /// could not rule), cannot poison it.
    pub fn verified(&self) -> std::sync::Arc<kanonic_commit::VerifiedFiles> {
        use std::collections::BTreeMap;
        use std::sync::{Arc, Mutex, OnceLock};
        type Key = (std::path::PathBuf, [u8; 32], Option<std::path::PathBuf>);
        type Cache = Mutex<BTreeMap<Key, Arc<kanonic_commit::VerifiedFiles>>>;
        static CACHE: OnceLock<Cache> = OnceLock::new();
        let cache = || CACHE.get_or_init(Default::default).lock().unwrap_or_else(|p| p.into_inner());
        let dir = self.weights.clone().expect("verified(): a machine without fetched weights");
        let root = decode_root_at(self);
        let keep = self.keep_dir();
        let key = (dir.clone(), root, keep.clone());
        if let Some(v) = cache().get(&key) {
            return Arc::clone(v);
        }
        let sources: Vec<Box<dyn kanonic_commit::WeightSource>> = vec![Box::new(kanonic_commit::DirSource(dir))];
        let loaded = match keep {
            Some(k) => kanonic_commit::VerifiedFiles::first_load_kept(&root, k, sources),
            None => {
                eprintln!("warning: no --keep DIR: the model's package is fetched again by every process");
                kanonic_commit::VerifiedFiles::first_load(&root, sources)
            }
        };
        match loaded {
            // Two loads of one identity at once: the first inserted is kept, so every caller shares one.
            Ok(v) => Arc::clone(cache().entry(key).or_insert_with(|| Arc::new(v))),
            Err(e) => std::panic::panic_any(kanonic_load::files::Unavailable(e)),
        }
    }

    /// The machine's config: `config.json` of the checkpoint directory, or, fetched, `config.json` checked against the
    /// commitment. A config that does not load is an error by name: this machine failed (the CLI's exit 3).
    pub fn config(&self) -> Result<K3Config, String> {
        if self.weights.is_none() {
            let path = self.ckpt.join("config.json");
            return K3Config::from_file(&path).map_err(|e| format!("{}: {e:?} (run from the repository root)", path.display()));
        }
        use kanonic_load::files::CheckpointFiles;
        let v = self.verified();
        let len = v.len("config.json").map_err(|e| format!("the committed config.json: {e:?}"))?;
        let bytes = v.read("config.json", 0, len).map_err(|e| format!("the committed config.json: {e:?}"))?;
        let json: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| format!("config.json is not JSON: {e}"))?;
        K3Config::from_json(&json).map_err(|e| format!("the fetched config: {e:?}"))
    }
}

/// The model at `p`.
pub fn load_model_at(p: &MachinePaths) -> Model {
    let cfg = p.config().unwrap_or_else(|e| panic!("the machine's config: {e}"));
    let luts = Luts::from_spec();
    let weights = match &p.weights {
        None => load_weights(&p.ckpt, &cfg).expect("weights (run from the repository root)"),
        Some(_) => kanonic_load::weights::load_weights_from(p.verified(), &cfg, &Default::default()).expect("the fetched weights"),
    };
    Model::new(cfg, weights, luts).expect("model")
}

/// One piece of the model at `p`: what `opts` selects, and nothing else in memory. The error is the config's or the
/// loader's own message.
pub fn load_piece_at(p: &MachinePaths, opts: &kanonic_load::weights::LoadOptions) -> Result<Model, String> {
    let cfg = p.config()?;
    let weights = match &p.weights {
        None => kanonic_load::weights::load_weights_with(&p.ckpt, &cfg, opts)?,
        Some(_) => kanonic_load::weights::load_weights_from(p.verified(), &cfg, opts)?,
    };
    Model::new(cfg, weights, Luts::from_spec())
}

/// **Open a file only if it is a REGULAR file.** `File::open` on a named pipe blocks until a writer appears, so a FIFO
/// in a posts directory hung a reader forever. Every file a tool reads from a path it was given goes
/// through this or [`read_regular`]: a post, a transcript, a kept trench or snapshot, a start state, a start-root set, an
/// expected request. The check follows symlinks (a link to a regular file reads); a file swapped between the check and
/// the open is outside it (that takes write access to the reader's own filesystem).
pub fn open_regular(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    if !std::fs::metadata(path)?.is_file() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "not a regular file (a pipe, a device or a directory is never read)"));
    }
    std::fs::File::open(path)
}

/// [`open_regular`], read whole.
pub fn read_regular(path: &std::path::Path) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut bytes = Vec::new();
    open_regular(path)?.read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// The verifier's accepted starts from `--accepted-starts FILE` (spec §8.4; the user's own file of
/// `HEX POSITION` lines, which no command edits): the empty set without the flag; a file that does not read, or a line
/// that does not parse, exits 2, by name and line.
pub fn authorized_start_roots_from_args(a: &std::collections::BTreeMap<String, String>, tool: &str) -> crate::start_roots::AuthorizedStartRoots {
    let Some(path) = a.get("accepted-starts") else { return crate::start_roots::AuthorizedStartRoots::new() };
    let text = read_regular(std::path::Path::new(path)).and_then(|b| String::from_utf8(b).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))).unwrap_or_else(|e| {
        eprintln!("{tool}: --accepted-starts {path}: {e}");
        std::process::exit(2);
    });
    crate::start_roots::AuthorizedStartRoots::from_lines(&text).unwrap_or_else(|e| {
        eprintln!("{tool}: --accepted-starts {path}: {e}");
        std::process::exit(2);
    })
}

/// A start state from `--start-state FILE` (its §8.2 bytes), parsed under `cfg`'s shape; `None` without the flag. A file
/// that does not read or parse, or a state that fails `start_roots::check_start_state` against the model, exits 2.
///
/// **`expected_position` bounds a party-served file before it is read**: when the request names an
/// authorized start, the verifier knows its position, hence the exact §8.2 length, and refuses any other length on the
/// opened descriptor. The caller's own `--start-state` (claim, `start-root`) passes `None`: that is its own file.
pub fn start_state_from_args(a: &std::collections::BTreeMap<String, String>, tool: &str, cfg: &kanonic_load::config::K3Config, expected_position: Option<u64>) -> Option<kanonic_machine::state::State> {
    let path = a.get("start-state")?;
    let dims = dims_from_config(cfg);
    let bytes = match expected_position {
        Some(position) => {
            let expected = kanonic_machine::state::state_bytes_len(&dims, position).unwrap_or_else(|| {
                eprintln!("{tool}: --start-state {path}: the authorized position {position} gives no readable length");
                std::process::exit(2);
            });
            read_regular_bounded(std::path::Path::new(path), expected).unwrap_or_else(|e| {
                eprintln!("{tool}: --start-state {path}: {e}");
                std::process::exit(2);
            })
        }
        None => read_regular(std::path::Path::new(path)).unwrap_or_else(|e| {
            eprintln!("{tool}: --start-state {path}: {e}");
            std::process::exit(2);
        }),
    };
    let state = kanonic_machine::state::State::from_serialized(&bytes, &dims).unwrap_or_else(|e| {
        eprintln!("{tool}: --start-state {path}: not a state of this model: {e:?}");
        std::process::exit(2);
    });
    if let Err(e) = crate::start_roots::check_start_state(&state, &dims) {
        eprintln!("{tool}: --start-state {path}: refused: {e:?}");
        std::process::exit(2);
    }
    Some(state)
}

/// [`read_regular`] with an exact length: the opened descriptor's own length must be `expected`, and the read is
/// bounded to it (one byte more is read to detect a file that grew between the metadata and the read).
fn read_regular_bounded(path: &std::path::Path, expected: u64) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let f = open_regular(path)?;
    let len = f.metadata()?.len();
    if len != expected {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{len} bytes; an authorized start at this position is exactly {expected}"),
        ));
    }
    let capacity = usize::try_from(expected).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{expected} bytes does not fit this host"))
    })?;
    let mut bytes = Vec::with_capacity(capacity);
    f.take(expected.saturating_add(1)).read_to_end(&mut bytes)?;
    if bytes.len() != capacity {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("read {} bytes; an authorized start at this position is exactly {expected}", bytes.len()),
        ));
    }
    Ok(bytes)
}

/// The shape of this model's state, from its config: what parses a state's bytes (spec §8.2).
pub fn dims_from_config(cfg: &K3Config) -> kanonic_machine::state::StateDims {
    kanonic_machine::state::StateDims {
        layer_is_kda: (0..cfg.num_hidden_layers).map(|l| cfg.layer_kind(l) == kanonic_load::config::LayerKind::Kda).collect(),
        heads: cfg.linear_attn.num_heads,
        head_dim: cfg.linear_attn.head_dim,
        mla_ckv: cfg.kv_lora_rank,
        mla_krot: cfg.qk_rope_head_dim,
        // One indexer-key width for every MLA layer: the config refuses one where some MLA layer is not a DSA layer.
        mla_idx_k: cfg.dsa.as_ref().map_or(0, |d| d.index_head_dim),
        dsa_index_heads: cfg.dsa.as_ref().map_or(0, |d| d.index_num_heads),
    }
}

/// A tool REFUSES a flag it does not read (exit 2, by name). An unread flag that was silently ignored would change
/// nothing and say nothing: a misspelt flag, or one given to a command that does not read it.
pub fn refuse_unknown_flags(a: &std::collections::BTreeMap<String, String>, known: &[&str], tool: &str) {
    for k in a.keys() {
        if !known.contains(&k.as_str()) && !MACHINE_FLAGS.contains(&k.as_str()) {
            eprintln!("{tool}: unknown flag --{k} (it reads: {known:?} and {MACHINE_FLAGS:?})");
            std::process::exit(2);
        }
    }
}

/// As [`refuse_unknown_flags`], for a tool that does not read the machine flag pair: `known` is the whole list.
pub fn refuse_flags_not_in(a: &std::collections::BTreeMap<String, String>, known: &[&str], tool: &str) {
    for k in a.keys() {
        if !known.contains(&k.as_str()) {
            eprintln!("{tool}: unknown flag --{k} (it reads: {known:?})");
            std::process::exit(2);
        }
    }
}

/// The repository root, derived from this crate's manifest location.
///
/// The other helpers here are relative to the working directory on purpose: the binaries run from the repository root.
/// `cargo test` sets the working directory to the PACKAGE directory, so a test uses this root instead (without a
/// global `set_current_dir` that every other test in the process would race against).
pub fn repo_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

/// The fixture's model, loaded from the repository root rather than from the working directory: for tests, which
/// cargo runs from the PACKAGE directory. See [`repo_root`].
pub fn load_model_rooted() -> Model {
    load_model_from(&repo_root(), None)
}

fn load_model_from(root: &Path, gate_lower_bound: Option<f64>) -> Model {
    ensure_fixture();
    let ckpt = root.join(kanonic_machine::fixture::DIR);
    let mut cfg =
        K3Config::from_file(&ckpt.join("config.json")).expect("config");
    if let Some(lb) = gate_lower_bound {
        assert!(
            cfg.linear_attn.gate_lower_bound.is_none(),
            "the fixture already selects branch (a) — this helper exists because it does not, \
             so if that changed the whole premise needs re-reading"
        );
        cfg.linear_attn.gate_lower_bound = Some(lb);
    }
    let luts = Luts::from_spec();
    let weights = load_weights(&ckpt, &cfg).expect("weights");
    Model::new(cfg, weights, luts).expect("model")
}

/// The synthetic K3.1 fixture (`kanonic-fixture`, seed 1, packed experts with the DSA indexer, or dense), generated on first
/// use with its commitment (`kanonic_fixture::ensure`). Derived from no real weights.
pub(crate) fn ensure_fixture_with(experts: kanonic_fixture::Experts) -> std::path::PathBuf {
    kanonic_fixture::ensure(&repo_root(), experts, true)
}

/// THE fixture (`kanonic_machine::fixture`), generated if missing. The path `fixture` names must be the one the fixture crate
/// writes, VERSION included: asserted, so the two can never drift apart silently.
pub fn ensure_fixture() -> std::path::PathBuf {
    let dir = ensure_fixture_with(kanonic_fixture::Experts::Packed);
    assert_eq!(dir, repo_root().join(kanonic_machine::fixture::DIR), "kanonic_machine::fixture names another fixture than kanonic-fixture writes");
    dir
}

/// The K3-shaped twin (no DSA), generated if missing; see [`ensure_fixture`].
pub(crate) fn ensure_fixture_nodsa() -> std::path::PathBuf {
    let dir = kanonic_fixture::ensure(&repo_root(), kanonic_fixture::Experts::Packed, false);
    assert_eq!(dir, repo_root().join(kanonic_machine::fixture::NODSA_DIR), "kanonic_machine::fixture names another twin than kanonic-fixture writes");
    dir
}

/// 32 bytes as 64 lowercase hex characters, in byte order.
pub fn hex32(b: &[u8; 32]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// 64 LOWERCASE hex characters as 32 bytes (a request nonce, a digest; spec §8.4); `None` for anything else, an
/// uppercase digit or a sign included (`u8::from_str_radix` alone accepts both: two spellings of one value).
pub fn parse_hex32(h: &str) -> Option<[u8; 32]> {
    if h.len() != 64 || !h.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&h[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

/// **The K3-shaped twin, by name** — NOT "the fixture" (`kanonic_machine::fixture::DIR`, the DSA fixture): the same synthetic
/// fixture with no DSA indexer, every shared tensor bit-identical. For the one test whose anchor IS the dense MLA path:
/// select-all = dense.
pub fn load_twin_nodsa_rooted() -> Model {
    let ckpt = ensure_fixture_nodsa();
    let cfg = K3Config::from_file(&ckpt.join("config.json")).expect("K3-shaped twin config");
    assert!(cfg.dsa.is_none(), "the K3-shaped twin has no dsa_config");
    let luts = Luts::from_spec();
    let weights = load_weights(&ckpt, &cfg).expect("K3-shaped twin weights");
    Model::new(cfg, weights, luts).expect("model")
}

/// **The DSA fixture** (Kimi K3.1): the synthetic fixture with its seeded DSA indexer on its two MLA layers. `topk`
/// overrides `dsa_config.index_topk` for the test, so a test exercises the selection whatever k the fixture's config
/// carries.
pub fn load_model_dsa_rooted(topk: Option<usize>) -> Model {
    let ckpt = ensure_fixture();
    let mut cfg = K3Config::from_file(&ckpt.join("config.json")).expect("DSA fixture config");
    let d = cfg.dsa.as_mut().expect("the DSA fixture carries a dsa_config");
    if let Some(k) = topk {
        d.index_topk = k;
    }
    let luts = Luts::from_spec();
    let weights = load_weights(&ckpt, &cfg).expect("DSA fixture weights");
    Model::new(cfg, weights, luts).expect("model")
}

/// The demo token stream, resolved from the repo root — for tests, which
/// cargo runs with cwd at the package directory (see [`repo_root`]).
pub fn tokens_rooted() -> Vec<usize> {
    let raw = std::fs::read_to_string(repo_root().join("spec/tokens1000.json")).expect("tokens");
    let value: Value = serde_json::from_str(&raw).expect("tokens json");
    value["ids"]
        .as_array()
        .expect("ids array")
        .iter()
        .map(|x| x.as_u64().expect("token integer") as usize)
        .collect()
}

pub fn tokens() -> Vec<usize> {
    tokens_at(Path::new(TOKENS))
}

/// The token stream at `p` (`{"ids": [...]}`), the body `tokens` always had with the path as an argument.
/// `kanonic claim --tokens FILE` reads its prompt from here; the claim
/// publishes the prompt, so the challenger never reads a token file.
pub fn tokens_at(p: &Path) -> Vec<usize> {
    let raw = std::fs::read_to_string(p).expect("tokens (run from the repository root)");
    let value: Value = serde_json::from_str(&raw).expect("tokens json");
    value["ids"]
        .as_array()
        .expect("ids array")
        .iter()
        .map(|x| x.as_u64().expect("token integer") as usize)
        .collect()
}

/// The trusted checkpoint root from `p.commitment`: read at the first call for `p`, and the same for every later call
/// (`MachinePaths::root`).
pub fn decode_root_at(p: &MachinePaths) -> [u8; 32] {
    *p.root.get_or_init(|| read_root(&p.commitment))
}

/// A commitment file's model root, or why it has none (read before anything trusts it, so a file that is
/// not a commitment is refused by name, never a panic).
pub fn read_root_checked(commitment: &std::path::Path) -> Result<[u8; 32], String> {
    let raw = std::fs::read_to_string(commitment).map_err(|e| format!("not readable ({e})"))?;
    let value: Value = serde_json::from_str(&raw).map_err(|e| format!("not JSON ({e})"))?;
    if value["format"].as_str() != Some(kanonic_tags::label::MODEL_COMMITMENT) {
        return Err(format!("not a model commitment (its format is {})", value["format"]));
    }
    value["model_root"].as_str().and_then(parse_hex32).ok_or_else(|| "its model_root is not 64 hex characters".to_string())
}

fn read_root(commitment: &std::path::Path) -> [u8; 32] {
    let raw = std::fs::read_to_string(commitment).expect("trusted commitment json");
    let value: Value = serde_json::from_str(&raw).expect("commitment json");
    assert_eq!(
        value["format"].as_str(),
        Some(kanonic_tags::label::MODEL_COMMITMENT),
        "trusted commitment format"
    );
    let hex = value["model_root"]
        .as_str()
        .expect("model_root string");
    parse_hex32(hex).expect("model_root: 64 lowercase hex characters")
}

/// **A party's OWN pre-state**: the committed fields exactly as handed over,
/// every derived field rederived under this party's weights.
///
/// §8.3 commits `(c_kv, k_rot)`; `k_pass`/`v` are RAM, derived at append by
/// whichever weights appended them. A party's transition is
/// `T_W(committed pre-state)` by definition, so anything that computes a
/// party's transition (a rule's replay of a layer) starts here, so the
/// transition it replays is the one ITS weights produce from the committed fields. On honest data the values are
/// the cached ones; on the dispute path only.
pub(crate) fn own_pre_state(model: &kanonic_machine::model::Model, pre: &kanonic_machine::state::State) -> kanonic_machine::state::State {
    let mut own = pre.clone();
    // Lazily, so a replay holds one attention set's derived rows, never the whole cache's.
    model.prepare_lazy_mla(&mut own);
    own
}

#[cfg(test)]
mod tests {
    /// **A checkpoint whose KDA exponents could take `kda_z9`'s alignment past 128 bits is refused when the
    /// model loads**, by layer and row (spec §11), not left to panic at some inputs inside a rule. The fixture's own
    /// weights load (the control); with one KDA layer's `dt_bias` exponent moved 120 above its rows, `Model::new`
    /// refuses it, and with it moved back the same weights load again.
    #[test]
    fn a_checkpoint_past_the_kda_z9_bound_is_refused_at_load() {
        use kanonic_load::config::LayerKind;
        use kanonic_load::weights::{load_weights, Operand};
        super::ensure_fixture();
        let ckpt = super::repo_root().join(kanonic_machine::fixture::DIR);
        let cfg = super::K3Config::from_file(&ckpt.join("config.json")).expect("config");
        let kda = (0..cfg.num_hidden_layers).find(|&l| cfg.layer_kind(l) == LayerKind::Kda).expect("a KDA layer");
        let name = format!("model.layers.{kda}.self_attn.dt_bias");
        let load = |shift: i32| {
            let mut w = load_weights(&ckpt, &cfg).expect("weights");
            match w.tensors.get_mut(&name) {
                Some(Operand::Int16(t)) => t.e_rows[0] += shift,
                _ => panic!("the premise: {name} is an int16 tensor"),
            }
            kanonic_machine::model::Model::new(cfg.clone(), w, kanonic_machine::lut::Luts::from_spec())
        };
        assert!(load(0).is_ok(), "the control: the fixture's weights load");
        let e = load(120).err().expect("dt_bias 120 exponents up: refused");
        assert!(e.contains(&format!("KDA layer {kda}")) && e.contains("dt_bias's exponent"), "by layer and cause: {e}");
    }

    /// **A checkpoint whose KDA q/k conv tap exponent leaves [−58, −2] is refused at load** (the L2
    /// input grid `e_min + e_w − 15` must stay in [−120, 0] for every window base), by layer and part; the edges inside
    /// and the v tap (not bound: it does not feed L2) load, and the fixture's own weights are the control.
    #[test]
    fn a_checkpoint_past_the_conv_tap_bound_is_refused_at_load() {
        use kanonic_load::config::LayerKind;
        use kanonic_load::weights::{load_weights, Operand};
        super::ensure_fixture();
        let ckpt = super::repo_root().join(kanonic_machine::fixture::DIR);
        let cfg = super::K3Config::from_file(&ckpt.join("config.json")).expect("config");
        let kda = (0..cfg.num_hidden_layers).find(|&l| cfg.layer_kind(l) == LayerKind::Kda).expect("a KDA layer");
        let name = |part: &str| format!("model.layers.{kda}.self_attn.{part}_conv1d.weight");
        let base_model = |cfg: kanonic_load::config::K3Config, w: kanonic_load::weights::WeightStore| {
            kanonic_machine::model::Model::new(cfg, w, kanonic_machine::lut::Luts::from_spec())
        };
        let base = || base_model(cfg.clone(), load_weights(&ckpt, &cfg).expect("weights"));
        assert!(base().is_ok(), "the control: the fixture's own weights load");
        let load = |part: &str, e: i32| {
            let mut w = load_weights(&ckpt, &cfg).expect("weights");
            match w.tensors.get_mut(&name(part)) {
                Some(Operand::Int16(t)) => t.e_rows[0] = e,
                _ => panic!("the premise: {part}_conv1d is an int16 tensor"),
            }
            kanonic_machine::model::Model::new(cfg.clone(), w, kanonic_machine::lut::Luts::from_spec())
        };
        assert!(load("q", -58).is_ok() && load("q", -2).is_ok(), "the q edges inside are admitted");
        assert!(load("k", -58).is_ok() && load("k", -2).is_ok(), "the k edges inside are admitted");
        for (part, e) in [("q", -59), ("q", -1), ("k", -59), ("k", -1)] {
            let err = load(part, e).err().expect("outside the bound: refused");
            assert!(
                err.contains(&format!("KDA layer {kda}")) && err.contains(&format!("{part}_conv1d's exponent {e}")) && err.contains("[-58, -2]"),
                "{part} at {e}: {err}"
            );
        }
        assert!(load("v", -1).is_ok(), "the v tap is not bound: it does not feed L2");
        // Each present q/k tap is checked independently of the decay pair; with `dt_bias` absent and
        // the q tap at −1 the load is refused (a `continue` on the missing pair must not skip it).
        let mut w = load_weights(&ckpt, &cfg).expect("weights");
        w.tensors.remove(&format!("model.layers.{kda}.self_attn.dt_bias"));
        match w.tensors.get_mut(&name("q")) {
            Some(Operand::Int16(t)) => t.e_rows[0] = -1,
            _ => panic!("the premise: q_conv1d is an int16 tensor"),
        }
        let err = base_model(cfg.clone(), w).err().expect("the q tap −1 with dt_bias absent: refused");
        assert!(err.contains(&format!("KDA layer {kda}")) && err.contains("q_conv1d's exponent -1"), "{err}");
    }

    /// **One spelling per value** (spec §8.4: lowercase hex): `u8::from_str_radix` alone also takes an uppercase digit
    /// and a leading `+`, so one nonce or root had several spellings.
    #[test]
    fn a_hex32_is_64_lowercase_hex_characters_and_nothing_else() {
        let low = "00ff".repeat(16);
        assert_eq!(super::parse_hex32(&low), Some(core::array::from_fn(|i| if i % 2 == 0 { 0x00 } else { 0xff })), "the canonical form");
        for (bad, why) in [
            ("00FF".repeat(16), "an uppercase digit"),
            (format!("+f{}", "00".repeat(31)), "a sign inside a byte pair"),
            ("00ff".repeat(16)[..63].to_string(), "63 characters"),
            (format!("{}0", "00ff".repeat(16)), "65 characters"),
            (format!("{}g", "00".repeat(31) + "0"), "a non-hex character"),
            (format!("{} ", "00".repeat(31) + "0"), "a space"),
        ] {
            assert_eq!(super::parse_hex32(&bad), None, "{why}: `{bad}` must be refused");
        }
    }

    /// **A party-served start state is bounded by the authorized position's exact length before
    /// it is parsed.** The opened descriptor's length decides; one byte short or long is refused, and the reader never
    /// consumes past the expected length.
    #[test]
    fn a_bounded_start_read_refuses_a_wrong_length() {
        let dir = std::env::temp_dir().join(format!("kanonic-start-read-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("the test's directory");
        let path = dir.join("state.bin");
        for (len, ok) in [(4usize, true), (3, false), (5, false)] {
            std::fs::write(&path, vec![0u8; len]).expect("write");
            match super::read_regular_bounded(&path, 4) {
                Ok(bytes) => {
                    assert!(ok, "{len} bytes for an expected 4 must be refused");
                    assert_eq!(bytes.len(), 4, "{len}: the read is the expected length");
                }
                Err(e) => assert!(!ok, "{len} bytes for an expected 4 must be read: {e}"),
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
