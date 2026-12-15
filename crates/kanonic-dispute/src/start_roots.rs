//! **The verifier's authorized start roots** (spec §8.4). A claim a verifier admits begins either from the empty state
//! or from a start the verifier has AUTHORIZED explicitly, by its start root: the root of the claim's `start` record
//! (`Start::root`: the spec root, the model root and the start state's root), so an authorization names the rules and
//! the weights too.
//!
//! The set is the verifier's own configuration: a file the USER writes and the CLI only reads (`--accepted-starts FILE`,
//! one `HEX POSITION` line a start, read by [`AuthorizedStartRoots::from_lines`]; `kanonic start-root` prints a state's
//! line), or a value an embedder builds through the API. It is never taken from a claim. It is unrelated to any cache, checkpoint or snapshot of a run or a dispute: those are the
//! parties' own data, and this is the verifier's trust.
//!
//! Each entry carries the start state's position counter (`State::pos`, the number of tokens behind it).
//! A claim's position `t` is at counter `position + t`, and the verifiers compare the counters the claim commits with
//! that.
//!
//! **Authorize only a state you computed yourself**, by running its prefix from the empty state with this model: the set
//! is TRUSTED configuration, and an authorized start's state is never checked again. No check of a state's bytes can
//! show that some run reaches it (a recurrence state or a cache row in range proves nothing about its history); only
//! reproducing it does (SECURITY_CONSIDERATIONS.md §5, "What is trusted, and by whom").
//!
//! **[`AuthorizedStartRoots::authorize`] still checks the state against the model** ([`check_start_state`]): the
//! layers and their kinds, every MLA layer's rows (`pos` of each part it has), every row's width and every indexer
//! key's §11 domain, every KDA convolution window's width and AF1 base, and the position's range; and it records the
//! state's OWN counter. A state that fails one makes rules void where an honest run computes: from rows other than
//! `pos` every honest MLA evidence is void, from a window base outside the AF1 range every KDA rule
//! of that layer is, and a DSA state without its indexer cache commits to another root.
//!
//! **A start's prompt is NOT private.** Every challenger replays from the start's state, so its bytes are published to
//! them, and an MLA cache can be inverted back to the tokens that produced it. A cached system prompt is recoverable by
//! anyone who can dispute a claim made from it.
//!
//! This module reads no file: the CLI reads the user's own file of accepted starts (`--accepted-starts FILE`).

use kanonic_machine::ops::{dsa_key_in_domain, kf19_is_canonical, AF1_BASE_OFFSET, AF1_E_MAX, AF1_E_MIN};
use kanonic_machine::state::{LayerState, State, StateDims};
use std::collections::BTreeMap;

/// Why a state is not authorized as a start. Each names one failing check (a hint: a state may fail several).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StartStateError {
    /// The state has `got` layers; the model has `expected`.
    Layers { expected: usize, got: usize },
    /// Layer `layer` is a KDA layer where the model has an MLA layer, or the other way round.
    Kind { layer: usize },
    /// MLA layer `layer` holds `rows` rows of `part` where a run holds `expected`: `pos` of `c_kv` and `k_rot`, and of
    /// `idx_k` on a model with the DSA indexer (none without it).
    Rows { layer: usize, part: &'static str, rows: u64, expected: u64 },
    /// A row of `part` (or, on a KDA layer, its recurrence state or a convolution window) is not the model's width.
    Width { layer: usize, part: &'static str },
    /// A KF19 part of `part` in layer `layer` holds a value with no canonical KF19 encoding (a typed state's element
    /// outside the encoding; the wire decoder already refuses one). `commit_state` would otherwise panic.
    NonCanonical { layer: usize, part: &'static str },
    /// An indexer key of MLA layer `layer` is outside §11's domain (`|k| · H · d · 2^30 < 2^63`, or zero).
    Key { layer: usize },
    /// A convolution window of KDA layer `layer` has AF1 base `base`, outside `[AF1_E_MIN − 7, AF1_E_MAX − 7]` = [−47, 17]:
    /// no store writes one, and the KDA step refuses it, so every rule of that layer would be void.
    WindowBase { layer: usize, base: i32 },
    /// The position is not below [`MAX_START_POSITION`].
    Position(u64),
    /// The start root is already authorized.
    Already([u8; 32]),
}

/// A start's position stays below 2^62. That alone does not prove a claim's sums stay in u64: `max_output_tokens` is
/// the request's own 64-bit field, and the core does not cap the context. The embedder caps the declared context at
/// admission (SECURITY_CONSIDERATIONS.md §5, duty 1: start + input + `max_output_tokens` ≤ `N_max`). The referee's own
/// position sums (`adjudicate`: the start plus a pass index of the disputed trench) are plain `u64` additions: the
/// start is below 2^62 and a claim's positions are at most `wire::MAX_CLAIM_POSITIONS` (2^24), so they cannot wrap.
pub(crate) const MAX_START_POSITION: u64 = 1 << 62;

/// **The checks a start state passes before it is authorized** (spec §8.4), against the model's state dimensions:
/// - the layer count and each layer's kind;
/// - every MLA layer: `pos` rows of `c_kv` and of `k_rot`, and of `idx_k` on a model with the DSA indexer (none without
///   it), as every pass from the empty state appends one; every row of its part's width; every key in §11's domain;
/// - every KDA layer: its heads and head width, its recurrence state's size, and each convolution window's width,
///   AF1 base (in [−47, 17]) and canonical KF19 values;
/// - every MLA row's canonical KF19 values (a typed state; the wire decoder already refuses a noncanonical one);
/// - the position below [`MAX_START_POSITION`].
///
/// These are NECESSARY for a state some run reaches, not sufficient: a value in range says nothing of the run behind
/// it. Authorize only a state you reproduced from its prefix (the module's comment).
pub fn check_start_state(state: &State, dims: &StateDims) -> Result<(), StartStateError> {
    if state.pos >= MAX_START_POSITION {
        return Err(StartStateError::Position(state.pos));
    }
    if state.layers.len() != dims.layer_is_kda.len() {
        return Err(StartStateError::Layers { expected: dims.layer_is_kda.len(), got: state.layers.len() });
    }
    let (b_min, b_max) = (AF1_E_MIN - AF1_BASE_OFFSET, AF1_E_MAX - AF1_BASE_OFFSET);
    for (layer, (l, &kda)) in state.layers.iter().zip(&dims.layer_is_kda).enumerate() {
        match l {
            LayerState::Kda(k) if kda => {
                let width = dims.heads * dims.head_dim;
                if k.heads != dims.heads || k.head_dim != dims.head_dim || k.s().len() != width * dims.head_dim {
                    return Err(StartStateError::Width { layer, part: "recurrence state" });
                }
                for w in k.conv().iter().flatten() {
                    if w.vals.len() != width {
                        return Err(StartStateError::Width { layer, part: "convolution window" });
                    }
                    if !(b_min..=b_max).contains(&w.e) {
                        return Err(StartStateError::WindowBase { layer, base: w.e });
                    }
                    if w.vals.iter().any(|&v| !kf19_is_canonical(v)) {
                        return Err(StartStateError::NonCanonical { layer, part: "convolution window" });
                    }
                }
            }
            LayerState::Mla(m) if !kda => {
                let idx_rows = if dims.mla_idx_k > 0 { state.pos } else { 0 };
                for (part, rows, expected, width) in [
                    ("c_kv", &m.c_kv, state.pos, dims.mla_ckv),
                    ("k_rot", &m.k_rot, state.pos, dims.mla_krot),
                    ("idx_k", &m.idx_k, idx_rows, dims.mla_idx_k),
                ] {
                    if rows.len() as u64 != expected {
                        return Err(StartStateError::Rows { layer, part, rows: rows.len() as u64, expected });
                    }
                    if rows.iter().any(|r| r.len() != width) {
                        return Err(StartStateError::Width { layer, part });
                    }
                    if rows.iter().flatten().any(|&v| !kf19_is_canonical(v)) {
                        return Err(StartStateError::NonCanonical { layer, part });
                    }
                }
                if m.idx_k.iter().flatten().any(|&k| !dsa_key_in_domain(k as i64, dims.dsa_index_heads, dims.mla_idx_k)) {
                    return Err(StartStateError::Key { layer });
                }
            }
            _ => return Err(StartStateError::Kind { layer }),
        }
    }
    Ok(())
}

/// One authorized start. (a position only; a user annotates their own file with `#` lines.)
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AuthorizedStart {
    /// The start state's position counter: the tokens behind it.
    pub position: u64,
}

/// The set, keyed by start root.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct AuthorizedStartRoots {
    entries: BTreeMap<[u8; 32], AuthorizedStart>,
}

impl AuthorizedStartRoots {
    /// The empty set: only the empty start is admitted.
    pub fn new() -> AuthorizedStartRoots {
        AuthorizedStartRoots::default()
    }

    /// **Authorize a start from its state**, as `kanonic start-root` computes it: the state must pass
    /// [`check_start_state`] against `dims` (the model's); the start root is `Start::root` over `spec_root`, `model_root`
    /// and the state's root; the position recorded is the state's own counter. Returns the start root; changes nothing
    /// on an error. Authorize only a state you reproduced from its prefix (the module's comment).
    pub fn authorize(&mut self, spec_root: [u8; 32], model_root: [u8; 32], state: &State, dims: &StateDims) -> Result<[u8; 32], StartStateError> {
        check_start_state(state, dims)?;
        let root = crate::request::Start { spec_root, model_root, state_root: crate::state_tree::commit_state(state).root }.root();
        if !self.add(root, state.pos) {
            return Err(StartStateError::Already(root));
        }
        Ok(root)
    }

    /// Record `root` with `position` AS GIVEN: what reading the user's file needs ([`Self::from_lines`]). To authorize
    /// a start, use [`Self::authorize`], which checks the state and takes its position from it. Returns false, changing
    /// nothing, when `root` is already authorized.
    pub fn add(&mut self, root: [u8; 32], position: u64) -> bool {
        if self.entries.contains_key(&root) {
            return false;
        }
        self.entries.insert(root, AuthorizedStart { position });
        true
    }

    /// Withdraw `root`. Returns false when it was not authorized.
    pub fn remove(&mut self, root: &[u8; 32]) -> bool {
        self.entries.remove(root).is_some()
    }

    /// The entry of `root`, if authorized.
    pub fn get(&self, root: &[u8; 32]) -> Option<&AuthorizedStart> {
        self.entries.get(root)
    }

    /// Is `root` authorized?
    pub fn contains(&self, root: &[u8; 32]) -> bool {
        self.entries.contains_key(root)
    }

    /// Every entry, in root order.
    pub fn list(&self) -> Vec<([u8; 32], AuthorizedStart)> {
        self.entries.iter().map(|(r, e)| (*r, e.clone())).collect()
    }

    /// How many starts are authorized.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Is the set empty?
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The set as the user's file: one `HEX POSITION` line a start, in root order.
    pub fn to_lines(&self) -> String {
        self.entries.iter().map(|(r, e)| format!("{} {}\n", crate::honest::hex32(r), e.position)).collect()
    }

    /// **The set from the user's file**: one start a line, `HEX POSITION` (64 hex characters, a space, the
    /// start state's position counter); blank lines and lines starting with `#` are the user's own notes. Refused by
    /// its line number: a line of another shape, a root that is not 64 hex characters, a position that is not a number,
    /// and a root listed twice.
    pub fn from_lines(text: &str) -> Result<AuthorizedStartRoots, String> {
        let mut set = AuthorizedStartRoots::new();
        for (i, line) in text.lines().enumerate() {
            let n = i + 1;
            let l = line.trim();
            if l.is_empty() || l.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = l.split_whitespace().collect();
            let [hex, pos] = parts[..] else {
                return Err(format!("line {n}: `{l}` is not `HEX POSITION`"));
            };
            let root = crate::honest::parse_hex32(hex).ok_or(format!("line {n}: `{hex}` is not 64 hex characters"))?;
            let position: u64 = pos.parse().map_err(|_| format!("line {n}: `{pos}` is not a position"))?;
            if !set.add(root, position) {
                return Err(format!("line {n}: root {hex} listed twice"));
            }
        }
        Ok(set)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Add, remove and list round-trip through the user's file; a root already in the set is not added twice; an
    /// unknown root is not in the set; notes and blank lines are skipped; each malformed line is refused by its number.
    #[test]
    fn the_set_round_trips_through_the_users_file_and_refuses_malformed_lines() {
        let mut set = AuthorizedStartRoots::new();
        assert!(set.add([1; 32], 12));
        assert!(set.add([2; 32], 40));
        assert!(!set.add([1; 32], 12), "a root already authorized");
        assert!(set.contains(&[2; 32]) && !set.contains(&[3; 32]));
        let back = AuthorizedStartRoots::from_lines(&set.to_lines()).expect("its own lines");
        assert_eq!(back, set);
        assert_eq!(back.get(&[2; 32]).map(|e| e.position), Some(40));
        let noted = format!("# the system prompt, v3\n\n  {}  40  \n", "02".repeat(32));
        assert_eq!(AuthorizedStartRoots::from_lines(&noted).expect("a note, a blank line, spaces").get(&[2; 32]).map(|e| e.position), Some(40));
        assert!(set.remove(&[1; 32]) && !set.remove(&[1; 32]));
        assert_eq!(set.list().len(), 1);
        let hex = "ab".repeat(32);
        for (bad, why) in [
            (format!("{hex}"), "line 1: `"),
            (format!("{hex} 1 2"), "line 1: `"),
            (format!("# a note\n00 1"), "line 2: `00` is not 64 hex characters"),
            (format!("{hex} -1"), "line 1: `-1` is not a position"),
            (format!("{hex} 1\n{hex} 2"), "line 2: root"),
        ] {
            let e = AuthorizedStartRoots::from_lines(&bad).expect_err(&bad);
            assert!(e.starts_with(why), "{bad}: {e}");
        }
    }

    /// **A start is authorized only from a state that passes the model's checks** (necessary, not
    /// reachability: no check of bytes shows a run reaches it).
    /// A two-layer state (KDA, then MLA with an indexer key), three cached rows, against the model's dims:
    /// - at position 3 it is authorized, under `Start::root`, with position 3; a second time it is refused;
    /// - each single defect is refused by its own check, and the set is unchanged: a position other than the rows
    ///   (2, 4, 5), one `k_rot` or `idx_k` row short, ALL `idx_k` rows removed, an `idx_k` row on
    ///   a model without the indexer, a row of another width, a key outside §11's domain, a KDA window base outside
    ///   [−47, 17] (500; the edges −48 and 18), another layer count, another layer kind, a position of 2^62;
    /// - the edges inside are authorized (bases −47 and 17); a plain MLA state on a plain MLA model is; a model with no
    ///   MLA layer authorizes a position of 2^40.
    #[test]
    fn a_start_is_authorized_only_from_a_state_that_passes_the_models_checks() {
        let dims = StateDims { layer_is_kda: vec![true, false], heads: 2, head_dim: 4, mla_ckv: 3, mla_krot: 2, mla_idx_k: 2, dsa_index_heads: 1 << 20 };
        let plain = StateDims { mla_idx_k: 0, dsa_index_heads: 0, ..dims.clone() };
        let state = |pos: u64, rows: usize, edit: &dyn Fn(&mut State)| {
            let mut s = State::new(&[true, false], 2, 4);
            if let LayerState::Mla(m) = &mut s.layers[1] {
                for r in 0..rows {
                    m.c_kv.push(vec![r as i32; 3]);
                    m.k_rot.push(vec![-(r as i32); 2]);
                    m.idx_k.push(vec![1; 2]);
                }
            }
            s.pos = pos;
            edit(&mut s);
            s
        };
        fn mla(s: &mut State) -> &mut kanonic_machine::state::MlaLayerState {
            match &mut s.layers[1] {
                LayerState::Mla(m) => m,
                _ => unreachable!(),
            }
        }
        let base = |e: i32| move |s: &mut State| {
            if let LayerState::Kda(k) = &mut s.layers[0] {
                k.conv_mut()[1][2].e = e;
            }
        };
        let none = |_: &mut State| {};
        let (spec, model) = ([7u8; 32], [9u8; 32]);
        let mut failures = Vec::new();
        let mut set = AuthorizedStartRoots::new();
        let good = state(3, 3, &none);
        match set.authorize(spec, model, &good, &dims) {
            Ok(root) => {
                let want = crate::request::Start { spec_root: spec, model_root: model, state_root: crate::state_tree::commit_state(&good).root }.root();
                if root != want || set.get(&root).map(|e| e.position) != Some(3) {
                    failures.push(format!("the passing state: root {} or position {:?}", root == want, set.get(&root).map(|e| e.position)));
                }
                if set.authorize(spec, model, &good, &dims) != Err(StartStateError::Already(root)) {
                    failures.push("the passing state twice: not refused as already authorized".into());
                }
            }
            Err(e) => failures.push(format!("the passing state: refused {e:?}")),
        }
        use StartStateError as E;
        let rows = |part: &'static str, rows: u64, expected: u64| E::Rows { layer: 1, part, rows, expected };
        let cases: Vec<(&str, State, StateDims, E)> = vec![
            ("position 2, three rows", state(2, 3, &none), dims.clone(), rows("c_kv", 3, 2)),
            ("position 4, three rows", state(4, 3, &none), dims.clone(), rows("c_kv", 3, 4)),
            ("position 5, three rows", state(5, 3, &none), dims.clone(), rows("c_kv", 3, 5)),
            ("k_rot one row short", state(3, 3, &|s| drop(mla(s).k_rot.pop())), dims.clone(), rows("k_rot", 2, 3)),
            ("idx_k one row short", state(3, 3, &|s| drop(mla(s).idx_k.pop())), dims.clone(), rows("idx_k", 2, 3)),
            ("idx_k removed whole", state(3, 3, &|s| mla(s).idx_k.clear()), dims.clone(), rows("idx_k", 0, 3)),
            ("idx_k on a model without the indexer", state(3, 3, &none), plain.clone(), rows("idx_k", 3, 0)),
            ("a c_kv row of width 4", state(3, 3, &|s| mla(s).c_kv[2].push(0)), dims.clone(), E::Width { layer: 1, part: "c_kv" }),
            ("a noncanonical c_kv element", state(3, 3, &|s| mla(s).c_kv[0][0] = 32769), dims.clone(), E::NonCanonical { layer: 1, part: "c_kv" }),
            ("a noncanonical conv window element", state(3, 3, &|s| {
                if let LayerState::Kda(k) = &mut s.layers[0] {
                    k.conv_mut()[0][0].vals[0] = 32769;
                }
            }), dims.clone(), E::NonCanonical { layer: 0, part: "convolution window" }),
            ("a key outside the domain", state(3, 3, &|s| mla(s).idx_k[0][1] = 1 << 12), dims.clone(), E::Key { layer: 1 }),
            ("a window base of 500", state(3, 3, &base(500)), dims.clone(), E::WindowBase { layer: 0, base: 500 }),
            ("a window base of 18", state(3, 3, &base(18)), dims.clone(), E::WindowBase { layer: 0, base: 18 }),
            ("a window base of -48", state(3, 3, &base(-48)), dims.clone(), E::WindowBase { layer: 0, base: -48 }),
            ("a model of three layers", state(3, 3, &none), StateDims { layer_is_kda: vec![true, false, false], ..dims.clone() }, E::Layers { expected: 3, got: 2 }),
            ("an MLA model's layer 0", state(3, 3, &none), StateDims { layer_is_kda: vec![false, false], ..dims.clone() }, E::Kind { layer: 0 }),
            ("position 2^62", state(3, 3, &|s| s.pos = MAX_START_POSITION), dims.clone(), E::Position(MAX_START_POSITION)),
        ];
        for (what, bad, d, want) in cases {
            let before = set.clone();
            match set.authorize(spec, model, &bad, &d) {
                Err(e) if e == want => {}
                other => failures.push(format!("{what}: {other:?}, owed {want:?}")),
            }
            if set != before {
                failures.push(format!("{what}: the set changed"));
            }
        }
        let edges = |s: &mut State| {
            if let LayerState::Kda(k) = &mut s.layers[0] {
                k.conv_mut()[1][2].e = -47;
                k.conv_mut()[0][0].e = 17;
            }
        };
        for (what, s, d) in [
            ("bases -47 and 17", state(3, 3, &edges), &dims),
            ("a plain MLA state on a plain MLA model", state(3, 3, &|s| mla(s).idx_k.clear()), &plain),
        ] {
            if let Err(e) = check_start_state(&s, d) {
                failures.push(format!("{what}: refused {e:?}"));
            }
        }
        let mut kda_only = State::new(&[true], 2, 4);
        kda_only.pos = 1 << 40;
        if let Err(e) = check_start_state(&kda_only, &StateDims { layer_is_kda: vec![true], ..plain.clone() }) {
            failures.push(format!("a model with no MLA layer: {e:?}"));
        }
        assert!(failures.is_empty(), "authorize:\n  {}", failures.join("\n  "));
    }
}
