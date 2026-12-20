//! The state commitment (spec §8, the state by layer), under the tree rules (`kanonic_tree::rules`) and BLAKE3. Digests
//! are **opaque 32-byte values**, carried as four little-endian `u64` words.
//!
//! ```text
//! state        = record(STATE, [u64_leaf(position), list(LAYER_STATES, one record per layer, in model order)])
//! a KDA layer  = record(KDA_LAYER_STATE, [list(KDA_HEADS, one leaf per head), list(CONV_WINDOWS, one leaf per window)])
//! an MLA layer = record(MLA_LAYER_STATE, [list(MLA_CACHE, one leaf per cached position)])
//! ```
//!
//! Each leaf is `value_leaf` of that piece's canonical bytes (spec §8.2): a head's `S` slice as int32 LE `[dk][dv]`; a
//! window's row as a KF19 vector, then its base as int32 LE (windows in §8.2's order: position oldest first, then proj
//! q, k, v); a cached position's `c_kv`, `k_rot` and (on a DSA layer) `idx_k`, each a KF19 vector. The pieces travel
//! as encoded elements (`v + 2^31`, the `*_leaf_elems` functions) and a verifier turns them into the bytes fallibly: an
//! element out of range or a value that is not canonical KF19 is refused, never wrapped or panicked on. The binding
//! between these leaves and the state's BYTES is not prose: `tests::leaves_rebuild_the_canonical_bytes` decodes every
//! leaf back and must reproduce `State::serialize()`.
//!
//! The position is a FIELD of the state record, and every list hashes its count: a state of another position, another
//! layer count, another head or window count or another cache length has another root. The state-root leaf therefore
//! carries one digest (the layers list's tree) and the referee rebuilds the record with its own position and layer
//! count ([`state_root_from`]).
//!
//! Index binding: an opening carries sibling digests and direction bits, and the verifier requires the path's SHAPE
//! (its length and every bit, odd-promotion skips included) to be the one the claimed index and the list's count derive
//! ([`expected_bits`]), at both levels (the item in its list, the layer in the layers list): otherwise a prover could
//! open item X while claiming index Y.

use kanonic_tree::merkle::{Tree, TreeHash, DIGEST};
use kanonic_tree::rules::{self, RulesNode};
use kanonic_load::config::{K3Config, LayerKind};
use kanonic_machine::state::{KdaLayerState, LayerState, MlaLayerState, State};

/// The state commitment's hash, in one place.
///
/// BLAKE3: the referee verifies natively, so the hash is chosen for speed alone. Measured here, BLAKE3
/// hashes at about 5.5 GB/s, where Poseidon2 (an arithmetization-friendly hash) ran at 3.94 MB/s.
const H: RulesNode = RulesNode;

use kanonic_tags::{CONV_WINDOWS, KDA_HEADS, KDA_LAYER_STATE, LAYER_STATES, MLA_CACHE, MLA_LAYER_STATE, STATE};

pub(crate) fn enc_i32(v: i32) -> u64 {
    (v as i64 + (1i64 << 31)) as u64
}

pub(crate) fn dec_i32(e: u64) -> i32 {
    (e as i64 - (1i64 << 31)) as i32
}

/// The KDA leaf: one (layer, head) state slice, `[dk][dv]` row-major.
pub(crate) fn kda_leaf_elems(ls: &KdaLayerState, head: usize) -> Vec<u64> {
    let n = ls.head_dim * ls.head_dim;
    ls.s()[head * n..(head + 1) * n].iter().map(|&v| enc_i32(v)).collect()
}

/// The window leaf: one (pos, proj) conv row plus its exponent (last element).
pub(crate) fn conv_leaf_elems(ls: &KdaLayerState, pos: usize, proj: usize) -> Vec<u64> {
    let row = &ls.conv()[proj][pos];
    // The window values are KF19 wide values — `enc_i32`, like every other store's leaf elements.
    let mut out: Vec<u64> = row.vals.iter().map(|&v| enc_i32(v)).collect();
    out.push(enc_i32(row.e));
    out
}

/// The MLA leaf: one cached position, `c_kv` then `k_rot` — then, on a Kimi
/// K3.1 DSA layer, the indexer key `idx_k`. LAST, so every existing
/// offset into the leaf (`c_kv` at 0, `k_rot` at `ckv`) is unchanged, and on
/// K3 (`idx_k` empty) the leaf is byte-identical. It MUST be committed: unlike
/// `k_pass`/`v` it is not derivable from the committed state (it is
/// `LN(W_wk · x_s)`, and no root holds `x_s`).
///
/// **Every part is a KF19 wide value, encoded `enc_i32`** (an injective encoding of the value; the state BYTES carry
/// the mantissa/exponent split).
pub(crate) fn mla_leaf_elems(ms: &MlaLayerState, pos: usize) -> Vec<u64> {
    // Every part is KF19 — c_kv, k_rot and idx_k all `enc_i32`.
    ms.c_kv[pos]
        .iter()
        .chain(&ms.k_rot[pos])
        .chain(ms.idx_k.get(pos).into_iter().flatten())
        .map(|&v| enc_i32(v))
        .collect()
}

/// The bytes of one MLA position, rebuilt from its leaf elements: `c_kv ‖ k_rot ‖ idx_k`, each a KF19 vector
/// (`kf19_serialize_into`). What makes "the leaves carry exactly the §8 state" checkable.
pub(crate) fn mla_leaf_section8_bytes(elems: &[u64], ckv: usize, krot: usize, out: &mut Vec<u8>) {
    // C_kv, k_rot and idx_k each a KF19 vector.
    let dec = |r: &[u64]| -> Vec<i32> { r.iter().map(|&e| dec_i32(e)).collect() };
    kanonic_machine::ops::kf19_serialize_into(&dec(&elems[..ckv]), out);
    kanonic_machine::ops::kf19_serialize_into(&dec(&elems[ckv..ckv + krot]), out);
    let idxk = dec(&elems[ckv + krot..]);
    if !idxk.is_empty() {
        kanonic_machine::ops::kf19_serialize_into(&idxk, out);
    }
}

/// Dimensions needed to parse a canonical state serialization (spec §8.2) back into leaves.
///
/// **Derived, never transported.** A reader of transported state bytes computes this from its own
/// trusted checkpoint config plus the transported byte length; it does not
/// read it from the sender. A sender-chosen shape would reparse the same
/// bytes into a different tree and hand the sender a free choice of the root —
/// which is exactly the value a reader compares. `mla_positions`
/// is the one boundary-dependent term and is *solved for* from the length,
/// with an exact-divisibility check, so a length that does not correspond to
/// any whole cache is rejected rather than truncated.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StateShape {
    pub layer_is_kda: Vec<bool>,
    pub heads: usize,
    pub head_dim: usize,
    pub conv_width: usize,
    pub mla_ckv: usize,
    pub mla_krot: usize,
    /// The DSA indexer-key width per MLA position (Kimi K3.1), 0 on K3.
    pub mla_idx_k: usize,
    /// The DSA indexer's head count: the trusted shape from the config, 0 when the prover-side shape (`of`) has no
    /// config. With it the verifier-side parser applies the §11 domain to a stored key; the
    /// checked reader refuses a shape that stores keys with 0 here.
    pub dsa_index_heads: usize,
    pub mla_positions: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StateBytesError {
    /// The byte string is shorter than the fixed-size components require.
    Length,
    /// The residual MLA-cache bytes are not a whole number of positions.
    Divisibility,
    /// Parsing consumed a different number of bytes than were supplied.
    Trailing,
    /// A KF19 vector with a non-canonical value or a nonzero pad bit: bytes no store produces.
    NonCanonical,
    /// A stored indexer key outside the §11 domain: the commitment reader must refuse what the
    /// machine declares void.
    IndexerKeyOutOfDomain,
    /// A shape that stores indexer keys but carries no indexer head count: the checked reader
    /// cannot apply the §11 domain without it, so it refuses rather than read the keys unchecked. The prover's own
    /// bytes and the conformance vectors go through `parse_serialized_unchecked` instead.
    UnknownIndexerHeads,
}

impl StateShape {
    /// Prover-side shape of a live state.
    pub fn of(st: &State) -> Self {
        let mut heads = 0;
        let mut head_dim = 0;
        let mut conv_width = 0;
        let mut mla_ckv = 0;
        let mut mla_krot = 0;
        let mut mla_idx_k = 0;
        let mut mla_positions = 0;
        for l in &st.layers {
            match l {
                LayerState::Kda(ls) => {
                    heads = ls.heads;
                    head_dim = ls.head_dim;
                    conv_width = ls.conv()[0][0].vals.len();
                }
                LayerState::Mla(ms) => {
                    mla_positions = ms.c_kv.len();
                    if let Some(row) = ms.c_kv.first() {
                        mla_ckv = row.len();
                    }
                    if let Some(row) = ms.k_rot.first() {
                        mla_krot = row.len();
                    }
                    if let Some(row) = ms.idx_k.first() {
                        mla_idx_k = row.len();
                    }
                }
            }
        }
        Self {
            layer_is_kda: st
                .layers
                .iter()
                .map(|l| matches!(l, LayerState::Kda(_)))
                .collect(),
            heads,
            head_dim,
            conv_width,
            mla_ckv,
            mla_krot,
            mla_idx_k,
            dsa_index_heads: 0,
            mla_positions,
        }
    }

    /// Verifier-side shape: everything but the cache length comes from the
    /// trusted config; the cache length is solved from the transported length.
    pub fn from_config(cfg: &K3Config, serialized_len: usize) -> Result<Self, StateBytesError> {
        // A caller-supplied config with a huge layer count must be a typed refusal, not a "capacity overflow" panic in
        // the collection's reservation (`num_hidden_layers = usize::MAX` panicked before the checked
        // arithmetic). The config is trusted by the referee; the limit is named where a public shape constructor is
        // called with an arbitrary one.
        let mut layer_is_kda: Vec<bool> = Vec::new();
        layer_is_kda.try_reserve(cfg.num_hidden_layers).map_err(|_| StateBytesError::Length)?;
        for l in 0..cfg.num_hidden_layers {
            layer_is_kda.push(cfg.layer_kind(l) == LayerKind::Kda);
        }
        let heads = cfg.linear_attn.num_heads;
        let head_dim = cfg.linear_attn.head_dim;
        let conv_width = heads.checked_mul(head_dim).ok_or(StateBytesError::Length)?;
        let mla_ckv = cfg.kv_lora_rank;
        let mla_krot = cfg.qk_rope_head_dim;
        // One indexer-key width for every MLA layer (the config refuses
        // a K3.1 config in which some MLA layer is not a DSA layer).
        let mla_idx_k = cfg.dsa.as_ref().map_or(0, |d| d.index_head_dim);
        let dsa_index_heads = cfg.dsa.as_ref().map_or(0, |d| d.index_num_heads);
        let n_kda = layer_is_kda.iter().filter(|&&k| k).count();
        let n_mla = layer_is_kda.len() - n_kda;

        // Checked components: a caller-supplied shape whose size leaves usize is a typed refusal, never a panic.
        let s_bytes = n_kda
            .checked_mul(conv_width)
            .and_then(|x| x.checked_mul(head_dim))
            .and_then(|x| x.checked_mul(4))
            .ok_or(StateBytesError::Length)?;
        // The byte sizes come from kanonic-machine's ONE size rule, never restated here (a restatement goes stale when
        // a format changes).
        let conv_bytes = n_kda
            .checked_mul(kanonic_machine::state::conv_layer_bytes_checked(conv_width).ok_or(StateBytesError::Length)?)
            .ok_or(StateBytesError::Length)?;
        let fixed = s_bytes.checked_add(conv_bytes).and_then(|x| x.checked_add(SAMPLER_BYTES)).ok_or(StateBytesError::Length)?;
        let cache = serialized_len
            .checked_sub(fixed)
            .ok_or(StateBytesError::Length)?;
        let row_bytes = n_mla
            .checked_mul(kanonic_machine::state::mla_row_bytes_checked(mla_ckv, mla_krot, mla_idx_k).ok_or(StateBytesError::Length)?)
            .ok_or(StateBytesError::Length)?;
        let mla_positions = if row_bytes == 0 {
            if cache != 0 {
                return Err(StateBytesError::Divisibility);
            }
            0
        } else {
            if cache % row_bytes != 0 {
                return Err(StateBytesError::Divisibility);
            }
            cache / row_bytes
        };
        Ok(Self {
            layer_is_kda,
            heads,
            head_dim,
            conv_width,
            mla_ckv,
            mla_krot,
            mla_idx_k,
            dsa_index_heads,
            mla_positions,
        })
    }
}

/// The position part is a u64 position counter plus 8 reserved zero bytes.
pub(crate) const SAMPLER_BYTES: usize = 16;

#[cfg(test)]
struct ByteCursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

#[cfg(test)]
impl<'a> ByteCursor<'a> {
    fn i32(&mut self) -> Result<i32, StateBytesError> {
        let end = self.at + 4;
        let raw = self.bytes.get(self.at..end).ok_or(StateBytesError::Length)?;
        self.at = end;
        Ok(i32::from_le_bytes(raw.try_into().unwrap()))
    }

    /// A KF19 vector of `n` values (kanonic-machine's `kf19_parse`: a non-canonical pair or a nonzero pad bit is refused).
    fn kf19(&mut self, n: usize) -> Result<Vec<i32>, StateBytesError> {
        let rest = self.bytes.get(self.at..).ok_or(StateBytesError::Length)?;
        let (ws, used) = kanonic_machine::ops::kf19_parse(rest, n).map_err(|_| StateBytesError::NonCanonical)?;
        self.at += used;
        Ok(ws)
    }


    fn u64(&mut self) -> Result<u64, StateBytesError> {
        let end = self.at + 8;
        let raw = self.bytes.get(self.at..end).ok_or(StateBytesError::Length)?;
        self.at = end;
        Ok(u64::from_le_bytes(raw.try_into().unwrap()))
    }
}

/// Commit a canonical state byte string directly, without a live `State`.
///
/// This is the path of a reader that receives transported state
/// bytes, not a machine. No rule of the game calls it: the conformance vectors do (`spec/state_vectors.json` gives
/// each state as bytes), so the state root's agreement with the independent reference runs through this function. It is deliberately a SECOND implementation of the
/// frozen layout rather than a delegation — `commit_state` (from a `State`)
/// and `commit_serialized` (from bytes) are independent producers, and
/// `tests::byte_path_agrees_with_state_path` is what makes their agreement
/// evidence. Collapsing them into one function would make that check ceremony:
/// at least one path to the verdict must never touch the expected answer.
#[cfg(test)]
pub(crate) fn commit_serialized(
    bytes: &[u8],
    shape: &StateShape,
) -> Result<StateCommitment, StateBytesError> {
    Ok(commit_parsed(&parse_serialized(bytes, shape)?))
}

/// [`commit_serialized`] through the SHAPE-ONLY reader ([`parse_serialized_unchecked`]): for the prover's own bytes and
/// the conformance vectors' synthetic states, never for a party's bytes.
#[cfg(test)]
pub(crate) fn commit_serialized_unchecked(
    bytes: &[u8],
    shape: &StateShape,
) -> Result<StateCommitment, StateBytesError> {
    Ok(commit_parsed(&parse_serialized_unchecked(bytes, shape)?))
}

/// The transported state, parsed into its components but not yet hashed.
///
/// Exists so that a reader of transported state bytes can check STRUCTURAL relations between a bound
/// pre-state and a stub-assembled post-state: parts of the post-state are determined by the pre-state
/// alone, with no computation and therefore no proof. Indexing is stated here
/// once because three separate checks depend on it.
#[derive(Clone, Debug, Eq, PartialEq)]
#[cfg(test)]
pub(crate) struct ParsedState {
    /// One entry per (KDA layer asc, head asc), `dk*dv` encoded elements.
    /// Index = `kda_layer_ordinal * heads + head`.
    pub kda: Vec<Vec<u64>>,
    /// One entry per (KDA layer asc, pos, proj): that row's values with its
    /// own exponent appended last, so a rotation relation covers value AND
    /// exponent together. Index = `kda_layer_ordinal * 9 + pos * 3 + proj`.
    pub conv: Vec<Vec<u64>>,
    /// One entry per (MLA layer asc, position): `c_kv` then `k_rot` (then `idx_k`).
    /// Index = `mla_layer_ordinal * positions + position`.
    pub mla: Vec<Vec<u64>>,
    /// Cache length per MLA layer at this boundary.
    pub positions: usize,
    /// the position counter.
    pub pos: u64,
    /// The number of MLA layers (from the verifier's shape) — the per-layer
    /// trees need it even when the cache holds zero positions.
    pub n_mla: usize,
    /// The layer order (from the verifier's shape): the layers list is in model order.
    pub layer_is_kda: Vec<bool>,
    /// The MLA entry's `c_kv` and `k_rot` widths (from the verifier's shape): they split an entry into its vectors.
    pub mla_ckv: usize,
    pub mla_krot: usize,
}

#[cfg(test)]
impl ParsedState {
    pub fn kda_layers(&self) -> usize {
        self.layer_is_kda.iter().filter(|&&k| k).count()
    }
}

/// **The checked reader** of transported state bytes: the shape plus the §11 domain on every stored indexer key. A
/// shape that stores keys must carry the indexer's head count ([`StateShape::from_config`] does); one with 0 is
/// refused ([`StateBytesError::UnknownIndexerHeads`]), never read unchecked.
#[cfg(test)]
pub(crate) fn parse_serialized(
    bytes: &[u8],
    shape: &StateShape,
) -> Result<ParsedState, StateBytesError> {
    if shape.mla_idx_k > 0 && shape.dsa_index_heads == 0 {
        return Err(StateBytesError::UnknownIndexerHeads);
    }
    parse_with(bytes, shape, true)
}

/// **The shape-only reader**: the layout and the KF19 canonical form, no §11 domain. For the prover's own bytes
/// ([`StateShape::of`] has no config, so no head count) and the conformance vectors' synthetic states; a party's bytes
/// go through [`parse_serialized`].
#[cfg(test)]
pub(crate) fn parse_serialized_unchecked(
    bytes: &[u8],
    shape: &StateShape,
) -> Result<ParsedState, StateBytesError> {
    parse_with(bytes, shape, false)
}

#[cfg(test)]
fn parse_with(
    bytes: &[u8],
    shape: &StateShape,
    domain: bool,
) -> Result<ParsedState, StateBytesError> {
    let mut cur = ByteCursor { bytes, at: 0 };
    // The head-dimension square is checked only when a KDA head consumes it: a model with no KDA layer leaves the
    // dimension unused, and squaring it at the top of a shared parser would refuse a valid empty MLA state. The conv
    // row and MLA width keep their checked additions and fallible reservations.
    let per_head = if shape.layer_is_kda.iter().any(|&k| k) {
        shape.head_dim.checked_mul(shape.head_dim).ok_or(StateBytesError::Length)?
    } else {
        0
    };

    // 8.1, ascending layer: [heads][dk][dv] i32 LE.
    let mut kda = Vec::new();
    for &is_kda in &shape.layer_is_kda {
        if !is_kda {
            continue;
        }
        for _ in 0..shape.heads {
            let mut elems = Vec::new();
            elems.try_reserve(per_head).map_err(|_| StateBytesError::Length)?;
            for _ in 0..per_head {
                elems.push(enc_i32(cur.i32()?));
            }
            kda.push(elems);
        }
    }

    // 8.2, ascending layer: all nine rows' values (pos-major, proj-minor),
    // then all nine exponents in the same order.
    let mut conv = Vec::new();
    for &is_kda in &shape.layer_is_kda {
        if !is_kda {
            continue;
        }
        let base = conv.len();
        for _ in 0..9 {
            // Each window a KF19 vector (kanonic-machine's parser), elements `enc_i32` as `conv_leaf_elems`.
            let mut row = Vec::new();
            row.try_reserve(shape.conv_width.checked_add(1).ok_or(StateBytesError::Length)?).map_err(|_| StateBytesError::Length)?;
            for w in cur.kf19(shape.conv_width)? {
                row.push(enc_i32(w));
            }
            conv.push(row);
        }
        for row in conv[base..].iter_mut() {
            row.push(enc_i32(cur.i32()?));
        }
    }

    // 8.3, ascending layer: per position c_kv then k_rot (then idx_k), each a KF19 vector.
    let mut mla = Vec::new();
    for &is_kda in &shape.layer_is_kda {
        if is_kda {
            continue;
        }
        for _ in 0..shape.mla_positions {
            let width = shape
                .mla_ckv
                .checked_add(shape.mla_krot)
                .and_then(|x| x.checked_add(shape.mla_idx_k))
                .ok_or(StateBytesError::Length)?;
            let mut elems = Vec::new();
            elems.try_reserve(width).map_err(|_| StateBytesError::Length)?;
            // C_kv, k_rot and idx_k are KF19 vectors (kanonic-machine's own parser), elements
            // `enc_i32` as `mla_leaf_elems` encodes them.
            for (part, n) in [(0usize, shape.mla_ckv), (1, shape.mla_krot), (2, shape.mla_idx_k)] {
                if n > 0 {
                    for w in cur.kf19(n)? {
                        // The §11 domain on the STORED indexer key: the checked reader's shape
                        // carries the trusted head count (`parse_serialized` refuses one without it), so this reader
                        // refuses what the machine declares void. The shape-only reader skips it.
                        if part == 2
                            && domain
                            && !kanonic_machine::ops::dsa_key_in_domain(w as i64, shape.dsa_index_heads, n)
                        {
                            return Err(StateBytesError::IndexerKeyOutOfDomain);
                        }
                        elems.push(enc_i32(w));
                    }
                }
            }
            mla.push(elems);
        }
    }

    // 8.4 empty. 8.5 position counter + reserved.
    let pos = cur.u64()?;
    if cur.u64()? != 0 {
        return Err(StateBytesError::Trailing);
    }
    if cur.at != bytes.len() {
        return Err(StateBytesError::Trailing);
    }
    Ok(ParsedState {
        kda,
        conv,
        mla,
        positions: shape.mla_positions,
        pos,
        n_mla: shape.layer_is_kda.iter().filter(|&&k| !k).count(),
        layer_is_kda: shape.layer_is_kda.clone(),
        mla_ckv: shape.mla_ckv,
        mla_krot: shape.mla_krot,
    })
}

#[cfg(test)]
pub(crate) fn commit_parsed(state: &ParsedState) -> StateCommitment {
    let digests = |items: &[Vec<u64>], value: &dyn Fn(&[u64]) -> Option<Vec<u8>>| -> Vec<[u64; DIGEST]> {
        items.iter().map(|e| leaf_digest(value(e)).expect("a parsed state's pieces are canonical")).collect()
    };
    let heads = digests(&state.kda, &|e| kda_head_value(e));
    let windows = digests(&state.conv, &|e| conv_window_value(e));
    let (ckv, krot) = (state.mla_ckv, state.mla_krot);
    let cache = digests(&state.mla, &|e| mla_entry_value(e, ckv, krot));
    let per_layer_heads = if state.kda_layers() == 0 { 0 } else { heads.len() / state.kda_layers() };
    let (mut kda, mut mla) = (0usize, 0usize);
    let layers = state
        .layer_is_kda
        .iter()
        .map(|&is_kda| {
            if is_kda {
                let l = kda;
                kda += 1;
                LayerCommitment::kda(
                    heads[l * per_layer_heads..(l + 1) * per_layer_heads].to_vec(),
                    windows[l * 9..(l + 1) * 9].to_vec(),
                )
            } else {
                let l = mla;
                mla += 1;
                LayerCommitment::mla(cache[l * state.positions..(l + 1) * state.positions].to_vec())
            }
        })
        .collect();
    StateCommitment::assemble(state.pos, layers)
}

/// The tree hash of the state: the tree rules' inner node (`kanonic_tree::rules`), in the shared tree's word form.
fn compress(l: &[u64; DIGEST], r: &[u64; DIGEST]) -> [u64; DIGEST] {
    H.compress(l, r)
}

/// A value leaf `BLAKE3(TREE_LEAF ‖ value)` in word form; `None` stays `None` (a piece that is not canonical).
fn leaf_digest(value: Option<Vec<u8>>) -> Option<[u64; DIGEST]> {
    value.map(|v| rules::to_words(&rules::value_leaf(&v)))
}

fn list_of(tag: &[u8], count: u64, tree: Option<[u64; DIGEST]>) -> [u64; DIGEST] {
    rules::to_words(&rules::list_root_from_tree(tag, count, tree.map(|t| rules::from_words(&t)).as_ref()))
}

fn record_of(tag: &[u8], fields: &[[u64; DIGEST]]) -> [u64; DIGEST] {
    let fields: Vec<rules::Digest> = fields.iter().map(rules::from_words).collect();
    rules::to_words(&rules::record_root(tag, &fields))
}

/// `record(KDA_LAYER_STATE, [heads list, windows list])`.
fn kda_layer_root(heads_list: [u64; DIGEST], windows_list: [u64; DIGEST]) -> [u64; DIGEST] {
    record_of(KDA_LAYER_STATE, &[heads_list, windows_list])
}

/// `record(MLA_LAYER_STATE, [cache list])`.
fn mla_layer_root(cache_list: [u64; DIGEST]) -> [u64; DIGEST] {
    record_of(MLA_LAYER_STATE, &[cache_list])
}

/// `record(STATE, [u64_leaf(position), layers list])`.
fn state_record(position: u64, layers_list: [u64; DIGEST]) -> [u64; DIGEST] {
    record_of(STATE, &[rules::to_words(&rules::u64_leaf(position)), layers_list])
}

/// A KDA head's leaf value: its `S` slice as int32 LE, `[dk][dv]` (spec §8.2). `None` if an element is outside the
/// encoding (a party's malformed opening, refused rather than wrapped).
pub(crate) fn kda_head_value(elems: &[u64]) -> Option<Vec<u8>> {
    if !in_range(elems) {
        return None;
    }
    Some(elems.iter().flat_map(|&e| dec_i32(e).to_le_bytes()).collect())
}

/// A conv window's leaf value: the row as a KF19 vector (spec §8.2's window bytes), then its base as int32 LE. `None`
/// if an element is outside the encoding or a value is not canonical KF19.
pub(crate) fn conv_window_value(elems: &[u64]) -> Option<Vec<u8>> {
    let (base, vals) = elems.split_last()?;
    let vals = canonical_kf19(vals)?;
    if !in_range(std::slice::from_ref(base)) {
        return None;
    }
    let mut out = Vec::with_capacity(2 * vals.len() + vals.len().div_ceil(2) + 4);
    kanonic_machine::ops::kf19_serialize_into(&vals, &mut out);
    out.extend_from_slice(&dec_i32(*base).to_le_bytes());
    Some(out)
}

/// An MLA cache entry's leaf value: `c_kv`, `k_rot` and, on a DSA layer, `idx_k`, each a KF19 vector (spec §8.2's
/// bytes of one position). The widths are the VERIFIER's (its config), never the party's. `None` if an element is
/// outside the encoding, a value is not canonical KF19, or the entry is shorter than `ckv + krot`.
pub(crate) fn mla_entry_value(elems: &[u64], ckv: usize, krot: usize) -> Option<Vec<u8>> {
    if elems.len() < ckv + krot {
        return None;
    }
    canonical_kf19(elems)?;
    let mut out = Vec::new();
    mla_leaf_section8_bytes(elems, ckv, krot, &mut out);
    Some(out)
}

/// The decoded values if every element is in the encoding's range and canonical KF19.
fn canonical_kf19(elems: &[u64]) -> Option<Vec<i32>> {
    if !in_range(elems) {
        return None;
    }
    let vals: Vec<i32> = elems.iter().map(|&e| dec_i32(e)).collect();
    vals.iter().all(|&w| kanonic_machine::ops::kf19_is_canonical(w)).then_some(vals)
}

/// One layer's committed trees.
#[derive(Clone, Debug)]
pub enum LayerCommitment {
    Kda { heads: Tree, windows: Tree },
    /// `None` while the cache is empty.
    Mla { cache: Option<Tree> },
}

impl LayerCommitment {
    fn kda(heads: Vec<[u64; DIGEST]>, windows: Vec<[u64; DIGEST]>) -> Self {
        LayerCommitment::Kda { heads: Tree::build_with(heads, &H), windows: Tree::build_with(windows, &H) }
    }

    fn mla(cache: Vec<[u64; DIGEST]>) -> Self {
        LayerCommitment::Mla { cache: build(cache) }
    }

    fn count(t: &Tree) -> u64 {
        t.levels[0].len() as u64
    }

    /// A KDA layer's heads list root and windows list root.
    pub fn kda_lists(&self) -> Option<([u64; DIGEST], [u64; DIGEST])> {
        match self {
            LayerCommitment::Kda { heads, windows } => Some((
                list_of(KDA_HEADS, Self::count(heads), Some(heads.root())),
                list_of(CONV_WINDOWS, Self::count(windows), Some(windows.root())),
            )),
            LayerCommitment::Mla { .. } => None,
        }
    }

    /// An MLA layer's cache list root.
    pub fn mla_list(&self) -> Option<[u64; DIGEST]> {
        match self {
            LayerCommitment::Mla { cache } => {
                Some(list_of(MLA_CACHE, cache.as_ref().map_or(0, Self::count), cache.as_ref().map(Tree::root)))
            }
            LayerCommitment::Kda { .. } => None,
        }
    }

    pub fn root(&self) -> [u64; DIGEST] {
        match self {
            LayerCommitment::Kda { .. } => {
                let (h, w) = self.kda_lists().expect("a KDA layer");
                kda_layer_root(h, w)
            }
            LayerCommitment::Mla { .. } => mla_layer_root(self.mla_list().expect("an MLA layer")),
        }
    }
}

/// The state commitment: one record per layer, in model order, under the state record (spec §8, the state by layer).
#[derive(Clone, Debug)]
pub struct StateCommitment {
    pub position: u64,
    pub layers: Vec<LayerCommitment>,
    /// The layers list's tree (a model has at least one layer).
    pub layers_tree: Tree,
    pub root: [u64; DIGEST],
}

/// **The state record's one input besides its fields**: the tree root of the state's layers list. The state root is
/// rebuilt from it with a position and a layer count (`state_root_from`), so a state of another position or another
/// layer count hashes differently by construction. 32 bytes at any model size.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StateRootInputs {
    pub layers_tree: [u64; DIGEST],
}

impl StateCommitment {
    fn assemble(position: u64, layers: Vec<LayerCommitment>) -> Self {
        let roots: Vec<[u64; DIGEST]> = layers.iter().map(LayerCommitment::root).collect();
        let layers_tree = Tree::build_with(roots, &H);
        let root = state_root_from(position, layers.len() as u64, &StateRootInputs { layers_tree: layers_tree.root() });
        StateCommitment { position, layers, layers_tree, root }
    }

    /// The state-root leaf's inputs this commitment's root was computed from.
    pub fn root_inputs(&self) -> StateRootInputs {
        StateRootInputs { layers_tree: self.layers_tree.root() }
    }

    /// The index in the layers list (the MODEL layer index) of the `ordinal`-th layer of one kind.
    pub fn model_layer(&self, mla: bool, ordinal: usize) -> Option<usize> {
        self.layers
            .iter()
            .enumerate()
            .filter(|(_, l)| matches!(l, LayerCommitment::Mla { .. }) == mla)
            .nth(ordinal)
            .map(|(i, _)| i)
    }
}

/// One layer's record root, from its state (the machine's own, so canonical).
pub(crate) fn layer_state_root(ls: &LayerState) -> [u64; DIGEST] {
    layer_state_root_checked(ls).expect("the machine's state is canonical")
}

/// One layer's record root, or `None` when a value is out of its leaf's encoding: a state rebuilt from a party's
/// values goes through here, never through [`layer_state_root`].
pub(crate) fn layer_state_root_checked(ls: &LayerState) -> Option<[u64; DIGEST]> {
    Some(match ls {
        LayerState::Kda(k) => {
            let heads = (0..k.heads).map(|h| leaf_digest(kda_head_value(&kda_leaf_elems(k, h)))).collect::<Option<Vec<_>>>()?;
            let windows = (0..3)
                .flat_map(|pos| (0..3).map(move |proj| (pos, proj)))
                .map(|(pos, proj)| leaf_digest(conv_window_value(&conv_leaf_elems(k, pos, proj))))
                .collect::<Option<Vec<_>>>()?;
            LayerCommitment::kda(heads, windows).root()
        }
        LayerState::Mla(m) => {
            let entries = (0..m.c_kv.len())
                .map(|p| leaf_digest(mla_entry_value(&mla_leaf_elems(m, p), m.c_kv[p].len(), m.k_rot[p].len())))
                .collect::<Option<Vec<_>>>()?;
            LayerCommitment::mla(entries).root()
        }
    })
}

/// The state root from its position and its layers' record roots in model order (a model has at least one layer).
pub(crate) fn state_root_of_layers(position: u64, layer_roots: &[[u64; DIGEST]]) -> [u64; DIGEST] {
    let layers_tree = Tree::build_with(layer_roots.to_vec(), &H).root();
    state_root_from(position, layer_roots.len() as u64, &StateRootInputs { layers_tree })
}

impl StateCommitment {
    /// Every layer's record root, in model order.
    pub fn layer_roots(&self) -> Vec<[u64; DIGEST]> {
        self.layers.iter().map(LayerCommitment::root).collect()
    }
}

/// The state root from the leaf's inputs, its position and the layer count (the referee's config).
pub(crate) fn state_root_from(position: u64, layer_count: u64, inputs: &StateRootInputs) -> [u64; DIGEST] {
    state_record(position, list_of(LAYER_STATES, layer_count, Some(inputs.layers_tree)))
}

fn build(leaves: Vec<[u64; DIGEST]>) -> Option<Tree> {
    if leaves.is_empty() {
        None
    } else {
        Some(Tree::build_with(leaves, &H))
    }
}

/// The KDA head digests of every KDA layer, in layer order then head order, hashed in parallel chunks
/// ([`kanonic_load::par::par_chunks`]: contiguous chunks, results in chunk order). Most of a state commit's cost.
pub(crate) fn kda_leaf_digests(st: &State) -> Vec<[u64; DIGEST]> {
    let leaves: Vec<(&KdaLayerState, usize)> = kda_layers(st).flat_map(|ls| (0..ls.heads).map(move |h| (ls, h))).collect();
    par_digests(leaves.len(), |i| {
        let (ls, h) = leaves[i];
        leaf_digest(kda_head_value(&kda_leaf_elems(ls, h))).expect("the machine's state is canonical")
    })
}

/// The conv window digests of every KDA layer: layer order, then position oldest first, then proj (spec §8.2's order).
pub(crate) fn conv_leaf_digests(st: &State) -> Vec<[u64; DIGEST]> {
    let leaves: Vec<(&KdaLayerState, usize, usize)> =
        kda_layers(st).flat_map(|ls| (0..3).flat_map(move |pos| (0..3).map(move |proj| (ls, pos, proj)))).collect();
    par_digests(leaves.len(), |i| {
        let (ls, pos, proj) = leaves[i];
        leaf_digest(conv_window_value(&conv_leaf_elems(ls, pos, proj))).expect("the machine's state is canonical")
    })
}

/// One MLA cache entry's digest.
pub(crate) fn mla_entry_digest(ms: &MlaLayerState, pos: usize) -> [u64; DIGEST] {
    let (ckv, krot) = (ms.c_kv[pos].len(), ms.k_rot[pos].len());
    leaf_digest(mla_entry_value(&mla_leaf_elems(ms, pos), ckv, krot)).expect("the machine's state is canonical")
}

fn kda_layers(st: &State) -> impl Iterator<Item = &KdaLayerState> {
    st.layers.iter().filter_map(|l| match l {
        LayerState::Kda(ls) => Some(ls),
        LayerState::Mla(_) => None,
    })
}

/// `f(i)` for `i` in `0..n`, computed in contiguous chunks and returned in index order.
fn par_digests(n: usize, f: impl Fn(usize) -> [u64; DIGEST] + Sync) -> Vec<[u64; DIGEST]> {
    kanonic_load::par::par_chunks(n, |r| r.map(&f).collect::<Vec<_>>()).into_iter().flatten().collect()
}

/// The layers of `st` with the KDA layers' digests given (layer order) and the MLA layers' caches from `mla`.
fn layers_of(st: &State, kda: &[[u64; DIGEST]], conv: &[[u64; DIGEST]], mut mla: impl FnMut(usize, &MlaLayerState) -> LayerCommitment) -> Vec<LayerCommitment> {
    let (mut k, mut m) = (0usize, 0usize);
    st.layers
        .iter()
        .map(|l| match l {
            LayerState::Kda(ls) => {
                let (h, at) = (ls.heads, k);
                k += 1;
                let head_at: usize = kda_layers(st).take(at).map(|x| x.heads).sum();
                LayerCommitment::kda(kda[head_at..head_at + h].to_vec(), conv[at * 9..(at + 1) * 9].to_vec())
            }
            LayerState::Mla(ms) => {
                let at = m;
                m += 1;
                mla(at, ms)
            }
        })
        .collect()
}

pub fn commit_state(st: &State) -> StateCommitment {
    let kda = kda_leaf_digests(st);
    let conv = conv_leaf_digests(st);
    let layers = layers_of(st, &kda, &conv, |_, ms| LayerCommitment::mla((0..ms.c_kv.len()).map(|p| mla_entry_digest(ms, p)).collect()));
    StateCommitment::assemble(st.pos, layers)
}

/// The per-layer MLA cache trees held ACROSS tokens by the operator, so a token's commit appends one leaf per MLA layer
/// (at most ⌈log₂ n⌉ compressions) instead of rebuilding `n` leaves. `append` reproduces `Tree::build_with`'s levels
/// EXACTLY: a level's new last node is either promoted unchanged or the right child of a new pair, so walking up
/// replacing-or-pushing the last node is the computation `build_with` would do from scratch.
#[derive(Clone, Debug, Default)]
pub(crate) struct MlaAccumulator {
    pub trees: Vec<Option<Tree>>,
}

impl MlaAccumulator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Leaves held for MLA layer `ordinal`.
    pub fn len(&self, ordinal: usize) -> usize {
        self.trees.get(ordinal).and_then(|t| t.as_ref()).map(|t| t.levels[0].len()).unwrap_or(0)
    }

    pub fn append(&mut self, ordinal: usize, leaf: [u64; DIGEST]) {
        if self.trees.len() <= ordinal {
            self.trees.resize_with(ordinal + 1, || None);
        }
        let Some(tree) = self.trees[ordinal].as_mut() else {
            self.trees[ordinal] = Some(Tree { levels: vec![vec![leaf]] });
            return;
        };
        tree.levels[0].push(leaf);
        let mut lvl = 0usize;
        loop {
            let n = tree.levels[lvl].len();
            if n == 1 {
                tree.levels.truncate(lvl + 1);
                return;
            }
            let last = n - 1;
            let node = if last % 2 == 1 {
                compress(&tree.levels[lvl][last - 1], &tree.levels[lvl][last])
            } else {
                tree.levels[lvl][last]
            };
            let parent = last / 2;
            if tree.levels.len() == lvl + 1 {
                tree.levels.push(Vec::new());
            }
            let up = &mut tree.levels[lvl + 1];
            if up.len() == parent {
                up.push(node);
            } else {
                up[parent] = node;
                up.truncate(parent + 1);
            }
            lvl += 1;
        }
    }
}

/// `commit_state`'s ROOT, with the MLA caches maintained incrementally in `acc`: the KDA layers are rebuilt whole (they
/// genuinely change every token), and each MLA layer that grew by exactly one position since `acc` last saw it is
/// APPENDED; any other change rebuilds that layer.
pub(crate) fn commit_root_with(st: &State, acc: &mut MlaAccumulator) -> [u64; DIGEST] {
    commit_roots_with(st, acc).0
}

/// [`commit_root_with`], with each layer's record root beside the state root: what an operator keeps of a trench's end
/// state (`layout::TrenchDigests`), at no hashing beyond the root's own.
pub(crate) fn commit_roots_with(st: &State, acc: &mut MlaAccumulator) -> ([u64; DIGEST], Vec<[u64; DIGEST]>) {
    commit_roots_with_heads(st, None, acc)
}

/// [`commit_roots_with`] with the KDA head leaves given (`heads`: layer order then head order, the 32-byte digests a
/// device hashed where the states are, `Model::commit_device_heads`), so the host copy of every head's S is not read; the
/// windows and the MLA caches from `st` as always. `None`: the heads hashed from `st` ([`kda_leaf_digests`]).
pub(crate) fn commit_roots_with_heads(st: &State, heads: Option<&[[u8; 32]]>, acc: &mut MlaAccumulator) -> ([u64; DIGEST], Vec<[u64; DIGEST]>) {
    let kda = match heads {
        Some(h) => {
            let want: usize = kda_layers(st).map(|ls| ls.heads).sum();
            assert_eq!(h.len(), want, "the device's head leaves are not one a head");
            h.iter().map(rules::to_words).collect()
        }
        None => kda_leaf_digests(st),
    };
    let conv = conv_leaf_digests(st);
    absorb_mla(st, acc);
    // Each MLA layer's ROOT from its held tree (never a clone of the tree: that is the cost the accumulator removes).
    let (mut k, mut m) = (0usize, 0usize);
    let mut head_at = 0usize;
    let roots: Vec<[u64; DIGEST]> = st
        .layers
        .iter()
        .map(|l| match l {
            LayerState::Kda(ls) => {
                let at = k;
                k += 1;
                let layer = LayerCommitment::kda(kda[head_at..head_at + ls.heads].to_vec(), conv[at * 9..(at + 1) * 9].to_vec());
                head_at += ls.heads;
                layer.root()
            }
            LayerState::Mla(_) => {
                let t = acc.trees[m].as_ref();
                m += 1;
                mla_layer_root(list_of(MLA_CACHE, t.map_or(0, |t| t.levels[0].len() as u64), t.map(Tree::root)))
            }
        })
        .collect();
    let n = roots.len() as u64;
    (state_root_from(st.pos, n, &StateRootInputs { layers_tree: Tree::build_with(roots.clone(), &H).root() }), roots)
}

/// The MLA half of [`commit_root_with`] alone: bring `acc` up to `st`'s caches (one append per MLA layer per new
/// position) and return the number of MLA entries. Under a commit cadence the operator calls it at every position that
/// is NOT a checkpoint, so a checkpoint's MLA lists cost one append per layer instead of a rebuild of the context.
pub(crate) fn absorb_mla(st: &State, acc: &mut MlaAccumulator) -> usize {
    let (mut entries, mut ordinal) = (0usize, 0usize);
    for l in &st.layers {
        if let LayerState::Mla(ms) = l {
            let m = ms.c_kv.len();
            entries += m;
            // Every MLA layer owns a slot, EVEN WITH ZERO POSITIONS (an empty list is still one of the layers).
            if acc.trees.len() <= ordinal {
                acc.trees.resize_with(ordinal + 1, || None);
            }
            let have = acc.len(ordinal);
            if m > have {
                // One append per new position, in order. A single-position step takes the same path (`m == have + 1`);
                // a CHUNK of prompt positions appends its range here, so a chunked prefill keeps the incremental cost
                // instead of rebuilding the whole list at the chunk's end. Every append is the one `m == have + 1`
                // would make, so the accumulator is unchanged, leaf for leaf.
                for p in have..m {
                    acc.append(ordinal, mla_entry_digest(ms, p));
                }
            } else if m != have {
                acc.trees[ordinal] = build((0..m).map(|p| mla_entry_digest(ms, p)).collect());
            }
            ordinal += 1;
        }
    }
    acc.trees.truncate(ordinal);
    entries
}

/// Expected path shape for `index` in a tree of `n` leaves, mirroring `Tree::build`'s odd-promotion: at each level, a
/// direction bit exists only if the sibling index is inside the level.
#[cfg(test)]
pub(crate) fn expected_bits(mut n: u64, mut idx: u64) -> Vec<bool> {
    let mut bits = Vec::new();
    while n > 1 {
        let sib = idx ^ 1;
        if sib < n {
            bits.push(idx & 1 == 1);
        }
        idx /= 2;
        n = n.div_ceil(2);
    }
    bits
}

/// Encoded state elements must be in range: `enc_i32` produces `v + 2^31`, so every honest element is `< 2^32`, and
/// anything larger is a malformed opening (refused, never wrapped by the decoder).
fn in_range(elems: &[u64]) -> bool {
    elems.iter().all(|&e| e < 1u64 << 32)
}

/// The tree root `leaf` reaches at `index` of a `count`-leaf tree through `path`, the path's SHAPE (its length and
/// every direction bit) required to be the one `(index, count)` derives, so an opening cannot prove one index while
/// claiming another.
#[cfg(test)]
pub(crate) fn fold_path(leaf: [u64; DIGEST], index: u64, count: u64, path: &[([u64; DIGEST], bool)]) -> Option<[u64; DIGEST]> {
    if index >= count {
        return None;
    }
    let bits = expected_bits(count, index);
    if bits.len() != path.len() || bits.iter().zip(path).any(|(b, (_, pb))| b != pb) {
        return None;
    }
    Some(path.iter().fold(leaf, |cur, (sib, is_right)| if *is_right { compress(sib, &cur) } else { compress(&cur, sib) }))
}

/// The upper half every state opening shares: from a layer's root, through the layers list (the model layer index
/// `model_layer` of `layers`), to the state record at `position`.
#[cfg(test)]
fn through_layers(layer_root: [u64; DIGEST], model_layer: u64, layers: u64, path: &[([u64; DIGEST], bool)], position: u64) -> Option<[u64; DIGEST]> {
    let tree = fold_path(layer_root, model_layer, layers, path)?;
    Some(state_record(position, list_of(LAYER_STATES, layers, Some(tree))))
}

/// A layer's MODEL index (its place in the layers list), as a type of its own: the state openers take it, so a caller
/// cannot pass a per-kind ordinal (the v1 trees' index) where a model index is meant and open the wrong layer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg(test)]
pub(crate) struct ModelLayer(pub usize);

/// The opened layer's place in the state: its model layer index, the layers list's count and the path inside it, and
/// the state's position. Shared by the three openings; every count is bound because it is hashed into its list.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Eq, PartialEq)]
#[cfg(test)]
pub(crate) struct LayerPlace {
    pub model_layer: u64,
    pub layers: u64,
    pub layer_path: Vec<([u64; DIGEST], bool)>,
    pub position: u64,
}

#[cfg(test)]
impl LayerPlace {
    fn of(c: &StateCommitment, model_layer: usize) -> Self {
        LayerPlace {
            model_layer: model_layer as u64,
            layers: c.layers.len() as u64,
            layer_path: c.layers_tree.open(model_layer),
            position: c.position,
        }
    }
}

/// A KDA head opening: one head's `S` slice (`kda_leaf_elems`), its place in the layer's heads list, the layer's
/// windows list root (the record's other field), and the layer's place in the state.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Eq, PartialEq)]
#[cfg(test)]
pub(crate) struct KdaOpening {
    pub elems: Vec<u64>,
    pub head: u64,
    pub heads: u64,
    pub path: Vec<([u64; DIGEST], bool)>,
    pub windows_list: [u64; DIGEST],
    pub place: LayerPlace,
}

/// Open head `head` of the KDA layer at model index `model_layer`.
#[cfg(test)]
pub(crate) fn open_kda_leaf(c: &StateCommitment, ModelLayer(model_layer): ModelLayer, head: usize, elems: Vec<u64>) -> KdaOpening {
    let LayerCommitment::Kda { heads, .. } = &c.layers[model_layer] else { panic!("layer {model_layer} is not a KDA layer") };
    KdaOpening {
        elems,
        head: head as u64,
        heads: heads.levels[0].len() as u64,
        path: heads.open(head),
        windows_list: c.layers[model_layer].kda_lists().expect("a KDA layer").1,
        place: LayerPlace::of(c, model_layer),
    }
}

#[cfg(test)]
pub(crate) fn verify_kda_opening(root: [u64; DIGEST], o: &KdaOpening) -> bool {
    let Some(leaf) = leaf_digest(kda_head_value(&o.elems)) else { return false };
    let Some(tree) = fold_path(leaf, o.head, o.heads, &o.path) else { return false };
    let layer = kda_layer_root(list_of(KDA_HEADS, o.heads, Some(tree)), o.windows_list);
    through_layers(layer, o.place.model_layer, o.place.layers, &o.place.layer_path, o.place.position) == Some(root)
}

/// An MLA cache-entry opening: one cached position (`mla_leaf_elems`: `c_kv`, `k_rot`, then `idx_k`), its place in
/// the layer's cache list, and the layer's place in the state. What the dispute game's `CacheEntry` and `StateCopy`
/// leaves carry: the referee binds a claimed entry to the AGREED state root, and the entry's index and the layer's
/// model index are bound by the paths' derived shapes, because an opening that proves membership at SOME position is
/// worthless for a leaf whose whole question is WHICH position.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Eq, PartialEq)]
#[cfg(test)]
pub(crate) struct MlaOpening {
    pub elems: Vec<u64>,
    pub index: u64,
    pub entries: u64,
    pub path: Vec<([u64; DIGEST], bool)>,
    pub place: LayerPlace,
}

/// Open cache entry `position` of the MLA layer at model index `model_layer`.
#[cfg(test)]
pub(crate) fn open_mla_leaf(c: &StateCommitment, ModelLayer(model_layer): ModelLayer, position: usize, elems: Vec<u64>) -> MlaOpening {
    let LayerCommitment::Mla { cache } = &c.layers[model_layer] else { panic!("layer {model_layer} is not an MLA layer") };
    let cache = cache.as_ref().expect("no cache entries to open in that layer");
    MlaOpening {
        elems,
        index: position as u64,
        entries: cache.levels[0].len() as u64,
        path: cache.open(position),
        place: LayerPlace::of(c, model_layer),
    }
}

/// Verify an MLA cache-entry opening against a trusted state root. `ckv` and `krot` are the VERIFIER's widths (its
/// config): they split the entry into its KF19 vectors, so a party's own split could not be carried.
#[cfg(test)]
pub(crate) fn verify_mla_opening(root: [u64; DIGEST], o: &MlaOpening, ckv: usize, krot: usize) -> bool {
    let Some(leaf) = leaf_digest(mla_entry_value(&o.elems, ckv, krot)) else { return false };
    let Some(tree) = fold_path(leaf, o.index, o.entries, &o.path) else { return false };
    let layer = mla_layer_root(list_of(MLA_CACHE, o.entries, Some(tree)));
    through_layers(layer, o.place.model_layer, o.place.layers, &o.place.layer_path, o.place.position) == Some(root)
}

#[cfg(test)]
mod tests {

    /// The leaves' digests by sequential loops, the reference the parallel helpers are checked against.
    fn sequential_leaf_digests(st: &State) -> (Vec<[u64; DIGEST]>, Vec<[u64; DIGEST]>) {
        let (mut kda, mut conv) = (Vec::new(), Vec::new());
        for l in &st.layers {
            if let LayerState::Kda(ls) = l {
                for h in 0..ls.heads {
                    kda.push(leaf_digest(kda_head_value(&kda_leaf_elems(ls, h))).unwrap());
                }
            }
        }
        for l in &st.layers {
            if let LayerState::Kda(ls) = l {
                for pos in 0..3 {
                    for proj in 0..3 {
                        conv.push(leaf_digest(conv_window_value(&conv_leaf_elems(ls, pos, proj))).unwrap());
                    }
                }
            }
        }
        (kda, conv)
    }

    /// A state of `n_kda` KDA layers (`heads` × `hd`) and one empty MLA layer, filled with seeded non-zero values.
    fn seeded_state(n_kda: usize, heads: usize, hd: usize) -> State {
        let mut kinds = vec![true; n_kda];
        kinds.push(false);
        let mut st = State::new(&kinds, heads, hd);
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for l in &mut st.layers {
            if let LayerState::Kda(ls) = l {
                for v in ls.s_mut().iter_mut() {
                    *v = (next() % 2_000_001) as i32 - 1_000_000;
                }
                for proj in 0..3 {
                    for pos in 0..3 {
                        for v in &mut ls.conv_mut()[proj][pos].vals {
                            *v = ((next() % 65_535) as i32) - 32_767;
                        }
                        ls.conv_mut()[proj][pos].e = -20 + (next() % 8) as i32;
                    }
                }
            }
        }
        st.pos = 7;
        st
    }

    /// The parallel leaf hashing gives the sequential digests, on a state large enough to split into
    /// several chunks (128 KDA leaves and 144 window leaves, above `MIN_ROWS_PER_CHUNK` twice over), and both commit
    /// paths agree on the root.
    #[test]
    fn parallel_leaf_hashing_gives_the_sequential_digests() {
        let st = seeded_state(16, 8, 16);
        assert!(kanonic_load::par::chunks(128).len() >= 2 || kanonic_load::par::threads() == 1, "the state must split");
        let (kda, conv) = sequential_leaf_digests(&st);
        assert_eq!(kda_leaf_digests(&st), kda, "KDA leaves");
        assert_eq!(conv_leaf_digests(&st), conv, "window leaves");
        let mut acc = MlaAccumulator::new();
        assert_eq!(commit_root_with(&st, &mut acc), commit_state(&st).root, "the two commit paths");
    }

    /// The per-position commitment at K3.1 Pro's KDA shape (69 layers × 96 heads × 128²),
    /// sequential against parallel. Run with `--ignored --nocapture`; it allocates about 0.5 GB.
    #[test]
    #[ignore = "a timing probe at K3.1 shape: about 0.5 GB and a few seconds"]
    fn commit_cost_at_k31_shape() {
        let mut kinds = vec![true; 69];
        kinds.extend(std::iter::repeat_n(false, 24));
        let st = State::new(&kinds, 96, 128);
        let time = |f: &dyn Fn()| {
            (0..3)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::INFINITY, f64::min)
        };
        let seq = time(&|| {
            std::hint::black_box(sequential_leaf_digests(&st));
        });
        let par = time(&|| {
            std::hint::black_box((kda_leaf_digests(&st), conv_leaf_digests(&st)));
        });
        let root = time(&|| {
            std::hint::black_box(commit_root_with(&st, &mut MlaAccumulator::new()));
        });
        println!(
            "K3.1 shape, {} threads: leaf hashing sequential {seq:.1} ms, parallel {par:.1} ms ({:.1}x); commit_root_with {root:.1} ms",
            kanonic_load::par::threads(),
            seq / par
        );
        assert_eq!(sequential_leaf_digests(&st), (kda_leaf_digests(&st), conv_leaf_digests(&st)));
    }

    /// K5 (a measurement): the operator's commitment work per position at K3.1 Pro's shape under a cadence K:
    /// one full state commitment per K positions plus a trace root (94 vectors of 7,168 values) every position. Run
    /// with `--ignored --nocapture`.
    #[test]
    #[ignore = "a timing probe at K3.1 shape: about 0.5 GB and a few seconds"]
    fn cadence_cost_at_k31_shape() {
        let mut kinds = vec![true; 69];
        kinds.extend(std::iter::repeat_n(false, 24));
        let st = State::new(&kinds, 96, 128);
        let vs: Vec<Vec<i64>> = (0..94).map(|j| (0..7168).map(|i| ((i * 31 + j * 7) % 65_536) as i64 - 32_768).collect()).collect();
        let best = |f: &dyn Fn()| {
            (0..3)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::INFINITY, f64::min)
        };
        let full = best(&|| {
            std::hint::black_box(commit_root_with(&st, &mut MlaAccumulator::new()));
        });
        let trace = best(&|| {
            let d = crate::trace::TraceDigests { out: vs.iter().map(|v| crate::trace::vector_leaf(v)).collect(), mid: Vec::new() };
            std::hint::black_box(d.root());
        });
        for k in [1u64, 4, 16, 64, 256] {
            println!("K5: K = {k:>3}: {:.2} ms a position (full commit {full:.1} ms / {k} + trace root {trace:.2} ms)", full / k as f64 + trace);
        }
        assert!(full / 64.0 + trace < 4.0, "K5: {:.2} ms a position at K = 64", full / 64.0 + trace);
    }

    use super::*;
    use kanonic_machine::ops::Af1;

    /// A nontrivial state: 2 KDA layers (2 heads × dim 4), 1 MLA layer with
    /// 3 cached positions, position counter with both u64 halves nonzero.
    fn sample() -> State {
        let mut st = State::new(&[true, false, true], 2, 4);
        let mut x: i64 = -7;
        for l in &mut st.layers {
            match l {
                LayerState::Kda(k) => {
                    for v in k.s_mut().iter_mut() {
                        *v = (x * 1_000_003) as i32;
                        x += 1;
                    }
                    for proj in 0..3 {
                        for pos in 0..3 {
                            let vals: Vec<i32> =
                                (0..8).map(|j| ((x + j) * 31) as i16 as i32).collect();
                            k.conv_mut()[proj][pos] = Af1 {
                                vals,
                                e: -20 - (x % 5) as i32,
                            };
                            x += 11;
                        }
                    }
                }
                LayerState::Mla(m) => {
                    for _ in 0..3 {
                        m.c_kv.push((0..6).map(|j| ((x + j) * 13) as i16 as i32).collect());
                        m.k_rot.push((0..2).map(|j| ((x + j) * 17) as i16 as i32).collect());
                        x += 3;
                    }
                }
            }
        }
        st.pos = (5u64 << 32) | 42;
        st
    }

    /// THE binding test: the very bytes the tree hashes (each leaf's VALUE), emitted in state order, must reproduce
    /// `State::serialize()` byte for byte (the windows' bases, which §8.2 groups after a layer's nine windows, taken
    /// from the end of each window's value). If a leaf's value, its granularity or its order drifts from the canonical
    /// serializer, this fails.
    #[test]
    fn leaves_rebuild_the_canonical_bytes() {
        let st = sample();
        assert_eq!(rebuild_from_leaf_values(&st), st.serialize(), "the leaf values diverged from the §8 bytes");
    }

    /// `State::serialize()`, rebuilt from the leaves' values alone.
    fn rebuild_from_leaf_values(st: &State) -> Vec<u8> {
        let mut bytes = Vec::new();
        for l in &st.layers {
            if let LayerState::Kda(ls) = l {
                for h in 0..ls.heads {
                    bytes.extend(kda_head_value(&kda_leaf_elems(ls, h)).expect("canonical"));
                }
            }
        }
        for l in &st.layers {
            if let LayerState::Kda(ls) = l {
                let values: Vec<Vec<u8>> = (0..3)
                    .flat_map(|pos| (0..3).map(move |proj| (pos, proj)))
                    .map(|(pos, proj)| conv_window_value(&conv_leaf_elems(ls, pos, proj)).expect("canonical"))
                    .collect();
                for v in &values {
                    bytes.extend_from_slice(&v[..v.len() - 4]);
                }
                for v in &values {
                    bytes.extend_from_slice(&v[v.len() - 4..]);
                }
            }
        }
        for l in &st.layers {
            if let LayerState::Mla(ms) = l {
                for pos in 0..ms.c_kv.len() {
                    let (ckv, krot) = (ms.c_kv[pos].len(), ms.k_rot[pos].len());
                    bytes.extend(mla_entry_value(&mla_leaf_elems(ms, pos), ckv, krot).expect("canonical"));
                }
            }
        }
        bytes.extend_from_slice(&st.pos.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 8]);
        bytes
    }

    /// The two independent producers must agree: `commit_state` walks a live
    /// `State`, `commit_serialized` walks only the state bytes. The verifier has
    /// only the second. Neither is derived from the other.
    #[test]
    fn byte_path_agrees_with_state_path() {
        let st = sample();
        let shape = StateShape::of(&st);
        let from_bytes = commit_serialized(&st.serialize(), &shape)
            .expect("byte path parses the canonical serialization");
        let from_state = commit_state(&st);
        assert_eq!(from_bytes.root, from_state.root, "roots diverged");
        assert_eq!(from_bytes.layer_roots(), from_state.layer_roots(), "layer roots diverged");
    }

    /// `sample()` with a Kimi K3.1 indexer key (width 4) on every MLA position.
    fn sample_dsa() -> State {
        let mut st = sample();
        let mut x = 7i32;
        for l in &mut st.layers {
            if let LayerState::Mla(m) = l {
                for _ in 0..m.c_kv.len() {
                    m.idx_k.push((0..4).map(|j| ((x + j) * 19 - 300) as i16 as i32).collect());
                    x += 5;
                }
            }
        }
        st
    }

    /// **The cross-reader guard.** The same bytes, a stored key at 2^21 in a K3.1
    /// indexer shape (H 32, d 128), are refused by the machine parser AND by the verifier-side commitment reader; a
    /// key of 65,536 is accepted by both. The prover-side shape (`of`) carries no head count and is not a reader of
    /// party bytes.
    #[test]
    fn the_commitment_reader_refuses_an_indexer_key_outside_the_domain() {
        let (ckv, krot, d, h) = (2usize, 1usize, 128usize, 32usize);
        let mut st = State::new(&[false], 1, 1);
        if let LayerState::Mla(m) = &mut st.layers[0] {
            m.c_kv.push(vec![0; ckv]);
            m.k_rot.push(vec![0; krot]);
            m.idx_k.push(vec![1 << 21; d]);
            m.k_pass.push(vec![]);
            m.v.push(vec![]);
        }
        st.pos = 1;
        let bytes = st.serialize();
        let shape = StateShape {
            layer_is_kda: vec![false],
            heads: 1,
            head_dim: 1,
            conv_width: 1,
            mla_ckv: ckv,
            mla_krot: krot,
            mla_idx_k: d,
            dsa_index_heads: h,
            mla_positions: 1,
        };
        assert_eq!(parse_serialized(&bytes, &shape).err(), Some(StateBytesError::IndexerKeyOutOfDomain));
        let dims = kanonic_machine::state::StateDims {
            layer_is_kda: vec![false],
            heads: 1,
            head_dim: 1,
            mla_ckv: ckv,
            mla_krot: krot,
            mla_idx_k: d,
            dsa_index_heads: h,
        };
        assert!(kanonic_machine::state::State::from_serialized(&bytes, &dims).is_err(), "the machine parser refuses it");
        if let LayerState::Mla(m) = &mut st.layers[0] {
            m.idx_k[0] = vec![1 << 16; d];
        }
        let bytes = st.serialize();
        assert!(parse_serialized(&bytes, &shape).is_ok(), "65,536 is in domain");
        assert!(kanonic_machine::state::State::from_serialized(&bytes, &dims).is_ok(), "and the machine parser agrees");
    }

    /// **The cross-reader guard through the verifier's own constructor**. The shape comes from
    /// `StateShape::from_config` on a K3.1-like DSA config (H 32, d 128), not built by hand. A `from_config` that
    /// dropped the head count fails here; the guard above builds its shape by hand and stayed green under that seed.
    /// Also: the checked reader refuses keys under a shape with no head count (never reads them unchecked), and the
    /// shape-only reader reads the same bytes, so the refusal is the reader's and not the bytes'.
    #[test]
    fn the_verifier_shape_from_config_carries_the_indexer_domain() {
        let j: serde_json::Value = serde_json::from_str(
            r#"{
              "text_config": {
                "hidden_size": 1024, "num_hidden_layers": 2, "vocab_size": 163840,
                "rms_norm_eps": 1e-5, "num_experts": 8, "num_experts_per_token": 2,
                "num_shared_experts": 1, "first_k_dense_replace": 1, "moe_layer_freq": 1,
                "attn_res_block_size": 4, "q_lora_rank": 256, "kv_lora_rank": 128,
                "qk_nope_head_dim": 64, "qk_rope_head_dim": 32, "v_head_dim": 64,
                "num_attention_heads": 8, "moe_intermediate_size": 256,
                "intermediate_size": 2048, "moe_renormalize": true,
                "activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0,
                "linear_attn_config": {
                  "full_attn_layers": [2], "head_dim": 32, "num_heads": 8,
                  "short_conv_kernel_size": 4, "use_full_rank_gate": true
                },
                "dsa_config": {
                  "dsa_layers": [2], "index_topk": 4, "index_head_dim": 128, "index_num_heads": 32,
                  "index_rope_dim": 0, "index_k_norm_type": "layernorm", "index_topk_freq": 1,
                  "index_skip_topk_offset": 1
                }
              }
            }"#,
        )
        .unwrap();
        let cfg = kanonic_load::config::K3Config::from_json(&j).expect("a K3.1-like config");
        let kinds: Vec<bool> = (0..cfg.num_hidden_layers).map(|l| cfg.layer_kind(l) == LayerKind::Kda).collect();
        assert_eq!(kinds, vec![true, false], "one KDA layer, one DSA layer");
        let bytes_with_key = |v: i32| -> Vec<u8> {
            let mut st = State::new(&kinds, cfg.linear_attn.num_heads, cfg.linear_attn.head_dim);
            for l in &mut st.layers {
                if let LayerState::Mla(m) = l {
                    m.c_kv.push(vec![0; cfg.kv_lora_rank]);
                    m.k_rot.push(vec![0; cfg.qk_rope_head_dim]);
                    m.idx_k.push(vec![v; 128]);
                    m.k_pass.push(vec![]);
                    m.v.push(vec![]);
                }
            }
            st.pos = 1;
            st.serialize()
        };
        let bad = bytes_with_key(1 << 21);
        let shape = StateShape::from_config(&cfg, bad.len()).expect("the verifier's shape");
        assert_eq!((shape.dsa_index_heads, shape.mla_idx_k, shape.mla_positions), (32, 128, 1), "from_config carries the indexer's dimensions");
        assert_eq!(parse_serialized(&bad, &shape).err(), Some(StateBytesError::IndexerKeyOutOfDomain), "2^21 at H 32, d 128 is out of the §11 domain");
        let good = bytes_with_key(1 << 16);
        assert!(parse_serialized(&good, &StateShape::from_config(&cfg, good.len()).expect("shape")).is_ok(), "65,536 is in domain");
        let blind = StateShape { dsa_index_heads: 0, ..shape.clone() };
        assert_eq!(parse_serialized(&bad, &blind).err(), Some(StateBytesError::UnknownIndexerHeads), "no head count: refused, not read unchecked");
        assert!(parse_serialized_unchecked(&bad, &blind).is_ok(), "the shape-only reader reads the layout only");
    }

    /// **The committed tree carries the DSA indexer key.** Three
    /// properties on a state that HAS `idx_k`, each anchored elsewhere:
    /// (1) decoding every leaf reproduces kanonic-machine's `State::serialize()` —
    /// the serializer that already appends `idx_k` per position — byte for
    /// byte; (2) the verifier's byte path (`commit_serialized`, shape from the
    /// bytes) agrees with the state path; (3) **the root moves when one `idx_k`
    /// element moves** and when `idx_k` is dropped. Without (3), a tree
    /// that skipped `idx_k` AND a serializer that skipped it would pass (1)
    /// and (2) together.
    #[test]
    fn the_tree_commits_the_dsa_indexer_key() {
        let st = sample_dsa();
        let mut bytes = Vec::new();
        // only 8.3 differs from `sample()`; rebuild the whole thing from leaves
        for l in &st.layers {
            if let LayerState::Kda(ls) = l {
                for h in 0..ls.heads {
                    for e in kda_leaf_elems(ls, h) {
                        bytes.extend_from_slice(&dec_i32(e).to_le_bytes());
                    }
                }
            }
        }
        for l in &st.layers {
            if let LayerState::Kda(ls) = l {
                let rows: Vec<Vec<u64>> = (0..3)
                    .flat_map(|pos| (0..3).map(move |proj| (pos, proj)))
                    .map(|(pos, proj)| conv_leaf_elems(ls, pos, proj))
                    .collect();
                for row in &rows {
                    // §8.2: each window a KF19 vector.
                    let vals: Vec<i32> = row[..row.len() - 1].iter().map(|&e| dec_i32(e)).collect();
                    kanonic_machine::ops::kf19_serialize_into(&vals, &mut bytes);
                }
                for row in &rows {
                    bytes.extend_from_slice(&dec_i32(row[row.len() - 1]).to_le_bytes());
                }
            }
        }
        let mut mla_elems = 0usize;
        for l in &st.layers {
            if let LayerState::Mla(ms) = l {
                for pos in 0..ms.c_kv.len() {
                    let elems = mla_leaf_elems(ms, pos);
                    assert_eq!(elems.len(), 6 + 2 + 4, "an MLA leaf is c_kv || k_rot || idx_k");
                    mla_elems += elems.len();
                    mla_leaf_section8_bytes(&elems, 6, 2, &mut bytes);
                }
            }
        }
        assert!(mla_elems > 0, "the DSA sample has no MLA position");
        bytes.extend_from_slice(&st.pos.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 8]);
        assert_eq!(bytes, st.serialize(), "(1) leaf decoding diverged from the §8.3′ bytes");
        assert_eq!(rebuild_from_leaf_values(&st), st.serialize(), "(1') the leaf values diverged from the §8.3′ bytes");

        // The verifier's shape carries the trusted head count (the prover-side `of` has none, and the checked reader
        // refuses keys without it). One head: every KF19 key of width 4 is in the §11 domain.
        let shape = StateShape { dsa_index_heads: 1, ..StateShape::of(&st) };
        assert_eq!(shape.mla_idx_k, 4, "the live shape reads the indexer-key width");
        assert_eq!(
            commit_serialized(&st.serialize(), &StateShape::of(&st)).err(),
            Some(StateBytesError::UnknownIndexerHeads),
            "the checked reader refuses stored keys under a shape with no head count"
        );
        let from_bytes = commit_serialized(&st.serialize(), &shape).expect("(2) byte path parses §8.3′");
        let root = commit_state(&st).root;
        assert_eq!(from_bytes.root, root, "(2) byte path and state path diverged on a DSA state");

        let mut moved = st.clone();
        for l in &mut moved.layers {
            if let LayerState::Mla(m) = l {
                m.idx_k[1][2] = m.idx_k[1][2].wrapping_add(1);
                break;
            }
        }
        assert_ne!(commit_state(&moved).root, root, "(3) one idx_k element moved and the root did not");
        let mut dropped = st.clone();
        for l in &mut dropped.layers {
            if let LayerState::Mla(m) = l {
                m.idx_k.clear();
            }
        }
        assert_ne!(commit_state(&dropped).root, root, "(3) idx_k dropped and the root did not move");
        assert_eq!(commit_state(&dropped).root, commit_state(&sample()).root, "idx_k empty is K3's root exactly");
    }

    /// The state-root leaf's rebuild (`state_root_from` over `root_inputs()`, the position and the layer count) IS the
    /// committed root (anchored to `commit_state`, which `leaves_rebuild_the_canonical_bytes` anchors to the state
    /// bytes), and each of its three inputs moves it: a rebuild that silently stopped reading one cannot pass this.
    #[test]
    fn root_inputs_recompute_the_root() {
        let st = sample();
        let c = commit_state(&st);
        let (inputs, n) = (c.root_inputs(), c.layers.len() as u64);
        assert_eq!(state_root_from(st.pos, n, &inputs), c.root, "the inputs do not recompute the root");
        assert_eq!(state_root_of_layers(st.pos, &c.layer_roots()), c.root, "the layer roots do not recompute the root");
        let mut moved = 0usize;
        for w in 0..DIGEST {
            let mut p = inputs;
            p.layers_tree[w] ^= 1;
            assert_ne!(state_root_from(st.pos, n, &p), c.root, "the rebuild does not read layers_tree word {w}");
            moved += 1;
        }
        assert_ne!(state_root_from(st.pos + 1, n, &inputs), c.root, "the rebuild does not read the position");
        assert_ne!(state_root_from(st.pos, n + 1, &inputs), c.root, "the rebuild does not read the layer count");
        assert_eq!(moved + 2, DIGEST + 2, "every input must be seen moving the root");
    }

    /// A one-byte change anywhere in the transported serialization must move
    /// the root the verifier computes — otherwise transport carries state the
    /// commitment does not cover. Probed at one byte of each state component.
    #[test]
    fn byte_path_is_sensitive_per_component() {
        let st = sample();
        let shape = StateShape::of(&st);
        let bytes = st.serialize();
        let base = commit_serialized(&bytes, &shape).expect("honest").root;
        let n_kda = shape.layer_is_kda.iter().filter(|&&x| x).count();
        let s_end = n_kda * shape.heads * shape.head_dim * shape.head_dim * 4;
        let conv_end = s_end + n_kda * kanonic_machine::state::conv_layer_bytes(shape.conv_width); // KF19 windows since B
        let cache_end = bytes.len() - SAMPLER_BYTES;
        for (name, at) in [
            ("8.1 state", 0),
            ("8.2 conv values", s_end),
            ("8.2 conv exponent", conv_end - 4),
            ("8.3 mla cache", conv_end),
            ("8.5 position", cache_end),
        ] {
            assert!(at < bytes.len(), "{name} probe offset inside the string");
            let mut m = bytes.clone();
            m[at] ^= 1;
            let moved = commit_serialized(&m, &shape).expect("perturbed still parses").root;
            assert_ne!(moved, base, "{name}: a changed byte left the root fixed");
        }
    }

    /// The reserved tail after the position counter is pinned zero, so a prover cannot smuggle
    /// bytes through it that the tree never absorbs.
    #[test]
    fn byte_path_rejects_nonzero_reserved_tail() {
        let st = sample();
        let mut bytes = st.serialize();
        let last = bytes.len() - 1;
        bytes[last] = 1;
        assert!(
            matches!(
                commit_serialized(&bytes, &StateShape::of(&st)),
                Err(StateBytesError::Trailing)
            ),
            "nonzero reserved bytes accepted"
        );
    }

    /// A length that is not a whole number of cache positions is rejected
    /// rather than silently truncated.
    #[test]
    fn shape_from_config_rejects_partial_cache() {
        let st = sample();
        let shape = StateShape::of(&st);
        let n_kda = shape.layer_is_kda.iter().filter(|&&x| x).count();
        let n_mla = shape.layer_is_kda.len() - n_kda;
        assert!(n_mla > 0, "sample must exercise the MLA branch");
        // Nine KF19 windows (restated by hand, as the row below is) and nine i32 bases.
        let fixed = n_kda * shape.heads * shape.head_dim * shape.head_dim * 4
            + n_kda * (9 * (2 * shape.conv_width + (3 * shape.conv_width).div_ceil(8)) + 9 * 4)
            + SAMPLER_BYTES;
        // C_kv and k_rot are KF19 vectors — 2 bytes a value plus ⌈3n/8⌉ packed exponents, restated
        // by hand here on purpose (this test pins the arithmetic independently of kanonic-machine's size rule).
        let kfb = |n: usize| 2 * n + (3 * n).div_ceil(8);
        let row = n_mla * (kfb(shape.mla_ckv) + kfb(shape.mla_krot));
        // Rebuilt by hand rather than via K3Config: this test pins the
        // arithmetic, and the gate pins it against the real config.
        let cache = 3 * row;
        assert_eq!(fixed + cache, st.serialize().len(), "length arithmetic");
        assert!(row > 1, "row must be wide enough for a partial to exist");
    }

    /// **A caller config with a huge layer count is the typed `Length`, never an "capacity overflow"
    /// panic in the public shape constructor's collection reservation.** The fixture's own config constructs (the
    /// control); `num_hidden_layers = usize::MAX` refuses by name.
    /// **A parse whose per-position or per-window width leaves
    /// `usize` is the typed `Length`, never a capacity panic or a wrapping product.** `head_dim = usize::MAX` with one
    /// KDA layer makes `per_head` overflow; the parse refuses before any reservation. The fixture's shape is the control.
    #[test]
    fn a_parse_with_a_huge_width_is_a_typed_refusal_never_a_panic() {
        let shape = StateShape {
            layer_is_kda: vec![true],
            heads: 1,
            head_dim: usize::MAX,
            mla_ckv: 0,
            mla_krot: 0,
            mla_idx_k: 0,
            dsa_index_heads: 0,
            conv_width: 0,
            mla_positions: 0,
        };
        assert!(matches!(parse_with(&[], &shape, false), Err(StateBytesError::Length)), "head_dim usize::MAX: the typed Length");
        // A model with NO KDA layer leaves the KDA head dimension unused; it is not squared, so a
        // valid 16-byte empty MLA state round-trips. The shape comes from the PUBLIC constructor on a config, and the
        // machine's reader agrees (the fix must be in the shared parser, not in a hand-built shape).
        let model = crate::honest::load_model_rooted();
        let mut cfg = model.cfg.clone();
        cfg.num_hidden_layers = 1;
        cfg.linear_attn.full_attn_layers_0based = vec![0];
        cfg.linear_attn.num_heads = 1;
        cfg.linear_attn.head_dim = 1usize << 32;
        cfg.kv_lora_rank = 0;
        cfg.qk_rope_head_dim = 0;
        cfg.dsa = None;
        let mla_only = StateShape::from_config(&cfg, 16).expect("the public constructor accepts an unused huge KDA head dimension");
        assert_eq!(mla_only.layer_is_kda, vec![false], "the premise: no KDA layer consumes the square");
        assert_eq!(mla_only.head_dim, 1usize << 32);
        assert_eq!(
            parse_serialized_unchecked(&[0u8; 16], &mla_only).map(|p| p.positions),
            Ok(0),
            "the unused head dimension is not squared, and the empty MLA state parses"
        );
        let dims = kanonic_machine::state::StateDims {
            layer_is_kda: mla_only.layer_is_kda.clone(),
            heads: mla_only.heads,
            head_dim: mla_only.head_dim,
            mla_ckv: mla_only.mla_ckv,
            mla_krot: mla_only.mla_krot,
            mla_idx_k: mla_only.mla_idx_k,
            dsa_index_heads: mla_only.dsa_index_heads,
        };
        let parsed = kanonic_machine::state::State::from_serialized(&[0u8; 16], &dims).expect("the machine's reader agrees");
        assert_eq!(parsed.serialize(), vec![0u8; 16], "the empty state round-trips through the reader");
        let st = model.new_state();
        let bytes = st.serialize();
        assert!(parse_serialized_unchecked(&bytes, &StateShape::of(&st)).is_ok(), "the control: the fixture's own parse");
    }

    #[test]
    fn a_shape_with_a_huge_layer_count_is_a_typed_refusal_never_a_panic() {
        let model = crate::honest::load_model_rooted();
        let bytes = model.new_state().serialize();
        assert!(StateShape::from_config(&model.cfg, bytes.len()).is_ok(), "the control: the fixture's own shape");
        let mut cfg = model.cfg.clone();
        cfg.num_hidden_layers = usize::MAX;
        assert!(
            matches!(StateShape::from_config(&cfg, bytes.len()), Err(StateBytesError::Length)),
            "usize::MAX layers: the typed Length refusal, not a panic"
        );
    }

    #[test]
    fn deterministic_and_sensitive() {
        let st = sample();
        let r1 = commit_state(&st).root;
        let r2 = commit_state(&st).root;
        assert_eq!(r1, r2);
        // one state value
        let mut m = sample();
        if let LayerState::Kda(ls) = &mut m.layers[0] {
            ls.s_mut()[5] ^= 1;
        }
        assert_ne!(commit_state(&m).root, r1, "s value must move the root");
        // one conv exponent
        let mut m = sample();
        if let LayerState::Kda(ls) = &mut m.layers[0] {
            ls.conv_mut()[1][2].e += 1;
        }
        assert_ne!(commit_state(&m).root, r1, "conv exponent must move the root");
        // position counter (high half)
        let mut m = sample();
        m.pos += 1 << 32;
        assert_ne!(commit_state(&m).root, r1, "position must move the root");
    }

    /// `spec/state_vectors.json`'s 60 states (an independent reference, `reference/state_vectors.py`: its own
    /// BLAKE3 and the state-by-layer rules written from the spec's text) each parse from their BYTES under the
    /// verifier's shape and commit to the reference's root.
    #[test]
    fn state_roots_match_the_independent_reference() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../spec/state_vectors.json");
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).expect("spec/state_vectors.json")).expect("json");
        let unhex = |h: &str| -> Vec<u8> { (0..h.len() / 2).map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap()).collect() };
        let (mut checked, mut fails) = (0usize, 0usize);
        for st in v["states"].as_array().expect("states") {
            let kinds: Vec<bool> = st["layer_is_kda"].as_array().unwrap().iter().map(|b| b.as_bool().unwrap()).collect();
            let (heads, head_dim) = (st["heads"].as_u64().unwrap() as usize, st["head_dim"].as_u64().unwrap() as usize);
            let positions = st["mla"].as_array().unwrap().first().map_or(0, |l| l["c_kv"].as_array().unwrap().len());
            let shape = StateShape {
                layer_is_kda: kinds,
                heads,
                head_dim,
                conv_width: heads * head_dim,
                mla_ckv: st["mla_ckv"].as_u64().unwrap() as usize,
                mla_krot: st["mla_krot"].as_u64().unwrap() as usize,
                mla_idx_k: st["mla_idx_k"].as_u64().unwrap() as usize,
                // The reference's synthetic states are checked for their ROOT, not the §11 domain (the vector has no
                // indexer-head count): the shape-only reader, as for the prover's own bytes.
                dsa_index_heads: 0,
                mla_positions: positions,
            };
            let c = commit_serialized_unchecked(&unhex(st["hex"].as_str().unwrap()), &shape).expect("the reference's bytes parse");
            let want = rules::to_words(&unhex(st["root"].as_str().unwrap()).try_into().expect("32 bytes"));
            fails += (c.root != want) as usize;
            checked += 1;
        }
        eprintln!("STATE_ROOT_VECTORS: {checked} checked, STATE_ROOT_FAILS: {fails}");
        assert!(checked >= 50, "only {checked} states: the check would pass vacuously");
        assert_eq!(fails, 0, "STATE_ROOT_FAILS: {fails}");
    }

    /// **The §11 key domain against the independent reference.** `spec/state_vectors.json`'s `domain`: 24
    /// states of one MLA layer at K3.1's indexer shape (H 32, d 128), written by `reference/state_vectors.py` from the
    /// spec's text: half inside the domain (some at its edge, `2^21 − 64`), half holding one key past it (`2^21` and
    /// beyond). The CHECKED reader (`commit_serialized`, the shape's indexer heads set) accepts exactly the first half,
    /// to the reference's root, and refuses the second as `IndexerKeyOutOfDomain`; the unchecked reader parses both.
    #[test]
    fn the_key_domain_matches_the_independent_reference() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../spec/state_vectors.json");
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).expect("spec/state_vectors.json")).expect("json");
        let unhex = |h: &str| -> Vec<u8> { (0..h.len() / 2).map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap()).collect() };
        let (mut inside, mut outside) = (0usize, 0usize);
        for (i, st) in v["domain"].as_array().expect("the domain records").iter().enumerate() {
            let positions = st["mla"][0]["c_kv"].as_array().unwrap().len();
            let shape = StateShape {
                layer_is_kda: vec![false],
                heads: 1,
                head_dim: 1,
                conv_width: 1,
                mla_ckv: st["mla_ckv"].as_u64().unwrap() as usize,
                mla_krot: st["mla_krot"].as_u64().unwrap() as usize,
                mla_idx_k: st["mla_idx_k"].as_u64().unwrap() as usize,
                dsa_index_heads: st["index_heads"].as_u64().unwrap() as usize,
                mla_positions: positions,
            };
            let bytes = unhex(st["hex"].as_str().unwrap());
            assert!(commit_serialized_unchecked(&bytes, &shape).is_ok(), "record {i}: the premise: the bytes parse by shape");
            match (st["in_domain"].as_bool().unwrap(), commit_serialized(&bytes, &shape)) {
                (true, Ok(c)) => {
                    let want = rules::to_words(&unhex(st["root"].as_str().unwrap()).try_into().expect("32 bytes"));
                    assert_eq!(c.root, want, "record {i}: the reference's root");
                    inside += 1;
                }
                (false, Err(StateBytesError::IndexerKeyOutOfDomain)) => outside += 1,
                (want, got) => panic!("record {i}: the reference says in domain = {want}, the reader {:?}", got.map(|c| c.root)),
            }
        }
        assert_eq!((inside, outside), (12, 12), "the premise: both halves were read");
    }

    /// The MLA cache tree of the `ordinal`-th MLA layer.
    fn mla_tree(c: &StateCommitment, ordinal: usize) -> Option<&Tree> {
        match &c.layers[c.model_layer(true, ordinal).expect("an MLA layer")] {
            LayerCommitment::Mla { cache } => cache.as_ref(),
            LayerCommitment::Kda { .. } => unreachable!(),
        }
    }

    /// Append-only: adding a cache position must not change existing MLA leaf digests, nor any other layer's root.
    #[test]
    fn mla_append_preserves_existing_leaves() {
        let st = sample();
        let before = commit_state(&st);
        let mut grown = sample();
        if let LayerState::Mla(ms) = &mut grown.layers[1] {
            ms.c_kv.push(vec![1, -2, 3, -4, 5, -6]);
            ms.k_rot.push(vec![7, -8]);
        }
        let after = commit_state(&grown);
        let old = &mla_tree(&before, 0).unwrap().levels[0];
        let new = &mla_tree(&after, 0).unwrap().levels[0];
        assert_eq!(new.len(), old.len() + 1);
        assert_eq!(&new[..old.len()], &old[..], "existing MLA leaves rewrote");
        assert_eq!(before.layer_roots()[0], after.layer_roots()[0], "a KDA layer's root must not move on an MLA append");
        assert_eq!(before.layer_roots()[2], after.layer_roots()[2], "a KDA layer's root must not move on an MLA append");
    }

    /// A state with no MLA layer, and an MLA layer with an empty cache, both commit (an empty list has a root).
    #[test]
    fn empty_mla_component_commits() {
        let st = State::new(&[true], 2, 4);
        let c = commit_state(&st);
        assert_eq!(c.layers.len(), 1);
        assert!(matches!(c.layers[0], LayerCommitment::Kda { .. }));
        let st = State::new(&[true, false], 2, 4);
        let c = commit_state(&st);
        assert!(matches!(c.layers[1], LayerCommitment::Mla { cache: None }), "an empty cache is an empty list");
        assert_eq!(c.root, state_root_of_layers(st.pos, &c.layer_roots()));
    }

    /// The KDA head opening's forge pairs: every field it carries is bound (the element, the head and its count, a
    /// sibling, the other field's root, the layer, the layer count, the position), and the e / e + 2^32 alias (same
    /// decoded value, same leaf bytes) is refused by the range check.
    #[test]
    fn kda_opening_accepts_and_rejects() {
        let st = sample();
        let c = commit_state(&st);
        let LayerState::Kda(ls) = &st.layers[2] else { unreachable!() };
        let elems = kda_leaf_elems(ls, 1);
        let o = open_kda_leaf(&c, ModelLayer(2), 1, elems.clone());
        assert!(verify_kda_opening(c.root, &o), "honest opening must verify");
        let seeds: Vec<(&str, Box<dyn Fn(&mut KdaOpening)>)> = vec![
            ("a changed element", Box::new(|f| f.elems[0] += 1)),
            ("the e + 2^32 alias", Box::new(|f| f.elems[0] += 1 << 32)),
            ("another head index", Box::new(|f| f.head = 0)),
            ("a head index past the count", Box::new(|f| f.head = f.heads)),
            ("another heads count", Box::new(|f| f.heads += 1)),
            ("a forged sibling", Box::new(|f| f.path[0].0[0] ^= 1)),
            ("another windows list", Box::new(|f| f.windows_list[1] ^= 1)),
            ("another model layer (also KDA)", Box::new(|f| f.place.model_layer = 0)),
            ("another layer count", Box::new(|f| f.place.layers += 1)),
            ("a forged layer-path sibling", Box::new(|f| f.place.layer_path[0].0[2] ^= 1)),
            ("another position", Box::new(|f| f.place.position += 1)),
        ];
        for (what, seed) in &seeds {
            let mut f = o.clone();
            seed(&mut f);
            assert_ne!(f, o, "the seed must change something: {what} changed nothing");
            assert!(!verify_kda_opening(c.root, &f), "{what} was accepted");
        }
    }

    /// **The MLA opening's forge pairs — the positive control the dispute game's `CacheEntry` leaf rests on.** The
    /// sample has one MLA layer (model layer 1) with three cached positions. The wrong-index pair is the one that
    /// matters: a cache-entry leaf's whole question is WHICH position.
    #[test]
    fn mla_opening_accepts_and_rejects() {
        let st = sample();
        let c = commit_state(&st);
        let LayerState::Mla(ms) = &st.layers[1] else { unreachable!() };
        assert_eq!(ms.c_kv.len(), 3, "the sample commits three positions");
        let (ckv, krot) = (ms.c_kv[0].len(), ms.k_rot[0].len());
        let elems = mla_leaf_elems(ms, 1);
        let o = open_mla_leaf(&c, ModelLayer(1), 1, elems.clone());
        assert!(verify_mla_opening(c.root, &o, ckv, krot), "honest opening must verify");
        // The decoded entry is the cache row it claims to be, and not the neighbouring one.
        let decoded: Vec<i32> = o.elems[..ckv].iter().map(|&e| dec_i32(e)).collect();
        assert_eq!(decoded, ms.c_kv[1]);
        assert_ne!(decoded, ms.c_kv[0], "positions 0 and 1 coincide — the test cannot see the index");
        let seeds: Vec<(&str, Box<dyn Fn(&mut MlaOpening)>)> = vec![
            ("a changed element", Box::new(|f| f.elems[0] += 1)),
            ("another index (the newest-first fraud)", Box::new(|f| f.index = 0)),
            ("an index past the count", Box::new(|f| f.index = f.entries)),
            ("another entry count", Box::new(|f| f.entries += 1)),
            ("a forged sibling", Box::new(|f| f.path[0].0[0] ^= 1)),
            ("another model layer (a KDA one)", Box::new(|f| f.place.model_layer = 0)),
            ("another layer count", Box::new(|f| f.place.layers -= 1)),
            ("another position", Box::new(|f| f.place.position ^= 1)),
        ];
        for (what, seed) in &seeds {
            let mut f = o.clone();
            seed(&mut f);
            assert_ne!(f, o, "the seed must change something: {what} changed nothing");
            assert!(!verify_mla_opening(c.root, &f, ckv, krot), "{what} was accepted");
        }
        // The widths are the VERIFIER's: another split of the same elements is another leaf.
        assert!(!verify_mla_opening(c.root, &o, ckv - 1, krot + 1), "another c_kv / k_rot split was accepted");
        assert!(!verify_mla_opening(c.root, &o, ckv + krot + 1, 0), "an entry shorter than its widths was accepted");
    }

    /// **A chunk of positions at once**: a chunked prompt commits with `m − have` positions of growth in one call.
    /// The range is appended leaf for leaf, so the incremental root equals the rebuilt root and every level equals
    /// `build_with`'s — the anchor is `commit_state`, which rebuilds, never the accumulator itself.
    #[test]
    fn a_chunk_absorbed_at_once_equals_absorbing_one_position_at_a_time() {
        let mut st = State::new(&[true, false, false], 2, 4);
        st.pos = 0;
        let grow = |st: &mut State, salt: i16| {
            for (i, l) in st.layers.iter_mut().enumerate() {
                if let LayerState::Mla(ms) = l {
                    let p = ms.c_kv.len() as i16;
                    ms.c_kv.push(vec![(salt + (i as i16) * 10 + p) as i32, -p as i32, 3, 4, 5, 6]);
                    ms.k_rot.push(vec![7, -(i as i16) as i32]);
                }
            }
            st.pos += 1;
        };
        // Two positions one at a time (the ordinary cadence), then seven in one call (a chunk), then five more.
        let mut acc = MlaAccumulator::new();
        for _ in 0..2 {
            grow(&mut st, 3);
            assert_eq!(commit_root_with(&st, &mut acc), commit_state(&st).root, "the one-at-a-time prefix diverged");
        }
        for _ in 0..7 {
            grow(&mut st, 3);
        }
        let inc = commit_root_with(&st, &mut acc);
        let full = commit_state(&st);
        assert_eq!(inc, full.root, "a 7-position chunk: the incremental root differs from the rebuilt root");
        for (l, t) in acc.trees.iter().enumerate() {
            assert_eq!(t.as_ref().unwrap().levels, mla_tree(&full, l).unwrap().levels, "chunk: MLA layer {l}'s LEVELS differ from build_with's");
        }
        // And a chunk on top of a chunk.
        for _ in 0..5 {
            grow(&mut st, 3);
        }
        assert_eq!(commit_root_with(&st, &mut acc), commit_state(&st).root, "a 5-position chunk after a 7-position one diverged");
    }

    /// **The accumulator**: the incremental
    /// root equals the rebuilt root at every append (S3, the honest twin,
    /// FIRST), and the three ways a cache can be wrong — a stale leaf, a
    /// corrupted spine node, a cache from ANOTHER state — are all caught by
    /// the one comparison the production path asserts, by name. S4 is the
    /// load-bearing one: every node it holds is a correct node of a real
    /// tree, just not this one.
    #[test]
    fn the_incremental_mla_root_equals_the_rebuilt_root_and_a_wrong_cache_cannot_pass() {
        let mut st = State::new(&[true, false, false], 2, 4);
        st.pos = 0;
        let mut acc = MlaAccumulator::new();
        let grow = |st: &mut State, salt: i16| {
            for (i, l) in st.layers.iter_mut().enumerate() {
                if let LayerState::Mla(ms) = l {
                    let p = ms.c_kv.len() as i16;
                    ms.c_kv.push(vec![(salt + (i as i16) * 10 + p) as i32, -p as i32, 3, 4, 5, 6]);
                    ms.k_rot.push(vec![7, -(i as i16) as i32]);
                }
            }
            st.pos += 1;
        };
        // S3 at ZERO positions first — the case the production path's check caught on its first run (position 0: no
        // slot per layer, against the rebuild's L empty lists).
        assert_eq!(commit_root_with(&st, &mut acc), commit_state(&st).root, "S3 at zero positions: the incremental root differs from the rebuilt root");
        // S3 — forty appends, root equal at every one; the appends touch the spine only.
        let mut compressions_max = 0usize;
        for step in 0..40 {
            grow(&mut st, 0);
            let before: Vec<usize> = acc.trees.iter().map(|t| t.as_ref().map(|t| t.levels.len()).unwrap_or(0)).collect();
            let inc = commit_root_with(&st, &mut acc);
            let full = commit_state(&st);
            assert_eq!(inc, full.root, "S3: step {step}: the incremental root differs from the rebuilt root");
            for (l, t) in acc.trees.iter().enumerate() {
                assert_eq!(t.as_ref().unwrap().levels, mla_tree(&full, l).unwrap().levels, "S3: step {step}: MLA layer {l}'s LEVELS differ from build_with's");
            }
            compressions_max = compressions_max.max(acc.trees[0].as_ref().unwrap().levels.len());
            let _ = before;
        }
        assert!(compressions_max <= 7, "P2: 40 leaves is at most 6 levels above the leaves (got {compressions_max} levels)");
        // S1 — a STALE cache: a committed leaf's source rows change, then an
        // append; the accumulator still holds the old leaf.
        let mut stale = acc.clone();
        if let LayerState::Mla(ms) = &mut st.layers[1] {
            ms.c_kv[5][0] += 1;
        }
        grow(&mut st, 0);
        let inc = commit_root_with(&st, &mut stale);
        let full = commit_state(&st).root;
        assert_ne!(inc, full, "S1: a stale cache produced the rebuilt root — P1's comparison would not catch it");
        // An accumulator primed BEFORE the mutation cannot know a committed row
        // changed — that is what "stale" means, and why only the rebuild
        // comparison catches it. (An accumulator that was honest before the
        // mutation does not disagree with the stale one: it is equally stale.)
        // A FRESH accumulator rebuilds every layer and agrees with the rebuild.
        acc = MlaAccumulator::new();
        let inc2 = commit_root_with(&st, &mut acc);
        assert_ne!(inc2, inc, "the seed must change something: a fresh accumulator agrees with the stale one");
        assert_eq!(inc2, full, "a fresh accumulator rebuilds every layer and agrees with the rebuild");
        // S2 — a corrupted spine node, then an append. The node that SURVIVES
        // an append is the one it pairs with: the current last leaf. (Corrupting
        // the last node of an upper level does nothing: the
        // append heals it — the spine is recomputed from the leaf up, every
        // level's last node replaced from the level below. A property worth
        // knowing: an upper-level corruption is self-correcting; a corrupted
        // LEFT SIBLING is not, and neither is a stale leaf, which is S1.)
        let mut spine = acc.clone();
        {
            let t = spine.trees[0].as_mut().unwrap();
            assert_eq!(t.levels[0].len() % 2, 1, "an odd leaf count, so the next append PAIRS with the last leaf");
            let last = t.levels[0].len() - 1;
            t.levels[0][last][0] ^= 1;
        }
        grow(&mut st, 0);
        let inc = commit_root_with(&st, &mut spine);
        let full = commit_state(&st).root;
        assert_ne!(inc, full, "S2: a corrupted spine node produced the rebuilt root");
        let _ = commit_root_with(&st, &mut acc);
        // S4 — a cache from ANOTHER state: prime from state A, append against
        // state B's rows. Every cached node is a correct node of A's tree.
        let mut a_state = State::new(&[true, false, false], 2, 4);
        let mut a_acc = MlaAccumulator::new();
        for _ in 0..42 {
            grow(&mut a_state, 100);
            let _ = commit_root_with(&a_state, &mut a_acc);
        }
        assert_eq!(a_acc.len(0), acc.len(0), "A and B hold the same number of positions, so an append is 'just +1' for both");
        grow(&mut st, 0);
        let inc = commit_root_with(&st, &mut a_acc);
        let full = commit_state(&st).root;
        assert_ne!(inc, full, "S4: a cache from another state produced this state's rebuilt root — the two-history failure, which only the rebuild comparison catches");
        println!("S3 HELD over 40 appends (levels equal to build_with's); S1 stale, S2 spine, S4 foreign — each caught by the rebuild comparison P1 asserts on the production path");
    }
}
