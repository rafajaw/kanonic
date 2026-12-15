//! Per-sequence state `S_t` (spec §8.1; its bytes, spec §8.2).
//!
//! Components:
//! - the KDA recurrence state: per KDA layer `[heads][dk][dv]` int32 on the fixed grid 2^-16;
//! - the KDA convolution windows: the last 3 **pre-conv projected inputs** per projection (q, k, v), stored as AF1
//!   vectors (a KF19 vector with one base per (position, projection));
//! - the MLA cache: append-only per MLA layer, `{c_kv, k_rot}` and, on a DSA layer, `idx_k`, each canonical KF19 on
//!   the fixed base 2^-13. The *committed* state is those only: the derived per-position K/V kept alongside are
//!   derived exactly once, when the position is appended, by the same integer ops a recomputation would use
//!   (bit-identical by construction), and are NOT serialized;
//! - AttnRes: nothing (its block snapshots never cross a token);
//! - the position counter, u64, then 8 reserved zero bytes.

use crate::ops::{Af1, AF1_ZERO_BASE};

/// The KDA state grid: Q15.16.
pub const KDA_STATE_GRID: i32 = -16;
/// The MLA cache grid for `c_kv` and `k_rot`: the KF19 base 2^-13. They are canonical KF19 wide values (range ±512).
pub const MLA_CACHE_GRID: i32 = crate::ops::KF19_BASE;
/// The derived `k_pass` grid: the KF19 base, EQUAL to the cache grid, so the MLA q·k dot's `k_rot` alignment
/// `MLA_CACHE_GRID − MLA_KPASS_GRID` is 0. Every site DERIVES it from these two constants; none restates it.
pub const MLA_KPASS_GRID: i32 = crate::ops::KF19_BASE;
/// The derived `v` grid: the KF19 base. `agg` (a convex combination of `v`) sits on it too, as an exact rounding;
/// `gated` is re-encoded KF19 from `agg·gate`.
pub const MLA_V_GRID: i32 = crate::ops::KF19_BASE;
/// The residual (P) grid: i32 at 2^-16. On a trained model the residual's amax was 36.4, so 2^-16 leaves more than 9
/// bits of i32 headroom, while the embedding-scale entries (amax ≈ 0.07) keep 12 significant bits.
pub const P_GRID: i32 = -16;

/// KDA per-layer state.
#[derive(Clone, Debug)]
pub struct KdaLayerState {
    /// `[heads][dk][dv]` row-major, int32 Q15.16. PRIVATE: every
    /// read and write goes through [`KdaLayerState::s`] / [`KdaLayerState::s_mut`], which PANIC while `on_device` is
    /// set. A device holding the state makes this copy stale, and a stale read would commit a wrong state silently;
    /// the accessors make it fail loudly instead. (Renamed from `s` so the compiler found every use, this module's
    /// own serialization included.)
    s_host: Vec<i32>,
    /// Set while a device holds this layer's state. False everywhere until then.
    on_device: bool,
    pub heads: usize,
    pub head_dim: usize,
    /// Conv windows `[proj q,k,v][3 positions, oldest first]`. PRIVATE: every read and write goes
    /// through [`KdaLayerState::conv`] / [`KdaLayerState::conv_mut`], which PANIC while `conv_on_device` is set, for the
    /// reason `s_host` is private. Its own flag: a device may hold the recurrence state while the host still steps the
    /// windows (the heads-only path), or both (the whole-attention path).
    conv_host: [[Af1; 3]; 3],
    /// Set while a device holds this layer's conv windows.
    conv_on_device: bool,
    /// Which device slot content this state owns, `(tag, version)`, set by the backend that holds it; (0, 0)
    /// for none. Transient: never serialized. Copied by `Clone` ON PURPOSE: a clone and its original then carry one
    /// record, the first to step advances the slot's version, and the second is caught (a backend PANICS rather than
    /// step a state on another state's device copy).
    dev: (u64, u64),
}

impl KdaLayerState {
    pub fn new(heads: usize, head_dim: usize) -> KdaLayerState {
        let width = heads * head_dim;
        let zero = || Af1 { vals: vec![0; width], e: AF1_ZERO_BASE }; // the zero vector's base
        KdaLayerState {
            s_host: vec![0; heads * head_dim * head_dim],
            on_device: false,
            heads,
            head_dim,
            conv_host: [
                [zero(), zero(), zero()],
                [zero(), zero(), zero()],
                [zero(), zero(), zero()],
            ],
            conv_on_device: false,
            dev: (0, 0),
        }
    }

    /// The device record, `(tag, version)` (see the field).
    pub fn device_record(&self) -> (u64, u64) {
        self.dev
    }

    /// Set the device record (a backend, when it uploads or steps this state).
    pub fn set_device_record(&mut self, r: (u64, u64)) {
        self.dev = r;
    }

    /// The conv windows, `[proj q,k,v][3 positions, oldest first]`. Panics while a device holds them.
    pub fn conv(&self) -> &[[Af1; 3]; 3] {
        assert!(!self.conv_on_device, "KdaLayerState: the conv windows are on the device; this host copy is stale (sync it first)");
        &self.conv_host
    }

    /// The conv windows, mutable. Panics while a device holds them.
    pub fn conv_mut(&mut self) -> &mut [[Af1; 3]; 3] {
        assert!(!self.conv_on_device, "KdaLayerState: the conv windows are on the device; this host copy is stale (sync it first)");
        &mut self.conv_host
    }

    /// Whether a device holds this layer's conv windows (the accessors refuse them while true).
    pub fn conv_on_device(&self) -> bool {
        self.conv_on_device
    }

    /// Mark the conv windows as held by a device, or brought back. Only a backend that moved them calls this.
    pub fn set_conv_on_device(&mut self, v: bool) {
        self.conv_on_device = v;
    }

    /// The recurrence state, `[heads][dk][dv]` row-major. Panics while a device holds it (`on_device`).
    pub fn s(&self) -> &[i32] {
        assert!(!self.on_device, "KdaLayerState: the state is on the device; this host copy is stale (sync it first)");
        &self.s_host
    }

    /// The recurrence state, mutable. Panics while a device holds it (`on_device`).
    pub fn s_mut(&mut self) -> &mut Vec<i32> {
        assert!(!self.on_device, "KdaLayerState: the state is on the device; this host copy is stale (sync it first)");
        &mut self.s_host
    }

    /// Whether a device holds this layer's state (the accessors refuse it while true).
    pub fn on_device(&self) -> bool {
        self.on_device
    }

    /// Mark the state as held by a device (true) or brought back to this copy (false). Only a backend that has
    /// actually moved the state calls this.
    pub fn set_on_device(&mut self, v: bool) {
        self.on_device = v;
    }

    /// Push the current pre-conv input into projection `proj`'s window
    /// (oldest entry drops).
    pub fn push_conv(&mut self, proj: usize, cur: Af1) {
        let w = &mut self.conv_mut()[proj];
        w.rotate_left(1);
        w[2] = cur;
    }

    /// This layer's recurrence-state bytes (spec §8.2: i32 LE, `[heads][dk][dv]` order).
    pub fn serialize_s_into(&self, out: &mut Vec<u8>) {
        for v in self.s() {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    /// This layer's window bytes (spec §8.2): the nine windows `[3 pos (oldest first) × 3 proj (q,k,v)]`, each a KF19
    /// vector of `width`, then the 9 bases as i32 LE.
    pub fn serialize_conv_into(&self, out: &mut Vec<u8>) {
        // Each window a KF19 vector (mantissas i16 LE, packed 3-bit exponents), then the nine bases.
        for pos in 0..3 {
            for proj in 0..3 {
                crate::ops::kf19_serialize_into(&self.conv()[proj][pos].vals, out);
            }
        }
        for pos in 0..3 {
            for proj in 0..3 {
                out.extend_from_slice(&self.conv()[proj][pos].e.to_le_bytes());
            }
        }
    }
}

/// The window bytes of ONE KDA layer (spec §8.2): nine windows of `width` values, each a KF19 vector, then nine
/// i32 bases. The size rules live here and in [`crate::ops::kf19_vec_bytes`] ONLY; the verifier's byte path calls them.
pub fn conv_layer_bytes(width: usize) -> usize {
    conv_layer_bytes_checked(width).expect("a convolution window's length leaves usize")
}

/// [`conv_layer_bytes`], `None` when the arithmetic overflows (a caller-supplied width).
pub fn conv_layer_bytes_checked(width: usize) -> Option<usize> {
    9usize.checked_mul(crate::ops::kf19_vec_bytes_checked(width)?)?.checked_add(9 * 4)
}

/// The bytes of ONE MLA position (spec §8.2): `c_kv`, `k_rot` and, on a DSA layer, `idx_k`, each a KF19 vector; `None`
/// when the arithmetic overflows (a caller-supplied width).
pub fn mla_row_bytes_checked(ckv: usize, krot: usize, idxk: usize) -> Option<usize> {
    use crate::ops::kf19_vec_bytes_checked;
    kf19_vec_bytes_checked(ckv)?.checked_add(kf19_vec_bytes_checked(krot)?)?.checked_add(kf19_vec_bytes_checked(idxk)?)
}

/// The exact §8.2 serialized length of a state at `position`, from the verifier's dims: the SAME size rule
/// [`State::from_serialized`] solves backwards (the fixed KDA part, the conv windows, the tail, then one MLA row per
/// cached position). `None` when the arithmetic overflows: a length no machine can read.
///
/// Used to bound a start state a party serves before reading it: the authorized position is the
/// verifier's own, so the length it must have is known without trusting the file.
pub fn state_bytes_len(dims: &StateDims, position: u64) -> Option<u64> {
    let n_kda = dims.layer_is_kda.iter().filter(|&&k| k).count() as u64;
    let n_mla = dims.layer_is_kda.len() as u64 - n_kda;
    let width = (dims.heads as u64).checked_mul(dims.head_dim as u64)?;
    let width_usize = usize::try_from(width).ok()?;
    let kda = n_kda.checked_mul(width)?.checked_mul(dims.head_dim as u64)?.checked_mul(4)?;
    let conv = n_kda.checked_mul(conv_layer_bytes_checked(width_usize)? as u64)?;
    let fixed = kda.checked_add(conv)?.checked_add(16)?;
    let row = n_mla.checked_mul(mla_row_bytes_checked(dims.mla_ckv, dims.mla_krot, dims.mla_idx_k)? as u64)?;
    if row == 0 {
        Some(fixed)
    } else {
        fixed.checked_add(position.checked_mul(row)?)
    }
}

/// Which device mirror holds this state's k_pass / k_rot / v rows (`tag`, 0 for none) and how many
/// (`rows`). Transient: never serialized, never part of a root. Every constructor starts it at none, and
/// `Model::rederive_mla_cache` (the ONE in-place rewrite of those rows) resets it. A backend re-uploads whole whenever
/// it does not match its own mirror (a clone, a rewrite, another state), so a stale mirror is never read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MlaMirror {
    pub tag: u64,
    pub rows: usize,
}

/// MLA per-layer state (append-only cache + derived K/V).
#[derive(Clone, Debug, Default)]
pub struct MlaLayerState {
    /// Committed: c_kv per position, Q4.11 (`MLA_CACHE_GRID`).
    pub c_kv: Vec<Vec<i32>>,
    /// Committed: k_rot per position, Q4.11 (`MLA_CACHE_GRID`).
    pub k_rot: Vec<Vec<i32>>,
    /// Derived (not serialized): k_pass per position `[H*qk_nope]`, Q2.13.
    pub k_pass: Vec<Vec<i32>>,
    /// Derived (not serialized): v per position `[H*v_head]`, Q3.12.
    pub v: Vec<Vec<i32>>,
    /// Committed on a Kimi K3.1 DSA layer: the indexer key per position
    /// `[index_head_dim]`, on `RMS_OUT_GRID` (spec §8.1). EMPTY on a layer without DSA, and an empty vector serializes
    /// to nothing.
    pub idx_k: Vec<Vec<i32>>,
    /// Derived (not serialized): the LAST step's attention set `S_t`,
    /// ascending — emitted as `B8_dsa_sel` on a DSA layer (§6.2′).
    pub sel: Vec<usize>,
    /// The device mirror of k_pass / k_rot / v (transient).
    pub mirror: MlaMirror,
    /// The device mirror of idx_k, the DSA indexer's keys (transient; a record of its own, since the
    /// keys are appended and read in `dsa_select`, before the attention's rows).
    pub idx_mirror: MlaMirror,
    /// A replay from a committed pre-state (`Model::prepare_lazy_mla`). `k_pass`/`v` are then held only for the rows
    /// the current step's attention reads: `Model::mla_step` derives the missing ones and drops the rest, so the
    /// derived rows held are one attention set, not the whole cache. Never set on the serve path.
    pub lazy_kv: bool,
}

impl MlaLayerState {
    /// This layer's cache bytes (spec §8.2): per position, in append order, `c_kv` then `k_rot` then `idx_k` if
    /// present, each a KF19 vector. The derived k_pass/v are NOT serialized.
    pub fn serialize_cache_into(&self, out: &mut Vec<u8>) {
        debug_assert_eq!(self.c_kv.len(), self.k_rot.len());
        debug_assert!(self.idx_k.is_empty() || self.idx_k.len() == self.c_kv.len());
        for (p, (ckv, krot)) in self.c_kv.iter().zip(&self.k_rot).enumerate() {
            // c_kv then k_rot, each a KF19 vector (`kf19_serialize_into`).
            crate::ops::kf19_serialize_into(ckv, out);
            crate::ops::kf19_serialize_into(krot, out);
            // Then the DSA indexer key, when the layer has one, a KF19 vector: the
            // mantissas as i16 LE, then the 3-bit exponents packed (`kf19_serialize_into`).
            if let Some(ik) = self.idx_k.get(p) {
                crate::ops::kf19_serialize_into(ik, out);
            }
        }
    }
}

// One value per layer (≤ 93); the variant size gap is irrelevant, boxing
// would only add indirection to the hot recurrence.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum LayerState {
    Kda(KdaLayerState),
    Mla(MlaLayerState),
}

/// Full per-sequence state.
#[derive(Clone, Debug)]
pub struct State {
    pub layers: Vec<LayerState>,
    /// The position counter (tokens consumed so far; spec §8.1).
    pub pos: u64,
}

impl State {
    /// **The empty state of a model with this config**: the state before any token (`C_0`'s state). Its ONE
    /// definition: `Model::new_state` and a request's empty start (`kanonic_dispute::request::Start::empty`)
    /// both call it, so "the empty state" cannot mean two things.
    pub fn empty_for(cfg: &kanonic_load::config::K3Config) -> State {
        let kinds: Vec<bool> = (0..cfg.num_hidden_layers)
            .map(|l| cfg.layer_kind(l) == kanonic_load::config::LayerKind::Kda)
            .collect();
        State::new(&kinds, cfg.linear_attn.num_heads, cfg.linear_attn.head_dim)
    }

    pub fn new(layer_is_kda: &[bool], heads: usize, head_dim: usize) -> State {
        State {
            layers: layer_is_kda
                .iter()
                .map(|&kda| {
                    if kda {
                        LayerState::Kda(KdaLayerState::new(heads, head_dim))
                    } else {
                        LayerState::Mla(MlaLayerState::default())
                    }
                })
                .collect(),
            pos: 0,
        }
    }

    /// The state's bytes (spec §8.2), little-endian, fixed order:
    /// 1. KDA states, ascending layer index: `[heads][dk][dv]` i32 LE.
    /// 2. KDA conv windows, ascending layer index: `[3 pos (oldest
    ///    first) × 3 proj (q,k,v)]` windows, each a KF19 vector of `width`
    ///    then the 9 bases (same order) as i32 LE.
    /// 3. MLA caches, ascending layer index: per position `c_kv` then
    ///    `k_rot` (then `idx_k` on a DSA layer), each a KF19 vector (append order).
    /// 4. AttnRes: nothing.
    /// 5. Sampler: position counter u64 LE + 8 reserved zero bytes.
    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::new();
        // 8.1
        for l in &self.layers {
            if let LayerState::Kda(k) = l {
                k.serialize_s_into(&mut out);
            }
        }
        // 8.2
        for l in &self.layers {
            if let LayerState::Kda(k) = l {
                k.serialize_conv_into(&mut out);
            }
        }
        // 8.3
        for l in &self.layers {
            if let LayerState::Mla(m) = l {
                m.serialize_cache_into(&mut out);
            }
        }
        // 8.4: empty. 8.5:
        out.extend_from_slice(&self.pos.to_le_bytes());
        out.extend_from_slice(&[0u8; 8]);
        out
    }

    /// BLAKE3 digest of [`Self::serialize`] (a comparison handle).
    pub fn digest(&self) -> String {
        crate::hash::blake3_hex(&self.serialize())
    }

    /// The state's bytes back into a `State`: **committed fields only**.
    ///
    /// The inverse of [`Self::serialize`] for a third party that holds a
    /// state preimage and nothing else. Everything but the MLA cache length comes from `dims` (the
    /// verifier's own config); the cache length is SOLVED from the byte
    /// count with an exact-divisibility check, so a length that is not a
    /// whole number of positions is refused rather than truncated — the same
    /// rule `state_tree::StateShape::from_config` follows, reimplemented here
    /// on purpose: two producers of one parse.
    ///
    /// The derived `k_pass`/`v` are left EMPTY (one empty row per cached
    /// position). They are not committed state, and the party that steps
    /// from this state derives them under its own weights first
    /// (`Model::rederive_mla_cache`). Stepping without that is a
    /// bug and panics on the empty rows.
    pub fn from_serialized(bytes: &[u8], dims: &StateDims) -> Result<State, StateParseError> {
        let heads = dims.heads;
        let hd = dims.head_dim;
        let width = heads.checked_mul(hd).ok_or(StateParseError::Size)?;
        let n_kda = dims.layer_is_kda.iter().filter(|&&k| k).count();
        let n_mla = dims.layer_is_kda.len() - n_kda;
        let kda = n_kda.checked_mul(width).and_then(|x| x.checked_mul(hd)).and_then(|x| x.checked_mul(4)).ok_or(StateParseError::Size)?;
        let conv = n_kda.checked_mul(conv_layer_bytes_checked(width).ok_or(StateParseError::Size)?).ok_or(StateParseError::Size)?;
        let fixed = kda.checked_add(conv).and_then(|x| x.checked_add(16)).ok_or(StateParseError::Size)?;
        let cache = bytes.len().checked_sub(fixed).ok_or(StateParseError::Length)?;
        // Bytes per cached position across the MLA layers — the ONE size rule, `mla_row_bytes_checked`.
        let row = n_mla.checked_mul(mla_row_bytes_checked(dims.mla_ckv, dims.mla_krot, dims.mla_idx_k).ok_or(StateParseError::Size)?).ok_or(StateParseError::Size)?;
        let positions = if row == 0 {
            if cache != 0 {
                return Err(StateParseError::Divisibility);
            }
            0
        } else {
            if cache % row != 0 {
                return Err(StateParseError::Divisibility);
            }
            cache / row
        };

        let mut at = 0usize;
        let i32_at = |at: &mut usize| -> Result<i32, StateParseError> {
            let b = bytes.get(*at..*at + 4).ok_or(StateParseError::Length)?;
            *at += 4;
            Ok(i32::from_le_bytes(b.try_into().unwrap()))
        };
        let mut st = State::new(&dims.layer_is_kda, heads, hd);
        // 8.1
        for l in st.layers.iter_mut() {
            if let LayerState::Kda(k) = l {
                for v in k.s_mut().iter_mut() {
                    *v = i32_at(&mut at)?;
                }
            }
        }
        // 8.2: nine rows of values (pos-major, proj-minor), then nine exponents.
        for l in st.layers.iter_mut() {
            if let LayerState::Kda(k) = l {
                for pos in 0..3 {
                    for proj in 0..3 {
                        // A KF19 vector per window.
                        let rest = bytes.get(at..).ok_or(StateParseError::Length)?;
                        let (vals, used) = crate::ops::kf19_parse(rest, width).map_err(|_| StateParseError::NonCanonical)?;
                        at += used;
                        k.conv_mut()[proj][pos].vals = vals;
                    }
                }
                for pos in 0..3 {
                    for proj in 0..3 {
                        k.conv_mut()[proj][pos].e = i32_at(&mut at)?;
                    }
                }
            }
        }
        // 8.3
        for l in st.layers.iter_mut() {
            if let LayerState::Mla(m) = l {
                for _ in 0..positions {
                    // c_kv and k_rot as KF19 vectors.
                    let rest = bytes.get(at..).ok_or(StateParseError::Length)?;
                    let (ckv, used) = crate::ops::kf19_parse(rest, dims.mla_ckv).map_err(|_| StateParseError::NonCanonical)?;
                    at += used;
                    let rest = bytes.get(at..).ok_or(StateParseError::Length)?;
                    let (krot, used) = crate::ops::kf19_parse(rest, dims.mla_krot).map_err(|_| StateParseError::NonCanonical)?;
                    at += used;
                    m.c_kv.push(ckv);
                    m.k_rot.push(krot);
                    if dims.mla_idx_k > 0 {
                        // idx_k as KF19: a non-canonical value or a nonzero pad bit is not a state.
                        let rest = bytes.get(at..).ok_or(StateParseError::Length)?;
                        let (ik, used) = crate::ops::kf19_parse(rest, dims.mla_idx_k).map_err(|_| StateParseError::NonCanonical)?;
                        at += used;
                        // The §11 domain: a stored key outside it is a VOID state, refused here before
                        // any score is computed.
                        if ik.iter().any(|&v| !crate::ops::dsa_key_in_domain(v as i64, dims.dsa_index_heads, dims.mla_idx_k)) {
                            return Err(StateParseError::IndexerKeyOutOfDomain);
                        }
                        m.idx_k.push(ik);
                    }
                    m.k_pass.push(Vec::new());
                    m.v.push(Vec::new());
                }
            }
        }
        // 8.5
        let b = bytes.get(at..at + 8).ok_or(StateParseError::Length)?;
        st.pos = u64::from_le_bytes(b.try_into().unwrap());
        at += 8;
        let reserved = bytes.get(at..at + 8).ok_or(StateParseError::Length)?;
        if reserved != [0u8; 8] {
            return Err(StateParseError::Reserved);
        }
        at += 8;
        if at != bytes.len() {
            return Err(StateParseError::Trailing);
        }
        Ok(st)
    }
}

/// What [`State::from_serialized`] needs besides the bytes: the shape the
/// verifier derives from ITS config (never from the artifact).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StateDims {
    pub layer_is_kda: Vec<bool>,
    pub heads: usize,
    pub head_dim: usize,
    pub mla_ckv: usize,
    pub mla_krot: usize,
    /// The DSA indexer key width per MLA position, 0 on a layer without DSA.
    pub mla_idx_k: usize,
    /// The DSA indexer's head count, 0 on a config without the indexer. It fixes the §11 domain of a stored key
    /// (`|k̂| · H · d · 2^30 < 2^63`); a state holding a key outside it is refused.
    pub dsa_index_heads: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StateParseError {
    /// Fewer bytes than the fixed components need.
    Length,
    /// The MLA-cache residual is not a whole number of positions.
    Divisibility,
    /// The eight reserved bytes after the position counter are not zero.
    Reserved,
    /// Bytes left over after the sampler tail.
    Trailing,
    /// A KF19 vector with a non-canonical value or a nonzero pad bit: bytes no store produces.
    NonCanonical,
    /// A stored DSA indexer key outside the §11 domain (`|idx_k| · H · d · 2^30 ≥ 2^63`): the state is VOID, never a
    /// value and never a panic.
    IndexerKeyOutOfDomain,
    /// The state's size leaves `usize`: a size component derived from the caller-supplied dims overflows. Never a panic.
    Size,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_sizes_and_determinism() {
        // 2 KDA layers (2 heads × dim 4) + 1 MLA layer with 3 positions of
        // (c_kv 6 + k_rot 2).
        let mut st = State::new(&[true, false, true], 2, 4);
        if let LayerState::Mla(m) = &mut st.layers[1] {
            for _ in 0..3 {
                m.c_kv.push(vec![1i32; 6]);
                m.k_rot.push(vec![2i32; 2]);
            }
        }
        st.pos = 3;
        let bytes = st.serialize();
        // 8.1: 2 layers × 2×4×4 i32 = 64 × 4 B = 256
        // 8.2: 2 layers × (9 windows × (8 KF19 = 16 B + 3 B exps) = 171 B + 9 bases × 4 B = 36 B) = 414
        // 8.3: 3 × (c_kv 6 KF19 = 12 B + 3 B exps, k_rot 2 KF19 = 4 B + 1 B exps) = 60
        // 8.5: 16
        assert_eq!(bytes.len(), 256 + 414 + 60 + 16);
        // Sampler tail: pos LE + zeros.
        assert_eq!(&bytes[bytes.len() - 16..bytes.len() - 8], &3u64.to_le_bytes());
        assert_eq!(&bytes[bytes.len() - 8..], &[0u8; 8]);
        // Deterministic digest; sensitive to a single state int.
        let d1 = st.digest();
        assert_eq!(d1, st.digest());
        if let LayerState::Kda(k) = &mut st.layers[0] {
            k.s_mut()[0] = 1;
        }
        assert_ne!(st.digest(), d1);
    }

    /// `from_serialized` is the inverse of `serialize` on a state with every
    /// component populated, and a length that is not a whole cache row, a
    /// nonzero reserved tail, and trailing bytes are each refused by name.
    #[test]
    fn from_serialized_round_trips_and_refuses_malformed_bytes() {
        let dims = StateDims { layer_is_kda: vec![true, false, true], heads: 2, head_dim: 4, mla_ckv: 6, mla_krot: 2, mla_idx_k: 0, dsa_index_heads: 0 };
        let mut st = State::new(&dims.layer_is_kda, 2, 4);
        let mut n = 1i32;
        for l in st.layers.iter_mut() {
            match l {
                LayerState::Kda(k) => {
                    for v in k.s_mut().iter_mut() { *v = n; n += 7; }
                    for pos in 0..3 { for proj in 0..3 {
                        for v in k.conv_mut()[proj][pos].vals.iter_mut() { *v = (n % 200) as i32; n += 3; }
                        k.conv_mut()[proj][pos].e = -10 - (pos as i32) - 3 * (proj as i32);
                    } }
                }
                LayerState::Mla(m) => {
                    for p in 0..3 {
                        m.c_kv.push((0..6).map(|j| (p * 10 + j) as i32).collect());
                        m.k_rot.push((0..2).map(|j| -((p * 10 + j) as i32)).collect());
                        m.k_pass.push(vec![]);
                        m.v.push(vec![]);
                    }
                }
            }
        }
        st.pos = 3;
        let bytes = st.serialize();
        let back = State::from_serialized(&bytes, &dims).expect("parse");
        assert_eq!(back.serialize(), bytes, "serialize ∘ from_serialized is the identity");
        assert_eq!(back.pos, 3);
        // One byte short: not a whole cache row.
        assert_eq!(
            State::from_serialized(&bytes[..bytes.len() - 1], &dims).err(),
            Some(StateParseError::Divisibility)
        );
        let mut bad = bytes.clone();
        bad[bytes.len() - 1] = 1;
        assert_eq!(State::from_serialized(&bad, &dims).err(), Some(StateParseError::Reserved));
        let mut longer = bytes.clone();
        longer.extend_from_slice(&[0u8; 8]);
        assert_eq!(State::from_serialized(&longer, &dims).err(), Some(StateParseError::Divisibility));
        assert_eq!(State::from_serialized(&bytes[..10], &dims).err(), Some(StateParseError::Length));
    }

    /// **`idx_k` as KF19**: an `idx_k` with values at x > 0 round-trips; a change in ONE packed exponent
    /// (the mantissa bytes untouched) changes the parsed state — S0d's state-level detector, so a serializer that
    /// dropped the exponents could not pass; and a non-canonical exponent is refused, not read.
    #[test]
    fn idx_k_is_kf19_on_the_wire() {
        let dims = StateDims { layer_is_kda: vec![false], heads: 1, head_dim: 2, mla_ckv: 2, mla_krot: 1, mla_idx_k: 4, dsa_index_heads: 1 };
        let mut st = State::new(&dims.layer_is_kda, 1, 2);
        if let LayerState::Mla(m) = &mut st.layers[0] {
            for p in 0..2i32 {
                m.c_kv.push(vec![p, -p]);
                m.k_rot.push(vec![7]);
                // 65534 = (32767, x 1); 40000 = (20000, x 1); -98304 = (-24576, x 2); 5 = (5, x 0)
                m.idx_k.push(vec![65_534, 40_000 + 2 * p, -98_304, 5]);
                m.k_pass.push(vec![]);
                m.v.push(vec![]);
            }
        }
        st.pos = 2;
        let bytes = st.serialize();
        let back = State::from_serialized(&bytes, &dims).expect("parse");
        assert_eq!(back.serialize(), bytes, "serialize ∘ from_serialized is the identity with KF19 idx_k");
        let LayerState::Mla(mb) = &back.layers[0] else { panic!("MLA") };
        assert_eq!(mb.idx_k[1], vec![65_534, 40_002, -98_304, 5]);
        // Position 0's idx_k starts after c_kv and k_rot — each a KF19 vector, so the offset is DERIVED from the
        // format — and its exponent byte follows its 4 mantissas.
        let kf = |n: usize| 2 * n + (3 * n).div_ceil(8);
        let exp0 = kf(2) + kf(1) + 2 * 4;
        assert_eq!(bytes[exp0] & 0b111, 1, "value 0 (65534) carries x = 1 in the packed bytes");
        let mut flip = bytes.clone();
        flip[exp0] = (flip[exp0] & !0b111) | 0b010; // x 1 -> 2: (32767, 2) is canonical, a DIFFERENT value
        let other = State::from_serialized(&flip, &dims).expect("a canonical exponent parses");
        let LayerState::Mla(mo) = &other.layers[0] else { panic!("MLA") };
        assert_eq!(mo.idx_k[0][0], 32_767 << 2, "an exponent-only change reaches the value");
        let mut nc = bytes.clone();
        nc[exp0 + 1] |= 0b1000_0000; // a pad bit (4 values = 12 bits: the top 4 bits of byte 2 are pad)
        assert_eq!(State::from_serialized(&nc, &dims).err(), Some(StateParseError::NonCanonical));
    }

    /// The §11 domain at the STATE boundary: a committed state whose `idx_k` is at 2^21 is VOID by
    /// a typed refusal — never read, never a panic; a small key parses.
    #[test]
    fn an_indexer_key_outside_the_domain_is_a_void_state() {
        let dims = StateDims {
            layer_is_kda: vec![false],
            heads: 1,
            head_dim: 1,
            mla_ckv: 2,
            mla_krot: 1,
            mla_idx_k: 128,
            dsa_index_heads: 32,
        };
        let mut st = State::new(&dims.layer_is_kda, 1, 1);
        if let LayerState::Mla(m) = &mut st.layers[0] {
            m.c_kv.push(vec![0, 0]);
            m.k_rot.push(vec![0]);
            m.idx_k.push(vec![1 << 21; 128]);
            m.k_pass.push(vec![]);
            m.v.push(vec![]);
        }
        st.pos = 1;
        let bytes = st.serialize();
        assert_eq!(State::from_serialized(&bytes, &dims).err(), Some(StateParseError::IndexerKeyOutOfDomain));
        if let LayerState::Mla(m) = &mut st.layers[0] {
            m.idx_k[0] = vec![1 << 16; 128];
        }
        let bytes = st.serialize();
        assert!(State::from_serialized(&bytes, &dims).is_ok(), "an in-domain key parses");
    }

    #[test]
    fn conv_window_rotation() {
        let mut k = KdaLayerState::new(1, 2);
        for i in 1..=4 {
            k.push_conv(0, Af1 { vals: vec![i as i32, 0], e: -12 });
        }
        // Window holds positions 2, 3, 4 (oldest first).
        assert_eq!(k.conv()[0][0].vals[0], 2);
        assert_eq!(k.conv()[0][1].vals[0], 3);
        assert_eq!(k.conv()[0][2].vals[0], 4);
    }
}

/// Conformance family 5: `spec/state_vectors.json`, made by an independent
/// serializer written from the spec's text (§2.5, §8.2), is reproduced byte for byte by
/// `kf19_serialize_into` / `kf19_parse` and `State::serialize`; `State::from_serialized` round-trips every state and
/// refuses every mutation (asserted as `is_err()`: the spec defines what is invalid, not the error names).
#[cfg(test)]
mod state_conformance_tests {
    use super::*;
    use serde_json::Value;

    fn ints(v: &Value) -> Vec<i32> {
        v.as_array().expect("array").iter().map(|x| i32::try_from(x.as_i64().expect("int")).expect("i32")).collect()
    }
    fn rows(v: &Value) -> Vec<Vec<i32>> {
        v.as_array().expect("rows").iter().map(ints).collect()
    }
    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex")).collect()
    }
    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// **The length rule is the serializer's own** (a start-state reader bounds the file by it):
    /// for every shape, `state_bytes_len` equals the bytes `serialize` writes.
    #[test]
    fn state_bytes_len_is_the_serialized_length() {
        let dims = StateDims { layer_is_kda: vec![true, false], heads: 2, head_dim: 4, mla_ckv: 3, mla_krot: 2, mla_idx_k: 2, dsa_index_heads: 1 << 20 };
        let mut st = State::new(&dims.layer_is_kda, dims.heads, dims.head_dim);
        if let LayerState::Mla(m) = &mut st.layers[1] {
            for _ in 0..3 {
                m.c_kv.push(vec![1; 3]);
                m.k_rot.push(vec![2; 2]);
                m.idx_k.push(vec![1; 2]);
            }
        }
        st.pos = 3;
        assert_eq!(st.serialize().len() as u64, state_bytes_len(&dims, 3).expect("a length"), "KDA + DSA MLA at 3");
        let plain = StateDims { mla_idx_k: 0, dsa_index_heads: 0, ..dims.clone() };
        let mut p = State::new(&plain.layer_is_kda, plain.heads, plain.head_dim);
        if let LayerState::Mla(m) = &mut p.layers[1] {
            for _ in 0..2 {
                m.c_kv.push(vec![1; 3]);
                m.k_rot.push(vec![2; 2]);
            }
        }
        p.pos = 2;
        assert_eq!(p.serialize().len() as u64, state_bytes_len(&plain, 2).expect("a length"), "plain MLA at 2");
        let kda = StateDims { layer_is_kda: vec![true], mla_ckv: 0, mla_krot: 0, mla_idx_k: 0, dsa_index_heads: 0, ..dims.clone() };
        let mut k = State::new(&kda.layer_is_kda, kda.heads, kda.head_dim);
        k.pos = 1 << 20;
        assert_eq!(k.serialize().len() as u64, state_bytes_len(&kda, 1 << 20).expect("a length"), "no MLA layer: fixed");
    }

    /// **A shape whose size leaves `usize` is a typed refusal, never a panic.** `state_bytes_len`
    /// returns `None`, `from_serialized` `StateParseError::Size`, for a one-layer MLA shape with `mla_ckv = usize::MAX`;
    /// the fixture-shaped control is exact.
    #[test]
    fn a_shape_past_the_size_rule_is_a_typed_refusal_never_a_panic() {
        let dims = StateDims { layer_is_kda: vec![false], heads: 1, head_dim: 1, mla_ckv: usize::MAX, mla_krot: 1, mla_idx_k: 0, dsa_index_heads: 0 };
        assert_eq!(state_bytes_len(&dims, 1), None, "the size leaves usize: None, not a panic");
        match State::from_serialized(&[0u8; 16], &dims) {
            Err(StateParseError::Size) => {}
            other => panic!("the shape: a typed Size refusal, got {other:?}"),
        }
    }

    #[test]
    fn state_bytes_match_the_independent_serializer() {        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../spec/state_vectors.json");
        let v: Value = serde_json::from_str(&std::fs::read_to_string(p).expect("spec/state_vectors.json")).expect("json");
        let mut counts = [0usize; 4];
        for r in v["kf19"].as_array().expect("kf19") {
            let mut out = Vec::new();
            crate::ops::kf19_serialize_into(&ints(&r["wide"]), &mut out);
            assert_eq!(hex(&out), r["hex"].as_str().unwrap(), "kf19_serialize_into {:?}", r["wide"]);
            counts[0] += 1;
        }
        for r in v["parse"].as_array().expect("parse") {
            let n = r["n"].as_u64().unwrap() as usize;
            let got = crate::ops::kf19_parse(&unhex(r["hex"].as_str().unwrap()), n).ok().map(|(w, _)| w);
            let want = if r["wide"].is_null() { None } else { Some(ints(&r["wide"])) };
            assert_eq!(got, want, "kf19_parse n {n} hex {}", r["hex"]);
            counts[1] += 1;
        }
        for st in v["states"].as_array().expect("states") {
            let kinds: Vec<bool> = st["layer_is_kda"].as_array().unwrap().iter().map(|b| b.as_bool().unwrap()).collect();
            let (heads, head_dim) = (st["heads"].as_u64().unwrap() as usize, st["head_dim"].as_u64().unwrap() as usize);
            let dims = StateDims {
                layer_is_kda: kinds.clone(),
                heads,
                head_dim,
                mla_ckv: st["mla_ckv"].as_u64().unwrap() as usize,
                mla_krot: st["mla_krot"].as_u64().unwrap() as usize,
                mla_idx_k: st["mla_idx_k"].as_u64().unwrap() as usize,
                dsa_index_heads: if st["mla_idx_k"].as_u64().unwrap() > 0 { 1 } else { 0 },
            };
            let (mut kda, mut mla) = (st["kda"].as_array().unwrap().iter(), st["mla"].as_array().unwrap().iter());
            let layers = kinds
                .iter()
                .map(|&is_kda| {
                    if is_kda {
                        let l = kda.next().expect("a KDA record");
                        let mut k = KdaLayerState::new(heads, head_dim);
                        *k.s_mut() = ints(&l["s"]);
                        for proj in 0..3 {
                            for pos in 0..3 {
                                let w = &l["conv"][proj][pos];
                                k.conv_mut()[proj][pos] = Af1 { vals: ints(&w["vals"]), e: w["e"].as_i64().unwrap() as i32 };
                            }
                        }
                        LayerState::Kda(k)
                    } else {
                        let l = mla.next().expect("an MLA record");
                        LayerState::Mla(MlaLayerState {
                            c_kv: rows(&l["c_kv"]),
                            k_rot: rows(&l["k_rot"]),
                            idx_k: rows(&l["idx_k"]),
                            ..Default::default()
                        })
                    }
                })
                .collect();
            let state = State { layers, pos: st["pos"].as_u64().expect("u64 counter") };
            let bytes = state.serialize();
            assert_eq!(hex(&bytes), st["hex"].as_str().unwrap(), "State::serialize, dims {dims:?}");
            let back = State::from_serialized(&bytes, &dims).expect("from_serialized of a valid S_t");
            assert_eq!(back.serialize(), bytes, "the round trip, dims {dims:?}");
            for bad in st["bad"].as_array().unwrap() {
                assert!(State::from_serialized(&unhex(bad.as_str().unwrap()), &dims).is_err(), "a mutation accepted, dims {dims:?}");
                counts[3] += 1;
            }
            counts[2] += 1;
        }
        assert!(counts[0] >= 200 && counts[1] >= 300 && counts[2] >= 60 && counts[3] >= 200, "short vector file: {counts:?}");
    }
}

#[cfg(test)]
mod g5b0_on_device {
    //! While a device holds a KDA layer's state, the host copy is
    //! stale, and both accessors must refuse it. Seeded by removing either assert (the test must then fail).
    use super::KdaLayerState;

    #[test]
    #[should_panic(expected = "the state is on the device")]
    fn reading_a_device_held_state_panics() {
        let mut k = KdaLayerState::new(2, 4);
        k.set_on_device(true);
        let _ = k.s();
    }

    #[test]
    #[should_panic(expected = "the state is on the device")]
    fn writing_a_device_held_state_panics() {
        let mut k = KdaLayerState::new(2, 4);
        k.set_on_device(true);
        k.s_mut()[0] = 1;
    }

    #[test]
    fn a_host_held_state_is_readable_and_writable() {
        let mut k = KdaLayerState::new(2, 4);
        k.s_mut()[3] = 7;
        assert_eq!(k.s()[3], 7);
        k.set_on_device(true);
        k.set_on_device(false);
        assert_eq!(k.s()[3], 7, "bringing the state back does not touch the host copy");
    }
}

#[cfg(test)]
mod g6a6_conv_on_device {
    //! While a device holds a KDA layer's conv windows, the host copy is stale, and the accessors, the
    //! push and the serialization must refuse it. The two flags are independent: the heads-only path holds the recurrence
    //! state on the device while the host steps the windows. Seeded by removing either assert (the test must then fail).
    use super::KdaLayerState;
    use crate::ops::Af1;

    fn cur(v: i32) -> Af1 {
        Af1 { vals: vec![v; 8], e: -13 }
    }

    #[test]
    #[should_panic(expected = "the conv windows are on the device")]
    fn reading_device_held_windows_panics() {
        let mut k = KdaLayerState::new(2, 4);
        k.set_conv_on_device(true);
        let _ = &k.conv()[0][0];
    }

    #[test]
    #[should_panic(expected = "the conv windows are on the device")]
    fn pushing_into_device_held_windows_panics() {
        let mut k = KdaLayerState::new(2, 4);
        k.set_conv_on_device(true);
        k.push_conv(1, cur(5));
    }

    #[test]
    #[should_panic(expected = "the conv windows are on the device")]
    fn serializing_device_held_windows_panics() {
        let mut k = KdaLayerState::new(2, 4);
        k.set_conv_on_device(true);
        k.serialize_conv_into(&mut Vec::new());
    }

    #[test]
    fn the_two_flags_are_independent() {
        let mut k = KdaLayerState::new(2, 4);
        k.set_on_device(true);
        k.push_conv(2, cur(9));
        assert_eq!(k.conv()[2][2].vals[0], 9, "the device path: S on the device, the windows stepped on the host");
        k.set_on_device(false);
        k.set_conv_on_device(true);
        k.s_mut()[0] = 3;
        assert_eq!(k.s()[0], 3, "the windows on the device, S on the host");
        k.set_conv_on_device(false);
        assert_eq!(k.conv()[2][2].vals[0], 9, "bringing the windows back does not touch the host copy");
    }
}
