//! **The bytes of the game's moves** (spec §8.7). A chain carries bytes, and here NO move states a length: every size
//! is the referee's own derivation from public data, so there is no count for a party to lie in.
//!
//! - **A reveal** is the digests of the pointed node's branches, 32 bytes each, in order.
//! - **The evidence** is, in this order:
//!   1. for each input the rule reads, in the rule's order ([`crate::adjudicate::needed_inputs`]): the vector, each
//!      value an i64 little-endian (the trace leaf's own preimage, spec §8.3), then its path's siblings, 32 bytes each
//!      ([`crate::layout::Shape::siblings_needed`] of them);
//!   2. for a rule that reads state: the layer's leaves' VALUE bytes in leaf order (spec §8.3: a KDA layer's heads,
//!      then its nine windows; an MLA layer's rows, one per position), then the siblings of the layer root's path.
//!
//! [`EvidenceLayout`] is that derivation, [`EvidenceLayout::len`] the exact byte length. [`decode_evidence`] is given a
//! string of exactly that length ([`crate::game::Game::submit_bytes`] refuses any other before it parses, hashes or
//! reserves anything), and parses each state leaf by the canonical parsers, which give each byte string one reading.

use crate::adjudicate::{Evidence, InputLeaf, Invalid, PreState};
use crate::stage::LayerPre;
use crate::layout::Node;
use crate::state_tree::{conv_window_value, enc_i32, kda_head_value, mla_entry_value};
use kanonic_load::config::{K3Config, LayerKind};
use kanonic_machine::ops::{kf19_parse, kf19_vec_bytes};
use kanonic_tree::rules::Digest;

/// A digest's bytes on the wire.
pub const DIGEST_BYTES: usize = 32;

/// The nine conv windows of a KDA layer (three positions of q, k and v).
const WINDOWS: usize = 9;

/// The widths of an MLA row's parts at layer `l`: `c_kv`, `k_rot`, and `idx_k` (0 off a DSA layer).
fn mla_widths(cfg: &K3Config, l: usize) -> (usize, usize, usize) {
    let idxk = if cfg.is_dsa(l) { cfg.dsa.as_ref().map_or(0, |d| d.index_head_dim) } else { 0 };
    (cfg.kv_lora_rank, cfg.qk_rope_head_dim, idxk)
}

/// Layer `l`'s state leaves at a state of `position` tokens, as `(how many, bytes each)` groups in leaf order: a KDA
/// layer's heads (`[dk][dv]` i32) and its nine windows (a KF19 vector and its base as i32); an MLA layer's rows (its
/// parts, each a KF19 vector), one per position.
///
/// `None` when a size leaves u64: every product is checked, so no shape wraps to a small length.
pub fn pre_leaves(cfg: &K3Config, l: usize, position: u64) -> Option<Vec<(u64, u64)>> {
    let b = |n: usize| kanonic_machine::ops::kf19_vec_bytes_checked(n).and_then(|v| u64::try_from(v).ok());
    Some(match cfg.layer_kind(l) {
        LayerKind::Kda => {
            let (heads, hd) = (cfg.linear_attn.num_heads as u64, cfg.linear_attn.head_dim as u64);
            let width = usize::try_from(heads.checked_mul(hd)?).ok()?;
            vec![(heads, hd.checked_mul(hd)?.checked_mul(4)?), (WINDOWS as u64, b(width)?.checked_add(4)?)]
        }
        LayerKind::Mla => {
            let (ckv, krot, idxk) = mla_widths(cfg, l);
            vec![(position, b(ckv)?.checked_add(b(krot)?)?.checked_add(b(idxk)?)?)]
        }
    })
}

/// What the awaited evidence is made of, in order: the referee's derivation ([`crate::game::Game::evidence_layout`]).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EvidenceLayout {
    /// Each input the rule reads, in its order, with its path's sibling count.
    pub inputs: Vec<(Node, usize)>,
    /// The width of every input vector: the referee's `hidden_size`.
    pub width: usize,
    /// For a rule that reads state: the layer, the position of the state at the trench's start, and the sibling count
    /// of the layer root's path.
    pub pre: Option<(usize, u64, usize)>,
}

impl EvidenceLayout {
    /// The evidence's exact byte length; `None` if it does not fit a u64 (no real shape comes near).
    pub fn len(&self, cfg: &K3Config) -> Option<u64> {
        let mut n = 0u64;
        let digests = |siblings: usize| (DIGEST_BYTES as u64).checked_mul(siblings as u64);
        for &(_, siblings) in &self.inputs {
            n = n.checked_add((self.width as u64).checked_mul(8)?)?.checked_add(digests(siblings)?)?;
        }
        if let Some((l, position, siblings)) = self.pre {
            for (count, bytes) in pre_leaves(cfg, l, position)? {
                n = n.checked_add(count.checked_mul(bytes)?)?;
            }
            n = n.checked_add(digests(siblings)?)?;
        }
        Some(n)
    }

    /// Whether no byte is expected (a rule that reads only public data: the embedding, the position).
    pub fn is_empty(&self) -> bool {
        self.inputs.is_empty() && self.pre.is_none()
    }
}

fn put_digests(out: &mut Vec<u8>, digests: &[Digest]) {
    for d in digests {
        out.extend_from_slice(d);
    }
}

/// A reveal's bytes: the digests, in order.
pub fn encode_reveal(digests: &[Digest]) -> Vec<u8> {
    let mut out = Vec::with_capacity(DIGEST_BYTES * digests.len());
    put_digests(&mut out, digests);
    out
}

/// The digests of a reveal of exactly `count` of them; `None` for any other length.
pub fn decode_reveal(bytes: &[u8], count: usize) -> Option<Vec<Digest>> {
    (bytes.len() == DIGEST_BYTES * count).then(|| bytes.chunks_exact(DIGEST_BYTES).map(|c| c.try_into().expect("32 bytes")).collect())
}

/// A layer's pre-state as its leaves' value bytes, in leaf order; `None` if a value is not canonical (a party's own
/// state always is).
fn encode_pre(cfg: &K3Config, pre: &LayerPre, out: &mut Vec<u8>) -> Option<()> {
    let elems = |vals: &[i32]| -> Vec<u64> { vals.iter().map(|&v| enc_i32(v)).collect() };
    match pre {
        LayerPre::Kda { s, conv } => {
            for head in s {
                out.extend_from_slice(&kda_head_value(&elems(head))?);
            }
            for (vals, base) in conv {
                let mut e = elems(vals);
                e.push(enc_i32(*base));
                out.extend_from_slice(&conv_window_value(&e)?);
            }
        }
        LayerPre::Mla { rows } => {
            for row in rows {
                out.extend_from_slice(&mla_entry_value(&elems(row), cfg.kv_lora_rank, cfg.qk_rope_head_dim)?);
            }
        }
    }
    Some(())
}

/// **The evidence's bytes**, as a party sends them; `None` if its pre-state holds a value that is not canonical.
pub fn encode_evidence(cfg: &K3Config, evidence: &Evidence) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    for input in &evidence.inputs {
        for v in &input.values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        put_digests(&mut out, &input.siblings);
    }
    if let Some(pre) = &evidence.pre {
        encode_pre(cfg, &pre.layer, &mut out)?;
        put_digests(&mut out, &pre.siblings);
    }
    Some(out)
}

/// A cursor over a byte string whose length was checked against the layout: every read is in range.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let s = &self.bytes[self.at..self.at + n];
        self.at += n;
        s
    }

    fn digests(&mut self, n: usize) -> Vec<Digest> {
        (0..n).map(|_| self.take(DIGEST_BYTES).try_into().expect("32 bytes")).collect()
    }

    fn i32s(&mut self, n: usize) -> Vec<i32> {
        self.take(4 * n).chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().expect("four bytes"))).collect()
    }

    /// A KF19 vector of `n` values, by the canonical parser: a nonzero pad bit or a non-canonical pair is refused.
    fn kf19(&mut self, n: usize) -> Option<Vec<i32>> {
        let (vals, used) = kf19_parse(self.take(kf19_vec_bytes(n)), n).ok()?;
        (used == kf19_vec_bytes(n)).then_some(vals)
    }
}

/// Layer `l`'s pre-state from its leaves' value bytes; `None` if a leaf is not canonical.
fn decode_pre(cfg: &K3Config, l: usize, position: u64, r: &mut Reader<'_>) -> Option<LayerPre> {
    Some(match cfg.layer_kind(l) {
        LayerKind::Kda => {
            let (heads, hd) = (cfg.linear_attn.num_heads, cfg.linear_attn.head_dim);
            let s = (0..heads).map(|_| r.i32s(hd * hd)).collect();
            let mut conv = Vec::with_capacity(WINDOWS);
            for _ in 0..WINDOWS {
                let vals = r.kf19(heads * hd)?;
                conv.push((vals, r.i32s(1)[0]));
            }
            LayerPre::Kda { s, conv }
        }
        LayerKind::Mla => {
            let (ckv, krot, idxk) = mla_widths(cfg, l);
            let mut rows = Vec::new();
            for _ in 0..position {
                let mut row = r.kf19(ckv)?;
                row.extend(r.kf19(krot)?);
                row.extend(r.kf19(idxk)?);
                rows.push(row);
            }
            LayerPre::Mla { rows }
        }
    })
}

/// **The evidence from its bytes**, under the referee's `layout`. `bytes` must be exactly `layout.len(cfg)` long (the
/// caller's check, made first); a state leaf that is not canonical is `Invalid::PreState`.
pub fn decode_evidence(cfg: &K3Config, layout: &EvidenceLayout, bytes: &[u8]) -> Result<Evidence, Invalid> {
    if layout.len(cfg) != Some(bytes.len() as u64) {
        return Err(Invalid::Inputs("length"));
    }
    let mut r = Reader { bytes, at: 0 };
    let inputs = layout
        .inputs
        .iter()
        .map(|&(_, siblings)| {
            let values = r.take(8 * layout.width).chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().expect("eight bytes"))).collect();
            InputLeaf { values, siblings: r.digests(siblings) }
        })
        .collect();
    let pre = match layout.pre {
        Some((l, position, siblings)) => {
            let layer = decode_pre(cfg, l, position, &mut r).ok_or(Invalid::PreState("not canonical"))?;
            Some(PreState { layer, siblings: r.digests(siblings) })
        }
        None => None,
    };
    debug_assert_eq!(r.at, bytes.len(), "the layout's length is the bytes read");
    Ok(Evidence { inputs, pre })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adjudicate::{head_inputs, needed_inputs};
    use crate::layout::{Rule, Shape, MAX_REVEAL};
    use std::collections::HashMap;

    /// What a descent to `target` makes known, by the layout alone: the root, and every branch revealed on the way (the
    /// digests do not matter to a count).
    fn known_after(shape: &Shape, target: Node) -> (HashMap<Node, Digest>, u32, usize) {
        let chain = shape.chain(target);
        let mut known: HashMap<Node, Digest> = [(Node::Ops, [0; 32])].into();
        let (mut cur, mut reveals, mut widest) = (Node::Ops, 0u32, 0usize);
        while cur != target {
            let branches = shape.branches(cur);
            widest = widest.max(branches.len());
            known.extend(branches.iter().map(|&n| (n, [0; 32])));
            cur = *branches.iter().find(|n| chain.contains(n)).expect("the target's path runs through one of the branches");
            reveals += 1;
        }
        (known, reveals, widest)
    }

    /// **The evidence's derived length is checked arithmetic through every product.** A layout whose
    /// size leaves u64 is `None` (the `Length` void), never a wrapped small number: an input of `2^61` values (its 8-byte
    /// values leave u64), an input with `2^59` siblings, and a state pre-leaf at a position of `u64::MAX` rows. The
    /// fixture's real layouts have a length.
    #[test]
    fn a_layout_whose_size_leaves_u64_has_no_length() {
        let cfg = kanonic_load::config::K3Config::from_json(&kanonic_fixture_config()).expect("a config");
        let mla = (0..cfg.num_hidden_layers).find(|&l| cfg.layer_kind(l) == LayerKind::Mla).expect("an MLA layer");
        let input = |width: usize, siblings: usize| EvidenceLayout { inputs: vec![(Node::V0(0), siblings)], width, pre: None };
        assert_eq!(input(1 << 61, 0).len(&cfg), None, "2^61 values");
        assert_eq!(input(8, 1 << 59).len(&cfg), None, "2^59 siblings");
        assert_eq!(EvidenceLayout { inputs: vec![], width: 8, pre: Some((mla, u64::MAX, 0)) }.len(&cfg), None, "u64::MAX cached rows");
        assert_eq!(pre_leaves(&cfg, mla, u64::MAX).map(|v| v.len()), Some(1), "the rows' count itself is a u64: the PRODUCT is what overflows");
        assert_eq!(input(8, 3).len(&cfg), Some(64 + 96), "an ordinary layout");
    }

    fn kanonic_fixture_config() -> serde_json::Value {
        let raw = std::fs::read_to_string(crate::honest::ensure_fixture().join("config.json")).expect("the fixture's config");
        serde_json::from_str(&raw).expect("json")
    }

    /// The sizes at K3.1 Pro's shape (a trench of 1024 passes, 93 layers, block 12, hidden 7168; a KDA layer of
    /// 96 heads of 128; an MLA row of 512, 64 and 128 values), from the layout alone.
    #[test]
    fn the_move_sizes_at_k31_shape() {
        let shape = Shape { passes: 1024, layers: 93, block: 12 };
        let (width, none) = (7168usize, HashMap::new());
        let bytes_of = |inputs: &[Node], known: &HashMap<Node, Digest>| -> (u64, u64) {
            let siblings: usize = inputs.iter().map(|&n| shape.siblings_needed(n, known, &none).expect("an input of the tree")).sum();
            ((8 * width * inputs.len()) as u64, (DIGEST_BYTES * siblings) as u64)
        };
        // A posted token at the trench's last drawing pass, its root agreeing: only the root is known.
        let root_only: HashMap<Node, Digest> = [(Node::Ops, [0; 32])].into();
        let head = head_inputs(&shape, 1022);
        let (values, paths) = bytes_of(&head, &root_only);
        assert_eq!((head.len(), values), (9, 516_096), "the head reads nine vectors: 516,096 bytes of values");
        eprintln!("a token: {values} B of values, {paths} B of paths");
        // The attention rule of the last layer at the trench's last pass, after the descent to it.
        let target = Node::Mid(1023, 92);
        let (known, reveals, widest) = known_after(&shape, target);
        assert_eq!((reveals, widest <= MAX_REVEAL), (5, true), "five reveals, each of at most 16 digests (512 bytes)");
        let attn = needed_inputs(&shape, Rule::LayerAttn { q: 1023, l: 92 });
        let (values, paths) = bytes_of(&attn, &known);
        assert_eq!((attn.len(), values), (9 * 1024, 528_482_304), "nine vectors per pass over 1024 passes: 528.5 MB of values");
        let kda_state = 96 * 4 * 128 * 128 + 9 * (kf19_vec_bytes(96 * 128) as u64 + 4);
        assert_eq!(kda_state, 6_554_148, "a KDA layer's start state");
        assert!(paths < values / 50, "the paths are a small part: {paths} B");
        eprintln!("the last layer's attention at the last pass: {values} B of values, {paths} B of paths, {kda_state} B of a KDA layer's state; {reveals} reveals of at most {} B", DIGEST_BYTES * widest);
        // An MLA row: c_kv, k_rot and idx_k, each a KF19 vector.
        let row = (kf19_vec_bytes(512) + kf19_vec_bytes(64) + kf19_vec_bytes(128)) as u64;
        assert_eq!(row, 1_672, "an MLA row's leaf");
        eprintln!("an MLA row: {row} B; a layer's cache at one million rows: {} B", row * 1_000_000);
    }
}
