//! **What a rule reads** (spec §8.7): which trace values each half of a layer takes as inputs, and one layer's state
//! as the values of its leaves, the form a rule's evidence carries it in.

use crate::state_tree::mla_leaf_elems;
use kanonic_load::config::LayerKind;
use kanonic_machine::model::Model;
use kanonic_machine::ops::Af1;
use kanonic_machine::state::{KdaLayerState, LayerState, MlaLayerState, State};

/// The windows of one KDA layer: 3 positions × 3 projections, in the state tree's leaf order (position outer).
const CONV_LEAVES: usize = 9;

/// One layer's state at a trench's start, as the values of its leaves.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LayerPre {
    /// A KDA layer: each head's `S` slice, then the nine windows `(values, base)` in leaf order.
    Kda { s: Vec<Vec<i32>>, conv: Vec<(Vec<i32>, i32)> },
    /// An MLA layer: each cached position's `c_kv ‖ k_rot ‖ idx_k`.
    Mla { rows: Vec<Vec<i32>> },
}

/// The kind of layer `l`, with its ordinal among the layers of its kind.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Slot {
    /// The `k`-th KDA layer.
    Kda(usize),
    /// The `m`-th MLA layer.
    Mla(usize),
}

fn slot(model: &Model, l: usize) -> Slot {
    let cfg = &model.cfg;
    let before = (0..l).filter(|&j| cfg.layer_kind(j) == LayerKind::Kda).count();
    match cfg.layer_kind(l) {
        LayerKind::Kda => Slot::Kda(before),
        LayerKind::Mla => Slot::Mla(l - before),
    }
}

/// The block starts below `l` whose incoming residuals a layer at `l` (or the head, at `l = L`) reads as snapshots.
fn snapshot_stages(block: usize, l: usize) -> Vec<usize> {
    (0..l).filter(|s| s % block == 0).collect()
}

/// Layer `l`'s attention half's trace inputs at its own pass, as `out` indices (`out[0]` the embedding, `out[s]` layer
/// `s − 1`'s output): `v_l`, then the snapshots at the block starts before `l`. The referee's own selection, which the
/// layout's checker reads (`crate::layout::Shape::check`).
pub(crate) fn attn_input_stages(block: usize, l: usize) -> Vec<usize> {
    std::iter::once(l).chain(snapshot_stages(block, l)).collect()
}

/// Layer `l`'s FFN half's snapshot inputs at its own pass (besides its `m_l`): the block starts at or before `l`.
pub(crate) fn ffn_snapshot_stages(block: usize, l: usize) -> Vec<usize> {
    snapshot_stages(block, l + 1)
}

/// Does the referee's model hold the tensor `name`?
pub(crate) fn holds(model: &Model, name: &str) -> bool {
    model.weights.tensors.contains_key(name)
}

/// Does `model` hold embedding row `token`: the whole table, or that row ([`kanonic_load::weights::EmbedRows`])?
pub(crate) fn holds_embedding_row(model: &Model, token: usize) -> bool {
    holds(model, kanonic_load::weights::EMBED_TOKENS) || model.weights.embed_rows.as_ref().is_some_and(|r| r.rows.contains_key(&token))
}


/// Layer `l`'s state at position `pos` from its leaf values, shape-checked against the referee's config. Its root is
/// the caller's to check, by the path that authenticates it.
pub(crate) fn layer_from_pre(model: &Model, l: usize, pre: &LayerPre, pos: u64) -> Result<LayerState, &'static str> {
    let cfg = &model.cfg;
    let (heads, hd) = (cfg.linear_attn.num_heads, cfg.linear_attn.head_dim);
    let ls = match (slot(model, l), pre) {
        (Slot::Kda(_), LayerPre::Kda { s, conv }) => {
            if s.len() != heads || s.iter().any(|h| h.len() != hd * hd) || conv.len() != CONV_LEAVES {
                return Err("KDA leaf shapes");
            }
            // The AF1 domain (spec §2.5, §11): every window is an AF1 store, whose base is in [−47, 17]. A base outside it
            // is no value any run writes: void, before the convolution's grid, spread and product arithmetic sees it.
            if conv.iter().any(|(_, e)| !kanonic_machine::ops::is_af1_base_in_domain(*e)) {
                return Err("a convolution window's base is outside the AF1 range [−47, 17]");
            }
            let mut k = KdaLayerState::new(heads, hd);
            *k.s_mut() = s.concat();
            for pos_ in 0..3 {
                for proj in 0..3 {
                    let (vals, e) = &conv[pos_ * 3 + proj];
                    if vals.len() != heads * hd {
                        return Err("conv leaf width");
                    }
                    k.conv_mut()[proj][pos_] = Af1 { vals: vals.clone(), e: *e };
                }
            }
            LayerState::Kda(k)
        }
        (Slot::Mla(_), LayerPre::Mla { rows }) => {
            let (ckv, krot) = (cfg.kv_lora_rank, cfg.qk_rope_head_dim);
            let idxk = if cfg.is_dsa(l) { cfg.dsa.as_ref().map_or(0, |d| d.index_head_dim) } else { 0 };
            if rows.len() as u64 != pos || rows.iter().any(|r| r.len() != ckv + krot + idxk) {
                return Err("MLA rows");
            }
            // The §11 domain: a pre-state holding a stored key outside `|k̂| · H · d · 2^30 < 2^63` is
            // VOID, before any score is computed. The state parser refuses the same keys in a committed state.
            if idxk > 0 {
                let heads = cfg.dsa.as_ref().map_or(0, |d| d.index_num_heads);
                if rows.iter().any(|r| {
                    r[ckv + krot..].iter().any(|&v| !kanonic_machine::ops::dsa_key_in_domain(v as i64, heads, idxk))
                }) {
                    return Err("the indexer key is outside the §11 domain");
                }
            }
            let n = rows.len();
            LayerState::Mla(MlaLayerState {
                c_kv: rows.iter().map(|r| r[..ckv].to_vec()).collect(),
                k_rot: rows.iter().map(|r| r[ckv..ckv + krot].to_vec()).collect(),
                idx_k: if idxk > 0 { rows.iter().map(|r| r[ckv + krot..].to_vec()).collect() } else { Vec::new() },
                k_pass: vec![Vec::new(); n],
                v: vec![Vec::new(); n],
                sel: Vec::new(),
                mirror: Default::default(),
                idx_mirror: Default::default(),
                lazy_kv: false,
            })
        }
        _ => return Err("the pre-state is of another layer kind"),
    };
    Ok(ls)
}

/// Layer `l`'s state as leaf values: each KDA head's `S` and the nine windows, or each MLA row.
pub(crate) fn layer_pre_of(st: &State, l: usize) -> LayerPre {
    match &st.layers[l] {
        LayerState::Kda(k) => LayerPre::Kda {
            s: (0..k.heads).map(|h| k.s()[h * k.head_dim * k.head_dim..(h + 1) * k.head_dim * k.head_dim].to_vec()).collect(),
            conv: (0..3).flat_map(|pos| (0..3).map(move |proj| (pos, proj))).map(|(pos, proj)| (k.conv()[proj][pos].vals.clone(), k.conv()[proj][pos].e)).collect(),
        },
        LayerState::Mla(m) => LayerPre::Mla {
            rows: (0..m.c_kv.len()).map(|p| mla_leaf_elems(m, p).iter().map(|&e| crate::state_tree::dec_i32(e)).collect()).collect(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The §11 domain at the REFEREE's pre-state: a pre-state holding a stored key outside the
    /// bound is refused before any score (the caller maps it to a VOID); an in-domain key is accepted.
    #[test]
    fn a_pre_state_key_outside_the_domain_is_refused() {
        let model = crate::honest::load_model_rooted();
        let l = (0..model.cfg.num_hidden_layers).find(|&l| model.cfg.is_dsa(l)).expect("a DSA layer");
        let cfg = &model.cfg;
        let d = cfg.dsa.as_ref().expect("DSA").index_head_dim;
        let at = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let mut row = vec![0i32; at + d];
        row[at] = 1 << 30;
        assert_eq!(
            layer_from_pre(&model, l, &LayerPre::Mla { rows: vec![row.clone()] }, 1).err(),
            Some("the indexer key is outside the §11 domain")
        );
        row[at] = 1 << 16;
        assert!(layer_from_pre(&model, l, &LayerPre::Mla { rows: vec![row] }, 1).is_ok(), "an in-domain key is accepted");
    }
}
