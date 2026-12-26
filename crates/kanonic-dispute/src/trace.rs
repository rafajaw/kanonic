//! The trace root (spec §8.3): a commitment to what passes BETWEEN layers in one transition.
//!
//! A transition's dataflow between layers is `L + 1` vectors on the P grid: `v_0`, the embedding residual (layer 0's
//! input), and `v_{l+1}`, layer `l`'s output. Every AttnRes snapshot is one of them (the incoming residual of a block's
//! first layer), so layer `l` is a function of `v_l`, the snapshots `v_s` for block starts `s < l`, and its own state;
//! the head is a function of `v_L` and the snapshots for `s < L`. Committing the vectors therefore lets a verifier
//! holding one layer's weights re-execute that layer alone.
//!
//! Inside each layer one more vector is committed: `m_l`, the post-attention residual, where the attention half (which
//! holds state) ends and the FFN half (which holds none) begins. A verifier can then re-execute either half alone.
//!
//! Under the tree rules (`kanonic_tree::rules`): a vector's leaf is `value_leaf` of its values as i64 little-endian, and
//! `R = record(TRACE, [leaf(v_0), list(LAYER_TRACES, per layer l: record(LAYER_TRACE, [leaf(m_l), leaf(v_{l+1})]))])`.
//! A layer's place in the list binds its index; the record fixes which leaf is the mid and which the output. A trench's
//! post commits one `R` per pass (`crate::posts::ops_root`, spec §8.5).

use kanonic_machine::model::{Model, TraceAt};
use kanonic_machine::sites::Sites;
use kanonic_machine::state::State;
use kanonic_tree::merkle::{Tree, DIGEST};
use kanonic_tree::rules::{self, from_words, to_words, RulesNode};

pub type Digest = [u64; DIGEST];

/// A trace vector's leaf: `value_leaf` of its values, each as an i64 little-endian.
pub(crate) fn vector_leaf(vals: &[i64]) -> Digest {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    to_words(&rules::value_leaf(&bytes))
}

/// Layer `l`'s record: `record(LAYER_TRACE, [leaf(m_l), leaf(v_{l+1})])`.
pub(crate) fn layer_trace(mid: &Digest, out: &Digest) -> Digest {
    to_words(&rules::record_root(kanonic_tags::LAYER_TRACE, &[from_words(mid), from_words(out)]))
}

/// `record(TRACE, [the embedding's leaf, list(LAYER_TRACES, count, tree)])`.
fn trace_record(embedding: &Digest, layers: u64, tree: Option<Digest>) -> Digest {
    let list = rules::list_root_from_tree(kanonic_tags::LAYER_TRACES, layers, tree.map(|t| from_words(&t)).as_ref());
    to_words(&rules::record_root(kanonic_tags::TRACE, &[from_words(embedding), list]))
}

/// One transition's trace digests: `out` = the leaves of `v_0 … v_L`, `mid` = the leaves of `m_0 … m_{L−1}`. Empty at
/// `t = 0`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TraceDigests {
    pub out: Vec<Digest>,
    pub mid: Vec<Digest>,
}

impl TraceDigests {
    pub fn is_empty(&self) -> bool {
        self.out.is_empty() && self.mid.is_empty()
    }

    /// The layers' records, in order. Total on any shape: a missing `m_l` counts as four zero words and an extra one is
    /// ignored. A party's digests are checked against the trench's shape before any use
    /// (`crate::layout::TrenchDigests::fits`), so none that reaches a reveal is in either case.
    pub fn layer_records(&self) -> Vec<Digest> {
        (1..self.out.len()).map(|j| layer_trace(self.mid.get(j - 1).unwrap_or(&[0; DIGEST]), &self.out[j])).collect()
    }

    /// `R`.
    pub fn root(&self) -> Digest {
        let records = self.layer_records();
        let tree = (!records.is_empty()).then(|| Tree::build_with(records.clone(), &RulesNode).root());
        trace_record(self.out.first().unwrap_or(&[0; DIGEST]), records.len() as u64, tree)
    }

    /// Layer `l`'s opening: the path of its record in the layers list.
    pub fn open_layer(&self, l: usize) -> Vec<(Digest, bool)> {
        Tree::build_with(self.layer_records(), &RulesNode).open(l)
    }
}

/// Do layer `l`'s mid `mid` and output `out` belong to the trace with root `root`, given the embedding's leaf, the
/// number of layers (the verifier's config) and the record's path? The path's SHAPE is derived from `(l, layers)`, never
/// taken from the prover.
#[cfg(test)]
pub(crate) fn verify_trace_layer(l: u64, mid: &[i64], out: &[i64], embedding: &Digest, layers: u64, path: &[(Digest, bool)], root: &Digest) -> bool {
    let record = layer_trace(&vector_leaf(mid), &vector_leaf(out));
    crate::state_tree::fold_path(record, l, layers, path).is_some_and(|tree| trace_record(embedding, layers, Some(tree)) == *root)
}

/// One transition's trace VALUES: `out` = `v_0 … v_L`, `mid` = `m_0 … m_{L−1}`.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct TraceValues {
    pub out: Vec<Vec<i64>>,
    pub mid: Vec<Vec<i64>>,
}

impl TraceValues {
    pub fn digests(&self) -> TraceDigests {
        TraceDigests { out: self.out.iter().map(|v| vector_leaf(v)).collect(), mid: self.mid.iter().map(|v| vector_leaf(v)).collect() }
    }

    /// The sink's order: `Out(0)`, then per layer `Mid(l)`, `Out(l + 1)`. Anything else is refused.
    pub fn push(&mut self, at: TraceAt, t: usize, vals: &[i64]) {
        assert_eq!(t, 0, "a trace is one transition: a one-token chunk");
        match at {
            TraceAt::Out(j) => {
                assert!(j == self.out.len() && self.mid.len() == self.out.len(),
                    "trace values arrive as Out(0), Mid(0), Out(1), …: got Out({j}) after {} outs and {} mids", self.out.len(), self.mid.len());
                self.out.push(vals.to_vec());
            }
            TraceAt::Mid(l) => {
                assert!(l == self.mid.len() && self.out.len() == l + 1,
                    "trace values arrive as Out(0), Mid(0), Out(1), …: got Mid({l}) after {} outs and {} mids", self.out.len(), self.mid.len());
                self.mid.push(vals.to_vec());
            }
        }
    }
}

/// Collects one transition's trace digests from `Model::step_with`'s sink, and refuses any other order.
#[derive(Default)]
pub(crate) struct TraceCollector {
    d: TraceDigests,
}

impl TraceCollector {
    pub fn new() -> Self {
        Self::default()
    }

    /// The sink: `Out(0)`, then per layer `Mid(l)`, `Out(l + 1)`, for token 0 of a one-token chunk.
    pub fn push(&mut self, at: TraceAt, t: usize, vals: &[i64]) {
        assert_eq!(t, 0, "a trace is one transition: a one-token chunk");
        let (no, nm) = (self.d.out.len(), self.d.mid.len());
        match at {
            TraceAt::Out(j) => {
                assert!(j == no && nm == no, "trace values arrive as Out(0), Mid(0), Out(1), …: got Out({j}) after {no} outs and {nm} mids");
                self.d.out.push(vector_leaf(vals));
            }
            TraceAt::Mid(l) => {
                assert!(l == nm && no == l + 1, "trace values arrive as Out(0), Mid(0), Out(1), …: got Mid({l}) after {no} outs and {nm} mids");
                self.d.mid.push(vector_leaf(vals));
            }
        }
    }

    pub fn digests(&self) -> &TraceDigests {
        &self.d
    }

}

/// Collects a CHUNK's per-pass trace digests from `Model::step_chunk_with`'s sink.
///
/// The sink fires `Out(0)` for every token, then per layer `Mid(l)` and `Out(l + 1)` for every token; filtered to one
/// token, that is exactly the order [`TraceCollector`] requires. Each pass's digests are therefore the ones the
/// token-at-a-time path produces — the chunk changes the loop order, not the values (spec §9).
pub(crate) struct ChunkTraceCollector {
    d: Vec<TraceDigests>,
}

impl ChunkTraceCollector {
    pub fn new(tokens: usize) -> Self {
        Self { d: vec![TraceDigests::default(); tokens] }
    }

    /// The sink. `t` must be a token of the chunk; the per-token order is checked, as the one-token collector's is.
    pub fn push(&mut self, at: TraceAt, t: usize, vals: &[i64]) {
        let n = self.d.len();
        let d = self.d.get_mut(t).unwrap_or_else(|| panic!("a chunk sink names token {t} of {n}"));
        let (no, nm) = (d.out.len(), d.mid.len());
        match at {
            TraceAt::Out(j) => {
                assert!(j == no && nm == no, "trace values arrive as Out(0), Mid(0), Out(1), …: token {t} got Out({j}) after {no} outs and {nm} mids");
                d.out.push(vector_leaf(vals));
            }
            TraceAt::Mid(l) => {
                assert!(l == nm && no == l + 1, "trace values arrive as Out(0), Mid(0), Out(1), …: token {t} got Mid({l}) after {no} outs and {nm} mids");
                d.mid.push(vector_leaf(vals));
            }
        }
    }

    /// Token `t`'s digest of stage `j`'s vector, once it has arrived.
    pub fn output(&self, t: usize, j: usize) -> Option<Digest> {
        self.d.get(t)?.out.get(j).copied()
    }

    /// The passes' digests in token order, after checking every one is complete for `layers` layers.
    pub fn digests(&self, layers: usize) -> &[TraceDigests] {
        for (t, d) in self.d.iter().enumerate() {
            assert!(d.out.len() == layers + 1 && d.mid.len() == layers, "token {t}: a trace has L + 1 outs and L mids");
        }
        &self.d
    }

    /// [`Self::digests`], taken out: no second copy of them.
    pub fn into_digests(self, layers: usize) -> Vec<TraceDigests> {
        self.digests(layers);
        self.d
    }
}

#[cfg(test)]
pub(crate) fn step_traced(model: &Model, st: &mut State, token: usize, sites: &mut Sites) -> (Vec<i64>, Digest) {
    let (logits, d) = step_traced_leaves(model, st, token, sites);
    (logits, d.root())
}

/// One transition with its trace DIGESTS (`λ_0 … λ_L`, `μ_0 … μ_{L−1}`), for an operator that keeps its openings.
pub(crate) fn step_traced_leaves(model: &Model, st: &mut State, token: usize, sites: &mut Sites) -> (Vec<i64>, TraceDigests) {
    let mut c = TraceCollector::new();
    let logits = model.step_with(st, token, sites, &mut |at, t, v| c.push(at, t, v));
    let n = model.cfg.num_hidden_layers;
    assert!(c.d.out.len() == n + 1 && c.d.mid.len() == n, "a trace has L + 1 outs and L mids");
    (logits, c.d)
}

/// One transition with its trace VALUES: what a party builds a rule's evidence from.
pub fn step_traced_values(model: &Model, st: &mut State, token: usize, sites: &mut Sites) -> (Vec<i64>, TraceValues) {
    let mut vs = TraceValues::default();
    let logits = model.step_with(st, token, sites, &mut |at, t, v| vs.push(at, t, v));
    (logits, vs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::honest::{load_model_rooted, tokens_rooted};
    use crate::state_tree::commit_state;

    /// The sink is the typed boundary channel. `Out(l + 1)` equals layer `l`'s `B5_p_out` and `Mid(l)` its
    /// `B10_p_postattn`, both captured through `Model::bnd` (an independent capture path); `Out(0)` equals
    /// `embed_chunk`'s row. Six transitions.
    #[test]
    fn the_sink_equals_the_boundary_channel() {
        let model = load_model_rooted();
        let toks = tokens_rooted();
        let n_layers = model.cfg.num_hidden_layers;
        let mut st = model.new_state();
        let mut sites = Sites::new();
        for &tok in &toks[..6] {
            *model.bnd.borrow_mut() = Some(Vec::new());
            let (_, vs) = step_traced_values(&model, &mut st, tok, &mut sites);
            let bnd = model.bnd.borrow_mut().take().expect("bnd capture was enabled");
            assert_eq!((vs.out.len(), vs.mid.len()), (n_layers + 1, n_layers));
            assert_eq!(vs.out[0], model.embed_chunk(&[tok], &mut Sites::new())[0], "the first trace entry is the embedding residual");
            for l in 0..n_layers {
                for (label, got) in [(format!("l{l}.t0.B5_p_out"), &vs.out[l + 1]), (format!("l{l}.t0.B10_p_postattn"), &vs.mid[l])] {
                    let b: Vec<&_> = bnd.iter().filter(|b| b.label == label).collect();
                    assert_eq!(b.len(), 1, "{label} captured once");
                    assert_eq!(*got, b[0].vals, "{label}");
                }
            }
        }
    }

    /// A chunk's traces are the token-at-a-time traces: `step_chunk_with`'s sink through [`ChunkTraceCollector`],
    /// filtered per token, gives the same digests `step_traced_leaves` gives pass by pass, and the same final state.
    /// The anchor is the token-at-a-time path itself, not the chunk's own code.
    #[test]
    fn a_chunk_trace_equals_the_one_token_traces() {
        let model = load_model_rooted();
        let toks = tokens_rooted();
        let n = 5.min(toks.len());
        assert!(n >= 2, "the token stream is long enough for a chunk");
        let layers = model.cfg.num_hidden_layers;
        let mut st1 = model.new_state();
        let mut s1 = Sites::new();
        let mut one: Vec<TraceDigests> = Vec::with_capacity(n);
        let mut one_logits: Vec<Vec<i64>> = Vec::with_capacity(n);
        for &tok in &toks[..n] {
            let (l, d) = step_traced_leaves(&model, &mut st1, tok, &mut s1);
            one.push(d);
            one_logits.push(l);
        }
        let mut st2 = model.new_state();
        let mut s2 = Sites::new();
        let mut c = ChunkTraceCollector::new(n);
        let mut sink = |at: TraceAt, t: usize, v: &[i64]| c.push(at, t, v);
        let logits = model.step_chunk_with(&mut st2, &toks[..n], &mut s2, None, Some(&mut sink));
        assert_eq!(logits.len(), n, "one logits vector per pass");
        assert_eq!(logits, one_logits, "the chunk's logits differ from the token-at-a-time logits (the batched head)");
        assert_eq!(c.digests(layers), &one[..], "a chunk's per-pass trace digests differ from the token-at-a-time ones");
        assert_eq!(commit_state(&st2).root, commit_state(&st1).root, "the chunk's final state root differs");
        assert_eq!(st2.serialize(), st1.serialize(), "the chunk's final state bytes differ");
    }

    /// **Request batching (P6):** the layer loop across B states gives each state exactly what `step` gives it alone —
    /// the logits per pass and the final state root — with the same tokens and the same start.
    /// **The timing** (opt-in): B solo passes against one batch pass, on the fixture. The fixture's weights are
    /// tiny (cache-resident), so this is the LOWER bound of the real gain — the real layer's weights do not fit cache.
    #[test]
    #[ignore = "timing: prints the batch ratio against B solo steps"]
    fn batch_step_timing() {
        let model = load_model_rooted();
        let toks = tokens_rooted();
        for b in [8usize, 16] {
            let b = b.min(toks.len());
            let t0 = std::time::Instant::now();
            for i in 0..b {
                let mut st = model.new_state();
                let mut si = Sites::new();
                let _ = model.step(&mut st, toks[i], &mut si);
            }
            let solo = t0.elapsed().as_secs_f64();
            let mut states: Vec<_> = (0..b).map(|_| model.new_state()).collect();
            let t1 = std::time::Instant::now();
            let mut si = Sites::new();
            let _ = model.step_batch(&mut states, &toks[..b], &mut si);
            let batch = t1.elapsed().as_secs_f64();
            println!("BATCH B {b}: solo {:.1} ms ({:.1} ms/request), batch {:.1} ms ({:.1} ms/request) -> {:.2}x", 1e3 * solo, 1e3 * solo / b as f64, 1e3 * batch, 1e3 * batch / b as f64, solo / batch);
        }
    }

    #[test]
    fn a_batch_step_equals_the_solo_steps() {
        let model = load_model_rooted();
        let toks = tokens_rooted();
        let b = 3.min(toks.len());
        let mut solo: Vec<Vec<i64>> = Vec::new();
        let mut solo_roots: Vec<[u64; DIGEST]> = Vec::new();
        for i in 0..b {
            let mut st = model.new_state();
            let mut si = Sites::new();
            let lg = model.step(&mut st, toks[i], &mut si);
            solo.push(lg);
            solo_roots.push(commit_state(&st).root);
        }
        let mut states: Vec<_> = (0..b).map(|_| model.new_state()).collect();
        let mut si = Sites::new();
        let batched = model.step_batch(&mut states, &toks[..b], &mut si);
        assert_eq!(batched, solo, "the batch's logits differ from the solo runs'");
        for (s, root) in states.iter().zip(&solo_roots) {
            assert_eq!(&commit_state(s).root, root, "the batch's state root differs from the solo run's");
        }
    }

    /// Every HALF is re-executable from the trace, and the FFN half needs no state.
    /// - the attention half, from `v_l`, the snapshots `[v_s : s ≡ 0 mod block, s < l]` and the layer's pre-state,
    ///   reproduces `m_l` and the layer's post-state;
    /// - the FFN half, from `m_l` and the snapshots `[v_s : s ≡ 0 mod block, s ≤ l]` ALONE (no state is passed: its
    ///   signature takes none), reproduces `v_{l+1}`. This checks the MoE split's premise rather than assuming it;
    /// - `head_one` reproduces the logits.
    #[test]
    fn each_half_reexecutes_from_the_trace() {
        let model = load_model_rooted();
        let toks = tokens_rooted();
        let cfg = &model.cfg;
        let (n_layers, block) = (cfg.num_hidden_layers, cfg.attn_res_block_size);
        assert!((0..n_layers).any(|l| l % block == 0 && l > 0) || n_layers <= block, "the fixture has no block start past layer 0");
        let mut st = model.new_state();
        let mut sites = Sites::new();
        for &tok in &toks[..6] {
            let pre = st.clone();
            let (logits, vs) = step_traced_values(&model, &mut st, tok, &mut sites);
            let snapshots = |upto: usize| -> Vec<Vec<i64>> { (0..upto).filter(|s| s % block == 0).map(|s| vs.out[s].clone()).collect() };
            let mut rebuilt = pre.clone();
            for l in 0..n_layers {
                let mut p = vs.out[l].clone();
                let mut b_list = snapshots(l);
                let mut ls = pre.layers[l].clone();
                let m = model.layer_attn_half(l, 0, &mut p, &mut b_list, &mut ls, &mut Sites::new(), None);
                assert_eq!(m, vs.mid[l], "layer {l}'s attention half reproduces m_l");
                rebuilt.layers[l] = ls;
                let out = model.layer_ffn_half(l, 0, vs.mid[l].clone(), &snapshots(l + 1), &mut Sites::new());
                assert_eq!(out, vs.out[l + 1], "layer {l}'s FFN half, from m_l and the snapshots up to l, reproduces v_(l+1)");
            }
            rebuilt.pos += 1;
            assert_eq!(rebuilt.serialize(), st.serialize(), "the re-executed attention halves' states are the step's post-state");
            assert_eq!(commit_state(&rebuilt).root, commit_state(&st).root);
            let head = model.head_one(0, pre.pos, &vs.out[n_layers], &snapshots(n_layers), &mut Sites::new());
            assert_eq!(head, logits, "the head re-executed from the trace reproduces the logits");
        }
    }

    /// The root binds every value of every vector (out and mid), the order and the indices; each stage opens.
    #[test]
    fn the_trace_root_binds_values_order_and_index() {
        let vals = |j: usize, k: usize| -> Vec<i64> { (0..16).map(|i| (j * 100 + i + k) as i64 - 300).collect() };
        let tv = TraceValues { out: (0..9).map(|j| vals(j, 0)).collect(), mid: (0..8).map(|l| vals(l, 7)).collect() };
        let d = tv.digests();
        let r = d.root();
        let mut one = tv.clone();
        one.out[4][7] += 1;
        assert_ne!(one.digests().root(), r, "an out value moved by 1");
        let mut onem = tv.clone();
        onem.mid[3][0] -= 1;
        assert_ne!(onem.digests().root(), r, "a mid value moved by 1 (with every out unchanged)");
        let mut swapped = d.clone();
        swapped.mid.swap(2, 3);
        assert_ne!(swapped.root(), r, "two mids swapped");
        let mut crossed = d.clone();
        std::mem::swap(&mut crossed.mid[3], &mut crossed.out[4]);
        assert_ne!(crossed.root(), r, "a layer's mid and output swapped (the record fixes which is which)");
        let layers = tv.mid.len() as u64;
        for l in 0..tv.mid.len() {
            let path = d.open_layer(l);
            assert!(verify_trace_layer(l as u64, &tv.mid[l], &tv.out[l + 1], &d.out[0], layers, &path, &r), "layer {l} opens");
        }
        let path = d.open_layer(4);
        assert_ne!(one.out[4], tv.out[4], "the premise: `one` changed out[4], layer 3's output");
        assert!(!verify_trace_layer(3, &tv.mid[3], &one.out[4], &d.out[0], layers, &d.open_layer(3), &r), "a changed output does not open");
        assert!(!verify_trace_layer(3, &onem.mid[3], &tv.out[4], &d.out[0], layers, &d.open_layer(3), &r), "a changed mid does not open");
        assert!(!verify_trace_layer(3, &tv.mid[4], &tv.out[5], &d.out[0], layers, &path, &r), "layer 4's opening claimed as layer 3");
        assert!(!verify_trace_layer(4, &tv.mid[4], &tv.out[5], &d.out[0], layers + 1, &path, &r), "another layer count");
        let mut bent = path.clone();
        bent[0].1 = !bent[0].1;
        assert!(!verify_trace_layer(4, &tv.mid[4], &tv.out[5], &d.out[0], layers, &bent, &r), "a direction bit the prover chose");
        assert!(!verify_trace_layer(4, &tv.mid[4], &tv.out[5], &d.out[1], layers, &path, &r), "another embedding leaf");
    }

    /// `spec/trace_vectors.json`, made by an independent reference (`reference/trace_vectors.py`, its own BLAKE3,
    /// written from the spec's text): every vector leaf, layer record and trace root agrees.
    #[test]
    fn trace_vectors_conform() {
        use crate::request::{bytes32_to_words, digest_bytes};
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../spec/trace_vectors.json");
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).expect("spec/trace_vectors.json")).expect("json");
        let hex32 = |s: &str| -> [u8; 32] {
            let mut b = [0u8; 32];
            for (i, x) in b.iter_mut().enumerate() {
                *x = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex");
            }
            b
        };
        let ints = |e: &serde_json::Value| -> Vec<i64> { e.as_array().unwrap().iter().map(|x| x.as_i64().expect("i64")).collect() };
        let (mut checked, mut fails) = (0usize, 0usize);
        for e in v["leaves"].as_array().expect("leaves") {
            fails += (digest_bytes(&vector_leaf(&ints(&e["vals"]))) != hex32(e["leaf"].as_str().unwrap())) as usize;
            checked += 1;
        }
        for e in v["layers"].as_array().expect("layers") {
            let (mid, out) = (bytes32_to_words(&hex32(e["mid"].as_str().unwrap())), bytes32_to_words(&hex32(e["out"].as_str().unwrap())));
            fails += (digest_bytes(&layer_trace(&mid, &out)) != hex32(e["record"].as_str().unwrap())) as usize;
            checked += 1;
        }
        for e in v["traces"].as_array().expect("traces") {
            let (n, w, seed) = (e["n"].as_u64().unwrap(), e["width"].as_u64().unwrap(), e["seed"].as_u64().unwrap());
            let val = |j: u64, i: u64, off: u64| ((i * 2654435761 + j * 40503 + seed * 97 + off) % (1 << 40)) as i64 - (1i64 << 39);
            let tv = TraceValues {
                out: (0..n).map(|j| (0..w).map(|i| val(j, i, 0)).collect()).collect(),
                mid: (0..n.saturating_sub(1)).map(|l| (0..w).map(|i| val(l, i, 7919)).collect()).collect(),
            };
            fails += (digest_bytes(&tv.digests().root()) != hex32(e["root"].as_str().unwrap())) as usize;
            checked += 1;
        }
        eprintln!("TRACE_VECTORS: {checked} checked, TRACE_FAILS: {fails}");
        assert!(checked >= 13, "only {checked} vectors: the check would pass vacuously");
        assert_eq!(fails, 0, "TRACE_FAILS: {fails}");
    }

    /// One trace root at K3.1's shape (94 outs and 93 mids of 7,168 words) on one thread, under 20 ms. The
    /// time is printed.
    #[test]
    fn trace_root_cost_at_k31_shape() {
        let v = |j: usize, k: usize| -> Vec<i64> { (0..7168).map(|i| ((i * 31 + j * 7 + k) % 65_536) as i64 - 32_768).collect() };
        let tv = TraceValues { out: (0..94).map(|j| v(j, 0)).collect(), mid: (0..93).map(|l| v(l, 11)).collect() };
        let _warm = tv.digests().root();
        let reps = 5;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            std::hint::black_box(tv.digests().root());
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let outs_only = TraceValues { out: tv.out.clone(), mid: Vec::new() };
        let t1 = std::time::Instant::now();
        for _ in 0..reps {
            std::hint::black_box(outs_only.digests().out.len());
        }
        let ms_out = t1.elapsed().as_secs_f64() * 1e3 / reps as f64;
        eprintln!("trace root at K3.1 shape (94 outs + 93 mids x 7168): {ms:.2} ms per position, one thread; the 94 outs' digests alone {ms_out:.2} ms");
        assert!(ms < 20.0, "{ms:.2} ms per trace root");
    }
}
