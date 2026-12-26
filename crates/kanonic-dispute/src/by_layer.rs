//! **A claim replayed layer by layer**, for a machine that cannot hold the model: every pass through layer 0, then
//! every pass through layer 1, with one layer's weights in memory at a time.
//!
//! The replays in [`crate::posts`] run every layer over one tile of passes, then the next tile. A layer reads only its
//! own state, its input and the outputs of the block starts before it, so the two loops can be exchanged: the step is
//! the same call (`Model::step_layer_chunk`) on the same values. What passes from one layer to the next is on disk, one
//! file a stage, each vector as 32-bit values (the residual's domain, spec §11). A vector read back is checked against
//! the digest taken when it was computed, so a disk that damages one stops the replay ([`ByLayerError::Machine`]) and is
//! never read as a difference with the claim.
//!
//! The comparison is the one of [`crate::posts::replay_posts_kept`], trench by trench in the posts' order, so the
//! first divergence is the same one. The evidence of a game needs one layer's state at the trench's start: that layer's
//! attention half alone is loaded again and run up to it ([`Replay::evidence`]).

use crate::adjudicate::{evidence_for_token, head_inputs, Evidence, OwnTrench};
use crate::game::{At, Game, Phase, ScoreGame};
use crate::layout::{Node, Rule, TrenchDigests};
use crate::play::{awaited_inputs, evidence_from, point_move, Held, Move};
use crate::posts::{cadence_ok, compute_kept_ops_root, trench_passes, DecisionDivergence, DecisionStream, PostsDivergence, PostsReplayError, TrenchPost};
use crate::request::{DecisionRequest, InferenceRequest};
use crate::stage::attn_input_stages;
use crate::state_tree::{commit_state, layer_state_root};
use crate::trace::{vector_leaf, ChunkTraceCollector, TraceDigests, TraceValues};
use kanonic_load::config::K3Config;
use kanonic_load::weights::{Globals, LayerHalf, LoadOptions};
use kanonic_machine::model::{Model, TraceAt};
use kanonic_machine::sampler::sample;
use kanonic_machine::sites::Sites;
use kanonic_machine::state::{LayerState, State};
use kanonic_tree::merkle::DIGEST;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};

/// A piece of the model the replay asks for. It holds one at a time.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Piece {
    /// These rows of the embedding table.
    EmbedRows(BTreeSet<usize>),
    /// One layer, both halves.
    Layer(usize),
    /// One layer's attention half, for a game's evidence.
    Attention(usize),
    /// The head.
    Head,
}

impl Piece {
    /// What the loader is asked for.
    pub fn options(&self) -> LoadOptions {
        let (layers, globals, half) = match self {
            Piece::EmbedRows(rows) => (None, Globals::EmbedRows(rows.clone()), None),
            Piece::Layer(l) => (Some(*l), Globals::None, None),
            Piece::Attention(l) => (Some(*l), Globals::None, Some(LayerHalf::Attn)),
            Piece::Head => (None, Globals::Head, None),
        };
        LoadOptions { layers: Some(layers.into_iter().collect()), globals, half, ..Default::default() }
    }
}

/// Loads a piece of the replaying party's own model.
pub type Loader<'a> = dyn Fn(&Piece) -> Result<Model, String> + 'a;

/// Which stages' outputs stay on disk.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Keep {
    /// Those a later layer or the head reads: enough to find the first divergence.
    Comparison,
    /// Every one: a game's evidence can be built ([`Replay::evidence`]).
    Evidence,
}

/// Why a layer-by-layer replay gave no answer. Neither says anything about the claim.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ByLayerError {
    /// As the whole-model replay refuses it.
    Replay(PostsReplayError),
    /// This machine failed: a piece of the model does not load, or a file of the replay is not written or read back.
    Machine(String),
}

impl From<PostsReplayError> for ByLayerError {
    fn from(e: PostsReplayError) -> Self {
        ByLayerError::Replay(e)
    }
}

/// The stages' outputs on disk: one file a stage, `width` little-endian `i32` a pass. Each file is unlinked as soon as
/// it is open, so its space is freed when it is closed, however the process ends.
struct Outputs {
    dir: PathBuf,
    width: usize,
    files: BTreeMap<usize, File>,
}

impl Outputs {
    fn failed(&self, stage: usize, e: impl std::fmt::Display) -> ByLayerError {
        ByLayerError::Machine(format!("{}: stage {stage}'s output: {e}", self.dir.display()))
    }

    fn write(&mut self, stage: usize, first: usize, vectors: &[Vec<i64>]) -> Result<(), ByLayerError> {
        let mut bytes = Vec::with_capacity(vectors.len() * self.width * 4);
        for v in vectors {
            assert_eq!(v.len(), self.width, "a stage's vector has the model's width");
            for &x in v {
                let x = i32::try_from(x).map_err(|_| self.failed(stage, "a value outside the residual's 32-bit range"))?;
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
        if !self.files.contains_key(&stage) {
            let path = self.dir.join(format!("kanonic-by-layer-{}-{stage}", std::process::id()));
            let file = File::options().read(true).write(true).create_new(true).open(&path).map_err(|e| self.failed(stage, e))?;
            std::fs::remove_file(&path).map_err(|e| self.failed(stage, e))?;
            self.files.insert(stage, file);
        }
        let mut file = &self.files[&stage];
        file.seek(SeekFrom::Start((first * self.width * 4) as u64)).and_then(|_| file.write_all(&bytes)).map_err(|e| self.failed(stage, e))
    }

    fn read(&self, stage: usize, pass: usize) -> Result<Vec<i64>, ByLayerError> {
        let mut file = self.files.get(&stage).ok_or_else(|| self.failed(stage, "not kept"))?;
        let mut bytes = vec![0u8; self.width * 4];
        file.seek(SeekFrom::Start((pass * self.width * 4) as u64)).and_then(|_| file.read_exact(&mut bytes)).map_err(|e| self.failed(stage, e))?;
        Ok(bytes.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().expect("four bytes")) as i64).collect())
    }
}

/// `passes` in tiles of at most `tile`.
fn tiles(passes: Range<usize>, tile: usize) -> impl Iterator<Item = Range<usize>> {
    let end = passes.end;
    passes.step_by(tile.max(1)).map(move |a| a..(a + tile.max(1)).min(end))
}

/// **A replay of a claim's passes, layer by layer**: its digests in memory, its stages' outputs on disk. From it, any
/// trench's digests and any awaited evidence.
pub struct Replay<'a> {
    cfg: &'a K3Config,
    load: &'a Loader<'a>,
    outputs: Outputs,
    start: &'a State,
    /// The start state's digests: the tree before trench 1.
    start_digests: TrenchDigests,
    tokens: Vec<usize>,
    /// The cadence and the number of passes the trenches are cut from.
    k: u64,
    n: u64,
    traces: Vec<TraceDigests>,
    /// Per trench, every layer's record root at its end.
    roots: Vec<Vec<[u64; DIGEST]>>,
}

impl<'a> Replay<'a> {
    /// The first `trenches` trenches of `tokens` at cadence `k`, from `start`, whose root is `root`.
    #[allow(clippy::too_many_arguments)]
    fn run(
        load: &'a Loader<'a>,
        cfg: &'a K3Config,
        dir: &Path,
        keep: Keep,
        start: &'a State,
        root: &[u64; DIGEST],
        tokens: Vec<usize>,
        k: u64,
        trenches: u64,
    ) -> Result<Replay<'a>, ByLayerError> {
        let c = commit_state(start);
        if c.root != *root {
            return Err(PostsReplayError::Start.into());
        }
        let start_digests = TrenchDigests { traces: Vec::new(), position: c.position, layer_roots: c.layer_roots() };
        let n = tokens.len() as u64;
        let outputs = Outputs { dir: dir.to_path_buf(), width: cfg.hidden_size, files: BTreeMap::new() };
        let mut r = Replay { cfg, load, outputs, start, start_digests, tokens, k, n, traces: Vec::new(), roots: vec![Vec::new(); trenches as usize] };
        if trenches == 0 {
            return Ok(r);
        }
        let mut c = ChunkTraceCollector::new(trench_passes(trenches, k, n).end as usize);
        r.embed(&mut c)?;
        for l in 0..cfg.num_hidden_layers {
            r.layer(l, keep, &mut c)?;
        }
        r.traces = c.into_digests(cfg.num_hidden_layers);
        Ok(r)
    }

    /// Every pass's embedding, stage 0.
    fn embed(&mut self, c: &mut ChunkTraceCollector) -> Result<(), ByLayerError> {
        let end = trench_passes(self.roots.len() as u64, self.k, self.n).end as usize;
        let model = self.piece(&Piece::EmbedRows(self.tokens[..end].iter().copied().collect()))?;
        for t in tiles(0..end, model.replay_tile()) {
            let ps = model.embed_chunk(&self.tokens[t.clone()], &mut Sites::new());
            for (i, p) in ps.iter().enumerate() {
                c.push(TraceAt::Out(0), t.start + i, p);
            }
            self.outputs.write(0, t.start, &ps)?;
        }
        Ok(())
    }

    /// Every pass through layer `l`, from the outputs before it: its own, stage `l + 1`, and its record root at each
    /// trench's end. Its weights are in memory only here.
    fn layer(&mut self, l: usize, keep: Keep, c: &mut ChunkTraceCollector) -> Result<(), ByLayerError> {
        let model = self.piece(&Piece::Layer(l))?;
        let mut st = self.layer_start(&model, l);
        let mut sites = Sites::new();
        for j in 1..=self.roots.len() as u64 {
            let passes = trench_passes(j, self.k, self.n);
            for t in tiles(passes.start as usize..passes.end as usize, model.replay_tile()) {
                let (mut ps, mut b_lists) = self.inputs(l, t.clone(), &|p, s| c.output(p, s))?;
                let mut sink = |at: TraceAt, i: usize, v: &[i64]| c.push(at, t.start + i, v);
                // An expert is read when a pass first routes to it. One that cannot be read then unwinds with `Unavailable`:
                // this machine failed. Any other unwind goes on.
                let step = || model.step_layer_chunk(l, &mut ps, &mut b_lists, &mut st, &mut sites, None, Some(&mut sink));
                if let Err(e) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(step)) {
                    match e.downcast::<kanonic_load::files::Unavailable>() {
                        Ok(u) => return Err(ByLayerError::Machine(u.0)),
                        Err(e) => std::panic::resume_unwind(e),
                    }
                }
                self.outputs.write(l + 1, t.start, &ps)?;
            }
            self.roots[j as usize - 1].push(layer_state_root(&st));
        }
        // A block start's input is a snapshot of every later layer and of the head.
        if keep == Keep::Comparison && l % self.cfg.attn_res_block_size != 0 {
            self.outputs.files.remove(&l);
        }
        Ok(())
    }

    fn piece(&self, piece: &Piece) -> Result<Model, ByLayerError> {
        (self.load)(piece).map_err(|e| ByLayerError::Machine(format!("{piece:?} does not load: {e}")))
    }

    /// Layer `l`'s own copy of the start state, to step from. An attention layer's derived rows are made as the passes
    /// read them, from the first pass on: between passes one attention set of them is held, not every pass's.
    fn layer_start(&self, model: &Model, l: usize) -> LayerState {
        let mut one = State { layers: vec![self.start.layers[l].clone()], pos: self.start.pos };
        model.prepare_lazy_mla(&mut one);
        one.layers.pop().expect("one layer")
    }

    /// Stage `stage`'s vector at `pass`, checked against `digest`.
    fn output(&self, stage: usize, pass: usize, digest: Option<[u64; DIGEST]>) -> Result<Vec<i64>, ByLayerError> {
        let v = self.outputs.read(stage, pass)?;
        if digest != Some(vector_leaf(&v)) {
            return Err(self.outputs.failed(stage, format!("pass {pass} reads back changed")));
        }
        Ok(v)
    }

    /// What layer `l` (or the head, at `l = L`) reads at each of `passes`: the residual, and the snapshots.
    #[allow(clippy::type_complexity)]
    fn inputs(&self, l: usize, passes: Range<usize>, digest: &dyn Fn(usize, usize) -> Option<[u64; DIGEST]>) -> Result<(Vec<Vec<i64>>, Vec<Vec<Vec<i64>>>), ByLayerError> {
        let (mut ps, mut b_lists) = (Vec::with_capacity(passes.len()), Vec::with_capacity(passes.len()));
        for p in passes {
            let mut stages = attn_input_stages(self.cfg.attn_res_block_size, l).into_iter().map(|s| self.output(s, p, digest(p, s)));
            ps.push(stages.next().expect("the residual comes first")?);
            b_lists.push(stages.collect::<Result<_, _>>()?);
        }
        Ok((ps, b_lists))
    }

    fn kept_digest(&self, pass: usize, stage: usize) -> Option<[u64; DIGEST]> {
        self.traces.get(pass)?.out.get(stage).copied()
    }

    /// Passes `passes`'s logits.
    fn logits(&self, head: &Model, passes: Range<usize>, sites: &mut Sites) -> Result<Vec<Vec<i64>>, ByLayerError> {
        let pos0 = self.start.pos + passes.start as u64;
        let (ps, b_lists) = self.inputs(self.cfg.num_hidden_layers, passes, &|p, s| self.kept_digest(p, s))?;
        Ok(head.head_chunk(&ps, &b_lists, pos0, sites))
    }

    /// Trench `j`'s digests (`1 ..=` the trenches replayed).
    pub fn digests(&self, j: u64) -> TrenchDigests {
        let passes = trench_passes(j, self.k, self.n);
        TrenchDigests {
            traces: self.traces[passes.start as usize..passes.end as usize].to_vec(),
            position: self.start.pos + passes.end,
            layer_roots: self.roots[j as usize - 1].clone(),
        }
    }

    /// The digests of the tree before trench `j`: the trench before it, or the start state's.
    pub fn digests_before(&self, j: u64) -> TrenchDigests {
        if j == 1 {
            self.start_digests.clone()
        } else {
            self.digests(j - 1)
        }
    }

    /// Layer `l`'s attention half and its state after `passes` passes, from its kept inputs.
    fn rerun(&self, l: usize, passes: u64) -> Result<(Model, LayerState), ByLayerError> {
        let model = self.piece(&Piece::Attention(l))?;
        let mut st = self.layer_start(&model, l);
        let mut sites = Sites::new();
        for p in 0..passes as usize {
            let (ps, b_lists) = self.inputs(l, p..p + 1, &|p, s| self.kept_digest(p, s))?;
            model.layer_attn_state(l, &ps[0], &b_lists[0], &mut st, &mut sites);
        }
        Ok((model, st))
    }

    /// Layer `l`'s state at the start of the trench whose first pass is `first`, checked against its own root there.
    fn state_at(&self, l: usize, first: u64) -> Result<LayerState, ByLayerError> {
        let (_, st) = self.rerun(l, first)?;
        if layer_state_root(&st) != self.digests_before(first / self.k + 1).layer_roots[l] {
            return Err(ByLayerError::Machine(format!("layer {l}'s state after {first} passes is not the one its first run left")));
        }
        Ok(st)
    }

    /// Layer `l`'s post-attention residual at `pass`, checked against its digest.
    fn mid(&self, l: usize, pass: usize) -> Result<Vec<i64>, ByLayerError> {
        let (model, mut st) = self.rerun(l, pass as u64)?;
        let (mut ps, mut b_lists) = self.inputs(l, pass..pass + 1, &|p, s| self.kept_digest(p, s))?;
        let mid = model.layer_attn_half(l, 0, &mut ps[0], &mut b_lists[0], &mut st, &mut Sites::new(), None);
        if vector_leaf(&mid) != self.traces[pass].mid[l] {
            return Err(ByLayerError::Machine(format!("layer {l}'s attention half at pass {pass} is not the one its first run left")));
        }
        Ok(mid)
    }

    /// The trace values in `needed`, per pass of the trench whose first pass is `first`; every other vector is empty.
    fn values(&self, first: u64, needed: &[Node]) -> Result<Vec<TraceValues>, ByLayerError> {
        let layers = self.cfg.num_hidden_layers;
        let mut values: Vec<TraceValues> = Vec::new();
        for &node in needed {
            let (q, stage) = match node {
                Node::V0(q) => (q, TraceAt::Out(0)),
                Node::Out(q, l) => (q, TraceAt::Out(l as usize + 1)),
                Node::Mid(q, l) => (q, TraceAt::Mid(l as usize)),
                other => unreachable!("{other:?} is not a trace value"),
            };
            while values.len() <= q as usize {
                values.push(TraceValues { out: vec![Vec::new(); layers + 1], mid: vec![Vec::new(); layers] });
            }
            let pass = (first + q) as usize;
            match stage {
                TraceAt::Out(s) => values[q as usize].out[s] = self.output(s, pass, self.kept_digest(pass, s))?,
                TraceAt::Mid(l) => values[q as usize].mid[l] = self.mid(l, pass)?,
            }
        }
        Ok(values)
    }

    /// A state whose layer `l` is `st`: a rule's evidence reads that layer alone.
    fn state_of(&self, layer: Option<(usize, LayerState)>) -> State {
        let mut state = State { layers: (0..self.cfg.num_hidden_layers).map(|_| LayerState::Mla(Default::default())).collect(), pos: self.start.pos };
        if let Some((l, st)) = layer {
            state.layers[l] = st;
        }
        state
    }

    /// **The evidence the game awaits**, as [`crate::play::evidence`] builds it, with the paths from `digests` and `prev`
    /// (this replay's own, or the ones an operator kept). `None` as it says. It loads at most one attention half.
    pub fn evidence(&self, game: &Game, prev: &TrenchDigests, digests: &TrenchDigests) -> Result<Option<Evidence>, ByLayerError> {
        let Some(needed) = awaited_inputs(game).filter(|_| digests.fits(game.shape())) else { return Ok(None) };
        let first = game.passes().start;
        let layer = match game.phase() {
            Phase::AwaitEvidence { at: At::Node(node) } => match game.shape().rule(node) {
                Some(Rule::LayerAttn { l, .. } | Rule::LayerState { l }) => Some((l as usize, self.state_at(l as usize, first)?)),
                _ => None,
            },
            _ => None,
        };
        let start = self.state_of(layer);
        Ok(evidence_from(game, &Held { start: &start, prev, digests }, &self.values(first, &needed)?))
    }

    /// **The honest challenger's next move**, as [`crate::play::challenger_move`] makes it, from this replay and its
    /// first divergence.
    pub fn challenger_move(&self, game: &Game, divergence: &PostsDivergence) -> Result<Option<Move>, ByLayerError> {
        let j = game.trench();
        match game.phase() {
            Phase::AwaitPoint { branches } => Ok(point_move(game, &branches, divergence, &self.digests(j))),
            Phase::AwaitEvidence { .. } => Ok(self.evidence(game, &self.digests_before(j), &self.digests(j))?.map(Move::Evidence)),
            _ => Ok(None),
        }
    }

    /// **The evidence of a decision claim's score**: the head's inputs at the claim's last pass.
    pub fn score_evidence(&self, game: &ScoreGame) -> Result<Evidence, ByLayerError> {
        let shape = *game.shape();
        let (first, q) = (game.passes().start, game.passes().end - 1 - game.passes().start);
        let (digests, start) = (self.digests(game.trench()), self.state_of(None));
        let values = self.values(first, &head_inputs(&shape, q))?;
        let own = OwnTrench { data: digests.data(), values: &values, start: &start, prev: self.start_digests.data() };
        Ok(evidence_for_token(&shape, &own, game.known(), q))
    }
}

/// **The challenger's replay of the posts, layer by layer**: the replay, and the first divergence
/// [`crate::posts::replay_posts`] finds, or `None` when every trench reproduces. `cfg` is the config of the model `load`
/// loads from; `dir`, an existing directory, holds the outputs while the replay lives.
#[allow(clippy::too_many_arguments)]
pub fn replay_posts<'a>(
    load: &'a Loader<'a>,
    cfg: &'a K3Config,
    dir: &Path,
    keep: Keep,
    request: &InferenceRequest,
    posts: &[TrenchPost],
    start: &'a State,
) -> Result<(Replay<'a>, Option<PostsDivergence>), ByLayerError> {
    if !cadence_ok(request.state_commit_interval) {
        return Err(PostsReplayError::Cadence.into());
    }
    let params = request.sampler_params().map_err(|_| PostsReplayError::Sampler)?;
    let seed = request.sampler_seed();
    let input = request.input_tokens.len();
    let tokens: Vec<usize> = request.input_tokens.iter().copied().chain(posts.iter().flat_map(|p| p.tokens.iter().copied())).collect();
    let r = Replay::run(load, cfg, dir, keep, start, &request.start.state_root, tokens, request.state_commit_interval, posts.len() as u64)?;
    let (mut head, mut sites) = (None, Sites::new());
    for post in posts {
        let passes = trench_passes(post.index, r.k, r.n);
        // The passes that draw a posted id, up to the first whose own draw is another.
        let draws = (passes.start as usize).max(input.saturating_sub(1))..(passes.end as usize).min(r.tokens.len() - 1);
        let mut wrong = None;
        if !draws.is_empty() && head.is_none() {
            head = Some(r.piece(&Piece::Head)?);
        }
        'draws: for t in tiles(draws, head.as_ref().map_or(1, Model::replay_tile)) {
            let head = head.as_ref().expect("loaded for the first draw");
            for (p, logits) in t.clone().zip(r.logits(head, t, &mut sites)?) {
                // The request-local pass index is the sampler's counter (spec §7.2).
                let ours = sample(&logits, &params, &seed, p as u64, &head.luts, &mut sites).map_err(|_| PostsReplayError::Counter)?.token;
                if ours != r.tokens[p + 1] {
                    wrong = Some((p as u64, r.tokens[p + 1], ours));
                    break 'draws;
                }
            }
        }
        let divergence = if compute_kept_ops_root(&r.digests(post.index)) != post.ops_root {
            Some(PostsDivergence::Ops { trench: post.index, first_token: wrong.map(|w| w.0) })
        } else {
            wrong.map(|(pass, claimed, ours)| PostsDivergence::Token { trench: post.index, pass, claimed, ours })
        };
        if divergence.is_some() {
            return Ok((r, divergence));
        }
    }
    Ok((r, None))
}

/// **The replay of a decision claim, layer by layer**: the replay of the trenches the stream holds, and the first
/// divergence [`crate::posts::replay_decision`] finds.
pub fn replay_decision<'a>(
    load: &'a Loader<'a>,
    cfg: &'a K3Config,
    dir: &Path,
    keep: Keep,
    request: &DecisionRequest,
    stream: &DecisionStream,
    start: &'a State,
) -> Result<(Replay<'a>, Option<DecisionDivergence>), ByLayerError> {
    if !cadence_ok(request.state_commit_interval) {
        return Err(PostsReplayError::Cadence.into());
    }
    let params = request.sampler_params().map_err(|_| PostsReplayError::Sampler)?;
    let held = stream.posts().iter().map(|p| p.ops_root).chain(stream.last().map(|p| p.ops_root)).collect::<Vec<_>>();
    let r = Replay::run(load, cfg, dir, keep, start, &request.start.state_root, request.input_tokens.clone(), request.state_commit_interval, held.len() as u64)?;
    if let Some(at) = held.iter().zip(1..).position(|(claimed, j)| compute_kept_ops_root(&r.digests(j)) != *claimed) {
        return Ok((r, Some(DecisionDivergence::Ops { post: at as u64 + 1 })));
    }
    // The last post carries the score, over the last pass's logits.
    let Some(post) = stream.last() else { return Ok((r, None)) };
    let head = r.piece(&Piece::Head)?;
    let mut sites = Sites::new();
    let logits = r.logits(&head, r.tokens.len() - 1..r.tokens.len(), &mut sites)?;
    let options: Vec<usize> = request.options.iter().map(|&o| o as usize).collect();
    let ours = kanonic_machine::decision::score(&logits[0], &options, params, &head.luts, &mut sites).probs_q16;
    let divergence = (ours != post.score).then(|| DecisionDivergence::Score { post: post.index, claimed: post.score.clone(), ours });
    Ok((r, divergence))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{Outcome, Target};
    use crate::harness::{piece_loader, run, Run, ScratchDir, N, PROMPT, TRUSTED};
    use crate::honest::{load_model_rooted, tokens_rooted};
    use crate::play::{defender_reveal, Snapshot};
    use crate::posts::{decision_last_trench, decision_posts, decision_trench, replay_posts_kept, DecisionPost, PostStream};
    use crate::request::Start;
    use crate::start_roots::AuthorizedStartRoots;
    use std::cell::RefCell;
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;

    /// A backend that computes nothing (every product on the CPU) and asks for replay tiles of `.0` passes.
    struct Tile(usize);

    impl kanonic_machine::model::MatmulBackend for Tile {
        fn bf16(&self, _: &str, _: &kanonic_load::weights::Int16Tensor, _: &kanonic_machine::ops::Af1) -> Option<kanonic_machine::ops::RawRows> {
            None
        }
        fn mxfp4(&self, _: &str, _: &kanonic_load::weights::Mxfp4Tensor, _: &kanonic_machine::ops::Mxfp8Vec) -> Option<(kanonic_machine::ops::RawRows, Sites)> {
            None
        }
        fn replay_tile(&self) -> usize {
            self.0
        }
    }

    fn honest_run(model: &Model, k: u64) -> Run {
        run(model, model.new_state(), None, k, PROMPT, &|_, _| {})
    }

    /// This process's descriptors on files under `dir`, each as its stage and a path that opens it. The files have no
    /// name in `dir` any more; Linux still shows them here.
    #[cfg(target_os = "linux")]
    fn open_outputs(dir: &Path) -> BTreeMap<usize, PathBuf> {
        let mut open = BTreeMap::new();
        for entry in std::fs::read_dir("/proc/self/fd").expect("this process's descriptors").flatten() {
            let Ok(target) = std::fs::read_link(entry.path()) else { continue };
            let Some(name) = target.to_str().filter(|_| target.starts_with(dir)) else { continue };
            let name = name.strip_suffix(" (deleted)").unwrap_or_else(|| panic!("{name} still has its name in the directory"));
            open.insert(name.rsplit('-').next().expect("a stage").parse().expect("a stage's number"), entry.path());
        }
        open
    }

    /// One bit of a stage's output changed on disk, at byte `at`.
    #[cfg(target_os = "linux")]
    fn damage(output: &Path, at: u64) {
        let file = File::options().read(true).write(true).open(output).expect("the output, by its descriptor");
        let mut byte = [0u8];
        file.read_exact_at(&mut byte, at).expect("a byte of it");
        file.write_all_at(&[byte[0] ^ 1], at).expect("a byte of it");
    }

    /// Each piece of the model is loaded once, in the order the passes go through it, and on disk there is only what a
    /// later layer or the head reads: the current layer's input and the block starts before it. Nothing keeps a name in
    /// the directory.
    #[cfg(target_os = "linux")]
    #[test]
    fn each_piece_is_loaded_once_and_the_disk_holds_what_is_still_read() {
        let model = load_model_rooted();
        let (layers, block) = (model.cfg.num_hidden_layers, model.cfg.attn_res_block_size);
        assert!(layers > 2 * block - 1 && block > 1, "the premise: a second block, and stages that are not a block's start");
        let r = honest_run(&model, 4);
        for keep in [Keep::Comparison, Keep::Evidence] {
            let (dir, seen) = (ScratchDir::new(), RefCell::new(Vec::new()));
            let pieces = piece_loader(&model.cfg);
            let load = |piece: &Piece| {
                assert_eq!(std::fs::read_dir(&dir.0).expect("the directory").count(), 0, "{piece:?}: no file has a name");
                seen.borrow_mut().push((piece.clone(), open_outputs(&dir.0).into_keys().collect::<Vec<_>>()));
                pieces(piece)
            };
            let (_replay, found) = replay_posts(&load, &model.cfg, &dir.0, keep, &r.request, &r.posts, &model.new_state()).expect("a replay");
            assert_eq!(found, None, "{keep:?}: an honest claim");
            let on_disk = |l: usize| (0..=l).filter(|&s| keep == Keep::Evidence || s == l || s % block == 0).collect::<Vec<_>>();
            let mut want = vec![(Piece::EmbedRows(r.tokens.iter().copied().collect()), Vec::new())];
            want.extend((0..layers).map(|l| (Piece::Layer(l), on_disk(l))));
            want.push((Piece::Head, on_disk(layers)));
            assert_eq!(seen.into_inner(), want, "{keep:?}");
            assert_eq!(std::fs::read_dir(&dir.0).expect("the directory").count(), 0, "{keep:?}: nothing is left");
        }
    }

    /// **A disk that changes a value accuses no one.** One bit of a stage's output is changed between its write and its
    /// read, at the first and the last byte that is read, for a layer's input, a snapshot, the head's input and a vector an evidence
    /// reads: this machine failed, by name, on an honest claim and on a false one alike. Undamaged, the same replay gives its answer.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_changed_file_is_this_machines_failure() {
        let model = load_model_rooted();
        let (layers, block, width) = (model.cfg.num_hidden_layers, model.cfg.attn_res_block_size, model.cfg.hidden_size);
        let r = honest_run(&model, 4);
        let mut forged = r.posts.clone();
        forged[1].ops_root[0] ^= 1;
        let start = model.new_state();
        // A layer reads every pass; the head, those that draw a token.
        let read = |when: &Piece| if *when == Piece::Head { PROMPT - 1..N - 1 } else { 0..N };
        // The stage damaged, and the piece whose load it is damaged at: after its write, before a read of it.
        let cases = [(0, Piece::Layer(0)), (1, Piece::Layer(1)), (0, Piece::Layer(block)), (block, Piece::Layer(block + 1)), (layers, Piece::Head), (block, Piece::Head)];
        for posts in [&r.posts, &forged] {
            for (stage, when) in &cases {
                for at in [read(when).start * width * 4, read(when).end * width * 4 - 1] {
                    let (dir, hit) = (ScratchDir::new(), RefCell::new(0));
                    let pieces = piece_loader(&model.cfg);
                    let load = |piece: &Piece| {
                        if piece == when {
                            damage(&open_outputs(&dir.0)[stage], at as u64);
                            *hit.borrow_mut() += 1;
                        }
                        pieces(piece)
                    };
                    let got = replay_posts(&load, &model.cfg, &dir.0, Keep::Comparison, &r.request, posts, &start).map(|(_, d)| d);
                    assert_eq!(*hit.borrow(), 1, "the premise: stage {stage} was damaged once");
                    match got {
                        Err(ByLayerError::Machine(m)) => assert!(m.contains(&format!("stage {stage}'s output")) && m.contains("reads back changed"), "{m}"),
                        other => panic!("stage {stage} damaged at byte {at} before {when:?}: {other:?}; owed this machine's failure"),
                    }
                }
            }
        }
        // The control, and a file damaged after the replay: the evidence that reads it is refused.
        let (load, dir) = (piece_loader(&model.cfg), ScratchDir::new());
        let (replay, found) = replay_posts(&load, &model.cfg, &dir.0, Keep::Evidence, &r.request, &forged, &start).expect("undamaged, a replay");
        assert_eq!(found, Some(PostsDivergence::Ops { trench: 2, first_token: None }), "the control: the forged root is found");
        let mut stream = PostStream::new(r.request.clone(), model.cfg.eos_token_id, model.cfg.vocab_size as u64).expect("an admitted cadence");
        for p in &r.posts {
            stream.accept(p.clone()).expect("an honest post");
        }
        let pass = PROMPT;
        let game = Game::open(&stream, &TRUSTED, &model.cfg, &AuthorizedStartRoots::new(), Target::Token(pass as u64)).expect("a token challenge");
        let (prev, own) = (replay.digests_before(1), replay.digests(1));
        assert!(matches!(replay.evidence(&game, &prev, &own), Ok(Some(_))), "the control: the evidence is built");
        damage(&open_outputs(&dir.0)[&layers], (pass * width * 4) as u64);
        assert!(matches!(replay.evidence(&game, &prev, &own), Err(ByLayerError::Machine(m)) if m.contains("reads back changed")), "the evidence that reads the damaged pass");
        // A file cut short.
        File::options().write(true).open(&open_outputs(&dir.0)[&layers]).expect("the output").set_len(0).expect("cut");
        assert!(matches!(replay.evidence(&game, &prev, &own), Err(ByLayerError::Machine(_))), "a file cut short");
    }

    /// A piece that does not load and a directory that is not there are this machine's failure; a request no one
    /// admitted and a start that is not the request's are refused as the whole-model replay refuses them.
    #[test]
    fn what_stops_a_replay_is_named() {
        let model = load_model_rooted();
        let r = honest_run(&model, 4);
        let start = model.new_state();
        let pieces = piece_loader(&model.cfg);
        for missing in [Piece::EmbedRows(r.tokens.iter().copied().collect()), Piece::Layer(0), Piece::Layer(model.cfg.num_hidden_layers - 1), Piece::Head] {
            let dir = ScratchDir::new();
            let load = |piece: &Piece| if *piece == missing { Err("no such shard".to_string()) } else { pieces(piece) };
            let got = replay_posts(&load, &model.cfg, &dir.0, Keep::Comparison, &r.request, &r.posts, &start).map(|(_, d)| d);
            assert!(matches!(&got, Err(ByLayerError::Machine(m)) if m.contains("no such shard")), "{missing:?}: {got:?}");
        }
        let dir = ScratchDir::new();
        let absent = dir.0.join("absent");
        let replay = |dir: &Path, request: &InferenceRequest, start: &State| replay_posts(&pieces, &model.cfg, dir, Keep::Comparison, request, &r.posts, start).map(|(_, d)| d);
        assert!(matches!(replay(&absent, &r.request, &start), Err(ByLayerError::Machine(_))), "no directory");
        let mut cadence = r.request.clone();
        cadence.state_commit_interval = 0;
        let mut sampler = r.request.clone();
        sampler.top_p_q16 = 0;
        for (request, start) in [(&cadence, &start), (&sampler, &start), (&r.request, &r.states[1])] {
            let want = crate::posts::replay_posts(&model, request, &r.posts, start).expect_err("the premise: refused");
            assert_eq!(replay(&dir.0, request, start), Err(ByLayerError::Replay(want)), "{want:?}");
        }
    }

    /// **An expert that cannot be read when a pass routes to it** is this machine's failure, on an honest claim and on a
    /// false one: every routed expert's scales are out of range on disk, which no load of a layer sees.
    #[cfg(unix)]
    #[test]
    fn an_expert_that_fails_when_it_is_read_is_this_machines_failure() {
        let model = load_model_rooted();
        let ckpt = crate::honest::repo_root().join(kanonic_machine::fixture::DIR);
        let dir = crate::honest::repo_root().join(format!("out/by-layer-damaged-experts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("the damaged checkpoint's directory");
        for f in ["config.json", "model.safetensors.index.json", "model.safetensors"] {
            std::fs::copy(ckpt.join(f), dir.join(f)).expect("copy the fixture's file");
        }
        let st = kanonic_load::safetensors_io::SafeTensorsFile::open(&ckpt.join("model.safetensors")).expect("the fixture's shard");
        let shard = File::options().write(true).open(dir.join("model.safetensors")).expect("the copy");
        let scales: Vec<_> = st.names().filter(|n| n.contains(".experts.") && n.ends_with("weight_scale")).map(|n| st.byte_range(n).expect("its range").1).collect();
        assert!(!scales.is_empty(), "the premise: packed experts");
        for r in scales {
            shard.write_all_at(&vec![0xff; r.len()], r.start as u64).expect("the scales");
        }
        let r = honest_run(&model, 4);
        let mut forged = r.posts.clone();
        forged[0].ops_root[0] ^= 1;
        let loaded = RefCell::new(Vec::new());
        let load = |piece: &Piece| {
            let weights = kanonic_load::weights::load_weights_with(&dir, &model.cfg, &piece.options())?;
            loaded.borrow_mut().push(piece.clone());
            Model::new(model.cfg.clone(), weights, kanonic_machine::lut::Luts::from_spec())
        };
        let moe = (0..model.cfg.num_hidden_layers).find(|&l| model.cfg.is_moe(l)).expect("the premise: an MoE layer");
        for posts in [&r.posts, &forged] {
            let files = ScratchDir::new();
            let got = replay_posts(&load, &model.cfg, &files.0, Keep::Comparison, &r.request, posts, &model.new_state()).map(|(_, d)| d);
            assert!(matches!(&got, Err(ByLayerError::Machine(m)) if m.contains("the lazy expert")), "{got:?}");
            assert_eq!(loaded.borrow_mut().drain(..).last(), Some(Piece::Layer(moe)), "the premise: the layer itself loaded");
        }
        std::fs::remove_dir_all(&dir).expect("the damaged checkpoint goes");
    }

    /// A stage's vector is kept as the 32-bit values of the residual (spec §11), its edges included; a value outside
    /// them is refused, not cut.
    #[test]
    fn a_vector_comes_back_as_it_was_or_is_refused() {
        let dir = ScratchDir::new();
        let mut o = Outputs { dir: dir.0.clone(), width: 3, files: BTreeMap::new() };
        let (a, b) = (vec![i32::MIN as i64, -1, i32::MAX as i64], vec![0, 1, -7]);
        o.write(2, 1, &[a.clone(), b.clone()]).expect("two vectors");
        assert_eq!((o.read(2, 1), o.read(2, 2)), (Ok(a), Ok(b)));
        assert!(o.read(2, 3).is_err() && o.read(1, 0).is_err(), "past the end, and a stage not written");
        for out in [i32::MAX as i64 + 1, i32::MIN as i64 - 1] {
            assert!(matches!(o.write(2, 0, &[vec![0, out, 0]]), Err(ByLayerError::Machine(_))), "{out}");
        }
    }

    /// **Tiles.** The layers and the draws both cross a tile's edge, inside a trench (K = 1000), at its end (K = 3) and
    /// with trenches that end inside one (K = 4). The replay finds what the whole-model replay finds, with its digests: on
    /// the honest claim at tiles of 1, 3 and 4 passes and the default; on a token substituted at each draw, at 3 and the
    /// default; and on a wrong root in each trench, whose passes are the honest claim's, at 3.
    #[test]
    fn a_claim_longer_than_a_tile_replays_the_same() {
        let model = load_model_rooted();
        let start = model.new_state();
        let pieces = piece_loader(&model.cfg);
        assert_eq!(model.replay_tile(), 128, "the premise: the default tile holds the whole claim");
        for k in [1000u64, 3, 4] {
            let r = honest_run(&model, k);
            let mut claims = vec![(r.posts.clone(), vec![1usize, 3, 4, 128])];
            for j in 0..r.posts.len() {
                let mut posts = r.posts.clone();
                posts[j].ops_root[0] ^= 1;
                claims.push((posts, vec![3]));
                for i in 0..r.posts[j].tokens.len() {
                    let mut posts = r.posts.clone();
                    posts[j].tokens[i] = (posts[j].tokens[i] + 1) % 1000;
                    claims.push((posts, vec![3, 128]));
                }
            }
            for (i, (posts, at)) in claims.iter().enumerate() {
                let want = replay_posts_kept(&model, &r.request, posts, &start).expect("a replay");
                assert_eq!(want.is_none(), i == 0, "K = {k}: the premise: every claim but the first is false");
                for &tile in at {
                    let load = |piece: &Piece| {
                        let mut model = pieces(piece)?;
                        if tile != 128 {
                            model.set_backend(Box::new(Tile(tile)));
                        }
                        Ok(model)
                    };
                    let dir = ScratchDir::new();
                    let (got, found) = replay_posts(&load, &model.cfg, &dir.0, Keep::Comparison, &r.request, posts, &start).expect("a replay");
                    let on_read = (0..model.cfg.num_hidden_layers).filter_map(|l| if let LayerState::Mla(ms) = got.layer_start(&model, l) { Some(ms.lazy_kv) } else { None });
                    assert!(on_read.clone().count() > 0 && on_read.clone().all(|lazy| lazy), "an attention layer holds the rows a pass reads, not every pass's");
                    assert_eq!(found, want.as_ref().map(|w| w.divergence.clone()), "K = {k}, claim {i}, tile {tile}");
                    if let Some(w) = &want {
                        let j = crate::play::target_of(&w.divergence);
                        let j = match j {
                            Target::Trench(j) => j,
                            Target::Token(p) => p / k + 1,
                            Target::Score(_) => unreachable!("a token claim"),
                        };
                        assert_eq!((got.digests_before(j), got.digests(j)), (w.prev.clone(), w.digests.clone()), "K = {k}, claim {i}, tile {tile}: the digests");
                    }
                }
            }
        }
    }

    /// **A decision claim's evidence**, from the empty state and from an authorized start: the score's, and a trench's at
    /// every rule point of a game on it, are the whole-model replay's, and rule.
    #[test]
    fn a_decision_claims_evidence_is_the_same() {
        let model = load_model_rooted();
        let toks = tokens_rooted();
        let mut prefix = model.new_state();
        for &t in &toks[..3] {
            let _ = model.step(&mut prefix, t, &mut Sites::new());
        }
        // A start state read back from its bytes holds no derived row.
        let dims = crate::honest::dims_from_config(&model.cfg);
        let prefix = Snapshot::from_bytes(&Snapshot { pass: 0, state: prefix }.to_bytes(), &dims).expect("the prefix's bytes").state;
        let load = piece_loader(&model.cfg);
        let (mut scores, mut points, mut states) = (0, 0, 0);
        for (k, start) in [(1u64, model.new_state()), (3, model.new_state()), (4, prefix.clone()), (3, prefix)] {
            let request = DecisionRequest {
                start: Start { spec_root: kanonic_machine::spec::spec_hash(), model_root: TRUSTED, state_root: commit_state(&start).root },
                input_tokens: toks[3..7].to_vec(),
                options: vec![7, 11],
                temperature_q12: 4096,
                client_nonce: [3u8; 32],
                state_commit_interval: k,
            };
            let mut authorized = AuthorizedStartRoots::new();
            if start.pos != 0 {
                authorized.add(request.start.root(), start.pos);
            }
            let (posts, last) = decision_posts(&model, &request, &start).expect("the honest posts");
            let mut score = last.score.clone();
            (score[0], score[1]) = if score[0] > 0 { (score[0] - 1, score[1] + 1) } else { (score[0] + 1, score[1] - 1) };
            for last in [last.clone(), DecisionPost { score, ..last.clone() }] {
                let mut stream = DecisionStream::new(request.clone()).expect("an admitted cadence");
                posts.iter().for_each(|p| stream.accept(p.clone()).expect("a trench before the last"));
                stream.accept_last(last).expect("the last post");
                let dir = ScratchDir::new();
                let (r, found) = replay_decision(&load, &model.cfg, &dir.0, Keep::Evidence, &request, &stream, &start).expect("a replay");
                assert_eq!(found, crate::posts::replay_decision(&model, &request, &stream, &start).expect("a replay"), "K = {k}");
                // The score game.
                let mut game = ScoreGame::open(&stream, &TRUSTED, &model.cfg, &authorized).expect("the score's game");
                let (j, digests, values) = decision_last_trench(&model, &request, &start).expect("a replay");
                assert_eq!(j, game.trench());
                let prev = TrenchDigests::of_state(&start);
                let own = OwnTrench { data: digests.data(), values: &values, start: &start, prev: prev.data() };
                let want = evidence_for_token(game.shape(), &own, game.known(), game.passes().end - 1 - game.passes().start);
                let got = r.score_evidence(&game).expect("this machine's files");
                assert_eq!(got, want, "K = {k}: the score's evidence");
                let ruled = game.submit(&model, &got);
                assert!(matches!((&found, &ruled), (None, Ok(Ok(Outcome::Refuted { .. }))) | (Some(_), Ok(Ok(Outcome::Fraud { what: "score", .. })))), "K = {k}: {ruled:?}");
                scores += 1;
                if found.is_some() {
                    continue;
                }
                // The tree game on each trench, at the first and the last branch of every node.
                for j in 1..=stream.trenches() {
                    let (at_start, own) = decision_trench(&model, &request, &start, j).expect("a replay");
                    let prev = if j == 1 { TrenchDigests::of_state(&start) } else { decision_trench(&model, &request, &start, j - 1).expect("a replay").1 };
                    assert_eq!((r.digests_before(j), r.digests(j)), (prev.clone(), own.clone()), "K = {k}, trench {j}");
                    let mut open = vec![Game::open_decision(&stream, &TRUSTED, &model.cfg, &authorized, Target::Trench(j)).expect("a trench's game")];
                    while let Some(mut g) = open.pop() {
                        match g.phase() {
                            Phase::AwaitReveal { .. } => {
                                let reveal = defender_reveal(&g, &own).expect("a reveal");
                                g.reveal(&reveal).expect("an honest reveal authenticates");
                                open.push(g);
                            }
                            Phase::AwaitPoint { branches } => {
                                for i in BTreeSet::from([0, branches.len() - 1]) {
                                    let mut h = g.clone();
                                    h.point(i).expect("a branch");
                                    open.push(h);
                                }
                            }
                            Phase::AwaitEvidence { at } => {
                                let want = crate::play::evidence(&g, &model, &Held { start: &at_start, prev: &prev, digests: &own }).expect("the evidence");
                                assert_eq!(r.evidence(&g, &prev, &own).expect("this machine's files"), Some(want.clone()), "K = {k}, trench {j}: {at:?}");
                                assert_eq!(g.submit(&model, &want), Ok(Ok(Outcome::Refuted { trench: j, at })));
                                points += 1;
                                states += usize::from(want.pre.is_some());
                            }
                            Phase::Ruled(o) => unreachable!("a ruled game is not played on: {o:?}"),
                        }
                    }
                }
            }
        }
        assert!(scores == 8 && points >= 20 && states >= 5, "the premise: {scores} scores, {points} rule points, {states} of them with a state");
    }

    /// **Five of K3.1 Pro's layers through this replay's steps**, against a stream `kanonic-tools stream` kept: the
    /// embedding, then each layer named, from the kept inputs; every output vector is the kept one. Then a game's
    /// evidence from each layer: its state at a trench's start and its post-attention residual, which check themselves
    /// against the first run's digests. In `out/k31-real`: `shards`, the checkpoint directory (its config, its index and
    /// the shards at hand), `stream`, a directory of `s0.bin` to `s93.bin` (`kanonic-tools stream`), and
    /// `tokens.json`, the token file the stream was made from.
    #[cfg(unix)]
    #[test]
    #[ignore = "needs K3.1 Pro's shards and a kept stream (out/k31-real)"]
    fn the_real_layers_give_the_kept_stream() {
        const PASSES: usize = 16;
        const K: u64 = 5;
        // The layers whose shards are at hand here.
        const LAYERS: [usize; 5] = [0, 1, 12, 13, 92];
        let real = crate::honest::repo_root().join("out/k31-real");
        let (shards, stream) = (real.join("shards"), real.join("stream"));
        let cfg = K3Config::from_file(&shards.join("config.json")).expect("config");
        // Stage `s` of the first passes: the residual is the first vector of a token's record.
        let kept = |s: usize| -> Vec<Vec<i64>> {
            let file = File::open(stream.join(format!("s{s}.bin"))).expect("a kept stage");
            let word = |at: u64| {
                let mut b = [0u8; 8];
                file.read_exact_at(&mut b, at).expect("a word");
                u64::from_le_bytes(b)
            };
            assert!(word(8) as usize >= PASSES && word(16) as usize == cfg.hidden_size, "the premise: stage {s} holds the passes");
            let mut at = 24;
            (0..PASSES)
                .map(|_| {
                    let snapshots = word(at);
                    let mut bytes = vec![0u8; cfg.hidden_size * 8];
                    file.read_exact_at(&mut bytes, at + 8).expect("a vector");
                    at += 8 + (1 + snapshots) * bytes.len() as u64;
                    bytes.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().expect("eight bytes"))).collect()
                })
                .collect()
        };
        let ids: serde_json::Value = serde_json::from_slice(&std::fs::read(real.join("tokens.json")).expect("the stream's tokens")).expect("json");
        let tokens: Vec<usize> = ids["ids"].as_array().expect("ids").iter().take(PASSES).map(|x| x.as_u64().expect("an id") as usize).collect();
        let load = |piece: &Piece| Model::new(cfg.clone(), kanonic_load::weights::load_weights_with(&shards, &cfg, &piece.options())?, kanonic_machine::lut::Luts::from_spec());
        let start = State::empty_for(&cfg);
        let trenches = (PASSES as u64).div_ceil(K) as usize;
        assert_eq!(tokens.len(), PASSES, "the premise: the token file holds the passes");
        for l in LAYERS {
            let dir = ScratchDir::new();
            let committed = commit_state(&start);
            let mut r = Replay {
                cfg: &cfg,
                load: &load,
                outputs: Outputs { dir: dir.0.clone(), width: cfg.hidden_size, files: BTreeMap::new() },
                start: &start,
                start_digests: TrenchDigests { traces: Vec::new(), position: committed.position, layer_roots: committed.layer_roots() },
                tokens: tokens.clone(),
                k: K,
                n: PASSES as u64,
                traces: Vec::new(),
                roots: vec![vec![[0; DIGEST]; l]; trenches],
            };
            let mut c = ChunkTraceCollector::new(PASSES);
            // Layer 0 starts from the embedding this machine makes; a later one from the kept stages before it.
            if l == 0 {
                r.embed(&mut c).expect("the embedding");
                assert!((0..PASSES).map(|p| r.outputs.read(0, p).expect("written")).eq(kept(0)), "the embedding is the kept one");
            } else {
                let read = attn_input_stages(cfg.attn_res_block_size, l);
                for s in 0..=l {
                    let vectors = kept(s);
                    for (p, v) in vectors.iter().enumerate() {
                        if s > 0 {
                            c.push(TraceAt::Mid(s - 1), p, &[]);
                        }
                        c.push(TraceAt::Out(s), p, v);
                    }
                    if read.contains(&s) {
                        r.outputs.write(s, 0, &vectors).expect("this machine's disk");
                    }
                }
            }
            let clock = std::time::Instant::now();
            r.layer(l, Keep::Evidence, &mut c).expect("the layer");
            let took = clock.elapsed().as_secs_f64();
            let want = kept(l + 1);
            for (p, want) in want.iter().enumerate() {
                assert!(r.outputs.read(l + 1, p).expect("written") == *want, "layer {l}, pass {p}: the output is the kept one");
            }
            assert!(want[0] != want[1] && want[0] != kept(l)[0], "the premise: the vectors differ from pass to pass and from the input");
            for s in l + 1..cfg.num_hidden_layers {
                for p in 0..PASSES {
                    c.push(TraceAt::Mid(s), p, &[]);
                    c.push(TraceAt::Out(s + 1), p, &[]);
                }
            }
            r.traces = c.into_digests(cfg.num_hidden_layers);
            let clock = std::time::Instant::now();
            r.state_at(l, 2 * K).expect("the state at the third trench's start");
            r.mid(l, 2 * K as usize + 1).expect("the third trench's second residual");
            println!("LAYER {l}: {PASSES} passes in {took:.1} s with the load, equal to the kept stream; a state and a residual in {:.1} s", clock.elapsed().as_secs_f64());
        }
    }
}
