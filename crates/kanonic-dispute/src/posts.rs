//! **The posts.** An operator publishes a claim as it streams, one post per trench of `K` passes, on a
//! chain that stores, orders and addresses them:
//!
//! ```text
//! post 0        the request (request::InferenceRequest; its root seeds the sampler)
//! trench j      the passes (j − 1)·K … min(j·K, n) − 1, for j = 1 … m, m = ⌈n / K⌉, n = |input| + |output|
//! ops_root_j    record(TRENCH_OPS, [list(TRACES, the trench's R_p), the state root after its last pass])
//! post j        (j, the token ids the trench's passes draw, ops_root_j)
//! post root     record(TRENCH_POST, [u64_leaf(j), tokens(ids), ops_root_j])
//! derived root  list(TRENCH_POSTS, [request root, post root 1, …, post root j])    never posted
//! ```
//!
//! Pass `p` draws when `|input| − 1 ≤ p < n − 1`: the last pass consumes the last token and draws nothing, so the last
//! post can carry no id at all (the stop token drawn on a trench's last pass, or the output cap reached on a boundary).
//! [`PostStream`] checks each post against public data as it arrives; whether the posts are TRUE is what replaying
//! them decides ([`replay_posts`]).

use crate::request::{tokens_root, DecisionRequest, InferenceRequest, RequestError, MAX_STATE_COMMIT_INTERVAL, MEDIA_TOKENS};
use crate::layout::TrenchDigests;
use crate::refusal::Refusal;
use crate::trace::ChunkTraceCollector;
use kanonic_machine::model::Model;
use kanonic_machine::sampler::sample;
use kanonic_machine::sites::Sites;
use kanonic_machine::state::State;
use kanonic_tree::merkle::DIGEST;
use kanonic_tree::rules::{self, from_words, Digest as Bytes32};

/// One trench's post: its index (from 1), the token ids its passes draw, and its operations root.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TrenchPost {
    pub index: u64,
    pub tokens: Vec<usize>,
    pub ops_root: Bytes32,
}

impl TrenchPost {
    /// `record(TRENCH_POST, [u64_leaf(index), tokens(ids), ops_root])`.
    pub fn root(&self) -> Bytes32 {
        rules::record_root(kanonic_tags::TRENCH_POST, &[rules::u64_leaf(self.index), tokens_root(&self.tokens), self.ops_root])
    }
}

/// `record(TRENCH_OPS, [list(TRACES, trace_roots), state_root])`: a trench's traces, and the state after its last pass.
pub fn ops_root(trace_roots: &[[u64; DIGEST]], state_root: &[u64; DIGEST]) -> Bytes32 {
    let traces = rules::list_root(kanonic_tags::TRACES, &trace_roots.iter().map(from_words).collect::<Vec<_>>());
    rules::record_root(kanonic_tags::TRENCH_OPS, &[traces, from_words(state_root)])
}

/// **A kept trench's operations root**: what its digests fold to (each pass's trace root, and the state root from its
/// position and layer roots). A defender compares it with the POSTED `ops_root` before answering from a kept file: a file
/// that folds elsewhere is not this claim's trench (damaged, or an earlier run's), and no reveal from it can be accepted.
pub fn compute_kept_ops_root(d: &TrenchDigests) -> Bytes32 {
    let traces: Vec<[u64; DIGEST]> = d.traces.iter().map(|t| t.root()).collect();
    ops_root(&traces, &crate::state_tree::state_root_of_layers(d.position, &d.layer_roots))
}

/// The root derived over the request and the posts so far, in index order: `list(TRENCH_POSTS, [request root, post
/// roots …])`. Never posted; anyone computes it.
pub fn derived_root(request: &InferenceRequest, posts: &[TrenchPost]) -> Bytes32 {
    derived_root_of(&request.root(), posts)
}

/// [`derived_root`] from the request's root.
pub fn derived_root_of(request_root: &Bytes32, posts: &[TrenchPost]) -> Bytes32 {
    let items: Vec<Bytes32> = std::iter::once(*request_root).chain(posts.iter().map(TrenchPost::root)).collect();
    rules::list_root(kanonic_tags::TRENCH_POSTS, &items)
}

/// The passes of trench `j` (from 1) of a claim of `n` passes at cadence `k`.
pub fn trench_passes(j: u64, k: u64, n: u64) -> std::ops::Range<u64> {
    let a = (j - 1) * k;
    a..(j * k).min(n)
}

/// Post 0's check, before any output: the request's fields alone (spec §8.4). Admitted exactly when every rule holds;
/// otherwise a [`Refusal`] whose hint names one failing rule (which one, when several fail, is not specified: the rules
/// are checked here in the spec's listing, one allowed order). `vocab_size` and the roots are the verifier's own.
pub fn verify_request(
    r: &InferenceRequest,
    my_spec_root: &Bytes32,
    my_model_root: &Bytes32,
    empty_state_root: &[u64; DIGEST],
    authorized_start_roots: &crate::start_roots::AuthorizedStartRoots,
    vocab_size: u64,
) -> Result<(), Refusal<RequestError>> {
    if &r.start.spec_root != my_spec_root {
        return Err(RequestError::SpecRoot.into());
    }
    if &r.start.model_root != my_model_root {
        return Err(RequestError::ModelRoot.into());
    }
    if &r.start.state_root != empty_state_root && !authorized_start_roots.contains(&r.start.root()) {
        return Err(RequestError::StartRoot.into());
    }
    let k = r.state_commit_interval;
    if k == 0 || k > MAX_STATE_COMMIT_INTERVAL {
        return Err(RequestError::Cadence.into());
    }
    if r.sampler_params().is_err() {
        return Err(RequestError::Sampler.into());
    }
    if r.input_tokens.is_empty() {
        return Err(RequestError::EmptyInput.into());
    }
    if r.input_tokens.len() > crate::wire::MAX_CLAIM_POSITIONS {
        return Err(RequestError::InputTooLong { got: r.input_tokens.len() as u64 }.into());
    }
    if let Some(position) = r.input_tokens.iter().position(|t| MEDIA_TOKENS.contains(t)) {
        return Err(RequestError::MediaToken { position: position as u64, id: r.input_tokens[position] as u64 }.into());
    }
    if let Some((position, &id)) = r.input_tokens.iter().enumerate().find(|&(_, &t)| t as u64 >= vocab_size) {
        return Err(RequestError::TokenOutOfVocab { position: position as u64, id: id as u64 }.into());
    }
    Ok(())
}

/// A failing rule of a post: a refusal's HINT ([`Refusal`]; spec §8.5). Each names the post's index.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PostError {
    /// Not the next index: the posts are accepted as a contiguous prefix, in order.
    Index { want: u64, got: u64 },
    /// The stream is already complete.
    AfterEnd { index: u64 },
    /// A trench that ends before the reply must draw one id per drawing pass; the trench that holds the end draws up to
    /// it, and every later post draws none.
    Count { index: u64, want: u64, got: u64 },
    /// An id at or above the verifier's vocabulary.
    TokenOutOfVocab { index: u64, id: u64 },
    /// An id after the stop token (the stop token is the reply's last id).
    AfterStop { index: u64 },
    /// More ids than the request's `max_output_tokens`.
    TooLong { index: u64 },
}

/// The posts accepted so far, checked one at a time against public data: the request (already checked by
/// [`verify_request`]), the verifier's stop token and vocabulary.
pub struct PostStream {
    request: InferenceRequest,
    stop: Option<usize>,
    vocab_size: u64,
    posts: Vec<TrenchPost>,
    output: Vec<usize>,
    /// The number of passes `n`, once the reply's end is known.
    n: Option<u64>,
}

/// The cadence a stream and a replay divide by: `1 ..= MAX_STATE_COMMIT_INTERVAL` (spec §8.4, rule 3). A stream or a
/// replay of a request no one admitted refuses any other, rather than divide by zero or wrap.
pub(crate) fn cadence_ok(k: u64) -> bool {
    (1..=crate::request::MAX_STATE_COMMIT_INTERVAL).contains(&k)
}

impl PostStream {
    /// A stream for `request`'s posts. The request should be ADMITTED first ([`verify_request`]); whether it was or not,
    /// a cadence outside `1 ..= 1024` is refused here (`Cadence`), since every count of the stream divides by it.
    pub fn new(request: InferenceRequest, stop: Option<usize>, vocab_size: u64) -> Result<PostStream, Refusal<RequestError>> {
        if !cadence_ok(request.state_commit_interval) {
            return Err(RequestError::Cadence.into());
        }
        let mut s = PostStream { request, stop, vocab_size, posts: Vec::new(), output: Vec::new(), n: None };
        if s.request.max_output_tokens == 0 {
            s.n = Some(s.request.input_tokens.len() as u64);
        }
        Ok(s)
    }

    /// The request the posts answer.
    pub fn request(&self) -> &InferenceRequest {
        &self.request
    }

    /// The posts accepted so far.
    pub fn posts(&self) -> &[TrenchPost] {
        &self.posts
    }

    /// Every consumed token the accepted posts fix: the input, then the posted ids.
    pub fn tokens(&self) -> Vec<usize> {
        self.request.input_tokens.iter().chain(&self.output).copied().collect()
    }

    /// The passes of the accepted trench `j` (from 1): `K` of them, or fewer in the trench that holds the reply's end
    /// (known once that trench's post is accepted). `None` for a trench not accepted.
    pub fn trench_passes(&self, j: u64) -> Option<std::ops::Range<u64>> {
        if j == 0 || j > self.posts.len() as u64 {
            return None;
        }
        let k = self.request.state_commit_interval;
        Some((j - 1) * k..(j * k).min(self.n.unwrap_or(u64::MAX)))
    }

    /// The reply's ids so far.
    pub fn output(&self) -> &[usize] {
        &self.output
    }

    /// The number of passes, once the end is known.
    pub fn passes(&self) -> Option<u64> {
        self.n
    }

    /// Every post the reply has: the end is known and posts 1 … ⌈n / K⌉ are accepted.
    pub fn is_complete(&self) -> bool {
        self.n.is_some_and(|n| self.posts.len() as u64 == n.div_ceil(self.request.state_commit_interval))
    }

    /// Accept the next post, exactly when every rule of spec §8.5 holds; otherwise refuse it, with a hint naming one
    /// failing rule (nothing changes). Each rule is judged for the stream's next trench `j`.
    pub fn accept(&mut self, post: TrenchPost) -> Result<(), Refusal<PostError>> {
        let j = self.posts.len() as u64 + 1;
        if self.is_complete() {
            return Err(PostError::AfterEnd { index: post.index }.into());
        }
        if post.index != j {
            return Err(PostError::Index { want: j, got: post.index }.into());
        }
        let k = self.request.state_commit_interval;
        let input = self.request.input_tokens.len() as u64;
        let got = post.tokens.len() as u64;
        if let Some(&id) = post.tokens.iter().find(|&&t| t as u64 >= self.vocab_size) {
            return Err(PostError::TokenOutOfVocab { index: j, id: id as u64 }.into());
        }
        if self.n.is_some() {
            // The reply has ended: the remaining trench(es) consume its last token and draw nothing.
            if got != 0 {
                return Err(PostError::Count { index: j, want: 0, got }.into());
            }
        } else {
            // The trench's drawing passes, if the reply does not end in it: p in [(j − 1)·K, j·K) with p + 1 ≥ |input|.
            let first = ((j - 1) * k).max(input.saturating_sub(1));
            let full = (j * k).saturating_sub(first);
            let left = self.request.max_output_tokens - self.output.len() as u64;
            let want = full.min(left);
            if got > want && got > left {
                return Err(PostError::TooLong { index: j }.into());
            }
            if let Some(i) = post.tokens.iter().position(|&t| Some(t) == self.stop) {
                if i + 1 != post.tokens.len() {
                    return Err(PostError::AfterStop { index: j }.into());
                }
            } else if got != want {
                return Err(PostError::Count { index: j, want, got }.into());
            }
            if got > want {
                return Err(PostError::Count { index: j, want, got }.into());
            }
        }
        self.output.extend_from_slice(&post.tokens);
        let ended = (self.stop.is_some() && self.output.last().copied() == self.stop) || self.output.len() as u64 == self.request.max_output_tokens;
        if self.n.is_none() && ended {
            self.n = Some(input + self.output.len() as u64);
        }
        self.posts.push(post);
        Ok(())
    }
}

/// Where a replay of the posts first disagrees, by trench. Within a trench the operations root is compared first: a
/// trace or state that differs there may precede a differing token, and only the game's descent places it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PostsDivergence {
    /// The trench's operations root differs (`first_token`: the first drawn token that also differs, if any).
    Ops { trench: u64, first_token: Option<u64> },
    /// The operations root agrees, and the token drawn at `pass` differs.
    Token { trench: u64, pass: u64, claimed: usize, ours: usize },
}

/// Why a replay of the posts was not made.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PostsReplayError {
    /// The start state given is not the request's start.
    Start,
    /// The request's sampler fields do not parse.
    Sampler,
    /// No such trench of the claim.
    Trench,
    /// The request's cadence is outside `1 ..= 1024`: a request no one admitted.
    Cadence,
    /// A sampled draw falls past the 32-bit block counter (spec §7): a claim past `2^32` passes.
    Counter,
}

/// What a replay keeps of the first trench it disagrees with: what the game's challenger plays from
/// ([`crate::play`]). No trace value is kept.
#[derive(Clone, Debug)]
pub struct Diverged {
    pub divergence: PostsDivergence,
    /// The replay's state at that trench's start.
    pub start: State,
    /// The replay's digests of the trench before it (the start state's, with no trace, for trench 1).
    pub prev: TrenchDigests,
    /// The replay's own digests of the trench.
    pub digests: TrenchDigests,
}

/// **The challenger's replay of the posts**, teacher-forced over their own tokens from `start` (the request's start
/// state: the empty state, or an authorized start's). `None` when every trench reproduces. The request is taken as
/// admitted: [`verify_request`] runs first and refuses an empty input, which would leave the first id uncompared.
pub fn replay_posts(model: &Model, request: &InferenceRequest, posts: &[TrenchPost], start: &State) -> Result<Option<PostsDivergence>, PostsReplayError> {
    Ok(replay_posts_kept(model, request, posts, start)?.map(|d| d.divergence))
}

/// [`replay_posts`], keeping what the game about the first differing trench needs: the ONE replay of the posts.
pub fn replay_posts_kept(model: &Model, request: &InferenceRequest, posts: &[TrenchPost], start: &State) -> Result<Option<Diverged>, PostsReplayError> {
    if !cadence_ok(request.state_commit_interval) {
        return Err(PostsReplayError::Cadence);
    }
    if crate::state_tree::commit_state(start).root != request.start.state_root {
        return Err(PostsReplayError::Start);
    }
    let params = request.sampler_params().map_err(|_| PostsReplayError::Sampler)?;
    let seed = request.sampler_seed();
    let input = request.input_tokens.len() as u64;
    let tokens: Vec<usize> = request.input_tokens.iter().copied().chain(posts.iter().flat_map(|p| p.tokens.iter().copied())).collect();
    let n = tokens.len() as u64;
    let k = request.state_commit_interval;
    let mut state = if start.pos == 0 { start.clone() } else { crate::honest::own_pre_state(model, start) };
    let mut sites = Sites::new();
    let mut prev = TrenchDigests::of_state(&state);
    let tile = model.replay_tile();
    for post in posts {
        let passes = trench_passes(post.index, k, n);
        let at_start = state.clone();
        let mut traces = Vec::with_capacity((passes.end - passes.start) as usize);
        let mut first_token = None;
        // The trench as ONE layer-major prefill, in tiles of `model.replay_tile()` tokens (128, or the backend's:
        // 2,048 on the FP64 route, which pays from long chunks only), not a pass at a time: the challenger is
        // the prefill-shaped side (spec §9). Every per-pass digest and logits vector is the per-pass path's, so the
        // rulings cannot change; the head's product batches where the backend offers it.
        let layers = model.cfg.num_hidden_layers;
        let (lo, hi) = (passes.start as usize, passes.end as usize);
        let mut base = lo;
        while base < hi {
            let n_tok = (hi - base).min(tile);
            let mut c = ChunkTraceCollector::new(n_tok);
            let mut sink = |at: kanonic_machine::model::TraceAt, t: usize, v: &[i64]| c.push(at, t, v);
            let logits = model.step_chunk_with(&mut state, &tokens[base..base + n_tok], &mut sites, None, Some(&mut sink));
            drop(sink);
            for (i, d) in c.digests(layers).iter().enumerate() {
                let p = (base + i) as u64;
                if p + 1 >= input && p + 1 < n && first_token.is_none() {
                    // The request-local pass index is the sampler's counter (spec §7.2).
                    let ours = sample(&logits[i], &params, &seed, p, &model.luts, &mut sites).map_err(|_| PostsReplayError::Counter)?.token;
                    if ours != tokens[(p + 1) as usize] {
                        first_token = Some((p, tokens[(p + 1) as usize], ours));
                    }
                }
                traces.push(d.clone());
            }
            base += n_tok;
        }
        // A device holds the KDA states while it steps: they come back before the state is read (`Model::sync_state`;
        // nothing to do on the CPU). Reading one that is still on the device panics, by design.
        model.sync_state(&mut state);
        let end = crate::state_tree::commit_state(&state);
        let ours = ops_root(&traces.iter().map(|t| t.root()).collect::<Vec<_>>(), &end.root);
        let digests = TrenchDigests { traces, position: end.position, layer_roots: end.layers.iter().map(|l| l.root()).collect() };
        let divergence = if ours != post.ops_root {
            Some(PostsDivergence::Ops { trench: post.index, first_token: first_token.map(|t| t.0) })
        } else {
            first_token.map(|(pass, claimed, ours)| PostsDivergence::Token { trench: post.index, pass, claimed, ours })
        };
        if let Some(divergence) = divergence {
            return Ok(Some(Diverged { divergence, start: at_start, prev, digests }));
        }
        prev = digests;
    }
    Ok(None)
}

// ———————————————————————————————— the token check ————————————————————————————————

/// What [`check_tokens`] found.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TokenCheck {
    /// The draws compared with their posted ids, a mismatching one included.
    pub checked: u64,
    /// The passes counted, whatever `chunk`: on a full match every pass that draws (the last id's own pass is not run);
    /// on a mismatch the passes up to the one whose draw differs, that one included. The chunk holding a mismatch was
    /// stepped whole, past this count.
    pub passes: u64,
    /// The FIRST draw that is not the posted id: `(pass, posted, drawn)`. `pass` is the request-local index of the pass
    /// that draws; the id it draws is the output's id number `pass + 1 − |input|`, counted from 0.
    pub mismatch: Option<(u64, usize, usize)>,
    /// The BLAKE3 digest of the run's Sites (their `Debug` text): two runs of one check on two devices, or chunked and
    /// not, agree on it when they recorded the same observations (a diagnostic, in no protocol byte).
    pub sites_digest: [u8; 32],
}

/// The digest [`TokenCheck::sites_digest`] holds.
pub fn sites_digest(sites: &Sites) -> [u8; 32] {
    *blake3::hash(format!("{sites:?}").as_bytes()).as_bytes()
}

/// Why a list of ids cannot be the output of a reply to a request, whatever the machine computes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutputError {
    /// No id: there is no draw to check, and a check of nothing is not a match.
    Empty,
    /// The id at `at` is outside the vocabulary.
    OutOfVocab { at: usize, id: u64 },
    /// More ids than the request's `max_output_tokens`.
    TooLong { max: u64, got: u64 },
    /// An id follows the stop token, which ends a reply. `at` is the stop token's place.
    AfterStop { at: usize },
}

/// The public rules an output obeys (spec §8.5, without the trenches): `Ok(ended)`, `ended` when the list ends as a
/// reply ends (the stop token last, or `max_output_tokens` ids). [`PostStream`] applies the same rules to posts, post
/// by post; this is for an output that did not come as posts, and for the one question a prefix leaves open.
pub fn admit_output(request: &InferenceRequest, stop: Option<usize>, vocab_size: u64, output: &[usize]) -> Result<bool, OutputError> {
    if output.is_empty() {
        return Err(OutputError::Empty);
    }
    if let Some(at) = output.iter().position(|&t| t as u64 >= vocab_size) {
        return Err(OutputError::OutOfVocab { at, id: output[at] as u64 });
    }
    if output.len() as u64 > request.max_output_tokens {
        return Err(OutputError::TooLong { max: request.max_output_tokens, got: output.len() as u64 });
    }
    let stopped = stop.and_then(|s| output.iter().position(|&t| t == s));
    if let Some(at) = stopped.filter(|&at| at + 1 != output.len()) {
        return Err(OutputError::AfterStop { at });
    }
    Ok(stopped.is_some() || output.len() as u64 == request.max_output_tokens)
}

/// **The token check**: is `output` what the machine draws for `request`? Teacher-forced over the input and the output
/// from `start`, in chunks of `chunk` passes: at every pass whose successor is an output id, this run's own draw (spec
/// §7.2, on its own logits, the counter the request-local pass index) is compared with that id. The first one that
/// differs ends the run.
///
/// It reads no trench: the chunks are the caller's, whatever the request's cadence, no digest is computed and no state
/// is committed. So it says nothing of a claim's operations roots (right ids under a wrong root are a match here), and
/// a mismatch does not name the trench a game is opened on: [`replay_posts`] does both. The last id's own pass is not
/// run (it draws nothing that is in `output`). `output` is taken as given: [`admit_output`], or a [`PostStream`], is
/// what says a list can be a reply at all. The request is taken as admitted too: [`verify_request`] runs first and
/// refuses an empty input, which would leave the first id uncompared.
pub fn check_tokens(model: &Model, request: &InferenceRequest, output: &[usize], start: &State, chunk: usize) -> Result<TokenCheck, PostsReplayError> {
    if crate::state_tree::commit_state(start).root != request.start.state_root {
        return Err(PostsReplayError::Start);
    }
    let params = request.sampler_params().map_err(|_| PostsReplayError::Sampler)?;
    let seed = request.sampler_seed();
    let input = request.input_tokens.len();
    let tokens: Vec<usize> = request.input_tokens.iter().copied().chain(output.iter().copied()).collect();
    // Pass p consumes token p and draws token p + 1. The last token's own pass draws nothing posted.
    let last = tokens.len().saturating_sub(1);
    let mut state = if start.pos == 0 { start.clone() } else { crate::honest::own_pre_state(model, start) };
    let mut sites = Sites::new();
    let chunk = chunk.max(1);
    let (mut base, mut checked) = (0usize, 0u64);
    while base < last {
        let n_tok = (last - base).min(chunk);
        let logits = model.step_chunk(&mut state, &tokens[base..base + n_tok], &mut sites, None);
        // The chunk's draws: each pass's draw reads only its own logits and its own counter (the request-local
        // pass index, spec §7.2), so they run in parallel, each with its own Sites. Then, IN PASS ORDER, each is counted,
        // its Sites merged and it is compared, up to the first that differs: the verdict and the Sites are the serial
        // loop's (`Sites::merge` is order-free).
        let luts = &model.luts;
        let drawn: Vec<(usize, Result<usize, kanonic_machine::sampler::DrawPastCounter>, Sites)> = kanonic_load::par::par_chunks_min(logits.len(), 1, |rg| {
            rg.filter(|&i| base + i + 1 >= input)
                .map(|i| {
                    let mut s = Sites::new();
                    let ours = sample(&logits[i], &params, &seed, (base + i) as u64, luts, &mut s).map(|d| d.token);
                    (base + i, ours, s)
                })
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect();
        for (p, ours, s) in drawn {
            let ours = ours.map_err(|_| PostsReplayError::Counter)?;
            checked += 1;
            sites.merge(s);
            if ours != tokens[p + 1] {
                return Ok(TokenCheck { checked, passes: p as u64 + 1, mismatch: Some((p as u64, tokens[p + 1], ours)), sites_digest: sites_digest(&sites) });
            }
        }
        base += n_tok;
    }
    Ok(TokenCheck { checked, passes: last as u64, mismatch: None, sites_digest: sites_digest(&sites) })
}

// ———————————————————————————————— the decision claim (spec §8.8) ————————————————————————————————

/// `list(DECISION_SCORE, the Q0.16 probabilities as u64 leaves)`: the score leaf, in the request's option order.
pub fn score_root(probs: &[u32]) -> Bytes32 {
    rules::list_root(
        kanonic_tags::DECISION_SCORE,
        &probs.iter().map(|&p| rules::u64_leaf(p as u64)).collect::<Vec<_>>(),
    )
}

/// A decision claim's LAST post: the trench's operations root and the score, in the request's option order. The posts
/// before it are the prompt-only trenches' ([`TrenchPost`] with no ids); this one carries the one scored pass.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecisionPost {
    pub index: u64,
    pub ops_root: Bytes32,
    /// Q0.16, one entry per option, in the request's order.
    pub score: Vec<u32>,
}

impl DecisionPost {
    /// `record(DECISION_POST, [u64_leaf(index), ops_root, score])`.
    pub fn root(&self) -> Bytes32 {
        rules::record_root(
            kanonic_tags::DECISION_POST,
            &[rules::u64_leaf(self.index), self.ops_root, score_root(&self.score)],
        )
    }
}

/// A failing rule of a decision claim's post: a refusal's HINT ([`Refusal`]; spec §8.8). Each names the post's index.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DecisionPostError {
    /// Not the next index: the posts are accepted as a contiguous prefix, in order.
    Index { want: u64, got: u64 },
    /// The stream is already complete.
    AfterEnd { index: u64 },
    /// A trench before the last must draw nothing: a decision claim is prompt-only.
    Ids { index: u64, got: u64 },
    /// The score's length is not the request's option count.
    ScoreLen { index: u64, want: u64, got: u64 },
    /// A probability above 65536 (Q0.16 of one).
    ScoreRange { index: u64, value: u64 },
    /// The probabilities do not sum to 65536 within the roundings (`|sum − 65536| ≤ len / 2`).
    ScoreSum { index: u64, sum: u64 },
}

/// A decision claim's posts accepted so far: the prompt-only trenches, then the last post with the score.
pub struct DecisionStream {
    request: DecisionRequest,
    posts: Vec<TrenchPost>,
    last: Option<DecisionPost>,
}

impl DecisionStream {
    /// A stream for a decision `request`'s posts. The request should be ADMITTED first
    /// ([`crate::request::verify_decision_request`]); whether it was or not, a cadence outside `1 ..= 1024` is refused
    /// here (`Cadence`), since the stream's trench count divides by it.
    pub fn new(request: DecisionRequest) -> Result<DecisionStream, Refusal<RequestError>> {
        if !cadence_ok(request.state_commit_interval) {
            return Err(RequestError::Cadence.into());
        }
        Ok(DecisionStream { request, posts: Vec::new(), last: None })
    }

    /// The request the posts answer.
    pub fn request(&self) -> &DecisionRequest {
        &self.request
    }

    /// `|input|`: the claim's passes (prompt-only).
    pub fn passes(&self) -> u64 {
        self.request.input_tokens.len() as u64
    }

    /// The number of posts the claim has: `⌈|input| / K⌉`.
    pub fn trenches(&self) -> u64 {
        self.passes().div_ceil(self.request.state_commit_interval)
    }

    /// The accepted posts before the last.
    pub fn posts(&self) -> &[TrenchPost] {
        &self.posts
    }

    /// The last post, once accepted.
    pub fn last(&self) -> Option<&DecisionPost> {
        self.last.as_ref()
    }

    /// Every post's root, in index order (the last one is the decision post's).
    pub fn roots(&self) -> Vec<Bytes32> {
        let mut v: Vec<Bytes32> = self.posts.iter().map(TrenchPost::root).collect();
        if let Some(l) = &self.last {
            v.push(l.root());
        }
        v
    }

    /// Accept a trench before the last: its index must be next and it must draw nothing. A refusal's hint names one
    /// failing rule.
    pub fn accept(&mut self, post: TrenchPost) -> Result<(), Refusal<DecisionPostError>> {
        let j = self.posts.len() as u64 + 1;
        if self.last.is_some() || j > self.trenches() {
            return Err(DecisionPostError::AfterEnd { index: post.index }.into());
        }
        if post.index != j {
            return Err(DecisionPostError::Index { want: j, got: post.index }.into());
        }
        if j == self.trenches() {
            return Err(DecisionPostError::Ids { index: j, got: post.tokens.len() as u64 }.into());
        }
        if !post.tokens.is_empty() {
            return Err(DecisionPostError::Ids { index: j, got: post.tokens.len() as u64 }.into());
        }
        self.posts.push(post);
        Ok(())
    }

    /// Accept the last post: its index must be the last, and the score must have one probability per option, each a
    /// Q0.16 value, summing to 65536 within the roundings.
    pub fn accept_last(&mut self, post: DecisionPost) -> Result<(), Refusal<DecisionPostError>> {
        let j = self.posts.len() as u64 + 1;
        if self.last.is_some() {
            return Err(DecisionPostError::AfterEnd { index: post.index }.into());
        }
        if post.index != j || j != self.trenches() {
            return Err(DecisionPostError::Index { want: self.trenches(), got: post.index }.into());
        }
        let want = self.request.options.len() as u64;
        let got = post.score.len() as u64;
        if got != want {
            return Err(DecisionPostError::ScoreLen { index: j, want, got }.into());
        }
        if let Some(&v) = post.score.iter().find(|&&p| p > 65536) {
            return Err(DecisionPostError::ScoreRange { index: j, value: v as u64 }.into());
        }
        let sum: u64 = post.score.iter().map(|&p| p as u64).sum();
        if sum.abs_diff(65536) > want / 2 {
            return Err(DecisionPostError::ScoreSum { index: j, sum }.into());
        }
        self.last = Some(post);
        Ok(())
    }

    /// The claim is complete: every trench and the last post are accepted.
    pub fn is_complete(&self) -> bool {
        self.last.is_some() && self.posts.len() as u64 + 1 == self.trenches()
    }
}

/// Where a replay of a decision claim first disagrees.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DecisionDivergence {
    /// A trench's operations root differs (its traces or its end state).
    Ops { post: u64 },
    /// The operations roots agree and the score differs.
    Score { post: u64, claimed: Vec<u32>, ours: Vec<u32> },
}

/// **The replay of a decision claim**: teacher-forced over the input, trench by trench, the trenches' operations roots
/// and the score at the last pass recomputed. `None` when every trench and the score reproduce. A wrong score is a
/// divergence here; the game's rule point (`crate::adjudicate`) recomputes it from evidence.
///
/// **A PREFIX is replayed** (a claim published so far): the trenches the stream holds are compared and the replay stops
/// at the first one it does not hold — a missing post is not a divergence, it is a trench not yet published. The score
/// is compared only when the last post is present, since it is the last pass's.
pub fn replay_decision(
    model: &Model,
    request: &DecisionRequest,
    stream: &DecisionStream,
    start: &State,
) -> Result<Option<DecisionDivergence>, PostsReplayError> {
    if !cadence_ok(request.state_commit_interval) {
        return Err(PostsReplayError::Cadence);
    }
    if crate::state_tree::commit_state(start).root != request.start.state_root {
        return Err(PostsReplayError::Start);
    }
    let params = request.sampler_params().map_err(|_| PostsReplayError::Sampler)?;
    let options: Vec<usize> = request.options.iter().map(|&o| o as usize).collect();
    let n = request.input_tokens.len() as u64;
    let k = request.state_commit_interval;
    let m = n.div_ceil(k);
    // The trenches the stream actually holds: the ordinary posts, plus the last one when it is published.
    let held = stream.posts().len() as u64 + u64::from(stream.last().is_some());
    if held == 0 {
        // Nothing published yet: there is nothing to compare (the request alone is a valid prefix).
        return Ok(None);
    }
    let mut state = if start.pos == 0 { start.clone() } else { crate::honest::own_pre_state(model, start) };
    let mut sites = Sites::new();
    let layers = model.cfg.num_hidden_layers;
    let tile = model.replay_tile() as u64;
    let mut own_score: Option<Vec<u32>> = None;
    for j in 1..=held {
        let passes = trench_passes(j, k, n);
        let mut traces: Vec<[u64; DIGEST]> = Vec::new();
        let mut base = passes.start;
        while base < passes.end {
            let n_tok = (passes.end - base).min(tile);
            let mut c = ChunkTraceCollector::new(n_tok as usize);
            let mut sink = |at: kanonic_machine::model::TraceAt, t: usize, v: &[i64]| c.push(at, t, v);
            let logits = model.step_chunk_with(
                &mut state,
                &request.input_tokens[base as usize..(base + n_tok) as usize],
                &mut sites,
                None,
                Some(&mut sink),
            );
            drop(sink);
            if base + n_tok == n {
                // The last pass's logits are the next token's distribution: the score is over them.
                own_score = Some(kanonic_machine::decision::score(logits.last().expect("a non-empty chunk"), &options, params, &model.luts, &mut sites).probs_q16);
            }
            traces.extend(c.digests(layers).iter().map(|d| d.root()));
            base += n_tok;
        }
        // A device holds the KDA states while it steps: they come back before the state is read (`Model::sync_state`;
        // nothing to do on the CPU). Reading one that is still on the device panics, by design.
        model.sync_state(&mut state);
        let end = crate::state_tree::commit_state(&state);
        let ours = ops_root(&traces, &end.root);
        let claimed = if j == m {
            stream.last().map(|p| p.ops_root)
        } else {
            stream.posts().get((j - 1) as usize).map(|p| p.ops_root)
        };
        if claimed != Some(ours) {
            return Ok(Some(DecisionDivergence::Ops { post: j }));
        }
    }
    // The last post is what carries the score; an incomplete stream has none to compare.
    let (Some(own), Some(post)) = (own_score, stream.last()) else {
        return Ok(None);
    };
    if own != post.score {
        return Ok(Some(DecisionDivergence::Score { post: post.index, claimed: post.score.clone(), ours: own }));
    }
    Ok(None)
}

/// **The operator's honest decision posts** for `request` from `start`: each trench's operations root and the score at
/// the last pass (the claim producer; [`replay_decision`] is the checker).
pub fn decision_posts(
    model: &Model,
    request: &DecisionRequest,
    start: &State,
) -> Result<(Vec<TrenchPost>, DecisionPost), PostsReplayError> {
    compute_decision_posts_with_trenches(model, request, start, &mut |_, _| {})
}

/// [`decision_posts`], handing each trench's digests to `keep` as the trench completes (its index, then what the
/// operator answers a dispute's reveals from: `kanonic claim --trenches-dir` writes them as `trench-<j>.bin`, as a token
/// claim's are). Nothing publishes them; one trench is held at a time.
pub fn compute_decision_posts_with_trenches(
    model: &Model,
    request: &DecisionRequest,
    start: &State,
    keep: &mut dyn FnMut(u64, TrenchDigests),
) -> Result<(Vec<TrenchPost>, DecisionPost), PostsReplayError> {
    if !cadence_ok(request.state_commit_interval) {
        return Err(PostsReplayError::Cadence);
    }
    if crate::state_tree::commit_state(start).root != request.start.state_root {
        return Err(PostsReplayError::Start);
    }
    let params = request.sampler_params().map_err(|_| PostsReplayError::Sampler)?;
    let options: Vec<usize> = request.options.iter().map(|&o| o as usize).collect();
    let n = request.input_tokens.len() as u64;
    let k = request.state_commit_interval;
    let m = n.div_ceil(k);
    let mut state = if start.pos == 0 { start.clone() } else { crate::honest::own_pre_state(model, start) };
    let mut sites = Sites::new();
    let layers = model.cfg.num_hidden_layers;
    let tile = model.replay_tile() as u64;
    let mut posts: Vec<TrenchPost> = Vec::new();
    for j in 1..=m {
        let passes = trench_passes(j, k, n);
        let mut traces: Vec<[u64; DIGEST]> = Vec::new();
        let mut kept: Vec<crate::trace::TraceDigests> = Vec::new();
        let mut score: Option<Vec<u32>> = None;
        let mut base = passes.start;
        while base < passes.end {
            let n_tok = (passes.end - base).min(tile);
            let mut c = ChunkTraceCollector::new(n_tok as usize);
            let mut sink = |at: kanonic_machine::model::TraceAt, t: usize, v: &[i64]| c.push(at, t, v);
            let logits = model.step_chunk_with(
                &mut state,
                &request.input_tokens[base as usize..(base + n_tok) as usize],
                &mut sites,
                None,
                Some(&mut sink),
            );
            drop(sink);
            if base + n_tok == n {
                score = Some(kanonic_machine::decision::score(logits.last().expect("a non-empty chunk"), &options, params, &model.luts, &mut sites).probs_q16);
            }
            let digests = c.digests(layers);
            traces.extend(digests.iter().map(|d| d.root()));
            kept.extend_from_slice(digests);
            base += n_tok;
        }
        // A device holds the KDA states while it steps: they come back before the state is read (`Model::sync_state`;
        // nothing to do on the CPU). Reading one that is still on the device panics, by design.
        model.sync_state(&mut state);
        let end = crate::state_tree::commit_state(&state);
        let ops = ops_root(&traces, &end.root);
        keep(j, TrenchDigests { traces: kept, position: end.position, layer_roots: end.layer_roots() });
        if j == m {
            return Ok((posts, DecisionPost { index: j, ops_root: ops, score: score.expect("the last pass is in the last trench") }));
        }
        posts.push(TrenchPost { index: j, tokens: Vec::new(), ops_root: ops });
    }
    unreachable!("the last trench returns")
}

/// **A decision claim's trench, replayed from `start`**: the state at its first pass and its digests. The tree game's
/// parties use it (a decision claim keeps no trench file), and it is the same replay the token game's `trench_from` is.
pub fn decision_trench(
    model: &Model,
    request: &DecisionRequest,
    start: &State,
    j: u64,
) -> Result<(State, TrenchDigests), PostsReplayError> {
    if !cadence_ok(request.state_commit_interval) {
        return Err(PostsReplayError::Cadence);
    }
    if crate::state_tree::commit_state(start).root != request.start.state_root {
        return Err(PostsReplayError::Start);
    }
    let n = request.input_tokens.len() as u64;
    let k = request.state_commit_interval;
    if j == 0 || j > n.div_ceil(k) {
        return Err(PostsReplayError::Trench);
    }
    let passes = trench_passes(j, k, n);
    let mut st = if start.pos == 0 { start.clone() } else { crate::honest::own_pre_state(model, start) };
    let mut sites = Sites::new();
    let mut traces = Vec::with_capacity((passes.end - passes.start) as usize);
    let mut at_start = None;
    for p in 0..passes.end {
        if p == passes.start {
            at_start = Some(st.clone());
        }
        let (_, vs) = crate::trace::step_traced_values(model, &mut st, request.input_tokens[p as usize], &mut sites);
        if p >= passes.start {
            traces.push(vs.digests());
        }
    }
    let end = crate::state_tree::commit_state(&st);
    let digests = TrenchDigests { traces, position: end.position, layer_roots: end.layers.iter().map(|l| l.root()).collect() };
    Ok((at_start.expect("a trench has at least one pass"), digests))
}

/// **The defender's data for a decision claim's score** (the score game's evidence): the claim's LAST trench, replayed
/// from `start` — its digests and its per-pass trace values. A decision claim keeps no trench file (it draws nothing), so
/// anyone defending it recomputes this from the input.
pub fn decision_last_trench(
    model: &Model,
    request: &DecisionRequest,
    start: &State,
) -> Result<(u64, TrenchDigests, Vec<crate::trace::TraceValues>), PostsReplayError> {
    if !cadence_ok(request.state_commit_interval) {
        return Err(PostsReplayError::Cadence);
    }
    if crate::state_tree::commit_state(start).root != request.start.state_root {
        return Err(PostsReplayError::Start);
    }
    let n = request.input_tokens.len() as u64;
    let k = request.state_commit_interval;
    let j = n.div_ceil(k);
    let passes = trench_passes(j, k, n);
    let mut st = if start.pos == 0 { start.clone() } else { crate::honest::own_pre_state(model, start) };
    let mut sites = Sites::new();
    // One slot per pass up to the score's, and only the SCORE'S PASS keeps its values: the evidence reads the head's
    // vectors at that pass alone, and a K = 1024 trench's other values would be gigabytes.
    let q = (passes.end - 1 - passes.start) as usize;
    let mut values: Vec<crate::trace::TraceValues> = (0..q).map(|_| crate::trace::TraceValues::default()).collect();
    let mut traces = Vec::with_capacity((passes.end - passes.start) as usize);
    // The trench's passes from the CLAIM'S START (the state the earlier passes leave is what its first pass reads).
    for p in 0..passes.end {
        let (_, vs) = crate::trace::step_traced_values(model, &mut st, request.input_tokens[p as usize], &mut sites);
        if p >= passes.start {
            traces.push(vs.digests());
            if p == passes.end - 1 {
                values.push(vs);
            }
        }
    }
    let end = crate::state_tree::commit_state(&st);
    let digests = TrenchDigests { traces, position: end.position, layer_roots: end.layers.iter().map(|l| l.root()).collect() };
    Ok((j, digests, values))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::honest::load_model_rooted;
    use crate::by_layer::{self, ByLayerError, Keep};
    use crate::harness::{piece_loader, run, ScratchDir, N, PROMPT};

    /// What a replay gave, after checking that the layer-by-layer replay gives the same.
    fn both_ways<D: std::fmt::Debug + PartialEq>(whole: Result<Option<D>, PostsReplayError>, by_layer: Result<Option<D>, ByLayerError>) -> Result<Option<D>, PostsReplayError> {
        let by_layer = by_layer.map_err(|e| match e {
            ByLayerError::Replay(e) => e,
            ByLayerError::Machine(e) => panic!("the layer-by-layer replay: this machine failed: {e}"),
        });
        assert_eq!(by_layer, whole, "the layer-by-layer replay gives the same");
        whole
    }

    /// [`super::replay_posts`], both ways.
    fn replay_posts(model: &Model, request: &InferenceRequest, posts: &[TrenchPost], start: &State) -> Result<Option<PostsDivergence>, PostsReplayError> {
        let (load, dir) = (piece_loader(&model.cfg), ScratchDir::new());
        let by_layer = by_layer::replay_posts(&load, &model.cfg, &dir.0, Keep::Comparison, request, posts, start).map(|(_, found)| found);
        both_ways(super::replay_posts(model, request, posts, start), by_layer)
    }

    /// [`super::replay_decision`], both ways.
    fn replay_decision(model: &Model, request: &DecisionRequest, stream: &DecisionStream, start: &State) -> Result<Option<DecisionDivergence>, PostsReplayError> {
        let (load, dir) = (piece_loader(&model.cfg), ScratchDir::new());
        let by_layer = by_layer::replay_decision(&load, &model.cfg, &dir.0, Keep::Comparison, request, stream, start).map(|(_, found)| found);
        both_ways(super::replay_decision(model, request, stream, start), by_layer)
    }

    fn stream_of(request: &InferenceRequest, posts: &[TrenchPost], stop: Option<usize>) -> Result<PostStream, (u64, PostError)> {
        let mut s = PostStream::new(request.clone(), stop, 163_840).expect("an admitted cadence");
        for p in posts {
            s.accept(p.clone()).map_err(|e| (p.index, e.hint))?;
        }
        Ok(s)
    }

    /// For honest runs at K = 1, 3 and 4, and a prompt-only request, the run's posts are accepted, the stream is
    /// complete at post m, the ids are the output split by trench, and a fresh replay of the posts reproduces every
    /// operations root (the run's own roots against an independent computation).
    #[test]
    fn honest_posts_are_accepted_and_replay() {
        let model = load_model_rooted();
        let stop = model.cfg.eos_token_id;
        for (k, prompt) in [(1u64, PROMPT), (3, PROMPT), (4, PROMPT), (4, N)] {
            let r = run(&model, model.new_state(), None, k, prompt, &|_, _| {});
            let posts = r.posts.clone();
            let n = r.values.len() as u64;
            assert_eq!(posts.len() as u64, n.div_ceil(k), "K = {k}: one post per trench");
            let ids: Vec<usize> = posts.iter().flat_map(|p| p.tokens.clone()).collect();
            assert_eq!(&ids[..], &r.tokens[prompt..], "K = {k}: the ids are the output, split by trench");
            if prompt == N {
                assert!(posts.iter().all(|p| p.tokens.is_empty()), "the premise: a prompt-only request draws nothing");
            }
            let s = stream_of(&r.request, &posts, stop).unwrap_or_else(|e| panic!("K = {k}, prompt {prompt}: {e:?}"));
            assert!(s.is_complete() && s.passes() == Some(n), "K = {k}: complete at post {}", posts.len());
            assert_eq!(replay_posts(&model, &r.request, &posts, &model.new_state()), Ok(None), "K = {k}, prompt {prompt}: the replay reproduces every trench");
        }
    }

    /// A request of `input` tokens at cadence `k` with a cap of `max` output tokens, for the stream checks.
    fn request(input: usize, k: u64, max: u64) -> InferenceRequest {
        InferenceRequest {
            start: crate::request::Start { spec_root: [1; 32], model_root: [2; 32], state_root: [0; DIGEST] },
            input_tokens: vec![5; input],
            max_output_tokens: max,
            temperature_q12: 0,
            top_p_q16: 65_536,
            client_nonce: [3; 32],
            state_commit_interval: k,
        }
    }

    fn post(j: u64, ids: &[usize]) -> TrenchPost {
        TrenchPost { index: j, tokens: ids.to_vec(), ops_root: [j as u8; 32] }
    }

    const EOS: usize = 163_586;

    /// The stream check accepts the honest edges and refuses each malformed post, with a hint naming a rule that fails.
    #[test]
    fn the_stream_check_accepts_the_edges_and_refuses_by_name() {
        let stop = Some(EOS);
        // Input 4, K = 4: pass 3 draws the first id. The stop token on trench 1's last pass: post 2 has no id.
        let r = request(4, 4, 8);
        let s = stream_of(&r, &[post(1, &[EOS]), post(2, &[])], stop).expect("EOS on a boundary");
        assert!(s.is_complete() && s.passes() == Some(5));
        // K = 3: trench 1 = passes 0..2 draws nothing; trench 2 = passes 3..4: pass 3 draws EOS, pass 4 consumes it.
        let r3 = request(4, 3, 8);
        let s = stream_of(&r3, &[post(1, &[]), post(2, &[EOS])], stop).expect("EOS mid-trench");
        assert!(s.is_complete() && s.passes() == Some(5));
        // The cap on a boundary: input 4, K = 4, cap 5: trench 2 (passes 4..7) draws 4, then post 3 consumes the last.
        let rc = request(4, 4, 5);
        let s = stream_of(&rc, &[post(1, &[7]), post(2, &[7, 7, 7, 7]), post(3, &[])], stop).expect("the cap on a boundary");
        assert!(s.is_complete() && s.passes() == Some(9));
        // Prompt only: every post draws nothing.
        let rp = request(6, 4, 0);
        let s = stream_of(&rp, &[post(1, &[]), post(2, &[])], stop).expect("prompt only");
        assert!(s.is_complete() && s.passes() == Some(6));
        // A long reply: input 4, K = 4, cap 8: posts of 1, 4, 3 ids and then the consuming pass in post 3.
        let s = stream_of(&r, &[post(1, &[7]), post(2, &[7, 7, 7, 7]), post(3, &[7, 7, 7])], stop).expect("the cap mid-trench");
        assert!(s.is_complete() && s.passes() == Some(12));
        // Refusals: the post refused, and the hint, one of the rules that fail there (spec §8.5: which one, when several
        // fail, is not specified). Each rule is judged for the stream's next trench, so a post with the wrong index also
        // fails `Count` when its ids are not the next trench's.
        let cases: Vec<(&str, InferenceRequest, Vec<TrenchPost>, u64, Vec<PostError>)> = vec![
            ("out of order", r.clone(), vec![post(2, &[7])], 2, vec![PostError::Index { want: 1, got: 2 }]),
            ("a duplicate", r.clone(), vec![post(1, &[7]), post(1, &[7])], 1, vec![PostError::Index { want: 2, got: 1 }, PostError::Count { index: 2, want: 4, got: 1 }]),
            ("a gap", r.clone(), vec![post(1, &[7]), post(3, &[7])], 3, vec![PostError::Index { want: 2, got: 3 }, PostError::Count { index: 2, want: 4, got: 1 }]),
            ("a short trench", r.clone(), vec![post(1, &[7]), post(2, &[7, 7, 7])], 2, vec![PostError::Count { index: 2, want: 4, got: 3 }]),
            ("a long trench", r.clone(), vec![post(1, &[7, 7])], 1, vec![PostError::Count { index: 1, want: 1, got: 2 }]),
            ("out of vocabulary", r.clone(), vec![post(1, &[163_840])], 1, vec![PostError::TokenOutOfVocab { index: 1, id: 163_840 }]),
            ("an id after the stop token", r.clone(), vec![post(1, &[7]), post(2, &[EOS, 7, 7, 7])], 2, vec![PostError::AfterStop { index: 2 }]),
            ("ids after the end", r.clone(), vec![post(1, &[EOS]), post(2, &[7])], 2, vec![PostError::Count { index: 2, want: 0, got: 1 }]),
            ("past the cap", rc.clone(), vec![post(1, &[7]), post(2, &[7, 7, 7, 7, 7])], 2, vec![PostError::TooLong { index: 2 }, PostError::Count { index: 2, want: 4, got: 5 }]),
            ("a post after completion", r.clone(), vec![post(1, &[EOS]), post(2, &[]), post(3, &[])], 3, vec![PostError::AfterEnd { index: 3 }]),
            ("out of vocabulary at the wrong index", r.clone(), vec![post(2, &[163_840])], 2, vec![PostError::Index { want: 1, got: 2 }, PostError::TokenOutOfVocab { index: 1, id: 163_840 }]),
            ("an id after the stop token, out of vocabulary", r.clone(), vec![post(1, &[7]), post(2, &[EOS, 163_840, 7, 7])], 2, vec![PostError::TokenOutOfVocab { index: 2, id: 163_840 }, PostError::AfterStop { index: 2 }]),
            ("after completion, at the wrong index", r.clone(), vec![post(1, &[EOS]), post(2, &[]), post(4, &[])], 4, vec![PostError::AfterEnd { index: 4 }, PostError::Index { want: 3, got: 4 }]),
        ];
        for (what, req, posts, at, allowed) in cases {
            match stream_of(&req, &posts, stop) {
                Err((index, hint)) => assert!(index == at && allowed.contains(&hint), "{what}: refused at post {index} with {hint:?}; owed post {at}, one of {allowed:?}"),
                Ok(_) => panic!("{what}: every post accepted; owed a refusal at post {at}"),
            }
        }
    }

    /// The derived root changes with any one field of any post, with the order, and with the request.
    #[test]
    fn the_derived_root_binds_every_field_and_the_order() {
        let r = request(4, 4, 8);
        let posts = vec![post(1, &[7]), post(2, &[7, 8, 9, 10]), post(3, &[11, 12, 13])];
        let base = derived_root(&r, &posts);
        let mut variants: Vec<(&str, InferenceRequest, Vec<TrenchPost>)> = Vec::new();
        let mut p = posts.clone();
        p[1].index = 5;
        variants.push(("an index", r.clone(), p));
        let mut p = posts.clone();
        p[2].tokens[0] = 99;
        variants.push(("an id", r.clone(), p));
        let mut p = posts.clone();
        p[0].ops_root[31] ^= 1;
        variants.push(("an ops_root", r.clone(), p));
        let mut p = posts.clone();
        p.swap(1, 2);
        variants.push(("the order", r.clone(), p));
        let mut p = posts.clone();
        p[2].tokens.pop();
        variants.push(("a shorter post", r.clone(), p));
        let mut rq = r.clone();
        rq.client_nonce[0] ^= 1;
        variants.push(("the request", rq, posts.clone()));
        for (what, req, p) in variants {
            assert_ne!(derived_root(&req, &p), base, "{what}");
        }
        assert_eq!(derived_root(&r, &posts), base, "deterministic");
    }

    /// The request's check (spec §8.4): each of its rules alone refuses with its own hint; a request with TWO rules'
    /// mutations applied is refused, with a hint naming a rule that actually fails there (orderless: which one is not
    /// specified). Of the 36 pairs of mutations, 33 leave both rules failing; in 3 the emptied input clears the other
    /// defect (a media token, a token past the vocabulary, an input past the bound), and only `EmptyInput` fails (the
    /// count is of pairs that fail together, not of mutations). Which rules fail is judged by an
    /// independent restatement of each rule. The edges of every range are admitted on the inside and refused one step
    /// outside.
    #[test]
    fn the_request_check_refuses_each_rule_and_every_pair() {
        use crate::start_roots::AuthorizedStartRoots;
        const VOCAB: u64 = 163_840;
        let (spec, model, empty) = ([1u8; 32], [2u8; 32], [0u64; DIGEST]);
        let none = AuthorizedStartRoots::new();
        let check = |r: &InferenceRequest| verify_request(r, &spec, &model, &empty, &none, VOCAB).map_err(|e| e.hint);
        let good = request(3, 4, 2);
        assert_eq!(check(&good), Ok(()), "the premise: the base request is admitted");
        let media = MEDIA_TOKENS[0];
        assert!((media as u64) < VOCAB, "the premise: a media token is inside the vocabulary, so only its own rule refuses it");
        // Each rule alone, in the spec's listing.
        type Break = fn(&mut InferenceRequest);
        let rules: [(&str, Break, RequestError); 9] = [
            ("another spec", |r| r.start.spec_root[0] ^= 1, RequestError::SpecRoot),
            ("another model", |r| r.start.model_root[0] ^= 1, RequestError::ModelRoot),
            ("a start that is neither empty nor authorized", |r| r.start.state_root[0] ^= 1, RequestError::StartRoot),
            ("a cadence of 0", |r| r.state_commit_interval = 0, RequestError::Cadence),
            ("a top-p of 0", |r| r.top_p_q16 = 0, RequestError::Sampler),
            ("an empty input", |r| r.input_tokens.clear(), RequestError::EmptyInput),
            // Rule 6: the input past the wire's bound. It EXTENDS the input, so a later break written into
            // it (a media token at position 1) survives and the pair is a real two-rule break.
            ("an input past the wire's bound", |r| r.input_tokens.resize(crate::wire::MAX_CLAIM_POSITIONS + 1, 10), RequestError::InputTooLong { got: crate::wire::MAX_CLAIM_POSITIONS as u64 + 1 }),
            ("a media token", |r| r.input_tokens[1] = MEDIA_TOKENS[0], RequestError::MediaToken { position: 1, id: MEDIA_TOKENS[0] as u64 }),
            ("a token past the vocabulary", |r| r.input_tokens[2] = VOCAB as usize, RequestError::TokenOutOfVocab { position: 2, id: VOCAB }),
        ];
        // Each rule restated from the spec's text, judged on its own: does rule `i` fail on `r`?
        let fails = |i: usize, r: &InferenceRequest| match i {
            0 => r.start.spec_root != spec,
            1 => r.start.model_root != model,
            2 => r.start.state_root != empty,
            3 => !(1..=MAX_STATE_COMMIT_INTERVAL).contains(&r.state_commit_interval),
            4 => r.sampler_params().is_err(),
            5 => r.input_tokens.is_empty(),
            6 => r.input_tokens.len() > crate::wire::MAX_CLAIM_POSITIONS,
            7 => r.input_tokens.iter().any(|t| MEDIA_TOKENS.contains(t)),
            _ => r.input_tokens.iter().any(|&t| t as u64 >= VOCAB),
        };
        let (mut pairs, mut together) = (0usize, 0usize);
        for (i, (what, brk, want)) in rules.iter().enumerate() {
            let mut r = good.clone();
            brk(&mut r);
            assert_eq!(check(&r), Err(*want), "{what}");
            // Orderless: with a LATER rule broken too, the request is refused, and the hint names one of the two. (The
            // later break is applied first, so a break that empties the input comes after one that writes into it, and
            // this rule's own break always holds.)
            for (j, (later, later_break, later_want)) in rules.iter().enumerate().skip(i + 1) {
                let mut both = good.clone();
                later_break(&mut both);
                brk(&mut both);
                let failing: Vec<&RequestError> = [(i, want), (j, later_want)].into_iter().filter(|&(k, _)| fails(k, &both)).map(|(_, w)| w).collect();
                assert!(!failing.is_empty(), "{what}, and {later}: the premise: at least one rule fails");
                together += usize::from(failing.len() == 2);
                match check(&both) {
                    Err(hint) => assert!(
                        failing.iter().any(|w| std::mem::discriminant(*w) == std::mem::discriminant(&hint)),
                        "{what}, and {later}: refused with {hint:?}, not a rule that fails here ({failing:?})"
                    ),
                    Ok(()) => panic!("{what}, and {later}: admitted"),
                }
                pairs += 1;
            }
        }
        assert_eq!((pairs, together), (36, 33), "the premise: every pair of mutations, and how many leave both rules failing");
        // The edges, each as (what, the change, the result owed).
        let edges: [(&str, Break, Result<(), RequestError>); 15] = [
            ("the smallest cadence", |r| r.state_commit_interval = 1, Ok(())),
            ("the largest cadence", |r| r.state_commit_interval = MAX_STATE_COMMIT_INTERVAL, Ok(())),
            ("one past the largest cadence", |r| r.state_commit_interval = MAX_STATE_COMMIT_INTERVAL + 1, Err(RequestError::Cadence)),
            ("the largest temperature", |r| r.temperature_q12 = (1 << 25) - 1, Ok(())),
            ("one past the largest temperature", |r| r.temperature_q12 = 1 << 25, Err(RequestError::Sampler)),
            ("the smallest top-p", |r| r.top_p_q16 = 1, Ok(())),
            ("one past the largest top-p", |r| r.top_p_q16 = 65_537, Err(RequestError::Sampler)),
            ("the largest token id", |r| r.input_tokens[2] = VOCAB as usize - 1, Ok(())),
            ("a token past the vocabulary at the first position", |r| r.input_tokens[0] = VOCAB as usize, Err(RequestError::TokenOutOfVocab { position: 0, id: VOCAB })),
            ("the last media id at the last position", |r| r.input_tokens[2] = MEDIA_TOKENS[3], Err(RequestError::MediaToken { position: 2, id: MEDIA_TOKENS[3] as u64 })),
            ("the id below the media ids", |r| r.input_tokens[0] = MEDIA_TOKENS[0] - 1, Ok(())),
            ("the id above the media ids", |r| r.input_tokens[0] = MEDIA_TOKENS[3] + 1, Ok(())),
            ("one input token", |r| r.input_tokens.truncate(1), Ok(())),
            ("exactly the wire's bound of input tokens", |r| r.input_tokens.resize(crate::wire::MAX_CLAIM_POSITIONS, 10), Ok(())),
            ("one input token past the wire's bound", |r| r.input_tokens.resize(crate::wire::MAX_CLAIM_POSITIONS + 1, 10), Err(RequestError::InputTooLong { got: crate::wire::MAX_CLAIM_POSITIONS as u64 + 1 })),
        ];
        for (what, change, want) in edges {
            let mut r = good.clone();
            change(&mut r);
            assert_eq!(check(&r), want, "{what}");
        }
        // The same start that was refused, once it is in the verifier's own set, is admitted; another start is not.
        let mut r = good.clone();
        r.start.state_root[0] ^= 1;
        let mut set = AuthorizedStartRoots::new();
        set.add(r.start.root(), 3);
        assert_eq!(verify_request(&r, &spec, &model, &empty, &set, VOCAB), Ok(()), "an authorized start");
        r.start.state_root[1] ^= 1;
        assert_eq!(verify_request(&r, &spec, &model, &empty, &set, VOCAB), Err(RequestError::StartRoot.into()), "a start beside the authorized one");
    }

    /// **A stream or a replay of a request no one admitted refuses a cadence outside `1 ..= 1024`**
    /// (`Cadence`) rather than divide by zero or wrap: for a chain-hosted embedder a panic is a halt. At `K` = 0, 1025
    /// and `u64::MAX`: both streams' constructors (the token stream at `max_output_tokens` = 0, whose completeness
    /// divided at once), the token replay with one post, and the four decision replays. The edges 1 and 1024 build.
    #[test]
    fn a_stream_or_replay_of_an_unadmitted_cadence_is_refused() {
        let model = load_model_rooted();
        let start = model.new_state();
        let mut failures = Vec::new();
        let refused = |r: Result<(), RequestError>| r == Err(RequestError::Cadence);
        for k in [0u64, 1025, u64::MAX] {
            let tok = request(4, k, 0);
            if !refused(PostStream::new(tok, Some(EOS), 163_840).map(|_| ()).map_err(|e| e.hint)) {
                failures.push(format!("K = {k}: the token stream was built"));
            }
            let dec = decision_request(4, k, vec![7, 11]);
            if !refused(DecisionStream::new(dec.clone()).map(|_| ()).map_err(|e| e.hint)) {
                failures.push(format!("K = {k}: the decision stream was built"));
            }
            let replays: [(&str, Result<(), PostsReplayError>); 5] = [
                ("replay_posts", replay_posts(&model, &request(4, k, 8), &[post(1, &[1, 2, 3, 4])], &start).map(|_| ())),
                ("decision_posts", decision_posts(&model, &dec, &start).map(|_| ())),
                ("decision_trench", decision_trench(&model, &dec, &start, 1).map(|_| ())),
                ("decision_last_trench", decision_last_trench(&model, &dec, &start).map(|_| ())),
                ("replay_decision", {
                    let s = DecisionStream::new(decision_request(4, 1, vec![7, 11])).expect("K = 1");
                    replay_decision(&model, &dec, &s, &start).map(|_| ())
                }),
            ];
            for (what, r) in replays {
                if r != Err(PostsReplayError::Cadence) {
                    failures.push(format!("K = {k}: {what}: {r:?}"));
                }
            }
        }
        for k in [1u64, 1024] {
            if PostStream::new(request(4, k, 0), Some(EOS), 163_840).is_err() || DecisionStream::new(decision_request(4, k, vec![7, 11])).is_err() {
                failures.push(format!("K = {k}: an admitted cadence refused"));
            }
        }
        assert!(failures.is_empty(), "the cadence:\n  {}", failures.join("\n  "));
    }

    fn decision_request(input: usize, k: u64, options: Vec<u32>) -> DecisionRequest {
        let toks = crate::honest::tokens_rooted();
        DecisionRequest {
            start: crate::request::Start {
                spec_root: kanonic_machine::spec::spec_hash(),
                model_root: crate::harness::TRUSTED,
                state_root: crate::state_tree::commit_state(&load_model_rooted().new_state()).root,
            },
            input_tokens: toks[..input].to_vec(),
            options,
            temperature_q12: 4096,
            client_nonce: [3u8; 32],
            state_commit_interval: k,
        }
    }

    /// An honest decision claim replays; a forged score and a forged operations root are each a divergence at the post
    /// that carries them; the option ORDER binds the score.
    #[test]
    fn an_honest_decision_replays_and_a_forged_score_is_a_divergence() {
        let model = load_model_rooted();
        for k in [1u64, 3, 4] {
            let req = decision_request(4, k, vec![7, 11]);
            let (posts, last) = decision_posts(&model, &req, &model.new_state()).expect("the honest posts");
            let mut stream = DecisionStream::new(req.clone()).expect("an admitted cadence");
            for p in &posts {
                stream.accept(p.clone()).expect("a trench before the last");
            }
            stream.accept_last(last.clone()).expect("the last post");
            assert!(stream.is_complete(), "K = {k}: complete at {} posts", posts.len() + 1);
            assert_eq!(replay_decision(&model, &req, &stream, &model.new_state()), Ok(None), "K = {k}: the replay reproduces");

            // A forged score: one probability moved by one, the sum kept.
            let mut forged = last.clone();
            forged.score[0] += 1;
            forged.score[1] -= 1;
            let mut s = DecisionStream::new(req.clone()).expect("an admitted cadence");
            for p in &posts {
                s.accept(p.clone()).unwrap();
            }
            s.accept_last(forged).unwrap();
            assert!(matches!(replay_decision(&model, &req, &s, &model.new_state()), Ok(Some(DecisionDivergence::Score { post, .. })) if post == last.index), "K = {k}: the forged score is a divergence");

            // A forged operations root in the LAST post (the one that always exists).
            let mut forged_ops = last.clone();
            forged_ops.ops_root[0] ^= 1;
            let mut s = DecisionStream::new(req.clone()).expect("an admitted cadence");
            for p in &posts {
                s.accept(p.clone()).unwrap();
            }
            s.accept_last(forged_ops).unwrap();
            assert_eq!(
                replay_decision(&model, &req, &s, &model.new_state()),
                Ok(Some(DecisionDivergence::Ops { post: last.index })),
                "K = {k}: the forged last root is a divergence"
            );
            // A forged operations root in an earlier trench, when the claim has one.
            if !posts.is_empty() {
                let mut bad = posts.clone();
                bad[0].ops_root[0] ^= 1;
                let mut s = DecisionStream::new(req.clone()).expect("an admitted cadence");
                for p in &bad {
                    s.accept(p.clone()).unwrap();
                }
                s.accept_last(last.clone()).unwrap();
                assert_eq!(
                    replay_decision(&model, &req, &s, &model.new_state()),
                    Ok(Some(DecisionDivergence::Ops { post: 1 })),
                    "K = {k}: the forged first trench root is a divergence"
                );
            }
        }
        // A PREFIX: the trenches published so far are compared, a missing post is not a divergence, and the score (the
        // last post's) is compared only once it is posted (a prefix is never refused).
        let preq = decision_request(6, 3, vec![7, 11]);
        let (pposts, plast) = decision_posts(&model, &preq, &model.new_state()).expect("the honest posts");
        assert_eq!(pposts.len(), 1, "the premise: two trenches, so one ordinary post");
        let empty_prefix = DecisionStream::new(preq.clone()).expect("an admitted cadence");
        assert_eq!(replay_decision(&model, &preq, &empty_prefix, &model.new_state()), Ok(None), "no trench published: nothing to compare");
        let mut one = DecisionStream::new(preq.clone()).expect("an admitted cadence");
        one.accept(pposts[0].clone()).expect("the first trench");
        assert!(!one.is_complete(), "the premise: the prefix is not complete");
        assert_eq!(replay_decision(&model, &preq, &one, &model.new_state()), Ok(None), "an honest prefix replays, and its score is not posted");
        let mut bad = pposts[0].clone();
        bad.ops_root[0] ^= 1;
        let mut forged_prefix = DecisionStream::new(preq.clone()).expect("an admitted cadence");
        forged_prefix.accept(bad).expect("the forged first trench");
        assert_eq!(
            replay_decision(&model, &preq, &forged_prefix, &model.new_state()),
            Ok(Some(DecisionDivergence::Ops { post: 1 })),
            "a forged trench INSIDE the prefix is a divergence"
        );
        let _ = plast;

        // The option order binds the score: the same options in another order give a different vector.
        let a = decision_request(4, 2, vec![7, 11]);
        let mut b = a.clone();
        b.options.swap(0, 1);
        let (_, la) = decision_posts(&model, &a, &model.new_state()).unwrap();
        let (_, lb) = decision_posts(&model, &b, &model.new_state()).unwrap();
        assert_ne!(la.score, lb.score, "the score is in the request's option order");
        assert_eq!(la.score[0], lb.score[1], "the same option keeps its mass under the permutation");
    }

    /// **The decision defender keeps only the score's pass**: the evidence reads the head's nine
    /// vectors at the last pass; a K = 1024 trench's other values (10 GiB at 93 layers) must not be retained.
    #[test]
    fn the_decision_defender_keeps_only_the_scores_pass() {
        let model = load_model_rooted();
        let req = decision_request(4, 2, vec![7, 11]);
        let (j, _digests, values) = decision_last_trench(&model, &req, &model.new_state()).expect("the defender's replay");
        assert_eq!(j, 2, "the premise: 4 input passes at K = 2");
        assert_eq!(values.len(), 2, "one slot per pass, up to the score's");
        assert!(values[0].out.is_empty() && values[0].mid.is_empty(), "an earlier pass's values are NOT kept");
        assert!(!values[1].out.is_empty(), "the score's pass IS kept");
    }

    /// The decision stream refuses each malformed post by name, and admits the edges.
    #[test]
    fn the_decision_stream_refuses_by_name() {
        let model = load_model_rooted();
        let req = decision_request(4, 2, vec![7, 11]);
        let (posts, last) = decision_posts(&model, &req, &model.new_state()).unwrap();
        assert_eq!(posts.len(), 1, "the premise: two trenches");
        let base = |req: &DecisionRequest| {
            let mut s = DecisionStream::new(req.clone()).expect("an admitted cadence");
            s.accept(posts[0].clone()).unwrap();
            s
        };
        let mut s = base(&req);
        let mut wrong = last.clone();
        wrong.index = 3;
        assert_eq!(s.accept_last(wrong).map_err(|e| e.hint), Err(DecisionPostError::Index { want: 2, got: 3 }));
        let mut s = base(&req);
        let mut short = last.clone();
        short.score.truncate(1);
        assert_eq!(s.accept_last(short).map_err(|e| e.hint), Err(DecisionPostError::ScoreLen { index: 2, want: 2, got: 1 }));
        let mut s = base(&req);
        let mut high = last.clone();
        high.score[0] = 65537;
        assert_eq!(s.accept_last(high).map_err(|e| e.hint), Err(DecisionPostError::ScoreRange { index: 2, value: 65537 }));
        let mut s = base(&req);
        let mut sum = last.clone();
        sum.score = vec![60000, 60000];
        assert_eq!(s.accept_last(sum).map_err(|e| e.hint), Err(DecisionPostError::ScoreSum { index: 2, sum: 120000 }));
        // A trench before the last must draw nothing, and the last trench is not accepted as a plain post.
        let mut s = DecisionStream::new(req.clone()).expect("an admitted cadence");
        let mut draws = posts[0].clone();
        draws.tokens = vec![7];
        assert_eq!(s.accept(draws).map_err(|e| e.hint), Err(DecisionPostError::Ids { index: 1, got: 1 }));
        let mut s = base(&req);
        s.accept_last(last.clone()).unwrap();
        let mut after = posts[0].clone();
        after.index = 2;
        // Two checks fail here, each judged on its own (spec §8.8): the stream is complete (`AfterEnd`), and slot 2 is the
        // last trench's, which takes a decision post, not a plain one (`Ids`). Either is an allowed hint.
        let hint = s.accept(after).map_err(|e| e.hint);
        assert!(
            matches!(hint, Err(DecisionPostError::AfterEnd { index: 2 }) | Err(DecisionPostError::Ids { index: 2, .. })),
            "a trench after the last post: {hint:?}"
        );
        // The order: post 2 before post 1.
        let mut s = DecisionStream::new(req.clone()).expect("an admitted cadence");
        let mut wrong = posts[0].clone();
        wrong.index = 2;
        assert_eq!(s.accept(wrong).map_err(|e| e.hint), Err(DecisionPostError::Index { want: 1, got: 2 }));
    }
}
