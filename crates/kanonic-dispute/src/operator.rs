//! **The operator** (spec §8.4, §8.5): a token claim's run with the commitment in the loop. It makes the request, runs
//! the machine over the prompt and the reply, and posts one trench of `K` passes at a time as the run streams: the ids
//! the trench drew and its operations root, which commits every pass's trace root and the state after the trench's
//! last pass. **Roots only:** no activations, no state preimage and no boundary trace is posted. The operator's OWN
//! keepings (each trench's digests, the snapshots) go to the caller's callback, which publishes nothing of them.
//!
//! Moved from the command line's `claim`, so a claim is made through `kanonic-api` alone, by the code the
//! binary runs. This module writes no file: [`run_token_claim`] reports each post, kept trench, snapshot and draw to
//! the caller ([`ClaimEvent`]) as it happens, and the caller stores them.
//!
//! [`Seed`] makes a run LIE on purpose, for the tests and the demonstrations: the release binary has no flag that
//! reaches one (`kanonic-tools claim --seed-fraud`). An honest run passes `seed: None`.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use kanonic_machine::model::{argmax, Model};
use kanonic_machine::sampler::{sample, Draw};
use kanonic_machine::sites::Sites;
use kanonic_machine::state::State;
use kanonic_tree::merkle::DIGEST;

use crate::layout::TrenchDigests;
use crate::posts::TrenchPost;
use crate::request::{InferenceRequest, SamplerParams, Start};
use kanonic_tree::rules::Digest as Bytes32;
use crate::state_tree::{absorb_mla, commit_root_with, commit_roots_with_heads, commit_state, state_root_of_layers, MlaAccumulator};

/// A commit's state root and layer roots. With the states on the device and the rebuilt-root check not
/// due, the KDA heads are hashed where the states are and only the conv windows come back
/// (`Model::commit_device_heads`): the states stay on the device. Otherwise (no device, a state it does not hold, or the
/// check due: it reads the whole host state) the state is synced and hashed here, as before.
fn commit_now(model: &Model, state: &mut State, acc: &mut MlaAccumulator, on_device: bool, check_due: bool) -> ([u64; DIGEST], Vec<[u64; DIGEST]>) {
    let heads = if on_device && !check_due { model.commit_device_heads(state) } else { None };
    if heads.is_none() && on_device {
        model.sync_state(state);
    }
    commit_roots_with_heads(state, heads.as_deref(), acc)
}
use crate::trace::{step_traced_leaves, ChunkTraceCollector, TraceCollector, TraceDigests};

/// A lie the run tells on purpose (TESTING). Each names the position `P` (the pass behind it is pass `P - 1`) where the
/// run departs from the honest one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Seed {
    /// A state root `C_P` published with no machine behind it.
    GarbageRoot(usize),
    /// The trace root of the pass behind `P` published as garbage, every state root honest.
    Trace(usize),
    /// The trace root of the pass behind `P` folds ONE forged mid digest (layer 1's `μ`), every out digest and the
    /// state honest: a lie confined to the inside of a layer.
    Mid(usize),
    /// The state root at `P` published over an opening with the second KDA layer's record root forged, and that forged
    /// opening kept: a consistent cheater whose every trace leaf is honest.
    StateLeaf(usize),
    /// The REAL state perturbed at `P` (the first `S` element of the second KDA layer), and the run continues from it.
    HiddenState(usize),
    /// At generated position `P`, the sampler order's runner-up published instead of the drawn token; the run
    /// continues from the published token.
    Token(usize),
    /// The second-to-last generated token replaced by the stop token, so one generated token follows it.
    Overrun,
}

/// What a token claim runs (the request's fields, and the operator's own choices).
pub struct TokenClaim {
    /// The checkpoint's model root (the request's start binds it).
    pub model_root: Bytes32,
    /// The prompt: the request's input tokens. Teacher-forced, it is the whole stream.
    pub prompt: Vec<usize>,
    /// The passes to generate after the prompt (0 teacher-forced). The run stops early at the stop token.
    pub generate: usize,
    /// The client's bound on generated tokens (the request's `max_output_tokens`).
    pub max_output_tokens: u64,
    /// The request's sampler fields.
    pub temperature_q12: u64,
    pub top_p_q16: u64,
    /// The requester's nonce.
    pub client_nonce: Bytes32,
    /// The cadence `K`: the passes of a trench.
    pub state_commit_interval: u64,
    /// The incremental state root is compared to a full rebuild at every committed position that is a multiple of this
    /// (0: none), and, pass by pass, at the last.
    pub check_every: usize,
    /// Run the prompt layer-major in chunks (spec §9), split where the whole state is needed. A seeded run is always
    /// pass by pass.
    pub chunked_prefill: bool,
    /// Report each trench's digests ([`ClaimEvent::Trench`]'s `kept`): what a dispute's reveals are answered from.
    pub keep_trenches: bool,
    /// Report the state at every position that is a multiple of this ([`ClaimEvent::Snapshot`]).
    pub snapshot_every: Option<u64>,
    /// The model's work runs on a device that holds the KDA states: each read of the state is preceded by
    /// `Model::sync_state`.
    pub on_device: bool,
    /// TESTING: a lie on purpose. `None` for an honest claim.
    pub seed: Option<Seed>,
    /// Draft and verify: at most this many tokens a drafter proposes after a drawn token, run as ONE
    /// chunk and kept as far as the machine's own draws agree (0: off). Needs a drafter ([`run_token_claim_with`]).
    pub draft: usize,
    /// Hash each pass's trace on a worker thread, off the step: the pass's vectors are sent to the
    /// worker as the step emits them, and its digests are taken back at the trench's end, in pass order. The posts are
    /// the same either way. A seeded run always hashes in the step (its lies edit the digests).
    pub trace_worker: bool,
}

/// **A drafter**: anything that proposes the tokens likely to follow, OUTSIDE the protocol. A
/// proposal is verified by the machine's own draws, so a drafter changes how fast a claim runs and never a byte of it.
pub trait Drafter {
    /// Up to `n` tokens to follow `tokens` (the request's input and the reply so far).
    fn propose(&mut self, tokens: &[usize], n: usize) -> Vec<usize>;
}

/// **The binary's drafter** (`kanonic claim --draft N`): prompt lookup, model-free. It proposes the tokens that
/// followed the LATEST earlier occurrence of the context's last 3, 2 or 1 tokens (the longest such suffix first), at most
/// `n`, and nothing when none recurs. It reads only the tokens it is given and keeps no state, so it is deterministic;
/// like every drafter it changes how fast a claim runs and never a byte of it.
pub struct PromptLookup;

impl Drafter for PromptLookup {
    fn propose(&mut self, tokens: &[usize], n: usize) -> Vec<usize> {
        let len = tokens.len();
        for k in (1..=3usize).rev() {
            if len <= k {
                continue;
            }
            let tail = &tokens[len - k..];
            if let Some(i) = (0..len - k).rev().find(|&i| &tokens[i..i + k] == tail) {
                let from = i + k;
                return tokens[from..(from + n).min(len)].to_vec();
            }
        }
        Vec::new()
    }
}

/// A drafted chunk's passes, kept for the loop's own per-pass bookkeeping: the tokens they consumed (the drawn one,
/// then the accepted drafts), their logits and their trace digests.
struct Drafted {
    first: usize,
    toks: Vec<usize>,
    logits: Vec<Vec<i64>>,
    traces: Vec<TraceDigests>,
}

impl Drafted {
    fn covers(&self, i: usize) -> bool {
        i >= self.first && i < self.first + self.toks.len()
    }
}

/// A pass's trace digests made on a worker thread. The step's sink sends each value as it is
/// emitted ([`TraceWorker::push`]), the pass is closed ([`TraceWorker::end_pass`]), and its digests are taken back
/// later ([`TraceWorker::take`]), in the order the passes were closed. The worker checks the values' order as the
/// step-side collector does (`TraceCollector`), so a value out of order panics there and the taking side panics too.
struct TraceWorker {
    tx: Option<std::sync::mpsc::Sender<Option<(kanonic_machine::model::TraceAt, Vec<i64>)>>>,
    rx: std::sync::mpsc::Receiver<TraceDigests>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl TraceWorker {
    fn new() -> TraceWorker {
        let (tx, rx_w) = std::sync::mpsc::channel::<Option<(kanonic_machine::model::TraceAt, Vec<i64>)>>();
        let (tx_d, rx) = std::sync::mpsc::channel::<TraceDigests>();
        let handle = std::thread::spawn(move || {
            let mut c = TraceCollector::new();
            for m in rx_w {
                match m {
                    Some((at, v)) => c.push(at, 0, &v),
                    None => {
                        let done = std::mem::take(&mut c);
                        if tx_d.send(done.digests().clone()).is_err() {
                            return;
                        }
                    }
                }
            }
        });
        TraceWorker { tx: Some(tx), rx, handle: Some(handle) }
    }

    fn push(&self, at: kanonic_machine::model::TraceAt, vals: &[i64]) {
        self.tx.as_ref().expect("an open worker").send(Some((at, vals.to_vec()))).expect("the trace worker is running");
    }

    fn end_pass(&self) {
        self.tx.as_ref().expect("an open worker").send(None).expect("the trace worker is running");
    }

    fn take(&self) -> TraceDigests {
        self.rx.recv().expect("the trace worker's digests (a worker that panicked has none)")
    }
}

impl Drop for TraceWorker {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// What the run reports as it goes, in order.
pub enum ClaimEvent<'a> {
    /// Post 0, before any pass: the request and its bytes.
    Request { request: &'a InferenceRequest, bytes: &'a [u8] },
    /// A trench's post as it completes, its bytes, and (with `keep_trenches`) its digests.
    Trench { post: &'a TrenchPost, bytes: &'a [u8], kept: Option<&'a TrenchDigests> },
    /// The state at `position` (a multiple of `snapshot_every`; 0 is the start).
    Snapshot { position: usize, state: &'a State },
    /// A generated token drawn at `position` from `vocab` logits (what is published differs from `draw.token` only
    /// under a seed, which says so first).
    Draw { position: usize, draw: &'a Draw, vocab: usize },
    /// TESTING: what a seed did, said as it was done (the whole line: `SEEDED: ...`).
    Seeded(String),
}

/// Why a claim was not run.
#[derive(Debug)]
pub enum ClaimError {
    /// The request's sampler fields do not make a sampler, or a sampled draw falls past the 32-bit block counter.
    Sampler(String),
    /// The request has no wire encoding (a token list past the wire's bound).
    Wire(crate::wire::WireError),
}

/// The run's result: the request, the posts, the consumed tokens, the final state and the sites, and its costs.
pub struct ClaimRun {
    pub request: InferenceRequest,
    pub posts: Vec<TrenchPost>,
    /// One consumed token per pass: the prompt, then the published reply.
    pub tokens: Vec<usize>,
    pub state: State,
    pub sites: Sites,
    pub params: SamplerParams,
    /// The commitment's cost at each position, in µs (index `i`: a state holding `i` MLA rows; 0 the start).
    pub commit_us: Vec<f64>,
    pub commit: Duration,
    pub decode: Duration,
    pub sample: Duration,
    pub posts_bytes: usize,
    /// Draws whose token is not the argmax, and the smallest kept prefix over the draws.
    pub non_greedy: usize,
    pub kept_min: usize,
    pub argmaxes: Vec<usize>,
    /// Drafting: the drafter's proposals run, the ones kept (the machine's draws agreed), and the drafted chunks.
    pub drafts_proposed: usize,
    pub drafts_kept: usize,
    pub draft_chunks: usize,
}

/// A prompt prefill's recorded per-pass results (spec §9's layer-major form, `Model::step_chunk`). One entry per prompt
/// pass; at a committed pass, the state root and its layer roots as the chunk left them.
struct Prefill {
    argmax: Vec<usize>,
    traces: Vec<[u64; DIGEST]>,
    leaves: Vec<TraceDigests>,
    commits: BTreeMap<usize, ([u64; DIGEST], Vec<[u64; DIGEST]>)>,
    commit_us: BTreeMap<usize, f64>,
    decode_s: f64,
    /// The last prompt pass's logits: the first reply token is drawn from them, before that pass's post is written.
    last_logits: Option<Vec<i64>>,
}

/// The index of the second KDA layer: where the state seeds land.
fn second_kda_layer(model: &Model) -> usize {
    (0..model.cfg.num_hidden_layers)
        .filter(|&l| model.cfg.layer_kind(l) == kanonic_load::config::LayerKind::Kda)
        .nth(1)
        .expect("a second KDA layer")
}

/// [`run_token_claim_with`] with no drafter.
pub fn run_token_claim(model: &Model, state: State, claim: &TokenClaim, out: &mut dyn FnMut(ClaimEvent<'_>)) -> Result<ClaimRun, ClaimError> {
    run_token_claim_with(model, state, claim, None, out)
}

/// **Run a token claim** over `model` from `start` (the empty state, or an authorized start's state read from its
/// bytes: its MLA rows are derived here). Each post, kept trench, snapshot and draw goes to `out` as it happens; the
/// result holds the posts too. The caller checks the plan's arithmetic first (`prompt.len() + generate + 1` fits).
///
/// With `claim.draft` > 0 and a `drafter`, a drawn token in the reply is followed by up to `draft` proposals run as
/// ONE chunk from a saved state; the proposals the machine's own draws agree with are kept, the state and the Sites are
/// restored and the kept ones rerun when one is not, and every kept pass then goes through the same bookkeeping as a
/// pass run alone. A chunk never crosses a committed position, a snapshot or the stop token, so the posts are the run's
/// without a drafter, byte for byte, whatever it proposes.
pub fn run_token_claim_with(
    model: &Model,
    mut state: State,
    claim: &TokenClaim,
    mut drafter: Option<&mut dyn Drafter>,
    out: &mut dyn FnMut(ClaimEvent<'_>),
) -> Result<ClaimRun, ClaimError> {
    let params = SamplerParams::from_request(claim.temperature_q12, claim.top_p_q16).map_err(|e| ClaimError::Sampler(format!("{e}")))?;
    let seed_lie = claim.seed.clone();
    let prompt_len = claim.prompt.len();
    let total = prompt_len + claim.generate;
    let commit_every = claim.state_commit_interval;
    let check_every = claim.check_every;
    let on_device = claim.on_device;
    let mut tokens: Vec<usize> = claim.prompt.clone();
    // The model's stop token, from the operator's own config (the verifier reads its pinned copy).
    let stop = model.cfg.eos_token_id;
    let mut end = total; // the loop's bound: shortened when the stop token is drawn
    // The start's position counter: 0 from the empty start, `P` from an authorized start (spec §8.4). The state after
    // pass `i` is at `P + i + 1`; the sampler's counter stays the request-local pass index `i` (spec §7.2).
    let start_position = state.pos;
    if start_position > 0 {
        // A start read from its bytes holds no derived MLA row (`k_pass`, `v` are not state, spec §8.1): derive them
        // under this model's weights, as an uninterrupted run would hold them. The prefix's own sites were counted by
        // the run that made it, so these are not.
        model.rederive_mla_cache(&mut state, &mut Sites::new());
    }
    let snapshot_due = |t: usize| claim.snapshot_every.is_some_and(|m| t as u64 % m == 0);
    if snapshot_due(0) {
        out(ClaimEvent::Snapshot { position: 0, state: &state });
    }
    let mut sites = Sites::new();

    // The START: the empty state's root, committed with the rules and the weights. The MLA caches are maintained ACROSS
    // tokens: one append per MLA layer per token, and the root compared to a full rebuild every `check_every`
    // committed positions and at the last. That equality is asserted on the production path, where a cache from
    // another history can only be caught by the comparison.
    let mut acc = MlaAccumulator::new();
    let t_commit = Instant::now();
    let c0 = commit_root_with(&state, &mut acc);
    let mut commit_d = t_commit.elapsed();
    assert_eq!(c0, commit_state(&state).root, "P1: the incremental root differs from the rebuilt root at position 0");
    // THE REQUEST, before any pass: the sampler's seed derives from it, never chosen by the operator.
    let request = InferenceRequest {
        start: Start { spec_root: kanonic_machine::spec::spec_hash(), model_root: claim.model_root, state_root: c0 },
        input_tokens: tokens.clone(),
        max_output_tokens: claim.max_output_tokens,
        temperature_q12: claim.temperature_q12,
        top_p_q16: claim.top_p_q16,
        client_nonce: claim.client_nonce,
        state_commit_interval: commit_every,
    };
    let seed = request.sampler_seed();
    let post0 = crate::wire::encode_request(&request).map_err(ClaimError::Wire)?;
    out(ClaimEvent::Request { request: &request, bytes: &post0 });
    let mut posts_bytes = post0.len();
    let mut posts: Vec<TrenchPost> = Vec::new();
    let (mut trench_traces, mut trench_ids): (Vec<[u64; DIGEST]>, Vec<usize>) = (Vec::new(), Vec::new());
    let mut trench_leaves: Vec<TraceDigests> = Vec::new();
    // PER-POSITION commit cost, not just the mean: index `i` is the commitment of a state holding `i` MLA rows (`0` is the
    // start, the empty cache); a non-committed position costs the MLA appends only.
    let mut commit_us: Vec<f64> = Vec::with_capacity(total + 1);
    commit_us.push(commit_d.as_secs_f64() * 1e6);
    let mut passes_run = 0usize;
    let mut decode_d = Duration::ZERO;
    let mut sample_d = Duration::ZERO;
    let mut argmaxes: Vec<usize> = Vec::with_capacity(total);
    let mut non_greedy = 0usize;
    let mut kept_min = usize::MAX;
    // A committed position: a multiple of K, or the end (the final state is always committed).
    let committed_at = |p: usize| p as u64 % commit_every == 0 || p == total;
    // The per-pass trace digests on a worker (an honest run), taken back at each trench's end; `pending` passes of
    // the current trench are still on the worker.
    let worker = (seed_lie.is_none() && claim.trace_worker).then(TraceWorker::new);
    let mut pending = 0usize;
    // Drafting: the drafted chunk whose passes the loop is going through, and its counts.
    let mut drafted: Option<Drafted> = None;
    let (mut drafts_proposed, mut drafts_kept, mut draft_chunks) = (0usize, 0usize, 0usize);
    let publish_trench = |out: &mut dyn FnMut(ClaimEvent<'_>), post: &TrenchPost, kept: Option<&TrenchDigests>| -> usize {
        // Atomically, by the caller: a reader never sees a partial post.
        let bytes = crate::wire::encode_post(post).expect("the post encodes");
        out(ClaimEvent::Trench { post, bytes: &bytes, kept });
        bytes.len()
    };
    // PREFILL (spec §9): the honest run's prompt passes run layer-major in chunks, split only where the whole state is
    // needed: a committed pass, a snapshot, or the prompt's end. A seeded run keeps the per-pass loop below: a seed
    // mutates a named pass mid-run, and a chunk cannot apply one inside itself. `chunked_prefill: false` selects the
    // per-pass loop for an honest run too: the two orders must produce the same posts.
    let mut prefill: Option<Prefill> = None;
    if seed_lie.is_none() && prompt_len > 0 && claim.chunked_prefill {
        let mut p = Prefill {
            argmax: Vec::with_capacity(prompt_len),
            traces: Vec::with_capacity(prompt_len),
            leaves: Vec::new(),
            commits: BTreeMap::new(),
            commit_us: BTreeMap::new(),
            decode_s: 0.0,
            last_logits: None,
        };
        let mut a = 0usize;
        while a < prompt_len {
            let mut b = a + 1;
            while b < prompt_len && !committed_at(b) && !snapshot_due(b) {
                b += 1;
            }
            let t_dec = Instant::now();
            let mut c = ChunkTraceCollector::new(b - a);
            let mut sink = |at: kanonic_machine::model::TraceAt, t: usize, v: &[i64]| c.push(at, t, v);
            let logits = model.step_chunk_with(&mut state, &tokens[a..b], &mut sites, None, Some(&mut sink));
            drop(sink);
            p.decode_s += t_dec.elapsed().as_secs_f64();
            assert_eq!(state.pos, start_position + b as u64, "prefill: the counter after a chunk is the start's plus its passes");
            assert_eq!(logits.len(), b - a, "prefill: one logits vector per pass");
            for lg in &logits {
                p.argmax.push(argmax(lg));
            }
            if b == prompt_len {
                p.last_logits = logits.last().cloned();
            }
            for d in c.digests(model.cfg.num_hidden_layers) {
                p.traces.push(d.root());
                if claim.keep_trenches {
                    p.leaves.push(d.clone());
                }
            }
            let i = b - 1;
            let committed = committed_at(b);
            let t_com = Instant::now();
            if committed {
                let check_due = check_every > 0 && (b % check_every == 0 || b == total);
                let (root, layers) = commit_now(model, &mut state, &mut acc, on_device, check_due);
                if check_due {
                    assert_eq!(root, commit_state(&state).root, "prefill P1: the incremental root differs from the rebuilt root at position {b}");
                }
                p.commits.insert(i, (root, layers));
            } else {
                absorb_mla(&state, &mut acc);
            }
            p.commit_us.insert(i, t_com.elapsed().as_secs_f64() * 1e6);
            if snapshot_due(b) {
                if on_device {
                    model.sync_state(&mut state);
                }
                out(ClaimEvent::Snapshot { position: b, state: &state });
            }
            a = b;
        }
        assert_eq!(p.traces.len(), prompt_len, "prefill: one trace per prompt pass");
        decode_d += Duration::from_secs_f64(p.decode_s);
        prefill = Some(p);
    }
    for i in 0..total {
        if let Some(p) = &prefill {
            if i < prompt_len {
                // The chunk advanced the state and produced this pass's digests, logits and (at a boundary) its roots.
                // The LAST prompt pass draws the first reply token, before its post (which carries the drawn id), as
                // the per-pass loop does.
                if i + 1 == prompt_len && i + 1 < end {
                    let logits = p.last_logits.as_ref().expect("the last prompt pass's logits");
                    let t_s = Instant::now();
                    let draw = sample(logits, &params, &seed, i as u64, &model.luts, &mut sites).map_err(|e| ClaimError::Sampler(e.to_string()))?;
                    sample_d += t_s.elapsed();
                    let next = draw.token;
                    if !draw.greedy && draw.token != draw.argmax {
                        non_greedy += 1;
                    }
                    kept_min = kept_min.min(draw.kept.max(1));
                    out(ClaimEvent::Draw { position: i + 1, draw: &draw, vocab: logits.len() });
                    tokens.push(next);
                    trench_ids.push(next);
                    if Some(next) == stop {
                        end = i + 2;
                    }
                }
                let committed = committed_at(i + 1);
                let (state_pub, end_layers) = match p.commits.get(&i) {
                    Some((root, layers)) => (Some(*root), layers.clone()),
                    None => (None, Vec::new()),
                };
                argmaxes.push(p.argmax[i]);
                passes_run += 1;
                commit_us.push(p.commit_us.get(&i).copied().unwrap_or(0.0));
                trench_traces.push(p.traces[i]);
                if p.leaves.len() == prompt_len {
                    trench_leaves.push(p.leaves[i].clone());
                }
                if committed {
                    let j = (i as u64) / commit_every + 1;
                    let post = TrenchPost {
                        index: j,
                        tokens: std::mem::take(&mut trench_ids),
                        ops_root: crate::posts::ops_root(&trench_traces, &state_pub.expect("a committed position publishes its state")),
                    };
                    let kept = claim.keep_trenches.then(|| TrenchDigests {
                        traces: std::mem::take(&mut trench_leaves),
                        position: start_position + i as u64 + 1,
                        layer_roots: end_layers,
                    });
                    posts_bytes += publish_trench(out, &post, kept.as_ref());
                    posts.push(post);
                    trench_traces.clear();
                    trench_ids.clear();
                    trench_leaves.clear();
                }
                continue;
            }
        }
        if i >= end {
            break;
        }
        // Drafting: a drawn token of the reply, followed by a drafter's proposals as ONE chunk.
        if drafted.as_ref().is_some_and(|d| !d.covers(i)) {
            drafted = None;
        }
        if drafted.is_none() && claim.draft > 0 && seed_lie.is_none() && i >= prompt_len {
            if let Some(dr) = drafter.as_deref_mut() {
                // The chunk's passes i..=i+m: none commits or snapshots before its last, and none passes the plan's end.
                let next_commit = ((i as u64 / commit_every + 1) * commit_every) as usize;
                let mut room = claim.draft.min(next_commit - i - 1).min(end - 1 - i);
                if let Some(m) = claim.snapshot_every {
                    let next_snap = ((i as u64 / m + 1) * m) as usize;
                    room = room.min(next_snap - i - 1);
                }
                if room > 0 {
                    let mut props = dr.propose(&tokens[..=i], room);
                    props.truncate(room);
                    // A proposal past the stop token is not a pass the claim can run.
                    if let Some(at) = props.iter().position(|&t| Some(t) == stop) {
                        props.truncate(at + 1);
                    }
                    if !props.is_empty() {
                        let t_dec = Instant::now();
                        if on_device {
                            model.sync_state(&mut state);
                        }
                        let (saved, saved_sites) = (state.clone(), sites.clone());
                        let run = |state: &mut State, sites: &mut Sites, toks: &[usize]| -> (Vec<Vec<i64>>, Vec<TraceDigests>) {
                            let mut c = ChunkTraceCollector::new(toks.len());
                            let mut sink = |at: kanonic_machine::model::TraceAt, t: usize, v: &[i64]| c.push(at, t, v);
                            let logits = model.step_chunk_with(state, toks, sites, None, Some(&mut sink));
                            drop(sink);
                            (logits, c.digests(model.cfg.num_hidden_layers).to_vec())
                        };
                        let mut toks = vec![tokens[i]];
                        toks.extend_from_slice(&props);
                        let (mut logits, mut traces) = run(&mut state, &mut sites, &toks);
                        // The machine's own draws decide (on scratch Sites: the kept passes draw again below).
                        let mut scratch = sites.clone();
                        let mut a = 0usize;
                        for (k, &d) in props.iter().enumerate() {
                            if sample(&logits[k], &params, &seed, (i + k) as u64, &model.luts, &mut scratch).map_err(|e| ClaimError::Sampler(e.to_string()))?.token != d {
                                break;
                            }
                            a += 1;
                        }
                        if a < props.len() {
                            state = saved;
                            sites = saved_sites;
                            toks.truncate(a + 1);
                            (logits, traces) = run(&mut state, &mut sites, &toks);
                        }
                        decode_d += t_dec.elapsed();
                        drafts_proposed += props.len();
                        drafts_kept += a;
                        draft_chunks += 1;
                        // The passes on the trace worker come before these in the trench.
                        if let Some(w) = &worker {
                            for _ in 0..pending {
                                let d = w.take();
                                trench_traces.push(d.root());
                                if claim.keep_trenches {
                                    trench_leaves.push(d);
                                }
                            }
                            pending = 0;
                        }
                        drafted = Some(Drafted { first: i, toks, logits, traces });
                    }
                }
            }
        }
        if let Some(d) = &drafted {
            // One kept pass of the drafted chunk, through the same bookkeeping as a pass run alone.
            let r = i - d.first;
            let last = r + 1 == d.toks.len();
            assert_eq!(d.toks[r], tokens[i], "a kept pass consumed the token the claim holds");
            argmaxes.push(argmax(&d.logits[r]));
            let committed = (i + 1) as u64 % commit_every == 0 || i + 1 == end;
            assert!(!committed || last, "a drafted chunk ends at its committed position");
            let t_com = Instant::now();
            let mut end_layers: Vec<[u64; DIGEST]> = Vec::new();
            let state_pub = if committed {
                let check_due = (check_every > 0 && (i + 1) % check_every == 0) || i + 1 == end;
                let (root, layers) = commit_now(model, &mut state, &mut acc, on_device, check_due);
                if check_due {
                    assert_eq!(root, commit_state(&state).root, "P1: the incremental root differs from the rebuilt root at position {}", i + 1);
                }
                end_layers = layers;
                Some(root)
            } else {
                absorb_mla(&state, &mut acc);
                None
            };
            let com_one = t_com.elapsed();
            commit_d += com_one;
            commit_us.push(com_one.as_secs_f64() * 1e6);
            if snapshot_due(i + 1) {
                assert!(last, "a drafted chunk ends at its snapshot");
                if on_device {
                    model.sync_state(&mut state);
                }
                out(ClaimEvent::Snapshot { position: i + 1, state: &state });
            }
            passes_run += 1;
            trench_traces.push(d.traces[r].root());
            if claim.keep_trenches {
                trench_leaves.push(d.traces[r].clone());
            }
            if i + 1 < end && i + 1 >= prompt_len {
                let t_s = Instant::now();
                let draw = sample(&d.logits[r], &params, &seed, i as u64, &model.luts, &mut sites).map_err(|e| ClaimError::Sampler(e.to_string()))?;
                sample_d += t_s.elapsed();
                if !last {
                    assert_eq!(draw.token, d.toks[r + 1], "a kept proposal is the machine's own draw");
                }
                if !draw.greedy && draw.token != draw.argmax {
                    non_greedy += 1;
                }
                kept_min = kept_min.min(draw.kept.max(1));
                out(ClaimEvent::Draw { position: i + 1, draw: &draw, vocab: d.logits[r].len() });
                tokens.push(draw.token);
                trench_ids.push(draw.token);
                if Some(draw.token) == stop {
                    end = i + 2;
                }
            }
            if committed {
                let j = (i as u64) / commit_every + 1;
                let post = TrenchPost {
                    index: j,
                    tokens: std::mem::take(&mut trench_ids),
                    ops_root: crate::posts::ops_root(&trench_traces, &state_pub.expect("a committed position publishes its state")),
                };
                let kept = claim.keep_trenches.then(|| TrenchDigests {
                    traces: std::mem::take(&mut trench_leaves),
                    position: start_position + i as u64 + 1,
                    layer_roots: end_layers.clone(),
                });
                posts_bytes += publish_trench(out, &post, kept.as_ref());
                posts.push(post);
                trench_traces.clear();
                trench_ids.clear();
                trench_leaves.clear();
            }
            continue;
        }
        let tok = tokens[i];
        assert_eq!(state.pos, start_position + i as u64, "the pre-state counter is the start's position plus the pass index");
        // Position i + 1 commits a state iff it is a multiple of K or the END (known here: the stop token sets `end` one
        // pass ahead).
        let committed = (i + 1) as u64 % commit_every == 0 || i + 1 == end;
        let t_dec = Instant::now();
        let (logits, mut leaves) = match &worker {
            Some(w) => {
                let logits = model.step_with(&mut state, tok, &mut sites, &mut |at, _t, v| w.push(at, v));
                w.end_pass();
                (logits, None)
            }
            None => {
                let (logits, d) = step_traced_leaves(model, &mut state, tok, &mut sites);
                (logits, Some(d))
            }
        };
        // The host copy is read here by a seed at this position and by the commit's rebuilt-root check; a commit alone
        // hashes the heads where the states are (`commit_now`).
        let check_due = committed && ((check_every > 0 && (i + 1) % check_every == 0) || i + 1 == end);
        let reads_state = check_due || matches!(&seed_lie, Some(Seed::HiddenState(p)) | Some(Seed::StateLeaf(p)) if *p == i + 1);
        if on_device && reads_state {
            model.sync_state(&mut state);
        }
        if let Some(Seed::Mid(p)) = &seed_lie {
            if *p == i + 1 {
                leaves.as_mut().expect("a seeded run hashes in the step").mid[1][0] ^= 1;
                out(ClaimEvent::Seeded(format!("SEEDED: layer 1's mid digest forged at position {p} (every out digest and the state honest)")));
            }
        }
        // On the worker the root is taken back at the trench's end (`pending`).
        let trace_root = leaves.as_ref().map(|d| d.root());
        decode_d += t_dec.elapsed();
        if let Some(Seed::HiddenState(p)) = &seed_lie {
            if *p == i + 1 {
                let layer = second_kda_layer(model);
                let kanonic_machine::state::LayerState::Kda(k) = &mut state.layers[layer] else { unreachable!("a KDA layer") };
                let was = k.s()[0];
                k.s_mut()[0] = was.wrapping_add(1 << 12);
                out(ClaimEvent::Seeded(format!(
                    "SEEDED: hidden state: layer {layer} S[0] {was} -> {} at position {p} ({}), and the run continues from it",
                    k.s()[0],
                    if committed { "a committed position" } else { "off the committed positions: never committed" }
                )));
            }
        }
        argmaxes.push(argmax(&logits));
        let t_com = Instant::now();
        // At a committed position the layer roots come with the state root; a trench's kept digests hold them.
        let mut end_layers: Vec<[u64; DIGEST]> = Vec::new();
        let state_root = if committed {
            let (root, layers) = commit_now(model, &mut state, &mut acc, on_device, check_due);
            end_layers = layers;
            Some(root)
        } else {
            absorb_mla(&state, &mut acc);
            None
        };
        let com_one = t_com.elapsed();
        commit_d += com_one;
        commit_us.push(com_one.as_secs_f64() * 1e6);
        if let Some(r) = state_root {
            if (check_every > 0 && (i + 1) % check_every == 0) || i + 1 == end {
                assert_eq!(
                    r,
                    commit_state(&state).root,
                    "P1: the incremental root differs from the rebuilt root at position {} — a stale, corrupted or \
                     foreign accumulator",
                    i + 1
                );
            }
        }
        // What is PUBLISHED for this pass: its trace root and, at a committed position, its state root (seeded below).
        let (mut trace_pub, mut state_pub) = (trace_root, state_root);
        if let Some(Seed::GarbageRoot(p)) = &seed_lie {
            if *p == i + 1 {
                state_pub = Some([0xDEAD_BEEF, 0xFEED_FACE, 0x0BAD_C0DE, 0x1234_5678]);
                out(ClaimEvent::Seeded(format!("SEEDED: garbage state root published at position {p}")));
            }
        }
        if let Some(Seed::Trace(p)) = &seed_lie {
            if *p == i + 1 {
                trace_pub = Some([0xDEAD_BEEF, 0xFEED_FACE, 0x0BAD_C0DE, 0x1234_5678]);
                out(ClaimEvent::Seeded(format!("SEEDED: garbage trace root published at position {p} (its state root honest)")));
            }
        }
        if matches!(&seed_lie, Some(Seed::StateLeaf(p)) if *p == i + 1) {
            // A consistent cheater: one layer's record root forged, the state root published over it, and the forged
            // root kept as what it committed. Every trace leaf is honest.
            let layer = second_kda_layer(model);
            assert!(committed && end_layers.len() > layer, "state-leaf: names a committed position (checked by the caller)");
            end_layers[layer][0] ^= 0xDEAD_BEEF;
            state_pub = Some(state_root_of_layers(start_position + i as u64 + 1, &end_layers));
            out(ClaimEvent::Seeded(format!("SEEDED: forged layer-state root of KDA layer {layer} at position {} (every trace leaf honest)", i + 1)));
        }
        if snapshot_due(i + 1) {
            if on_device {
                model.sync_state(&mut state);
            }
            out(ClaimEvent::Snapshot { position: i + 1, state: &state });
        }
        passes_run += 1;
        match (trace_pub, leaves) {
            (Some(root), Some(d)) => {
                trench_traces.push(root);
                if claim.keep_trenches {
                    trench_leaves.push(d);
                }
            }
            _ => pending += 1,
        }
        // A successor is sampled only inside the loop's bound: after the pass that consumes the stop token (the bound
        // `end` is then that pass + 1) nothing is drawn.
        if i + 1 < end && i + 1 >= prompt_len {
            let t_s = Instant::now();
            // The counter is the request-local pass index, whatever the start (spec §7.2).
            let draw = sample(&logits, &params, &seed, i as u64, &model.luts, &mut sites).map_err(|e| ClaimError::Sampler(e.to_string()))?;
            sample_d += t_s.elapsed();
            let mut next = draw.token;
            if let Some(Seed::Token(p)) = &seed_lie {
                if *p == i + 1 {
                    next = draw.runner_up;
                    assert_ne!(next, draw.token, "SEEDED: sampled {} and published the same token — the seed changed nothing", draw.token);
                    out(ClaimEvent::Seeded(format!("SEEDED: sampled {} published {} at position {p}", draw.token, next)));
                }
            }
            if !draw.greedy && draw.token != draw.argmax {
                non_greedy += 1;
            }
            kept_min = kept_min.min(draw.kept.max(1));
            out(ClaimEvent::Draw { position: i + 1, draw: &draw, vocab: logits.len() });
            if matches!(seed_lie, Some(Seed::Overrun)) && i + 3 == total {
                if let Some(s) = stop {
                    out(ClaimEvent::Seeded(format!("SEEDED overrun: generated position {} is now the stop token {s}; one token follows it", i + 1)));
                    next = s;
                }
            }
            tokens.push(next);
            trench_ids.push(next);
            if Some(next) == stop && !matches!(seed_lie, Some(Seed::Overrun)) {
                end = i + 2;
            }
        }
        // A trench ends at every committed position: its post, published now.
        if committed {
            // The trench's passes still on the trace worker, taken back in pass order after any prefill pass of the trench.
            if let Some(w) = &worker {
                for _ in 0..pending {
                    let d = w.take();
                    trench_traces.push(d.root());
                    if claim.keep_trenches {
                        trench_leaves.push(d);
                    }
                }
                pending = 0;
            }
            let j = (i as u64) / commit_every + 1;
            let post = TrenchPost {
                index: j,
                tokens: std::mem::take(&mut trench_ids),
                ops_root: crate::posts::ops_root(&trench_traces, &state_pub.expect("a committed position publishes its state")),
            };
            // What the operator computed for the trench. Where a seeded root has no tree under it (a garbage root),
            // these digests do not hash to the post, and no reveal of it can be made.
            let kept = claim.keep_trenches.then(|| TrenchDigests {
                traces: std::mem::take(&mut trench_leaves),
                position: start_position + i as u64 + 1,
                layer_roots: end_layers.clone(),
            });
            posts_bytes += publish_trench(out, &post, kept.as_ref());
            posts.push(post);
            trench_traces.clear();
            trench_ids.clear();
            trench_leaves.clear();
        }
    }
    let total = end;
    assert_eq!(tokens.len(), total, "one consumed token per pass");
    assert_eq!(passes_run, tokens.len(), "one pass per consumed token");
    Ok(ClaimRun {
        request,
        posts,
        tokens,
        state,
        sites,
        params,
        commit_us,
        commit: commit_d,
        decode: decode_d,
        sample: sample_d,
        posts_bytes,
        non_greedy,
        kept_min,
        argmaxes,
        drafts_proposed,
        drafts_kept,
        draft_chunks,
    })
}
