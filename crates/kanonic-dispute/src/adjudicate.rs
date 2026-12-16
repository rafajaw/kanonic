//! **The game's rules** (spec §8.7): at the rule point a descent reached, or at a posted token, a K3-Q computation
//! adjudicates, from evidence the referee authenticates against what the descent already knows
//! (`crate::descent::Descent::known`).
//!
//! The referee derives which inputs a rule reads ([`needed_inputs`]) and the previous end state's position. The
//! evidence carries only values and the sibling digests of their paths ([`Shape::climb`]). The arithmetic is the
//! machine's own: `embed_chunk`, the attention half replayed over the trench from its start, the FFN half, the head and
//! the §7.2 draw at the request-local counter.
//! - **fraud**: the recomputed value's digest (or the drawn token) differs from what is committed;
//! - **refuted**: it is equal;
//! - **void** ([`Invalid`]): evidence that does not authenticate, holds the wrong inputs, or leaves the machine's domain
//!   (each domain bound is a typed refusal, checked before the operation it bounds). Void is never a ruling.
//! - **the referee's failure** ([`RefereeFailure`]): neither a ruling nor a void, and never the evidence's fault. The
//!   referee could not rule (its weight sources failed, its model does not hold the rule's piece or is of another
//!   config: `Unavailable`), or an unwind escaped the referee's run (`Unexpected`: an internal assertion, a bug, never
//!   a legitimate path). Every entry point returns it typed, outside the void:
//!   `Result<Result<_, Invalid>, RefereeFailure>`.
//!
//! On a model with a backend (a GPU, `Model::set_backend`), the backend's answer counts only when it is a ruling: on
//! anything else (a device error, memory it refused, any panic of its run, a void) the WHOLE rule runs again on this
//! CPU, from the evidence, and the CPU's answer is the referee's, a failure included. A failing weight source is not
//! the backend's: it is `Unavailable` from either run, and the CPU does not rerun. So the outcome is the CPU's
//! whatever the referee runs on. `Model::backend_run` says which path ruled.

use crate::request::InferenceRequest;
use crate::stage::{holds, layer_from_pre, layer_pre_of, LayerPre};
use crate::layout::{Node, Rule, Shape, TrenchData};
use crate::trace::{vector_leaf, TraceValues};
use kanonic_load::weights::{attn_marker, ffn_marker};
use kanonic_machine::model::Model;
use kanonic_machine::sampler::sample;
use kanonic_machine::sites::Sites;
use kanonic_machine::state::State;
use kanonic_tree::merkle::DIGEST;
use kanonic_tree::rules::{self, from_words, Digest};
use std::collections::HashMap;

/// The disputed trench, from public data. It carries the start's STATE ROOT rather than a request, so a token claim's
/// trench and a decision claim's trench share every rule that reads it (the token rule takes its request separately).
pub struct TrenchCtx<'a> {
    /// The request's start state root (`request.start.state_root`): the previous tree's `State`, or trench 1's.
    pub start_state_root: [u64; DIGEST],
    /// The start state's position counter `P`.
    pub start_position: u64,
    /// The trench's request-local passes.
    pub passes: std::ops::Range<u64>,
    /// Every consumed token: the input, then the posted ids.
    pub tokens: &'a [usize],
    /// The previous trench's posted operations root and its pass count; `None` for trench 1, which starts from the
    /// request's start state.
    pub prev: Option<(Digest, u64)>,
}

/// A decision claim's disputed trench (spec §8.8): the same facts as [`TrenchCtx`] without a token request (the score's
/// τ and options are the caller's, from the decision request).
pub struct DecisionCtx<'a> {
    /// The start state's position counter `P`.
    pub start_position: u64,
    /// The trench's request-local passes.
    pub passes: std::ops::Range<u64>,
    /// Every consumed token: the input (a decision claim draws none).
    pub tokens: &'a [usize],
    /// The previous trench's posted operations root and its pass count; `None` for trench 1.
    pub prev: Option<(Digest, u64)>,
}

/// One trace input: its values, and its path's siblings up to the first node the descent knows. WHICH node it is
/// is the referee's own derivation, by the input's place in the rule's order: the evidence does not say.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InputLeaf {
    pub values: Vec<i64>,
    pub siblings: Vec<Digest>,
}

/// The disputed layer's state at the trench's start: its values, and the siblings of its layer root's path in the
/// previous trench's tree (or the start state's), the end state's position excluded (the referee's own).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreState {
    pub layer: LayerPre,
    pub siblings: Vec<Digest>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Evidence {
    pub inputs: Vec<InputLeaf>,
    pub pre: Option<PreState>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Ruling {
    Fraud { what: &'static str },
    Refuted,
}

/// Why evidence was not ruled on: VOID, never a ruling (spec §8.7). Void comes before any ruling: every check that can
/// void runs before the rule's value is compared (the comparison is a rule's last step), so evidence that is void is
/// never ruled on, whatever value it would give. The reason is a HINT: when several apply, which one is named is not
/// specified.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Invalid {
    NotARulePoint,
    /// There are not as many inputs as the rule reads, or a vector has the wrong width.
    Inputs(&'static str),
    /// This input's path does not authenticate.
    Path(Node),
    /// The pre-state is missing, malformed, outside the machine's domain, or does not authenticate.
    PreState(&'static str),
    /// No token is drawn at this pass.
    NoToken,
    /// The rule's input is outside the machine's own domain: a sampled draw past the 32-bit block counter (spec §7).
    OutOfDomain(String),
}

/// **Why the referee neither ruled nor voided**: its own failure, never the evidence's (spec §8.7). The evidence is not
/// judged: the same bytes go to a referee that can rule.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RefereeFailure {
    /// The referee COULD NOT RULE: its weight sources served no bytes that check ([`kanonic_load::files::Unavailable`]),
    /// its model does not hold the piece the rule reads or is of another config than the game's, or it has a seed hook
    /// armed. Another, provisioned referee rules on the same bytes. The CLI's exit 3.
    Unavailable(String),
    /// An UNEXPECTED failure: an unwind escaped the referee's run (decoding the submission, sizing it, or the rule on
    /// the CPU: an internal assertion or another panic). No legitimate path leads here: it is a defect of the referee
    /// or of its machine. The message is a hint for the diagnosis, never a classification. The CLI's exit 6.
    Unexpected(String),
}

/// `run`, with any unwind out of it turned into a [`RefereeFailure`]: the typed
/// [`kanonic_load::files::Unavailable`] is `Unavailable`, anything else `Unexpected`. The one place a referee's unwind
/// is classified, by its payload's TYPE: the entry points (`adjudicate`, `adjudicate_score`, both games' submissions,
/// the transcript verifiers) each run their whole body under it.
pub(crate) fn run_guarded<T>(run: impl FnOnce() -> T) -> Result<T, RefereeFailure> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).map_err(|e| match e.downcast::<kanonic_load::files::Unavailable>() {
        Ok(u) => RefereeFailure::Unavailable(u.0),
        Err(e) => RefereeFailure::Unexpected(e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()),
    })
}

/// The referee could not rule: unwind with the typed [`kanonic_load::files::Unavailable`], which [`run_guarded`] returns
/// as [`RefereeFailure::Unavailable`].
pub(crate) fn unwind_unavailable(why: String) -> ! {
    std::panic::panic_any(kanonic_load::files::Unavailable(why))
}

fn digest_of(vals: &[i64]) -> Digest {
    from_words(&vector_leaf(vals))
}

/// The tree inputs a rule reads, in order: the referee's own derivation.
pub(crate) fn needed_inputs(shape: &Shape, rule: Rule) -> Vec<Node> {
    let attn = |q: u64, l: u32| crate::stage::attn_input_stages(shape.block, l as usize).into_iter().map(move |s| Shape::out_node(q, s));
    match rule {
        Rule::Embed { .. } | Rule::Position => Vec::new(),
        Rule::LayerAttn { q, l } => (0..=q).flat_map(|qq| attn(qq, l)).collect(),
        Rule::LayerState { l } => (0..shape.passes).flat_map(|qq| attn(qq, l)).collect(),
        Rule::LayerFfn { q, l } => std::iter::once(Node::Mid(q, l))
            .chain(crate::stage::ffn_snapshot_stages(shape.block, l as usize).into_iter().map(|s| Shape::out_node(q, s)))
            .collect(),
    }
}

/// A posted token's head inputs at pass `q`: `v_L`, then the snapshots.
pub(crate) fn head_inputs(shape: &Shape, q: u64) -> Vec<Node> {
    crate::stage::attn_input_stages(shape.block, shape.layers as usize).into_iter().map(|s| Shape::out_node(q, s)).collect()
}

fn authenticated(model: &Model, shape: &Shape, known: &HashMap<Node, Digest>, needed: &[Node], given: &[InputLeaf]) -> Result<Vec<Vec<i64>>, Invalid> {
    if given.len() != needed.len() {
        return Err(Invalid::Inputs("count"));
    }
    let width = model.cfg.hidden_size;
    let none = HashMap::new();
    // Each input is checked AS the node the rule reads at its place: an input put elsewhere fails that node's path.
    for (g, &node) in given.iter().zip(needed) {
        if g.values.len() != width {
            return Err(Invalid::Inputs("width"));
        }
        if !shape.climb(node, digest_of(&g.values), &g.siblings, known, &none) {
            return Err(Invalid::Path(node));
        }
        // The residual's domain (spec §11): every vector a rule reads is the residual stream, which the machine
        // saturates to 32 bits at every write (`Model::add_af1_into_p`, `ops::mix_entries`). A committed value outside
        // it is no value any run writes: void, before any arithmetic sees it. Without this, such values would reach the
        // checked sums (the RMS norm's Σx² leaves u128 over four `i64::MIN`) and stop the rule in every build: the
        // referee's failure where the evidence is void.
        if g.values.iter().any(|&v| i32::try_from(v).is_err()) {
            return Err(Invalid::Inputs("a value outside the residual's 32-bit range"));
        }
    }
    Ok(given.iter().map(|g| g.values.clone()).collect())
}

/// The trench's start state's position (absolute), and the previous tree's shape and known root with the referee's
/// forced position, for the pre-state's path.
pub(crate) fn pre_tree(ctx: &TrenchCtx<'_>, shape: &Shape) -> (u64, Shape, HashMap<Node, Digest>, HashMap<Node, Digest>) {
    let pos0 = ctx.start_position + ctx.passes.start;
    let forced: HashMap<Node, Digest> = [(Node::Pos, rules::u64_leaf(pos0))].into();
    match ctx.prev {
        Some((root, passes)) => (pos0, Shape { passes, ..*shape }, [(Node::Ops, root)].into(), forced),
        None => (pos0, Shape { passes: 1, ..*shape }, [(Node::State, from_words(&ctx.start_state_root))].into(), forced),
    }
}

/// **The referee at a rule point**: `node`, committed as `digest` (the descent's), and `evidence`. A ruling, a void, or
/// the referee's failure ([`RefereeFailure`]).
pub fn adjudicate(model: &Model, ctx: &TrenchCtx<'_>, shape: &Shape, known: &HashMap<Node, Digest>, node: Node, digest: Digest, evidence: &Evidence) -> Result<Result<Ruling, Invalid>, RefereeFailure> {
    run_guarded(|| rule_at_node(model, ctx, shape, known, node, digest, evidence))
}

/// [`adjudicate`] inside an entry point's guard: may unwind, which the guard classifies.
pub(crate) fn rule_at_node(model: &Model, ctx: &TrenchCtx<'_>, shape: &Shape, known: &HashMap<Node, Digest>, node: Node, digest: Digest, evidence: &Evidence) -> Result<Ruling, Invalid> {
    ruled(model, || adjudicate_total(model, ctx, shape, known, node, digest, evidence))
}

/// **The referee's run of a rule, on the model's backend when it has one.** With no backend, one CPU run. With one,
/// the backend's answer counts ONLY when it is a ruling: on anything else (a device error, a buffer the device refused,
/// any panic of its run, a void, an `Err`) the WHOLE rule runs again on this CPU, from the evidence, with the backend
/// switched off at every site ([`Model::without_backend`]), and the CPU's answer is the referee's. Never op by op:
/// after a failure the device's state (a KDA state it holds, its mirrors) is not the host's. So the referee's outcome is
/// the CPU's whatever it runs on, and its rulings are the CPU's wherever the device computes the CPU's values (the
/// backend's contract). The CPU's run is not caught here: an unwind out of it reaches the entry point's guard
/// ([`run_guarded`]), so only the CPU can give [`RefereeFailure::Unexpected`]. A failure of the referee's weight sources
/// ([`kanonic_load::files::Unavailable`]) is not a backend failure: it is handed on from either run, so the CPU does
/// not rerun a rule it could not read either.
/// [`Model::backend_run`] says which path ruled. The backend's run starts from an EMPTY device
/// ([`Model::release_backend`]): what a rule needs there is a function of the rule, never of the rules before
/// it, and a release that fails is a failure of the backend's run like any other.
///
/// **A referee whose model has a seed hook armed does not rule** ([`Model::armed_fault_hooks`]): it unwinds with
/// [`kanonic_load::files::Unavailable`], "the referee could not rule", before any run. The hooks are public fields of the
/// one build every party runs, for the tests and the demonstrations; a seeded referee's ruling would be a ruling of
/// another machine.
fn ruled(model: &Model, run: impl Fn() -> Result<Ruling, Invalid>) -> Result<Ruling, Invalid> {
    use kanonic_machine::model::BackendRun;
    let armed = model.armed_fault_hooks();
    if !armed.is_empty() {
        std::panic::panic_any(kanonic_load::files::Unavailable(format!(
            "the referee's model has seed hook(s) {armed:?} armed: a referee rules only on the honest machine"
        )));
    }
    // A test's seeded bug inside the rule's run ([`seeded`]): it fires on every attempt.
    let run = || {
        #[cfg(test)]
        seeded::panic_if_armed();
        run()
    };
    if !model.has_backend() {
        model.set_backend_run(BackendRun::Cpu);
        return run();
    }
    let on_backend = || {
        model.release_backend();
        run()
    };
    let why = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(on_backend)) {
        Ok(Ok(ruling)) => {
            model.set_backend_run(BackendRun::Backend);
            return Ok(ruling);
        }
        Ok(Err(void)) => format!("{void:?}"),
        Err(e) if e.is::<kanonic_load::files::Unavailable>() => std::panic::resume_unwind(e),
        Err(e) => format!("a panic ({})", e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()),
    };
    model.set_backend_run(BackendRun::CpuAfterBackend(why));
    model.without_backend(run)
}

/// A test's seeded bug inside every rule's run on its thread: armed, [`ruled`]'s run panics with a `String`, as an
/// internal assertion would.
#[cfg(test)]
pub(crate) mod seeded {
    thread_local! {
        pub(crate) static PANIC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    pub(crate) fn panic_if_armed() {
        if PANIC.get() {
            panic!("{}", String::from("a seeded bug in the rule's run"));
        }
    }
}

fn verdict(equal: bool, what: &'static str) -> Ruling {
    if equal {
        Ruling::Refuted
    } else {
        Ruling::Fraud { what }
    }
}

fn adjudicate_total(model: &Model, ctx: &TrenchCtx<'_>, shape: &Shape, known: &HashMap<Node, Digest>, node: Node, digest: Digest, ev: &Evidence) -> Result<Ruling, Invalid> {
    let rule = shape.rule(node).ok_or(Invalid::NotARulePoint)?;
    // What the referee's model must hold for this rule: checked before the evidence, which it does not depend on.
    let (marker, what) = match rule {
        Rule::Position => (None, ""),
        Rule::Embed { .. } => (Some("model.embed_tokens.weight".to_string()), "the embedding"),
        Rule::LayerAttn { l, .. } | Rule::LayerState { l } => (Some(attn_marker(l as usize)), "the layer's attention half"),
        Rule::LayerFfn { l, .. } => (Some(ffn_marker(l as usize)), "the layer's FFN half"),
    };
    // The embedding rule's referee may hold only its row: the row of the token the pass consumes.
    let held = match rule {
        Rule::Embed { q } => crate::stage::holds_embedding_row(model, ctx.tokens[(ctx.passes.start + q) as usize]),
        _ => marker.is_none_or(|m| holds(model, &m)),
    };
    // A pre-state where the rule reads none is void, as its bytes are (`submit_bytes` derives a length without one): the
    // typed and the byte submission of one evidence get one outcome.
    if ev.pre.is_some() && !matches!(rule, Rule::LayerAttn { .. } | Rule::LayerState { .. }) {
        return Err(Invalid::PreState("surplus: this rule reads no state"));
    }
    if !held {
        unwind_unavailable(format!("the referee's model does not hold {what}"));
    }
    let values = authenticated(model, shape, known, &needed_inputs(shape, rule), &ev.inputs)?;
    let mut sites = Sites::new();
    match rule {
        Rule::Position => Ok(verdict(rules::u64_leaf(ctx.start_position + ctx.passes.end) == digest, "position")),
        Rule::Embed { q } => {
            let token = ctx.tokens[(ctx.passes.start + q) as usize];
            let v0 = model.embed_chunk(&[token], &mut sites).pop().expect("one token");
            Ok(verdict(digest_of(&v0) == digest, "output"))
        }
        Rule::LayerFfn { l, .. } => {
            let out = model.layer_ffn_half(l as usize, 0, values[0].clone(), &values[1..], &mut sites);
            Ok(verdict(digest_of(&out) == digest, "output"))
        }
        Rule::LayerAttn { l, .. } | Rule::LayerState { l } => {
            let pre = ev.pre.as_ref().ok_or(Invalid::PreState("missing"))?;
            let (pos0, prev_shape, prev_known, forced) = pre_tree(ctx, shape);
            let ls = layer_from_pre(model, l as usize, &pre.layer, pos0).map_err(Invalid::PreState)?;
            let root = crate::state_tree::layer_state_root_checked(&ls).ok_or(Invalid::PreState("not canonical"))?;
            if !prev_shape.climb(Node::Layer(l), from_words(&root), &pre.siblings, &prev_known, &forced) {
                return Err(Invalid::PreState("does not authenticate"));
            }
            let mut st = model.new_state();
            st.pos = pos0;
            st.layers[l as usize] = ls;
            let mut st = crate::honest::own_pre_state(model, &st);
            let per = crate::stage::attn_input_stages(shape.block, l as usize).len();
            let (last, ruled_at) = match rule {
                Rule::LayerAttn { q, .. } => (q, Some(q)),
                _ => (shape.passes - 1, None),
            };
            let mut ruled = None;
            for qq in 0..=last {
                let at = qq as usize * per;
                if Some(qq) == ruled_at {
                    let mut p = values[at].clone();
                    let mut b: Vec<Vec<i64>> = values[at + 1..at + per].to_vec();
                    let m = model.layer_attn_half(l as usize, 0, &mut p, &mut b, &mut st.layers[l as usize], &mut sites, None);
                    ruled = Some(verdict(digest_of(&m) == digest, "output"));
                } else {
                    // A pass whose output no rule compares only advances the layer's state (the same state, and the
                    // same void set: `Model::layer_attn_state`). On a DSA layer it scores no cached key.
                    model.layer_attn_state(l as usize, &values[at], &values[at + 1..at + per], &mut st.layers[l as usize], &mut sites);
                }
            }
            Ok(match ruled {
                Some(r) => r,
                None => {
                    // A backend holds a KDA layer's state on its device while it steps it (`MatmulBackend::kda_heads`):
                    // bring it back before the state is read, as every read of a claim's state is (`Model::sync_state`).
                    // Without it the host copy's guard panics, and a GPU referee's state rule at a KDA layer never rules.
                    model.sync_state(&mut st);
                    verdict(from_words(&crate::state_tree::layer_state_root(&st.layers[l as usize])) == digest, "state")
                }
            })
        }
    }
}

/// **The referee at a posted token**: the token drawn at the trench's pass `q`, against what the descent knows.
pub(crate) fn adjudicate_token(
    model: &Model,
    ctx: &TrenchCtx<'_>,
    request: &InferenceRequest,
    shape: &Shape,
    known: &HashMap<Node, Digest>,
    q: u64,
    evidence: &Evidence,
) -> Result<Ruling, Invalid> {
    ruled(model, || {
        let p = ctx.passes.start + q;
        let (input, n) = (request.input_tokens.len() as u64, ctx.tokens.len() as u64);
        if q >= shape.passes || p + 1 < input || p + 1 >= n {
            return Err(Invalid::NoToken);
        }
        if !holds(model, "lm_head.weight") {
            unwind_unavailable("the referee's model does not hold the head".into());
        }
        if evidence.pre.is_some() {
            return Err(Invalid::PreState("surplus: this rule reads no state"));
        }
        let values = authenticated(model, shape, known, &head_inputs(shape, q), &evidence.inputs)?;
        let mut sites = Sites::new();
        let logits = model.head_one(0, p, &values[0], &values[1..], &mut sites);
        let params = request.sampler_params().map_err(|_| Invalid::Inputs("the request's sampler fields"))?;
        // The request-local pass index is the sampler's counter (spec §7.2).
        // A sampled draw past the 32-bit block counter is outside the machine (spec §7): void, never a ruling.
        let draw = sample(&logits, &params, &request.sampler_seed(), p, &model.luts, &mut sites).map_err(|e| Invalid::OutOfDomain(e.to_string()))?;
        Ok(verdict(draw.token == ctx.tokens[(p + 1) as usize], "token"))
    })
}

/// **The referee at a decision claim's score** (spec §8.8): the Q0.16 vector posted with the claim's last post,
/// recomputed from the head's authenticated inputs at the claim's last pass. The score is
/// [`kanonic_machine::decision::score`] over the request's options and τ; a vector that differs is Fraud. The evidence is
/// the head's inputs, exactly the token rule's. A ruling, a void, or the referee's failure ([`RefereeFailure`]).
pub fn adjudicate_score(
    model: &Model,
    ctx: &DecisionCtx<'_>,
    shape: &Shape,
    known: &HashMap<Node, Digest>,
    q: u64,
    options: &[u32],
    temperature_q12: u64,
    claimed: &[u32],
    evidence: &Evidence,
) -> Result<Result<Ruling, Invalid>, RefereeFailure> {
    run_guarded(|| rule_score(model, ctx, shape, known, q, options, temperature_q12, claimed, evidence))
}

/// [`adjudicate_score`] inside an entry point's guard: may unwind, which the guard classifies.
pub(crate) fn rule_score(
    model: &Model,
    ctx: &DecisionCtx<'_>,
    shape: &Shape,
    known: &HashMap<Node, Digest>,
    q: u64,
    options: &[u32],
    temperature_q12: u64,
    claimed: &[u32],
    evidence: &Evidence,
) -> Result<Ruling, Invalid> {
    ruled(model, || {
        let p = ctx.passes.start + q;
        let n = ctx.tokens.len() as u64;
        if q >= shape.passes || p + 1 != n {
            return Err(Invalid::NoToken);
        }
        if !holds(model, "lm_head.weight") {
            unwind_unavailable("the referee's model does not hold the head".into());
        }
        if evidence.pre.is_some() {
            return Err(Invalid::PreState("surplus: this rule reads no state"));
        }
        let values = authenticated(model, shape, known, &head_inputs(shape, q), &evidence.inputs)?;
        let mut sites = Sites::new();
        let logits = model.head_one(0, p, &values[0], &values[1..], &mut sites);
        let params = kanonic_machine::sampler::SamplerParams::from_request(temperature_q12, 65_536)
            .map_err(|_| Invalid::Inputs("the request's sampler fields"))?;
        let opts: Vec<usize> = options.iter().map(|&o| o as usize).collect();
        let score = kanonic_machine::decision::score(&logits, &opts, params, &model.luts, &mut sites).probs_q16;
        Ok(verdict(score == claimed, "score"))
    })
}

/// What the challenger holds for the disputed trench: its digests and values, the state at the trench's start, and
/// the previous trench's digests (the start state's, for trench 1).
pub struct OwnTrench<'a> {    pub data: TrenchData<'a>,
    pub values: &'a [TraceValues],
    pub start: &'a State,
    pub prev: TrenchData<'a>,
}

fn inputs_of(shape: &Shape, own: &OwnTrench<'_>, known: &HashMap<Node, Digest>, needed: &[Node]) -> Vec<InputLeaf> {
    let none = HashMap::new();
    // The trench's digests once: an attention rule reads up to nine inputs for every pass it replays, and their paths
    // share most of their siblings.
    let kept = shape.keep(&own.data);
    needed
        .iter()
        .map(|&node| {
            let values = match node {
                Node::V0(q) => own.values[q as usize].out[0].clone(),
                Node::Mid(q, l) => own.values[q as usize].mid[l as usize].clone(),
                Node::Out(q, l) => own.values[q as usize].out[l as usize + 1].clone(),
                _ => unreachable!("a trace value"),
            };
            InputLeaf { values, siblings: shape.siblings_up_with(&own.data, node, known, &none, Some(&kept)) }
        })
        .collect()
}

/// **The challenger's evidence** at a rule point, from its own data and the descent's transcript.
pub(crate) fn evidence_for(ctx: &TrenchCtx<'_>, shape: &Shape, own: &OwnTrench<'_>, known: &HashMap<Node, Digest>, node: Node) -> Evidence {
    let rule = shape.rule(node).expect("a rule point");
    let inputs = inputs_of(shape, own, known, &needed_inputs(shape, rule));
    let pre = match rule {
        Rule::LayerAttn { l, .. } | Rule::LayerState { l } => {
            let (_, prev_shape, prev_known, forced) = pre_tree(ctx, shape);
            Some(PreState { layer: layer_pre_of(own.start, l as usize), siblings: prev_shape.siblings_up(&own.prev, Node::Layer(l), &prev_known, &forced) })
        }
        _ => None,
    };
    Evidence { inputs, pre }
}

/// The challenger's evidence for the token drawn at the trench's pass `q`.
pub fn evidence_for_token(shape: &Shape, own: &OwnTrench<'_>, known: &HashMap<Node, Digest>, q: u64) -> Evidence {
    Evidence { inputs: inputs_of(shape, own, known, &head_inputs(shape, q)), pre: None }
}

/// The digests of a state as a trench's end state (no traces): for the previous tree's `State` part.
#[cfg(test)]
pub(crate) fn state_data(st: &State) -> (u64, Vec<[u64; DIGEST]>) {
    let c = crate::state_tree::commit_state(st);
    (c.position, c.layers.iter().map(|l| l.root()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descent::{first_difference, Descent, Phase};
    use crate::honest::load_model_rooted;
    use crate::harness::{run, Run, N, PROMPT};
    use crate::posts::{trench_passes, TrenchPost};
    use crate::trace::TraceDigests;
    use kanonic_machine::state::LayerState;

    /// One trench of a run, as the defender holds it: its shape, its passes, its trace digests, its end state, its root.
    struct Side {
        shape: Shape,
        passes: std::ops::Range<u64>,
        traces: Vec<TraceDigests>,
        position: u64,
        roots: Vec<[u64; DIGEST]>,
    }

    fn side(model: &Model, r: &Run, k: u64, j: u64) -> Side {
        let n = r.values.len() as u64;
        let passes = trench_passes(j, k, n);
        let (position, roots) = state_data(&r.states[passes.end as usize]);
        let shape = Shape { passes: passes.end - passes.start, layers: model.cfg.num_hidden_layers as u32, block: model.cfg.attn_res_block_size };
        Side { shape, traces: r.leaves[passes.start as usize + 1..=passes.end as usize].to_vec(), passes, position, roots }
    }

    fn data(s: &Side) -> TrenchData<'_> {
        TrenchData { traces: &s.traces, position: s.position, layer_roots: &s.roots }
    }

    /// The previous trench's digests as the challenger holds them (the start state's, for trench 1).
    struct Prev {
        traces: Vec<TraceDigests>,
        position: u64,
        roots: Vec<[u64; DIGEST]>,
    }

    fn prev_of(r: &Run, k: u64, passes: &std::ops::Range<u64>) -> Prev {
        let (position, roots) = state_data(&r.states[passes.start as usize]);
        let traces = if passes.start == 0 { Vec::new() } else { r.leaves[(passes.start - k) as usize + 1..=passes.start as usize].to_vec() };
        Prev { traces, position, roots }
    }

    /// A descent to `target` against a defender answering from `def`.
    fn descend_to(s: &Shape, root: Digest, def: &TrenchData<'_>, target: Node) -> Descent {
        let chain = s.chain(target);
        let mut d = Descent::open(*s, root);
        loop {
            match d.phase().clone() {
                Phase::AwaitReveal { node, .. } => d.answer_reveal(&s.reveal(def, node)).expect("the defender's reveal"),
                Phase::AwaitPoint { branches } => {
                    let i = branches.iter().position(|(n, _)| chain.contains(n)).expect("on the target's path");
                    d.point(i).expect("a branch");
                }
                Phase::AtRule { .. } => return d,
            }
        }
    }

    /// The honest challenger's descent against a defender answering from `def`, comparing with `own`.
    fn honest_descent(s: &Shape, def: &TrenchData<'_>, own: &TrenchData<'_>) -> Descent {
        let mut d = Descent::open(*s, s.digest(def, Node::Ops));
        loop {
            match d.phase().clone() {
                Phase::AwaitReveal { node, .. } => d.answer_reveal(&s.reveal(def, node)).expect("the defender's reveal"),
                Phase::AwaitPoint { branches } => d.point(first_difference(s, &branches, own).expect("a difference")).expect("a branch"),
                Phase::AtRule { .. } => return d,
            }
        }
    }

    fn ctx<'a>(r: &'a Run, tokens: &'a [usize], start_position: u64, passes: &std::ops::Range<u64>, posts: &[TrenchPost], j: u64, k: u64) -> TrenchCtx<'a> {
        let prev = if j == 1 { None } else { Some((posts[(j - 2) as usize].ops_root, k)) };
        TrenchCtx { start_state_root: r.request.start.state_root, start_position, passes: passes.clone(), tokens, prev }
    }

    /// Every rule point and every posted token of honest trenches is refuted with the challenger's own evidence:
    /// K = 1, 3 and 4 from the empty start, and K = 4 from a 3-token prefix (a nonzero start position).
    #[test]
    fn every_honest_rule_point_and_token_is_refuted() {
        let model = load_model_rooted();
        let toks = crate::honest::tokens_rooted();
        let mut prefix = model.new_state();
        let mut sites = Sites::new();
        for &t in &toks[PROMPT..PROMPT + 3] {
            let _ = model.step(&mut prefix, t, &mut sites);
        }
        let (mut points, mut tokens_ruled, mut undrawn) = (0usize, 0usize, 0usize);
        for (k, start) in [(1u64, model.new_state()), (3, model.new_state()), (4, model.new_state()), (4, prefix.clone())] {
            let p0 = start.pos;
            let r = run(&model, start, None, k, PROMPT, &|_, _| {});
            let posts = r.posts.clone();
            let tokens = r.tokens.clone();
            let input = r.request.input_tokens.len() as u64;
            for post in &posts {
                let s = side(&model, &r, k, post.index);
                let c = ctx(&r, &tokens, p0, &s.passes, &posts, post.index, k);
                let pv = prev_of(&r, k, &s.passes);
                let own = OwnTrench {
                    data: data(&s),
                    values: &r.values[s.passes.start as usize..s.passes.end as usize],
                    start: &r.states[s.passes.start as usize],
                    prev: TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &pv.roots },
                };
                for target in s.shape.nodes().into_iter().filter(|&n| s.shape.rule(n).is_some()) {
                    let d = descend_to(&s.shape, post.ops_root, &data(&s), target);
                    let Phase::AtRule { node, digest } = d.phase().clone() else { unreachable!() };
                    let ev = evidence_for(&c, &s.shape, &own, d.known(), node);
                    assert_eq!(adjudicate(&model, &c, &s.shape, d.known(), node, digest, &ev), Ok(Ok(Ruling::Refuted)), "K = {k}, start {p0}, trench {}: {node:?}", post.index);
                    points += 1;
                }
                let known: HashMap<Node, Digest> = [(Node::Ops, post.ops_root)].into();
                for q in 0..s.shape.passes {
                    let p = s.passes.start + q;
                    let ev = evidence_for_token(&s.shape, &own, &known, q);
                    if p + 1 >= input && p + 1 < tokens.len() as u64 {
                        assert_eq!(adjudicate_token(&model, &c, &r.request, &s.shape, &known, q, &ev), Ok(Ruling::Refuted), "K = {k}, start {p0}: the token drawn at pass {p}");
                        tokens_ruled += 1;
                    } else {
                        // A prompt pass before the last, or the last pass: no token is drawn, so there is nothing to rule.
                        assert_eq!(adjudicate_token(&model, &c, &r.request, &s.shape, &known, q, &ev), Err(Invalid::NoToken), "K = {k}, start {p0}: no token is drawn at pass {p}");
                        undrawn += 1;
                    }
                }
            }
        }
        assert!(undrawn >= 8, "the premise: each run has a prompt pass before the last and a last pass");
        eprintln!("{points} rule points and {tokens_ruled} posted tokens refuted; {undrawn} passes that draw no token are no ruling");
    }

    /// Each rule convicts its own fault, reached by the honest challenger's descent.
    #[test]
    fn each_rule_convicts_its_own_fault() {
        let model = load_model_rooted();
        let k = 4u64;
        let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
        let posts = r.posts.clone();
        let tokens = r.tokens.clone();
        let top = model.cfg.num_hidden_layers - 1;
        // (trench, forgery, the rule point the descent must end at, the ruling)
        type Forge = fn(&mut Side);
        let cases: Vec<(u64, &str, Forge, Node, &str)> = vec![
            (1, "V0 at pass 1", |s| s.traces[1].out[0][0] ^= 1, Node::V0(1), "output"),
            (1, "layer 0's mid at pass 2", |s| s.traces[2].mid[0][0] ^= 1, Node::Mid(2, 0), "output"),
            (1, "the last layer's output at pass 1", |s| {
                let l = s.traces[1].out.len() - 1;
                s.traces[1].out[l][0] ^= 1
            }, Node::Out(1, top as u32), "output"),
            (1, "the end state's position", |s| s.position += 1, Node::Pos, "position"),
            (1, "layer 1's end-state record", |s| s.roots[1][0] ^= 1, Node::Layer(1), "state"),
            (2, "layer 0's mid at trench 2's first pass", |s| s.traces[0].mid[0][0] ^= 1, Node::Mid(0, 0), "output"),
        ];
        for (j, what, forge, want, kind) in cases {
            let honest = side(&model, &r, k, j);
            let mut def = side(&model, &r, k, j);
            forge(&mut def);
            let c = ctx(&r, &tokens, 0, &honest.passes, &posts, j, k);
            let pv = prev_of(&r, k, &honest.passes);
            let own = OwnTrench {
                data: data(&honest),
                values: &r.values[honest.passes.start as usize..honest.passes.end as usize],
                start: &r.states[honest.passes.start as usize],
                prev: TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &pv.roots },
            };
            let d = honest_descent(&honest.shape, &data(&def), &data(&honest));
            let Phase::AtRule { node, digest } = d.phase().clone() else { unreachable!() };
            assert_eq!(node, want, "{what}: the descent ends at the forgery");
            let ev = evidence_for(&c, &honest.shape, &own, d.known(), node);
            assert_eq!(adjudicate(&model, &c, &honest.shape, d.known(), node, digest, &ev), Ok(Ok(Ruling::Fraud { what: kind })), "{what}");
        }
        // A hidden-state fault: the operator's REAL state of layer 1 (KDA) is changed at one position and its run goes on
        // from it over the same tokens, so its whole tree is a wrong machine's. Mid-trench (position 2) the first
        // committed value that differs is layer 1's mid at the next pass; at the trench's end (position 4) no trace of
        // the trench shows it, and the end state's layer record does.
        for (at, want, kind) in [(2usize, Node::Mid(2, 1), "output"), (4, Node::Layer(1), "state")] {
            let f = run(&model, model.new_state(), Some(&tokens), k, PROMPT, &|t, st: &mut State| {
                if t == at {
                    let LayerState::Kda(kd) = &mut st.layers[1] else { panic!("layer 1 is KDA in the fixture") };
                    kd.s_mut()[0] = kd.s()[0].wrapping_add(1 << 12);
                }
            });
            let honest = side(&model, &r, k, 1);
            let def = side(&model, &f, k, 1);
            assert_ne!(honest.shape.digest(&data(&def), Node::Ops), posts[0].ops_root, "the premise: the hidden fault at position {at} moves trench 1's root");
            let c = ctx(&r, &tokens, 0, &honest.passes, &posts, 1, k);
            let pv = prev_of(&r, k, &honest.passes);
            let own = OwnTrench {
                data: data(&honest),
                values: &r.values[honest.passes.start as usize..honest.passes.end as usize],
                start: &r.states[honest.passes.start as usize],
                prev: TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &pv.roots },
            };
            let d = honest_descent(&honest.shape, &data(&def), &data(&honest));
            let Phase::AtRule { node, digest } = d.phase().clone() else { unreachable!() };
            assert_eq!(node, want, "a hidden-state fault at position {at}: the first committed value that differs");
            let ev = evidence_for(&c, &honest.shape, &own, d.known(), node);
            assert_eq!(adjudicate(&model, &c, &honest.shape, d.known(), node, digest, &ev), Ok(Ok(Ruling::Fraud { what: kind })), "a hidden-state fault at position {at}");
        }
        // A substituted token: the operator posts another token and computes on from it, so the trench's root agrees with
        // the challenger's replay of the posts; the head convicts.
        let mut forced = tokens.clone();
        let at = PROMPT + 1;
        forced[at] = (forced[at] + 1) % 1000;
        let f = run(&model, model.new_state(), Some(&forced), k, PROMPT, &|_, _| {});
        let fposts = f.posts.clone();
        let ftokens = f.tokens.clone();
        let s = side(&model, &f, k, 1);
        let c = ctx(&f, &ftokens, 0, &s.passes, &fposts, 1, k);
        let pv = prev_of(&f, k, &s.passes);
        let own = OwnTrench { data: data(&s), values: &f.values[0..s.passes.end as usize], start: &f.states[0], prev: TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &pv.roots } };
        let known: HashMap<Node, Digest> = [(Node::Ops, fposts[0].ops_root)].into();
        let q = (at - 1) as u64;
        let ev = evidence_for_token(&s.shape, &own, &known, q);
        assert_eq!(adjudicate_token(&model, &c, &f.request, &s.shape, &known, q, &ev), Ok(Ruling::Fraud { what: "token" }), "the substituted token");
        eprintln!("every rule convicted its own fault, and the head the substituted token");
    }

    /// A referee holding only what a rule reads (one half of one layer; the embedding rule: the ONE row of the token its
    /// pass consumes; a posted token: the head) rules as the full model does, convicts another digest, and a referee
    /// holding another piece (another layer's half, the head for the embedding, another row, a row for a token) COULD
    /// NOT RULE (`RefereeFailure::Unavailable`): never a ruling, and never a void of the evidence. The head's holder holds no embedding; a row's holder holds no head and no table.
    #[test]
    fn a_referee_holding_one_half_rules_and_another_could_not_rule() {
        use crate::harness::{holding, pieces, Piece};
        let model = load_model_rooted();
        let k = 4u64;
        let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
        let posts = r.posts.clone();
        let tokens = r.tokens.clone();
        let input = r.request.input_tokens.len() as u64;
        let stages = pieces(&model);
        let small: Vec<Model> = stages.iter().map(|&s| holding(s)).collect();
        let holder = |piece: Piece| &small[stages.iter().position(|&x| x == piece).expect("a piece")];
        let held = |m: &Model, name: &str| m.weights.tensors.contains_key(name);
        let embed = kanonic_load::weights::EMBED_TOKENS;
        assert!(held(holder(Piece::Head), "lm_head.weight") && !held(holder(Piece::Head), embed), "the head's holder: the head, no embedding");
        let vocab = model.cfg.vocab_size;
        let mut rows: std::collections::BTreeMap<usize, Model> = std::collections::BTreeMap::new();
        let (mut ruled, mut tokens_ruled, mut embeds) = (0usize, 0usize, 0usize);
        for post in &posts {
            let s = side(&model, &r, k, post.index);
            let c = ctx(&r, &tokens, 0, &s.passes, &posts, post.index, k);
            let pv = prev_of(&r, k, &s.passes);
            let own = OwnTrench {
                data: data(&s),
                values: &r.values[s.passes.start as usize..s.passes.end as usize],
                start: &r.states[s.passes.start as usize],
                prev: TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &pv.roots },
            };
            for target in s.shape.nodes().into_iter().filter(|&n| s.shape.rule(n).is_some()) {
                // The piece a rule reads, and a piece that does not hold it (the position needs none).
                let (right, wrong) = match s.shape.rule(target).expect("a rule point") {
                    Rule::Position => (Piece::Ffn(0), vec![]),
                    Rule::Embed { q } => {
                        let t = tokens[(s.passes.start + q) as usize];
                        embeds += 1;
                        (Piece::EmbedRow(t), vec![Piece::Head, Piece::Attn(0), Piece::EmbedRow((t + 1) % vocab)])
                    }
                    Rule::LayerAttn { l, .. } | Rule::LayerState { l } => (Piece::Attn(l as usize), vec![Piece::Ffn(l as usize)]),
                    Rule::LayerFfn { l, .. } => (Piece::Ffn(l as usize), vec![Piece::Attn(l as usize)]),
                };
                for p in [right].iter().chain(&wrong) {
                    if let Piece::EmbedRow(t) = *p {
                        rows.entry(t).or_insert_with(|| {
                            let m = holding(Piece::EmbedRow(t));
                            assert!(!held(&m, embed) && !held(&m, "lm_head.weight"), "row {t}'s holder: no table, no head");
                            m
                        });
                    }
                }
                let by = |p: Piece| match p {
                    Piece::EmbedRow(t) => &rows[&t],
                    p => holder(p),
                };
                let d = descend_to(&s.shape, post.ops_root, &data(&s), target);
                let Phase::AtRule { node, digest } = d.phase().clone() else { unreachable!() };
                let ev = evidence_for(&c, &s.shape, &own, d.known(), node);
                assert_eq!(adjudicate(by(right), &c, &s.shape, d.known(), node, digest, &ev), Ok(Ok(Ruling::Refuted)), "trench {}: {node:?} by the holder of {right:?}", post.index);
                let mut other = digest;
                other[0] ^= 1;
                assert!(matches!(adjudicate(by(right), &c, &s.shape, d.known(), node, other, &ev), Ok(Ok(Ruling::Fraud { .. }))), "trench {}: {node:?}, another digest", post.index);
                for w in wrong {
                    let got = adjudicate(by(w), &c, &s.shape, d.known(), node, digest, &ev);
                    assert!(matches!(got, Err(RefereeFailure::Unavailable(_))), "trench {}: {node:?} by the holder of {w:?}: {got:?}", post.index);
                }
                ruled += 1;
            }
            let known: HashMap<Node, Digest> = [(Node::Ops, post.ops_root)].into();
            for q in 0..s.shape.passes {
                let p = s.passes.start + q;
                if p + 1 >= input && p + 1 < tokens.len() as u64 {
                    let ev = evidence_for_token(&s.shape, &own, &known, q);
                    let token = |m: &Model| run_guarded(|| adjudicate_token(m, &c, &r.request, &s.shape, &known, q, &ev));
                    assert_eq!(token(holder(Piece::Head)), Ok(Ok(Ruling::Refuted)), "the token drawn at pass {p}, by the head's holder");
                    let unavailable = Err(RefereeFailure::Unavailable("the referee's model does not hold the head".into()));
                    assert_eq!(token(holder(Piece::Attn(0))), unavailable, "the token drawn at pass {p}, by a layer's holder");
                    let row = rows.values().next().expect("the premise: a row's holder was made");
                    assert_eq!(token(row), unavailable, "the token drawn at pass {p}, by a row's holder");
                    tokens_ruled += 1;
                }
            }
        }
        assert!(embeds >= 6 && rows.len() >= 2, "the premise: {embeds} embedding rule points, {} rows", rows.len());
        eprintln!("{ruled} rule points ({embeds} embeddings, by {} one-row referees) and {tokens_ruled} tokens ruled by a referee holding one piece; another piece is void", rows.len());
    }

    /// **A pre-state where the rule reads none is void through the TYPED path too**, as its bytes are
    /// through `submit_bytes` (the derived length has no pre-state, and the encoding with one is longer). At K = 3 from
    /// the empty start, in the first trench: every rule point that reads no state (the embedding, the FFN halves, the
    /// position) and every drawn token, each with the honest evidence (Refuted: the control) and with a surplus
    /// pre-state taken from a state rule's honest evidence in the same trench (void).
    #[test]
    fn a_surplus_pre_state_is_void_typed_as_in_bytes() {
        let model = load_model_rooted();
        let k = 3u64;
        let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
        let (posts, tokens) = (r.posts.clone(), r.tokens.clone());
        let post = &posts[0];
        let s = side(&model, &r, k, post.index);
        let c = ctx(&r, &tokens, 0, &s.passes, &posts, post.index, k);
        let pv = prev_of(&r, k, &s.passes);
        let own = OwnTrench {
            data: data(&s),
            values: &r.values[s.passes.start as usize..s.passes.end as usize],
            start: &r.states[s.passes.start as usize],
            prev: TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &pv.roots },
        };
        let at = |node: Node| {
            let d = descend_to(&s.shape, post.ops_root, &data(&s), node);
            let Phase::AtRule { node, digest } = d.phase().clone() else { unreachable!() };
            (node, digest, d.known().clone())
        };
        let state_node = s.shape.nodes().into_iter().find(|&n| matches!(s.shape.rule(n), Some(Rule::LayerState { .. }))).expect("a state rule");
        let (sn, _, sk) = at(state_node);
        let surplus = evidence_for(&c, &s.shape, &own, &sk, sn).pre.expect("a state rule's evidence carries its pre-state");
        let longer = |ev: &Evidence, with: &Evidence| {
            let len = |e: &Evidence| crate::moves::encode_evidence(&model.cfg, e).map(|b| b.len());
            len(with) > len(ev)
        };
        let mut failures = Vec::new();
        let mut checked = 0;
        for node in s.shape.nodes().into_iter().filter(|&n| matches!(s.shape.rule(n), Some(Rule::Embed { .. } | Rule::LayerFfn { .. } | Rule::Position))) {
            let (node, digest, known) = at(node);
            let ev = evidence_for(&c, &s.shape, &own, &known, node);
            let with = Evidence { pre: Some(surplus.clone()), ..ev.clone() };
            if adjudicate(&model, &c, &s.shape, &known, node, digest, &ev) != Ok(Ok(Ruling::Refuted)) {
                failures.push(format!("{node:?}: the honest evidence is not Refuted"));
            }
            match adjudicate(&model, &c, &s.shape, &known, node, digest, &with) {
                Ok(Err(Invalid::PreState(_))) if longer(&ev, &with) => {}
                other => failures.push(format!("{node:?} with a surplus pre-state: {other:?} (its bytes longer: {})", longer(&ev, &with))),
            }
            checked += 1;
        }
        let known: HashMap<Node, Digest> = [(Node::Ops, post.ops_root)].into();
        let input = r.request.input_tokens.len() as u64;
        for q in (0..s.shape.passes).filter(|&q| s.passes.start + q + 1 >= input && s.passes.start + q + 1 < tokens.len() as u64) {
            let ev = evidence_for_token(&s.shape, &own, &known, q);
            let with = Evidence { pre: Some(surplus.clone()), ..ev.clone() };
            if adjudicate_token(&model, &c, &r.request, &s.shape, &known, q, &ev) != Ok(Ruling::Refuted) {
                failures.push(format!("token at pass {q}: the honest evidence is not Refuted"));
            }
            match adjudicate_token(&model, &c, &r.request, &s.shape, &known, q, &with) {
                Err(Invalid::PreState(_)) => {}
                other => failures.push(format!("token at pass {q} with a surplus pre-state: {other:?}")),
            }
            checked += 1;
        }
        assert!(checked >= 4, "the premise: {checked} rule points and tokens checked");
        assert!(failures.is_empty(), "a surplus pre-state:\n  {}", failures.join("\n  "));
    }

    /// Evidence that does not authenticate, or is not the rule's, is void, never a ruling.
    #[test]
    fn bad_evidence_is_void() {
        let model = load_model_rooted();
        let k = 4u64;
        let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
        let posts = r.posts.clone();
        let tokens = r.tokens.clone();
        let s = side(&model, &r, k, 2);
        let c = ctx(&r, &tokens, 0, &s.passes, &posts, 2, k);
        let pv = prev_of(&r, k, &s.passes);
        let own = OwnTrench {
            data: data(&s),
            values: &r.values[s.passes.start as usize..s.passes.end as usize],
            start: &r.states[s.passes.start as usize],
            prev: TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &pv.roots },
        };
        let target = Node::Mid(1, 1);
        let d = descend_to(&s.shape, posts[1].ops_root, &data(&s), target);
        let Phase::AtRule { node, digest } = d.phase().clone() else { unreachable!() };
        let ev = evidence_for(&c, &s.shape, &own, d.known(), node);
        assert_eq!(adjudicate(&model, &c, &s.shape, d.known(), node, digest, &ev), Ok(Ok(Ruling::Refuted)), "the premise: the honest evidence");
        let with_path = ev.inputs.iter().position(|i| !i.siblings.is_empty()).expect("the premise: an input with a path");
        let needed = needed_inputs(&s.shape, s.shape.rule(node).expect("a rule point"));
        let count = Invalid::Inputs("count");
        let unauthenticated = Invalid::PreState("does not authenticate");
        // Each case is VOID, never a ruling, though a changed value, inputs in another order or another position's
        // pre-state would recompute to another value than the honest digest (void comes before any ruling, spec §8.7).
        // The reason is a hint: a case that fails two checks owes one of them.
        let mut cases: Vec<(&str, Evidence, Vec<Invalid>)> = Vec::new();
        let mut e = ev.clone();
        e.inputs[with_path].siblings[0][0] ^= 1;
        cases.push(("a sibling changed", e, vec![Invalid::Path(needed[with_path])]));
        let mut e = ev.clone();
        e.inputs[0].values[0] += 1;
        cases.push(("a value changed", e, vec![Invalid::Path(needed[0])]));
        let mut e = ev.clone();
        e.inputs.pop();
        cases.push(("an input missing", e, vec![count.clone()]));
        let mut e = ev.clone();
        e.inputs.push(ev.inputs[0].clone());
        cases.push(("an extra input", e, vec![count]));
        let mut e = ev.clone();
        e.inputs.swap(0, 1);
        // An input in another's place is checked as the node that place reads, and fails its path: both do.
        cases.push(("two inputs in the other order", e, vec![Invalid::Path(needed[0]), Invalid::Path(needed[1])]));
        let mut e = ev.clone();
        e.pre.as_mut().expect("a pre-state").layer = layer_pre_of(&r.states[s.passes.start as usize - 1], 1);
        cases.push(("a pre-state of another position", e, vec![unauthenticated.clone()]));
        let mut e = ev.clone();
        e.pre.as_mut().expect("a pre-state").siblings[0][0] ^= 1;
        cases.push(("a pre-state sibling changed", e, vec![unauthenticated.clone()]));
        let mut e = ev.clone();
        e.pre = None;
        cases.push(("no pre-state", e, vec![Invalid::PreState("missing")]));
        let n = cases.len();
        for (what, e, allowed) in cases {
            match adjudicate(&model, &c, &s.shape, d.known(), node, digest, &e) {
                Ok(Err(why)) => assert!(allowed.contains(&why), "{what}: void with {why:?}, owed one of {allowed:?}"),
                Ok(Ok(ruling)) => panic!("{what}: RULED {ruling:?}; owed void, one of {allowed:?}"),
                Err(f) => panic!("{what}: the referee failed ({f:?}); owed void, one of {allowed:?}"),
            }
        }
        // A previous trench posted with a wrong end position and everything else honest, and evidence built against that
        // root. The referee puts its OWN position in the pre-state's path, so the path cannot arrive at such a root.
        let prev_shape = Shape { passes: k, ..s.shape };
        assert_eq!(prev_shape.digest(&own.prev, Node::Ops), posts[0].ops_root, "the premise: the previous trench's data is its posted root's");
        let wrong_prev = TrenchData { traces: &pv.traces, position: pv.position + 1, layer_roots: &pv.roots };
        let wrong_root = prev_shape.digest(&wrong_prev, Node::Ops);
        assert_ne!(wrong_root, posts[0].ops_root, "the premise: the position moves the previous root");
        let c_wrong = TrenchCtx { start_state_root: c.start_state_root, start_position: c.start_position, passes: c.passes.clone(), tokens: c.tokens, prev: Some((wrong_root, k)) };
        let own_wrong = OwnTrench { data: data(&s), values: own.values, start: own.start, prev: wrong_prev };
        let e = evidence_for(&c_wrong, &s.shape, &own_wrong, d.known(), node);
        assert_eq!(e.inputs, ev.inputs, "the premise: only the pre-state's side differs");
        assert_eq!(adjudicate(&model, &c_wrong, &s.shape, d.known(), node, digest, &e), Ok(Err(unauthenticated)), "a previous trench posted with a wrong position");
        eprintln!("{n} bad evidences and the wrong previous position are void, each by its own refusal");
    }

    /// **A pre-state's convolution window base outside the AF1 range [−47, 17] is void, before any arithmetic**
    /// (spec §2.5, §8.7): a previous trench posted with ONE stored base changed and everything else its own, and the
    /// evidence built against that root, so the pre-state authenticates. Each of the nine windows: −100 (the others
    /// honest), the range's neighbours −48 and 18 and the i32 extremes are `PreState`; the endpoints −47 and 17 pass
    /// the check and the rule rules.
    #[test]
    fn a_pre_state_window_base_outside_the_af1_range_is_void() {
        let model = load_model_rooted();
        let k = 4u64;
        let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
        let (posts, tokens) = (r.posts.clone(), r.tokens.clone());
        let s = side(&model, &r, k, 2);
        let c = ctx(&r, &tokens, 0, &s.passes, &posts, 2, k);
        let pv = prev_of(&r, k, &s.passes);
        let l = 1usize;
        let start = &r.states[s.passes.start as usize];
        assert!(matches!(start.layers[l], kanonic_machine::state::LayerState::Kda(_)), "the premise: layer {l} is a KDA layer");
        let d = descend_to(&s.shape, posts[1].ops_root, &data(&s), Node::Mid(1, l as u32));
        let Phase::AtRule { node, digest } = d.phase().clone() else { unreachable!() };
        let prev_shape = Shape { passes: k, ..s.shape };
        let (mut failures, mut cases) = (Vec::new(), 0);
        for w in 0..9 {
            for base in [-100, -48, 18, i32::MIN, i32::MAX, -47, 17] {
                let mut crafted = start.clone();
                let kanonic_machine::state::LayerState::Kda(kda) = &mut crafted.layers[l] else { unreachable!() };
                kda.conv_mut()[w % 3][w / 3].e = base;
                let mut roots = pv.roots.clone();
                roots[l] = crate::state_tree::layer_state_root_checked(&crafted.layers[l]).expect("canonical values");
                let prev = TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &roots };
                let root = prev_shape.digest(&prev, Node::Ops);
                let c2 = TrenchCtx { start_state_root: c.start_state_root, start_position: c.start_position, passes: c.passes.clone(), tokens: c.tokens, prev: Some((root, k)) };
                let own = OwnTrench { data: data(&s), values: &r.values[s.passes.start as usize..s.passes.end as usize], start: &crafted, prev };
                let ev = evidence_for(&c2, &s.shape, &own, d.known(), node);
                let got = adjudicate(&model, &c2, &s.shape, d.known(), node, digest, &ev);
                // Legal by spec §2.5's numbers (exponents −40 … 24, the base 7 below), not by the predicate under test.
                match (&got, (-47..=17).contains(&base)) {
                    (Ok(Err(Invalid::PreState(_))), false) | (Ok(Ok(_)), true) => {}
                    _ => failures.push(format!("window {w}, base {base}: {got:?}")),
                }
                cases += 1;
            }
        }
        assert!(failures.is_empty(), "{} of {cases}:\n  {}", failures.len(), failures.join("\n  "));
    }

    /// The domain (spec §8.7, §11): an operator commits a trench in which ONE vector is far outside the residual's
    /// 32-bit range (`m_l`, and apart `v_l`), in a tree that is otherwise its own: every value `2^50`, or the wrapping
    /// vector (four `i64::MIN`, the rest `2^44`, whose Σx² leaves u128: unchecked, it would wrap to a small sum and
    /// RULE). A rule that READS that vector as an authenticated input (the FFN rule at `Out(q, l)`; the attention rule
    /// at `Mid(q, l)`) is void (`Inputs`, the residual's domain), in every build, never a ruling and never a panic. The
    /// honest challenger never needs that rule: the garbage value is itself the first rule point that differs, and its
    /// own rule convicts it.
    #[test]
    fn authenticated_out_of_range_inputs_are_void_never_a_panic() {
        let model = load_model_rooted();
        let (k, q, l) = (4u64, 2usize, 2usize);
        let honest = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
        let tokens = honest.tokens.clone();
        let width = model.cfg.hidden_size;
        let hs = side(&model, &honest, k, 1);
        assert!((q as u64) < hs.shape.passes && l < model.cfg.num_hidden_layers, "the premise: pass {q} and layer {l} are in trench 1");
        let wrapping: Vec<i64> = (0..width).map(|i| if i < 4 { i64::MIN } else { 1i64 << 44 }).collect();
        for (what, mid, reader, first, garbage) in [
            ("m_l, the FFN half's input, 2^50", true, Node::Out(q as u64, l as u32), Node::Mid(q as u64, l as u32), vec![1i64 << 50; width]),
            ("v_l, the attention half's input, 2^50", false, Node::Mid(q as u64, l as u32), Node::Out(q as u64, l as u32 - 1), vec![1i64 << 50; width]),
            ("m_l, a sum of squares that wraps", true, Node::Out(q as u64, l as u32), Node::Mid(q as u64, l as u32), wrapping.clone()),
            ("v_l, a sum of squares that wraps", false, Node::Mid(q as u64, l as u32), Node::Out(q as u64, l as u32 - 1), wrapping.clone()),
        ] {
            // The cheater's run: the honest one over the same tokens, one committed value replaced, its digests recomputed.
            let mut r = run(&model, model.new_state(), Some(&tokens), k, PROMPT, &|_, _| {});
            assert_eq!(r.posts, honest.posts, "the premise: the same run before the forgery");
            if mid {
                r.values[q].mid[l] = garbage;
            } else {
                r.values[q].out[l] = garbage;
            }
            r.leaves[q + 1] = r.values[q].digests();
            let s = side(&model, &r, k, 1);
            let root = s.shape.digest(&data(&s), Node::Ops);
            assert_ne!(root, honest.posts[0].ops_root, "{what}: the premise: the garbage is committed");
            let mut posts = r.posts.clone();
            posts[0].ops_root = root;
            let c = ctx(&honest, &tokens, 0, &s.passes, &posts, 1, k);
            // The rule that reads the garbage, given the cheater's own (authenticated) values as its evidence.
            let pv = prev_of(&r, k, &s.passes);
            let own = OwnTrench {
                data: data(&s),
                values: &r.values[s.passes.start as usize..s.passes.end as usize],
                start: &r.states[s.passes.start as usize],
                prev: TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &pv.roots },
            };
            let d = descend_to(&s.shape, root, &data(&s), reader);
            let Phase::AtRule { node, digest } = d.phase().clone() else { unreachable!() };
            let ev = evidence_for(&c, &s.shape, &own, d.known(), node);
            match adjudicate(&model, &c, &s.shape, d.known(), node, digest, &ev) {
                Ok(Err(Invalid::Inputs(m))) if m.contains("32-bit") => eprintln!("the domain, {what}: {node:?} is void ({m})"),
                other => panic!("{what}: the rule at {node:?} over an out-of-range input: {other:?}"),
            }
            // The honest challenger: its descent ends at the garbage value itself, and that value's own rule convicts.
            let hpv = prev_of(&honest, k, &hs.passes);
            let hown = OwnTrench {
                data: data(&hs),
                values: &honest.values[hs.passes.start as usize..hs.passes.end as usize],
                start: &honest.states[hs.passes.start as usize],
                prev: TrenchData { traces: &hpv.traces, position: hpv.position, layer_roots: &hpv.roots },
            };
            let d = honest_descent(&s.shape, &data(&s), &data(&hs));
            let Phase::AtRule { node, digest } = d.phase().clone() else { unreachable!() };
            assert_eq!(node, first, "{what}: the first rule point that differs is the garbage value");
            let ev = evidence_for(&c, &s.shape, &hown, d.known(), node);
            assert_eq!(adjudicate(&model, &c, &s.shape, d.known(), node, digest, &ev), Ok(Ok(Ruling::Fraud { what: "output" })), "{what}: convicted at {node:?}");
        }
    }

    /// On the NARROW DSA fixture (top-k 2, so the attention reads 2 of the cache's rows), a replay from a committed
    /// state derives the cache's keys and values LAZILY (`crate::honest::own_pre_state`, what a rule's replay starts
    /// from): it gives the eager replay's logits, trace root and post-state root, and holds at most the attention
    /// set's derived rows at every DSA layer (fewer than the cache). A weight fault in `kv_b_proj`, which the derived
    /// keys and values come from, is still convicted through the lazy path, by the attention rule.
    #[test]
    fn a_lazy_replay_equals_the_eager_one_and_holds_only_the_attention_set() {
        use crate::state_tree::commit_state;
        use kanonic_machine::model::WeightFault;
        let model = crate::honest::load_model_dsa_rooted(Some(2));
        let k = 4u64;
        let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
        let dsa: Vec<usize> = (0..model.cfg.num_hidden_layers).filter(|&l| model.cfg.is_dsa(l)).collect();
        assert!(!dsa.is_empty(), "the premise: the fixture has DSA layers");
        let (mut compared, mut longest) = (0usize, 0usize);
        for i in 0..r.values.len() {
            let mut lazy = crate::honest::own_pre_state(&model, &r.states[i]);
            let mut eager = r.states[i].clone();
            model.rederive_mla_cache(&mut eager, &mut Sites::new());
            model.lazy_kv_derived.set(0);
            let (ll, lt) = crate::trace::step_traced(&model, &mut lazy, r.tokens[i], &mut Sites::new());
            let derived = model.lazy_kv_derived.get() as usize;
            let (el, et) = crate::trace::step_traced(&model, &mut eager, r.tokens[i], &mut Sites::new());
            assert!(ll == el && lt == et, "pass {i}: the lazy replay's logits or trace root differ from the eager one's");
            assert_eq!(commit_state(&lazy).root, commit_state(&eager).root, "pass {i}: the post-state roots");
            for &l in &dsa {
                let LayerState::Mla(ms) = &lazy.layers[l] else { panic!("layer {l} is MLA") };
                let held = ms.k_pass.iter().filter(|x| !x.is_empty()).count();
                assert!(held <= 2, "pass {i}, layer {l}: {held} derived rows held after the step, more than the attention set (2)");
                if ms.c_kv.len() > 2 {
                    assert!(held < ms.c_kv.len(), "pass {i}, layer {l}: the whole cache is held");
                }
                longest = longest.max(ms.c_kv.len());
            }
            assert!(derived <= 2 * dsa.len(), "pass {i}: {derived} rows derived, more than the attention sets");
            compared += 1;
        }
        assert!(compared >= 4 && longest > 2, "the premise: {compared} passes compared, and a cache of {longest} rows is longer than the attention set");
        // A key fault (head 0, nope dimension 0, column 5, +4000) is invisible at pass 0, where one cached row makes the
        // softmax 1, and first shows at pass 1: a pass that consumes an INPUT token, so the premise does not ride on the
        // sampled tokens. At K = 1 pass 1 is trench 2, whose start state HOLDS a cached row (row 0, its committed fields
        // only): the attention rule derives that row's key and value lazily. (At a trench that starts from the empty
        // state a rule appends every row itself, and derives none.)
        assert!(PROMPT >= 2, "the premise: pass 1 consumes an input token");
        let tokens = r.tokens.clone();
        let k = 1u64;
        let h = run(&model, model.new_state(), Some(&tokens), k, PROMPT, &|_, _| {});
        assert_eq!(h.tokens, tokens, "the premise: the same run, posted one pass a trench");
        *model.fault.borrow_mut() = Some(WeightFault { tensor: "model.layers.3.self_attn.kv_b_proj.weight".into(), row: 0, col: 5, delta: 4000 });
        model.reset_fault_effect();
        let f = run(&model, model.new_state(), Some(&tokens), k, PROMPT, &|_, _| {});
        assert!(model.fault_effect().is_effective(), "the premise: the seed changed a value");
        *model.fault.borrow_mut() = None;
        assert!(f.posts[0] == h.posts[0] && f.posts[1] != h.posts[1], "the premise: the fault is invisible in trench 1 (pass 0) and moves trench 2 (pass 1)");
        let honest = side(&model, &h, k, 2);
        let def = side(&model, &f, k, 2);
        let LayerState::Mla(at_start) = &h.states[honest.passes.start as usize].layers[3] else { panic!("layer 3 is MLA") };
        assert_eq!(at_start.c_kv.len(), 1, "the premise: trench 2 starts with one cached row");
        let c = ctx(&h, &tokens, 0, &honest.passes, &h.posts, 2, k);
        let pv = prev_of(&h, k, &honest.passes);
        let own = OwnTrench {
            data: data(&honest),
            values: &h.values[honest.passes.start as usize..honest.passes.end as usize],
            start: &h.states[honest.passes.start as usize],
            prev: TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &pv.roots },
        };
        let d = honest_descent(&honest.shape, &data(&def), &data(&honest));
        let Phase::AtRule { node, digest } = d.phase().clone() else { unreachable!() };
        assert_eq!(node, Node::Mid(0, 3), "the kv_b_proj fault first shows in layer 3's attention at pass 1 (trench 2's only pass)");
        let ev = evidence_for(&c, &honest.shape, &own, d.known(), node);
        model.lazy_kv_derived.set(0);
        assert_eq!(adjudicate(&model, &c, &honest.shape, d.known(), node, digest, &ev), Ok(Ok(Ruling::Fraud { what: "output" })), "a kv_b_proj fault through the lazy replay");
        let derived = model.lazy_kv_derived.get();
        assert!(derived > 0, "the premise: the conviction derived a cached row lazily");
        // The honest claim's same rule point, by the same rule: refuted, through the same lazy path.
        let d = descend_to(&honest.shape, h.posts[1].ops_root, &data(&honest), node);
        let Phase::AtRule { node, digest } = d.phase().clone() else { unreachable!() };
        let ev = evidence_for(&c, &honest.shape, &own, d.known(), node);
        model.lazy_kv_derived.set(0);
        assert_eq!(adjudicate(&model, &c, &honest.shape, d.known(), node, digest, &ev), Ok(Ok(Ruling::Refuted)), "the honest trench's same rule point");
        assert_eq!(model.lazy_kv_derived.get(), derived, "the honest replay derives the same rows");
    }

    /// **The batch a lazy replay derives its new rows in changes nothing.** On the DSA fixture with
    /// its top-k above the cache's length, the attention reads EVERY cached row, so a replay from a committed state
    /// derives the whole cache at its pass. At `lazy_kv_batch` 1 (one row at a time), 2, 3 and 256:
    /// the lazy step's logits, trace root and post-state root equal the eager step's, and the rows derived and the step's
    /// Sites equal batch 1's. Then, under an armed weight fault on `kv_b_proj` and on `kv_a_layernorm` (where the batched
    /// path must fall back to the per-row one, so the seed keeps its hook): batch 256 equals batch 1, values and the
    /// fault-effect witness, and the fault moved the step.
    #[test]
    fn the_batched_lazy_derivation_equals_the_eager_replay_at_every_batch_size() {
        use crate::state_tree::commit_state;
        use kanonic_machine::model::WeightFault;
        let model = crate::honest::load_model_dsa_rooted(Some(1 << 20));
        // PROMPT-ONLY: every pass consumes a fixed input token and none is drawn, so the run, and the armed faults'
        // premise below, do not depend on the spec root (which seeds the sampler).
        let r = run(&model, model.new_state(), None, 4, N, &|_, _| {});
        assert_eq!(r.tokens.len(), N, "the premise: a prompt-only run of N passes draws nothing");
        let dsa: Vec<usize> = (0..model.cfg.num_hidden_layers).filter(|&l| model.cfg.is_dsa(l)).collect();
        assert!(!dsa.is_empty(), "the premise: the fixture has DSA layers");
        let (mut most, mut compared) = (0usize, 0usize);
        for i in 0..r.values.len() {
            let tok = r.tokens[i];
            let mut eager = r.states[i].clone();
            model.rederive_mla_cache(&mut eager, &mut Sites::new());
            let (el, et) = crate::trace::step_traced(&model, &mut eager, tok, &mut Sites::new());
            let eroot = commit_state(&eager).root;
            let mut first: Option<(u64, String)> = None;
            for b in [1usize, 2, 3, 256] {
                model.lazy_kv_batch.set(b);
                let mut lazy = crate::honest::own_pre_state(&model, &r.states[i]);
                model.lazy_kv_derived.set(0);
                let mut sites = Sites::new();
                let (ll, lt) = crate::trace::step_traced(&model, &mut lazy, tok, &mut sites);
                assert!(ll == el && lt == et, "pass {i}, batch {b}: the lazy step's logits or trace root differ from the eager one's");
                assert_eq!(commit_state(&lazy).root, eroot, "pass {i}, batch {b}: the post-state roots");
                for &l in &dsa {
                    let LayerState::Mla(ms) = &lazy.layers[l] else { panic!("layer {l} is MLA") };
                    most = most.max(ms.k_pass.iter().filter(|x| !x.is_empty()).count());
                }
                let got = (model.lazy_kv_derived.get(), format!("{sites:?}"));
                match &first {
                    None => first = Some(got),
                    Some(one) => assert!(&got == one, "pass {i}, batch {b}: the rows derived or the Sites differ from batch 1's"),
                }
                compared += 1;
            }
        }
        model.lazy_kv_batch.set(256);
        assert!(compared >= 16, "the premise: {compared} lazy steps compared");
        assert!(most >= 4, "the premise: one layer derived {most} rows in one pass, more than the batches 2 and 3");
        // Armed faults. The last pass, whose start state holds the longest cache.
        let i = r.values.len() - 1;
        let tok = r.tokens[i];
        let honest = {
            let mut lazy = crate::honest::own_pre_state(&model, &r.states[i]);
            crate::trace::step_traced(&model, &mut lazy, tok, &mut Sites::new())
        };
        for tensor in ["kv_b_proj.weight", "kv_a_layernorm.weight"] {
            let name = format!("model.layers.{}.self_attn.{tensor}", dsa[0]);
            let mut outs = Vec::new();
            for b in [1usize, 256] {
                model.lazy_kv_batch.set(b);
                *model.fault.borrow_mut() = Some(WeightFault { tensor: name.clone(), row: 0, col: 1, delta: 4000 });
                model.reset_fault_effect();
                let mut lazy = crate::honest::own_pre_state(&model, &r.states[i]);
                let (ll, lt) = crate::trace::step_traced(&model, &mut lazy, tok, &mut Sites::new());
                let effect = model.fault_effect();
                *model.fault.borrow_mut() = None;
                assert!(effect.is_effective(), "{tensor}, batch {b}: the premise: the seed changed a value");
                outs.push((ll, lt, commit_state(&lazy).root, effect));
            }
            model.lazy_kv_batch.set(256);
            assert!(outs[0] == outs[1], "{tensor}: the batched replay under an armed fault differs from the per-row one");
            assert!(outs[0].0 != honest.0 || outs[0].1 != honest.1, "{tensor}: the premise: the fault moved the step");
        }
    }

    /// **A replay's state-only pass leaves the full pass's state** (`Model::layer_attn_state`, which the attention rules
    /// run at every pass whose output they do not compare). On the narrow DSA fixture (top-k 2), the default fixture and
    /// a plain-MLA variant,
    /// for every MLA layer and one KDA layer, from pass 0 (an empty cache) and pass 1, lazy (the referee's) and eager:
    /// after EVERY pass the state-only replay's layer state equals the full replay's (its root and its committed rows; in
    /// an eager replay also the derived k/v); and a replay that is state-only up to `q − 1` and runs the full half at `q`
    /// gives the full replay's output and state at `q`, for every `q`. Then, at a DSA layer, the two replays stay equal
    /// under an armed state read (of `idx_k`, and of `c_kv`) and a weight fault on the indexer key's projection.
    #[test]
    fn a_state_only_replay_leaves_the_full_replays_state() {
        use crate::state_tree::layer_state_root;
        use kanonic_load::config::LayerKind;
        use kanonic_machine::model::{StateReadFault, WeightFault};
        fn rows(ls: &LayerState, eager: bool) -> Vec<Vec<Vec<i32>>> {
            match ls {
                LayerState::Mla(ms) if eager => vec![ms.c_kv.clone(), ms.k_rot.clone(), ms.idx_k.clone(), ms.k_pass.clone(), ms.v.clone()],
                LayerState::Mla(ms) => vec![ms.c_kv.clone(), ms.k_rot.clone(), ms.idx_k.clone()],
                LayerState::Kda(_) => Vec::new(),
            }
        }
        let (mut compared, mut excluded, mut plain_mla, mut faults) = (0usize, false, false, 0usize);
        // No fixture (and not K3.1) has an MLA layer without DSA: the third model is the narrow DSA fixture with its first
        // DSA layer taken off the DSA list, a plain MLA layer (K3's kind).
        let plain = {
            let mut m = crate::honest::load_model_dsa_rooted(Some(2));
            let d = m.cfg.dsa.as_mut().expect("the DSA fixture carries a dsa_config");
            let first = d.layers_0based[0];
            d.layers_0based.retain(|&l| l != first);
            m
        };
        for model in [crate::honest::load_model_dsa_rooted(Some(2)), load_model_rooted(), plain] {
            let cfg = &model.cfg;
            let r = run(&model, model.new_state(), None, 4, PROMPT, &|_, _| {});
            let n = r.values.len();
            let block = cfg.attn_res_block_size;
            let topk = cfg.dsa.as_ref().map_or(usize::MAX, |d| d.index_topk);
            let mla: Vec<usize> = (0..cfg.num_hidden_layers).filter(|&l| cfg.layer_kind(l) == LayerKind::Mla).collect();
            let kda = (0..cfg.num_hidden_layers).find(|&l| cfg.layer_kind(l) == LayerKind::Kda).expect("the fixture has a KDA layer");
            plain_mla |= mla.iter().any(|&l| !cfg.is_dsa(l));
            // A pass's inputs to layer l's attention half, as the trace holds them: v_l and the block snapshots before l.
            let inputs = |l: usize, i: usize| -> (Vec<i64>, Vec<Vec<i64>>) {
                let vs = &r.values[i];
                (vs.out[l].clone(), (0..l).filter(|s| s % block == 0).map(|s| vs.out[s].clone()).collect())
            };
            for &l in mla.iter().chain(std::iter::once(&kda)) {
                for from in [0usize, 1] {
                    for eager in [false, true] {
                        let start = if eager {
                            let mut s = r.states[from].clone();
                            model.rederive_mla_cache(&mut s, &mut Sites::new());
                            s.layers[l].clone()
                        } else {
                            crate::honest::own_pre_state(&model, &r.states[from]).layers[l].clone()
                        };
                        let what = format!("layer {l}, from pass {from}, {}", if eager { "eager" } else { "lazy" });
                        let (mut full, mut roots, mut held, mut outs) = (start.clone(), Vec::new(), Vec::new(), Vec::new());
                        for i in from..n {
                            let (mut p, mut b) = inputs(l, i);
                            outs.push(model.layer_attn_half(l, 0, &mut p, &mut b, &mut full, &mut Sites::new(), None));
                            roots.push(layer_state_root(&full));
                            held.push(rows(&full, eager));
                        }
                        let mut so = start.clone();
                        for (j, i) in (from..n).enumerate() {
                            let (p, b) = inputs(l, i);
                            model.layer_attn_state(l, &p, &b, &mut so, &mut Sites::new());
                            assert_eq!(layer_state_root(&so), roots[j], "{what}: the state root after pass {i}");
                            assert!(rows(&so, eager) == held[j], "{what}: the rows after pass {i}");
                            if let LayerState::Mla(ms) = &so {
                                excluded |= cfg.is_dsa(l) && ms.idx_k.len() > topk;
                            }
                            compared += 1;
                        }
                        for q in from..n {
                            let mut st = start.clone();
                            for i in from..q {
                                let (p, b) = inputs(l, i);
                                model.layer_attn_state(l, &p, &b, &mut st, &mut Sites::new());
                            }
                            let (mut p, mut b) = inputs(l, q);
                            let m = model.layer_attn_half(l, 0, &mut p, &mut b, &mut st, &mut Sites::new(), None);
                            assert!(m == outs[q - from], "{what}: state-only to pass {q} - 1, then the full half: the output at {q}");
                            assert_eq!(layer_state_root(&st), roots[q - from], "{what}: ... and the state after {q}");
                        }
                    }
                }
            }
            // The same equality under armed hooks, at a DSA layer, lazy, from pass 1.
            let Some(&l) = mla.iter().find(|&&l| cfg.is_dsa(l)) else { continue };
            let start = crate::honest::own_pre_state(&model, &r.states[1]).layers[l].clone();
            let honest_end = {
                let mut fl = start.clone();
                for i in 1..n {
                    let (mut p, mut b) = inputs(l, i);
                    model.layer_attn_half(l, 0, &mut p, &mut b, &mut fl, &mut Sites::new(), None);
                }
                layer_state_root(&fl)
            };
            for f in 0..3 {
                match f {
                    0 => *model.state_read_fault.borrow_mut() = Some(StateReadFault { layer: l, proj: 2, pos: 0, index: 0, delta: 64 }),
                    1 => *model.state_read_fault.borrow_mut() = Some(StateReadFault { layer: l, proj: 0, pos: 0, index: 0, delta: 64 }),
                    _ => *model.fault.borrow_mut() = Some(WeightFault { tensor: format!("model.layers.{l}.self_attn.indexer.wk.weight"), row: 0, col: 1, delta: 4000 }),
                }
                let (mut fl, mut so) = (start.clone(), start.clone());
                for i in 1..n {
                    let (mut p, mut b) = inputs(l, i);
                    let (p2, b2) = (p.clone(), b.clone());
                    model.layer_attn_half(l, 0, &mut p, &mut b, &mut fl, &mut Sites::new(), None);
                    model.layer_attn_state(l, &p2, &b2, &mut so, &mut Sites::new());
                    assert_eq!(layer_state_root(&so), layer_state_root(&fl), "armed hook {f}, layer {l}: the state after pass {i}");
                }
                *model.state_read_fault.borrow_mut() = None;
                *model.fault.borrow_mut() = None;
                assert_ne!(layer_state_root(&fl), honest_end, "the premise: armed hook {f} moved layer {l}'s state");
                faults += 1;
            }
        }
        assert!(excluded, "the premise: some DSA pass's cache is longer than the top-k, so its selection excluded a row");
        assert!(plain_mla, "the premise: a fixture has an MLA layer without DSA");
        // Three armed hooks for each model that has a DSA layer.
        assert!(compared >= 8 && faults >= 3 && faults % 3 == 0, "the premise: {compared} passes compared, {faults} armed hooks");
    }

    /// **The attention rules score only their own pass.** On the narrow DSA fixture's trench 2 (two passes, a cache of
    /// four rows at its start), descended to a DSA layer's end state and to its attention at the last pass, with honest
    /// evidence: both are refuted; the end-state rule scores NO cached key and derives no row; the attention rule scores
    /// exactly the cache at its own pass (6 keys: one scoring) and derives at most one attention set (the top-k, 2).
    #[test]
    fn the_attention_rule_scores_only_its_own_pass() {
        let model = crate::honest::load_model_dsa_rooted(Some(2));
        let k = 4u64;
        let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
        let posts = r.posts.clone();
        let tokens = r.tokens.clone();
        assert!(posts.len() >= 2, "the premise: two trenches");
        let l = (0..model.cfg.num_hidden_layers).find(|&l| model.cfg.is_dsa(l)).expect("the premise: a DSA layer");
        let j = 2u64;
        let s = side(&model, &r, k, j);
        let c = ctx(&r, &tokens, 0, &s.passes, &posts, j, k);
        let pv = prev_of(&r, k, &s.passes);
        let own = OwnTrench {
            data: data(&s),
            values: &r.values[s.passes.start as usize..s.passes.end as usize],
            start: &r.states[s.passes.start as usize],
            prev: TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &pv.roots },
        };
        let last = s.shape.passes - 1;
        assert!(last >= 1, "the premise: the trench has a pass before its last");
        // One cached row per pass before the scoring one, and the scoring pass's own.
        let at_last = s.passes.start + last + 1;
        for (target, scored) in [(Node::Layer(l as u32), 0u64), (Node::Mid(last, l as u32), at_last)] {
            let d = descend_to(&s.shape, posts[(j - 1) as usize].ops_root, &data(&s), target);
            let Phase::AtRule { node, digest } = d.phase().clone() else { unreachable!() };
            assert_eq!(node, target, "the descent ends at the target");
            let ev = evidence_for(&c, &s.shape, &own, d.known(), node);
            model.dsa_rows_scored.set(0);
            model.lazy_kv_derived.set(0);
            assert_eq!(adjudicate(&model, &c, &s.shape, d.known(), node, digest, &ev), Ok(Ok(Ruling::Refuted)), "{node:?}");
            assert_eq!(model.dsa_rows_scored.get(), scored, "{node:?}: the cached keys scored");
            let derived = model.lazy_kv_derived.get();
            if scored == 0 {
                assert_eq!(derived, 0, "{node:?}: rows derived");
            } else {
                assert!(derived <= 2, "{node:?}: {derived} rows derived, more than one attention set");
            }
        }
    }

    /// **A key outside the §11 domain, made during a replay, is the referee's failure on both attention rules** (spec
    /// §8.7, §11): a state-only pass scores nothing, so the key's check at append is what stops it. The fixture's
    /// `H·d = 256` puts the domain at `2^25`, above any KF19 value, so the REFEREE's model reads `index_num_heads` as
    /// `2^20` (the domain falls to `2^8`): a machine whose own arithmetic makes an out-of-domain key from authenticated,
    /// in-domain inputs. On the published model no party's value does (an admission check of the model's,
    /// SECURITY_CONSIDERATIONS.md), so the key's assertion guards the machine itself: `RefereeFailure::Unexpected`, never
    /// a ruling and never a void. The claim is the honest model's; trench 1 starts from the empty state.
    #[test]
    fn a_replayed_key_outside_the_domain_is_a_referee_failure_on_both_attention_rules() {
        let model = crate::honest::load_model_dsa_rooted(Some(2));
        let k = 4u64;
        let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
        let posts = r.posts.clone();
        let tokens = r.tokens.clone();
        let l = (0..model.cfg.num_hidden_layers).find(|&l| model.cfg.is_dsa(l)).expect("the premise: a DSA layer");
        let heads = 1usize << 20;
        let d = model.cfg.dsa.as_ref().expect("dsa").index_head_dim;
        let LayerState::Mla(ms) = &r.states[1].layers[l] else { panic!("layer {l} is MLA") };
        assert!(
            ms.idx_k[0].iter().any(|&v| !kanonic_machine::ops::dsa_key_in_domain(v as i64, heads, d)),
            "the premise: the first key at layer {l} is outside the domain at {heads} heads"
        );
        let mut referee = crate::honest::load_model_dsa_rooted(Some(2));
        referee.cfg.dsa.as_mut().expect("dsa").index_num_heads = heads;
        let j = 1u64;
        let s = side(&model, &r, k, j);
        let c = ctx(&r, &tokens, 0, &s.passes, &posts, j, k);
        let pv = prev_of(&r, k, &s.passes);
        let own = OwnTrench {
            data: data(&s),
            values: &r.values[s.passes.start as usize..s.passes.end as usize],
            start: &r.states[s.passes.start as usize],
            prev: TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &pv.roots },
        };
        let last = s.shape.passes - 1;
        for target in [Node::Layer(l as u32), Node::Mid(last, l as u32)] {
            let d = descend_to(&s.shape, posts[(j - 1) as usize].ops_root, &data(&s), target);
            let Phase::AtRule { node, digest } = d.phase().clone() else { unreachable!() };
            let ev = evidence_for(&c, &s.shape, &own, d.known(), node);
            assert_eq!(adjudicate(&model, &c, &s.shape, d.known(), node, digest, &ev), Ok(Ok(Ruling::Refuted)), "{node:?}: the honest referee");
            let got = adjudicate(&referee, &c, &s.shape, d.known(), node, digest, &ev);
            match &got {
                Err(RefereeFailure::Unexpected(m)) => eprintln!("{node:?}: the referee's failure ({m})"),
                other => panic!("{node:?}: {other:?} is not the referee's failure"),
            }
        }
    }

    /// **The fake device**: it counts its calls on all 15 trait methods and declines every one (the model then
    /// computes it on the CPU) until its `fail_at`-th call. It panics on that call and on EVERY later one: a broken device
    /// stays broken, so any site that reached it during the CPU's rerun would fail the rerun. Its `release`
    /// is not a call: it records the call count at which it came (`releases`), and panics when `fail_release`.
    struct Failing {
        calls: std::rc::Rc<std::cell::Cell<u64>>,
        fail_at: u64,
        releases: std::rc::Rc<std::cell::RefCell<Vec<u64>>>,
        fail_release: bool,
    }

    impl Failing {
        /// A device failing at its call `fail_at` (and a failing release with `fail_release`), with its counters.
        #[allow(clippy::type_complexity)]
        fn new(fail_at: u64, fail_release: bool) -> (Failing, std::rc::Rc<std::cell::Cell<u64>>, std::rc::Rc<std::cell::RefCell<Vec<u64>>>) {
            let (calls, releases) = (std::rc::Rc::new(std::cell::Cell::new(0)), std::rc::Rc::new(std::cell::RefCell::new(Vec::new())));
            (Failing { calls: calls.clone(), fail_at, releases: releases.clone(), fail_release }, calls, releases)
        }
    }

    impl Failing {
        fn call(&self) {
            let n = self.calls.get() + 1;
            self.calls.set(n);
            if n >= self.fail_at {
                panic!("the fake device failed at its call {n}");
            }
        }
    }

    impl kanonic_machine::model::MatmulBackend for Failing {
        fn bf16(&self, _: &str, _: &kanonic_load::weights::Int16Tensor, _: &kanonic_machine::ops::Af1) -> Option<kanonic_machine::ops::RawRows> {
            self.call();
            None
        }
        fn bf16_many(&self, _: &str, _: &kanonic_load::weights::Int16Tensor, _: &[kanonic_machine::ops::Af1]) -> Option<Vec<kanonic_machine::ops::RawRows>> {
            self.call();
            None
        }
        fn mxfp4(&self, _: &str, _: &kanonic_load::weights::Mxfp4Tensor, _: &kanonic_machine::ops::Mxfp8Vec) -> Option<(kanonic_machine::ops::RawRows, Sites)> {
            self.call();
            None
        }
        fn mxfp4_many(&self, _: &[(&str, &kanonic_load::weights::Mxfp4Tensor, &kanonic_machine::ops::Mxfp8Vec)]) -> Option<(Vec<kanonic_machine::ops::RawRows>, Sites)> {
            self.call();
            None
        }
        fn moe_experts(
            &self,
            _: &[(&str, &str)],
            _: &[&str],
            _: &kanonic_machine::ops::Mxfp8Vec,
            _: &kanonic_machine::lut::Luts,
            _: &dyn Fn(&str) -> std::rc::Rc<kanonic_load::weights::Mxfp4Tensor>,
        ) -> Option<(Vec<kanonic_machine::ops::Af1>, Sites)> {
            self.call();
            None
        }
        fn kda_heads(&self, _: usize, _: &mut kanonic_machine::state::KdaLayerState, _: &[u16], _: &[u16], _: &[i16], _: &[i16], _: &[i32]) -> Option<(Vec<i64>, i64, u64)> {
            self.call();
            None
        }
        fn mlp_dense(&self, _: [&str; 3], _: [&kanonic_load::weights::Int16Tensor; 3], _: &kanonic_machine::ops::Af1, _: &kanonic_machine::lut::Luts) -> Option<(kanonic_machine::ops::Af1, Sites)> {
            self.call();
            None
        }
        fn kda_norm_gate(&self, _: usize, _: usize, _: i32, _: &kanonic_load::weights::Int16Tensor, _: &[i64], _: &str) -> Option<(Vec<i32>, Vec<i32>, Sites, u64)> {
            self.call();
            None
        }
        fn sync_kda_state(&self, _: usize, _: &mut kanonic_machine::state::KdaLayerState) {
            self.call();
        }
        fn mla_attention(&self, _: kanonic_machine::model::MlaAttnArgs<'_>) -> Option<(Vec<i32>, u64, i64, u64)> {
            self.call();
            None
        }
        fn dsa_scores(&self, _: kanonic_machine::model::DsaArgs<'_>) -> Option<Vec<i64>> {
            self.call();
            None
        }
        fn device_states(&self) -> usize {
            self.call();
            0
        }
        fn layer_device(&self, _: kanonic_machine::model::LayerDeviceArgs<'_, '_>) -> Option<(Vec<i64>, Vec<i64>, Sites)> {
            self.call();
            None
        }
        fn kda_attention<'m>(
            &self,
            _: usize,
            _: &mut kanonic_machine::state::KdaLayerState,
            _: &kanonic_machine::ops::Af1,
            _: &dyn Fn(&str) -> std::borrow::Cow<'m, kanonic_load::weights::Int16Tensor>,
            _: &[i16],
            _: bool,
            _: i64,
            _: &kanonic_machine::lut::Luts,
        ) -> Option<(kanonic_machine::ops::Af1, Sites)> {
            self.call();
            None
        }
        fn preload_mxfp4(&self, _: &str, _: &kanonic_load::weights::Mxfp4Tensor) {
            self.call();
        }
        fn release(&self) {
            self.releases.borrow_mut().push(self.calls.get());
            if self.fail_release {
                panic!("the fake device's release failed");
            }
        }
    }

    type RuleRun<'a> = (String, Box<dyn Fn(&Model) -> Result<Result<Ruling, Invalid>, RefereeFailure> + 'a>);

    /// Each case under the backend rule. `cpu` never had a backend (the anchor). `referee` gets a `Failing` device:
    /// - one that never fails: the case's answer, ruled on the device when it is a ruling (`Backend`); it reaches the
    ///   device at least once (the premise);
    /// - one failing at the FIRST and at the LAST call of that run: the anchor's answer, `CpuAfterBackend`, and the count
    ///   stops at the failing call (the CPU's rerun reached the device zero times);
    /// - every one of those runs RELEASED the device once, before its first call;
    /// - one whose release fails: the anchor's answer, `CpuAfterBackend`, and no call at all.
    fn under_failing_devices(referee: &mut Model, cpu: &Model, cases: &[RuleRun<'_>]) {
        use kanonic_machine::model::BackendRun;
        for (label, rule) in cases {
            let want = rule(cpu);
            assert_eq!(cpu.backend_run(), BackendRun::Cpu, "{label}: the anchor has no backend");
            let (dev, calls, releases) = Failing::new(u64::MAX, false);
            referee.set_backend(Box::new(dev));
            let got = rule(referee);
            assert_eq!(*releases.borrow(), vec![0], "{label}: the backend's run releases the device once, before its first call");
            let all = calls.get();
            assert!(all >= 1, "{label}: the premise: the rule's run reaches the device");
            assert_eq!(got, want, "{label}: a device that never fails");
            match (&want, referee.backend_run()) {
                (Ok(Ok(_)), BackendRun::Backend) | (Ok(Err(_)) | Err(_), BackendRun::CpuAfterBackend(_)) => {}
                (_, run) => panic!("{label}: a device that never fails, answer {want:?}, ran {run:?}"),
            }
            for fail_at in [1, all] {
                let (dev, calls, releases) = Failing::new(fail_at, false);
                referee.set_backend(Box::new(dev));
                assert_eq!(rule(referee), want, "{label}: a device failing at its call {fail_at} of {all}");
                assert_eq!(*releases.borrow(), vec![0], "{label}: failing at {fail_at}: one release, before the first call");
                match referee.backend_run() {
                    BackendRun::CpuAfterBackend(why) if why.contains("the fake device failed") => {}
                    run => panic!("{label}: a device failing at its call {fail_at} of {all} ran {run:?}"),
                }
                assert_eq!(calls.get(), fail_at, "{label}: the CPU's rerun reached the device (it failed at its call {fail_at})");
            }
            let (dev, calls, releases) = Failing::new(u64::MAX, true);
            referee.set_backend(Box::new(dev));
            assert_eq!(rule(referee), want, "{label}: a device whose release fails");
            match referee.backend_run() {
                BackendRun::CpuAfterBackend(why) if why.contains("release failed") => {}
                run => panic!("{label}: a device whose release fails ran {run:?}"),
            }
            assert_eq!((calls.get(), releases.borrow().len()), (0, 1), "{label}: a failed release, then no call");
            eprintln!("{label}: {want:?}; its run makes {all} device calls; failing at the first and at the last, the CPU decides");
        }
    }

    /// **The backend's answer counts only when it is a ruling.** The cases are every rule kind that reaches a backend:
    /// - an attention rule at a DSA and at a KDA layer, `Layer(l)` and `Mid(last, l)`;
    /// - an FFN rule at the dense layer and at an MoE layer, `Out(last, l)`;
    /// - the token rule (an honest draw and a substituted token: Fraud);
    /// - the decision score rule;
    /// - a key outside the §11 domain made by the referee's own arithmetic (a referee at 2^20 index heads), both
    ///   attention rules: the CPU's `RefereeFailure::Unexpected`, with the CPU's message.
    ///
    /// Then `without_backend` must restore the switch after an unwind (the next run reaches the device again).
    #[test]
    fn a_backend_answer_counts_only_when_it_is_a_ruling() {
        use kanonic_machine::model::BackendRun;
        let model = crate::honest::load_model_dsa_rooted(Some(2));
        let mut referee = crate::honest::load_model_dsa_rooted(Some(2));
        let k = 4u64;
        let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
        let (posts, tokens) = (r.posts.clone(), r.tokens.clone());
        let cfg = &model.cfg;
        let first = |f: &dyn Fn(usize) -> bool, what: &str| (0..cfg.num_hidden_layers).find(|&l| f(l)).unwrap_or_else(|| panic!("the premise: {what}"));
        let l_dsa = first(&|l| cfg.is_dsa(l), "a DSA layer");
        let l_kda = first(&|l| matches!(cfg.layer_kind(l), kanonic_load::config::LayerKind::Kda), "a KDA layer");
        let l_dense = first(&|l| !cfg.is_moe(l), "a dense FFN");
        let l_moe = first(&|l| cfg.is_moe(l), "an MoE FFN");
        let j = 1u64;
        let s = side(&model, &r, k, j);
        let c = ctx(&r, &tokens, 0, &s.passes, &posts, j, k);
        let pv = prev_of(&r, k, &s.passes);
        let own = OwnTrench {
            data: data(&s),
            values: &r.values[s.passes.start as usize..s.passes.end as usize],
            start: &r.states[s.passes.start as usize],
            prev: TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &pv.roots },
        };
        let last = s.shape.passes - 1;
        let at_rule = |target: Node| {
            let d = descend_to(&s.shape, posts[(j - 1) as usize].ops_root, &data(&s), target);
            let Phase::AtRule { node, digest } = d.phase().clone() else { unreachable!() };
            assert_eq!(node, target, "the premise: the descent reaches {target:?}");
            let known = d.known().clone();
            let ev = evidence_for(&c, &s.shape, &own, &known, node);
            (node, digest, known, ev)
        };
        // The token rule: the honest draw, and a substituted token that the head convicts (as
        // `every_rule_convicts_its_own_fault`'s last case).
        let at = PROMPT + 1;
        let mut forced = tokens.clone();
        forced[at] = (forced[at] + 1) % 1000;
        let f = run(&model, model.new_state(), Some(&forced), k, PROMPT, &|_, _| {});
        let (fposts, ftokens) = (f.posts.clone(), f.tokens.clone());
        let q = (at - 1) as u64;
        let mut token_sides = Vec::new();
        for (what, rr, posts_x, tokens_x) in [("an honest draw", &r, &posts, &tokens), ("a substituted token", &f, &fposts, &ftokens)] {
            let s = side(&model, rr, k, 1);
            let pv = prev_of(rr, k, &s.passes);
            token_sides.push((what, rr, posts_x, tokens_x, s, pv));
        }
        let mut cases: Vec<RuleRun<'_>> = Vec::new();
        for (what, target) in [
            ("DSA", Node::Layer(l_dsa as u32)),
            ("DSA", Node::Mid(last, l_dsa as u32)),
            ("KDA", Node::Layer(l_kda as u32)),
            ("KDA", Node::Mid(last, l_kda as u32)),
            ("dense FFN", Node::Out(last, l_dense as u32)),
            ("MoE FFN", Node::Out(last, l_moe as u32)),
        ] {
            let (node, digest, known, ev) = at_rule(target);
            let (c, shape) = (&c, &s.shape);
            cases.push((format!("{what} {node:?}"), Box::new(move |m: &Model| adjudicate(m, c, shape, &known, node, digest, &ev))));
        }
        for (what, rr, posts_x, tokens_x, s, pv) in &token_sides {
            let own = OwnTrench {
                data: data(s),
                values: &rr.values[0..s.passes.end as usize],
                start: &rr.states[0],
                prev: TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &pv.roots },
            };
            let known: HashMap<Node, Digest> = [(Node::Ops, posts_x[0].ops_root)].into();
            let ev = evidence_for_token(&s.shape, &own, &known, q);
            let c = ctx(rr, tokens_x, 0, &s.passes, posts_x, 1, k);
            let (shape, request) = (s.shape, &rr.request);
            cases.push((format!("the token rule, {what}"), Box::new(move |m: &Model| run_guarded(|| adjudicate_token(m, &c, request, &shape, &known, q, &ev)))));
        }
        // A defect: a referee (and its anchor) at 2^20 index heads computes a key outside the §11 domain, an internal
        // assertion, as `a_replayed_key_outside_the_domain_is_a_referee_failure_on_both_attention_rules`.
        let heads = 1usize << 20;
        let mut defect_cases: Vec<RuleRun<'_>> = Vec::new();
        for target in [Node::Layer(l_dsa as u32), Node::Mid(last, l_dsa as u32)] {
            let (node, digest, known, ev) = at_rule(target);
            let (c, shape) = (&c, &s.shape);
            defect_cases.push((format!("a computed key outside the domain, {node:?}"), Box::new(move |m: &Model| adjudicate(m, c, shape, &known, node, digest, &ev))));
        }
        under_failing_devices(&mut referee, &model, &cases);
        let mut defect_ref = crate::honest::load_model_dsa_rooted(Some(2));
        let mut defect_cpu = crate::honest::load_model_dsa_rooted(Some(2));
        defect_ref.cfg.dsa.as_mut().expect("dsa").index_num_heads = heads;
        defect_cpu.cfg.dsa.as_mut().expect("dsa").index_num_heads = heads;
        for (label, rule) in &defect_cases {
            assert!(matches!(rule(&defect_cpu), Err(RefereeFailure::Unexpected(_))), "{label}: the premise: the anchor fails, unexpectedly");
        }
        under_failing_devices(&mut defect_ref, &defect_cpu, &defect_cases);

        // A bug inside the rule's run fires on the device's attempt and on the CPU's: the CPU's failure is the referee's
        // (`Unexpected`), handed on by the guard, after the backend's run is discarded.
        let (dev, _, _) = Failing::new(u64::MAX, false);
        referee.set_backend(Box::new(dev));
        let (label, rule) = &cases[0];
        seeded::PANIC.set(true);
        let got = rule(&referee);
        seeded::PANIC.set(false);
        assert!(matches!(&got, Err(RefereeFailure::Unexpected(m)) if m.contains("a seeded bug")), "{label}: a bug on both runs: {got:?}");
        match referee.backend_run() {
            BackendRun::CpuAfterBackend(why) if why.contains("a seeded bug") => {}
            run => panic!("{label}: a bug on both runs ran {run:?}"),
        }

        // `without_backend` restores the switch after an unwind: the next run reaches the device and rules on it.
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| referee.without_backend(|| panic!("an unwind inside without_backend"))));
        assert!(unwound.is_err(), "the premise: the closure unwound");
        let (dev, calls, _) = Failing::new(u64::MAX, false);
        referee.set_backend(Box::new(dev));
        let (label, rule) = &cases[0];
        assert_eq!(rule(&referee), rule(&model), "{label}: after an unwind");
        assert!(calls.get() >= 1 && referee.backend_run() == BackendRun::Backend, "{label}: after an unwind the device is off ({} calls, {:?})", calls.get(), referee.backend_run());
    }

    /// **After a failed device, the CPU's answer is the referee's, a void included** ([`ruled`]). No void a test can
    /// reach comes after a device call (the one domain check after the arithmetic, the draw counter's, needs 2^32
    /// passes), so a scripted run stands in for a rule that reaches the device first:
    /// - it panics on the device and voids on the CPU: the CPU's void, `Ok(Err(_))` through the guard, never the
    ///   device's panic and never `Unexpected`;
    /// - it voids on the device and rules on the CPU: the CPU's ruling.
    ///
    /// Each names `CpuAfterBackend` with the device's reason, and the CPU reruns the whole rule once.
    #[test]
    fn after_a_failed_device_the_cpus_void_or_ruling_is_the_referees() {
        use kanonic_machine::model::BackendRun;
        let mut referee = crate::honest::load_model_dsa_rooted(Some(2));
        let (dev, _, _) = Failing::new(u64::MAX, false);
        referee.set_backend(Box::new(dev));
        let attempts = std::cell::Cell::new(0u32);
        let void = Invalid::Inputs("a void the CPU's run finds");
        let got = run_guarded(|| {
            ruled(&referee, || {
                attempts.set(attempts.get() + 1);
                if attempts.get() == 1 {
                    panic!("a device error inside the rule's run");
                }
                Err(void.clone())
            })
        });
        assert_eq!(got, Ok(Err(void.clone())), "a failed device, then the CPU's void");
        assert_eq!(attempts.get(), 2, "a failed device, then the CPU's void: the CPU reran the whole rule once");
        match referee.backend_run() {
            BackendRun::CpuAfterBackend(why) if why.contains("a device error inside the rule's run") => {}
            run => panic!("a failed device, then the CPU's void, ran {run:?}"),
        }
        attempts.set(0);
        let got = run_guarded(|| {
            ruled(&referee, || {
                attempts.set(attempts.get() + 1);
                if attempts.get() == 1 {
                    return Err(Invalid::Inputs("a void on the device"));
                }
                Ok(Ruling::Refuted)
            })
        });
        assert_eq!(got, Ok(Ok(Ruling::Refuted)), "a void on the device, then the CPU's ruling");
        assert_eq!(attempts.get(), 2, "a void on the device, then the CPU's ruling: the CPU reran the whole rule once");
        match referee.backend_run() {
            BackendRun::CpuAfterBackend(why) if why.contains("a void on the device") => {}
            run => panic!("a void on the device, then the CPU's ruling, ran {run:?}"),
        }
    }

    /// The decision score rule under the backend rule (as `a_backend_answer_counts_only_when_it_is_a_ruling`), on the
    /// rooted fixture's prompt-only run: the honest score and a forged one.
    #[test]
    fn a_backend_answer_counts_only_when_it_is_a_ruling_at_the_score() {
        let model = load_model_rooted();
        let mut referee = load_model_rooted();
        let k = 4u64;
        let r = run(&model, model.new_state(), None, k, N, &|_, _| {});
        let posts = r.posts.clone();
        let tokens = r.tokens.clone();
        let m = posts.len() as u64;
        let s = side(&model, &r, k, m);
        let c = DecisionCtx {
            start_position: 0,
            passes: s.passes.clone(),
            tokens: &tokens,
            prev: if m == 1 { None } else { Some((posts[(m - 2) as usize].ops_root, k)) },
        };
        let q = (N as u64 - 1) - s.passes.start;
        let pv = prev_of(&r, k, &s.passes);
        let own = OwnTrench {
            data: data(&s),
            values: &r.values[s.passes.start as usize..s.passes.end as usize],
            start: &r.states[s.passes.start as usize],
            prev: TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &pv.roots },
        };
        let known: HashMap<Node, Digest> = [(Node::Ops, posts[(m - 1) as usize].ops_root)].into();
        let ev = evidence_for_token(&s.shape, &own, &known, q);
        let vs = &r.values[N - 1];
        let stages = crate::stage::attn_input_stages(s.shape.block, s.shape.layers as usize);
        let values: Vec<Vec<i64>> = stages.iter().map(|&st| vs.out[st as usize].clone()).collect();
        let mut sites = Sites::new();
        let logits = model.head_one(0, (N - 1) as u64, &values[0], &values[1..], &mut sites);
        let params = kanonic_machine::sampler::SamplerParams::from_request(4096, 65_536).expect("valid");
        let honest = kanonic_machine::decision::score(&logits, &[7, 11], params, &model.luts, &mut sites).probs_q16;
        let mut forged = honest.clone();
        forged[0] += 1;
        forged[1] -= 1;
        let mut cases: Vec<RuleRun<'_>> = Vec::new();
        for (what, claimed) in [("the honest score", honest), ("a forged score", forged)] {
            let (c, shape, known, ev) = (&c, &s.shape, &known, &ev);
            cases.push((format!("the score rule, {what}"), Box::new(move |m: &Model| adjudicate_score(m, c, shape, known, q, &[7, 11], 4096, &claimed, ev))));
        }
        assert_eq!(cases[1].1(&model), Ok(Ok(Ruling::Fraud { what: "score" })), "the premise: the forged score convicts");
        under_failing_devices(&mut referee, &model, &cases);
    }

    /// **A referee whose weight sources fail DURING the rule could not rule.** On the fixture's FFN rule
    /// at an MoE layer, the referee's piece is loaded through `VerifiedFiles` over the fixture's files, served by a
    /// source that corrupts every 1 MiB group no eager tensor shares: the load succeeds, and the experts the router
    /// picks fail their check when they are decoded during the rule. `adjudicate` returns `RefereeFailure::Unavailable`:
    /// never a void, never a ruling. Over the honest source the same rule is Refuted.
    #[test]
    fn a_referee_whose_sources_fail_during_the_rule_could_not_rule() {
        use kanonic_commit::{commit_checkpoint_with_nodes, DirSource, VerifiedFiles, WeightSource, COMMITMENT_FILE, MERKLE_NODES_FILE, MERKLE_NODES_GROUP};
        use kanonic_load::safetensors_io::SafeTensorsFile;
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::Arc;
        struct Source {
            package: BTreeMap<String, Vec<u8>>,
            weights: DirSource,
            // Shared so the test can REPAIR the source and resubmit to the SAME model (the addendum's retry).
            bad: Arc<std::sync::Mutex<BTreeSet<u64>>>,
        }
        impl WeightSource for Source {
            fn name(&self) -> String {
                format!("fixture ({} groups corrupted)", self.bad.lock().expect("the bad set").len())
            }
            fn len(&self, file: &str) -> Result<u64, String> {
                match self.package.get(file) {
                    Some(b) => Ok(b.len() as u64),
                    None => self.weights.len(file),
                }
            }
            fn read(&self, file: &str, start: u64, len: u64) -> Result<Vec<u8>, String> {
                if let Some(b) = self.package.get(file) {
                    return Ok(b[start as usize..(start + len) as usize].to_vec());
                }
                let mut b = self.weights.read(file, start, len)?;
                if file == "model.safetensors" {
                    for g in self.bad.lock().expect("the bad set").iter() {
                        let at = g * MERKLE_NODES_GROUP + 17;
                        if (start..start + len).contains(&at) {
                            b[(at - start) as usize] ^= 0x01;
                        }
                    }
                }
                Ok(b)
            }
        }
        let dir = crate::honest::ensure_fixture();
        let model = load_model_rooted();
        let cfg = model.cfg.clone();
        let l = (0..cfg.num_hidden_layers).find(|&l| cfg.is_moe(l)).expect("the premise: an MoE layer");
        // The groups only routed experts' packed bytes and scales touch.
        let shard = SafeTensorsFile::open(&dir.join("model.safetensors")).expect("the fixture's shard");
        let total = std::fs::metadata(dir.join("model.safetensors")).expect("its length").len();
        let groups = |r: std::ops::Range<usize>| (r.start as u64 / MERKLE_NODES_GROUP)..(r.end as u64).div_ceil(MERKLE_NODES_GROUP);
        let mut eager: BTreeSet<u64> = BTreeSet::new();
        let (_, first) = shard.byte_range(shard.names().next().expect("a tensor")).expect("its range");
        eager.extend(groups(0..first.start.max(1)));
        for name in shard.names() {
            let expert = name.contains(".experts.") && (name.ends_with("weight_packed") || name.ends_with("weight_scale"));
            if !expert {
                eager.extend(groups(shard.byte_range(name).expect("its range").1));
            }
        }
        let bad: BTreeSet<u64> = (0..total.div_ceil(MERKLE_NODES_GROUP)).filter(|g| !eager.contains(g)).collect();
        assert!(!bad.is_empty(), "the premise: some groups hold only experts");
        let (c, nodes) = commit_checkpoint_with_nodes(&dir).expect("commit the fixture");
        let package: BTreeMap<String, Vec<u8>> = [(COMMITMENT_FILE.to_string(), serde_json::to_vec(&c.to_json()).unwrap()), (MERKLE_NODES_FILE.to_string(), nodes)].into();
        let opts = kanonic_load::weights::LoadOptions { layers: Some([l].into()), globals: kanonic_load::weights::Globals::None, half: Some(kanonic_load::weights::LayerHalf::Ffn), ..Default::default() };
        let referee = |bad: Arc<std::sync::Mutex<BTreeSet<u64>>>| {
            let src = Source { package: package.clone(), weights: DirSource(dir.clone()), bad };
            let vf = Arc::new(VerifiedFiles::first_load(&c.model_root, vec![Box::new(src)]).expect("the first load"));
            let weights = kanonic_load::weights::load_weights_from(vf, &cfg, &opts).expect("the piece loads: only expert-only groups are corrupted");
            Model::new(cfg.clone(), weights, kanonic_machine::lut::Luts::from_spec()).expect("the referee")
        };
        let k = 4u64;
        let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
        let (posts, tokens) = (r.posts.clone(), r.tokens.clone());
        let j = 1u64;
        let s = side(&model, &r, k, j);
        let c2 = ctx(&r, &tokens, 0, &s.passes, &posts, j, k);
        let pv = prev_of(&r, k, &s.passes);
        let own = OwnTrench {
            data: data(&s),
            values: &r.values[s.passes.start as usize..s.passes.end as usize],
            start: &r.states[s.passes.start as usize],
            prev: TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &pv.roots },
        };
        let target = Node::Out(s.shape.passes - 1, l as u32);
        let d = descend_to(&s.shape, posts[(j - 1) as usize].ops_root, &data(&s), target);
        let Phase::AtRule { node, digest } = d.phase().clone() else { unreachable!() };
        assert_eq!(node, target, "the premise: the descent reaches the FFN rule");
        let ev = evidence_for(&c2, &s.shape, &own, d.known(), node);
        let honest = referee(Arc::new(std::sync::Mutex::new(BTreeSet::new())));
        assert_eq!(adjudicate(&honest, &c2, &s.shape, d.known(), node, digest, &ev), Ok(Ok(Ruling::Refuted)), "over the honest source");
        let failing_bad = Arc::new(std::sync::Mutex::new(bad.clone()));
        let failing = referee(failing_bad.clone());
        match adjudicate(&failing, &c2, &s.shape, d.known(), node, digest, &ev) {
            Err(RefereeFailure::Unavailable(m)) => assert!(m.contains("model.safetensors"), "{m}"),
            other => panic!("the referee ruled, voided or failed otherwise with its sources failing: {other:?}"),
        }
        // On a backend: a device that never fails meets the failing source in its own run, and a device failing at its
        // first call hands the rule to the CPU, which meets it: either way `Unavailable`, never the CPU's void or ruling.
        let mut on_device = referee(failing_bad.clone());
        for fail_at in [u64::MAX, 1] {
            let (dev, _, _) = Failing::new(fail_at, false);
            on_device.set_backend(Box::new(dev));
            match adjudicate(&on_device, &c2, &s.shape, d.known(), node, digest, &ev) {
                Err(RefereeFailure::Unavailable(m)) => assert!(m.contains("model.safetensors"), "a device failing at {fail_at}: {m}"),
                other => panic!("a device failing at {fail_at}, its sources failing: {other:?}"),
            }
            if fail_at == 1 {
                match on_device.backend_run() {
                    kanonic_machine::model::BackendRun::CpuAfterBackend(why) if why.contains("the fake device failed") => {}
                    run => panic!("the premise: the device failed first and the CPU met the source, ran {run:?}"),
                }
            }
        }
        // **The one-game retry:** the SAME mutable `Game`, driven through real reveals and
        // points to the FFN rule, keeps its phase and owing party when the source fails, and the identical bytes rule
        // once the source is repaired — the fresh CPU control's ruling, not a cached failure.
        use crate::start_roots::AuthorizedStartRoots;
        let mut stream = crate::posts::PostStream::new(r.request.clone(), model.cfg.eos_token_id, model.cfg.vocab_size as u64)
            .expect("the run's cadence is admitted");
        for p in &posts {
            stream.accept(p.clone()).expect("the run's posts are accepted");
        }
        let open = || {
            let mut g = crate::game::Game::open(&stream, &crate::harness::TRUSTED, &model.cfg, &AuthorizedStartRoots::new(), crate::game::Target::Trench(j))
                .expect("the challenge opens");
            let chain = s.shape.chain(target);
            loop {
                match g.phase().clone() {
                    crate::game::Phase::AwaitReveal { node } => g.reveal(&s.shape.reveal(&data(&s), node)).expect("the defender's reveal"),
                    crate::game::Phase::AwaitPoint { branches } => {
                        let i = branches.iter().position(|(n, _)| chain.contains(n)).expect("on the target's chain");
                        g.point(i).expect("a branch");
                    }
                    crate::game::Phase::AwaitEvidence { at } => {
                        assert_eq!(at, crate::game::At::Node(target), "the game reaches the FFN rule");
                        break;
                    }
                    crate::game::Phase::Ruled(o) => panic!("ruled before the rule: {o:?}"),
                }
            }
            g
        };
        let mut g = open();
        let (phase, owes) = (g.phase(), g.owes());
        assert!(matches!(phase, crate::game::Phase::AwaitEvidence { .. }) && owes == Some(crate::game::Party::Challenger), "the premise: the challenger owes the evidence");
        let bytes = crate::moves::encode_evidence(&model.cfg, &ev).expect("canonical evidence");
        assert_eq!(g.evidence_len(), Some(bytes.len() as u64), "the evidence is the game's awaited layout");
        match g.submit_bytes(&failing, &bytes) {
            Err(RefereeFailure::Unavailable(m)) => assert!(m.contains("model.safetensors"), "{m}"),
            other => panic!("the game ruled, voided or failed otherwise with its source failing: {other:?}"),
        }
        assert_eq!((g.phase(), g.owes()), (phase, owes), "a failed submit changes neither the phase nor the owing party");
        // Repair the source and resubmit the identical bytes to the SAME game and model.
        failing_bad.lock().expect("the bad set").clear();
        let outcome = g.submit_bytes(&failing, &bytes).expect("the repaired source does not fail").expect("the repaired source rules");
        let mut control = open();
        let expected = control.submit_bytes(&honest, &bytes).expect("the fresh CPU game does not fail").expect("the fresh CPU game rules");
        assert_eq!(outcome, expected, "the same game's terminal ruling is the fresh CPU control's");
        assert_eq!(outcome, crate::game::Outcome::Refuted { trench: j, at: crate::game::At::Node(target) }, "the honest fixture's evidence is refuted");
        // The addendum's adjudication retry stays: the same evidence, the same model.
        assert_eq!(
            adjudicate(&failing, &c2, &s.shape, d.known(), node, digest, &ev),
            Ok(Ok(Ruling::Refuted)),
            "the repaired source, the same evidence and model: the fresh CPU ruling"
        );
        eprintln!("layer {l}'s FFN rule: Refuted over the honest source; {} expert-only groups corrupted: could not rule; repaired and resubmitted: Refuted", bad.len());
    }

    /// **A decision claim's TRENCH is a game**: a decision claim whose state record's position is
    /// forged is convicted at the Pos rule through the SAME tree, descent and rules as a token claim's — before this,
    /// `kanonic dispute` refused an `Ops` divergence of a decision claim (exit 2) and no ruling path existed.
    #[test]
    fn the_decision_trench_game_convicts_a_forged_position() {
        use crate::game::{At, Game, Outcome, Target};
        use crate::posts::{DecisionPost, DecisionStream};
        use crate::request::DecisionRequest;
        use crate::start_roots::AuthorizedStartRoots;
        let model = load_model_rooted();
        let k = 4u64;
        let r = run(&model, model.new_state(), None, k, N, &|_, _| {});
        let n = N as u64;
        let m = n.div_ceil(k);
        let request = DecisionRequest {
            start: r.request.start,
            input_tokens: r.request.input_tokens.clone(),
            options: vec![7, 11],
            temperature_q12: 4096,
            client_nonce: [9u8; 32],
            state_commit_interval: k,
        };
        let s = side(&model, &r, k, m);
        let honest = crate::layout::TrenchDigests { traces: s.traces.clone(), position: s.position, layer_roots: s.roots.clone() };
        assert_eq!(s.shape.digest(&honest.data(), Node::Ops), r.posts[(m - 1) as usize].ops_root, "the premise: the honest digests recompute the run's root");
        // Forge the state record's POSITION: every trace and layer root is unchanged, the tree's Pos leaf is not.
        let mut forged = honest.clone();
        forged.position += 1;
        let forged_root = s.shape.digest(&forged.data(), Node::Ops);
        let mut stream = DecisionStream::new(request.clone()).expect("an admitted cadence");
        for p in &r.posts[..(m - 1) as usize] {
            stream.accept(p.clone()).expect("a trench before the last");
        }
        stream.accept_last(DecisionPost { index: m, ops_root: forged_root, score: vec![43835, 21701] }).expect("the last post");
        let mut game = Game::open_decision(&stream, &crate::harness::TRUSTED, &model.cfg, &AuthorizedStartRoots::new(), Target::Trench(m))
            .expect("a decision claim's trench opens a game");
        // The defender reveals the FORGED tree (the claim's commitment); the challenger holds the honest one.
        let none_prev = TrenchData { traces: &[], position: 0, layer_roots: &[] };
        let own = OwnTrench {
            data: honest.data(),
            values: &r.values[s.passes.start as usize..s.passes.end as usize],
            start: &r.states[s.passes.start as usize],
            prev: none_prev,
        };
        let mut moves = 0;
        let mut transcript = crate::transcript::encode_target(Target::Trench(m)).to_vec();
        loop {
            match game.phase() {
                crate::game::Phase::AwaitReveal { node } => {
                    let reveal = s.shape.reveal(&forged.data(), node);
                    game.reveal(&reveal).expect("the defender's reveal");
                    transcript.extend_from_slice(&crate::moves::encode_reveal(&reveal));
                    moves += 1;
                }
                crate::game::Phase::AwaitPoint { branches } => {
                    let i = first_difference(&s.shape, &branches, &honest.data()).expect("the forged position differs");
                    game.point(i).expect("the challenger's point");
                    transcript.extend_from_slice(&crate::transcript::encode_point(i));
                    moves += 1;
                }
                crate::game::Phase::AwaitEvidence { at } => {
                    let At::Node(node) = at else { unreachable!("a decision claim draws no token") };
                    let ev = evidence_for(&game.ctx(), &s.shape, &own, game.known(), node);
                    transcript.extend_from_slice(&crate::moves::encode_evidence(game.cfg(), &ev).expect("canonical evidence"));
                    assert_eq!(
                        game.submit(&model, &ev),
                        Ok(Ok(Outcome::Fraud { trench: m, at: At::Node(Node::Pos), what: "position" })),
                        "the forged position, at the Pos rule"
                    );
                    assert!(moves > 0, "the descent took moves");
                    // **The same ruling through the third-party reader**: the transcript's tag 0 is a decision claim's
                    // TRENCH, and `verify_decision` dispatches it to the same game.
                    let none = AuthorizedStartRoots::new();
                    let (_, _, _, expected, left) =
                        crate::transcript::needs_decision_with_size(&stream, &crate::harness::TRUSTED, &model.cfg, &none, &transcript)
                            .expect("the referee does not fail")
                            .expect("the decision trench transcript replays");
                    assert_eq!(left as u64, expected, "the last move's size is the game's");
                    // A bug inside the rule's run: the decision transcript's referee fails (`Unexpected`).
                    seeded::PANIC.set(true);
                    let failed = crate::transcript::verify_decision(&stream, &crate::harness::TRUSTED, &model.cfg, &none, &model, &transcript);
                    seeded::PANIC.set(false);
                    assert!(matches!(failed, Err(RefereeFailure::Unexpected(_))), "a bug in the rule: {failed:?}");
                    let ruling = crate::transcript::verify_decision(&stream, &crate::harness::TRUSTED, &model.cfg, &none, &model, &transcript)
                        .expect("the referee does not fail")
                        .expect("the transcript rules");
                    assert_eq!(ruling, Outcome::Fraud { trench: m, at: At::Node(Node::Pos), what: "position" });
                    return;
                }
                crate::game::Phase::Ruled(o) => panic!("ruled before the evidence: {o:?}"),
            }
        }
    }

    /// **The decision claim's score rule** (spec §8.8): the honest vector is Refuted and a forged one Fraud, from the
    /// head's evidence alone; the score is computed independently from the run's own values, not from the referee.
    #[test]
    fn the_decision_score_rule_refutes_the_honest_score_and_convicts_a_forged_one() {
        let model = load_model_rooted();
        let k = 4u64;
        // A prompt-only run: the whole stream is the input, nothing is drawn, and the score is at its last pass.
        let r = run(&model, model.new_state(), None, k, N, &|_, _| {});
        let posts = r.posts.clone();
        let tokens = r.tokens.clone();
        let m = posts.len() as u64;
        let s = side(&model, &r, k, m);
        let c = DecisionCtx {
            start_position: 0,
            passes: s.passes.clone(),
            tokens: &tokens,
            prev: if m == 1 { None } else { Some((posts[(m - 2) as usize].ops_root, k)) },
        };
        let q = (N as u64 - 1) - s.passes.start;
        let pv = prev_of(&r, k, &s.passes);
        let own = OwnTrench {
            data: data(&s),
            values: &r.values[s.passes.start as usize..s.passes.end as usize],
            start: &r.states[s.passes.start as usize],
            prev: TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &pv.roots },
        };
        let known: HashMap<Node, Digest> = [(Node::Ops, posts[(m - 1) as usize].ops_root)].into();
        let ev = evidence_for_token(&s.shape, &own, &known, q);
        // The honest score from the run's own values (the producer's path), not from the referee's evidence.
        let vs = &r.values[N - 1];
        let stages = crate::stage::attn_input_stages(s.shape.block, s.shape.layers as usize);
        let values: Vec<Vec<i64>> = stages.iter().map(|&st| vs.out[st as usize].clone()).collect();
        let mut sites = Sites::new();
        let logits = model.head_one(0, (N - 1) as u64, &values[0], &values[1..], &mut sites);
        let params = kanonic_machine::sampler::SamplerParams::from_request(4096, 65_536).expect("valid");
        let honest = kanonic_machine::decision::score(&logits, &[7, 11], params, &model.luts, &mut sites).probs_q16;
        assert_eq!(honest.iter().sum::<u32>(), 65_536, "the premise: the honest score sums to one");
        assert_eq!(
            adjudicate_score(&model, &c, &s.shape, &known, q, &[7, 11], 4096, &honest, &ev),
            Ok(Ok(Ruling::Refuted)),
            "the honest score"
        );
        let mut forged = honest.clone();
        forged[0] += 1;
        forged[1] -= 1;
        assert_eq!(
            adjudicate_score(&model, &c, &s.shape, &known, q, &[7, 11], 4096, &forged, &ev),
            Ok(Ok(Ruling::Fraud { what: "score" })),
            "a forged score"
        );
        // The option ORDER is part of the rule: the honest vector under another order is not the same score.
        let mut swapped = honest.clone();
        swapped.swap(0, 1);
        assert_eq!(
            adjudicate_score(&model, &c, &s.shape, &known, q, &[11, 7], 4096, &swapped, &ev),
            Ok(Ok(Ruling::Refuted)),
            "the same masses in the request's other order"
        );
        // The score is at the claim's last pass: any other pass is not a score point.
        assert_eq!(adjudicate_score(&model, &c, &s.shape, &known, q - 1, &[7, 11], 4096, &honest, &ev), Ok(Err(Invalid::NoToken)), "not the last pass");
    }

    /// **The score game** (spec §8.8): a decision claim's score is a rule point a game opens on. The honest score is
    /// Refuted, a forged one Fraud, and void evidence changes nothing (the move stays owed).
    #[test]
    fn the_score_game_refutes_the_honest_score_and_convicts_a_forged_one() {
        use crate::game::{Outcome, ScoreGame, Void};
        use crate::posts::{DecisionPost, DecisionStream};
        use crate::request::DecisionRequest;
        use crate::start_roots::AuthorizedStartRoots;
        let model = load_model_rooted();
        let k = 4u64;
        // A prompt-only run: the whole stream is the input, nothing is drawn; the posts are its trenches.
        let r = run(&model, model.new_state(), None, k, N, &|_, _| {});
        let n = N as u64;
        let m = n.div_ceil(k);
        let request = DecisionRequest {
            start: r.request.start,
            input_tokens: r.request.input_tokens.clone(),
            options: vec![7, 11],
            temperature_q12: 4096,
            client_nonce: [9u8; 32],
            state_commit_interval: k,
        };
        let s = side(&model, &r, k, m);
        // The honest score from the run's own values (the producer's path).
        let vs = &r.values[N - 1];
        let stages = crate::stage::attn_input_stages(s.shape.block, s.shape.layers as usize);
        let values: Vec<Vec<i64>> = stages.iter().map(|&st| vs.out[st as usize].clone()).collect();
        let mut sites = Sites::new();
        let logits = model.head_one(0, (N - 1) as u64, &values[0], &values[1..], &mut sites);
        let params = kanonic_machine::sampler::SamplerParams::from_request(4096, 65_536).expect("valid");
        let honest = kanonic_machine::decision::score(&logits, &[7, 11], params, &model.luts, &mut sites).probs_q16;
        let stream_of = |score: Vec<u32>| {
            let mut stream = DecisionStream::new(request.clone()).expect("an admitted cadence");
            for p in &r.posts[..(m - 1) as usize] {
                stream.accept(p.clone()).expect("a trench before the last");
            }
            let last = DecisionPost { index: m, ops_root: r.posts[(m - 1) as usize].ops_root, score };
            stream.accept_last(last).expect("the last post");
            stream
        };
        let stream = stream_of(honest.clone());
        // The challenger's evidence: the head's inputs at the last pass, against the post's root.
        let pv = prev_of(&r, k, &s.passes);
        let own = OwnTrench {
            data: data(&s),
            values: &r.values[s.passes.start as usize..s.passes.end as usize],
            start: &r.states[s.passes.start as usize],
            prev: TrenchData { traces: &pv.traces, position: pv.position, layer_roots: &pv.roots },
        };
        let known: HashMap<Node, Digest> = [(Node::Ops, stream.last().expect("the last post").ops_root)].into();
        let q = (n - 1) - s.passes.start;
        let ev = evidence_for_token(&s.shape, &own, &known, q);
        let authorized = AuthorizedStartRoots::new();
        let mut game = ScoreGame::open(&stream, &crate::harness::TRUSTED, &model.cfg, &authorized).expect("the score game opens");
        // A bug inside the rule's run: the referee's failure, and the score game waits for the same evidence.
        seeded::PANIC.set(true);
        let failed = game.submit(&model, &ev);
        seeded::PANIC.set(false);
        assert!(matches!(failed, Err(RefereeFailure::Unexpected(_))), "a bug in the score rule: {failed:?}");
        assert!(matches!(game.phase(), crate::game::Phase::AwaitEvidence { .. }), "the score game waits");
        assert_eq!(
            game.submit(&model, &ev),
            Ok(Ok(Outcome::Refuted { trench: m, at: crate::game::At::Score(n - 1) })),
            "the honest score"
        );
        assert!(game.needs().is_none() && game.evidence_len().is_none(), "once ruled, the game awaits nothing");
        // A forged score: one probability +1 and the next -1, the sum kept.
        let mut forged = honest.clone();
        forged[0] += 1;
        forged[1] -= 1;
        let mut g2 = ScoreGame::open(&stream_of(forged), &crate::harness::TRUSTED, &model.cfg, &authorized).expect("opens");
        assert_eq!(
            g2.submit(&model, &ev),
            Ok(Ok(Outcome::Fraud { trench: m, at: crate::game::At::Score(n - 1), what: "score" })),
            "a forged score"
        );
        // Void evidence: a moved input does not authenticate, the move stays owed.
        let mut g3 = ScoreGame::open(&stream, &crate::harness::TRUSTED, &model.cfg, &authorized).expect("opens");
        let mut bad = ev.clone();
        bad.inputs[0].values[0] ^= 1;
        assert!(matches!(g3.submit(&model, &bad), Ok(Err(Void::Evidence(_)))), "void evidence is not a ruling");
        assert!(matches!(g3.phase(), crate::game::Phase::AwaitEvidence { .. }), "the move stays owed");
    }
}
