//! **The game** (spec §8.7): one dispute about one trench of an accepted post stream, or about one posted token.
//!
//! The referee's state machine. It derives everything it rules with from public data: the trench's passes and shape,
//! the consumed tokens, the previous post's root and the start position all come from the accepted posts
//! ([`PostStream`]), the referee's own config and its authorized start roots. A party supplies only:
//! - **a reveal** ([`Game::reveal`]): the digests of the pointed node's branches, at most 16, checked by recomputing
//!   the node's digest. Anyone may answer;
//! - **a point** ([`Game::point`]): the index of one of the branches just revealed, so the path only descends. The
//!   challenger's;
//! - **a token finish** ([`Game::point_token`]): while a point is awaited, the challenger may instead name a token
//!   drawn in this trench, and prove it from what the reveals so far authenticate;
//! - **the evidence** ([`Game::submit`]): at a rule point or a token, the rule's inputs with their paths. Anyone may
//!   submit. The referee recomputes the value ([`crate::adjudicate`]) and rules.
//!
//! **The moves as bytes** ([`Game::reveal_bytes`], [`Game::submit_bytes`]; [`crate::moves`]): no move states a length.
//! The game derives each move's exact size from public data ([`Game::reveal_len`], [`Game::evidence_len`]) and refuses
//! any other before it parses, hashes or reserves anything.
//!
//! **Who owes the next move** ([`Game::owes`]): a defender while a reveal is awaited, the challenger otherwise. The
//! game has no clock. The embedder enforces each move's deadline and rules on silence: no valid reveal in time loses
//! the claim (a posted root with no tree under it has no valid reveal, and only a deadline ends that), and a challenger
//! that does not move lets its challenge lapse.
//!
//! **Void is never a ruling.** A reveal that does not recompute, or evidence that does not authenticate, is not the
//! rule's, or leaves the machine's domain, changes nothing: the move stays owed.
//!
//! **The referee's failure is neither** ([`RefereeFailure`]): a submission returns
//! `Result<Result<Outcome, Void>, RefereeFailure>`. On a failure the game is unchanged (its outcome is assigned last,
//! after the rule) and the same evidence goes to a referee that can rule.
//!
//! **A refuted challenge is not a verdict on the claim.** Another challenge may still convict it.

use crate::adjudicate::{
    adjudicate_token, head_inputs, needed_inputs, pre_tree, rule_at_node, rule_score, run_guarded, unwind_unavailable, DecisionCtx,
    Evidence, Invalid, RefereeFailure, Ruling, TrenchCtx,
};
use crate::request::{DecisionRequest, InferenceRequest, RequestError};
use crate::descent::{Descent, Phase as Descending, PointError, RevealError};
use crate::layout::{Node, Rule, Shape};
use crate::moves::{self, EvidenceLayout, DIGEST_BYTES};
use crate::posts::PostStream;
use crate::start_roots::AuthorizedStartRoots;
use kanonic_load::config::K3Config;
use kanonic_load::weights::{Globals, LayerHalf};
use kanonic_machine::model::Model;
use kanonic_tree::merkle::DIGEST;
use kanonic_tree::rules::Digest;

/// What a challenge names when it opens.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Target {
    /// Trench `j` (from 1): its posted operations root.
    Trench(u64),
    /// The token drawn at the request-local pass `p` (the reply's token `p + 1`), with its trench's root not disputed.
    Token(u64),
    /// The score a decision claim's last post commits (at that claim's last pass, request-local).
    Score(u64),
}

/// Where a ruling lands.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum At {
    /// A rule point of the trench's tree.
    Node(Node),
    /// The token drawn at this request-local pass.
    Token(u64),
    /// A decision claim's score at this request-local pass (its last).
    Score(u64),
}

/// The ruling of a game.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Outcome {
    /// The claim is false: at `at`, `what` differed (`output`, `state`, `position`, `token` or `score`).
    Fraud { trench: u64, at: At, what: &'static str },
    /// This challenge is refuted: the value at `at` reproduces. Not a verdict on the claim.
    Refuted { trench: u64, at: At },
}

/// Where a game stands.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Phase {
    /// A defender owes the reveal of this node.
    AwaitReveal { node: Node },
    /// The challenger owes a point at one of these branches, or a token of this trench.
    AwaitPoint { branches: Vec<(Node, Digest)> },
    /// The challenger owes the evidence at this place (anyone may submit it).
    AwaitEvidence { at: At },
    /// Ruled.
    Ruled(Outcome),
}

/// Who owes the next move.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Party {
    Defender,
    Challenger,
}

/// A challenger's move the game refuses: nothing changes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Refused {
    /// The request is not one the referee admits: another model or spec root, a start that is neither the empty state
    /// nor authorized, or fields out of their ranges. It carries the admission's hint: one failing rule, which one not
    /// specified when several fail (`crate::refusal`).
    Request(RequestError),
    /// The accepted posts hold no such trench, or no token is drawn at that pass.
    Target(Target),
    /// The game awaits another move.
    OutOfTurn,
    /// The index names none of the branches just revealed.
    NotABranch { index: usize },
    /// No token is drawn at this pass of this trench.
    NoToken { pass: u64 },
}

/// A submission that does not count: nothing changes, and the move stays owed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Void {
    /// The game awaits no such submission now.
    OutOfTurn,
    /// The bytes are not of the length the game derives for this move.
    Length { want: u64, got: u64 },
    /// The reveal does not recompute the pointed node's digest.
    Reveal,
    /// The evidence was not ruled on.
    Evidence(Invalid),
}

/// The claim kind a game is about. The trench tree, the rules, the moves and the evidence are the SAME for both; only
/// the request's record, the absence of drawn tokens and the score target differ (spec §8.8).
#[derive(Clone, Debug)]
enum Claim {
    Token(InferenceRequest),
    Decision(DecisionRequest),
}

impl Claim {
    fn start_state_root(&self) -> [u64; DIGEST] {
        match self {
            Claim::Token(r) => r.start.state_root,
            Claim::Decision(r) => r.start.state_root,
        }
    }
}

/// One game about one trench of one accepted post stream.
#[derive(Clone, Debug)]
pub struct Game {
    /// The referee's own config: the shapes every move's size is derived from.
    cfg: K3Config,
    claim: Claim,
    /// Every consumed token the accepted posts fix: the input, then the posted ids.
    tokens: Vec<usize>,
    start_position: u64,
    trench: u64,
    passes: std::ops::Range<u64>,
    prev: Option<(Digest, u64)>,
    descent: Descent,
    /// The token the challenger finished on (or opened at), by its request-local drawing pass.
    token: Option<u64>,
    outcome: Option<Outcome>,
}

impl Game {
    /// A challenge opens. `stream` holds the ACCEPTED posts; `model_root`, `cfg` and `authorized` are the referee's own,
    /// never the claim's. The request is checked again here ([`crate::posts::verify_request`]), so a game is never
    /// played on a request the referee does not admit: its start position comes from the referee's own set.
    pub fn open(stream: &PostStream, model_root: &[u8; 32], cfg: &K3Config, authorized: &AuthorizedStartRoots, target: Target) -> Result<Game, Refused> {
        let request = stream.request();
        let spec_root = kanonic_machine::spec::spec_hash();
        let empty = crate::request::empty_state_root(spec_root, *model_root, cfg);
        crate::posts::verify_request(request, &spec_root, model_root, &empty, authorized, cfg.vocab_size as u64).map_err(|e| Refused::Request(e.hint))?;
        let k = request.state_commit_interval;
        let tokens = stream.tokens();
        let (trench, token) = match target {
            Target::Trench(j) => (j, None),
            Target::Token(p) => {
                if !draws(request, &tokens, p) {
                    return Err(Refused::Target(target));
                }
                (p / k + 1, Some(p))
            }
            // The token game has no score: a decision claim's score is [`ScoreGame`]'s.
            Target::Score(_) => return Err(Refused::Target(target)),
        };
        let Some(passes) = stream.trench_passes(trench) else { return Err(Refused::Target(target)) };
        let posts = stream.posts();
        // The state the trench starts from: the previous post's end state, or the request's start for trench 1.
        let prev = (trench > 1).then(|| (posts[(trench - 2) as usize].ops_root, k));
        let shape = Shape { passes: passes.end - passes.start, layers: cfg.num_hidden_layers as u32, block: cfg.attn_res_block_size };
        let start_position = authorized.get(&request.start.root()).map_or(0, |a| a.position);
        let descent = Descent::open(shape, posts[(trench - 1) as usize].ops_root);
        Ok(Game { cfg: cfg.clone(), claim: Claim::Token(request.clone()), tokens, start_position, trench, passes, prev, descent, token, outcome: None })
    }

    /// **A game about a decision claim's TRENCH** (spec §8.8): the same tree and rules as a token claim's, opened on an
    /// accepted `DecisionStream`. The score is [`ScoreGame`]'s, and a decision claim draws no token, so only
    /// [`Target::Trench`] opens here (a decision claim's wrong operations root had no ruling path).
    pub fn open_decision(
        stream: &crate::posts::DecisionStream,
        model_root: &[u8; 32],
        cfg: &K3Config,
        authorized: &AuthorizedStartRoots,
        target: Target,
    ) -> Result<Game, Refused> {
        let request = stream.request();
        let spec_root = kanonic_machine::spec::spec_hash();
        let empty = crate::request::empty_state_root(spec_root, *model_root, cfg);
        crate::request::verify_decision_request(request, &spec_root, model_root, &empty, authorized, cfg.vocab_size as u64)
            .map_err(|e| Refused::Request(e.hint))?;
        let Target::Trench(trench) = target else { return Err(Refused::Target(target)) };
        let k = request.state_commit_interval;
        let n = request.input_tokens.len() as u64;
        let m = n.div_ceil(k);
        if trench == 0 || trench > m {
            return Err(Refused::Target(target));
        }
        let passes = crate::posts::trench_passes(trench, k, n);
        let root_at = |j: u64| -> Option<[u8; 32]> {
            if j == m {
                stream.last().map(|p| p.ops_root)
            } else {
                stream.posts().get((j - 1) as usize).map(|p| p.ops_root)
            }
        };
        let Some(root) = root_at(trench) else { return Err(Refused::Target(target)) };
        let prev = if trench > 1 {
            let Some(r) = root_at(trench - 1) else { return Err(Refused::Target(target)) };
            Some((r, k))
        } else {
            None
        };
        let shape = Shape { passes: passes.end - passes.start, layers: cfg.num_hidden_layers as u32, block: cfg.attn_res_block_size };
        let start_position = authorized.get(&request.start.root()).map_or(0, |a| a.position);
        let descent = Descent::open(shape, root);
        Ok(Game {
            cfg: cfg.clone(),
            claim: Claim::Decision(request.clone()),
            tokens: request.input_tokens.clone(),
            start_position,
            trench,
            passes,
            prev,
            descent,
            token: None,
            outcome: None,
        })
    }

    /// Where the game stands.
    pub fn phase(&self) -> Phase {
        if let Some(o) = self.outcome {
            return Phase::Ruled(o);
        }
        if let Some(p) = self.token {
            return Phase::AwaitEvidence { at: At::Token(p) };
        }
        match self.descent.phase() {
            Descending::AwaitReveal { node, .. } => Phase::AwaitReveal { node: *node },
            Descending::AwaitPoint { branches } => Phase::AwaitPoint { branches: branches.clone() },
            Descending::AtRule { node, .. } => Phase::AwaitEvidence { at: At::Node(*node) },
        }
    }

    /// Who owes the next move; nobody once ruled.
    pub fn owes(&self) -> Option<Party> {
        match self.phase() {
            Phase::AwaitReveal { .. } => Some(Party::Defender),
            Phase::AwaitPoint { .. } | Phase::AwaitEvidence { .. } => Some(Party::Challenger),
            Phase::Ruled(_) => None,
        }
    }

    /// The disputed trench's index.
    pub fn trench(&self) -> u64 {
        self.trench
    }

    /// The trench's request-local passes.
    pub fn passes(&self) -> std::ops::Range<u64> {
        self.passes.clone()
    }

    /// The trench's tree shape.
    pub fn shape(&self) -> &Shape {
        self.descent.shape()
    }

    /// Every node the game has authenticated, with its digest: what evidence climbs to.
    pub fn known(&self) -> &std::collections::HashMap<Node, Digest> {
        self.descent.known()
    }

    /// The reveals accepted so far.
    pub fn reveals(&self) -> u32 {
        self.descent.reveals()
    }

    /// The referee's config the game was opened under.
    pub fn cfg(&self) -> &K3Config {
        &self.cfg
    }

    /// The trench as the rules read it: public data only.
    pub fn ctx(&self) -> TrenchCtx<'_> {
        TrenchCtx { start_state_root: self.claim.start_state_root(), start_position: self.start_position, passes: self.passes.clone(), tokens: &self.tokens, prev: self.prev }
    }

    /// Does the request-local pass `p` draw a token the accepted posts hold? A decision claim draws nothing.
    pub fn draws(&self, p: u64) -> bool {
        match &self.claim {
            Claim::Token(r) => draws(r, &self.tokens, p),
            Claim::Decision(_) => false,
        }
    }

    /// Is this game about a decision claim's trench?
    pub fn is_decision(&self) -> bool {
        matches!(self.claim, Claim::Decision(_))
    }

    /// What the referee's model must hold to rule on the awaited evidence: the layers, whether the globals (the
    /// embedding and the head), and which half of those layers. `None` when no evidence is awaited.
    pub fn needs(&self) -> Option<(Vec<usize>, Globals, Option<LayerHalf>)> {
        let Phase::AwaitEvidence { at } = self.phase() else { return None };
        Some(match at {
            // A posted token's rule reads the head, never the embedding table.
            At::Token(_) => (Vec::new(), Globals::Head, None),
            At::Score(_) => return None,
            At::Node(node) => match self.shape().rule(node).expect("the descent stops at rule points") {
                Rule::Position => (Vec::new(), Globals::None, None),
                // The embedding rule reads ONE row: the token its pass consumes, from the posts (never the evidence).
                Rule::Embed { q } => {
                    let c = self.ctx();
                    (Vec::new(), Globals::EmbedRows([c.tokens[(c.passes.start + q) as usize]].into()), None)
                }
                Rule::LayerAttn { l, .. } | Rule::LayerState { l } => (vec![l as usize], Globals::None, Some(LayerHalf::Attn)),
                Rule::LayerFfn { l, .. } => (vec![l as usize], Globals::None, Some(LayerHalf::Ffn)),
            },
        })
    }

    /// A reveal of the awaited node: its branches' digests, in order. Anyone may answer.
    pub fn reveal(&mut self, digests: &[Digest]) -> Result<(), Void> {
        if self.outcome.is_some() || self.token.is_some() {
            return Err(Void::OutOfTurn);
        }
        self.descent.answer_reveal(digests).map_err(|e| match e {
            RevealError::Void => Void::Reveal,
            RevealError::OutOfTurn => Void::OutOfTurn,
        })
    }

    /// The challenger's point: the `index`-th of the branches just revealed.
    pub fn point(&mut self, index: usize) -> Result<(), Refused> {
        if self.outcome.is_some() || self.token.is_some() {
            return Err(Refused::OutOfTurn);
        }
        self.descent.point(index).map_err(|e| match e {
            PointError::OutOfTurn => Refused::OutOfTurn,
            PointError::NotABranch { index } => Refused::NotABranch { index },
        })
    }

    /// The challenger's token finish: instead of a point, the token drawn at the request-local pass `p` of this
    /// trench. Its evidence must authenticate against what the reveals so far made known.
    pub fn point_token(&mut self, p: u64) -> Result<(), Refused> {
        if self.outcome.is_some() || self.token.is_some() || !matches!(self.descent.phase(), Descending::AwaitPoint { .. }) {
            return Err(Refused::OutOfTurn);
        }
        if !self.passes.contains(&p) || !self.draws(p) {
            return Err(Refused::NoToken { pass: p });
        }
        self.token = Some(p);
        Ok(())
    }

    /// The evidence at the awaited place, ruled by the referee's `model` (which must hold what [`Game::needs`] names).
    /// Anyone may submit. A ruling ends the game; void evidence and the referee's failure change nothing.
    pub fn submit(&mut self, model: &Model, evidence: &Evidence) -> Result<Result<Outcome, Void>, RefereeFailure> {
        run_guarded(|| self.submit_unguarded(model, evidence))
    }

    /// [`Game::submit`] inside an entry point's guard: may unwind, which the guard classifies.
    pub(crate) fn submit_unguarded(&mut self, model: &Model, evidence: &Evidence) -> Result<Outcome, Void> {
        if self.outcome.is_some() {
            return Err(Void::OutOfTurn);
        }
        // The shapes every size and input was derived from are the game's config: a model of another is not its
        // referee, which could not rule.
        if model.cfg != self.cfg {
            unwind_unavailable("the referee's model is not of the config the game was opened under".into());
        }
        let shape = *self.descent.shape();
        let (at, ruling) = if let Some(p) = self.token {
            let Claim::Token(request) = &self.claim else { return Err(Void::OutOfTurn) };
            (At::Token(p), adjudicate_token(model, &self.ctx(), request, &shape, self.descent.known(), p - self.passes.start, evidence))
        } else if let Descending::AtRule { node, digest } = self.descent.phase().clone() {
            (At::Node(node), rule_at_node(model, &self.ctx(), &shape, self.descent.known(), node, digest, evidence))
        } else {
            return Err(Void::OutOfTurn);
        };
        let outcome = match ruling.map_err(Void::Evidence)? {
            Ruling::Fraud { what } => Outcome::Fraud { trench: self.trench, at, what },
            Ruling::Refuted => Outcome::Refuted { trench: self.trench, at },
        };
        self.outcome = Some(outcome);
        Ok(outcome)
    }
}

impl Game {
    /// The awaited reveal's exact byte length: 32 bytes per branch of the pointed node. `None` when no reveal is
    /// awaited.
    pub fn reveal_len(&self) -> Option<usize> {
        match self.phase() {
            Phase::AwaitReveal { node } => Some(DIGEST_BYTES * self.shape().branches(node).len()),
            _ => None,
        }
    }

    /// [`Game::reveal`] from bytes: the branches' digests, in order. Any other length is void.
    pub fn reveal_bytes(&mut self, bytes: &[u8]) -> Result<(), Void> {
        let want = self.reveal_len().ok_or(Void::OutOfTurn)?;
        let Some(digests) = moves::decode_reveal(bytes, want / DIGEST_BYTES) else {
            return Err(Void::Length { want: want as u64, got: bytes.len() as u64 });
        };
        self.reveal(&digests)
    }

    /// What the awaited evidence is made of, in order: the inputs the rule reads, each with its path's sibling count,
    /// and for a rule that reads state the layer, its start position and its path. Every part comes from the layout,
    /// the transcript and the referee's config. `None` when no evidence is awaited.
    pub fn evidence_layout(&self) -> Option<EvidenceLayout> {
        let Phase::AwaitEvidence { at } = self.phase() else { return None };
        let shape = self.shape();
        let (needed, state_layer) = match at {
            At::Token(p) => (head_inputs(shape, p - self.passes.start), None),
            At::Score(_) => return None,
            At::Node(node) => {
                let rule = shape.rule(node).expect("the descent stops at rule points");
                let layer = match rule {
                    Rule::LayerAttn { l, .. } | Rule::LayerState { l } => Some(l),
                    _ => None,
                };
                (needed_inputs(shape, rule), layer)
            }
        };
        let none = std::collections::HashMap::new();
        let inputs = needed.into_iter().map(|n| Some((n, shape.siblings_needed(n, self.known(), &none)?))).collect::<Option<Vec<_>>>()?;
        let pre = match state_layer {
            Some(l) => {
                let (position, prev_shape, prev_known, forced) = pre_tree(&self.ctx(), shape);
                Some((l as usize, position, prev_shape.siblings_needed(Node::Layer(l), &prev_known, &forced)?))
            }
            None => None,
        };
        Some(EvidenceLayout { inputs, width: self.cfg.hidden_size, pre })
    }

    /// The awaited evidence's exact byte length. `None` when no evidence is awaited.
    pub fn evidence_len(&self) -> Option<u64> {
        self.evidence_layout()?.len(&self.cfg)
    }

    /// [`Game::submit`] from bytes ([`crate::moves`]). A string of any length but [`Game::evidence_len`] is void
    /// before anything is parsed, hashed or reserved; a state leaf that is not canonical is void.
    pub fn submit_bytes(&mut self, model: &Model, bytes: &[u8]) -> Result<Result<Outcome, Void>, RefereeFailure> {
        run_guarded(|| self.submit_bytes_unguarded(model, bytes))
    }

    /// [`Game::submit_bytes`] inside an entry point's guard.
    pub(crate) fn submit_bytes_unguarded(&mut self, model: &Model, bytes: &[u8]) -> Result<Outcome, Void> {
        if self.outcome.is_some() {
            return Err(Void::OutOfTurn);
        }
        let layout = self.evidence_layout().ok_or(Void::OutOfTurn)?;
        let want = layout.len(&self.cfg);
        if want != Some(bytes.len() as u64) {
            return Err(Void::Length { want: want.unwrap_or(u64::MAX), got: bytes.len() as u64 });
        }
        let evidence = moves::decode_evidence(&self.cfg, &layout, bytes).map_err(Void::Evidence)?;
        self.submit_unguarded(model, &evidence)
    }
}

/// Pass `p` draws the reply's token `p + 1` when that token is a posted one: `|input| − 1 ≤ p` and `p + 1` is below
/// the tokens the accepted posts hold.
fn draws(request: &InferenceRequest, tokens: &[usize], p: u64) -> bool {
    // `p` is a party's number: no arithmetic on it may overflow, whatever the build's overflow checks.
    p.checked_add(1).is_some_and(|next| next >= request.input_tokens.len() as u64 && next < tokens.len() as u64)
}

/// **The score game** (spec §8.8): a decision claim's last post commits a Q0.16 vector; the referee recomputes it from
/// the head's authenticated inputs at the claim's last pass. One rule point and no tree descent: a wrong tree is a
/// different dispute (the ops root), and the score's evidence is the token rule's own (`head_inputs`). The moves are the
/// same bytes as the token game's evidence ([`crate::moves`]); void evidence changes nothing.
#[derive(Clone, Debug)]
pub struct ScoreGame {
    cfg: K3Config,
    request: DecisionRequest,
    /// The claim's input: a decision claim is prompt-only.
    tokens: Vec<usize>,
    start_position: u64,
    trench: u64,
    passes: std::ops::Range<u64>,
    shape: Shape,
    known: std::collections::HashMap<Node, Digest>,
    /// The last pass's offset in the trench: the score's rule point.
    q: u64,
    /// The score the post commits, in the request's option order.
    claimed: Vec<u32>,
    outcome: Option<Outcome>,
}

impl ScoreGame {
    /// A score challenge opens on an ACCEPTED decision claim. `model_root`, `cfg` and `authorized` are the referee's own;
    /// the request is checked again here ([`crate::request::verify_decision_request`]), so a game is never played on a
    /// request the referee does not admit.
    pub fn open(stream: &crate::posts::DecisionStream, model_root: &[u8; 32], cfg: &K3Config, authorized: &AuthorizedStartRoots) -> Result<ScoreGame, Refused> {
        let request = stream.request();
        let spec_root = kanonic_machine::spec::spec_hash();
        let empty = crate::request::empty_state_root(spec_root, *model_root, cfg);
        crate::request::verify_decision_request(request, &spec_root, model_root, &empty, authorized, cfg.vocab_size as u64).map_err(|e| Refused::Request(e.hint))?;
        let Some(last) = stream.last() else { return Err(Refused::Target(Target::Score(0))) };
        if !stream.is_complete() {
            return Err(Refused::Target(Target::Score(last.index)));
        }
        let n = request.input_tokens.len() as u64;
        let k = request.state_commit_interval;
        let trench = n.div_ceil(k);
        if last.index != trench {
            return Err(Refused::Target(Target::Score(last.index)));
        }
        let passes = crate::posts::trench_passes(trench, k, n);
        let q = passes.end - 1 - passes.start;
        let shape = Shape { passes: passes.end - passes.start, layers: cfg.num_hidden_layers as u32, block: cfg.attn_res_block_size };
        let start_position = authorized.get(&request.start.root()).map_or(0, |a| a.position);
        let known = [(Node::Ops, last.ops_root)].into();
        Ok(ScoreGame {
            cfg: cfg.clone(),
            request: request.clone(),
            tokens: request.input_tokens.clone(),
            start_position,
            trench,
            passes,
            shape,
            known,
            q,
            claimed: last.score.clone(),
            outcome: None,
        })
    }

    /// Where the game stands: the score's evidence is owed, or the ruling.
    pub fn phase(&self) -> Phase {
        if let Some(o) = self.outcome {
            return Phase::Ruled(o);
        }
        Phase::AwaitEvidence { at: At::Score(self.passes.start + self.q) }
    }

    /// Who owes the next move; nobody once ruled. The score is a committed value, so the challenger owes the evidence.
    pub fn owes(&self) -> Option<Party> {
        match self.phase() {
            Phase::Ruled(_) => None,
            _ => Some(Party::Challenger),
        }
    }

    pub fn trench(&self) -> u64 {
        self.trench
    }

    pub fn passes(&self) -> std::ops::Range<u64> {
        self.passes.clone()
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// What the game has authenticated: the post's operations root, and nothing below it (there is no descent).
    pub fn known(&self) -> &std::collections::HashMap<Node, Digest> {
        &self.known
    }

    pub fn cfg(&self) -> &K3Config {
        &self.cfg
    }

    /// The claim's input (a decision claim draws no token).
    pub fn tokens(&self) -> &[usize] {
        &self.tokens
    }

    /// The referee's model must hold the globals (the embedding is not read; the head is). `None` once ruled: the
    /// game awaits nothing (no accessor advertises work after the ruling).
    pub fn needs(&self) -> Option<(Vec<usize>, Globals, Option<LayerHalf>)> {
        if self.outcome.is_some() {
            return None;
        }
        // The score reads the head, never the embedding table.
        Some((Vec::new(), Globals::Head, None))
    }

    /// Where the score's evidence climbs to: the head's inputs, no state leaf. `None` once ruled.
    pub fn evidence_layout(&self) -> Option<EvidenceLayout> {
        if self.outcome.is_some() {
            return None;
        }
        let none = std::collections::HashMap::new();
        let inputs = head_inputs(&self.shape, self.q)
            .into_iter()
            .map(|n| Some((n, self.shape.siblings_needed(n, &self.known, &none)?)))
            .collect::<Option<Vec<_>>>()?;
        Some(EvidenceLayout { inputs, width: self.cfg.hidden_size, pre: None })
    }

    /// The awaited evidence's exact byte length.
    pub fn evidence_len(&self) -> Option<u64> {
        self.evidence_layout()?.len(&self.cfg)
    }

    /// The evidence, ruled by the referee's `model`. Anyone may submit. A ruling ends the game; void and the referee's
    /// failure change nothing.
    pub fn submit(&mut self, model: &Model, evidence: &Evidence) -> Result<Result<Outcome, Void>, RefereeFailure> {
        run_guarded(|| self.submit_unguarded(model, evidence))
    }

    /// [`ScoreGame::submit`] inside an entry point's guard.
    pub(crate) fn submit_unguarded(&mut self, model: &Model, evidence: &Evidence) -> Result<Outcome, Void> {
        if self.outcome.is_some() {
            return Err(Void::OutOfTurn);
        }
        if model.cfg != self.cfg {
            unwind_unavailable("the referee's model is not of the config the game was opened under".into());
        }
        let p = self.passes.start + self.q;
        let ctx = DecisionCtx { start_position: self.start_position, passes: self.passes.clone(), tokens: &self.tokens, prev: None };
        let ruling = rule_score(
            model,
            &ctx,
            &self.shape,
            &self.known,
            self.q,
            &self.request.options,
            self.request.temperature_q12,
            &self.claimed,
            evidence,
        );
        let outcome = match ruling.map_err(Void::Evidence)? {
            Ruling::Fraud { what } => Outcome::Fraud { trench: self.trench, at: At::Score(p), what },
            Ruling::Refuted => Outcome::Refuted { trench: self.trench, at: At::Score(p) },
        };
        self.outcome = Some(outcome);
        Ok(outcome)
    }

    /// [`ScoreGame::submit`] from bytes ([`crate::moves`]). A string of any length but [`ScoreGame::evidence_len`] is
    /// void before anything is parsed, hashed or reserved.
    pub fn submit_bytes(&mut self, model: &Model, bytes: &[u8]) -> Result<Result<Outcome, Void>, RefereeFailure> {
        run_guarded(|| self.submit_bytes_unguarded(model, bytes))
    }

    /// [`ScoreGame::submit_bytes`] inside an entry point's guard.
    pub(crate) fn submit_bytes_unguarded(&mut self, model: &Model, bytes: &[u8]) -> Result<Outcome, Void> {
        if self.outcome.is_some() {
            return Err(Void::OutOfTurn);
        }
        let layout = self.evidence_layout().ok_or(Void::OutOfTurn)?;
        let want = layout.len(&self.cfg);
        if want != Some(bytes.len() as u64) {
            return Err(Void::Length { want: want.unwrap_or(u64::MAX), got: bytes.len() as u64 });
        }
        let evidence = moves::decode_evidence(&self.cfg, &layout, bytes).map_err(Void::Evidence)?;
        self.submit_unguarded(model, &evidence)
    }
}
