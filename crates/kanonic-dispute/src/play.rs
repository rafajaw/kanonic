//! **The game's honest parties** (spec §8.7): every move a challenger or a defender makes, built from a replay of the
//! posts' own tokens, so that no party needs code of its own to play.
//!
//! - **The challenger** replays the posts once ([`crate::posts::replay_posts_kept`]) and keeps, for the first trench
//!   it disagrees with, the state at its start and the digests of that trench and the one before. From those it opens
//!   the game ([`target_of`]) and makes every move ([`challenger_move`]): the point at the first difference; the token
//!   finish, when a wrong token's head inputs all come before that difference; and at the end the evidence.
//! - **A defender** answers each reveal from the trench's digests ([`defender_reveal`]), which the operator kept
//!   ([`TrenchDigests`]) or which anyone recomputes from a kept state at or before the trench's start
//!   ([`trench_from`]). A replay of a TRUE claim reproduces its digests, so anyone holding the model can defend it.
//! - **The evidence** ([`evidence`]) carries values. A party keeps none: it replays the trench from its start a second
//!   time and keeps only the vectors the awaited rule reads.

use crate::adjudicate::{evidence_for, evidence_for_token, head_inputs, needed_inputs, Evidence, OwnTrench};
use crate::descent::first_difference;
use crate::game::{At, Game, Phase, Target};
use crate::layout::{Node, Shape, TrenchDigests};
use crate::posts::{Diverged, PostStream, PostsDivergence};
use crate::trace::{step_traced_leaves, step_traced_values, TraceValues};
use kanonic_machine::model::Model;
use kanonic_machine::sites::Sites;
use kanonic_machine::state::{State, StateDims};
use kanonic_tree::rules::Digest;
use std::collections::HashSet;

/// A challenger's move.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Move {
    /// [`Game::point`].
    Point(usize),
    /// [`Game::point_token`].
    PointToken(u64),
    /// [`Game::submit`].
    Evidence(Evidence),
}

/// **An operator's own snapshot** of its run: the state after `pass` passes. The operator chooses where it keeps them,
/// independently of the request's K; nothing commits them and nothing authenticates them: a wrong one only makes its
/// own answers void ([`trench_from`]).
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub pass: u64,
    pub state: State,
}

impl Snapshot {
    /// `u64 pass ‖ the state's bytes (spec §8.2)`, little-endian: the operator's own file, with no protocol field.
    pub fn to_bytes(&self) -> Vec<u8> {
        Snapshot::bytes_of(self.pass, &self.state)
    }

    /// [`Snapshot::to_bytes`] from its parts, without cloning the state.
    pub fn bytes_of(pass: u64, state: &State) -> Vec<u8> {
        let mut b = pass.to_le_bytes().to_vec();
        b.extend_from_slice(&state.serialize());
        b
    }

    /// A snapshot from its bytes under `dims` (this model's state shape); `None` for bytes that do not parse.
    pub fn from_bytes(bytes: &[u8], dims: &StateDims) -> Option<Snapshot> {
        let pass = u64::from_le_bytes(bytes.get(..8)?.try_into().ok()?);
        let state = State::from_serialized(bytes.get(8..)?, dims).ok()?;
        Some(Snapshot { pass, state })
    }
}

/// What a party holds to play one trench: the state at its start, the previous trench's digests (the start state's,
/// with no trace, for trench 1) and the trench's own.
pub struct Held<'a> {
    pub start: &'a State,
    pub prev: &'a TrenchDigests,
    pub digests: &'a TrenchDigests,
}

/// Why a trench was not recomputed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlayError {
    /// The accepted posts hold no such trench.
    Trench,
    /// The kept state is past the trench's start.
    Late,
}

/// What a challenge opens at, from the replay's first divergence: the trench whose root differs, or the token whose
/// trench reproduces.
pub fn target_of(divergence: &PostsDivergence) -> Target {
    match *divergence {
        PostsDivergence::Ops { trench, .. } => Target::Trench(trench),
        PostsDivergence::Token { pass, .. } => Target::Token(pass),
    }
}

/// A party's own copy of a kept state, to step from: the empty state as it is, any other with its derived rows
/// rederived under this model's weights (a state read from its bytes holds none).
fn steppable(model: &Model, state: &State) -> State {
    if state.pos == 0 {
        state.clone()
    } else {
        crate::honest::own_pre_state(model, state)
    }
}

/// **Trench `j` by replay** from `state`, the party's state after `pass` request-local passes (the request's start at
/// 0, or a snapshot), at or before the trench's start: the state at the trench's start, and the trench's digests.
/// Nothing authenticates `state`: a wrong one only makes its own answers void.
pub fn trench_from(model: &Model, stream: &PostStream, pass: u64, state: &State, j: u64) -> Result<(State, TrenchDigests), PlayError> {
    let passes = stream.trench_passes(j).ok_or(PlayError::Trench)?;
    if pass > passes.start {
        return Err(PlayError::Late);
    }
    let tokens = stream.tokens();
    let mut st = steppable(model, state);
    let mut sites = Sites::new();
    let mut at_start = None;
    let mut traces = Vec::with_capacity((passes.end - passes.start) as usize);
    for p in pass..passes.end {
        if p == passes.start {
            at_start = Some(st.clone());
        }
        let (_, leaves) = step_traced_leaves(model, &mut st, tokens[p as usize], &mut sites);
        if p >= passes.start {
            traces.push(leaves);
        }
    }
    let mut digests = TrenchDigests::of_state(&st);
    digests.traces = traces;
    Ok((at_start.expect("a trench has at least one pass"), digests))
}

/// **A defender's answer** to the awaited reveal, from the trench's digests; `None` when no reveal is awaited or the
/// digests are not of this trench's shape.
pub fn defender_reveal(game: &Game, digests: &TrenchDigests) -> Option<Vec<Digest>> {
    let Phase::AwaitReveal { node } = game.phase() else { return None };
    digests.fits(game.shape()).then(|| game.shape().reveal(&digests.data(), node))
}

/// The pass of the trench a trace value belongs to.
fn pass_of(node: Node) -> Option<u64> {
    match node {
        Node::V0(q) | Node::Mid(q, _) | Node::Out(q, _) => Some(q),
        _ => None,
    }
}

/// The trench's trace values by a replay from its start, keeping only the vectors in `needed` (every other one left
/// empty): one entry per pass, up to the last pass an input belongs to.
fn values_of(model: &Model, start: &State, tokens: &[usize], first: u64, needed: &[Node]) -> Vec<TraceValues> {
    let Some(last) = needed.iter().filter_map(|&n| pass_of(n)).max() else { return Vec::new() };
    let want: HashSet<Node> = needed.iter().copied().collect();
    let mut st = steppable(model, start);
    let mut sites = Sites::new();
    (0..=last)
        .map(|q| {
            let (_, mut vs) = step_traced_values(model, &mut st, tokens[(first + q) as usize], &mut sites);
            for (s, v) in vs.out.iter_mut().enumerate() {
                if !want.contains(&Shape::out_node(q, s)) {
                    *v = Vec::new();
                }
            }
            for (l, v) in vs.mid.iter_mut().enumerate() {
                if !want.contains(&Node::Mid(q, l as u32)) {
                    *v = Vec::new();
                }
            }
            vs
        })
        .collect()
}

/// **The evidence the game awaits**, from what a party holds: the rule's inputs by a second replay of the trench from
/// its start, their paths from the party's digests and the game's transcript. `None` when no evidence is awaited or
/// the digests are not of this trench's shape.
pub fn evidence(game: &Game, model: &Model, held: &Held<'_>) -> Option<Evidence> {
    if !held.digests.fits(game.shape()) {
        return None;
    }
    let needed = awaited_inputs(game)?;
    let values = values_of(model, held.start, game.ctx().tokens, game.passes().start, &needed);
    evidence_from(game, held, &values)
}

/// The trace values the awaited evidence carries; `None` when no evidence is awaited.
pub(crate) fn awaited_inputs(game: &Game) -> Option<Vec<Node>> {
    let Phase::AwaitEvidence { at } = game.phase() else { return None };
    let shape = game.shape();
    Some(match at {
        At::Node(node) => needed_inputs(shape, shape.rule(node)?),
        At::Token(p) => head_inputs(shape, p - game.passes().start),
        // The score game has its own evidence builder (`ScoreGame::evidence_layout`); the token game never awaits one.
        At::Score(_) => return None,
    })
}

/// The awaited evidence from `held` and the trace values it reads (`values`, one entry per pass up to the last one an
/// input belongs to; the vectors outside [`awaited_inputs`] are not read).
pub(crate) fn evidence_from(game: &Game, held: &Held<'_>, values: &[TraceValues]) -> Option<Evidence> {
    let Phase::AwaitEvidence { at } = game.phase() else { return None };
    let shape = *game.shape();
    if !held.digests.fits(&shape) {
        return None;
    }
    let (ctx, first) = (game.ctx(), game.passes().start);
    let own = OwnTrench { data: held.digests.data(), values, start: held.start, prev: held.prev.data() };
    Some(match at {
        At::Node(node) => evidence_for(&ctx, &shape, &own, game.known(), node),
        At::Token(p) => evidence_for_token(&shape, &own, game.known(), p - first),
        At::Score(_) => return None,
    })
}

/// [`evidence`] as the bytes a party sends ([`crate::moves::encode_evidence`]).
pub fn evidence_bytes(game: &Game, model: &Model, held: &Held<'_>) -> Option<Vec<u8>> {
    crate::moves::encode_evidence(game.cfg(), &evidence(game, model, held)?)
}

/// The honest challenger's move at an awaited point, from its replay's divergence and its own digests of the trench.
pub(crate) fn point_move(game: &Game, branches: &[(Node, Digest)], divergence: &PostsDivergence, digests: &TrenchDigests) -> Option<Move> {
    let shape = game.shape();
    if !digests.fits(shape) {
        return None;
    }
    let i = first_difference(shape, branches, &digests.data())?;
    if let PostsDivergence::Ops { first_token: Some(p), .. } = *divergence {
        if game.passes().contains(&p) && head_inputs(shape, p - game.passes().start).iter().all(|&n| shape.precedes(n, branches[i].0)) {
            return Some(Move::PointToken(p));
        }
    }
    Some(Move::Point(i))
}

/// **The honest challenger's next move**, from its replay's first divergence (`own`); `None` when the game awaits no
/// move of the challenger's, or shows no difference (the challenge was not this replay's).
///
/// While a point is awaited it names the first branch that differs from its own. When its replay also found a
/// wrong token in this trench and every head input of that token's drawing pass comes BEFORE that node in tree order,
/// it finishes on the token instead: those inputs are then its own values, authenticated by the transcript.
pub fn challenger_move(game: &Game, model: &Model, own: &Diverged) -> Option<Move> {
    match game.phase() {
        Phase::AwaitPoint { branches } => point_move(game, &branches, &own.divergence, &own.digests),
        Phase::AwaitEvidence { .. } => evidence(game, model, &Held { start: &own.start, prev: &own.prev, digests: &own.digests }).map(Move::Evidence),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adjudicate::Invalid;
    use crate::game::{Outcome, Party, Refused, Void};
    use crate::honest::{load_model_rooted, tokens_rooted};
    use crate::by_layer::{self, Keep};
    use crate::harness::{piece_loader, run, Run, ScratchDir, N, PROMPT, TRUSTED};
    use crate::layout::{MAX_REVEAL, REVEAL_LEVELS};
    use crate::posts::{replay_posts_kept, trench_passes, TrenchPost};
    use crate::start_roots::AuthorizedStartRoots;
    use kanonic_machine::state::LayerState;

    /// The accepted stream of a run's posts.
    fn stream_of(model: &Model, r: &Run, posts: &[TrenchPost]) -> PostStream {
        let mut s = PostStream::new(r.request.clone(), model.cfg.eos_token_id, model.cfg.vocab_size as u64).expect("an admitted cadence");
        for p in posts {
            s.accept(p.clone()).unwrap_or_else(|e| panic!("post {}: {e:?}", p.index));
        }
        s
    }

    /// What the operator of run `r` keeps for trench `j`.
    fn kept(r: &Run, k: u64, j: u64) -> TrenchDigests {
        let passes = trench_passes(j, k, r.values.len() as u64);
        let mut d = TrenchDigests::of_state(&r.states[passes.end as usize]);
        d.traces = r.leaves[passes.start as usize + 1..=passes.end as usize].to_vec();
        d
    }

    fn shape_of(model: &Model, r: &Run, k: u64, j: u64) -> Shape {
        let passes = trench_passes(j, k, r.values.len() as u64);
        Shape { passes: passes.end - passes.start, layers: model.cfg.num_hidden_layers as u32, block: model.cfg.attn_res_block_size }
    }

    /// A 3-token prefix's state: a start with a nonzero position.
    fn prefix_state(model: &Model) -> State {
        let toks = tokens_rooted();
        let mut prefix = model.new_state();
        let mut sites = Sites::new();
        for &t in &toks[PROMPT..PROMPT + 3] {
            let _ = model.step(&mut prefix, t, &mut sites);
        }
        assert_eq!(prefix.pos, 3, "the premise: the prefix's counter");
        prefix
    }

    /// The referee's set for a run from `start`: the start authorized when it is not the empty state.
    fn authorized_for(r: &Run, start: &State) -> AuthorizedStartRoots {
        let mut a = AuthorizedStartRoots::new();
        if start.pos != 0 {
            a.add(r.request.start.root(), start.pos);
        }
        a
    }

    fn forge(d: &mut TrenchDigests, node: Node) {
        match node {
            Node::V0(q) => d.traces[q as usize].out[0][0] ^= 1,
            Node::Mid(q, l) => d.traces[q as usize].mid[l as usize][0] ^= 1,
            Node::Out(q, l) => d.traces[q as usize].out[l as usize + 1][0] ^= 1,
            Node::Pos => d.position += 1,
            Node::Layer(l) => d.layer_roots[l as usize][0] ^= 1,
            other => panic!("{other:?} is not a rule point"),
        }
    }

    fn what_of(node: Node) -> &'static str {
        match node {
            Node::Pos => "position",
            Node::Layer(_) => "state",
            _ => "output",
        }
    }

    /// The posts with trench `j`'s root replaced by the root of `d`: what an operator committing `d` posts.
    fn reposted(posts: &[TrenchPost], j: u64, shape: &Shape, d: &TrenchDigests) -> Vec<TrenchPost> {
        let mut p = posts.to_vec();
        p[(j - 1) as usize].ops_root = shape.digest(&d.data(), Node::Ops);
        p
    }

    /// A reveal sent as BYTES, of exactly the length the game derives.
    fn reveal_as_bytes(g: &mut Game, rev: &[Digest]) -> Result<(), Void> {
        let bytes = crate::moves::encode_reveal(rev);
        assert_eq!(Some(bytes.len()), g.reveal_len(), "a reveal's length is the game's derivation");
        g.reveal_bytes(&bytes)
    }

    /// A party's evidence sent as BYTES, after checking that the bytes ARE the evidence: their length is the game's
    /// derivation, they decode to it, and they encode back to themselves.
    fn submit_as_bytes(g: &mut Game, model: &Model, ev: &Evidence) -> Result<Result<Outcome, Void>, crate::adjudicate::RefereeFailure> {
        let bytes = crate::moves::encode_evidence(g.cfg(), ev).expect("a party's own evidence is canonical");
        assert_eq!(Some(bytes.len() as u64), g.evidence_len(), "the evidence's length is the game's derivation");
        let layout = g.evidence_layout().expect("evidence is awaited");
        let back = crate::moves::decode_evidence(g.cfg(), &layout, &bytes).expect("a party's own bytes parse");
        assert_eq!(&back, ev, "the bytes decode to the evidence");
        assert_eq!(crate::moves::encode_evidence(g.cfg(), &back), Some(bytes.clone()), "and encode back to themselves");
        g.submit_bytes(model, &bytes)
    }

    /// A whole game played by the library's own parties: the challenger from its replay of the stream's posts, a
    /// defender answering every reveal from `def`. The outcome, and the game as it ended.
    fn play_out(model: &Model, stream: &PostStream, authorized: &AuthorizedStartRoots, start: &State, def: &TrenchDigests) -> (Outcome, Game) {
        let (outcome, game, _) = play_recorded(model, stream, authorized, start, def);
        (outcome, game)
    }

    /// [`play_out`], with the game's transcript: its target and every move's bytes, in order. The layer-by-layer replay
    /// of the same posts finds the same divergence and makes every move of the challenger's too.
    fn play_recorded(model: &Model, stream: &PostStream, authorized: &AuthorizedStartRoots, start: &State, def: &TrenchDigests) -> (Outcome, Game, Vec<u8>) {
        use crate::transcript::{encode_point, encode_target, encode_token_finish};
        let own = replay_posts_kept(model, stream.request(), stream.posts(), start).expect("a replay").expect("the premise: the replay disagrees");
        let (load, dir) = (piece_loader(&model.cfg), ScratchDir::new());
        let (by_layer, found) = by_layer::replay_posts(&load, &model.cfg, &dir.0, Keep::Evidence, stream.request(), stream.posts(), start).expect("a layer-by-layer replay");
        assert_eq!(found.as_ref(), Some(&own.divergence), "the layer-by-layer replay finds the same divergence");
        let target = target_of(&own.divergence);
        let mut g = Game::open(stream, &TRUSTED, &model.cfg, authorized, target).expect("the challenge opens");
        assert_eq!((by_layer.digests_before(g.trench()), by_layer.digests(g.trench())), (own.prev.clone(), own.digests.clone()), "and the same digests of the trench and of the one before");
        let mut transcript = encode_target(target).to_vec();
        loop {
            match g.phase() {
                Phase::AwaitReveal { node } => {
                    assert_eq!(g.owes(), Some(Party::Defender));
                    let rev = defender_reveal(&g, def).expect("the defender's reveal");
                    assert!(rev.len() <= MAX_REVEAL, "a reveal of {node:?} carries {} digests", rev.len());
                    reveal_as_bytes(&mut g, &rev).unwrap_or_else(|e| panic!("the defender's reveal of {node:?}: {e:?}"));
                    transcript.extend_from_slice(&crate::moves::encode_reveal(&rev));
                }
                Phase::Ruled(o) => {
                    assert_eq!(g.owes(), None);
                    return (o, g, transcript);
                }
                _ => {
                    assert_eq!(g.owes(), Some(Party::Challenger));
                    let mv = challenger_move(&g, model, &own).expect("the challenger's move");
                    assert_eq!(by_layer.challenger_move(&g, &own.divergence).expect("this machine's files").as_ref(), Some(&mv), "the layer-by-layer replay makes the same move");
                    match mv {
                        Move::Point(i) => {
                            g.point(i).expect("a point");
                            transcript.extend_from_slice(&encode_point(i));
                        }
                        Move::PointToken(p) => {
                            g.point_token(p).expect("a token finish");
                            transcript.extend_from_slice(&encode_token_finish(p));
                        }
                        Move::Evidence(e) => {
                            transcript.extend_from_slice(&crate::moves::encode_evidence(g.cfg(), &e).expect("a party's own evidence is canonical"));
                            match submit_as_bytes(&mut g, model, &e) {
                                Ok(Ok(_)) => {}
                                other => panic!("the challenger's evidence at {:?}: {other:?}", g.phase()),
                            }
                        }
                    }
                }
            }
        }
    }

    /// An honest claim is never convicted. The replay finds nothing. A false challenger is refuted at EVERY rule
    /// point a descent can reach (every branch of every node is taken), and so is a false token challenge at every
    /// drawing pass, by evidence anyone builds from a replay.
    #[test]
    fn an_honest_claim_is_never_convicted() {
        let model = load_model_rooted();
        let load = piece_loader(&model.cfg);
        let prefix = prefix_state(&model);
        let (mut games, mut rule_points, mut token_games, mut undrawn) = (0usize, 0usize, 0usize, 0usize);
        // K = 1000 is a cadence longer than the reply: one trench of fewer than K passes.
        for (k, start, prompt) in [(1u64, model.new_state(), PROMPT), (3, model.new_state(), PROMPT), (4, model.new_state(), PROMPT), (1000, model.new_state(), PROMPT), (4, prefix.clone(), PROMPT), (4, model.new_state(), N)] {
            let r = run(&model, start.clone(), None, k, prompt, &|_, _| {});
            let posts = r.posts.clone();
            let stream = stream_of(&model, &r, &posts);
            let authorized = authorized_for(&r, &start);
            assert!(replay_posts_kept(&model, &r.request, &posts, &start).expect("a replay").is_none(), "K = {k}: nothing to dispute");
            let dir = ScratchDir::new();
            let (by_layer, found) = by_layer::replay_posts(&load, &model.cfg, &dir.0, Keep::Evidence, &r.request, &posts, &start).expect("a layer-by-layer replay");
            assert_eq!(found, None, "K = {k}: nothing to dispute, layer by layer");
            for post in &posts {
                let j = post.index;
                // The defender is anyone: it replays the posts from the request's start.
                let (at_start, digests) = trench_from(&model, &stream, 0, &start, j).expect("the trench");
                let prev = if j == 1 { TrenchDigests::of_state(&at_start) } else { trench_from(&model, &stream, 0, &start, j - 1).expect("the previous trench").1 };
                assert_eq!((by_layer.digests_before(j), by_layer.digests(j)), (prev.clone(), digests.clone()), "K = {k}, trench {j}: the digests, layer by layer");
                let held = Held { start: &at_start, prev: &prev, digests: &digests };
                let mut open = vec![Game::open(&stream, &TRUSTED, &model.cfg, &authorized, Target::Trench(j)).expect("a challenge opens")];
                rule_points += open[0].shape().nodes().into_iter().filter(|&n| open[0].shape().rule(n).is_some()).count();
                while let Some(mut g) = open.pop() {
                    match g.phase() {
                        Phase::AwaitReveal { .. } => {
                            let rev = defender_reveal(&g, &digests).expect("a reveal");
                            reveal_as_bytes(&mut g, &rev).expect("an honest reveal authenticates");
                            open.push(g);
                        }
                        Phase::AwaitPoint { branches } => {
                            for i in 0..branches.len() {
                                let mut h = g.clone();
                                h.point(i).expect("a branch");
                                open.push(h);
                            }
                        }
                        Phase::AwaitEvidence { at } => {
                            let ev = evidence(&g, &model, &held).expect("the defender's evidence");
                            assert_eq!(by_layer.evidence(&g, &prev, &digests).expect("this machine's files").as_ref(), Some(&ev), "K = {k}, trench {j}: the evidence at {at:?}, layer by layer");
                            assert_eq!(submit_as_bytes(&mut g, &model, &ev), Ok(Ok(Outcome::Refuted { trench: j, at })), "K = {k}, start {}, trench {j}: {at:?}", start.pos);
                            games += 1;
                        }
                        Phase::Ruled(_) => unreachable!("a ruled game is not played on"),
                    }
                }
                for p in stream.trench_passes(j).expect("an accepted trench") {
                    match Game::open(&stream, &TRUSTED, &model.cfg, &authorized, Target::Token(p)) {
                        Ok(mut g) => {
                            assert_eq!(g.reveals(), 0);
                            let ev = evidence(&g, &model, &held).expect("the defender's evidence");
                            assert_eq!(by_layer.evidence(&g, &prev, &digests).expect("this machine's files").as_ref(), Some(&ev), "K = {k}: the token evidence at pass {p}, layer by layer");
                            assert_eq!(submit_as_bytes(&mut g, &model, &ev), Ok(Ok(Outcome::Refuted { trench: j, at: At::Token(p) })), "K = {k}, start {}: the token drawn at pass {p}", start.pos);
                            token_games += 1;
                        }
                        Err(e) => {
                            assert_eq!(e, Refused::Target(Target::Token(p)), "K = {k}: pass {p} draws no token");
                            assert!(p + 1 < prompt as u64 || p + 1 == N as u64, "K = {k}: only a prompt pass before the last, or the last pass, draws nothing (pass {p})");
                            undrawn += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(games, rule_points, "every rule point of every trench was reached and ruled");
        assert!(rule_points >= 500 && token_games >= 16 && undrawn >= 8, "the premise: {rule_points} rule points, {token_games} token games, {undrawn} passes without a token");
        eprintln!("{games} false challenges (every rule point) and {token_games} false token challenges refuted; {undrawn} passes draw no token");
    }

    /// **A referee whose model has a seed hook armed does not rule** (the hooks are public fields of the one
    /// build). A forced challenge of an honest trench is played to its rule point; unarmed, the referee refutes it (the
    /// control); with a hook armed on the REFEREE's model, the submission returns `RefereeFailure::Unavailable` naming the
    /// hook (the referee could not rule), and the game is where it was: no ruling, neither the seeded one nor any other.
    #[test]
    fn a_referee_with_a_seed_hook_armed_does_not_rule() {
        use kanonic_machine::model::{StateReadFault, WeightFault};
        let model = load_model_rooted();
        let start = model.new_state();
        let r = run(&model, start.clone(), None, 4, PROMPT, &|_, _| {});
        let stream = stream_of(&model, &r, &r.posts);
        let authorized = authorized_for(&r, &start);
        let (at_start, digests) = trench_from(&model, &stream, 0, &start, 1).expect("the trench");
        let prev = TrenchDigests::of_state(&at_start);
        let held = Held { start: &at_start, prev: &prev, digests: &digests };
        let mut g = Game::open(&stream, &TRUSTED, &model.cfg, &authorized, Target::Trench(1)).expect("a challenge opens");
        let at = loop {
            match g.phase() {
                Phase::AwaitReveal { .. } => {
                    let rev = defender_reveal(&g, &digests).expect("a reveal");
                    reveal_as_bytes(&mut g, &rev).expect("an honest reveal authenticates");
                }
                Phase::AwaitPoint { .. } => g.point(0).expect("the first branch"),
                Phase::AwaitEvidence { at } => break at,
                Phase::Ruled(o) => panic!("the premise: no ruling before the evidence, got {o:?}"),
            }
        };
        let ev = evidence(&g, &model, &held).expect("the defender's evidence");
        let mut control = g.clone();
        assert_eq!(submit_as_bytes(&mut control, &model, &ev), Ok(Ok(Outcome::Refuted { trench: 1, at })), "the control: unarmed, the referee rules");
        let kda = (0..model.cfg.num_hidden_layers).find(|&l| model.cfg.layer_kind(l) == kanonic_load::config::LayerKind::Kda).expect("a KDA layer");
        let arms: [(&str, &dyn Fn()); 2] = [
            ("fault", &|| *model.fault.borrow_mut() = Some(WeightFault { tensor: "model.layers.0.mlp.down_proj.weight".into(), row: 3, col: 5, delta: 900 })),
            ("state_read_fault", &|| *model.state_read_fault.borrow_mut() = Some(StateReadFault { layer: kda, proj: 1, pos: 0, index: 0, delta: 64 })),
        ];
        for (name, arm) in arms {
            arm();
            assert_eq!(model.armed_fault_hooks(), vec![name], "the premise: exactly {name} armed");
            let mut armed = g.clone();
            let got = submit_as_bytes(&mut armed, &model, &ev);
            *model.fault.borrow_mut() = None;
            *model.state_read_fault.borrow_mut() = None;
            match got {
                Err(crate::adjudicate::RefereeFailure::Unavailable(m)) => assert!(m.contains(name), "{name} armed: the refusal names the hook: {m}"),
                other => panic!("{name} armed: {other:?}; owed Unavailable (the referee must not rule at all)"),
            }
            assert_eq!(armed.phase(), Phase::AwaitEvidence { at }, "{name} armed: the game is where it was");
        }
        assert!(model.armed_fault_hooks().is_empty(), "every hook disarmed after the test");
    }

    /// **A bug in the rule's run is the referee's failure, and the game waits** (`RefereeFailure::Unexpected`, the CLI's
    /// exit 6). A bug is seeded inside every rule's run (`crate::adjudicate::seeded`): the evidence at a false challenge
    /// of an honest trench, and at a forged claim's first difference, each returns `Unexpected`, no ruling and no void,
    /// and the game's phase and owing party are unchanged. The bug removed, the SAME bytes to the SAME game rule:
    /// Refuted, and Fraud.
    #[test]
    fn a_bug_in_the_rule_is_the_referees_failure_and_the_game_waits() {
        use crate::adjudicate::{seeded, RefereeFailure};
        let model = load_model_rooted();
        let start = model.new_state();
        let k = 4;
        let r = run(&model, start.clone(), None, k, PROMPT, &|_, _| {});
        let authorized = authorized_for(&r, &start);
        // A false challenge of an honest trench: the first branch of every node.
        let honest = stream_of(&model, &r, &r.posts);
        let (at_start, digests) = trench_from(&model, &honest, 0, &start, 1).expect("the trench");
        let prev = TrenchDigests::of_state(&at_start);
        let held = Held { start: &at_start, prev: &prev, digests: &digests };
        let mut refuted = Game::open(&honest, &TRUSTED, &model.cfg, &authorized, Target::Trench(1)).expect("a challenge opens");
        while !matches!(refuted.phase(), Phase::AwaitEvidence { .. }) {
            match refuted.phase() {
                Phase::AwaitReveal { .. } => {
                    let rev = defender_reveal(&refuted, &digests).expect("a reveal");
                    reveal_as_bytes(&mut refuted, &rev).expect("an honest reveal authenticates");
                }
                Phase::AwaitPoint { .. } => refuted.point(0).expect("the first branch"),
                p => panic!("the premise: no ruling before the evidence: {p:?}"),
            }
        }
        let refuted_ev = evidence(&refuted, &model, &held).expect("the defender's evidence");
        // A forged mid digest at trench 2: the honest challenger's play to its first difference.
        let kda = (0..model.cfg.num_hidden_layers as u32).find(|&l| model.cfg.layer_kind(l as usize) == kanonic_load::config::LayerKind::Kda).expect("a KDA layer");
        let mut def = kept(&r, k, 2);
        forge(&mut def, Node::Mid(1, kda));
        let forged = stream_of(&model, &r, &reposted(&r.posts, 2, &shape_of(&model, &r, k, 2), &def));
        let own = replay_posts_kept(&model, forged.request(), forged.posts(), &start).expect("a replay").expect("the premise: the replay disagrees");
        let mut fraud = Game::open(&forged, &TRUSTED, &model.cfg, &authorized, target_of(&own.divergence)).expect("the challenge opens");
        let fraud_ev = loop {
            match fraud.phase() {
                Phase::AwaitReveal { .. } => {
                    let rev = defender_reveal(&fraud, &def).expect("the defender's reveal");
                    reveal_as_bytes(&mut fraud, &rev).expect("the defender's reveal authenticates");
                }
                Phase::Ruled(o) => panic!("the premise: no ruling before the evidence: {o:?}"),
                _ => match challenger_move(&fraud, &model, &own).expect("the challenger's move") {
                    Move::Point(i) => fraud.point(i).expect("a point"),
                    Move::PointToken(p) => fraud.point_token(p).expect("a token finish"),
                    Move::Evidence(e) => break e,
                },
            }
        };
        for (what, g, ev, fraud_owed) in [("a false challenge", &mut refuted, &refuted_ev, false), ("a forged claim's first difference", &mut fraud, &fraud_ev, true)] {
            let (phase, owes) = (g.phase(), g.owes());
            assert!(matches!(phase, Phase::AwaitEvidence { .. }) && owes == Some(Party::Challenger), "{what}: the premise: the evidence is owed");
            seeded::PANIC.set(true);
            let got = submit_as_bytes(g, &model, ev);
            seeded::PANIC.set(false);
            match got {
                Err(RefereeFailure::Unexpected(m)) => assert!(m.contains("a seeded bug"), "{what}: the failure's hint: {m}"),
                other => panic!("{what}: {other:?}; owed Unexpected"),
            }
            assert_eq!((g.phase(), g.owes()), (phase, owes), "{what}: the game waits where it was");
            match submit_as_bytes(g, &model, ev) {
                Ok(Ok(Outcome::Fraud { .. })) if fraud_owed => {}
                Ok(Ok(Outcome::Refuted { .. })) if !fraud_owed => {}
                other => panic!("{what}: the bug removed, the same evidence: {other:?}"),
            }
        }
    }

    /// Every fault is convicted by the library's own play, at its own place, in exactly ⌈depth / 4⌉ reveals.
    #[test]
    fn every_fault_is_convicted_by_the_librarys_own_play() {
        let model = load_model_rooted();
        let top = model.cfg.num_hidden_layers as u32 - 1;
        let none = AuthorizedStartRoots::new();
        let mut convicted = 0usize;
        // One forged digest, at the edges: the first and the last pass of the first, a middle and the last trench (K = 2:
        // three trenches; K = 4: a short last trench), layer 0 and the last layer, the end position and two layer roots.
        for k in [2u64, 4] {
            let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
            let posts = r.posts.clone();
            assert_eq!(posts.len() as u64, (N as u64).div_ceil(k), "the premise: the trenches of {N} passes at K = {k}");
            for post in &posts {
                let j = post.index;
                let shape = shape_of(&model, &r, k, j);
                let last = shape.passes - 1;
                let mut nodes = vec![Node::Pos, Node::Layer(0), Node::Layer(top)];
                for q in [0, last] {
                    nodes.extend([Node::V0(q), Node::Mid(q, 0), Node::Mid(q, top), Node::Out(q, 0), Node::Out(q, top)]);
                }
                nodes.sort();
                nodes.dedup();
                for node in nodes {
                    let mut def = kept(&r, k, j);
                    forge(&mut def, node);
                    let stream = stream_of(&model, &r, &reposted(&posts, j, &shape, &def));
                    let (outcome, g) = play_out(&model, &stream, &none, &model.new_state(), &def);
                    assert_eq!(outcome, Outcome::Fraud { trench: j, at: At::Node(node), what: what_of(node) }, "K = {k}, trench {j}: a forged {node:?}");
                    let depth = shape.chain(node).len() as u32 - 1;
                    assert_eq!(g.reveals(), depth.div_ceil(REVEAL_LEVELS), "K = {k}, trench {j}: {node:?} at depth {depth}");
                    convicted += 1;
                }
            }
        }
        // An incomplete stream: two of three posts accepted, the reply not ended. A dispute does not wait for its end.
        {
            let k = 2u64;
            let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
            let posts = r.posts.clone();
            let shape = shape_of(&model, &r, k, 2);
            let node = Node::Mid(1, top);
            let mut def = kept(&r, k, 2);
            forge(&mut def, node);
            let stream = stream_of(&model, &r, &reposted(&posts, 2, &shape, &def)[..2]);
            assert!(!stream.is_complete() && stream.passes().is_none(), "the premise: the reply has not ended in the accepted posts");
            let (outcome, _) = play_out(&model, &stream, &none, &model.new_state(), &def);
            assert_eq!(outcome, Outcome::Fraud { trench: 2, at: At::Node(node), what: "output" }, "an incomplete stream: a forged {node:?} in trench 2");
            convicted += 1;
        }
        let k = 4u64;
        let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
        let tokens = r.tokens.clone();
        // A hidden-state fault: the operator's real state of layer 1 changed at one position, its run going on from it.
        let hidden = |start: &State, tokens: &[usize], at: usize| {
            run(&model, start.clone(), Some(tokens), k, PROMPT, &|t, st: &mut State| {
                if t == at {
                    let LayerState::Kda(kd) = &mut st.layers[1] else { panic!("layer 1 is KDA in the fixture") };
                    kd.s_mut()[0] = kd.s()[0].wrapping_add(1 << 12);
                }
            })
        };
        for (at, want, what) in [(2usize, Node::Mid(2, 1), "output"), (4, Node::Layer(1), "state")] {
            let f = hidden(&model.new_state(), &tokens, at);
            let stream = stream_of(&model, &f, &f.posts.clone());
            let (outcome, _) = play_out(&model, &stream, &none, &model.new_state(), &kept(&f, k, 1));
            assert_eq!(outcome, Outcome::Fraud { trench: 1, at: At::Node(want), what }, "a hidden-state fault at position {at}");
            convicted += 1;
        }
        // A substituted token, the operator computing on from it: the trench's root agrees, so the token is disputed
        // directly, with no reveal. Mid-trench (drawn at pass 2) and at a trench's LAST pass (drawn at pass 3).
        let substituted = |start: &State, tokens: &[usize], at: usize| {
            let mut forced = tokens.to_vec();
            forced[at] = (forced[at] + 1) % 1000;
            run(&model, start.clone(), Some(&forced), k, PROMPT, &|_, _| {})
        };
        for at in [PROMPT + 1, 4] {
            let f = substituted(&model.new_state(), &tokens, at);
            let stream = stream_of(&model, &f, &f.posts.clone());
            let (outcome, g) = play_out(&model, &stream, &none, &model.new_state(), &kept(&f, k, 1));
            assert_eq!(outcome, Outcome::Fraud { trench: 1, at: At::Token(at as u64 - 1), what: "token" }, "the substituted token {at}");
            assert_eq!(g.reveals(), 0, "the substituted token {at}: no reveal");
            convicted += 1;
        }
        // A substituted token (drawn at pass 2) AND a forged trace value in the same trench. With the forgery AFTER the
        // token's pass the challenger finishes on the token from the transcript; with it before, or inside the drawing
        // pass, the tree value comes first.
        let f = substituted(&model.new_state(), &tokens, PROMPT + 1);
        let fposts = f.posts.clone();
        let shape = shape_of(&model, &f, k, 1);
        for (forged, want, what) in [
            (Node::Mid(3, 0), At::Token(2), "token"),
            (Node::Mid(1, 0), At::Node(Node::Mid(1, 0)), "output"),
            (Node::Mid(2, 0), At::Node(Node::Mid(2, 0)), "output"),
        ] {
            let mut def = kept(&f, k, 1);
            forge(&mut def, forged);
            let stream = stream_of(&model, &f, &reposted(&fposts, 1, &shape, &def));
            let own = replay_posts_kept(&model, stream.request(), stream.posts(), &model.new_state()).expect("a replay").expect("a divergence");
            assert_eq!(own.divergence, PostsDivergence::Ops { trench: 1, first_token: Some(2) }, "the premise: the root differs and the token drawn at pass 2 too");
            let (outcome, g) = play_out(&model, &stream, &none, &model.new_state(), &def);
            assert_eq!(outcome, Outcome::Fraud { trench: 1, at: want, what }, "a substituted token and a forged {forged:?}");
            if what == "token" {
                assert!(g.reveals() >= 1, "the token finish used the transcript");
            }
            convicted += 1;
        }
        // From a 3-token prefix (a nonzero start position): a forged mid at trench 2's first pass, which reads the
        // previous trench's end state; a forged end position; a hidden-state fault; a substituted token.
        let prefix = prefix_state(&model);
        let rp = run(&model, prefix.clone(), None, k, PROMPT, &|_, _| {});
        let authorized = authorized_for(&rp, &prefix);
        let pposts = rp.posts.clone();
        for (j, node) in [(2u64, Node::Mid(0, 1)), (1, Node::Pos), (2, Node::Pos)] {
            let shape = shape_of(&model, &rp, k, j);
            let mut def = kept(&rp, k, j);
            forge(&mut def, node);
            let stream = stream_of(&model, &rp, &reposted(&pposts, j, &shape, &def));
            let (outcome, _) = play_out(&model, &stream, &authorized, &prefix, &def);
            assert_eq!(outcome, Outcome::Fraud { trench: j, at: At::Node(node), what: what_of(node) }, "from the prefix, trench {j}: a forged {node:?}");
            convicted += 1;
        }
        let ptokens = rp.tokens.clone();
        let f = hidden(&prefix, &ptokens, 2);
        let stream = stream_of(&model, &f, &f.posts.clone());
        let (outcome, _) = play_out(&model, &stream, &authorized, &prefix, &kept(&f, k, 1));
        assert_eq!(outcome, Outcome::Fraud { trench: 1, at: At::Node(Node::Mid(2, 1)), what: "output" }, "from the prefix: a hidden-state fault");
        let f = substituted(&prefix, &ptokens, PROMPT + 1);
        let stream = stream_of(&model, &f, &f.posts.clone());
        let (outcome, _) = play_out(&model, &stream, &authorized, &prefix, &kept(&f, k, 1));
        assert_eq!(outcome, Outcome::Fraud { trench: 1, at: At::Token(PROMPT as u64), what: "token" }, "from the prefix: a substituted token");
        convicted += 2;
        eprintln!("{convicted} faults convicted by the library's own play, each at its own place");
    }

    /// The seed-kind runs' prompt: passes 0 … 4 consume input tokens, so every seed below first shows in a trench of
    /// prompt passes and no premise rides on the sampled tokens, which move with the spec root.
    const SEEDED_PROMPT: usize = 5;

    /// Every seed hook of the machine, cleared.
    fn disarm(m: &Model) {
        *m.fault.borrow_mut() = None;
        *m.sel_fault.borrow_mut() = None;
        *m.af1_fault.borrow_mut() = None;
        *m.kda_fault.borrow_mut() = None;
        *m.state_read_fault.borrow_mut() = None;
        *m.mxfp4_align_fault.borrow_mut() = None;
        *m.attn_set_fault.borrow_mut() = None;
        *m.dsa_select_fault.borrow_mut() = None;
        *m.weight_row_fault.borrow_mut() = None;
    }

    /// The first trench whose post differs between two runs of one request (0: none).
    fn first_moved_trench(faulted: &Run, honest: &Run) -> u64 {
        let (f, h) = (faulted.posts.clone(), honest.posts.clone());
        (0..f.len()).find(|&i| f[i] != h[i]).map_or(0, |i| i as u64 + 1)
    }

    /// One run at `honest`'s prompt and cadence with the hook `arm` sets (the honest tokens forced), every hook cleared
    /// after it: the run, its first moved trench (0: none) and the machine's own witness that the seed changed a value.
    fn hooked(model: &Model, honest: &Run, arm: &dyn Fn(&Model)) -> (Run, u64, kanonic_machine::model::FaultEffect) {
        arm(model);
        model.reset_fault_effect();
        let prompt = honest.request.input_tokens.len();
        let r = run(model, model.new_state(), Some(&honest.tokens.clone()), honest.request.state_commit_interval, prompt, &|_, _| {});
        let effect = model.fault_effect();
        disarm(model);
        let moved = first_moved_trench(&r, honest);
        (r, moved, effect)
    }

    /// Every seed kind the machine keeps a hook for, the discrete selections among them: each is run by the
    /// operator and convicted by the library's own play, in the first moved trench (one of prompt passes), at the half
    /// of the layer its hook names.
    #[test]
    fn every_seed_kind_is_convicted_by_the_librarys_own_play() {
        use kanonic_load::config::LayerKind;
        use kanonic_machine::model::{Af1Fault, AttnSetFault, DsaSelectFault, FaultEffect, KdaFault, KdaFaultStage, Mxfp4AlignFault, SelFault, StateReadFault, WeightFault};
        #[derive(Clone, Copy, Debug)]
        enum Half {
            Attn(usize),
            Ffn(usize),
        }
        struct Case<'a> {
            what: String,
            faulted: Run,
            moved: u64,
            model: &'a Model,
            half: Half,
            kind: &'static str,
        }
        fn case<'a>(what: &str, h: (Run, u64, FaultEffect), model: &'a Model, half: Half, kind: &'static str) -> Case<'a> {
            assert!(h.2.is_effective(), "{what}: the seed must change a value: {:?}", h.2);
            Case { what: what.to_string(), faulted: h.0, moved: h.1, model, half, kind }
        }
        let model = load_model_rooted();
        let dsa = crate::honest::load_model_dsa_rooted(Some(2));
        let layers = model.cfg.num_hidden_layers;
        let noop = |_: usize, _: &mut State| {};
        let honest = run(&model, model.new_state(), None, 1, SEEDED_PROMPT, &noop);
        let honest4 = run(&model, model.new_state(), None, 4, SEEDED_PROMPT, &noop);
        let honest_d = run(&dsa, dsa.new_state(), None, 1, SEEDED_PROMPT, &noop);
        let honest_d4 = run(&dsa, dsa.new_state(), None, 4, SEEDED_PROMPT, &noop);
        let kda = (0..layers).find(|&l| model.cfg.layer_kind(l) == LayerKind::Kda).expect("a KDA layer");
        let mla = (0..layers).find(|&l| model.cfg.layer_kind(l) == LayerKind::Mla).expect("an MLA layer");
        let m = (0..layers).find(|&l| model.cfg.is_moe(l)).expect("a MoE layer");
        let l = (0..layers).find(|&l| dsa.cfg.is_dsa(l)).expect("a DSA layer");
        let attn = |l: usize| format!("model.layers.{l}.self_attn.");
        // The router's selection at pass 0, layer m, from the boundary capture.
        *model.bnd.borrow_mut() = Some(Vec::new());
        let mut st = model.new_state();
        let _ = crate::trace::step_traced(&model, &mut st, honest.tokens.clone()[0], &mut Sites::new());
        let bnd = model.bnd.borrow_mut().take().expect("the capture");
        let sel0: Vec<usize> = bnd
            .iter()
            .find(|b| b.label == format!("l{m}.B4_moe_r_sel"))
            .expect("the router's selection at pass 0")
            .vals
            .iter()
            .map(|&v| v as usize)
            .collect();
        let expert = (0..model.cfg.num_experts).find(|e| !sel0.contains(e)).expect("an unselected expert");
        // The DSA selection at pass 2, layer l: the state after pass 2 keeps it.
        let LayerState::Mla(ms) = &honest_d.states[3].layers[l] else { panic!("layer {l} is MLA") };
        let sel2 = ms.sel.clone();
        assert!(sel2.len() == 2 && ms.c_kv.len() == 3, "the premise: top-k 2 of 3 rows at pass 2, {sel2:?}");
        let add = (0..3).find(|p| !sel2.contains(p)).expect("an unselected row");
        let drop = sel2[0];
        let in_prompt = |moved: u64, k: u64| moved >= 1 && moved * k <= SEEDED_PROMPT as u64;

        let mut cases: Vec<Case> = Vec::new();
        cases.push(case("the MoE selection", hooked(&model, &honest, &|md| *md.sel_fault.borrow_mut() = Some(SelFault { layer: m, rank: 0, expert })), &model, Half::Ffn(m), "output"));
        // The q store feeds the q conv window, which is state, and may move it before any mid.
        cases.push(case("an AF1 store, KDA q_proj", hooked(&model, &honest, &|md| *md.af1_fault.borrow_mut() = Some(Af1Fault { tensor: format!("{}q_proj.weight", attn(kda)), index: 0, delta: 1, e_shift: 0 })), &model, Half::Attn(kda), ""));
        cases.push(case("an AF1 store, KDA o_proj", hooked(&model, &honest, &|md| *md.af1_fault.borrow_mut() = Some(Af1Fault { tensor: format!("{}o_proj.weight", attn(kda)), index: 0, delta: 1, e_shift: 0 })), &model, Half::Attn(kda), "output"));
        cases.push(case("a KDA key dot", hooked(&model, &honest, &|md| *md.kda_fault.borrow_mut() = Some(KdaFault { layer: kda, index: 0, delta: 64, stage: KdaFaultStage::Sk })), &model, Half::Attn(kda), ""));
        cases.push(case("a stale conv window read", hooked(&model, &honest, &|md| *md.state_read_fault.borrow_mut() = Some(StateReadFault { layer: kda, proj: 1, pos: 2, index: 0, delta: 64 })), &model, Half::Attn(kda), ""));
        let mx = sel0
            .iter()
            .flat_map(|&e| [23, 16, 8, 4, 0, -8, -16].into_iter().map(move |d| (e, d)))
            .find_map(|(e, dmax)| {
                let tensor = format!("model.layers.{m}.block_sparse_moe.experts.{e}.w2.weight");
                let h = hooked(&model, &honest, &|md| *md.mxfp4_align_fault.borrow_mut() = Some(Mxfp4AlignFault { tensor: tensor.clone(), row: 0, dmax }));
                (h.2.is_effective() && in_prompt(h.1, 1)).then_some((e, dmax, h))
            })
            .expect("an MXFP4 alignment placement that moves a post in the prompt passes");
        eprintln!("seeds: the MXFP4 alignment placement is expert {}, Δmax {}", mx.0, mx.1);
        cases.push(case("an MXFP4 alignment", mx.2, &model, Half::Ffn(m), "output"));
        cases.push(case("the dense FFN", hooked(&model, &honest, &|md| *md.fault.borrow_mut() = Some(WeightFault { tensor: "model.layers.0.mlp.down_proj.weight".into(), row: 3, col: 5, delta: 900 })), &model, Half::Ffn(0), "output"));
        // A forged cache row at a trench's end: a canonical row (row 0's) put in row 1's place, at position 4 (K = 4).
        let forged = |model: &Model, honest4: &Run, layer: usize, idx: bool| {
            let r = run(model, model.new_state(), Some(&honest4.tokens.clone()), 4, SEEDED_PROMPT, &|t, st: &mut State| {
                if t == 4 {
                    let LayerState::Mla(ms) = &mut st.layers[layer] else { panic!("layer {layer} is MLA") };
                    if idx {
                        ms.idx_k[1] = ms.idx_k[0].clone();
                    } else {
                        ms.c_kv[1] = ms.c_kv[0].clone();
                    }
                }
            });
            let moved = first_moved_trench(&r, honest4);
            (r, moved)
        };
        let (r8, m8) = forged(&model, &honest4, mla, false);
        cases.push(Case { what: "an MLA cache row at a trench's end".into(), faulted: r8, moved: m8, model: &model, half: Half::Attn(mla), kind: "state" });
        let (r9, m9) = forged(&dsa, &honest_d4, l, true);
        cases.push(Case { what: "a DSA key at a trench's end".into(), faulted: r9, moved: m9, model: &dsa, half: Half::Attn(l), kind: "state" });
        cases.push(case("the DSA attention set", hooked(&dsa, &honest_d, &|md| *md.attn_set_fault.borrow_mut() = Some(AttnSetFault { layer: l, drop, add })), &dsa, Half::Attn(l), "output"));
        cases.push(case("the DSA score", hooked(&dsa, &honest_d, &|md| *md.dsa_select_fault.borrow_mut() = Some(DsaSelectFault::Score { layer: l, pos: add, delta: 1 << 40 })), &dsa, Half::Attn(l), "output"));
        cases.push(case("the DSA pick", hooked(&dsa, &honest_d, &|md| *md.dsa_select_fault.borrow_mut() = Some(DsaSelectFault::Swap { layer: l, drop, add })), &dsa, Half::Attn(l), "output"));
        // A forced threshold can select fewer than k rows, so it can move a post before the cache exceeds k.
        let tau = (1..=3usize)
            .find_map(|rank| {
                let h = hooked(&dsa, &honest_d, &|md| *md.dsa_select_fault.borrow_mut() = Some(DsaSelectFault::Tau { layer: l, rank }));
                (h.2.is_effective() && in_prompt(h.1, 1)).then_some((rank, h))
            })
            .expect("a DSA threshold rank that moves a post in the prompt passes");
        eprintln!("seeds: the DSA threshold placement is rank {}, first moved trench {}", tau.0, tau.1 .1);
        cases.push(case("the DSA threshold", tau.1, &dsa, Half::Attn(l), "output"));

        let none = AuthorizedStartRoots::new();
        let mut failures = Vec::new();
        for c in &cases {
            let k = c.faulted.request.state_commit_interval;
            if !in_prompt(c.moved, k) {
                failures.push(format!("{}: first moved trench {} at K = {k} is not within the {SEEDED_PROMPT} prompt passes", c.what, c.moved));
                continue;
            }
            let stream = stream_of(c.model, &c.faulted, &c.faulted.posts);
            let (outcome, _) = play_out(c.model, &stream, &none, &c.model.new_state(), &kept(&c.faulted, k, c.moved));
            let ok = match outcome {
                Outcome::Fraud { trench, at: At::Node(node), what } => {
                    trench == c.moved
                        && (c.kind.is_empty() || what == c.kind)
                        && match (c.half, node) {
                            (Half::Attn(want), Node::Mid(_, x)) | (Half::Attn(want), Node::Layer(x)) | (Half::Ffn(want), Node::Out(_, x)) => x as usize == want,
                            _ => false,
                        }
                }
                _ => false,
            };
            if ok {
                eprintln!("seed, {}: {outcome:?}", c.what);
            } else {
                failures.push(format!("{}: {outcome:?}, registered {:?} ({}) in trench {}", c.what, c.half, if c.kind.is_empty() { "any" } else { c.kind }, c.moved));
            }
        }
        assert!(failures.is_empty(), "{} of {} cases:\n{}", failures.len(), cases.len(), failures.join("\n"));
        eprintln!("{} seed kinds convicted by the library's own play, each in a trench of prompt passes", cases.len());
    }

    /// The moves' rules. A refused or void move changes nothing.
    #[test]
    fn refused_and_void_moves_change_nothing() {
        let model = load_model_rooted();
        let k = 4u64;
        let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
        let posts = r.posts.clone();
        let stream = stream_of(&model, &r, &posts);
        let none = AuthorizedStartRoots::new();
        let open = |t: Target| Game::open(&stream, &TRUSTED, &model.cfg, &none, t);
        // Targets the accepted posts do not hold.
        for t in [Target::Trench(0), Target::Trench(posts.len() as u64 + 1), Target::Trench(u64::MAX), Target::Token(0), Target::Token(N as u64 - 1), Target::Token(N as u64), Target::Token(u64::MAX)] {
            assert_eq!(open(t).err(), Some(Refused::Target(t)), "{t:?}");
        }
        assert_eq!(Game::open(&stream, &[7; 32], &model.cfg, &none, Target::Trench(1)).err(), Some(Refused::Request(crate::request::RequestError::ModelRoot)), "another model root");
        // A start that is neither empty nor authorized.
        let prefix = prefix_state(&model);
        let rp = run(&model, prefix.clone(), None, k, PROMPT, &|_, _| {});
        let pstream = stream_of(&model, &rp, &rp.posts.clone());
        assert_eq!(Game::open(&pstream, &TRUSTED, &model.cfg, &none, Target::Trench(1)).err(), Some(Refused::Request(crate::request::RequestError::StartRoot)), "a start not authorized");
        // The moves, each out of its turn.
        let digests = kept(&r, k, 1);
        let held = Held { start: &r.states[0], prev: &TrenchDigests::of_state(&r.states[0]), digests: &digests };
        let mut g = open(Target::Trench(1)).expect("open");
        let before = g.phase();
        assert_eq!(g.point(0), Err(Refused::OutOfTurn), "a point while a reveal is awaited");
        assert_eq!(g.point_token(PROMPT as u64), Err(Refused::OutOfTurn), "a token finish while a reveal is awaited");
        assert_eq!(g.submit(&model, &Evidence { inputs: Vec::new(), pre: None }), Ok(Err(Void::OutOfTurn)), "evidence before a rule point");
        let rev = defender_reveal(&g, &digests).expect("a reveal");
        let mut bad = rev.clone();
        bad[0][0] ^= 1;
        assert_eq!(g.reveal(&bad), Err(Void::Reveal), "a reveal with one digest changed");
        assert_eq!(g.reveal(&rev[..rev.len() - 1]), Err(Void::Reveal), "a short reveal");
        assert_eq!(g.phase(), before, "nothing moved");
        g.reveal(&rev).expect("the honest reveal");
        let before = g.phase();
        assert_eq!(g.reveal(&rev), Err(Void::OutOfTurn), "a reveal while a point is awaited");
        assert_eq!(g.submit(&model, &Evidence { inputs: Vec::new(), pre: None }), Ok(Err(Void::OutOfTurn)), "evidence while a point is awaited");
        let Phase::AwaitPoint { branches } = g.phase() else { panic!("a point is awaited") };
        assert_eq!(g.point(branches.len()), Err(Refused::NotABranch { index: branches.len() }), "a point past the last branch");
        // A token finish: only at a pass of this trench that draws.
        for p in [0u64, 4, 5, N as u64, u64::MAX] {
            assert_eq!(g.point_token(p), Err(Refused::NoToken { pass: p }), "no token finish at pass {p} (trench 1 is passes 0..4, and pass 0 is a prompt pass)");
        }
        assert_eq!(g.phase(), before, "nothing moved");
        // The token finish, and void evidence at it.
        let mut t = g.clone();
        t.point_token(2).expect("pass 2 of trench 1 draws");
        assert_eq!(t.phase(), Phase::AwaitEvidence { at: At::Token(2) });
        assert_eq!(t.point(0), Err(Refused::OutOfTurn), "a point after the token finish");
        assert_eq!(t.reveal(&rev), Err(Void::OutOfTurn), "a reveal after the token finish");
        let ev = evidence(&t, &model, &held).expect("evidence");
        let mut void = ev.clone();
        void.inputs[0].values[0] += 1;
        let before_t = t.phase();
        assert!(matches!(t.submit(&model, &void), Ok(Err(Void::Evidence(Invalid::Path(_))))), "a changed value is void");
        assert_eq!(t.phase(), before_t, "void evidence moves nothing");
        // A model of another config is not this game's referee, whatever it would compute.
        let other = crate::honest::load_model_dsa_rooted(Some(2));
        assert_eq!(
            t.submit(&other, &ev),
            Err(crate::adjudicate::RefereeFailure::Unavailable("the referee's model is not of the config the game was opened under".into())),
            "a model of another config: the referee could not rule"
        );
        assert_eq!(t.phase(), before_t, "nothing moved");
        assert_eq!(t.submit(&model, &ev), Ok(Ok(Outcome::Refuted { trench: 1, at: At::Token(2) })), "the honest evidence rules");
        // After the ruling every move is refused.
        assert_eq!(t.submit(&model, &ev), Ok(Err(Void::OutOfTurn)));
        assert_eq!(t.reveal(&rev), Err(Void::OutOfTurn));
        assert_eq!(t.point(0), Err(Refused::OutOfTurn));
        assert_eq!(t.point_token(2), Err(Refused::OutOfTurn));
        assert_eq!(t.owes(), None);
        // Down to a rule point: evidence that is another rule's is void, and the honest one rules once.
        g.point(0).expect("the first node");
        while let Phase::AwaitReveal { .. } = g.phase() {
            g.reveal(&defender_reveal(&g, &digests).expect("a reveal")).expect("an honest reveal");
            g.point(0).expect("the first node");
        }
        let Phase::AwaitEvidence { at } = g.phase() else { panic!("a rule point") };
        assert_eq!(g.point_token(2), Err(Refused::OutOfTurn), "a token finish at a rule point");
        let honest = evidence(&g, &model, &held).expect("evidence");
        assert!(matches!(g.submit(&model, &ev), Ok(Err(Void::Evidence(_)))), "the token's evidence at {at:?} is void");
        assert_eq!(g.phase(), Phase::AwaitEvidence { at }, "void evidence moves nothing");
        assert_eq!(g.submit(&model, &honest), Ok(Ok(Outcome::Refuted { trench: 1, at })));
        eprintln!("refused and void moves change nothing");
    }

    /// One honest game of the fixture run `r` (K = 4) brought to the evidence at `target` (a rule point of trench `j`,
    /// or a token): the game, and the honest evidence's bytes.
    fn at_evidence(model: &Model, r: &Run, j: u64, target: At) -> (Game, Vec<u8>) {
        let k = 4u64;
        let posts = r.posts.clone();
        let stream = stream_of(model, r, &posts);
        let none = AuthorizedStartRoots::new();
        let digests = kept(r, k, j);
        let passes = trench_passes(j, k, N as u64);
        let prev = if j == 1 { TrenchDigests::of_state(&r.states[0]) } else { kept(r, k, j - 1) };
        let held = Held { start: &r.states[passes.start as usize], prev: &prev, digests: &digests };
        let g = match target {
            At::Score(_) => unreachable!("the token game has no score target"),
            At::Token(p) => Game::open(&stream, &TRUSTED, &model.cfg, &none, Target::Token(p)).expect("a token challenge opens"),
            At::Node(node) => {
                let mut g = Game::open(&stream, &TRUSTED, &model.cfg, &none, Target::Trench(j)).expect("a challenge opens");
                let chain = g.shape().chain(node);
                loop {
                    match g.phase() {
                        Phase::AwaitReveal { .. } => {
                            let rev = defender_reveal(&g, &digests).expect("a reveal");
                            reveal_as_bytes(&mut g, &rev).expect("an honest reveal");
                        }
                        Phase::AwaitPoint { branches } => g.point(branches.iter().position(|(n, _)| chain.contains(n)).expect("on the target's path")).expect("a point"),
                        _ => break g,
                    }
                }
            }
        };
        assert_eq!(g.phase(), Phase::AwaitEvidence { at: target });
        let bytes = evidence_bytes(&g, model, &held).expect("the honest evidence");
        assert_eq!(Some(bytes.len() as u64), g.evidence_len());
        // The premise of everything below: these bytes rule, and refute.
        assert!(matches!(g.clone().submit_bytes(model, &bytes), Ok(Ok(Outcome::Refuted { .. }))), "{target:?}: the honest bytes");
        (g, bytes)
    }

    /// The evidence kinds the byte tests walk: an attention rule on a KDA layer and on an MLA layer (both read the
    /// layer's state at the trench's start, in trench 2), an FFN rule, a state rule of each kind, a token, and the
    /// embedding and the position, which read nothing.
    fn evidence_kinds(model: &Model) -> Vec<(u64, At)> {
        use kanonic_load::config::LayerKind;
        let layers = model.cfg.num_hidden_layers;
        let kda = (0..layers).find(|&l| model.cfg.layer_kind(l) == LayerKind::Kda).expect("a KDA layer") as u32;
        let mla = (0..layers).find(|&l| model.cfg.layer_kind(l) == LayerKind::Mla).expect("an MLA layer") as u32;
        vec![
            (2, At::Node(Node::Mid(1, kda))),
            (2, At::Node(Node::Mid(1, mla))),
            (1, At::Node(Node::Out(3, layers as u32 - 1))),
            (2, At::Node(Node::Layer(kda))),
            (2, At::Node(Node::Layer(mla))),
            (1, At::Token(2)),
            (1, At::Node(Node::V0(0))),
            (2, At::Node(Node::Pos)),
        ]
    }

    /// No other length is read. For every kind of evidence and for a reveal, a string one byte or one digest
    /// short or long, and the empty string, is void for its length, and nothing moves.
    #[test]
    fn no_other_length_is_read() {
        let model = load_model_rooted();
        let r = run(&model, model.new_state(), None, 4, PROMPT, &|_, _| {});
        let mut refused = 0usize;
        for (j, target) in evidence_kinds(&model) {
            let (g, bytes) = at_evidence(&model, &r, j, target);
            let want = bytes.len() as u64;
            let mut others: Vec<Vec<u8>> = vec![[bytes.clone(), vec![0]].concat(), [bytes.clone(), vec![0; 32]].concat()];
            if !bytes.is_empty() {
                others.extend([bytes[..bytes.len() - 1].to_vec(), bytes[1..].to_vec(), Vec::new()]);
            }
            if bytes.len() >= 32 {
                others.push(bytes[..bytes.len() - 32].to_vec());
            }
            for other in others {
                let mut h = g.clone();
                assert_eq!(h.submit_bytes(&model, &other), Ok(Err(Void::Length { want, got: other.len() as u64 })), "{target:?}: {} bytes for {want}", other.len());
                assert_eq!(h.phase(), g.phase(), "{target:?}: nothing moved");
                refused += 1;
            }
        }
        // A reveal: the branches' digests and nothing else.
        let posts = r.posts.clone();
        let stream = stream_of(&model, &r, &posts);
        let mut g = Game::open(&stream, &TRUSTED, &model.cfg, &AuthorizedStartRoots::new(), Target::Trench(1)).expect("open");
        let rev = crate::moves::encode_reveal(&defender_reveal(&g, &kept(&r, 4, 1)).expect("a reveal"));
        let want = rev.len() as u64;
        let before = g.phase();
        for other in [rev[..rev.len() - 1].to_vec(), rev[..rev.len() - 32].to_vec(), [rev.clone(), vec![0]].concat(), [rev.clone(), rev[..32].to_vec()].concat(), Vec::new()] {
            assert_eq!(g.reveal_bytes(&other), Err(Void::Length { want, got: other.len() as u64 }), "a reveal of {} bytes for {want}", other.len());
            refused += 1;
        }
        assert_eq!(g.phase(), before, "nothing moved");
        g.reveal_bytes(&rev).expect("the honest reveal");
        assert_eq!(g.reveal_bytes(&rev), Err(Void::OutOfTurn), "a reveal while a point is awaited");
        assert_eq!(g.submit_bytes(&model, &[]), Ok(Err(Void::OutOfTurn)), "evidence while a point is awaited");
        eprintln!("{refused} strings of another length refused, each for its length");
    }

    /// Every bit is bound. In the honest evidence of each kind, one bit flipped at the first and the last byte
    /// of every section, and at 200 places spread over the string, is void: never a ruling.
    #[test]
    fn every_bit_is_bound() {
        let model = load_model_rooted();
        let r = run(&model, model.new_state(), None, 4, PROMPT, &|_, _| {});
        let (mut flips, mut sections_seen) = (0usize, 0usize);
        for (j, target) in evidence_kinds(&model) {
            let (g, bytes) = at_evidence(&model, &r, j, target);
            let layout = g.evidence_layout().expect("evidence is awaited");
            // The sections' byte ranges, from the layout: each input's values, each input's siblings, each state leaf,
            // the state's siblings.
            let mut sections: Vec<(usize, usize)> = Vec::new();
            let mut at = 0usize;
            let mut push = |len: usize, at: &mut usize| {
                if len > 0 {
                    sections.push((*at, *at + len));
                }
                *at += len;
            };
            for &(_, siblings) in &layout.inputs {
                push(8 * layout.width, &mut at);
                push(32 * siblings, &mut at);
            }
            if let Some((l, position, siblings)) = layout.pre {
                for (count, each) in crate::moves::pre_leaves(g.cfg(), l, position).expect("a real shape's sizes") {
                    for _ in 0..count {
                        push(each as usize, &mut at);
                    }
                }
                push(32 * siblings, &mut at);
            }
            assert_eq!(at, bytes.len(), "{target:?}: the sections are the whole string");
            if bytes.is_empty() {
                assert!(layout.is_empty(), "{target:?} reads nothing");
                continue;
            }
            sections_seen += sections.len();
            let mut places: Vec<(usize, u8)> = sections.iter().flat_map(|&(a, b)| [(a, 0x01), (a, 0x80), (b - 1, 0x01), (b - 1, 0x80)]).collect();
            places.extend((0..200).map(|i| ((i * bytes.len()) / 200, 1u8 << (i % 8))));
            for (byte, bit) in places {
                let mut flipped = bytes.clone();
                flipped[byte] ^= bit;
                let got = g.clone().submit_bytes(&model, &flipped);
                assert!(matches!(got, Ok(Err(Void::Evidence(_)))), "{target:?}: bit {bit:#04x} of byte {byte} of {}: {got:?}", bytes.len());
                flips += 1;
            }
        }
        assert!(sections_seen >= 40, "the premise: {sections_seen} sections");
        eprintln!("{flips} single-bit flips over {sections_seen} sections: every one void");
    }

    /// A game's transcript, replayed by a third party holding the posts and ONE piece of the model, reads
    /// the game's own ruling; a transcript that does not replay exactly is void, never a ruling.
    #[test]
    fn a_transcript_replays_to_the_games_ruling_and_nothing_else_does() {
        use crate::harness::{holding, Piece};
        use crate::transcript::{needs, verify, TranscriptVoid};
        use kanonic_load::config::LayerKind;
        use kanonic_load::weights::{Globals, LayerHalf};
        let model = load_model_rooted();
        let none = AuthorizedStartRoots::new();
        let k = 4u64;
        let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
        let layers = model.cfg.num_hidden_layers;
        let kda = (0..layers).find(|&l| model.cfg.layer_kind(l) == LayerKind::Kda).expect("a KDA layer") as u32;
        let mla = (0..layers).find(|&l| model.cfg.layer_kind(l) == LayerKind::Mla).expect("an MLA layer") as u32;
        // The piece a transcript's needs name (no rule needs every global; the embedding rule needs one row).
        let piece_of = |n: &(Vec<usize>, Globals, Option<LayerHalf>)| match n {
            (_, Globals::Head, _) => Piece::Head,
            (_, Globals::EmbedRows(r), _) if r.len() == 1 => Piece::EmbedRow(*r.first().expect("one row")),
            (_, Globals::None, Some(LayerHalf::Attn)) => Piece::Attn(n.0[0]),
            (_, Globals::None, Some(LayerHalf::Ffn)) => Piece::Ffn(n.0[0]),
            // The position's rule reads no weight: any piece rules it.
            (_, Globals::None, None) => Piece::Ffn(0),
            other => panic!("needs no rule should name: {other:?}"),
        };
        // (the stream, the defender's kept digests, the place the game must rule at)
        let mut games: Vec<(String, PostStream, TrenchDigests, At, &'static str)> = Vec::new();
        for node in [Node::V0(1), Node::Mid(1, kda), Node::Mid(0, mla), Node::Out(1, layers as u32 - 1), Node::Pos, Node::Layer(kda), Node::Layer(mla)] {
            let shape = shape_of(&model, &r, k, 2);
            let mut def = kept(&r, k, 2);
            forge(&mut def, node);
            games.push((format!("a forged {node:?}"), stream_of(&model, &r, &reposted(&r.posts, 2, &shape, &def)), def, At::Node(node), what_of(node)));
        }
        let mut forced = r.tokens.clone();
        forced[PROMPT + 1] = (forced[PROMPT + 1] + 1) % 1000;
        let f = run(&model, model.new_state(), Some(&forced), k, PROMPT, &|_, _| {});
        games.push(("a substituted token".into(), stream_of(&model, &f, &f.posts), kept(&f, k, 1), At::Token(PROMPT as u64), "token"));
        let shape = shape_of(&model, &f, k, 1);
        let mut def = kept(&f, k, 1);
        forge(&mut def, Node::Mid(3, 0));
        games.push(("a substituted token and a later forgery".into(), stream_of(&model, &f, &reposted(&f.posts, 1, &shape, &def)), def, At::Token(PROMPT as u64), "token"));
        let (mut verified, mut rows_held, mut heads_held) = (0usize, 0usize, 0usize);
        for (what, stream, def, at, kind) in &games {
            let (outcome, game, transcript) = play_recorded(&model, stream, &none, &model.new_state(), def);
            assert_eq!(outcome, Outcome::Fraud { trench: game.trench(), at: *at, what: kind }, "{what}: the game's own ruling");
            let need = needs(stream, &TRUSTED, &model.cfg, &none, &transcript).expect("the referee does not fail").unwrap_or_else(|e| panic!("{what}: {e:?}"));
            let piece = piece_of(&need);
            let referee = holding(piece);
            if verified == 0 {
                // A bug inside the rule's run: the transcript's referee fails (`Unexpected`), and rules once it is gone.
                crate::adjudicate::seeded::PANIC.set(true);
                let got = verify(stream, &TRUSTED, &model.cfg, &none, &referee, &transcript);
                crate::adjudicate::seeded::PANIC.set(false);
                assert!(matches!(got, Err(crate::adjudicate::RefereeFailure::Unexpected(_))), "{what}: a bug in the rule: {got:?}");
            }
            // The referee holds its rule's part and no other global.
            let held = |name: &str| referee.weights.tensors.contains_key(name);
            match piece {
                Piece::EmbedRow(_) => {
                    assert!(!held("lm_head.weight") && !held(kanonic_load::weights::EMBED_TOKENS), "{what}: the embedding rule's referee holds a head or the table");
                    rows_held += 1;
                }
                Piece::Head => {
                    assert!(!held(kanonic_load::weights::EMBED_TOKENS), "{what}: the token rule's referee holds the embedding table");
                    heads_held += 1;
                }
                _ => {}
            }
            assert_eq!(verify(stream, &TRUSTED, &model.cfg, &none, &referee, &transcript), Ok(Ok(outcome)), "{what}: a third party holding {piece:?} alone");
            // A referee holding another piece could not rule (the position's rule needs none).
            if need.1 != Globals::None || need.2.is_some() {
                let other = match piece {
                    Piece::Head => Piece::EmbedRow(0),
                    Piece::EmbedRow(_) => Piece::Head,
                    _ => Piece::Head,
                };
                let got = verify(stream, &TRUSTED, &model.cfg, &none, &holding(other), &transcript);
                assert!(matches!(got, Err(crate::adjudicate::RefereeFailure::Unavailable(_))), "{what}: a third party holding {other:?}: {got:?}");
            }
            // A transcript that does not replay exactly is void. One byte short, one byte long:
            let short = verify(stream, &TRUSTED, &model.cfg, &none, &referee, &transcript[..transcript.len() - 1]);
            assert!(matches!(short, Ok(Err(TranscriptVoid::Short)) | Ok(Err(TranscriptVoid::Move(Void::Length { .. })))), "{what}: one byte short: {short:?}");
            let long = verify(stream, &TRUSTED, &model.cfg, &none, &referee, &[transcript.clone(), vec![0]].concat());
            assert!(matches!(long, Ok(Err(TranscriptVoid::Move(Void::Length { .. })))), "{what}: one byte long: {long:?}");
            // a tag that is neither a trench nor a token; another trench's target; one bit of the first move after it.
            let mut bad = transcript.clone();
            bad[0] = 2;
            assert_eq!(verify(stream, &TRUSTED, &model.cfg, &none, &referee, &bad), Ok(Err(TranscriptVoid::Tag)), "{what}: a tag of 2");
            let mut bad = transcript.clone();
            bad[1] ^= 0x40;
            assert!(matches!(verify(stream, &TRUSTED, &model.cfg, &none, &referee, &bad), Ok(Err(TranscriptVoid::Refused(Refused::Target(_))))), "{what}: a target the posts do not hold");
            let mut bad = transcript.clone();
            bad[crate::transcript::CHOICE_BYTES] ^= 1;
            let got = verify(stream, &TRUSTED, &model.cfg, &none, &referee, &bad);
            assert!(matches!(got, Ok(Err(TranscriptVoid::Move(Void::Reveal))) | Ok(Err(TranscriptVoid::Move(Void::Evidence(_))))), "{what}: one bit of its first move: {got:?}");
            verified += 1;
        }
        // A REFUTED game is a transcript too: a false challenge of an honest trench, answered by the defender.
        let stream = stream_of(&model, &r, &r.posts);
        let digests = kept(&r, k, 1);
        let held = Held { start: &r.states[0], prev: &TrenchDigests::of_state(&r.states[0]), digests: &digests };
        let target = Target::Trench(1);
        let mut g = Game::open(&stream, &TRUSTED, &model.cfg, &none, target).expect("open");
        let mut transcript = crate::transcript::encode_target(target).to_vec();
        let at = loop {
            match g.phase() {
                Phase::AwaitReveal { .. } => {
                    let rev = crate::moves::encode_reveal(&defender_reveal(&g, &digests).expect("a reveal"));
                    g.reveal_bytes(&rev).expect("an honest reveal");
                    transcript.extend_from_slice(&rev);
                }
                Phase::AwaitPoint { branches } => {
                    g.point(branches.len() - 1).expect("the last branch");
                    transcript.extend_from_slice(&crate::transcript::encode_point(branches.len() - 1));
                }
                Phase::AwaitEvidence { at } => {
                    transcript.extend_from_slice(&evidence_bytes(&g, &model, &held).expect("the defender's evidence"));
                    break at;
                }
                Phase::Ruled(_) => unreachable!("no evidence was submitted"),
            }
        };
        let need = needs(&stream, &TRUSTED, &model.cfg, &none, &transcript).expect("the referee does not fail").expect("the transcript's needs");
        assert_eq!(verify(&stream, &TRUSTED, &model.cfg, &none, &holding(piece_of(&need)), &transcript), Ok(Ok(Outcome::Refuted { trench: 1, at })), "a refuted challenge's transcript");
        assert!(verified >= 9, "the premise: {verified} games");
        assert!(rows_held >= 1 && heads_held >= 1, "the premise: {rows_held} games ruled by one embedding row, {heads_held} by the head");
        eprintln!("{verified} transcripts replay to their game's ruling under a referee holding one piece; every altered one is void");
    }

    /// A defender needs only what it kept. For every trench the kept digests, the same by replay from the
    /// start, from a snapshot at the trench's start, from one a trench earlier, and from a snapshot read from its
    /// bytes are equal and hash to the posted root. The bytes round-trip, and a truncated file does not parse.
    #[test]
    fn a_defender_needs_only_what_it_kept() {
        let model = load_model_rooted();
        let k = 2u64;
        let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
        let posts = r.posts.clone();
        let stream = stream_of(&model, &r, &posts);
        let dims = crate::honest::dims_from_config(&model.cfg);
        for post in &posts {
            let j = post.index;
            let passes = stream.trench_passes(j).expect("an accepted trench");
            assert_eq!(passes, trench_passes(j, k, N as u64), "the stream's passes are the claim's");
            let shape = shape_of(&model, &r, k, j);
            let mine = kept(&r, k, j);
            assert!(mine.fits(&shape));
            assert_eq!(shape.digest(&mine.data(), Node::Ops), post.ops_root, "trench {j}: the kept digests hash to the posted root");
            let mut from: Vec<(u64, State)> = vec![(0, r.states[0].clone()), (passes.start, r.states[passes.start as usize].clone())];
            if j > 1 {
                from.push((passes.start - k, r.states[(passes.start - k) as usize].clone()));
            }
            // A snapshot read back from its bytes holds no derived row.
            let bytes = r.states[passes.start as usize].serialize();
            from.push((passes.start, State::from_serialized(&bytes, &dims).expect("a state's bytes")));
            for (pass, state) in &from {
                let (at_start, got) = trench_from(&model, &stream, *pass, state, j).expect("the trench by replay");
                assert_eq!(got, mine, "trench {j} by replay from pass {pass}");
                assert_eq!(crate::state_tree::commit_state(&at_start).root, crate::state_tree::commit_state(&r.states[passes.start as usize]).root, "trench {j}: the state at its start");
            }
            assert_eq!(trench_from(&model, &stream, passes.start + 1, &r.states[passes.start as usize + 1], j).err(), Some(PlayError::Late), "a state past the trench's start");
            let b = mine.to_bytes();
            assert_eq!(TrenchDigests::from_bytes(&b), Some(mine.clone()), "the bytes round-trip");
            for cut in [0usize, 8, 16, b.len() - 1, b.len() - 32] {
                assert_eq!(TrenchDigests::from_bytes(&b[..cut]), None, "{cut} of {} bytes", b.len());
            }
            let mut long = b.clone();
            long.push(0);
            assert_eq!(TrenchDigests::from_bytes(&long), None, "a trailing byte");
        }
        assert_eq!(trench_from(&model, &stream, 0, &r.states[0], 0).err(), Some(PlayError::Trench));
        assert_eq!(trench_from(&model, &stream, 0, &r.states[0], posts.len() as u64 + 1).err(), Some(PlayError::Trench));
        eprintln!("the kept digests are the replay's from every kept state, for {} trenches", posts.len());
    }
}
