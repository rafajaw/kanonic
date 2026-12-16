//! `kanonic-api`: what a chain (or any other embedder) needs from this repository, and nothing else.
//!
//! This repository is inference and dispute. A chain that holds bonds and rules on disputes imports this crate and
//! calls its functions; every check and ruling here is a PURE function of the bytes it is given and a model the
//! embedder holds.
//!
//! # What an embedder calls
//!
//! - **The posts** (spec §8.4, §8.5). A claim is published as it streams: post 0 is the request, then one post per
//!   trench of `K` passes. [`decode_request`] and [`posts::verify_request`] admit post 0; [`decode_post`] and
//!   [`posts::PostStream::accept`] admit each trench's post against public data as it arrives. These tell a well-formed
//!   stream from a malformed one. Whether the posts are TRUE is what replaying them decides.
//! - **The game** (spec §8.7). [`game::Game`] is the referee's state machine over one trench, or one posted token, of
//!   the accepted posts. It derives the trench's shape, its tokens, the previous post's root and the start position
//!   from the accepted posts and the embedder's own config and authorized starts. A party supplies a reveal (at most
//!   16 digests), a point (an index), or the evidence at a rule point. As bytes ([`game::Game::reveal_bytes`],
//!   [`game::Game::submit_bytes`], [`moves`]) no move states a length: the game derives each move's exact size
//!   ([`game::Game::reveal_len`], [`game::Game::evidence_len`]) and refuses any other.
//! - **A decision claim** (spec §8.8). [`DecisionRequest`], [`verify_decision_request`] and its wire codecs
//!   ([`encode_decision_request`], [`decode_decision_request`], [`encode_decision_post`], [`decode_decision_post`]) are
//!   re-exported beside the token claim's. Its TRENCH is [`game::Game`] (opened on a [`DecisionStream`]); its SCORE is
//!   [`game::ScoreGame`] — one move (the head's evidence), ruled by [`adjudicate_score`] — and
//!   [`transcript::verify_decision`] replays either of its transcripts out of process.
//! - **The referee's model.** [`game::Game::needs`] names what the referee must hold to rule: one half of one layer,
//!   one row of the embedding, or the head ([`Needs`]). [`load_verifier_model`] loads exactly that.
//! - **The operator** ([`operator`]): a token claim's run with the commitment in the loop, its request and its posts
//!   as it streams ([`operator::run_token_claim`] over the whole model, [`load_model`]). It writes no file: each post,
//!   kept trench and snapshot goes to the caller's callback.
//! - **The parties** ([`play`]), built on a replay of the posts' own tokens: the challenger's whole play
//!   ([`posts::replay_posts_kept`], [`play::target_of`], [`play::challenger_move`]) and a defender's answers
//!   ([`play::defender_reveal`], [`play::evidence`], [`play::trench_from`], [`layout::TrenchDigests`]).
//! - **A game as one artifact** ([`transcript`]): its target and its moves' bytes in order, with no length anywhere. A
//!   third party holding the posts and the one piece of the model the last move needs ([`transcript::needs`]) replays
//!   it ([`transcript::verify`]) and reads the game's own ruling.
//! - **The referee's own failure** ([`RefereeFailure`]). Every function that rules returns
//!   `Result<Result<_, void>, RefereeFailure>`: both games' `submit` and `submit_bytes`, [`adjudicate_score`] and the
//!   transcript verifiers; `Ok` is the game's answer, a ruling or a void. The transcript preflights
//!   ([`transcript::needs`] and its siblings) return the same outer layer; their `Ok` is what the rule needs (the piece,
//!   and the sizes in the sized forms) or a void, never a ruling. `Err` judges nothing:
//!   [`RefereeFailure::Unavailable`] when the referee could not rule (its sources, the piece or config its model
//!   holds), [`RefereeFailure::Unexpected`] when an unwind escaped the referee's run (a defect: no legitimate path leads
//!   there). Either way the game is unchanged and the same bytes go to a referee that can rule
//!   (`SECURITY_CONSIDERATIONS.md` §4, §5).
//!
//! # The embedder's duties (none of them is enforced here)
//!
//! **Read `SECURITY_CONSIDERATIONS.md` at the repository's root IN FULL before you deploy.** The core does not cap
//! what one dispute can demand of a referee (the context, its time, its memory). That file says how either attacker
//! steers a dispute to its worst case, what that case needs, what happens when a referee lacks it, and what you must
//! bound and enforce.
//!
//! - **The trusted checkpoint root.** Every check takes the 32-byte model root the embedder trusts. Compute it once
//!   from the weights (`kanonic model-root`) and pin it; never take it from a post or from the party being checked.
//! - **The weights.** A referee loads one piece per ruling. It keeps the checkpoint locally, or fetches each piece
//!   from sources it does not trust, every byte checked against the pinned root (`kanonic_commit::VerifiedFiles`,
//!   `kanonic verify --weights`), keeping the model's package and small files, checked at every use
//!   (`VerifiedFiles::first_load_kept`). A model over a packed checkpoint reads routed experts on demand, during the
//!   ruling.
//!   When no source serves bytes that check during a ruling, the ruling returns [`RefereeFailure::Unavailable`] (a
//!   load unwinds with `kanonic_load::files::Unavailable`): the referee could not rule, which is neither a ruling nor a void (`SECURITY_CONSIDERATIONS.md` §4, §5). The sources are the
//!   embedder's, and this repository opens no network connection. A source may be anyone, since it can only fail; but
//!   a party that is the only source can withhold the piece its fraud is at (§5, duty 9).
//! - **The medium.** The posts are stored, ordered and addressed by the embedder. The game reads the accepted posts
//!   ([`posts::PostStream`]) and nothing else of a claim.
//! - **Custody, deadlines and transport**: bonds, windows, who may submit, and how moves travel.
//! - **The authorized start roots** ([`AuthorizedStartRoots`]): the starts other than the empty state the embedder
//!   admits, fed explicitly and passed to every check and ruling. Feed each with
//!   [`AuthorizedStartRoots::authorize`], from a state YOU computed by running its prefix from the empty state (no
//!   check of bytes shows a run reaches a state: SECURITY_CONSIDERATIONS.md §1.1). It refuses a state that fails the
//!   model's checks ([`check_start_state`]: layers, rows, widths, keys, window bases, the position; one failing makes
//!   a layer's every honest evidence void) and records the state's own position counter (a wrong one makes the
//!   position rule convict an honest claim). `add` records a root and a position as given, for the set's own file. They are the embedder's trust,
//!   unrelated to any party's cache or snapshot. A start's prompt is NOT private: its state is
//!   given to every challenger, and an MLA cache can be inverted back to the prompt.
//! - **The cadence K and the context.** The requester chooses any `K` from 1 to 1024 (spec §8.4). An attention rule
//!   replays up to `K` passes of one layer half from the layer's state at the trench's start: a pass before the
//!   disputed one only appends to the state, and on a DSA layer the indexer scores every cached position once, at the
//!   disputed pass. The core does NOT cap the context: the embedder caps it at
//!   admission and prices both into its window (`SECURITY_CONSIDERATIONS.md` §2, §5).
//! - **The referee's backend.** A referee runs its rules on this CPU (its threads: `kanonic_load::par::set_threads`) or on a GPU
//!   ([`Model::set_backend`] with `kanonic_gpu::backend::GpuBackend`). A GPU ruling is accepted as it is (a wrong value
//!   returned without an error is not detected), and a weight the referee cannot read leaves the ruling altogether
//!   (could not rule). Otherwise the GPU's answer counts only when it is a ruling:
//!   on anything else the whole rule runs again on the CPU, from the evidence, and the CPU's answer is the referee's
//!   ([`Model::backend_run`] says which path decided). Size a GPU referee for the CPU's rule as well
//!   (`SECURITY_CONSIDERATIONS.md` §4, §5).
//! - **Outcomes, not reasons.** Branch only on an outcome: a request admitted or refused, a post accepted or refused,
//!   a move ruled ([`game::Outcome`]) or void, or the referee's failure ([`RefereeFailure`], its kind, never its text). A refusal ([`Refusal`]) carries a hint naming one failing rule, and a
//!   void its reason ([`Invalid`]); which one, when several apply, is not specified (spec §8.4, §8.5, §8.7), so
//!   another conforming implementation may name another. Never key a bond, fee, penalty or deadline to either
//!   (`SECURITY_CONSIDERATIONS.md` §1, §5 duty 12).
//! - **The game's clock.** [`game::Game`] has none. [`game::Game::owes`] says who owes the next move: a defender while
//!   a reveal is awaited, the challenger otherwise. The embedder enforces each move's deadline and rules on silence:
//!   no valid reveal in time loses the claim (a posted root with no tree under it has no valid reveal, and only that
//!   deadline ends it), and a challenger that does not move lets its challenge lapse. Anyone may submit a reveal or
//!   the evidence: a submission is checked by its content, and a void one changes nothing. A point and a token finish
//!   are the challenger's alone: accept them only from the challenger whose challenge it is. The game has no notion
//!   of a sender, and a point sent by another party can steer the descent away from the first difference (spec §8.7,
//!   `SECURITY_CONSIDERATIONS.md` §5 duty 13). A refuted challenge
//!   ([`game::Outcome::Refuted`]) is not a verdict on the claim; another challenge may still convict it.
//!
//! # Determinism
//!
//! Every ruling is an exact integer computation, so two embedders holding the same weights reach the same outcome:
//! the same admissions and refusals, the same accepted posts, the same rulings and voids. A refusal's hint and a void's
//! reason are not outcomes: another conforming implementation may name another failing rule. A ruling reads no clock,
//! no randomness and no environment that changes its result (the thread count changes only speed, and the backend only
//! where the rule ran: [`BackendRun`]).

use std::path::PathBuf;

pub use kanonic_dispute::adjudicate::{adjudicate_score, Evidence, InputLeaf, Invalid, PreState, RefereeFailure};
pub use kanonic_dispute::posts::{DecisionPost, DecisionStream};
pub use kanonic_dispute::request::{
    get_first_control_token, has_control_tokens, is_control_token, verify_decision_request, ControlKind, ControlToken, DecisionRequest,
    InferenceRequest, RequestError, SamplerParams, Start, K31_CONTROL_RANGE, K31_CONTROL_TOKENS, K31_TEMPLATE_TOKENS, MEDIA_TOKENS,
};
pub use kanonic_dispute::refusal::Refusal;
pub use kanonic_dispute::start_roots::{check_start_state, AuthorizedStart, AuthorizedStartRoots, StartStateError};
pub use kanonic_dispute::wire::{
    decode_decision_post, decode_decision_request, decode_post, decode_request, encode_decision_post,
    encode_decision_request, encode_post, encode_request, WireError,
};
pub use kanonic_dispute::{game, layout, moves, operator, play, posts, transcript};
pub use kanonic_load::weights::{Globals, LayerHalf};
pub use kanonic_machine::model::{BackendRun, Model};
/// The spec root a request's start binds (spec §8.4): what [`posts::verify_request`] and [`verify_decision_request`]
/// admit against, and what the operator puts in its request.
pub use kanonic_machine::spec::spec_hash;

/// What a referee must load to rule: the answer of [`game::Game::needs`] and of [`transcript::needs`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Needs {
    /// The layers whose tensors it reads.
    pub layers: Vec<usize>,
    /// Which globals it reads: none, the head (a posted token, a decision's score) or one embedding row (the embedding
    /// rule).
    pub globals: Globals,
    /// Which half of those layers it reads: the attention piece's or the FFN piece's (`None`: no layer).
    pub half: Option<LayerHalf>,
}

impl From<(Vec<usize>, Globals, Option<LayerHalf>)> for Needs {
    fn from((layers, globals, half): (Vec<usize>, Globals, Option<LayerHalf>)) -> Needs {
        Needs { layers, globals, half }
    }
}

/// Where a referee's own files are: the checkpoint directory (its `config.json` and safetensors). The nonlinearity
/// tables and `L_alog` are the spec's compiled-in files; exp(A_log) is derived from the checkpoint's own words.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VerifierPaths {
    pub checkpoint: PathBuf,
}

/// **The whole model** over `paths`' checkpoint: what the operator runs ([`operator::run_token_claim`]) and what a
/// challenger replays the posts with. With [`load_verifier_model`], the functions here that read files, by design. The
/// error is the loader's own message.
pub fn load_model(paths: &VerifierPaths) -> Result<Model, String> {
    let cfg = kanonic_load::config::K3Config::from_file(&paths.checkpoint.join("config.json"))?;
    let weights = kanonic_load::weights::load_weights_with(&paths.checkpoint, &cfg, &Default::default())?;
    Model::new(cfg, weights, kanonic_machine::lut::Luts::from_spec())
}

/// The model holding exactly `needs`: what a referee loads to rule. With [`load_model`], the functions here that read
/// files, by design. The error is the loader's own message.
pub fn load_verifier_model(paths: &VerifierPaths, needs: &Needs) -> Result<Model, String> {
    // The verifier's load marker (`VERIFY_MODEL_LOAD`, printed only when a test asks): counted HERE, at the loader's own
    // entry, so a second load anywhere above it is seen (it was the CLI wrapper's entry).
    kanonic_dispute::transcript::verify_marker("VERIFY_MODEL_LOAD");
    let cfg = kanonic_load::config::K3Config::from_file(&paths.checkpoint.join("config.json"))?;
    let opts = kanonic_load::weights::LoadOptions {
        layers: Some(needs.layers.iter().copied().collect()),
        globals: needs.globals.clone(),
        half: needs.half,
        ..Default::default()
    };
    let weights = kanonic_load::weights::load_weights_with(&paths.checkpoint, &cfg, &opts)?;
    let luts = kanonic_machine::lut::Luts::from_spec();
    Model::new(cfg, weights, luts)
}

/// [`load_verifier_model`] for a referee that keeps no weights: the model holding exactly `needs`, its config
/// and every byte read from `files`. **The checking is the provider's:** pass a `kanonic_commit::VerifiedFiles` made
/// from the model root you pinned (`VerifiedFiles::first_load`), which checks every byte against that root as it is
/// read. A [`kanonic_load::files::Dir`] is trusted as it is, unchecked. A model that does not load (weights outside the
/// load bound, a file the loader refuses) is an `Err`: the referee could not rule. A fetch that fails unwinds instead,
/// with [`kanonic_load::files::Unavailable`], as every read of the fetched files does: the referee could not rule
/// either.
pub fn load_verifier_model_from(files: std::sync::Arc<dyn kanonic_load::files::CheckpointFiles>, needs: &Needs) -> Result<Model, String> {
    // The verifier's load marker (`VERIFY_MODEL_LOAD`, printed only when a test asks): counted HERE, at the loader's own
    // entry, so a second load anywhere above it is seen (it was the CLI wrapper's entry).
    kanonic_dispute::transcript::verify_marker("VERIFY_MODEL_LOAD");
    let n = files.len("config.json")?;
    let cfg = kanonic_load::config::K3Config::parse_json_bytes(&files.read("config.json", 0, n)?)?;
    let opts = kanonic_load::weights::LoadOptions {
        layers: Some(needs.layers.iter().copied().collect()),
        globals: needs.globals.clone(),
        half: needs.half,
        ..Default::default()
    };
    let weights = kanonic_load::weights::load_weights_from(files, &cfg, &opts)?;
    let luts = kanonic_machine::lut::Luts::from_spec();
    Model::new(cfg, weights, luts)
}
