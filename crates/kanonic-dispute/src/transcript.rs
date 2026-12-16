//! **A game as one artifact.** A transcript is a game's target followed by the bytes of every move that counted, in
//! order. No length is written anywhere: whoever replays it derives each move's size from the game itself
//! ([`crate::moves`]), so a transcript has exactly one reading.
//!
//! ```text
//! the target      0 ‖ u64 j   a trench            or   1 ‖ u64 p   the token drawn at pass p
//!                 or   2 ‖ u64 p   a decision claim's score, at its last pass p (only the evidence follows)
//! then, until the game is ruled:
//!   a reveal is awaited     the branches' digests                        Game::reveal_len bytes
//!   a point is awaited      0 ‖ u64 index       or   1 ‖ u64 p           a point, or the token finish
//!   evidence is awaited     the evidence                                 Game::evidence_len bytes
//! ```
//!
//! Integers are little-endian. A third party holding the accepted posts and the ONE piece of the model the last move
//! needs ([`needs`]) replays the transcript ([`verify`]) and reads the game's own ruling: a transcript that ends in
//! fraud is a portable proof that the claim is false. Its reveals need no signature: a reveal that recomputes the
//! posted root is an opening of what the operator posted, whoever relays it. A transcript that does not replay
//! exactly (a void move, a move out of turn, bytes left over or missing) is void, never a ruling. The referee's own
//! failure ([`RefereeFailure`]: it could not rule, or an unexpected unwind) is neither: the verifiers and the
//! preflights here return `Result<Result<_, TranscriptVoid>, RefereeFailure>`, and the same bytes go to a referee that
//! can rule.

use crate::adjudicate::{run_guarded, RefereeFailure};
use crate::game::{Game, Outcome, Phase, Refused, Target, Void};
use crate::posts::PostStream;
use crate::start_roots::AuthorizedStartRoots;
use kanonic_load::config::K3Config;
use kanonic_load::weights::{Globals, LayerHalf};
use kanonic_machine::model::Model;

/// A target's, a point's or a token finish's bytes: a tag and a u64.
pub const CHOICE_BYTES: usize = 9;

/// Why a transcript was not ruled on. Never a ruling.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TranscriptVoid {
    /// The bytes end before the move the game awaits is whole.
    Short,
    /// A tag is neither 0 nor 1.
    Tag,
    /// The game refuses the target, a point or a token finish.
    Refused(Refused),
    /// A reveal or the evidence is void (the evidence of any length but the game's own is: bytes left over count).
    Move(Void),
}

fn choice(tag: u8, n: u64) -> [u8; CHOICE_BYTES] {
    let mut b = [tag; CHOICE_BYTES];
    b[1..].copy_from_slice(&n.to_le_bytes());
    b
}

static VERIFY_MARKERS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// TESTING: switch the verifier's attempt counters on for this process (the library reads no environment;
/// a test binary or the tools' switch calls this).
pub fn switch_on_verify_markers() {
    VERIFY_MARKERS.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// **TESTING: the verifier's attempt counters** ([`switch_on_verify_markers`]): one exact stderr line on entry to each
/// operation, so a test can count preflights, model loads and adjudications across `process::exit` and unwinding.
pub fn verify_marker(line: &str) {
    if VERIFY_MARKERS.load(std::sync::atomic::Ordering::Relaxed) {
        eprintln!("{line}");
    }
}

/// A target's bytes: tag 0 a token claim's trench, tag 1 a token finish, tag 2 a decision claim's score. A decision
/// claim's TRENCH uses tag 0 too, and the decision reader dispatches on the tag (`needs_decision_with_size`).
pub fn encode_target(target: Target) -> [u8; CHOICE_BYTES] {
    match target {
        Target::Trench(j) => choice(0, j),
        Target::Token(p) => choice(1, p),
        Target::Score(p) => choice(2, p),
    }
}

/// A point's bytes: the index of the chosen branch.
pub fn encode_point(index: usize) -> [u8; CHOICE_BYTES] {
    choice(0, index as u64)
}

/// A token finish's bytes: the request-local drawing pass.
pub fn encode_token_finish(p: u64) -> [u8; CHOICE_BYTES] {
    choice(1, p)
}

/// The tag and the number at the head of `bytes`, and the rest.
fn take_choice(bytes: &[u8]) -> Result<(bool, u64, &[u8]), TranscriptVoid> {
    let (head, rest) = bytes.split_at_checked(CHOICE_BYTES).ok_or(TranscriptVoid::Short)?;
    let n = u64::from_le_bytes(head[1..].try_into().expect("eight bytes"));
    match head[0] {
        0 => Ok((false, n, rest)),
        1 => Ok((true, n, rest)),
        _ => Err(TranscriptVoid::Tag),
    }
}

/// The transcript's game replayed up to its evidence: the game, awaiting it, and the bytes left (the evidence).
fn replay<'a>(stream: &PostStream, model_root: &[u8; 32], cfg: &K3Config, authorized: &AuthorizedStartRoots, bytes: &'a [u8]) -> Result<(Game, &'a [u8]), TranscriptVoid> {
    let (token, n, mut rest) = take_choice(bytes)?;
    let target = if token { Target::Token(n) } else { Target::Trench(n) };
    let mut game = Game::open(stream, model_root, cfg, authorized, target).map_err(TranscriptVoid::Refused)?;
    loop {
        match game.phase() {
            Phase::AwaitReveal { .. } => {
                let len = game.reveal_len().expect("a reveal is awaited");
                let (reveal, after) = rest.split_at_checked(len).ok_or(TranscriptVoid::Short)?;
                game.reveal_bytes(reveal).map_err(TranscriptVoid::Move)?;
                rest = after;
            }
            Phase::AwaitPoint { .. } => {
                let (token, n, after) = take_choice(rest)?;
                if token {
                    game.point_token(n).map_err(TranscriptVoid::Refused)?;
                } else {
                    // An index past usize names no branch of any node.
                    game.point(usize::try_from(n).unwrap_or(usize::MAX)).map_err(TranscriptVoid::Refused)?;
                }
                rest = after;
            }
            Phase::AwaitEvidence { .. } | Phase::Ruled(_) => return Ok((game, rest)),
        }
    }
}

/// A score target's pass: tag 2, then the request-local pass (the decision transcript's own tag).
fn take_score_target(bytes: &[u8]) -> Result<(u64, &[u8]), TranscriptVoid> {
    let (head, rest) = bytes.split_at_checked(CHOICE_BYTES).ok_or(TranscriptVoid::Short)?;
    let n = u64::from_le_bytes(head[1..].try_into().expect("eight bytes"));
    if head[0] != 2 {
        return Err(TranscriptVoid::Tag);
    }
    Ok((n, rest))
}

/// The claim's last pass, the score's rule point.
fn score_pass(game: &crate::game::ScoreGame) -> u64 {
    game.passes().end - 1
}

/// A decision claim's TRENCH transcript replayed up to its evidence (tags 0 and 1, the token game's), then the bytes
/// left. Tag 2 is the score game's ([`needs_decision_with_size`] dispatches).
fn replay_decision_trench<'a>(
    stream: &crate::posts::DecisionStream,
    model_root: &[u8; 32],
    cfg: &K3Config,
    authorized: &AuthorizedStartRoots,
    bytes: &'a [u8],
) -> Result<(crate::game::Game, &'a [u8]), TranscriptVoid> {
    let (token, n, mut rest) = take_choice(bytes)?;
    let target = if token { Target::Token(n) } else { Target::Trench(n) };
    let mut game = crate::game::Game::open_decision(stream, model_root, cfg, authorized, target).map_err(TranscriptVoid::Refused)?;
    loop {
        match game.phase() {
            Phase::AwaitReveal { .. } => {
                let len = game.reveal_len().expect("a reveal is awaited");
                let (reveal, after) = rest.split_at_checked(len).ok_or(TranscriptVoid::Short)?;
                game.reveal_bytes(reveal).map_err(TranscriptVoid::Move)?;
                rest = after;
            }
            Phase::AwaitPoint { .. } => {
                let (token, n, after) = take_choice(rest)?;
                if token {
                    game.point_token(n).map_err(TranscriptVoid::Refused)?;
                } else {
                    game.point(usize::try_from(n).unwrap_or(usize::MAX)).map_err(TranscriptVoid::Refused)?;
                }
                rest = after;
            }
            Phase::AwaitEvidence { .. } | Phase::Ruled(_) => return Ok((game, rest)),
        }
    }
}

/// The awaited evidence's exact length, as a reader must have it before it loads anything. `None` while evidence is
/// awaited means the game cannot size the layout (no real shape comes near a u64): the same void `submit_bytes` gives,
/// `Void::Length` with `want: u64::MAX` and `got` the bytes left, never 0: a 0 here sent a verifier to load a model for
/// a transcript that could only be void. A rule that reads only public data (the embedding, the position) awaits
/// `Some(0)` bytes, a real length.
fn awaited_evidence_len(len: Option<u64>, left: usize) -> Result<u64, TranscriptVoid> {
    len.ok_or(TranscriptVoid::Move(Void::Length { want: u64::MAX, got: left as u64 }))
}

/// What a referee must hold to rule on a DECISION claim's transcript: the globals (the head) for the score, or the
/// rule's piece for a trench.
pub fn needs_decision(
    stream: &crate::posts::DecisionStream,
    model_root: &[u8; 32],
    cfg: &K3Config,
    authorized: &AuthorizedStartRoots,
    bytes: &[u8],
) -> Result<Result<(Vec<usize>, Globals, Option<LayerHalf>), TranscriptVoid>, RefereeFailure> {
    needs_decision_with_size(stream, model_root, cfg, authorized, bytes).map(|r| r.map(|(layers, globals, half, _, _)| (layers, globals, half)))
}

/// [`needs_decision`], and the last move's exact size: the piece, the evidence's byte length and the bytes left. A
/// verifier compares the last two BEFORE it loads anything (the size was checked only after the model).
pub fn needs_decision_with_size(
    stream: &crate::posts::DecisionStream,
    model_root: &[u8; 32],
    cfg: &K3Config,
    authorized: &AuthorizedStartRoots,
    bytes: &[u8],
) -> Result<Result<(Vec<usize>, Globals, Option<LayerHalf>, u64, usize), TranscriptVoid>, RefereeFailure> {
    run_guarded(|| size_decision_needs(stream, model_root, cfg, authorized, bytes))
}

/// [`needs_decision_with_size`] inside its guard.
fn size_decision_needs(
    stream: &crate::posts::DecisionStream,
    model_root: &[u8; 32],
    cfg: &K3Config,
    authorized: &AuthorizedStartRoots,
    bytes: &[u8],
) -> Result<(Vec<usize>, Globals, Option<LayerHalf>, u64, usize), TranscriptVoid> {
    verify_marker("VERIFY_PREFLIGHT");
    // Tag 2 is the score game's; tags 0 and 1 are a TRENCH of the same claim.
    match bytes.first() {
        Some(2) => {
            let (p, rest) = take_score_target(bytes)?;
            let game = crate::game::ScoreGame::open(stream, model_root, cfg, authorized).map_err(TranscriptVoid::Refused)?;
            if p != score_pass(&game) {
                return Err(TranscriptVoid::Refused(Refused::Target(Target::Score(p))));
            }
            let expected = awaited_evidence_len(game.evidence_len(), rest.len())?;
            let (layers, globals, half) = game.needs().expect("the score game awaits its evidence");
            Ok((layers, globals, half, expected, rest.len()))
        }
        _ => {
            let (game, rest) = replay_decision_trench(stream, model_root, cfg, authorized, bytes)?;
            let expected = awaited_evidence_len(game.evidence_len(), rest.len())?;
            let (layers, globals, half) = game.needs().expect("the replay stops where evidence is awaited");
            Ok((layers, globals, half, expected, rest.len()))
        }
    }
}

/// **The ruling of a decision claim's transcript**, by a referee holding `model` (what [`needs_decision`] names).
pub fn verify_decision(
    stream: &crate::posts::DecisionStream,
    model_root: &[u8; 32],
    cfg: &K3Config,
    authorized: &AuthorizedStartRoots,
    model: &Model,
    bytes: &[u8],
) -> Result<Result<Outcome, TranscriptVoid>, RefereeFailure> {
    run_guarded(|| {
        verify_marker("VERIFY_ADJUDICATION");
        match bytes.first() {
            Some(2) => {
                let (p, evidence) = take_score_target(bytes)?;
                let mut game = crate::game::ScoreGame::open(stream, model_root, cfg, authorized).map_err(TranscriptVoid::Refused)?;
                if p != score_pass(&game) {
                    return Err(TranscriptVoid::Refused(Refused::Target(Target::Score(p))));
                }
                game.submit_bytes_unguarded(model, evidence).map_err(TranscriptVoid::Move)
            }
            _ => {
                let (mut game, evidence) = replay_decision_trench(stream, model_root, cfg, authorized, bytes)?;
                game.submit_bytes_unguarded(model, evidence).map_err(TranscriptVoid::Move)
            }
        }
    })
}

/// What a referee must hold to rule on this transcript: the layers, whether the globals, and which half
/// ([`Game::needs`]). The moves are replayed up to the evidence, which is not read. Loads nothing.
pub fn needs(
    stream: &PostStream,
    model_root: &[u8; 32],
    cfg: &K3Config,
    authorized: &AuthorizedStartRoots,
    bytes: &[u8],
) -> Result<Result<(Vec<usize>, Globals, Option<LayerHalf>), TranscriptVoid>, RefereeFailure> {
    needs_with_size(stream, model_root, cfg, authorized, bytes).map(|r| r.map(|(layers, globals, half, _, _)| (layers, globals, half)))
}

/// [`needs`], and the last move's exact size: the piece, the evidence's byte length and the bytes left. A verifier
/// compares the last two BEFORE it loads anything.
pub fn needs_with_size(
    stream: &PostStream,
    model_root: &[u8; 32],
    cfg: &K3Config,
    authorized: &AuthorizedStartRoots,
    bytes: &[u8],
) -> Result<Result<(Vec<usize>, Globals, Option<LayerHalf>, u64, usize), TranscriptVoid>, RefereeFailure> {
    run_guarded(|| {
        verify_marker("VERIFY_PREFLIGHT");
        let (game, rest) = replay(stream, model_root, cfg, authorized, bytes)?;
        let expected = awaited_evidence_len(game.evidence_len(), rest.len())?;
        let (layers, globals, half) = game.needs().expect("the replay stops where evidence is awaited");
        Ok((layers, globals, half, expected, rest.len()))
    })
}

/// **The ruling of a transcript**, by a referee holding `model` (what [`needs`] names). `Ok(Ok(_))` is the game's own
/// ruling; `Ok(Err(_))` is void; `Err(_)` is the referee's failure, which judges nothing.
pub fn verify(
    stream: &PostStream,
    model_root: &[u8; 32],
    cfg: &K3Config,
    authorized: &AuthorizedStartRoots,
    model: &Model,
    bytes: &[u8],
) -> Result<Result<Outcome, TranscriptVoid>, RefereeFailure> {
    run_guarded(|| {
        verify_marker("VERIFY_ADJUDICATION");
        let (mut game, evidence) = replay(stream, model_root, cfg, authorized, bytes)?;
        game.submit_bytes_unguarded(model, evidence).map_err(TranscriptVoid::Move)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A layout the game cannot size is VOID, never an evidence length of 0.** `Some(n)` is `n`, at 0
    /// and at the u64 edge; `None` is the `Length` void `submit_bytes` gives, naming the bytes left.
    #[test]
    fn an_unsizable_evidence_layout_is_void_not_zero() {
        assert_eq!(awaited_evidence_len(Some(0), 0), Ok(0));
        assert_eq!(awaited_evidence_len(Some(7), 7), Ok(7));
        assert_eq!(awaited_evidence_len(Some(u64::MAX), 3), Ok(u64::MAX));
        assert_eq!(awaited_evidence_len(None, 3), Err(TranscriptVoid::Move(Void::Length { want: u64::MAX, got: 3 })));
        assert_eq!(awaited_evidence_len(None, 0), Err(TranscriptVoid::Move(Void::Length { want: u64::MAX, got: 0 })));
    }
}
