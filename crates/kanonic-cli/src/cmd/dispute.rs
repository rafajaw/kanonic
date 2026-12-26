//! `kanonic dispute`: the game on a claim's posts, played to its end.
//!
//! One process plays the three roles from separate inputs. Every move passes to the referee as BYTES
//! (`kanonic_dispute::moves`), and is printed with its size:
//! - **the referee** admits the posts as a chain would (`--posts DIR`: `post-0.bin` the request, then `post-<j>.bin`)
//!   and runs the game (`kanonic_dispute::game`), ruling by its own model;
//! - **the challenger** replays the posts under its own model, opens the game at the first trench or token that
//!   differs, and makes the honest moves (`kanonic_dispute::play`);
//! - **the defender** answers each reveal from the OPERATOR's own directory (`--operator DIR`): the trench's kept
//!   digests (`trench-<j>.bin`, written by `kanonic claim --trenches-dir`), or, when that file is absent, a replay
//!   from the operator's nearest snapshot (`snapshot-<t>.bin`, written by `kanonic claim --snapshots-dir`), or from the
//!   request's start when it kept nothing (anyone can defend a true claim that way).
//!
//! `--force-trench J` or `--force-token P` is the lying challenger: it disputes a trench or a token of posts whatever
//! its replay found, points at the first branch of every node, and the defender's evidence refutes it.
//!
//! A DECISION claim (post 0's kind tag) is disputed at its SCORE: the replay's score divergence opens the score game
//! (spec §8.8); `--force-score P` disputes it whatever the replay found, and `--force-trench J` disputes its trench J.
//! `--force-token` on a decision claim, and `--force-score` on a token claim, are refused before any load. Its transcript is tag 2 (the score game) or,
//! for a trench, tag 0 (the same descent on the decision stream); `kanonic verify` reads both. A tag-1 token finish is
//! refused: a decision claim draws no tokens.
//!
//! `--transcript FILE` keeps the game as one artifact (`kanonic_dispute::transcript`): its target and every move's
//! bytes, in order. `kanonic verify --posts DIR --transcript FILE` replays it out of process, holding the posts and
//! only the piece of the model the last move needs.
//!
//! ```text
//! kanonic dispute --posts DIR --operator DIR [--start-state FILE] [--accepted-starts FILE]
//!                 [--force-trench J | --force-token P | --force-score P] [--transcript FILE] [--by-layer DIR]
//!                 --model DIR --commitment FILE --model-root HEX   the machine (no default)
//!   exit 0  nothing to dispute, or the (forced) challenge is refuted
//!   exit 1  fraud ruled
//!   exit 2  refused: malformed posts, usage, or a challenge the posts or the operator's data do not hold. Nothing was
//!           judged
//!   exit 3  this machine failed: the model's commitment or config does not check, evidence could not be built from
//!           its own replay, the referee could not rule, or the transcript could not be written. Nothing was judged
//!   exit 4  the evidence is void: never a ruling, and the move stays owed
//!   exit 5  no valid reveal from the operator's data: the request stays open and the embedder's deadline rules
//!   exit 6  the referee's defect: an unexpected failure while ruling. Nothing was judged
//! ```
//!
//! `--by-layer DIR` plays the same game without the whole model in memory: the replay runs one layer at a time
//! (`kanonic_dispute::by_layer`), its files under `DIR`, and the referee loads only the piece the move needs, as
//! `kanonic verify` does. The defender then answers from its kept trench or from that replay, from the request's start:
//! its snapshots are not read.
//!
//! Run from the repository root.

use kanonic_dispute::adjudicate::Evidence;
use kanonic_dispute::by_layer::{self, Keep, Piece, Replay};
use kanonic_dispute::game::{Game, Outcome, Phase, Target};
use kanonic_dispute::honest::{load_model_at, load_piece_at, MachinePaths};
use kanonic_dispute::layout::TrenchDigests;
use kanonic_dispute::play::{challenger_move, defender_reveal, evidence, target_of, trench_from, Held, Move};
use kanonic_dispute::posts::{replay_posts_kept, Diverged, PostStream, PostsDivergence};
use kanonic_dispute::play::Snapshot;
use kanonic_load::weights::{Globals, LayerHalf};
use kanonic_machine::model::Model;
use kanonic_machine::state::State;
use std::collections::BTreeMap;
use std::path::Path;

const TOOL: &str = "kanonic dispute";

/// The machine a dispute runs on: the whole model in memory, or, with `--by-layer`, one piece of it at a time.
enum Machine<'a> {
    Whole(&'a Model),
    ByLayer(&'a Replay<'a>, &'a MachinePaths),
}

impl Machine<'_> {
    /// The referee's answer to the evidence `submit` hands it: by the whole model, or by the one piece the game `needs`,
    /// loaded for it.
    fn rule<T>(&self, needs: Option<(Vec<usize>, Globals, Option<LayerHalf>)>, submit: impl FnOnce(&Model) -> T) -> T {
        match self {
            Machine::Whole(model) => submit(model),
            Machine::ByLayer(_, paths) => {
                let (layers, globals, half) = needs.expect("evidence is awaited");
                submit(&super::verify::load_referee_model(paths, &layers, &globals, half))
            }
        }
    }
}

/// What a layer-by-layer replay answered, or this process ends by name ([`super::challenge::exit_by_layer`]).
fn answered<T>(r: Result<T, by_layer::ByLayerError>) -> T {
    r.unwrap_or_else(|e| super::challenge::exit_by_layer(e, TOOL))
}

/// **The decision claim's dispute** (spec §8.8): the score is a rule point the game opens on. The challenger replays the
/// claim; a score that differs is the dispute (a wrong tree is a different dispute, not built for decision claims). The
/// defender's evidence is the head's inputs at the last pass, recomputed from the claim's input.
/// **A decision claim's TREE dispute** (spec §8.7's descent, on a decision stream): the same tree,
/// rules and moves as a token claim's. The defender reveals the claim's committed tree; the challenger points at the
/// first difference; the referee rules at the rule point. The defender answers from the operator's kept trench
/// (`--operator`, written by `kanonic claim --trenches-dir`) when it folds to the posted root, else by a replay.
fn decision_tree_dispute(
    a: &BTreeMap<String, String>,
    machine: &Machine<'_>,
    admitted: &super::challenge::AdmittedDecision,
    start: &kanonic_machine::state::State,
    j: u64,
) {
    use kanonic_dispute::game::{Game, Outcome, Phase, Target};
    let mut game = Game::open_decision(&admitted.stream, &admitted.model_root, &admitted.cfg, &admitted.authorized, Target::Trench(j)).unwrap_or_else(|e| {
        eprintln!("the decision trench challenge does not open: {e:?}");
        std::process::exit(2);
    });
    println!("GAME: trench {j}, passes {:?}, opened at a decision trench", game.passes());
    // The challenger's own trench: its replay of the claim's input.
    let trench = |model: &Model, j: u64, what: &str| {
        kanonic_dispute::posts::decision_trench(model, &admitted.request, start, j).unwrap_or_else(|e| {
            eprintln!("the {what}'s replay failed: {e:?}");
            std::process::exit(2);
        })
    };
    let (at_start, own) = match machine {
        Machine::Whole(model) => trench(model, j, "trench"),
        Machine::ByLayer(replay, _) => (State::empty_for(&admitted.cfg), replay.digests(j)),
    };
    // The DEFENDER's: the operator's kept trench (`kanonic claim --trenches-dir`) when it folds to the posted root, else
    // the same replay (anyone can defend a true claim that way). Before, the defender always replayed, so a false tree
    // the operator kept could never be revealed and the game could never rule on it: it ended "no
    // valid reveal" at best.
    let operator = std::path::PathBuf::from(a.get("operator").expect("--operator, checked by main"));
    let posted = (admitted.stream.posts().iter().find(|p| p.index == j).map(|p| p.ops_root))
        .or_else(|| admitted.stream.last().filter(|l| l.index == j).map(|l| l.ops_root))
        .expect("an accepted trench");
    let digests = read_kept_trench(&operator, j, &posted).unwrap_or_else(|| {
        println!("defender: trench {j} by a replay of the claim's input");
        own.clone()
    });
    let prev = match machine {
        Machine::ByLayer(replay, _) => replay.digests_before(j),
        Machine::Whole(_) if j == 1 => TrenchDigests::of_state(start),
        Machine::Whole(model) => trench(model, j - 1, "previous trench").1,
    };
    let mut transcript: Vec<u8> = kanonic_dispute::transcript::encode_target(Target::Trench(j)).to_vec();
    loop {
        match game.phase() {
            Phase::AwaitReveal { node } => {
                let reveal = kanonic_dispute::play::defender_reveal(&game, &digests).map(|r| kanonic_dispute::moves::encode_reveal(&r));
                match reveal.as_ref().map(|r| game.reveal_bytes(r)) {
                    Some(Ok(())) => {
                        let reveal = reveal.unwrap_or_default();
                        println!("reveal {node:?}: {} digest(s), {} bytes", reveal.len() / 32, reveal.len());
                        transcript.extend_from_slice(&reveal);
                    }
                    other => {
                        let why = match other {
                            Some(Err(v)) => format!("{v:?}"),
                            _ => "no digests of this trench's shape".to_string(),
                        };
                        println!("NO VALID REVEAL of {node:?} from the claim's own data ({why}): the request stays open, and the claim loses only if no valid reveal arrives by the embedder's deadline.");
                        std::process::exit(5);
                    }
                }
            }
            Phase::AwaitPoint { branches } => {
                // The challenger points at the first branch that differs from ITS OWN trench; where none does (a forced
                // challenge of an honest trench), it takes the first, the lying challenger's move.
                let i = kanonic_dispute::descent::first_difference(game.shape(), &branches, &own.data()).unwrap_or(0);
                game.point(i).expect("a point at a branch");
                println!("point {i} of {}: {:?}", branches.len(), branches[i].0);
                transcript.extend_from_slice(&kanonic_dispute::transcript::encode_point(i));
            }
            Phase::AwaitEvidence { at } => {
                let ev = match machine {
                    Machine::Whole(model) => evidence(&game, model, &Held { start: &at_start, prev: &prev, digests: &own }),
                    Machine::ByLayer(replay, _) => answered(replay.evidence(&game, &prev, &own)),
                };
                let ev = ev.unwrap_or_else(|| {
                    eprintln!("no evidence could be built at {at:?}");
                    std::process::exit(3);
                });
                let Some(bytes) = kanonic_dispute::moves::encode_evidence(game.cfg(), &ev) else {
                    eprintln!("the evidence at {at:?} holds a value that is not canonical");
                    std::process::exit(3);
                };
                println!("evidence at {at:?}: {} bytes ({} input vector(s))", bytes.len(), ev.inputs.len());
                if let Some((layers, globals, half)) = game.needs() {
                    println!("referee: reads layers {layers:?}{}{}", globals.describe(), half.map_or(String::new(), |h| format!(", the {h:?} half")));
                }
                match machine.rule(game.needs(), |model| game.submit_bytes(model, &bytes)) {
                    Err(f) => super::verify::exit_referee_failure(f),
                    Ok(Err(v)) => {
                        eprintln!("VOID EVIDENCE at {at:?}: {v:?}");
                        std::process::exit(4);
                    }
                    Ok(Ok(_)) => {}
                }
                transcript.extend_from_slice(&bytes);
            }
            Phase::Ruled(outcome) => {
                if let Some(path) = a.get("transcript") {
                    std::fs::write(path, &transcript).unwrap_or_else(|e| {
                        eprintln!("--transcript {path}: {e}");
                        std::process::exit(3);
                    });
                    println!("transcript: {path}, {} bytes", transcript.len());
                }
                match outcome {
                    Outcome::Fraud { trench, at, what } => {
                        println!("FRAUD: trench {trench}, {at:?}: the {what} differs. The claim is false.");
                        std::process::exit(1);
                    }
                    Outcome::Refuted { trench, at } => {
                        println!("REFUTED: trench {trench}, {at:?} reproduces. This challenge fails; it is not a verdict on the claim.");
                        std::process::exit(0);
                    }
                }
            }
        }
    }
}

fn decision_dispute(a: &BTreeMap<String, String>, paths: &MachinePaths, dir: &std::path::Path, post0: &[u8], forced: Option<Target>, files: Option<&Path>) {
    use kanonic_dispute::game::{Outcome, ScoreGame};
    use kanonic_dispute::posts::DecisionDivergence;
    // The forced targets, checked before anything is loaded (a parsed trench must never be dropped, and an incomplete
    // `--force-score` was refused only after the model and the start state were loaded). A decision claim draws no
    // tokens, and the score and a trench are two different challenges.
    let forced_trench = match forced {
        Some(Target::Token(p)) => {
            eprintln!("--force-token {p}: a decision claim draws no tokens (force a trench with --force-trench J, or the score with --force-score P)");
            std::process::exit(2);
        }
        Some(Target::Trench(j)) if a.contains_key("force-score") => {
            eprintln!("--force-trench {j} and --force-score exclude each other");
            std::process::exit(2);
        }
        Some(Target::Trench(j)) => Some(j),
        Some(Target::Score(_)) | None => None,
    };
    // A TRENCH can be disputed as it is published: the reader accepts a prefix, and the replay compares the trenches
    // it holds (the score is the last post's, so a prefix's challenge is a tree challenge).
    let admitted = super::challenge::admit_decision_posts(a, paths, dir, post0, TOOL, false);
    let forced = a.contains_key("force-score");
    if forced {
        if !admitted.stream.is_complete() {
            eprintln!(
                "--force-score: the claim is not ended ({} of {} posts), so its score is not published",
                admitted.stream.posts().len() as u64 + u64::from(admitted.stream.last().is_some()),
                admitted.stream.trenches()
            );
            std::process::exit(2);
        }
        // `--force-score P` names the score's pass; it must be the claim's last (a value is never ignored).
        // The score game opens from the admitted posts alone, so this too needs no model.
        let p: u64 = crate::require_flag(&a, "kanonic dispute", "force-score", "a pass number");
        let game = ScoreGame::open(&admitted.stream, &admitted.model_root, &admitted.cfg, &admitted.authorized).unwrap_or_else(|e| {
            eprintln!("the score challenge does not open: {e:?}");
            std::process::exit(2);
        });
        let last = game.passes().end - 1;
        if p != last {
            eprintln!("--force-score {p}: the score is at the claim's LAST pass ({last})");
            std::process::exit(2);
        }
    }
    let start = super::challenge::decision_start_state(a, &admitted, TOOL);
    let load = |piece: &Piece| load_piece_at(paths, &piece.options());
    let by_layer = files.map(|files| answered(by_layer::replay_decision(&load, &admitted.cfg, files, Keep::Evidence, &admitted.request, &admitted.stream, &start)));
    let model = by_layer.is_none().then(|| load_model_at(paths));
    let machine = match (&by_layer, &model) {
        (Some((replay, _)), _) => Machine::ByLayer(replay, paths),
        (None, model) => Machine::Whole(model.as_ref().expect("the whole model, just loaded")),
    };
    if let Some(j) = forced_trench {
        // The lying challenger at a trench: it opens the tree game there whatever its replay found.
        println!("FORCED: a challenge of {:?}, whatever the replay found", Target::Trench(j));
        decision_tree_dispute(a, &machine, &admitted, &start, j);
        return;
    }
    let found = match (&machine, &by_layer) {
        (Machine::Whole(model), _) => kanonic_dispute::posts::replay_decision(model, &admitted.request, &admitted.stream, &start).unwrap_or_else(|e| {
            eprintln!("the replay was not made: {e:?}");
            std::process::exit(2);
        }),
        (_, found) => found.as_ref().and_then(|(_, found)| found.clone()),
    };
    match (&found, forced) {
        (None, false) => {
            if admitted.stream.is_complete() {
                println!("NO DIVERGENCE: the decision claim replays exactly (every trench and the score). Nothing to dispute.");
            } else {
                println!(
                    "NO DIVERGENCE: the {} published trench(es) replay exactly; the claim is not ended, so its score is \
                     not published and there is nothing to dispute yet.",
                    admitted.stream.posts().len()
                );
            }
            std::process::exit(0);
        }
        (Some(DecisionDivergence::Ops { post }), _) => {
            println!("DIVERGENCE Ops {{ post: {post} }}");
            decision_tree_dispute(a, &machine, &admitted, &start, *post);
        }
        (Some(DecisionDivergence::Score { post, claimed, ours }), _) => {
            println!("DIVERGENCE Score {{ post: {post}, claimed: {claimed:?}, ours: {ours:?} }}");
        }
        (None, true) => println!("FORCED: a challenge of the score, whatever the replay found"),
    }
    let mut game = ScoreGame::open(&admitted.stream, &admitted.model_root, &admitted.cfg, &admitted.authorized).unwrap_or_else(|e| {
        eprintln!("the score challenge does not open: {e:?}");
        std::process::exit(2);
    });
    println!("GAME: trench {}, passes {:?}, opened at the score", game.trench(), game.passes());
    // The defender: the last trench by a replay of the claim's input (the score's evidence is recomputed from it).
    let ev: Evidence = match &machine {
        Machine::Whole(model) => {
            let (_, digests, values) = kanonic_dispute::posts::decision_last_trench(model, &admitted.request, &start).unwrap_or_else(|e| {
                eprintln!("the defender's replay failed: {e:?}");
                std::process::exit(2);
            });
            let prev = TrenchDigests::of_state(&start);
            let own = kanonic_dispute::adjudicate::OwnTrench { data: digests.data(), values: &values, start: &start, prev: prev.data() };
            let q = game.passes().end - 1 - game.passes().start;
            kanonic_dispute::adjudicate::evidence_for_token(game.shape(), &own, game.known(), q)
        }
        Machine::ByLayer(replay, _) => answered(replay.score_evidence(&game)),
    };
    println!("defender: trench {} by a replay of the claim's input", game.trench());
    let Some(bytes) = kanonic_dispute::moves::encode_evidence(game.cfg(), &ev) else {
        eprintln!("the evidence holds a value that is not canonical");
        std::process::exit(3);
    };
    println!("evidence at the score: {} bytes ({} input vector(s))", bytes.len(), ev.inputs.len());
    if let Some((layers, globals, half)) = game.needs() {
        println!("referee: reads layers {layers:?}{}{}", globals.describe(), half.map_or(String::new(), |h| format!(", the {h:?} half")));
    }
    match machine.rule(game.needs(), |model| game.submit_bytes(model, &bytes)).unwrap_or_else(|f| super::verify::exit_referee_failure(f)) {
        Ok(outcome) => {
            // The score game as one transcript: the target (tag 2 and the claim's last pass), then the evidence.
            if let Some(path) = a.get("transcript") {
                let mut t = kanonic_dispute::transcript::encode_target(kanonic_dispute::game::Target::Score(game.passes().end - 1)).to_vec();
                t.extend_from_slice(&bytes);
                std::fs::write(path, &t).unwrap_or_else(|e| {
                    eprintln!("--transcript {path}: {e}");
                    std::process::exit(3);
                });
                println!("transcript: {path}, {} bytes", t.len());
            }
            match outcome {
                Outcome::Fraud { trench, at, what } => {
                    println!("FRAUD: trench {trench}, {at:?}: the {what} differs. The claim is false.");
                    std::process::exit(1);
                }
                Outcome::Refuted { trench, at } => {
                    println!("REFUTED: trench {trench}, {at:?} reproduces. This challenge fails; it is not a verdict on the claim.");
                    std::process::exit(0);
                }
            }
        }
        Err(v) => {
            eprintln!("VOID EVIDENCE: {v:?}");
            std::process::exit(4);
        }
    }
}

/// Trench `j`'s digests as the operator kept them, ONLY when the file is there, parses and folds to the POSTED root
/// (`posted`, the trench's `ops_root`): a kept file that does not is damaged or an earlier run's, no reveal from it can
/// be accepted, and an honest operator must not lose its claim at the deadline for it. Such a file is set aside (said
/// why) and the caller replays instead. A fraudulent operator's file folds to its own posted root, so its lie is what
/// the game sees.
fn read_kept_trench(operator: &Path, j: u64, posted: &[u8; 32]) -> Option<TrenchDigests> {
    let path = operator.join(format!("trench-{j}.bin"));
    let bytes = match kanonic_dispute::honest::read_regular(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            println!("defender: {} cannot be read ({e}): set aside, the trench is replayed", path.display());
            return None;
        }
    };
    let why = match TrenchDigests::from_bytes(&bytes) {
        Some(d) if kanonic_dispute::posts::compute_kept_ops_root(&d) == *posted => {
            println!("defender: trench {j} from {}", path.display());
            return Some(d);
        }
        Some(_) => "does not fold to the posted root",
        None => "does not parse",
    };
    println!("defender: {} {why}: set aside, the trench is replayed", path.display());
    None
}

/// Trench `j` by replay from the operator's nearest snapshot at or before its start, or from the request's start when
/// it kept none: the state at the trench's start, the trench's digests, and what was replayed.
fn replayed_trench(model: &Model, stream: &PostStream, operator: &Path, start: &State, j: u64) -> (State, TrenchDigests, String) {
    let passes = stream.trench_passes(j).expect("an accepted trench");
    let dims = kanonic_dispute::honest::dims_from_config(&model.cfg);
    let mut nearest: Option<u64> = None;
    for entry in std::fs::read_dir(operator).into_iter().flatten().flatten() {
        let name = entry.file_name();
        let at = name.to_str().and_then(|n| n.strip_prefix("snapshot-")).and_then(|n| n.strip_suffix(".bin")).and_then(|n| n.parse::<u64>().ok());
        if let Some(t) = at {
            if t <= passes.start && nearest.is_none_or(|b| t > b) {
                nearest = Some(t);
            }
        }
    }
    let snapshot = nearest.and_then(|t| kanonic_dispute::honest::read_regular(&operator.join(format!("snapshot-{t}.bin"))).ok()).and_then(|b| Snapshot::from_bytes(&b, &dims));
    let (pass, state, what) = match &snapshot {
        Some(s) => (s.pass, &s.state, "the operator's snapshot"),
        None => (0, start, "the request's start"),
    };
    let (at_start, digests) = trench_from(model, stream, pass, state, j).unwrap_or_else(|e| {
        eprintln!("the operator's state at pass {pass} does not reach trench {j}: {e:?}");
        std::process::exit(2);
    });
    (at_start, digests, format!("a replay of passes {pass}..{} from {what}", passes.end))
}

/// Trench `j`'s digests as the defender holds them: the kept file when it folds to the posted root, else a replay. It
/// prints where they came from.
fn defender_digests(machine: &Machine<'_>, stream: &PostStream, operator: &Path, start: &State, j: u64) -> Option<TrenchDigests> {
    let posted = stream.posts().iter().find(|p| p.index == j).expect("an accepted trench").ops_root;
    if let Some(kept) = read_kept_trench(operator, j, &posted) {
        return Some(kept);
    }
    let (digests, source) = match machine {
        Machine::Whole(model) => {
            let (_, digests, source) = replayed_trench(model, stream, operator, start, j);
            (digests, source)
        }
        Machine::ByLayer(replay, _) => (replay.digests(j), "the layer-by-layer replay, from the request's start".to_string()),
    };
    println!("defender: trench {j} by {source}");
    Some(digests)
}

pub fn main() {
    let a = super::challenge::args();
    kanonic_dispute::honest::refuse_unknown_flags(&a, &crate::get_known_flags(&[&["accepted-starts", "by-layer", "force-token", "force-trench", "operator", "posts", "force-score", "start-state", "transcript"][..], crate::RUN_FLAGS].concat()), "kanonic dispute");
    crate::apply_run_flags(&a, "kanonic dispute");
    crate::announce_testing_flags(&a);
    // Every flag value is read here FIRST, before the inputs are required: `--force-score`'s is used
    // only after the posts are admitted.
    let number = |flag: &str| -> Option<u64> { crate::get_flag(&a, "kanonic dispute", flag, "a number") };
    let (force_trench, force_token) = (number("force-trench"), number("force-token"));
    let _: Option<u64> = crate::get_flag(&a, "kanonic dispute", "force-score", "a pass number");
    let files = super::challenge::by_layer_dir(&a, TOOL);
    let paths = MachinePaths::from_args(&a, TOOL);
    eprintln!("kanonic dispute: {}", paths.describe());
    let (true, Some(operator)) = (a.contains_key("posts"), a.get("operator").map(std::path::PathBuf::from)) else {
        eprintln!("usage: kanonic dispute --posts DIR --operator DIR [--start-state FILE] [--accepted-starts FILE] [--force-trench J | --force-token P | --force-score P] [--transcript FILE] [--by-layer DIR] --model DIR --commitment FILE --model-root HEX");
        std::process::exit(2);
    };
    let forced = match (force_trench, force_token) {
        (Some(_), Some(_)) => {
            eprintln!("--force-trench and --force-token exclude each other");
            std::process::exit(2);
        }
        (Some(j), None) => Some(Target::Trench(j)),
        (None, Some(p)) => Some(Target::Token(p)),
        (None, None) => None,
    };
    // A decision claim is its own request kind and post shape: its dispute is the SCORE game (spec §8.8).
    let dir = std::path::PathBuf::from(&a["posts"]);
    let post0 = super::challenge::read_post0(&dir, "kanonic dispute");
    if kanonic_dispute::wire::is_decision_request(&post0) {
        decision_dispute(&a, &paths, &dir, &post0, forced, files.as_deref());
        return;
    }
    // `--force-score` is a decision claim's challenge (spec §8.8): on a token claim it is refused, never ignored.
    if let Some(p) = a.get("force-score") {
        eprintln!("--force-score {p}: this claim is a token claim, which has no score (force a trench or a token instead)");
        std::process::exit(2);
    }
    // A dispute does not wait for the reply's end: the posts accepted so far are what it is about.
    let admitted = super::challenge::admit_posts(&a, &paths, &post0, TOOL, false);
    let stream = &admitted.stream;
    let start = super::challenge::posts_start_state(&a, &admitted, TOOL);
    // The challenger: its own replay of the posts.
    let load = |piece: &Piece| load_piece_at(&paths, &piece.options());
    let by_layer = files.as_deref().map(|files| answered(by_layer::replay_posts(&load, &admitted.cfg, files, Keep::Evidence, stream.request(), stream.posts(), &start)));
    let model = by_layer.is_none().then(|| load_model_at(&paths));
    let own: Option<Diverged> = model.as_ref().and_then(|model| {
        replay_posts_kept(model, stream.request(), stream.posts(), &start).unwrap_or_else(|e| {
            eprintln!("the replay was not made: {e:?}");
            std::process::exit(2);
        })
    });
    let (machine, found): (Machine<'_>, Option<PostsDivergence>) = match (&by_layer, &model) {
        (Some((replay, found)), _) => (Machine::ByLayer(replay, &paths), found.clone()),
        (None, model) => (Machine::Whole(model.as_ref().expect("the whole model, just loaded")), own.as_ref().map(|o| o.divergence.clone())),
    };
    let (target, found) = match (forced, found) {
        (Some(t), _) => {
            println!("FORCED: a challenge of {t:?}, whatever the replay found");
            (t, None)
        }
        (None, Some(d)) => {
            println!("DIVERGENCE {d:?}");
            (target_of(&d), Some(d))
        }
        (None, None) => {
            println!("NO DIVERGENCE: the posts replay exactly. Nothing to dispute.");
            std::process::exit(0);
        }
    };
    let mut game = Game::open(stream, &admitted.model_root, &admitted.cfg, &admitted.authorized, target).unwrap_or_else(|e| {
        eprintln!("the challenge does not open: {e:?}");
        std::process::exit(2);
    });
    let j = game.trench();
    println!("GAME: trench {j}, passes {:?}, opened at {target:?}", game.passes());
    // The game as one artifact: the target, then every move that counted.
    let mut transcript: Vec<u8> = kanonic_dispute::transcript::encode_target(target).to_vec();
    // The honest challenger's move: from what its replay kept of the trench, or from the layer-by-layer replay.
    let honest_move = |game: &Game, found: &PostsDivergence| match &machine {
        Machine::Whole(model) => own.as_ref().and_then(|own| challenger_move(game, model, own)),
        Machine::ByLayer(replay, _) => answered(replay.challenger_move(game, found)),
    };
    // The defender's digests of the trench: read or recomputed when the first reveal is owed.
    let mut defender: Option<Option<TrenchDigests>> = None;
    loop {
        match game.phase() {
            Phase::AwaitReveal { node } => {
                let digests = defender.get_or_insert_with(|| defender_digests(&machine, stream, &operator, &start, j));
                let reveal = digests.as_ref().and_then(|d| defender_reveal(&game, d)).map(|r| kanonic_dispute::moves::encode_reveal(&r));
                match reveal.as_ref().map(|r| game.reveal_bytes(r)) {
                    Some(Ok(())) => {
                        let reveal = reveal.unwrap_or_default();
                        println!("reveal {node:?}: {} digest(s), {} bytes", reveal.len() / 32, reveal.len());
                        transcript.extend_from_slice(&reveal);
                    }
                    other => {
                        let why = match other {
                            Some(Err(v)) => format!("{v:?}"),
                            _ => "no digests of this trench's shape".to_string(),
                        };
                        println!("NO VALID REVEAL of {node:?} from the operator's data ({why}): the request stays open, and the claim loses only if no valid reveal arrives by the embedder's deadline.");
                        std::process::exit(5);
                    }
                }
            }
            Phase::AwaitPoint { branches } => {
                // The honest challenger's move; the lying one takes the first branch.
                let mv = match &found {
                    Some(d) => honest_move(&game, d),
                    None => Some(Move::Point(0)),
                };
                match mv {
                    Some(Move::Point(i)) if i < branches.len() => {
                        game.point(i).expect("a point at a branch");
                        println!("point {i} of {}: {:?}", branches.len(), branches[i].0);
                        transcript.extend_from_slice(&kanonic_dispute::transcript::encode_point(i));
                    }
                    Some(Move::PointToken(p)) => {
                        game.point_token(p).expect("a token drawn in this trench");
                        println!("token finish: the token drawn at pass {p}, from the transcript");
                        transcript.extend_from_slice(&kanonic_dispute::transcript::encode_token_finish(p));
                    }
                    _ => {
                        eprintln!("the challenger has no move: the revealed branches are its own");
                        std::process::exit(2);
                    }
                }
            }
            Phase::AwaitEvidence { at } => {
                let ev = match &found {
                    Some(d) => match honest_move(&game, d) {
                        Some(Move::Evidence(e)) => Some(e),
                        _ => None,
                    },
                    None => {
                        // The lying challenger has nothing to prove. The defender's evidence refutes it: the state at
                        // the trench's start by replay, and the digests of this trench and the one before.
                        let (at_start, replayed) = match &machine {
                            Machine::Whole(model) => {
                                let (at_start, replayed, source) = replayed_trench(model, stream, &operator, &start, j);
                                println!("defender: the state at trench {j}'s start by {source}");
                                (at_start, replayed)
                            }
                            Machine::ByLayer(replay, _) => (start.clone(), replay.digests(j)),
                        };
                        let posted = stream.posts().iter().find(|p| p.index == j).expect("an accepted trench").ops_root;
                        let digests = read_kept_trench(&operator, j, &posted).unwrap_or(replayed);
                        // Before trench 1 the state is the start's own.
                        let prev = if j == 1 { Some(TrenchDigests::of_state(&at_start)) } else { defender_digests(&machine, stream, &operator, &start, j - 1) };
                        prev.and_then(|prev| match &machine {
                            Machine::Whole(model) => evidence(&game, model, &Held { start: &at_start, prev: &prev, digests: &digests }),
                            Machine::ByLayer(replay, _) => answered(replay.evidence(&game, &prev, &digests)),
                        })
                    }
                };
                let Some(ev) = ev else {
                    eprintln!("no evidence could be built at {at:?}");
                    std::process::exit(3);
                };
                let siblings: usize = ev.inputs.iter().map(|i| i.siblings.len()).sum::<usize>() + ev.pre.as_ref().map_or(0, |p| p.siblings.len());
                let Some(bytes) = kanonic_dispute::moves::encode_evidence(game.cfg(), &ev) else {
                    eprintln!("the evidence at {at:?} holds a value that is not canonical");
                    std::process::exit(3);
                };
                println!(
                    "evidence at {at:?}: {} bytes ({} input vector(s), {siblings} sibling digest(s), {})",
                    bytes.len(),
                    ev.inputs.len(),
                    if ev.pre.is_some() { "and the layer's state at the trench's start" } else { "no state" }
                );
                if let Some((layers, globals, half)) = game.needs() {
                    println!("referee: reads layers {layers:?}{}{}", globals.describe(), half.map_or(String::new(), |h| format!(", the {h:?} half")));
                }
                match machine.rule(game.needs(), |model| game.submit_bytes(model, &bytes)) {
                    Err(f) => super::verify::exit_referee_failure(f),
                    Ok(Err(v)) => {
                        eprintln!("VOID EVIDENCE at {at:?}: {v:?}");
                        std::process::exit(4);
                    }
                    Ok(Ok(_)) => {}
                }
                transcript.extend_from_slice(&bytes);
            }
            Phase::Ruled(outcome) => {
                println!("reveals: {}", game.reveals());
                if let Some(path) = a.get("transcript") {
                    std::fs::write(path, &transcript).unwrap_or_else(|e| {
                        eprintln!("--transcript {path}: {e}");
                        std::process::exit(3);
                    });
                    println!("transcript: {path}, {} bytes", transcript.len());
                }
                match outcome {
                    Outcome::Fraud { trench, at, what } => {
                        println!("FRAUD: trench {trench}, {at:?}: the {what} differs. The claim is false.");
                        std::process::exit(1);
                    }
                    Outcome::Refuted { trench, at } => {
                        println!("REFUTED: trench {trench}, {at:?} reproduces. This challenge fails; it is not a verdict on the claim.");
                        std::process::exit(0);
                    }
                }
            }
        }
    }
}
