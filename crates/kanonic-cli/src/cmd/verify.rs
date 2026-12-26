//! The third role: rule on a game's transcript, holding one piece of the model.
//!
//! A transcript (`kanonic_dispute::transcript`, written by `kanonic dispute --transcript`) is a game's target and the
//! bytes of every move that counted. This process reads the posts and the transcript, derives from the moves which
//! piece of the model the last one needs (half of one layer, or the embedding and the head), loads ONLY that piece, and
//! replays the game: the ruling is the game's own. It never opens an operator file or a challenger's replay.
//!
//! ```text
//! kanonic verify --posts DIR --transcript FILE [--accepted-starts FILE] [--gpu PTX|host]
//!                (--model DIR --commitment FILE --model-root HEX | --weights DIR --model-root HEX [--keep DIR])
//!   exit 0  REFUTED: the challenge the transcript records fails. It is not a verdict on the claim.
//!   exit 1  FRAUD: the transcript replays to a ruling of fraud. The claim is false.
//!   exit 2  REFUSED: a flag, the posts (malformed, or not a claim this verifier admits) or the transcript file (not
//!           there, or unreadable). Nothing was judged: no ruling and no void
//!   exit 3  COULD NOT RULE: this machine failed: the weights the rule reads could not be fetched and checked, the
//!           model or its config does not load, its commitment does not check, or the transcript does not fit in
//!           memory. No ruling and no void
//!   exit 4  VOID: the transcript does not replay exactly. Never a ruling: the move it carries stays owed
//!   exit 6  REFEREE DEFECT: an unexpected failure while ruling (an internal assertion, a bug). No legitimate path
//!           leads here. No ruling and no void: hold the dispute and confirm on an independent CPU referee
//! ```
//!
//! `--weights DIR` is a referee that keeps no weights: the model package (`commit.json`, the Merkle nodes
//! file) and every byte of the weights come from that untrusted directory, checked against the TRUSTED `--model-root
//! HEX` (no `--model`, no `--commitment`). Bytes that do not check give exit 3, never a ruling and never a void. With
//! `--keep DIR` the package and the model's small files (`config.json`, the index) are KEPT there: checked at
//! every use, fetched only when a kept copy is absent or fails; without it nothing is kept (no default
//! location). The weights are fetched for every ruling.
//!
//! `--gpu PTX|host` is the referee's choice of where the rule runs: the GPU, or the host device that checks the
//! GPU backend's bookkeeping. The GPU's answer counts only when it is a ruling. On anything else (a device error, memory
//! it refuses, any other failure of its run, a void) `adjudicate` runs the WHOLE rule again on this CPU, and the CPU's
//! answer is the verifier's, with the same exit codes. A weight source that fails is not the GPU's failure: the CPU
//! reads the same sources, so the referee could not rule (exit 3) without a rerun. A GPU that does not open: the CPU
//! rules. A line says which ran:
//! ```text
//!   verifier: ruled on the GPU
//!   verifier: the CPU's run decides: the GPU's run gave no ruling (WHY)
//! ```
//!
//! Run from the repository root.

use kanonic_dispute::game::Outcome;

/// The head read before the transcript's bound is derived: a game's target and every move fit far below this (a
/// move is a reveal of `Game::reveal_len` bytes or a 9-byte point, and the game derives a bounded number of them).
const TRANSCRIPT_HEAD_BYTES: usize = 1 << 20;

/// A transcript's bytes, bounded by the size the GAME derives from its target and moves. The head is read first (the
/// target and the moves), `derive` returns the transcript's exact total length for those moves, and the file must be
/// that long. On the SAME descriptor the reader consumes at most `max(head, derived) + 1` bytes: the head (1 MiB) for
/// a short file or a short derived total, and one byte past the derived total to see whether more are left (no
/// stat-then-read race, and no constant ceiling that would refuse evidence the game itself derives).
///
/// ONE vector: the head is truncated to what was read and the tail is appended to it, so no head copy and tail copy are
/// alive together (two copies would be 3.5 GB at the 1.75 GB example). The returned
/// buffer's LENGTH is the file's own (≤ the derived total); its CAPACITY is at least the file's length after a
/// successful reservation, not necessarily exactly it (a 32-byte file keeps the head's 1 MiB, and growth may double) —
/// a distinction that matters. The room for the tail is reserved from the file's own length when
/// its metadata is available, and from the derived total when it is not; an unholdable length is a named refusal
/// before the tail, while the fixed 1 MiB head is an infallible allocation and a successful reservation does not
/// promise physical memory.
#[derive(Debug)]
struct TranscriptLayout {
    layers: Vec<usize>,
    globals: kanonic_load::weights::Globals,
    half: Option<kanonic_load::weights::LayerHalf>,
    /// The moves' byte count and the evidence's exact length, kept with the buffer (the caller only needs the piece).
    #[allow(dead_code)]
    prefix: u64,
    #[allow(dead_code)]
    expected: u64,
}

type HeadNeeds = (Vec<usize>, kanonic_load::weights::Globals, Option<kanonic_load::weights::LayerHalf>, u64, usize);

/// Read the transcript through ONE already-open, read-only handle. `len` is the metadata snapshot (the same file), and
/// `after_metadata` is the deterministic test checkpoint: the ordinary entry passes a no-op, a unit test a writer on its
/// own disposable copy. The verifier only ever READS its input; the bytes it rules on are the bytes it captured.
fn read_transcript<R: std::io::Read>(
    read: &mut R,
    path: &str,
    len: Option<u64>,
    after_metadata: &mut dyn FnMut(),
    derive: impl Fn(&[u8]) -> Result<HeadNeeds, String>,
) -> Result<(Vec<u8>, TranscriptLayout), String> {
    use std::io::Read;
    let mut head = vec![0u8; TRANSCRIPT_HEAD_BYTES];
    let mut n = 0usize;
    while n < head.len() {
        match read.read(&mut head[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                eprintln!("--transcript {path}: {e}");
                std::process::exit(2);
            }
        }
    }
    // ONE preflight: the head's own `needs_*_with_size` supplies the piece, the evidence's exact length and the bytes
    // left in the head. The layout is carried to the caller; the moves are never replayed for a second preflight.
    let (layers, globals, half, expected, left) = derive(&head[..n])?;
    let prefix = n.checked_sub(left).ok_or_else(|| "the moves' length exceeds the head".to_string())? as u64;
    let max = derived_transcript_len(&head[..n], expected, left)?;
    let len = len.unwrap_or(max);
    if len > max {
        return Err(format!(
            "the file is {len} bytes; the game derives {max} from its target and moves (bytes left over). Refused before reading the rest"
        ));
    }
    // The deterministic checkpoint (a test's writer on its own copy); the ordinary verifier has no writer.
    after_metadata();
    // ONE buffer: keep the head, append the tail to it.
    head.truncate(n);
    let extra = len.saturating_sub(n as u64);
    let Ok(extra) = usize::try_from(extra) else {
        eprintln!("--transcript {path}: {len} bytes does not fit this process's address space");
        std::process::exit(3);
    };
    if head.try_reserve(extra).is_err() {
        eprintln!("--transcript {path}: {len} bytes does not fit in this process's memory");
        std::process::exit(3);
    }
    // The read cap in widened arithmetic: max(1 MiB head, derived total) + 1. `max` is a checked u64, so the add saturates at the edge rather than wrapping.
    let want = max.saturating_sub(n as u64).saturating_add(1);
    (&mut *read).take(want).read_to_end(&mut head).unwrap_or_else(|e| {
        eprintln!("--transcript {path}: {e}");
        std::process::exit(2);
    });
    if head.len() as u64 > max {
        return Err(format!(
            "the file is {} bytes; the game derives {max} from its target and moves (bytes left over)",
            head.len()
        ));
    }
    let actual = (head.len() as u64).saturating_sub(prefix);
    if actual != expected {
        return Err(format!("the last move is {actual} bytes; the game derives {expected}"));
    }
    Ok((head, TranscriptLayout { layers, globals, half, prefix, expected }))
}

/// The game's own total length: the moves' bytes (`head.len() - left`) plus the evidence's exact size. A total past
/// u64 is a refusal by name, never a wrapped bound.
fn derived_transcript_len(head: &[u8], expected: u64, left: usize) -> Result<u64, String> {
    let moves = (head.len() - left) as u64;
    moves.checked_add(expected).ok_or_else(|| format!("the moves' {moves} bytes and the evidence's derived {expected} do not fit a u64"))
}

/// **The referee's failure** ([`kanonic_dispute::adjudicate::RefereeFailure`]): neither a ruling nor a void, and it
/// judges nothing. Its exit code and the line printed: it could not rule, exit 3; an unexpected failure while ruling, a
/// defect, exit 6.
pub(super) fn get_referee_failure_exit(f: &kanonic_dispute::adjudicate::RefereeFailure) -> (i32, String) {
    use kanonic_dispute::adjudicate::RefereeFailure;
    match f {
        RefereeFailure::Unavailable(why) => {
            (3, format!("COULD NOT RULE: {why}. No ruling and no void: the same move goes to a referee that can rule."))
        }
        RefereeFailure::Unexpected(why) => (
            6,
            format!(
                "REFEREE DEFECT: an unexpected failure while ruling ({why}). No ruling and no void: hold the dispute, \
                 both clocks stopped, and confirm on an independent CPU referee."
            ),
        ),
    }
}

/// [`get_referee_failure_exit`]: the line on stdout, and the process exits with its code.
pub(super) fn exit_referee_failure(f: kanonic_dispute::adjudicate::RefereeFailure) -> ! {
    let (code, line) = get_referee_failure_exit(&f);
    println!("{line}");
    std::process::exit(code)
}

pub fn main() {
    // The referee's own weight sources failing while the model LOADS is not a ruling and not a void: it could not rule
    // (exit 3). During the ruling the game's entry points return the failure typed (`exit_referee_failure`).
    let ran = std::panic::catch_unwind(verify_main);
    if let Err(e) = ran {
        match e.downcast_ref::<kanonic_load::files::Unavailable>() {
            Some(u) => {
                println!("COULD NOT RULE: the weights for this rule could not be fetched and checked ({}). No ruling and no void.", u.0);
                std::process::exit(3);
            }
            None => std::panic::resume_unwind(e),
        }
    }
}

fn verify_main() {
    let a = super::challenge::args();
    // An unread flag is REFUSED. The machine: --model, --commitment and --model-root (a trusted checkpoint), or
    // --weights DIR and --model-root (the fetched and checked files). No default.
    kanonic_dispute::honest::refuse_unknown_flags(&a, &[&["accepted-starts", "gpu", "gpu-test-vectors", "keep", "posts", "transcript", "weights"][..], crate::RUN_FLAGS, super::gpu::DEVICE_FLAGS].concat(), "kanonic verify");
    crate::apply_run_flags(&a, "kanonic verify");
    super::gpu::refuse_vectors_without_a_ptx(&a, "kanonic verify");
    let machine = match a.get("weights") {
        Some(w) => {
            if a.contains_key("model") || a.contains_key("commitment") {
                eprintln!("kanonic verify: --weights DIR takes the trusted --model-root HEX, and no --model or --commitment (the package comes from DIR, checked against the root)");
                std::process::exit(2);
            }
            let root = crate::require_flag::<crate::Hex32>(&a, "kanonic verify", "model-root", "64 hex characters").0;
            kanonic_dispute::honest::MachinePaths { keep: a.get("keep").map(Into::into), ..kanonic_dispute::honest::MachinePaths::fetched(root, w.into()) }
        }
        None if a.contains_key("keep") => {
            eprintln!("kanonic verify: --keep DIR is where a referee with --weights keeps the model's package; it takes --weights");
            std::process::exit(2);
        }
        None => kanonic_dispute::honest::MachinePaths::from_args(&a, "kanonic verify"),
    };
    eprintln!("kanonic verify: {}", machine.describe());
    let (true, Some(path)) = (a.contains_key("posts"), a.get("transcript")) else {
        eprintln!("usage: kanonic verify --posts DIR --transcript FILE [--accepted-starts FILE] [--gpu PTX|host] (--model DIR --commitment FILE --model-root HEX | --weights DIR --model-root HEX [--keep DIR])");
        std::process::exit(2);
    };
    // A decision claim's transcript is tag 0 (its trench, the same descent) or tag 2 (its score game, spec §8.8): one
    // reader, whose target dispatch picks the game.
    let dir = std::path::PathBuf::from(&a["posts"]);
    let post0 = super::challenge::read_post0(&dir, "kanonic verify");
    if kanonic_dispute::wire::is_decision_request(&post0) {
        verify_decision(&a, &machine, path, &post0);
        return;
    }
    // A dispute does not wait for the reply's end: the posts accepted so far are what the game was about.
    let admitted = super::challenge::admit_posts(&a, &machine, &post0, "kanonic verify", false);
    let (stream, cfg, authorized, root) = (&admitted.stream, &admitted.cfg, &admitted.authorized, &admitted.model_root);
    let mut transcript = kanonic_dispute::honest::open_regular(std::path::Path::new(path)).unwrap_or_else(|e| {
        eprintln!("--transcript {path}: {e}");
        std::process::exit(2);
    });
    let len = transcript.metadata().ok().map(|m| m.len());
    let (bytes, layout) = read_transcript(&mut transcript, path, len, &mut || {}, |head| {
        kanonic_dispute::transcript::needs_with_size(stream, root, cfg, authorized, head)
            .unwrap_or_else(|f| exit_referee_failure(f))
            .map_err(|e| format!("{e:?}"))
    })
    .unwrap_or_else(|e| {
        println!("VOID TRANSCRIPT: {e}. It does not replay, so it rules nothing.");
        std::process::exit(4);
    });
    let TranscriptLayout { layers, globals, half, .. } = layout;
    let void = |e: kanonic_dispute::transcript::TranscriptVoid| -> ! {
        println!("VOID TRANSCRIPT: {e:?}. It does not replay, so it rules nothing.");
        std::process::exit(4);
    };
    println!(
        "verifier: {} bytes of transcript; loads layers {layers:?}{}{}",
        bytes.len(),
        globals.describe(),
        half.map_or(String::new(), |h| format!(", the {h:?} half"))
    );
    let mut model = load_referee_model(&machine, &layers, &globals, half);
    // What was loaded, read back from the model's own tensor names.
    println!("verifier: holds {}", held(&model));
    let calls = referee_backend(&a, &mut model);
    let ruled = kanonic_dispute::transcript::verify(stream, root, cfg, authorized, &model, &bytes);
    print_run(&model, &calls);
    match ruled.unwrap_or_else(|f| exit_referee_failure(f)).unwrap_or_else(|e| void(e)) {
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

/// **A decision claim's transcript**: tag 0 (its trench) or tag 2 (its score game and the claim's last pass), then the
/// evidence; `needs_decision_with_size` dispatches on the target's tag. A tag-1 token finish is VOID: a decision claim
/// draws no tokens and `Game::open_decision` refuses a `Token` target.
fn verify_decision(a: &std::collections::BTreeMap<String, String>, machine: &kanonic_dispute::honest::MachinePaths, path: &str, post0: &[u8]) {
    let dir = std::path::PathBuf::from(&a["posts"]);
    // A transcript about a published trench replays from a PREFIX: the claim need not have ended.
    let admitted = super::challenge::admit_decision_posts(a, machine, &dir, post0, "kanonic verify", false);
    let (stream, cfg, authorized, root) = (&admitted.stream, &admitted.cfg, &admitted.authorized, &admitted.model_root);
    let mut transcript = kanonic_dispute::honest::open_regular(std::path::Path::new(path)).unwrap_or_else(|e| {
        eprintln!("--transcript {path}: {e}");
        std::process::exit(2);
    });
    let len = transcript.metadata().ok().map(|m| m.len());
    let (bytes, layout) = read_transcript(&mut transcript, path, len, &mut || {}, |head| {
        kanonic_dispute::transcript::needs_decision_with_size(stream, root, cfg, authorized, head)
            .unwrap_or_else(|f| exit_referee_failure(f))
            .map_err(|e| format!("{e:?}"))
    })
    .unwrap_or_else(|e| {
        println!("VOID TRANSCRIPT: {e}. It does not replay, so it rules nothing.");
        std::process::exit(4);
    });
    let TranscriptLayout { layers, globals, half, .. } = layout;
    let void = |e: kanonic_dispute::transcript::TranscriptVoid| -> ! {
        println!("VOID TRANSCRIPT: {e:?}. It does not replay, so it rules nothing.");
        std::process::exit(4);
    };
    println!(
        "verifier: {} bytes of decision transcript; loads layers {layers:?}{}{}",
        bytes.len(),
        globals.describe(),
        half.map_or(String::new(), |h| format!(", the {h:?} half"))
    );
    let mut model = load_referee_model(machine, &layers, &globals, half);
    println!("verifier: holds {}", held(&model));
    let calls = referee_backend(a, &mut model);
    let ruled = kanonic_dispute::transcript::verify_decision(stream, root, cfg, authorized, &model, &bytes);
    print_run(&model, &calls);
    match ruled.unwrap_or_else(|f| exit_referee_failure(f)).unwrap_or_else(|e| void(e)) {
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

/// **`--gpu PTX|host`, the referee's choice**: the model's work goes to the GPU backend, over the CUDA device
/// the PTX opens or over the host device. A card is opened with `--gpu-test-vectors DIR` and serves only after it is
/// qualified on those test vector sets. A device that does not open, or is not qualified, is said, and the CPU rules. Returns the host
/// device's memory-call counter (`--gpu host`), which [`print_run`] reports.
fn referee_backend(a: &std::collections::BTreeMap<String, String>, model: &mut kanonic_machine::model::Model) -> Option<std::rc::Rc<std::cell::Cell<u64>>> {
    use kanonic_gpu::backend::GpuBackend;
    match a.get("gpu").map(String::as_str) {
        None => None,
        Some("host") => {
            let dev = super::gpu::host_device();
            let calls = dev.calls();
            model.set_backend(Box::new(GpuBackend::build(dev, super::gpu::gpu_options(a, "kanonic verify"))));
            println!("verifier: rules on the GPU backend over the host device");
            Some(calls)
        }
        Some(ptx) => {
            match super::gpu::open_card(a, ptx) {
                Ok(dev) => {
                    let b = GpuBackend::build(dev, super::gpu::gpu_options(a, "kanonic verify"));
                    println!("verifier: rules on the GPU {}", b.device_name());
                    model.set_backend(Box::new(b));
                }
                Err(e) => println!("verifier: the GPU did not open ({e}); ruling on the CPU"),
            }
            None
        }
    }
}

/// Which path decided the rule ([`kanonic_machine::model::Model::backend_run`]), and the host device's memory calls.
fn print_run(model: &kanonic_machine::model::Model, calls: &Option<std::rc::Rc<std::cell::Cell<u64>>>) {
    use kanonic_machine::model::BackendRun;
    if model.has_backend() {
        match model.backend_run() {
            BackendRun::Backend => println!("verifier: ruled on the GPU"),
            BackendRun::CpuAfterBackend(why) => println!("verifier: the CPU's run decides: the GPU's run gave no ruling ({why})"),
            BackendRun::Cpu => println!("verifier: no rule ran"),
        }
    }
    if let Some(c) = calls {
        println!("verifier: the host device made {} memory calls", c.get());
    }
}

/// A description of what a verifier's model holds, from its tensor names: `layer L's attention only`, `layer L's FFN
/// only`, `the embedding and head only`, or a plain listing of anything else (several layers, both halves, the globals
/// beside a layer).
/// The referee's model, through `kanonic-api`: exactly the piece the transcript needs, from the trusted
/// checkpoint or from the fetched and checked files. A model that does not load (outside the load bound, a file the
/// loader refuses) is "could not rule", exit 3: no ruling and no void, never a panic.
pub(super) fn load_referee_model(
    machine: &kanonic_dispute::honest::MachinePaths,
    layers: &[usize],
    globals: &kanonic_api::Globals,
    half: Option<kanonic_api::LayerHalf>,
) -> kanonic_machine::model::Model {
    let needs = kanonic_api::Needs { layers: layers.to_vec(), globals: globals.clone(), half };
    let loaded = match &machine.weights {
        None => kanonic_api::load_verifier_model(&kanonic_api::VerifierPaths { checkpoint: machine.ckpt.clone() }, &needs),
        Some(_) => kanonic_api::load_verifier_model_from(machine.verified(), &needs),
    };
    loaded.unwrap_or_else(|e| {
        println!("COULD NOT RULE: the referee's model does not load ({e}). No ruling and no void.");
        std::process::exit(3)
    })
}

fn held(model: &kanonic_machine::model::Model) -> String {
    use kanonic_load::weights::{layer_half, layer_index, LayerHalf};
    use std::collections::BTreeSet;
    let names = model.weights.tensors.keys().map(String::as_str).chain(model.weights.lazy.iter().flat_map(|z| z.names().map(String::as_str)));
    let (mut layers, mut halves, mut embedding, mut head) = (BTreeSet::new(), BTreeSet::new(), false, false);
    for n in names {
        match layer_index(n) {
            Some(l) => {
                layers.insert(l);
                halves.insert(match layer_half(n) {
                    Some(LayerHalf::Attn) => "attention",
                    Some(LayerHalf::Ffn) => "FFN",
                    None => "unplaced",
                });
            }
            None if n == kanonic_load::weights::EMBED_TOKENS => embedding = true,
            None => head = true,
        }
    }
    let rows: Vec<usize> = model.weights.embed_rows.iter().flat_map(|r| r.rows.keys().copied()).collect();
    let globals = match (embedding, head, rows.is_empty()) {
        (true, true, _) => "the embedding and head".to_string(),
        (true, false, _) => "the embedding".to_string(),
        (false, true, true) => "the head".to_string(),
        (false, true, false) => format!("the head and embedding row(s) {rows:?}"),
        (false, false, false) => format!("embedding row(s) {rows:?}"),
        (false, false, true) => String::new(),
    };
    match (layers.iter().copied().collect::<Vec<_>>().as_slice(), halves.iter().copied().collect::<Vec<_>>().as_slice(), globals.is_empty()) {
        ([], _, false) => format!("{globals} only"),
        ([l], [h], true) => format!("layer {l}'s {h} only"),
        _ => format!("layers {layers:?} ({}){}", halves.iter().copied().collect::<Vec<_>>().join(", "), if globals.is_empty() { String::new() } else { format!(" and {globals}") }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The referee's failure has its own exits** (`docs/cli.md`): could not rule is 3, `COULD NOT RULE`; a defect is
    /// 6, `REFEREE DEFECT`, with its hint in the line. `verify` and `dispute` exit through this one mapping on every
    /// `Err` of a ruling or a preflight. The binary reaches 3 through this mapping when a weight source fails inside
    /// the rule (`tests/dispute.rs`, `a_referee_whose_source_fails_during_the_rule_could_not_rule`); no build carries
    /// a trigger for a 6: so both codes are pinned here, and the real wrapper's print and exit in a child process (the
    /// next test).
    #[test]
    fn a_referee_failure_exits_3_when_it_could_not_rule_and_6_on_a_defect() {
        use kanonic_dispute::adjudicate::RefereeFailure;
        let (code, line) = get_referee_failure_exit(&RefereeFailure::Unavailable("no source served the range".into()));
        assert!(code == 3 && line.starts_with("COULD NOT RULE: no source served the range."), "could not rule: {code}: {line}");
        let (code, line) = get_referee_failure_exit(&RefereeFailure::Unexpected("an internal assertion".into()));
        assert!(code == 6 && line.starts_with("REFEREE DEFECT: ") && line.contains("(an internal assertion)"), "a defect: {code}: {line}");
        assert!(!line.contains("VOID") && !line.contains("FRAUD") && !line.contains("REFUTED"), "a defect names no outcome: {line}");
    }

    /// **The exit wrapper itself, in a child process** ([`exit_referee_failure`]): its real print and exit, observed as
    /// the child's status and stdout, 3 for could not rule and 6 for a defect. The test runs this test binary again on
    /// this one test, with the failure to exit through as an extra argument; in that child it never returns.
    #[test]
    fn the_exit_wrapper_exits_with_the_mapped_code_in_a_child_process() {
        use kanonic_dispute::adjudicate::RefereeFailure;
        const NAME: &str = "cmd::verify::tests::the_exit_wrapper_exits_with_the_mapped_code_in_a_child_process";
        match std::env::args().find(|a| a.starts_with("child-exit:")).as_deref() {
            Some("child-exit:unavailable") => exit_referee_failure(RefereeFailure::Unavailable("no source served the range".into())),
            Some("child-exit:unexpected") => exit_referee_failure(RefereeFailure::Unexpected("an internal assertion".into())),
            Some(other) => panic!("an unknown child mode: {other}"),
            None => {}
        }
        let cases = [
            ("child-exit:unavailable", 3, "COULD NOT RULE: no source served the range. No ruling and no void"),
            ("child-exit:unexpected", 6, "REFEREE DEFECT: an unexpected failure while ruling (an internal assertion)."),
        ];
        for (mode, code, line) in cases {
            let out = std::process::Command::new(std::env::current_exe().expect("this test binary"))
                .args([NAME, "--exact", "--nocapture", "--test-threads=1", mode])
                .output()
                .expect("run the child");
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.code() == Some(code) && stdout.contains(line), "{mode}: exit {:?}: {stdout}", out.status.code());
        }
    }

    /// **The derived total is checked at the u64 edge.** Small totals are exact; a total of exactly
    /// `u64::MAX` is representable and allowed; one more is a refusal by name, never a wrapped bound.
    #[test]
    fn the_derived_total_is_checked_at_the_u64_edge() {
        let head = [0u8; 10];
        assert_eq!(derived_transcript_len(&head, 5, 2), Ok(13));
        assert_eq!(derived_transcript_len(&head, 0, 10), Ok(0));
        assert_eq!(derived_transcript_len(&head, u64::MAX - 10, 0), Ok(u64::MAX), "the edge itself fits");
        let past = derived_transcript_len(&head, u64::MAX - 9, 0);
        assert!(past.as_ref().is_err_and(|e| e.contains("do not fit a u64")), "one past the edge: {past:?}");
        assert!(derived_transcript_len(&head, u64::MAX, 3).is_err(), "a total that would wrap far");
    }

    /// A reader that counts the bytes it actually delivers: the observation the byte-bound table uses.
    struct CountingReader<R> {
        inner: R,
        delivered: u64,
    }
    impl<R: std::io::Read> std::io::Read for CountingReader<R> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.inner.read(buf)?;
            self.delivered += n as u64;
            Ok(n)
        }
    }

    fn fresh(name: &str) -> (std::path::PathBuf, std::path::PathBuf) {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).expect("a clock").as_nanos();
        let dir = std::env::temp_dir().join(format!("kanonic-reader-{}-{}-{stamp}", std::process::id(), name));
        std::fs::create_dir(&dir).expect("a fresh temp dir");
        let p = dir.join("transcript.bin");
        (dir, p)
    }

    fn derive_for(expected: u64) -> impl Fn(&[u8]) -> Result<HeadNeeds, String> {
        move |head: &[u8]| Ok((Vec::new(), kanonic_load::weights::Globals::None, None, expected, head.len() - 16))
    }

    /// The reader on a file LARGER than its 1 MiB head, with a derived total equal to the file's own: the head and the
    /// tail are one buffer and the bytes come back exactly. With several extra bytes appended after the metadata, the
    /// bounded read still delivers exactly N+1, never the whole appended tail.
    #[test]
    fn a_transcript_above_the_head_is_read_into_one_buffer() {
        let (dir, p) = fresh("sixteen");
        let n = 16usize << 20;
        let original = vec![7u8; n];
        std::fs::write(&p, &original).expect("the file");
        let f = std::fs::File::open(&p).expect("open");
        let len = f.metadata().expect("metadata").len();
        let mut counter = CountingReader { inner: f, delivered: 0 };
        let (b, layout) = read_transcript(&mut counter, p.to_str().expect("utf-8"), Some(len), &mut || {}, derive_for((n - 16) as u64))
            .expect("the file reads");
        assert_eq!((layout.prefix, layout.expected), (16, (n - 16) as u64));
        assert_eq!(counter.delivered, n as u64, "exactly the file's bytes");
        assert_eq!(b, original, "the whole file, byte for byte");
        assert!(b.capacity() >= n, "one allocation grew to hold the file");
        // Several extra bytes after the metadata: N+1 delivered, not N+8192.
        std::fs::write(&p, &original).expect("the file again");
        let f = std::fs::File::open(&p).expect("open");
        let len = f.metadata().expect("metadata").len();
        let mut counter = CountingReader { inner: f, delivered: 0 };
        let path = p.clone();
        let mut after = move || {
            use std::io::Write;
            let mut w = std::fs::OpenOptions::new().append(true).open(&path).expect("append");
            w.write_all(&vec![0u8; 8192]).expect("write the extra bytes");
        };
        let e = read_transcript(&mut counter, p.to_str().expect("utf-8"), Some(len), &mut after, derive_for((n - 16) as u64))
            .expect_err("the excess is refused");
        assert!(e.contains("bytes left over"), "{e}");
        assert_eq!(counter.delivered, n as u64 + 1, "exactly one byte past the derived total");
        assert_eq!(std::fs::metadata(&p).expect("metadata").len(), n as u64 + 8192, "the file grew by 8,192");
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_dir(&dir);
    }

    /// **The byte-bound table:** a 16-byte prefix and 2,097,152 evidence bytes give N = 2,097,168.
    /// No change delivers exactly N; 8,192 appended delivers exactly N+1 (the one-byte probe, not the tail); 37 removed
    /// delivers N−37 and reports 2,097,115 evidence bytes against 2,097,152. Each case opens one reader and seeks zero.
    #[test]
    fn the_bounded_read_delivers_exactly_one_byte_past_the_derived_total() {
        let n = 16usize + 2_097_152;
        let expected = 2_097_152u64;
        let original = vec![7u8; n];
        let read = |p: &std::path::Path, after: &mut dyn FnMut()| {
            let f = std::fs::File::open(p).expect("open");
            let len = f.metadata().expect("metadata").len();
            let mut counter = CountingReader { inner: f, delivered: 0 };
            let r = read_transcript(&mut counter, p.to_str().expect("utf-8"), Some(len), after, derive_for(expected));
            (counter.delivered, r)
        };
        // Leave the file alone.
        let (dir, p) = fresh("bound-none");
        std::fs::write(&p, &original).expect("the file");
        let (delivered, r) = read(&p, &mut || {});
        let (b, layout) = r.expect("the exact file reads");
        assert_eq!(delivered, n as u64);
        assert_eq!(b, original);
        assert_eq!((layout.prefix, layout.expected), (16, expected));
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_dir(&dir);
        // Append 8,192 bytes after the metadata.
        let (dir, p) = fresh("bound-grow");
        std::fs::write(&p, &original).expect("the file");
        let gp = p.clone();
        let mut grow = move || {
            use std::io::Write;
            let mut w = std::fs::OpenOptions::new().append(true).open(&gp).expect("append");
            w.write_all(&vec![0u8; 8192]).expect("write");
        };
        let (delivered, r) = read(&p, &mut grow);
        let e = r.expect_err("the excess is refused");
        assert_eq!(delivered, n as u64 + 1, "one byte past the derived total, not 8,192");
        assert!(e.contains("bytes left over"), "{e}");
        assert_eq!(std::fs::metadata(&p).expect("metadata").len(), n as u64 + 8192);
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_dir(&dir);
        // Remove the final 37 bytes.
        let (dir, p) = fresh("bound-short");
        std::fs::write(&p, &original).expect("the file");
        let sp = p.clone();
        let mut short = move || {
            let g = std::fs::OpenOptions::new().write(true).open(&sp).expect("open");
            let m = g.metadata().expect("metadata");
            g.set_len(m.len() - 37).expect("truncate");
        };
        let (delivered, r) = read(&p, &mut short);
        let e = r.expect_err("the short evidence is refused");
        assert_eq!(delivered, (n - 37) as u64);
        assert!(e.contains("2097115") && e.contains("2097152"), "{e}");
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_dir(&dir);
    }

    /// The append assertion must reject BOTH a reader that stops at N and one that consumes the whole N+8,192 tail;
    /// only the bounded N+1 passes. (A synthetic control on the assertion itself.)
    #[test]
    fn the_append_assertion_catches_a_short_and_a_whole_tail_reader() {
        let n = 2_097_168u64;
        let extra = 8192u64;
        let bounded = |delivered: u64| delivered == n + 1;
        assert!(bounded(n + 1), "the bounded reader: {}", n + 1);
        assert!(!bounded(n), "stopping at N is caught: {n}");
        assert!(!bounded(n + extra), "consuming all {extra} extra bytes is caught: {}", n + extra);
    }

}
