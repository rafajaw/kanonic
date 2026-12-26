//! The challenger role: replay a claim's posts out of process, report the first difference.
//!
//! **Blind by construction.** This process reads the posts and nothing else: no operator state, no shared
//! `Model` instance. Its only inputs are the posts, the checkpoint it trusts on its own, and its own execution. So at
//! least one path to the verdict never touches the expected answer.
//!
//! **Two values per trench.** The replay compares its own operations root with the posted one and, at every pass whose
//! successor is a drawn token, its own spec §7.2 draw on its own logits with the posted id. A token substitution leaves
//! every root honest and is caught only by the draw.
//!
//! `--expect-request FILE` is the client's check that post 0 is its own request. What the replay finds is disputed with
//! `kanonic dispute`.
//!
//! ```text
//! kanonic challenge --posts DIR [--expect-request FILE] [--start-state FILE] [--accepted-starts FILE]
//!                   [--gpu PTX|host [--gpu-test-vectors DIR]] [--by-layer DIR]
//!                   --model DIR --commitment FILE --model-root HEX   the machine (no default)
//!   exit 0  no divergence: the posts replay exactly
//!   exit 1  a divergence: the first trench whose root differs, or the first drawn token that differs
//!   exit 2  refused: the posts are malformed or the reply has not ended, they name rules or weights this challenger
//!           does not hold, post 0 is another request, or a flag is refused. Nothing was replayed
//!   exit 3  this machine failed: the device asked for does not open or qualify, the model's commitment does not
//!           check, or its config does not load. Nothing was replayed. With `--by-layer`, also a layer or an expert
//!           that does not load, or a file of the replay that is not written or read back. Nothing was judged
//! ```
//!
//! `--by-layer DIR` replays the claim one layer at a time (`kanonic_dispute::by_layer`), for a machine whose memory does
//! not hold the model: the same answer, with the values between layers in files under `DIR`.
//!
//! `--gpu` runs the replay on a device (`docs/cli.md`). A device that does not open stops the command: a replay that
//! fell back to the CPU would be read, and timed, as the device's. Whether the output's ids alone are the machine's is
//! `kanonic check-tokens`, which reads no trench.
//!
//! Run from the repository root.

use kanonic_dispute::by_layer;
use kanonic_dispute::honest::hex32;
use kanonic_dispute::honest::{decode_root_at, load_model_at};
use kanonic_dispute::request::{InferenceRequest, RequestError, Start};
use kanonic_machine::state::State;
use kanonic_tree::merkle::DIGEST;
use std::collections::BTreeMap;

pub(crate) fn args() -> BTreeMap<String, String> {
    crate::parse_flags(1)
}

pub fn main() {
    let a = args();
    // An unread flag is REFUSED. The machine is named by --model, --commitment and --model-root (no default).
    kanonic_dispute::honest::refuse_unknown_flags(&a, &[&["accepted-starts", "by-layer", "expect-request", "gpu", "gpu-devices", "gpu-shard", "gpu-w2-placed", "gpu-test-vectors", "posts", "start-state"][..], crate::RUN_FLAGS, super::gpu::DEVICE_FLAGS].concat(), "kanonic challenge");
    crate::apply_run_flags(&a, "kanonic challenge");
    super::gpu::refuse_vectors_without_a_ptx(&a, "kanonic challenge");
    super::gpu::require_vectors_with_a_ptx(&a, "kanonic challenge");
    let by_layer = by_layer_dir(&a, "kanonic challenge");
    let machine = kanonic_dispute::honest::MachinePaths::from_args(&a, "kanonic challenge");
    eprintln!("kanonic challenge: {}", machine.describe());
    if !a.contains_key("posts") {
        eprintln!("usage: kanonic challenge --posts DIR [--expect-request FILE] [--start-state FILE] [--accepted-starts FILE] [--gpu PTX|host [--gpu-test-vectors DIR]] [--by-layer DIR] --model DIR --commitment FILE --model-root HEX");
        std::process::exit(2);
    }
    // The posts, checked as a chain would accept them, then replayed to the first trench or token that differs.
    // A decision claim (spec §8.8) is its own request kind and post shape: its own reader, below.
    let dir = std::path::PathBuf::from(&a["posts"]);
    let post0 = read_post0(&dir, "kanonic challenge");
    if kanonic_dispute::wire::is_decision_request(&post0) {
        decision_challenge(&a, &machine, &dir, &post0, by_layer.as_deref());
        return;
    }
    let admitted = admit_posts(&a, &machine, &post0, "kanonic challenge", true);
    if let Some(files) = &by_layer {
        let start = posts_start_state(&a, &admitted, "kanonic challenge");
        let load = |piece: &by_layer::Piece| kanonic_dispute::honest::load_piece_at(&machine, &piece.options());
        let clock = std::time::Instant::now();
        let found = by_layer::replay_posts(&load, &admitted.cfg, files, by_layer::Keep::Comparison, admitted.stream.request(), admitted.stream.posts(), &start);
        let (_, found) = found.unwrap_or_else(|e| exit_by_layer(e, "kanonic challenge"));
        eprintln!("kanonic challenge: the replay took {:.3} s, layer by layer, each layer's load counted", clock.elapsed().as_secs_f64());
        crate::report_timing();
        report(Ok(found), "the posts replay exactly");
        return;
    }
    let mut model = load_model_at(&machine);
    let device = super::gpu::install_device(&a, &mut model, "kanonic challenge");
    let model = model;
    let start = posts_start_state(&a, &admitted, "kanonic challenge");
    let clock = std::time::Instant::now();
    let found = kanonic_dispute::posts::replay_posts(&model, admitted.stream.request(), admitted.stream.posts(), &start);
    eprintln!("kanonic challenge: the replay took {:.3} s, the load and the device's opening not counted", clock.elapsed().as_secs_f64());
    if let Some(d) = &device {
        d.report();
    }
    crate::report_timing();
    report(found, "the posts replay exactly");
}

/// What a replay found, and the exit code that says it.
fn report<D: std::fmt::Debug>(found: Result<Option<D>, kanonic_dispute::posts::PostsReplayError>, exact: &str) {
    match found {
        Ok(None) => println!("NO DIVERGENCE: {exact}. Nothing to dispute."),
        Ok(Some(d)) => {
            println!("DIVERGENCE {d:?}");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("the replay was not made: {e:?}");
            std::process::exit(2);
        }
    }
}

/// `--by-layer DIR`: where a layer-by-layer replay keeps its files. The directory exists already, and the replay runs on
/// the CPU: a device flag beside it is refused (exit 2), not ignored.
pub(crate) fn by_layer_dir(a: &BTreeMap<String, String>, tool: &str) -> Option<std::path::PathBuf> {
    let dir = std::path::PathBuf::from(a.get("by-layer")?);
    let device = ["gpu", "gpu-devices", "gpu-shard", "gpu-w2-placed"];
    if let Some(flag) = device.iter().chain(super::gpu::DEVICE_FLAGS).find(|f| a.contains_key(**f)) {
        eprintln!("{tool}: --by-layer replays on the CPU: it does not go with --{flag}");
        std::process::exit(2);
    }
    if !dir.is_dir() {
        eprintln!("{tool}: --by-layer {}: not a directory", dir.display());
        std::process::exit(2);
    }
    Some(dir)
}

/// A layer-by-layer replay that gave no answer: refused as the whole-model replay is (exit 2), or this machine's
/// failure (exit 3). Nothing was judged.
pub(crate) fn exit_by_layer(e: by_layer::ByLayerError, tool: &str) -> ! {
    match e {
        by_layer::ByLayerError::Replay(e) => {
            eprintln!("the replay was not made: {e:?}");
            std::process::exit(2);
        }
        by_layer::ByLayerError::Machine(e) => {
            eprintln!("{tool}: this machine failed: {e}. Nothing was judged");
            std::process::exit(3);
        }
    }
}

/// One post file of a claim's directory: `Ok(Some(bytes))` a post, `Ok(None)` no such post — which ENDS a published
/// prefix — and every other error a refusal naming the path. A read error must never truncate the prefix silently:
/// an unreadable published post would otherwise read as "the reply ended here".
///
/// Read under `max` bytes, the largest admissible encoding of the post's kind (`kanonic_dispute::wire`): a file
/// longer than that is refused by its length before a byte is read, and a read stops at `max + 1` (a file that grows is
/// refused too). A post that large could never be admitted, so nothing admissible is refused.
pub(crate) fn read_post(dir: &std::path::Path, j: u64, max: usize, tool: &str) -> Option<Vec<u8>> {
    use std::io::Read;
    let path = dir.join(format!("post-{j}.bin"));
    let file = match kanonic_dispute::honest::open_regular(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            eprintln!("{tool}: --posts {}: post {j} cannot be read: {e}", dir.display());
            std::process::exit(2);
        }
    };
    let too_long = |len: u64| -> ! {
        eprintln!("MALFORMED POSTS: post {j} is {len} bytes, past the {max} its kind's largest admissible encoding has");
        std::process::exit(2);
    };
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    if len > max as u64 {
        too_long(len);
    }
    let mut bytes = Vec::with_capacity(len as usize);
    if let Err(e) = file.take(max as u64 + 1).read_to_end(&mut bytes) {
        eprintln!("{tool}: --posts {}: post {j} cannot be read: {e}", dir.display());
        std::process::exit(2);
    }
    if bytes.len() > max {
        too_long(bytes.len() as u64);
    }
    Some(bytes)
}

/// Post 0, read ONCE, before its kind is known (under the larger request kind's bound): its kind is read from these
/// bytes and admission decodes the same bytes, so no second read escapes the bound. No post 0 exits 2.
pub(crate) fn read_post0(dir: &std::path::Path, tool: &str) -> Vec<u8> {
    read_post(dir, 0, kanonic_dispute::wire::MAX_POST0_BYTES, tool).unwrap_or_else(|| {
        eprintln!("--posts {}: no post-0.bin (the request)", dir.display());
        std::process::exit(2);
    })
}

/// A decision claim's posts, admitted as a chain would: post 0 the decision request (checked by
/// `verify_decision_request`), then the prompt-only trenches, then the last post carrying the score. What the reader
/// holds of its own travels with it.
pub(crate) struct AdmittedDecision {
    pub request: kanonic_dispute::request::DecisionRequest,
    pub stream: kanonic_dispute::posts::DecisionStream,
    pub cfg: kanonic_load::config::K3Config,
    pub authorized: kanonic_dispute::start_roots::AuthorizedStartRoots,
    pub model_root: [u8; 32],
    pub empty_state_root: [u64; DIGEST],
}

/// Post 0's kind tag decides: a decision claim's posts are read here, not by `admit_posts`. `complete` refuses an
/// unterminated reply (a challenge replays the score, which is the last post's); a reader that rules on a published
/// trench accepts the prefix (`verify` on a transcript, and a tree dispute).
pub(crate) fn admit_decision_posts(a: &BTreeMap<String, String>, machine: &kanonic_dispute::honest::MachinePaths, dir: &std::path::Path, post0: &[u8], tool: &str, complete: bool) -> AdmittedDecision {
    use kanonic_dispute::posts::DecisionStream;
    use kanonic_dispute::request::verify_decision_request;
    let request = kanonic_dispute::wire::decode_decision_request(post0).unwrap_or_else(|e| {
        eprintln!("MALFORMED POSTS: post 0 (the decision request) does not parse: {e:?}");
        std::process::exit(2);
    });
    let spec_root = kanonic_machine::spec::spec_hash();
    let model_root = decode_root_at(machine);
    let cfg = machine.config().unwrap_or_else(|e| {
        eprintln!("{tool}: this machine failed: its config does not load: {e}");
        std::process::exit(3);
    });
    // The empty state's root from the process's cache (the 452 MB norm input is hashed once per spec and model).
    let empty_state_root = kanonic_dispute::request::empty_state_root(spec_root, model_root, &cfg);
    let authorized = kanonic_dispute::honest::authorized_start_roots_from_args(a, tool);
    if let Err(e) = verify_decision_request(&request, &spec_root, &model_root, &empty_state_root, &authorized, cfg.vocab_size as u64) {
        eprintln!("MALFORMED POSTS: post 0 (the decision request) is refused: {:?}", e.hint);
        std::process::exit(2);
    }
    // The client's own check that post 0 is ITS request (the token path's, for the decision kind).
    match a.get("expect-request") {
        Some(path) => {
            let text = kanonic_dispute::honest::read_regular(std::path::Path::new(path)).unwrap_or_else(|e| {
                eprintln!("--expect-request {path}: {e}");
                std::process::exit(2);
            });
            let expected = serde_json::from_slice::<serde_json::Value>(&text)
                .map_err(|e| e.to_string())
                .and_then(|v| kanonic_dispute::request::DecisionRequest::from_json(&v, Start { spec_root, model_root, state_root: empty_state_root }))
                .unwrap_or_else(|e| {
                    eprintln!("--expect-request {path}: {e}");
                    std::process::exit(2);
                });
            if expected.root() != request.root() {
                let field = expected.first_difference(&request).unwrap_or("request root");
                eprintln!("FOREIGN POSTS: post 0 answers another request: its {field} is not the client's");
                std::process::exit(2);
            }
            println!("request: post 0 is the client's decision request (request root {})", kanonic_dispute::honest::hex32(&expected.root()));
        }
        None => println!("request: not checked (no --expect-request; only the requesting client holds its nonce)"),
    }
    let mut stream = DecisionStream::new(request.clone()).unwrap_or_else(|e| {
        eprintln!("{tool}: post 0 is refused: {e}");
        std::process::exit(2);
    });
    let mut j = 1u64;
    while let Some(bytes) = read_post(dir, j, kanonic_dispute::wire::MAX_DECISION_POST_BYTES, tool) {
        if kanonic_dispute::wire::is_decision_post(&bytes) {
            let post = kanonic_dispute::wire::decode_decision_post(&bytes).unwrap_or_else(|e| {
                eprintln!("MALFORMED POSTS: post {j} (the score) does not parse: {e:?}");
                std::process::exit(2);
            });
            if let Err(e) = stream.accept_last(post) {
                eprintln!("MALFORMED POSTS: post {j} is refused: {:?}", e.hint);
                std::process::exit(2);
            }
        } else {
            let post = kanonic_dispute::wire::decode_post(&bytes).unwrap_or_else(|e| {
                eprintln!("MALFORMED POSTS: post {j} does not parse: {e:?}");
                std::process::exit(2);
            });
            if let Err(e) = stream.accept(post) {
                eprintln!("MALFORMED POSTS: post {j} is refused: {:?}", e.hint);
                std::process::exit(2);
            }
        }
        j += 1;
    }
    if complete && !stream.is_complete() {
        eprintln!("MALFORMED POSTS: the decision claim is incomplete ({} of {} posts)", j - 1, stream.trenches());
        std::process::exit(2);
    }
    println!(
        "posts: {} of {} trench(es) at K = {}, the score {}",
        stream.posts().len() as u64 + u64::from(stream.last().is_some()),
        stream.trenches(),
        request.state_commit_interval,
        if stream.is_complete() { "posted" } else { "not posted yet" }
    );
    AdmittedDecision { request, stream, cfg, authorized, model_root, empty_state_root }
}

/// The state a decision claim starts from: the verifier's own, or the empty state's.
pub(crate) fn decision_start_state(a: &BTreeMap<String, String>, admitted: &AdmittedDecision, tool: &str) -> State {
    match kanonic_dispute::honest::start_state_from_args(
        a,
        tool,
        &admitted.cfg,
        // A request from the empty start has a known position too: zero. A supplied file must be
        // the empty state's exact §8.2 length, never read to EOF.
        admitted.authorized.get(&admitted.request.start.root()).map(|e| e.position).or(if admitted.request.start.state_root == admitted.empty_state_root { Some(0) } else { None }),
    ) {
        Some(st) => st,
        None if admitted.request.start.state_root == admitted.empty_state_root => State::empty_for(&admitted.cfg),
        None => {
            eprintln!("{tool}: the request starts from an authorized start: give its state with --start-state FILE");
            std::process::exit(2);
        }
    }
}

/// **The decision claim's challenge** (spec §8.8): post 0 the decision request, then the prompt-only trenches, then the
/// last post carrying the score. The replay recomputes every trench's operations root and the score at the last pass; a
/// wrong score is a divergence like a wrong root.
fn decision_challenge(a: &BTreeMap<String, String>, machine: &kanonic_dispute::honest::MachinePaths, dir: &std::path::Path, post0: &[u8], by_layer: Option<&std::path::Path>) {
    const EXACT: &str = "the decision claim replays exactly (every trench and the score)";
    let admitted = admit_decision_posts(a, machine, dir, post0, "kanonic challenge", true);
    let start = decision_start_state(a, &admitted, "kanonic challenge");
    if let Some(files) = by_layer {
        let load = |piece: &by_layer::Piece| kanonic_dispute::honest::load_piece_at(machine, &piece.options());
        let found = by_layer::replay_decision(&load, &admitted.cfg, files, by_layer::Keep::Comparison, &admitted.request, &admitted.stream, &start);
        let (_, found) = found.unwrap_or_else(|e| exit_by_layer(e, "kanonic challenge"));
        crate::report_timing();
        report(Ok(found), EXACT);
        return;
    }
    let mut model = load_model_at(machine);
    let device = super::gpu::install_device(a, &mut model, "kanonic challenge");
    let model = model;
    let found = kanonic_dispute::posts::replay_decision(&model, &admitted.request, &admitted.stream, &start);
    if let Some(d) = &device {
        d.report();
    }
    crate::report_timing();
    report(found, EXACT);
}

/// A claim's posts as a chain would accept them, with what the reader holds of its own: its config, its model root
/// and its authorized start roots.
pub(crate) struct AdmittedPosts {
    pub stream: kanonic_dispute::posts::PostStream,
    pub cfg: kanonic_load::config::K3Config,
    pub authorized: kanonic_dispute::start_roots::AuthorizedStartRoots,
    pub model_root: [u8; 32],
    pub empty_state_root: [u64; DIGEST],
}

/// Post 0 alone, admitted: the request (checked by `verify_request`, and against `--expect-request` when given), with
/// a stream that holds no post yet. [`admit_posts`] reads the trench posts into it; a reader that takes the output
/// from elsewhere (`kanonic check-tokens --output-tokens`) stops here.
pub(crate) fn admit_request(a: &BTreeMap<String, String>, machine: &kanonic_dispute::honest::MachinePaths, post0: &[u8], tool: &str) -> AdmittedPosts {
    use kanonic_dispute::posts::{verify_request, PostStream};
    let request = kanonic_dispute::wire::decode_request(post0).unwrap_or_else(|e| {
        eprintln!("MALFORMED POSTS: post 0 (the request) does not parse: {e:?}");
        std::process::exit(2);
    });
    let spec_root = kanonic_machine::spec::spec_hash();
    let model_root = decode_root_at(machine);
    let cfg = machine.config().unwrap_or_else(|e| {
        eprintln!("{tool}: this machine failed: its config does not load: {e}");
        std::process::exit(3);
    });
    // The empty state's root from the process's cache: admission never rebuilds the 452 MB norm input.
    let empty_state_root = kanonic_dispute::request::empty_state_root(spec_root, model_root, &cfg);
    let authorized = kanonic_dispute::honest::authorized_start_roots_from_args(a, tool);
    if let Err(e) = verify_request(&request, &spec_root, &model_root, &empty_state_root, &authorized, cfg.vocab_size as u64) {
        let tip = if e.hint == RequestError::StartRoot { " (a start other than the empty state must be in --accepted-starts FILE)" } else { "" };
        eprintln!("MALFORMED POSTS: post 0 (the request) is refused: {:?}{tip}", e.hint);
        std::process::exit(2);
    }
    // The client's own check that post 0 is ITS request: every field it chose, its nonce included, is inside the
    // request root. Only the client holds the nonce it chose; a third party skips it, and says so.
    match a.get("expect-request") {
        Some(path) => {
            let text = kanonic_dispute::honest::read_regular(std::path::Path::new(path)).unwrap_or_else(|e| {
                eprintln!("--expect-request {path}: {e}");
                std::process::exit(2);
            });
            let start = Start { spec_root, model_root, state_root: empty_state_root };
            let req = serde_json::from_slice::<serde_json::Value>(&text).map_err(|e| e.to_string()).and_then(|v| InferenceRequest::from_json(&v, start)).unwrap_or_else(|e| {
                eprintln!("--expect-request {path}: {e}");
                std::process::exit(2);
            });
            if req.root() != request.root() {
                let field = req.first_difference(&request).unwrap_or("request root");
                eprintln!("FOREIGN POSTS: post 0 answers another request: its {field} is not the client's");
                std::process::exit(2);
            }
            println!("request: post 0 is the client's request (request root {})", hex32(&req.root()));
        }
        None => println!("request: not checked (no --expect-request; only the requesting client holds its nonce)"),
    }
    let stream = PostStream::new(request, cfg.eos_token_id, cfg.vocab_size as u64).unwrap_or_else(|e| {
        eprintln!("{tool}: post 0 is refused: {e}");
        std::process::exit(2);
    });
    AdmittedPosts { stream, cfg, authorized, model_root, empty_state_root }
}

/// `--posts DIR` read and admitted: `post-0.bin` the request ([`admit_request`]), then `post-<j>.bin` for each trench
/// until one is missing, each accepted by the stream's checks. Malformed posts exit 2, and so do posts whose reply
/// has not ended when `complete` is asked.
pub(crate) fn admit_posts(a: &BTreeMap<String, String>, machine: &kanonic_dispute::honest::MachinePaths, post0: &[u8], tool: &str, complete: bool) -> AdmittedPosts {
    let dir = std::path::PathBuf::from(&a["posts"]);
    let AdmittedPosts { mut stream, cfg, authorized, model_root, empty_state_root } = admit_request(a, machine, post0, tool);
    // A trench post carries at most K ids, K the admitted request's cadence (≤ 1024).
    let post_max = kanonic_dispute::wire::post_len(stream.request().state_commit_interval as usize);
    let mut j = 1u64;
    while let Some(bytes) = read_post(&dir, j, post_max, tool) {
        let post = kanonic_dispute::wire::decode_post(&bytes).unwrap_or_else(|e| {
            eprintln!("MALFORMED POSTS: post {j} does not parse: {e:?}");
            std::process::exit(2);
        });
        if let Err(e) = stream.accept(post) {
            eprintln!("MALFORMED POSTS: post {j} is refused: {:?}", e.hint);
            std::process::exit(2);
        }
        j += 1;
    }
    if complete && !stream.is_complete() {
        eprintln!("INCOMPLETE POSTS: {} post(s) accepted and the reply is not complete", stream.posts().len());
        std::process::exit(2);
    }
    println!(
        "posts: {} trench(es) at K = {}, {} output token(s), {}; derived root {}",
        stream.posts().len(),
        stream.request().state_commit_interval,
        stream.output().len(),
        if stream.is_complete() { "complete" } else { "the reply not ended" },
        hex32(&kanonic_dispute::posts::derived_root(stream.request(), stream.posts()))
    );
    AdmittedPosts { stream, cfg, authorized, model_root, empty_state_root }
}

/// The start state the posts' request names: `--start-state FILE` (an authorized start's bytes), or the empty state.
pub(crate) fn posts_start_state(a: &BTreeMap<String, String>, admitted: &AdmittedPosts, tool: &str) -> State {
    match kanonic_dispute::honest::start_state_from_args(
        a,
        tool,
        &admitted.cfg,
        // A request from the empty start has a known position too: zero.
        admitted.authorized.get(&admitted.stream.request().start.root()).map(|e| e.position).or(if admitted.stream.request().start.state_root == admitted.empty_state_root { Some(0) } else { None }),
    ) {
        Some(st) => st,
        None if admitted.stream.request().start.state_root == admitted.empty_state_root => State::empty_for(&admitted.cfg),
        None => {
            eprintln!("{tool}: the request starts from an authorized start: give its state with --start-state FILE");
            std::process::exit(2);
        }
    }
}
