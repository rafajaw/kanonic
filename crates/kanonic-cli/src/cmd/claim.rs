//! The operator role: run the machine with commitment on, and post the claim as it streams.
//!
//! The run is the library's (`kanonic_dispute::operator::run_token_claim`): the machine runs the spec §7
//! sampler in a decode loop over the input, and the operator posts the request, then one post per trench of `K` passes
//! (spec §8.5): the ids the trench drew and its operations root, which commits every pass's trace root and the state
//! after the trench's last pass (spec §8.3). This command reads the flags, stores what the run reports and measures it.
//! **Roots only:** no activations, no state preimages and no boundary trace leave this process, except into the
//! operator's OWN directories (`--trenches-dir`, `--snapshots-dir`), which nothing publishes.
//!
//! It is the serve path with the commitment in the loop, so it carries the real measurement of the commitment's cost:
//! decode and commitment are timed separately **within one run**.
//!
//! ```text
//! kanonic claim --model DIR --commitment FILE --model-root HEX   the machine (no default)
//!           --tokens FILE --nonce HEX --posts DIR       the prompt's token stream, the requester's nonce, the posts
//!           (--positions N                              teacher-forced, greedy: the whole stream is the input
//!            | --prompt P --temp τ --top-p p [--generate n])   the decode loop
//!           --max-output-tokens m --state-commit-interval K   the request's bound on generated tokens and cadence K
//!                                                       (no request field has a default)
//!           [--timing FILE]                             the run's timing (post-0.bin the request, post-<j>.bin trench j)
//!           [--trenches-dir D]                          keep each trench's digests (trench-<j>.bin): what a dispute's reveals are read from
//!           [--snapshot-every M --snapshots-dir D]      keep a snapshot of the state every M passes (snapshot-<t>.bin)
//!           [--start-state FILE] [--save-final-state FILE]   an authorized start's state; the final state's bytes
//!           [--check-every N] [--assert e2pp]              the incremental root checked every N positions; the commitment-cost thresholds asserted
//!           [--gpu host|PTX [--gpu-test-vectors DIR]] [--sites-digest 1]   the device; the Sites digest
//!   kanonic-tools claim ... [--prefill 0]           the prompt pass by pass (a test: the same posts)
//!   kanonic-tools claim ... [--seed-fraud garbage-root:P | trace:P | mid:P | state-leaf:P | hidden-state:P | token:P
//!                         | mac:auto | mac:tensor,row,col,delta | media:P | truncate:k | overrun:1]   a lie, on purpose
//! kanonic claim --options A,B,... --prompt P --temp τ --state-commit-interval K ...   a decision claim (spec §8.8)
//! ```

use kanonic_dispute::operator::{run_token_claim_with, ClaimError, ClaimEvent, ClaimRun, Drafter, PromptLookup, Seed, TokenClaim};
use kanonic_dispute::posts::PostStream;
use kanonic_dispute::request::{RequestError, SamplerParams, Start, MAX_STATE_COMMIT_INTERVAL};
use kanonic_dispute::honest::{decode_root_at, load_model_at};
use kanonic_dispute::state_tree::commit_state;
use kanonic_machine::model::WeightFault;
use kanonic_machine::sites::Sites;
use std::collections::BTreeMap;


/// **A directory this claim writes its `<prefix>-<n>.bin` files into**: created when absent, and REFUSED (exit 2) when it
/// already holds one. A reader takes every `post-<j>.bin` it finds as this claim's, so posts an earlier, longer claim
/// left there would read as this claim's tail; a stale kept trench or snapshot would answer a dispute
/// for another claim.
fn require_fresh_dir(dir: &std::path::Path, prefix: &str, flag: &str) {
    std::fs::create_dir_all(dir).unwrap_or_else(|e| {
        eprintln!("--{flag} {}: {e}", dir.display());
        std::process::exit(2)
    });
    let want = format!("{prefix}-");
    let stale = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .find(|n| n.starts_with(&want) && (n.ends_with(".bin") || n.ends_with(".partial")));
    if let Some(n) = stale {
        eprintln!("REFUSED: --{flag} {}: it already holds `{n}` from an earlier run; a claim writes its files into a directory holding none", dir.display());
        std::process::exit(2);
    }
}

/// **`name` written into `dir` atomically**: beside it as `<name>.partial`, then renamed, so a reader (a challenger
/// polling the posts, a defender reading a kept trench) never sees half a file.
fn publish(dir: &std::path::Path, name: &str, bytes: &[u8]) {
    let (partial, path) = (dir.join(format!("{name}.partial")), dir.join(name));
    std::fs::write(&partial, bytes).and_then(|_| std::fs::rename(&partial, &path)).unwrap_or_else(|e| {
        eprintln!("kanonic claim: {}: {e}", path.display());
        std::process::exit(2)
    });
}

/// The wire's prompt bound, refused as soon as the length is explicit: a prompt above
/// `MAX_CLAIM_POSITIONS` has no encoding, and a publisher must discover that before the model, the token file,
/// hashing or any output side effect — the encoder's own check stays for library callers.
fn refuse_prompt_above_the_wire(n: usize) {
    if n > kanonic_dispute::wire::MAX_CLAIM_POSITIONS {
        eprintln!(
            "REFUSED: the prompt is {n} tokens; the wire encodes at most {} (a token list above it has none)",
            kanonic_dispute::wire::MAX_CLAIM_POSITIONS
        );
        std::process::exit(2);
    }
}

// The commitment-cost thresholds. A number that is printed and read by nothing is not a check: `--assert e2pp` makes
// the printed pair a verdict, refuses a run shorter than `E2PP_MIN_POSITIONS`, and runs its seeds in process on the
// same measurement.
const E2PP_MIN_POSITIONS: usize = 1000;
const E2PP_THROUGHPUT_FLOOR: f64 = 0.95;
const E2PP_SHARE_CEILING: f64 = 0.01;
/// The slope ratchet. The append-only MLA commitment measured 0.0356 µs/position, against 3.25 for a full rebuild;
/// an appender that
/// silently stops appending reads 3.25 again. The pin holds ~8× headroom for a
/// contended core's drift and is not lowered on a quiet run (a false positive
/// costs a rerun; the defect it guards is 10× over the pin).
const E2PP_SLOPE_PIN_US: f64 = 0.3;

fn args() -> BTreeMap<String, String> {
    crate::parse_flags(1)
}

/// Seeded fraud, operator-side.
///
/// `garbage-root:P` publishes a `C_P` with no machine behind it (the game's garbage-root polarity). `token:P` publishes, at GENERATED position `P`, the
/// runner-up of the sampler's order instead of the drawn token, and then
/// CONTINUES from the published token: every later root is honest for the
/// published stream, and the only dishonesty is the sampler binding. The `mac`/`lut` sites live inside
/// the model and land with the dispute engine.
///
/// `mac:tensor,row,col,delta` runs the WHOLE claim under one seeded weight
/// perturbation (`Model::fault`) — a consistent cheater whose every root
/// follows from a wrong weight; `mac:auto` searches the dispute demo's
/// ladder for the first placement that is EFFECTIVE (the
/// machine's own `fault_effect` witness) and moves `C_1`, and prints it.
#[derive(Clone, Debug)]
enum Fraud {
    GarbageRoot(usize),
    /// The trace root of the pass behind this position is published garbage while every state root is honest: the
    /// values between layers are misreported.
    Trace(usize),
    /// The trace root of the pass behind this position folds ONE forged mid digest (layer 1's `μ`, the post-attention
    /// residual), with every out digest and the state root honest: a lie confined to the inside of a layer.
    Mid(usize),
    /// The state root at this position is published over an OPENING with one KDA head-leaf digest forged (the
    /// first head of the second KDA layer), and that forged opening is what the operator keeps: a consistent cheater
    /// whose every trace leaf is honest.
    StateLeaf(usize),
    /// The operator's REAL state is perturbed at this position (the first `S` element of the second KDA layer, after
    /// the transition into it and before its commitment), and the run continues from it. Off a checkpoint the fault is
    /// never committed and shows only in a later output: the fraud a commit cadence above 1 makes possible.
    HiddenState(usize),
    Token(usize),
    Mac(Option<WeightFault>),
    /// A media token (`<|media_pad|>`) placed in the PROMPT at this position: the operator certifies an embedding-row
    /// computation where the real serving stack would use vision features. Every reader must refuse the claim.
    ///
    Media(usize),
    /// Bind `max_output_tokens` = generated + k but stop after `generated`
    /// with no stop token: a TRUNCATED reply, which every reader must refuse (`Incomplete`).
    Truncate(usize),
    /// The second-to-last generated token is replaced by the model's stop token, so one generated token
    /// follows it (`AfterStop`).
    Overrun,
}

impl Fraud {
    /// The lie the library's operator tells inside the run (`kanonic_dispute::operator::Seed`); `mac`, `media` and
    /// `truncate` are set up here, before it (a weight fault, a prompt token, the client's bound).
    fn run_seed(&self) -> Option<Seed> {
        Some(match self {
            Fraud::GarbageRoot(p) => Seed::GarbageRoot(*p),
            Fraud::Trace(p) => Seed::Trace(*p),
            Fraud::Mid(p) => Seed::Mid(*p),
            Fraud::StateLeaf(p) => Seed::StateLeaf(*p),
            Fraud::HiddenState(p) => Seed::HiddenState(*p),
            Fraud::Token(p) => Seed::Token(*p),
            Fraud::Overrun => Seed::Overrun,
            Fraud::Mac(_) | Fraud::Media(_) | Fraud::Truncate(_) => return None,
        })
    }
}

/// The weight fault's deterministic ladder (`--seed-fraud mac:auto`), on the dense
/// layer's gate projection: measure the smallest single-weight perturbation
/// that survives every rounding stage to the committed root, rather than
/// guessing one.
const MAC_TENSOR: &str = "model.layers.0.mlp.gate_proj.weight";
const MAC_ROWS: [usize; 6] = [0, 11, 137, 512, 1023, 2047];
const MAC_COLS: [usize; 5] = [0, 3, 511, 700, 1023];
const MAC_DELTAS: [i16; 8] = [1, 2, 4, 16, 64, 256, 1024, 4096];

fn parse_fraud(spec: &str) -> Fraud {
    // A fraud's number, refused by name (exit 2) when it is not one.
    fn num<N: std::str::FromStr>(spec: &str, v: &str, what: &str) -> N {
        v.parse().unwrap_or_else(|_| {
            eprintln!("kanonic claim: --seed-fraud `{spec}`: `{v}` is not {what}");
            std::process::exit(2)
        })
    }
    let (kind, arg) = spec.split_once(':').unwrap_or_else(|| {
        eprintln!("--seed-fraud takes `garbage-root:<position>`, `trace:<position>`, `state-leaf:<position>`, `hidden-state:<position>`, `token:<position>`, `media:<position>`, `truncate:<k>`, `overrun:1` or `mac:…`");
        std::process::exit(2);
    });
    match kind {
        "garbage-root" => Fraud::GarbageRoot(num(spec, arg, "a position")),
        "trace" => Fraud::Trace(num(spec, arg, "a position")),
        "mid" => Fraud::Mid(num(spec, arg, "a position")),
        "state-leaf" => Fraud::StateLeaf(num(spec, arg, "a position")),
        "hidden-state" => Fraud::HiddenState(num(spec, arg, "a position")),
        "token" => Fraud::Token(num(spec, arg, "a position")),
        "media" => Fraud::Media(num(spec, arg, "a position")),
        "truncate" => Fraud::Truncate(num(spec, arg, "a count")),
        "overrun" => Fraud::Overrun,
        "mac" if arg == "auto" => Fraud::Mac(None),
        "mac" => {
            let p: Vec<&str> = arg.split(',').collect();
            if p.len() != 4 {
                eprintln!("kanonic claim: --seed-fraud `{spec}`: takes `mac:tensor,row,col,delta`");
                std::process::exit(2);
            }
            Fraud::Mac(Some(WeightFault {
                tensor: p[0].to_string(),
                row: num(spec, p[1], "a row"),
                col: num(spec, p[2], "a column"),
                delta: num(spec, p[3], "a delta"),
            }))
        }
        other => {
            eprintln!("unknown fraud site `{other}` (this binary seeds garbage-root, token, media and mac)");
            std::process::exit(2);
        }
    }
}

/// The commitment-cost verdict as a pure function of the measured pair, so the seeds can
/// move ONE input and read what the SAME code says. `Err`
/// names every threshold that failed, with the measured numbers; a run
/// shorter than threshold 1's registration is `Err("REFUSED …")`, never a
/// verdict. `!(x >= y)` rather than `x < y` so a NaN (a zero decode) fails.
fn e2pp_verdict(total: usize, dec_ms: f64, com_ms: f64, fit_b: f64, floor: f64, ceiling: f64) -> Result<String, String> {
    if total < E2PP_MIN_POSITIONS {
        return Err(format!(
            "REFUSED: E2″ threshold 1 is registered at ≥{E2PP_MIN_POSITIONS} tokens and this run has {total}; \
             a verdict on a shorter run would be a verdict on nothing"
        ));
    }
    let ratio = dec_ms / (dec_ms + com_ms);
    let share = com_ms / dec_ms;
    let mut failed = Vec::new();
    if !(ratio >= floor) {
        failed.push(format!(
            "threshold 1: committed throughput {ratio:.3}x of uncommitted is under the {floor:.2}x floor \
             (decode {dec_ms:.2} ms, commit {com_ms:.2} ms a token)"
        ));
    }
    if !(share <= ceiling) {
        failed.push(format!(
            "threshold 2: commit {com_ms:.2} ms is {:.2} % of decode {dec_ms:.2} ms, over the {:.1} % ceiling",
            share * 100.0,
            ceiling * 100.0
        ));
    }
    if !(fit_b < E2PP_SLOPE_PIN_US) {
        failed.push(format!(
            "slope ratchet: commit grows {fit_b:.4} us/position, at or over the {E2PP_SLOPE_PIN_US} pin — \
             the appender is not appending"
        ));
    }
    if failed.is_empty() {
        Ok(format!(
            "throughput {ratio:.3}x ≥ {floor:.2}x, commit {:.2} % ≤ {:.1} %, slope {fit_b:.4} us/position < {E2PP_SLOPE_PIN_US} pin",
            share * 100.0,
            ceiling * 100.0
        ))
    } else {
        Err(failed.join("; "))
    }
}

/// The seeds, run IN the gate on the honest measurement — cheap and
/// deterministic, so they stay in. Each moves ONE thing, prints
/// what moved, and must be refused BY NAME with the moved number in the
/// message. `blind` is the control of the opposite polarity: a zeroed
/// commit column (and its slope) must PASS, which beside `input` shows the
/// verdict reads the column rather than a constant. Exits 1 by name on any seed that did not
/// fire at its own arm.
fn e2pp_seeds(total: usize, dec_ms: f64, com_ms: f64, fit_b: f64) -> usize {
    let floor = E2PP_THROUGHPUT_FLOOR;
    let ceiling = E2PP_SHARE_CEILING;
    let short = E2PP_MIN_POSITIONS - 1;
    // (name, what moved, the verdict, the substrings a refusal must carry — None for the control)
    let seeds: Vec<(&str, String, Result<String, String>, Option<Vec<String>>)> = vec![
        (
            "throughput",
            format!("floor {floor:.2}x → 1.00x"),
            e2pp_verdict(total, dec_ms, com_ms, fit_b, 1.0, ceiling),
            Some(vec!["threshold 1".into(), "1.00x floor".into()]),
        ),
        (
            "budget",
            format!("ceiling {:.1} % → 0.1 %", ceiling * 100.0),
            e2pp_verdict(total, dec_ms, com_ms, fit_b, floor, 0.001),
            Some(vec!["threshold 2".into(), "0.1 % ceiling".into()]),
        ),
        (
            "input",
            format!("commit {com_ms:.2} → {:.2} ms a token (the column, not the bound)", com_ms * 10.0),
            e2pp_verdict(total, dec_ms, com_ms * 10.0, fit_b, floor, ceiling),
            Some(vec!["threshold 2".into(), format!("commit {:.2} ms", com_ms * 10.0)]),
        ),
        (
            "slope",
            format!("slope {fit_b:.4} → 3.2536 us/position (the pre-(i) per-token rebuild)"),
            e2pp_verdict(total, dec_ms, com_ms, 3.2536, floor, ceiling),
            Some(vec!["slope ratchet".into(), "3.2536".into()]),
        ),
        (
            "short",
            format!("positions {total} → {short}"),
            e2pp_verdict(short, dec_ms, com_ms, fit_b, floor, ceiling),
            Some(vec!["REFUSED".into(), format!("this run has {short}")]),
        ),
        (
            "blind (control)",
            format!("commit {com_ms:.2} → 0.00 ms a token and its slope {fit_b:.4} → 0"),
            e2pp_verdict(total, dec_ms, 0.0, 0.0, floor, ceiling),
            None,
        ),
    ];
    let mut fired = 0;
    for (name, moved, verdict, must_name) in &seeds {
        match (verdict, must_name) {
            (Err(msg), Some(subs)) if subs.iter().all(|s| msg.contains(s.as_str())) => {
                println!("  SEED {name}: {moved} → refused by name: {msg}");
                fired += 1;
            }
            (Err(msg), Some(subs)) => {
                eprintln!("SEED {name} fired at the WRONG arm ({moved}): wanted {subs:?}, got: {msg}");
                std::process::exit(1);
            }
            (Ok(v), Some(subs)) => {
                eprintln!(
                    "SEED {name} did NOT fire ({moved}): the verdict passed ({v}) where {subs:?} was expected — \
                     the assertion does not read what the seed moved"
                );
                std::process::exit(1);
            }
            (Ok(v), None) => {
                println!("  SEED {name}: {moved} → passes, as a zeroed column must: {v}");
                fired += 1;
            }
            (Err(msg), None) => {
                eprintln!("SEED {name} ({moved}) FAILED where the control must pass: {msg}");
                std::process::exit(1);
            }
        }
    }
    fired
}

/// The device a claim runs on, the token claim's and the decision claim's one way: `--gpu host` the host
/// device that checks the backend's bookkeeping, `--gpu PTX` a card qualified on `--gpu-test-vectors`, set as `model`'s
/// backend. Its name and counters, for the report that keeps a run that fell back to the CPU from passing for a device
/// run. The posts are the CPU's, byte for byte: every read of the state is preceded by `sync_state`.
fn set_device(a: &BTreeMap<String, String>, model: &mut kanonic_machine::model::Model) -> Option<super::gpu::Device> {
    let layers = model.cfg.num_hidden_layers;
    let (b, d) = super::gpu::build_backend(a, layers, "kanonic claim")?.unwrap_or_else(|e| panic!("--gpu: {e}"));
    model.set_backend(b);
    Some(d)
}

/// Every flag the decision claim reads, besides the machine pair: its per-mode allowlist.
/// `start-state` and `accepted-starts` are read by `honest`'s helpers; `gpu` and `gpu-test-vectors` by [`set_device`],
/// with the device flags.
const DECISION_FLAGS: &[&str] = &["accepted-starts", "gpu", "gpu-devices", "gpu-test-vectors", "nonce", "options", "posts", "prompt", "start-state", "state-commit-interval", "temp", "tokens", "trenches-dir"];

/// The DECISION claim (spec §8.8): a prompt-only run, the score at its last pass, and the posts an operator publishes —
/// post 0 the decision request, then the prompt-only trenches, then the last post carrying the score. A different
/// request kind and post shape from the token claim, which its own path above keeps byte-identical.
fn decision_claim(a: &BTreeMap<String, String>) {
    use kanonic_dispute::request::{verify_decision_request, DecisionRequest};
    // A decision claim is prompt-only: the token claim's teacher-forced length is refused by name rather than silently
    // ignored, and the explicit prompt is checked before the machine paths prepare the fixture.
    if a.contains_key("positions") {
        eprintln!("REFUSED: --positions is the token claim's teacher-forced length; a decision claim takes --prompt");
        std::process::exit(2);
    }
    if a.contains_key("generate") {
        eprintln!("REFUSED: --generate belongs to the token claim's decoding mode; a decision claim is prompt-only");
        std::process::exit(2);
    }
    if a.contains_key("top-p") {
        eprintln!("REFUSED: --top-p belongs to the token claim's sampler; a decision claim scores options (--temp is its temperature)");
        std::process::exit(2);
    }
    if a.contains_key("max-output-tokens") {
        eprintln!("REFUSED: --max-output-tokens belongs to the token claim; a decision claim is prompt-only");
        std::process::exit(2);
    }
    // Every other flag this path does not read is refused as a CLASS, so no flag of another mode is accepted and
    // ignored. The by-name refusals above keep their messages; DECISION_FLAGS is what this path reads.
    kanonic_dispute::honest::refuse_unknown_flags(a, &[DECISION_FLAGS, crate::RUN_FLAGS, super::gpu::DEVICE_FLAGS].concat(), "kanonic claim --options (a decision claim)");
    let explicit_prompt: Option<usize> = crate::get_flag(a, "kanonic claim", "prompt", "a count of tokens");
    // Every flag value is read here FIRST, before any input is required or anything loads.
    let _: Option<f64> = crate::get_flag(a, "kanonic claim", "temp", "a number");
    let _: Option<u64> = crate::get_flag(a, "kanonic claim", "state-commit-interval", "an unsigned integer");
    let _: Option<crate::Hex32> = crate::get_flag(a, "kanonic claim", "nonce", "64 hex characters");
    if let Some(n) = explicit_prompt {
        refuse_prompt_above_the_wire(n);
    }
    // No default input: the prompt's length, its token file, the requester's nonce and the posts' folder.
    let prompt_len: usize = explicit_prompt.unwrap_or_else(|| {
        eprintln!("kanonic claim: missing --prompt (a decision claim's input length)");
        std::process::exit(2)
    });
    let tokens_file = crate::require_flag::<String>(a, "kanonic claim", "tokens", "a path");
    let _ = crate::require_flag::<crate::Hex32>(a, "kanonic claim", "nonce", "64 hex characters");
    let _ = crate::require_flag::<String>(a, "kanonic claim", "posts", "a path");
    // No default for a request field: the temperature and the cadence K.
    let _ = crate::require_flag::<f64>(a, "kanonic claim", "temp", "a number");
    let _ = crate::require_flag::<u64>(a, "kanonic claim", "state-commit-interval", "an unsigned integer");
    let machine = kanonic_dispute::honest::MachinePaths::from_args(a, "kanonic claim");
    eprintln!("kanonic claim: {}", machine.describe());
    let mut model = load_model_at(&machine);
    let gpu = set_device(a, &mut model);
    let model = model;
    let all = kanonic_dispute::honest::tokens_at(std::path::Path::new(&tokens_file));
    refuse_prompt_above_the_wire(prompt_len);
    if prompt_len == 0 || prompt_len > all.len() {
        eprintln!("--prompt {prompt_len}: the token stream holds {} tokens", all.len());
        std::process::exit(2);
    }
    let options: Vec<u32> = a["options"]
        .split(',')
        .map(|s| {
            s.trim().parse::<u32>().unwrap_or_else(|_| {
                eprintln!("--options: `{}` is not a token id", s.trim());
                std::process::exit(2)
            })
        })
        .collect();
    let tau: f64 = crate::require_flag(a, "kanonic claim", "temp", "a number");
    if !(tau >= 0.0) {
        eprintln!("bad sampler parameters: --temp must be >= 0 (0 = greedy, the one-hot score)");
        std::process::exit(2);
    }
    let temperature_q12 = (tau * 4096.0).round() as u64;
    let k: u64 = crate::require_flag(a, "kanonic claim", "state-commit-interval", "an unsigned integer");
    let nonce: [u8; 32] = crate::require_flag::<crate::Hex32>(a, "kanonic claim", "nonce", "64 hex characters").0;
    let mut state = kanonic_dispute::honest::start_state_from_args(a, "kanonic claim", &model.cfg, None).unwrap_or_else(|| model.new_state());
    if state.pos > 0 {
        model.rederive_mla_cache(&mut state, &mut Sites::new());
    }
    let c0 = commit_state(&state).root;
    let spec_root = kanonic_machine::spec::spec_hash();
    let model_root = decode_root_at(&machine);
    let request = DecisionRequest {
        start: Start { spec_root, model_root, state_root: c0 },
        input_tokens: all[..prompt_len].to_vec(),
        options,
        temperature_q12,
        client_nonce: nonce,
        state_commit_interval: k,
    };
    let empty = Start::empty(spec_root, model_root, &model.cfg);
    let authorized = kanonic_dispute::honest::authorized_start_roots_from_args(a, "kanonic claim");
    if let Err(e) = verify_decision_request(&request, &spec_root, &model_root, &empty.state_root, &authorized, model.cfg.vocab_size as u64) {
        eprintln!("REFUSED: the decision request is not admissible: {:?}", e.hint);
        std::process::exit(2);
    }
    let dir = std::path::PathBuf::from(&a["posts"]);
    require_fresh_dir(&dir, "post", "posts");
    // The operator's OWN copy of each trench's digests, as a token claim keeps them: what its defender answers a tree
    // dispute's reveals from (`kanonic dispute --operator`). Nothing publishes them.
    let trenches_dir = a.get("trenches-dir").map(std::path::PathBuf::from);
    if let Some(d) = &trenches_dir {
        require_fresh_dir(d, "trench", "trenches-dir");
    }
    let post0 = kanonic_dispute::wire::encode_decision_request(&request).unwrap_or_else(|e| {
        eprintln!(
            "REFUSED: the decision request has no wire encoding: {e:?} (a token list above {} has none)",
            kanonic_dispute::wire::MAX_CLAIM_POSITIONS
        );
        std::process::exit(2);
    });
    let (posts, last) = kanonic_dispute::posts::compute_decision_posts_with_trenches(&model, &request, &state, &mut |j, kept| {
        if let Some(d) = &trenches_dir {
            publish(d, &format!("trench-{j}.bin"), &kept.to_bytes());
        }
    })
    .unwrap_or_else(|e| {
        eprintln!("DECISION: the run failed: {e:?}");
        std::process::exit(2)
    });
    publish(&dir, "post-0.bin", &post0);
    for p in &posts {
        publish(&dir, &format!("post-{}.bin", p.index), &kanonic_dispute::wire::encode_post(p).expect("encodes"));
    }
    publish(&dir, &format!("post-{}.bin", last.index), &kanonic_dispute::wire::encode_decision_post(&last).expect("encodes"));
    let mut order: Vec<usize> = (0..last.score.len()).collect();
    order.sort_by(|&x, &y| last.score[y].cmp(&last.score[x]).then(x.cmp(&y)));
    let margin = last.score[order[0]] - last.score[order[1]];
    println!(
        "DECISION: {} options -> {:?} (Q0.16, in the request's order; margin {margin}); request root {}",
        last.score.len(),
        last.score,
        kanonic_dispute::honest::hex32(&request.root())
    );
    println!("posts: {} (post 0 the decision request, then {} prompt-only trenches, the score in post {})", posts.len() + 1, posts.len(), last.index);
    if let Some(d) = &gpu {
        d.report();
    }
    crate::report_timing();
}

/// The pass count and its `+1` bookkeeping, checked: `None` if either is
/// unrepresentable. Pure, so both boundaries are tested without running a plan.
fn plan_total(prompt_len: usize, generate: usize) -> Option<usize> {
    prompt_len.checked_add(generate).and_then(|t| t.checked_add(1)).map(|t| t - 1)
}

/// TESTING (`kanonic-tools claim --draft N --draft-tokens FILE`): a drafter proposing the tokens a `{"ids": [...]}`
/// file lists at the next positions (the file is the run's whole sequence from position 0: the request's input, then a
/// reply). A plain run's own tokens make an oracle (every proposal kept), a spoiled copy forces rejections: drafting
/// through the binary on the fixture, whose generated tokens never recur (prompt lookup proposes nothing there).
struct Replay(Vec<usize>);

impl Drafter for Replay {
    fn propose(&mut self, tokens: &[usize], n: usize) -> Vec<usize> {
        let at = tokens.len().min(self.0.len());
        self.0[at..(at + n).min(self.0.len())].to_vec()
    }
}

/// `--draft-tokens FILE`'s ids, or a refusal naming the file (exit 2).
fn read_draft_tokens(path: &str) -> Vec<usize> {
    let refuse = |why: String| -> ! {
        eprintln!("kanonic claim: --draft-tokens {path}: {why}");
        std::process::exit(2);
    };
    let bytes = kanonic_dispute::honest::read_regular(std::path::Path::new(path)).unwrap_or_else(|e| refuse(e.to_string()));
    let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or_else(|e| refuse(format!("not JSON: {e}")));
    let Some(ids) = value.get("ids").and_then(|x| x.as_array()) else {
        refuse("no `ids` array (the token-file form is {\"ids\": [...]})".to_string());
    };
    ids.iter().map(|x| x.as_u64().map(|n| n as usize).unwrap_or_else(|| refuse(format!("`{x}` is not a token id")))).collect()
}

pub fn main() {
    let a = args();
    // An unread flag is REFUSED (the lying ones are unknown to the release binary). The machine is named by
    // --model, --commitment and --model-root (no default).
    kanonic_dispute::honest::refuse_unknown_flags(&a, &crate::get_known_flags(&[&["assert", "accepted-starts", "check-every", "draft", "draft-tokens", "generate", "gpu", "gpu-devices", "gpu-test-vectors", "snapshot-every", "max-output-tokens", "nonce", "options", "posts", "positions", "prefill", "prompt", "save-final-state", "seed-fraud", "sites-digest", "start-state", "state-commit-interval", "snapshots-dir", "temp", "timing", "tokens", "top-p", "trenches-dir"][..], crate::RUN_FLAGS, super::gpu::DEVICE_FLAGS].concat()), "kanonic claim");
    crate::apply_run_flags(&a, "kanonic claim");
    super::gpu::refuse_vectors_without_a_ptx(&a, "kanonic claim");
    super::gpu::require_vectors_with_a_ptx(&a, "kanonic claim");
    crate::announce_testing_flags(&a);
    // The DECISION claim (spec §8.8): a different request kind and post shape, so it is its own path from here.
    if a.contains_key("options") {
        decision_claim(&a);
        return;
    }
    // Every flag value is read here FIRST, with the wording of the site that uses it: a value that does not
    // parse is refused by name before anything is loaded or run (`--check-every` and `--state-commit-interval` are
    // used only after the model loads).
    const T: &str = "kanonic claim";
    for (n, what) in [("positions", "a count of positions"), ("prompt", "a count of tokens"), ("generate", "a count of tokens"), ("max-output-tokens", "a count of tokens"), ("check-every", "a count of positions"), ("draft", "a count of tokens")] {
        let _: Option<usize> = crate::get_flag(&a, T, n, what);
    }
    let _: Option<u64> = crate::get_flag(&a, T, "state-commit-interval", "an unsigned integer");
    let _: Option<u64> = crate::get_flag_with(&a, T, "snapshot-every", "a positive integer", |&m: &u64| m > 0);
    let _: Option<f64> = crate::get_flag(&a, T, "temp", "a number");
    let _: Option<f64> = crate::get_flag(&a, T, "top-p", "a number");
    let _: Option<crate::Hex32> = crate::get_flag(&a, T, "nonce", "64 hex characters");
    let _ = a.get("seed-fraud").map(|s| parse_fraud(s));
    let _: Option<u8> = crate::get_flag_with(&a, T, "prefill", "0 or 1", |&v| v <= 1);
    let _ = super::gpu::get_switch(&a, T, "sites-digest");
    let _ = a.get("draft-tokens").map(|p| read_draft_tokens(p));
    // The explicit length is checked BEFORE the machine paths (whose default prepares the fixture) and before any
    // token read; two lengths are refused rather than one silently winning.
    match (a.get("prompt"), a.get("positions")) {
        (Some(_), Some(_)) => {
            eprintln!("REFUSED: --prompt and --positions are two lengths; give one");
            std::process::exit(2);
        }
        (Some(_), None) => refuse_prompt_above_the_wire(crate::require_flag(&a, "kanonic claim", "prompt", "a count of tokens")),
        (None, Some(_)) => refuse_prompt_above_the_wire(crate::require_flag(&a, "kanonic claim", "positions", "a count of positions")),
        (None, None) => {}
    }
    // `--generate` belongs to the decoding mode (`--prompt P --generate n`): a teacher-forced run (`--positions`, or
    // no length flag) must refuse it by name rather than accept and ignore it.
    if a.contains_key("generate") && !a.contains_key("prompt") {
        eprintln!("REFUSED: --generate belongs to the decoding mode (--prompt P --generate n); this run is teacher-forced");
        std::process::exit(2);
    }
    // The teacher-forced sampler is greedy: --temp/--top-p are not read, so they are refused by name.
    if !a.contains_key("prompt") && (a.contains_key("temp") || a.contains_key("top-p")) {
        eprintln!("REFUSED: --temp/--top-p belong to the decoding mode (--prompt P); this run is teacher-forced (greedy)");
        std::process::exit(2);
    }
    // No default for a request field (every field is passed as an argument): the cadence K and the bound on generated
    // tokens in both modes, and the decoding mode's temperature and top-p, are
    // required before anything loads.
    let _: u64 = crate::require_flag(&a, T, "state-commit-interval", "an unsigned integer");
    let _: usize = crate::require_flag(&a, T, "max-output-tokens", "a count of tokens");
    if a.contains_key("prompt") {
        let _: f64 = crate::require_flag(&a, T, "temp", "a number");
        let _: f64 = crate::require_flag(&a, T, "top-p", "a number");
    }
    // Two modes. `--positions N` is the teacher-forced run: the whole
    // stream is the committed input and the sampler is greedy. `--prompt P
    // --generate n` is the decode loop.
    // The REQUEST's sampler fields: `temperature_q12` = τ × 4096 (0 = greedy), `top_p_q16` =
    // p × 65536; the machine's inverse temperature is derived from them (`SamplerParams::from_request`).
    let (prompt_len, generate, temperature_q12, top_p_q16) = if let Some(p) = a.get("prompt") {
        let _ = p;
        let prompt_len: usize = crate::require_flag(&a, "kanonic claim", "prompt", "a count of tokens");
        let generate: usize = crate::get_flag(&a, "kanonic claim", "generate", "a count of tokens").unwrap_or(0);
        let tau: f64 = crate::require_flag(&a, "kanonic claim", "temp", "a number");
        let top_p: f64 = crate::require_flag(&a, "kanonic claim", "top-p", "a number");
        if !(tau >= 0.0) || !(top_p > 0.0 && top_p <= 1.0) {
            eprintln!("bad sampler parameters: --temp must be >= 0 and --top-p in (0, 1]");
            std::process::exit(2);
        }
        (prompt_len, generate, (tau * 4096.0).round() as u64, (top_p * 65536.0).round() as u64)
    } else {
        let n: usize = crate::get_flag(&a, "kanonic claim", "positions", "a count of positions").unwrap_or_else(|| {
            eprintln!("kanonic claim: missing --positions N (teacher-forced) or --prompt P (decoding): no default length");
            std::process::exit(2)
        });
        (n, 0, 0, 65536)
    };
    let params = SamplerParams::from_request(temperature_q12, top_p_q16).unwrap_or_else(|e| {
        eprintln!("bad sampler parameters: {e}");
        std::process::exit(2);
    });
    // The length is explicit here and the request's input IS the prompt: refuse it before the machine paths (whose
    // default prepares the fixture), the model, the token file, the snapshot or the sampler seed.
    refuse_prompt_above_the_wire(prompt_len);
    // The plan's arithmetic is checked BEFORE the machine paths too: `total + 1` is later used
    // for the per-position bookkeeping, so the sum must leave room for it, and an impossible plan must not prepare the
    // fixture.
    let Some(total) = plan_total(prompt_len, generate) else {
        eprintln!(
            "REFUSED: --prompt/--positions {prompt_len} plus --generate {generate} overflows the pass counter (and its +1 bookkeeping)"
        );
        std::process::exit(2);
    };
    // No default input or output: the requester's nonce, the token file and the posts' folder.
    let nonce: [u8; 32] = crate::require_flag::<crate::Hex32>(&a, "kanonic claim", "nonce", "64 hex characters").0;
    let tokens_file = crate::require_flag::<String>(&a, "kanonic claim", "tokens", "a path");
    let posts_dir = std::path::PathBuf::from(crate::require_flag::<String>(&a, "kanonic claim", "posts", "a path"));
    let machine = kanonic_dispute::honest::MachinePaths::from_args(&a, "kanonic claim");
    eprintln!("kanonic claim: {}", machine.describe());
    let mut fraud = a.get("seed-fraud").map(|s| parse_fraud(s));
    // The CLIENT's bound on generated tokens (required). A truncation seed binds k more than it generates.
    let max_new_tokens: u64 = match &fraud {
        Some(Fraud::Truncate(k)) => (generate + *k) as u64,
        _ => crate::require_flag(&a, "kanonic claim", "max-output-tokens", "a count of tokens"),
    };
    assert!(generate as u64 <= max_new_tokens, "--generate {generate} exceeds --max-output-tokens {max_new_tokens}");
    assert!(prompt_len >= 1, "the prompt must hold at least one token");
    if let Some(Fraud::Token(p)) = &fraud {
        let p = *p;
        assert!(
            p >= prompt_len && p < total,
            "token:{p} must name a GENERATED position, i.e. in [{prompt_len}, {total})"
        );
    }
    if let Some(Fraud::GarbageRoot(p)) = &fraud {
        let p = *p;
        assert!(p >= 1 && p <= total, "garbage-root:{p} must name a root C_1..C_{total}");
    }
    if let Some(Fraud::Trace(p) | Fraud::Mid(p) | Fraud::StateLeaf(p) | Fraud::HiddenState(p)) = &fraud {
        let p = *p;
        assert!(p >= 1 && p <= total, "trace:/mid:/state-leaf:/hidden-state:{p} must name a position with a pass behind it, 1..={total}");
    }
    // The operator's own snapshots (`kanonic_dispute::play::Snapshot`): the state at every position that is a multiple
    // of M, its choice, independent of the claim's K, so a later answer replays from the nearest one.
    let snapshots: Option<(u64, std::path::PathBuf)> = match (a.get("snapshot-every"), a.get("snapshots-dir")) {
        (None, None) => None,
        (Some(_), Some(d)) => {
            let m: u64 = crate::require_flag_with(&a, "kanonic claim", "snapshot-every", "a positive integer", |&m: &u64| m > 0);
            require_fresh_dir(std::path::Path::new(d), "snapshot", "snapshots-dir");
            Some((m, std::path::PathBuf::from(d)))
        }
        _ => {
            eprintln!("--snapshot-every M and --snapshots-dir D go together");
            std::process::exit(2);
        }
    };
    // The posts (`kanonic_dispute::posts`): post 0 the request, then one post per trench as it completes.
    require_fresh_dir(&posts_dir, "post", "posts");
    // The operator's OWN copy of each trench's digests (`kanonic_dispute::layout::TrenchDigests`): what it answers a
    // dispute's reveals from. Nothing publishes or commits them.
    let trenches_dir = a.get("trenches-dir").map(std::path::PathBuf::from);
    if let Some(d) = &trenches_dir {
        require_fresh_dir(d, "trench", "trenches-dir");
    }
    let write_snapshot = |t: usize, st: &kanonic_machine::state::State| {
        if let Some((m, d)) = &snapshots {
            if t as u64 % m == 0 {
                publish(d, &format!("snapshot-{t}.bin"), &kanonic_dispute::play::Snapshot::bytes_of(t as u64, st));
            }
        }
    };
    let commit_every: u64 = crate::require_flag(&a, "kanonic claim", "state-commit-interval", "an unsigned integer");
    if commit_every == 0 || commit_every > MAX_STATE_COMMIT_INTERVAL {
        eprintln!("--state-commit-interval must be in 1..={MAX_STATE_COMMIT_INTERVAL}");
        std::process::exit(2);
    }
    // A committed position: a multiple of K, or the end (the final state is always committed).
    let committed_at = |p: usize| p as u64 % commit_every == 0 || p == total;
    if let Some(Fraud::StateLeaf(p) | Fraud::GarbageRoot(p)) = &fraud {
        if !committed_at(*p) {
            eprintln!("state-leaf:/garbage-root:{p} names a position off the committed ones of --state-commit-interval {commit_every}: it commits no state");
            std::process::exit(2);
        }
    }
    if let Some(Fraud::Media(p)) = &fraud {
        assert!(*p < prompt_len, "media:{p} must name a PROMPT position, i.e. in [0, {prompt_len})");
    }

    let mut model = load_model_at(&machine);
    // `--gpu <ptx>` runs the machine's work on the GPU, `--gpu host` on the host device that checks the
    // backend's bookkeeping. The trace sink is fed by the device path as by the CPU's; every READ of the state (the
    // commitment, the rebuilt-root check, an opening, a state seed) is preceded by `sync_state` (the
    // KDA states live on the device), so the claim is the CPU's, byte for byte.
    let gpu = set_device(&a, &mut model);
    let model = model;
    // `--tokens FILE`: the prompt's source (required). The claim publishes the prompt, so this is the only
    // token file any role reads.
    eprintln!("kanonic claim: prompt tokens from {tokens_file}");
    let toks = kanonic_dispute::honest::tokens_at(std::path::Path::new(&tokens_file));
    assert!(
        prompt_len <= toks.len(),
        "--prompt/--positions {prompt_len} exceeds the {} token stream",
        toks.len()
    );
    let model_root = decode_root_at(&machine);

    // The weight seed, placed before the run and measured after it.
    if let Some(Fraud::Mac(site)) = &mut fraud {
        let chosen = match site.take() {
            Some(f) => f,
            None => {
                // `mac:auto`: the honest C_1 first, then the ladder until a
                // placement both fires (the fault-effect witness) and moves C_1.
                let honest_c1 = {
                    let mut st = model.new_state();
                    let mut si = Sites::new();
                    let _ = model.step(&mut st, toks[0], &mut si);
                    commit_state(&st).root
                };
                let (rows, cols) = model.tensor_shape(MAC_TENSOR).expect("the dense gate projection exists");
                let mut found = None;
                'search: for &row in MAC_ROWS.iter().filter(|&&r| r < rows) {
                    for &col in MAC_COLS.iter().filter(|&&c| c < cols) {
                        for &delta in &MAC_DELTAS {
                            let f = WeightFault { tensor: MAC_TENSOR.to_string(), row, col, delta };
                            *model.fault.borrow_mut() = Some(f.clone());
                            model.reset_fault_effect();
                            let mut st = model.new_state();
                            let mut si = Sites::new();
                            let _ = model.step(&mut st, toks[0], &mut si);
                            let c1 = commit_state(&st).root;
                            let effect = model.fault_effect();
                            if effect.is_effective() && c1 != honest_c1 {
                                found = Some(f);
                                break 'search;
                            }
                        }
                    }
                }
                *model.fault.borrow_mut() = None;
                found.expect("some placement on the ladder moves C_1 — the dispute demo relies on the same fact")
            }
        };
        eprintln!(
            "SEEDED: mac fault {} row {} col {} delta {} for the whole run",
            chosen.tensor, chosen.row, chosen.col, chosen.delta
        );
        *model.fault.borrow_mut() = Some(chosen);
        model.reset_fault_effect();
    }

    let mut tokens: Vec<usize> = toks[..prompt_len].to_vec();
    if let Some(Fraud::Media(p)) = &fraud {
        // The last of the tokenizer's media ids, `<|media_pad|>` (claim.rs `MEDIA_TOKENS`).
        tokens[*p] = *kanonic_dispute::request::MEDIA_TOKENS.last().expect("four media ids");
        println!("SEED media:{p}: prompt token {p} is now {} (<|media_pad|>)", tokens[*p]);
    }
    // The start: the empty state, or `--start-state` (an authorized start's state, spec §8.4: the verifiers must
    // authorize its start root, and every challenger is given its bytes). Its MLA rows are derived by the run.
    let start = kanonic_dispute::honest::start_state_from_args(&a, "kanonic claim", &model.cfg, None).unwrap_or_else(|| model.new_state());
    let start_position = start.pos;
    // The model's stop token, from the operator's own config (the verifier reads its pinned copy).
    let stop = model.cfg.eos_token_id;
    // THE RUN (`kanonic_dispute::operator`): the request, then one post per trench as it completes, each
    // stored here as the run reports it. `--check-every N`: the incremental state root against a rebuild every N
    // committed positions; TESTING `--prefill 0` (`kanonic-tools`): the prompt pass by pass instead of chunked (the
    // same posts).
    let claim = TokenClaim {
        model_root,
        prompt: tokens,
        generate,
        max_output_tokens: max_new_tokens,
        temperature_q12,
        top_p_q16,
        client_nonce: nonce,
        state_commit_interval: commit_every,
        check_every: crate::get_flag(&a, "kanonic claim", "check-every", "a count of positions").unwrap_or(64),
        chunked_prefill: crate::get_flag_with::<u8>(&a, "kanonic claim", "prefill", "0 or 1", |&v| v <= 1) != Some(0) && fraud.is_none(),
        keep_trenches: trenches_dir.is_some(),
        snapshot_every: snapshots.as_ref().map(|(m, _)| *m),
        on_device: gpu.is_some(),
        seed: fraud.as_ref().and_then(Fraud::run_seed),
        // Drafting: `--draft N`, up to N proposals after each drawn token of the reply, run as one chunk and kept as far as the
        // machine's own draws agree; the binary's drafter is prompt lookup (0, the default: no drafting).
        draft: crate::get_flag(&a, "kanonic claim", "draft", "a count of tokens").unwrap_or(0),
        // The per-pass trace hashed on a worker (an honest run; a seeded one hashes in the step).
        trace_worker: true,
    };
    let mut lookup = PromptLookup;
    let mut replay = a.get("draft-tokens").map(|p| Replay(read_draft_tokens(p)));
    let drafter: Option<&mut dyn Drafter> = match (claim.draft > 0, replay.as_mut()) {
        (false, _) => None,
        (true, Some(r)) => Some(r),
        (true, None) => Some(&mut lookup),
    };
    let run = run_token_claim_with(&model, start, &claim, drafter, &mut |e| match e {
        // Atomically (written beside, then renamed): a reader never sees a partial post.
        ClaimEvent::Request { bytes, .. } => publish(&posts_dir, "post-0.bin", bytes),
        ClaimEvent::Trench { post, bytes, kept } => {
            publish(&posts_dir, &format!("post-{}.bin", post.index), bytes);
            if let (Some(t), Some(k)) = (&trenches_dir, kept) {
                publish(t, &format!("trench-{}.bin", post.index), &k.to_bytes());
            }
        }
        ClaimEvent::Snapshot { position, state } => write_snapshot(position, state),
        ClaimEvent::Draw { position, draw, vocab } => println!(
            "gen {:3}: token {:6} (argmax {:6}, kept {}/{}, D'={} of D={}, r={})",
            position, draw.token, draw.argmax, draw.kept, vocab, draw.d_kept, draw.d, draw.r
        ),
        ClaimEvent::Seeded(line) => eprintln!("{line}"),
    })
    .unwrap_or_else(|e| {
        match e {
            ClaimError::Wire(e) => eprintln!(
                "REFUSED: the request has no wire encoding: {e:?} (a token list above {} has none)",
                kanonic_dispute::wire::MAX_CLAIM_POSITIONS
            ),
            ClaimError::Sampler(e) => eprintln!("bad sampler parameters: {e}"),
        }
        std::process::exit(2)
    });
    let ClaimRun { request, posts, tokens, state, sites, commit_us, commit: commit_d, decode: decode_d, sample: sample_d, posts_bytes, non_greedy, kept_min, argmaxes, drafts_proposed, drafts_kept, draft_chunks, .. } = run;
    if claim.draft > 0 {
        eprintln!("DRAFT: {drafts_proposed} proposed, {drafts_kept} kept, in {draft_chunks} drafted chunks (prompt lookup, --draft {})", claim.draft);
    }
    // From here on `total` and `generate` are the passes actually run and the tokens actually generated: fewer than
    // requested after an honest early stop. The client's bound stays `max_output_tokens`, in the request.
    let total = tokens.len();
    let generate = total - prompt_len;
    if let Some(Fraud::Mac(_)) = &fraud {
        let e = model.fault_effect();
        assert!(e.is_effective(), "SEEDED: the mac fault fired {} times and changed nothing — the seed is inert", e.applied);
        eprintln!("SEEDED: mac fault effect applied {} changed {}", e.applied, e.changed);
    }
    if let Some(path) = a.get("save-final-state") {
        // The final state's bytes: what a later claim starts from once its start root is authorized.
        std::fs::write(path, state.serialize()).unwrap_or_else(|e| panic!("--save-final-state {path}: {e}"));
        println!("final state saved to {path} (position {})", state.pos);
    }
    // On request, the digest of the run's Sites (an A/B on a card: chunked and not, `--gpu-off chunk`).
    if super::gpu::get_switch(&a, "kanonic claim", "sites-digest") {
        eprintln!("SITES {}", kanonic_dispute::posts::sites_digest(&sites).iter().map(|b| format!("{b:02x}")).collect::<String>());
    }
    // What the device ran, so a run that silently fell back to the CPU cannot pass for a GPU claim.
    if let Some(d) = &gpu {
        d.report();
    }
    crate::report_timing();

    // An honest operator's posts must pass the checks every reader makes: the request's, then each post's, to a
    // complete stream. If they do not, the claim is malformed and no challenger reply is evidence of anything. (A seeded
    // garbage root or token is a VALUE, not a malformation.) The seeds that ARE malformed by design are posted anyway,
    // and the operator's own check must name them: a media token in the request, a truncated reply, an overrun.
    let own_request = kanonic_dispute::posts::verify_request(
        &request,
        &kanonic_machine::spec::spec_hash(),
        &model_root,
        &Start::empty(kanonic_machine::spec::spec_hash(), model_root, &model.cfg).state_root,
        &{
            // The operator's own start is admitted by construction: it is checking its posts, not its start.
            let mut own = kanonic_dispute::start_roots::AuthorizedStartRoots::new();
            own.add(request.start.root(), start_position);
            own
        },
        model.cfg.vocab_size as u64,
    );
    let own_stream = {
        let mut stream = PostStream::new(request.clone(), stop, model.cfg.vocab_size as u64).expect("the operator's own request: its cadence was admitted");
        let refused = posts.iter().find_map(|p| stream.accept(p.clone()).err().map(|e| e.hint));
        match refused {
            Some(e) => Err(format!("{e:?}")),
            None if !stream.is_complete() => Err("the reply has not ended".to_string()),
            None => Ok(()),
        }
    };
    match (&fraud, &own_request, &own_stream) {
        // The seeded request breaks the media rule alone, so its refusal's hint can only name that rule (a hint is never
        // normative: spec §8.4; this seed harness reads it because exactly one rule fails).
        (Some(Fraud::Media(p)), Err(kanonic_dispute::refusal::Refusal { hint: RequestError::MediaToken { position, id } }), _) if *position == *p as u64 => {
            eprintln!("SEEDED media: the posted request is malformed by design: MediaToken {{ position: {position}, id: {id} }}");
        }
        (Some(Fraud::Media(p)), r, _) => panic!("SEEDED media:{p}: the operator's own check must name MediaToken at {p}, got {r:?}"),
        (Some(Fraud::Truncate(_) | Fraud::Overrun), Ok(()), Err(e)) => {
            eprintln!("SEEDED {}: the posted reply is malformed by design: {e}", if matches!(fraud, Some(Fraud::Overrun)) { "overrun" } else { "truncate" });
        }
        (Some(Fraud::Truncate(_) | Fraud::Overrun), r, st) => panic!("SEEDED {fraud:?}: the operator's own check must refuse the reply, got {r:?} and {st:?}"),
        (_, r, st) => {
            r.as_ref().expect("the operator's own request must be admitted");
            st.as_ref().expect("the operator's own posts must be a complete stream");
        }
    }

    // Least squares over the per-position vector: `cost(i) = a + b*i`, in µs.
    // Reported as numbers, never beside a threshold this binary does not
    // evaluate. The fit is checkable against `commit_us_by_position` in the same artifact.
    let (fit_a, fit_b) = {
        let n = commit_us.len() as f64;
        let sx: f64 = (0..commit_us.len()).map(|i| i as f64).sum();
        let sy: f64 = commit_us.iter().sum();
        let sxx: f64 = (0..commit_us.len()).map(|i| (i * i) as f64).sum();
        let sxy: f64 = commit_us.iter().enumerate().map(|(i, y)| i as f64 * y).sum();
        let den = n * sxx - sx * sx;
        if den == 0.0 { (sy / n, 0.0) } else { ((sy * sxx - sx * sxy) / den, (n * sxy - sx * sy) / den) }
    };
    let dec_ms = decode_d.as_secs_f64() * 1000.0 / total as f64;
    let com_ms = commit_d.as_secs_f64() * 1000.0 / (total + 1) as f64;
    let ratio = dec_ms / (dec_ms + com_ms);
    println!(
        "claim: {total} passes ({prompt_len} prompt + {generate} generated), {} post(s) at K = {commit_every} in {}, {posts_bytes} B posted, derived root {}…",
        posts.len(),
        posts_dir.display(),
        &blake3::Hash::from_bytes(kanonic_dispute::posts::derived_root(&request, &posts)).to_hex()[..16],
    );
    println!(
        "sampler: temperature_q12={temperature_q12} (the machine's inverse {}) top_p_q16={} input_len={} ({})",
        params.temp_q12,
        params.top_p_q16,
        prompt_len,
        if params.is_greedy() { "greedy" } else { "sampled" }
    );
    // One draw per generated token: the first comes from the last PROMPT
    // transition, the last transition's logits are unconsumed. So the draws
    // are `generate`, never `generate − 1`.
    if generate >= 1 {
        let draws = generate;
        println!(
            "non-greedy draws: {non_greedy}/{draws} (sampled token ≠ argmax); smallest kept prefix {}; sampling {:.2} ms/draw",
            kept_min,
            sample_d.as_secs_f64() * 1000.0 / draws as f64
        );
    }
    println!(
        "E2′ (single run, same core): decode {dec_ms:.1} ms/token, commit {com_ms:.1} ms/token \
         → committed throughput {ratio:.3}x of uncommitted (threshold 0.90x)"
    );
    println!(
        "  commit vs context: {fit_a:.1} us + {fit_b:.4} us/position over {} commitments \
         (least squares on commit_us_by_position)",
        commit_us.len()
    );
    println!("  argmax stream head: {:?}", &argmaxes[..argmaxes.len().min(8)]);
    println!("  published tokens: {:?}", &tokens[..tokens.len().min(16)]);

    if let Some(path) = a.get("timing") {
        std::fs::write(
            path,
            serde_json::to_string_pretty(&serde_json::json!({
                "instrument": kanonic_tags::label::CLAIM_SERVE_PATH,
                "spec_hash": kanonic_machine::spec::spec_hash_hex(),
                "n_positions": total,
                "input_len": prompt_len,
                "generated": generate,
                "temperature_q12": temperature_q12,
                "machine_inverse_temp_q12": params.temp_q12,
                "top_p_q16": params.top_p_q16,
                "decode_ms_per_token": dec_ms,
                "commit_ms_per_position": com_ms,
                "commit_us_by_position": commit_us,
                "commit_fit_intercept_us": fit_a,
                "commit_fit_slope_us_per_position": fit_b,
                "sample_ms_per_draw": if generate >= 1 { sample_d.as_secs_f64() * 1000.0 / generate as f64 } else { 0.0 },
                "non_greedy_draws": non_greedy,
                "committed_throughput_ratio": ratio,
                "posted_bytes": posts_bytes,
                "state_bytes_final": state.serialize().len(),
                "note": "decode and commitment timed in ONE run on one core; the ratio \
                         is not affected by run-to-run variance. commit is over \
                         n_positions+1 calls (C_0 included).",
            }))
            .unwrap(),
        )
        .expect("write timing");
    }

    // The verdict, AFTER the timing artifact is on disk so a failing run
    // leaves its instrument behind. A short run is refused before the seeds,
    // because on a short run every seed would answer REFUSED.
    if let Some(what) = a.get("assert") {
        assert_eq!(what, "e2pp", "--assert takes `e2pp`");
        let honest = e2pp_verdict(total, dec_ms, com_ms, fit_b, E2PP_THROUGHPUT_FLOOR, E2PP_SHARE_CEILING);
        if let Err(msg) = &honest {
            if msg.starts_with("REFUSED") {
                eprintln!("{msg}");
                std::process::exit(2);
            }
        }
        let fired = e2pp_seeds(total, dec_ms, com_ms, fit_b);
        println!("E2″ seeds: {fired}/6 observed at their own arm (throughput, budget, input, slope, short, and the blind control)");
        match honest {
            Ok(v) => println!("E2″ ASSERTED at {total} positions: {v}"),
            Err(msg) => {
                eprintln!("E2″ FAILED at {total} positions: {msg}");
                std::process::exit(1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::plan_total;

    /// The plan's two boundaries: the sum and the later `+1` slot.
    #[test]
    fn the_plan_counter_is_checked_at_both_boundaries() {
        assert_eq!(plan_total(1, usize::MAX), None, "the sum overflows");
        assert_eq!(plan_total(1, usize::MAX - 1), None, "the +1 slot overflows");
        assert_eq!(plan_total(1, 1), Some(2), "a small plan");
    }
}
