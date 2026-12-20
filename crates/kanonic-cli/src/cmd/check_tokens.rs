//! The token check: is a claim's OUTPUT what the machine draws for its request?
//!
//! One teacher-forced run over the request's input and the output, in this process's own chunks: at every pass whose
//! successor is an output id, the run's own spec §7.2 draw on its own logits is compared with that id. The first one
//! that differs is reported, and the run stops there. A claim's trenches and its cadence K play no part: the chunks are
//! the checker's (`--chunk`, by default the tile its backend asks for), so a long output is checked in long chunks
//! whatever K the request chose.
//!
//! **What it is not.** It reads no operations root: an output whose ids are all right under a WRONG root is a match
//! here. It does not say that a reply ended as it must (it says whether the ids given end one). And a mismatch does not
//! name the trench a game is opened on: the first false root can precede the first wrong id. `kanonic challenge` does
//! all three. This is the fast answer to "are these the tokens?".
//!
//! The output is the ids of the posts present in `--posts DIR` (a published prefix is accepted: the reply need not have
//! ended), or the list `--output-tokens FILE` names (`{"ids": [...]}`, the repository's token-file form; no trench post
//! is read then). Post 0, the request, is admitted exactly as `kanonic challenge` admits it.
//!
//! ```text
//! kanonic check-tokens --posts DIR [--output-tokens FILE] [--chunk N] [--expect-request FILE] [--start-state FILE]
//!                      [--accepted-starts FILE] [--gpu PTX|host [--gpu-test-vectors DIR]]
//!                      --model DIR --commitment FILE --model-root HEX   the machine (no default)
//!   exit 0  TOKENS MATCH: every draw compared is the posted id
//!   exit 1  TOKEN MISMATCH: the first pass whose draw is not the posted id, with both ids
//!   exit 2  refused, nothing was checked: the posts are malformed or are a decision claim's, there is no output id,
//!           the list cannot be a reply to the request, or a flag is refused
//!   exit 3  this machine failed, nothing was checked: the device asked for does not open or qualify, the model's
//!           commitment does not check, or its config does not load
//! ```
//!
//! Run from the repository root.

use kanonic_dispute::honest::{load_model_at, MachinePaths};
use kanonic_dispute::posts::{admit_output, check_tokens, OutputError};

const TOOL: &str = "kanonic check-tokens";

/// The longest chunk a run may ask for: the longest tile a backend asks for (the FP64 route's).
const MAX_CHUNK: usize = 2048;

/// `--output-tokens FILE`: the ids of a `{"ids": [...]}` file, or a refusal naming the file (exit 2).
fn read_ids(path: &str) -> Vec<usize> {
    let refuse = |why: String| -> ! {
        eprintln!("{TOOL}: --output-tokens {path}: {why}");
        std::process::exit(2);
    };
    let bytes = kanonic_dispute::honest::read_regular(std::path::Path::new(path)).unwrap_or_else(|e| refuse(e.to_string()));
    let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap_or_else(|e| refuse(format!("not JSON: {e}")));
    let Some(ids) = value.get("ids").and_then(|x| x.as_array()) else {
        refuse("no `ids` array (the token-file form is {\"ids\": [...]})".to_string());
    };
    ids.iter().map(|x| x.as_u64().map(|n| n as usize).unwrap_or_else(|| refuse(format!("`{x}` is not a token id")))).collect()
}

/// What is said of an output that cannot be a reply to the request.
fn say_output_error(e: OutputError) -> String {
    match e {
        OutputError::Empty => "no output token: there is nothing to check, and a check of nothing is not a match".to_string(),
        OutputError::OutOfVocab { at, id } => format!("output token {at} (counted from 0) is {id}, outside the vocabulary"),
        OutputError::TooLong { max, got } => format!("{got} output tokens, and the request allows {max}"),
        OutputError::AfterStop { at } => format!("output token {at} (counted from 0) is the stop token and more follow it: a reply ends there"),
    }
}

pub fn main() {
    let a = crate::parse_flags(1);
    kanonic_dispute::honest::refuse_unknown_flags(
        &a,
        &[&["accepted-starts", "chunk", "expect-request", "gpu", "gpu-devices", "gpu-shard", "gpu-w2-placed", "gpu-test-vectors", "output-tokens", "posts", "sites-digest", "start-state"][..], crate::RUN_FLAGS, super::gpu::DEVICE_FLAGS].concat(),
        TOOL,
    );
    crate::apply_run_flags(&a, TOOL);
    super::gpu::refuse_vectors_without_a_ptx(&a, TOOL);
    super::gpu::require_vectors_with_a_ptx(&a, TOOL);
    // Every flag value is read FIRST, before the inputs are required: `--chunk N`.
    let asked_chunk: Option<usize> =
        crate::get_flag_with(&a, TOOL, "chunk", &format!("a number of passes from 1 to {MAX_CHUNK}"), |n: &usize| (1..=MAX_CHUNK).contains(n));
    let _ = super::gpu::get_switch(&a, TOOL, "sites-digest");
    let machine = MachinePaths::from_args(&a, TOOL);
    eprintln!("{TOOL}: {}", machine.describe());
    if !a.contains_key("posts") {
        eprintln!(
            "usage: kanonic check-tokens --posts DIR [--output-tokens FILE] [--chunk N] [--expect-request FILE] [--start-state FILE] \
             [--accepted-starts FILE] [--gpu PTX|host [--gpu-test-vectors DIR]] --model DIR --commitment FILE --model-root HEX"
        );
        std::process::exit(2);
    }
    let dir = std::path::PathBuf::from(&a["posts"]);
    let post0 = super::challenge::read_post0(&dir, TOOL);
    if kanonic_dispute::wire::is_decision_request(&post0) {
        eprintln!("{TOOL}: post 0 is a decision request: a decision claim posts a score, not tokens (kanonic challenge replays it)");
        std::process::exit(2);
    }
    // The output: the list given, or the ids of the posts present (a published prefix: the reply need not have ended).
    let (admitted, output) = match a.get("output-tokens") {
        Some(path) => {
            let admitted = super::challenge::admit_request(&a, &machine, &post0, TOOL);
            let ids = read_ids(path);
            println!("output: {} id(s) from {path} (no trench post is read)", ids.len());
            (admitted, ids)
        }
        None => {
            let admitted = super::challenge::admit_posts(&a, &machine, &post0, TOOL, false);
            let ids = admitted.stream.output().to_vec();
            (admitted, ids)
        }
    };
    let request = admitted.stream.request();
    let ended = admit_output(request, admitted.cfg.eos_token_id, admitted.cfg.vocab_size as u64, &output).unwrap_or_else(|e| {
        eprintln!("{TOOL}: {}", say_output_error(e));
        std::process::exit(2);
    });
    let mut model = load_model_at(&machine);
    let device = super::gpu::install_device(&a, &mut model, TOOL);
    let model = model;
    let start = super::challenge::posts_start_state(&a, &model, &admitted, TOOL);
    let chunk = asked_chunk.unwrap_or_else(|| model.replay_tile());
    eprintln!("{TOOL}: chunks of {chunk} pass(es)");
    // The run's own time: the model's load and the device's opening are not in it. Every chunk's logits are read back
    // before its draws are compared, so nothing of the run is still on a device when the clock is read.
    let clock = std::time::Instant::now();
    let found = check_tokens(&model, request, &output, &start, chunk);
    let seconds = clock.elapsed().as_secs_f64();
    if let Ok(c) = &found {
        eprintln!("{TOOL}: {} pass(es) in {seconds:.3} s ({:.1} a second), the load and the device's opening not counted", c.passes, c.passes as f64 / seconds.max(1e-9));
    }
    if let Some(d) = &device {
        d.report();
    }
    crate::report_timing();
    // On request, the digest of the run's Sites: an A/B on a card (chunked and not, `--gpu-off chunk`) compares them.
    if super::gpu::get_switch(&a, TOOL, "sites-digest") {
        if let Ok(c) = &found {
            eprintln!("SITES {}", c.sites_digest.iter().map(|b| format!("{b:02x}")).collect::<String>());
        }
    }
    let input = request.input_tokens.len() as u64;
    match found {
        Ok(c) => match c.mismatch {
            None => println!(
                "TOKENS MATCH: {} drawn token(s) checked over {} pass(es); {}",
                c.checked,
                c.passes,
                if ended { "the ids end a reply" } else { "the reply has not ended" }
            ),
            Some((pass, posted, drawn)) => {
                println!("TOKEN MISMATCH at pass {pass} (output token {}, counted from 0): posted {posted}, the machine draws {drawn}", pass + 1 - input);
                std::process::exit(1);
            }
        },
        Err(e) => {
            eprintln!("the check was not made: {e:?}");
            std::process::exit(2);
        }
    }
}
