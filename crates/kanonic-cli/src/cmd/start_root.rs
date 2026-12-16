//! `kanonic start-root`: a saved state's line for the user's `--accepted-starts FILE`. The verifier's
//! accepted starts (spec §8.4) are a file the USER writes, one `HEX POSITION` line a start; no command edits it. This
//! command is PURE: it reads the state's bytes and the model's config, computes the start root under THIS spec and
//! THIS model (`Start::root` over the spec root, the trusted model root and the state's root, after the state passes the
//! model's checks), and prints the line. It writes nothing.
//!
//! ```text
//! kanonic start-root --state FILE --model DIR --commitment FILE --model-root HEX
//!   exit 0  the line on stdout: `<64 hex> <position>`
//!   exit 2  refused: a flag is missing or refused, the state does not read, or it fails the model's checks
//!   exit 3  this machine failed: the model's commitment does not read or names another root than --model-root, or
//!           its config does not load
//! ```
//!
//! **A start's prompt is NOT private.** Every challenger replays from the start's state, so its bytes go to them, and an
//! MLA cache can be inverted back to the tokens that produced it. **Accept only a state you computed yourself**, by
//! running its prefix from the empty state with this model (`kanonic_dispute::start_roots`).

use std::collections::BTreeMap;

const TOOL: &str = "kanonic start-root";

pub fn main() {
    let a = crate::parse_flags(1);
    kanonic_dispute::honest::refuse_unknown_flags(&a, &["state"], TOOL);
    let state_path: String = crate::require_flag(&a, TOOL, "state", "a path");
    let machine = kanonic_dispute::honest::MachinePaths::from_args(&a, TOOL);
    let cfg = machine.config().unwrap_or_else(|e| {
        eprintln!("{TOOL}: this machine failed: its config does not load: {e}");
        std::process::exit(3);
    });
    let mut st_args = BTreeMap::new();
    st_args.insert("start-state".to_string(), state_path);
    let state = kanonic_dispute::honest::start_state_from_args(&st_args, TOOL, &cfg, None).expect("given");
    let dims = kanonic_dispute::honest::dims_from_config(&cfg);
    let mut one = kanonic_dispute::start_roots::AuthorizedStartRoots::new();
    let root = one
        .authorize(kanonic_machine::spec::spec_hash(), kanonic_dispute::honest::decode_root_at(&machine), &state, &dims)
        .unwrap_or_else(|e| {
            eprintln!("{TOOL}: refused: {e:?}");
            std::process::exit(2)
        });
    eprintln!("NOTE: a start's prompt is NOT private: its state goes to every challenger, and an MLA cache can be inverted back to the prompt.");
    println!("{} {}", kanonic_dispute::honest::hex32(&root), state.pos);
}
