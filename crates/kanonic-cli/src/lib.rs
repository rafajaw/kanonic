//! The command line's code, behind TWO binaries. Run them from the repository root.
//!
//! - **`kanonic`, the release binary: what a real user runs.** The protocol's roles as separate subcommands, each a
//!   separate process: the operator (`claim`), the challenger (`challenge`, `check-tokens`), the game (`dispute`), the
//!   third-party verifier (`verify`), and two pure computations (`model-root`, `start-root`). It refuses every flag
//!   that makes a run lie on purpose, and it reads no testing switch.
//! - **`kanonic-tools`: the machine's own tools and the testers.** `fixture`, `lutgen`, `dump`, `layer`, `stream`, and
//!   the user commands with the lying flags (`--seed-fraud`, `--force-*`) and the TESTING switches enabled: the same
//!   library code, so a liar's claim or a forced challenge is still ruled by the code `kanonic verify` runs.

pub mod cmd {
    pub mod challenge;
    pub mod check_tokens;
    pub mod claim;
    pub mod dispute;
    pub mod dump;
    pub mod fixture;
    pub mod gpu;
    pub mod layer;
    pub mod lutgen;
    pub mod model_root;
    pub mod start_root;
    pub mod stream;
    pub mod verify;
}

/// The arguments a subcommand sees: a program name (`kanonic <subcommand>`), then the subcommand's own arguments. Each
/// command parses them exactly as it did when it was its own binary (`.skip(1)`, `.nth(1)`).
pub fn args() -> std::vec::IntoIter<String> {
    let all: Vec<String> = std::env::args().collect();
    let sub = all.get(1).map(String::as_str).unwrap_or("");
    // A tool's messages name `kanonic-tools`; a user command's name `kanonic`, in either binary (as its own constants do).
    let binary = if TOOL_COMMANDS.iter().any(|(name, _, _)| *name == sub) { "kanonic-tools" } else { "kanonic" };
    let mut v = vec![format!("{binary} {sub}")];
    v.extend(all.into_iter().skip(2));
    v.into_iter()
}

/// **A subcommand's `--name value` pairs**, after its first `skip` arguments (the program name, then any positional
/// ones). The argument after a flag is ALWAYS its value, so a value is never read as a flag, whatever it holds (a
/// party's text `--seed-fraud`, passed as one argument, is a value). Refused by name, exit 2: a bare argument where a
/// flag belongs, a flag with no value, and a flag given TWICE (the later copy would silently replace the earlier one).
pub(crate) fn parse_flags(skip: usize) -> std::collections::BTreeMap<String, String> {
    let tool = args().next().unwrap_or_default();
    parse_flags_from(args().skip(skip)).unwrap_or_else(|e| {
        eprintln!("{tool}: {e}");
        std::process::exit(2);
    })
}

/// **A flag's value, read by ONE rule**: absent, `None`; present, parsed as `T` and accepted by `ok`, or the
/// command is refused by name before it does anything (exit 2: `<tool>: --<name> `<value>` is not <what>`), as an
/// unknown flag is. Every command reads its flag values through this: a value that did not parse once stopped a command
/// by a panic, exit 101.
pub(crate) fn get_flag_with<T: std::str::FromStr>(
    a: &std::collections::BTreeMap<String, String>,
    tool: &str,
    name: &str,
    what: &str,
    ok: impl Fn(&T) -> bool,
) -> Option<T> {
    let v = a.get(name)?;
    match v.parse::<T>() {
        Ok(x) if ok(&x) => Some(x),
        _ => {
            eprintln!("{tool}: --{name} `{v}` is not {what}");
            std::process::exit(2)
        }
    }
}

/// [`get_flag_with`] with no rule beyond the parse.
pub(crate) fn get_flag<T: std::str::FromStr>(a: &std::collections::BTreeMap<String, String>, tool: &str, name: &str, what: &str) -> Option<T> {
    get_flag_with(a, tool, name, what, |_| true)
}

/// [`get_flag`] for a flag the command cannot run without: absent, refused by name (exit 2: `<tool>: missing --<name>`).
pub(crate) fn require_flag<T: std::str::FromStr>(a: &std::collections::BTreeMap<String, String>, tool: &str, name: &str, what: &str) -> T {
    get_flag(a, tool, name, what).unwrap_or_else(|| {
        eprintln!("{tool}: missing --{name}");
        std::process::exit(2)
    })
}

/// [`require_flag`] with [`get_flag_with`]'s rule.
pub(crate) fn require_flag_with<T: std::str::FromStr>(
    a: &std::collections::BTreeMap<String, String>,
    tool: &str,
    name: &str,
    what: &str,
    ok: impl Fn(&T) -> bool,
) -> T {
    get_flag_with(a, tool, name, what, ok).unwrap_or_else(|| {
        eprintln!("{tool}: missing --{name}");
        std::process::exit(2)
    })
}

/// 32 bytes written as 64 hex characters (a nonce, a root), for [`get_flag`].
pub(crate) struct Hex32(pub [u8; 32]);

impl std::str::FromStr for Hex32 {
    type Err = ();
    fn from_str(s: &str) -> Result<Hex32, ()> {
        kanonic_dispute::honest::parse_hex32(s).map(Hex32).ok_or(())
    }
}

/// [`flags`] on a given argument list: the pairs, or the first refusal.
pub(crate) fn parse_flags_from(args: impl Iterator<Item = String>) -> Result<std::collections::BTreeMap<String, String>, String> {
    let mut out = std::collections::BTreeMap::new();
    let mut it = args;
    while let Some(a) = it.next() {
        let Some(key) = a.strip_prefix("--") else {
            return Err(format!("unexpected argument `{a}` (every argument here is `--name value`)"));
        };
        let Some(val) = it.next() else {
            return Err(format!("missing value for --{key}"));
        };
        if out.insert(key.to_string(), val).is_some() {
            return Err(format!("--{key} given twice"));
        }
    }
    Ok(out)
}

/// **The flags that make a run LIE on purpose, or drive it as only a test does** (`docs/cli.md`, "testing and
/// demonstration"): a seeded false claim, a forced challenge of an honest one, a claim drafted from a file's tokens. They
/// exist for the tests and the demonstrations; an operator, a challenger or a
/// verifier never passes one, and an integrator driving this tool must never let a party's input reach one
/// (SECURITY_CONSIDERATIONS.md §5, duty 14). One build carries them, so a run that uses one says so first, on stderr.
pub(crate) const TESTING_FLAGS: &[(&str, &str)] = &[
    ("seed-fraud", "this run publishes a FALSE claim on purpose"),
    ("force-trench", "this run challenges a trench whatever its replay found (a lying challenger)"),
    ("force-token", "this run challenges a token whatever its replay found (a lying challenger)"),
    ("force-score", "this run challenges the score whatever its replay found (a lying challenger)"),
    ("draft-tokens", "this run drafts from a file's tokens (a test of draft and verify: the posts are the plain run's)"),
    ("prefill", "with 0, this run reads its prompt pass by pass instead of chunked (a test of the chunked prefill: the posts are the same)"),
];

/// Announce every testing flag `a` holds ([`TESTING_FLAGS`]), before anything else is done.
pub(crate) fn announce_testing_flags(a: &std::collections::BTreeMap<String, String>) {
    for (flag, what) in TESTING_FLAGS {
        if let Some(v) = a.get(*flag) {
            eprintln!("TESTING FLAG --{flag} {v}: {what}. A test and demonstration flag, never a party's (docs/cli.md).");
        }
    }
}

/// **Every `K3Q_*` environment switch this binary reads** (`docs/cli.md` has the table). Every route and report switch
/// is a FLAG ([`RUN_FLAGS`], `cmd::gpu::DEVICE_FLAGS`, a command's own); what is left are the TESTING switches, which
/// make a device fail on purpose or trace a run, and which only the tools binary reads.
pub(crate) const SWITCHES: &[(&str, &str)] = &[
    ("K3Q_GPU_HOST_FAULT_AT", "TESTING: the host device's n-th memory call, and every later one, fails"),
    ("K3Q_GPU_LIFETIME", "TESTING: say the driver's return code of each creation and destruction of the CUDA context and the cuBLAS handle"),
    ("K3Q_VERIFY_COUNTS", "TESTING: one exact stderr marker at each verifier preflight, model load and adjudication when set to `1` (`docs/cli.md`)"),
];

/// The flags every command that runs the machine reads:
/// `--threads N` (the worker threads of a parallel load or step), `--section-times 1` (one `TIMING` line a section of
/// the machine at the end).
pub(crate) const RUN_FLAGS: &[&str] = &["section-times", "threads"];

/// Apply [`RUN_FLAGS`] for this process (each refused by name, exit 2, when it does not parse), and the TESTING switch
/// `K3Q_VERIFY_COUNTS=1`.
pub(crate) fn apply_run_flags(a: &std::collections::BTreeMap<String, String>, tool: &str) {
    if let Some(n) = get_flag_with::<usize>(a, tool, "threads", "a positive count", |&n| n >= 1) {
        kanonic_load::par::set_threads(n);
    }
    if cmd::gpu::get_switch(a, tool, "section-times") {
        kanonic_machine::timing::switch_on();
    }
    if is_tools() && std::env::var_os("K3Q_VERIFY_COUNTS").is_some_and(|v| v == "1") {
        kanonic_dispute::transcript::switch_on_verify_markers();
    }
    // Every device flag's value is read here too, FIRST: a command opens its device only after it
    // loads, and a bad value must not wait for that. (Absent flags are the defaults; a command that reads none of them
    // has refused them by name already.)
    let _ = cmd::gpu::gpu_options(a, tool);
    let _ = cmd::gpu::cuda_options(a, tool);
}

/// The names only the TESTS read (`docs/cli.md`): set, they change nothing in this binary.
const TEST_SWITCHES: &[&str] = &[
    "K3Q_EMU_K13F", "K3Q_EMU_K2F", "K3Q_EMU_K6P", "K3Q_EMU_THREADS", "K3Q_EXPERTS", "K3Q_K31_CKPT", "K3Q_K31_CONFIG", "K3Q_K31_FETCH", "K3Q_K31_HALF", "K3Q_K31_KEEP",
    "K3Q_K31_PIECE", "K3Q_K31_TIKTOKEN", "K3Q_K31_TOKENIZER_CONFIG", "K3Q_K31_TOKENIZER_VECTORS", "K3Q_LAYER", "K3Q_PASSES",
    "K3Q_SHARD_DIR", "K3Q_SHIM_HOST", "K3Q_EXACT_ONLY",
];

/// Say, on stderr, every `K3Q_*` switch set in this process's environment: what it does, or that no switch of this build
/// has that name (a typo reads as a switch that silently did nothing). A switch that drifted into an environment is
/// visible in the run's own log.
fn report_switches() {
    for (name, _) in std::env::vars_os() {
        let Some(name) = name.to_str().filter(|n| n.starts_with("K3Q_")) else { continue };
        match SWITCHES.iter().find(|(s, _)| *s == name) {
            Some((_, what)) if is_tools() => eprintln!("SWITCH {name} is set: {what}"),
            Some(_) => eprintln!("SWITCH {name} is set: a TESTING switch, read by kanonic-tools, not by this binary"),
            None if TEST_SWITCHES.contains(&name) => eprintln!("SWITCH {name} is set: read by the tests, not by this binary"),
            None => eprintln!("SWITCH {name} is set, and no switch of this build has that name (docs/cli.md)"),
        }
    }
}

/// **Where a run's time went**, on stderr: one `TIMING <section> <inclusive> s (self <self> s) <calls> calls` line a
/// section of the machine (`kanonic_machine::timing`), the form `stream layer` prints. Nothing unless `--section-times
/// 1` was given, which is also the only case the machine records a section.
pub(crate) fn report_timing() {
    for (name, tt) in kanonic_machine::timing::take() {
        eprintln!("TIMING {name} {:.4} s (self {:.4} s) {} calls", tt.incl_s, tt.self_s, tt.calls);
    }
}

/// The release binary's subcommands: what a real user runs. Their name, their entry point, and one line for
/// the usage text.
pub const USER_COMMANDS: &[(&str, fn(), &str)] = &[
    ("claim", cmd::claim::main, "operator: run the machine with commitment on and post the claim as it streams"),
    ("challenge", cmd::challenge::main, "challenger: replay a claim's posts, report the first divergence"),
    ("check-tokens", cmd::check_tokens::main, "check an output's tokens against the machine's own draws, in chunks of its own"),
    ("dispute", cmd::dispute::main, "the game on a claim's posts, played to its end: challenger, defender and referee"),
    ("verify", cmd::verify::main, "verifier: rule on a game's transcript, holding one piece of the model"),
    ("model-root", cmd::model_root::main, "a checkpoint's model root, and with --out its commitment file (was `commit`)"),
    ("start-root", cmd::start_root::main, "a saved state's line for your --accepted-starts file (HEX POSITION)"),
];

/// The tools binary's OWN subcommands (it runs the user commands too, with the testers enabled).
pub const TOOL_COMMANDS: &[(&str, fn(), &str)] = &[
    ("fixture", cmd::fixture::main, "write the synthetic K3.1 fixture"),
    ("lutgen", cmd::lutgen::main, "generate the nonlinearity tables exactly"),
    ("dump", cmd::dump::main, "dump a run's operands and boundaries"),
    ("layer", cmd::layer::main, "run one layer of a checkpoint"),
    ("stream", cmd::stream::main, "stream a checkpoint layer by layer (embed | layer | head)"),
];

static TOOLS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Whether this process is `kanonic-tools`: only then are the lying flags ([`TESTING_FLAGS`]) read and the TESTING
/// switches honoured. The release binary refuses the first as unknown flags and ignores the second.
pub(crate) fn is_tools() -> bool {
    TOOLS.get().copied().unwrap_or(false)
}

/// `known` without the lying flags in the release binary (they are unknown there), as they are in `kanonic-tools`.
pub(crate) fn get_known_flags<'a>(known: &[&'a str]) -> Vec<&'a str> {
    known.iter().copied().filter(|f| is_tools() || !TESTING_FLAGS.iter().any(|(t, _)| t == f)).collect()
}

/// The release binary: the user commands only.
pub fn run_release() {
    let _ = TOOLS.set(false);
    run(USER_COMMANDS, "kanonic");
}

/// The tools binary: its own tools, and the user commands with the testers enabled.
pub fn run_tools() {
    let _ = TOOLS.set(true);
    run(&[TOOL_COMMANDS, USER_COMMANDS].concat(), "kanonic-tools");
}

fn run(commands: &[(&str, fn(), &str)], binary: &str) {
    report_switches();
    let sub = std::env::args().nth(1);
    match commands.iter().find(|(name, _, _)| Some(*name) == sub.as_deref()) {
        Some((_, run, _)) => run(),
        None => {
            eprintln!("usage: {binary} <subcommand> [arguments]\n");
            for (name, _, what) in commands {
                eprintln!("  {name:<12} {what}");
            }
            if let Some(s) = sub {
                eprintln!("\nunknown subcommand `{s}`");
            }
            std::process::exit(2);
        }
    }
}
