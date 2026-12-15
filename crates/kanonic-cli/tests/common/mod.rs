//! What the tests pass the binary, made EXPLICIT (the binary has no default model, token file, nonce or
//! length). A test names the fixture through [`explicit`]; the binary never chooses it.
#![allow(dead_code)]

use std::path::Path;

/// The gate fixture, relative to the repository root.
pub const FIXTURE: &str = "out/fixture-v4-1-packed";
/// The fixture's commitment.
pub const FIXTURE_COMMITMENT: &str = "out/fixture-v4-1-packed/commit.json";
/// The token file the tests' claims read.
pub const TOKENS: &str = "spec/tokens1000.json";
/// The nonce the tests' requests carry: the bytes of `k3q-demo-user-nonce-2026-08-23!!`, fixed so that every pinned
/// post set stays what it is.
pub const NONCE: &str = "6b33712d64656d6f2d757365722d6e6f6e63652d323032362d30382d32332121";

fn repo_root() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the repository root")
}

/// A commitment file's model root, as 64 hex characters.
pub fn root_hex_of(commitment: &Path) -> String {
    let root = kanonic_dispute::honest::read_root_checked(commitment).unwrap_or_else(|e| panic!("{}: {e}", commitment.display()));
    kanonic_dispute::honest::hex32(&root)
}

/// The fixture's model root (prepared first if missing).
pub fn fixture_root_hex() -> String {
    kanonic_dispute::honest::ensure_fixture();
    root_hex_of(&repo_root().join(FIXTURE_COMMITMENT))
}

/// The three machine flags naming the fixture.
pub fn fixture_flags() -> Vec<String> {
    vec!["--model".into(), FIXTURE.into(), "--commitment".into(), FIXTURE_COMMITMENT.into(), "--model-root".into(), fixture_root_hex()]
}

/// `args` with the fixture named where the test named no model, and `claim`'s inputs named where it named none: the
/// token file, the nonce, and with no length `--positions 24` (a decision claim: `--prompt 24`), the tests' length.
/// Never the posts' folder: a test names where its posts go.
pub fn explicit<S: AsRef<str>>(args: &[S]) -> Vec<String> {
    let v: Vec<String> = args.iter().map(|s| s.as_ref().to_string()).collect();
    let has = |f: &str| v.iter().any(|a| a == f);
    let cmd = v.first().map(String::as_str).unwrap_or("");
    let reads_model = matches!(cmd, "claim" | "check-tokens" | "challenge" | "dispute" | "verify") || cmd == "start-root";
    let mut out = v.clone();
    if reads_model && !has("--model") && !has("--weights") {
        out.extend(fixture_flags());
    }
    if cmd == "claim" {
        if !has("--tokens") {
            out.extend(["--tokens".to_string(), TOKENS.to_string()]);
        }
        if !has("--nonce") {
            out.extend(["--nonce".to_string(), NONCE.to_string()]);
        }
        if !has("--positions") && !has("--prompt") && !has("--options") {
            out.extend(["--positions".to_string(), "24".to_string()]);
        }
        // A decision claim's input length: the tests' length, 24.
        if has("--options") && !has("--prompt") {
            out.extend(["--prompt".to_string(), "24".to_string()]);
        }
        // The request's own fields have no default: the tests' values, named here where the test
        // named none. A decision claim: τ 1, K 4. The decoding mode: τ 1, top-p 1, the bound = `--generate`, K 1. The
        // teacher-forced mode: the bound 0, K 1 (its τ and top-p are refused by name, so never added).
        let value_of = |f: &str| v.iter().position(|a| a == f).and_then(|i| v.get(i + 1)).cloned();
        let mut add = |f: &str, val: String| {
            if !has(f) {
                out.extend([f.to_string(), val]);
            }
        };
        if has("--options") {
            add("--temp", "1".into());
            add("--state-commit-interval", "4".into());
        } else if has("--prompt") {
            add("--temp", "1".into());
            add("--top-p", "1".into());
            add("--max-output-tokens", value_of("--generate").unwrap_or_else(|| "0".into()));
            add("--state-commit-interval", "1".into());
        } else {
            add("--max-output-tokens", "0".into());
            add("--state-commit-interval", "1".into());
        }
    }
    out
}

/// `kanonic-tools`: the machine's tools, the lying flags and the TESTING switches.
pub const TOOLS_BIN: &str = env!("CARGO_BIN_EXE_kanonic-tools");

/// The binary a test's command runs on: `kanonic-tools` for the machine's own tools (`fixture`, `lutgen`,
/// `dump`, `layer`, `stream`) and for a run that lies on purpose (`--seed-fraud`, `--force-*`); `kanonic`, the release
/// binary, for everything else. A test that sets a TESTING switch names `TOOLS_BIN` itself.
pub fn bin_path<S: AsRef<str>>(args: &[S]) -> &'static str {
    const TOOLS: [&str; 5] = ["fixture", "lutgen", "dump", "layer", "stream"];
    const LIES: [&str; 4] = ["--seed-fraud", "--force-trench", "--force-token", "--force-score"];
    let first = args.first().map(|s| s.as_ref()).unwrap_or("");
    if TOOLS.contains(&first) || args.iter().any(|a| LIES.contains(&a.as_ref())) {
        TOOLS_BIN
    } else {
        env!("CARGO_BIN_EXE_kanonic")
    }
}
