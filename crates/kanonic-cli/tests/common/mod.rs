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

/// A command's exit code and output from `run`, after checking that a `challenge` or a `dispute` gives the same with
/// `--by-layer`: the same exit code, the same lines (but where the defender's digests came from, the transcript file's
/// name and the replay's time), the same transcript bytes, and nothing left in the directory it was given. One case
/// differs: a model whose weights do not load ends the whole-model run by a panic (exit 101), and is this machine's
/// failure by name (exit 3) with `--by-layer`.
#[allow(dead_code)]
pub fn both_ways(args: &[&str], run: &dyn Fn(&[&str]) -> (i32, String)) -> (i32, String) {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let whole = run(args);
    if !matches!(args.first(), Some(&"challenge" | &"dispute")) || args.contains(&"--gpu") {
        return whole;
    }
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let files = repo_root().join(format!("out/by-layer-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&files).expect("the replay's directory");
    let transcript = args.iter().position(|a| *a == "--transcript").map(|i| i + 1);
    let other = transcript.map(|i| format!("{}.by-layer", args[i]));
    let mut again: Vec<&str> = args.to_vec();
    if let (Some(i), Some(other)) = (transcript, &other) {
        again[i] = other;
    }
    let files_arg = files.to_str().expect("a path").to_string();
    again.extend(["--by-layer", &files_arg]);
    let by_layer = run(&again);
    if whole.0 == 101 && whole.1.contains("weights (run from the repository root)") {
        assert!(by_layer.0 == 3 && by_layer.1.contains("this machine failed") && by_layer.1.contains("does not load"), "{args:?}: weights that do not load, --by-layer: {by_layer:?}");
        std::fs::remove_dir(&files).unwrap_or_else(|e| panic!("{args:?}: --by-layer leaves nothing in its directory: {e}"));
        return whole;
    }
    let said = |log: &str| {
        let own = ["defender: ", "transcript: ", "kanonic challenge: the replay took "];
        log.lines().filter(|l| !own.iter().any(|p| l.starts_with(p))).map(str::to_string).collect::<Vec<_>>()
    };
    assert_eq!((by_layer.0, said(&by_layer.1)), (whole.0, said(&whole.1)), "{args:?}: --by-layer says the same");
    if let (Some(i), Some(other)) = (transcript, &other) {
        let read = |f: &str| std::fs::read(repo_root().join(f)).ok();
        assert_eq!(read(other), read(args[i]), "{args:?}: --by-layer keeps the same transcript");
        let _ = std::fs::remove_file(repo_root().join(other));
    }
    std::fs::remove_dir(&files).unwrap_or_else(|e| panic!("{args:?}: --by-layer leaves nothing in its directory: {e}"));
    whole
}

/// **`--by-layer` in a directory that takes no file**: `args` is a `challenge` or a `dispute` of an honest claim, and it
/// ends as this machine's failure (exit 3), with no divergence, no ruling and no transcript. It is also what shows that
/// the flag's replay is the one that ran: a whole-model replay writes nothing there.
#[cfg(unix)]
#[allow(dead_code)]
pub fn no_room(args: &[&str], run: &dyn Fn(&[&str]) -> (i32, String)) {
    use std::os::unix::fs::PermissionsExt;
    let dir = repo_root().join(format!("out/by-layer-closed-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the directory");
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).expect("closed to writing");
    let transcript = format!("{}.transcript", dir.display());
    let mut all = args.to_vec();
    all.extend(["--by-layer", dir.to_str().expect("a path")]);
    if args[0] == "dispute" {
        all.extend(["--transcript", &transcript]);
    }
    let (rc, log) = run(&all);
    let said = ["DIVERGENCE", "FRAUD", "REFUTED", "VOID", "evidence at"].iter().find(|w| log.contains(**w));
    assert!(rc == 3 && log.contains("this machine failed") && said.is_none() && !std::path::Path::new(&transcript).exists(), "{args:?}: exit {rc}, {said:?}: {log}");
    std::fs::remove_dir(&dir).expect("the directory holds nothing");
}
