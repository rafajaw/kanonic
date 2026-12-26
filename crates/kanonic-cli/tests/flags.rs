//! A command refuses a flag it does not read: exit 2, naming the flag. A flag silently ignored would let a typo, or a
//! flag meant for another command, run something else and say nothing. Run from the repository root, like every binary
//! here.

mod common;

use std::process::Command;

fn run(args: &[&str]) -> (i32, String) {
    let out = Command::new(common::bin_path(args))
        .args(args)
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .output()
        .expect("run kanonic");
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stderr).into_owned())
}

fn root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the repository root")
}

/// Status, stdout and stderr separately (the ruling is stdout; the switch announcement and markers are stderr).
fn run_env_full(args: &[&str], env: &[(&str, &str)]) -> (i32, String, String) {
    let mut c = Command::new(common::bin_path(args));
    c.args(args).current_dir(root());
    for (k, _) in std::env::vars_os() {
        if k.to_str().is_some_and(|k| k.starts_with("K3Q_")) {
            c.env_remove(k);
        }
    }
    for (k, v) in env {
        c.env(k, v);
    }
    let out = c.output().expect("run kanonic");
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// **The retired growth switch cannot touch the input**. `K3Q_VERIFY_GROW` no longer exists; with
/// either legacy value the ordinary verifier names it unknown, rules exactly as unset, and leaves the writable copy
/// byte-identical.
#[test]
fn the_retired_growth_switch_cannot_change_the_transcript() {
    kanonic_dispute::honest::ensure_fixture();
    let dir = "out/flags-retired";
    let _ = std::fs::remove_dir_all(root().join(dir));
    std::fs::create_dir_all(root().join(dir)).expect("the test's directory");
    let claim = common::explicit(&["claim", "--options", "7,11", "--prompt", "6", "--state-commit-interval", "3", "--temp", "1.0", "--posts", dir]);
    let (rc, out, err) = run_env_full(&claim.iter().map(String::as_str).collect::<Vec<_>>(), &[]);
    assert_eq!(rc, 0, "the decision claim: {out}{err}");
    let t = format!("{dir}/trench.bin");
    let dispute = common::explicit(&["dispute", "--posts", dir, "--operator", dir, "--force-trench", "1", "--transcript", &t]);
    let (rc, out, err) = run_env_full(&dispute.iter().map(String::as_str).collect::<Vec<_>>(), &[]);
    assert_eq!(rc, 0, "the forced trench transcript: {out}{err}");
    let original = std::fs::read(root().join(&t)).expect("the transcript");
    let verify0 = common::explicit(&["verify", "--posts", dir, "--transcript", &t]);
    let (rc0, out0, err0) = run_env_full(&verify0.iter().map(String::as_str).collect::<Vec<_>>(), &[]);
    assert_eq!(rc0, 0, "the unset control: {out0}{err0}");
    let ruling = out0.lines().find(|l| l.starts_with("REFUTED") || l.starts_with("FRAUD")).expect("a ruling").to_string();
    for v in ["grow", "truncate", ""] {
        let copy = format!("{dir}/copy-{v}.bin");
        std::fs::write(root().join(&copy), &original).expect("write the copy");
        let verify = common::explicit(&["verify", "--posts", dir, "--transcript", &copy]);
        let (rc, out, err) = run_env_full(&verify.iter().map(String::as_str).collect::<Vec<_>>(), &[("K3Q_VERIFY_GROW", v)]);
        assert_eq!(rc, rc0, "the retired switch {v:?} keeps the exit");
        assert!(out.contains(&ruling), "the retired switch {v:?} keeps the ruling: {out}");
        assert_eq!(std::fs::read(root().join(&copy)).expect("read the copy"), original, "the retired switch {v:?} cannot change the transcript");
        assert!(err.contains("K3Q_VERIFY_GROW is set, and no switch of this build has that name"), "the retired switch is named unknown: {err}");
    }
}

#[test]
fn every_protocol_command_refuses_a_flag_it_does_not_read() {
    // The flag comes first and alone where it can, so the refusal is the first thing each command does: before it
    // loads a model, reads a post or writes a file.
    let cases: [(&str, Vec<&str>); 5] = [
        ("kanonic claim", vec!["claim", "--no-such-flag", "1"]),
        ("kanonic challenge", vec!["challenge", "--no-such-flag", "1"]),
        ("kanonic dispute", vec!["dispute", "--no-such-flag", "1"]),
        ("kanonic verify", vec!["verify", "--no-such-flag", "1"]),
        ("kanonic start-root", vec!["start-root", "--state", "out/flags-none.state", "--no-such-flag", "1"]),
    ];
    for (tool, args) in cases {
        let (code, err) = run(&args);
        assert_eq!(code, 2, "{tool}: exit 2 (refused), stderr: {err}");
        assert!(err.contains(&format!("{tool}: unknown flag --no-such-flag")), "{tool}: the refusal names the tool and the flag: {err}");
    }
    // The machine's own tools too, each subcommand of `stream` by its own list.
    let tools: [(&str, Vec<&str>); 5] = [
        ("kanonic-tools layer", vec!["layer", "--no-such-flag", "1"]),
        ("kanonic-tools dump", vec!["dump", "--no-such-flag", "1"]),
        ("kanonic-tools stream embed", vec!["stream", "embed", "--no-such-flag", "1"]),
        ("kanonic-tools stream layer", vec!["stream", "layer", "--no-such-flag", "1"]),
        ("kanonic-tools stream head", vec!["stream", "head", "--no-such-flag", "1"]),
    ];
    for (tool, args) in tools {
        let (code, err) = run(&args);
        assert_eq!(code, 2, "{tool}: exit 2 (refused), stderr: {err}");
        assert!(err.contains(&format!("{tool}: unknown flag --no-such-flag")), "{tool}: the refusal names the tool and the flag: {err}");
    }
    // A flag one subcommand reads is unknown to another: `stream embed` does not read `--gpu`.
    let (code, err) = run(&["stream", "embed", "--gpu", "host"]);
    assert_eq!(code, 2, "stream embed --gpu: exit 2, stderr: {err}");
    assert!(err.contains("kanonic-tools stream embed: unknown flag --gpu"), "{err}");
    // Every flag `stream layer` does read passes the refusal: with all of them given but one required flag, what
    // stops it is that flag's absence, by name, never an unknown flag. Two runs, so each of the thirteen is given once
    // (the fourteenth, `--gpu-test-vectors`, goes with a PTX: its own test, below).
    let rest = [
        "--model", "out/flags-none", "--state-out", "out/flags-none.out", "--stats", "out/flags-none.json", "--gpu", "host", "--preload", "1",
        "--warmup", "1", "--capture", "0", "--routing-out", "out/flags-none.r", "--chunk", "2", "--gpu-shard", "2", "--gpu-w2-placed", "none",
    ];
    for (given, missing) in [(["--state-in", "out/flags-none.state"], "layer"), (["--layer", "0"], "state-in")] {
        let mut args = vec!["stream", "layer"];
        args.extend(given);
        args.extend(rest);
        let (code, err) = run(&args);
        assert_eq!(code, 2, "stream layer without --{missing}: exit 2, stderr: {err}");
        assert!(err.contains(&format!("missing --{missing}")) && !err.contains("unknown flag"), "a flag `stream layer` reads was refused: {err}");
    }
    // `stream head` likewise: each of its twelve flags but `--gpu-test-vectors` given, one required missing.
    let rest = [
        "--model", "out/flags-none", "--out", "out/flags-none.json", "--logits-out", "out/flags-none.bin", "--gpu", "host", "--chunk", "2", "--temp", "0.7",
        "--top-p", "0.9", "--warmup", "1", "--gpu-shard", "2", "--gpu-w2-placed", "none",
    ];
    for (given, missing) in [(["--state-in", "out/flags-none.state"], "tokens"), (["--tokens", "out/flags-none.tokens"], "state-in")] {
        let mut args = vec!["stream", "head"];
        args.extend(given);
        args.extend(rest);
        let (code, err) = run(&args);
        assert_eq!(code, 2, "stream head without --{missing}: exit 2, stderr: {err}");
        assert!(err.contains("missing --") && !err.contains("unknown flag"), "a flag `stream head` reads was refused: {err}");
    }
    // A flag another command reads is still unknown to this one: `verify` does not read `--operator`.
    let (code, err) = run(&["verify", "--posts", "out/flags-none", "--operator", "honest"]);
    assert_eq!(code, 2, "verify --operator: exit 2, stderr: {err}");
    assert!(err.contains("kanonic verify: unknown flag --operator"), "{err}");
}

fn run_env(args: &[&str], env: &[(&str, &str)]) -> (i32, String) {
    run_env_on(common::bin_path(args), args, env)
}

/// `run_env` on a binary the caller names.
fn run_env_on(bin: &str, args: &[&str], env: &[(&str, &str)]) -> (i32, String) {
    let mut c = Command::new(bin);
    c.args(args).current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."));
    // Only the switches the case sets: none inherited from the environment the tests run in.
    for (k, _) in std::env::vars_os() {
        if k.to_str().is_some_and(|k| k.starts_with("K3Q_")) {
            c.env_remove(k);
        }
    }
    for (k, v) in env {
        c.env(k, v);
    }
    let out = c.output().expect("run kanonic");
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stderr).into_owned())
}

/// **One parser, and it refuses a flag given twice.** The value after a flag is always its value, so a party's
/// text is never read as a flag; a flag given twice (the later copy silently replacing the earlier, the drift a caller
/// appending flags would never see), a bare argument and a flag with no value are refused by name, exit 2, by every
/// command that reads `--name value` pairs, before it does anything.
#[test]
fn a_flag_given_twice_a_bare_argument_or_a_missing_value_is_refused_by_every_command() {
    let commands: [(&str, Vec<&str>); 9] = [
        ("kanonic claim", vec!["claim"]),
        ("kanonic challenge", vec!["challenge"]),
        ("kanonic dispute", vec!["dispute"]),
        ("kanonic verify", vec!["verify"]),
        ("kanonic start-root", vec!["start-root"]),
        ("kanonic-tools layer", vec!["layer"]),
        ("kanonic-tools dump", vec!["dump"]),
        ("kanonic-tools stream", vec!["stream", "embed"]),
        ("kanonic model-root", vec!["model-root", "out/flags-none-ckpt"]),
    ];
    for (tool, head) in commands {
        for (tail, says) in [
            (vec!["--posts", "out/a", "--posts", "out/b"], "--posts given twice"),
            (vec!["stray"], "unexpected argument `stray`"),
            (vec!["--posts"], "missing value for --posts"),
        ] {
            let mut args = head.clone();
            args.extend(tail.iter().copied());
            let (code, err) = run(&args);
            assert_eq!(code, 2, "{tool} {tail:?}: exit 2 (refused), stderr: {err}");
            assert!(err.contains(&format!("{tool}: {says}")), "{tool} {tail:?}: the refusal names the tool and the reason: {err}");
        }
    }
    // A value that looks like a flag is a value: `--nonce --seed-fraud` is a nonce that does not parse, never a seed.
    let (code, err) = run(&["claim", "--nonce", "--seed-fraud", "--tokens", "/nonexistent/tokens.json"]);
    assert!(code != 0 && !err.contains("TESTING FLAG"), "a value is never read as a flag: {err}");
}

/// **A run that lies on purpose says so first**, and every `K3Q_*` switch set in the environment is reported
/// (what it does, or that no switch has that name), so a flag or a switch that drifted into a run is in its own log.
#[test]
fn a_testing_flag_is_announced_and_every_switch_set_is_reported() {
    let (_, err) = run_env(&["dispute", "--posts", "out/flags-none", "--operator", "out/flags-none", "--force-trench", "1"], &[]);
    assert!(err.contains("TESTING FLAG --force-trench 1: this run challenges a trench whatever its replay found"), "the lying challenger is announced: {err}");
    let (_, err) = run_env(&["claim", "--seed-fraud", "token:3", "--tokens", "/nonexistent/tokens.json"], &[]);
    assert!(err.contains("TESTING FLAG --seed-fraud token:3: this run publishes a FALSE claim on purpose"), "the seeded claim is announced: {err}");
    let (_, err) = run_env_on(common::TOOLS_BIN, &["claim", "--no-such-flag", "1"], &[("K3Q_GPU_LIFETIME", "1"), ("K3Q_NO_SUCH_SWITCH", "1"), ("K3Q_SHIM_HOST", "1")]);
    assert!(err.contains("K3Q_GPU_LIFETIME is set: TESTING: say the driver's return code"), "a known switch, with what it does: {err}");
    assert!(err.contains("K3Q_NO_SUCH_SWITCH is set, and no switch of this build has that name"), "an unknown switch (a typo) is named: {err}");
    assert!(err.contains("K3Q_SHIM_HOST is set: read by the tests, not by this binary"), "a tests-only switch: {err}");
    // A retired route switch is a name no switch of this build has (a flag replaces it).
    let (_, err) = run_env(&["claim", "--no-such-flag", "1"], &[("K3Q_TIMING", "1")]);
    assert!(err.contains("K3Q_TIMING is set, and no switch of this build has that name"), "a retired switch: {err}");
    let (_, err) = run_env(&["claim", "--no-such-flag", "1"], &[]);
    assert!(!err.contains("is set"), "no switch set, nothing reported: {err}");
}

/// **The switch table is the code's.** Every `"K3Q_…"` name a source file of the repository spells (the code
/// that reads it, tests included) is in `docs/cli.md`, and every name the table lists is spelled by some source file:
/// a switch added or removed without the table fails here.
#[test]
fn every_switch_the_code_spells_is_in_the_cli_table_and_back() {
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let doc = std::fs::read_to_string(repo.join("docs/cli.md")).expect("docs/cli.md");
    let mut spelled = std::collections::BTreeSet::new();
    let mut stack = vec![repo.join("crates")];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).expect("a crate directory").flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| ["rs", "c", "h", "cu"].contains(&x.to_str().unwrap_or(""))) && !p.ends_with("kanonic-cli/tests/flags.rs") {
                // (The C checkers read switches too: `getenv("K3Q_…")`.)
                // (This file is skipped: it spells a switch that does not exist, on purpose.)
                let text = std::fs::read_to_string(&p).expect("a source file");
                for (i, _) in text.match_indices("\"K3Q_") {
                    let name: String = text[i + 1..].chars().take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '_').collect();
                    if name.len() > "K3Q_".len() {
                        spelled.insert(name);
                    }
                }
            }
        }
    }
    assert!(spelled.len() >= 20, "the premise: the scan found the switches ({} names: the testing ones and the tests')", spelled.len());
    for name in &spelled {
        assert!(doc.contains(&format!("`{name}`")), "{name} is spelled in the code but not in docs/cli.md");
    }
    for (i, _) in doc.match_indices("`K3Q_") {
        let name: String = doc[i + 1..].chars().take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '_').collect();
        if name.len() > "K3Q_".len() {
            assert!(spelled.contains(&name), "docs/cli.md lists {name}, which no source file spells");
        }
    }
}

/// A card is opened with the test vector sets it is qualified on (`--gpu <ptx> --gpu-test-vectors DIR`). Each command
/// that reads `--gpu` refuses `--gpu-test-vectors` where there is no card to qualify (the host device, or no `--gpu`),
/// and the two that stop without their card refuse a PTX with no vector sets, all at once and by name (exit 2, before
/// any load). The flag has ONE name: `--gpu-vectors`, its earlier one, is an unknown flag to each command. And the
/// flag given is the flag READ: with it, a claim whose PTX is not there stops on the PTX file, not on a flag it was
/// given. The verifier's answer to a card it cannot open is the CPU's ruling, and that is checked where it rules
/// (`tests/dispute.rs`, with and without the flag).
#[test]
fn a_card_is_opened_with_the_vector_sets_it_is_qualified_on() {
    let cases: [(&str, &[&str], &str); 11] = [
        ("claim on the host device", &["claim", "--positions", "2", "--gpu", "host", "--gpu-test-vectors", "out/flags-none"], "kanonic claim: --gpu-test-vectors goes with --gpu <ptx>"),
        ("claim on the CPU", &["claim", "--positions", "2", "--gpu-test-vectors", "out/flags-none"], "kanonic claim: --gpu-test-vectors goes with --gpu <ptx>"),
        ("claim with a PTX alone", &["claim", "--positions", "2", "--gpu", "out/flags-none.ptx"], "kanonic claim: --gpu out/flags-none.ptx needs --gpu-test-vectors DIR"),
        ("a layer run on the host device", &["stream", "layer", "--layer", "0", "--gpu", "host", "--gpu-test-vectors", "out/flags-none"], "kanonic-tools stream layer: --gpu-test-vectors goes with --gpu <ptx>"),
        ("a layer run on the CPU", &["stream", "layer", "--layer", "0", "--gpu-test-vectors", "out/flags-none"], "kanonic-tools stream layer: --gpu-test-vectors goes with --gpu <ptx>"),
        ("a layer run with a PTX alone", &["stream", "layer", "--layer", "0", "--gpu", "out/flags-none.ptx"], "kanonic-tools stream layer: --gpu out/flags-none.ptx needs --gpu-test-vectors DIR"),
        ("the verifier on the host device", &["verify", "--posts", "out/flags-none", "--transcript", "out/flags-none.t", "--gpu", "host", "--gpu-test-vectors", "out/flags-none"], "kanonic verify: --gpu-test-vectors goes with --gpu <ptx>"),
        ("the verifier on the CPU", &["verify", "--posts", "out/flags-none", "--transcript", "out/flags-none.t", "--gpu-test-vectors", "out/flags-none"], "kanonic verify: --gpu-test-vectors goes with --gpu <ptx>"),
        ("the earlier name in a claim", &["claim", "--positions", "2", "--gpu", "out/flags-none.ptx", "--gpu-vectors", "out/flags-none"], "kanonic claim: unknown flag --gpu-vectors"),
        ("the earlier name in a layer run", &["stream", "layer", "--layer", "0", "--gpu", "out/flags-none.ptx", "--gpu-vectors", "out/flags-none"], "kanonic-tools stream layer: unknown flag --gpu-vectors"),
        ("the earlier name in the verifier", &["verify", "--posts", "out/flags-none", "--transcript", "out/flags-none.t", "--gpu", "out/flags-none.ptx", "--gpu-vectors", "out/flags-none"], "kanonic verify: unknown flag --gpu-vectors"),
    ];
    let mut wrong = Vec::new();
    for (what, args, reason) in cases {
        let (code, err) = run(args);
        if code != 2 || !err.contains(reason) {
            wrong.push(format!("{what}: exit {code}, stderr {err}"));
        }
    }
    // Another subcommand of `stream` does not read the flag at all.
    let (code, err) = run(&["stream", "embed", "--gpu-test-vectors", "out/flags-none"]);
    if code != 2 || !err.contains("kanonic-tools stream embed: unknown flag --gpu-test-vectors") {
        wrong.push(format!("stream embed: exit {code}, stderr {err}"));
    }
    // The flag given is the flag read: the claim gets past both refusals above and stops where it opens its card, on
    // the PTX file that is not there. A reader that looked for another name would stop on the flag instead. Its posts
    // go to a directory of its own, emptied first (a claim refuses a directory that holds a post), and the stderr
    // line of the PTX file is the premise that the claim got as far as its card.
    let posts = "out/flags-card/posts";
    let _ = std::fs::remove_dir_all(root().join("out/flags-card"));
    let claim = common::explicit(&["claim", "--positions", "2", "--posts", posts, "--gpu", "out/flags-none.ptx", "--gpu-test-vectors", "out/flags-none"]);
    let (code, err) = run(&claim.iter().map(String::as_str).collect::<Vec<_>>());
    if code != 3 || !err.contains("--gpu: out/flags-none.ptx: ") || err.contains("needs --gpu-test-vectors") {
        wrong.push(format!("a claim whose PTX is not there, with the flag: exit {code}, stderr {err}"));
    }
    assert!(wrong.is_empty(), "{} cases:\n{}", wrong.len(), wrong.join("\n"));
}


/// **Every flag value is read by ONE rule.** A value that does not parse (or breaks its flag's rule) is
/// refused by name, exit 2, never a panic (exit 101). Every site is listed here with
/// the companions it needs to be reached, and every case is checked (the failures collected, not the first one).
#[test]
fn every_flag_value_that_does_not_parse_is_refused_by_name() {
    let fresh = "out/flags-values-states";
    let _ = std::fs::remove_dir_all(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(fresh));
    let none = "out/flags-none";
    let cases: Vec<(Vec<&str>, &str)> = vec![
        // claim, the token path: each value read before anything loads. The two values used only after the model loads
        // are given a model that does not exist: refused by their value, they were read first (a late read would stop
        // at the load instead).
        (vec!["claim", "--positions", "x"], "kanonic claim: --positions `x` is not a count of positions"),
        (vec!["claim", "--prompt", "x"], "kanonic claim: --prompt `x` is not a count of tokens"),
        (vec!["claim", "--prompt", "4", "--generate", "x"], "kanonic claim: --generate `x` is not a count of tokens"),
        (vec!["claim", "--prompt", "4", "--generate", "1", "--max-output-tokens", "x"], "kanonic claim: --max-output-tokens `x` is not a count of tokens"),
        (vec!["claim", "--check-every", "x", "--model", none, "--commitment", none, "--model-root", "0000000000000000000000000000000000000000000000000000000000000000"], "kanonic claim: --check-every `x` is not a count of positions"),
        (vec!["claim", "--state-commit-interval", "-1", "--model", none, "--commitment", none, "--model-root", "0000000000000000000000000000000000000000000000000000000000000000"], "kanonic claim: --state-commit-interval `-1` is not an unsigned integer"),
        (vec!["claim", "--snapshot-every", "x", "--snapshots-dir", fresh], "kanonic claim: --snapshot-every `x` is not a positive integer"),
        (vec!["claim", "--snapshot-every", "0", "--snapshots-dir", fresh], "kanonic claim: --snapshot-every `0` is not a positive integer"),
        (vec!["claim", "--prompt", "4", "--temp", "warm"], "kanonic claim: --temp `warm` is not a number"),
        (vec!["claim", "--prompt", "4", "--top-p", "most"], "kanonic claim: --top-p `most` is not a number"),
        (vec!["claim", "--nonce", "zz"], "kanonic claim: --nonce `zz` is not 64 hex characters"),
        (vec!["claim", "--seed-fraud", "trace:x"], "kanonic claim: --seed-fraud `trace:x`: `x` is not a position"),
        (vec!["claim", "--seed-fraud", "truncate:x"], "kanonic claim: --seed-fraud `truncate:x`: `x` is not a count"),
        (vec!["claim", "--seed-fraud", "mac:a,b"], "kanonic claim: --seed-fraud `mac:a,b`: takes `mac:tensor,row,col,delta`"),
        (vec!["claim", "--seed-fraud", "mac:t,1,2,x"], "kanonic claim: --seed-fraud `mac:t,1,2,x`: `x` is not a delta"),
        // claim, the decision path.
        (vec!["claim", "--options", "1,2", "--prompt", "x"], "kanonic claim: --prompt `x` is not a count of tokens"),
        (vec!["claim", "--options", "1,2", "--temp", "x"], "kanonic claim: --temp `x` is not a number"),
        (vec!["claim", "--options", "1,2", "--state-commit-interval", "x"], "kanonic claim: --state-commit-interval `x` is not an unsigned integer"),
        (vec!["claim", "--options", "1,2", "--nonce", "x"], "kanonic claim: --nonce `x` is not 64 hex characters"),
        // the other commands.
        (vec!["check-tokens", "--posts", none, "--chunk", "x"], "kanonic check-tokens: --chunk `x` is not a number of passes from 1 to"),
        (vec!["dispute", "--posts", none, "--operator", none, "--force-trench", "x"], "kanonic dispute: --force-trench `x` is not a number"),
        (vec!["dispute", "--posts", none, "--operator", none, "--force-token", "x"], "kanonic dispute: --force-token `x` is not a number"),
        (vec!["dispute", "--posts", none, "--operator", none, "--force-score", "x"], "kanonic dispute: --force-score `x` is not a pass number"),
        (vec!["layer", "--model", none, "--layer", "x", "--out", none], "kanonic-tools layer: --layer `x` is not a layer index"),
        (vec!["layer", "--model", none, "--layer", "1", "--out", none, "--tokens", "x"], "kanonic-tools layer: --tokens `x` is not a count of tokens"),
        (vec!["layer", "--model", none, "--layer", "1", "--out", none, "--seed", "x"], "kanonic-tools layer: --seed `x` is not an unsigned integer"),
        (vec!["layer", "--model", none, "--layer", "1", "--out", none, "--dsa-topk", "x"], "kanonic-tools layer: --dsa-topk `x` is not a count of positions"),
        (vec!["dump", "--model", none, "--tokens", none, "--out", none, "--positions", "x"], "kanonic-tools dump: --positions `x` is not a count of positions"),
        (vec!["stream", "embed", "--model", none, "--tokens", "spec/tokens1000.json", "--n", "x", "--state-out", none], "kanonic-tools stream embed: --n `x` is not a count of tokens"),
        (vec!["stream", "layer", "--model", none, "--layer", "x", "--state-in", none, "--state-out", none, "--stats", none], "kanonic-tools stream layer: --layer `x` is not a layer index"),
        // The run and device flags, read first like every value.
        (vec!["check-tokens", "--posts", none, "--threads", "0"], "kanonic check-tokens: --threads `0` is not a positive count"),
        (vec!["check-tokens", "--posts", none, "--section-times", "yes"], "kanonic check-tokens: --section-times `yes` is not 0 or 1"),
        (vec!["check-tokens", "--posts", none, "--gpu-off", "chunk,bogus"], "kanonic check-tokens: --gpu-off: `bogus` is not a kernel family"),
        (vec!["check-tokens", "--posts", none, "--gpu-off", "k2mf"], "kanonic check-tokens: --gpu-off: `k2mf` is not a kernel family"),
        // A family the list holds passes, so the refusal names the one after it.
        (vec!["check-tokens", "--posts", none, "--gpu-off", "k6p,bogus"], "kanonic check-tokens: --gpu-off: `bogus` is not a kernel family"),
        (vec!["check-tokens", "--posts", none, "--gpu-off", "batch"], "kanonic check-tokens: --gpu-off: `batch` is not a kernel family"),
        (vec!["check-tokens", "--posts", none, "--gpu-k2mf", "1"], "kanonic check-tokens: unknown flag --gpu-k2mf"),
        (vec!["check-tokens", "--posts", none, "--gpu-graphs", "1"], "kanonic check-tokens: unknown flag --gpu-graphs"),
        (vec!["check-tokens", "--posts", none, "--gpu-fp64", "2"], "kanonic check-tokens: --gpu-fp64 `2` is not 0 or 1"),
        (vec!["check-tokens", "--posts", none, "--kernel-times", "on"], "kanonic check-tokens: --kernel-times `on` is not 0 or 1"),
        (vec!["check-tokens", "--posts", none, "--gpu-expert-budget-mb", "-1"], "kanonic check-tokens: --gpu-expert-budget-mb `-1` is not a count of MiB"),
        (vec!["claim", "--draft", "x"], "kanonic claim: --draft `x` is not a count of tokens"),
        // The layer-by-layer replay: its directory exists already, and it takes no device.
        (vec!["challenge", "--posts", none, "--by-layer", none], "kanonic challenge: --by-layer out/flags-none: not a directory"),
        (vec!["dispute", "--posts", none, "--operator", none, "--by-layer", none], "kanonic dispute: --by-layer out/flags-none: not a directory"),
        (vec!["challenge", "--posts", none, "--by-layer", "spec", "--gpu", "host"], "kanonic challenge: --by-layer replays on the CPU: it does not go with --gpu"),
        (vec!["challenge", "--posts", none, "--by-layer", "spec", "--gpu-devices", "2"], "kanonic challenge: --by-layer replays on the CPU: it does not go with --gpu-devices"),
        (vec!["challenge", "--posts", none, "--by-layer", "spec", "--gpu-shard", "garbage"], "kanonic challenge: --by-layer replays on the CPU: it does not go with --gpu-shard"),
        (vec!["challenge", "--posts", none, "--by-layer", "spec", "--gpu-w2-placed", "none"], "kanonic challenge: --by-layer replays on the CPU: it does not go with --gpu-w2-placed"),
        (vec!["challenge", "--posts", none, "--by-layer", "spec", "--kernel-times", "1"], "kanonic challenge: --by-layer replays on the CPU: it does not go with --kernel-times"),
        (vec!["check-tokens", "--posts", none, "--by-layer", "spec"], "kanonic check-tokens: unknown flag --by-layer"),
    ];
    let mut fails = Vec::new();
    for (args, want) in &cases {
        let (code, err) = run(args);
        if code != 2 || !err.contains(want) || err.contains("panicked") {
            fails.push(format!("{args:?}: exit {code}, expected 2 with `{want}`: {}", err.lines().last().unwrap_or("")));
        }
    }
    assert!(fails.is_empty(), "{} of {} cases:\n{}", fails.len(), cases.len(), fails.join("\n"));
}

/// **The binary has no default model, input or output.** Every command that reads a model refuses to run
/// without `--model`, `--commitment` and `--model-root`, and refuses a commitment that carries another root; `claim`
/// refuses to run without its token file, the requester's nonce, its posts' folder and a length; `verify --weights`
/// without the trusted root. No request field has a default either: `claim` refuses
/// to run without `--state-commit-interval` and `--max-output-tokens`, and in the decoding mode without `--temp` and
/// `--top-p`; a decision claim without `--temp` and `--state-commit-interval`. Each by name, exit 2, before anything
/// loads (the raw binary here, nothing made explicit).
#[test]
fn the_binary_has_no_default_model_input_or_output() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the repository root");
    kanonic_dispute::honest::ensure_fixture();
    let (fx, commit) = ("out/fixture-v4-1-packed", "out/fixture-v4-1-packed/commit.json");
    let hex = kanonic_dispute::honest::hex32(&kanonic_dispute::honest::read_root_checked(&root.join(commit)).expect("the fixture's root"));
    let other = format!("{}{}", &hex[..63], if hex.ends_with('0') { "1" } else { "0" });
    let posts = "out/flags-machine-posts";
    let _ = std::fs::remove_dir_all(root.join(posts));
    let full = |extra: &[&'static str]| -> Vec<String> {
        let mut v: Vec<String> = ["claim", "--positions", "4", "--max-output-tokens", "0", "--state-commit-interval", "1", "--tokens", "spec/tokens1000.json", "--posts", posts, "--nonce", &"ab".repeat(32), "--model", fx, "--commitment", commit, "--model-root", &hex]
            .iter()
            .map(|s| s.to_string())
            .collect();
        // Drop the flags `extra` names (each with its value), so one input at a time is missing.
        for f in extra {
            if let Some(i) = v.iter().position(|a| a == f) {
                v.drain(i..i + 2);
            }
        }
        v
    };
    let mut cases: Vec<(Vec<String>, String)> = vec![
        (full(&["--model"]), "kanonic claim: missing --model".into()),
        (full(&["--commitment"]), "kanonic claim: missing --commitment".into()),
        (full(&["--model-root"]), "kanonic claim: missing --model-root".into()),
        (full(&["--tokens"]), "kanonic claim: missing --tokens".into()),
        (full(&["--nonce"]), "kanonic claim: missing --nonce".into()),
        (full(&["--posts"]), "kanonic claim: missing --posts".into()),
        (full(&["--positions"]), "kanonic claim: missing --positions N (teacher-forced) or --prompt P (decoding)".into()),
        (full(&["--state-commit-interval"]), "kanonic claim: missing --state-commit-interval".into()),
        (full(&["--max-output-tokens"]), "kanonic claim: missing --max-output-tokens".into()),
    ];
    // The decoding mode's sampler fields: each missing alone.
    let decoding = |drop: &str| -> Vec<String> {
        let mut v: Vec<String> = ["claim", "--prompt", "4", "--generate", "2", "--temp", "1", "--top-p", "1", "--max-output-tokens", "2", "--state-commit-interval", "1", "--tokens", "spec/tokens1000.json", "--posts", posts, "--nonce", &"ab".repeat(32), "--model", fx, "--commitment", commit, "--model-root", &hex]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let i = v.iter().position(|a| a == drop).expect("a flag of the case");
        v.drain(i..i + 2);
        v
    };
    for f in ["--temp", "--top-p", "--max-output-tokens", "--state-commit-interval"] {
        cases.push((decoding(f), format!("kanonic claim: missing {f}")));
    }
    // A commitment naming another root than the trusted one is the machine's model failing its check: exit 3 (below).
    let mut wrong_root = full(&["--model-root"]);
    wrong_root.extend(["--model-root".to_string(), other.clone()]);
    let decision = |drop: &str| -> Vec<String> {
        let mut v: Vec<String> = ["claim", "--options", "1,2", "--prompt", "4", "--temp", "1", "--state-commit-interval", "4", "--tokens", "spec/tokens1000.json", "--posts", posts, "--nonce", &"ab".repeat(32), "--model", fx, "--commitment", commit, "--model-root", &hex]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let i = v.iter().position(|a| a == drop).expect("a flag of the case");
        v.drain(i..i + 2);
        v
    };
    cases.push((decision("--prompt"), "kanonic claim: missing --prompt (a decision claim's input length)".into()));
    cases.push((decision("--nonce"), "kanonic claim: missing --nonce".into()));
    cases.push((decision("--temp"), "kanonic claim: missing --temp".into()));
    cases.push((decision("--state-commit-interval"), "kanonic claim: missing --state-commit-interval".into()));
    for cmd in ["check-tokens", "challenge", "verify"] {
        let mut v: Vec<String> = [cmd, "--posts", posts, "--model", fx, "--commitment", commit].iter().map(|s| s.to_string()).collect();
        if cmd == "verify" {
            v.extend(["--transcript".to_string(), "out/flags-none".to_string()]);
        }
        cases.push((v, format!("kanonic {cmd}: missing --model-root")));
    }
    cases.push((
        ["dispute", "--posts", posts, "--operator", posts, "--commitment", commit, "--model-root", &hex].iter().map(|s| s.to_string()).collect(),
        "kanonic dispute: missing --model".into(),
    ));
    cases.push((
        ["verify", "--posts", posts, "--transcript", "out/flags-none", "--weights", "out/flags-none"].iter().map(|s| s.to_string()).collect(),
        "kanonic verify: missing --model-root".into(),
    ));
    let mut fails = Vec::new();
    for (args, want) in &cases {
        let a: Vec<&str> = args.iter().map(String::as_str).collect();
        let (code, err) = run(&a);
        if code != 2 || !err.contains(want.as_str()) || err.contains("panicked") {
            fails.push(format!("{args:?}: exit {code}, expected 2 with `{want}`: {}", err.lines().last().unwrap_or("")));
        }
    }
    let want = format!("carries the model root {hex}, not --model-root {other}");
    let (code, err) = run(&wrong_root.iter().map(String::as_str).collect::<Vec<_>>());
    if code != 3 || !err.contains(&want) || err.contains("panicked") {
        fails.push(format!("{wrong_root:?}: exit {code}, expected 3 with `{want}`: {}", err.lines().last().unwrap_or("")));
    }
    // The honest control: every input named, the claim runs.
    let (code, err) = run(&full(&[]).iter().map(String::as_str).collect::<Vec<_>>());
    if code != 0 {
        fails.push(format!("the control (every input named): exit {code}: {}", err.lines().last().unwrap_or("")));
    }
    assert!(fails.is_empty(), "{} of {} cases:\n{}", fails.len(), cases.len() + 1, fails.join("\n"));
}

/// **The libraries read no environment.** No source file of a library crate (every `crates/*/src` but the
/// CLI's, and but a crate's own `src/bin/` programs) calls `env::var` or `env::var_os`: a library's caller passes its
/// options (`GpuOptions`, `CudaOptions`, `timing::switch_on`, `par::set_threads`, `switch_on_verify_markers`). A
/// library that read a variable would hide a route switch from its caller and from the binary's own flags.
#[test]
fn the_libraries_read_no_environment() {
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut found = Vec::new();
    let mut scanned = 0;
    for krate in std::fs::read_dir(repo.join("crates")).expect("crates/").flatten() {
        if krate.file_name() == "kanonic-cli" {
            continue;
        }
        let mut stack = vec![krate.path().join("src")];
        while let Some(d) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&d) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    if p.file_name().is_some_and(|n| n != "bin") {
                        stack.push(p);
                    }
                } else if p.extension().is_some_and(|x| x == "rs") {
                    scanned += 1;
                    let text = std::fs::read_to_string(&p).expect("a source file");
                    for (n, line) in text.lines().enumerate() {
                        let code = line.split("//").next().unwrap_or("");
                        if code.contains("env::var(") || code.contains("env::var_os(") {
                            found.push(format!("{}:{}: {}", p.display(), n + 1, line.trim()));
                        }
                    }
                }
            }
        }
    }
    assert!(scanned > 50, "the premise: the scan read the libraries' sources ({scanned} files)");
    assert!(found.is_empty(), "a library reads the environment:\n{}", found.join("\n"));
}

/// **The release binary is what a user runs.** `kanonic` lists the user commands only; it refuses each lying
/// flag as an unknown flag (exit 2, before it reads anything), knows no tool command, and reads no TESTING switch (it
/// says so). `kanonic-tools` has the tools, the lying flags (announced) and the switches. The two run one library, so a
/// seeded claim made by `kanonic-tools` is ruled by the code `kanonic verify` runs.
#[test]
fn the_release_binary_has_no_lying_flag_no_tool_and_no_testing_switch() {
    let release = env!("CARGO_BIN_EXE_kanonic");
    let none = "/nonexistent/x";
    for (args, needle) in [
        (vec!["claim", "--seed-fraud", "token:3"], "kanonic claim: unknown flag --seed-fraud"),
        (vec!["claim", "--prefill", "0"], "kanonic claim: unknown flag --prefill"),
        (vec!["dispute", "--posts", none, "--operator", none, "--force-trench", "1"], "kanonic dispute: unknown flag --force-trench"),
        (vec!["dispute", "--posts", none, "--operator", none, "--force-token", "1"], "kanonic dispute: unknown flag --force-token"),
        (vec!["dispute", "--posts", none, "--operator", none, "--force-score", "1"], "kanonic dispute: unknown flag --force-score"),
        (vec!["stream", "embed"], "unknown subcommand `stream`"),
        (vec!["layer"], "unknown subcommand `layer`"),
        (vec!["dump"], "unknown subcommand `dump`"),
        (vec!["fixture"], "unknown subcommand `fixture`"),
        (vec!["lutgen"], "unknown subcommand `lutgen`"),
        (vec!["commit"], "unknown subcommand `commit`"),
    ] {
        let (code, err) = run_env_on(release, &args, &[]);
        assert_eq!(code, 2, "{args:?}: exit 2, stderr: {err}");
        assert!(err.contains(needle), "{args:?}: `{needle}` in: {err}");
        assert!(!err.contains("TESTING FLAG"), "{args:?}: nothing announced, nothing run: {err}");
    }
    let (_, usage) = run_env_on(release, &[], &[]);
    for c in ["claim", "challenge", "check-tokens", "dispute", "verify", "model-root", "start-root"] {
        assert!(usage.contains(&format!("  {c} ")), "the release usage lists `{c}`: {usage}");
    }
    for c in ["fixture", "lutgen", "dump", "layer", "stream"] {
        assert!(!usage.contains(&format!("  {c} ")), "the release usage does not list `{c}`: {usage}");
    }
    let (_, err) = run_env_on(release, &["claim", "--no-such-flag", "1"], &[("K3Q_GPU_LIFETIME", "1")]);
    assert!(err.contains("K3Q_GPU_LIFETIME is set: a TESTING switch, read by kanonic-tools, not by this binary"), "{err}");
    let (_, usage) = run_env_on(common::TOOLS_BIN, &[], &[]);
    for c in ["fixture", "lutgen", "dump", "layer", "stream", "claim", "dispute", "verify", "model-root"] {
        assert!(usage.contains(&format!("  {c} ")), "the tools usage lists `{c}`: {usage}");
    }
    let (_, err) = run_env_on(common::TOOLS_BIN, &["claim", "--seed-fraud", "token:3", "--tokens", "/nonexistent/tokens.json"], &[]);
    assert!(err.contains("TESTING FLAG --seed-fraud token:3"), "kanonic-tools runs the liar, announced: {err}");
}
