//! The game through the binary. `kanonic claim --posts DIR --trenches-dir OP` publishes the posts and keeps each
//! trench's digests; `kanonic dispute --posts DIR --operator OP` replays the posts, opens the game at the first
//! difference and plays it to its end; `kanonic verify --posts DIR --transcript FILE` rules on the game's transcript
//! again, in another process that loads one piece of the model. Run from the repository root, like every binary here.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

const OUT: &str = "out/dispute";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("the repository root")
}

fn kanonic(args: &[&str]) -> (i32, String) {
    common::both_ways(args, &|args| kanonic_env(args, None))
}

/// `kanonic` with the host device's fault seed set (`Some(n)`: its n-th memory call fails, and every later one) or
/// removed from the environment (`None`).
fn kanonic_env(args: &[&str], fault_at: Option<u64>) -> (i32, String) {
    // The fault is a TESTING switch: only `kanonic-tools` reads it.
    let bin = if fault_at.is_some() { common::TOOLS_BIN } else { common::bin_path(args) };
    let mut cmd = Command::new(bin);
    cmd.args(common::explicit(args)).current_dir(root()).env_remove("K3Q_GPU_HOST_FAULT_AT");
    if let Some(n) = fault_at {
        cmd.env("K3Q_GPU_HOST_FAULT_AT", n.to_string());
    }
    let out = cmd.output().expect("run kanonic");
    (out.status.code().unwrap_or(-1), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

/// The operator: 12 passes at K = 4 (three trenches), its posts in `OUT/<name>`, its own directory `OUT/<name>-op`
/// holding a snapshot every 4 passes and, with `trenches`, each trench's kept digests.
fn claim(name: &str, fraud: Option<&str>, trenches: bool) -> (i32, String) {
    let (posts, op) = (format!("{OUT}/{name}"), format!("{OUT}/{name}-op"));
    let mut args = vec![
        "claim", "--prompt", "4", "--generate", "8", "--temp", "1.0", "--top-p", "0.9", "--state-commit-interval", "4", "--posts", &posts,
        "--snapshot-every", "4", "--snapshots-dir", &op,
    ];
    if trenches {
        args.extend(["--trenches-dir", &op]);
    }
    if let Some(f) = fraud {
        args.extend(["--seed-fraud", f]);
    }
    kanonic(&args)
}

fn dispute(name: &str, operator: &str, extra: &[&str]) -> (i32, String) {
    let (posts, op) = (format!("{OUT}/{name}"), format!("{OUT}/{operator}"));
    let mut args = vec!["dispute", "--posts", &posts, "--operator", &op];
    args.extend(extra);
    kanonic(&args)
}

/// The third party: `kanonic verify` on `name`'s posts and a transcript file. Its exit code and output.
fn verify(name: &str, transcript: &str) -> (i32, String) {
    kanonic(&["verify", "--posts", &format!("{OUT}/{name}"), "--transcript", transcript])
}

/// The game's ruling line in a log.
fn ruling(log: &str) -> &str {
    log.lines().find(|l| l.starts_with("FRAUD: ") || l.starts_with("REFUTED: ")).unwrap_or_else(|| panic!("no ruling in: {log}"))
}

#[test]
fn the_game_is_played_to_its_end_through_the_binary() {
    kanonic_dispute::honest::ensure_fixture();
    let _ = std::fs::remove_dir_all(root().join(OUT));
    std::fs::create_dir_all(root().join(OUT)).expect("the test's directory");

    // An honest claim: nothing to dispute.
    let (rc, log) = claim("honest", None, true);
    assert_eq!(rc, 0, "the honest claim: {log}");
    for j in 1..=3 {
        assert!(root().join(format!("{OUT}/honest-op/trench-{j}.bin")).exists(), "the operator keeps trench {j}'s digests");
    }
    let (rc, log) = dispute("honest", "honest-op", &[]);
    for command in ["challenge", "dispute"] {
        let (posts, operator) = (format!("{OUT}/honest"), format!("{OUT}/honest-op"));
        let mut args = vec![command, "--posts", &posts];
        args.extend(["--operator", &operator].iter().filter(|_| command == "dispute"));
        common::no_room(&args, &|args| kanonic_env(args, None));
    }
    assert!(rc == 0 && log.contains("NO DIVERGENCE"), "the honest posts: {log}");

    // Faults a consistent operator commits: its kept digests open the posted root, and the game convicts each at a
    // rule point of its own kind. (`mac:auto` is a weight of layer 0's FFN; `state-leaf` a forged layer root at the
    // end of trench 2; `mid` a forged mid digest of layer 1 at pass 5; `hidden-state` the real state of a KDA layer
    // changed after pass 5, which the next pass's attention shows.)
    let cases: [(&str, &str, &[&str]); 4] = [
        ("hidden", "hidden-state:6", &["FRAUD: trench 2, Node(Mid(2, ", "the output differs"]),
        ("mac", "mac:auto", &["FRAUD: trench 1, Node(Out(0, 0)): the output differs"]),
        ("stateleaf", "state-leaf:8", &["FRAUD: trench 2, Node(Layer(", "the state differs"]),
        ("mid", "mid:6", &["FRAUD: trench 2, Node(Mid(1, 1)): the output differs"]),
    ];
    for (name, fraud, want) in cases {
        let (rc, log) = claim(name, Some(fraud), true);
        assert_eq!(rc, 0, "{fraud}: the seeded claim is published: {log}");
        let t = format!("{OUT}/{name}.transcript");
        let (rc, log) = dispute(name, &format!("{name}-op"), &["--transcript", &t]);
        assert!(rc == 1 && want.iter().all(|w| log.contains(w)), "{fraud}: {log}");
        assert!(log.contains("reveal Ops: ") && !log.contains("token finish"), "{fraud}: a descent from the trench's root: {log}");
        // The game as one artifact: another process, holding the posts and the transcript, reads the same ruling, and
        // it loads only the piece of the model the last move needs.
        let (rc, again) = verify(name, &t);
        assert!(rc == 1 && ruling(&again) == ruling(&log), "{fraud}: the verifier's ruling from the transcript: {again}");
        assert!(again.contains("verifier: ") && (again.contains(" half") || again.contains(", the head") || again.contains(", the embedding row(s)")), "{fraud}: the verifier names the one piece it loads: {again}");
    }
    // A transcript that does not replay exactly rules nothing: one byte short, one byte long, another claim's posts.
    let whole = std::fs::read(root().join(format!("{OUT}/mid.transcript"))).expect("the transcript");
    for (what, bytes) in [("short", whole[..whole.len() - 1].to_vec()), ("long", [whole.clone(), vec![0]].concat())] {
        let t = format!("{OUT}/mid-{what}.transcript");
        std::fs::write(root().join(&t), bytes).expect("write");
        let (rc, log) = verify("mid", &t);
        assert!(rc == 4 && log.contains("VOID TRANSCRIPT") && !log.contains("FRAUD"), "a transcript one byte {what}: {log}");
    }
    let (rc, log) = verify("honest", &format!("{OUT}/mid.transcript"));
    assert!(rc == 4 && log.contains("VOID TRANSCRIPT") && !log.contains("FRAUD"), "a transcript replayed against other posts: {log}");

    // A substituted token (drawn by pass 5), the operator computing on from it: the trench's root agrees, and the token
    // is disputed directly, with no reveal.
    let (rc, log) = claim("token", Some("token:6"), true);
    assert_eq!(rc, 0, "the seeded claim is published: {log}");
    let t = format!("{OUT}/token.transcript");
    let (rc, log) = dispute("token", "token-op", &["--transcript", &t]);
    assert!(rc == 1 && log.contains("DIVERGENCE Token { trench: 2, pass: 5") && log.contains("FRAUD: trench 2, Token(5): the token differs") && log.contains("reveals: 0"), "a substituted token: {log}");
    let (rc, again) = verify("token", &t);
    assert!(rc == 1 && ruling(&again) == ruling(&log) && again.contains("holds the head only"), "the token's transcript, by a verifier holding the head and no embedding: {again}");

    // A posted root with no tree under it: no reveal of it can be made, and only the embedder's deadline rules.
    for (name, fraud) in [("garbage", "garbage-root:8"), ("trace", "trace:6")] {
        let (rc, log) = claim(name, Some(fraud), true);
        assert_eq!(rc, 0, "{fraud}: the seeded claim is published: {log}");
        let t = format!("{OUT}/{name}.transcript");
        let (rc, log) = dispute(name, &format!("{name}-op"), &["--transcript", &t]);
        assert!(rc == 5 && log.contains("NO VALID REVEAL of Ops") && !log.contains("FRAUD"), "{fraud}: {log}");
        assert!(!root().join(&t).exists(), "{fraud}: a game that was not ruled leaves no transcript");
    }

    // A lying challenger against the honest claim, the defender holding snapshots and NO trench file: every reveal and
    // the refuting evidence come from a replay from its nearest snapshot.
    let (rc, log) = claim("kept-states", None, false);
    assert_eq!(rc, 0, "the honest claim: {log}");
    assert!(!root().join(format!("{OUT}/kept-states-op/trench-2.bin")).exists() && root().join(format!("{OUT}/kept-states-op/snapshot-4.bin")).exists(), "the premise: snapshots and no trench file");
    let t = format!("{OUT}/forced.transcript");
    let (rc, log) = dispute("kept-states", "kept-states-op", &["--force-trench", "2", "--transcript", &t]);
    assert!(rc == 0 && log.contains("defender: trench 2 by a replay of passes 4..8 from the operator's snapshot") && log.contains("REFUTED: trench 2"), "a forced trench: {log}");
    let (rc, again) = verify("kept-states", &t);
    assert!(rc == 0 && ruling(&again) == ruling(&log), "a refuted challenge's transcript: {again}");
    let (rc, log) = dispute("kept-states", "kept-states-op", &["--force-token", "5", "--transcript", &format!("{OUT}/forced-token.transcript")]);
    assert!(rc == 0 && log.contains("REFUTED: trench 2, Token(5)") && log.contains("reveals: 0"), "a forced token: {log}");
    // And a defender that kept nothing at all: anyone, replaying from the request's start.
    let (rc, log) = dispute("honest", "nobody", &["--force-trench", "3"]);
    assert!(rc == 0 && log.contains("from the request's start") && log.contains("REFUTED: trench 3"), "a defender that kept nothing: {log}");

    // Usage: both forced targets, a target the posts do not hold, no operator.
    let (rc, _) = dispute("honest", "honest-op", &["--force-trench", "1", "--force-token", "5"]);
    assert_eq!(rc, 2, "both forced targets");
    let (rc, log) = dispute("honest", "honest-op", &["--force-trench", "4"]);
    assert!(rc == 2 && log.contains("does not open"), "a trench the posts do not hold: {log}");
    // `--force-score` is a decision claim's challenge; on this token claim it is refused, never ignored.
    let (rc, log) = dispute("honest", "honest-op", &["--force-score", "5"]);
    assert!(rc == 2 && log.contains("this claim is a token claim"), "--force-score on a token claim: {log}");
    let (rc, _) = kanonic(&["dispute", "--posts", &format!("{OUT}/honest")]);
    assert_eq!(rc, 2, "no operator directory");

    // The referee's choice: `--gpu host` runs the rule on the GPU backend over the host device. The GPU's
    // answer counts only when it is a ruling. A device that fails (the host device's fault seed: at its FIRST memory
    // call, a middle one and its LAST) leaves the rule to the CPU: the CPU's exit code and ruling line, and the line
    // that says the CPU decided. A GPU that does not open: the CPU rules. Every transcript above that was ruled: an
    // attention rule at a KDA layer (`hidden`), the dense FFN (`mac`), a state rule (`stateleaf`), a mid rule (`mid`),
    // the token rule (`token`), and two refuted challenges: a forced trench, whose rule makes no device call, and a forced
    // token.
    let legs = [
        ("hidden", "hidden", true),
        ("mac", "mac", true),
        ("stateleaf", "stateleaf", true),
        ("mid", "mid", true),
        ("token", "token", true),
        ("kept-states", "forced", false),
        ("kept-states", "forced-token", true),
    ];
    for (name, file, reaches) in legs {
        let t = format!("{OUT}/{file}.transcript");
        let posts = format!("{OUT}/{name}");
        let (rc, cpu) = verify(name, &t);
        assert!(rc == 0 || rc == 1, "{name}: the premise: the CPU rules: {cpu}");
        let gpu = |args: &[&str], fault_at: Option<u64>| {
            let mut all = vec!["verify", "--posts", posts.as_str(), "--transcript", t.as_str()];
            all.extend(args);
            kanonic_env(&all, fault_at)
        };
        let (rc_g, log) = gpu(&["--gpu", "host"], None);
        assert!(rc_g == rc && ruling(&log) == ruling(&cpu) && log.contains("verifier: ruled on the GPU"), "{name}: --gpu host: {log}");
        let n: u64 = log
            .lines()
            .find_map(|l| l.strip_prefix("verifier: the host device made ")?.strip_suffix(" memory calls")?.parse().ok())
            .unwrap_or_else(|| panic!("{name}: the host device's call count: {log}"));
        if !reaches {
            assert_eq!(n, 0, "{name}/{file}: the premise: the rule makes no device call: {log}");
            eprintln!("{name}/{file}: {} (exit {rc}); its rule makes no device call", ruling(&cpu));
            continue;
        }
        assert!(n >= 1, "{name}/{file}: the premise: the rule's run reaches the device: {log}");
        for at in [1, n.div_ceil(2), n] {
            let (rc_f, log) = gpu(&["--gpu", "host"], Some(at));
            assert!(
                rc_f == rc
                    && ruling(&log) == ruling(&cpu)
                    && log.contains("verifier: the CPU's run decides: the GPU's run gave no ruling")
                    && log.contains("the seeded device fault"),
                "{name}: --gpu host failing at its memory call {at} of {n}: {log}"
            );
        }
        // The release binary reads no TESTING switch: the fault set at the first call, it rules on the GPU.
        let o = Command::new(env!("CARGO_BIN_EXE_kanonic"))
            .args(common::explicit(&["verify", "--posts", posts.as_str(), "--transcript", t.as_str(), "--gpu", "host"]))
            .current_dir(root())
            .env("K3Q_GPU_HOST_FAULT_AT", "1")
            .output()
            .expect("run kanonic");
        let log = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        assert!(
            o.status.code() == Some(rc) && ruling(&log) == ruling(&cpu) && log.contains("verifier: ruled on the GPU") && !log.contains("the seeded device fault"),
            "{name}: the release binary with the fault switch set: {log}"
        );
        let (rc_m, log) = gpu(&["--gpu", "out/no-such.ptx"], None);
        assert!(
            rc_m == rc && ruling(&log) == ruling(&cpu) && log.contains("verifier: the GPU did not open (--gpu out/no-such.ptx needs --gpu-test-vectors DIR"),
            "{name}: a GPU that does not open, no test vectors named: {log}"
        );
        // With the flag, what stops the card is the PTX file: the flag the verifier was given is the flag it read.
        let (rc_m, log) = gpu(&["--gpu", "out/no-such.ptx", "--gpu-test-vectors", "out/no-such-vectors"], None);
        assert!(
            rc_m == rc && ruling(&log) == ruling(&cpu) && log.contains("verifier: the GPU did not open (out/no-such.ptx: ") && !log.contains("needs --gpu-test-vectors"),
            "{name}: a GPU that does not open, its PTX not there: {log}"
        );
        eprintln!("{name}/{file}: {} (exit {rc}); on the host device {n} memory calls; failing at 1, {}, {n}: the CPU decides", ruling(&cpu), n.div_ceil(2));
    }

    // A referee that keeps no weights: `--weights DIR --commitment FILE` fetches the model package and every
    // byte of the weights from DIR (untrusted), checked against the trusted commitment's root.
    // - An honest package (the fixture's files, and the commitment and Merkle nodes file `kanonic model-root` writes): every
    //   transcript above gives the local referee's exit code and ruling line.
    // - A package whose weights are corrupted in EVERY 1 MiB group: every transcript gives exit 3, `COULD NOT RULE`,
    //   never a ruling and never a void.
    // - A package whose `config.json` differs by ONE inserted space (the same JSON, another hash): exit 3 as well, so the
    //   config is read through the check, never straight from the untrusted directory.
    // - `--weights` without the trusted `--model-root` is refused (exit 2).
    // The kept package: each package family keeps into its own directory (`--keep`), so a good config kept
    // by one family never stands in for another's bad one. Then a weights directory holding ONLY the shard rules every
    // transcript the same from the kept package, by `--keep`. There is no default directory, so a run without
    // `--keep` rules and keeps NOTHING: the shard alone then has no package and could not rule.
    let fixture = kanonic_dispute::honest::MachinePaths::fixture();
    let trusted = common::root_hex_of(&root().join(&fixture.commitment));
    let (good, bad, badcfg) = (format!("{OUT}/weights"), format!("{OUT}/weights-bad"), format!("{OUT}/weights-badconfig"));
    let shards = format!("{OUT}/weights-shards");
    for d in [&good, &bad, &badcfg, &shards] {
        std::fs::create_dir_all(root().join(d)).expect("a package directory");
    }
    let keep = |family: &str| format!("{OUT}/kept-{family}");
    for k in [keep("good"), keep("bad"), keep("badconfig"), format!("{OUT}/xdg")] {
        let _ = std::fs::remove_dir_all(root().join(k));
    }
    let to = root().join(&shards).join("model.safetensors");
    let _ = std::fs::remove_file(&to);
    std::os::unix::fs::symlink(root().join(&fixture.ckpt).join("model.safetensors"), &to).expect("link the shard");
    let (rc, log) = kanonic(&["model-root", &fixture.ckpt.display().to_string(), "--out", &format!("{good}/commit.json"), "--nodes", &format!("{good}/merkle-nodes.bin")]);
    assert_eq!(rc, 0, "kanonic model-root on the fixture: {log}");
    let ckpt = root().join(&fixture.ckpt);
    for f in ["config.json", "model.safetensors", "model.safetensors.index.json"] {
        let (to_good, to_bad) = (root().join(&good).join(f), root().join(&bad).join(f));
        let _ = std::fs::remove_file(&to_good);
        std::os::unix::fs::symlink(ckpt.join(f), &to_good).expect("link the fixture's file");
        let _ = std::fs::remove_file(&to_bad);
        if f == "model.safetensors" {
            let mut bytes = std::fs::read(ckpt.join(f)).expect("the fixture's weights");
            for at in (17..bytes.len()).step_by(1 << 20) {
                bytes[at] ^= 0x01;
            }
            std::fs::write(&to_bad, bytes).expect("the corrupted weights");
        } else {
            std::os::unix::fs::symlink(ckpt.join(f), &to_bad).expect("link the fixture's file");
        }
    }
    for f in ["commit.json", "merkle-nodes.bin"] {
        std::fs::copy(root().join(&good).join(f), root().join(&bad).join(f)).expect("the package");
        std::fs::copy(root().join(&good).join(f), root().join(&badcfg).join(f)).expect("the package");
    }
    for f in ["model.safetensors", "model.safetensors.index.json"] {
        let to = root().join(&badcfg).join(f);
        let _ = std::fs::remove_file(&to);
        std::os::unix::fs::symlink(ckpt.join(f), &to).expect("link the fixture's file");
    }
    let mut cfg_bytes = std::fs::read(ckpt.join("config.json")).expect("the fixture's config");
    let brace = cfg_bytes.iter().position(|&b| b == b'{').expect("a JSON object");
    cfg_bytes.insert(brace + 1, b' ');
    let to = root().join(&badcfg).join("config.json");
    let _ = std::fs::remove_file(&to);
    std::fs::write(&to, cfg_bytes).expect("the config with one more space");
    let mut counted = false;
    for (name, file, _) in legs {
        let t = format!("{OUT}/{file}.transcript");
        let posts = format!("{OUT}/{name}");
        let (rc, cpu) = verify(name, &t);
        let fetched = |dir: &str, family: &str| kanonic(&["verify", "--posts", &posts, "--transcript", &t, "--weights", dir, "--model-root", &trusted, "--keep", &keep(family)]);
        let (rc_w, log) = fetched(&good, "good");
        assert!(rc_w == rc && ruling(&log) == ruling(&cpu) && log.contains("weights fetched from"), "{name}/{file}: --weights: {log}");
        // The load marker on this weight source (one attempt per source; `verify_counts` counts the
        // checkpoint's): the fetched files load once. Once, on the first leg; the markers are `kanonic-tools`' switch.
        if !counted {
            counted = true;
            let o = Command::new(common::TOOLS_BIN)
                .args(common::explicit(&["verify", "--posts", &posts, "--transcript", &t, "--weights", &good, "--model-root", &trusted, "--keep", &keep("good")]))
                .current_dir(root()).env("K3Q_VERIFY_COUNTS", "1").output().expect("run kanonic-tools");
            let err = String::from_utf8_lossy(&o.stderr);
            let loads = err.lines().filter(|l| *l == "VERIFY_MODEL_LOAD").count();
            assert!(o.status.code() == Some(rc) && loads == 1, "{name}/{file}: --weights: one VERIFY_MODEL_LOAD, {loads} seen: {err}");
        }
        let (rc_b, log) = fetched(&bad, "bad");
        assert!(rc_b == 3 && log.contains("COULD NOT RULE") && !log.contains("FRAUD") && !log.contains("REFUTED") && !log.contains("VOID"), "{name}/{file}: corrupted weights: {log}");
        let (rc_c, log) = fetched(&badcfg, "badconfig");
        assert!(rc_c == 3 && log.contains("COULD NOT RULE") && log.contains("config.json"), "{name}/{file}: a config.json one space longer: {log}");
        // The shard alone, the package and the small files from the good family's keep directory.
        let (rc_s, log) = fetched(&shards, "good");
        assert!(rc_s == rc && ruling(&log) == ruling(&cpu), "{name}/{file}: the shard alone, the package kept: {log}");
        // No `--keep`: the run over the good package rules and keeps nothing (no default location), so the
        // shard alone, with no package beside it, could not rule.
        let unkept = |dir: &str| kanonic(&["verify", "--posts", &posts, "--transcript", &t, "--weights", dir, "--model-root", &trusted]);
        let (rc_d, log) = unkept(&good);
        assert!(rc_d == rc && ruling(&log) == ruling(&cpu) && log.contains("kept in nothing (no --keep)"), "{name}/{file}: no --keep, nothing kept: {log}");
        let (rc_e, log) = unkept(&shards);
        assert!(rc_e == 3 && log.contains("COULD NOT RULE") && !log.contains("FRAUD") && !log.contains("REFUTED"), "{name}/{file}: the shard alone, nothing kept: {log}");
        eprintln!("{name}/{file}: fetched weights {} (exit {rc}), and from the shard alone with the package kept; corrupted weights or config: exit 3, COULD NOT RULE", ruling(&cpu));
    }
    let (rc, log) = kanonic(&["verify", "--posts", &format!("{OUT}/mac"), "--transcript", &format!("{OUT}/mac.transcript"), "--weights", &good]);
    assert!(rc == 2 && log.contains("kanonic verify: missing --model-root"), "--weights without --model-root: {log}");
    let (rc, log) = kanonic(&["verify", "--posts", &format!("{OUT}/mac"), "--transcript", &format!("{OUT}/mac.transcript"), "--keep", &keep("good")]);
    assert!(rc == 2 && log.contains("it takes --weights"), "--keep without --weights: {log}");
    // The good family's keep directory holds exactly the package and the small files, never a shard.
    let mut kept: Vec<String> = std::fs::read_dir(root().join(keep("good"))).expect("the kept package").filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    kept.sort();
    assert_eq!(kept, ["commit.json", "config.json", "merkle-nodes.bin", "model.safetensors.index.json"], "the kept files");

    // Every post is read under its kind's largest admissible encoding (`kanonic_dispute::wire`). A copy of
    // the honest claim's posts with ONE file changed, read by `kanonic challenge` (admission comes before any model).
    let honest_posts: Vec<std::path::PathBuf> = std::fs::read_dir(root().join(OUT).join("honest")).expect("the honest posts").filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "bin")).collect();
    let k = 4usize;
    let variant = |name: &str, file: &str, make: &dyn Fn(&std::path::Path)| -> (i32, String) {
        let d = root().join(OUT).join(name);
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).expect("the variant's directory");
        for p in &honest_posts {
            std::fs::copy(p, d.join(p.file_name().expect("a name"))).expect("copy a post");
        }
        make(&d.join(file));
        kanonic(&["challenge", "--posts", &format!("{OUT}/{name}")])
    };
    // Post 0 one byte over the request maximum: a SPARSE file, refused by its length before any byte is read.
    let (rc, log) = variant("bounds-post0", "post-0.bin", &|f| {
        let file = std::fs::File::create(f).expect("post 0");
        file.set_len(kanonic_dispute::wire::MAX_POST0_BYTES as u64 + 1).expect("a sparse post 0");
    });
    assert!(rc == 2 && log.contains(&format!("MALFORMED POSTS: post 0 is {} bytes, past the {}", kanonic_dispute::wire::MAX_POST0_BYTES + 1, kanonic_dispute::wire::MAX_POST0_BYTES)), "post 0 over its bound: {log}");
    // Post 1 one byte over 48 + 8K at the admitted K = 4.
    let bound = kanonic_dispute::wire::post_len(k);
    let (rc, log) = variant("bounds-post1", "post-1.bin", &|f| std::fs::write(f, vec![0u8; bound + 1]).expect("post 1"));
    assert!(rc == 2 && log.contains(&format!("MALFORMED POSTS: post 1 is {} bytes, past the {bound}", bound + 1)), "post 1 over its bound: {log}");
    // Post 1 exactly AT its bound, malformed: past the size check, refused by the decoder.
    let (rc, log) = variant("bounds-post1-at", "post-1.bin", &|f| std::fs::write(f, vec![0u8; bound]).expect("post 1"));
    assert!(rc == 2 && log.contains("MALFORMED POSTS: post 1 does not parse") && !log.contains("bytes, past the"), "post 1 at its bound: {log}");
    eprintln!("post bounds: post 0 over {} refused by size; post 1 over {bound} refused by size; post 1 at {bound} reaches the decoder", kanonic_dispute::wire::MAX_POST0_BYTES);
}

/// **A referee whose model does not load COULD NOT RULE (exit 3), never a panic (exit 101).** A fraud is
/// claimed and disputed to a transcript on the fixture. The verifier then holds the fixture's trusted commitment and a
/// checkpoint whose weights do not load: the fixture's `config.json` and index beside a `model.safetensors` of eight
/// bytes that are not a safetensors header (the class a pinned model outside the load bound belongs to: the loader's
/// refusal). The posts are admitted (the root is the commitment's), and the load is refused by name.
#[test]
fn a_referee_whose_model_does_not_load_could_not_rule() {
    kanonic_dispute::honest::ensure_fixture();
    let out = "out/dispute-unloadable";
    let base = root().join(out);
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("the test's directory");
    let p = |n: &str| format!("{out}/{n}");
    let (rc, log) = kanonic(&[
        "claim", "--prompt", "4", "--generate", "8", "--temp", "1.0", "--top-p", "0.9", "--state-commit-interval", "4", "--posts", &p("mac"),
        "--snapshot-every", "4", "--snapshots-dir", &p("mac-op"), "--trenches-dir", &p("mac-op"), "--seed-fraud", "mac:auto",
    ]);
    assert_eq!(rc, 0, "the seeded claim: {log}");
    let (rc, log) = kanonic(&["dispute", "--posts", &p("mac"), "--operator", &p("mac-op"), "--transcript", &p("mac.transcript")]);
    assert_eq!(rc, 1, "the fraud is convicted: {log}");
    // The control: the same transcript, the fixture's own checkpoint, rules.
    let (rc, log) = kanonic(&["verify", "--posts", &p("mac"), "--transcript", &p("mac.transcript")]);
    assert!(rc == 1 && log.contains("FRAUD: "), "the control rules: {log}");
    // The checkpoint that does not load.
    let broken = base.join("broken");
    std::fs::create_dir_all(&broken).expect("the broken checkpoint's directory");
    let fx = root().join(kanonic_machine::fixture::DIR);
    for f in ["config.json", "model.safetensors.index.json"] {
        std::fs::copy(fx.join(f), broken.join(f)).expect("a small file of the fixture");
    }
    std::fs::write(broken.join("model.safetensors"), [0xff_u8; 8]).expect("the unloadable weights");
    let commitment = fx.join("commit.json");
    let (rc, log) = kanonic(&[
        "verify", "--posts", &p("mac"), "--transcript", &p("mac.transcript"), "--model", &p("broken"), "--commitment", commitment.to_str().expect("utf-8"),
        "--model-root", &common::root_hex_of(&commitment),
    ]);
    assert!(
        rc == 3 && log.contains("COULD NOT RULE: the referee's model does not load") && !log.contains("panicked"),
        "a model that does not load: exit {rc}, expected 3 (could not rule), not a panic: {log}"
    );
}

/// **A referee whose weight source fails DURING the rule could not rule (exit 3), through the referee-failure
/// mapping.** The exit-3 cases above fail before any rule runs (at the load: `main`'s catch, `load_referee_model`).
/// Here the referee's piece loads and its source fails inside the rule: a weight fault on layer 1's shared expert is
/// convicted at layer 1's FFN rule, an MoE layer whose routed experts are read only when the router picks them, and the
/// referee fetches from a directory whose `model.safetensors` differs from the fixture's only in the 1 MiB groups that
/// hold routed experts' bytes and no other byte (found from the shard's own safetensors header, read here). The
/// verifier says what it holds, then exits 3 with the mapping's line; on the host device too, where the CPU does not
/// rerun a rule whose source failed. Over the fixture's own files the same transcript rules as the local referee does.
#[test]
fn a_referee_whose_source_fails_during_the_rule_could_not_rule() {
    use std::io::{Read, Seek, SeekFrom, Write};
    kanonic_dispute::honest::ensure_fixture();
    let out = "out/dispute-source-fails";
    let base = root().join(out);
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).expect("the test's directory");
    let p = |n: &str| format!("{out}/{n}");
    let (posts, t) = (p("moe"), p("moe.transcript"));
    let (rc, log) = kanonic(&[
        "claim", "--prompt", "4", "--generate", "8", "--temp", "1.0", "--top-p", "0.9", "--state-commit-interval", "4", "--posts", &posts,
        "--snapshot-every", "4", "--snapshots-dir", &p("moe-op"), "--trenches-dir", &p("moe-op"),
        "--seed-fraud", "mac:model.layers.1.block_sparse_moe.shared_experts.gate_proj.weight,0,0,4096",
    ]);
    assert_eq!(rc, 0, "the seeded claim: {log}");
    let (rc, log) = kanonic(&["dispute", "--posts", &posts, "--operator", &p("moe-op"), "--transcript", &t]);
    let want = "FRAUD: trench 1, Node(Out(0, 1)): the output differs";
    assert!(rc == 1 && log.contains(want), "the premise: the fault is convicted at layer 1's FFN rule: {log}");
    let (rc, local) = verify_at(&posts, &t, &[]);
    assert!(rc == 1 && ruling(&local) == ruling(&log) && local.contains("verifier: holds layer 1's FFN only"), "the control: the local referee rules: {local}");

    // Two weight directories with the fixture's package: the fixture's files, and the same with a copy of the shard
    // corrupted (one bit at each group's byte 17) in every group that holds a routed expert's bytes and no other byte.
    let fx = root().join(common::FIXTURE);
    let (good, bad) = (base.join("weights"), base.join("weights-experts-bad"));
    for d in [&good, &bad] {
        std::fs::create_dir_all(d).expect("a weight directory");
    }
    let (rc, log) = kanonic(&["model-root", common::FIXTURE, "--out", &p("weights/commit.json"), "--nodes", &p("weights/merkle-nodes.bin")]);
    assert_eq!(rc, 0, "kanonic model-root on the fixture: {log}");
    for f in ["commit.json", "merkle-nodes.bin"] {
        std::fs::copy(good.join(f), bad.join(f)).expect("the package");
    }
    for f in ["config.json", "model.safetensors.index.json"] {
        std::os::unix::fs::symlink(fx.join(f), good.join(f)).expect("link the fixture's file");
        std::os::unix::fs::symlink(fx.join(f), bad.join(f)).expect("link the fixture's file");
    }
    let shard = fx.join("model.safetensors");
    std::os::unix::fs::symlink(&shard, good.join("model.safetensors")).expect("link the fixture's shard");
    let len = std::fs::metadata(&shard).expect("the shard's length").len();
    let mut f = std::fs::File::open(&shard).expect("the shard");
    let mut n8 = [0u8; 8];
    f.read_exact(&mut n8).expect("the header's length");
    let n = u64::from_le_bytes(n8);
    let mut h = vec![0u8; n as usize];
    f.read_exact(&mut h).expect("the header");
    let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&h).expect("the header's JSON");
    let group = kanonic_commit::MERKLE_NODES_GROUP;
    let groups = |s: u64, e: u64| (s / group)..e.div_ceil(group);
    let mut other: std::collections::BTreeSet<u64> = groups(0, 8 + n).collect();
    let mut experts: std::collections::BTreeMap<u64, Vec<String>> = Default::default();
    for (name, v) in header.iter().filter(|(name, _)| *name != "__metadata__") {
        let o: Vec<u64> = v["data_offsets"].as_array().expect("its offsets").iter().map(|x| x.as_u64().expect("an offset")).collect();
        let expert = name.contains(".experts.") && (name.ends_with(".weight_packed") || name.ends_with(".weight_scale"));
        for g in groups(8 + n + o[0], 8 + n + o[1]) {
            if expert {
                experts.entry(g).or_default().push(name.clone());
            } else {
                other.insert(g);
            }
        }
    }
    let corrupt: Vec<u64> = experts.keys().copied().filter(|g| !other.contains(g)).collect();
    assert!(
        corrupt.iter().any(|g| experts[g].iter().all(|name| name.contains(".layers.1."))),
        "the premise: a corrupted group holds only layer 1's routed experts: {corrupt:?}"
    );
    let copy = bad.join("model.safetensors");
    std::fs::copy(&shard, &copy).expect("a copy of the shard");
    let mut w = std::fs::OpenOptions::new().read(true).write(true).open(&copy).expect("the copy");
    for g in &corrupt {
        let at = g * group + 17;
        assert!(at < len, "group {g}'s byte {at} is inside the shard");
        let mut b = [0u8; 1];
        w.seek(SeekFrom::Start(at)).and_then(|_| w.read_exact(&mut b)).expect("read the byte");
        b[0] ^= 0x01;
        w.seek(SeekFrom::Start(at)).and_then(|_| w.write_all(&b)).expect("write the byte");
    }
    drop(w);

    let trusted = common::fixture_root_hex();
    let weights = |dir: &Path| vec!["--weights".to_string(), dir.to_str().expect("utf-8").to_string(), "--model-root".to_string(), trusted.clone()];
    let (rc, log) = verify_at(&posts, &t, &weights(&good));
    assert!(rc == 1 && ruling(&log) == ruling(&local), "the clean replay: the fixture's files rule as the local referee: {log}");
    for device in [None, Some("host")] {
        let mut args = weights(&bad);
        if let Some(d) = device {
            args.extend(["--gpu".to_string(), d.to_string()]);
        }
        let (rc, log) = verify_at(&posts, &t, &args);
        let holds = log.find("verifier: holds layer 1's FFN only");
        let failed = log.find("COULD NOT RULE: `model.safetensors` bytes ");
        let calls: u64 = log.lines().find_map(|l| l.strip_prefix("verifier: the host device made ")?.strip_suffix(" memory calls")?.parse().ok()).unwrap_or(0);
        assert!(
            rc == 3
                && matches!((holds, failed), (Some(h), Some(f)) if h < f)
                && log.contains("does not hash to its node")
                && log.contains("No ruling and no void: the same move goes to a referee that can rule.")
                && !["FRAUD", "REFUTED", "VOID", "the CPU's run decides"].iter().any(|x| log.contains(x))
                && (device.is_none() || (log.contains("verifier: rules on the GPU backend over the host device") && calls >= 1)),
            "{device:?}: the source fails inside the rule: exit {rc}, expected 3 through the mapping, after the load: {log}"
        );
        eprintln!("{device:?}: exit 3 through the mapping after the load; corrupted groups {corrupt:?}; device memory calls {calls}");
    }
}

/// `kanonic verify` on a posts directory and a transcript, with `extra` flags (a machine, a device).
fn verify_at(posts: &str, transcript: &str, extra: &[String]) -> (i32, String) {
    let mut args: Vec<String> = ["verify", "--posts", posts, "--transcript", transcript].iter().map(|s| s.to_string()).collect();
    args.extend(extra.iter().cloned());
    let refs: Vec<&str> = args.iter().map(String::as_str).collect();
    kanonic(&refs)
}
