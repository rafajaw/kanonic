//! `kanonic-gpu-check` on inputs it must refuse, through the built binary and with no card: a vector file of another
//! family, an AF1 file that holds nothing or is cut or carries a tail, an argument it does not read. An argument is
//! exit 2 (`GPU_CHECK_REFUSED`), a vector file or the PTX exit 3 (`GPU_CHECK_UNUSABLE`); neither is a verdict, and
//! each is decided before a device is opened; a well-formed AF1 file passes that point and the run then stops at the
//! device or the PTX.

use std::path::{Path, PathBuf};
use std::process::Command;

/// A scratch directory of this test alone, created here (an existing one is a failure, not a reuse).
fn scratch(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("kanonic-gpu-check-{}-{test}", std::process::id()));
    std::fs::create_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    dir
}

/// One AF1 batch of one vector of one row, in the format `c/check_af1b.c` documents: 60 bytes.
fn af1_file() -> Vec<u8> {
    let mut o = Vec::new();
    for v in [1u32, 1, 1] {
        o.extend(v.to_le_bytes()); // one batch; one vector; one row
    }
    o.extend(5i64.to_le_bytes()); // the dot
    o.extend(0i32.to_le_bytes()); // its grid
    o.extend(5i32.to_le_bytes()); // the stored value
    o.extend(0i32.to_le_bytes()); // the base
    for w in [0u64, 5, 0] {
        o.extend(w.to_le_bytes()); // the saturations, the amax's two words
    }
    o.extend(0i32.to_le_bytes()); // the least grid
    o
}

/// The exact vectors with no record: the magic and the end tag.
fn empty_exact_file() -> Vec<u8> {
    let mut o = b"K3QXV1\0\0".to_vec();
    o.push(0);
    o
}

/// The checker on `args`: (exit code, stdout, stderr).
fn check(args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_kanonic-gpu-check")).args(args).output().expect("run kanonic-gpu-check");
    (out.status.code(), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
}

fn write(dir: &Path, name: &str, bytes: &[u8]) -> String {
    let p = dir.join(name);
    std::fs::write(&p, bytes).expect("write a scratch file");
    p.to_str().expect("a UTF-8 path").to_string()
}

#[test]
fn a_wrong_empty_cut_or_padded_af1_file_is_refused_before_any_device() {
    let dir = scratch("af1");
    let exact = write(&dir, "exact.bin", &empty_exact_file());
    let good = af1_file();
    let mut other_family = b"K3QXV1\0\0".to_vec();
    other_family.extend(&good);
    let mut padded = good.clone();
    padded.push(0);
    let cases: [(&str, Vec<u8>, &str); 5] = [
        ("another family's file", other_family, "af1b_vectors.bin"),
        ("zero batches", vec![0u8; 64], "no batch"),
        ("a trailing byte", padded, "1 trailing bytes"),
        ("the last byte cut", good[..good.len() - 1].to_vec(), "truncated"),
        ("the count cut", good[..3].to_vec(), "truncated"),
    ];
    let mut wrong = Vec::new();
    for flag in ["--af1b", "--af1m"] {
        for (what, bytes, reason) in &cases {
            let file = write(&dir, "af1.bin", bytes);
            let (code, stdout, stderr) = check(&["--ptx", "/nonexistent/k3q_kernels.ptx", "--vectors", &exact, flag, &file]);
            let named = stderr.contains(&format!("GPU_CHECK_UNUSABLE: {flag} {file}: not the AF1 store's vectors")) && stderr.contains(reason);
            if code != Some(3) || !named || stdout.contains("device:") || stdout.contains("checked") {
                wrong.push(format!("{flag}, {what}: exit {code:?}, stdout {stdout:?}, stderr {stderr:?}"));
            }
        }
    }
    // The control: the well-formed file is not refused as a file. The run goes on to the device, or with a card to
    // the PTX that is not there, and that is what it names.
    for flag in ["--af1b", "--af1m"] {
        let file = write(&dir, "af1.bin", &good);
        let (code, stdout, stderr) = check(&["--ptx", "/nonexistent/k3q_kernels.ptx", "--vectors", &exact, flag, &file]);
        if code != Some(3) || !stderr.contains("GPU_CHECK_UNUSABLE") || stderr.contains("vectors") || stdout.contains("checked") {
            wrong.push(format!("{flag}, the well-formed control: exit {code:?}, stdout {stdout:?}, stderr {stderr:?}"));
        }
    }
    std::fs::remove_dir_all(&dir).expect("remove the scratch directory");
    assert!(wrong.is_empty(), "{} cases:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn an_argument_the_checker_does_not_read_is_refused() {
    let dir = scratch("args");
    let exact = write(&dir, "exact.bin", &empty_exact_file());
    let af1 = write(&dir, "af1.bin", &af1_file());
    let base = ["--ptx", "/nonexistent/k3q_kernels.ptx", "--vectors", exact.as_str()];
    let cases: [(&str, Vec<&str>, &str); 6] = [
        ("a misspelled family flag", vec!["--afm1", &af1], "unknown argument --afm1"),
        ("a bare word", vec!["af1m"], "unknown argument af1m"),
        ("a family flag with no file", vec!["--af1m"], "--af1m takes a file"),
        ("a family flag followed by a flag", vec!["--af1m", "--bench"], "--af1m takes a file"),
        ("a family flag given twice", vec!["--af1m", &af1, "--af1m", &af1], "--af1m is given twice"),
        ("the exact flag given the AF1 file", vec!["--vectors", &af1], "--vectors is given twice"),
    ];
    let mut wrong = Vec::new();
    for (what, extra, reason) in &cases {
        let args: Vec<&str> = base.iter().copied().chain(extra.iter().copied()).collect();
        let (code, stdout, stderr) = check(&args);
        if code != Some(2) || !stderr.contains(&format!("GPU_CHECK_REFUSED: {reason}")) || stdout.contains("device:") {
            wrong.push(format!("{what}: exit {code:?}, stdout {stdout:?}, stderr {stderr:?}"));
        }
    }
    // A file of another kind where the exact vectors belong is the file's fault, by name, with no device.
    let (code, stdout, stderr) = check(&["--ptx", "/nonexistent/k3q_kernels.ptx", "--vectors", &af1]);
    if code != Some(3) || !stderr.contains(&format!("GPU_CHECK_UNUSABLE: --vectors {af1}: not the exact vectors")) || stdout.contains("device:") {
        wrong.push(format!("the AF1 file as the exact vectors: exit {code:?}, stdout {stdout:?}, stderr {stderr:?}"));
    }
    // The control: the same arguments spelled right are not refused as arguments.
    let (code, _, stderr) = check(&["--ptx", "/nonexistent/k3q_kernels.ptx", "--vectors", &exact, "--af1m", &af1, "--bench"]);
    if code != Some(3) || stderr.contains("argument") || stderr.contains("takes a file") || stderr.contains("twice") || stderr.contains("vectors") {
        wrong.push(format!("the well-formed control: exit {code:?}, stderr {stderr:?}"));
    }
    std::fs::remove_dir_all(&dir).expect("remove the scratch directory");
    assert!(wrong.is_empty(), "{} cases:\n{}", wrong.len(), wrong.join("\n"));
}

/// `--qualify` through the built binary, with no card: it runs alone, its control needs it and takes a number, and the
/// corpus is judged before the driver is touched (an empty directory is refused as the first set missing, not as a
/// driver that is not there).
#[test]
fn the_qualify_mode_refuses_what_is_not_its_run_and_judges_the_corpus_first() {
    let dir = scratch("qualify");
    let ptx = write(&dir, "kernels.ptx", b"not a PTX");
    let empty = dir.join("empty");
    std::fs::create_dir(&empty).expect("an empty corpus directory");
    let empty = empty.to_str().expect("a UTF-8 path").to_string();
    // Each case's exit: 2 (refused, `GPU_CHECK_REFUSED`) for the call, 3 (`GPU_CHECK_UNUSABLE`) for a vector file.
    let cases: [(&str, Vec<&str>, i32, &str); 6] = [
        ("an empty corpus directory", vec!["--ptx", &ptx, "--qualify", &empty], 3, "the exact vectors"),
        ("a family flag beside it", vec!["--ptx", &ptx, "--qualify", &empty, "--mid", &ptx], 2, "--qualify runs alone: --mid is another run's"),
        ("the bench beside it", vec!["--ptx", &ptx, "--qualify", &empty, "--bench"], 2, "--qualify runs alone: --bench is another run's"),
        ("the control with no qualification", vec!["--ptx", &ptx, "--vectors", &ptx, "--wrong-readback", "1"], 2, "--wrong-readback goes with --qualify DIR"),
        ("a control that is not a number", vec!["--ptx", &ptx, "--qualify", &empty, "--wrong-readback", "first"], 2, "--wrong-readback first: a readback's number"),
        ("no directory", vec!["--ptx", &ptx, "--qualify"], 2, "--qualify takes a file"),
    ];
    let mut wrong = Vec::new();
    for (what, args, want, reason) in &cases {
        let (code, stdout, stderr) = check(args);
        let tag = if *want == 2 { "GPU_CHECK_REFUSED" } else { "GPU_CHECK_UNUSABLE" };
        if code != Some(*want) || !stderr.contains(tag) || !stderr.contains(reason) || stdout.contains("GPU_QUALIFIED") || stderr.contains("CUDA") {
            wrong.push(format!("{what}: exit {code:?}, stdout {stdout:?}, stderr {stderr:?}"));
        }
    }
    let (_, _, stderr) = check(&["--ptx", &ptx, "--qualify", &empty]);
    if !stderr.contains("missing") {
        wrong.push(format!("an empty corpus directory is not said to be missing its first set: {stderr:?}"));
    }
    std::fs::remove_dir_all(&dir).expect("remove the scratch directory");
    assert!(wrong.is_empty(), "{} cases:\n{}", wrong.len(), wrong.join("\n"));
}


/// `--fp64-lifetime` through the built binary, with no card: it runs alone, it needs the opt-in switch, it reads its PTX,
/// and the corpus is judged before the driver is touched (an empty directory is refused as a missing set).
#[test]
fn the_fp64_lifetime_mode_refuses_what_is_not_its_run_before_any_device() {
    let run = |args: &[&str], on: bool| -> (Option<i32>, String, String) {
        let mut c = Command::new(env!("CARGO_BIN_EXE_kanonic-gpu-check"));
        c.args(args).env_remove("K3Q_GPU_FP64").env_remove("K3Q_GPU_LIFETIME");
        if on {
            c.env("K3Q_GPU_FP64", "1");
        }
        let out = c.output().expect("run kanonic-gpu-check");
        (out.status.code(), String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned())
    };
    let dir = scratch("fp64-lifetime");
    let ptx = write(&dir, "kernels.ptx", b"not a PTX");
    let empty = dir.join("empty");
    std::fs::create_dir(&empty).expect("an empty corpus directory");
    let empty = empty.to_str().expect("a UTF-8 path").to_string();
    // Each case's exit: 2 (refused, `GPU_CHECK_REFUSED`) for the call, 3 (`GPU_CHECK_UNUSABLE`) for the PTX or a set.
    let cases: [(&str, Vec<&str>, bool, i32, &str); 6] = [
        ("no directory", vec!["--ptx", &ptx, "--fp64-lifetime"], true, 2, "--fp64-lifetime takes a file"),
        ("a family flag beside it", vec!["--ptx", &ptx, "--fp64-lifetime", &empty, "--mid", &ptx], true, 2, "--fp64-lifetime runs alone: --mid is another run's"),
        ("the qualification beside it", vec!["--ptx", &ptx, "--qualify", &empty, "--fp64-lifetime", &empty], true, 2, "--qualify runs alone: --fp64-lifetime is another run's"),
        ("the route not asked for", vec!["--ptx", &ptx, "--fp64-lifetime", &empty], false, 2, "--fp64-lifetime needs K3Q_GPU_FP64=1"),
        ("a PTX that is not there", vec!["--ptx", "/nonexistent/k3q_kernels.ptx", "--fp64-lifetime", &empty], true, 3, "/nonexistent/k3q_kernels.ptx: "),
        ("an empty corpus directory", vec!["--ptx", &ptx, "--fp64-lifetime", &empty], true, 3, "round 1: "),
    ];
    let mut wrong = Vec::new();
    for (what, args, on, want, reason) in &cases {
        let (code, stdout, stderr) = run(args, *on);
        let tag = if *want == 2 { "GPU_CHECK_REFUSED" } else { "GPU_CHECK_UNUSABLE" };
        if code != Some(*want) || !stderr.contains(tag) || !stderr.contains(reason) || stdout.contains("FP64_LIFETIME") || stderr.contains("CUDA") {
            wrong.push(format!("{what}: exit {code:?}, stdout {stdout:?}, stderr {stderr:?}"));
        }
    }
    let (_, _, stderr) = run(&["--ptx", &ptx, "--fp64-lifetime", &empty], true);
    if !stderr.contains("missing") {
        wrong.push(format!("an empty corpus directory is not said to be missing its first set: {stderr:?}"));
    }
    std::fs::remove_dir_all(&dir).expect("remove the scratch directory");
    assert!(wrong.is_empty(), "{} cases:\n{}", wrong.len(), wrong.join("\n"));
}
