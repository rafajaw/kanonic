//! The registry's guard: grammar, uniqueness, prefix-freedom, length, and no tag spelled outside this crate.
//! Hand-written checks (no regex crate in kanonic).

use kanonic_tags::ALL;

const MAX_LEN: usize = 55;

fn word(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && !s.starts_with('-') && !s.ends_with('-')
}

fn version(s: &str) -> bool {
    let Some(d) = s.strip_prefix('v') else { return false };
    !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()) && !d.starts_with('0')
}

/// `kanonic:<machine>:<object…>:v<N>` or `kanonic:<machine>:test:<name>`.
fn grammar(tag: &[u8]) -> Result<(), String> {
    let s = std::str::from_utf8(tag).map_err(|_| "not UTF-8".to_string())?;
    let p: Vec<&str> = s.split(':').collect();
    if p.len() < 4 || p[0] != "kanonic" {
        return Err(format!("{s:?}: not kanonic:<machine>:…"));
    }
    if !p[1].bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()) || p[1].is_empty() {
        return Err(format!("{s:?}: bad machine {:?}", p[1]));
    }
    if p[2] == "test" {
        return if p.len() == 4 && word(p[3]) { Ok(()) } else { Err(format!("{s:?}: bad test tag")) };
    }
    let (last, mid) = p[2..].split_last().unwrap();
    if mid.is_empty() || !mid.iter().all(|w| word(w)) {
        return Err(format!("{s:?}: bad object path"));
    }
    if !version(last) {
        return Err(format!("{s:?}: does not end in :v<N>"));
    }
    Ok(())
}

fn check(all: &[(&str, &[u8])]) -> Vec<String> {
    let mut errs = Vec::new();
    for (name, t) in all {
        if let Err(e) = grammar(t) {
            errs.push(format!("{name}: {e}"));
        }
        if t.len() > MAX_LEN {
            errs.push(format!("{name}: {} bytes > {MAX_LEN}", t.len()));
        }
    }
    for (i, (na, a)) in all.iter().enumerate() {
        for (nb, b) in &all[i + 1..] {
            if a == b {
                errs.push(format!("{na} and {nb} share a tag"));
            } else if a.starts_with(b) || b.starts_with(a) {
                errs.push(format!("{na} and {nb}: one tag is a prefix of the other"));
            }
        }
    }
    errs
}

#[test]
fn the_registry_obeys_its_rules() {
    for (name, t) in ALL {
        println!("TAG {name} {}", String::from_utf8_lossy(t));
    }
    let errs = check(ALL);
    assert!(errs.is_empty(), "{errs:#?}");
}

/// The rules can fail: each seeded registry is refused (a check never observed failing is not a check).
#[test]
fn the_rules_refuse_their_seeds() {
    let base: Vec<(&str, &[u8])> = ALL.to_vec();
    let seeds: [(&str, (&str, &[u8])); 7] = [
        ("duplicate", ("SEED", ALL[0].1)),
        // Grammatical (version 10) and longer than the spec's tag `kanonic:k3q:spec:v1`: only the prefix rule refuses it.
        ("prefix", ("SEED", b"kanonic:k3q:spec:v10")),
        ("too long", ("SEED", b"kanonic:k3q:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa:v1")),
        ("no version", ("SEED", b"kanonic:k3q:spec")),
        ("wrong project", ("SEED", b"k3q-spec-v1")),
        ("leading-zero version", ("SEED", b"kanonic:k3q:thing:v01")),
        // A `/` separator: such a tag is refused by the grammar.
        ("old separator", ("SEED", b"kanonic/k3q/thing/v1")),
    ];
    for (what, s) in seeds {
        assert!(s.1.len() > MAX_LEN || what != "too long", "the too-long seed is not too long");
        let mut v = base.clone();
        v.push(s);
        let errs = check(&v);
        assert!(!errs.is_empty(), "seed {what:?} was accepted");
        if what == "prefix" {
            // The prefix rule observed failing ALONE (a seed `…:v1x` would also break the grammar).
            assert!(errs.len() == 1 && errs[0].contains("one tag is a prefix of the other"), "the prefix seed: {errs:?}");
        }
    }
}

/// No crate outside this one spells a `kanonic:` tag, the retired `kanonic/` form, or a retired ASCII-word tag: a tag added ad hoc elsewhere would
/// escape every rule above. (Scans `crates/`; the Python generators in `reference/` keep their own copies on purpose,
/// so a typo cannot be shared.)
#[test]
fn no_tag_is_spelled_outside_the_registry() {
    let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mine = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).canonicalize().unwrap();
    let mut hits = Vec::new();
    let mut stack = vec![crates.to_path_buf()];
    let mut scanned = 0usize;
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                if p.canonicalize().unwrap() != mine && p.file_name().is_some_and(|n| n != "target") {
                    stack.push(p);
                }
            } else if p.extension().is_some_and(|x| x == "rs") {
                scanned += 1;
                let text = std::fs::read_to_string(&p).unwrap();
                for (i, line) in text.lines().enumerate() {
                    // A string tag, or the retired form: a u64 word spelling "K3Q…" in ASCII (0x4B 0x33 0x51).
                    let word = line.replace('_', "");
                    // ... or a retired string tag: "k3q-<object>-v<N>" (a file name like "k3q-commit-range-…" is not one).
                    let old_string_tag = line.match_indices("\"k3q-").any(|(at, _)| {
                        let body = &line[at + 1..];
                        let body = &body[..body.find('"').unwrap_or(body.len())];
                        body.rsplit_once("-v").is_some_and(|(_, n)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
                    });
                    if line.contains("\"kanonic:") || line.contains("\"kanonic/") || word.contains("0x4B3351") || word.contains("0x4b3351") || old_string_tag {
                        hits.push(format!("{}:{}: {}", p.display(), i + 1, line.trim()));
                    }
                }
            }
        }
    }
    assert!(scanned > 50, "scanned only {scanned} .rs files: the walk is not reaching the crates");
    assert!(hits.is_empty(), "tags spelled outside kanonic-tags:\n{}", hits.join("\n"));
}

/// BLAKE3 for all protocol hashing: the only SHA-256 is `kanonic_load::publisher`, and every call to
/// it outside that module checks a third party's PUBLISHED hash, saying so on the line above
/// (`// PUBLISHER-SHA256: <artifact>`). A SHA-256 implementation or type anywhere else is refused outright.
#[test]
fn sha256_only_checks_a_publishers_hash() {
    let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let publisher = crates.join("kanonic-load/src/publisher.rs").canonicalize().expect("kanonic_load::publisher exists");
    // This file names the patterns it scans for; it is the one other file skipped.
    let me = std::path::Path::new(file!()).file_name().unwrap().to_owned();
    let me = crates.join("kanonic-tags/tests").join(me).canonicalize().expect("the guard finds itself");
    let mut bad = Vec::new();
    let (mut calls, mut scanned) = (0usize, 0usize);
    let mut stack = vec![crates.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                if p.file_name().is_some_and(|n| n != "target") {
                    stack.push(p);
                }
                continue;
            }
            if !p.extension().is_some_and(|x| x == "rs") || p.canonicalize().unwrap() == publisher || p.canonicalize().unwrap() == me {
                continue;
            }
            scanned += 1;
            let text = std::fs::read_to_string(&p).unwrap();
            let lines: Vec<&str> = text.lines().collect();
            for (i, line) in lines.iter().enumerate() {
                let code = line.split("//").next().unwrap_or("");
                if code.contains("Sha256") || code.contains("sha2::") || code.contains("fn sha256") {
                    bad.push(format!("{}:{}: a SHA-256 implementation or type: {}", p.display(), i + 1, line.trim()));
                }
                if code.contains("sha256_hex(") {
                    calls += 1;
                    let noted = i > 0 && lines[i - 1].trim_start().starts_with("// PUBLISHER-SHA256:");
                    if !noted || !code.contains("publisher::sha256_hex(") {
                        bad.push(format!("{}:{}: SHA-256 without a PUBLISHER-SHA256 note: {}", p.display(), i + 1, line.trim()));
                    }
                }
            }
        }
    }
    assert!(scanned > 50, "scanned only {scanned} .rs files");
    println!("SHA-256 calls outside the publisher module: {calls}, all noted: {}", bad.is_empty());
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
