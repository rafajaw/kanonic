//! **The spec root** (spec §8.6): the list of the normative files' entries (the spec text, the LUTs, the conformance
//! vectors) under the tree rules, the rules a claim's start binds. The normative files are COMPILED IN, so a binary's
//! claims are bound to exactly the spec it was built from: two parties built from different specs disagree at the
//! claim's start.
//!
//! `spec_hash()` = `list(SPEC, [record(FILE, [name, length, BLAKE3(bytes)]) for each file, in the fixed order of
//! [`FILES`]])` (`kanonic_tree::rules`). The order and the list are part of the definition.

/// Every normative file, in the hash's order: the spec text, the §5 LUTs with their manifest, and every conformance
/// vector file (`reference/` generates them; the tests read them).
pub const FILES: &[(&str, &[u8])] = &[
    ("K3Q-SPEC.md", include_bytes!("../../../spec/K3Q-SPEC.md")),
    ("luts/manifest.json", include_bytes!("../../../spec/luts/manifest.json")),
    ("luts/L_sig.bin", include_bytes!("../../../spec/luts/L_sig.bin")),
    ("luts/L_silu.bin", include_bytes!("../../../spec/luts/L_silu.bin")),
    ("luts/L_exp.bin", include_bytes!("../../../spec/luts/L_exp.bin")),
    ("luts/L_tanh4.bin", include_bytes!("../../../spec/luts/L_tanh4.bin")),
    ("luts/L_tanh25.bin", include_bytes!("../../../spec/luts/L_tanh25.bin")),
    ("luts/L_expg.bin", include_bytes!("../../../spec/luts/L_expg.bin")),
    ("luts/L_sp.bin", include_bytes!("../../../spec/luts/L_sp.bin")),
    ("luts/L_alog.bin", include_bytes!("../../../spec/luts/L_alog.bin")),
    ("kf19_vectors.txt", include_bytes!("../../../spec/kf19_vectors.txt")),
    ("sampler_vectors.txt", include_bytes!("../../../spec/sampler_vectors.txt")),
    ("dsa_vectors.txt", include_bytes!("../../../spec/dsa_vectors.txt")),
    ("router_vectors.txt", include_bytes!("../../../spec/router_vectors.txt")),
    ("decode_vectors.txt", include_bytes!("../../../spec/decode_vectors.txt")),
    ("state_vectors.json", include_bytes!("../../../spec/state_vectors.json")),
    ("commit_vectors.json", include_bytes!("../../../spec/commit_vectors.json")),
    ("trace_vectors.json", include_bytes!("../../../spec/trace_vectors.json")),
    ("tree_vectors.json", include_bytes!("../../../spec/tree_vectors.json")),
    ("request_vectors.json", include_bytes!("../../../spec/request_vectors.json")),
    ("posts_vectors.json", include_bytes!("../../../spec/posts_vectors.json")),
    ("decision_vectors.json", include_bytes!("../../../spec/decision_vectors.json")),
];

/// The spec root over a list of (name, bytes), in order: [`spec_hash`]'s definition, separate so a test can change one
/// byte.
pub(crate) fn hash_files(files: &[(&str, &[u8])]) -> [u8; 32] {
    let entries: Vec<[u8; 32]> = files
        .iter()
        .map(|(name, bytes)| kanonic_tree::rules::file_entry_root(name, bytes.len() as u64, blake3::hash(bytes).as_bytes()))
        .collect();
    kanonic_tree::rules::list_root(kanonic_tags::SPEC, &entries)
}

/// The spec hash of the files this binary was built from (computed once per process).
pub fn spec_hash() -> [u8; 32] {
    static H: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    *H.get_or_init(|| hash_files(FILES))
}

/// [`spec_hash`] as 64 hex characters (the dump tag).
pub fn spec_hash_hex() -> String {
    spec_hash().iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn spec_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec")
    }

    /// The compiled-in files are the files on disk. A claim binds the root of the COMPILED copy,
    /// while the tests and the references read the files on disk: if they differed, a test would check one spec while
    /// claims bound another.
    #[test]
    fn the_compiled_in_files_are_the_files_on_disk() {
        for (name, bytes) in FILES {
            let disk = std::fs::read(spec_dir().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(disk == *bytes, "{name}: the compiled-in copy differs from spec/{name}");
        }
    }

    /// One byte changed in any covered file class (the text, a LUT, a vector file) changes the spec hash.
    #[test]
    fn any_covered_byte_moves_the_spec_hash() {
        let base = hash_files(FILES);
        for target in ["K3Q-SPEC.md", "luts/L_sig.bin", "luts/manifest.json", "router_vectors.txt", "commit_vectors.json"] {
            let owned: Vec<(&str, Vec<u8>)> = FILES
                .iter()
                .map(|(n, b)| {
                    let mut v = b.to_vec();
                    if *n == target {
                        let mid = v.len() / 2;
                        v[mid] ^= 1;
                    }
                    (*n, v)
                })
                .collect();
            let refs: Vec<(&str, &[u8])> = owned.iter().map(|(n, v)| (*n, v.as_slice())).collect();
            assert_ne!(hash_files(&refs), base, "flipping a byte of {target} must move the spec hash");
        }
    }

    /// **The spec root this tree hashes to is the one `docs/results.md` states.** A spec edit that does not update the
    /// page fails here, printing the tree's root.
    #[test]
    fn docs_results_states_this_trees_spec_root() {
        let page = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/results.md")).expect("docs/results.md");
        let hex: String = spec_hash().iter().map(|b| format!("{b:02x}")).collect();
        let stated = page.split("**The spec root** of this tree is `").nth(1).and_then(|r| r.split('`').next()).unwrap_or("");
        assert_eq!(stated, hex, "docs/results.md states spec root `{stated}`; this tree's is `{hex}`");
    }

    /// **The spec root does not depend on the checkout's line endings.** It hashes the files as
    /// they are on disk, so a checkout that converted LF to CRLF would build another spec root. The repository's
    /// `.gitattributes` keeps every text file LF in every checkout and never converts a binary file, and no text file the
    /// root covers holds a carriage return (one that did would be converted by some checkout and not by another).
    #[test]
    fn the_spec_root_does_not_depend_on_the_checkouts_line_endings() {
        let attrs = std::fs::read_to_string(spec_dir().join("../.gitattributes")).expect("the repository's .gitattributes");
        let rules: Vec<&str> = attrs.lines().map(str::trim).filter(|l| !l.starts_with('#') && !l.is_empty()).collect();
        assert!(rules.contains(&"* text=auto eol=lf"), "every text file LF in every checkout: {rules:?}");
        assert!(rules.contains(&"*.bin binary"), "the LUTs are never converted: {rules:?}");
        let mut text = 0;
        for (name, bytes) in FILES {
            if name.ends_with(".bin") {
                continue;
            }
            assert!(!bytes.contains(&b'\r'), "spec/{name} holds a carriage return");
            text += 1;
        }
        assert!(text >= 14, "the premise: the text files were checked ({text})");
    }

    /// The conformance gate: every vector file in `spec/` is covered by the spec hash. A vector file added
    /// without joining [`FILES`] fails here.
    #[test]
    fn every_vector_file_is_covered_by_the_spec_hash() {
        let mut found = 0usize;
        for e in std::fs::read_dir(spec_dir()).expect("spec/") {
            let name = e.unwrap().file_name().to_string_lossy().into_owned();
            if name.contains("_vectors.") {
                assert!(FILES.iter().any(|(n, _)| *n == name), "spec/{name} is a vector file the spec hash does not cover");
                found += 1;
            }
        }
        assert!(found >= 7, "only {found} vector files found: the gate would pass vacuously");
    }
}

/// The spec root's definition against the independent reference: `spec/commit_vectors.json`'s `specs` (synthetic
/// file lists) are reproduced by [`hash_files`].
#[cfg(test)]
mod spec_root_conformance {
    #[test]
    fn hash_files_matches_the_independent_reference() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../spec/commit_vectors.json");
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).expect("spec/commit_vectors.json")).expect("json");
        let mut n = 0usize;
        for r in v["specs"].as_array().expect("specs") {
            let owned: Vec<(String, Vec<u8>)> = r["files"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| {
                    let (seed, len) = (f["seed"].as_u64().unwrap(), f["len"].as_u64().unwrap());
                    (f["name"].as_str().unwrap().to_string(), (0..len).map(|i| ((31 * i + seed) % 251) as u8).collect())
                })
                .collect();
            let refs: Vec<(&str, &[u8])> = owned.iter().map(|(n, b)| (n.as_str(), b.as_slice())).collect();
            let want = blake3::Hash::from_hex(r["root"].as_str().unwrap()).expect("hex");
            assert_eq!(super::hash_files(&refs), *want.as_bytes(), "a spec root over {} files", refs.len());
            n += 1;
        }
        assert!(n >= 3, "only {n} spec vectors");
    }
}
