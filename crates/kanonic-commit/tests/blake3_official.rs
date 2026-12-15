//! The `blake3` crate against the BLAKE3 team's OFFICIAL test vectors (`reference/blake3_test_vectors.json`,
//! git blob f6da91792c6cdf5c6a0f6dad01803045bb204a68): every case, the three
//! modes (hash, keyed_hash, derive_key), the full 131-byte extended output. Every protocol hash in this workspace is this
//! crate's, so this is the anchor of all of them to a source outside the workspace.

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[test]
fn the_blake3_crate_matches_the_official_vectors() {
    // In reference/, not spec/: the hash function's own vectors, which the spec hash does not bind (spec.rs's
    // conformance gate).
    let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../reference/blake3_test_vectors.json");
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).expect("reference/blake3_test_vectors.json")).expect("json");
    let key: [u8; 32] = v["key"].as_str().expect("key").as_bytes().try_into().expect("a 32-byte key");
    let ctx = v["context_string"].as_str().expect("context_string");
    let (mut cases, mut checked, mut fails) = (0usize, 0usize, Vec::new());
    for c in v["cases"].as_array().expect("cases") {
        let len = c["input_len"].as_u64().expect("input_len") as usize;
        let input: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        for mode in ["hash", "keyed_hash", "derive_key"] {
            let want = c[mode].as_str().expect("a hex output");
            let mut out = vec![0u8; want.len() / 2];
            let mut h = match mode {
                "hash" => blake3::Hasher::new(),
                "keyed_hash" => blake3::Hasher::new_keyed(&key),
                _ => blake3::Hasher::new_derive_key(ctx),
            };
            h.update(&input);
            h.finalize_xof().fill(&mut out);
            checked += 1;
            if hex(&out) != want {
                fails.push(format!("{mode} input_len {len}"));
            }
        }
        cases += 1;
    }
    assert_eq!((cases, checked), (35, 105), "the official file's 35 cases, three modes each");
    assert!(fails.is_empty(), "the blake3 crate differs from the official vectors: {fails:?}");
}
