//! The machine's hash for everything that is not a tagged protocol object: BLAKE3, as for all
//! protocol hashing. File identities, the LUT manifest's blob hashes, the state's and
//! tools' digests. Tagged protocol hashes use `kanonic_tags` with BLAKE3 directly. The one
//! SHA-256 is `kanonic_load::publisher`, for a third party's published hash only.

/// BLAKE3 of `data`, as 64 lowercase hex characters.
pub fn blake3_hex(data: &[u8]) -> String {
    blake3::hash(data).to_hex().to_string()
}

#[cfg(test)]
mod tests {
    /// The official BLAKE3 test vector for the empty input (the BLAKE3 specification's `test_vectors.json`).
    #[test]
    fn empty_input() {
        assert_eq!(super::blake3_hex(b""), "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262");
    }
}
