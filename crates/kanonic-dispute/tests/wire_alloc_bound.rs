//! A post's decoder never reserves memory for entries its bytes do not contain. This binary's allocator records the
//! LARGEST single allocation, so the test reads what the decoder reserved rather than a process peak that other work
//! can move. A decoder that reserved by the declared count would reserve 128 MiB for a 104-byte string declaring 2^24
//! tokens.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use kanonic_dispute::posts::TrenchPost;
use kanonic_dispute::request::{InferenceRequest, Start};
use kanonic_dispute::wire::{decode_post, decode_request, encode_post, encode_request};

struct Largest;
static LARGEST: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Largest {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LARGEST.fetch_max(layout.size(), Ordering::SeqCst);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: Largest = Largest;

/// The largest single allocation while `decode` runs, and whether it succeeded.
fn measured(decode: impl FnOnce() -> bool) -> (bool, usize) {
    LARGEST.store(0, Ordering::SeqCst);
    let ok = decode();
    (ok, LARGEST.load(Ordering::SeqCst))
}

/// A small request: 3 input tokens.
fn request() -> Vec<u8> {
    let r = InferenceRequest {
        start: Start { spec_root: [1; 32], model_root: [1; 32], state_root: [1, 2, 3, 4] },
        input_tokens: vec![5, 6, 7],
        max_output_tokens: 2,
        temperature_q12: 0,
        top_p_q16: 65536,
        client_nonce: [2; 32],
        state_commit_interval: 2,
    };
    encode_request(&r).expect("a request encodes")
}

/// A small post: 2 ids.
fn post() -> Vec<u8> {
    encode_post(&TrenchPost { index: 1, tokens: vec![8, 9], ops_root: [3; 32] }).expect("a post encodes")
}

const BOUND: usize = 1 << 20;

#[test]
fn a_decoder_never_reserves_for_entries_its_bytes_do_not_contain() {
    // (what, the honest bytes, their length, the count's offset, the honest count, the decoder)
    type Decoder = fn(&[u8]) -> bool;
    let cases: [(&str, Vec<u8>, usize, usize, u64, Decoder); 2] = [
        ("the request", request(), 192, 96, 3, |b| decode_request(b).is_ok()),
        ("a post", post(), 64, 8, 2, |b| decode_post(b).is_ok()),
    ];
    let mut lies = 0;
    for (what, bytes, len, at, honest_n, decode) in cases {
        assert_eq!(bytes.len(), len, "the premise: {what}'s length");
        assert_eq!(u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()), honest_n, "the premise: {what}'s count is at byte {at}");
        let (ok, largest) = measured(|| decode(&bytes));
        assert!(ok, "the premise: {what} decodes");
        assert!(largest < BOUND, "{what}: the honest decode reserved {largest} B");

        // A short string: everything before the count, then 2^24 entries declared and none present.
        let mut short = bytes[..at].to_vec();
        short.extend_from_slice(&(1u64 << 24).to_le_bytes());
        let (ok, largest) = measured(|| decode(&short));
        assert!(!ok, "{what}: a string declaring tokens it does not contain is refused");
        assert!(largest < BOUND, "{what}: a short string made the decoder reserve {largest} B");

        // The count lying, six ways, in the whole honest string: refused, never a reservation past the bound.
        for lie in [u64::MAX, 1 << 24, (1 << 24) + 1, honest_n + 1, honest_n - 1, 0] {
            let mut bad = bytes.clone();
            bad[at..at + 8].copy_from_slice(&lie.to_le_bytes());
            let (ok, largest) = measured(|| decode(&bad));
            assert!(!ok, "{what}: the count lying {lie} is refused (the string has one reading)");
            assert!(largest < BOUND, "{what}: the count lying {lie} made the decoder reserve {largest} B");
            lies += 1;
        }
    }
    assert_eq!(lies, 12, "the premise: every lie was made");
}
