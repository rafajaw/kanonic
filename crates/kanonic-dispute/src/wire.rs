//! **The bytes of a request and of a post** (spec §8.4, §8.5): what an operator publishes. Integers are u64
//! little-endian, digests 32 bytes, and a token list is prefixed by its count. One canonical byte string per value: a
//! short buffer, a count past the bytes left and trailing bytes are refused.

use kanonic_tree::merkle::DIGEST;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WireError {
    /// A length or value the format cannot hold.
    Encoding,
    Truncated,
    Trailing,
}

struct Writer {
    bytes: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        Self { bytes: Vec::new() }
    }


    fn u64(&mut self, value: u64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn raw(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], WireError> {
        let end = self.at.checked_add(len).ok_or(WireError::Truncated)?;
        let out = self.bytes.get(self.at..end).ok_or(WireError::Truncated)?;
        self.at = end;
        Ok(out)
    }


    fn u64(&mut self) -> Result<u64, WireError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    /// A count of entries of `unit` bytes each. It is refused above `MAX_CLAIM_POSITIONS` (`Encoding`), and refused when
    /// its entries cannot fit in the bytes left (`Truncated`) BEFORE the caller reserves room for them: a short string
    /// declaring 2^24 entries must not make a decoder reserve for them.
    fn count(&mut self, unit: usize) -> Result<usize, WireError> {
        let n = usize::try_from(self.u64()?).map_err(|_| WireError::Encoding)?;
        if n > MAX_CLAIM_POSITIONS {
            return Err(WireError::Encoding);
        }
        if n.saturating_mul(unit) > self.bytes.len() - self.at {
            return Err(WireError::Truncated);
        }
        Ok(n)
    }
}

/// Bound on a token list's length, so a corrupt count cannot make a decoder try to allocate before it fails. A bound,
/// deliberately not a pin: the roots are what fix the real lengths. The ENCODER refuses a longer list too, so a
/// publisher cannot emit bytes that its own decoder refuses (typed admission accepted a
/// request whose count was past this bound, and only the decoder enforced it).
pub const MAX_CLAIM_POSITIONS: usize = 1 << 24;

// ---- each post kind's encoded length, from its writer ---------------------------------------------------
// A reader bounds a post file by these BEFORE reading it. A bound below an admissible encoding would refuse an honest
// claim's post, so each kind's largest admissible encoding is exactly its maximum (tests below).

/// A request ([`encode_request`]) with `n` input tokens: the three roots (96), the token count and tokens (8 + 8n), four
/// u64 fields (32), the nonce (32).
pub(crate) const fn request_len(n: usize) -> usize {
    168 + 8 * n
}

/// A decision request ([`encode_decision_request`]) with `n` input tokens and `m` options: its tag, the three roots (96),
/// the token count and tokens (8 + 8n), the option count and options (8 + 8m), `temperature_q12` (8), the nonce (32) and
/// `state_commit_interval` (8). It has no `max_output_tokens` and no `top_p_q16`.
pub(crate) const fn decision_request_len(n: usize, m: usize) -> usize {
    kanonic_tags::DECISION_REQUEST.len() + 160 + 8 * n + 8 * m
}

/// A trench post ([`encode_post`]) carrying `k` token ids: its index (8), the count and ids (8 + 8k), its ops root (32).
pub const fn post_len(k: usize) -> usize {
    48 + 8 * k
}

/// A decision post ([`encode_decision_post`]) with a score of `s` entries: its tag, index (8), ops root (32), the count
/// and entries (8 + 8s).
pub(crate) const fn decision_post_len(s: usize) -> usize {
    kanonic_tags::DECISION_POST.len() + 48 + 8 * s
}

/// The largest admissible request: `MAX_CLAIM_POSITIONS` input tokens.
pub(crate) const MAX_REQUEST_BYTES: usize = request_len(MAX_CLAIM_POSITIONS);
/// The largest admissible decision request: `MAX_CLAIM_POSITIONS` input tokens and `MAX_OPTIONS` options.
pub(crate) const MAX_DECISION_REQUEST_BYTES: usize = decision_request_len(MAX_CLAIM_POSITIONS, kanonic_machine::decision::MAX_OPTIONS);
/// Post 0 of either kind, read before its kind is known.
pub const MAX_POST0_BYTES: usize = if MAX_REQUEST_BYTES > MAX_DECISION_REQUEST_BYTES { MAX_REQUEST_BYTES } else { MAX_DECISION_REQUEST_BYTES };
/// The largest admissible decision post: a score over `MAX_OPTIONS` options.
pub const MAX_DECISION_POST_BYTES: usize = decision_post_len(kanonic_machine::decision::MAX_OPTIONS);

/// The request's fields, in order: `spec_root ‖ model_root ‖ start state root ‖ n_in ‖ input tokens ‖
/// max_output_tokens ‖ temperature_q12 ‖ top_p_q16 ‖ client_nonce ‖ state_commit_interval`.
fn write_request(w: &mut Writer, r: &crate::request::InferenceRequest) -> Result<(), WireError> {
    w.raw(&r.start.spec_root);
    w.raw(&r.start.model_root);
    encode_digest(w, &r.start.state_root);
    encode_tokens(w, &r.input_tokens)?;
    w.u64(r.max_output_tokens);
    w.u64(r.temperature_q12);
    w.u64(r.top_p_q16);
    w.raw(&r.client_nonce);
    w.u64(r.state_commit_interval);
    Ok(())
}

fn read_request(r: &mut Reader<'_>) -> Result<crate::request::InferenceRequest, WireError> {
    let spec_root: [u8; 32] = r.take(32)?.try_into().unwrap();
    let model_root: [u8; 32] = r.take(32)?.try_into().unwrap();
    let state_root = decode_digest(r)?;
    let input_tokens = decode_tokens(r)?;
    let max_output_tokens = r.u64()?;
    let temperature_q12 = r.u64()?;
    let top_p_q16 = r.u64()?;
    let client_nonce: [u8; 32] = r.take(32)?.try_into().unwrap();
    let state_commit_interval = r.u64()?;
    Ok(crate::request::InferenceRequest {
        start: crate::request::Start { spec_root, model_root, state_root },
        input_tokens,
        max_output_tokens,
        temperature_q12,
        top_p_q16,
        client_nonce,
        state_commit_interval,
    })
}

/// Post 0: the request. One encoding: a short buffer and trailing bytes are refused.
pub fn encode_request(request: &crate::request::InferenceRequest) -> Result<Vec<u8>, WireError> {
    let mut w = Writer::new();
    write_request(&mut w, request)?;
    Ok(w.bytes)
}

pub fn decode_request(bytes: &[u8]) -> Result<crate::request::InferenceRequest, WireError> {
    let mut r = Reader::new(bytes);
    let request = read_request(&mut r)?;
    if r.at != bytes.len() {
        return Err(WireError::Trailing);
    }
    Ok(request)
}

/// A decision request's bytes: the kind's tag first (so the reader knows which post 0 it holds), then
/// `spec_root ‖ model_root ‖ start state root ‖ n_in ‖ input tokens ‖ n_opts ‖ options ‖ temperature_q12 ‖ client_nonce
/// ‖ state_commit_interval`. The token request's bytes are untouched by this format.
pub fn encode_decision_request(r: &crate::request::DecisionRequest) -> Result<Vec<u8>, WireError> {
    let mut w = Writer::new();
    w.raw(kanonic_tags::DECISION_REQUEST);
    w.raw(&r.start.spec_root);
    w.raw(&r.start.model_root);
    encode_digest(&mut w, &r.start.state_root);
    encode_tokens(&mut w, &r.input_tokens)?;
    // The decoder's own count bound (`Reader::count`), enforced where the bytes are made, as `encode_tokens` does: a
    // RAW caller's list above it has no encoding, rather than one every peer refuses. Admission caps the
    // options far lower (2 to `MAX_OPTIONS`).
    if r.options.len() > MAX_CLAIM_POSITIONS {
        return Err(WireError::Encoding);
    }
    w.u64(r.options.len() as u64);
    for &o in &r.options {
        w.u64(o as u64);
    }
    w.u64(r.temperature_q12);
    w.raw(&r.client_nonce);
    w.u64(r.state_commit_interval);
    Ok(w.bytes)
}

pub fn decode_decision_request(bytes: &[u8]) -> Result<crate::request::DecisionRequest, WireError> {
    let mut r = Reader::new(bytes);
    if r.take(kanonic_tags::DECISION_REQUEST.len())? != kanonic_tags::DECISION_REQUEST {
        return Err(WireError::Encoding);
    }
    let spec_root: [u8; 32] = r.take(32)?.try_into().unwrap();
    let model_root: [u8; 32] = r.take(32)?.try_into().unwrap();
    let state_root = decode_digest(&mut r)?;
    let input_tokens = decode_tokens(&mut r)?;
    let n_opts = r.count(8)?;
    let mut options = Vec::with_capacity(n_opts);
    for _ in 0..n_opts {
        options.push(u32::try_from(r.u64()?).map_err(|_| WireError::Encoding)?);
    }
    let temperature_q12 = r.u64()?;
    let client_nonce: [u8; 32] = r.take(32)?.try_into().unwrap();
    let state_commit_interval = r.u64()?;
    if r.at != bytes.len() {
        return Err(WireError::Trailing);
    }
    Ok(crate::request::DecisionRequest {
        start: crate::request::Start { spec_root, model_root, state_root },
        input_tokens,
        options,
        temperature_q12,
        client_nonce,
        state_commit_interval,
    })
}

/// Whether post 0's bytes are a decision request (its kind's tag) rather than a token request.
pub fn is_decision_request(bytes: &[u8]) -> bool {
    bytes.starts_with(kanonic_tags::DECISION_REQUEST)
}

/// A decision claim's last post: `DECISION_POST ‖ index ‖ ops_root ‖ n_probs ‖ probs`, u64 little-endian.
pub fn encode_decision_post(post: &crate::posts::DecisionPost) -> Result<Vec<u8>, WireError> {
    let mut w = Writer::new();
    w.raw(kanonic_tags::DECISION_POST);
    w.u64(post.index);
    w.raw(&post.ops_root);
    // The decoder's own count bound, as for the options above.
    if post.score.len() > MAX_CLAIM_POSITIONS {
        return Err(WireError::Encoding);
    }
    w.u64(post.score.len() as u64);
    for &p in &post.score {
        w.u64(p as u64);
    }
    Ok(w.bytes)
}

pub fn decode_decision_post(bytes: &[u8]) -> Result<crate::posts::DecisionPost, WireError> {
    let mut r = Reader::new(bytes);
    if r.take(kanonic_tags::DECISION_POST.len())? != kanonic_tags::DECISION_POST {
        return Err(WireError::Encoding);
    }
    let index = r.u64()?;
    let ops_root: [u8; 32] = r.take(32)?.try_into().unwrap();
    let n = r.count(8)?;
    let mut score = Vec::with_capacity(n);
    for _ in 0..n {
        score.push(u32::try_from(r.u64()?).map_err(|_| WireError::Encoding)?);
    }
    if r.at != bytes.len() {
        return Err(WireError::Trailing);
    }
    Ok(crate::posts::DecisionPost { index, ops_root, score })
}

/// Whether a post's bytes are a decision post (its kind's tag) rather than a trench post.
pub fn is_decision_post(bytes: &[u8]) -> bool {
    bytes.starts_with(kanonic_tags::DECISION_POST)
}

/// Post `j ≥ 1`: `j ‖ n_ids ‖ ids ‖ ops_root (32 bytes)`, u64 little-endian.
pub fn encode_post(post: &crate::posts::TrenchPost) -> Result<Vec<u8>, WireError> {
    let mut w = Writer::new();
    w.u64(post.index);
    encode_tokens(&mut w, &post.tokens)?;
    w.raw(&post.ops_root);
    Ok(w.bytes)
}

pub fn decode_post(bytes: &[u8]) -> Result<crate::posts::TrenchPost, WireError> {
    let mut r = Reader::new(bytes);
    let index = r.u64()?;
    let tokens = decode_tokens(&mut r)?;
    let ops_root: [u8; 32] = r.take(32)?.try_into().unwrap();
    if r.at != bytes.len() {
        return Err(WireError::Trailing);
    }
    Ok(crate::posts::TrenchPost { index, tokens, ops_root })
}

fn encode_tokens(w: &mut Writer, tokens: &[usize]) -> Result<(), WireError> {
    // The decoder's own bound, enforced where the bytes are made: a count above it has
    // no encoding, rather than one every peer refuses.
    if tokens.len() > MAX_CLAIM_POSITIONS {
        return Err(WireError::Encoding);
    }
    w.u64(tokens.len() as u64);
    for &t in tokens {
        w.u64(u64::try_from(t).map_err(|_| WireError::Encoding)?);
    }
    Ok(())
}

fn decode_tokens(r: &mut Reader<'_>) -> Result<Vec<usize>, WireError> {
    let n = r.count(8)?;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(usize::try_from(r.u64()?).map_err(|_| WireError::Encoding)?);
    }
    Ok(out)
}

fn encode_digest(writer: &mut Writer, digest: &[u64; DIGEST]) {
    for &limb in digest {
        writer.u64(limb);
    }
}

/// A BLAKE3 digest: 32 opaque bytes carried as four u64 limbs.
fn decode_digest(reader: &mut Reader<'_>) -> Result<[u64; DIGEST], WireError> {
    let mut out = [0u64; DIGEST];
    for limb in out.iter_mut() {
        *limb = reader.u64()?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::posts::TrenchPost;
    use crate::request::{InferenceRequest, Start};

    fn request(n_in: usize) -> InferenceRequest {
        InferenceRequest {
            start: Start { spec_root: [1; 32], model_root: [2; 32], state_root: [3, 4, 5, 6] },
            input_tokens: (0..n_in).map(|i| 10 + i).collect(),
            max_output_tokens: 4,
            temperature_q12: 0,
            top_p_q16: 65536,
            client_nonce: [9; 32],
            state_commit_interval: 4,
        }
    }

    /// The request's layout and the post's, their round trips, and the ways a byte string is not one: short, a count
    /// longer than the bytes left (refused BEFORE any reservation), a count over the bound, trailing bytes.
    #[test]
    fn the_layouts_round_trip_and_refuse_malformed_bytes() {
        let r = request(3);
        let bytes = encode_request(&r).expect("encodes");
        assert_eq!(bytes.len(), 32 * 3 + (8 + 8 * 3) + 8 * 3 + 32 + 8, "the request's layout, field by field");
        assert_eq!(decode_request(&bytes), Ok(r.clone()));
        assert_eq!(decode_request(&encode_request(&request(0)).expect("encodes")), Ok(request(0)), "an empty input still has one encoding");
        let post = TrenchPost { index: 2, tokens: vec![7, 8, 9], ops_root: [5; 32] };
        let pb = encode_post(&post).expect("encodes");
        assert_eq!(pb.len(), 8 + (8 + 8 * 3) + 32, "the post's layout");
        assert_eq!(decode_post(&pb), Ok(post));
        let empty = TrenchPost { index: 3, tokens: Vec::new(), ops_root: [6; 32] };
        assert_eq!(decode_post(&encode_post(&empty).expect("encodes")), Ok(empty), "a post with no id");
        // Each malformation, on both: (the bytes, the count's offset).
        type Decode = fn(&[u8]) -> Result<(), WireError>;
        let cases: [(&str, Vec<u8>, usize, Decode); 2] =
            [("the request", bytes, 96, |b| decode_request(b).map(|_| ())), ("a post", pb, 8, |b| decode_post(b).map(|_| ()))];
        for (what, bytes, count_at, decode) in cases {
            assert_eq!(decode(&bytes[..bytes.len() - 1]), Err(WireError::Truncated), "{what}: one byte short");
            assert_eq!(decode(&[]), Err(WireError::Truncated), "{what}: no byte");
            let mut long = bytes.clone();
            long.push(0);
            assert_eq!(decode(&long), Err(WireError::Trailing), "{what}: a byte after the last field");
            let mut huge = bytes.clone();
            huge[count_at..count_at + 8].copy_from_slice(&(1u64 << 24).to_le_bytes());
            assert_eq!(decode(&huge), Err(WireError::Truncated), "{what}: a count past the bytes left is refused before any reservation");
            let mut over = bytes.clone();
            over[count_at..count_at + 8].copy_from_slice(&((1u64 << 24) + 1).to_le_bytes());
            assert_eq!(decode(&over), Err(WireError::Encoding), "{what}: a count over MAX_CLAIM_POSITIONS");
            let mut max = bytes;
            max[count_at..count_at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
            assert_eq!(decode(&max), Err(WireError::Encoding), "{what}: the largest count");
        }
    }

    /// **Each kind's length function is its encoder's length**, at small sizes, and each maximum is the
    /// function at the admissible maximum. A reader bounds a post file by these before reading it, so a function one byte
    /// low would refuse an honest claim's largest post.
    #[test]
    fn each_post_kinds_length_function_is_its_encoders_length() {
        let mut checked = 0;
        for n in [0usize, 1, 5] {
            let mut r = request(0);
            r.input_tokens = vec![10; n];
            assert_eq!(encode_request(&r).expect("encodes").len(), request_len(n), "a request with {n} tokens");
            for m in [2usize, kanonic_machine::decision::MAX_OPTIONS] {
                let d = crate::request::DecisionRequest {
                    start: r.start,
                    input_tokens: r.input_tokens.clone(),
                    options: (0..m as u32).collect(),
                    temperature_q12: 0,
                    client_nonce: r.client_nonce,
                    state_commit_interval: 4,
                };
                assert_eq!(encode_decision_request(&d).expect("encodes").len(), decision_request_len(n, m), "a decision request, {n} tokens, {m} options");
                checked += 1;
            }
        }
        for k in [0usize, 1, 1024] {
            let p = TrenchPost { index: 1, tokens: vec![3; k], ops_root: [1; 32] };
            assert_eq!(encode_post(&p).expect("encodes").len(), post_len(k), "a trench post with {k} ids");
        }
        for s in [0usize, 2, kanonic_machine::decision::MAX_OPTIONS] {
            let p = crate::posts::DecisionPost { index: 1, ops_root: [1; 32], score: vec![9; s] };
            assert_eq!(encode_decision_post(&p).expect("encodes").len(), decision_post_len(s), "a decision post scoring {s}");
        }
        assert_eq!(MAX_REQUEST_BYTES, request_len(MAX_CLAIM_POSITIONS));
        assert_eq!(MAX_REQUEST_BYTES, 134_217_896, "168 + 8 x 2^24");
        assert_eq!(MAX_DECISION_REQUEST_BYTES, decision_request_len(MAX_CLAIM_POSITIONS, kanonic_machine::decision::MAX_OPTIONS));
        assert_eq!(MAX_POST0_BYTES, MAX_REQUEST_BYTES.max(MAX_DECISION_REQUEST_BYTES));
        assert_eq!(MAX_DECISION_POST_BYTES, decision_post_len(kanonic_machine::decision::MAX_OPTIONS));
        assert!(checked == 6);
    }

    /// **The ENCODER's upper boundary**: a token list above `MAX_CLAIM_POSITIONS` has NO
    /// encoding. The decoder's bound was tested; the encoder's was not, so a publisher could emit post-0 bytes that
    /// every peer using this codec refuses (`WireError::Encoding`) while typed admission accepted the request. Both
    /// request kinds share `encode_tokens`; the slice is `2^24 + 1` entries (128 MiB).
    #[test]
    fn a_token_list_above_the_wire_bound_has_no_encoding() {
        let mut r = request(0);
        r.input_tokens = vec![10; MAX_CLAIM_POSITIONS + 1];
        assert!(matches!(encode_request(&r), Err(WireError::Encoding)), "an oversized token request has no encoding");
        let d = crate::request::DecisionRequest {
            start: r.start,
            input_tokens: r.input_tokens,
            options: vec![7, 11],
            temperature_q12: 0,
            client_nonce: r.client_nonce,
            state_commit_interval: 4,
        };
        assert!(matches!(encode_decision_request(&d), Err(WireError::Encoding)), "an oversized decision request has no encoding");
    }

    /// **The decision writers' counts have the decoder's bound.** `2^24 + 1` options, and a score of
    /// `2^24 + 1` entries, have no encoding; exactly `2^24` of each encodes (the edge), and its bytes decode back to the
    /// same count. Admission refuses both far lower; this is the codec's own promise to a raw caller.
    #[test]
    fn the_decision_writers_counts_have_the_decoders_bound() {
        let r = request(0);
        let d = |m: usize| crate::request::DecisionRequest {
            start: r.start,
            input_tokens: vec![10; 1],
            options: vec![7; m],
            temperature_q12: 0,
            client_nonce: r.client_nonce,
            state_commit_interval: 4,
        };
        assert!(matches!(encode_decision_request(&d(MAX_CLAIM_POSITIONS + 1)), Err(WireError::Encoding)), "options above the bound");
        let at = encode_decision_request(&d(MAX_CLAIM_POSITIONS)).expect("options AT the bound encode");
        assert_eq!(at.len(), decision_request_len(1, MAX_CLAIM_POSITIONS), "the length function at the bound");
        assert_eq!(decode_decision_request(&at).expect("and decode").options.len(), MAX_CLAIM_POSITIONS);
        drop(at);
        let p = |s: usize| crate::posts::DecisionPost { index: 1, ops_root: [1; 32], score: vec![9; s] };
        assert!(matches!(encode_decision_post(&p(MAX_CLAIM_POSITIONS + 1)), Err(WireError::Encoding)), "a score above the bound");
        let at = encode_decision_post(&p(MAX_CLAIM_POSITIONS)).expect("a score AT the bound encodes");
        assert_eq!(decode_decision_post(&at).expect("and decodes").score.len(), MAX_CLAIM_POSITIONS);
    }

    fn decision(n_in: usize) -> crate::request::DecisionRequest {
        crate::request::DecisionRequest {
            start: Start { spec_root: [1; 32], model_root: [2; 32], state_root: [3, 4, 5, 6] },
            input_tokens: (0..n_in).map(|i| 10 + i).collect(),
            options: vec![7, 11, 163_839],
            temperature_q12: 4096,
            client_nonce: [9; 32],
            state_commit_interval: 4,
        }
    }

    /// The decision request's and post's layouts round-trip, their kind tags separate them from the token wire, and
    /// the same malformations are refused.
    #[test]
    fn the_decision_layouts_round_trip_and_their_kind_tags_separate_them() {
        let d = decision(3);
        let bytes = encode_decision_request(&d).expect("encodes");
        assert!(is_decision_request(&bytes), "the decision request's tag");
        assert_eq!(decode_decision_request(&bytes), Ok(d.clone()));
        assert!(!is_decision_request(&encode_request(&request(3)).expect("encodes")), "a token request is not one");
        assert_eq!(
            bytes.len(),
            kanonic_tags::DECISION_REQUEST.len() + 32 * 3 + (8 + 8 * 3) + (8 + 8 * 3) + 8 + 32 + 8,
            "the decision request's layout, field by field"
        );
        let post = crate::posts::DecisionPost { index: 2, ops_root: [5; 32], score: vec![30000, 35536] };
        let pb = encode_decision_post(&post).expect("encodes");
        assert!(is_decision_post(&pb), "the decision post's tag");
        assert_eq!(decode_decision_post(&pb), Ok(post.clone()));
        assert!(!is_decision_post(&encode_post(&TrenchPost { index: 1, tokens: vec![], ops_root: [0; 32] }).expect("encodes")), "a trench post is not one");
        assert_eq!(pb.len(), kanonic_tags::DECISION_POST.len() + 8 + 32 + 8 + 8 * 2, "the decision post's layout");
        // Malformations, on both: short, trailing, a count past the bytes left, a count over the bound.
        type Decode = fn(&[u8]) -> Result<(), WireError>;
        let cases: [(&str, Vec<u8>, usize, Decode); 2] = [
            ("the decision request", bytes, kanonic_tags::DECISION_REQUEST.len() + 32 * 3, |b| decode_decision_request(b).map(|_| ())),
            ("the decision post", pb, kanonic_tags::DECISION_POST.len() + 8 + 32, |b| decode_decision_post(b).map(|_| ())),
        ];
        for (what, bytes, count_at, decode) in cases {
            assert_eq!(decode(&bytes[..bytes.len() - 1]), Err(WireError::Truncated), "{what}: one byte short");
            assert_eq!(decode(&[]), Err(WireError::Truncated), "{what}: no byte");
            let mut long = bytes.clone();
            long.push(0);
            assert_eq!(decode(&long), Err(WireError::Trailing), "{what}: a byte after the last field");
            let mut huge = bytes.clone();
            huge[count_at..count_at + 8].copy_from_slice(&(1u64 << 24).to_le_bytes());
            assert_eq!(decode(&huge), Err(WireError::Truncated), "{what}: a count past the bytes left");
            let mut over = bytes.clone();
            over[count_at..count_at + 8].copy_from_slice(&((1u64 << 24) + 1).to_le_bytes());
            assert_eq!(decode(&over), Err(WireError::Encoding), "{what}: a count over MAX_CLAIM_POSITIONS");
        }
    }
}
