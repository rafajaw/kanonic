//! The spec §7 sampler: ChaCha20 draw, temperature, top-p, greedy.
//!
//! Normative machine behaviour, so it lives here beside [`crate::model::argmax`]
//! (the greedy arm). How τ and top-p are carried in the claim, and which counter `t` is, are pinned by spec §7.1–§7.2:
//!
//! - `temp_q12` = the INVERSE temperature `RNE(2^24 / temperature_q12)`, derived from the request's τ · 2^12
//!   ([`SamplerParams::from_request`]), `0` = greedy;
//! - `s_i = mulh_rne(l_i, temp_q12, 8)`: Q9.6 logits to Q5.10, ONE rounding;
//! - `ê = L_exp(sat(s_i − max))` through the machine's own
//!   [`softmax_numerators_q510`], `D = Σ ê`;
//! - `top_p_q16 = p · 2^16 ∈ [1, 65536]`, `θ = rshr(top_p_q16 · D, 16)`;
//! - order `(ê desc, index asc)`; keep the minimal prefix with `Σ ê ≥ θ`;
//! - `u` = LE u64 of bytes 0..8 of `ChaCha20(key = the sampler seed, nonce = 0, counter = t)`;
//! - `r = (u · D') >> 64`; the token is the first in order with cumulative `> r`;
//! - `t` = the REQUEST-LOCAL index of the pass whose logits are drawn from: pass 0 consumes the request's first input
//!   token, whatever the start. From an authorized start at position `P` the state's counter is `P + t`.
//!
//! **The ChaCha20 block function is written by hand**, RFC 8439 §2.3, and is
//! anchored to an implementation this crate does not share code with:
//! OpenSSL 3.0.13 reproduces the RFC's §2.3.2 keystream, and the test pins
//! those bytes (`tests::rfc_8439_block_vectors`).
//!
//! No float in the normative path. [`SamplerParams::from_f64`] is the
//! operator's convenience for choosing the committed integers once, and is
//! labelled non-normative for that reason.

use crate::fx::{mulh_rne, rshr_i128};
use crate::lut::Luts;
use crate::ops::softmax_numerators_q510;
use crate::sites::Sites;

/// `top_p_q16` meaning "keep everything": `RNE(1.0 · 2^16)`.
pub const TOP_P_ONE: u32 = 1 << 16;
/// Q9.6 logits → Q5.10 rescale shift: grid −6 − 12 = −18 → −10.
pub const TEMP_SHIFT: u32 = 8;

/// The committed sampler parameters (spec §7: "τ, top-p are part of the
/// committed claim"), in the pinned integer encodings.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct SamplerParams {
    /// The INVERSE temperature on Q12: `RNE(2^24 / temperature_q12)` from the request's `temperature_q12 = τ · 2^12`
    /// ([`SamplerParams::from_request`], spec §7.1); **0 means greedy**. Not `RNE(2^12 / τ)`: the request carries
    /// `temperature_q12`, an integer, and the inverse is taken of it.
    pub temp_q12: u32,
    /// `RNE(p · 2^16)`, valid in `[1, 65536]`.
    pub top_p_q16: u32,
}

impl SamplerParams {
    pub const GREEDY: SamplerParams = SamplerParams { temp_q12: 0, top_p_q16: TOP_P_ONE };

    /// The machine's parameters from a REQUEST's fields: `temperature_q12` is τ × 4096 (Q12), **0 = greedy**, the
    /// universal convention (the request carries τ itself, never its inverse); the machine's inverse is
    /// `RNE(2^24 / temperature_q12)`, exact in integers (ties to even). Refused: `temperature_q12 ≥ 2^25`, whose inverse
    /// rounds to 0, which the draw would read as GREEDY (a huge temperature silently becoming deterministic), and a
    /// `top_p_q16` outside `[1, 65536]`.
    pub fn from_request(temperature_q12: u64, top_p_q16: u64) -> Result<SamplerParams, &'static str> {
        if temperature_q12 >= 1 << 25 {
            return Err("temperature_q12 at or above 2^25: its inverse rounds to 0, the greedy sentinel");
        }
        let top_p_q16 = u32::try_from(top_p_q16).map_err(|_| "top_p_q16 outside [1, 65536]")?;
        let temp_q12 = if temperature_q12 == 0 {
            0
        } else {
            let (q, r) = ((1u64 << 24) / temperature_q12, (1u64 << 24) % temperature_q12);
            let up = 2 * r > temperature_q12 || (2 * r == temperature_q12 && q % 2 == 1);
            (q + up as u64) as u32
        };
        let out = SamplerParams { temp_q12, top_p_q16 };
        out.validate()?;
        Ok(out)
    }

    pub fn is_greedy(&self) -> bool {
        self.temp_q12 == 0
    }

    /// `top_p_q16 = 0` would make the kept prefix empty and `D' = 0`; it is
    /// refused here rather than special-cased in the draw.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.top_p_q16 == 0 || self.top_p_q16 > TOP_P_ONE {
            return Err("top_p_q16 outside [1, 65536]");
        }
        Ok(())
    }

    /// NON-NORMATIVE convenience: the operator picks τ and p as floats once;
    /// what the claim commits — and what every verifier reads — is the integer
    /// pair. `τ = 0` is greedy. Rounding here is the platform's `f64::round`
    /// (half away from zero); it only decides which integer the operator
    /// commits, never how the machine computes. It is NOT the request's path: it rounds `2^12 / τ` once, while a
    /// request carries `round(τ · 2^12)` and [`SamplerParams::from_request`] inverts that integer, so the two can differ
    /// by one for the same τ (τ = 0.7: 5,851 here, 5,852 from the request). A claim binds the request's integer.
    pub fn from_f64(tau: f64, p: f64) -> Result<SamplerParams, String> {
        if !(tau >= 0.0) || !tau.is_finite() {
            return Err(format!("temperature must be finite and ≥ 0, got {tau}"));
        }
        if !(p > 0.0 && p <= 1.0) {
            return Err(format!("top-p must be in (0, 1], got {p}"));
        }
        let temp_q12 = if tau == 0.0 {
            0
        } else {
            let c = (4096.0 / tau).round();
            if c < 1.0 || c > u32::MAX as f64 {
                return Err(format!("temperature {tau} is outside the Q?.12 range"));
            }
            c as u32
        };
        let top_p_q16 = (p * 65536.0).round().clamp(1.0, 65536.0) as u32;
        let out = SamplerParams { temp_q12, top_p_q16 };
        out.validate().map_err(|e| e.to_string())?;
        Ok(out)
    }
}

/// RFC 8439 §2.3 ChaCha20 block function: 32-byte key, 96-bit nonce, 32-bit
/// block counter → 64 bytes of keystream.
pub fn chacha20_block(key: &[u8; 32], nonce: &[u8; 12], counter: u32) -> [u8; 64] {
    let le = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
    let mut s = [0u32; 16];
    s[0] = 0x6170_7865;
    s[1] = 0x3320_646e;
    s[2] = 0x7962_2d32;
    s[3] = 0x6b20_6574;
    for i in 0..8 {
        s[4 + i] = le(&key[4 * i..4 * i + 4]);
    }
    s[12] = counter;
    for i in 0..3 {
        s[13 + i] = le(&nonce[4 * i..4 * i + 4]);
    }
    let init = s;
    #[inline(always)]
    fn qr(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
        s[a] = s[a].wrapping_add(s[b]);
        s[d] = (s[d] ^ s[a]).rotate_left(16);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_left(12);
        s[a] = s[a].wrapping_add(s[b]);
        s[d] = (s[d] ^ s[a]).rotate_left(8);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_left(7);
    }
    for _ in 0..10 {
        qr(&mut s, 0, 4, 8, 12);
        qr(&mut s, 1, 5, 9, 13);
        qr(&mut s, 2, 6, 10, 14);
        qr(&mut s, 3, 7, 11, 15);
        qr(&mut s, 0, 5, 10, 15);
        qr(&mut s, 1, 6, 11, 12);
        qr(&mut s, 2, 7, 8, 13);
        qr(&mut s, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        out[4 * i..4 * i + 4].copy_from_slice(&s[i].wrapping_add(init[i]).to_le_bytes());
    }
    out
}

/// **A sampled draw past the 32-bit block counter** (spec §7): a draw at request-local pass `t ≥ 2^32`, where the
/// machine draws no token. The core does not cap a request's length; the embedder caps the context
/// (SECURITY_CONSIDERATIONS.md, duty 1), and a request that long reaches this as an error by name, never a panic.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DrawPastCounter(pub u64);

impl std::fmt::Display for DrawPastCounter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "a sampled draw at pass {}: past the 32-bit block counter (spec §7)", self.0)
    }
}

/// The §7 draw for `(seed, t)`: the first eight keystream bytes of block `t` under the sampler seed,
/// little-endian. `t` past the 32-bit block counter is [`DrawPastCounter`].
pub(crate) fn draw_u64(sigma: &[u8; 32], t: u64) -> Result<u64, DrawPastCounter> {
    let counter = u32::try_from(t).map_err(|_| DrawPastCounter(t))?;
    let block = chacha20_block(sigma, &[0u8; 12], counter);
    Ok(u64::from_le_bytes(block[..8].try_into().unwrap()))
}

/// The total order §7 pins: `ê` descending, index ascending. Returns the
/// vocabulary indices in that order: a counting sort on the 16-bit `ê` (each value's first slot from the counts of the
/// larger values; the indices placed in ascending order, so ascending inside a value), not a comparison sort.
pub fn sorted_order(ehat: &[u16]) -> Vec<usize> {
    let mut next = vec![0usize; 1 << 16];
    for &e in ehat {
        next[e as usize] += 1;
    }
    let mut at = 0usize;
    for v in (0..1usize << 16).rev() {
        let c = next[v];
        next[v] = at;
        at += c;
    }
    let mut order = vec![0usize; ehat.len()];
    for (i, &e) in ehat.iter().enumerate() {
        order[next[e as usize]] = i;
        next[e as usize] += 1;
    }
    order
}

/// The first two entries of the order `sample`'s greedy arm pins on the raw logits (value descending, index
/// ascending): the argmax and the runner-up, in one scan. Needs two entries.
fn top_two(logits: &[i64]) -> (usize, usize) {
    let (mut a, mut b) = if logits[1] > logits[0] { (1, 0) } else { (0, 1) };
    for (i, &l) in logits.iter().enumerate().skip(2) {
        if l > logits[a] {
            b = a;
            a = i;
        } else if l > logits[b] {
            b = i;
        }
    }
    (a, b)
}

/// The minimal prefix of `order` whose `ê` sum reaches `theta`:
/// `(kept count m, D' = kept sum)`. `theta ≥ 1` (guaranteed by
/// [`SamplerParams::validate`]) makes `m ≥ 1` whenever any `ê` is nonzero,
/// which the max entry always is (`L_exp(0) = 65535`).
pub(crate) fn kept_prefix(ehat: &[u16], order: &[usize], theta: u64) -> (usize, u64) {
    let mut sum = 0u64;
    for (m, &i) in order.iter().enumerate() {
        sum += ehat[i] as u64;
        if sum >= theta {
            return (m + 1, sum);
        }
    }
    (order.len(), sum)
}

/// The first position in `order[..kept]` whose cumulative `ê` is
/// **strictly greater** than `r`. `r < D'` by construction, so it always
/// lands inside the kept prefix.
pub fn select(ehat: &[u16], order: &[usize], kept: usize, r: u64) -> usize {
    let mut cum = 0u64;
    for &i in &order[..kept] {
        cum += ehat[i] as u64;
        if cum > r {
            return i;
        }
    }
    panic!("select: r = {r} is not below the kept sum — a broken §7 invariant, not a value");
}

/// One draw, with its intermediates exposed so a test or a report can assert
/// on the mechanism and not just on the token.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Draw {
    pub token: usize,
    /// The greedy arm was taken (`temp_q12 == 0`); every field below is then
    /// zero except `argmax` and `runner_up`.
    pub greedy: bool,
    /// `argmax` of the raw logits, lower index wins — for comparison.
    pub argmax: usize,
    /// The first index in the pinned order that is not `token`: what a token
    /// substitution publishes instead. Exists whenever the vocabulary has two
    /// entries.
    pub runner_up: usize,
    /// `m`, the kept prefix length.
    pub kept: usize,
    /// `D = Σ ê` over the vocabulary.
    pub d: u64,
    /// `D'`, the kept sum.
    pub d_kept: u64,
    /// `θ = rshr(top_p_q16 · D, 16)`.
    pub theta: u64,
    pub u: u64,
    pub r: u64,
}

/// Spec §7, end to end, on Q9.6 logits. A sampled draw at a pass past the 32-bit block counter is
/// [`DrawPastCounter`]; a greedy draw reads no counter.
pub fn sample(
    logits: &[i64],
    params: &SamplerParams,
    sigma: &[u8; 32],
    t: u64,
    luts: &Luts,
    sites: &mut Sites,
) -> Result<Draw, DrawPastCounter> {
    assert!(logits.len() >= 2, "a vocabulary of one has no runner-up");
    params.validate().expect("sampler parameters were not validated by the caller");
    if params.is_greedy() {
        // Greedy (τ = 0) = argmax with lower-index tie-break. The runner-up
        // is the next entry of the same order on the raw logits: both from one scan.
        let (argmax, runner_up) = top_two(logits);
        debug_assert_eq!(argmax, crate::model::argmax(logits));
        return Ok(Draw {
            token: argmax,
            greedy: true,
            argmax,
            runner_up,
            kept: 0,
            d: 0,
            d_kept: 0,
            theta: 0,
            u: 0,
            r: 0,
        });
    }
    let argmax = crate::model::argmax(logits);
    let u = draw_u64(sigma, t)?;
    let ehat = compute_sampled_numerators(logits, params, luts, sites);
    let s = draw_from_numerators(&ehat, params.top_p_q16, u);
    let runner_up = *s.order.iter().find(|&&i| i != s.token).expect("two entries");
    Ok(Draw { token: s.token, greedy: false, argmax, runner_up, kept: s.kept, d: s.d, d_kept: s.d_kept, theta: s.theta, u, r: s.r })
}

/// **§7.2 steps 1–2: the numerators of a sampled draw** — the Q9.6 logits scaled by the inverse temperature,
/// `s_i = mulh(ℓ_i, t_inv, 8)` (Q5.10, one rounding), then the softmax numerators over them. ONE implementation:
/// [`sample`] calls it, and the conformance vectors (the temperature path) test it.
pub(crate) fn compute_sampled_numerators(logits: &[i64], params: &SamplerParams, luts: &Luts, sites: &mut Sites) -> Vec<u16> {
    let c = params.temp_q12 as i64;
    let scaled: Vec<i64> = logits.iter().map(|&l| mulh_rne(l, c, TEMP_SHIFT)).collect();
    softmax_numerators_q510(&scaled, -10, luts, sites)
}

/// §7 after the softmax, given `u`: `D`, `θ`, the kept prefix, `r` and the token, plus the order (for the runner-up).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Selection {
    pub d: u64,
    pub theta: u64,
    pub kept: usize,
    pub d_kept: u64,
    pub r: u64,
    pub token: usize,
    pub order: Vec<usize>,
}

/// **§7's draw from the numerators.** ONE implementation: [`sample`] calls it, and the conformance vectors
/// (`spec/sampler_vectors.txt`) test it, so no test restates it.
pub(crate) fn draw_from_numerators(ehat: &[u16], top_p_q16: u32, u: u64) -> Selection {
    let d: u64 = ehat.iter().map(|&e| e as u64).sum();
    let theta = rshr_i128((top_p_q16 as i128) * (d as i128), 16) as u64;
    let order = sorted_order(ehat);
    let (kept, d_kept) = kept_prefix(ehat, &order, theta);
    let r = ((u as u128 * d_kept as u128) >> 64) as u64;
    let token = select(ehat, &order, kept, r);
    Selection { d, theta, kept, d_kept, r, token, order }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// **A sampled draw past the 32-bit block counter is an error by name, never a panic** (spec §7): the last pass
    /// below `2^32` draws; `2^32` and `u64::MAX` are [`DrawPastCounter`]; a greedy draw reads no counter and draws at
    /// any pass.
    #[test]
    fn a_sampled_draw_past_the_block_counter_is_an_error_by_name() {
        let luts = crate::lut::Luts::from_spec();
        let logits: Vec<i64> = (0..8).map(|i| 64 * i).collect();
        let sampled = SamplerParams::from_request(4096, 60000).expect("τ = 1, top-p below 1");
        let sigma = [7u8; 32];
        let last = (1u64 << 32) - 1;
        assert!(draw_u64(&sigma, last).is_ok(), "the last pass below 2^32 draws");
        assert!(sample(&logits, &sampled, &sigma, last, &luts, &mut Sites::new()).is_ok_and(|d| !d.greedy), "the last pass below 2^32, sampled");
        for t in [1u64 << 32, u64::MAX] {
            assert_eq!(draw_u64(&sigma, t), Err(DrawPastCounter(t)), "draw_u64 at {t}");
            assert_eq!(sample(&logits, &sampled, &sigma, t, &luts, &mut Sites::new()).err(), Some(DrawPastCounter(t)), "a sampled draw at {t}");
            assert!(sample(&logits, &SamplerParams::GREEDY, &sigma, t, &luts, &mut Sites::new()).is_ok_and(|d| d.greedy), "a greedy draw at {t}");
        }
    }

    /// RFC 8439 §2.3.2's inputs. The pinned keystreams were produced by
    /// OpenSSL 3.0.13 (`head -c 64 /dev/zero | openssl enc -chacha20 -K
    /// 000102…1f -iv <ctr LE 4 B><nonce 12 B>`) and agree with the RFC's own listing for counter 1: an
    /// implementation this crate shares no code with.
    #[test]
    fn rfc_8439_block_vectors() {
        let key: [u8; 32] = core::array::from_fn(|i| i as u8);
        let nonce: [u8; 12] = [0, 0, 0, 9, 0, 0, 0, 0x4a, 0, 0, 0, 0];
        let b1 = chacha20_block(&key, &nonce, 1);
        assert_eq!(
            hex(&b1),
            "10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4e\
             d2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e",
            "counter 1"
        );
        let b0 = chacha20_block(&key, &nonce, 0);
        assert_eq!(
            hex(&b0),
            "8adc91fd9ff4f0f51b0fad50ff15d637e40efda206cc52c783a74200503c1582\
             cd9833367d0a54d57d3c9e998f490ee69ca34c1ff9e939a75584c52d690a35d4",
            "counter 0"
        );
        // Its own assertion: the counter is in the state (a block
        // function that ignored it would pass neither pin, but this names the
        // property rather than leaving it to the vectors).
        assert_ne!(b0, b1, "the block counter must change the block");
    }

    #[test]
    fn order_is_ehat_desc_then_index_asc() {
        let ehat = [5u16, 9, 9, 1, 9];
        assert_eq!(sorted_order(&ehat), vec![1, 2, 4, 0, 3]);
    }

    /// **The order and the greedy pair are §7's on every input**: [`sorted_order`] against a comparison sort by
    /// (`ê` descending, index ascending), and [`top_two`] against the first two entries of the comparison sort on the
    /// raw logits, over the shapes where an order goes wrong: every value equal, all zero, one nonzero, the maximum
    /// everywhere, length 2, the two ends of the range, and random vectors with heavy ties.
    #[test]
    fn the_counting_order_and_the_greedy_scan_are_the_comparison_sort() {
        let by_sort = |e: &[u16]| {
            let mut idx: Vec<usize> = (0..e.len()).collect();
            idx.sort_by(|&a, &b| e[b].cmp(&e[a]).then(a.cmp(&b)));
            idx
        };
        let pair_by_sort = |l: &[i64]| {
            let mut idx: Vec<usize> = (0..l.len()).collect();
            idx.sort_by(|&a, &b| l[b].cmp(&l[a]).then(a.cmp(&b)));
            (idx[0], idx[1])
        };
        let mut cases: Vec<Vec<u16>> = vec![
            vec![7; 9],
            vec![0; 9],
            vec![0, 0, 0, 3, 0],
            vec![65535; 6],
            vec![0, 65535],
            vec![65535, 0],
            vec![1, 1],
            vec![65535, 0, 65535, 1, 0, 1, 65534],
        ];
        let mut st = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        for k in 0..1000 {
            let n = 2 + (next() % 300) as usize;
            // Few distinct values (heavy ties), or the whole range.
            let span = if k % 2 == 0 { 1 + next() % 5 } else { 1 << 16 };
            cases.push((0..n).map(|_| (next() % span) as u16).collect());
        }
        let mut fails = Vec::new();
        for (c, e) in cases.iter().enumerate() {
            if sorted_order(e) != by_sort(e) {
                fails.push(format!("case {c}: the order of {e:?}"));
            }
            for l in [e.iter().map(|&x| x as i64).collect::<Vec<i64>>(), e.iter().map(|&x| -(x as i64)).collect(), e.iter().map(|&x| if x % 2 == 0 { i64::MIN } else { i64::MAX }).collect()] {
                if top_two(&l) != pair_by_sort(&l) {
                    fails.push(format!("case {c}: the greedy pair of {l:?}: {:?} vs {:?}", top_two(&l), pair_by_sort(&l)));
                }
            }
        }
        assert!(fails.is_empty(), "{} failure(s), the first: {}", fails.len(), fails.iter().take(3).cloned().collect::<Vec<_>>().join("\n"));
    }

    #[test]
    fn kept_prefix_is_minimal_and_select_is_strict() {
        let ehat = [60000u16, 5000, 500, 35];
        let order = sorted_order(&ehat);
        let d: u64 = 65535;
        // p = 0.9: θ = rshr(58982 · 65535, 16) = 58981 → one entry suffices.
        let theta = rshr_i128(58982 * d as i128, 16) as u64;
        assert_eq!(theta, 58981);
        assert_eq!(kept_prefix(&ehat, &order, theta), (1, 60000));
        // p = 1: θ = D → every nonzero entry is needed.
        assert_eq!(kept_prefix(&ehat, &order, d), (4, d));
        // `select` on cumulative sums [10, 15, 16]: strictly greater.
        let e2 = [10u16, 5, 1];
        let o2 = sorted_order(&e2);
        assert_eq!(select(&e2, &o2, 3, 9), 0);
        assert_eq!(select(&e2, &o2, 3, 10), 1, "r == cum must NOT select the first");
        assert_eq!(select(&e2, &o2, 3, 14), 1);
        assert_eq!(select(&e2, &o2, 3, 15), 2);
    }

    #[test]
    fn params_encoding_and_validation() {
        assert_eq!(
            SamplerParams::from_f64(1.0, 0.9).unwrap(),
            SamplerParams { temp_q12: 4096, top_p_q16: 58982 }
        );
        assert_eq!(SamplerParams::from_f64(0.0, 1.0).unwrap(), SamplerParams::GREEDY);
        assert_eq!(SamplerParams::from_f64(0.7, 1.0).unwrap().temp_q12, 5851);
        // The request's τ × 4096 maps to the machine's inverse: τ = 1 → 4096, τ = 0.7 (2867 / 4096) → RNE(2^24 / 2867)
        // = 5852 (5851.8…), greedy at 0, the largest valid τ → 1 (never 0), one past it refused, a tie to even.
        assert_eq!(SamplerParams::from_request(4096, 65536).unwrap().temp_q12, 4096);
        assert_eq!(SamplerParams::from_request(2867, 65536).unwrap().temp_q12, 5852);
        assert!(SamplerParams::from_request(0, 65536).unwrap().is_greedy());
        assert_eq!(SamplerParams::from_request((1 << 25) - 1, 65536).unwrap().temp_q12, 1);
        assert!(SamplerParams::from_request(1 << 25, 65536).is_err(), "an inverse of 0 would read as greedy");
        assert_eq!(SamplerParams::from_request(1 << 25 >> 1, 65536).unwrap().temp_q12, 1, "2^24 / 2^24 = 1 exactly");
        assert_eq!(SamplerParams::from_request(3 << 23, 65536).unwrap().temp_q12, 1, "2^24 / (3 · 2^23) = 0.67 → 1");
        assert_eq!(SamplerParams::from_request(1, 65536).unwrap().temp_q12, 1 << 24, "the smallest τ");
        assert!(SamplerParams::from_request(4096, 0).is_err() && SamplerParams::from_request(4096, 65537).is_err());
        // A tie: 2^24 / t = q + 1/2 exactly needs 2 · 2^24 = (2q + 1) t; t = 2^25 / (2q + 1) with 2q + 1 = 2^k + … none
        // below 2^25 is an integer for odd 2q+1 > 1 (2^25 has no odd factor), so RNE(2^24 / t) has NO tie case.
        assert!(SamplerParams { temp_q12: 1, top_p_q16: 0 }.validate().is_err());
        assert!(SamplerParams { temp_q12: 1, top_p_q16: 65537 }.validate().is_err());
        assert!(SamplerParams::from_f64(1.0, 0.0).is_err());
        assert!(SamplerParams::from_f64(-1.0, 1.0).is_err());
    }

    /// splitmix64, exactly as `reference/sampler_vectors.py` `gen_ehat` specifies it (the generator of the full-vocabulary
    /// vectors, which store a seed instead of 163,840 numbers).
    fn gen_ehat(seed: u64, n: usize) -> Vec<u16> {
        let mut st = seed;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            out.push(if z & 7 == 0 { 0 } else { ((z >> 48) & 0xFFFF) as u16 });
        }
        out[(seed % n as u64) as usize] = 65535;
        out
    }

    /// Conformance family 1: every vector of `spec/sampler_vectors.txt`, made by
    /// an independent reference written from spec §7's text, is reproduced intermediate by intermediate (u, D, θ, the
    /// kept count, D', r, the token) by [`draw_u64`] and [`draw_from_numerators`], the functions `sample` calls.
    #[test]
    fn sampler_matches_the_independent_vectors() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../spec/sampler_vectors.txt");
        let text = std::fs::read_to_string(p).expect("spec/sampler_vectors.txt (reference/sampler_vectors.py)");
        let parse_e = |f: &str| -> Vec<u16> {
            if let Some(l) = f.strip_prefix("L:") {
                l.split(',').map(|x| x.parse().expect("u16")).collect()
            } else {
                let g: Vec<&str> = f.strip_prefix("G:").expect("L: or G:").split(':').collect();
                gen_ehat(g[0].parse().expect("seed"), g[1].parse().expect("n"))
            }
        };
        let (mut n_v, mut n_r, mut n_t, mut n_n) = (0usize, 0usize, 0usize, 0usize);
        let luts = crate::lut::Luts::from_spec();
        for (ln, line) in text.lines().enumerate().filter(|(_, l)| !l.starts_with('#') && !l.is_empty()) {
            let f: Vec<&str> = line.split(' ').collect();
            let (u, top_p, ehat, want) = match f[0] {
                // The temperature path: the request's integers and the Q9.6 logits to the token, through
                // `from_request`, `compute_sampled_numerators` (the scaling and the softmax `sample` draws from) and
                // `sample`.
                "T" => {
                    let sigma: [u8; 32] = core::array::from_fn(|i| u8::from_str_radix(&f[1][2 * i..2 * i + 2], 16).unwrap());
                    let (t, tq, top_p): (u64, u64, u64) = (f[2].parse().unwrap(), f[3].parse().unwrap(), f[4].parse().unwrap());
                    let logits: Vec<i64> = f[5].strip_prefix("L:").expect("L:").split(',').map(|x| x.parse().unwrap()).collect();
                    let params = SamplerParams::from_request(tq, top_p).unwrap_or_else(|e| panic!("line {}: refused: {e}", ln + 1));
                    assert_eq!(params.temp_q12.to_string(), f[6], "line {}: t_inv", ln + 1);
                    if f[7] == "-" {
                        assert!(params.is_greedy(), "line {}: the premise: greedy", ln + 1);
                    } else {
                        // The machine's own function `sample` draws from (a restated scaling would let a defect in
                        // the machine's scaling move only tokens, and none of these).
                        let ehat = compute_sampled_numerators(&logits, &params, &luts, &mut Sites::new());
                        assert_eq!(f[7], format!("L:{}", ehat.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(",")), "line {}: ê", ln + 1);
                    }
                    let draw = sample(&logits, &params, &sigma, t, &luts, &mut Sites::new()).expect("a vector's pass is below 2^32");
                    assert_eq!(draw.token.to_string(), f[8], "line {}: the token", ln + 1);
                    n_t += 1;
                    continue;
                }
                "N" => {
                    let tq: u64 = f[1].parse().unwrap();
                    assert!(SamplerParams::from_request(tq, 65536).is_err(), "line {}: temperature_q12 {tq} must be refused", ln + 1);
                    n_n += 1;
                    continue;
                }
                "V" => {
                    let sigma: [u8; 32] = core::array::from_fn(|i| u8::from_str_radix(&f[1][2 * i..2 * i + 2], 16).unwrap());
                    let t: u64 = f[2].parse().unwrap();
                    let u = draw_u64(&sigma, t).expect("a vector's pass is below 2^32");
                    assert_eq!(u.to_string(), f[5], "line {}: u", ln + 1);
                    n_v += 1;
                    (u, f[3].parse::<u64>().unwrap(), parse_e(f[4]), &f[6..])
                }
                "R" => {
                    n_r += 1;
                    (f[1].parse::<u64>().unwrap(), f[2].parse::<u64>().unwrap(), parse_e(f[3]), &f[4..])
                }
                other => panic!("line {}: unknown record {other}", ln + 1),
            };
            let s = draw_from_numerators(&ehat, u32::try_from(top_p).expect("top_p_q16"), u);
            let got = [s.d, s.theta, s.kept as u64, s.d_kept, s.r, s.token as u64].map(|x| x.to_string());
            assert_eq!(got.as_slice(), want, "line {}: D theta kept D' r token", ln + 1);
        }
        assert!(n_v >= 600 && n_r >= 100, "the vector file is short: {n_v} V and {n_r} R records");
        assert!(n_t >= 300 && n_n >= 3, "the temperature path is short: {n_t} T and {n_n} N records");
    }
}
