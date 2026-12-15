//! Fixed-point integer primitives of K3-Q (spec §2, "Integer primitives").
//!
//! Every routine here implements RNE (round-half-even), the only rounding
//! mode in K3-Q. Negative values never use arithmetic-shift semantics where
//! rounding matters (spec §2, last bullet): `rshr` is defined via RNE of the
//! real quotient `x / 2^s`, not via `>>`.

/// Round-half-even right shift: `rshr(x, s) = RNE(x / 2^s)` (spec §2,
/// "Right-shift-round" — banker's rounding on the shifted-out bits).
///
/// `s = 0` is the identity. Correct for negative `x` by definition on the
/// real quotient; e.g. `rshr(-3, 1) = RNE(-1.5) = -2`, `rshr(-1, 1) = 0`.
pub fn rshr(x: i64, s: u32) -> i64 {
    // |RNE(x / 2^s)| <= |x| for all s, so the i64 cast never truncates.
    rshr_i128(x as i128, s) as i64
}

/// [`rshr`] for 128-bit operands (spec §2). Used by [`mulh_rne`] and by the
/// expert cross-block alignment path (spec §4.4).
pub(crate) fn rshr_i128(x: i128, s: u32) -> i128 {
    if s == 0 {
        return x;
    }
    if s >= 128 {
        // |x| <= 2^127 <= 2^(s-1): |x / 2^s| <= 1/2. The only exact tie is
        // x = i128::MIN with s = 128, RNE(-1/2) = 0 (ties to even). So 0.
        return 0;
    }
    // Two's-complement `>>` is floor division by 2^s, which makes the
    // remainder canonical (in [0, 2^s)) for both signs; RNE then picks
    // between q and q+1. `q << s` cannot overflow: it equals x - r.
    let q = x >> s;
    let r = x - (q << s);
    let half = 1i128 << (s - 1);
    if r > half || (r == half && (q & 1) == 1) {
        q + 1
    } else {
        q
    }
}

/// Saturating clamp to int16: `sat_16(x)` per spec §2 ("Saturation").
/// Every saturating store site is enumerated in spec §10.
pub fn sat16(x: i64) -> i16 {
    x.clamp(i16::MIN as i64, i16::MAX as i64) as i16
}

/// Saturating clamp to int32: `sat_32(x)` per spec §2 ("Saturation").
pub(crate) fn sat32(x: i64) -> i32 {
    x.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// Exact rational rounding: `divRNE(n, d, k) = RNE(n * 2^k / d)` (spec §2,
/// "Exact division"). Used for softmax normalization, MoE renorm, L2-norm,
/// RMSNorm (spec §6.2, §6.3, §6.6).
///
/// Requires `d > 0`, `n * 2^k` representable in i128, and a result that fits
/// i64 — all panics, since a violation is a broken §11 bound, not a value.
pub(crate) fn div_rne(n: i128, d: i128, k: u32) -> i64 {
    assert!(d > 0, "div_rne: d must be positive");
    assert!(k < 128, "div_rne: shift out of range");
    let num = n << k;
    assert!(num >> k == n, "div_rne: n*2^k overflows i128 (spec §11 bound violated)");
    // Floor division with canonical remainder r in [0, d) for both signs.
    let q = num.div_euclid(d);
    let r = num.rem_euclid(d);
    // Round up iff r > d/2; tie (2r == d) goes to even q. Comparing r against
    // d - r avoids overflow of 2r for large d.
    let rounded = if r > d - r || (r == d - r && (q & 1) == 1) {
        q + 1
    } else {
        q
    };
    i64::try_from(rounded).expect("div_rne: result exceeds i64 (spec §11 bound violated)")
}

/// **RNE(n·2^k / d), a signed k and a signed 64-bit result** (spec §2's rounding). Zero is zero at ANY shift. For a
/// negative k the scaled denominator `d·2^(−k)` may leave 128 bits: at
/// `≥ 2^128` the magnitude is at most ½ and the tie rounds to zero; below that the unsigned quotient/remainder are
/// exact, and a denominator above `2^127 − 1` can still round to ±1. For a positive k the numerator is NOT
/// materialized: the quotient and remainder are doubled once per remaining bit, the quotient is checked against the
/// result limit before it can wrap, and the result is rounded ONCE (ties to even). An unrepresentable result is the
/// established spec §11 bound failure.
pub(crate) fn div_rne_shift(n: i128, d: i128, k: i32) -> i64 {
    assert!(d > 0, "div_rne_shift: d must be positive");
    if n == 0 {
        return 0;
    }
    let neg = n < 0;
    let n_abs = n.unsigned_abs();
    let d = d as u128;
    let limit: u128 = if neg { 1u128 << 63 } else { (1u128 << 63) - 1 };
    let (mut q, mut r, extra, den) = if k >= 0 {
        (n_abs / d, n_abs % d, k as u64, d)
    } else {
        // `unsigned_abs`: i32::MIN's negation leaves the type.
        let h = k.unsigned_abs() as u64;
        if h >= 128 {
            return 0; // d·2^h ≥ 2^128: the magnitude is below ½ (the exact tie is zero)
        }
        // The scaled denominator with a VALUE witness: `checked_shl` alone checks only the shift count.
        let den = match d.checked_shl(h as u32) {
            Some(x) if x >> h as u32 == d => x,
            _ => return 0,
        };
        (n_abs / den, n_abs % den, 0, den)
    };
    if q > limit {
        panic!("div_rne_shift: result exceeds i64 (spec §11 bound)");
    }
    for _ in 0..extra {
        q = q.checked_mul(2).expect("div_rne_shift: result exceeds i64 (spec §11 bound)");
        r = r.checked_mul(2).expect("div_rne_shift: remainder leaves u128");
        if r >= den {
            r -= den;
            q += 1;
        }
        if q > limit {
            panic!("div_rne_shift: result exceeds i64 (spec §11 bound)");
        }
    }
    // ONE rounding of the exact remainder (2r against the denominator, the tie to even).
    let up = r > den - r || (r == den - r && (q & 1) == 1);
    let q = if up { q + 1 } else { q };
    if q > limit {
        panic!("div_rne_shift: result exceeds i64 (spec §11 bound)");
    }
    if neg {
        if q == 1u128 << 63 {
            i64::MIN
        } else {
            -(q as i64)
        }
    } else {
        q as i64
    }
}


/// Exact integer square root: `isqrt(v) = floor(sqrt(v))` (spec §2,
/// "Integer sqrt"), verified by the witness property `r^2 <= v < (r+1)^2`.
pub fn isqrt_u128(v: u128) -> u128 {
    let r = if v < 2 {
        v
    } else {
        // Initial guess strictly above sqrt(v): v < 2^bits so
        // sqrt(v) < 2^ceil(bits/2) <= 1 << ((bits + 1) / 2).
        let bits = 128 - v.leading_zeros();
        let mut r: u128 = 1u128 << (bits + 1).div_ceil(2);
        // Integer Newton iteration; starting >= sqrt(v) it decreases
        // monotonically to floor(sqrt(v)), detected when y >= r.
        loop {
            let y = (r + v / r) >> 1;
            if y >= r {
                break;
            }
            r = y;
        }
        r
    };
    // Witness check (spec §2): r^2 <= v < (r+1)^2, phrased without overflow.
    assert!(r * r <= v && v - r * r <= 2 * r, "isqrt_u128: witness violated");
    r
}

/// Multiply-high with RNE rescale: `mulh_rne(x, m, s) = RNE(x * m / 2^s)`
/// (spec §2: every grid change by a non-power-of-two factor is a `mulh`; a power-of-two change uses `rshr`, i.e.
/// `m = 1`).
///
/// The product is exact in i128; the result must fit i64 (panics otherwise —
/// a violated §11 bound).
pub fn mulh_rne(x: i64, m: i64, s: u32) -> i64 {
    let p = (x as i128) * (m as i128);
    i64::try_from(rshr_i128(p, s)).expect("mulh_rne: result exceeds i64 (spec §11 bound violated)")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic 64-bit LCG (Knuth MMIX constants) — no rand crate.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
    }

    /// Independent sign-magnitude reference for RNE(x / 2^s). Valid because
    /// RNE is symmetric around zero (ties go to even |q|, and negation
    /// preserves parity).
    fn rshr_ref(x: i128, s: u32) -> i128 {
        if s == 0 {
            return x;
        }
        if s >= 128 {
            return 0;
        }
        let neg = x < 0;
        let mag = x.unsigned_abs();
        let q = mag >> s;
        let r = mag - (q << s);
        let half = 1u128 << (s - 1);
        let q = if r > half || (r == half && (q & 1) == 1) {
            q + 1
        } else {
            q
        };
        let signed = q as i128;
        if neg {
            -signed
        } else {
            signed
        }
    }

    /// Independent sign-magnitude reference for RNE(n * 2^k / d).
    fn div_rne_ref(n: i128, d: u128, k: u32) -> i128 {
        let neg = n < 0;
        let mag = n.unsigned_abs() << k;
        let q = mag / d;
        let r = mag % d;
        let q = if 2 * r > d || (2 * r == d && (q & 1) == 1) {
            q + 1
        } else {
            q
        };
        let signed = q as i128;
        if neg {
            -signed
        } else {
            signed
        }
    }

    /// **The signed-shift helper's full contract** — zero at ANY shift (including `i32::MAX`), the
    /// `i32::MIN` magnitude, both half ties and both signs, the `(1, 2^100, 128) = 2^28` case the fast division cannot
    /// materialize, `i64::MIN`, an invalid denominator and an unrepresentable result.
    #[test]
    fn div_rne_shift_is_the_math_contract_at_every_boundary() {
        for k in [0i32, 128, i32::MAX, i32::MIN, -128, -i32::MAX] {
            assert_eq!(div_rne_shift(0, 5, k), 0, "n = 0 at k = {k}");
        }
        assert_eq!(div_rne_shift(1, 1i128 << 100, 128), 1i64 << 28, "1·2^128 / 2^100");
        assert_eq!(div_rne_shift(1, 1, i32::MIN), 0, "i32::MIN's magnitude: the denominator ≥ 2^128");
        assert_eq!(div_rne_shift(-1, 1, i32::MIN), 0);
        assert_eq!(div_rne_shift(1, 2, 0), 0, "the +1/2 tie -> 0 (even)");
        assert_eq!(div_rne_shift(-1, 2, 0), 0, "the −1/2 tie -> 0 (even)");
        assert_eq!(div_rne_shift(1, 2, 1), 1);
        assert_eq!(div_rne_shift(-1, 2, 1), -1);
        assert_eq!(div_rne_shift(3, 2, 0), 2, "1.5 -> 2 (even)");
        assert_eq!(div_rne_shift(-3, 2, 0), -2);
        assert_eq!(div_rne_shift(-(1i128 << 63), 1, 0), i64::MIN);
        assert!(std::panic::catch_unwind(|| div_rne_shift(1i128 << 63, 1, 0)).is_err(), "the positive 2^63 does not fit");
        assert!(std::panic::catch_unwind(|| div_rne_shift(1, 0, 0)).is_err(), "a zero denominator is refused");
        assert!(std::panic::catch_unwind(|| div_rne_shift(1, 1, i32::MAX)).is_err(), "past i64: the §11 bound failure");
    }

    /// **A negative k is the exact rounded division, even where the scaled denominator leaves the
    /// temporary type.** The AttnRes score at `e_w = −148` (`k = −128`) is 0, not a checked panic or the release 1023;
    /// the positive k delegates; the half boundary (a tie to even 0) and both signs.
    #[test]
    fn div_rne_shift_matches_the_reference_at_any_signed_k() {
        for &(n, d, k) in &[(65536i128, 1i128, -128), (-65536, 1, -128), (65536, 1 << 40, -128), (-65536, 1, -127)] {
            assert_eq!(div_rne_shift(n, d, k), 0, "n {n} d {d} k {k}: below half the denominator");
        }
        for &(n, d, k) in &[(5i128, 3i128, 0), (5, 3, 1), (-5, 3, 2)] {
            assert_eq!(div_rne_shift(n, d, k), div_rne(n, d, k as u32), "n {n} d {d} k {k}: positive k");
        }
        // A scaled denominator past i128::MAX: ±1 just inside, 0 at the half tie (to even) and below.
        assert_eq!(div_rne_shift(-(i128::MAX), 1, -127), -1);
        assert_eq!(div_rne_shift(i128::MAX, 1, -127), 1);
        assert_eq!(div_rne_shift(-(1i128 << 126), 1, -127), 0, "the tie at -1/2: 0 (even)");
        assert_eq!(div_rne_shift(1i128 << 126, 1, -127), 0, "the tie at 1/2: 0 (even)");
        // A denominator inside the type: -3/4 -> -1, 3/4 -> 1.
        assert_eq!(div_rne_shift(-3, 2, -1), -1);
        assert_eq!(div_rne_shift(3, 2, -1), 1);
        // A scaled denominator past u128 (the shift's high bits leave the type; `checked_shl` accepts the count and
        // wraps): 3/(2^128 + 4) -> 0, and at h = 127 d = 61,440,366 (an RMS
        // denominator at e_w = −147) -> 0, never a division by zero.
        assert_eq!(div_rne_shift(3, (1i128 << 126) + 1, -2), 0, "3/(2^128+4)");
        assert_eq!(div_rne_shift(60_000 * 16384, 61_440_366, -127), 0, "the −147 denominator");
        assert_eq!(div_rne_shift(-(60_000 * 16384), 61_440_366, -127), 0);
    }

    #[test]
    fn rshr_identity_s0() {
        for &x in &[0i64, 1, -1, 42, -42, i64::MAX, i64::MIN] {
            assert_eq!(rshr(x, 0), x);
        }
        assert_eq!(rshr_i128(i128::MIN, 0), i128::MIN);
        assert_eq!(rshr_i128(i128::MAX, 0), i128::MAX);
    }

    #[test]
    fn rshr_exact_ties_half_even() {
        // Positive ties, both directions of even.
        assert_eq!(rshr(1, 1), 0); // 0.5 -> 0 (even)
        assert_eq!(rshr(3, 1), 2); // 1.5 -> 2 (even)
        assert_eq!(rshr(5, 1), 2); // 2.5 -> 2
        assert_eq!(rshr(7, 1), 4); // 3.5 -> 4
        assert_eq!(rshr(6, 2), 2); // 1.5 -> 2
        assert_eq!(rshr(10, 2), 2); // 2.5 -> 2
        // Negative ties: RNE on the real quotient, NOT arithmetic shift.
        assert_eq!(rshr(-1, 1), 0); // -0.5 -> 0   (>> would give -1)
        assert_eq!(rshr(-3, 1), -2); // -1.5 -> -2
        assert_eq!(rshr(-5, 1), -2); // -2.5 -> -2 (>> would give -3)
        assert_eq!(rshr(-7, 1), -4); // -3.5 -> -4
        assert_eq!(rshr(-10, 2), -2); // -2.5 -> -2
    }

    #[test]
    fn rshr_non_ties_negative() {
        assert_eq!(rshr(-9, 2), -2); // -2.25 -> -2 (>> gives -3)
        assert_eq!(rshr(-11, 2), -3); // -2.75 -> -3
        assert_eq!(rshr(-4097, 12), -1); // just past -1 tie region
        assert_eq!(rshr(-2047, 12), 0); // -0.4998 -> 0
    }

    #[test]
    fn rshr_large_magnitudes_and_shifts() {
        // i64::MAX / 2 = 2^62 - 0.5, tie -> even 2^62.
        assert_eq!(rshr(i64::MAX, 1), 1i64 << 62);
        assert_eq!(rshr(i64::MIN, 1), -(1i64 << 62));
        assert_eq!(rshr(i64::MIN, 63), -1); // exact
        assert_eq!(rshr(i64::MIN, 64), 0); // RNE(-0.5) -> 0
        assert_eq!(rshr(i64::MAX, 64), 0); // just under 0.5
        assert_eq!(rshr(1, 64), 0);
        assert_eq!(rshr(i64::MAX, 200), 0);
        assert_eq!(rshr_i128(i128::MIN, 127), -1);
        assert_eq!(rshr_i128(i128::MIN, 128), 0); // RNE(-0.5) tie -> 0
        assert_eq!(rshr_i128(i128::MAX, 128), 0);
        assert_eq!(rshr_i128(i128::MAX, 1), 1i128 << 126); // tie -> even
        assert_eq!(rshr_i128(3i128 << 100, 101), 2); // 1.5 -> 2
    }

    #[test]
    fn sat_clamps() {
        assert_eq!(sat16(40000), i16::MAX);
        assert_eq!(sat16(-40000), i16::MIN);
        assert_eq!(sat16(32767), 32767);
        assert_eq!(sat16(-32768), -32768);
        assert_eq!(sat16(0), 0);
        assert_eq!(sat32(i64::MAX), i32::MAX);
        assert_eq!(sat32(i64::MIN), i32::MIN);
        assert_eq!(sat32(-5), -5);
    }

    #[test]
    fn div_rne_basics_and_ties() {
        assert_eq!(div_rne(1, 3, 16), 21845); // 65536/3 = 21845.33
        assert_eq!(div_rne(-1, 3, 16), -21845);
        assert_eq!(div_rne(2, 3, 16), 43691); // 43690.67 rounds up
        assert_eq!(div_rne(1, 2, 1), 1); // exact
        assert_eq!(div_rne(1, 4, 1), 0); // 0.5 tie -> 0
        assert_eq!(div_rne(3, 4, 1), 2); // 1.5 tie -> 2
        assert_eq!(div_rne(-3, 4, 1), -2); // -1.5 tie -> -2
        assert_eq!(div_rne(5, 2, 0), 2); // 2.5 tie -> 2
        assert_eq!(div_rne(7, 2, 0), 4); // 3.5 tie -> 4
        assert_eq!(div_rne(-5, 2, 0), -2);
        assert_eq!(div_rne(-7, 2, 0), -4);
        assert_eq!(div_rne(0, 12345, 30), 0);
        // Large d (2r would overflow naive i64 doubling — exercises d - r form).
        let d = (1i128 << 126) + 1;
        assert_eq!(div_rne(1, d, 125), 0); // just under 0.5
        assert_eq!(div_rne(3, d, 125), 1); // ~1.5 minus epsilon... 3*2^125/d < 1.5, rounds to 1
    }

    #[test]
    #[should_panic(expected = "d must be positive")]
    fn div_rne_rejects_nonpositive_d() {
        div_rne(1, 0, 0);
    }

    #[test]
    fn isqrt_exact() {
        assert_eq!(isqrt_u128(0), 0);
        assert_eq!(isqrt_u128(1), 1);
        assert_eq!(isqrt_u128(2), 1);
        assert_eq!(isqrt_u128(3), 1);
        assert_eq!(isqrt_u128(4), 2);
        assert_eq!(isqrt_u128(15), 3);
        assert_eq!(isqrt_u128(16), 4);
        assert_eq!(isqrt_u128(1 << 126), 1 << 63);
        assert_eq!(isqrt_u128((1 << 126) - 1), (1 << 63) - 1);
        assert_eq!(isqrt_u128(u128::MAX), (1 << 64) - 1);
        let r = 0xDEAD_BEEF_CAFE_u128;
        assert_eq!(isqrt_u128(r * r), r);
        assert_eq!(isqrt_u128(r * r - 1), r - 1);
        assert_eq!(isqrt_u128(r * r + 1), r);
    }

    #[test]
    fn mulh_rne_basics() {
        assert_eq!(mulh_rne(3, 5, 2), 4); // 3.75 -> 4
        assert_eq!(mulh_rne(-3, 5, 2), -4);
        assert_eq!(mulh_rne(5, 2, 2), 2); // 2.5 tie -> 2
        assert_eq!(mulh_rne(3, 2, 2), 2); // 1.5 tie -> 2
        assert_eq!(mulh_rne(-5, 2, 2), -2);
        assert_eq!(mulh_rne(7, 3, 0), 21); // s=0 exact product
        // Full-width product through i128: (2^63-1)^2 / 2^63 = 2^63 - 2 + 2^-63.
        assert_eq!(mulh_rne(i64::MAX, i64::MAX, 63), i64::MAX - 1);
    }

    #[test]
    fn rshr_cross_check_10k() {
        let mut lcg = Lcg(0x1234_5678_9abc_def0);
        for i in 0..10_000u32 {
            let x = lcg.next() as i64;
            let s = (lcg.next() % 70) as u32;
            assert_eq!(rshr(x, s), rshr_ref(x as i128, s) as i64, "x={x} s={s} i={i}");
            // Also drive rshr_i128 with 126-bit operands.
            let hi = lcg.next() as i64 as i128;
            let x2 = (hi << 62) ^ (lcg.next() as i128 & ((1 << 62) - 1));
            let s2 = (lcg.next() % 140) as u32;
            assert_eq!(rshr_i128(x2, s2), rshr_ref(x2, s2), "x2={x2} s2={s2} i={i}");
        }
        // Deliberate tie-dense sweep: all x in [-4096, 4096], s in 1..=13.
        for x in -4096i64..=4096 {
            for s in 1..=13u32 {
                assert_eq!(rshr(x, s), rshr_ref(x as i128, s) as i64, "x={x} s={s}");
            }
        }
    }

    #[test]
    fn div_rne_cross_check_10k() {
        let mut lcg = Lcg(0xfeed_face_dead_beef);
        for i in 0..10_000u32 {
            // 48-bit n, k <= 12, 40-bit d: |result| <= 2^60, fits i64.
            let n = ((lcg.next() as i64) >> 16) as i128;
            let k = (lcg.next() % 13) as u32;
            let d = ((lcg.next() % ((1u64 << 40) - 1)) + 1) as i128;
            assert_eq!(
                div_rne(n, d, k) as i128,
                div_rne_ref(n, d as u128, k),
                "n={n} d={d} k={k} i={i}"
            );
        }
        // Tie-dense small sweep.
        for n in -300i128..=300 {
            for d in 1i128..=24 {
                for k in 0..=6u32 {
                    assert_eq!(
                        div_rne(n, d, k) as i128,
                        div_rne_ref(n, d as u128, k),
                        "n={n} d={d} k={k}"
                    );
                }
            }
        }
    }

    #[test]
    fn isqrt_cross_check_random() {
        let mut lcg = Lcg(0x0123_4567_89ab_cdef);
        for _ in 0..10_000u32 {
            let v = ((lcg.next() as u128) << 64) | lcg.next() as u128;
            let r = isqrt_u128(v);
            // isqrt_u128 already asserts the witness; independently re-check.
            assert!(r * r <= v);
            assert!(v - r * r <= 2 * r);
        }
    }

    #[test]
    fn mulh_rne_cross_check() {
        let mut lcg = Lcg(0x5555_aaaa_5555_aaaa);
        for _ in 0..10_000u32 {
            let x = (lcg.next() as i64) >> 34; // 30-bit: product fits i64 for any s
            let m = (lcg.next() as i64) >> 34;
            let s = (lcg.next() % 40) as u32;
            let p = (x as i128) * (m as i128);
            assert_eq!(mulh_rne(x, m, s) as i128, rshr_ref(p, s));
        }
    }
}
