//! Exact bf16 utilities, implemented with integer/bit operations only.
//!
//! A finite bf16 value is represented exactly as a *dyadic rational*
//! `sign * sig * 2^exp` with an integer significand. All §3.2 arithmetic
//! (ceil-log2 of magnitudes, RNE division by a power of two) is done on that
//! representation — no float rounding anywhere.

use std::cmp::Ordering;

/// Exact dyadic rational `sign * sig * 2^exp`. `sig == 0` means the value is
/// zero (`sign` is then meaningless but kept as +1 by constructors).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Dyadic {
    /// -1 or +1.
    pub sign: i8,
    /// Integer significand (unsigned). 0 encodes the value zero.
    pub sig: u128,
    /// Power-of-two exponent; value = sign * sig * 2^exp.
    pub exp: i32,
}

impl Dyadic {
    pub const ZERO: Dyadic = Dyadic { sign: 1, sig: 0, exp: 0 };

    pub fn is_zero(&self) -> bool {
        self.sig == 0
    }

    /// Exact product of two dyadics (significands multiply, exponents add).
    /// Caller must ensure `sig` products fit u128 (bf16 sigs are <= 255, so
    /// any product of two bf16 dyadics trivially fits).
    pub fn mul(&self, other: &Dyadic) -> Dyadic {
        if self.sig == 0 || other.sig == 0 {
            return Dyadic::ZERO;
        }
        Dyadic {
            sign: self.sign * other.sign,
            sig: self.sig.checked_mul(other.sig).expect("dyadic sig overflow"),
            exp: self.exp + other.exp,
        }
    }

}

/// f32 (given as raw bits) -> bf16 with round-to-nearest-even, pure bit ops.
/// NaN payloads are quieted; infinities map to bf16 infinities; overflow to
/// infinity per RNE (cannot occur: every finite f32 rounds to a finite or
/// infinite bf16 deterministically).
pub(crate) fn f32_to_bf16(bits: u32) -> u16 {
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        // NaN: truncate payload, force quiet bit.
        return ((bits >> 16) as u16) | 0x0040;
    }
    let round_bit = (bits >> 16) & 1;
    // Add 0x7fff + lsb: classic RNE increment; carries propagate into the
    // exponent correctly (including overflow to infinity).
    (((bits as u64 + 0x7fff + round_bit as u64) >> 16) & 0xffff) as u16
}

/// f16 (IEEE binary16) raw bits -> f32 raw bits, exact (binary16 embeds in
/// binary32). Only used for non-canonical f16 checkpoints (§3.3).
pub(crate) fn f16_to_f32_bits(h: u16) -> u32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    if exp == 0x1f {
        // Inf / NaN.
        return sign | 0x7f80_0000 | (man << 13);
    }
    if exp == 0 {
        if man == 0 {
            return sign; // +-0
        }
        // Subnormal: value = man * 2^-24. Shift the leading bit to position
        // 10 (the implicit-one slot), which the mask then drops.
        let shift = man.leading_zeros() - 21; // 10 - (leading bit position)
        let man_n = (man << shift) & 0x3ff;
        let exp_n = 113 - shift; // 127 - 14 - shift
        return sign | (exp_n << 23) | (man_n << 13);
    }
    sign | ((exp + 127 - 15) << 23) | (man << 13)
}

/// Exact dyadic decomposition of a finite bf16. Errors on Inf/NaN.
pub(crate) fn bf16_to_dyadic(w: u16) -> crate::Result<Dyadic> {
    let sign: i8 = if w & 0x8000 != 0 { -1 } else { 1 };
    let e = ((w >> 7) & 0xff) as i32;
    let m = (w & 0x7f) as u128;
    if e == 0xff {
        return Err(format!("non-finite bf16 word 0x{w:04x} in weight tensor"));
    }
    if e == 0 {
        if m == 0 {
            return Ok(Dyadic::ZERO);
        }
        // Subnormal: m * 2^(1-127-7).
        return Ok(Dyadic { sign, sig: m, exp: -133 });
    }
    // Normal: (128+m) * 2^(e-127-7).
    Ok(Dyadic { sign, sig: m | 0x80, exp: e - 134 })
}

/// ceil(log2(|d|)) for a nonzero dyadic, exact. For `d = sig * 2^exp`:
/// `exp + ceil(log2(sig))`, where ceil(log2(sig)) is bitlen(sig) unless sig
/// is a power of two (then bitlen - 1).
pub(crate) fn ceil_log2_abs(d: &Dyadic) -> crate::Result<i32> {
    if d.sig == 0 {
        return Err("ceil_log2_abs of zero".into());
    }
    let bl = 128 - d.sig.leading_zeros() as i32;
    Ok(if d.sig.is_power_of_two() { d.exp + bl - 1 } else { d.exp + bl })
}

/// RNE(d / 2^e) computed exactly on the dyadic representation.
/// Result magnitude must fit i64 (callers guarantee small bounds).
pub(crate) fn rne_div_pow2(d: &Dyadic, e: i32) -> i64 {
    if d.sig == 0 {
        return 0;
    }
    let sh = d.exp - e;
    let mag: u128 = if sh >= 0 {
        assert!(sh <= 100, "rne_div_pow2 left-shift out of proven range");
        d.sig << sh
    } else {
        let s = (-sh) as u32;
        if s >= 128 {
            // Quotient < 2^-... : |d|/2^e <= sig*2^-128 < 1/2 (sig < 2^127),
            // rounds to 0.
            0
        } else {
            let q = d.sig >> s;
            let rem = d.sig & ((1u128 << s) - 1);
            let half = 1u128 << (s - 1);
            q + u128::from(rem > half || (rem == half && (q & 1) == 1))
        }
    };
    assert!(mag <= i64::MAX as u128, "rne_div_pow2 result exceeds i64");
    d.sign as i64 * mag as i64
}

/// sat_16 per spec §2.
pub fn sat16(x: i64) -> i16 {
    x.clamp(i16::MIN as i64, i16::MAX as i64) as i16
}

/// Compare `sig * 2^e` (sig > 0 unless zero) against the nonnegative integer
/// `c`, exactly.
pub(crate) fn cmp_sig_pow2_vs_int(sig: u128, e: i32, c: u128) -> Ordering {
    if sig == 0 {
        return 0u128.cmp(&c);
    }
    if e >= 0 {
        if e > 120 {
            return Ordering::Greater; // sig >= 1, c is small in all call sites
        }
        (sig.checked_shl(e as u32).expect("cmp shift overflow")).cmp(&c)
    } else {
        let s = (-e) as u32;
        if s > 120 {
            return if c == 0 { Ordering::Greater } else { Ordering::Less };
        }
        sig.cmp(&c.checked_shl(s).expect("cmp shift overflow"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_of(v: f32) -> u16 {
        f32_to_bf16(v.to_bits())
    }

    #[test]
    fn f32_to_bf16_rne_cases() {
        assert_eq!(bf16_of(1.0), 0x3f80);
        assert_eq!(bf16_of(-1.0), 0xbf80);
        assert_eq!(bf16_of(0.0), 0x0000);
        // 1.0 + 2^-8 is exactly halfway between bf16 1.0 (even) and 1.0078125:
        // RNE keeps 1.0.
        assert_eq!(f32_to_bf16(0x3f80_8000), 0x3f80);
        // 1.0078125 + 2^-8: halfway with odd low bit -> rounds up.
        assert_eq!(f32_to_bf16(0x3f81_8000), 0x3f82);
        // Just above halfway rounds up.
        assert_eq!(f32_to_bf16(0x3f80_8001), 0x3f81);
    }

    #[test]
    fn dyadic_roundtrip_and_ceil_log2() {
        // 1.0 = 128 * 2^-7.
        let d = bf16_to_dyadic(0x3f80).unwrap();
        assert_eq!((d.sign, d.sig, d.exp), (1, 128, -7));
        assert_eq!(ceil_log2_abs(&d).unwrap(), 0);
        // 1.5: ceil(log2 1.5) = 1.
        let d = bf16_to_dyadic(bf16_of(1.5)).unwrap();
        assert_eq!(ceil_log2_abs(&d).unwrap(), 1);
        // 0.75: ceil = 0; 0.5: ceil = -1.
        assert_eq!(ceil_log2_abs(&bf16_to_dyadic(bf16_of(0.75)).unwrap()).unwrap(), 0);
        assert_eq!(ceil_log2_abs(&bf16_to_dyadic(bf16_of(0.5)).unwrap()).unwrap(), -1);
        // Smallest subnormal: 2^-133.
        let d = bf16_to_dyadic(0x0001).unwrap();
        assert_eq!((d.sig, d.exp), (1, -133));
        assert_eq!(ceil_log2_abs(&d).unwrap(), -133);
    }

    #[test]
    fn rne_div_pow2_ties() {
        // 3 * 2^0 / 2^1 = 1.5 -> 2 (even).
        assert_eq!(rne_div_pow2(&Dyadic { sign: 1, sig: 3, exp: 0 }, 1), 2);
        // 5 / 2 = 2.5 -> 2 (even).
        assert_eq!(rne_div_pow2(&Dyadic { sign: 1, sig: 5, exp: 0 }, 1), 2);
        // -5 / 2 -> -2.
        assert_eq!(rne_div_pow2(&Dyadic { sign: -1, sig: 5, exp: 0 }, 1), -2);
        // 7 / 4 = 1.75 -> 2.
        assert_eq!(rne_div_pow2(&Dyadic { sign: 1, sig: 7, exp: 0 }, 2), 2);
        // 1 / 4 = 0.25 -> 0.
        assert_eq!(rne_div_pow2(&Dyadic { sign: 1, sig: 1, exp: 0 }, 2), 0);
        // Exact left shift.
        assert_eq!(rne_div_pow2(&Dyadic { sign: 1, sig: 3, exp: 4 }, 2), 12);
    }

    #[test]
    fn f16_widening_exact() {
        assert_eq!(f16_to_f32_bits(0x3c00), 0x3f80_0000); // 1.0
        assert_eq!(f16_to_f32_bits(0xc000), 0xc000_0000); // -2.0
        assert_eq!(f16_to_f32_bits(0x0001), f32::to_bits(5.960464477539063e-8)); // min subnormal
        assert_eq!(f16_to_f32_bits(0x0000), 0);
    }
}
