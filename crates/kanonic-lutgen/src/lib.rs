//! K3-Q's normative nonlinearity tables (spec §5) and the per-head `exp(A_log)` table (spec §3.4), computed exactly.
//!
//! Every entry is a transcendental function of a dyadic or rational input, rounded once (RNE) to an integer grid. Here
//! each value is computed in unsigned fixed point with [`P`] fractional bits, from series whose truncation and
//! rounding errors are far below `2^-(P-64)`. Every rounding is then CHECKED to be unambiguous: the computed value
//! must lie farther than `2^-MARGIN_BITS` (output units) from the rounding boundary, or the generator panics by name.
//! At a nonzero rational input these functions are irrational, so a true tie cannot occur. The exact points at
//! `x = 0` (1/2, 0, 1) are exact in the fixed point too.
//!
//! No floating point is used for any value. `f64` appears only to CHOOSE the argument-reduction integer `k` in
//! [`exp_rational`], where any choice is correct and a good one only keeps the series short.

use std::cmp::Ordering;

/// Fractional bits of the fixed point.
pub const P: u32 = 320;
/// A rounding is accepted only if the value is farther than `2^-MARGIN_BITS` (in output units) from the boundary.
pub(crate) const MARGIN_BITS: u32 = 128;

// ---------------------------------------------------------------- a minimal unsigned big integer
/// Little-endian `u64` limbs, normalized (no high zero limbs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Big(Vec<u64>);

impl Big {
    pub fn zero() -> Big {
        Big(Vec::new())
    }
    pub fn from_u64(v: u64) -> Big {
        let mut b = Big(vec![v]);
        b.norm();
        b
    }
    pub fn pow2(n: u32) -> Big {
        Big::from_u64(1).shl(n)
    }
    fn norm(&mut self) {
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
    }
    pub fn is_zero(&self) -> bool {
        self.0.is_empty()
    }
    pub fn bits(&self) -> u32 {
        match self.0.last() {
            None => 0,
            Some(&top) => (self.0.len() as u32 - 1) * 64 + (64 - top.leading_zeros()),
        }
    }
    pub fn bit(&self, i: u32) -> bool {
        let (w, b) = ((i / 64) as usize, i % 64);
        w < self.0.len() && (self.0[w] >> b) & 1 == 1
    }
    pub fn shl(&self, n: u32) -> Big {
        if self.is_zero() {
            return Big::zero();
        }
        let (w, b) = ((n / 64) as usize, n % 64);
        let mut out = vec![0u64; self.0.len() + w + 1];
        for (i, &x) in self.0.iter().enumerate() {
            out[i + w] |= x << b;
            if b > 0 {
                out[i + w + 1] |= x >> (64 - b);
            }
        }
        let mut r = Big(out);
        r.norm();
        r
    }
    /// floor(self / 2^n)
    pub fn shr(&self, n: u32) -> Big {
        let (w, b) = ((n / 64) as usize, n % 64);
        if w >= self.0.len() {
            return Big::zero();
        }
        let src = &self.0[w..];
        let mut out = vec![0u64; src.len()];
        for i in 0..src.len() {
            out[i] = src[i] >> b;
            if b > 0 && i + 1 < src.len() {
                out[i] |= src[i + 1] << (64 - b);
            }
        }
        let mut r = Big(out);
        r.norm();
        r
    }
    pub fn add(&self, o: &Big) -> Big {
        let n = self.0.len().max(o.0.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u128;
        for i in 0..n {
            let s = *self.0.get(i).unwrap_or(&0) as u128 + *o.0.get(i).unwrap_or(&0) as u128 + carry;
            out.push(s as u64);
            carry = s >> 64;
        }
        out.push(carry as u64);
        let mut r = Big(out);
        r.norm();
        r
    }
    /// self − o; panics if o > self.
    pub fn sub(&self, o: &Big) -> Big {
        assert!(self.cmp(o) != Ordering::Less, "Big::sub underflow");
        let mut out = Vec::with_capacity(self.0.len());
        let mut borrow = 0i128;
        for i in 0..self.0.len() {
            let d = self.0[i] as i128 - *o.0.get(i).unwrap_or(&0) as i128 - borrow;
            if d < 0 {
                out.push((d + (1i128 << 64)) as u64);
                borrow = 1;
            } else {
                out.push(d as u64);
                borrow = 0;
            }
        }
        let mut r = Big(out);
        r.norm();
        r
    }
    pub fn mul(&self, o: &Big) -> Big {
        if self.is_zero() || o.is_zero() {
            return Big::zero();
        }
        let mut out = vec![0u64; self.0.len() + o.0.len()];
        for (i, &a) in self.0.iter().enumerate() {
            let mut carry = 0u128;
            for (j, &b) in o.0.iter().enumerate() {
                let t = a as u128 * b as u128 + out[i + j] as u128 + carry;
                out[i + j] = t as u64;
                carry = t >> 64;
            }
            let mut k = i + o.0.len();
            while carry > 0 {
                let t = out[k] as u128 + carry;
                out[k] = t as u64;
                carry = t >> 64;
                k += 1;
            }
        }
        let mut r = Big(out);
        r.norm();
        r
    }
    pub fn mul_u64(&self, m: u64) -> Big {
        self.mul(&Big::from_u64(m))
    }
    /// floor(self / d) for a nonzero u64 divisor.
    pub fn div_u64(&self, d: u64) -> Big {
        assert!(d != 0, "division by zero");
        let mut out = vec![0u64; self.0.len()];
        let mut rem = 0u128;
        for i in (0..self.0.len()).rev() {
            let cur = (rem << 64) | self.0[i] as u128;
            out[i] = (cur / d as u128) as u64;
            rem = cur % d as u128;
        }
        let mut r = Big(out);
        r.norm();
        r
    }
    /// floor(self / d), d nonzero: binary long division.
    pub fn div(&self, d: &Big) -> Big {
        assert!(!d.is_zero(), "division by zero");
        if d.0.len() == 1 {
            return self.div_u64(d.0[0]);
        }
        let n = self.bits();
        let mut q = vec![0u64; self.0.len()];
        let mut r = Big::zero();
        for i in (0..n).rev() {
            r = r.shl(1);
            if self.bit(i) {
                if r.0.is_empty() {
                    r.0.push(1);
                } else {
                    r.0[0] |= 1;
                }
            }
            if r.cmp(d) != Ordering::Less {
                r = r.sub(d);
                q[(i / 64) as usize] |= 1u64 << (i % 64);
            }
        }
        let mut q = Big(q);
        q.norm();
        q
    }
    pub fn cmp(&self, o: &Big) -> Ordering {
        if self.0.len() != o.0.len() {
            return self.0.len().cmp(&o.0.len());
        }
        for i in (0..self.0.len()).rev() {
            match self.0[i].cmp(&o.0[i]) {
                Ordering::Equal => continue,
                c => return c,
            }
        }
        Ordering::Equal
    }
    /// The value as u64 (panics if it does not fit).
    pub fn to_u64(&self) -> u64 {
        assert!(self.0.len() <= 1, "Big::to_u64 overflow");
        *self.0.first().unwrap_or(&0)
    }
}

// ---------------------------------------------------------------- constants and functions, fixed point at P bits
/// ln 2 · 2^P, from Σ_{k≥1} 1/(k·2^k) evaluated with 64 guard bits (each term floored: error ≤ one guard ulp per
/// term, ≈ 400 terms, far below the final 2^-P).
pub(crate) fn ln2() -> Big {
    let w = P + 64;
    let mut sum = Big::zero();
    let mut k = 1u64;
    loop {
        if k as u32 > w {
            break;
        }
        let term = Big::pow2(w - k as u32).div_u64(k);
        if term.is_zero() {
            break;
        }
        sum = sum.add(&term);
        k += 1;
    }
    sum.shr(64)
}

/// exp(n/d) · 2^P (floored), for integers n and d > 0. Argument reduction n/d = k·ln2 + r with |r| ≤ ~0.35, a Taylor
/// series in |r| (terms floored at P bits; stops when a term is 0), then a shift by k.
pub(crate) fn exp_rational(n: i64, d: u64, ln2p: &Big) -> Big {
    assert!(d > 0);
    if n == 0 {
        return Big::pow2(P);
    }
    // k chooses the reduction only: any k is correct; this one keeps |r| ≤ ln2/2 (+ rounding slack).
    let k = ((n as f64 / d as f64) / std::f64::consts::LN_2).round() as i64;
    let x_abs = Big::from_u64(n.unsigned_abs()).shl(P).div_u64(d); // |n/d| · 2^P
    let k_ln2 = ln2p.mul_u64(k.unsigned_abs());
    // r = n/d − k·ln2, as a sign and a magnitude
    let (r_neg, r_abs) = match (n < 0, k < 0) {
        (false, false) | (false, true) => {
            // x ≥ 0, k ≥ 0 (k < 0 cannot happen for x ≥ 0 after rounding, but stay general): r = x − k·ln2·sgn(k)
            let kl_neg = k < 0;
            if kl_neg {
                (false, x_abs.add(&k_ln2))
            } else if x_abs.cmp(&k_ln2) != Ordering::Less {
                (false, x_abs.sub(&k_ln2))
            } else {
                (true, k_ln2.sub(&x_abs))
            }
        }
        (true, true) | (true, false) => {
            // x < 0: r = −|x| − k·ln2 = |k|·ln2 − |x| when k ≤ 0
            if k > 0 {
                (true, x_abs.add(&k_ln2))
            } else if k_ln2.cmp(&x_abs) != Ordering::Less {
                (false, k_ln2.sub(&x_abs))
            } else {
                (true, x_abs.sub(&k_ln2))
            }
        }
    };
    // Taylor: Σ t_j, t_0 = 1, t_j = t_{j−1}·|r|/j; alternating when r < 0.
    let mut even = Big::pow2(P);
    let mut odd = Big::zero();
    let mut t = Big::pow2(P);
    let mut j = 1u64;
    loop {
        t = t.mul(&r_abs).shr(P).div_u64(j);
        if t.is_zero() {
            break;
        }
        if j % 2 == 0 {
            even = even.add(&t);
        } else {
            odd = odd.add(&t);
        }
        j += 1;
    }
    let er = if r_neg { even.sub(&odd) } else { even.add(&odd) };
    if k >= 0 {
        er.shl(k as u32)
    } else {
        er.shr((-k) as u32)
    }
}

/// ln(1 + t) · 2^P for 0 < t ≤ 1 given as t·2^P: 2·atanh(s), s = t/(2 + t) ≤ 1/3.
pub(crate) fn ln1p_unit(t: &Big) -> Big {
    let two = Big::pow2(P + 1);
    let s = t.shl(P).div(&two.add(t)); // s · 2^P
    let s2 = s.mul(&s).shr(P);
    let mut pow = s.clone(); // s^(2j+1) · 2^P
    let mut sum = Big::zero();
    let mut j = 0u64;
    loop {
        let term = pow.div_u64(2 * j + 1);
        if term.is_zero() {
            break;
        }
        sum = sum.add(&term);
        pow = pow.mul(&s2).shr(P);
        j += 1;
    }
    sum.shl(1)
}

/// RNE(value / 2^shift) for a nonnegative fixed-point integer, with the unambiguity check.
pub(crate) fn rne_checked(v: &Big, shift: u32, what: &str) -> u64 {
    let q = v.shr(shift);
    let rem = v.sub(&q.shl(shift));
    let half = Big::pow2(shift - 1);
    let margin = Big::pow2(shift - MARGIN_BITS);
    match rem.cmp(&half) {
        Ordering::Greater => {
            assert!(rem.cmp(&half.add(&margin)) == Ordering::Greater, "{what}: rounding within 2^-{MARGIN_BITS} of a tie");
            q.to_u64() + 1
        }
        Ordering::Less => {
            assert!(rem.add(&margin).cmp(&half) == Ordering::Less, "{what}: rounding within 2^-{MARGIN_BITS} of a tie");
            q.to_u64()
        }
        Ordering::Equal => panic!("{what}: an exact tie (impossible for these functions at a nonzero input)"),
    }
}

/// The i16 value index `i` of a 65,536-entry table encodes.
pub(crate) fn index_to_i16(i: usize) -> i64 {
    if i >= 32768 {
        i as i64 - 65536
    } else {
        i as i64
    }
}

/// sigmoid(n/d) · 2^P.
fn sigmoid_fx(n: i64, d: u64, ln2p: &Big) -> Big {
    let e = exp_rational(-(n.abs()), d, ln2p); // e^{-|x|} · 2^P, in (0, 1]
    let one = Big::pow2(P);
    let den = one.add(&e);
    if n >= 0 {
        Big::pow2(2 * P).div(&den) // 1/(1 + e^{-x})
    } else {
        e.shl(P).div(&den) // e^{x}/(1 + e^{x})
    }
}

/// |tanh(n/d)| · 2^P (the sign is the caller's).
fn tanh_abs_fx(n: i64, d: u64, ln2p: &Big) -> Big {
    let e2 = exp_rational(-2 * n.abs(), d, ln2p); // e^{-2|y|}
    let one = Big::pow2(P);
    one.sub(&e2).shl(P).div(&one.add(&e2))
}

fn sat_i16(v: i64) -> i16 {
    v.clamp(i16::MIN as i64, i16::MAX as i64) as i16
}

/// A signed RNE: sign · RNE(|value|), symmetric, which is RNE of the signed value.
fn signed_rne(neg: bool, mag: &Big, shift: u32, what: &str) -> i64 {
    let r = rne_checked(mag, shift, what) as i64;
    if neg {
        -r
    } else {
        r
    }
}

/// `L_sig`: sigmoid(x), x Q6.9 (the full i16 domain); out Q1.15 u16, saturated to 32,767.
pub(crate) fn l_sig(ln2p: &Big) -> Vec<u16> {
    (0..65536).map(|i| {
        let v = index_to_i16(i);
        let s = sigmoid_fx(v, 512, ln2p);
        (rne_checked(&s, P - 15, "L_sig")).min(32767) as u16
    }).collect()
}

/// `L_silu`: x·sigmoid(x), x Q6.9; out Q6.9 i16, RNE saturating.
pub(crate) fn l_silu(ln2p: &Big) -> Vec<i16> {
    (0..65536).map(|i| {
        let v = index_to_i16(i);
        // x·sigmoid(x)·512 = v·sigmoid(v/512)
        let s = sigmoid_fx(v, 512, ln2p);
        sat_i16(signed_rne(v < 0, &s.mul_u64(v.unsigned_abs()), P, "L_silu"))
    }).collect()
}

/// `L_exp`: e^x, x Q5.10 clamped to [−32768, 0]; out Q0.16 u16, saturating (e^0 → 65,535).
pub(crate) fn l_exp(ln2p: &Big) -> Vec<u16> {
    let mut cache = std::collections::HashMap::new();
    (0..65536).map(|i| {
        let v = index_to_i16(i).min(0);
        *cache.entry(v).or_insert_with(|| rne_checked(&exp_rational(v, 1024, ln2p), P - 16, "L_exp").min(65535) as u16)
    }).collect()
}

/// `L_tanh4`: 4·tanh(x/4), x Q6.9; out Q3.12 i16. 4·tanh(v/2048)·4096 = tanh(v/2048)·2^14.
pub(crate) fn l_tanh4(ln2p: &Big) -> Vec<i16> {
    (0..65536).map(|i| {
        let v = index_to_i16(i);
        let t = tanh_abs_fx(v, 2048, ln2p);
        sat_i16(signed_rne(v < 0, &t, P - 14, "L_tanh4"))
    }).collect()
}

/// `L_tanh25`: 25·tanh(x/25), x Q6.9; out Q5.10 i16. 25·tanh(v/12800)·1024 = tanh(v/12800)·25600.
pub(crate) fn l_tanh25(ln2p: &Big) -> Vec<i16> {
    (0..65536).map(|i| {
        let v = index_to_i16(i);
        let t = tanh_abs_fx(v, 12800, ln2p).mul_u64(25600);
        sat_i16(signed_rne(v < 0, &t, P, "L_tanh25"))
    }).collect()
}

/// `L_expg`: e^x, x Q3.12 clamped to [−20480, 0]; out Q0.16 u16, saturating (e^0 → 65,535).
pub(crate) fn l_expg(ln2p: &Big) -> Vec<u16> {
    let mut cache = std::collections::HashMap::new();
    (0..65536).map(|i| {
        let v = index_to_i16(i).clamp(-20480, 0);
        *cache.entry(v).or_insert_with(|| rne_checked(&exp_rational(v, 4096, ln2p), P - 16, "L_expg").min(65535) as u16)
    }).collect()
}

/// `L_sp`: softplus(x) = ln(1 + e^x), x Q6.9; out Q6.9 i16. softplus(x) = max(x, 0) + ln(1 + e^{−|x|}), and
/// RNE(512·max(x,0) + w) = v⁺ + RNE(w) since 512·max(x,0) = max(v,0) is an integer.
pub(crate) fn l_sp(ln2p: &Big) -> Vec<i16> {
    (0..65536).map(|i| {
        let v = index_to_i16(i);
        let t = exp_rational(-v.abs(), 512, ln2p); // e^{-|x|} · 2^P
        let w = ln1p_unit(&t).mul_u64(512); // 512·ln(1 + e^{-|x|}) · 2^P
        sat_i16(v.max(0) + rne_checked(&w, P, "L_sp") as i64)
    }).collect()
}

/// exp(A_log) as Q4.11 i16, RNE then saturating (spec §3.4), for one bf16 word; `None` for a non-finite word (the
/// loader refuses it, and its `L_alog` entry is 0, never read). TOTAL on every finite word: saturation and underflow
/// are decided exactly on the word's rational value, before any narrowing. x > 3 saturates to 32,767 (exp(3)·2^11 ≈
/// 41,135.7 > 32,767.5, and exp is increasing); x < −9 rounds to 0 (exp(−9)·2^11 ≈ 0.25 < 0.5). Between them the
/// rounded value is below 41,137, so it fits every intermediate type. (Before: 877 finite words panicked in `to_u64`, and
/// 36.25 and 36.5 wrapped negative at the u64 → i64 cast.)
pub fn exp_a_log_q411(word: u16, ln2p: &Big) -> Option<i16> {
    let sign = word >> 15;
    let e = ((word >> 7) & 0xFF) as i32;
    let m = (word & 0x7F) as i64;
    if e == 0xFF {
        return None;
    }
    // value = ±sig · 2^ex
    let (sig, ex) = if e == 0 { (m, -133) } else { (m | 0x80, e - 134) };
    if sig == 0 {
        return Some(2048); // ±0: exp(0)·2^11, exact
    }
    // |x| > t, exactly, for a small integer t: sig · 2^ex > t (sig ≤ 255; at ex ≥ 8 |x| ≥ 256; at −ex ≥ 56, |x| < 2^-48).
    let above = |t: i64| -> bool {
        if ex >= 0 {
            ex >= 8 || (sig << ex) > t
        } else {
            -ex < 56 && sig > (t << -ex)
        }
    };
    if sign == 0 && above(3) {
        return Some(i16::MAX);
    }
    if sign == 1 && above(9) {
        return Some(0);
    }
    let n = if sign == 1 { -sig } else { sig };
    let v = if ex >= 0 {
        exp_rational(n << ex, 1, ln2p)
    } else {
        // n / 2^(-ex): split the denominator so it fits a u64
        let dshift = (-ex) as u32;
        if dshift <= 62 {
            exp_rational(n, 1u64 << dshift, ln2p)
        } else {
            // |x| < 2^-55: exp(x)·2^11 is within 2^-44 of 2048, never near a tie
            exp_rational(0, 1, ln2p)
        }
    };
    Some(sat_i16(rne_checked(&v, P - 11, "exp(A_log)") as i64))
}

/// `L_alog`: exp(A_log) as Q4.11 for every bf16 word, indexed by the word's bits (spec §3.4). A non-finite word's entry
/// is 0: the loader refuses such a word before any lookup.
pub(crate) fn l_alog(ln2p: &Big) -> Vec<i16> {
    (0..65536u32).map(|w| exp_a_log_q411(w as u16, ln2p).unwrap_or(0)).collect()
}

/// The eight blobs, in the manifest's order, as little-endian bytes.
pub fn all_tables() -> Vec<(&'static str, Vec<u8>)> {
    let l = ln2();
    let le16 = |v: Vec<u16>| v.into_iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let le16s = |v: Vec<i16>| v.into_iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    std::thread::scope(|sc| {
        let h: Vec<(&'static str, std::thread::ScopedJoinHandle<Vec<u8>>)> = vec![
            ("L_sig.bin", sc.spawn(|| le16(l_sig(&l)))),
            ("L_silu.bin", sc.spawn(|| le16s(l_silu(&l)))),
            ("L_exp.bin", sc.spawn(|| le16(l_exp(&l)))),
            ("L_tanh4.bin", sc.spawn(|| le16s(l_tanh4(&l)))),
            ("L_tanh25.bin", sc.spawn(|| le16s(l_tanh25(&l)))),
            ("L_expg.bin", sc.spawn(|| le16(l_expg(&l)))),
            ("L_sp.bin", sc.spawn(|| le16s(l_sp(&l)))),
            ("L_alog.bin", sc.spawn(|| le16s(l_alog(&l)))),
        ];
        h.into_iter().map(|(n, j)| (n, j.join().expect("table thread"))).collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn big_arithmetic_basics() {
        let a = Big::pow2(200).add(&Big::from_u64(12345));
        let b = Big::pow2(130).add(&Big::from_u64(7));
        let q = a.div(&b);
        let r = a.sub(&q.mul(&b));
        assert!(r.cmp(&b) == Ordering::Less, "remainder below the divisor");
        assert_eq!(Big::pow2(70).shr(70), Big::from_u64(1));
        assert_eq!(Big::from_u64(1000).div_u64(7), Big::from_u64(142));
    }

    #[test]
    fn ln2_and_exp_known_values() {
        let l = ln2();
        // ln 2 = 0.693147180559945309417232121458176568... : the top 64 fractional bits
        assert_eq!(l.shr(P - 64).to_u64(), 0xB172_17F7_D1CF_79AB, "ln 2's first 64 bits");
        // e = 2.718281828459045235360287471352662497757... : e·2^60 floored
        assert_eq!(exp_rational(1, 1, &l).shr(P - 60).to_u64(), 0x2B7E_1516_28AE_D2A6, "e's first bits");
        assert_eq!(exp_rational(0, 1, &l), Big::pow2(P), "exp(0) is exactly 1");
    }

    /// |a − b| in ulps of 2^-P.
    fn ulps(a: &Big, b: &Big) -> Big {
        if a.cmp(b) == Ordering::Less { b.sub(a) } else { a.sub(b) }
    }

    /// The PRECISION claim, measured rather than trusted (a 64-bit ln 2 reproduces every table,
    /// because no true value lies within 2^-57 of a rounding boundary, so the bytes alone cannot see precision loss):
    /// - ln 2 by two independent series, Σ 1/(k·2^k) and 2·atanh(1/3), agrees to 2^8 ulps at P bits;
    /// - exp(x)·exp(−x) = 1 and exp(1)² = exp(2), to 2^16 ulps, over inputs that reduce with k from −90 to +90.
    #[test]
    fn the_fixed_point_is_as_precise_as_claimed() {
        let l = ln2();
        let l2 = ln1p_unit(&Big::pow2(P)); // ln(1 + 1)
        assert!(ulps(&l, &l2).cmp(&Big::pow2(8)) == Ordering::Less, "ln 2: the two series disagree beyond 2^8 ulps");
        let one = Big::pow2(P);
        for (n, d) in [(1i64, 1u64), (5, 3), (31, 512), (-7, 1024), (32767, 512), (40, 1), (63, 1), (-20480, 4096)] {
            let prod = exp_rational(n, d, &l).mul(&exp_rational(-n, d, &l)).shr(P);
            // the product's error scales with exp(|x|): allow 2^16 ulps times 2^ceil(|x|/ln2)
            let k = ((n.unsigned_abs() as f64 / d as f64) / std::f64::consts::LN_2).ceil() as u32;
            assert!(ulps(&prod, &one).cmp(&Big::pow2(16 + k)) == Ordering::Less, "exp({n}/{d})·exp(−{n}/{d}) ≠ 1 to 2^{} ulps", 16 + k);
        }
        let e1 = exp_rational(1, 1, &l);
        let e2 = exp_rational(2, 1, &l);
        assert!(ulps(&e1.mul(&e1).shr(P), &e2).cmp(&Big::pow2(16)) == Ordering::Less, "exp(1)² ≠ exp(2) to 2^16 ulps");
    }

    /// Every blob byte-identical to the committed tables (made by an independent arbitrary-precision generator).
    #[test]
    fn lutgen_reproduces_the_committed_tables() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../spec/luts");
        for (name, bytes) in all_tables() {
            let want = std::fs::read(format!("{dir}/{name}")).expect("a committed LUT blob");
            if bytes != want {
                let first = bytes.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0) / 2;
                panic!("{name}: differs from the committed blob first at entry {first}");
            }
        }
    }
}
