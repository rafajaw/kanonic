//! Composite integer ops of the K3-Q forward pass (spec §4–§6).
//!
//! Every rounding is RNE via the [`crate::fx`] primitives; every saturating
//! store increments a [`crate::sites::Sites`] counter (never a panic). Where a grid alone would under-determine a
//! shift constant, the choice made here is the one preserving the stated output grid, documented at the site.

use crate::fx::{div_rne, div_rne_shift, isqrt_u128, mulh_rne, rshr, rshr_i128, sat16, sat32};
use crate::state::KDA_STATE_GRID;
use crate::lut::Luts;
use crate::sites::Sites;
use kanonic_load::weights::{Int16Tensor, Mxfp4Codes, Mxfp4Tensor, MXFP4_PACKED_PAIRS, ZERO_BLOCK_SCALE_EXP};

/// AF1 activation vector (spec §2.5): one shared power-of-two grid per (tensor, token), value_j = vals[j] · 2^e.
///
/// **`vals` is i32 and every entry is a canonical KF19 wide
/// value** (`m·2^x`, `|m| < 2^15`, `x ∈ 0..=7`; [`kf19_split`]), so `|vals[j]| < 2^22`, and `e` is the vector's
/// BASE — the grid of `vals` — which is what every consumer multiplies by. A store may choose any `x` in `0..=7`
/// (the KF19 encoder does), so a value is `m·2^x`, never necessarily `m`.
#[derive(Clone, Debug)]
pub struct Af1 {
    pub vals: Vec<i32>,
    pub e: i32,
}

/// AF1 exponent clamp (spec §2.5).
pub const AF1_E_MIN: i32 = -40;
pub const AF1_E_MAX: i32 = 24;
/// AF1 exponent of an all-zero vector (mirrors spec §3.2's zero-row rule).
pub(crate) const AF1_ZERO_E: i32 = AF1_E_MIN;
/// **The FLOATING KF19 base of an AF1 store sits this far below the vector's AF1 exponent**
/// (spec §2.5: "AF1 exponent − 7"). By the AF1 rule `|v / 2^e| ≤ 2^14` wherever the exponent clamp (`AF1_E_MAX`) does
/// not bind, and `< 2^15` where it does, so `x = 7` always fits: an AF1 store saturates only where that clamp binds.
pub const AF1_BASE_OFFSET: i32 = 7;
/// The GRID of an all-zero AF1 vector: its exponent's base, `AF1_ZERO_E − AF1_BASE_OFFSET`. The exponent and the base
/// are different numbers; `Af1.e` holds the base.
pub const AF1_ZERO_BASE: i32 = AF1_ZERO_E - AF1_BASE_OFFSET;

/// **An AF1 store's base is in [−47, 17]**: its exponent is clamped to [[`AF1_E_MIN`], [`AF1_E_MAX`]] (spec §2.5) and
/// the base sits [`AF1_BASE_OFFSET`] below it. A stored vector (a convolution window) whose base is outside that range
/// is no value any run writes.
pub fn is_af1_base_in_domain(base: i32) -> bool {
    (AF1_E_MIN - AF1_BASE_OFFSET..=AF1_E_MAX - AF1_BASE_OFFSET).contains(&base)
}

/// ceil(log2(m)) for m > 0.
fn ceil_log2_u128(m: u128) -> i32 {
    let bl = 128 - m.leading_zeros() as i32;
    if m.is_power_of_two() {
        bl - 1
    } else {
        bl
    }
}

/// RNE-rescale an exact value `x * 2^from` to grid `2^to` (i128 domain).
/// Left shifts (from > to) are exact; right shifts are RNE.
pub fn regrid_i128(x: i128, from: i32, to: i32) -> i128 {
    if from >= to {
        let s = (from - to) as u32;
        assert!(s < 100, "regrid_i128: left shift {s} out of proven range");
        let y = x << s;
        assert!(y >> s == x, "regrid_i128: left shift overflow");
        y
    } else {
        rshr_i128(x, (to - from) as u32)
    }
}

/// [`regrid_i128`] for a caller that SATURATES its result (a KF19 store, a clamp to i16): the exact value whenever it
/// fits 127 bits, at ANY left shift; past that, `±i128::MAX` by the sign, which every such caller saturates exactly as it
/// would the exact value (the exact value is then far outside anything it stores). [`regrid_i128`] asserts its left
/// shift below 100 and panics past it; at grids far from the store's (a KDA row exponent of 100,
/// an AF1 dot at grid 117) that panic stopped the rule where the spec defines the saturated value.
pub(crate) fn regrid_i128_sat(x: i128, from: i32, to: i32) -> i128 {
    if from < to {
        // `to - from` in i64: the i32 subtraction overflows at the extremes.
        let s = to as i64 - from as i64;
        return if s >= 128 { 0 } else { rshr_i128(x, s as u32) };
    }
    let s = from as i64 - to as i64;
    if x == 0 {
        return 0;
    }
    // Past 2^127 the exact value cannot be represented; every caller clamps, so the sentinel is its answer.
    if s >= 128 {
        return if x > 0 { i128::MAX } else { -i128::MAX };
    }
    let bits = 128 - x.unsigned_abs().leading_zeros() as u64;
    // The LAST representable bit: a 127-bit result (2^126, or -(2^126)) fits i128. A `<= 126` test would return the
    // sentinel for 2^126.
    if bits + s as u64 <= 127 {
        x << s
    } else if x > 0 {
        i128::MAX
    } else {
        -i128::MAX
    }
}

/// [`regrid_i128`] on i64 with an i64 result (asserted in range).
pub fn regrid_i64(x: i64, from: i32, to: i32) -> i64 {
    i64::try_from(regrid_i128(x as i128, from, to)).expect("regrid_i64: result exceeds i64")
}

/// AF1 store rule (spec §2.5): amax over the exact values (all on grid
/// `2^g`), `e = clamp(ceil_log2(amax) - 14, [-40, 24])`, elements
/// `sat16(RNE(x / 2^e))`. sat16 firing is a spec §10 site (counted, silent).
pub fn af1_store_i128(vals: &[i128], g: i32, sites: &mut Sites) -> Af1 {
    let amax = vals.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    if amax == 0 {
        return Af1 { vals: vec![0; vals.len()], e: AF1_ZERO_BASE };
    }
    let e = (ceil_log2_u128(amax) + g - 14).clamp(AF1_E_MIN, AF1_E_MAX);
    // Floating-base KF19 — base = e − 7, each value re-encoded from its EXACT value.
    let b = e - AF1_BASE_OFFSET;
    let mut sat = 0u64;
    let out = vals.iter().map(|&v| kf19_encode_i128(v, g, b, &mut sat)).collect();
    sites.af1_store_sat += sat;
    sites.observe_amax("af1_store", amax as f64 * (g as f64).exp2());
    Af1 { vals: out, e: b }
}

/// [`af1_store_i128`] over i64 values.
pub fn af1_store_i64(vals: &[i64], g: i32, sites: &mut Sites) -> Af1 {
    let wide: Vec<i128> = vals.iter().map(|&v| v as i128).collect();
    af1_store_i128(&wide, g, sites)
}

// ---------------------------------------------------------------------------
// KF19 (spec §2.5)
// ---------------------------------------------------------------------------

/// The FIXED KF19 base: the norm outputs and the attention cache store `m·2^(x − 13)`.
pub const KF19_BASE: i32 = -13;
/// The per-value exponent is 3 bits: `x ∈ 0..=7`.
pub const KF19_X_MAX: u32 = 7;
/// The largest wide value a KF19 store can hold, `(2^15 − 1)·2^7` (the saturation rail).
pub const KF19_W_MAX: i32 = (i16::MAX as i32) << KF19_X_MAX;

/// A canonical KF19 value `w = m·2^x` back to `(m, x)`, or `None` if `w` is not canonical.
///
/// **Why the wide integer is lossless.** Canonical means `x` is the SMALLEST exponent at which the value's mantissa
/// fits 15 magnitude bits, so for `x > 0` the mantissa has `2^14 ≤ |m| < 2^15` and `|w|` has exactly `15 + x` bits:
/// `x = max(0, bitlen|w| − 15)`, and `w` is a multiple of `2^x`. The vectors of `reference/kf19_vectors.py`, an
/// exact-rational encoder written from the format's text, pin the encoding.
///
/// **Not a canonicity test for an ENCODER:** `(2^14, 1)` splits cleanly, but it is not the
/// encoding of `v = 32767`, which is `(32767, 0)`. Canonicity of an encoding is the minimality of `x` against the
/// EXACT value; this function only says that `w` is the canonical encoding of SOME value (namely `w` itself).
pub fn kf19_split(w: i32) -> Option<(i16, u32)> {
    let bl = 32 - w.unsigned_abs().leading_zeros();
    let x = bl.saturating_sub(15);
    if x > KF19_X_MAX || w & ((1i32 << x) - 1) != 0 {
        return None;
    }
    Some(((w >> x) as i16, x))
}

/// Whether `w` is a canonical KF19 value (see [`kf19_split`]).
pub fn kf19_is_canonical(w: i32) -> bool {
    kf19_split(w).is_some()
}

/// A canonical KF19 value moved by `delta` units of its OWN exponent: `(m, x) = kf19_split(v)`, `m + delta` clamped to
/// i16, then re-encoded canonically (exact: `m'·2^x` is representable, so the re-encode only renormalizes, e.g. when
/// |m'| falls below 2^14 at x > 0). For x = 0 it is `sat16(v + delta)`. The seeded fault hooks use it (a plain
/// `sat16(v + delta)` would CLAMP a wide value (|v| > 32,767) to ±32,767,
/// a far larger change than the fault's name says); no honest path does.
pub fn kf19_perturb(v: i32, delta: i64) -> i32 {
    let (m, x) = kf19_split(v).unwrap_or_else(|| panic!("kf19_perturb: {v} is not canonical KF19"));
    let m2 = (m as i64 + delta).clamp(i16::MIN as i64, i16::MAX as i64);
    let mut sat = 0u64;
    kf19_encode_i128((m2 as i128) << x, 0, 0, &mut sat)
}

/// Shared tail of the encoders: given the RNE of the exact value at each exponent, the canonical wide value — the
/// first `x` whose mantissa fits — or the counted saturation rail. `round(x)` must round the EXACT value (never a
/// previous rounding): that is what makes the rounding carry (`v ∈ [2^15 − ½, 2^15)` at `x = 0`) move to
/// `x = 1` instead of storing 32768.
fn kf19_first_fit(negative: bool, mut round: impl FnMut(u32) -> i128, sat: &mut u64) -> i32 {
    let (w, saturated) = kf19_first_fit_opt(negative, |x| Some(round(x))).expect("an infallible rounding");
    *sat += saturated as u64;
    w
}

/// **The KF19 fit rule, the one implementation** of it: the first `x ∈ 0..=7` whose mantissa `round(x)` fits 15
/// magnitude bits gives `round(x)·2^x`; if none fits, the rail `±(2^15 − 1)·2^7` and `saturated = true`.
///
/// `round` is fallible so that the REFEREE can share this rule: its rounding refuses (`None`) where the machine's would
/// panic on an operand an adversary chose, and that refusal propagates. The machine passes an infallible
/// rounding through [`kf19_first_fit`]. Rounding stops at the first fit, so `round(x)` is evaluated only for the
/// exponents up to the answer — a refusal at a larger `x` the encoding never reaches cannot block it.
pub(crate) fn kf19_first_fit_opt(negative: bool, mut round: impl FnMut(u32) -> Option<i128>) -> Option<(i32, bool)> {
    for x in 0..=KF19_X_MAX {
        let q = round(x)?;
        if q.unsigned_abs() < 1u128 << 15 {
            return Some(((q as i32) << x, false));
        }
    }
    Some((if negative { -KF19_W_MAX } else { KF19_W_MAX }, true))
}

/// A KF19 value scaled by a Q1.15 factor (the σ gates), re-encoded from the EXACT product: `KF19(w·g / 2^15)` on
/// `w`'s own base. The product of a KF19 value and a fixed one rounded to the base is not canonical in general, so
/// the store re-encodes rather than rounding once to the base. For a result below 2^15 it equals
/// `mulh_rne(w, g, 15)` exactly. ONE implementation: the machine and the GPU engine both call this.
pub fn kf19_scale_q115(w: i32, g: i64, sat: &mut u64) -> i32 {
    kf19_encode_i128(w as i128 * g as i128, -15, 0, sat)
}

/// KF19 store of one exact value `v·2^g` on base `2^b`: the canonical wide value on grid `2^b`, or the counted
/// saturation rail (`sat`, a FORBIDDEN site at every caller).
pub fn kf19_encode_i128(v: i128, g: i32, b: i32, sat: &mut u64) -> i32 {
    kf19_first_fit(v < 0, |x| regrid_i128_sat(v, g, b + x as i32), sat)
}

/// KF19 store of one exact RATIONAL value `n·2^k / d` (`d > 0`) on base `2^b`, where `k` is the shift that puts
/// the value on the BASE grid (`divRNE(n, d, k)` is the `x = 0` mantissa). At exponent `x` the shift is `k − x`; a
/// negative shift pre-shifts the denominator (exact), the RMSNorm's own bookkeeping.
pub(crate) fn kf19_encode_div(n: i128, d: i128, k: i32, sat: &mut u64) -> i32 {
    kf19_first_fit(
        n < 0,
        |x| {
            let kk = k - x as i32;
            if kk >= 0 {
                div_rne(n, d, kk as u32) as i128
            } else {
                div_rne(n, d << ((-kk) as u32), 0) as i128
            }
        },
        sat,
    )
}

/// The packed exponent bytes of a KF19 vector (the state bytes, spec §8.2): 3 bits per value, LSB first, in value order, the
/// last byte zero-padded. Panics on a non-canonical value: a store that produced one is broken, not data.
pub(crate) fn kf19_pack_exps(ws: &[i32]) -> Vec<u8> {
    let mut out = vec![0u8; (ws.len() * 3).div_ceil(8)];
    for (j, &w) in ws.iter().enumerate() {
        let (_, x) = kf19_split(w).unwrap_or_else(|| panic!("kf19_pack_exps: value {w} at {j} is not canonical KF19"));
        let bit = j * 3;
        let word = (x as u16) << (bit % 8);
        out[bit / 8] |= word as u8;
        if bit % 8 > 5 {
            out[bit / 8 + 1] |= (word >> 8) as u8;
        }
    }
    out
}

/// The byte length of a KF19 vector of `n` values: `2n` mantissa bytes plus `⌈3n/8⌉` packed-exponent bytes (0 for
/// an empty vector). THE size rule: every state size is derived from this, never restated.
pub fn kf19_vec_bytes(n: usize) -> usize {
    kf19_vec_bytes_checked(n).expect("a KF19 vector's length leaves usize")
}

/// [`kf19_vec_bytes`], `None` when it leaves `usize` (a size derived from a config is checked
/// arithmetic all the way).
pub fn kf19_vec_bytes_checked(n: usize) -> Option<usize> {
    if n == 0 {
        Some(0)
    } else {
        n.checked_mul(2)?.checked_add(n.checked_mul(3)?.div_ceil(8))
    }
}

/// The bytes of one KF19 vector: the mantissas as i16 LE, then [`kf19_pack_exps`].
pub fn kf19_serialize_into(ws: &[i32], out: &mut Vec<u8>) {
    for &w in ws {
        let (m, _) = kf19_split(w).unwrap_or_else(|| panic!("kf19_serialize_into: value {w} is not canonical KF19"));
        out.extend_from_slice(&m.to_le_bytes());
    }
    out.extend_from_slice(&kf19_pack_exps(ws));
}

/// Inverse of [`kf19_serialize_into`] for a vector of `n` values: the wide values and the bytes consumed.
/// Rejects (`Err`) a short buffer, a NONZERO PAD BIT, and a non-canonical pair (`x > 0` with `|m| < 2^14`): the
/// bytes of a commitment have exactly one reading.
pub fn kf19_parse(bytes: &[u8], n: usize) -> Result<(Vec<i32>, usize), String> {
    let nexp = (n * 3).div_ceil(8);
    let need = 2 * n + nexp;
    if bytes.len() < need {
        return Err(format!("kf19_parse: {} bytes, need {need} for {n} values", bytes.len()));
    }
    let exps = &bytes[2 * n..need];
    let pad_bits = nexp * 8 - n * 3;
    if pad_bits > 0 && exps[nexp - 1] >> (8 - pad_bits) != 0 {
        return Err("kf19_parse: nonzero pad bits".into());
    }
    let mut ws = Vec::with_capacity(n);
    for j in 0..n {
        let m = i16::from_le_bytes([bytes[2 * j], bytes[2 * j + 1]]);
        let bit = j * 3;
        let lo = exps[bit / 8] as u16;
        let hi = if bit % 8 > 5 { exps[bit / 8 + 1] as u16 } else { 0 };
        let x = (((hi << 8) | lo) >> (bit % 8)) as u32 & 7;
        let w = (m as i32) << x;
        if kf19_split(w) != Some((m, x)) {
            return Err(format!("kf19_parse: value {j} (m {m}, x {x}) is not canonical"));
        }
        ws.push(w);
    }
    Ok((ws, need))
}

// ---------------------------------------------------------------------------
// BF16-side matmul (spec §4.1)
// ---------------------------------------------------------------------------

/// Raw per-row matmul results: exact i64 dots, one grid exponent per row.
#[derive(Clone, Debug)]
pub struct RawRows {
    pub dots: Vec<i64>,
    pub grids: Vec<i32>,
}

/// A product as a backend hands it back: its raw dots, or already AF1-stored where it was computed,
/// with that store's Sites (the calls [`RawRows::to_af1`] makes on the same values).
#[derive(Clone, Debug)]
pub enum Dots {
    Raw(RawRows),
    Stored(Af1, Sites),
}

impl Dots {
    /// [`RawRows::to_af1`] of a raw product; a stored one's values, its store's Sites merged into `sites`.
    pub fn to_af1(&self, sites: &mut Sites) -> Af1 {
        match self {
            Dots::Raw(r) => r.to_af1(sites),
            Dots::Stored(a, s) => {
                sites.merge(s.clone());
                a.clone()
            }
        }
    }

    /// The raw dots of a product asked for raw. A stored one panics: its caller asked for the store, not the dots.
    pub fn raw(&self) -> &RawRows {
        match self {
            Dots::Raw(r) => r,
            Dots::Stored(..) => panic!("a product stored where it was computed was read as raw dots"),
        }
    }
}

/// BF16-side matmul (spec §4.1): AF1 input × per-row int16 weights (spec §3.2).
/// Product grid `2^(e_row + e_x)` is uniform within a dot product, so the
/// accumulation is exact in i64: `|q̂| < 2^15` and `|x̂| < 2^22` give a term below 2^37, and
/// `N ≤ 15360` keeps the sum below 2^50.9.
pub fn matmul_bf16(w: &Int16Tensor, x: &Af1) -> RawRows {
    assert_eq!(w.cols, x.vals.len(), "matmul_bf16: dim mismatch");
    // Row chunks in parallel (`kanonic_load::par`): each row's exact integer dot is the same code, in chunk order.
    let parts = kanonic_load::par::par_chunks(w.rows, |rg| {
        let mut dots = Vec::with_capacity(rg.len());
        let mut grids = Vec::with_capacity(rg.len());
        for r in rg {
            dots.push(bf16_dot(&w.q[r * w.cols..(r + 1) * w.cols], &x.vals));
            grids.push(w.e_rows[r] + x.e);
        }
        (dots, grids)
    });
    let mut dots = Vec::with_capacity(w.rows);
    let mut grids = Vec::with_capacity(w.rows);
    for (d, g) in parts {
        dots.extend(d);
        grids.extend(g);
    }
    RawRows { dots, grids }
}

/// One weight row's exact dot with an input (spec §4.1): `Σ q[j]·x[j]` in i64, in column order. **The ONE dot of the
/// BF16 side**, for [`matmul_bf16`] and [`matmul_bf16_many`]: its body, [`bf16_dot_body`], compiled for AVX2 when this
/// CPU has it, otherwise as is. Integer addition is associative and commutative (in i64, wrapping or not), so
/// the lane order a vectorizer picks gives the same i64 for EVERY input: the two builds are one arithmetic.
#[inline]
fn bf16_dot(row: &[i16], x: &[i32]) -> i64 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2 (detected at run time; std caches the detection).
            return unsafe { bf16_dot_avx2(row, x) };
        }
    }
    bf16_dot_body(row, x)
}

/// The dot's ONE body ([`bf16_dot`]).
#[inline(always)]
fn bf16_dot_body(row: &[i16], x: &[i32]) -> i64 {
    let mut acc: i64 = 0;
    for (a, b) in row.iter().zip(x) {
        acc += (*a as i64) * (*b as i64);
    }
    acc
}

/// [`bf16_dot_body`] compiled with AVX2 enabled: the same source.
///
/// # Safety
/// Only on a CPU with AVX2 ([`bf16_dot`] checks it).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bf16_dot_avx2(row: &[i16], x: &[i32]) -> i64 {
    bf16_dot_body(row, x)
}

/// The weight rows a block holds while every input passes over it ([`matmul_bf16_many`]).
const BF16_ROW_BLOCK: usize = 8;

/// [`matmul_bf16`] for several inputs against ONE weight, in ONE parallel region: each worker takes a chunk of the
/// weight's rows (`par_chunks`, as `matmul_bf16`) and computes every input's dot on it, a block of
/// [`BF16_ROW_BLOCK`] rows at a time, so the weight is read once for all the inputs, not once each, and the threads are
/// spawned once. Every dot is [`bf16_dot`] of the same row and input, and every grid is `e_rows[r] + x.e`, so result
/// `j` equals `matmul_bf16(w, &xs[j])` element for element. Results in `xs`'s order.
pub(crate) fn matmul_bf16_many(w: &Int16Tensor, xs: &[Af1]) -> Vec<RawRows> {
    for x in xs {
        assert_eq!(w.cols, x.vals.len(), "matmul_bf16: dim mismatch");
    }
    let n = xs.len();
    if n == 0 {
        return Vec::new();
    }
    // Each chunk's dots, input-major: `d[j * m + (r - rg.start)]` is input j's dot with weight row r.
    let parts = kanonic_load::par::par_chunks(w.rows, |rg| {
        let m = rg.len();
        let mut d = vec![0i64; n * m];
        let mut r0 = rg.start;
        while r0 < rg.end {
            let r1 = (r0 + BF16_ROW_BLOCK).min(rg.end);
            for (j, x) in xs.iter().enumerate() {
                for r in r0..r1 {
                    d[j * m + (r - rg.start)] = bf16_dot(&w.q[r * w.cols..(r + 1) * w.cols], &x.vals);
                }
            }
            r0 = r1;
        }
        (rg, d)
    });
    let mut out: Vec<RawRows> = xs
        .iter()
        .map(|x| RawRows { dots: Vec::with_capacity(w.rows), grids: w.e_rows[..w.rows].iter().map(|&e| e + x.e).collect() })
        .collect();
    for (rg, d) in parts {
        let m = rg.len();
        for (j, o) in out.iter_mut().enumerate() {
            o.dots.extend_from_slice(&d[j * m..(j + 1) * m]);
        }
    }
    out
}

/// `a.0 · 2^a.1` against `b.0 · 2^b.1`, EXACTLY, for any two grids: by bit length plus grid first (two magnitudes whose
/// top bits sit at different powers of two are ordered by them), and only when those agree by an aligned comparison,
/// where the shift is the bit-length difference (< 64, so it fits 128 bits).
fn compare_magnitudes(a: (u64, i32), b: (u64, i32)) -> std::cmp::Ordering {
    let top = |(m, g): (u64, i32)| (64 - m.leading_zeros()) as i64 + g as i64;
    match top(a).cmp(&top(b)) {
        std::cmp::Ordering::Equal if a.1 >= b.1 => ((a.0 as u128) << (a.1 - b.1) as u32).cmp(&(b.0 as u128)),
        std::cmp::Ordering::Equal => (a.0 as u128).cmp(&((b.0 as u128) << (b.1 - a.1) as u32)),
        o => o,
    }
}

impl RawRows {
    /// Collect per-row results into AF1 (spec §4.1): the base from the EXACT largest magnitude over the rows, each row
    /// on its own grid, then every row's value re-encoded from its exact value. No row is shifted onto another's grid,
    /// so the store is exact for ANY spread of the rows' grids. (It aligned every row to the finest grid by a left shift
    /// in 128 bits, exact only while a row's bit length plus its shift stayed within 127, about a spread of 75 at the
    /// widest dot; past that it lost the row's top bits in every build and on the GPU alike, where the spec said exact.
    /// Wherever that alignment was exact the two give the same base and the same values: the same exact value is
    /// rounded to the same grid.)
    pub fn to_af1(&self, sites: &mut Sites) -> Af1 {
        let top = self
            .dots
            .iter()
            .zip(&self.grids)
            .filter(|(d, _)| **d != 0)
            .map(|(&d, &g)| (d.unsigned_abs(), g))
            .max_by(|&a, &b| compare_magnitudes(a, b));
        let Some((m, g)) = top else {
            return Af1 { vals: vec![0; self.dots.len()], e: AF1_ZERO_BASE };
        };
        let e = (ceil_log2_u128(m as u128) + g - 14).clamp(AF1_E_MIN, AF1_E_MAX);
        let b = e - AF1_BASE_OFFSET;
        let mut sat = 0u64;
        let vals = self.dots.iter().zip(&self.grids).map(|(&d, &g)| if d == 0 { 0 } else { kf19_encode_i128(d as i128, g, b, &mut sat) }).collect();
        sites.af1_store_sat += sat;
        sites.observe_amax("af1_store", m as f64 * (g as f64).exp2());
        Af1 { vals, e: b }
    }

    /// Rescale every row to a fixed grid `2^to` (one RNE per row). Used for
    /// the lm_head logits (fixed Q9.6) and other fixed-grid consumers.
    pub fn to_fixed(&self, to: i32) -> Vec<i64> {
        self.dots
            .iter()
            .zip(&self.grids)
            .map(|(&d, &g)| regrid_i64(d, g, to))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Fixed-grid conversions
// ---------------------------------------------------------------------------

/// Convert one exact value `x·2^from` to an i16 on grid `2^to` (RNE +
/// sat16). The saturation counter to increment is chosen by the caller
/// (different sites have different spec §10 classifications).
pub(crate) fn to_fixed_i16(x: i64, from: i32, to: i32, sat_counter: &mut u64) -> i16 {
    let q = regrid_i128(x as i128, from, to);
    if !(-32768..=32767).contains(&q) {
        *sat_counter += 1;
    }
    sat16(q.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
}

/// AF1 -> fixed Q6.9 per element (LUT input grid). Saturation counted under
/// `fixed_grid_sat`, attributed to `af1_q69` (a ⟨calib⟩ grid revision if it
/// fires).
///
/// The pre-clamp observation is not decoration: this was the one contributor
/// to the shared `fixed_grid_sat` total with no amax of its own, which is why
/// an attribution of 132 events to the KDA v store could once be
/// *argued* (the RMSNorm sites record pre-clamp amax below their rails) but
/// not *closed*.
pub fn af1_to_q69(x: &Af1, sites: &mut Sites) -> Vec<i16> {
    let mut ctr = 0u64;
    let mut amax_pre: i128 = 0;
    let out = x
        .vals
        .iter()
        .map(|&v| {
            amax_pre = amax_pre.max(regrid_i128(v as i128, x.e, -9).abs());
            to_fixed_i16(v as i64, x.e, -9, &mut ctr)
        })
        .collect();
    sites.add_fixed_grid_sat("af1_q69", ctr);
    sites.observe_amax_int("af1_q69_preclamp", amax_pre.min(i64::MAX as i128) as i64, -9);
    out
}

/// The KDA decay input `z = W_fb·(W_fa·x) + dt_bias` per channel, Q6.9 (spec §6.4): the f_b row's dot on its grid and
/// the per-tensor `dt_bias` value aligned to the finer of the two, RNE to Q6.9; a value leaving i16 is a LUT-domain
/// clamp (decision D2), then sat16. Moved verbatim from `Model::kda_step`, so the device port has a
/// machine function to be checked against.
pub fn kda_z9(zraw: &RawRows, dt: &Int16Tensor, sites: &mut Sites) -> Vec<i16> {
    let e_dt = dt.e_rows[0];
    let mut ctr = 0u64;
    // Each term moved to the finer grid by an EXACT left shift, checked: a shift that would lose a top bit panics by
    // name in every build. `check_kda_z9_exponents`, checked when a model loads, keeps every admitted input inside it.
    let exact_shl = |v: i128, s: i32| -> i128 {
        let y = if s < 128 { v << s } else { 0 };
        assert!(s < 128 && y >> s == v, "kda_z9: a shift of {s} would lose a top bit of {v} (spec §11: refused at load)");
        y
    };
    let z9: Vec<i16> = (0..zraw.dots.len())
        .map(|d| {
            let g = zraw.grids[d];
            let gm = g.min(e_dt);
            let sum = exact_shl(zraw.dots[d] as i128, g - gm) + exact_shl(dt.q[d] as i128, e_dt - gm);
            let q = regrid_i128_sat(sum, gm, -9); // clamped below: saturating at any grid, never a panic
            if !(-32768..=32767).contains(&q) {
                ctr += 1; // σ argument: LUT-domain clamp (decision D2)
            }
            sat16(q.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
        })
        .collect();
    sites.lut_domain_clamp += ctr;
    z9
}

/// **[`kda_z9`]'s alignment is exact for every input a checkpoint admits** (spec §11), checked once when a model loads
/// (`Model::new`). The f_b row's dot `d` sits on grid `e_r + b_x` (its row exponent plus the AF1 base of `f_a`'s output,
/// `b_x ∈ [AF1_E_MIN − 7, AF1_E_MAX − 7]`), `dt_bias` on its per-tensor `e_dt`. Whichever is coarser is shifted to the
/// other's grid, exactly while its bit length plus the shift stays within 127:
/// - the dot coarser: `|d| < 2^(15 + 22) · cols` (KF19 weights below 2^15, an AF1 input below 2^22), so
///   `e_r + (AF1_E_MAX − 7) − e_dt ≤ 127 − (37 + bitlen(cols))`;
/// - `dt_bias` coarser: `|dt| < 2^15`, so `e_dt − (e_r + AF1_E_MIN − 7) ≤ 127 − 16`.
///
/// A checkpoint that breaks either for some row is refused by name: inside the machine it would be a panic at some
/// inputs and not others (a rule that voids where an honest run is undefined). K3.1's own rows sit far inside.
pub(crate) fn check_kda_z9_exponents(e_rows_fb: &[i32], cols_fb: usize, e_dt: i32) -> Result<(), String> {
    let dot_bits = 37 + (usize::BITS - cols_fb.leading_zeros()) as i32;
    let (b_min, b_max) = (AF1_E_MIN - AF1_BASE_OFFSET, AF1_E_MAX - AF1_BASE_OFFSET);
    for (r, &e_r) in e_rows_fb.iter().enumerate() {
        if e_r + b_max - e_dt > 127 - dot_bits {
            return Err(format!("f_b row {r}: its exponent {e_r} sits {} above dt_bias's {e_dt}; the dot's shift onto dt_bias's grid could lose a top bit (spec §11: at most {})", e_r - e_dt, 127 - dot_bits - b_max));
        }
        if e_dt - (e_r + b_min) > 127 - 16 {
            return Err(format!("f_b row {r}: dt_bias's exponent {e_dt} sits {} above the row's {e_r}; its shift onto the dot's grid could lose a top bit (spec §11: at most {})", e_dt - e_r, 127 - 16 + b_min));
        }
    }
    Ok(())
}

/// **A KDA q/k convolution tap's exponent** (spec §11): the L2 input grid is `e_min + e_w − 15`, with `e_min` the
/// smallest of the three stored window bases and the current AF1's base, all in [−47, 17] (§8.1, §2.5); the L2's guard
/// requires it in [−120, 0], so `e_w ∈ [−58, −2]`. [`crate::model::Model::new`] refuses a checkpoint outside. The v tap
/// is NOT bound: it does not feed L2, and its product is below 2^118 independently of the tap exponent.
pub const CONV_TAP_E_MIN: i32 = -58;
pub const CONV_TAP_E_MAX: i32 = -2;

/// The check [`Model::new`] runs on every KDA layer's `q_conv1d`/`k_conv1d` tap exponent: [`CONV_TAP_E_MIN`] to
/// [`CONV_TAP_E_MAX`], by name.
pub(crate) fn check_conv_tap_exponents(e_w: i32, part: &str) -> Result<(), String> {
    if (CONV_TAP_E_MIN..=CONV_TAP_E_MAX).contains(&e_w) {
        Ok(())
    } else {
        Err(format!(
            "{part}_conv1d's exponent {e_w} is outside [{CONV_TAP_E_MIN}, {CONV_TAP_E_MAX}] (spec §11: the L2 input grid e_min + e_w − 15 must stay in [−120, 0] for every window base in [−47, 17])"
        ))
    }
}

/// The KDA decay α per (head, dk), Q0.16 (spec §6.4), from `z9` and the per-head `exp(A_log)` (Q4.11). Two
/// normative branches, selected by the config's `gate_lower_bound`:
/// - (a) present (K3.1, −5.0): `α = L_expg(−5·σ(exp(A_log)·z))`;
/// - (b) absent (the validation fixtures): `α = L_exp(−exp(A_log)·L_sp(z))`.
///
/// Moved verbatim from `Model::kda_step`.
pub fn kda_alpha(z9: &[i16], exp_a: &[i16], h_n: usize, dk: usize, branch_a: bool, luts: &Luts, sites: &mut Sites) -> Vec<u16> {
    let mut alpha = vec![0u16; h_n * dk];
    if branch_a {
        for h in 0..h_n {
            let ea = exp_a[h] as i64;
            for d in 0..dk {
                let prod = mulh_rne(z9[h * dk + d] as i64, ea, 11); // Q6.9
                let clamped = prod.clamp(-32768, 32767);
                if clamped != prod {
                    sites.lut_domain_clamp += 1; // D2: σ is flat out there
                }
                let sig = luts.sig(clamped as i16) as i64; // Q1.15
                let g312 = rshr(-5 * sig, 3); // exact −5, Q3.12 ∈ [−20479, 0]
                alpha[h * dk + d] = luts.expg(g312 as i16);
            }
        }
    } else {
        for h in 0..h_n {
            let ea = exp_a[h] as i64; // Q4.11
            for d in 0..dk {
                let sp = luts.sp(z9[h * dk + d]) as i64; // Q6.9, ≥ 0
                let g = -rshr(ea * sp, 10); // Q5.10, ≤ 0
                let clamped = g.max(-32768);
                if clamped != g {
                    sites.lut_domain_clamp += 1; // e^−32 ≈ 0: L_exp floor
                }
                alpha[h * dk + d] = luts.exp(clamped as i16);
            }
        }
    }
    alpha
}

/// The KDA β per head, `σ(W_b·x)` in Q1.15: the b row's dot RNE to Q6.9, a LUT-domain clamp counted. Moved verbatim
/// from `Model::kda_step`.
pub fn kda_beta(braw: &RawRows, h_n: usize, luts: &Luts, sites: &mut Sites) -> Vec<u16> {
    (0..h_n)
        .map(|h| {
            // The b row's grid is the checkpoint's; saturate at any grid (a bf16 word 0x7f00
            // gave shift 109 and panicked in both builds). The result is clamped below, so the sentinel is its value.
            let q = regrid_i128_sat(braw.dots[h] as i128, braw.grids[h], -9);
            let c = q.clamp(-32768, 32767);
            if c != q {
                sites.lut_domain_clamp += 1;
            }
            luts.sig(c as i16)
        })
        .collect()
}

/// The MoE aggregation (spec §6.6): the selected experts' AF1 outputs, each aligned to the floor grid
/// `max(g_min, g_top − AGG_ALIGN_DMAX)` over the NONZERO outputs (a right alignment of a nonzero value counted in
/// `agg_align_clamp`), summed with their Q1.15 weights exactly in i128, observed (`observe_agg`) and stored as AF1 on
/// `floor − 15`. Every output zero: the zero vector. Moved verbatim from `Model::moe_step`, so the device
/// port has a machine function to be checked against.
pub fn moe_aggregate(weights_q115: &[i64], expert_outs: &[Af1], dim: usize, sites: &mut Sites) -> Af1 {
    use crate::model::AGG_ALIGN_DMAX;
    let nz = |a: &&Af1| a.vals.iter().any(|&v| v != 0);
    let g_min = expert_outs.iter().filter(nz).map(|a| a.e).min();
    let g_top = expert_outs.iter().filter(nz).map(|a| a.e).max();
    let (Some(g_min), Some(g_top)) = (g_min, g_top) else {
        return af1_store_i128(&vec![0i128; dim], 0, sites);
    };
    let g_floor = g_min.max(g_top - AGG_ALIGN_DMAX);
    let mut acc = vec![0i128; dim];
    for (w, h) in weights_q115.iter().zip(expert_outs) {
        let sh = h.e - g_floor;
        for (a, &v) in acc.iter_mut().zip(&h.vals) {
            let aligned = if sh >= 0 {
                (v as i128) << sh as u32
            } else {
                if v != 0 {
                    sites.agg_align_clamp += 1;
                }
                crate::fx::rshr_i128(v as i128, (-sh) as u32)
            };
            *a += (*w as i128) * aligned;
        }
    }
    sites.observe_agg((g_top - g_min) as u32, &acc);
    af1_store_i128(&acc, g_floor - 15, sites)
}

/// The MoE tail's sum of the routed and the shared outputs: each aligned to `max(g_min, g_top − AGG_ALIGN_DMAX)` over the
/// NONZERO operands (a right alignment of a nonzero value counted in `agg_align_clamp`), added exactly, stored as AF1 on
/// that grid. Moved verbatim from `Model::moe_tail`.
pub fn moe_combine(routed: &Af1, shared: &Af1, sites: &mut Sites) -> Af1 {
    use crate::model::AGG_ALIGN_DMAX;
    let rz = routed.vals.iter().all(|&v| v == 0);
    let sz = shared.vals.iter().all(|&v| v == 0);
    let (gm, gt) = match (rz, sz) {
        (true, true) => (0, 0),
        (false, true) => (routed.e, routed.e),
        (true, false) => (shared.e, shared.e),
        (false, false) => (routed.e.min(shared.e), routed.e.max(shared.e)),
    };
    let gf = gm.max(gt - AGG_ALIGN_DMAX);
    let align = |v: i32, e: i32, sites: &mut Sites| -> i128 {
        let sh = e - gf;
        if sh >= 0 {
            (v as i128) << sh as u32
        } else {
            if v != 0 {
                sites.agg_align_clamp += 1;
            }
            crate::fx::rshr_i128(v as i128, (-sh) as u32)
        }
    };
    let combined: Vec<i128> = routed
        .vals
        .iter()
        .zip(&shared.vals)
        .map(|(&a, &b)| align(a, routed.e, sites) + align(b, shared.e, sites))
        .collect();
    af1_store_i128(&combined, gf, sites)
}

/// The AttnRes mix's arithmetic (spec §6.3) over `entries` (the snapshots, then p; all on the P grid) with the
/// precombined per-tensor weight: per entry `rms_scale`, the score `divRNE(dot·2^(20+e_w), s)` to Q5.10, the softmax
/// numerators, the aggregate over the RAW entries, stored back on the P grid (sat32 counted in `p_grid_sat`). Moved
/// verbatim from `Model::mix`, which keeps the capture.
pub fn mix_entries(entries: &[&[i64]], w: &Int16Tensor, luts: &Luts, sites: &mut Sites) -> Vec<i64> {
    let e_w = w.e_rows[0];
    let mut scores = Vec::with_capacity(entries.len());
    for v in entries {
        let s = rms_scale(v, crate::state::P_GRID, RMS_EPS_DEN, sites);
        let mut dot: i128 = 0;
        for (x, &wq) in v.iter().zip(&w.q[..]) {
            dot += (*x as i128) * (wq as i128);
        }
        // score·2^10 = dot·2^(P_GRID+e_w) / (s·2^(P_GRID−10))·… = dot·2^(20+e_w)/s (rms_scale gives s ≈ rms·2^(10−P_GRID)).
        let k = 20 + e_w;
        // A negative k is the exact rounded division, even where s·2^(−k) leaves the temporary type; a left shift
        // would panic in the checked build and return 1023 in release.
        let q = div_rne_shift(dot, s as i128, k);
        scores.push(q);
    }
    let ehat = softmax_numerators_q510(&scores, -10, luts, sites);
    let mixed = softmax_aggregate(&ehat, entries);
    let mut out = Vec::with_capacity(mixed.len());
    for m in mixed {
        let c = crate::fx::sat32(m) as i64;
        if c != m {
            sites.p_grid_sat += 1;
        }
        out.push(c);
    }
    out
}

/// Sigmoid/gate helper: AF1 -> Q6.9 -> `L_sig` -> Q1.15 (u16) per element.
pub fn sig_gate_q115(x: &Af1, luts: &Luts, sites: &mut Sites) -> Vec<u16> {
    af1_to_q69(x, sites).iter().map(|&v| luts.sig(v)).collect()
}

// ---------------------------------------------------------------------------
// eps constants (spec §6.2)
// ---------------------------------------------------------------------------

/// `eps_hat(k) = RNE(2^k / den)` computed exactly in u128 rational
/// arithmetic (decimal eps is not dyadic; the RNE rational rounding is exact
/// and deterministic). `den` is 10^5 or 10^6; k may be negative.
pub fn eps_hat(den: u128, k: i32) -> u128 {
    let (num, d) = if k >= 0 {
        assert!(k <= 110, "eps_hat: k out of proven range");
        (1u128 << k, den)
    } else {
        let s = (-k) as u32;
        if s >= 100 {
            return 0;
        }
        (1u128, den << s)
    };
    let q = num / d;
    let r = num % d;
    // RNE: round up iff r > d - r, tie to even q.
    if r > d - r || (r == d - r && q & 1 == 1) {
        q + 1
    } else {
        q
    }
}

// ---------------------------------------------------------------------------
// RMSNorm (spec §6.2: output canonical KF19 on base 2^-13; input per the norm-input rule)
// ---------------------------------------------------------------------------

/// **The norm-input grid floor** (spec §6.2, the norm-input rule; an allowed spec §10 site). Every norm reads its input on `g_in = max(g_rep, RMS_EPS_E_MIN)`, the VALUES
/// RNE-regridded there, and the RMS core computes `ε̂ = RNE(ε · 2^(20 − 2·g_in))` at that same grid. The core
/// REQUIRES `g ≥ RMS_EPS_E_MIN` (asserted in [`rms_scale_parts`]); it never clamps.
///
/// Why −28: at g = −28, `ε̂ ≤ 2^76/10^5 < 2^59.4`, and with the AF1 input
/// read at its exponent (\|x̂\| ≤ 2^14 where §2.5's exponent clamp does not bind, `< 2^15` where it does, so
/// `divRNE(Σx̂², D, 20) < 2^50`) the isqrt argument stays below 2^59.42.
///
/// **Do not floor only ε̂'s EXPONENT.** With Σx̂² left on the input grid, ε would be added in the wrong units below
/// −28 (effective ε·4^(e+28)), and where ε dominates, the output IS x/√ε, so that is a different function. Real K3.1
/// text reaches the floor (at layers 12 and 48).
pub const RMS_EPS_E_MIN: i32 = -28;

/// The RMSNorm ε, as its reciprocal: `ε = 1 / RMS_EPS_DEN = 10^−5`. ONE constant for every RMSNorm (the machine's
/// norms and the AttnRes mix); spec §6.2 and §12.
pub const RMS_EPS_DEN: u128 = 100_000;
/// The KDA L2 norm's ε, as its reciprocal: `ε = 1 / L2_EPS_DEN = 10^−6`; spec §6.2 and §12.
pub const L2_EPS_DEN: u128 = 1_000_000;

/// The isqrt-based scale of RMSNorm / the AttnRes score denominator:
/// `s = isqrt(divRNE(Σ x̂², D, 20) + eps_hat(20 − 2·max(e, E_EPS_MIN)))`, so
/// that `s ≈ rms(x) · 2^(10−e)` (spec §6.2). `eps_den` is 10^5 for
/// the model's 1e-5 eps. The input grid must be ≥ [`RMS_EPS_E_MIN`] (the norm-input rule: callers regrid first).
///
/// The divRNE is computed in u128 rational arithmetic (not [`div_rne`]) so
/// fine input grids (e.g. the exact-dot KDA read path at 2^-24, P at 2^-16)
/// stay inside proven bounds; ss ≤ 2^100 is asserted (spec §11).
pub(crate) fn rms_scale(vals: &[i64], e: i32, eps_den: u128, sites: &mut Sites) -> u128 {
    rms_scale_parts(vals, e, eps_den, sites).0
}

/// [`rms_scale`] and the `Σx²` it was computed from, as one call: `rms_scale` delegates here, so the
/// `sites.rms_eps_floor` count is incremented exactly once per call.
fn rms_scale_parts(vals: &[i64], e: i32, eps_den: u128, sites: &mut Sites) -> (u128, u128) {
    let (s, ss, _arg) = rms_scale_arg(vals, e, eps_den, sites);
    (s, ss)
}

/// [`rms_scale_parts`] and **the isqrt ARGUMENT** `v = divRNE(Σx̂², D, 20) + ε̂` it took the root of: `(s, Σx̂², v)`. ONE
/// implementation of the core. The site counters record `v`'s bit length per norm site, the headroom of the bound
/// spec §11 states.
pub fn rms_scale_arg(vals: &[i64], e: i32, eps_den: u128, sites: &mut Sites) -> (u128, u128, u128) {
    let d = vals.len() as u128;
    let mut ss: u128 = 0;
    for &v in vals {
        // Checked in every build: a sum that left u128 would wrap in a release build and pass the bound below.
        ss = ss.checked_add((v as i128 * v as i128) as u128).expect("rms_scale: Σx² leaves 128 bits");
    }
    assert!(ss < 1u128 << 100, "rms_scale: Σx² exceeds proven bound");
    // RNE(ss·2^20 / D), exact rational.
    let num = ss << 20;
    let (q, r) = (num / d, num % d);
    let v20 = if r > d - r || (r == d - r && q & 1 == 1) { q + 1 } else { q };
    // The norm-input rule: the core REQUIRES g ≥ RMS_EPS_E_MIN (callers regrid there first, `rmsnorm`, `norm_input`),
    // so ε̂ is computed at the grid Σx̂² is on. A clamp here would hide a misplaced ε: assert, never clamp.
    let _ = &sites;
    assert!(e >= RMS_EPS_E_MIN, "rms_scale: input grid {e} below RMS_EPS_E_MIN = {RMS_EPS_E_MIN}; regrid first");
    let v = v20 + eps_hat(eps_den, 20 - 2 * e);
    (isqrt_u128(v), ss, v)
}

/// The norm outputs' grid: **the KF19 base**, `2^-13`, each value a canonical KF19 wide value (`m·2^x`, range ±512).
/// A fixed 16-bit grid overflowed on real K3.1 text; on K3.1, every RMSNorm and LayerNorm output is bounded by its
/// weights alone at ≤ 321.5, inside ±512.
pub const RMS_OUT_GRID: i32 = KF19_BASE;

/// RMSNorm (spec §6.2): input exact values on grid `2^e`, spec §3.2's
/// per-tensor weight `(ŵ, e_w)`, output canonical KF19 values (i32) on [`RMS_OUT_GRID`].
///
/// Step 4 shift bookkeeping (this code is the normative pseudocode):
/// `y·2^-t = x̂ŵ·2^(e+e_w−t) / (s·2^(e−10)) = x̂ŵ·2^(e_w+10−t) / s` with
/// `t = RMS_OUT_GRID`, hence one `divRNE(x̂_j·ŵ_j, s, e_w+10−t)` per element
/// (denominator pre-shifted when the exponent is negative — exact). sat16
/// counted under `fixed_grid_sat`; per-site amax recorded under `site`.
pub fn rmsnorm(vals: &[i64], e: i32, w: &Int16Tensor, site: &str, sites: &mut Sites) -> Vec<i32> {
    // The norm-input rule, clause 2: no norm input grid is finer than RMS_EPS_E_MIN. The VALUES move (RNE), so ε̂ is
    // added in the units it is computed in. Counted at a spec §10 site (allowed: exact to within one output step).
    if e < RMS_EPS_E_MIN {
        sites.rms_eps_floor += 1;
        let v: Vec<i64> = vals.iter().map(|&x| regrid_i64(x, e, RMS_EPS_E_MIN)).collect();
        return rmsnorm(&v, RMS_EPS_E_MIN, w, site, sites);
    }
    assert_eq!(w.rows, 1, "rmsnorm: weight must be per-tensor");
    assert_eq!(w.cols, vals.len(), "rmsnorm: dim mismatch");
    let (s, _, v) = rms_scale_arg(vals, e, RMS_EPS_DEN, sites);
    sites.observe_norm_isqrt(site, v); // the isqrt argument's headroom, per norm site
    if s == 0 {
        return vec![0; vals.len()];
    }
    let e_w = w.e_rows[0];
    let k = e_w + 10 - RMS_OUT_GRID;
    let mut amax_q: i64 = 0;
    let mut ctr = 0u64;
    let out = vals
        .iter()
        .zip(&w.q[..])
        .map(|(&x, &wq)| {
            let prod = (x as i128) * (wq as i128);
            // The exact value on the BASE grid (x = 0), observed before the store: a pre-clamp reading.
            let q0 = if k >= 0 {
                div_rne(prod, s as i128, k as u32)
            } else {
                div_rne(prod, (s as i128) << ((-k) as u32), 0)
            };
            amax_q = amax_q.max(q0.abs());
            // The KF19 store from the exact rational — never from `q0`, which is already rounded.
            kf19_encode_div(prod, s as i128, k, &mut ctr)
        })
        .collect();
    // `rms_out` counts KF19 saturations (beyond ±512): a forbidden `fixed_grid_sat` site.
    sites.add_fixed_grid_sat("rms_out", ctr);
    // `amax_q` is recorded BEFORE the store, so this site already had the
    // pre-clamp reading `af1_to_q69` lacked, so an attribution of saturation events can rule RMSNorm out by
    // measurement rather than by assumption.
    sites.observe_amax_int(site, amax_q, RMS_OUT_GRID);
    out
}

/// **LayerNorm with weight AND bias** (Kimi K3.1's DSA indexer key norm,
/// spec §6.5), as the normative RMSNorm of
/// the CENTERED vector, plus the bias.
///
/// `c_j = n·x̂_j − Σx̂` is exact and equals `(x_j − μ)·2^(−e + log2 n)`, a
/// power-of-two grid BECAUSE `n` is a power of two (asserted; the config
/// refuses any other `index_head_dim`). Since `mean((x − μ)²) = var`,
/// `rmsnorm(c, e − log2 n, w)` IS `(x − μ)/√(var + ε)·w` on `RMS_OUT_GRID`,
/// with the same ε (1e-5) and the same rounding as every RMSNorm in the
/// machine. The bias is then aligned from its per-tensor grid to
/// `RMS_OUT_GRID` (RNE) and added, saturating to i16 (counted).
pub(crate) fn layernorm_bias(vals: &[i64], e: i32, w: &Int16Tensor, b: &Int16Tensor, site: &str, sites: &mut Sites) -> Vec<i32> {
    let n = vals.len();
    assert!(n.is_power_of_two(), "layernorm_bias: dim {n} is not a power of two");
    assert_eq!((b.rows, b.cols), (1, n), "layernorm_bias: bias must be per-tensor, length n");
    let lg = n.trailing_zeros() as i32;
    let s: i128 = vals.iter().map(|&v| v as i128).sum();
    let c: Vec<i64> = vals
        .iter()
        .map(|&v| i64::try_from((n as i128) * (v as i128) - s).expect("layernorm_bias: centered value exceeds i64"))
        .collect();
    let y = rmsnorm(&c, e - lg, w, site, sites);
    let e_b = b.e_rows[0];
    let mut out_sat = 0u64;
    // `KF19(y + RNE_base(β))`. `y` is the KF19 norm output; β is aligned to the base grid (RNE,
    // no rail: |β| is a weight), and the exact sum on the base grid is re-encoded — the sum of a KF19 value and a
    // base-grid one is not canonical in general. A second rounding happens only where `|y + β| ≥ 4` (x ≥ 1), and it
    // is the definition, deterministic.
    let out = y
        .iter()
        .zip(&b.q[..])
        .map(|(&yv, &bq)| {
            // The bias's grid is the checkpoint's; the sum is re-encoded below with the KF19 store's saturation, so
            // the aligned bias saturates too.
            let ba = regrid_i128_sat(bq as i128, e_b, RMS_OUT_GRID);
            kf19_encode_i128((yv as i128).saturating_add(ba), RMS_OUT_GRID, RMS_OUT_GRID, &mut out_sat)
        })
        .collect();
    sites.add_fixed_grid_sat("ln_bias_out", out_sat);
    out
}

/// **Spec §6.5: one cached position's DSA indexer score, exact**:
/// `Σ_h ŵ_h · max(0, Σ_j q̂_{h,j} · k̂_j)`.
/// The engines' `d^-1/2 · H^-1/2` is omitted: positive and common to every
/// position, it cannot move the selection, which is the score's only use.
/// No rounding in the score's own arithmetic (the stored query and weight are rounded ONCE by [`dsa_in16`]), so two
/// positions tie exactly when their integers do.
/// **Bound, sufficient AND a domain rule (spec §11):** each term has two factors
/// below 2^15 (`|q̂|, |ŵ| ≤ 32767`) and one below 2^21 (`|k̂|`), so `< H·d·2^51` — `< 2^63` at K3.1's `H·d = 2^12`.
/// A key magnitude below 2^15 **suffices** for the smaller 2^57 bound (a key of 32,768 still fits); with POSITIVE
/// `q̂` and `ŵ` (both 32767) and `k̂ = 65,536` the score CAN ATTAIN 2.88e17, above 2^57 and inside i64 (a sign flip on
/// either gives 0 or −288,212,784,234,102,784). The bound does not arise from the score: it is the machine's DOMAIN.
/// A stored key outside `|k̂| · H · d · 2^30 < 2^63` is refused — [`dsa_score_checked`] returns `None`, and the state
/// and pre-state parsers check [`dsa_key_in_domain`] before a score is computed. The function also checks the shapes,
/// each product and both accumulations (all `i128`), and the final conversion.
///
/// **`q̂` and `ŵ` are [`dsa_in16`] of the STORED values** (floating-base KF19), so
/// `|q̂|, |ŵ| ≤ 32767` as before; `k̂` is the stored `idx_k` (fixed-base KF19, wide `< 2^22`) — measured ≤ 2^16.7 on
/// real text. Spec §11 states the bound as sufficient AND as this machine's DOMAIN:
/// the state parser, the referee's pre-state and [`dsa_score_checked`] refuse a key outside it as a typed VOID.
pub fn dsa_score(q: &[i32], w: &[i32], k: &[i32], heads: usize, d: usize) -> i64 {
    assert!(dsa_shape_ok(q.len(), w.len(), k.len(), heads, d), "dsa_score: shapes");
    assert!(
        k.iter().all(|&v| dsa_key_in_domain(v as i64, heads, d)),
        "dsa_score: the indexer key is outside the §11 domain"
    );
    let wide = |v: &[i32]| v.iter().map(|&x| x as i64).collect::<Vec<i64>>();
    dsa_score_checked(&wide(q), &wide(w), &wide(k), heads, d).expect("dsa_score: exceeds i64, the §6.2′ bound")
}

/// **The scorer's shape, CHECKED**: positive dimensions, `q` of `heads · d` with the product
/// computed checked (a wrapped product must not match a short `q`), `w` of `heads`, `k` of `d`. With `d = 0` the key is
/// empty, the domain check iterates nothing, and the score of no product would read as `Some(0)`.
pub(crate) fn dsa_shape_ok(q: usize, w: usize, k: usize, heads: usize, d: usize) -> bool {
    heads > 0 && d > 0 && heads.checked_mul(d) == Some(q) && w == heads && k == d
}

/// The §11 domain of a stored DSA indexer key at `heads × d`: `|k̂| · H · d · 2^30 < 2^63`. It is SUFFICIENT for one
/// score to fit an i64 and it is the machine's DOMAIN: a state or a referee's pre-state that holds a key outside it is
/// VOID, and [`dsa_score_checked`] refuses it (spec §11 states it as both).
pub fn dsa_key_in_domain(k: i64, heads: usize, d: usize) -> bool {
    if heads == 0 || d == 0 {
        return false;
    }
    if k == 0 {
        return true;
    }
    // `|k| · H · d · 2^30 < 2^63`, evaluated with CHECKED u128 products: a huge dimension product must not wrap into a
    // false "in domain" (i128 wrapped for H = d = 2^20 and |k| = 2^60).
    let Some(denom) = (heads as u128).checked_mul(d as u128).and_then(|v| v.checked_mul(1u128 << 30)) else {
        return false;
    };
    (k.unsigned_abs() as u128).checked_mul(denom).is_some_and(|p| p < (1u128 << 63))
}

/// **An indexer key entering the state, CHECKED against the §11 domain:** every element satisfies [`dsa_key_in_domain`]
/// at `heads × d`, or this panics with the scorer's own message ([`dsa_scores`]). The machine calls it where a key is
/// made (`Model::dsa_key`), in a full pass and in a replay's state-only pass alike. No party's value reaches it on the
/// published checkpoint (spec §11): in a referee the panic is the referee's failure (`RefereeFailure::Unexpected`),
/// never a ruling, a void or a halt.
pub(crate) fn dsa_key_checked(k: Vec<i32>, heads: usize, d: usize) -> Vec<i32> {
    assert!(
        k.iter().all(|&v| dsa_key_in_domain(v as i64, heads, d)),
        "dsa_score: the indexer key is outside the §11 domain"
    );
    k
}

/// **The indexer's op-input format** (spec §6.5). `q_I` and
/// `w_I` are STORED as floating-base KF19 — wide values at the base `e − 7`, `|v| ≤ 32767·2^7` — and the score reads
/// each as its 16-bit mantissa at the AF1 exponent `e`: `RNE(v / 2^7)`, which is `≤ 32767` in magnitude with no clamp
/// (the rail `32767·2^7` rounds to 32767). A format of the op's INPUT, like MXFP8 for the experts: the stored values do
/// not change, and the score stays in i64 where the wide values would reach ≈ 2^72 at K3.1.
pub fn dsa_in16(v: i64) -> i64 {
    regrid_i128(v as i128, 0, AF1_BASE_OFFSET) as i64
}

/// [`dsa_score_checked`]'s ARITHMETIC WITHOUT the §11 domain check. The GPU vectors' writer uses it to tell the i64
/// rail apart: the rail's keys are deliberately outside the domain, so the domain-checked scorer refuses them all. The
/// writer then records the flag the device must match as the domain refusal OR this arithmetic's `None`, combined.
/// A protocol caller uses [`dsa_score_checked`].
pub fn dsa_score_arith(q: &[i64], w: &[i64], k: &[i64], heads: usize, d: usize) -> Option<i64> {
    if !dsa_shape_ok(q.len(), w.len(), k.len(), heads, d) {
        return None;
    }
    let q16: Vec<i128> = q.iter().map(|&v| dsa_in16(v) as i128).collect();
    let w16: Vec<i128> = w.iter().map(|&v| dsa_in16(v) as i128).collect();
    dsa_accumulate(&q16, &w16, k, heads, d)
}

/// **The score's accumulation**, over the query's and the weights' op inputs already derived (`q16 = dsa_in16(q)`,
/// `w16 = dsa_in16(w)`): `Σ_h w16[h] · max(0, Σ_j q16[h·d + j] · k[j])` in checked i128, `None` past any partial sum or
/// past i64. The ONE implementation of the arithmetic: [`dsa_score_arith`] derives the inputs per call, [`dsa_scores`]
/// once a pass. The caller has checked the shape.
fn dsa_accumulate<K: Copy + Into<i128>>(q16: &[i128], w16: &[i128], k: &[K], heads: usize, d: usize) -> Option<i64> {
    let mut acc: i128 = 0;
    for h in 0..heads {
        let mut dot: i128 = 0;
        for j in 0..d {
            dot = dot.checked_add(q16[h * d + j].checked_mul(k[j].into())?)?;
        }
        acc = acc.checked_add(w16[h].checked_mul(dot.max(0))?)?;
    }
    i64::try_from(acc).ok()
}

/// **Every cached position's score in one pass** (spec §6.5): exactly [`dsa_score`] on each row, with the same shape
/// assertion, the same §11 domain assertion per key, the same messages and the same arithmetic ([`dsa_accumulate`]).
/// The difference is that the query's and the weights' op inputs are derived ONCE, not per row, and the rows are scored
/// in parallel. A worker's panic is re-raised with its payload (`kanonic_load::par`), so an out-of-domain key panics
/// with its own message, as [`dsa_score`] does. The referee measured the per-row form at ~16 µs a row on 16 threads,
/// so 17 s a pass at 1 M cached positions.
pub fn dsa_scores(q: &[i32], w: &[i32], keys: &[Vec<i32>], heads: usize, d: usize) -> Vec<i64> {
    assert!(dsa_shape_ok(q.len(), w.len(), d, heads, d), "dsa_score: shapes");
    let q16: Vec<i128> = q.iter().map(|&v| dsa_in16(v as i64) as i128).collect();
    let w16: Vec<i128> = w.iter().map(|&v| dsa_in16(v as i64) as i128).collect();
    let parts = kanonic_load::par::par_chunks_min(keys.len(), 1024, |rg| {
        keys[rg]
            .iter()
            .map(|k| {
                assert!(dsa_shape_ok(q.len(), w.len(), k.len(), heads, d), "dsa_score: shapes");
                assert!(
                    k.iter().all(|&v| dsa_key_in_domain(v as i64, heads, d)),
                    "dsa_score: the indexer key is outside the §11 domain"
                );
                dsa_accumulate(&q16, &w16, k, heads, d).expect("dsa_score: exceeds i64, the §6.2′ bound")
            })
            .collect::<Vec<i64>>()
    });
    parts.concat()
}

/// [`dsa_score_arith`] with the §11 DOMAIN: `None` on a shape mismatch (including a zero dimension), a stored key
/// outside the domain, or a score
/// (or any partial sum) past its integer type. ONE implementation of the score's arithmetic: the machine's
/// [`dsa_score`] and the GPU engine call it, so nothing restates it.
pub fn dsa_score_checked(q: &[i64], w: &[i64], k: &[i64], heads: usize, d: usize) -> Option<i64> {
    if !dsa_shape_ok(q.len(), w.len(), k.len(), heads, d) {
        return None;
    }
    // The §11 domain: an out-of-domain stored key is refused, never computed. The state and pre-state
    // parsers check it earlier; this is the scorer's own refusal for a direct caller.
    if k.iter().any(|&v| !dsa_key_in_domain(v, heads, d)) {
        return None;
    }
    dsa_score_arith(q, w, k, heads, d)
}

/// **Spec §6.5: `S_t`**: every position when there are at most `k`, else the `k`
/// first in (score DESC, position ASC). The tie order is the router's (spec §6.6)
/// lower-index rule extended to positions. Returned ascending, the order the
/// attention aggregates in (integer sums, so the order is not load-bearing).
pub(crate) fn dsa_topk(scores: &[i64], k: usize) -> Vec<usize> {
    let n = scores.len();
    if n <= k {
        return (0..n).collect();
    }
    // A partial selection, not a sort: (score DESC, position ASC) is a TOTAL order (positions differ), so the
    // k first under it are one set, whichever algorithm finds them.
    let mut idx: Vec<usize> = (0..n).collect();
    if k > 0 {
        idx.select_nth_unstable_by(k - 1, |&a, &b| scores[b].cmp(&scores[a]).then(a.cmp(&b)));
    }
    let mut s = idx[..k].to_vec();
    s.sort_unstable();
    s
}

/// **Spec §6.5, the selection as a THRESHOLD:** `tau` is the k-th score in (score desc) order,
/// or [`DSA_TAU_ALL`] when every position is selected (`n ≤ k`).
#[cfg(test)]
pub(crate) const DSA_TAU_ALL: i64 = i64::MIN;

#[cfg(test)]
pub(crate) fn dsa_threshold(scores: &[i64], k: usize) -> i64 {
    if scores.len() <= k {
        return DSA_TAU_ALL;
    }
    let mut sorted = scores.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    sorted[k - 1]
}

/// The prefix counts against `tau` and the members: `gt[i] = #{s < i : score_s
/// > tau}`, `eq[i] = #{s < i : score_s == tau}` (both `n + 1` long), and `s ∈ S
/// ⇔ score_s > tau ∨ (score_s = tau ∧ eq[s] < k − gt[n])`, ascending. With
/// `tau = dsa_threshold(scores, k)` this is [`dsa_topk`] exactly (the bundle's
/// `the_threshold_protocol_is_dsa_topk`); with any other `tau` it is what a
/// machine selecting by that threshold would emit.
pub(crate) fn dsa_select_by_threshold(scores: &[i64], k: usize, tau: i64) -> (Vec<i64>, Vec<i64>, Vec<usize>) {
    let n = scores.len();
    let mut gt = Vec::with_capacity(n + 1);
    let mut eq = Vec::with_capacity(n + 1);
    gt.push(0i64);
    eq.push(0i64);
    for &sc in scores {
        gt.push(gt[gt.len() - 1] + i64::from(sc > tau));
        eq.push(eq[eq.len() - 1] + i64::from(sc == tau));
    }
    let need = k as i64 - gt[n];
    let sel = (0..n).filter(|&s| scores[s] > tau || (scores[s] == tau && eq[s] < need)).collect();
    (gt, eq, sel)
}

/// **Spec §6.6, one router score**: the gate dot regridded to Q6.9 (RNE), clamped to i16, then `L_sig` to Q1.15. Returns
/// `(r, clamped)`; the caller counts `clamped` (`Sites::lut_domain_clamp`). ONE implementation: `moe_step` and the
/// GPU engine call it, and `spec/router_vectors.txt` tests it.
pub fn router_score(dot: i64, grid: i32, luts: &Luts) -> (i64, bool) {
    let q = compute_router_q69(dot, grid);
    let c = q.clamp(-32768, 32767);
    (luts.sig(c as i16) as i64, c != q)
}

/// The router score's Q6.9 value before its clamp, `RNE(dot · 2^(grid + 9))`: [`router_score`]'s first step (the
/// conformance vectors compare it too).
pub(crate) fn compute_router_q69(dot: i64, grid: i32) -> i128 {
    // The gate row's grid is the checkpoint's; the caller clamps.
    regrid_i128_sat(dot as i128, grid, -9)
}

/// **Spec §6.6, the routing choice**: the first `k` experts in (`r + b̂` descending, expert index ascending), in RANK order.
pub fn router_select(r: &[i64], bias: &[i64], k: usize) -> Vec<usize> {
    assert_eq!(r.len(), bias.len(), "router_select: r and the bias differ in length");
    let mut idx: Vec<usize> = (0..r.len()).collect();
    idx.sort_by(|&a, &b| (r[b] + bias[b]).cmp(&(r[a] + bias[a])).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

/// **Spec §6.6, the routing weights**: `divRNE(r_i, Σ_sel r + 1, 15)` per selected expert (the +1 is the ε̂g guard) when
/// `renormalize`, else the raw `r_i`. `routed_scaling_factor` = 1.0 is the pinned identity.
pub fn router_weights(r: &[i64], sel: &[usize], renormalize: bool) -> Vec<i64> {
    if renormalize {
        let denom: i64 = sel.iter().map(|&i| r[i]).sum::<i64>() + 1;
        sel.iter().map(|&i| div_rne(r[i] as i128, denom as i128, 15)).collect()
    } else {
        sel.iter().map(|&i| r[i]).collect()
    }
}

/// RMSNorm over an AF1 vector: the norm-input rule's clause 1 ([`norm_input`]), then [`rmsnorm`]. `weight` is the norm
/// weight's tensor name; it must be one [`norm_input_is_af1`] lists. A new AF1-input norm missing from that table
/// PANICS here instead of silently reading its input at the storage base .
pub fn rmsnorm_af1(x: &Af1, w: &Int16Tensor, weight: &str, site: &str, sites: &mut Sites) -> Vec<i32> {
    assert!(norm_input_is_af1(weight), "rmsnorm_af1: `{weight}` is not an AF1-input norm in norm_input_is_af1");
    let wide: Vec<i64> = x.vals.iter().map(|&v| v as i64).collect();
    let (v, g, floored) = norm_input(weight, &wide, x.e);
    if floored {
        sites.rms_eps_floor += 1;
    }
    rmsnorm(&v, g, w, site, sites)
}

/// LayerNorm (with bias) over an AF1 vector: the norm-input rule's clause 1 ([`norm_input`]), then [`layernorm_bias`].
/// The machine's DSA indexer key.
pub(crate) fn layernorm_af1(x: &Af1, w: &Int16Tensor, b: &Int16Tensor, weight: &str, site: &str, sites: &mut Sites) -> Vec<i32> {
    assert!(norm_input_is_af1(weight), "layernorm_af1: `{weight}` is not an AF1-input norm in norm_input_is_af1");
    let wide: Vec<i64> = x.vals.iter().map(|&v| v as i64).collect();
    let (v, g, floored) = norm_input(weight, &wide, x.e);
    if floored {
        sites.rms_eps_floor += 1;
    }
    layernorm_bias(&v, g, w, b, site, sites)
}

/// **The norm-input rule's TYPE table** (spec §6.2): which norms read an AF1
/// (floating-base KF19) vector. ONE function, called by the machine (via [`rmsnorm_af1`] and the DSA indexer's
/// LayerNorm) AND by the referee, which derives the type from the leaf's `weight_tensor`, a field its statement already
/// binds. Every other norm reads a fixed-grid input (the P grid, the KDA head's 2^-24, the MLA cache).
pub(crate) fn norm_input_is_af1(weight: &str) -> bool {
    weight.ends_with("routed_expert_norm.weight")
        || weight.ends_with("q_a_layernorm.weight")
        || weight.ends_with("indexer.k_norm.weight")
}

/// **The norm-input rule** (spec §6.2): the input grid `g_in = max(g_rep, RMS_EPS_E_MIN)`, with `g_rep` the AF1
/// EXPONENT (`stored + AF1_BASE_OFFSET`) for an AF1-input norm ([`norm_input_is_af1`]) and `stored` otherwise. The
/// values are RNE-regridded ONCE from the stored grid. Returns `(values, g_in, floored)`, where `floored` = the −28
/// floor bound (an allowed spec §10 site). The machine and its site counters (`sites.rs`) call this; nothing restates it.
pub(crate) fn norm_input(weight: &str, vals: &[i64], stored: i32) -> (Vec<i64>, i32, bool) {
    let rep = if norm_input_is_af1(weight) { stored + AF1_BASE_OFFSET } else { stored };
    let g = rep.max(RMS_EPS_E_MIN);
    let v = if g == stored { vals.to_vec() } else { vals.iter().map(|&x| regrid_i64(x, stored, g)).collect() };
    (v, g, rep < RMS_EPS_E_MIN)
}

// ---------------------------------------------------------------------------
// L2-norm (KDA q/k) and the q-scale constant
// ---------------------------------------------------------------------------

/// eps 1e-6 on the fixed Σx̂² working grid 2^-38: RNE(2^38 / 10^6) = 274878,
/// exact-rational.
#[cfg(test)]
const L2_EPS_GRID38: u128 = 274_878;

/// L2-normalize a fixed-grid i16 vector (grid `2^g`) to Q0.15: `Σx̂²` (grid `2^2g`) is left-shifted to the fixed working grid
/// 2^-38 (shift `38 + 2g`, exact; a grid-independent working grid, so the 1e-6 ε̂ is one pinned constant), `s = isqrt(Σx̂²·2^(38+2g) + ε̂) ≈ ‖x‖·2^19`, then per
/// element `divRNE(x̂, s, 34+g)` (derivation: `y·2^15 = x̂·2^(g+15+19)/s`).
/// |y| ≤ 1 can round to 32768 → saturates to 32767, deterministic
/// (counted under `l2norm_round_sat`, an allowed site).
#[cfg(test)]
pub(crate) fn l2norm_q015(x: &[i16], g: i32, sites: &mut Sites) -> Vec<i16> {
    assert!((-19..=0).contains(&g), "l2norm_q015: grid out of proven range");
    let sh = (38 + 2 * g) as u32;
    let mut ss: u128 = 0;
    for &v in x {
        ss += (v as i128 * v as i128) as u128;
    }
    let s = isqrt_u128((ss << sh) + L2_EPS_GRID38);
    if s == 0 {
        return vec![0; x.len()];
    }
    let k = (34 + g) as u32;
    x.iter()
        .map(|&v| {
            let q = div_rne(v as i128, s as i128, k);
            if !(-32768..=32767).contains(&q) {
                sites.l2norm_round_sat += 1;
            }
            sat16(q)
        })
        .collect()
}

/// L2-normalize an exact-grid i64 vector (grid `2^g`, g possibly very
/// negative — the conv+SiLU exact product grid of spec §6.4
/// revision) to Q0.15. Normative formula unchanged: `s = isqrt(Σx̂² + ε̂)`
/// with `ε̂ = RNE(2^(−2g)/10^6)` (exact rational RNE in u128), then per
/// element `y = divRNE(x̂·2^15, s)`. Scale-invariant: no store, no
/// alignment, no precision loss from the fine grid.
pub fn l2norm_q015_exact(x: &[i128], g: i32, sites: &mut Sites) -> Vec<i16> {
    assert!(g <= 0 && g >= -120, "l2norm_q015_exact: grid out of proven range");
    // Normative renormalization: RNE right-shift to ≤ 46 bits of magnitude
    // (window-exponent realignment can inflate the exact grid arbitrarily;
    // l2norm is scale-invariant and the ≤ 2^-46 relative perturbation is
    // ~2^31 below the Q0.15 output quantum).
    let amax = x.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    let bl = 128 - amax.leading_zeros() as i32;
    let sh = (bl - 46).max(0);
    let g2 = g + sh;
    // Reachability survey: the max renorm shift, and the min g2 recorded as max(-g2). The ε̂ band k ≥ 127 is
    // g2 ≤ −64, where spec §6.2 fixes ε̂ = 2^127 − 1: honest data stays below 64 ("l2norm_neg_g2", measured ≤ 47),
    // and a crafted state's windows can reach it.
    sites.observe_amax_int("l2norm_sh", sh as i64, 0);
    sites.observe_amax_int("l2norm_neg_g2", (-g2).max(0) as i64, 0);
    let xs: Vec<i64> = x
        .iter()
        .map(|&v| i64::try_from(regrid_i128(v, g, g2)).expect("l2norm renorm: fits i64 by construction"))
        .collect();
    let mut ss: u128 = 0;
    for &v in &xs {
        ss += (v as i128 * v as i128) as u128;
    }
    // ε̂ = RNE(2^(−2g2)/10^6): exact rational rounding (decimal is not dyadic).
    let eps = if g2 < 0 {
        let k = (-2 * g2) as u32;
        if k >= 20 && k < 127 {
            let num: u128 = 1u128 << k;
            let q = num / L2_EPS_DEN;
            let r = num % L2_EPS_DEN;
            let half = L2_EPS_DEN / 2; // L2_EPS_DEN is even, so r = half is the exact tie
            q + u128::from(r > half || (r == half && q & 1 == 1))
        } else if k >= 127 {
            u128::MAX >> 1 // spec §6.2: 2^127 − 1 from k = 127 on (out of honest reach; crafted windows reach it)
        } else {
            0
        }
    } else {
        0 // grid ≥ 1: 1e-6 is below one ulp of the squared grid
    };
    let s = isqrt_u128(ss + eps);
    if s == 0 {
        // Same survey: does the all-zero head (s = 0) branch ever run on
        // honest data? It decides whether that branch can be tested on honest data at all.
        sites.observe_amax_int("l2norm_zero_head", 1, 0);
        return vec![0; x.len()];
    }
    xs.iter()
        .map(|&v| {
            let q = div_rne(v as i128, s as i128, 15);
            if !(-32768..=32767).contains(&q) {
                sites.l2norm_round_sat += 1;
            }
            sat16(q)
        })
        .collect()
}

/// `RNE(2^15/√n)` computed by integer isqrt (no float): with
/// `S = isqrt(n·2^80) = ⌊2^40·√n⌋`, returns `divRNE(S, n·2^40, 15)
/// = RNE(S·2^(15−40)/n) ≈ RNE(2^15/√n)`; the inner floor error is < 2^-40
/// relative, far below the final RNE step, so the result equals the
/// correctly rounded constant for every model dimension in use.
pub fn inv_sqrt_q15(n: usize) -> i64 {
    let s = isqrt_u128((n as u128) << 80);
    div_rne(s as i128, (n as i128) << 40, 15)
}

// ---------------------------------------------------------------------------
// conv4 + SiLU (KDA short convolution)
// ---------------------------------------------------------------------------

/// Output grid of [`conv4_silu`]: **the KF19 base**, `2^-13`; the KDA `v` store is a canonical KF19 wide value
/// (range ±512). A trained model drives this store to a pre-clamp peak of about 11.5, past a 16-bit Q3.12 rail.
/// `V_TO_SK_ALIGN` follows by derivation.
///
/// The op is SiLU = x·σ(x) with the σ *argument* quantized to Q6.9 for `L_sig` (σ is 1/4-Lipschitz: argument
/// quantization costs ≤ 2^-11 abs) and the *exact* conv sum as the x factor, then one RNE to the store grid (spec
/// §6.4). Rounding the conv output to Q6.9 first would cost 8–9% RMS relative error on small layer-0 pre-activations
/// (amax ≈ 0.04), which the downstream L2 norm amplifies to unit scale.
pub const CONV_SILU_GRID: i32 = KF19_BASE;

/// Working grid of the KDA `sk`/`δ` pair (spec §6.4).
pub const KDA_SK_GRID: i32 = -17;

/// L2-normalized `k̂`/`q̂` grid (Q0.15).
pub const KDA_KN_GRID: i32 = -15;

/// Right-shift taking the exact `Sᵀk` dot onto [`KDA_SK_GRID`]. The dot of a
/// state element ([`KDA_STATE_GRID`]) with a `k̂` element ([`KDA_KN_GRID`])
/// lands on their sum, so the shift is fixed by the three grids and is not a
/// free parameter either — same lesson as [`V_TO_SK_ALIGN`], other side of the
/// same expression. The assert below is what makes a mistake in this derivation a build failure rather than a silently
/// mis-scaled recurrence.
pub const SK_RSHR: u32 = {
    let s = KDA_SK_GRID - (KDA_STATE_GRID + KDA_KN_GRID);
    assert!(s > 0, "sk shift direction");
    assert!(s == 14, "sk shift changed — the recurrence scale moved with it");
    s as u32
};

/// Left-shift that aligns a v element ([`CONV_SILU_GRID`]) onto the `sk`/`δ`
/// grid ([`KDA_SK_GRID`]) in `δ = β·((v << ALIGN) − sk)`.
///
/// **Derived, not restated, and the derivation is the point.** A restated shift is the defect MLA once had at the
/// other attention site: `k_pass` and `k_rot` summed across a two-bit grid difference as raw integers, a 4×
/// nope-vs-rope misweight that only an element-level check caught. The fix there (`KR_ALIGN` in `model.rs`) and here
/// is the same: derive the shift from the two grid constants and assert the direction at compile time.
///
/// A *uniform* miss (change the grid, leave every restated shift) is silent, because every consumer agrees with every
/// other and the only artifact that moves is a regenerated reference output, which must never be re-captured as a baseline.
pub const V_TO_SK_ALIGN: u32 = {
    assert!(CONV_SILU_GRID > KDA_SK_GRID, "alignment direction");
    (CONV_SILU_GRID - KDA_SK_GRID) as u32
};

/// One KDA head's recurrence step (spec §6.4, schedule "KDA"): the ONE implementation. `kda_step` runs it per head,
/// and the GPU port's vectors are written from it. `st` is the head's dk × dv state (Q15.16,
/// row-major), updated in place:
/// 1. decay: S ← α ⊙_row S (α per dk row, Q0.16: `mulh_rne(s, α, 16)`);
/// 2. `s1(st)`: the seeded state fault's hook (does nothing in an honest run);
/// 3. sk = Sᵀk on grid 2^-17: each sk[j] summed a state row at a time, the same order of i, then `rshr(·, SK_RSHR)`;
/// 4. `skh(sk)`: the seeded key-dot fault's hook;
/// 5. δ = β·(v·2^V_TO_SK_ALIGN − sk), `mulh_rne(·, β, 15)`;
/// 6. S += k·δᵀ: `rshr(k·δ, 16)`, then `sat32` (each saturation counted in `*sat`);
/// 7. o = Sᵀq on grid 2^-24, `rshr(·, 7)`.
///
/// Returns o and the largest |S| after the update (the state's amax observation).
#[allow(clippy::too_many_arguments)]
pub fn kda_head_step(
    st: &mut [i32],
    dk: usize,
    dv: usize,
    alpha: &[u16],
    beta: u16,
    k: &[i16],
    q: &[i16],
    v: &[i32],
    s1: &mut dyn FnMut(&mut [i32]),
    skh: &mut dyn FnMut(&mut [i64]),
    sat: &mut u64,
) -> (Vec<i64>, i64) {
    assert!(st.len() == dk * dv && alpha.len() == dk && k.len() == dk && q.len() == dk && v.len() == dv);
    for i in 0..dk {
        let a = alpha[i] as i64;
        for x in &mut st[i * dv..(i + 1) * dv] {
            *x = mulh_rne(*x as i64, a, 16) as i32;
        }
    }
    s1(st);
    let mut acc = vec![0i64; dv];
    for i in 0..dk {
        let k_i = k[i] as i64;
        for (a, &x) in acc.iter_mut().zip(&st[i * dv..(i + 1) * dv]) {
            *a += x as i64 * k_i;
        }
    }
    let mut sk: Vec<i64> = acc.iter().map(|&a| rshr(a, SK_RSHR)).collect();
    skh(&mut sk);
    let b = beta as i64;
    let delta: Vec<i64> = (0..dv).map(|j| mulh_rne(b, ((v[j] as i64) << V_TO_SK_ALIGN) - sk[j], 15)).collect();
    let mut amax: i64 = 0;
    for i in 0..dk {
        let kv = k[i] as i64;
        for (x, &dj) in st[i * dv..(i + 1) * dv].iter_mut().zip(&delta) {
            let upd = *x as i64 + rshr(kv * dj, 16);
            let cl = sat32(upd) as i64;
            if cl != upd {
                *sat += 1;
            }
            *x = cl as i32;
            amax = amax.max(cl.abs());
        }
    }
    let mut acc = vec![0i64; dv];
    for i in 0..dk {
        let q_i = q[i] as i64;
        for (a, &x) in acc.iter_mut().zip(&st[i * dv..(i + 1) * dv]) {
            *a += x as i64 * q_i;
        }
    }
    (acc.iter().map(|&a| rshr(a, 7)).collect(), amax)
}

/// Exact-grid variant of [`conv4_silu`] for the KDA q/k paths (spec §6.4): identical conv sum and σ-argument
/// handling, but the SiLU product `acc·σ` is returned EXACTLY on grid
/// `2^(g − 15)` (i64 values, bound ~2^47) with no Q3.12 store — the
/// downstream L2-norm is scale-invariant and consumes it directly,
/// removing a measured 4–8%-per-element rounding on small-magnitude heads.
pub fn conv4_silu_exact(
    window: &[Af1; 3],
    cur: &Af1,
    taps: &Int16Tensor,
    luts: &Luts,
    sites: &mut Sites,
) -> (Vec<i128>, i32) {
    let d = cur.vals.len();
    assert_eq!(taps.cols, 4 * d, "conv4: tap count mismatch");
    assert_eq!(taps.rows, 1, "conv4: taps must be per-tensor");
    let entries: [&Af1; 4] = [&window[0], &window[1], &window[2], cur];
    for w in &entries {
        assert_eq!(w.vals.len(), d, "conv4: window width mismatch");
    }
    let e_min = entries.iter().map(|a| a.e).min().unwrap();
    let e_w = taps.e_rows[0];
    let g = e_min + e_w;
    let mut lut_ctr = 0u64;
    let out = (0..d)
        .map(|j| {
            let mut acc: i128 = 0;
            for (t, ent) in entries.iter().enumerate() {
                let s = (ent.e - e_min) as u32;
                assert!(s < 80, "conv4: window exponent spread out of range");
                let x = (ent.vals[j] as i128) << s;
                // Checked in every build: an internal invariant. A referee's pre-state has its window bases in
                // [−47, 17] (refused outside it when read), so the spread is at most 64 and no product leaves 128
                // bits; the C header's k3q_mul128_i32 flags the same overflow.
                acc = acc.checked_add(x.checked_mul(taps.q[j * 4 + t] as i128).expect("conv4: a tap product leaves 128 bits")).expect("conv4: the sum leaves 128 bits");
            }
            let q69 = regrid_i128_sat(acc, g, -9);
            let q69c = q69.clamp(-32768, 32767);
            if q69c != q69 {
                lut_ctr += 1;
            }
            let sig = luts.sig(q69c as i16) as i128; // Q1.15
            // Exact for every window a run writes: KF19 values < 2^22, spread ≤ 64 (bases in [−47, 17]) ⇒
            // acc ≤ 2^103, acc·σ ≤ 2^118. A referee's pre-state is refused outside those bases when it is read: the
            // check guards the invariant in every build.
            acc.checked_mul(sig).expect("conv4: acc·σ leaves 128 bits")
        })
        .collect();
    sites.lut_domain_clamp += lut_ctr;
    (out, g - 15)
}

/// 4-tap causal depthwise conv + SiLU (spec §6.4; see
/// [`CONV_SILU_GRID`]): `window` holds the 3 stored pre-conv inputs (oldest
/// first), `cur` the current projection; taps are the per-tensor (spec §3.2) conv
/// weight (layout `[D,1,4]` flattened, tap 3 = newest input). Window
/// entries are realigned (left-shift, exact) to the common minimum
/// exponent; the 4-term sum is exact in i128; `y = RNE(sum·L_sig(sum_q69)
/// / 2^15)` stored KF19 on [`CONV_SILU_GRID`] (a KF19 saturation → `fixed_grid_sat`; the Q6.9 clamp of
/// the σ argument is a LUT-domain clamp, σ being flat beyond ±64).
pub fn conv4_silu(
    window: &[Af1; 3],
    cur: &Af1,
    taps: &Int16Tensor,
    luts: &Luts,
    sites: &mut Sites,
) -> Vec<i32> {
    let d = cur.vals.len();
    assert_eq!(taps.cols, 4 * d, "conv4: tap count mismatch");
    assert_eq!(taps.rows, 1, "conv4: taps must be per-tensor");
    let entries: [&Af1; 4] = [&window[0], &window[1], &window[2], cur];
    for w in &entries {
        assert_eq!(w.vals.len(), d, "conv4: window width mismatch");
    }
    let e_min = entries.iter().map(|a| a.e).min().unwrap();
    let e_w = taps.e_rows[0];
    let g = e_min + e_w;
    let mut ctr = 0u64;
    let mut lut_ctr = 0u64;
    let mut amax_pre: i128 = 0;
    let mut amax_store: i128 = 0;
    let out = (0..d)
        .map(|j| {
            let mut acc: i128 = 0;
            for (t, ent) in entries.iter().enumerate() {
                let s = (ent.e - e_min) as u32;
                assert!(s < 80, "conv4: window exponent spread out of range");
                let x = (ent.vals[j] as i128) << s;
                // Checked in every build: an internal invariant. A referee's pre-state has its window bases in
                // [−47, 17] (refused outside it when read), so the spread is at most 64 and no product leaves 128
                // bits; the C header's k3q_mul128_i32 flags the same overflow.
                acc = acc.checked_add(x.checked_mul(taps.q[j * 4 + t] as i128).expect("conv4: a tap product leaves 128 bits")).expect("conv4: the sum leaves 128 bits");
            }
            // σ argument: RNE to Q6.9, clamped to the i16 LUT index domain. The grid is the window base plus the
            // tap tensor's exponent (a checkpoint value); saturate at any grid.
            let q69 = regrid_i128_sat(acc, g, -9);
            let q69c = q69.clamp(-32768, 32767);
            if q69c != q69 {
                lut_ctr += 1;
            }
            amax_pre = amax_pre.max(q69.saturating_abs());
            let sig = luts.sig(q69c as i16) as i128; // Q1.15
            // y = x·σ(x): exact product on grid 2^(g−15); the store below is KF19 on CONV_SILU_GRID.
            let y = regrid_i128_sat(acc.checked_mul(sig).expect("conv4: acc·σ leaves 128 bits"), g - 15, CONV_SILU_GRID);
            // Observed BEFORE sat16, and that is the entire point: the stored
            // value tops out at the rail, so a post-clamp reading of a
            // saturating run reports 7.999756 = 32767·2^−12 forever and cannot
            // say how far past the rail the data went. Sizing a grid revision
            // needs the peak, not the rail;
            // this mirrors the `mla_*_preclamp` companions, which the v store
            // predates.
            amax_store = amax_store.max(y.abs());
            // The KF19 store from the EXACT product `acc·σ` (never from `y`, already rounded).
            kf19_encode_i128(acc.checked_mul(sig).expect("conv4: acc·σ leaves 128 bits"), g - 15, CONV_SILU_GRID, &mut ctr)
        })
        .collect();
    sites.add_fixed_grid_sat("kda_v", ctr);
    sites.lut_domain_clamp += lut_ctr;
    sites.observe_amax_int("conv_preact_q69", amax_pre.min(i64::MAX as i128) as i64, -9);
    sites.observe_amax_int(
        "kda_v_preclamp",
        amax_store.min(i64::MAX as i128) as i64,
        CONV_SILU_GRID,
    );
    out
}

// ---------------------------------------------------------------------------
// Expert side: MXFP8 encode, MXFP4 × MXFP8 matmul (spec §4.3–§4.4)
// ---------------------------------------------------------------------------

/// AF-X activation vector (spec §4.3): per 32-block E4M3 elements as exact
/// integers `Â = e4m3·2^9` (|Â| ≤ 229376) on grid `2^(scale_exp − 9)` where
/// `scale_exp = s_a − 127 = ⌈log2(amax/448)⌉` (spec §4.3: the ceil rule; normalized amax ∈ (224, 448], never
/// saturates).
#[derive(Clone, Debug)]
pub struct Mxfp8Vec {
    pub ahat: Vec<i32>,
    /// One per 32-block; `ZERO_BLOCK_SCALE_EXP` (=-127) for all-zero blocks.
    pub scale_exps: Vec<i16>,
}

// CONFIG-ANCHOR: kimi-k3-full-config.json:text_config.quantization_config.config_groups.group_0.weights.group_size
// Same value, two sources, linked by a check: without one, the
// same shape as the seven `(v << 5)` sites, where a UNIFORM miss is silent
// because every consumer agrees with every other. The checkpoint's MXFP4
// weights are packed in groups of this size; if that ever moves and this does
// not, every expert dot is mis-blocked. The anchor gate asserts the two agree
// on every run, which is the link this constant never had.
pub const MXFP8_BLOCK: usize = 32;
/// Max |Â| = 448·2^9 (E4M3 max finite, doubled into the 2^9 integer form).
pub const E4M3_MAX_AHAT: i64 = 229_376;

/// Smallest `s` with `m·2^e ≤ 448·2^s` (m > 0), i.e. ⌈log2(m·2^e/448)⌉,
/// exact: the floor plus one unless 448·2^s equals the dyadic exactly.
fn ceil_log2_div448(m: u128, e: i32) -> i32 {
    let f = floor_log2_div448(m, e);
    let d = e - f;
    let eq = if d >= 0 {
        d <= 100 && m.checked_shl(d as u32) == Some(448u128)
    } else {
        let s = (-d) as u32;
        s <= 100 && 448u128.checked_shl(s) == Some(m)
    };
    if eq { f } else { f + 1 }
}

/// Largest `s` with `448·2^s ≤ m·2^e` (m > 0), i.e. ⌊log2(m·2^e/448)⌋,
/// exact by integer comparisons.
fn floor_log2_div448(m: u128, e: i32) -> i32 {
    debug_assert!(m > 0);
    let cond = |s: i32| -> bool {
        // 448·2^s <= m·2^e  <=>  448 <= m·2^(e-s)   (both sides exact)
        let d = e - s;
        if d >= 0 {
            if d > 100 {
                true
            } else {
                m.checked_shl(d as u32).is_none_or(|lhs| 448u128 <= lhs)
            }
        } else {
            let sh = (-d) as u32;
            if sh > 100 {
                false
            } else {
                448u128.checked_shl(sh).is_some_and(|rhs| rhs <= m)
            }
        }
    };
    let bl = 128 - m.leading_zeros() as i32;
    let mut s = e + bl - 10; // below the answer (448 < 2^9)
    while cond(s + 1) {
        s += 1;
    }
    while !cond(s) {
        s -= 1;
    }
    s
}

/// RNE of the dyadic `m·2^sh` (m ≥ 0) to an integer.
fn rne_u128_pow2(m: u128, sh: i32) -> u128 {
    if sh >= 0 {
        assert!(sh < 100, "rne_u128_pow2: shift out of range");
        m << sh
    } else {
        let s = (-sh) as u32;
        if s >= 128 {
            return 0;
        }
        let q = m >> s;
        let r = m - (q << s);
        let half = 1u128 << (s - 1);
        q + u128::from(r > half || (r == half && q & 1 == 1))
    }
}

/// Encode one nonnegative magnitude `m·2^t` (in Â units, i.e. already scaled
/// by `2^(9 − scale_exp)`) to the nearest E4M3 level (ties to even
/// mantissa), returning Â. Values above 448 clamp (a spec §10 site, counted).
/// Public so code/midpoint tables are generated from THIS function and verified
/// against it exhaustively — never hand-written).
pub(crate) fn encode_e4m3_mag(m: u128, t: i32, sites: &mut Sites) -> i64 {
    if m == 0 {
        return 0;
    }
    let fl = 128 - m.leading_zeros() as i32 - 1 + t; // floor(log2(m·2^t))
    // Step of the E4M3 grid in Â units: 2^max(fl-3, 0) (subnormals and the
    // first binade have step 1). Mantissa RNE = rshr ties-to-even on the
    // step grid = ties to even mantissa.
    let step_log = (fl - 3).max(0);
    let q = rne_u128_pow2(m, t - step_log);
    let a = (q as i64) << step_log;
    if a > E4M3_MAX_AHAT {
        sites.e4m3_clamp += 1;
        E4M3_MAX_AHAT
    } else {
        a
    }
}

/// AF1 -> MXFP8 (spec §4.3, the ceil rule): per
/// 32-block shared exponent `scale_exp = ⌈log2(amax/448)⌉` from the block
/// amax via exact exponent arithmetic, elements RNE to E4M3 (subnormals
/// kept; the ±448 clamp is an assertion — a forbidden spec §10 site).
pub fn af1_to_mxfp8(x: &Af1, sites: &mut Sites) -> Mxfp8Vec {
    assert!(x.vals.len().is_multiple_of(MXFP8_BLOCK), "af1_to_mxfp8: length not a multiple of 32");
    let nb = x.vals.len() / MXFP8_BLOCK;
    let mut ahat = vec![0i32; x.vals.len()];
    let mut scale_exps = vec![0i16; nb];
    for b in 0..nb {
        let blk = &x.vals[b * MXFP8_BLOCK..(b + 1) * MXFP8_BLOCK];
        let amax = blk.iter().map(|v| v.unsigned_abs()).max().unwrap() as u128;
        if amax == 0 {
            scale_exps[b] = ZERO_BLOCK_SCALE_EXP;
            continue;
        }
        let se = ceil_log2_div448(amax, x.e);
        scale_exps[b] = i16::try_from(se).expect("mxfp8 scale_exp out of i16");
        // Element in Â units: x̂·2^(x.e − se + 9).
        let t = x.e - se + 9;
        for (j, &v) in blk.iter().enumerate() {
            let mag = encode_e4m3_mag(v.unsigned_abs() as u128, t, sites);
            ahat[b * MXFP8_BLOCK + j] = (if v < 0 { -mag } else { mag }) as i32;
        }
    }
    Mxfp8Vec { ahat, scale_exps }
}

/// Expert matmul MXFP4 × MXFP8 (spec §4.4): per 32-block exact dot (bound
/// 2^26.4), block grid `2^(s_w′ + s_a′)` with `s_w′ = scale_exps_w − 1`
/// (doubled-int8 grid) and `s_a′ = scale_exps_a − 9` (Â grid); cross-block
/// alignment to `e_acc = E − Δmax`, Δmax = 24: left shifts exact, right
/// shifts RNE (deterministic dust loss, an allowed spec §10 site). Row results on per-row
/// `e_acc` grids.
pub fn matmul_mxfp4(w: &Mxfp4Tensor, x: &Mxfp8Vec, sites: &mut Sites) -> RawRows {
    assert_eq!(w.cols, x.ahat.len(), "matmul_mxfp4: dim mismatch");
    // Row chunks in parallel (`kanonic_load::par`). Each chunk counts its alignment sites in its OWN `Sites`, merged
    // into the caller's in chunk order by the exhaustive `Sites::merge` (sums and maxes: order-independent).
    let parts = kanonic_load::par::par_chunks(w.rows, |rg| {
        let mut s = Sites::new();
        let mut dots = Vec::with_capacity(rg.len());
        let mut grids = Vec::with_capacity(rg.len());
        for r in rg {
            let (d, g) = mxfp4_row_dot(w, x, r, MXFP4_DMAX, &mut s);
            dots.push(d);
            grids.push(g);
        }
        (dots, grids, s)
    });
    let mut dots = Vec::with_capacity(w.rows);
    let mut grids = Vec::with_capacity(w.rows);
    for (d, g, s) in parts {
        dots.extend(d);
        grids.extend(g);
        sites.merge(s);
    }
    RawRows { dots, grids }
}

/// The normative cross-block alignment span, Δmax (spec §4.4).
pub const MXFP4_DMAX: i32 = 24;

/// ONE row of [`matmul_mxfp4`] with the alignment span `dmax` as a
/// parameter: `(dot, e_acc)`. The machine calls it with [`MXFP4_DMAX`] only;
/// a different `dmax` is the alignment-fault seed (`Mxfp4AlignFault`,
/// — the same code, one constant moved.
pub fn mxfp4_row_dot(w: &Mxfp4Tensor, x: &Mxfp8Vec, r: usize, dmax: i32, sites: &mut Sites) -> (i64, i32) {
    let nb = w.cols / MXFP8_BLOCK;
    // Block sums + grids. Each block sum is an exact integer sum of the same 32 products in either form of the codes,
    // so the two loops below are bit-identical by construction; the packed one decodes each byte's two codes through
    // `MXFP4_PACKED_PAIRS` instead of reading an unpacked copy.
    let mut bsums = Vec::with_capacity(nb);
    let mut bgrids = Vec::with_capacity(nb);
    // Packed in memory or mapped in place, the two-codes-per-byte form is one byte slice.
    let doubled = match w.codes() {
        Mxfp4Codes::Doubled(d) => Some(d),
        _ => None,
    };
    let packed = w.packed();
    for b in 0..nb {
        let base = r * w.cols + b * MXFP8_BLOCK;
        let a = &x.ahat[b * MXFP8_BLOCK..(b + 1) * MXFP8_BLOCK];
        let mut s: i64 = 0;
        match (doubled, packed) {
            (Some(d), _) => {
                for j in 0..MXFP8_BLOCK {
                    s += (d[base + j] as i64) * (a[j] as i64);
                }
            }
            (None, Some(p)) => {
                for (k, &byte) in p[base / 2..base / 2 + MXFP8_BLOCK / 2].iter().enumerate() {
                    let [even, odd] = MXFP4_PACKED_PAIRS[byte as usize];
                    s += (even as i64) * (a[2 * k] as i64) + (odd as i64) * (a[2 * k + 1] as i64);
                }
            }
            (None, None) => unreachable!("a tensor holds its codes in one form"),
        }
        let g = mxfp4_block_grid(w.scale_exps[r * nb + b], x.scale_exps[b]);
        bsums.push(s);
        bgrids.push(g);
    }
    mxfp4_align(&bsums, &bgrids, dmax, sites)
}

/// One 32-block's product grid: `(w_se − 1) + (x_se − 9)` (spec §4.4: E2M1
/// codes are doubled, MXFP8 mantissas carry 9 fraction bits). Shared by the
/// machine and the dispute engine's binding so the two cannot drift.
pub fn mxfp4_block_grid(w_se: i16, x_se: i16) -> i32 {
    (w_se as i32 - 1) + (x_se as i32 - 9)
}

/// The cross-block ALIGNMENT of one MXFP4 row dot, from its raw block sums
/// and per-block grids: `(acc, e_acc)` with `e_acc = max_{s_b ≠ 0} g_b − dmax`.
///
/// A free function so the referee's `moe-exp-element -> moe-exp-block`
/// binding runs the SAME
/// arithmetic as the machine rather than a restatement of it. That makes a
/// defect shared by both invisible to the binding, which is why the walk
/// test's positive control compares the binding against the machine's dots.
pub fn mxfp4_align(bsums: &[i64], bgrids: &[i32], dmax: i32, sites: &mut Sites) -> (i64, i32) {
    let e_max = bsums.iter().zip(bgrids).filter(|(s, _)| **s != 0).map(|(_, g)| *g).max();
    let Some(e_top) = e_max else {
        return (0, 0);
    };
    let e_acc = e_top - dmax; // Δmax = 24 (normative)
    let mut acc: i64 = 0;
    for (s, g) in bsums.iter().zip(bgrids) {
        if *s == 0 {
            continue;
        }
        let spread = (e_top - g) as u32;
        if spread > sites.max_align_spread {
            sites.max_align_spread = spread;
        }
        let sh = g - e_acc;
        if sh >= 0 {
            acc += s << sh; // exact: 2^26.4+24 + block count << 2^63
        } else {
            if spread > dmax as u32 {
                sites.align_clamp_hits += 1;
            }
            acc += rshr_i128(*s as i128, (-sh) as u32) as i64;
        }
    }
    (acc, e_acc)
}

// ---------------------------------------------------------------------------
// SiTU-GLU (spec §5, §6.7)
// ---------------------------------------------------------------------------

/// SiTU-GLU per element (spec §6.7): g, u in Q6.9;
/// `t = mulh_rne(L_tanh4(g)·L_sig(g), 2^16) → Q4.11` (Q3.12·Q1.15 = 2^-27,
/// shift 16 → 2^-11); `y = t · L_tanh25(u)` (Q4.11·Q5.10) on grid 2^-21,
/// returned exact in i64 for the AF1 store / MXFP8 boundary.
pub fn situ_glu(g: &[i16], u: &[i16], luts: &Luts) -> Vec<i64> {
    assert_eq!(g.len(), u.len());
    g.iter()
        .zip(u)
        .map(|(&gv, &uv)| {
            let t411 = mulh_rne(luts.tanh4(gv) as i64, luts.sig(gv) as i64, 16);
            t411 * luts.tanh25(uv) as i64
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Integer softmax numerators + aggregation (spec §6.3, §6.5)
// ---------------------------------------------------------------------------

/// Softmax numerators: exact logits on grid `2^e` → exact max-subtract →
/// RNE to Q5.10 → clamp to the `L_exp` domain [−32768, 0] (an allowed spec §10 site,
/// counted when it fires) → ê ∈ [0, 65535] (Q0.16, unnormalized).
pub fn softmax_numerators_q510(logits: &[i64], e: i32, luts: &Luts, sites: &mut Sites) -> Vec<u16> {
    let m = *logits.iter().max().expect("softmax of empty logits");
    logits
        .iter()
        .map(|&l| {
            // The exact max subtraction in 128 bits (two i64 scores whose difference leaves i64;
            // an i64 `l - m` would panic in the checked build and wrap in C before any error).
            let d = l as i128 - m as i128; // exact, <= 0
            // The logits' grid is the attention weights' (a checkpoint value); the result is clamped below.
            let q = regrid_i128_sat(d, e, -10);
            if q < -32768 {
                sites.lut_domain_clamp += 1;
            }
            luts.exp(q.clamp(-32768, 0) as i16)
        })
        .collect()
}

/// The softmax aggregation (spec §6.3): `out_j = divRNE(Σ_i ê_i·v̂_ij, Σ_i ê_i, 0)` — the
/// probability vector is never materialized; output stays on the value grid.
/// Rows must share one grid (uniform by construction at every call site).
/// An MLA layer's attention core over its attention set, one token: the inputs `Model::mla_step` holds.
pub struct MlaCoreIn<'a> {
    /// q, `h_n × (dn + dr)` AF1 values on grid `q_e` (nope then rope per head).
    pub q: &'a [i32],
    pub q_e: i32,
    /// The attention set (cache positions), ascending.
    pub att: &'a [usize],
    /// The cache: k_pass `[pos][h·dn]`, k_rot `[pos][dr]`, v `[pos][h·dvh]`.
    pub k_pass: &'a [Vec<i32>],
    pub k_rot: &'a [Vec<i32>],
    pub v: &'a [Vec<i32>],
    /// The gate, Q1.15, `h_n × dvh`.
    pub gate: &'a [u16],
}

/// `Model::mla_step`'s per-head loop, MOVED here verbatim (the arithmetic and its order unchanged), so a
/// device port and its vectors run the machine's own code. Per head h: the exact logits over the attention set (q·k_pass
/// plus q_rope·(k_rot << KR_ALIGN), then the fused `mulh_rne` by the scale to Q5.10), the softmax numerators (their LUT
/// clamps into `sites`), the aggregate over v, and `kf19_scale_q115` by the gate. Returns the gated values (`h_n × dvh`),
/// their KF19 saturations, and the logits' largest magnitude. `dims` is `(h_n, dn, dr, dvh)`.
pub fn mla_attention_core(
    x: &MlaCoreIn<'_>,
    dims: (usize, usize, usize, usize),
    mla_scale_q15: i64,
    luts: &Luts,
    sites: &mut Sites,
) -> (Vec<i32>, u64, i64) {
    use crate::state::{MLA_CACHE_GRID, MLA_KPASS_GRID};
    let (h_n, dn, dr, dvh) = dims;
    let (att, ms_k_pass, ms_k_rot, ms_v, gate) = (x.att, x.k_pass, x.k_rot, x.v, x.gate);
    let t_len = att.len();
    let mut gated = vec![0i32; h_n * dvh];
    let mut gated_sat = 0u64;
    let mut logit_amax: i64 = 0;
    for h in 0..h_n {
        let qh = &x.q[h * (dn + dr)..(h + 1) * (dn + dr)];
        // Exact dots on the common grid (spec §6.5): k_pass and k_rot
        // are both KF19 on the fixed base 2^-13, so k_rot contributions shift left by KR_ALIGN = MLA_CACHE_GRID −
        // MLA_KPASS_GRID = 0 (it was the 2-bit Q4.11-vs-Q2.13 difference; the shift stays, so a future split of the
        // two grids re-aligns instead of misweighting) before summing. (Summing the raw
        // integers and rescaling at the cache grid would weigh nope against
        // rope by 4×.)
        const _: () = assert!(MLA_CACHE_GRID >= MLA_KPASS_GRID, "alignment direction (k_rot onto k_pass, never the reverse)");
        const KR_ALIGN: u32 = (MLA_CACHE_GRID - MLA_KPASS_GRID) as u32;
        let mut scaled = Vec::with_capacity(t_len);
        for &i in att {
            let kp = &ms_k_pass[i][h * dn..(h + 1) * dn];
            let kr = &ms_k_rot[i];
            let mut acc: i64 = 0;
            for d in 0..dn {
                acc += qh[d] as i64 * kp[d] as i64;
            }
            for d in 0..dr {
                acc += qh[dn + d] as i64 * ((kr[d] as i64) << KR_ALIGN);
            }
            // ·RNE(2^15/√(dn+dr)) then to Q5.10: one fused RNE
            // (mulh_rne with shift 15 − (e_q + MLA_KPASS_GRID + 10)).
            let sh = 15 - (x.q_e + MLA_KPASS_GRID + 10);
            let lq = if sh >= 0 {
                crate::fx::mulh_rne(acc, mla_scale_q15, sh as u32)
            } else {
                (acc * mla_scale_q15) << (-sh) as u32
            };
            logit_amax = logit_amax.max(lq.abs());
            scaled.push(lq);
        }
        let ehat = softmax_numerators_q510(&scaled, -10, luts, sites);
        let rows: Vec<&[i32]> = att
            .iter()
            .map(|&i| &ms_v[i][h * dvh..(h + 1) * dvh])
            .collect();
        let agg = softmax_aggregate(&ehat, &rows); // on v's grid (a convex combination of v rows)
        for j in 0..dvh {
            // KF19(agg·gate) — the shared `kf19_scale_q115`. `agg` is a convex combination of
            // v rows (|agg| ≤ max|v| < 2^22), an exact rounding on v's grid, not itself a KF19 value.
            let a32 = i32::try_from(agg[j]).expect("agg is bounded by the KF19 v store");
            gated[h * dvh + j] = kf19_scale_q115(a32, gate[h * dvh + j] as i64, &mut gated_sat);
        }
    }
    (gated, gated_sat, logit_amax)
}

pub(crate) fn softmax_aggregate<T: Copy + Into<i64>>(ehat: &[u16], rows: &[&[T]]) -> Vec<i64> {
    assert_eq!(ehat.len(), rows.len(), "softmax_aggregate: length mismatch");
    assert!(!rows.is_empty());
    let dim = rows[0].len();
    let d: i128 = ehat.iter().map(|&e| e as i128).sum();
    assert!(d > 0, "softmax_aggregate: zero denominator (all numerators 0)");
    let mut out = Vec::with_capacity(dim);
    for j in 0..dim {
        let mut num: i128 = 0;
        for (&e, row) in ehat.iter().zip(rows) {
            num += (e as i128) * (row[j].into() as i128);
        }
        out.push(div_rne(num, d, 0));
    }
    out
}

// ---------------------------------------------------------------------------
// Tests: each op against a straightforward f64 model. Tolerances: exact
// where the spec is exact, <= 1 output ulp where a single RNE applies
// (annotated per test).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn luts() -> Luts {
        Luts::from_spec()
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0
        }
        fn i16(&mut self) -> i16 {
            self.next() as i16
        }
    }

    fn int16_tensor(q: Vec<i16>, rows: usize, cols: usize, e_rows: Vec<i32>) -> Int16Tensor {
        Int16Tensor { shape: vec![rows, cols], rows, cols, q, e_rows, per_tensor: rows == 1 }
    }

    /// **A key entering the state is checked against the §11 domain** (`dsa_key_checked`, called where the machine makes
    /// a key, in a full pass and in a replay's state-only pass): at K3.1's 32 heads × 128, `|k| = 2^21 − 1` at the first
    /// and the last element is inside, a zero key is inside, and `2^21` or `−2^21` at either end panics with the scorer's
    /// own message.
    #[test]
    fn a_key_outside_the_domain_is_refused_at_append() {
        let (h, d) = (32usize, 128usize);
        let edge = (1i32 << 21) - 1;
        let mut inside = vec![0i32; d];
        inside[0] = edge;
        inside[d - 1] = -edge;
        assert_eq!(dsa_key_checked(inside.clone(), h, d), inside, "2^21 - 1 at both ends is inside the domain");
        assert_eq!(dsa_key_checked(vec![0; d], h, d), vec![0; d], "a zero key is inside the domain");
        for (at, v) in [(0usize, 1i32 << 21), (d - 1, -(1i32 << 21)), (0, -(1i32 << 21)), (d - 1, 1i32 << 21)] {
            let mut bad = vec![0i32; d];
            bad[at] = v;
            let got = std::panic::catch_unwind(|| dsa_key_checked(bad, h, d));
            let err = got.expect_err(&format!("{v} at element {at}: refused"));
            let msg = err.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| err.downcast_ref::<String>().cloned()).unwrap_or_default();
            assert!(msg.contains("outside the §11 domain"), "{v} at element {at}: the scorer's message, got {msg:?}");
        }
    }

    // ---- AF1 store ----

    #[test]
    fn af1_store_amax_rule_exact() {
        let mut s = Sites::new();
        // amax = 3 at grid 2^0: ceil_log2(3) = 2, the AF1 exponent e = 2 - 14 = -12; `Af1.e` is the
        // BASE e − 7 = −19 and the values are KF19 on it (exact left shifts here, every one canonical).
        let a = af1_store_i64(&[3, -2, 1, 0], 0, &mut s);
        assert_eq!(a.e, -12 - AF1_BASE_OFFSET);
        assert_eq!(a.vals, vec![3 << 19, -(2 << 19), 1 << 19, 0]);
        assert!(a.vals.iter().all(|&w| kf19_is_canonical(w)));
        assert_eq!(s.af1_store_sat, 0);
        // Power-of-two amax: ceil_log2(4) = 2 -> same e; 4·2^19 = 2^21, the top exponent x = 7 (m = 2^14).
        let a = af1_store_i64(&[4, 1], 0, &mut s);
        assert_eq!(a.e, -12 - AF1_BASE_OFFSET);
        assert_eq!(a.vals[0], 1 << 21);
        assert_eq!(kf19_split(a.vals[0]), Some((1 << 14, 7)));
        // amax just above a power of two: ceil_log2(5) = 3, e = -11, base −18.
        let a = af1_store_i64(&[5, 1], 0, &mut s);
        assert_eq!(a.e, -11 - AF1_BASE_OFFSET);
        assert_eq!(a.vals[0], 5 << 18);
        assert_eq!(s.af1_store_sat, 0);
    }

    #[test]
    fn af1_store_rne_and_zero() {
        let mut s = Sites::new();
        // Values on a fine grid: e = ceil_log2(2^20)-14+(-20) = -14, base −21.
        let a = af1_store_i64(&[1 << 20, 3, 0], -20, &mut s);
        assert_eq!(a.e, -14 - AF1_BASE_OFFSET);
        // 3·2^-20 on the base 2^-21 is 6, EXACT (a fixed 2^-14 grid would round it to 0): the 128× finer
        // steps for the small values of a vector, which is what the floating base is for.
        assert_eq!(a.vals, vec![1 << 21, 6, 0]);
        // Zero vector: the zero exponent's base.
        let z = af1_store_i64(&[0, 0], 5, &mut s);
        assert_eq!(z.e, AF1_ZERO_BASE);
        assert_eq!(z.vals, vec![0, 0]);
        assert_eq!(s.af1_store_sat, 0);
    }

    #[test]
    fn af1_exponent_clamp_and_sat_counter() {
        let mut s = Sites::new();
        // Huge value: unclamped e would exceed 24; clamps to 24, saturates.
        let a = af1_store_i128(&[1i128 << 60, 1], 0, &mut s);
        assert_eq!(a.e, AF1_E_MAX - AF1_BASE_OFFSET);
        assert_eq!(a.vals[0], KF19_W_MAX); // the KF19 rail: past the clamp nothing fits
        assert!(s.af1_store_sat > 0);
        // Tiny value: e clamps at -40 (base −47), the store rounds it away.
        let mut s2 = Sites::new();
        let a = af1_store_i64(&[1, 0], -60, &mut s2);
        assert_eq!(a.e, AF1_E_MIN - AF1_BASE_OFFSET);
        assert_eq!(a.vals, vec![0, 0]); // 2^-60 rounds to 0 on 2^-47
        assert_eq!(s2.af1_store_sat, 0);
    }

    // ---- bf16 matmul ----

    /// f64 cross-check: exact dot per row (f64 is exact for these small
    /// operands), one RNE at the AF1 store -> tolerance 1 output ulp.
    #[test]
    fn matmul_bf16_vs_f64() {
        let mut lcg = Lcg(42);
        let (rows, cols) = (7, 33);
        let q: Vec<i16> = (0..rows * cols).map(|_| lcg.i16() / 4).collect();
        let e_rows: Vec<i32> = (0..rows).map(|r| -15 - (r as i32 % 3)).collect();
        let w = int16_tensor(q.clone(), rows, cols, e_rows.clone());
        let xv: Vec<i16> = (0..cols).map(|_| lcg.i16() / 4).collect();
        let x = Af1 { vals: xv.iter().map(|&v| v as i32).collect(), e: -12 };
        let raw = matmul_bf16(&w, &x);
        // Exactness of the raw dots.
        for r in 0..rows {
            let mut acc = 0i64;
            for j in 0..cols {
                acc += q[r * cols + j] as i64 * xv[j] as i64;
            }
            assert_eq!(raw.dots[r], acc);
            assert_eq!(raw.grids[r], e_rows[r] - 12);
        }
        // AF1 collect vs f64 model.
        let mut s = Sites::new();
        let a = raw.to_af1(&mut s);
        for r in 0..rows {
            let real = raw.dots[r] as f64 * (raw.grids[r] as f64).exp2();
            let got = a.vals[r] as f64 * (a.e as f64).exp2();
            // The step at this value's own exponent x.
            let (_, x) = kf19_split(a.vals[r]).expect("canonical");
            let ulp = (a.e as f64 + x as f64).exp2();
            assert!(
                (real - got).abs() <= 0.5 * ulp + 1e-30,
                "row {r}: {real} vs {got}"
            );
        }
        assert_eq!(s.af1_store_sat, 0);
    }

    #[test]
    fn matmul_bf16_cross_row_amax_alignment() {
        // Rows on different grids; amax decision must compare real values.
        // row0: dot 100 @ 2^-20 (=9.5e-5), row1: dot 3 @ 2^-10 (=2.9e-3).
        let w = int16_tensor(vec![100, 3], 2, 1, vec![-20, -10]);
        let x = Af1 { vals: vec![1], e: 0 };
        let raw = matmul_bf16(&w, &x);
        let mut s = Sites::new();
        let a = raw.to_af1(&mut s);
        // amax = 3·2^-10: ceil_log2 = 2-10 = -8; e = -22, base −29.
        assert_eq!(a.e, -22 - AF1_BASE_OFFSET);
        assert_eq!(a.vals[0], 100 << 9); // exact
        assert_eq!(a.vals[1], 3 << 19);
    }

    // ---- rms_scale / rms_scale_parts ----

    /// **`rms_scale_parts` is `rms_scale` plus the sum, and NOTHING ELSE.**
    ///
    /// The point of the split is that the dispute engine's norm sub-level
    /// publishes `Σx²` as a stage value: recomputing it there would give two
    /// implementations of one arithmetic that nothing compares. Taking it from
    /// here is only safe if `rms_scale` is unchanged, so that is asserted
    /// directly rather than inferred from a passing run.
    ///
    /// **The anchor is `rms_scale`'s OWN behaviour**, which is what
    /// "value-neutral" means here, plus an independent `Σx²` restatement for
    /// the added return value so the addition is not self-certifying.
    #[test]
    fn rms_scale_parts_is_rms_scale_plus_the_sum() {
        // Cases chosen to exercise the grid AT RMS_EPS_E_MIN (-28; below it the core REFUSES, see
        // `rms_scale_refuses_a_grid_below_the_floor`), the RNE tie in `ss·2^20/D`, and a zero vector.
        let cases: Vec<(Vec<i64>, i32)> = vec![
            (vec![0; 8], -16),
            (vec![1, -1, 2, -2, 3, -3, 4, -4], -16),
            (vec![1234, -5678, 91011, -1213], -24),
            (vec![7; 1024], -16),
            (vec![3, 3, 3, 3], -28),                          // exactly at it
            (vec![1; 3], -16),                                // D=3: r != 0, RNE live
        ];
        let mut checked = 0usize;
        let mut floors = 0u64;
        for (vals, e) in &cases {
            let mut a = Sites::new();
            let mut b = Sites::new();
            let old = rms_scale(vals, *e, 100_000, &mut a);
            let (new, ss) = rms_scale_parts(vals, *e, 100_000, &mut b);
            assert_eq!(old, new, "vals={vals:?} e={e}: the scale MOVED");
            assert_eq!(
                a.rms_eps_floor, b.rms_eps_floor,
                "vals={vals:?} e={e}: the ε̂-floor SITE COUNT moved — the delegation                  double-counts or skips"
            );
            // The new return value, against a restatement that is not the loop
            // inside `rms_scale_parts`.
            let want: u128 = vals.iter().map(|&v| (v as i128 * v as i128) as u128).sum();
            assert_eq!(ss, want, "vals={vals:?}: the returned Σx² is not Σx²");
            floors += b.rms_eps_floor;
            checked += 1;
        }
        assert_eq!(checked, 6);
        // The norm-input rule: the CORE never counts the floor site; the regrid before it does
        // (`rmsnorm`, `norm_input`). A nonzero count here would mean the core still clamps.
        assert_eq!(floors, 0, "the RMS core counted site §10.9: it still clamps instead of requiring g ≥ −28");
    }

    /// **The isqrt bound on a flat aggregate**: a QUIET, FLAT AF1 aggregate (every element at the vector's max, base below −28) at the
    /// MoE latent norm keeps the RMS core's isqrt argument below 2^60 (key ≤ 60; spec §11).
    /// Read at the base instead (\|x̂\| ≈ 2^21 at amax 2^-8), v20 would be ≈ 2^62, a key of 63 (2^62's bit length).
    #[test]
    fn a_quiet_flat_af1_norm_stays_inside_the_isqrt_bound() {
        let d = 64;
        let w = int16_tensor(vec![16384; d], 1, d, vec![-14]);
        let g = -60;
        for log2_amax in [-8i32, -9, -12, -16] {
            let top = 1i128 << (log2_amax - g);
            let exact: Vec<i128> = (0..d).map(|j| if j % 2 == 0 { top } else { -top }).collect();
            let mut sites = Sites::new();
            let a = af1_store_i128(&exact, g, &mut sites);
            assert!(a.e < RMS_EPS_E_MIN, "the case must sit where the pre-rule norm read a base below -28");
            let _ = rmsnorm_af1(&a, &w, "model.layers.12.block_sparse_moe.routed_expert_norm.weight", "rms_out_moe_latent", &mut sites);
            let bits = sites.norm_isqrt_bits["rms_out_moe_latent"];
            assert!(bits <= 60, "amax 2^{log2_amax}: isqrt argument {bits} bits, past the RMS core's 60");
        }
    }

    /// The norm-input rule's precondition, observed: the RMS core REFUSES a grid below `RMS_EPS_E_MIN` instead of
    /// clamping ε̂'s exponent (a clamp hides a misplaced ε).
    #[test]
    #[should_panic(expected = "below RMS_EPS_E_MIN")]
    fn rms_scale_refuses_a_grid_below_the_floor() {
        let _ = rms_scale(&[3, -3, 5, -5], RMS_EPS_E_MIN - 1, 100_000, &mut Sites::new());
    }

    /// **The norm-input rule against an INDEPENDENT source**: the f64 formula `x / sqrt(mean x² + 1e-5) · w`, on
    /// QUIET AF1 vectors (the regime real K3.1 text reached at layers 12 and 48: amax ≤ 2^-8, around sqrt(ε)), through
    /// the PRODUCTION entry `rmsnorm_af1`. The reference is computed from the STORED values; the rule reads them at the
    /// AF1 exponent, so the bound is two output steps (one input half-step times the 1/sqrt(ε) gain, plus the output
    /// rounding). A floor on the base alone misses this by a SCALE factor (ε·4^(b+28)): ~2× at amax 2^-8, i.e. hundreds
    /// of steps. Non-vacuity: some case sits in that floor's range (base < −28), and some needs clause 2 (AF1 exponent
    /// < −28).
    #[test]
    fn norm_input_rule_matches_f64_on_quiet_af1_inputs() {
        let d = 64;
        let wq: Vec<i16> = { let mut l = Lcg(91); (0..d).map(|_| 12000 + (l.next() % 16384) as i16).collect() };
        let w = int16_tensor(wq.clone(), 1, d, vec![-14]);
        let name = "model.layers.12.block_sparse_moe.routed_expert_norm.weight";
        let (mut old_range, mut clause2) = (0usize, 0u64);
        for (case, log2_amax) in [-1i32, -7, -8, -9, -12, -15, -16, -20].into_iter().enumerate() {
            let mut lcg = Lcg(500 + case as u64);
            // Exact values on grid 2^-60, |v| ≤ 2^log2_amax, one element AT the max (a spread-out, Gaussian-ish shape).
            let g = -60;
            let top = 1i128 << (log2_amax - g);
            let mut exact: Vec<i128> = (0..d).map(|_| (lcg.i16() as i128 * top) >> 15).collect();
            exact[5] = top;
            let mut sites = Sites::new();
            let a = af1_store_i128(&exact, g, &mut sites);
            old_range += (a.e < RMS_EPS_E_MIN) as usize;
            let y = rmsnorm_af1(&a, &w, name, "test", &mut sites);
            clause2 += sites.rms_eps_floor;
            let xf: Vec<f64> = a.vals.iter().map(|&v| v as f64 * (a.e as f64).exp2()).collect();
            let ms = xf.iter().map(|v| v * v).sum::<f64>() / d as f64 + 1e-5;
            let scale = (-RMS_OUT_GRID as f64).exp2();
            for j in 0..d {
                let want = xf[j] / ms.sqrt() * (wq[j] as f64 * (-14f64).exp2()) * scale;
                let (_, x) = kf19_split(y[j]).expect("a canonical KF19 store");
                assert!(
                    (y[j] as f64 - want).abs() <= 2.0 * (1u32 << x) as f64 + 1e-6,
                    "amax 2^{log2_amax} (base {}), j={j}: got {} want {want:.3}",
                    a.e,
                    y[j]
                );
            }
        }
        assert!(old_range >= 4, "only {old_range} cases sit where the pre-rule floor bit (base < -28)");
        assert!(clause2 >= 1, "no case needed clause 2 (AF1 exponent below -28)");
    }

    // ---- eps_hat ----

    #[test]
    fn eps_hat_exact_rationals() {
        assert_eq!(eps_hat(100_000, 20), 10); // 2^20/1e5 = 10.48576 -> 10
        assert_eq!(eps_hat(100_000, 44), 175_921_860); // 175921860.44 -> down
        assert_eq!(eps_hat(1_000_000, 38), 274_878); // 274877.9 -> 274878
        assert_eq!(eps_hat(100_000, 0), 0); // 1e-5 -> 0
        assert_eq!(eps_hat(100_000, -8), 0);
        assert_eq!(eps_hat(100_000, 100), (1u128 << 100) / 100_000); // .054 down
    }

    // ---- rmsnorm ----

    /// f64 model: y = x/rms(x,eps)·w on Q2.13. The integer path has the
    /// isqrt floor (< 2^-19 relative for these sizes) + divRNE; tolerance 1
    /// output ulp plus the eps-grid slack.
    #[test]
    fn rmsnorm_vs_f64() {
        let mut lcg = Lcg(7);
        let d = 64;
        let mut vals: Vec<i64> = (0..d).map(|_| (lcg.i16() / 2) as i64).collect();
        // Two outliers: normalized to ≈ 5.6, past 4, so the store reaches x ≥ 1 — the real-text
        // shape (one channel dwarfing the rest) that KF19 exists for.
        vals[0] = 32_000;
        vals[1] = -31_000;
        let e = -12;
        let wq: Vec<i16> = (0..d).map(|_| 16384 + (lcg.next() % 8192) as i16).collect();
        let w = int16_tensor(wq.clone(), 1, d, vec![-14]);
        let mut s = Sites::new();
        let y = rmsnorm(&vals, e, &w, "test", &mut s);
        // f64 reference.
        let xf: Vec<f64> = vals.iter().map(|&v| v as f64 * (e as f64).exp2()).collect();
        let ms = xf.iter().map(|v| v * v).sum::<f64>() / d as f64 + 1e-5;
        let rstd = 1.0 / ms.sqrt();
        // The output is KF19 on 2^RMS_OUT_GRID — the scale is DERIVED (it was the literal 4096.0,
        // Q3.12's), and the tolerance is one step at the value's own exponent, 2^x.
        let scale = (-RMS_OUT_GRID as f64).exp2();
        let mut wide = 0;
        for j in 0..d {
            let want = xf[j] * rstd * (wq[j] as f64 * (-14f64).exp2()) * scale;
            let (_, x) = kf19_split(y[j]).expect("a canonical KF19 store");
            wide += (x > 0) as usize;
            assert!(
                (y[j] as f64 - want).abs() <= (1u32 << x) as f64 + 1e-6,
                "j={j}: got {} (x {x}) want {want}",
                y[j]
            );
        }
        assert!(wide > 0, "the test must reach a value with x > 0, or it cannot see the KF19 store's upper exponents");
        assert_eq!(s.fixed_grid_sat, 0);
    }

    /// **The KF19 norm store against a 16-bit Q3.12
    /// store of the same exact quotient (computed inline: `sat16(divRNE(x·ŵ, s, e_w + 10 + 12))`): below 4 the two
    /// differ by at most the two half-steps (`3·2^-14`, i.e. 1.5 units of 2^-13); in `[4, 8)` KF19's `x = 1` IS the
    /// 2^-12 grid, so the values are EQUAL; past 8 the 16-bit store saturates. Each band is asserted non-empty, so the
    /// test cannot pass by never reaching one. (The fixture-data form needs layer 0's norm output, which no artifact
    /// carries.)
    #[test]
    fn kf19_norm_transforms_the_old_q312_store_within_the_bound() {
        let mut lcg = Lcg(31);
        let d = 256;
        let mut vals: Vec<i64> = (0..d).map(|_| (lcg.i16() / 4) as i64).collect();
        for (j, v) in [(3usize, 32_700i64), (40, -32_000), (77, 30_000), (130, -25_000), (200, 20_000)] {
            vals[j] = v;
        }
        let e = -12;
        let wq: Vec<i16> = (0..d).map(|_| 12_000 + (lcg.next() % 20_000) as i16).collect();
        let w = int16_tensor(wq.clone(), 1, d, vec![-14]);
        let mut st = Sites::new();
        let y = rmsnorm(&vals, e, &w, "test", &mut st);
        let s = rms_scale(&vals, e, 100_000, &mut Sites::new()) as i128;
        let k_old = -14 + 10 + 12; // e_w + 10 − (−12), the Q3.12 shift
        let (mut below, mut band, mut past) = (0, 0, 0);
        for j in 0..d {
            let prod = vals[j] as i128 * wq[j] as i128;
            let q_old = sat16(div_rne(prod, s, k_old as u32)) as i64;
            let y_new = y[j] as i64;
            let mag = y_new.unsigned_abs(); // on 2^-13: 4.0 is 2^15, 8.0 is 2^16
            if mag < 1 << 15 {
                below += 1;
                assert!((y_new - 2 * q_old).abs() <= 1, "j={j}: below 4, new {y_new} vs 2·old {}", 2 * q_old);
            } else if mag < 1 << 16 && q_old.unsigned_abs() < 32767 {
                band += 1;
                assert_eq!(y_new, 2 * q_old, "j={j}: in [4, 8) the KF19 x = 1 value must EQUAL the Q3.12 one");
            } else {
                past += 1;
            }
        }
        assert!(below > 0 && band > 0 && past > 0, "every band reached: below {below}, [4, 8) {band}, past {past}");
    }

    #[test]
    fn rmsnorm_zero_vector_is_zero() {
        let w = int16_tensor(vec![16384; 8], 1, 8, vec![-14]);
        let mut s = Sites::new();
        // Zero input, e = -40 (AF1 zero rule): eps dominates, output zeros.
        let y = rmsnorm(&[0; 8], AF1_ZERO_E, &w, "test", &mut s);
        assert_eq!(y, vec![0; 8]);
    }

    // ---- l2norm + q-scale ----

    /// f64 model: y = x/sqrt(Σx²+1e-6) in Q0.15; single divRNE after isqrt
    /// -> 1 ulp. Exercised on two input grids (Q6.9 and Q3.12).
    /// The AF1 store by ALIGNMENT, as it was (every nonzero row left-shifted to the finest grid in 128 bits): the
    /// reference for the inputs where that shift is exact, written here so the store cannot be checked by itself.
    fn compute_aligned_store_reference(raw: &RawRows) -> (Af1, u64) {
        let Some(g_min) = raw.dots.iter().zip(&raw.grids).filter(|(d, _)| **d != 0).map(|(_, g)| *g).min() else {
            return (Af1 { vals: vec![0; raw.dots.len()], e: AF1_ZERO_BASE }, 0);
        };
        let aligned: Vec<i128> = raw.dots.iter().zip(&raw.grids).map(|(&d, &g)| (d as i128).wrapping_shl((g - g_min) as u32)).collect();
        let mut sites = Sites::new();
        let a = af1_store_i128(&aligned, g_min, &mut sites);
        (a, sites.af1_store_sat)
    }

    /// **The AF1 store is exact for ANY spread of the rows' grids.** Aligning every row to the finest grid by a left
    /// shift in 128 bits is exact only while the row's bit length plus its shift stays within 127 (an `assert!(s < 80)`
    /// lets 76–79 through at the widest dot, losing top bits in every build). Each row is encoded from its own exact
    /// value:
    /// - wherever that alignment is exact, the base, the values and the saturation count are the reference's, on 4,000
    ///   random stores (spreads to 60, dots to 2^51, every sign, zero rows);
    /// - past it (a 2^51 row and a 2^−117 one: a shift of 77), the store is the store of the large row alone, the tiny
    ///   row rounding to 0 at the base, as the exact values say; the reference's wrapped shift gives another vector.
    #[test]
    fn the_af1_store_is_exact_for_any_spread_of_the_rows_grids() {
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut checked = 0;
        for case in 0..4000 {
            let n = 1 + (next() % 9) as usize;
            let raw = RawRows {
                dots: (0..n)
                    .map(|_| {
                        let bits = (next() % 52) as u32;
                        let v = (next() % (1u64 << bits).max(1)) as i64;
                        if next() % 7 == 0 { 0 } else if next() % 2 == 0 { -v } else { v }
                    })
                    .collect(),
                grids: (0..n).map(|_| (next() % 61) as i32 - 30 - (case % 3) as i32 * 10).collect(),
            };
            let mut sites = Sites::new();
            let got = raw.to_af1(&mut sites);
            let (want, want_sat) = compute_aligned_store_reference(&raw);
            assert_eq!((got.e, &got.vals, sites.af1_store_sat), (want.e, &want.vals, want_sat), "case {case}: {raw:?}");
            checked += 1;
        }
        assert_eq!(checked, 4000);
        // The exact comparison's edge: two rows whose top bits sit at the same power of two, one of them a power of two
        // (`ceil_log2` differs by one between them), on different grids and in both orders.
        for k in [1i64, 20, 47] {
            for g0 in [-30i32, 0, 12] {
                let (a, b) = (((1i64 << k) + 1, g0), (1i64 << (k + 3), g0 - 3));
                for (x, y) in [(a, b), (b, a)] {
                    let raw = RawRows { dots: vec![x.0, -y.0], grids: vec![x.1, y.1] };
                    let got = raw.to_af1(&mut Sites::new());
                    let (want, _) = compute_aligned_store_reference(&raw);
                    assert_eq!((got.e, &got.vals), (want.e, &want.vals), "k {k}, g0 {g0}: {raw:?}");
                }
            }
        }
        // Past the reference alignment's shift: (2^51 − 1)·2^−40 beside 1·2^−117 (a spread of 77; 51 + 77 bits leave 128).
        let big = (1i64 << 51) - 1;
        let wide = RawRows { dots: vec![big, 1], grids: vec![-40, -117] };
        let alone = RawRows { dots: vec![big, 0], grids: vec![-40, -117] };
        let (got, want) = (wide.to_af1(&mut Sites::new()), alone.to_af1(&mut Sites::new()));
        assert_eq!((got.e, &got.vals), (want.e, &want.vals), "the tiny row rounds to 0 at the large row's base");
        assert_ne!(got.vals[0], 0, "the premise: the large row is stored");
        let (old, _) = compute_aligned_store_reference(&wide);
        assert_ne!((old.e, old.vals), (got.e, got.vals), "the premise: the old alignment's shift lost the large row's top bits");
    }

    /// **`kda_z9`'s alignment is exact or refused, never wrapped.** A shift that would lose a top bit panics by
    /// name in every build (never wraps silently); `check_kda_z9_exponents` refuses at load every checkpoint where an
    /// input could reach one, by name, exactly one past each bound, and admits the bound itself.
    #[test]
    fn kda_z9_shifts_are_exact_or_refused_and_the_bound_is_checked_at_load() {
        let dt = Int16Tensor { shape: vec![1], rows: 1, cols: 1, q: vec![100], e_rows: vec![-12], per_tensor: true };
        // An admitted case: the dot 2^40 on grid −2 beside dt 100 on grid −12, z = 2^38 + 100·2^−12 on Q6.9, clamped.
        let ok = RawRows { dots: vec![1 << 40], grids: vec![-2] };
        assert_eq!(kda_z9(&ok, &dt, &mut Sites::new()), vec![32767], "the premise: an exact sum, clamped");
        // A dot 80 grids above dt with 51 bits: 131 bits.
        let wrap = RawRows { dots: vec![(1 << 50) + 3], grids: vec![-12 + 80] };
        let r = std::panic::catch_unwind(|| kda_z9(&wrap, &dt, &mut Sites::new()));
        let msg = r.err().and_then(|p| p.downcast_ref::<String>().cloned()).unwrap_or_default();
        assert!(msg.contains("kda_z9: a shift of 80"), "a shift past 127 bits panics by name: `{msg}`");
        // The load bound: cols 128 (bitlen 8) gives the dot 45 bits; with b_x at most 17, e_r − e_dt ≤ 127 − 45 − 17 = 65.
        let (b_min, b_max) = (AF1_E_MIN - AF1_BASE_OFFSET, AF1_E_MAX - AF1_BASE_OFFSET);
        let up = 127 - 45 - b_max;
        assert!(check_kda_z9_exponents(&[-12 + up], 128, -12).is_ok(), "the dot's bound itself is admitted");
        let e = check_kda_z9_exponents(&[0, -12 + up + 1], 128, -12).expect_err("one past the dot's bound");
        assert!(e.contains("f_b row 1") && e.contains("dt_bias"), "refused by name and row: {e}");
        let down = 127 - 16 + b_min;
        assert!(check_kda_z9_exponents(&[-12 - down], 128, -12).is_ok(), "dt_bias's bound itself is admitted");
        let e = check_kda_z9_exponents(&[-12 - down - 1], 128, -12).expect_err("one past dt_bias's bound");
        assert!(e.contains("f_b row 0") && e.contains("dt_bias's exponent"), "refused by name: {e}");
    }

    #[test]
    fn l2norm_exact_vs_f64_and_the_eps_band() {
        // The L2 norm the machine runs (`l2norm_q015_exact`, `model.rs`'s KDA q/k), against f64 (the only L2
        // test called `l2norm_q015`, which nothing outside the tests calls).
        let mut lcg = Lcg(7);
        for &g in &[-9i32, -20, -30] {
            let x: Vec<i128> = (0..32).map(|_| (lcg.i16() / 8) as i128).collect();
            let y = l2norm_q015_exact(&x, g, &mut Sites::new());
            let xf: Vec<f64> = x.iter().map(|&v| v as f64 * (g as f64).exp2()).collect();
            let n = (xf.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
            for j in 0..32 {
                let want = (xf[j] / n * 32768.0).clamp(-32768.0, 32767.0);
                assert!((y[j] as f64 - want).abs() <= 1.0 + 1e-6, "g={g} j={j}: got {} want {want}", y[j]);
            }
        }
        // Spec §6.2's ε̂ at its edges, on x = [3, 4] (|x| = 5): ε̂ = 0 at g ≥ −9 (−2g < 20), so 3/5 and 4/5 in Q0.15;
        // at −2g = 126 the exact ε̂ ≈ 2^106 dominates; from 127 on ε̂ = 2^127 − 1, and every output is 0.
        for (g, want) in [(0, [19661i16, 26214]), (-9, [19661, 26214]), (-63, [0, 0]), (-64, [0, 0]), (-100, [0, 0]), (-120, [0, 0])] {
            assert_eq!(l2norm_q015_exact(&[3, 4], g, &mut Sites::new()), want, "x = [3, 4] at g = {g}");
        }
        // The band's EDGE pinned by a value that tells the two sides apart ([3, 4] gives 0 on either side, so it
        // cannot): x = [2^45] gives 125 at −2g = 126 (the exact ε̂) and 0 at 127 (ε̂ = 2^127 − 1). A
        // band starting one grid early gives 0 at −63.
        for (g, want) in [(-63, 125i16), (-64, 0)] {
            assert_eq!(l2norm_q015_exact(&[1i128 << 45], g, &mut Sites::new()), vec![want], "x = [2^45] at g = {g}");
        }
    }

    /// **At grids far from the store's, the machine computes the value the spec defines, never panics.** The inputs:
    /// a KDA row and `dt_bias` from the BF16 word 0x7880 (mantissa 16384, exponent 100), admitted at load, whose Q6.9
    /// conversion shifts by 109: 32767, counted as the LUT-domain clamp. One AF1 dot of 16384 at grid 117 (no spread at
    /// all), whose KF19 store shifts by 100: the rail ±4,194,176, counted once, as at grid 91. And an AF1 value past
    /// 2^21 with NO saturation (3·2^37 at base 17 = 3,145,728: the exponent cap binds and the mantissa fits), which
    /// §2.5's bound states.
    #[test]
    fn extreme_grids_saturate_as_the_spec_defines_never_panic() {
        assert!(check_kda_z9_exponents(&[100], 128, 100).is_ok(), "the premise: the pair is admitted at load");
        let dt = Int16Tensor { shape: vec![1], rows: 1, cols: 1, q: vec![16384], e_rows: vec![100], per_tensor: true };
        let mut s = Sites::new();
        assert_eq!(kda_z9(&RawRows { dots: vec![16384], grids: vec![100] }, &dt, &mut s), vec![32767], "z clamps to Q6.9's top");
        assert_eq!(s.lut_domain_clamp, 1, "counted once, as the LUT-domain clamp");
        for (d, g, want) in [(16384i64, 117, 4_194_176i32), (16384, 91, 4_194_176), (-16384, 117, -4_194_176)] {
            let mut s = Sites::new();
            let a = RawRows { dots: vec![d], grids: vec![g] }.to_af1(&mut s);
            assert_eq!((a.e, a.vals.clone(), s.af1_store_sat), (17, vec![want], 1), "dot {d} at grid {g}");
        }
        for (g, want) in [(37, 3_145_728i32), (36, 1_572_864)] {
            let mut s = Sites::new();
            let a = RawRows { dots: vec![3], grids: vec![g] }.to_af1(&mut s);
            assert_eq!((a.e, a.vals.clone(), s.af1_store_sat), (17, vec![want], 0), "3 at grid {g}: past 2^21, unsaturated");
        }
        // The saturating regrid itself: exact while the value fits 127 bits at any shift, ±i128::MAX past it.
        assert_eq!(regrid_i128_sat(1, 120, 0), 1i128 << 120);
        assert_eq!(regrid_i128_sat(1, 126, 0), 1i128 << 126, "the last representable bit");
        assert_eq!(regrid_i128_sat(-1, 126, 0), -(1i128 << 126));
        assert_eq!(regrid_i128_sat(3, 126, 0), i128::MAX);
        assert_eq!(regrid_i128_sat(-3, 126, 0), -i128::MAX);
        assert_eq!(regrid_i128_sat(1, 127, 0), i128::MAX);
        assert_eq!(regrid_i128_sat(-1, 127, 0), -i128::MAX);
        assert_eq!(regrid_i128_sat(i128::MIN, 1, 0), -i128::MAX);
        assert_eq!(regrid_i128_sat(1, i32::MIN, i32::MAX), 0, "a huge right shift is zero, not an i32 subtraction panic");
        assert_eq!(regrid_i128_sat(-1, i32::MIN, i32::MAX), 0);
        assert_eq!(regrid_i128_sat(0, i32::MAX, i32::MIN), 0);
        assert_eq!(regrid_i128_sat(1, i32::MAX, i32::MIN), i128::MAX);
        assert_eq!(regrid_i128_sat(5, 0, 1), regrid_i128(5, 0, 1));

        // The clamped conversions at a checkpoint grid past the asserting range give the spec's clamped value,
        // never a panic.
        let luts = Luts::from_spec();
        let mut s = Sites::new();
        let beta = kda_beta(&RawRows { dots: vec![16384], grids: vec![100] }, 1, &luts, &mut s);
        assert_eq!((beta, s.lut_domain_clamp), (vec![luts.sig(32767)], 1), "kda_beta at grid 100");
        let (r, clamped) = router_score(16384, 100, &luts);
        assert_eq!((r, clamped), (luts.sig(32767) as i64, true), "the router's σ argument at grid 100");
        let mut s = Sites::new();
        let num = softmax_numerators_q510(&[-16384, 0], 100, &luts, &mut s);
        assert_eq!((num, s.lut_domain_clamp), (vec![luts.exp(-32768), luts.exp(0)], 1), "softmax at grid 100");
        let w = Af1 { vals: vec![16384; 4], e: 17 };
        let taps = Int16Tensor { shape: vec![1, 4, 4], rows: 1, cols: 16, q: vec![1; 16], e_rows: vec![100], per_tensor: true };
        let mut s = Sites::new();
        assert_eq!(conv4_silu(&[w.clone(), w.clone(), w.clone()], &w, &taps, &luts, &mut s).len(), 4);
        let mut s = Sites::new();
        let (ex, g) = conv4_silu_exact(&[w.clone(), w.clone(), w.clone()], &w, &taps, &luts, &mut s);
        assert_eq!((ex.len(), g), (4, 102));
    }

    /// **The AttnRes mix at a negative score shift is the spec's 0 in every build.** The
    /// inputs: two opposite residuals and a synthetic per-tensor weight of exponent −148 (two finite BF16 factors of
    /// 2⁻⁶⁷, combined mantissa 16384); the score's `k = 20 + e_w = −128`, where a plain shift by 128 would panic in the
    /// checked build and return 1023 in release; equal scores give equal weights and a zero mixture.
    #[test]
    fn the_attnres_mix_at_a_negative_shift_is_zero_never_a_panic() {
        let luts = Luts::from_spec();
        let a = vec![65536i64; 4];
        let b = vec![-65536i64; 4];
        let w = Int16Tensor { shape: vec![1, 4], rows: 1, cols: 4, q: vec![16384; 4], e_rows: vec![-148], per_tensor: true };
        let mut s = Sites::new();
        let out = mix_entries(&[&a[..], &b[..]], &w, &luts, &mut s);
        assert_eq!(out, vec![0i64; 4], "equal scores, the zero mixture");
        // At e_w = −147 (k = −127) the denominator 61,440,366·2^127 leaves u128; the mix must be 0 in
        // both profiles and C, never a division by zero.
        let w = Int16Tensor { shape: vec![1, 4], rows: 1, cols: 4, q: vec![16384; 4], e_rows: vec![-147], per_tensor: true };
        let a = vec![60000i64; 4];
        let b = vec![-60000i64; 4];
        let mut s = Sites::new();
        assert_eq!(mix_entries(&[&a[..], &b[..]], &w, &luts, &mut s), vec![0i64; 4], "the −147 pair");
    }

    /// **The softmax's max subtraction is exact in 128 bits.** The project's `i64::MIN / i64::MAX`
    /// pair: the difference leaves i64, so an i64 subtraction would panic in the checked build and wrap in C; the spec's value is
    /// the floor clamp for the smaller and 0 for the maximum.
    #[test]
    fn the_softmax_difference_is_exact_in_128_bits() {
        let luts = Luts::from_spec();
        let mut s = Sites::new();
        let num = softmax_numerators_q510(&[i64::MIN, i64::MAX], -10, &luts, &mut s);
        assert_eq!(num, vec![luts.exp(-32768), luts.exp(0)], "the i64::MIN/MAX pair");
        assert_eq!(s.lut_domain_clamp, 1, "the smaller clamps at the floor");
    }

    #[test]
    fn l2norm_vs_f64() {
        let mut lcg = Lcg(99);
        for &g in &[-9i32, -12] {
            let x: Vec<i16> = (0..32).map(|_| lcg.i16() / 8).collect();
            let mut s = Sites::new();
            let y = l2norm_q015(&x, g, &mut s);
            let xf: Vec<f64> = x.iter().map(|&v| v as f64 * (g as f64).exp2()).collect();
            let n = (xf.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
            for j in 0..32 {
                let want = (xf[j] / n * 32768.0).clamp(-32768.0, 32767.0);
                assert!(
                    (y[j] as f64 - want).abs() <= 1.0 + 1e-6,
                    "g={g} j={j}: got {} want {want}",
                    y[j]
                );
            }
        }
        let mut s = Sites::new();
        // Zero vector -> zeros (matches x/sqrt(eps) = 0).
        assert_eq!(l2norm_q015(&[0i16; 4], -9, &mut s), vec![0; 4]);
        // Unit vector along one axis: |y| can round to 32768 -> saturates.
        let y = l2norm_q015(&[512, 0, 0, 0], -9, &mut s);
        assert_eq!(y[0], 32767);
        assert!(s.l2norm_round_sat > 0);
    }

    #[test]
    fn inv_sqrt_q15_exact_constants() {
        // RNE(2^15/sqrt(n)) checked against f64 (f64 is correctly rounded
        // well past 15 bits for these n).
        for n in [32usize, 64, 96, 128, 192] {
            let want = (32768.0 / (n as f64).sqrt()).round_ties_even() as i64;
            assert_eq!(inv_sqrt_q15(n), want, "n={n}");
        }
    }

    // ---- conv4 + SiLU ----

    /// Integer-per-unit of the conv+SiLU store, derived from the grid
    /// constant so a grid revision does not silently invalidate the f64 model
    /// these tests compare against. This test had 2^12 baked into three
    /// expressions (a literal broke once when the grid moved).
    const SCALE: f64 = (1u64 << ((-CONV_SILU_GRID) as u32)) as f64;

    /// Store rail in real units: the largest magnitude the store can hold.
    /// The v store's rail: KF19's `(2^15 − 1)·2^7` on its base (it was i16's 32767), DERIVED.
    const STORE_RAIL: f64 = KF19_W_MAX as f64 / SCALE;

    /// f64 model of the revised op: y = x_exact·σ(RNE_q69(x)) on Q3.12.
    /// Integer path: exact conv sum, σ from L_sig (RNE-exact entries), one
    /// RNE to Q3.12 -> tolerance 1 Q3.12 ulp + the L_sig half-ulp mapped
    /// through |x| (bounded by the test operand sizes).
    /// The sums over values a party could supply: a sum that leaves its type panics BY NAME in every build (in a
    /// referee, the referee's failure: a rule's inputs outside 32 bits are refused before it), never wraps into a
    /// value. Σx² over four `i64::MIN` leaves u128 (wrapping, it would reach 0 and pass the 2^100 bound); the residual
    /// add of a term to `i64::MAX` leaves i64 (`Model::add_af1_into_p`). The softmax's `l − m` over
    /// `[i64::MIN, i64::MAX]` is the exact 128-bit difference, which `the_softmax_difference_is_exact_in_128_bits` pins
    /// at the spec's value.
    #[test]
    fn the_party_reachable_sums_panic_by_name_in_every_build() {
        let msg = |r: std::thread::Result<()>| match r {
            Ok(()) => "computed".to_string(),
            Err(p) => p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_default(),
        };
        let ss = msg(std::panic::catch_unwind(|| { let _ = rms_scale_arg(&[i64::MIN; 4], -16, RMS_EPS_DEN, &mut Sites::new()); }));
        assert!(ss.contains("Σx² leaves 128 bits"), "Σx²: {ss}");
        let luts = luts();
        let add = msg(std::panic::catch_unwind(|| {
            let mut p = vec![i64::MAX; 2];
            crate::model::Model::add_af1_into_p(&mut p, &Af1 { vals: vec![1, 1], e: crate::state::P_GRID }, &mut Sites::new());
        }));
        assert!(add.contains("residual add: the sum leaves 64 bits"), "the residual add: {add}");
        // The controls: in range, they compute.
        assert_eq!(msg(std::panic::catch_unwind(|| { let _ = rms_scale_arg(&[i32::MIN as i64; 4], -16, RMS_EPS_DEN, &mut Sites::new()); })), "computed");
        assert_eq!(msg(std::panic::catch_unwind(|| drop(softmax_numerators_q510(&[-(1 << 40), 1 << 40], -16, &luts, &mut Sites::new())))), "computed");
    }

    /// The convolution: a spread of 79 (inside the assertion's bound of 80) with values near 2^21 makes `acc·σ` leave
    /// 128 bits. Unchecked, it would wrap in a release build (a value, so a ruling) and panic in a build with overflow
    /// checks: it panics, by name, in every build, in both convolutions (the exact q/k path and the stored v path). The
    /// same windows at spread 60 compute. A referee's pre-state cannot reach it: its window bases are refused outside
    /// the AF1 range [−47, 17] when it is read (a spread of at most 64).
    #[test]
    fn conv4_overflow_panics_by_name_in_every_build() {
        let luts = luts();
        let d = 4;
        let af1 = |e: i32| Af1 { vals: vec![(1 << 21) - 1; d], e };
        let taps = int16_tensor(vec![32767; 4 * d], 1, 4 * d, vec![-16]);
        let named = |r: std::thread::Result<()>| match r {
            Ok(()) => "computed".to_string(),
            Err(p) => p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_default(),
        };
        for (spread, overflows) in [(79, true), (60, false)] {
            let (w, cur) = ([af1(-spread), af1(0), af1(0)], af1(0));
            let exact = named(std::panic::catch_unwind(|| drop(conv4_silu_exact(&w, &cur, &taps, &luts, &mut Sites::new()))));
            let stored = named(std::panic::catch_unwind(|| drop(conv4_silu(&w, &cur, &taps, &luts, &mut Sites::new()))));
            for (which, got) in [("conv4_silu_exact", exact), ("conv4_silu", stored)] {
                if overflows {
                    assert!(got.contains("conv4: acc·σ leaves 128 bits"), "{which} at spread {spread}: {got}");
                } else {
                    assert_eq!(got, "computed", "{which} at spread {spread}");
                }
            }
        }
    }

    #[test]
    fn conv4_silu_vs_f64() {
        let luts = luts();
        let mut lcg = Lcg(1234);
        let d = 16;
        let mk = |lcg: &mut Lcg, e: i32| Af1 {
            vals: (0..d).map(|_| (lcg.i16() / 4) as i32).collect(),
            e,
        };
        let w0 = mk(&mut lcg, -13);
        let w1 = mk(&mut lcg, -12);
        let w2 = mk(&mut lcg, -14);
        let cur = mk(&mut lcg, -12);
        let taps_q: Vec<i16> = (0..4 * d).map(|_| lcg.i16() / 2).collect();
        let taps = int16_tensor(taps_q.clone(), 1, 4 * d, vec![-16]);
        let mut s = Sites::new();
        let y = conv4_silu(&[w0.clone(), w1.clone(), w2.clone()], &cur, &taps, &luts, &mut s);
        let win = [&w0, &w1, &w2, &cur];
        for j in 0..d {
            let mut acc = 0.0f64;
            for (t, e) in win.iter().enumerate() {
                acc += (e.vals[j] as f64 * (e.e as f64).exp2())
                    * (taps_q[j * 4 + t] as f64 * (-16f64).exp2());
            }
            // f64 model INCLUDING the Q6.9 quantization of the σ argument.
            // `SCALE` is derived from CONV_SILU_GRID rather than written as
            // 4096: this test had 2^12 baked in three places and failed the
            // Q3.12 → Q5.10 revision for that reason alone, which is a test
            // measuring the grid instead of the op.
            let aq = (acc * 512.0).round_ties_even().clamp(-32768.0, 32767.0) / 512.0;
            let want = acc / (1.0 + (-aq).exp()) * SCALE;
            // 1 ulp for the final RNE + L_sig half-ulp scaled by |x|·SCALE/2^15.
            let tol = 1.0 + acc.abs() * SCALE / 65536.0 + 1e-9;
            assert!(
                (y[j] as f64 - want).abs() <= tol,
                "j={j}: got {} want {want}",
                y[j]
            );
        }
        assert_eq!(s.fixed_grid_sat, 0);
        // Small-signal fidelity (the reason for the revision): a tiny input
        // keeps ~x/2 with Q3.12 resolution.
        let z = Af1 { vals: vec![0; 4], e: AF1_ZERO_E };
        let cur = Af1 { vals: vec![80, -80, 8, 0], e: -12 }; // ~0.02
        let taps = int16_tensor(
            vec![0, 0, 0, 16384, 0, 0, 0, 16384, 0, 0, 0, 16384, 0, 0, 0, 16384],
            1,
            16,
            vec![-14],
        );
        let y = conv4_silu(&[z.clone(), z.clone(), z.clone()], &cur, &taps, &luts, &mut s);
        for (j, &cv) in cur.vals.iter().enumerate() {
            let x = cv as f64 * (-12f64).exp2(); // `cur` is declared at e = -12
            let want = x / (1.0 + (-x).exp()) * SCALE;
            assert!((y[j] as f64 - want).abs() <= 1.0, "small j={j}: {} vs {want}", y[j]);
        }
    }

    /// `kda_v_preclamp` must report the PEAK, not the rail.
    ///
    /// The observation this guards is the one that sizes a grid revision:
    /// a trained model drives this store
    /// past Q3.12 on natural text, and the pre-existing `kda_v_q312` reading
    /// is taken after `sat16`, so it reports 32767·2^−12 = 7.999756 on every
    /// saturating run regardless of how far past the rail the data went.
    ///
    /// An observer moved (or written) after the clamp reproduces that number
    /// exactly and looks like working instrumentation — a plausible amax, in
    /// the right units, that happens to be a constant. So the assertion is not
    /// "a value was recorded" but **strictly greater than the rail**, which is
    /// the one thing a post-clamp reading can never be, plus the value itself
    /// to catch an observation on the wrong grid (off by 2^k reads as an
    /// equally plausible amax).
    #[test]
    fn conv4_silu_preclamp_amax_exceeds_the_rail() {
        let luts = luts();
        let z = Af1 { vals: vec![0; 4], e: AF1_ZERO_E };
        // The saturating magnitude is DERIVED from the rail, not written as a
        // number: at 2·rail, σ(x) ≈ 1 so x·σ(x) ≈ 2·rail clears it with room,
        // while −2·rail is killed by σ and rail/2 sits inside the grid. One of
        // four elements saturates, so the counter firing is discriminating
        // rather than universal. Written as a literal (12.0, for Q3.12) this
        // test once silently stopped saturating when the grid moved, and asserted nothing.
        let big = (2.0 * STORE_RAIL) as i64; // e = −4 keeps this inside i16 (AF1 inputs stay i16-range until B)
        let cur = Af1 {
            vals: vec![
                i16::try_from(big << 4).unwrap() as i32,
                -(i16::try_from(big << 4).unwrap() as i32),
                i16::try_from((big << 4) / 4).unwrap() as i32,
                0,
            ],
            e: -4,
        };
        let taps = int16_tensor(
            vec![0, 0, 0, 16384, 0, 0, 0, 16384, 0, 0, 0, 16384, 0, 0, 0, 16384],
            1,
            16,
            vec![-14],
        );
        let mut s = Sites::new();
        let y = conv4_silu(&[z.clone(), z.clone(), z.clone()], &cur, &taps, &luts, &mut s);

        // The run must actually saturate, or the property below is vacuous.
        assert_eq!(s.fixed_grid_sat, 1, "expected exactly one saturating element");
        assert_eq!(y[0], KF19_W_MAX, "the store itself must sit at the KF19 rail");

        let rail = STORE_RAIL;
        let got = s.amax["kda_v_preclamp"];
        assert!(
            got > rail,
            "kda_v_preclamp {got} is not above the rail {rail} — a post-clamp \
             reading reports exactly the rail and cannot size a revision"
        );
        // x·σ(x) at x = 2·rail, RNE'd onto the store grid. A wrong-grid
        // observation lands at half or double this and fails here rather than
        // passing the rail assertion above.
        // σ is the LUT's OWN value at the clamped Q6.9 argument (at the KF19 rail, x ≈ 1023, the
        // LUT's largest σ = 1 − 2^-15 falls x·2^-15 ≈ 0.03 short of 1, past 2 ulp of the finer grid; the f64
        // logistic the test used was only accurate while the rail was small).
        let x = big as f64;
        let q69 = ((x * 512.0).round() as i64).clamp(-32768, 32767) as i16;
        let want = x * (luts.sig(q69) as f64 / 32768.0);
        assert!(
            (got - want).abs() <= 2.0 / SCALE,
            "kda_v_preclamp {got} is not the peak {want} (within 2 ulp)"
        );
    }

    /// The attributed breakdown must account for the total, or the total is
    /// the only number anyone can quote and the attribution is decoration.
    /// Seeded by construction: this drives two DIFFERENT contributors
    /// (`kda_v` via conv4_silu, `af1_q69` via the LUT-input requantization)
    /// and requires both to appear separately AND to sum to the total.
    #[test]
    fn fixed_grid_breakdown_accounts_for_the_total() {
        let luts = luts();
        let mut s = Sites::new();

        // Contributor 1: the KDA v store, saturated as in the preclamp test
        // (magnitude derived from the rail, for the same reason).
        let z = Af1 { vals: vec![0; 4], e: AF1_ZERO_E };
        let big = (2.0 * STORE_RAIL) as i64;
        let cur = Af1 {
            vals: vec![
                i16::try_from(big << 4).unwrap() as i32,
                -(i16::try_from(big << 4).unwrap() as i32),
                i16::try_from((big << 4) / 4).unwrap() as i32,
                0,
            ],
            e: -4,
        };
        let taps = int16_tensor(
            vec![0, 0, 0, 16384, 0, 0, 0, 16384, 0, 0, 0, 16384, 0, 0, 0, 16384],
            1,
            16,
            vec![-14],
        );
        let _ = conv4_silu(&[z.clone(), z.clone(), z.clone()], &cur, &taps, &luts, &mut s);
        assert_eq!(s.fixed_grid_by_site.get("kda_v"), Some(&1));

        // Contributor 2: AF1 -> Q6.9, whose rail is ±63.998. 100.0 clears it.
        let big = Af1 { vals: vec![25600, -25600, 128], e: -8 }; // 100.0, −100.0, 0.5
        let _ = af1_to_q69(&big, &mut s);
        assert_eq!(s.fixed_grid_by_site.get("af1_q69"), Some(&2));

        let summed: u64 = s.fixed_grid_by_site.values().sum();
        assert_eq!(
            summed, s.fixed_grid_sat,
            "breakdown {:?} does not account for total {}",
            s.fixed_grid_by_site, s.fixed_grid_sat
        );
        // And the two sites are distinguishable, which is the whole point:
        // a single shared total could not have told these apart.
        assert_eq!(s.fixed_grid_by_site.len(), 2);
        // af1_q69 carries the pre-clamp reading; 100.0 is above
        // the ±63.998 rail, so this must report the peak and not the rail.
        assert!(s.amax["af1_q69_preclamp"] > 63.998, "{}", s.amax["af1_q69_preclamp"]);
    }

    // ---- MXFP8 encode ----

    /// f64 model of E4M3-with-shared-scale fake quantization.
    fn e4m3_ref(x: f64) -> f64 {
        // Round |x| (already divided by the block scale) to E4M3, RNE.
        if x == 0.0 {
            return 0.0;
        }
        let a = x.abs();
        if a >= 448.0 {
            return 448.0 * x.signum();
        }
        let e = a.log2().floor() as i32;
        let step = (e.max(-6) - 3) as f64;
        let step = step.exp2();
        let q = (a / step).round_ties_even() * step;
        q.min(448.0) * x.signum()
    }

    #[test]
    fn mxfp8_encode_vs_f64() {
        let mut lcg = Lcg(5);
        let mut s = Sites::new();
        let vals: Vec<i16> = (0..64).map(|_| lcg.i16()).collect();
        let x = Af1 { vals: vals.iter().map(|&v| v as i32).collect(), e: -17 };
        let m = af1_to_mxfp8(&x, &mut s);
        for b in 0..2 {
            let blk = &vals[b * 32..(b + 1) * 32];
            let amax = blk.iter().map(|v| (*v as f64 * (-17f64).exp2()).abs()).fold(0.0, f64::max);
            let se = (amax / 448.0).log2().ceil();
            assert_eq!(m.scale_exps[b] as f64, se, "block {b} scale");
            for (j, &bv) in blk.iter().enumerate() {
                let xr = bv as f64 * (-17f64).exp2();
                let want = e4m3_ref(xr / se.exp2());
                let got = m.ahat[b * 32 + j] as f64 / 512.0;
                assert!(
                    (got - want).abs() < 1e-9,
                    "b={b} j={j}: got {got} want {want} (x={xr})"
                );
            }
        }
    }

    #[test]
    fn mxfp8_encode_edges() {
        let mut s = Sites::new();
        // Zero block.
        let z = af1_to_mxfp8(&Af1 { vals: vec![0; 32], e: -10 }, &mut s);
        assert_eq!(z.scale_exps[0], ZERO_BLOCK_SCALE_EXP);
        assert!(z.ahat.iter().all(|&a| a == 0));
        // amax exactly 448·2^k: normalized amax = 448, no clamp.
        let mut v = vec![0i32; 32];
        v[0] = 448;
        let m = af1_to_mxfp8(&Af1 { vals: v, e: 0 }, &mut s);
        assert_eq!(m.scale_exps[0], 0);
        assert_eq!(m.ahat[0], 229376);
        assert_eq!(s.e4m3_clamp, 0);
        // amax = 895 (not a power-of-2 multiple of 448): ceil -> scale 1,
        // normalized 447.5 -> RNE lands on exactly 448. No clamp, ever
        // (forbidden site under the ceil rule).
        let mut v = vec![0i32; 32];
        v[0] = 895;
        v[1] = 440;
        let m = af1_to_mxfp8(&Af1 { vals: v, e: 0 }, &mut s);
        assert_eq!(m.scale_exps[0], 1);
        assert_eq!(m.ahat[0], 229376);
        assert_eq!(s.e4m3_clamp, 0);
        // 440 normalized by 2^1 = 220 -> E4M3: e=7, step 16, 13.75 -> 14 -> 224.
        assert_eq!(m.ahat[1] as f64 / 512.0, e4m3_ref(220.0));
        // Subnormal ties-to-even: value 2.5 in Â units -> 2 (even).
        let mut s2 = Sites::new();
        let m = af1_to_mxfp8(&Af1 { vals: vec![5, 448 << 3, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], e: 0 }, &mut s2);
        // amax = 3584 = 448·2^3 -> scale_exp 3; element 5 -> Â units 5·2^(0-3+9) = 5·2^6 = 320.
        assert_eq!(m.scale_exps[0], 3);
        // 320: fl = 8, step 32, 320/32 = 10 exact -> 320.
        assert_eq!(m.ahat[0], 320);
    }

    // ---- MXFP4 × MXFP8 matmul ----

    /// f64 model with the Δmax = 24 clamp reproduced; single-block cases are
    /// exact, multi-block within-spread cases have only alignment-rshr dust.
    #[test]
    fn matmul_mxfp4_vs_f64() {
        let mut lcg = Lcg(31337);
        let (rows, cols) = (3, 64);
        let levels: [i8; 15] = [0, 1, -1, 2, -2, 3, -3, 4, -4, 6, -6, 8, -8, 12, -12];
        let doubled: Vec<i8> = (0..rows * cols).map(|_| levels[(lcg.next() % 15) as usize]).collect();
        let scale_exps: Vec<i16> = (0..rows * 2).map(|_| -3 - (lcg.next() % 4) as i16).collect();
        let w = Mxfp4Tensor::from_doubled(vec![rows, cols], rows, cols, doubled.clone(), scale_exps.clone());
        let ahat: Vec<i32> = (0..cols).map(|_| (lcg.next() % 400_000) as i32 - 200_000).collect();
        let ahat: Vec<i32> = ahat.iter().map(|&a| a.clamp(-229376, 229376)).collect();
        let a_scales: Vec<i16> = vec![-6, -8];
        let x = Mxfp8Vec { ahat: ahat.clone(), scale_exps: a_scales.clone() };
        let mut s = Sites::new();
        let raw = matmul_mxfp4(&w, &x, &mut s);
        for r in 0..rows {
            let mut want = 0.0f64;
            for b in 0..2 {
                let mut bs = 0.0f64;
                for j in 0..32 {
                    bs += doubled[r * cols + b * 32 + j] as f64 * ahat[b * 32 + j] as f64;
                }
                want += bs
                    * ((scale_exps[r * 2 + b] as f64 - 1.0) + (a_scales[b] as f64 - 9.0)).exp2();
            }
            let got = raw.dots[r] as f64 * (raw.grids[r] as f64).exp2();
            // Alignment dust: <= 1 accumulator ulp per rshr'd block.
            let ulp = (raw.grids[r] as f64).exp2();
            assert!((got - want).abs() <= 2.0 * ulp, "row {r}: {got} vs {want}");
        }
    }

    #[test]
    fn matmul_mxfp4_alignment_clamp() {
        // Two blocks 30 octaves apart: the quiet block must round to dust.
        let mut doubled = vec![0i8; 64];
        doubled[0] = 2; // loud block: 2·(Â=512)·2^(s_w-1+s_a-9)
        doubled[32] = 2; // quiet block, scale 30 lower
        let w = Mxfp4Tensor::from_doubled(vec![1, 64], 1, 64, doubled, vec![0, -30]);
        let mut ahat = vec![0i32; 64];
        ahat[0] = 512;
        ahat[32] = 512;
        let x = Mxfp8Vec { ahat, scale_exps: vec![0, 0] };
        let mut s = Sites::new();
        let raw = matmul_mxfp4(&w, &x, &mut s);
        assert_eq!(s.max_align_spread, 30);
        assert_eq!(s.align_clamp_hits, 1);
        // e_top = -10, e_acc = -34; loud block 1024 << 24; quiet 1024·2^-40 -> rshr(1024, 6) = 16.
        assert_eq!(raw.grids[0], -34);
        assert_eq!(raw.dots[0], (1024i64 << 24) + 16);
    }

    /// A tensor kept packed multiplies to exactly what its
    /// unpacked twin does. The twin is decoded by `mxfp4_unpack`, the decoder the conformance vectors pin, so the
    /// packed path's byte table is checked against an independent implementation, on every byte value.
    #[test]
    fn packed_and_doubled_forms_give_the_same_dots() {
        use kanonic_load::weights::{mxfp4_scale_exps, mxfp4_unpack};
        let mut lcg = Lcg(2026_11_21);
        for &(rows, cols) in &[(1usize, 32usize), (3, 64), (17, 256), (64, 512)] {
            let mut packed: Vec<u8> = (0..rows * cols / 2).map(|_| (lcg.next() % 256) as u8).collect();
            // Every byte value at least once in the larger tensors.
            if packed.len() >= 256 {
                for (b, v) in packed.iter_mut().take(256).enumerate() {
                    *v = b as u8;
                }
            }
            let scales: Vec<u8> = (0..rows * cols / 32).map(|_| 100 + (lcg.next() % 40) as u8).collect();
            let (doubled, se) = mxfp4_unpack(&packed, &scales, rows, cols).expect("unpack");
            let se_packed = mxfp4_scale_exps(packed.len(), &scales, rows, cols).expect("scales");
            assert_eq!(se, se_packed);
            // The mapped form: the same bytes in a file, read in place through a mapping.
            let path = std::env::temp_dir().join(format!("kanonic-mapped-test-{}-{rows}x{cols}.bin", std::process::id()));
            std::fs::write(&path, &packed).expect("write the test file");
            let map = std::sync::Arc::new(
                kanonic_load::mmap::Mmap::map(&std::fs::File::open(&path).expect("open")).expect("map"),
            );
            let mb = kanonic_load::weights::MappedBytes::new(map, 0..packed.len()).expect("in range");
            let m = Mxfp4Tensor::from_mapped(vec![rows, cols], rows, cols, mb, se_packed.clone());
            std::fs::remove_file(&path).expect("remove the test file");
            let d = Mxfp4Tensor::from_doubled(vec![rows, cols], rows, cols, doubled.clone(), se);
            let p = Mxfp4Tensor::from_packed(vec![rows, cols], rows, cols, packed, se_packed);
            assert_eq!(m.packed(), p.packed(), "{rows}x{cols}: the mapped bytes");
            for i in 0..rows * cols {
                assert_eq!(p.code(i), doubled[i], "{rows}x{cols}: code {i}");
            }
            assert_eq!(&*p.doubled(), &doubled[..]);
            for trial in 0..4 {
                let ahat: Vec<i32> = (0..cols).map(|_| (lcg.next() % 458_753) as i32 - 229_376).collect();
                let x = Mxfp8Vec { ahat, scale_exps: (0..cols / 32).map(|_| -12 + (lcg.next() % 8) as i16).collect() };
                let (mut s1, mut s2) = (Sites::new(), Sites::new());
                let a = matmul_mxfp4(&d, &x, &mut s1);
                let b = matmul_mxfp4(&p, &x, &mut s2);
                let c = matmul_mxfp4(&m, &x, &mut Sites::new());
                assert_eq!((&c.dots, &c.grids), (&b.dots, &b.grids), "{rows}x{cols}, trial {trial}: mapped");
                assert_eq!((a.dots, a.grids), (b.dots, b.grids), "{rows}x{cols}, trial {trial}");
                assert_eq!(s1.align_clamp_hits, s2.align_clamp_hits);
            }
        }
    }

    // ---- SiTU ----

    /// f64 model: 4·tanh(g/4)·σ(g)·25·tanh(u/25) on grid 2^-21. LUT entries
    /// are RNE-exact; the mulh is one more RNE at Q4.11. Tolerance: the
    /// product of grid errors — bound |Δ| ≤ (2^-12+2^-16+2^-11·..)·25 ≈
    /// dominated by the Q4.11 rounding × |u|≤25: 25·2^-12 ≈ 0.0062 real,
    /// i.e. ~12800 units at 2^-21. Use a relative-style bound instead.
    #[test]
    fn situ_glu_vs_f64() {
        let luts = luts();
        let mut lcg = Lcg(2024);
        let g: Vec<i16> = (0..64).map(|_| lcg.i16() / 4).collect();
        let u: Vec<i16> = (0..64).map(|_| lcg.i16() / 4).collect();
        let y = situ_glu(&g, &u, &luts);
        for j in 0..64 {
            let gf = g[j] as f64 / 512.0;
            let uf = u[j] as f64 / 512.0;
            let sig = 1.0 / (1.0 + (-gf).exp());
            let want = 4.0 * (gf / 4.0).tanh() * sig * 25.0 * (uf / 25.0).tanh();
            let got = y[j] as f64 * (-21f64).exp2();
            // One Q4.11 RNE on t (|Δt| ≤ 2^-12) times |tanh25(u)| ≤ 25, plus
            // LUT quantization of both factors: bound 25·2^-12 + 4·2^-11 + ε.
            assert!(
                (got - want).abs() <= 25.0 * (-12f64).exp2() + 4.2 * (-11f64).exp2(),
                "j={j}: got {got} want {want}"
            );
        }
    }

    // ---- softmax numerators + aggregation ----

    #[test]
    fn softmax_numerators_vs_f64() {
        let luts = luts();
        let mut s = Sites::new();
        // Logits on grid 2^-12.
        let logits: Vec<i64> = vec![4096, 0, -4096, 8192, 8192 - 2, -200_000];
        let e = softmax_numerators_q510(&logits, -12, &luts, &mut s);
        let m = 8192f64;
        for (j, &l) in logits.iter().enumerate() {
            // f64 model INCLUDING the Q5.10 requantization of the exponent
            // (logit grid 2^-12 -> Q5.10 is a 2-bit right shift, RNE).
            let q = (((l as f64 - m) / 4.0).round_ties_even()).max(-32768.0);
            let want = ((q / 1024.0).exp() * 65536.0).min(65535.0);
            assert!(
                (e[j] as f64 - want).abs() <= 1.0,
                "j={j}: got {} want {want}",
                e[j]
            );
        }
        // Max entry -> saturated 65535.
        assert_eq!(e[3], 65535);
    }

    #[test]
    fn softmax_aggregate_matches_rational() {
        let ehat = vec![65535u16, 32768, 1];
        let rows: Vec<Vec<i16>> = vec![vec![100, -50], vec![-200, 300], vec![32767, 32767]];
        let refs: Vec<&[i16]> = rows.iter().map(|r| r.as_slice()).collect();
        let out = softmax_aggregate(&ehat, &refs);
        let d: f64 = ehat.iter().map(|&e| e as f64).sum();
        for j in 0..2 {
            let num: f64 = ehat.iter().zip(&rows).map(|(&e, r)| e as f64 * r[j] as f64).sum();
            let want = (num / d).round_ties_even();
            // divRNE is exactly the rounded rational; f64 is exact here
            // (num < 2^53). Exact match required.
            assert_eq!(out[j] as f64, want, "j={j}");
        }
    }

    // ---- regrid ----

    #[test]
    fn regrid_round_trip_and_ties() {
        assert_eq!(regrid_i64(3, -10, -12), 12); // finer grid: exact shift
        assert_eq!(regrid_i64(3, -12, -10), 1); // 0.75 -> 1
        assert_eq!(regrid_i64(2, -12, -10), 0); // 0.5 tie -> 0
        assert_eq!(regrid_i64(6, -12, -10), 2); // 1.5 tie -> 2
        assert_eq!(regrid_i64(-6, -12, -10), -2);
    }

    #[test]
    fn to_fixed_i16_saturation_counts() {
        let mut ctr = 0u64;
        assert_eq!(to_fixed_i16(1 << 20, 0, 0, &mut ctr), i16::MAX);
        assert_eq!(ctr, 1);
        assert_eq!(to_fixed_i16(-(1 << 20), 0, 0, &mut ctr), i16::MIN);
        assert_eq!(ctr, 2);
        assert_eq!(to_fixed_i16(100, -9, -9, &mut ctr), 100);
        assert_eq!(ctr, 2);
    }

    // ---- KF19 ----

    /// **Both encoders against vectors from an exact-rational encoder
    /// written from the FORMAT TEXT (`reference/kf19_vectors.py`, Python `fractions`), never from this code. The counts
    /// are asserted so that a file that failed to load, or parsed to nothing, cannot pass.
    #[test]
    fn kf19_matches_the_independent_encoder() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../spec/kf19_vectors.txt");
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let (mut n_i, mut n_d, mut n_sat) = (0usize, 0usize, 0usize);
        let mut bad = Vec::new();
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let f: Vec<&str> = line.split_whitespace().collect();
            assert_eq!(f.len(), 5, "malformed vector line: {line}");
            let want_sat = f[4].starts_with("SAT");
            let want: i32 = match f[4] {
                "SAT+" => KF19_W_MAX,
                "SAT-" => -KF19_W_MAX,
                w => w.parse().unwrap(),
            };
            let mut sat = 0u64;
            let got = match f[0] {
                "I" => {
                    n_i += 1;
                    kf19_encode_i128(f[1].parse().unwrap(), f[2].parse().unwrap(), f[3].parse().unwrap(), &mut sat)
                }
                "D" => {
                    n_d += 1;
                    kf19_encode_div(f[1].parse().unwrap(), f[2].parse().unwrap(), f[3].parse().unwrap(), &mut sat)
                }
                k => panic!("unknown vector kind {k}"),
            };
            n_sat += want_sat as usize;
            if got != want || (sat == 1) != want_sat || !kf19_is_canonical(got) {
                bad.push(format!("{line} -> got {got} sat {sat}"));
            }
        }
        assert!(n_i > 40_000 && n_d > 35_000 && n_sat > 1_000, "vectors not loaded: I {n_i} D {n_d} SAT {n_sat}");
        assert!(bad.is_empty(), "{} of {} vectors disagree, first: {:?}", bad.len(), n_i + n_d, &bad[..bad.len().min(5)]);
    }

    /// Every wide value below 2^22: `kf19_split` and the encoder agree with each other, and the canonical set has
    /// exactly the size the format implies — 2^16 − 1 values at x = 0, 2·2^14 at each x in 1..=7 — so a split that
    /// accepts too much or too little is caught by the COUNT even where it is self-consistent.
    #[test]
    fn kf19_canonical_set_is_exactly_the_format() {
        let mut count = [0usize; 8];
        for w in -(1i32 << 22)..(1i32 << 22) {
            let mut sat = 0u64;
            let enc = kf19_encode_i128(w as i128, KF19_BASE, KF19_BASE, &mut sat);
            match kf19_split(w) {
                Some((m, x)) => {
                    assert_eq!((m as i32) << x, w, "split does not recombine at {w}");
                    assert_eq!(enc, w, "a canonical value must encode to itself: {w}");
                    count[x as usize] += 1;
                }
                None => assert_ne!(enc, w, "a non-canonical value encoded to itself: {w}"),
            }
        }
        let want: Vec<usize> = (0..8).map(|x| if x == 0 { (1 << 16) - 1 } else { 1 << 15 }).collect();
        assert_eq!(count.to_vec(), want, "canonical-set size per exponent");
    }

    /// The rounding carry at every exponent: values in `[2^(15+x) − 2^(x−1), 2^(15+x))` round to 2^15 at `x` and must move to
    /// `x + 1` (the vectors cover this too; here it is stated as the rule, on the base grid at quarter steps).
    /// `kf19_perturb` (the fault model in KF19 terms): at x = 0 it is `sat16(v + delta)`; a wide value moves by
    /// `delta·2^x` and stays canonical; the mantissa clamps at its limit; a mantissa falling below 2^14 renormalizes; the
    /// result is always canonical.
    #[test]
    fn kf19_perturb_moves_the_mantissa_at_its_own_exponent() {
        use crate::fx::sat16;
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng >> 11
        };
        for _ in 0..20_000 {
            let x = (next() % 8) as u32;
            let m = if x == 0 { (next() % 65536) as i64 - 32768 } else {
                let a = (1i64 << 14) + (next() % (1 << 14)) as i64;
                if next() % 2 == 0 { a } else { -a }
            };
            let v = (m << x) as i32;
            assert!(kf19_is_canonical(v), "the test's own value {v} is canonical");
            let delta = (next() % 200) as i64 - 100;
            let p = kf19_perturb(v, delta);
            assert!(kf19_is_canonical(p), "kf19_perturb({v}, {delta}) = {p} is not canonical");
            if x == 0 {
                assert_eq!(p, sat16(v as i64 + delta) as i32, "x = 0 is the old sat16(v + delta)");
            } else {
                // ... clamped at KF19's symmetric rail: -32768·2^7 would need x = 8.
                let m2 = (m + delta).clamp(-32768, 32767);
                let want = (m2 << x).clamp(-(KF19_W_MAX as i64), KF19_W_MAX as i64);
                assert_eq!(p as i64, want, "a wide value moves by delta·2^x: v {v} delta {delta}");
            }
        }
        // The edges: the rail clamps; a mantissa below 2^14 renormalizes to a smaller canonical exponent.
        let rail = KF19_W_MAX;
        assert_eq!(kf19_perturb(rail, 5), rail);
        assert_eq!(kf19_perturb(-rail, -5), -rail);
        assert_eq!(kf19_perturb(16384 << 3, -1), 16383 << 3, "16383·2^3 is canonical as (32766, 2)");
        assert!(kf19_is_canonical(kf19_perturb(16384 << 3, -1)));
        assert_eq!(kf19_perturb(0, 7), 7);
    }

    #[test]
    fn kf19_rounding_carry_moves_up_an_exponent() {
        for x in 0..7u32 {
            // v = 2^(15+x) − 2^(x−1)·(3/4) on grid 2^(b−2): RNE at x is 2^15 (does not fit), so x + 1.
            let top = 1i128 << (15 + x + 2);
            let v = top - (3i128 << x) / 2; // within half a step of 2^(15+x), quarter-step grid
            let mut sat = 0u64;
            let w = kf19_encode_i128(v, KF19_BASE - 2, KF19_BASE, &mut sat);
            assert_eq!(kf19_split(w).unwrap().1, x + 1, "carry at x = {x}: w = {w}");
            assert_eq!(w, 1 << (15 + x), "carry at x = {x}");
        }
        // (2^14, x = 1) splits cleanly, but 32767 encodes at x = 0.
        let mut sat = 0u64;
        assert_eq!(kf19_split(1 << 15), Some((1 << 14, 1)));
        assert_eq!(kf19_encode_i128(32767, KF19_BASE, KF19_BASE, &mut sat), 32767);
    }

    /// The bytes: a round trip, a vector differing ONLY in an exponent serializes differently (S0d's detector),
    /// and the parser rejects a short buffer, a nonzero pad bit, and a non-canonical (m, x).
    #[test]
    fn kf19_serialization_round_trips_and_rejects() {
        let mut rng = 0x2026_1117u64;
        for n in [1usize, 2, 7, 8, 9, 31, 32, 33, 512] {
            let ws: Vec<i32> = (0..n)
                .map(|_| {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let x = (rng >> 61) as u32;
                    let m = ((rng >> 20) as i32 & 0x7fff) | if x > 0 { 0x4000 } else { 0 };
                    let m = if rng & 1 == 1 { -m } else { m };
                    m << x
                })
                .collect();
            let mut b = Vec::new();
            kf19_serialize_into(&ws, &mut b);
            assert_eq!(b.len(), 2 * n + (3 * n).div_ceil(8));
            let (back, used) = kf19_parse(&b, n).unwrap();
            assert_eq!((back, used), (ws.clone(), b.len()), "round trip n = {n}");
            assert!(kf19_parse(&b[..b.len() - 1], n).is_err(), "short buffer accepted, n = {n}");
            if (3 * n) % 8 != 0 {
                let mut p = b.clone();
                *p.last_mut().unwrap() |= 0x80;
                assert!(kf19_parse(&p, n).is_err(), "nonzero pad bit accepted, n = {n}");
            }
        }
        // differing only in an exponent: 32767 (x 0) vs 65534 (m 32767, x 1)
        let (mut a, mut b) = (Vec::new(), Vec::new());
        kf19_serialize_into(&[32767], &mut a);
        kf19_serialize_into(&[65534], &mut b);
        assert_eq!(a[..2], b[..2], "the mantissa bytes are the same");
        assert_ne!(a, b, "an exponent difference must reach the bytes");
        // non-canonical: m = 100 at x = 1 (|m| < 2^14 with x > 0), and m = i16::MIN at x = 0
        for (m, x) in [(100i16, 1u8), (i16::MIN, 0)] {
            let mut bytes = m.to_le_bytes().to_vec();
            bytes.push(x);
            assert!(kf19_parse(&bytes, 1).is_err(), "non-canonical ({m}, {x}) accepted");
        }
    }

    /// splitmix64 score arrays, exactly as `reference/dsa_vectors.py` `gen_scores` specifies (mode 0 dense, 1 ReLU-like with
    /// most positions exactly 0, 2 sixteen values with ties everywhere).
    fn dsa_gen_scores(seed: u64, n: usize, mode: u32) -> Vec<i64> {
        let mut st = seed;
        (0..n)
            .map(|_| {
                st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                (match mode {
                    0 => z >> 40,
                    1 => if z & 3 != 0 { 0 } else { z >> 52 },
                    _ => z >> 60,
                }) as i64
            })
            .collect()
    }

    /// The §11 domain: the sufficient bound is a DOMAIN. The checked scorer
    /// refuses an out-of-domain key even where the score itself would be zero; the boundary value is out, one below is
    /// in; and a shape with no head or no dimension has no domain.
    #[test]
    fn the_indexer_key_domain_is_checked() {
        let (h, d) = (32, 128);
        assert!(dsa_key_in_domain((1 << 21) - 1, h, d));
        assert!(!dsa_key_in_domain(1 << 21, h, d));
        assert!(!dsa_key_in_domain(-(1 << 21), h, d));
        assert!(!dsa_key_in_domain(0, 0, d), "no heads, no domain");
        // The overflow case: the mathematical product is 2^130; the predicate must not
        // wrap it into "in domain".
        assert!(!dsa_key_in_domain(1 << 60, 1 << 20, 1 << 20), "a dimension product past u128 is not in domain");
        assert!(!dsa_key_in_domain(1 << 63 - 1, 1 << 20, 1 << 20), "nor a huge key");
        let q = vec![0i64; h * d];
        let w = vec![0i64; h];
        assert_eq!(dsa_score_checked(&q, &w, &vec![1i64 << 21; d], h, d), None, "an out-of-domain key is refused");
        assert_eq!(dsa_score_checked(&q, &w, &vec![(1i64 << 21) - 1; d], h, d), Some(0), "one below computes");
    }

    /// **The checked scorer's shape edge**. With `d = 0` the key is empty, so the domain check
    /// iterates nothing, and a score of no products must not read as `Some(0)`. A zero head count is refused
    /// the same way, and a dimension product past `usize` must not wrap into a match with a short `q` (the shape
    /// helper is tested directly: such vectors cannot be allocated).
    #[test]
    fn the_checked_scorer_refuses_a_zero_or_wrapping_shape() {
        assert_eq!(dsa_score_checked(&[], &[0; 4], &[], 4, 0), None, "d = 0: no key, no domain, no score");
        assert_eq!(dsa_score_arith(&[], &[0; 4], &[], 4, 0), None, "the arithmetic alone refuses it too");
        assert_eq!(dsa_score_checked(&[], &[], &[1; 8], 0, 8), None, "no heads");
        assert!(dsa_shape_ok(32 * 128, 32, 128, 32, 128), "K3.1's shape");
        // 2^33 · 2^31 = 2^64 wraps to 0 in a wrapping product: an empty q would then "match".
        assert!(!dsa_shape_ok(0, 1 << 33, 1 << 31, 1 << 33, 1 << 31), "a wrapping product is not a shape");
        assert!(dsa_shape_ok(4, 4, 1, 4, 1), "d = 1 is a shape");
        assert!(!dsa_shape_ok(4, 4, 2, 4, 1), "a key of the wrong width is not");
    }

    /// **The batched scorer IS the per-row scorer**: `dsa_scores` equals `dsa_score` on every row, at the
    /// fixture's shape (8 × 32) and K3.1's (32 × 128). The rows span several parallel chunks, and include all-negative
    /// dots (every term `max(0, ·) = 0`), tied keys, the zero key and the domain's largest key. A referee whose scores
    /// differed from the machine's on one row could convict an honest claim or refute a fraud.
    #[test]
    fn the_batched_scorer_equals_the_per_row_scorer() {
        let mut rng = Lcg(0x56a1_0001);
        // A KF19 wide value (|v| <= 32767 * 2^7), as the store produces q and w.
        let kf19 = |r: &mut Lcg| -> i32 { ((r.next() % 65535) as i32 - 32767) << (r.next() % 8) };
        for &(heads, d) in &[(8usize, 32usize), (32, 128)] {
            // The domain's largest key magnitude at this shape: |k| * H * d * 2^30 < 2^63.
            let kmax = ((1u128 << 63) - 1) / ((heads * d) as u128 * (1u128 << 30));
            let kmax = kmax.min(i32::MAX as u128) as i64;
            let q: Vec<i32> = (0..heads * d).map(|_| kf19(&mut rng)).collect();
            let w: Vec<i32> = (0..heads).map(|_| kf19(&mut rng)).collect();
            let mut keys: Vec<Vec<i32>> = (0..5000)
                .map(|_| (0..d).map(|_| ((rng.next() % (2 * kmax as u64 + 1)) as i64 - kmax) as i32).collect())
                .collect();
            keys.push(vec![0; d]);
            keys.push(vec![kmax as i32; d]);
            keys.push(vec![-(kmax as i32); d]);
            let tie = keys[7].clone();
            keys.extend(std::iter::repeat_n(tie, 3));
            // all-negative dots: q > 0 against a negative key
            let qpos: Vec<i32> = q.iter().map(|&v| v.unsigned_abs().max(128) as i32).collect();
            let want: Vec<i64> = keys.iter().map(|k| dsa_score(&q, &w, k, heads, d)).collect();
            assert_eq!(dsa_scores(&q, &w, &keys, heads, d), want, "{heads} x {d}: every row");
            let neg: Vec<Vec<i32>> = (0..2000).map(|_| (0..d).map(|_| -((rng.next() % kmax as u64) as i32) - 1).collect()).collect();
            let want_neg: Vec<i64> = neg.iter().map(|k| dsa_score(&qpos, &w, k, heads, d)).collect();
            assert!(want_neg.iter().all(|&v| v == 0), "{heads} x {d}: the all-negative control reads 0");
            assert_eq!(dsa_scores(&qpos, &w, &neg, heads, d), want_neg, "{heads} x {d}: all-negative dots");
            assert!(dsa_scores(&q, &w, &[], heads, d).is_empty(), "no cached position, no score");
        }
    }

    /// **An out-of-domain key is still refused, with the per-row scorer's message**: through the batched
    /// scorer's parallel workers, a key at 2^21 at K3.1's 32 × 128, placed in a LATER chunk, panics with "outside the §11
    /// domain". It never yields a score. In a referee that panic is the referee's failure, never a score.
    #[test]
    fn the_batched_scorer_refuses_an_out_of_domain_key_with_its_message() {
        let (heads, d) = (32usize, 128usize);
        let q = vec![0i32; heads * d];
        let w = vec![0i32; heads];
        let mut keys = vec![vec![1i32 << 16; d]; 4000];
        keys[3333][5] = 1 << 21;
        let r = std::panic::catch_unwind(|| dsa_scores(&q, &w, &keys, heads, d));
        let msg = match r {
            Ok(_) => panic!("an out-of-domain key was scored"),
            Err(e) => e.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| e.downcast_ref::<String>().cloned()).unwrap_or_default(),
        };
        assert!(msg.contains("outside the §11 domain"), "the per-row scorer's message: {msg}");
        keys[3333][5] = 1 << 16;
        assert_eq!(dsa_scores(&q, &w, &keys, heads, d), vec![0; 4000], "the same rows in the domain: zero query, zero scores");
    }

    /// The dot compiled for AVX2 is the baseline dot, at every length around the vector widths, on random
    /// values and at the extremes (every weight `i16::MIN`, every input -32,768 or 32,767). On a CPU without AVX2 it
    /// says so and compares the dispatcher with the body only.
    #[test]
    fn the_avx2_dot_equals_the_baseline_dot() {
        let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        #[cfg(target_arch = "x86_64")]
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2 = false;
        println!("the_avx2_dot_equals_the_baseline_dot: AVX2 {}", if avx2 { "detected: both builds compared" } else { "NOT detected: the body only" });
        let mut compared = 0usize;
        for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 512, 7168] {
            let cases: Vec<(Vec<i16>, Vec<i32>)> = vec![
                ((0..len).map(|_| rnd() as i16).collect(), (0..len).map(|_| (rnd() % 65_536) as i32 - 32_768).collect()),
                (vec![i16::MIN; len], vec![-32_768; len]),
                (vec![i16::MIN; len], vec![32_767; len]),
                (vec![i16::MAX; len], (0..len).map(|j| if j % 2 == 0 { 32_767 } else { -32_768 }).collect()),
            ];
            for (row, x) in &cases {
                let base = bf16_dot_body(row, x);
                let want: i64 = row.iter().zip(x).map(|(&a, &b)| a as i64 * b as i64).sum();
                assert_eq!(base, want, "len {len}: the body against a plain sum");
                assert_eq!(bf16_dot(row, x), base, "len {len}: the dispatcher");
                #[cfg(target_arch = "x86_64")]
                if avx2 {
                    // SAFETY: AVX2 detected above.
                    assert_eq!(unsafe { bf16_dot_avx2(row, x) }, base, "len {len}: the AVX2 build");
                }
                compared += 1;
            }
        }
        assert_eq!(compared, 21 * 4, "the premise: every case compared");
    }

    /// The batched BF16 product is the single product, input for input, dots and grids. Row counts
    /// around the 8-row block (1, 7, 9), one split into uneven chunks; input counts 0-3 and 9; extreme weights and
    /// inputs; a distinct grid per row.
    #[test]
    fn the_batched_bf16_product_equals_one_product_an_input() {
        let mut s: u64 = 0x2545_F491_4F6C_DD1D;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let cols = 37;
        let mut checked = 0usize;
        for rows in [1usize, 7, 9, 64 * 3 + 5] {
            let mut q: Vec<i16> = (0..rows * cols).map(|_| rnd() as i16).collect();
            q[0] = i16::MIN;
            q[rows * cols - 1] = i16::MAX;
            let e_rows: Vec<i32> = (0..rows).map(|r| (r % 11) as i32 - 5).collect();
            let w = int16_tensor(q, rows, cols, e_rows);
            for n in [0usize, 1, 2, 3, 9] {
                let xs: Vec<Af1> = (0..n)
                    .map(|j| {
                        let mut vals: Vec<i32> = (0..cols).map(|_| (rnd() % 65_535) as i32 - 32_767).collect();
                        vals[0] = if j % 2 == 0 { 32_767 } else { -32_767 };
                        Af1 { vals, e: j as i32 - 3 }
                    })
                    .collect();
                let many = matmul_bf16_many(&w, &xs);
                assert_eq!(many.len(), n, "rows {rows}, n {n}: one result an input");
                for (j, x) in xs.iter().enumerate() {
                    let one = matmul_bf16(&w, x);
                    assert_eq!(many[j].dots, one.dots, "rows {rows}, n {n}, input {j}: the dots");
                    assert_eq!(many[j].grids, one.grids, "rows {rows}, n {n}, input {j}: the grids");
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 4 * (1 + 2 + 3 + 9), "the premise: every case compared");
    }

    /// **The partial selection IS the full sort**: `dsa_topk` against the (score DESC, position ASC) sort it
    /// replaced, with heavy ties (scores from a small range), at `k = 0`, 1, `n − 1`, `n`, `n + 1` and K3.1's 2,048.
    #[test]
    fn the_partial_top_k_equals_the_full_sort() {
        let sorted_topk = |scores: &[i64], k: usize| -> Vec<usize> {
            let n = scores.len();
            if n <= k {
                return (0..n).collect();
            }
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_by(|&a, &b| scores[b].cmp(&scores[a]).then(a.cmp(&b)));
            let mut s = idx[..k].to_vec();
            s.sort_unstable();
            s
        };
        let mut rng = Lcg(0x56a1_0002);
        for &n in &[0usize, 1, 2, 3, 7, 100, 5000] {
            for &span in &[1u64, 3, 1000, u64::MAX] {
                let scores: Vec<i64> = (0..n).map(|_| if span == u64::MAX { rng.next() as i64 } else { (rng.next() % span) as i64 - 1 }).collect();
                for &k in &[0usize, 1, 2, 7, 2048, n.saturating_sub(1), n, n + 1] {
                    assert_eq!(dsa_topk(&scores, k), sorted_topk(&scores, k), "n {n}, span {span}, k {k}");
                }
            }
        }
    }

    /// Conformance family 2: every record of `spec/dsa_vectors.txt`, made by an
    /// independent reference written from the spec's text (§2.5, §6.5), is reproduced by `dsa_in16`, `dsa_score_checked`,
    /// `dsa_topk`, `dsa_threshold` and `dsa_select_by_threshold`; and on every K record the selection by threshold
    /// equals the top-k.
    #[test]
    fn dsa_matches_the_independent_vectors() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../spec/dsa_vectors.txt");
        let text = std::fs::read_to_string(p).expect("spec/dsa_vectors.txt (reference/dsa_vectors.py)");
        let ints = |f: &str| -> Vec<i64> { f.split(',').map(|x| x.parse().expect("i64")).collect() };
        let (mut ni, mut ns, mut nk) = (0usize, 0usize, 0usize);
        for (ln, line) in text.lines().enumerate().filter(|(_, l)| !l.starts_with('#') && !l.is_empty()) {
            let f: Vec<&str> = line.split(' ').collect();
            match f[0] {
                "I" => {
                    let v: i64 = f[1].parse().unwrap();
                    assert_eq!(dsa_in16(v).to_string(), f[2], "line {}: in16({v})", ln + 1);
                    ni += 1;
                }
                "S" => {
                    let (h, d): (usize, usize) = (f[1].parse().unwrap(), f[2].parse().unwrap());
                    let got = dsa_score_checked(&ints(f[3]), &ints(f[4]), &ints(f[5]), h, d)
                        .map_or("NONE".to_string(), |s| s.to_string());
                    assert_eq!(got, f[6], "line {}: score", ln + 1);
                    ns += 1;
                }
                "K" => {
                    let k: usize = f[1].parse().unwrap();
                    let sc: Vec<i64> = if let Some(l) = f[2].strip_prefix("L:") {
                        ints(l)
                    } else {
                        let g: Vec<&str> = f[2].strip_prefix("G:").expect("L: or G:").split(':').collect();
                        dsa_gen_scores(g[0].parse().unwrap(), g[1].parse().unwrap(), g[2].parse().unwrap())
                    };
                    let sel = dsa_topk(&sc, k);
                    let tau = dsa_threshold(&sc, k);
                    assert_eq!(tau.to_string(), f[3], "line {}: tau", ln + 1);
                    assert_eq!(sel.len().to_string(), f[4], "line {}: |S|", ln + 1);
                    let joined = sel.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(",");
                    let want = f.get(5).copied().unwrap_or("");
                    if let Some(h) = want.strip_prefix("blake3:") {
                        assert_eq!(crate::hash::blake3_hex(joined.as_bytes()), h, "line {}: S (by hash)", ln + 1);
                    } else {
                        assert_eq!(if joined.is_empty() { "-" } else { joined.as_str() }, want, "line {}: S", ln + 1);
                    }
                    let (_, _, by_tau) = dsa_select_by_threshold(&sc, k, tau);
                    assert_eq!(by_tau, sel, "line {}: the threshold rule must equal the top-k", ln + 1);
                    nk += 1;
                }
                other => panic!("line {}: unknown record {other}", ln + 1),
            }
        }
        assert!(ni >= 300 && ns >= 300 && nk >= 250, "short vector file: {ni} I, {ns} S, {nk} K");
    }

    /// splitmix64 values, exactly as `reference/router_vectors.py` `gen` specifies.
    pub(crate) fn router_gen(seed: u64, n: usize, mode: u32) -> Vec<i64> {
        let mut st = seed;
        (0..n)
            .map(|_| {
                st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                match mode {
                    0 => (z >> 49) as i64,
                    1 => ((z >> 61) << 12) as i64,
                    2 => if z & 3 != 0 { 0 } else { (z >> 49) as i64 },
                    3 => (z >> 52) as i64 - 2048,
                    _ => 0,
                }
            })
            .collect()
    }

    /// Conformance family 3: every record of `spec/router_vectors.txt`, made by
    /// an independent reference written from spec §6.6's text, is reproduced by `router_score`, the loader's
    /// `bias_q115_from_row`, `router_select` and `router_weights` — the functions `moe_step` calls.
    #[test]
    fn router_matches_the_independent_vectors() {
        let luts = luts();
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../spec/router_vectors.txt");
        let text = std::fs::read_to_string(p).expect("spec/router_vectors.txt (reference/router_vectors.py)");
        let list = |f: &str| -> Vec<i64> {
            if let Some(l) = f.strip_prefix("L:") {
                l.split(',').map(|x| x.parse().expect("i64")).collect()
            } else {
                let g: Vec<&str> = f.strip_prefix("G:").expect("L: or G:").split(':').collect();
                router_gen(g[0].parse().unwrap(), g[1].parse().unwrap(), g[2].parse().unwrap())
            }
        };
        let (mut nc, mut nb, mut nt) = (0usize, 0usize, 0usize);
        for (ln, line) in text.lines().enumerate().filter(|(_, l)| !l.starts_with('#') && !l.is_empty()) {
            let f: Vec<&str> = line.split(' ').collect();
            match f[0] {
                "C" => {
                    let (dot, grid) = (f[1].parse().unwrap(), f[2].parse().unwrap());
                    let (r, clamped) = router_score(dot, grid, &luts);
                    // The Q6.9 value before the clamp, which the record carries and no test compared.
                    assert_eq!(compute_router_q69(dot, grid).to_string(), f[3], "line {}: q69", ln + 1);
                    assert_eq!((r.to_string(), (clamped as u8).to_string()), (f[5].to_string(), f[4].to_string()),
                        "line {}: router_score", ln + 1);
                    nc += 1;
                }
                "B" => {
                    let q: i16 = f[1].parse().unwrap();
                    let b = crate::model::bias_q115_from_row(&[q], f[2].parse().unwrap());
                    assert_eq!(b[0].to_string(), f[3], "line {}: bias", ln + 1);
                    nb += 1;
                }
                "T" => {
                    let (k, renorm): (usize, bool) = (f[1].parse().unwrap(), f[2] == "1");
                    let (r, bias) = (list(f[3]), list(f[4]));
                    let sel = router_select(&r, &bias, k);
                    let joined = |v: &[i64]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
                    assert_eq!(joined(&sel.iter().map(|&i| i as i64).collect::<Vec<_>>()), f[5], "line {}: the choice", ln + 1);
                    assert_eq!(joined(&router_weights(&r, &sel, renorm)), f[6], "line {}: the weights", ln + 1);
                    nt += 1;
                }
                other => panic!("line {}: unknown record {other}", ln + 1),
            }
        }
        assert!(nc >= 500 && nb >= 250 && nt >= 500, "short vector file: {nc} C, {nb} B, {nt} T");
    }
}
