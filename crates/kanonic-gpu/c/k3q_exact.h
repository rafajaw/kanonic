/* k3q_exact.h: the exact integer arithmetic of three K3-Q kernels, written ONCE for a C compiler (the CPU check),
 * CUDA and HIP (`__host__ __device__`). Each function reproduces a function of the Rust machine, its reference:
 *
 *   K1  k3q_dense_dot      kanonic_machine::ops::matmul_bf16 (one row)
 *   K2  k3q_to_af1         kanonic_machine::ops::RawRows::to_af1 (the parts a GPU splits into reductions are exposed:
 *                          k3q_af1_min_grid, k3q_af1_aligned, k3q_af1_base, k3q_kf19_encode)
 *   K3  k3q_mxfp4_row      kanonic_machine::ops::mxfp4_row_dot with Δmax = 24, over doubled codes; and
 *       k3q_mxfp4_row_packed the same over the checkpoint's packed bytes (kanonic_load::weights::MXFP4_PACKED_PAIRS)
 *
 * 128-bit values are two 64-bit halves (k3q_i128), so no compiler's __int128 is needed. Right shifts of negative
 * signed values are arithmetic on every compiler this targets (gcc, clang, nvcc, hipcc); that is the one
 * implementation-defined behaviour used, and the CPU check is what confirms it per compiler.
 */
#ifndef K3Q_EXACT_H

/* A loop whose trip count is a compile-time constant and whose body indexes small arrays: unroll it so ptxas keeps
 * those arrays in REGISTERS. Under g++ (the emulation, built -Werror) the pragma is absent. */
#if defined(__CUDACC__)
#define K3Q_UNROLL _Pragma("unroll")
#else
#define K3Q_UNROLL
#endif
#define K3Q_EXACT_H

#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define K3Q_FN __host__ __device__ static inline
#else
#define K3Q_FN static inline
#endif

#define K3Q_AF1_E_MIN (-40)
#define K3Q_AF1_E_MAX 24
#define K3Q_AF1_BASE_OFFSET 7
#define K3Q_AF1_ZERO_BASE (K3Q_AF1_E_MIN - K3Q_AF1_BASE_OFFSET)
#define K3Q_KF19_X_MAX 7
#define K3Q_KF19_W_MAX (32767 << 7)
#define K3Q_MXFP8_BLOCK 32
#define K3Q_MXFP4_DMAX 24

/* ---- 128-bit two's complement ---------------------------------------------------------------------------------- */

typedef struct {
    uint64_t lo, hi;
} k3q_i128;

K3Q_FN k3q_i128 k3q_from_i64(int64_t v) {
    k3q_i128 r;
    r.lo = (uint64_t)v;
    r.hi = v < 0 ? ~(uint64_t)0 : 0;
    return r;
}

K3Q_FN int k3q_is_neg(k3q_i128 a) { return (int64_t)a.hi < 0; }
K3Q_FN int k3q_is_zero(k3q_i128 a) { return a.lo == 0 && a.hi == 0; }

/* a << s, 0 <= s < 128 (bits shifted out are lost; callers check). */
K3Q_FN k3q_i128 k3q_shl(k3q_i128 a, unsigned s) {
    k3q_i128 r;
    if (s == 0) return a;
    if (s >= 64) {
        r.hi = a.lo << (s - 64);
        r.lo = 0;
    } else {
        r.hi = (a.hi << s) | (a.lo >> (64 - s));
        r.lo = a.lo << s;
    }
    return r;
}

/* a >> s, arithmetic (floor), 0 <= s < 128. */
K3Q_FN k3q_i128 k3q_sar(k3q_i128 a, unsigned s) {
    k3q_i128 r;
    if (s == 0) return a;
    if (s >= 64) {
        r.lo = (uint64_t)((int64_t)a.hi >> (s - 64));
        r.hi = (uint64_t)((int64_t)a.hi >> 63);
    } else {
        r.lo = (a.lo >> s) | (a.hi << (64 - s));
        r.hi = (uint64_t)((int64_t)a.hi >> s);
    }
    return r;
}

K3Q_FN k3q_i128 k3q_add(k3q_i128 a, k3q_i128 b) {
    k3q_i128 r;
    r.lo = a.lo + b.lo;
    r.hi = a.hi + b.hi + (r.lo < a.lo);
    return r;
}

K3Q_FN k3q_i128 k3q_sub(k3q_i128 a, k3q_i128 b) {
    k3q_i128 r;
    r.lo = a.lo - b.lo;
    r.hi = a.hi - b.hi - (a.lo < b.lo);
    return r;
}

K3Q_FN int k3q_eq(k3q_i128 a, k3q_i128 b) { return a.lo == b.lo && a.hi == b.hi; }

/* Unsigned comparison of two 128-bit bit patterns: -1, 0, 1. */
K3Q_FN int k3q_ucmp(k3q_i128 a, k3q_i128 b) {
    if (a.hi != b.hi) return a.hi < b.hi ? -1 : 1;
    if (a.lo != b.lo) return a.lo < b.lo ? -1 : 1;
    return 0;
}

/* |a| as an unsigned 128-bit bit pattern (|i128::MIN| = 2^127 is representable unsigned). */
K3Q_FN k3q_i128 k3q_uabs(k3q_i128 a) {
    k3q_i128 z = {0, 0};
    return k3q_is_neg(a) ? k3q_sub(z, a) : a;
}

/* The bit length of x (0 for 0), by halving: six steps. */
K3Q_FN int k3q_bitlen64(uint64_t x) {
    int n = 0;
    if (x >> 32) {
        n += 32;
        x >>= 32;
    }
    if (x >> 16) {
        n += 16;
        x >>= 16;
    }
    if (x >> 8) {
        n += 8;
        x >>= 8;
    }
    if (x >> 4) {
        n += 4;
        x >>= 4;
    }
    if (x >> 2) {
        n += 2;
        x >>= 2;
    }
    if (x >> 1) {
        n += 1;
        x >>= 1;
    }
    return n + (int)x;
}

K3Q_FN int k3q_ubitlen(k3q_i128 a) { return a.hi ? 64 + k3q_bitlen64(a.hi) : k3q_bitlen64(a.lo); }

K3Q_FN int k3q_upow2(k3q_i128 a) {
    if (a.hi) return a.lo == 0 && (a.hi & (a.hi - 1)) == 0;
    return a.lo != 0 && (a.lo & (a.lo - 1)) == 0;
}

/* ceil(log2(m)) for an unsigned m > 0 (ops::ceil_log2_u128). */
K3Q_FN int k3q_ceil_log2(k3q_i128 m) {
    int bl = k3q_ubitlen(m);
    return k3q_upow2(m) ? bl - 1 : bl;
}

/* RNE(x / 2^s), ties to even (fx::rshr_i128). */
K3Q_FN k3q_i128 k3q_rshr(k3q_i128 x, unsigned s) {
    k3q_i128 one = {1, 0};
    k3q_i128 zero = {0, 0};
    if (s == 0) return x;
    if (s >= 128) return zero;
    k3q_i128 q = k3q_sar(x, s);
    k3q_i128 r = k3q_sub(x, k3q_shl(q, s)); /* in [0, 2^s): canonical for both signs */
    k3q_i128 half = k3q_shl(one, s - 1);
    int c = k3q_ucmp(r, half);
    if (c > 0 || (c == 0 && (q.lo & 1))) q = k3q_add(q, one);
    return q;
}

/* ops::rshr on int64 (RNE, ties to even) for |x| < 2^62: exactly what k3q_rshr computes for such x, without the
 * 128-bit emulation. For s >= 63 the result is 0, as k3q_rshr's is for |x| < 2^62. */
K3Q_FN int64_t k3q_rshr64(int64_t x, unsigned s) {
    if (s == 0) return x;
    if (s >= 63) return 0;
    int64_t q = x >> s;
    uint64_t r = (uint64_t)x & (((uint64_t)1 << s) - 1);
    uint64_t half = (uint64_t)1 << (s - 1);
    if (r > half || (r == half && (q & 1))) q += 1;
    return q;
}

/* ops::regrid_i128: from grid 2^from to grid 2^to. A left shift must be exact and below 100 bits; *err is set
 * otherwise (the Rust machine asserts there). */
K3Q_FN k3q_i128 k3q_regrid(k3q_i128 x, int from, int to, int *err) {
    if (from >= to) {
        unsigned s = (unsigned)(from - to);
        if (s >= 100) {
            *err = 1;
            return x;
        }
        k3q_i128 y = k3q_shl(x, s);
        if (!k3q_eq(k3q_sar(y, s), x)) *err = 1;
        return y;
    }
    return k3q_rshr(x, (unsigned)(to - from));
}

/* ops::regrid_i128_sat: the exact value while it fits 127 bits at ANY left shift, ±i128::MAX past it. The callers
 * below clamp or store the result, so the sentinel is their value; ops::regrid_i128 (which asserts below 100 bits) is
 * kept for the exact conversions. */
K3Q_FN k3q_i128 k3q_regrid_sat(k3q_i128 x, int from, int to) {
    if (from < to) {
        int64_t s = (int64_t)to - (int64_t)from;
        return s >= 128 ? k3q_from_i64(0) : k3q_rshr(x, (unsigned)s);
    }
    int64_t s = (int64_t)from - (int64_t)to;
    k3q_i128 zero = {0, 0};
    if (k3q_eq(x, zero)) return zero;
    k3q_i128 max = {~(uint64_t)0, ~(uint64_t)0 >> 1};
    if (s >= 128) return k3q_is_neg(x) ? k3q_sub(zero, max) : max;
    int bits = k3q_ubitlen(k3q_uabs(x));
    if ((int64_t)bits + s <= 127) return k3q_shl(x, (unsigned)s);
    return k3q_is_neg(x) ? k3q_sub(zero, max) : max;
}

/* ---- K1: the dense dot ------------------------------------------------------------------------------------------ */

/* A strided part of one row of matmul_bf16: Σ q_j · x_j over j = start, start + stride, … < n, exact in int64
 * (|q| < 2^15, |x| < 2^22, n ≤ 2^14 keeps |acc| < 2^51). A GPU thread sums its stride; the parts add exactly. */
K3Q_FN int64_t k3q_dense_partial(const int16_t *q, const int32_t *x, int start, int n, int stride) {
    int64_t acc = 0;
    for (int j = start; j < n; j += stride) acc += (int64_t)q[j] * (int64_t)x[j];
    return acc;
}

/* One row of matmul_bf16. */
K3Q_FN int64_t k3q_dense_dot(const int16_t *q, const int32_t *x, int n) { return k3q_dense_partial(q, x, 0, n, 1); }

/* ---- K2: the AF1 store of a matmul's rows ------------------------------------------------------------------------ */

/* KF19 store of the exact value v·2^g on base 2^b (ops::kf19_encode_i128): the first x in 0..=7 whose RNE fits 15
 * magnitude bits gives q·2^x, else the rail with *sat incremented. Each candidate rounds the EXACT value. */
K3Q_FN int32_t k3q_kf19_encode(k3q_i128 v, int g, int b, uint64_t *sat, int *err) {
    (void)err; /* the saturating conversion no longer signals a bound here */
    k3q_i128 lim = {32767, 0};
    for (int x = 0; x <= K3Q_KF19_X_MAX; x++) {
        k3q_i128 q = k3q_regrid_sat(v, g, b + x);
        if (k3q_ucmp(k3q_uabs(q), lim) <= 0) {
            int64_t qs = (int64_t)q.lo;
            return (int32_t)(qs * ((int64_t)1 << x));
        }
    }
    *sat += 1;
    return k3q_is_neg(v) ? -K3Q_KF19_W_MAX : K3Q_KF19_W_MAX;
}

/* The finest grid among the nonzero rows; returns 0 (and leaves *gmin) when every row is zero. */
K3Q_FN int k3q_af1_min_grid(const int64_t *dots, const int32_t *grids, int n, int32_t *gmin) {
    int found = 0;
    for (int i = 0; i < n; i++) {
        if (dots[i] == 0) continue;
        if (!found || grids[i] < *gmin) *gmin = grids[i];
        found = 1;
    }
    return found;
}

/* One row aligned to the finest grid by a left shift: exact while the row's bit length plus the shift stays within 127.
 * Past that, *err (never a value with its top bits lost): the machine's RawRows::to_af1 encodes each row from its own
 * exact value, so it is exact for ANY spread, and a device run that errs here is rerun whole on the CPU. */
K3Q_FN k3q_i128 k3q_af1_aligned(int64_t d, int32_t g, int32_t gmin, int *err) {
    k3q_i128 z = {0, 0};
    if (d == 0) return z;
    unsigned s = (unsigned)(g - gmin);
    uint64_t m = d < 0 ? (uint64_t)0 - (uint64_t)d : (uint64_t)d;
    if (s >= 128 || (unsigned)k3q_bitlen64(m) + s > 127) {
        *err = 1;
        return z;
    }
    return k3q_shl(k3q_from_i64(d), s);
}

/* The AF1 base from the aligned rows' amax (unsigned) on grid gmin: e = clamp(ceil_log2(amax) + gmin − 14), b = e − 7. */
K3Q_FN int32_t k3q_af1_base(k3q_i128 amax, int32_t gmin) {
    int e = k3q_ceil_log2(amax) + gmin - 14;
    if (e < K3Q_AF1_E_MIN) e = K3Q_AF1_E_MIN;
    if (e > K3Q_AF1_E_MAX) e = K3Q_AF1_E_MAX;
    return e - K3Q_AF1_BASE_OFFSET;
}

/* RawRows::to_af1, sequentially: the reference composition of the parts above. Returns the base; *err on a bound.
 * *amax_out and *gmin_out are the aligned amax and the finest grid (the store's observation, which the
 * machine records as af1_store's amax·2^gmin); an all-zero input returns early with *amax_out zero, as the machine
 * returns before observing anything. */
K3Q_FN int32_t k3q_to_af1_obs(const int64_t *dots, const int32_t *grids, int n, int32_t *out, uint64_t *sat,
                              k3q_i128 *amax_out, int32_t *gmin_out, int *err) {
    k3q_i128 z = {0, 0};
    int32_t gmin = 0;
    *amax_out = z;
    *gmin_out = 0;
    if (!k3q_af1_min_grid(dots, grids, n, &gmin)) {
        for (int i = 0; i < n; i++) out[i] = 0;
        return K3Q_AF1_ZERO_BASE;
    }
    k3q_i128 amax = {0, 0};
    for (int i = 0; i < n; i++) {
        k3q_i128 m = k3q_uabs(k3q_af1_aligned(dots[i], grids[i], gmin, err));
        if (k3q_ucmp(m, amax) > 0) amax = m;
    }
    int32_t b = k3q_af1_base(amax, gmin);
    for (int i = 0; i < n; i++) out[i] = k3q_kf19_encode(k3q_af1_aligned(dots[i], grids[i], gmin, err), gmin, b, sat, err);
    *amax_out = amax;
    *gmin_out = gmin;
    return b;
}

K3Q_FN int32_t k3q_to_af1(const int64_t *dots, const int32_t *grids, int n, int32_t *out, uint64_t *sat, int *err) {
    k3q_i128 amax;
    int32_t gmin;
    return k3q_to_af1_obs(dots, grids, n, out, sat, &amax, &gmin, err);
}

/* ---- K3: the MXFP4 × MXFP8 row dot ------------------------------------------------------------------------------- */

/* ops::mxfp4_block_grid */
K3Q_FN int32_t k3q_mxfp4_block_grid(int16_t w_se, int16_t x_se) { return ((int32_t)w_se - 1) + ((int32_t)x_se - 9); }

/* One 32-element block's sum, in 32-bit arithmetic (64-bit products cost the GPU several instructions
 * each). Exact for every valid input: a doubled E2M1 code has |c| <= 12 and an MXFP8 mantissa |Â| <= 229,376
 * (spec §4.3-4.4; the machine asserts the E4M3 clamp), so |s| <= 32 · 12 · 229,376 < 2^27. */
K3Q_FN int64_t k3q_mxfp4_block_sum(const int8_t *codes, const int32_t *ahat) {
    int32_t s = 0;
    for (int j = 0; j < K3Q_MXFP8_BLOCK; j++) s += (int32_t)codes[j] * ahat[j];
    return (int64_t)s;
}

/* Packed codes, as the checkpoint ships them: two per byte, the low nibble the even column, bit 3 the sign, bits 0-2
 * an index into the doubled E2M1 magnitudes 0, 1, 2, 3, 4, 6, 8, 12, read from one 32-bit table, four bits a level. */
#define K3Q_PACKED_MAGS 0xC8643210u
K3Q_FN int32_t k3q_packed_code(uint32_t nib) {
    int32_t mag = (int32_t)((K3Q_PACKED_MAGS >> (4u * (nib & 7u))) & 15u);
    return (nib & 8u) ? -mag : mag;
}

/* One 32-element block's sum over packed bytes (16 of them): the same 32 products as k3q_mxfp4_block_sum. */
K3Q_FN int64_t k3q_mxfp4_block_sum_packed(const uint8_t *bytes, const int32_t *ahat) {
    int32_t s = 0; /* 32-bit, exact by the bound above */
    for (int k = 0; k < K3Q_MXFP8_BLOCK / 2; k++) {
        s += k3q_packed_code(bytes[k] & 15u) * ahat[2 * k];
        s += k3q_packed_code((uint32_t)bytes[k] >> 4) * ahat[2 * k + 1];
    }
    return (int64_t)s;
}

/* Block b's sum of a row held doubled (`packed` = 0, `codes` int8) or packed (`packed` = 1, `codes` bytes). */
K3Q_FN int64_t k3q_mxfp4_block_sum_any(const void *codes, int packed, int b, const int32_t *ahat) {
    if (packed) return k3q_mxfp4_block_sum_packed((const uint8_t *)codes + b * (K3Q_MXFP8_BLOCK / 2), ahat + b * K3Q_MXFP8_BLOCK);
    return k3q_mxfp4_block_sum((const int8_t *)codes + b * K3Q_MXFP8_BLOCK, ahat + b * K3Q_MXFP8_BLOCK);
}

/* ---- a packed block's sum by balanced byte planes and dp4a ---------------------------------------------
 * The activation's mantissa Â (|Â| <= 229,376, the machine's E4M3 clamp) is written Â = a0 + 2^8·a1 + 2^16·a2 with
 * a0, a1 in [-128, 127] and a2 in [-4, 4] (balanced digits: exact, unique). Four codes at a time are decoded to signed
 * bytes by byte permutations, and the block sum is s = dp(c, a0) + 2^8·dp(c, a1) + 2^16·dp(c, a2), each dp eight
 * 4-way byte dot products: |dp| <= 32·12·128 = 49,152, and s is THE same integer as k3q_mxfp4_block_sum_packed's.
 * k3q_prmt and k3q_dp4a are the CUDA intrinsics __byte_perm (selectors 0-7 only: bit 3 of a selector nibble is never
 * set here) and __dp4a (signed), with portable twins the CPU check and the emulator run. */
K3Q_FN uint32_t k3q_prmt(uint32_t lo, uint32_t hi, uint32_t sel) {
#if defined(__CUDA_ARCH__)
    return __byte_perm(lo, hi, sel);
#else
    uint64_t t = ((uint64_t)hi << 32) | lo;
    uint32_t r = 0;
    for (int k = 0; k < 4; k++) r |= (uint32_t)((t >> (8u * ((sel >> (4u * k)) & 7u))) & 255u) << (8u * k);
    return r;
#endif
}

K3Q_FN int32_t k3q_dp4a(uint32_t a, uint32_t b, int32_t c) {
#if defined(__CUDA_ARCH__)
    return __dp4a((int)a, (int)b, c);
#else
    for (int k = 0; k < 4; k++) c += (int32_t)(int8_t)(uint8_t)(a >> (8u * k)) * (int32_t)(int8_t)(uint8_t)(b >> (8u * k));
    return c;
#endif
}

/* The doubled E2M1 magnitudes 0, 1, 2, 3, 4, 6, 8, 12 and their negatives, as byte tables for k3q_prmt. */
#define K3Q_MAG_LO 0x03020100u
#define K3Q_MAG_HI 0x0C080604u
#define K3Q_NEG_LO 0xFDFEFF00u
#define K3Q_NEG_HI 0xF4F8FAFCu

/* Four packed codes (16 bits, four nibbles, the first code in the low nibble) as four signed bytes (the first in the
 * low byte): the magnitude and its negative by index (bits 0-2), the negative kept where bit 3 is set. */
K3Q_FN uint32_t k3q_codes4(uint32_t nib4) {
    uint32_t sel = nib4 & 0x7777u;
    uint32_t pos = k3q_prmt(K3Q_MAG_LO, K3Q_MAG_HI, sel), neg = k3q_prmt(K3Q_NEG_LO, K3Q_NEG_HI, sel);
    uint32_t msk = k3q_prmt(0x0000FF00u, 0u, (nib4 >> 3) & 0x1111u);
    return pos ^ ((pos ^ neg) & msk);
}

/* Â's balanced digits (an exact identity for |Â| < 2^23). */
K3Q_FN void k3q_ahat_digits(int32_t a, int32_t *a0, int32_t *a1, int32_t *a2) {
    *a0 = ((a + 128) & 255) - 128;
    int32_t r = (a - *a0) >> 8; /* exact: a − a0 is a multiple of 2^8 */
    *a1 = ((r + 128) & 255) - 128;
    *a2 = (r - *a1) >> 8;
}

/* One block's 32 digits of plane `p` (0, 1, 2), packed four a word, into w[0..8). */
K3Q_FN void k3q_ahat_plane_words(const int32_t *ahat, int p, uint32_t *w) {
    for (int q = 0; q < 8; q++) {
        uint32_t v = 0;
        for (int k = 0; k < 4; k++) {
            int32_t d[3];
            k3q_ahat_digits(ahat[4 * q + k], &d[0], &d[1], &d[2]);
            v |= (uint32_t)(uint8_t)(int8_t)d[p] << (8u * k);
        }
        w[q] = v;
    }
}

/* One packed block's sum (16 bytes, 32 codes) against its three planes' words (eight each). */
K3Q_FN int32_t k3q_mxfp4_block_sum_dp4a(const uint8_t *bytes, const uint32_t *p0, const uint32_t *p1, const uint32_t *p2) {
    int32_t s0 = 0, s1 = 0, s2 = 0;
    for (int q = 0; q < 8; q++) {
        uint32_t c = k3q_codes4((uint32_t)bytes[2 * q] | ((uint32_t)bytes[2 * q + 1] << 8));
        s0 = k3q_dp4a(c, p0[q], s0);
        s1 = k3q_dp4a(c, p1[q], s1);
        s2 = k3q_dp4a(c, p2[q], s2);
    }
    return s0 + s1 * 256 + s2 * 65536;
}

/* The same sum with the block's 16 bytes read as four little-endian words (the kernel's loads). */
K3Q_FN int32_t k3q_mxfp4_block_sum_dp4a_w(const uint32_t *w4, const uint32_t *p0, const uint32_t *p1, const uint32_t *p2) {
    int32_t s0 = 0, s1 = 0, s2 = 0;
    for (int q = 0; q < 8; q++) {
        uint32_t c = k3q_codes4((w4[q >> 1] >> (16u * (q & 1))) & 0xFFFFu);
        s0 = k3q_dp4a(c, p0[q], s0);
        s1 = k3q_dp4a(c, p1[q], s1);
        s2 = k3q_dp4a(c, p2[q], s2);
    }
    return s0 + s1 * 256 + s2 * 65536;
}

/* The same sum for a block of a group k3q_planes MARKED (its third plane's words 0x80808080, a byte no digit takes:
 * |Â| <= 229,376 keeps the third digit in [-4, 4]): planes 0 and 1 then hold the balanced digits of Â / 8, exact
 * because every Â of the group is a multiple of 8 and |Â / 8| fits two balanced bytes. Σ code · Â = 8 · (s0 + 256·s1)
 * on 16 DP4A instead of 24. */
K3Q_FN int32_t k3q_mxfp4_block_sum_dp4a8_w(const uint32_t *w4, const uint32_t *p0, const uint32_t *p1) {
    int32_t s0 = 0, s1 = 0;
    for (int q = 0; q < 8; q++) {
        uint32_t c = k3q_codes4((w4[q >> 1] >> (16u * (q & 1))) & 0xFFFFu);
        s0 = k3q_dp4a(c, p0[q], s0);
        s1 = k3q_dp4a(c, p1[q], s1);
    }
    return 8 * (s0 + s1 * 256);
}

/* The marker k3q_planes writes in every third-plane word of a group divided by 8. */
#define K3Q_PLANES_DIV8 0x80808080u

/* The accumulator's grid of a row whose largest nonzero block grid is e_top. */
K3Q_FN int32_t k3q_mxfp4_acc_grid(int32_t e_top) { return e_top - K3Q_MXFP4_DMAX; }

/* One block's sum s, aligned from its grid to the accumulator's by sh = grid − e_acc: exact up, RNE down. */
K3Q_FN int64_t k3q_mxfp4_term(int64_t s, int32_t sh) {
    if (sh >= 0) return s * ((int64_t)1 << sh);
    return k3q_rshr64(s, (unsigned)(-sh));
}

/* One row: (dot, e_acc) with e_acc = max grid over the nonzero blocks − Δmax; (0, 0) when every block sum is 0. Two
 * passes over the blocks (the max, then the sum), so no per-row scratch is needed. */
K3Q_FN int64_t k3q_mxfp4_row_any(const void *codes, int packed, const int16_t *w_se, const int32_t *ahat,
                                 const int16_t *x_se, int cols, int32_t *e_acc) {
    int nb = cols / K3Q_MXFP8_BLOCK;
    int found = 0;
    int32_t e_top = 0;
    for (int b = 0; b < nb; b++) {
        if (k3q_mxfp4_block_sum_any(codes, packed, b, ahat) == 0) continue;
        int32_t g = k3q_mxfp4_block_grid(w_se[b], x_se[b]);
        if (!found || g > e_top) e_top = g;
        found = 1;
    }
    if (!found) {
        *e_acc = 0;
        return 0;
    }
    int32_t ea = k3q_mxfp4_acc_grid(e_top);
    int64_t acc = 0;
    for (int b = 0; b < nb; b++) {
        int64_t s = k3q_mxfp4_block_sum_any(codes, packed, b, ahat);
        if (s == 0) continue;
        acc += k3q_mxfp4_term(s, k3q_mxfp4_block_grid(w_se[b], x_se[b]) - ea);
    }
    *e_acc = ea;
    return acc;
}

/* Ops::mxfp4_align's two Sites of one row, restated: the largest spread e_top − g over the nonzero blocks
 * (folded into *spread by max) and the blocks whose spread exceeds Δmax (added to *hits). Nothing for an all-zero row. */
K3Q_FN void k3q_mxfp4_row_align(const void *codes, int packed, const int16_t *w_se, const int32_t *ahat, const int16_t *x_se,
                                int cols, uint32_t *spread, uint64_t *hits) {
    int nb = cols / K3Q_MXFP8_BLOCK;
    int found = 0;
    int32_t e_top = 0;
    for (int b = 0; b < nb; b++) {
        if (k3q_mxfp4_block_sum_any(codes, packed, b, ahat) == 0) continue;
        int32_t g = k3q_mxfp4_block_grid(w_se[b], x_se[b]);
        if (!found || g > e_top) e_top = g;
        found = 1;
    }
    if (!found) return;
    for (int b = 0; b < nb; b++) {
        if (k3q_mxfp4_block_sum_any(codes, packed, b, ahat) == 0) continue;
        uint32_t sp = (uint32_t)(e_top - k3q_mxfp4_block_grid(w_se[b], x_se[b]));
        if (sp > *spread) *spread = sp;
        if (sp > (uint32_t)K3Q_MXFP4_DMAX) *hits += 1;
    }
}

K3Q_FN int64_t k3q_mxfp4_row(const int8_t *codes, const int16_t *w_se, const int32_t *ahat, const int16_t *x_se, int cols,
                             int32_t *e_acc) {
    return k3q_mxfp4_row_any(codes, 0, w_se, ahat, x_se, cols, e_acc);
}

K3Q_FN int64_t k3q_mxfp4_row_packed(const uint8_t *bytes, const int16_t *w_se, const int32_t *ahat, const int16_t *x_se,
                                    int cols, int32_t *e_acc) {
    return k3q_mxfp4_row_any(bytes, 1, w_se, ahat, x_se, cols, e_acc);
}

/* ---- M: the MoE middle -------------------------------------------------------------------------------
 * One selected expert's conversions between its two batches (model.rs moe_step): g and u (batch 1's rows) → AF1 (K2)
 * → Q6.9 (ops::af1_to_q69) → SiTU-GLU (ops::situ_glu) → the AF1 store at 2^-21 (ops::af1_store_i64) → MXFP8
 * (ops::af1_to_mxfp8), batch 2's activation. Every counter and maximum these functions record is returned
 * (k3q_mid_stats), so the host's Sites match the CPU path's. Bounds the port relies on, each where it is used:
 * |an AF1 value| <= 2^31 (they are i32); the E4M3 search keeps |e − s| small; a block's step is <= 14. */

#define K3Q_ZERO_BLOCK_SCALE_EXP (-127)
#define K3Q_E4M3_MAX_AHAT 229376
#define K3Q_Q69_GRID (-9)
#define K3Q_GLU_GRID (-21)

/* Signed comparison of two 128-bit values: -1, 0, 1. */
K3Q_FN int k3q_scmp(k3q_i128 a, k3q_i128 b) {
    if (a.hi != b.hi) return (int64_t)a.hi < (int64_t)b.hi ? -1 : 1;
    if (a.lo != b.lo) return a.lo < b.lo ? -1 : 1;
    return 0;
}

/* ops::to_fixed_i16: x·2^from to an i16 on grid 2^to (RNE, then sat16); *sat counts a value outside i16. */
K3Q_FN int16_t k3q_to_fixed_i16(int64_t x, int from, int to, uint64_t *sat, int *err) {
    k3q_i128 q = k3q_regrid(k3q_from_i64(x), from, to, err);
    if (k3q_scmp(q, k3q_from_i64(-32768)) < 0) {
        *sat += 1;
        return -32768;
    }
    if (k3q_scmp(q, k3q_from_i64(32767)) > 0) {
        *sat += 1;
        return 32767;
    }
    return (int16_t)(int64_t)q.lo;
}

/* ops::af1_to_q69 over n AF1 values on base 2^e: out = to_fixed_i16(v, e, −9); *sat counts its saturations; *amax_pre
 * is the largest |regrid(v, e, −9)| before the clamp, capped at i64::MAX, as the machine observes it. */
/* One element of ops::af1_to_q69: *out, the saturation count, and the running pre-clamp amax (unsigned). The sequential
 * function below and kernel K5 both use it. */
K3Q_FN void k3q_q69_elem(int32_t v, int e, int16_t *out, uint64_t *sat, k3q_i128 *amax, int *err) {
    k3q_i128 r = k3q_uabs(k3q_regrid(k3q_from_i64(v), e, K3Q_Q69_GRID, err));
    if (k3q_ucmp(r, *amax) > 0) *amax = r;
    *out = k3q_to_fixed_i16(v, e, K3Q_Q69_GRID, sat, err);
}

/* The pre-clamp amax as the machine observes it: capped at i64::MAX. */
K3Q_FN int64_t k3q_q69_amax_cap(k3q_i128 amax) { return (amax.hi || (amax.lo >> 63)) ? INT64_MAX : (int64_t)amax.lo; }

K3Q_FN void k3q_af1_to_q69(const int32_t *vals, int n, int e, int16_t *out, uint64_t *sat, int64_t *amax_pre, int *err) {
    k3q_i128 amax = {0, 0};
    for (int i = 0; i < n; i++) k3q_q69_elem(vals[i], e, &out[i], sat, &amax, err);
    *amax_pre = k3q_q69_amax_cap(amax);
}

/* ops::situ_glu for one element: t = mulh_rne(L_tanh4(g)·L_sig(g), 16) (Q4.11; |product| < 2^31, so the 64-bit RNE
 * is fx::rshr_i128's), y = t·L_tanh25(u) on grid 2^-21. The tables are indexed by the input's u16 bit pattern, as
 * lut.rs does (x as u16 as usize). */
K3Q_FN int64_t k3q_situ_glu(int16_t g, int16_t u, const int16_t *tanh4, const uint16_t *sig, const int16_t *tanh25) {
    int64_t t411 = k3q_rshr64((int64_t)tanh4[(uint16_t)g] * (int64_t)sig[(uint16_t)g], 16);
    return t411 * (int64_t)tanh25[(uint16_t)u];
}

/* ops::af1_store_i64 (through af1_store_i128) over n values on grid 2^g: the base from the amax, each value
 * KF19-encoded. Returns the base. *amax_out is the unsigned amax; zero means the machine's early return (no amax
 * observed, every value 0, base K3Q_AF1_ZERO_BASE). */
K3Q_FN int32_t k3q_af1_store_i64(const int64_t *vals, int n, int g, int32_t *out, uint64_t *sat, k3q_i128 *amax_out,
                                 int *err) {
    k3q_i128 amax = {0, 0};
    for (int i = 0; i < n; i++) {
        k3q_i128 m = k3q_uabs(k3q_from_i64(vals[i]));
        if (k3q_ucmp(m, amax) > 0) amax = m;
    }
    *amax_out = amax;
    if (k3q_is_zero(amax)) {
        for (int i = 0; i < n; i++) out[i] = 0;
        return K3Q_AF1_ZERO_BASE;
    }
    int32_t b = k3q_af1_base(amax, g);
    for (int i = 0; i < n; i++) out[i] = k3q_kf19_encode(k3q_from_i64(vals[i]), g, b, sat, err);
    return b;
}

/* ops::floor_log2_div448's test 448·2^s <= m·2^e, exact for 0 < m <= 2^31. The machine computes it in u128 over
 * |e − s| <= 100; for m in this range d = e − s >= 9 is always true (m·2^d >= 2^9 > 448) and −d >= 24 always false
 * (448·2^24 > 2^32 > m), and inside those bounds the 64-bit products are exact. */
K3Q_FN int k3q_448_le(uint64_t m, int e, int s) {
    int d = e - s;
    if (d >= 0) return d >= 9 ? 1 : (m << d) >= 448u;
    return -d >= 24 ? 0 : ((uint64_t)448 << (-d)) <= m;
}

/* ops::floor_log2_div448 / ops::ceil_log2_div448 (0 < m <= 2^31): the same search from s = e + bitlen(m) − 10. */
K3Q_FN int k3q_floor_log2_div448(uint64_t m, int e) {
    int s = e + k3q_bitlen64(m) - 10;
    while (k3q_448_le(m, e, s + 1)) s++;
    while (!k3q_448_le(m, e, s)) s--;
    return s;
}

K3Q_FN int k3q_ceil_log2_div448(uint64_t m, int e) {
    int f = k3q_floor_log2_div448(m, e);
    int d = e - f, eq;
    if (d >= 0) eq = d < 32 && (m << d) == 448u; /* m >= 1: m·2^d >= 2^32 > 448 once d >= 32 */
    else eq = -d < 24 && ((uint64_t)448 << (-d)) == m; /* 448·2^24 > 2^32 > m */
    return eq ? f : f + 1;
}

/* ops::encode_e4m3_mag for 0 <= m <= 2^31: the nearest E4M3 level of m·2^t in Â units (ties to even mantissa), the 448
 * rail counted in *clamp. The rounding shift t − step is <= 3 in every reachable case (fl >= 3 gives 4 − bitlen(m);
 * fl < 3 gives t < 4 − bitlen(m)), and a right shift of 33 or more rounds m < 2^32 to 0, as the machine's u128 does. */
K3Q_FN int64_t k3q_encode_e4m3_mag(uint64_t m, int t, uint64_t *clamp) {
    if (m == 0) return 0;
    int fl = k3q_bitlen64(m) - 1 + t;
    int step_log = fl - 3 > 0 ? fl - 3 : 0;
    int sh = t - step_log;
    uint64_t q;
    if (sh >= 0) {
        q = m << sh;
    } else {
        unsigned s = (unsigned)(-sh);
        if (s >= 64) {
            q = 0;
        } else {
            q = m >> s;
            uint64_t r = m - (q << s), half = (uint64_t)1 << (s - 1);
            if (r > half || (r == half && (q & 1))) q += 1;
        }
    }
    int64_t a = (int64_t)(q << step_log);
    if (a > K3Q_E4M3_MAX_AHAT) {
        *clamp += 1;
        return K3Q_E4M3_MAX_AHAT;
    }
    return a;
}

K3Q_FN uint64_t k3q_uabs32(int32_t v) { return v < 0 ? (uint64_t)(-(int64_t)v) : (uint64_t)v; }

/* ops::af1_to_mxfp8's one 32-block b of vals (base 2^e): the block's scale exponent, and its Â values. */
K3Q_FN int16_t k3q_mxfp8_block(const int32_t *vals, int e, int b, int32_t *ahat, uint64_t *clamp) {
    const int32_t *blk = vals + b * K3Q_MXFP8_BLOCK;
    uint64_t amax = 0;
    for (int j = 0; j < K3Q_MXFP8_BLOCK; j++) {
        uint64_t m = k3q_uabs32(blk[j]);
        if (m > amax) amax = m;
    }
    if (amax == 0) {
        for (int j = 0; j < K3Q_MXFP8_BLOCK; j++) ahat[b * K3Q_MXFP8_BLOCK + j] = 0;
        return K3Q_ZERO_BLOCK_SCALE_EXP;
    }
    int se = k3q_ceil_log2_div448(amax, e);
    int t = e - se + 9;
    for (int j = 0; j < K3Q_MXFP8_BLOCK; j++) {
        int64_t mag = k3q_encode_e4m3_mag(k3q_uabs32(blk[j]), t, clamp);
        ahat[b * K3Q_MXFP8_BLOCK + j] = (int32_t)(blk[j] < 0 ? -mag : mag);
    }
    return (int16_t)se;
}

/* ops::af1_to_mxfp8 over n values (n a multiple of 32) on base 2^e. */
K3Q_FN void k3q_af1_to_mxfp8(const int32_t *vals, int n, int e, int32_t *ahat, int16_t *scale_exps, uint64_t *clamp) {
    for (int b = 0; b < n / K3Q_MXFP8_BLOCK; b++) scale_exps[b] = k3q_mxfp8_block(vals, e, b, ahat, clamp);
}

/* What one expert's middle records, for the host's Sites. */
typedef struct {
    uint64_t af1_store_sat; /* Sites::af1_store_sat (the g, u and activation stores) */
    uint64_t q69_sat;       /* Sites::add_fixed_grid_sat("af1_q69", ·), g then u */
    uint64_t e4m3_clamp;    /* Sites::e4m3_clamp */
    k3q_i128 store_amax[3]; /* observe_amax("af1_store", amax·2^grid) for g, u, the activation; zero = not observed */
    int32_t store_grid[3];
    int64_t q69_amax[2];    /* observe_amax_int("af1_q69_preclamp", ·, −9) for g, u (always observed) */
} k3q_mid_stats;

/* One expert's middle, sequentially: the reference composition the kernel splits. n = the rows of w1 (and w3), a
 * multiple of 32. Work buffers of n each: ga, ua (AF1 values), g9, u9 (Q6.9), act (the SiTU-GLU values), aa (their AF1
 * store). Output: ahat (n) and scale_exps (n / 32). */
K3Q_FN void k3q_moe_middle(const int64_t *gd, const int32_t *gg, const int64_t *ud, const int32_t *ug, int n,
                           const int16_t *tanh4, const uint16_t *sig, const int16_t *tanh25, int32_t *ga, int32_t *ua,
                           int16_t *g9, int16_t *u9, int64_t *act, int32_t *aa, int32_t *ahat, int16_t *scale_exps,
                           k3q_mid_stats *st, int *err) {
    int32_t gb = k3q_to_af1_obs(gd, gg, n, ga, &st->af1_store_sat, &st->store_amax[0], &st->store_grid[0], err);
    int32_t ub = k3q_to_af1_obs(ud, ug, n, ua, &st->af1_store_sat, &st->store_amax[1], &st->store_grid[1], err);
    k3q_af1_to_q69(ga, n, gb, g9, &st->q69_sat, &st->q69_amax[0], err);
    k3q_af1_to_q69(ua, n, ub, u9, &st->q69_sat, &st->q69_amax[1], err);
    for (int i = 0; i < n; i++) act[i] = k3q_situ_glu(g9[i], u9[i], tanh4, sig, tanh25);
    int32_t ab = k3q_af1_store_i64(act, n, K3Q_GLU_GRID, aa, &st->af1_store_sat, &st->store_amax[2], err);
    st->store_grid[2] = K3Q_GLU_GRID;
    k3q_af1_to_mxfp8(aa, n, ab, ahat, scale_exps, &st->e4m3_clamp);
}

/* ---- R: one KDA head's recurrence step ---------------------------------------------------------------
 * ops::kda_head_step WITHOUT its fault hooks (a device runs it only when no fault is set). st: dk·dv int32, Q15.16,
 * row-major, updated in place; alpha: dk u16 (Q0.16); beta: u16 (Q1.15); k, q: dk int16; v: dv int32. sk_rshr and
 * v_align are the machine's DERIVED shifts (ops::SK_RSHR, ops::V_TO_SK_ALIGN), passed in by the caller and never
 * restated here (a restated shift that misses a grid change is silent). o: dv int64 on grid 2^-24. Returns the state's
 * amax after the update; *sat counts the sat32 firings.
 * Bounds, so the 64-bit RNE (k3q_rshr64, which is fx::rshr's for |x| < 2^62) applies everywhere: |s| < 2^31 and
 * |α| < 2^16 give |s·α| < 2^47; |k|, |q| < 2^15 and dk <= 2^7 give |Σ s·k|, |Σ s·q| < 2^53; |sk| < 2^39 and
 * |v·2^align| < 2^35 give |β·(v·2^align − sk)| < 2^56; |δ| < 2^41 gives |k·δ| < 2^56. */
K3Q_FN int32_t k3q_sat32(int64_t x) { return x > INT32_MAX ? INT32_MAX : x < INT32_MIN ? INT32_MIN : (int32_t)x; }

/* One state column j of the head step: every phase touches only column j (the decay row-wise per element; sk[j] and
 * o[j] sum over i, ascending, as the machine does; δ[j]; the update), so the step decomposes exactly into columns. The
 * sequential function below and kernel K6 (a thread a column) both run this. *sat accumulates; *amax is a running max. */
K3Q_FN void k3q_kda_head_column(int32_t *st, int dk, int dv, int j, const uint16_t *alpha, uint16_t beta,
                                const int16_t *k, const int16_t *q, const int32_t *v, unsigned sk_rshr,
                                unsigned v_align, int64_t *o_j, uint64_t *sat, int64_t *amax) {
    int64_t sk = 0;
    for (int i = 0; i < dk; i++) {
        int32_t s = (int32_t)k3q_rshr64((int64_t)st[i * dv + j] * (int64_t)alpha[i], 16); /* the decay */
        st[i * dv + j] = s;
        sk += (int64_t)s * (int64_t)k[i];
    }
    sk = k3q_rshr64(sk, sk_rshr);
    int64_t delta = k3q_rshr64((int64_t)beta * ((int64_t)v[j] * ((int64_t)1 << v_align) - sk), 15);
    int64_t o = 0;
    for (int i = 0; i < dk; i++) {
        int64_t upd = (int64_t)st[i * dv + j] + k3q_rshr64((int64_t)k[i] * delta, 16);
        int32_t cl = k3q_sat32(upd);
        if ((int64_t)cl != upd) *sat += 1;
        st[i * dv + j] = cl;
        int64_t m = cl < 0 ? -(int64_t)cl : (int64_t)cl;
        if (m > *amax) *amax = m;
        o += (int64_t)cl * (int64_t)q[i];
    }
    *o_j = k3q_rshr64(o, 7);
}

/* The whole head, column by column. Returns the state's amax after the update. */
K3Q_FN int64_t k3q_kda_head_step(int32_t *st, int dk, int dv, const uint16_t *alpha, uint16_t beta, const int16_t *k,
                                 const int16_t *q, const int32_t *v, unsigned sk_rshr, unsigned v_align, int64_t *o,
                                 uint64_t *sat) {
    int64_t amax = 0;
    for (int j = 0; j < dv; j++) k3q_kda_head_column(st, dk, dv, j, alpha, beta, k, q, v, sk_rshr, v_align, &o[j], sat, &amax);
    return amax;
}

/* ---- N: RMSNorm -------------------------------------------------------------------------------------
 * ops::rmsnorm and its parts, exactly (fx.rs, ops.rs). The machine's constants are PASSED IN by the caller (its
 * RMS_EPS_E_MIN, RMS_EPS_DEN, RMS_OUT_GRID), never restated here: a restated constant that misses a change is silent. */

/* Unsigned 64 x 64 -> 128 (the schoolbook product of 32-bit halves). */
K3Q_FN k3q_i128 k3q_umul64(uint64_t a, uint64_t b) {
    uint64_t a0 = (uint32_t)a, a1 = a >> 32, b0 = (uint32_t)b, b1 = b >> 32;
    uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
    k3q_i128 r;
    r.lo = (mid << 32) | (uint32_t)p00;
    r.hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return r;
}

/* Signed 64 x 64 -> 128. */
K3Q_FN k3q_i128 k3q_mul64(int64_t a, int64_t b) {
    uint64_t ua = a < 0 ? (uint64_t)0 - (uint64_t)a : (uint64_t)a;
    uint64_t ub = b < 0 ? (uint64_t)0 - (uint64_t)b : (uint64_t)b;
    k3q_i128 p = k3q_umul64(ua, ub);
    k3q_i128 z = {0, 0};
    return (a < 0) != (b < 0) ? k3q_sub(z, p) : p;
}

/* The fast path: n / d for a divisor below 2^64 whose quotient fits 64 bits (n.hi < d), by Knuth's
 * algorithm D on 32-bit digits (Hacker's Delight, divlu). Returns 1 with the floor quotient and the remainder ONLY when
 * its own witness holds (q·d + r = n and r < d); 0 otherwise, and the caller then divides by the bit loop. So this path
 * can cost time and can never change a value. */
K3Q_FN int k3q_udiv128_64(k3q_i128 n, uint64_t d, uint64_t *q_out, uint64_t *r_out) {
    const uint64_t b = (uint64_t)1 << 32;
    if (d == 0 || n.hi >= d) return 0;
    int s = 64 - k3q_bitlen64(d);
    uint64_t v = d << s;
    uint64_t vn1 = v >> 32, vn0 = v & 0xffffffffu;
    uint64_t un32 = s ? (n.hi << s) | (n.lo >> (64 - s)) : n.hi;
    uint64_t un10 = n.lo << s;
    uint64_t un1 = un10 >> 32, un0 = un10 & 0xffffffffu;
    uint64_t q1 = un32 / vn1, rhat = un32 - q1 * vn1;
    while (q1 >= b || q1 * vn0 > b * rhat + un1) {
        q1--;
        rhat += vn1;
        if (rhat >= b) break;
    }
    uint64_t un21 = un32 * b + un1 - q1 * v;
    uint64_t q0 = un21 / vn1;
    rhat = un21 - q0 * vn1;
    while (q0 >= b || q0 * vn0 > b * rhat + un0) {
        q0--;
        rhat += vn1;
        if (rhat >= b) break;
    }
    uint64_t q = q1 * b + q0, r = (un21 * b + un0 - q0 * v) >> s;
    k3q_i128 back = k3q_umul64(q, d), rr = {r, 0};
    back = k3q_add(back, rr);
    if (r >= d || !k3q_eq(back, n)) return 0;
    *q_out = q;
    *r_out = r;
    return 1;
}

/* Unsigned 128 / 128, d != 0 (*err otherwise): the floor quotient and the remainder. The fast path above when it
 * applies and its witness holds; else shift and subtract. */
K3Q_FN void k3q_udivmod128(k3q_i128 n, k3q_i128 d, k3q_i128 *q, k3q_i128 *r, int *err) {
    k3q_i128 qq = {0, 0}, rr = {0, 0};
    if (d.hi == 0 && k3q_udiv128_64(n, d.lo, &qq.lo, &rr.lo)) {
        *q = qq;
        *r = rr;
        return;
    }
    if (k3q_is_zero(d)) {
        *err = 1;
        *q = qq;
        *r = rr;
        return;
    }
    for (int i = k3q_ubitlen(n) - 1; i >= 0; i--) {
        rr = k3q_shl(rr, 1);
        rr.lo |= i >= 64 ? (n.hi >> (i - 64)) & 1 : (n.lo >> i) & 1;
        if (k3q_ucmp(rr, d) >= 0) {
            rr = k3q_sub(rr, d);
            if (i >= 64) qq.hi |= (uint64_t)1 << (i - 64);
            else qq.lo |= (uint64_t)1 << i;
        }
    }
    *q = qq;
    *r = rr;
}

/* RNE of the quotient q with remainder r against d: up iff r > d - r, a tie to even q. */
K3Q_FN k3q_i128 k3q_rne_up(k3q_i128 q, k3q_i128 r, k3q_i128 d) {
    k3q_i128 dr = k3q_sub(d, r), one = {1, 0};
    int c = k3q_ucmp(r, dr);
    return c > 0 || (c == 0 && (q.lo & 1)) ? k3q_add(q, one) : q;
}

/* fx::div_rne(n, d, k): RNE(n·2^k / d) for d > 0, the floor quotient with its Euclidean remainder rounded to nearest
 * even. *err where the machine asserts: d <= 0, k >= 128, n·2^k overflowing i128, or the result beyond i64. */
/* Floor division of a signed num by d > 0: q = floor(num / d) and the Euclidean remainder r in [0, d). */
K3Q_FN void k3q_divmod_floor(k3q_i128 num, k3q_i128 d, k3q_i128 *q, k3q_i128 *r, int *err) {
    if (!k3q_is_neg(num)) {
        k3q_udivmod128(num, d, q, r, err);
    } else {
        k3q_i128 z = {0, 0}, one = {1, 0};
        k3q_udivmod128(k3q_sub(z, num), d, q, r, err);
        *q = k3q_sub(z, *q);
        if (!k3q_is_zero(*r)) {
            *q = k3q_sub(*q, one);
            *r = k3q_sub(d, *r);
        }
    }
}

K3Q_FN int64_t k3q_div_rne(k3q_i128 n, k3q_i128 d, unsigned k, int *err) {
    if (k3q_is_neg(d) || k3q_is_zero(d) || k >= 128) {
        *err = 1;
        return 0;
    }
    k3q_i128 num = k3q_shl(n, k);
    if (!k3q_eq(k3q_sar(num, k), n)) *err = 1;
    k3q_i128 q, r;
    k3q_divmod_floor(num, d, &q, &r, err);
    k3q_i128 v = k3q_rne_up(q, r, d);
    int64_t out = (int64_t)v.lo;
    if (v.hi != (out < 0 ? ~(uint64_t)0 : 0)) *err = 1;
    return out;
}

/* RNE(n·2^k / d), a signed k and a signed 64-bit result (spec §2). Zero is zero at
 * ANY shift; a negative k's scaled denominator d·2^(−k) at ≥ 2^128 gives 0 or ±1; a positive k's numerator is NOT
 * materialized: the quotient/remainder double once per remaining bit, the quotient is checked against the result limit,
 * and the result is rounded ONCE (ties to even). An unrepresentable result sets *err (the spec §11 bound).
 * Where this header stops: it checks a negative k's scaled denominator as a SIGNED
 * value, so one in [2^127, 2^128) gives 0 where the machine's `fx::div_rne_shift` (unsigned) gives ±1, which needs
 * |n| > 2^126. Its one caller, k3q_mix_score, divides Σx·w with x on the P grid (|x| ≤ 2^31) and w an i16 over an int
 * count of entries: |n| ≤ 2^77, so there the two agree. */
K3Q_FN int64_t k3q_div_rne_shift(k3q_i128 n, k3q_i128 d, int k, int *err) {
    k3q_i128 one = {1, 0};
    if (k3q_is_neg(d) || k3q_is_zero(d)) {
        *err = 1;
        return 0;
    }
    if (k3q_is_zero(n)) return 0; /* zero at ANY shift; a prior *err is preserved */
    int neg = k3q_is_neg(n);
    k3q_i128 n_abs = k3q_uabs(n);
    k3q_i128 limit = neg ? k3q_shl(one, 63) : k3q_sub(k3q_shl(one, 63), one);
    k3q_i128 q, r, den;
    uint64_t extra = 0;
    if (k >= 0) {
        den = d;
        extra = (uint64_t)k;
    } else {
        int64_t h = -(int64_t)k;
        if (h >= 128) return 0; /* d·2^h ≥ 2^128: the magnitude is below ½ (the tie is zero) */
        den = k3q_shl(d, (unsigned)h);
        if (!k3q_eq(k3q_sar(den, (unsigned)h), d)) return 0; /* the value left 128 bits */
    }
    k3q_udivmod128(n_abs, den, &q, &r, err);
    if (k3q_ucmp(q, limit) > 0) {
        *err = 1;
        return 0;
    }
    for (uint64_t i = 0; i < extra; i++) {
        q = k3q_shl(q, 1);
        r = k3q_shl(r, 1);
        if (k3q_ucmp(r, den) >= 0) {
            r = k3q_sub(r, den);
            q = k3q_add(q, one);
        }
        if (k3q_ucmp(q, limit) > 0) {
            *err = 1;
            return 0;
        }
    }
    /* ONE rounding: 2r against den, the tie to even. */
    k3q_i128 two_r = k3q_shl(r, 1);
    int c = k3q_ucmp(two_r, den);
    if (c > 0 || (c == 0 && (q.lo & 1))) q = k3q_add(q, one);
    if (k3q_ucmp(q, limit) > 0) {
        *err = 1;
        return 0;
    }
    if (neg) {
        if (q.hi == 0 && q.lo == ((uint64_t)1 << 63)) return INT64_MIN;
        return -(int64_t)q.lo;
    }
    return (int64_t)q.lo;
}


/* fx::isqrt_u128: floor(sqrt(v)), integer Newton from a guess above, then the witness r² <= v < (r+1)² (*err if not). */
K3Q_FN k3q_i128 k3q_isqrt128(k3q_i128 v, int *err) {
    k3q_i128 r = v;
    k3q_i128 two = {2, 0};
    if (k3q_ucmp(v, two) >= 0) {
        int bits = k3q_ubitlen(v);
        k3q_i128 one = {1, 0};
        r = k3q_shl(one, (unsigned)((bits + 2) / 2));
        for (;;) {
            k3q_i128 qv, rem;
            k3q_udivmod128(v, r, &qv, &rem, err);
            k3q_i128 y = k3q_sar(k3q_add(r, qv), 1);
            if (k3q_ucmp(y, r) >= 0) break;
            r = y;
        }
    }
    /* r fits 64 bits for every v < 2^128 */
    k3q_i128 rr = k3q_umul64(r.lo, r.lo);
    if (r.hi || k3q_ucmp(rr, v) > 0 || k3q_ucmp(k3q_sub(v, rr), k3q_shl(r, 1)) > 0) *err = 1;
    return r;
}

/* ops::eps_hat(den, k): RNE(2^k / den) for k >= 0 (k <= 110, *err otherwise), RNE(1 / (den·2^-k)) for k < 0 (zero once
 * -k >= 100). */
K3Q_FN k3q_i128 k3q_eps_hat(uint64_t den, int k, int *err) {
    k3q_i128 one = {1, 0}, num, d = {den, 0}, q, r, z = {0, 0};
    if (k >= 0) {
        if (k > 110) *err = 1;
        num = k3q_shl(one, (unsigned)k);
    } else {
        unsigned s = (unsigned)(-k);
        if (s >= 100) return z;
        num = one;
        d = k3q_shl(d, s);
    }
    k3q_udivmod128(num, d, &q, &r, err);
    return k3q_rne_up(q, r, d);
}

/* ops::kf19_encode_div(n, d, k): the first x in 0..=7 whose RNE(n / (d·2^-(k-x))) fits 15 magnitude bits gives q·2^x,
 * else the rail with *sat incremented. Each candidate divides the EXACT n. THE REFERENCE (one division a candidate);
 * k3q_kf19_encode_div below is the same function from one division. */
K3Q_FN int32_t k3q_kf19_encode_div_ref(k3q_i128 n, k3q_i128 d, int k, uint64_t *sat, int *err) {
    for (int x = 0; x <= K3Q_KF19_X_MAX; x++) {
        int kk = k - x;
        int64_t q = kk >= 0 ? k3q_div_rne(n, d, (unsigned)kk, err) : k3q_div_rne(n, k3q_shl(d, (unsigned)(-kk)), 0, err);
        if (q > -32768 && q < 32768) return (int32_t)(q * ((int64_t)1 << x));
    }
    *sat += 1;
    return k3q_is_neg(n) ? -K3Q_KF19_W_MAX : K3Q_KF19_W_MAX;
}

/* Ops::kf19_encode_div from ONE division, with candidate 0 (div_rne at k, the pre-clamp value the norm
 * observes) returned in *q0. Candidate x is RNE(Q / 2^x) for the exact Q = n·2^k / d. From the floor quotient q and the
 * remainder r of Q's division (divisor D), the floor at x is q >> x (arithmetic) and the low x bits m of q decide the
 * rounding against h = 2^(x-1): up if m > h, down if m < h, and at m == h up if r > 0, else the tie to even. Where the
 * reference could divide by a SHIFTED d that overflows, or candidate 0 does not fit comfortably in i64, or the
 * numerator overflows (an error), this takes the reference, so every value and every error is the reference's. */
K3Q_FN int32_t k3q_kf19_encode_div_q0(k3q_i128 n, k3q_i128 d, int k, uint64_t *sat, int64_t *q0, int *err) {
    int fast = !k3q_is_neg(d) && !k3q_is_zero(d) && k < 128 && k > -128;
    if (fast && k < K3Q_KF19_X_MAX && k3q_ubitlen(d) + (K3Q_KF19_X_MAX - k) > 126) fast = 0;
    k3q_i128 num = n, dd = d;
    if (fast && k >= 0) {
        num = k3q_shl(n, (unsigned)k);
        if (!k3q_eq(k3q_sar(num, (unsigned)k), n)) fast = 0;
    } else if (fast) {
        dd = k3q_shl(d, (unsigned)(-k));
    }
    k3q_i128 q, r;
    int64_t qi = 0;
    if (fast) {
        k3q_divmod_floor(num, dd, &q, &r, err);
        qi = (int64_t)q.lo;
        if (q.hi != (qi < 0 ? ~(uint64_t)0 : 0) || qi > ((int64_t)1 << 62) || qi < -((int64_t)1 << 62)) fast = 0;
    }
    if (!fast) {
        *q0 = k >= 0 ? k3q_div_rne(n, d, (unsigned)k, err) : k3q_div_rne(n, k3q_shl(d, (unsigned)(-k)), 0, err);
        return k3q_kf19_encode_div_ref(n, d, k, sat, err);
    }
    int rpos = !k3q_is_zero(r);
    int32_t out = 0;
    int found = 0;
    for (int x = 0; x <= K3Q_KF19_X_MAX; x++) {
        int64_t v;
        if (x == 0) {
            v = (int64_t)k3q_rne_up(q, r, dd).lo;
            *q0 = v;
        } else {
            int64_t fl = qi >> x;
            uint64_t m = (uint64_t)qi & (((uint64_t)1 << x) - 1), h = (uint64_t)1 << (x - 1);
            int up = m > h || (m == h && (rpos || (fl & 1)));
            v = fl + up;
        }
        if (!found && v > -32768 && v < 32768) {
            out = (int32_t)(v * ((int64_t)1 << x));
            found = 1;
            break;
        }
    }
    if (found) return out;
    *sat += 1;
    return k3q_is_neg(n) ? -K3Q_KF19_W_MAX : K3Q_KF19_W_MAX;
}

K3Q_FN int32_t k3q_kf19_encode_div(k3q_i128 n, k3q_i128 d, int k, uint64_t *sat, int *err) {
    int64_t q0;
    return k3q_kf19_encode_div_q0(n, d, k, sat, &q0, err);
}

/* ops::kf19_scale_q115(w, g): the KF19 store of w·g on grid 2^-15, base 2^0 (the KDA gate). */
K3Q_FN int32_t k3q_kf19_scale_q115(int32_t w, int64_t g, uint64_t *sat, int *err) {
    return k3q_kf19_encode(k3q_mul64(w, g), -15, 0, sat, err);
}

/* What one rmsnorm records (Sites): the norm-input rule's firing (rms_eps_floor), the isqrt argument v (its bit
 * length is norm_isqrt_bits), the rms_out saturations, and the pre-clamp amax (observed only when s != 0). */
typedef struct {
    uint64_t eps_floor;
    k3q_i128 v;
    uint64_t rms_out_sat;
    int64_t amax_q;
    int amax_observed;
} k3q_norm_obs;

/* The value an element enters the norm with: x itself, or regridded to eps_e_min (RNE) when e is finer. */
K3Q_FN int64_t k3q_norm_in(int64_t x, int e, int eps_e_min, int *err) {
    if (e >= eps_e_min) return x;
    k3q_i128 y = k3q_regrid(k3q_from_i64(x), e, eps_e_min, err);
    return (int64_t)y.lo;
}

/* ops::rms_scale_arg's Σx² over the norm-input values (u128; *err at 2^100, the machine's bound). */
K3Q_FN k3q_i128 k3q_norm_sumsq(const int64_t *vals, int n, int e, int eps_e_min, int *err) {
    k3q_i128 ss = {0, 0};
    for (int i = 0; i < n; i++) {
        int64_t x = k3q_norm_in(vals[i], e, eps_e_min, err);
        uint64_t m = x < 0 ? (uint64_t)0 - (uint64_t)x : (uint64_t)x;
        k3q_i128 t = k3q_umul64(m, m);
        /* Reject a term or a partial sum that reaches the §11 bound, never the wrapped sum a final-only check
         * would miss. */
        if (t.hi >> 36) {
            *err = 1;
            return ss;
        }
        ss = k3q_add(ss, t);
        if (ss.hi >> 36) {
            *err = 1;
            return ss;
        }
    }
    return ss;
}

/* ops::rms_scale_arg from Σx²: v = RNE(Σx²·2^20 / d) + eps_hat(den, 20 - 2e) and s = isqrt(v), e the input grid AFTER the
 * norm-input rule. */
K3Q_FN k3q_i128 k3q_norm_scale(k3q_i128 ss, int n, int e, uint64_t eps_den, k3q_i128 *v_out, int *err) {
    k3q_i128 d = {(uint64_t)n, 0}, q, r;
    k3q_udivmod128(k3q_shl(ss, 20), d, &q, &r, err);
    k3q_i128 v = k3q_add(k3q_rne_up(q, r, d), k3q_eps_hat(eps_den, 20 - 2 * e, err));
    *v_out = v;
    return k3q_isqrt128(v, err);
}

/* One element of the norm: the pre-clamp q0 (its magnitude folded into *amax) and the KF19 store, from the exact
 * product x·w over s at k = e_w + 10 - out_grid. */
K3Q_FN int32_t k3q_norm_elem(int64_t x, int16_t w, k3q_i128 s, int k, uint64_t *sat, int64_t *amax, int *err) {
    k3q_i128 prod = k3q_mul64(x, (int64_t)w);
    int64_t q0;
    int32_t out = k3q_kf19_encode_div_q0(prod, s, k, sat, &q0, err);
    int64_t m = q0 < 0 ? -q0 : q0;
    if (m > *amax) *amax = m;
    return out;
}

/* ops::rmsnorm, sequentially: the reference composition the kernel splits. */
K3Q_FN void k3q_rmsnorm(const int64_t *vals, int n, int e, const int16_t *w, int e_w, int out_grid, int eps_e_min,
                        uint64_t eps_den, int32_t *out, k3q_norm_obs *obs, int *err) {
    int e_in = e;
    obs->eps_floor = 0;
    if (e < eps_e_min) {
        obs->eps_floor = 1;
        e_in = eps_e_min;
    }
    k3q_i128 ss = k3q_norm_sumsq(vals, n, e, eps_e_min, err);
    k3q_i128 s = k3q_norm_scale(ss, n, e_in, eps_den, &obs->v, err);
    obs->rms_out_sat = 0;
    obs->amax_q = 0;
    obs->amax_observed = 0;
    if (k3q_is_zero(s)) {
        for (int i = 0; i < n; i++) out[i] = 0;
        return;
    }
    int k = e_w + 10 - out_grid;
    for (int i = 0; i < n; i++)
        out[i] = k3q_norm_elem(k3q_norm_in(vals[i], e, eps_e_min, err), w[i], s, k, &obs->rms_out_sat, &obs->amax_q, err);
    obs->amax_observed = 1;
}


/* ---- the KDA prep (Model::kda_step from the projections to K6's inputs) --------------------------------------- */

#define K3Q_CONV_SILU_GRID (-13)
#define K3Q_L2_EPS_DEN 1000000u
#define K3Q_L2_MAX_DK 256

/* a·b exactly for a 128-bit a and a 32-bit b; *err when the product leaves the 128-bit signed range. */
K3Q_FN k3q_i128 k3q_mul128_i32(k3q_i128 a, int32_t b, int *err) {
    int neg = k3q_is_neg(a) != (b < 0);
    k3q_i128 ua = k3q_uabs(a);
    uint64_t ub = b < 0 ? (uint64_t)0 - (uint64_t)(int64_t)b : (uint64_t)b;
    k3q_i128 lo = k3q_umul64(ua.lo, ub), hi = k3q_umul64(ua.hi, ub);
    k3q_i128 p = {lo.lo, lo.hi + hi.lo};
    if (hi.hi || p.hi < lo.hi || (p.hi >> 63)) *err = 1;
    k3q_i128 z = {0, 0};
    return neg ? k3q_sub(z, p) : p;
}

/* The magnitude of a capped at i64::MAX (an amax observation). */
K3Q_FN int64_t k3q_amax_cap(k3q_i128 m) { return (m.hi || (m.lo >> 63)) ? INT64_MAX : (int64_t)m.lo; }

/* The common part of ops::conv4_silu_exact and ops::conv4_silu for ONE channel: the four entries (the three window
 * values, oldest first, then the current projection), each on its own base e[t], realigned to the minimum base (a left
 * shift below 80, *err otherwise), times the per-tensor taps; the σ argument RNE to Q6.9, clamped to the LUT's domain
 * (*lut_clamp counted); *q69 receives the unclamped argument. Returns acc·σ, exact, on grid e_min + e_w − 15. */
K3Q_FN k3q_i128 k3q_conv4_silu_exact(const int32_t vals[4], const int32_t e[4], const int16_t taps[4], int e_w,
                                     const uint16_t *sig, uint64_t *lut_clamp, k3q_i128 *q69, int *err) {
    int e_min = e[0];
    for (int t = 1; t < 4; t++) e_min = e[t] < e_min ? e[t] : e_min;
    k3q_i128 acc = {0, 0};
    for (int t = 0; t < 4; t++) {
        unsigned sh = (unsigned)(e[t] - e_min);
        if (sh >= 80) *err = 1;
        acc = k3q_add(acc, k3q_mul128_i32(k3q_shl(k3q_from_i64(vals[t]), sh), taps[t], err));
    }
    k3q_i128 a = k3q_regrid_sat(acc, e_min + e_w, K3Q_Q69_GRID);
    *q69 = a;
    int64_t c;
    k3q_i128 hi = {32767, 0}, lo = k3q_from_i64(-32768);
    if (k3q_scmp(a, hi) > 0) c = 32767;
    else if (k3q_scmp(a, lo) < 0) c = -32768;
    else c = (int64_t)a.lo;
    if (c != (int64_t)a.lo || k3q_scmp(a, hi) > 0 || k3q_scmp(a, lo) < 0) *lut_clamp += 1;
    return k3q_mul128_i32(acc, (int32_t)sig[(uint16_t)(int16_t)c], err);
}

/* ops::conv4_silu for one channel (the v projection): the KF19 store of acc·σ on CONV_SILU_GRID (*sat counted, the
 * site `kda_v`), folding |q69| into *amax_pre and |RNE(acc·σ → CONV_SILU_GRID)| into *amax_store. */
K3Q_FN int32_t k3q_conv4_silu_store(const int32_t vals[4], const int32_t e[4], const int16_t taps[4], int e_w,
                                    const uint16_t *sig, uint64_t *lut_clamp, uint64_t *sat, k3q_i128 *amax_pre,
                                    k3q_i128 *amax_store, int *err) {
    int e_min = e[0];
    for (int t = 1; t < 4; t++) e_min = e[t] < e_min ? e[t] : e_min;
    k3q_i128 q69;
    k3q_i128 p = k3q_conv4_silu_exact(vals, e, taps, e_w, sig, lut_clamp, &q69, err);
    k3q_i128 a = k3q_uabs(q69);
    if (k3q_ucmp(a, *amax_pre) > 0) *amax_pre = a;
    int g = e_min + e_w - 15;
    k3q_i128 y = k3q_uabs(k3q_regrid_sat(p, g, K3Q_CONV_SILU_GRID));
    if (k3q_ucmp(y, *amax_store) > 0) *amax_store = y;
    return k3q_kf19_encode(p, g, K3Q_CONV_SILU_GRID, sat, err);
}

/* ops::l2norm_q015_exact's ε̂ = RNE(2^(−2·g2) / 10^6) on the renormalized grid g2. */
K3Q_FN k3q_i128 k3q_l2_eps(int g2, int *err) {
    k3q_i128 z = {0, 0};
    if (g2 >= 0) return z;
    int k = -2 * g2;
    if (k >= 127) {
        k3q_i128 m = {~(uint64_t)0, ~(uint64_t)0 >> 1};
        return m;
    }
    if (k < 20) return z;
    k3q_i128 one = {1, 0}, d = {K3Q_L2_EPS_DEN, 0}, q, r;
    k3q_udivmod128(k3q_shl(one, (unsigned)k), d, &q, &r, err);
    k3q_i128 half = {K3Q_L2_EPS_DEN / 2, 0}, one1 = {1, 0};
    int c = k3q_ucmp(r, half);
    return c > 0 || (c == 0 && (q.lo & 1)) ? k3q_add(q, one1) : q;
}

/* What one head's l2norm records: the renorm shift, max(−g2, 0), and whether s = 0. */
typedef struct {
    int sh;
    int neg_g2;
    int zero;
} k3q_l2_obs;

/* ops::l2norm_q015_exact over ONE head of n ≤ K3Q_L2_MAX_DK exact values on grid g (−120 ≤ g ≤ 0, *err otherwise):
 * the RNE renorm to at most 46 magnitude bits, Σ in u128 plus ε̂, s = isqrt, each element div_rne(x, s, 15) with sat16
 * (*round_sat counted, the site `l2norm_round_sat`). */
K3Q_FN void k3q_l2norm_head(const k3q_i128 *x, int n, int g, int16_t *out, uint64_t *round_sat, k3q_l2_obs *obs,
                            int *err) {
    if (g > 0 || g < -120 || n > K3Q_L2_MAX_DK) *err = 1;
    k3q_i128 amax = {0, 0};
    for (int i = 0; i < n; i++) {
        k3q_i128 a = k3q_uabs(x[i]);
        if (k3q_ucmp(a, amax) > 0) amax = a;
    }
    int bl = k3q_ubitlen(amax);
    int sh = bl - 46 > 0 ? bl - 46 : 0;
    int g2 = g + sh;
    obs->sh = sh;
    obs->neg_g2 = -g2 > 0 ? -g2 : 0;
    obs->zero = 0;
    int64_t xs[K3Q_L2_MAX_DK];
    k3q_i128 ss = {0, 0};
    for (int i = 0; i < n && i < K3Q_L2_MAX_DK; i++) {
        k3q_i128 v = k3q_regrid(x[i], g, g2, err);
        int64_t s64 = (int64_t)v.lo;
        if (v.hi != (s64 < 0 ? ~(uint64_t)0 : 0)) *err = 1;
        xs[i] = s64;
        uint64_t m = s64 < 0 ? (uint64_t)0 - (uint64_t)s64 : (uint64_t)s64;
        ss = k3q_add(ss, k3q_umul64(m, m));
    }
    k3q_i128 s = k3q_isqrt128(k3q_add(ss, k3q_l2_eps(g2, err)), err);
    if (k3q_is_zero(s)) {
        obs->zero = 1;
        for (int i = 0; i < n; i++) out[i] = 0;
        return;
    }
    for (int i = 0; i < n && i < K3Q_L2_MAX_DK; i++) {
        int64_t q = k3q_div_rne(k3q_from_i64(xs[i]), s, 15, err);
        if (q < -32768 || q > 32767) {
            *round_sat += 1;
            q = q < 0 ? -32768 : 32767;
        }
        out[i] = (int16_t)q;
    }
}

/* The q scale: mulh_rne(q, scale_q15, 15) cast to i16 (|q| ≤ 1 in Q0.15, so the machine's cast never wraps). */
K3Q_FN int16_t k3q_q_scale(int16_t q, int64_t scale_q15) { return (int16_t)k3q_rshr64((int64_t)q * scale_q15, 15); }

/* The decay input z of one channel (Q6.9): the f_b row's dot on grid g plus the dt_bias value on grid e_dt, aligned to
 * the finer of the two, RNE to Q6.9; *clamp counted when it leaves i16 (a LUT-domain clamp), then sat16. */
K3Q_FN int16_t k3q_kda_z9(int64_t dot, int32_t g, int16_t dt_q, int32_t e_dt, uint64_t *clamp, int *err) {
    int gm = g < e_dt ? g : e_dt;
    /* Each term's shift exact (its bit length plus the shift within 127), or *err: the machine's kda_z9 panics there,
     * and its model refuses such a checkpoint at load (check_kda_z9_exponents). */
    uint64_t md = dot < 0 ? (uint64_t)0 - (uint64_t)dot : (uint64_t)dot;
    uint64_t mt = dt_q < 0 ? (uint64_t)(-(int64_t)dt_q) : (uint64_t)dt_q;
    if (g - gm >= 128 || e_dt - gm >= 128 || (md && k3q_bitlen64(md) + (g - gm) > 127) || (mt && k3q_bitlen64(mt) + (e_dt - gm) > 127)) {
        *err = 1;
        return 0;
    }
    k3q_i128 sum = k3q_add(k3q_shl(k3q_from_i64(dot), (unsigned)(g - gm)), k3q_shl(k3q_from_i64(dt_q), (unsigned)(e_dt - gm)));
    k3q_i128 q = k3q_regrid_sat(sum, gm, K3Q_Q69_GRID);
    k3q_i128 hi = {32767, 0}, lo = k3q_from_i64(-32768);
    if (k3q_scmp(q, hi) > 0) {
        *clamp += 1;
        return 32767;
    }
    if (k3q_scmp(q, lo) < 0) {
        *clamp += 1;
        return -32768;
    }
    return (int16_t)(int64_t)q.lo;
}

/* α of one channel (Q0.16). Branch (a), gate_lower_bound present: expg(rshr(−5·σ(clamp16(mulh_rne(z, ea, 11))), 3));
 * branch (b): exp(max(−rshr(ea·sp(z), 10), −32768)). Each clamp counted in *clamp. Tables indexed by the u16 pattern. */
K3Q_FN uint16_t k3q_kda_alpha(int16_t z, int16_t ea, int branch_a, const uint16_t *sig, const uint16_t *expg,
                              const int16_t *sp, const uint16_t *exp_t, uint64_t *clamp) {
    if (branch_a) {
        int64_t prod = k3q_rshr64((int64_t)z * (int64_t)ea, 11);
        int64_t c = prod > 32767 ? 32767 : prod < -32768 ? -32768 : prod;
        if (c != prod) *clamp += 1;
        int64_t sg = (int64_t)sig[(uint16_t)(int16_t)c];
        int64_t g312 = k3q_rshr64(-5 * sg, 3);
        return expg[(uint16_t)(int16_t)g312];
    }
    int64_t spv = (int64_t)sp[(uint16_t)z];
    int64_t g = -k3q_rshr64((int64_t)ea * spv, 10);
    int64_t c = g < -32768 ? -32768 : g;
    if (c != g) *clamp += 1;
    return exp_t[(uint16_t)(int16_t)c];
}

/* β of one head (Q1.15): σ of the b row's dot on grid g, RNE to Q6.9 and clamped to the LUT's domain (*clamp). */
K3Q_FN uint16_t k3q_kda_beta(int64_t dot, int32_t g, const uint16_t *sig, uint64_t *clamp, int *err) {
    (void)err; /* the saturating conversion no longer signals a bound here */
    k3q_i128 q = k3q_regrid_sat(k3q_from_i64(dot), g, K3Q_Q69_GRID);
    k3q_i128 hi = {32767, 0}, lo = k3q_from_i64(-32768);
    int64_t c;
    if (k3q_scmp(q, hi) > 0) c = 32767;
    else if (k3q_scmp(q, lo) < 0) c = -32768;
    else c = (int64_t)q.lo;
    if (k3q_scmp(q, hi) > 0 || k3q_scmp(q, lo) < 0) *clamp += 1;
    return sig[(uint16_t)(int16_t)c];
}


/* ---- the AttnRes mix (Model::mix) and the residual add (Model::add_af1_into_p) -------------------- */

#define K3Q_P_GRID (-16)
#define K3Q_MIX_MAX 16

/* The mix's per-entry Σx² and Σx·w over [start, n) by `stride` (a thread's part; the parts add exactly): x on the P
 * grid (|x| < 2^31), w per-tensor i16. */
K3Q_FN void k3q_mix_parts(const int64_t *x, const int16_t *w, int start, int n, int stride, k3q_i128 *ss, k3q_i128 *dot) {
    for (int i = start; i < n; i += stride) {
        uint64_t m = x[i] < 0 ? (uint64_t)0 - (uint64_t)x[i] : (uint64_t)x[i];
        *ss = k3q_add(*ss, k3q_umul64(m, m));
        *dot = k3q_add(*dot, k3q_mul64(x[i], (int64_t)w[i]));
    }
}

/* One entry's score from its Σx² and Σx·w: s = rms_scale (k3q_norm_scale at the P grid, ε from den; *err past 2^100),
 * then div_rne(dot, s, 20 + e_w) (k < 0: the denominator shifted left by −k). */
K3Q_FN int64_t k3q_mix_score(k3q_i128 ss, k3q_i128 dot, int n, int e, int e_w, uint64_t den, int *err) {
    if (ss.hi >> 36) *err = 1;
    k3q_i128 v;
    k3q_i128 s = k3q_norm_scale(ss, n, e, den, &v, err);
    int k = 20 + e_w;
    return k3q_div_rne_shift(dot, s, k, err);
}

/* ops::softmax_numerators_q510 over n <= K3Q_MIX_MAX logits on grid e: the exact max subtracted, RNE to Q5.10, clamped
 * to [−32768, 0] (*clamp counted below the floor), L_exp. Writes the numerators and returns their sum. */
K3Q_FN int64_t k3q_softmax_num(const int64_t *logits, int n, int e, const uint16_t *exp_t, uint16_t *out, uint64_t *clamp,
                               int *err) {
    (void)err; /* the saturating conversion no longer signals a bound here */
    int64_t m = logits[0], sum = 0;
    for (int i = 1; i < n; i++) m = logits[i] > m ? logits[i] : m;
    for (int i = 0; i < n; i++) {
        /* The exact max subtraction in 128 bits (two i64 logits whose difference leaves i64; an i64
         * `logits[i] - m` would wrap before any error, in the CUDA MLA kernel too). */
        k3q_i128 q = k3q_regrid_sat(k3q_sub(k3q_from_i64(logits[i]), k3q_from_i64(m)), e, -10);
        k3q_i128 floor = k3q_from_i64(-32768);
        int64_t c;
        if (k3q_scmp(q, floor) < 0) {
            *clamp += 1;
            c = -32768;
        } else {
            c = (int64_t)q.lo; /* <= 0: the max was subtracted */
        }
        out[i] = exp_t[(uint16_t)(int16_t)c];
        sum += out[i];
    }
    return sum;
}

/* ops::softmax_aggregate for one output element j over n entries laid out entry-major (rows[i·len + j]):
 * div_rne(Σ ê_i·v_ij, Σ ê_i, 0); then the mix's store back on the P grid, sat32 (*sat counted: p_grid_sat). */
K3Q_FN int64_t k3q_mix_out(const uint16_t *ehat, const int64_t *rows, int n, int64_t len, int64_t j, int64_t den, uint64_t *sat,
                           int *err) {
    k3q_i128 num = {0, 0};
    for (int i = 0; i < n; i++) num = k3q_add(num, k3q_mul64((int64_t)ehat[i], rows[(int64_t)i * len + j]));
    int64_t m = k3q_div_rne(num, k3q_from_i64(den), 0, err);
    int64_t c = m > INT32_MAX ? INT32_MAX : m < INT32_MIN ? INT32_MIN : m;
    if (c != m) *sat += 1;
    return c;
}

/* Model::add_af1_into_p for one element: p + regrid(a, ea, P) with sat32 (*sat counted: p_grid_sat). */
K3Q_FN int64_t k3q_add_af1_p(int64_t p, int32_t a, int ea, uint64_t *sat, int *err) {
    k3q_i128 add = k3q_regrid(k3q_from_i64(a), ea, K3Q_P_GRID, err);
    int64_t sum = p + (int64_t)add.lo;
    int64_t c = sum > INT32_MAX ? INT32_MAX : sum < INT32_MIN ? INT32_MIN : sum;
    if (c != sum) *sat += 1;
    return c;
}


/* ---- the MoE glue (the router; the aggregation) --------------------------------------------------- */

#define K3Q_AGG_ALIGN_DMAX 24

/* ops::router_score: σ of the gate row's dot on its grid, RNE to Q6.9, clamped to the LUT's domain (*clamp counted). */
K3Q_FN int64_t k3q_router_score(int64_t dot, int32_t grid, const uint16_t *sig, uint64_t *clamp, int *err) {
    return (int64_t)k3q_kda_beta(dot, grid, sig, clamp, err); /* the same arithmetic as β: one implementation */
}

/* ops::router_select as a RANK: expert i's place in the order by r + bias descending, ties to the lower index. Expert i
 * is selected at position rank(i) iff rank(i) < k. Each expert's rank is independent, so a thread an expert. */
K3Q_FN int k3q_router_rank(const int64_t *r, const int64_t *bias, int n, int i) {
    int64_t key = r[i] + bias[i];
    int rank = 0;
    for (int j = 0; j < n; j++) {
        int64_t kj = r[j] + bias[j];
        if (kj > key || (kj == key && j < i)) rank++;
    }
    return rank;
}

/* ops::router_weights with renormalization: w_k = div_rne(r[sel_k], Σ r[sel] + 1, 15); without, r[sel_k]. */
K3Q_FN void k3q_router_weights(const int64_t *r, const int32_t *sel, int k, int renormalize, int64_t *w, int *err) {
    int64_t denom = 1;
    for (int i = 0; i < k; i++) denom += r[sel[i]];
    for (int i = 0; i < k; i++)
        w[i] = renormalize ? k3q_div_rne(k3q_from_i64(r[sel[i]]), k3q_from_i64(denom), 15, err) : r[sel[i]];
}

/* The aggregation's floor grid over the experts' AF1 bases, counting only experts with a nonzero value: max(g_min,
 * g_top − AGG_ALIGN_DMAX). Returns 0 and sets *none when every expert is zero (the machine then stores a zero vector). */
K3Q_FN int32_t k3q_agg_floor(const int32_t *bases, const int *nonzero, int k, int32_t *g_min, int32_t *g_top, int *none) {
    *none = 1;
    for (int i = 0; i < k; i++) {
        if (!nonzero[i]) continue;
        if (*none || bases[i] < *g_min) *g_min = bases[i];
        if (*none || bases[i] > *g_top) *g_top = bases[i];
        *none = 0;
    }
    if (*none) return 0;
    int32_t f = *g_top - K3Q_AGG_ALIGN_DMAX;
    return *g_min > f ? *g_min : f;
}

/* One element of the aggregation: Σ_k w_k · align(v_k, base_k − floor), exact in i128; a right alignment of a nonzero
 * value counted in *clamp (agg_align_clamp). */
K3Q_FN k3q_i128 k3q_agg_elem(const int64_t *w, const int32_t *vals, const int32_t *bases, int k, int64_t len, int64_t j,
                             int32_t floor, uint64_t *clamp, int *err) {
    k3q_i128 acc = {0, 0};
    for (int i = 0; i < k; i++) {
        int32_t v = vals[(int64_t)i * len + j];
        int sh = bases[i] - floor;
        k3q_i128 a;
        if (sh >= 0) {
            a = k3q_shl(k3q_from_i64(v), (unsigned)sh);
        } else {
            if (v != 0) *clamp += 1;
            a = k3q_rshr(k3q_from_i64(v), (unsigned)(-sh));
        }
        acc = k3q_add(acc, k3q_mul128_i32(a, (int32_t)w[i], err));
    }
    return acc;
}


/* ops::af1_store_i128: the floating-base KF19 store of n EXACT 128-bit values on grid g (the aggregation's), the zero
 * vector on AF1_ZERO_BASE; *amax_out receives the magnitude maximum (the af1_store observation). */
K3Q_FN int32_t k3q_af1_store_i128(const k3q_i128 *vals, int n, int g, int32_t *out, uint64_t *sat, k3q_i128 *amax_out, int *err) {
    k3q_i128 amax = {0, 0};
    for (int i = 0; i < n; i++) {
        k3q_i128 m = k3q_uabs(vals[i]);
        if (k3q_ucmp(m, amax) > 0) amax = m;
    }
    *amax_out = amax;
    if (k3q_is_zero(amax)) {
        for (int i = 0; i < n; i++) out[i] = 0;
        return K3Q_AF1_ZERO_BASE;
    }
    int32_t b = k3q_af1_base(amax, g);
    for (int i = 0; i < n; i++) out[i] = k3q_kf19_encode(vals[i], g, b, sat, err);
    return b;
}


/* ops::rmsnorm_af1 (the AF1-input norms; the MoE latent's): the AF1 values on `base` regridded (RNE) to the
 * representation grid max(base + AF1_BASE_OFFSET, eps_e_min), *floored set when that clamp fired (Sites::rms_eps_floor),
 * then k3q_rmsnorm there. n <= 2^16. */
K3Q_FN void k3q_rmsnorm_af1(const int32_t *vals, int n, int base, const int16_t *w, int e_w, int out_grid, int eps_e_min,
                            uint64_t eps_den, int64_t *scratch, int32_t *out, k3q_norm_obs *obs, int *floored, int *err) {
    int rep = base + K3Q_AF1_BASE_OFFSET;
    int g = rep > eps_e_min ? rep : eps_e_min;
    *floored = rep < eps_e_min;
    for (int i = 0; i < n; i++) scratch[i] = (int64_t)k3q_regrid(k3q_from_i64(vals[i]), base, g, err).lo;
    k3q_rmsnorm(scratch, n, g, w, e_w, out_grid, eps_e_min, eps_den, out, obs, err);
}

/* ---- the MLA attention core (ops::mla_attention_core), one head ---------------------------------------------- */
#define K3Q_KF19_BASE (-13)
#define K3Q_MLA_KPASS_GRID K3Q_KF19_BASE
#define K3Q_MLA_CACHE_GRID K3Q_KF19_BASE
#define K3Q_MLA_KR_ALIGN (K3Q_MLA_CACHE_GRID - K3Q_MLA_KPASS_GRID)
#define K3Q_MLA_MAX_T 2048

/* fx::mulh_rne: RNE(x·m / 2^s) as i64 (*err beyond i64). */
K3Q_FN int64_t k3q_mulh_rne(int64_t x, int64_t m, unsigned s, int *err) {
    k3q_i128 r = k3q_rshr(k3q_mul64(x, m), s);
    int64_t o = (int64_t)r.lo;
    if (r.hi != (o < 0 ? ~(uint64_t)0 : 0)) *err = 1;
    return o;
}

/* One logit of ops::mla_attention_core: the exact dot of head h's q (nope then rope) with the position's k_pass and
 * (k_rot << KR_ALIGN), then the fused mulh_rne by the scale into Q5.10 (or, for sh < 0, the machine's (acc·scale) << -sh,
 * in two's complement as the machine's i64 arithmetic). */
K3Q_FN int64_t k3q_mla_logit(const int32_t *qh, const int32_t *kp, const int32_t *kr, int dn, int dr, int q_e, int64_t scale,
                             int *err) {
    int64_t acc = 0;
    for (int d = 0; d < dn; d++) acc += (int64_t)qh[d] * (int64_t)kp[d];
    for (int d = 0; d < dr; d++) acc += (int64_t)qh[dn + d] * (int64_t)((uint64_t)(int64_t)kr[d] << K3Q_MLA_KR_ALIGN);
    int sh = 15 - (q_e + K3Q_MLA_KPASS_GRID + 10);
    if (sh >= 0) return k3q_mulh_rne(acc, scale, (unsigned)sh, err);
    return (int64_t)(((uint64_t)acc * (uint64_t)scale) << (unsigned)(-sh));
}

/* ops::softmax_aggregate's element j of head h over the set: div_rne(Σ_t ê_t · v[att[t]][h·dvh + j], Σ_t ê_t, 0). */
K3Q_FN int64_t k3q_mla_agg(const uint16_t *ehat, const int32_t *att, int T, const int32_t *v, int vstride, int off, k3q_i128 den,
                           int *err) {
    k3q_i128 num = {0, 0};
    for (int t = 0; t < T; t++) num = k3q_add(num, k3q_mul64((int64_t)ehat[t], (int64_t)v[(int64_t)att[t] * vstride + off]));
    return k3q_div_rne(num, den, 0, err);
}

/* ops::mla_attention_core, head h, sequentially: the logits (into `lg`, T i64), the numerators (into `eh`, T u16; clamps
 * into *clamp), the aggregate and the gate (into gated[h·dvh ..], saturations into *sat), the logits' |max| into *amax. */
K3Q_FN void k3q_mla_core_head(const int32_t *q, int q_e, const int32_t *att, int T, const int32_t *k_pass, const int32_t *k_rot,
                              const int32_t *v, const uint16_t *gate, int h, int h_n, int dn, int dr, int dvh, int64_t scale,
                              const uint16_t *exp_t, int64_t *lg, uint16_t *eh, int32_t *gated, uint64_t *sat, int64_t *amax,
                              uint64_t *clamp, int *err) {
    const int32_t *qh = q + (int64_t)h * (dn + dr);
    for (int t = 0; t < T; t++) {
        int64_t p = (int64_t)att[t];
        lg[t] = k3q_mla_logit(qh, k_pass + p * (int64_t)(h_n * dn) + (int64_t)h * dn, k_rot + p * (int64_t)dr, dn, dr, q_e, scale, err);
        int64_t m = lg[t] < 0 ? -lg[t] : lg[t];
        if (m > *amax) *amax = m;
    }
    int64_t d = k3q_softmax_num(lg, T, -10, exp_t, eh, clamp, err);
    if (d <= 0) *err = 1;
    k3q_i128 den = k3q_from_i64(d);
    for (int j = 0; j < dvh; j++) {
        int64_t a = k3q_mla_agg(eh, att, T, v, h_n * dvh, h * dvh + j, den, err);
        if (a > INT32_MAX || a < INT32_MIN) *err = 1;
        gated[(int64_t)h * dvh + j] = k3q_kf19_scale_q115((int32_t)a, (int64_t)gate[(int64_t)h * dvh + j], sat, err);
    }
}

/* ---- the DSA indexer's scores (ops::dsa_score_checked and its §11 domain) ------------------------------- */

/* The int64 dot's bound: i32 inputs, |dsa_in16(q)| < 2^24 and |k| < 2^31, so a product is < 2^55 and 128 of them < 2^62. */
#define K3Q_DSA_MAX_D 128

/* ops::dsa_in16: a floating-base KF19 wide value read as its 16-bit mantissa at the AF1 exponent, RNE(v / 2^7)
 * (regrid_i128(v, 0, AF1_BASE_OFFSET); k3q_rshr64 is k3q_rshr for |v| < 2^62). */
K3Q_FN int64_t k3q_dsa_in16(int64_t v) { return k3q_rshr64(v, K3Q_AF1_BASE_OFFSET); }

/* A 128-bit value that fits int64 (i64::try_from). */
K3Q_FN int k3q_fits_i64(k3q_i128 a) { return (int64_t)a.hi == ((int64_t)a.lo >> 63); }

/* One head's term of a score: dsa_in16(w_h) · max(0, Σ_j dsa_in16(q[h·d + j]) · k_j), the dot exact in int64 (d ≤ 128). */
K3Q_FN k3q_i128 k3q_dsa_head(const int32_t *q, const int32_t *w, const int32_t *k, int h, int d) {
    int64_t dot = 0;
    for (int j = 0; j < d; j++) dot += k3q_dsa_in16(q[(int64_t)h * d + j]) * (int64_t)k[j];
    return k3q_mul64(k3q_dsa_in16(w[h]), dot > 0 ? dot : 0);
}

/* The §11 DOMAIN of a stored key: |k| * heads * d * 2^30 < 2^63 (the device must refuse what
 * the machine refuses). The division form cannot overflow; hd > 2^33-1 leaves only k = 0. */
K3Q_FN int k3q_dsa_key_in_domain(int32_t k, int heads, int d) {
    if (heads <= 0 || d <= 0) return 0;
    unsigned long long hd = (unsigned long long)(unsigned)heads * (unsigned long long)(unsigned)d;
    if (hd > (0x7FFFFFFFFFFFFFFFULL >> 30)) return k == 0;
    unsigned long long limit = 0x7FFFFFFFFFFFFFFFULL / (hd << 30);
    unsigned long long mag = k < 0 ? (unsigned long long)(-(int64_t)k) : (unsigned long long)(int64_t)k;
    return mag <= limit;
}

/* ops::dsa_score_checked, sequential: the score, or *err (and 0) when d > K3Q_DSA_MAX_D, a stored key is outside the
 * §11 domain, or the score leaves int64 (the machine's `expect`: "dsa_score: exceeds i64"). */
K3Q_FN int64_t k3q_dsa_score(const int32_t *q, const int32_t *w, const int32_t *k, int heads, int d, int *err) {
    if (d > K3Q_DSA_MAX_D) {
        *err = 1;
        return 0;
    }
    for (int j = 0; j < d; j++) {
        if (!k3q_dsa_key_in_domain(k[j], heads, d)) {
            *err = 1;
            return 0;
        }
    }
    k3q_i128 acc = {0, 0};
    for (int h = 0; h < heads; h++) acc = k3q_add(acc, k3q_dsa_head(q, w, k, h, d));
    if (!k3q_fits_i64(acc)) {
        *err = 1;
        return 0;
    }
    return (int64_t)acc.lo;
}

#endif
