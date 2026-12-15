/* check_mid.c: the header's MoE middle (k3q_moe_middle) against the Rust machine, on the M vectors that
 * tests/exact.rs writes from the machine's own functions.
 *
 *   check_mid <mid_vectors.bin>      prints "M: N records checked, F fail" and "MID_FAILS: F"; exit 0 only if F = 0
 *   check_mid <dense_vectors.bin>    (file "K3QDV1") the DENSE middle's D records: the same inputs, the
 *                                    activation's AF1 values and base expected instead of MXFP8; sequentially through
 *                                    k3q_moe_middle (its aa, the base from its stats), emulated through kernel K5D
 *
 * Each record: n; g and u (n dots, n grids each); the expected MXFP8 activation (n Â values, n/32 scale exponents);
 * the expected counters (af1_store_sat, fixed_grid_sat, e4m3_clamp); and the expected maxima the machine's Sites
 * recorded for "af1_store" and "af1_q69_preclamp" (present flag, f64 bits). The maxima are recomputed here from the
 * header's integer results exactly as Sites does it (u128 or u64 to f64, round to nearest even, times 2^grid). */
#include "k3q_exact.h"

/* With -DK3Q_EMULATE the record goes through kernel K5 run on the CPU (emu_kernels.cpp, two experts a launch), not the
 * header's sequential k3q_moe_middle. */
#ifdef K3Q_EMULATE_MULTI
/* The D records through the multi-block middle (K2M, K2M, the element-wise pass, the store) at G = 1, 2, 7
 * and 64. */
void emu_dense_middle_multi(const int64_t *gd, const int32_t *gg, const int64_t *ud, const int32_t *ug, int n, int G,
                            const int16_t *tanh4, const uint16_t *sig, const int16_t *tanh25, int32_t *aa, int32_t *abase,
                            k3q_mid_stats *st, int *err);
#define K3Q_EMULATE
#define K3Q_MULTI 1
#endif
#ifdef K3Q_EMULATE
void emu_dense_middle(const int64_t *gd, const int32_t *gg, const int64_t *ud, const int32_t *ug, int n,
                      const int16_t *tanh4, const uint16_t *sig, const int16_t *tanh25, int32_t *aa, int32_t *abase,
                      k3q_mid_stats *st, int *err);
void emu_moe_middle(const int64_t *gd, const int32_t *gg, const int64_t *ud, const int32_t *ug, int n,
                    const int16_t *tanh4, const uint16_t *sig, const int16_t *tanh25, int32_t *ga, int32_t *ua,
                    int16_t *g9, int16_t *u9, int64_t *act, int32_t *aa, int32_t *ahat, int16_t *scale_exps,
                    k3q_mid_stats *st, int *err);
#define K3Q_MID emu_moe_middle
#else
#define K3Q_MID k3q_moe_middle
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *buf;
static size_t len, pos;

static void need(size_t n) {
    if (pos + n > len) {
        fprintf(stderr, "check_mid: truncated vectors at %zu\n", pos);
        exit(2);
    }
}
static uint8_t rd_u8(void) { need(1); return buf[pos++]; }
static uint32_t rd_u32(void) { uint32_t v; need(4); memcpy(&v, buf + pos, 4); pos += 4; return v; }
static uint64_t rd_u64(void) { uint64_t v; need(8); memcpy(&v, buf + pos, 8); pos += 8; return v; }
static void rd(void *dst, size_t n) { need(n); memcpy(dst, buf + pos, n); pos += n; }

/* u128 -> f64, round to nearest even (Rust's `as f64`): the top 64 bits with a sticky bit below. */
static double u128_to_f64(k3q_i128 a) {
    if (a.hi == 0) return (double)a.lo;
    int s = k3q_bitlen64(a.hi); /* 1..64: the bits below the top 64 */
    uint64_t top, rest;
    if (s == 64) {
        top = a.hi;
        rest = a.lo;
    } else {
        top = (a.hi << (64 - s)) | (a.lo >> s);
        rest = a.lo & (((uint64_t)1 << s) - 1);
    }
    if (rest) top |= 1; /* sticky: breaks an exact-half tie upward, as the full value does */
    return ldexp((double)top, s);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: check_mid <mid_vectors.bin>\n");
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) {
        perror(argv[1]);
        return 2;
    }
    fseek(f, 0, SEEK_END);
    len = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    buf = malloc(len);
    if (!buf || fread(buf, 1, len, f) != len) {
        fprintf(stderr, "check_mid: read failed\n");
        return 2;
    }
    fclose(f);
    int dense = len >= 8 && memcmp(buf, "K3QDV1\0\0", 8) == 0;
    if (len < 8 || (!dense && memcmp(buf, "K3QMV1\0\0", 8) != 0)) {
        fprintf(stderr, "check_mid: not an M or D vectors file\n");
        return 2;
    }
    pos = 8;
    if (rd_u8() != 'L') {
        fprintf(stderr, "check_mid: no tables\n");
        return 2;
    }
    static int16_t tanh4[65536], tanh25[65536];
    static uint16_t sig[65536];
    rd(tanh4, sizeof tanh4);
    rd(sig, sizeof sig);
    rd(tanh25, sizeof tanh25);

    long checked = 0, fails = 0;
    for (;;) {
        uint8_t tag = rd_u8();
        if (tag == 0) break;
        if (dense && tag == 'D') {
            int n = (int)rd_u32();
            size_t N = (size_t)n, nb = N / K3Q_MXFP8_BLOCK + 1;
            int64_t *gd = malloc(8 * N), *ud = malloc(8 * N), *act = malloc(8 * N);
            int32_t *gg = malloc(4 * N), *ug = malloc(4 * N), *ga = malloc(4 * N), *ua = malloc(4 * N);
            int32_t *aa = malloc(4 * N), *want_aa = malloc(4 * N), *ahat = malloc(4 * N);
            int16_t *g9 = malloc(2 * N), *u9 = malloc(2 * N), *se = malloc(2 * nb);
            rd(gd, 8 * N);
            rd(gg, 4 * N);
            rd(ud, 8 * N);
            rd(ug, 4 * N);
            rd(want_aa, 4 * N);
            int32_t want_base;
            rd(&want_base, 4);
            uint64_t want_sat = rd_u64(), want_fixed = rd_u64();
            uint8_t want_store_seen = rd_u8();
            uint64_t want_store_bits = rd_u64();
            uint8_t want_q69_seen = rd_u8();
            uint64_t want_q69_bits = rd_u64();
#ifdef K3Q_MULTI
            static const int GS[4] = {1, 2, 7, 64};
            for (int gi = 0; gi < 4; gi++) {
#endif
            k3q_mid_stats st;
            memset(&st, 0, sizeof st);
            int err = 0;
            int32_t base;
#if defined(K3Q_MULTI)
            emu_dense_middle_multi(gd, gg, ud, ug, n, GS[gi], tanh4, sig, tanh25, aa, &base, &st, &err);
#elif defined(K3Q_EMULATE)
            emu_dense_middle(gd, gg, ud, ug, n, tanh4, sig, tanh25, aa, &base, &st, &err);
#else
            k3q_moe_middle(gd, gg, ud, ug, n, tanh4, sig, tanh25, ga, ua, g9, u9, act, aa, ahat, se, &st, &err);
            base = k3q_is_zero(st.store_amax[2]) ? K3Q_AF1_ZERO_BASE : k3q_af1_base(st.store_amax[2], K3Q_GLU_GRID);
#endif
            int bad = err;
            if (err) printf("MISMATCH D record %ld: a bound the machine asserts was hit (err)\n", checked);
            if (!bad && memcmp(aa, want_aa, 4 * N)) {
                printf("MISMATCH D record %ld: the activation's AF1 values\n", checked);
                bad = 1;
            }
            if (!bad && base != want_base) {
                printf("MISMATCH D record %ld: base %d, machine %d\n", checked, base, want_base);
                bad = 1;
            }
            if (!bad && (st.af1_store_sat != want_sat || st.q69_sat != want_fixed)) {
                printf("MISMATCH D record %ld: counters\n", checked);
                bad = 1;
            }
            int seen = 0;
            double store = 0.0;
            for (int k = 0; k < 3; k++) {
                if (k3q_is_zero(st.store_amax[k])) continue;
                double v = u128_to_f64(st.store_amax[k]) * ldexp(1.0, st.store_grid[k]);
                if (!seen || v > store) store = v;
                seen = 1;
            }
            uint64_t store_bits;
            memcpy(&store_bits, &store, 8);
            if (!bad && (seen != want_store_seen || (seen && store_bits != want_store_bits))) {
                printf("MISMATCH D record %ld: af1_store max\n", checked);
                bad = 1;
            }
            double q69 = 0.0;
            for (int k = 0; k < 2; k++) {
                uint64_t m = st.q69_amax[k] < 0 ? (uint64_t)(-st.q69_amax[k]) : (uint64_t)st.q69_amax[k];
                double v = (double)m * ldexp(1.0, K3Q_Q69_GRID);
                if (v > q69) q69 = v;
            }
            uint64_t q69_bits;
            memcpy(&q69_bits, &q69, 8);
            if (!bad && (!want_q69_seen || q69_bits != want_q69_bits)) {
                printf("MISMATCH D record %ld: af1_q69_preclamp max\n", checked);
                bad = 1;
            }
            checked++;
            fails += bad;
#ifdef K3Q_MULTI
            }
#endif
            free(gd); free(ud); free(act); free(gg); free(ug); free(ga); free(ua); free(aa); free(want_aa); free(ahat);
            free(g9); free(u9); free(se);
            continue;
        }
        if (tag != 'M' || dense) {
            fprintf(stderr, "check_mid: unknown record %u at %zu\n", tag, pos - 1);
            return 2;
        }
        int n = (int)rd_u32();
        int nb = n / K3Q_MXFP8_BLOCK;
        int64_t *gd = malloc(8 * (size_t)n), *ud = malloc(8 * (size_t)n), *act = malloc(8 * (size_t)n);
        int32_t *gg = malloc(4 * (size_t)n), *ug = malloc(4 * (size_t)n), *ga = malloc(4 * (size_t)n), *ua = malloc(4 * (size_t)n);
        int32_t *aa = malloc(4 * (size_t)n), *ahat = malloc(4 * (size_t)n), *want_ahat = malloc(4 * (size_t)n);
        int16_t *g9 = malloc(2 * (size_t)n), *u9 = malloc(2 * (size_t)n), *se = malloc(2 * (size_t)nb), *want_se = malloc(2 * (size_t)nb);
        rd(gd, 8 * (size_t)n);
        rd(gg, 4 * (size_t)n);
        rd(ud, 8 * (size_t)n);
        rd(ug, 4 * (size_t)n);
        rd(want_ahat, 4 * (size_t)n);
        rd(want_se, 2 * (size_t)nb);
        uint64_t want_sat = rd_u64(), want_fixed = rd_u64(), want_clamp = rd_u64();
        uint8_t want_store_seen = rd_u8();
        uint64_t want_store_bits = rd_u64();
        uint8_t want_q69_seen = rd_u8();
        uint64_t want_q69_bits = rd_u64();

        k3q_mid_stats st;
        memset(&st, 0, sizeof st);
        int err = 0;
        K3Q_MID(gd, gg, ud, ug, n, tanh4, sig, tanh25, ga, ua, g9, u9, act, aa, ahat, se, &st, &err);

        int bad = 0;
        if (err) {
            printf("MISMATCH record %ld: a bound the machine asserts was hit (err)\n", checked);
            bad = 1;
        }
        for (int i = 0; i < n && !bad; i++)
            if (ahat[i] != want_ahat[i]) {
                printf("MISMATCH record %ld: ahat[%d] %d, machine %d\n", checked, i, ahat[i], want_ahat[i]);
                bad = 1;
            }
        for (int b = 0; b < nb && !bad; b++)
            if (se[b] != want_se[b]) {
                printf("MISMATCH record %ld: scale_exp[%d] %d, machine %d\n", checked, b, se[b], want_se[b]);
                bad = 1;
            }
        if (!bad && (st.af1_store_sat != want_sat || st.q69_sat != want_fixed || st.e4m3_clamp != want_clamp)) {
            printf("MISMATCH record %ld: counters sat %llu/%llu fixed %llu/%llu clamp %llu/%llu\n", checked,
                   (unsigned long long)st.af1_store_sat, (unsigned long long)want_sat, (unsigned long long)st.q69_sat,
                   (unsigned long long)want_fixed, (unsigned long long)st.e4m3_clamp, (unsigned long long)want_clamp);
            bad = 1;
        }
        /* af1_store: the max over the stores that observed (amax nonzero) of amax·2^grid. */
        int seen = 0;
        double store = 0.0;
        for (int k = 0; k < 3; k++) {
            if (k3q_is_zero(st.store_amax[k])) continue;
            double v = u128_to_f64(st.store_amax[k]) * ldexp(1.0, st.store_grid[k]);
            if (!seen || v > store) store = v;
            seen = 1;
        }
        uint64_t store_bits;
        memcpy(&store_bits, &store, 8);
        if (!bad && (seen != want_store_seen || (seen && store_bits != want_store_bits))) {
            printf("MISMATCH record %ld: af1_store max seen %d/%u bits %016llx/%016llx\n", checked, seen, want_store_seen,
                   (unsigned long long)store_bits, (unsigned long long)want_store_bits);
            bad = 1;
        }
        /* af1_q69_preclamp: always observed (twice), max of |int|·2^-9. */
        double q69 = 0.0;
        for (int k = 0; k < 2; k++) {
            uint64_t m = st.q69_amax[k] < 0 ? (uint64_t)(-st.q69_amax[k]) : (uint64_t)st.q69_amax[k];
            double v = (double)m * ldexp(1.0, K3Q_Q69_GRID);
            if (v > q69) q69 = v;
        }
        uint64_t q69_bits;
        memcpy(&q69_bits, &q69, 8);
        if (!bad && (!want_q69_seen || q69_bits != want_q69_bits)) {
            printf("MISMATCH record %ld: af1_q69_preclamp max seen 1/%u bits %016llx/%016llx\n", checked, want_q69_seen,
                   (unsigned long long)q69_bits, (unsigned long long)want_q69_bits);
            bad = 1;
        }
        checked++;
        fails += bad;
        free(gd); free(ud); free(act); free(gg); free(ug); free(ga); free(ua); free(aa); free(ahat); free(want_ahat);
        free(g9); free(u9); free(se); free(want_se);
    }
    printf("%s: %ld records checked, %ld fail\n", dense ? "D" : "M", checked, fails);
    printf("MID_FAILS: %ld\n", fails);
    free(buf);
    return fails == 0 && checked > 0 ? 0 : 1;
}
