/* check_norm.c: the header's RMSNorm, the KDA gate and isqrt against the Rust machine, on the vectors
 * tests/exact.rs writes from the machine's own ops::rmsnorm, ops::kf19_scale_q115 and fx::isqrt_u128.
 *
 *   check_norm <norm_vectors.bin>    prints "N: …", "G: …", "Q: …" and "NORM_FAILS: F"; exit 0 only if F = 0
 *
 * The file: "K3QNV1\0\0", then records, each a tag byte (0 ends the file):
 *   'N'  n u32, e i32, e_w i32, out_grid i32, eps_e_min i32, eps_den u64, vals (n i64), w (n i16); expected: out (n i32),
 *        rms_eps_floor u64, v (u64 lo, u64 hi), norm_isqrt_bits u32, rms_out saturations u64, amax present u8 + f64 bits
 *        (Sites::observe_amax_int: |amax_q| as f64 times 2^out_grid)
 *   'G'  w i32, g i64; expected out i32, saturations u64
 *   'Q'  v (u64 lo, u64 hi); expected r (u64 lo, u64 hi)
 *
 * With -DK3Q_EMULATE each N record ALSO goes through kernel K8 run on the CPU (emu_kernels.cpp) as TWO heads in one
 * launch: head 0 with a unit gate (32768, so `gated` must equal the machine's norm) and head 1 with varied gates (its
 * `gated` checked against the header's k3q_kf19_scale_q115, which the G records check against the machine); both
 * heads' `on` and observations against the machine's. */
#include "k3q_exact.h"

#ifdef K3Q_EMULATE
void emu_norm_multi(const int64_t *x64, const int32_t *vals, const int32_t *base, int e, int n, const int16_t *w, int e_w,
                    int out_grid, int eps_e_min, uint64_t eps_den, const int64_t *gate, int G, int32_t *out, int32_t *gated,
                    uint64_t *obs, int *errs);
void emu_kda_norm_gate(const int64_t *o, int dv, int heads, int e, const int16_t *w, int e_w, int out_grid, int eps_e_min,
                       uint64_t eps_den, const int64_t *gate, int32_t *on, int32_t *gated, uint64_t *obs, int *errs);
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *buf;
static size_t len, pos;

static void need(size_t n) {
    if (pos + n > len) {
        fprintf(stderr, "check_norm: truncated vectors at %zu\n", pos);
        exit(2);
    }
}
static uint8_t rd_u8(void) { need(1); return buf[pos++]; }
static uint32_t rd_u32(void) { uint32_t v; need(4); memcpy(&v, buf + pos, 4); pos += 4; return v; }
static int32_t rd_i32(void) { int32_t v; need(4); memcpy(&v, buf + pos, 4); pos += 4; return v; }
static uint64_t rd_u64(void) { uint64_t v; need(8); memcpy(&v, buf + pos, 8); pos += 8; return v; }
static int64_t rd_i64(void) { int64_t v; need(8); memcpy(&v, buf + pos, 8); pos += 8; return v; }
static void rd(void *dst, size_t n) { need(n); memcpy(dst, buf + pos, n); pos += n; }

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: check_norm <norm_vectors.bin>\n");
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
        fprintf(stderr, "check_norm: read failed\n");
        return 2;
    }
    fclose(f);
    need(8);
    if (memcmp(buf, "K3QNV1\0\0", 8) != 0) {
        fprintf(stderr, "check_norm: not a norm vectors file\n");
        return 2;
    }
    pos = 8;
    unsigned long nn = 0, nf = 0, gn = 0, gf = 0, qn = 0, qf = 0;
    for (;;) {
        uint8_t tag = rd_u8();
        if (tag == 0) break;
        if (tag == 'N') {
            int n = (int)rd_u32(), e = rd_i32(), e_w = rd_i32(), out_grid = rd_i32(), eps_e_min = rd_i32();
            uint64_t eps_den = rd_u64();
            int64_t *vals = malloc(8 * (size_t)n);
            int16_t *w = malloc(2 * (size_t)n);
            int32_t *want = malloc(4 * (size_t)n), *got = malloc(4 * (size_t)n);
            rd(vals, 8 * (size_t)n);
            rd(w, 2 * (size_t)n);
            rd(want, 4 * (size_t)n);
            uint64_t floor_w = rd_u64(), vlo = rd_u64(), vhi = rd_u64();
            uint32_t bits_w = rd_u32();
            uint64_t sat_w = rd_u64();
            uint8_t amax_present = rd_u8();
            uint64_t amax_bits = rd_u64();
            k3q_norm_obs obs;
            int err = 0;
            k3q_rmsnorm(vals, n, e, w, e_w, out_grid, eps_e_min, eps_den, got, &obs, &err);
            double amax_f = (double)(uint64_t)(obs.amax_q < 0 ? -obs.amax_q : obs.amax_q) * ldexp(1.0, out_grid);
            uint64_t got_bits;
            memcpy(&got_bits, &amax_f, 8);
            const char *why = memcmp(got, want, 4 * (size_t)n) ? "values"
                              : obs.eps_floor != floor_w                    ? "rms_eps_floor"
                              : obs.v.lo != vlo || obs.v.hi != vhi          ? "v"
                              : (uint32_t)k3q_ubitlen(obs.v) != bits_w      ? "norm_isqrt_bits"
                              : obs.rms_out_sat != sat_w                    ? "rms_out saturations"
                              : obs.amax_observed != amax_present           ? "amax presence"
                              : amax_present && got_bits != amax_bits       ? "amax"
                              : err                                         ? "a bound"
                                                                            : NULL;
            nn++;
            if (why) {
                if (nf < 10) fprintf(stderr, "N record %lu (n %d, e %d, e_w %d): %s differs\n", nn, n, e, e_w, why);
                nf++;
            }
#ifdef K3Q_EMULATE
            {
                int64_t *o2 = malloc(16 * (size_t)n), *g2 = malloc(16 * (size_t)n);
                int32_t *on2 = malloc(8 * (size_t)n), *gt2 = malloc(8 * (size_t)n);
                uint64_t obs2[16];
                int errs2[2];
                for (int i = 0; i < n; i++) {
                    o2[i] = o2[n + i] = vals[i];
                    g2[i] = 32768;
                    /* varied gates in Q1.15, and every 7th far out of range (2^40, so ANY nonzero normed value saturates:
                     * a normed value is ~2^13 on its grid, and 2^20 is too small to reach the counter, as the seed that
                     * zeroes it shows) */
                    g2[n + i] = i % 7 == 3 ? ((int64_t)1 << 40) : (int64_t)(((uint64_t)i * 2654435761u + nn * 40503u) % 32769u);
                }
                emu_kda_norm_gate(o2, n, 2, e, w, e_w, out_grid, eps_e_min, eps_den, g2, on2, gt2, obs2, errs2);
                const char *kwhy = NULL;
                for (int hh = 0; hh < 2 && !kwhy; hh++) {
                    uint64_t *ob = obs2 + 8 * hh;
                    k3q_i128 vv = {ob[1], ob[2]};
                    double af = (double)ob[4] * ldexp(1.0, out_grid);
                    uint64_t afb;
                    memcpy(&afb, &af, 8);
                    if (memcmp(on2 + (size_t)hh * n, want, 4 * (size_t)n)) kwhy = "K8 on";
                    else if (ob[0] != floor_w) kwhy = "K8 rms_eps_floor";
                    else if (vv.lo != vlo || vv.hi != vhi) kwhy = "K8 v";
                    else if (ob[3] != sat_w) kwhy = "K8 rms_out saturations";
                    else if ((uint8_t)ob[5] != amax_present) kwhy = "K8 amax presence";
                    else if (amax_present && afb != amax_bits) kwhy = "K8 amax";
                    else if (errs2[hh]) kwhy = "K8 a bound";
                    else {
                        uint64_t gs = 0;
                        int ge = 0;
                        for (int i = 0; i < n; i++)
                            if (gt2[(size_t)hh * n + i] != k3q_kf19_scale_q115(want[i], g2[(size_t)hh * n + i], &gs, &ge)) {
                                kwhy = "K8 gated";
                                break;
                            }
                        if (!kwhy && ob[6] != gs) kwhy = "K8 gate saturations";
                    }
                }
                if (kwhy) {
                    if (nf < 10) fprintf(stderr, "N record %lu (n %d, e %d): %s differs\n", nn, n, e, kwhy);
                    nf++;
                }
                /* The same record through KNM (one norm over G blocks, K8's input mode) at G = 1, 2, 7, 64,
                 * with head 1's varied gates; outputs poisoned before every run. */
                static const int GS[4] = {1, 2, 7, 64};
                for (int gi = 0; gi < 4; gi++) {
                    uint64_t ob[8];
                    int er = 0;
                    memset(on2, 0xA5, 4 * (size_t)n);
                    memset(gt2, 0xA5, 4 * (size_t)n);
                    memset(ob, 0xA5, sizeof ob);
                    emu_norm_multi(vals, NULL, NULL, e, n, w, e_w, out_grid, eps_e_min, eps_den, g2 + n, GS[gi], on2, gt2, ob, &er);
                    k3q_i128 vv = {ob[1], ob[2]};
                    double af = (double)ob[4] * ldexp(1.0, out_grid);
                    uint64_t afb;
                    memcpy(&afb, &af, 8);
                    const char *mwhy = NULL;
                    if (memcmp(on2, want, 4 * (size_t)n)) mwhy = "KNM values";
                    else if (ob[0] != floor_w) mwhy = "KNM rms_eps_floor";
                    else if (vv.lo != vlo || vv.hi != vhi) mwhy = "KNM v";
                    else if (ob[3] != sat_w) mwhy = "KNM rms_out saturations";
                    else if ((uint8_t)ob[5] != amax_present) mwhy = "KNM amax presence";
                    else if (amax_present && afb != amax_bits) mwhy = "KNM amax";
                    else if (ob[7] != 0) mwhy = "KNM word 7";
                    else if (er) mwhy = "KNM a bound";
                    else {
                        uint64_t gs = 0;
                        int ge = 0;
                        for (int i = 0; i < n; i++)
                            if (gt2[i] != k3q_kf19_scale_q115(want[i], g2[n + i], &gs, &ge)) {
                                mwhy = "KNM gated";
                                break;
                            }
                        if (!mwhy && ob[6] != gs) mwhy = "KNM gate saturations";
                    }
                    if (mwhy) {
                        if (nf < 10) fprintf(stderr, "N record %lu (n %d, e %d) at G = %d: %s differs\n", nn, n, e, GS[gi], mwhy);
                        nf++;
                    }
                }
                free(o2); free(g2); free(on2); free(gt2);
            }
#endif
            free(vals); free(w); free(want); free(got);
        } else if (tag == 'G') {
            int32_t wv = rd_i32();
            int64_t g = rd_i64();
            int32_t want = rd_i32();
            uint64_t sat_w = rd_u64(), sat = 0;
            int err = 0;
            int32_t got = k3q_kf19_scale_q115(wv, g, &sat, &err);
            gn++;
            if (got != want || sat != sat_w || err) {
                if (gf < 10) fprintf(stderr, "G w %d g %lld: %d/%d sat %llu/%llu err %d\n", wv, (long long)g, got, want,
                                     (unsigned long long)sat, (unsigned long long)sat_w, err);
                gf++;
            }
        } else if (tag == 'Q') {
            k3q_i128 v, want;
            v.lo = rd_u64();
            v.hi = rd_u64();
            want.lo = rd_u64();
            want.hi = rd_u64();
            int err = 0;
            k3q_i128 got = k3q_isqrt128(v, &err);
            qn++;
            if (!k3q_eq(got, want) || err) {
                if (qf < 10) fprintf(stderr, "Q v %llx:%llx: r %llx:%llx want %llx:%llx err %d\n", (unsigned long long)v.hi,
                                     (unsigned long long)v.lo, (unsigned long long)got.hi, (unsigned long long)got.lo,
                                     (unsigned long long)want.hi, (unsigned long long)want.lo, err);
                qf++;
            }
        } else {
            fprintf(stderr, "check_norm: unknown record %u\n", tag);
            return 2;
        }
    }
    if (pos != len) {
        fprintf(stderr, "check_norm: %zu trailing bytes\n", len - pos);
        return 2;
    }
    printf("N: %lu norms checked, %lu fail\n", nn, nf);
    printf("G: %lu gates checked, %lu fail\n", gn, gf);
    printf("Q: %lu isqrts checked, %lu fail\n", qn, qf);
    printf("NORM_FAILS: %lu\n", nf + gf + qf);
    return nf + gf + qf ? 1 : 0;
}
