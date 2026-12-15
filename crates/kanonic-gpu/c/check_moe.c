/* check_moe.c: the header's MoE glue against the Rust machine, on the vectors tests/exact.rs
 * writes from the machine's own ops::router_score, router_select, router_weights, moe_aggregate and moe_combine.
 *
 *   check_moe <moe_vectors.bin>    prints a line per record kind and "MOE_FAILS: F"; exit 0 only if F = 0
 *
 * The file: "K3QMO1\0\0", then records, each a tag byte (0 ends the file):
 *   'T'  the σ table: 65,536 u16
 *   'R'  n u32, k u32, renorm u8, (dot i64, grid i32) × n, bias (n i64); expected: r (n i64), sel (k u32), weights (k i64),
 *        lut_domain_clamp u64
 *   'A'  k u32, dim u32, weights (k i64), the outputs (k × (base i32, dim i32)); expected: the aggregate (base i32, dim
 *        i32), af1_store_sat u64, the af1_store observation (present u8 + f64 bits), agg_align_clamp u64, the spread and
 *        accumulator-bits histogram entries (present u8 + u32 each)
 *   'X'  dim u32, routed (base i32, dim i32), shared (base i32, dim i32); expected: the sum (base i32, dim i32),
 *        af1_store_sat u64, the af1_store observation, agg_align_clamp u64
 *
 *   'N'  n u32, the AF1 base i32, e_w i32, out_grid i32, eps_e_min i32, eps_den u64, vals (n i32), w (n i16); expected: out
 *        (n i32), rms_eps_floor u64, the isqrt argument's bit length u32, rms_out saturations u64, the site's amax
 *        observation (present u8 + f64 bits)
 *   'F'  n u32, the AF1 base i32, vals (n i32); expected: ahat (n i32), the scale exponents (n/32 i16), e4m3_clamp u64
 *
 * With -DK3Q_EMULATE each record also goes through its kernel run on the CPU: K13 for 'R', K14 for 'A', K15 for 'X',
 * K17 for 'N', K16 over three blocks for 'F', and K16B for 'F': the record (vector 0) and its 32-blocks in reverse order
 * on the base below (vector 1) as two vectors of ONE launch, each argument at a stride with a poisoned gap; vector 1's
 * expected values are the header's own conversion (checked against the machine in the first pass). */
#include "k3q_exact.h"

#ifdef K3Q_EMULATE
void emu_router(const int64_t *dots, const int32_t *grids, const int64_t *bias, int n, int k, int renorm, const uint16_t *sig,
                int64_t *r, int32_t *sel, int64_t *w, uint64_t *obs, int *errs);
void emu_router_multib(const int64_t *dots, int ds, const int32_t *grids, int gs, const int64_t *bias, int bs, int n, int k,
                       int renorm, const uint16_t *sig, int G, int vecs, int64_t *r, int rs, int32_t *sel, int ss,
                       int64_t *w, int ws, uint64_t *obs, int os, int *errs, int es);
void emu_router_multi(const int64_t *dots, const int32_t *grids, const int64_t *bias, int n, int k, int renorm,
                      const uint16_t *sig, int G, int64_t *r, int32_t *sel, int64_t *w, uint64_t *obs, int *errs);
void emu_aggregate_multib(const int64_t *w, int ws, const int32_t *vals, int vs, const int32_t *bases, int bs, int k, int dim,
                          int combine, int G, int vecs, void *acc, int as, int32_t *out, int outs, uint64_t *obs, int os,
                          int *errs, int es);
void emu_aggregate_multi(const int64_t *w, const int32_t *vals, const int32_t *bases, int k, int dim, int combine, int G,
                         void *acc, int32_t *out, uint64_t *obs, int *errs);
void emu_aggregate(const int64_t *w, const int32_t *vals, const int32_t *bases, int k, int dim, int combine, void *acc,
                   int32_t *out, uint64_t *obs, int *errs);
void emu_af1_to_mxfp8(const int32_t *vals, const int32_t *base, int n, unsigned grid, int32_t *ahat, int16_t *se, uint64_t *obs);
void emu_af1_to_mxfp8_batch(const int32_t *vals, int vs, const int32_t *base, int bs, int n, int vecs, int G, int32_t *ahat,
                            int as, int16_t *se, int ss, uint64_t *obs, int os);
void emu_norm_af1_multib(const int32_t *vals, int vs, const int32_t *base, int bs, int n, const int16_t *w, int wsr, int e_w,
                         int out_grid, int eps_e_min, uint64_t eps_den, int G, int vecs, int32_t *out, int os, uint64_t *obs,
                         int obss, int *errs, int es);
void emu_norm_multi(const int64_t *x64, const int32_t *vals, const int32_t *base, int e, int n, const int16_t *w, int e_w,
                    int out_grid, int eps_e_min, uint64_t eps_den, const int64_t *gate, int G, int32_t *out, int32_t *gated,
                    uint64_t *obs, int *errs);
void emu_rmsnorm_af1(const int32_t *vals, const int32_t *base, int n, const int16_t *w, int e_w, int out_grid, int eps_e_min,
                     uint64_t eps_den, int64_t *scratch, int32_t *out, uint64_t *obs, int *errs);
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *buf;
static size_t len, pos;
static long fails;
static uint16_t sig[65536];

static void need(size_t n) {
    if (pos + n > len) {
        fprintf(stderr, "check_moe: truncated vectors at %zu\n", pos);
        exit(2);
    }
}
static uint8_t rd_u8(void) { need(1); return buf[pos++]; }
static uint32_t rd_u32(void) { uint32_t v; need(4); memcpy(&v, buf + pos, 4); pos += 4; return v; }
static int32_t rd_i32(void) { int32_t v; need(4); memcpy(&v, buf + pos, 4); pos += 4; return v; }
static uint64_t rd_u64(void) { uint64_t v; need(8); memcpy(&v, buf + pos, 8); pos += 8; return v; }
static int64_t rd_i64(void) { int64_t v; need(8); memcpy(&v, buf + pos, 8); pos += 8; return v; }
static void rd(void *dst, size_t n) { need(n); memcpy(dst, buf + pos, n); pos += n; }

static void fail(const char *what, long rec, long i) {
    if (fails < 20) printf("FAIL %s: record %ld, element %ld\n", what, rec, i);
    fails++;
}

/* A u128 magnitude to the nearest double (ties to even), as Rust's `u128 as f64`: 63 leading bits with a sticky bit
 * below them, so the one rounding the conversion makes is the correct one. */
static double u128_to_double(k3q_i128 v) {
    if (!v.hi) return (double)v.lo;
    int bl = k3q_ubitlen(v), sh = bl - 63;
    k3q_i128 top = k3q_sar(v, (unsigned)sh);
    k3q_i128 back = k3q_shl(top, (unsigned)sh);
    uint64_t t = top.lo;
    if (!k3q_eq(back, v)) t |= 1;
    return ldexp((double)t, sh);
}

/* The af1_store observation: present iff the magnitude maximum is nonzero, amax · 2^g. */
static void check_store_obs(const char *what, long rec, k3q_i128 amax, int g) {
    uint8_t want_present = rd_u8();
    uint64_t want_bits = rd_u64();
    int present = !k3q_is_zero(amax);
    if (want_present != present) {
        fail(what, rec, -1);
        return;
    }
    if (!present) return;
    double d = u128_to_double(amax) * exp2((double)g);
    uint64_t b;
    memcpy(&b, &d, 8);
    if (b != want_bits) fail(what, rec, -2);
}

static void check_af1(const char *what, long rec, int32_t base, const int32_t *vals, int n) {
    int32_t wb = rd_i32();
    if (wb != base) fail(what, rec, -3);
    for (int j = 0; j < n; j++)
        if (rd_i32() != vals[j]) fail(what, rec, j);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: check_moe <moe_vectors.bin>\n");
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
        fprintf(stderr, "check_moe: read failed\n");
        return 2;
    }
    fclose(f);
    need(8);
    if (memcmp(buf, "K3QMO1\0\0", 8) != 0) {
        fprintf(stderr, "check_moe: bad magic\n");
        return 2;
    }
    pos = 8;
    long rec = 0, nr = 0, na = 0, nx = 0, nn = 0, nf = 0;
    int tables = 0;
    for (;;) {
        uint8_t tag = rd_u8();
        if (tag == 0) break;
        rec++;
        int err = 0;
        if (tag == 'T') {
            rd(sig, sizeof sig);
            tables = 1;
            continue;
        }
        if (!tables) {
            fprintf(stderr, "check_moe: a record before the table\n");
            return 2;
        }
        if (tag == 'R') {
            nr++;
            uint32_t n = rd_u32(), k = rd_u32();
            uint8_t renorm = rd_u8();
            int64_t *r = malloc(n * 8), *bias = malloc(n * 8), *w = malloc(k * 8), *dots = malloc(n * 8), *want_r = malloc(n * 8);
            int32_t *sel = malloc(k * 4), *grids = malloc(n * 4), *want_sel = malloc(k * 4);
            int64_t *want_w = malloc(k * 8);
            uint64_t clamp = 0;
            for (uint32_t i = 0; i < n; i++) {
                dots[i] = rd_i64();
                grids[i] = rd_i32();
                r[i] = k3q_router_score(dots[i], grids[i], sig, &clamp, &err);
            }
            rd(bias, n * 8);
            for (uint32_t i = 0; i < n; i++) {
                want_r[i] = rd_i64();
                if (want_r[i] != r[i]) fail("router score", rec, i);
            }
            for (uint32_t i = 0; i < k; i++) sel[i] = -1;
            for (uint32_t i = 0; i < n; i++) {
                int rank = k3q_router_rank(r, bias, (int)n, (int)i);
                if (rank < (int)k) sel[rank] = (int32_t)i;
            }
            for (uint32_t i = 0; i < k; i++) {
                want_sel[i] = (int32_t)rd_u32();
                if (want_sel[i] != sel[i]) fail("router selection", rec, i);
            }
            k3q_router_weights(r, sel, (int)k, renorm, w, &err);
            for (uint32_t i = 0; i < k; i++) {
                want_w[i] = rd_i64();
                if (want_w[i] != w[i]) fail("router weight", rec, i);
            }
            uint64_t want_clamp = rd_u64();
            if (want_clamp != clamp) fail("router lut_domain_clamp", rec, -1);
#ifdef K3Q_EMULATE
            {
                uint64_t ob[1] = {0};
                int errs[1];
                /* Poisoned first: a kernel that fails to write an output must not inherit the header pass's value. */
                for (uint32_t i = 0; i < n; i++) r[i] = INT64_MIN;
                for (uint32_t i = 0; i < k; i++) {
                    sel[i] = -7;
                    w[i] = INT64_MIN;
                }
                emu_router(dots, grids, bias, (int)n, (int)k, renorm, sig, r, sel, w, ob, errs);
                for (uint32_t i = 0; i < n; i++)
                    if (r[i] != want_r[i]) fail("router score (emulated K13)", rec, i);
                for (uint32_t i = 0; i < k; i++) {
                    if (sel[i] != want_sel[i]) fail("router selection (emulated K13)", rec, i);
                    if (w[i] != want_w[i]) fail("router weight (emulated K13)", rec, i);
                }
                if (ob[0] != want_clamp) fail("router lut_domain_clamp (emulated K13)", rec, -1);
                if (errs[0]) fail("router an asserted bound (emulated K13)", rec, -1);
            }
            /* K13M, the same router over G = 1, 2, 7, 64 blocks, outputs poisoned. */
            for (int gi = 0; gi < 4; gi++) {
                static const int RGS[4] = {1, 2, 7, 64};
                uint64_t ob[1] = {0xA5A5A5A5A5A5A5A5ull};
                int errs[1];
                for (uint32_t i = 0; i < n; i++) r[i] = INT64_MIN;
                for (uint32_t i = 0; i < k; i++) {
                    sel[i] = -7;
                    w[i] = INT64_MIN;
                }
                emu_router_multi(dots, grids, bias, (int)n, (int)k, renorm, sig, RGS[gi], r, sel, w, ob, errs);
                for (uint32_t i = 0; i < n; i++)
                    if (r[i] != want_r[i]) fail("router score (K13M)", rec, i);
                for (uint32_t i = 0; i < k; i++) {
                    if (sel[i] != want_sel[i]) fail("router selection (K13M)", rec, i);
                    if (w[i] != want_w[i]) fail("router weight (K13M)", rec, i);
                }
                if (ob[0] != want_clamp) fail("router lut_domain_clamp (K13M)", rec, -1);
                if (errs[0]) fail("router an asserted bound (K13M)", rec, -1);
            }
            /* K13MB at G = 1, 2, 7, 64: the record (vector 0) and its experts in reverse order (vector 1: the dots, the grids
             * and the bias reversed) in the same three launches, every argument at a stride with a poisoned gap; vector 1's
             * expected values are the header's own router (checked against the machine above). */
            {
                int ds = (int)n + 3, gs = (int)n + 5, bs = (int)n + 7, rs = (int)n + 2, ss = (int)k + 3, ws = (int)k + 4, os = 3, es = 2;
                int64_t *d2 = malloc((size_t)2 * ds * 8), *b2 = malloc((size_t)2 * bs * 8), *r2 = malloc((size_t)2 * rs * 8);
                int64_t *w2 = malloc((size_t)2 * ws * 8), *r1 = malloc((size_t)n * 8), *w1 = malloc((size_t)k * 8);
                int32_t *g2 = malloc((size_t)2 * gs * 4), *s2 = malloc((size_t)2 * ss * 4), *s1 = malloc((size_t)k * 4);
                uint64_t c1 = 0;
                int e1 = 0;
                for (int j = 0; j < 2 * ds; j++) d2[j] = 0x5a5a5a5aLL;
                for (int j = 0; j < 2 * gs; j++) g2[j] = 0x7fff;
                for (int j = 0; j < 2 * bs; j++) b2[j] = 0x5a5a5a5aLL;
                for (uint32_t i = 0; i < n; i++) {
                    d2[i] = dots[i];
                    g2[i] = grids[i];
                    b2[i] = bias[i];
                    d2[ds + i] = dots[n - 1 - i];
                    g2[gs + i] = grids[n - 1 - i];
                    b2[bs + i] = bias[n - 1 - i];
                }
                for (uint32_t i = 0; i < n; i++) r1[i] = k3q_router_score(d2[ds + i], g2[gs + i], sig, &c1, &e1);
                for (uint32_t i = 0; i < k; i++) s1[i] = -1;
                for (uint32_t i = 0; i < n; i++) {
                    int rank = k3q_router_rank(r1, b2 + bs, (int)n, (int)i);
                    if (rank < (int)k) s1[rank] = (int32_t)i;
                }
                k3q_router_weights(r1, s1, (int)k, renorm, w1, &e1);
                for (int gi = 0; gi < 4; gi++) {
                    static const int RGS[4] = {1, 2, 7, 64};
                    uint64_t ob[6] = {0, 0xA5A5A5A5A5A5A5A5ull, 0xA5A5A5A5A5A5A5A5ull, 0, 0xA5A5A5A5A5A5A5A5ull, 0xA5A5A5A5A5A5A5A5ull};
                    int errs2[4];
                    for (int j = 0; j < 2 * rs; j++) r2[j] = INT64_MIN;
                    for (int j = 0; j < 2 * ss; j++) s2[j] = -7;
                    for (int j = 0; j < 2 * ws; j++) w2[j] = INT64_MIN;
                    emu_router_multib(d2, ds, g2, gs, b2, bs, (int)n, (int)k, renorm, sig, RGS[gi], 2, r2, rs, s2, ss, w2, ws, ob, os, errs2, es);
                    for (uint32_t i = 0; i < n; i++) {
                        if (r2[i] != want_r[i]) fail("router score (K13MB, vector 0)", rec, i);
                        if (r2[rs + i] != r1[i]) fail("router score (K13MB, vector 1)", rec, i);
                    }
                    for (uint32_t i = 0; i < k; i++) {
                        if (s2[i] != want_sel[i] || w2[i] != want_w[i]) fail("router selection or weight (K13MB, vector 0)", rec, i);
                        if (s2[ss + i] != s1[i] || w2[ws + i] != w1[i]) fail("router selection or weight (K13MB, vector 1)", rec, i);
                    }
                    if (r2[n] != INT64_MIN || r2[rs + n] != INT64_MIN || s2[k] != -7 || s2[ss + k] != -7 || w2[k] != INT64_MIN || w2[ws + k] != INT64_MIN)
                        fail("router: a write past a vector (K13MB)", rec, -1);
                    if (ob[0] != want_clamp || ob[os] != c1) fail("router lut_domain_clamp (K13MB)", rec, -1);
                    if (errs2[0] || errs2[es] || e1) fail("router an asserted bound (K13MB)", rec, -1);
                }
                free(d2); free(b2); free(r2); free(w2); free(r1); free(w1); free(g2); free(s2); free(s1);
            }
#endif
            free(r); free(bias); free(w); free(sel); free(dots); free(grids); free(want_r); free(want_sel); free(want_w);
        } else if (tag == 'A' || tag == 'X') {
            uint32_t k = tag == 'A' ? rd_u32() : 2, dim = rd_u32();
            int64_t *w = malloc(k * 8);
            if (tag == 'A') {
                na++;
                rd(w, k * 8);
            } else {
                nx++;
                for (uint32_t i = 0; i < k; i++) w[i] = 1;
            }
            int32_t *bases = malloc(k * 4), *vals = malloc((size_t)k * dim * 4), *out = malloc((size_t)dim * 4);
            int *nz = malloc(k * sizeof(int));
            for (uint32_t i = 0; i < k; i++) {
                bases[i] = rd_i32();
                rd(vals + (size_t)i * dim, (size_t)dim * 4);
                nz[i] = 0;
                for (uint32_t j = 0; j < dim; j++) nz[i] |= vals[(size_t)i * dim + j] != 0;
            }
            int32_t gmin = 0, gtop = 0;
            int none;
            int32_t floor = k3q_agg_floor(bases, nz, (int)k, &gmin, &gtop, &none);
            uint64_t clamp = 0, sat = 0;
            k3q_i128 *acc = malloc((size_t)dim * sizeof(k3q_i128)), amax = {0, 0};
            for (uint32_t j = 0; j < dim; j++) acc[j] = k3q_agg_elem(w, vals, bases, (int)k, dim, j, floor, &clamp, &err);
            /* The aggregation: every output zero stores the zero vector on grid 0; otherwise on floor − 15. The
             * combination stores on the floor (0 when both are zero). */
            int g = tag == 'A' ? (none ? 0 : floor - 15) : floor;
            int32_t base = k3q_af1_store_i128(acc, (int)dim, g, out, &sat, &amax, &err);
            const char *kind = tag == 'A' ? "aggregate" : "combination";
            size_t mark = pos; /* the expected values, read twice: by the header pass and by the emulated pass */
            (void)mark;
            check_af1(kind, rec, base, out, (int)dim);
            if (rd_u64() != sat) fail(tag == 'A' ? "aggregate af1_store_sat" : "combination af1_store_sat", rec, -1);
            check_store_obs(tag == 'A' ? "aggregate af1_store" : "combination af1_store", rec, amax, g);
            if (rd_u64() != clamp) fail(tag == 'A' ? "aggregate agg_align_clamp" : "combination agg_align_clamp", rec, -1);
#ifdef K3Q_EMULATE
            /* variant 0: K14 / K15 (one block); variants 1-4: K14M / K15M over G = 1, 2, 7, 64 blocks */
            for (int var = 0; var < 5; var++) {
                static const int AGS[4] = {1, 2, 7, 64};
                static const char *EKA[5] = {"aggregate (emulated K14)", "aggregate (K14M G=1)", "aggregate (K14M G=2)",
                                             "aggregate (K14M G=7)", "aggregate (K14M G=64)"};
                static const char *EKX[5] = {"combination (emulated K15)", "combination (K15M G=1)", "combination (K15M G=2)",
                                             "combination (K15M G=7)", "combination (K15M G=64)"};
                size_t after = pos;
                pos = mark;
                uint64_t ob[9];
                int errs[1];
                memset(ob, 0xA5, sizeof ob);
                void *scratch = malloc((size_t)dim * sizeof(k3q_i128));
                int32_t *eout = malloc((size_t)dim * 4);
                for (uint32_t j = 0; j < dim; j++) eout[j] = INT32_MIN; /* poisoned, as above */
                if (var == 0)
                    emu_aggregate(w, vals, bases, (int)k, (int)dim, tag == 'X', scratch, eout, ob, errs);
                else
                    emu_aggregate_multi(w, vals, bases, (int)k, (int)dim, tag == 'X', AGS[var - 1], scratch, eout, ob, errs);
                k3q_i128 eam = {ob[2], ob[3]};
                const char *ek = tag == 'A' ? EKA[var] : EKX[var];
                check_af1(ek, rec, (int32_t)(uint32_t)ob[4], eout, (int)dim);
                if (rd_u64() != ob[1]) fail(ek, rec, -11);
                check_store_obs(ek, rec, eam, g);
                if (rd_u64() != ob[0]) fail(ek, rec, -12);
                if (tag == 'A') {
                    k3q_i128 peak = {0, 0};
                    for (uint32_t j = 0; j < dim; j++) {
                        k3q_i128 m = k3q_uabs(acc[j]);
                        if (k3q_ucmp(m, peak) > 0) peak = m;
                    }
                    if ((int)ob[7] != none || (!none && (ob[5] != (uint64_t)(gtop - gmin) || ob[6] != (uint64_t)k3q_ubitlen(peak))))
                        fail("aggregate histograms (emulated K14)", rec, -13);
                }
                if ((int32_t)(uint32_t)ob[8] != g) fail("the store grid word (emulated)", rec, -16);
                if (errs[0]) fail("an asserted bound (emulated)", rec, -14);
                free(scratch);
                free(eout);
                if (pos != after) fail("the emulated pass read a different length", rec, -15);
                pos = after;
            }
            /* K14MB / K15MB at G = 1, 2, 7, 64: the record (vector 0) and its mirror (vector 1: the entries in reverse order,
             * each entry's elements reversed, the weights and the bases with them) in the three launches, every argument at
             * a stride with a poisoned gap. The sum over the entries is exact and order-free and every observation is a
             * sum or a maximum, so the mirror's values are the header's (above) reversed and its observations the same. */
            for (int gi = 0; gi < 4; gi++) {
                static const int BGS[4] = {1, 2, 7, 64};
                int kk = tag == 'A' ? (int)k : 2, ws = kk + 1, vs = kk * (int)dim + 5, bs = kk + 2, as = (int)dim + 1, outs = (int)dim + 3, os = 11, es = 2;
                int64_t *w2 = malloc((size_t)2 * ws * 8);
                int32_t *v2 = malloc((size_t)2 * vs * 4), *b2 = malloc((size_t)2 * bs * 4), *o2 = malloc((size_t)2 * outs * 4);
                void *acc2 = malloc((size_t)2 * as * sizeof(k3q_i128));
                uint64_t ob2[22];
                int er2[4] = {7, 7, 7, 7};
                memset(ob2, 0xA5, sizeof ob2);
                for (int j = 0; j < 2 * ws; j++) w2[j] = 0x5a5a;
                for (int j = 0; j < 2 * vs; j++) v2[j] = 0x7fff;
                for (int j = 0; j < 2 * bs; j++) b2[j] = 0x7fff;
                for (int j = 0; j < 2 * outs; j++) o2[j] = INT32_MIN;
                for (int i = 0; i < kk; i++) {
                    w2[i] = w[i];
                    w2[ws + i] = w[kk - 1 - i];
                    b2[i] = bases[i];
                    b2[bs + i] = bases[kk - 1 - i];
                    for (uint32_t j = 0; j < dim; j++) {
                        v2[(size_t)i * dim + j] = vals[(size_t)i * dim + j];
                        v2[vs + (size_t)i * dim + j] = vals[(size_t)(kk - 1 - i) * dim + (dim - 1 - j)];
                    }
                }
                emu_aggregate_multib(w2, ws, v2, vs, b2, bs, (int)k, (int)dim, tag == 'X', BGS[gi], 2, acc2, as, o2, outs, ob2, os, er2, es);
                const char *bk = tag == 'A' ? "aggregate (K14MB)" : "combination (K15MB)";
                for (uint32_t j = 0; j < dim; j++) {
                    if (o2[j] != out[j]) fail(bk, rec, j);
                    if (o2[outs + j] != out[dim - 1 - j]) fail(bk, rec, j);
                }
                if (o2[dim] != INT32_MIN || o2[outs + dim] != INT32_MIN) fail(bk, rec, -21);
                for (int v = 0; v < 2; v++) {
                    const uint64_t *o = ob2 + v * os;
                    k3q_i128 eam = {o[2], o[3]};
                    if ((int32_t)(uint32_t)o[4] != base || o[1] != sat || o[0] != clamp || k3q_ucmp(eam, amax) != 0 || (int32_t)(uint32_t)o[8] != g)
                        fail(bk, rec, -22 - v);
                    if (tag == 'A' && (int)o[7] != none) fail(bk, rec, -24);
                }
                if (er2[0] || er2[2] || er2[1] != 7 || er2[3] != 7) fail(bk, rec, -25);
                free(w2); free(v2); free(b2); free(o2); free(acc2);
            }
#endif
            if (tag == 'A') {
                uint8_t sp = rd_u8();
                uint32_t spv = rd_u32();
                uint8_t bp = rd_u8();
                uint32_t bpv = rd_u32();
                k3q_i128 peak = {0, 0};
                for (uint32_t j = 0; j < dim; j++) {
                    k3q_i128 m = k3q_uabs(acc[j]);
                    if (k3q_ucmp(m, peak) > 0) peak = m;
                }
                if (sp != !none || bp != !none) fail("aggregate histogram presence", rec, -1);
                if (!none && spv != (uint32_t)(gtop - gmin)) fail("aggregate spread", rec, -1);
                if (!none && bpv != (uint32_t)k3q_ubitlen(peak)) fail("aggregate accumulator bits", rec, -1);
            }
            free(w); free(bases); free(vals); free(out); free(nz); free(acc);
        } else if (tag == 'N') {
            nn++;
            uint32_t n = rd_u32();
            int32_t base = rd_i32(), e_w = rd_i32(), out_grid = rd_i32(), emin = rd_i32();
            uint64_t den = rd_u64();
            int32_t *vals = malloc(n * 4), *want = malloc(n * 4), *out = malloc(n * 4);
            int16_t *w = malloc(n * 2);
            int64_t *scratch = malloc(n * 8);
            rd(vals, n * 4);
            rd(w, n * 2);
            rd(want, n * 4);
            uint64_t want_floor = rd_u64();
            uint32_t want_bits = rd_u32();
            uint64_t want_sat = rd_u64();
            uint8_t want_present = rd_u8();
            uint64_t want_amax_bits = rd_u64();
            /* passes 2-5: KNM, the same norm over G = 1, 2, 7, 64 blocks (K17's input mode) */
            static const int NGS[4] = {1, 2, 7, 64};
            (void)NGS; /* unused in the header-only build */
            for (int pass = 0; pass < 6; pass++) {
                uint64_t floor_n, sat;
                k3q_i128 v;
                int64_t amax;
                int observed;
                static const char *WHO[6] = {"header", "emulated K17", "KNM G=1", "KNM G=2", "KNM G=7", "KNM G=64"};
                const char *who = WHO[pass];
                for (uint32_t j = 0; j < n; j++) out[j] = INT32_MIN;
                if (pass == 0) {
                    k3q_norm_obs o;
                    int floored;
                    k3q_rmsnorm_af1(vals, (int)n, base, w, e_w, out_grid, emin, den, scratch, out, &o, &floored, &err);
                    floor_n = (uint64_t)floored;
                    v = o.v;
                    sat = o.rms_out_sat;
                    amax = o.amax_q;
                    observed = o.amax_observed;
                } else {
#ifdef K3Q_EMULATE
                    uint64_t ob[8];
                    int errs[1];
                    memset(ob, 0xA5, sizeof ob);
                    if (pass == 1)
                        emu_rmsnorm_af1(vals, &base, (int)n, w, e_w, out_grid, emin, den, scratch, out, ob, errs);
                    else
                        emu_norm_multi(NULL, vals, &base, 0, (int)n, w, e_w, out_grid, emin, den, NULL, NGS[pass - 2], out, NULL, ob, errs);
                    floor_n = ob[0];
                    v.lo = ob[1];
                    v.hi = ob[2];
                    sat = ob[3];
                    amax = (int64_t)ob[4];
                    observed = ob[5] != 0;
                    if (errs[0]) err = 1;
#else
                    break;
#endif
                }
                char what[64];
                for (uint32_t j = 0; j < n; j++)
                    if (out[j] != want[j]) { snprintf(what, sizeof what, "latent norm value (%s)", who); fail(what, rec, j); }
                if (floor_n != want_floor) { snprintf(what, sizeof what, "latent norm rms_eps_floor (%s)", who); fail(what, rec, -1); }
                if ((uint32_t)k3q_ubitlen(v) != want_bits) { snprintf(what, sizeof what, "latent norm isqrt bits (%s)", who); fail(what, rec, -1); }
                if ((observed ? sat : 0) != want_sat) { snprintf(what, sizeof what, "latent norm rms_out sat (%s)", who); fail(what, rec, -1); }
                if (want_present != (uint8_t)observed) { snprintf(what, sizeof what, "latent norm amax present (%s)", who); fail(what, rec, -1); }
                else if (observed) {
                    double d = (double)(uint64_t)amax * exp2((double)out_grid);
                    uint64_t b;
                    memcpy(&b, &d, 8);
                    if (b != want_amax_bits) { snprintf(what, sizeof what, "latent norm amax (%s)", who); fail(what, rec, -2); }
                }
            }
#ifdef K3Q_EMULATE
            /* KNMB at G = 1, 2, 7, 64: the record (vector 0) and a second norm (vector 1: the values and the weight reversed,
             * on the base below) in the three launches, every argument at a stride with a poisoned gap; each vector's
             * expected values and observations are the header's own norm (checked against the machine above). */
            {
                int vs = (int)n + 3, bs = 2, wsr = (int)n + 5, os = (int)n + 7, obss = 10, es = 2;
                int32_t *v2 = malloc((size_t)2 * vs * 4), *o2 = malloc((size_t)2 * os * 4), *ex = malloc((size_t)2 * n * 4);
                int16_t *w2 = malloc((size_t)2 * wsr * 2);
                int32_t b2[4] = {base, 0x7fff, base - 1, 0x7fff};
                k3q_norm_obs eo[2];
                int efl[2];
                for (int j = 0; j < 2 * vs; j++) v2[j] = 0x7fff;
                for (int j = 0; j < 2 * wsr; j++) w2[j] = 0x7fff;
                for (uint32_t j = 0; j < n; j++) {
                    v2[j] = vals[j];
                    v2[vs + j] = vals[n - 1 - j];
                    w2[j] = w[j];
                    w2[wsr + j] = w[n - 1 - j];
                }
                for (int v = 0; v < 2; v++)
                    k3q_rmsnorm_af1(v2 + (size_t)v * vs, (int)n, b2[2 * v], w2 + (size_t)v * wsr, e_w, out_grid, emin, den, scratch, ex + (size_t)v * n,
                                    &eo[v], &efl[v], &err);
                for (int gi = 0; gi < 4; gi++) {
                    static const int BGS[4] = {1, 2, 7, 64};
                    uint64_t ob2[20];
                    int er2[4] = {7, 7, 7, 7};
                    memset(ob2, 0xA5, sizeof ob2);
                    for (int j = 0; j < 2 * os; j++) o2[j] = INT32_MIN;
                    emu_norm_af1_multib(v2, vs, b2, bs, (int)n, w2, wsr, e_w, out_grid, emin, den, BGS[gi], 2, o2, os, ob2, obss, er2, es);
                    for (int v = 0; v < 2; v++) {
                        const uint64_t *o = ob2 + v * obss;
                        for (uint32_t j = 0; j < n; j++)
                            if (o2[(size_t)v * os + j] != ex[(size_t)v * n + j]) fail("latent norm value (KNMB)", rec, j);
                        if (o2[(size_t)v * os + n] != INT32_MIN) fail("latent norm: a write past a vector (KNMB)", rec, -1);
                        k3q_i128 vv = {o[1], o[2]};
                        if (o[0] != (uint64_t)efl[v] || k3q_ucmp(vv, eo[v].v) != 0 || (o[5] != 0) != (eo[v].amax_observed != 0)
                            || (eo[v].amax_observed && (o[3] != eo[v].rms_out_sat || (int64_t)o[4] != eo[v].amax_q)))
                            fail("latent norm observations (KNMB)", rec, -3 - v);
                    }
                    if (er2[0] || er2[2] || er2[1] != 7 || er2[3] != 7) fail("latent norm: a flag (KNMB)", rec, -5);
                }
                free(v2); free(o2); free(ex); free(w2);
            }
#endif
            free(vals); free(want); free(out); free(w); free(scratch);
        } else if (tag == 'F') {
            nf++;
            uint32_t n = rd_u32();
            int32_t base = rd_i32();
            int32_t *vals = malloc(n * 4), *want = malloc(n * 4), *ahat = malloc(n * 4);
            int16_t *wse = malloc(n / 32 * 2), *se = malloc(n / 32 * 2);
            rd(vals, n * 4);
            rd(want, n * 4);
            rd(wse, n / 32 * 2);
            uint64_t want_clamp = rd_u64();
            for (int pass = 0; pass < 3; pass++) {
                uint64_t clamp = 0;
                const char *who = pass == 0 ? "header" : pass == 1 ? "emulated K16" : "emulated K16B, vector 0";
                for (uint32_t j = 0; j < n; j++) ahat[j] = INT32_MIN;
                for (uint32_t b = 0; b < n / 32; b++) se[b] = INT16_MIN;
                if (pass == 0) {
                    k3q_af1_to_mxfp8(vals, (int)n, base, ahat, se, &clamp);
                } else if (pass == 1) {
#ifdef K3Q_EMULATE
                    uint64_t ob[3] = {0, 0, 0};
                    emu_af1_to_mxfp8(vals, &base, (int)n, 3, ahat, se, ob);
                    clamp = ob[0] + ob[1] + ob[2];
#else
                    break;
#endif
                } else {
#ifdef K3Q_EMULATE
                    /* Vector 0 the record, vector 1 its blocks reversed on the base below; every argument at a stride with a
                     * poisoned gap, three blocks a vector. Vector 0 is checked below as the other passes are; vector 1 here. */
                    enum { G = 3 };
                    int nb32 = (int)n / 32, vs = (int)n + 32, as = (int)n + 64, ss = nb32 + 3, os = G + 2;
                    int32_t b2[4] = {base, 0x7fff, base - 1, 0x7fff};
                    int32_t *vv = malloc((size_t)2 * vs * 4), *aa = malloc((size_t)2 * as * 4), *w1 = malloc((size_t)n * 4), *v1 = malloc((size_t)n * 4);
                    int16_t *sse = malloc((size_t)2 * ss * 2), *ws1 = malloc((size_t)(nb32 + 1) * 2);
                    uint64_t *ob = calloc((size_t)2 * os, 8), clamp1 = 0, clamp1w = 0;
                    for (int j = 0; j < 2 * vs; j++) vv[j] = 0x7fffffff;
                    for (int j = 0; j < 2 * as; j++) aa[j] = INT32_MIN;
                    for (int j = 0; j < 2 * ss; j++) sse[j] = INT16_MIN;
                    for (int b = 0; b < nb32; b++)
                        for (int i = 0; i < 32; i++) v1[32 * b + i] = vals[32 * (nb32 - 1 - b) + i];
                    for (uint32_t j = 0; j < n; j++) {
                        vv[j] = vals[j];
                        vv[vs + j] = v1[j];
                    }
                    k3q_af1_to_mxfp8(v1, (int)n, base - 1, w1, ws1, &clamp1w);
                    emu_af1_to_mxfp8_batch(vv, vs, b2, 2, (int)n, 2, G, aa, as, sse, ss, ob, os);
                    for (int b = 0; b < G; b++) {
                        clamp += ob[b];
                        clamp1 += ob[os + b];
                    }
                    for (uint32_t j = 0; j < n; j++) {
                        ahat[j] = aa[j];
                        if (aa[as + j] != w1[j]) fail("mxfp8 ahat (emulated K16B, vector 1)", rec, j);
                    }
                    for (int b = 0; b < nb32; b++) {
                        se[b] = sse[b];
                        if (sse[ss + b] != ws1[b]) fail("mxfp8 scale (emulated K16B, vector 1)", rec, b);
                    }
                    if (aa[n] != INT32_MIN || aa[as + n] != INT32_MIN || sse[nb32] != INT16_MIN || sse[ss + nb32] != INT16_MIN)
                        fail("mxfp8: a write past a vector (emulated K16B)", rec, -1);
                    if (clamp1 != clamp1w) fail("mxfp8 e4m3_clamp (emulated K16B, vector 1)", rec, -1);
                    free(vv); free(aa); free(w1); free(v1); free(sse); free(ws1); free(ob);
#else
                    break;
#endif
                }
                char what[64];
                for (uint32_t j = 0; j < n; j++)
                    if (ahat[j] != want[j]) { snprintf(what, sizeof what, "mxfp8 ahat (%s)", who); fail(what, rec, j); }
                for (uint32_t b = 0; b < n / 32; b++)
                    if (se[b] != wse[b]) { snprintf(what, sizeof what, "mxfp8 scale (%s)", who); fail(what, rec, b); }
                if (clamp != want_clamp) { snprintf(what, sizeof what, "mxfp8 e4m3_clamp (%s)", who); fail(what, rec, -1); }
            }
            free(vals); free(want); free(ahat); free(wse); free(se);
        } else {
            fprintf(stderr, "check_moe: unknown tag %d at %zu\n", tag, pos - 1);
            return 2;
        }
        if (err) fail("an asserted bound (err)", rec, -1);
    }
    printf("N: %ld latent norms\nF: %ld MXFP8 conversions\n", nn, nf);
    printf("R: %ld routers\nA: %ld aggregations\nX: %ld combinations%s\n", nr, na, nx,
#ifdef K3Q_EMULATE
           " (the header and the emulated kernels)"
#else
           " (the header)"
#endif
    );
    printf("MOE_FAILS: %ld\n", fails);
    return fails ? 1 : 0;
}
