/* check_mix.c: the header's AttnRes mix and residual add against the Rust machine, on the vectors
 * tests/exact.rs writes from the machine's own Model::mix and Model::add_af1_into_p / af1_to_p.
 *
 *   check_mix <mix_vectors.bin>    prints a line per record kind and "MIX_FAILS: F"; exit 0 only if F = 0
 *
 * The file: "K3QMX1\0\0", then records, each a tag byte (0 ends the file):
 *   'T'  the L_exp table: 65,536 u16, indexed by the u16 pattern of the i16 argument
 *   'M'  nent u32, n u32, e_w i32, den u64, the entries (nent × n i64, entry-major: the snapshots, then p), w (n i16);
 *        expected: out (n i64), p_grid_sat u64, lut_domain_clamp u64
 *   'P'  n u32, zero_first u8, a's base i32, p (n i64), a (n i32); expected: p (n i64), p_grid_sat u64, the attnres_p
 *        observation (present u8 + f64 bits: |max p| · 2^P)
 *
 * With -DK3Q_EMULATE each record also goes through its kernel run on the CPU (emu_kernels.cpp): K11 for 'M', K12 over
 * three blocks for 'P', and K12B for 'P': the record (vector 0) and its reverse on the base below (vector 1) as two
 * vectors of ONE launch, each argument at a stride with a poisoned gap; vector 1's expected values are the header's own
 * add (checked against the machine in the first pass). */
#include "k3q_exact.h"

#ifdef K3Q_EMULATE
void emu_mix_multib(const int64_t *entries, int ens, int nent, int n, const int16_t *w, int wsr, int e_w, uint64_t den,
                    const uint16_t *exp_t, int G, int vecs, int64_t *out, int outs, uint64_t *obs, int os, int *errs, int es);
void emu_mix_multi(const int64_t *entries, int nent, int n, const int16_t *w, int e_w, uint64_t den, const uint16_t *exp_t,
                   int G, int64_t *out, uint64_t *obs, int *errs);
void emu_mix(const int64_t *entries, int nent, int n, const int16_t *w, int e_w, uint64_t den, const uint16_t *exp_t,
             int64_t *out, uint64_t *obs, int *errs);
void emu_add_af1_p(int64_t *p, const int32_t *a, const int32_t *a_base, int n, int zero_first, unsigned grid, uint64_t *obs,
                   int *errs);
void emu_add_af1_p_batch(int64_t *p, int ps, const int32_t *a, int as, const int32_t *a_base, int bs, int n, int zero_first,
                         int vecs, int G, uint64_t *obs, int os, int *errs, int es);
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *buf;
static size_t len, pos;
static long fails;
static uint16_t exp_t[65536];

static void need(size_t n) {
    if (pos + n > len) {
        fprintf(stderr, "check_mix: truncated vectors at %zu\n", pos);
        exit(2);
    }
}
static uint8_t rd_u8(void) { need(1); return buf[pos++]; }
static uint32_t rd_u32(void) { uint32_t v; need(4); memcpy(&v, buf + pos, 4); pos += 4; return v; }
static int32_t rd_i32(void) { int32_t v; need(4); memcpy(&v, buf + pos, 4); pos += 4; return v; }
static uint64_t rd_u64(void) { uint64_t v; need(8); memcpy(&v, buf + pos, 8); pos += 8; return v; }
static void rd(void *dst, size_t n) { need(n); memcpy(dst, buf + pos, n); pos += n; }

static void fail(const char *what, long rec, long i) {
    if (fails < 20) printf("FAIL %s: record %ld, element %ld\n", what, rec, i);
    fails++;
}

/* One mix by the header in sequence: the scores, the numerators, each output. */
static void mix_ref(const int64_t *ent, int nent, int n, const int16_t *w, int e_w, uint64_t den, int64_t *out, uint64_t *sat,
                    uint64_t *clamp, int *err) {
    int64_t scores[K3Q_MIX_MAX];
    uint16_t ehat[K3Q_MIX_MAX];
    for (int i = 0; i < nent; i++) {
        k3q_i128 ss = {0, 0}, dot = {0, 0};
        k3q_mix_parts(ent + (size_t)i * n, w, 0, n, 1, &ss, &dot);
        scores[i] = k3q_mix_score(ss, dot, n, K3Q_P_GRID, e_w, den, err);
    }
    int64_t d = k3q_softmax_num(scores, nent, -10, exp_t, ehat, clamp, err);
    for (int j = 0; j < n; j++) out[j] = k3q_mix_out(ehat, ent, nent, n, j, d, sat, err);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: check_mix <mix_vectors.bin>\n");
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
        fprintf(stderr, "check_mix: read failed\n");
        return 2;
    }
    fclose(f);
    need(8);
    if (memcmp(buf, "K3QMX1\0\0", 8) != 0) {
        fprintf(stderr, "check_mix: bad magic\n");
        return 2;
    }
    pos = 8;
    long rec = 0, nm = 0, np = 0;
    int tables = 0;
    for (;;) {
        uint8_t tag = rd_u8();
        if (tag == 0) break;
        rec++;
        if (tag == 'T') {
            rd(exp_t, sizeof exp_t);
            tables = 1;
            continue;
        }
        if (!tables) {
            fprintf(stderr, "check_mix: a record before the table\n");
            return 2;
        }
        if (tag == 'M') {
            nm++;
            uint32_t nent = rd_u32(), n = rd_u32();
            int32_t e_w = rd_i32();
            uint64_t den = rd_u64();
            int64_t *ent = malloc((size_t)nent * n * 8), *want = malloc((size_t)n * 8), *got = malloc((size_t)n * 8);
            int16_t *w = malloc((size_t)n * 2);
            rd(ent, (size_t)nent * n * 8);
            rd(w, (size_t)n * 2);
            rd(want, (size_t)n * 8);
            uint64_t want_sat = rd_u64(), want_clamp = rd_u64();
            /* passes 2-5: K11M, the same mix over G = 1, 2, 7, 64 blocks */
            static const int MGS[4] = {1, 2, 7, 64};
            (void)MGS; /* unused in the header-only build */
            for (int pass = 0; pass < 6; pass++) {
                uint64_t sat = 0, clamp = 0;
                int err = 0;
                static const char *WHO[6] = {"header", "emulated K11", "K11M G=1", "K11M G=2", "K11M G=7", "K11M G=64"};
                const char *who = WHO[pass];
                if (pass == 0) {
                    mix_ref(ent, (int)nent, (int)n, w, e_w, den, got, &sat, &clamp, &err);
                } else {
#ifdef K3Q_EMULATE
                    uint64_t ob[2] = {0xDEADBEEFull, 0xDEADBEEFull};
                    int errs[1];
                    for (uint32_t j = 0; j < n; j++) got[j] = INT64_MIN; /* poisoned: no output inherited from the header pass */
                    if (pass == 1)
                        emu_mix(ent, (int)nent, (int)n, w, e_w, den, exp_t, got, ob, errs);
                    else
                        emu_mix_multi(ent, (int)nent, (int)n, w, e_w, den, exp_t, MGS[pass - 2], got, ob, errs);
                    sat = ob[0];
                    clamp = ob[1];
                    err = errs[0];
#else
                    break;
#endif
                }
                char what[64];
                for (uint32_t j = 0; j < n; j++)
                    if (got[j] != want[j]) { snprintf(what, sizeof what, "mix value (%s)", who); fail(what, rec, j); }
                if (sat != want_sat) { snprintf(what, sizeof what, "mix p_grid_sat (%s)", who); fail(what, rec, -1); }
                if (clamp != want_clamp) { snprintf(what, sizeof what, "mix lut_domain_clamp (%s)", who); fail(what, rec, -1); }
                if (err) { snprintf(what, sizeof what, "mix an asserted bound (%s)", who); fail(what, rec, -1); }
            }
#ifdef K3Q_EMULATE
            /* K11MB at G = 1, 2, 7, 64: the record (vector 0) and its mirror (vector 1: each entry's elements reversed, the
             * weight with them) in the three launches, every argument at a stride with a poisoned gap. The scores are sums
             * over the elements, so the mirror's mix is the record's reversed, with the same observations. */
            for (int gi = 0; gi < 4; gi++) {
                static const int BGS[4] = {1, 2, 7, 64};
                int ens = (int)(nent * n) + 3, wsr = (int)n + 5, outs = (int)n + 7, os = 4, es = 2;
                int64_t *e2 = malloc((size_t)2 * ens * 8), *o2 = malloc((size_t)2 * outs * 8);
                int16_t *w2 = malloc((size_t)2 * wsr * 2);
                uint64_t ob2[8];
                int er2[4] = {7, 7, 7, 7};
                for (int j = 0; j < 2 * ens; j++) e2[j] = 0x5a5a5a;
                for (int j = 0; j < 2 * wsr; j++) w2[j] = 0x7fff;
                for (int j = 0; j < 2 * outs; j++) o2[j] = INT64_MIN;
                for (int j = 0; j < 8; j++) ob2[j] = 0xDEADBEEFull;
                for (uint32_t i = 0; i < nent; i++)
                    for (uint32_t j = 0; j < n; j++) {
                        e2[(size_t)i * n + j] = ent[(size_t)i * n + j];
                        e2[ens + (size_t)i * n + j] = ent[(size_t)i * n + (n - 1 - j)];
                    }
                for (uint32_t j = 0; j < n; j++) {
                    w2[j] = w[j];
                    w2[wsr + j] = w[n - 1 - j];
                }
                emu_mix_multib(e2, ens, (int)nent, (int)n, w2, wsr, e_w, den, exp_t, BGS[gi], 2, o2, outs, ob2, os, er2, es);
                for (uint32_t j = 0; j < n; j++) {
                    if (o2[j] != want[j]) fail("mix value (K11MB, vector 0)", rec, j);
                    if (o2[outs + j] != want[n - 1 - j]) fail("mix value (K11MB, vector 1, the mirror)", rec, j);
                }
                if (o2[n] != INT64_MIN || o2[outs + n] != INT64_MIN) fail("mix: a write past a vector (K11MB)", rec, -1);
                if (ob2[0] != want_sat || ob2[1] != want_clamp || ob2[os] != want_sat || ob2[os + 1] != want_clamp) fail("mix observations (K11MB)", rec, -1);
                if (er2[0] || er2[2] || er2[1] != 7 || er2[3] != 7) fail("mix: a flag (K11MB)", rec, -1);
                free(e2); free(o2); free(w2);
            }
#endif
            free(ent); free(want); free(got); free(w);
        } else if (tag == 'P') {
            np++;
            uint32_t n = rd_u32();
            uint8_t zero_first = rd_u8();
            int32_t ea = rd_i32();
            int64_t *p0 = malloc((size_t)n * 8), *want = malloc((size_t)n * 8), *got = malloc((size_t)n * 8);
            int32_t *a = malloc((size_t)n * 4);
            rd(p0, (size_t)n * 8);
            rd(a, (size_t)n * 4);
            rd(want, (size_t)n * 8);
            uint64_t want_sat = rd_u64();
            uint8_t want_present = rd_u8();
            uint64_t want_bits = rd_u64();
            for (int pass = 0; pass < 3; pass++) {
                uint64_t sat = 0;
                int64_t amax = 0;
                int err = 0;
                const char *who = pass == 0 ? "header" : pass == 1 ? "emulated K12" : "emulated K12B, vector 0";
                memcpy(got, p0, (size_t)n * 8);
                if (pass == 0) {
                    for (uint32_t j = 0; j < n; j++) {
                        got[j] = k3q_add_af1_p(zero_first ? 0 : got[j], a[j], ea, &sat, &err);
                        int64_t m = got[j] < 0 ? -got[j] : got[j];
                        if (m > amax) amax = m;
                    }
                } else if (pass == 1) {
#ifdef K3Q_EMULATE
                    uint64_t ob[6] = {0, 0, 0, 0, 0, 0};
                    int errs[1];
                    emu_add_af1_p(got, a, &ea, (int)n, zero_first, 3, ob, errs);
                    for (int b = 0; b < 3; b++) {
                        sat += ob[2 * b];
                        if ((int64_t)ob[2 * b + 1] > amax) amax = (int64_t)ob[2 * b + 1];
                    }
                    err = errs[0];
#else
                    break;
#endif
                } else {
#ifdef K3Q_EMULATE
                    /* Vector 0 the record, vector 1 its reverse on the base below; p, a, the bases, the observations and
                     * the flags each at a stride with a poisoned gap, three blocks a vector. Vector 0 is checked below as
                     * the other passes are; vector 1 here, against the header's add. */
                    enum { G = 3 };
                    int ps = (int)n + 3, as = (int)n + 5, os = 2 * G + 4, es = 2;
                    int32_t ea1 = ea - 1;
                    int64_t *pp = malloc((size_t)2 * ps * 8), *w1 = malloc((size_t)n * 8);
                    int32_t *aa = malloc((size_t)2 * as * 4);
                    uint64_t *ob = calloc((size_t)2 * os, 8);
                    int32_t bb[4] = {ea, 0x7fffffff, ea1, 0x7fffffff};
                    int er[4] = {7, 7, 7, 7};
                    for (int j = 0; j < 2 * ps; j++) pp[j] = 0x5a5a5a5a5a5aLL;
                    for (int j = 0; j < 2 * as; j++) aa[j] = 0x7fffffff;
                    uint64_t sat1w = 0;
                    int64_t amax1w = 0;
                    int err1w = 0;
                    for (uint32_t j = 0; j < n; j++) {
                        pp[j] = p0[j];
                        pp[ps + j] = p0[n - 1 - j];
                        aa[j] = a[j];
                        aa[as + j] = a[n - 1 - j];
                        w1[j] = k3q_add_af1_p(zero_first ? 0 : p0[n - 1 - j], a[n - 1 - j], ea1, &sat1w, &err1w);
                        int64_t m = w1[j] < 0 ? -w1[j] : w1[j];
                        if (m > amax1w) amax1w = m;
                    }
                    emu_add_af1_p_batch(pp, ps, aa, as, bb, 2, (int)n, zero_first, 2, G, ob, os, er, es);
                    uint64_t sat1 = 0;
                    int64_t amax1 = 0;
                    for (int b = 0; b < G; b++) {
                        sat += ob[2 * b];
                        if ((int64_t)ob[2 * b + 1] > amax) amax = (int64_t)ob[2 * b + 1];
                        sat1 += ob[os + 2 * b];
                        if ((int64_t)ob[os + 2 * b + 1] > amax1) amax1 = (int64_t)ob[os + 2 * b + 1];
                    }
                    for (uint32_t j = 0; j < n; j++) {
                        got[j] = pp[j];
                        if (pp[ps + j] != w1[j]) fail("residual value (emulated K12B, vector 1)", rec, j);
                    }
                    if (pp[n] != 0x5a5a5a5a5a5aLL || pp[ps + n] != 0x5a5a5a5a5a5aLL) fail("residual: a write past a vector (emulated K12B)", rec, -1);
                    if (sat1 != sat1w || amax1 != amax1w) fail("residual observations (emulated K12B, vector 1)", rec, -1);
                    if (err1w || er[2] || er[1] != 7 || er[3] != 7) fail("residual: a flag (emulated K12B, vector 1, or past a vector)", rec, -1);
                    err = er[0];
                    free(pp); free(aa); free(ob); free(w1);
#else
                    break;
#endif
                }
                char what[64];
                for (uint32_t j = 0; j < n; j++)
                    if (got[j] != want[j]) { snprintf(what, sizeof what, "residual value (%s)", who); fail(what, rec, j); }
                if (sat != want_sat) { snprintf(what, sizeof what, "residual p_grid_sat (%s)", who); fail(what, rec, -1); }
                double obs = (double)(uint64_t)amax * exp2((double)K3Q_P_GRID);
                uint64_t ob_bits;
                memcpy(&ob_bits, &obs, 8);
                if (!want_present || ob_bits != want_bits) { snprintf(what, sizeof what, "residual attnres_p (%s)", who); fail(what, rec, -2); }
                if (err) { snprintf(what, sizeof what, "residual an asserted bound (%s)", who); fail(what, rec, -1); }
            }
            free(p0); free(want); free(got); free(a);
        } else {
            fprintf(stderr, "check_mix: unknown tag %d at %zu\n", tag, pos - 1);
            return 2;
        }
    }
    printf("M: %ld mixes\nP: %ld residual adds%s\n", nm, np,
#ifdef K3Q_EMULATE
           " (the header and the emulated kernels)"
#else
           " (the header)"
#endif
    );
    printf("MIX_FAILS: %ld\n", fails);
    return fails ? 1 : 0;
}
