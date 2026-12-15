/* check_kprep.c: the header's KDA prep against the Rust machine, on the vectors tests/exact.rs writes from
 * the machine's own ops::conv4_silu_exact, ops::conv4_silu, ops::l2norm_q015_exact (+ the q scale's fx::mulh_rne),
 * ops::kda_z9, ops::kda_alpha and ops::kda_beta.
 *
 *   check_kprep <kprep_vectors.bin>    prints a line per record kind and "KPREP_FAILS: F"; exit 0 only if F = 0
 *
 * The file: "K3QKP1\0\0", then records, each a tag byte (0 ends the file):
 *   'T'  the tables: σ (u16), expg (u16), sp (i16), exp (u16), 65,536 entries each, indexed by the u16 pattern
 *   'C'  d u32, exact u8, e[4] i32, e_w i32, vals (4·d i32, entry-major), taps (4·d i16, channel-major); expected:
 *        exact: grid i32, d × (lo u64, hi u64), lut_domain_clamp u64;
 *        store: d × i32, kda_v saturations u64, lut_domain_clamp u64, conv_preact_q69 and kda_v_preclamp observations
 *        (present u8 + f64 bits each)
 *   'L'  n u32, g i32, scale i64 (0: none), x (n × (lo u64, hi u64)); expected: out (n i16), l2norm_round_sat u64, the
 *        observations l2norm_sh, l2norm_neg_g2, l2norm_zero_head (present u8 + f64 bits each)
 *   'Z'  heads u32, dk u32, branch_a u8, e_dt i32, (dot i64, grid i32) × heads·dk, dt (heads·dk i16), exp_a (heads i16);
 *        expected: z9 (heads·dk i16), alpha (heads·dk u16), lut_domain_clamp u64
 *   'B'  heads u32, (dot i64, grid i32) × heads; expected: beta (heads u16), lut_domain_clamp u64
 *   'K'  one whole layer for kernel K9: heads u32, dk u32, ring u32, branch_a u8, e_dt i32, e_w (3 × i32), q_scale i64,
 *        the current projections (3 × d i32, q k v), their bases (3 i32), the windows (3 proj × 3 positions oldest first
 *        × d i32), their bases (3 × 3 i32), the taps (3 × 4·d i16), the f_b rows ((i64, i32) × d), dt (d i16), exp_a
 *        (heads i16), the b rows ((i64, i32) × heads), the gate's AF1 (d i32 + base i32); expected: alpha (d u16), beta
 *        (heads u16), qn, kn (d i16 each), v (d i32), gate (d u16), the counters lut_domain_clamp, kda_v, l2norm_round_sat,
 *        af1_q69 (u64 each), the observations conv_preact_q69, kda_v_preclamp, l2norm_sh, l2norm_neg_g2,
 *        l2norm_zero_head, af1_q69_preclamp, kda_v_stored. Checked by the header in sequence; with -DK3Q_EMULATE also by
 *        the emulated K9 + K9b, the windows laid out in slots from `ring` and checked after the push.
 *
 * An observation is Sites::observe_amax_int: |amax| (capped at i64::MAX) as f64 times 2^grid. */
#include "k3q_exact.h"

#define K3Q_K9_OBS_WORDS 12

#ifdef K3Q_EMULATE
void emu_kda_prep(int heads, int dk, int ring, const int32_t *cur, const int32_t *cur_base, int32_t *win, int32_t *win_base,
                  const int16_t *taps, int ew_q, int ew_k, int ew_v, const int64_t *zdots, const int32_t *zgrids,
                  const int16_t *dt, int e_dt, const int16_t *exp_a, int branch_a, const int64_t *bdots, const int32_t *bgrids,
                  const int32_t *gvals, const int32_t *gbase, int64_t q_scale, const uint16_t *sig, const uint16_t *expg,
                  const int16_t *sp, const uint16_t *exp_t, uint16_t *alpha, uint16_t *beta, int16_t *qn, int16_t *kn,
                  int32_t *v, int64_t *gate, uint64_t *obs, int *errs);
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *buf;
static size_t len, pos;
static long fails;

static void need(size_t n) {
    if (pos + n > len) {
        fprintf(stderr, "check_kprep: truncated vectors at %zu\n", pos);
        exit(2);
    }
}
static uint8_t rd_u8(void) { need(1); return buf[pos++]; }
static uint32_t rd_u32(void) { uint32_t v; need(4); memcpy(&v, buf + pos, 4); pos += 4; return v; }
static int32_t rd_i32(void) { int32_t v; need(4); memcpy(&v, buf + pos, 4); pos += 4; return v; }
static uint64_t rd_u64(void) { uint64_t v; need(8); memcpy(&v, buf + pos, 8); pos += 8; return v; }
static int64_t rd_i64(void) { int64_t v; need(8); memcpy(&v, buf + pos, 8); pos += 8; return v; }
static void rd(void *dst, size_t n) { need(n); memcpy(dst, buf + pos, n); pos += n; }
static k3q_i128 rd_i128(void) { k3q_i128 v; v.lo = rd_u64(); v.hi = rd_u64(); return v; }

static uint16_t sig[65536], expg[65536], exp_t[65536];
static int16_t sp[65536];

static void fail(const char *what, long rec, long i) {
    if (fails < 20) printf("FAIL %s: record %ld, element %ld\n", what, rec, i);
    fails++;
}

/* An observation against the machine's: present, and the same f64 (|amax| capped at i64, times 2^grid). */
static void check_obs(const char *what, long rec, int present, int64_t mag, int grid) {
    uint8_t want_present = rd_u8();
    uint64_t bits = rd_u64();
    if (want_present != (uint8_t)present) {
        fail(what, rec, -1);
        return;
    }
    if (!present) return;
    double got = (double)(uint64_t)(mag < 0 ? -mag : mag) * exp2((double)grid);
    uint64_t gb;
    memcpy(&gb, &got, 8);
    if (gb != bits) fail(what, rec, -2);
}


/* One 'K' record. The expected values are read once into arrays; the header's sequential composition, and with
 * K3Q_EMULATE the emulated K9 + K9b, are each compared with them. */
static void check_layer(long rec) {
    uint32_t heads = rd_u32(), dk = rd_u32(), ring = rd_u32();
    (void)ring; /* read by the emulated pass only */
    uint8_t branch_a = rd_u8();
    int32_t e_dt = rd_i32(), ew[3];
    for (int p = 0; p < 3; p++) ew[p] = rd_i32();
    int64_t q_scale = rd_i64();
    size_t d = (size_t)heads * dk;
    int32_t *cur = malloc(3 * d * 4), cur_base[3], *wv = malloc(9 * d * 4), wb[9];
    rd(cur, 3 * d * 4);
    for (int p = 0; p < 3; p++) cur_base[p] = rd_i32();
    rd(wv, 9 * d * 4); /* [proj][position oldest first][d] */
    for (int i = 0; i < 9; i++) wb[i] = rd_i32();
    int16_t *taps = malloc(3 * 4 * d * 2);
    rd(taps, 3 * 4 * d * 2);
    int64_t *zd = malloc(d * 8);
    int32_t *zg = malloc(d * 4);
    for (size_t c = 0; c < d; c++) {
        zd[c] = rd_i64();
        zg[c] = rd_i32();
    }
    int16_t *dt = malloc(d * 2), *ea = malloc(heads * 2);
    rd(dt, d * 2);
    rd(ea, heads * 2);
    int64_t *bd = malloc(heads * 8);
    int32_t *bg = malloc(heads * 4);
    for (uint32_t h = 0; h < heads; h++) {
        bd[h] = rd_i64();
        bg[h] = rd_i32();
    }
    int32_t *gv = malloc(d * 4), gb = 0;
    rd(gv, d * 4);
    gb = rd_i32();
    uint16_t *w_alpha = malloc(d * 2), *w_beta = malloc(heads * 2), *w_gate = malloc(d * 2);
    int16_t *w_qn = malloc(d * 2), *w_kn = malloc(d * 2);
    int32_t *w_v = malloc(d * 4);
    rd(w_alpha, d * 2);
    rd(w_beta, heads * 2);
    rd(w_qn, d * 2);
    rd(w_kn, d * 2);
    rd(w_v, d * 4);
    rd(w_gate, d * 2);
    uint64_t w_cnt[4];
    for (int i = 0; i < 4; i++) w_cnt[i] = rd_u64();
    uint8_t w_present[7];
    uint64_t w_bits[7];
    for (int i = 0; i < 7; i++) {
        w_present[i] = rd_u8();
        w_bits[i] = rd_u64();
    }
    static const int obs_grid[7] = {-9, K3Q_CONV_SILU_GRID, 0, 0, 0, -9, K3Q_CONV_SILU_GRID};
    static const char *obs_name[7] = {"K conv_preact_q69", "K kda_v_preclamp", "K l2norm_sh", "K l2norm_neg_g2",
                                      "K l2norm_zero_head", "K af1_q69_preclamp", "K kda_v_stored"};
    /* got: alpha beta qn kn v gate, counters, observation magnitudes and presence */
    uint16_t *alpha = malloc(d * 2), *beta = malloc(heads * 2);
    int16_t *qn = malloc(d * 2), *kn = malloc(d * 2);
    int32_t *v = malloc(d * 4);
    int64_t *gate = malloc(d * 8);
    for (int pass = 0; pass < 2; pass++) {
        uint64_t cnt[4] = {0, 0, 0, 0};
        int64_t mag[7] = {0, 0, 0, 0, 0, 0, 0};
        int present[7] = {1, 1, heads > 0, heads > 0, 0, 1, 1};
        int err = 0;
        const char *who = pass == 0 ? "header" : "emulated K9";
        if (pass == 0) {
            k3q_i128 *pq = malloc(d * sizeof(k3q_i128)), *pk = malloc(d * sizeof(k3q_i128));
            k3q_i128 a_pre = {0, 0}, a_store = {0, 0}, g_am = {0, 0};
            int32_t e3[3][4];
            for (int p = 0; p < 3; p++) {
                for (int i = 0; i < 3; i++) e3[p][i] = wb[p * 3 + i];
                e3[p][3] = cur_base[p];
            }
            int64_t vmax = 0;
            for (size_t c = 0; c < d; c++) {
                int32_t v4[3][4];
                for (int p = 0; p < 3; p++) {
                    for (int i = 0; i < 3; i++) v4[p][i] = wv[((size_t)p * 3 + i) * d + c];
                    v4[p][3] = cur[(size_t)p * d + c];
                }
                k3q_i128 q69;
                pq[c] = k3q_conv4_silu_exact(v4[0], e3[0], taps + 4 * c, ew[0], sig, &cnt[0], &q69, &err);
                pk[c] = k3q_conv4_silu_exact(v4[1], e3[1], taps + 4 * d + 4 * c, ew[1], sig, &cnt[0], &q69, &err);
                v[c] = k3q_conv4_silu_store(v4[2], e3[2], taps + 8 * d + 4 * c, ew[2], sig, &cnt[0], &cnt[1], &a_pre, &a_store, &err);
                int64_t am = v[c] < 0 ? -(int64_t)v[c] : v[c];
                if (am > vmax) vmax = am;
            }
            for (size_t c = 0; c < d; c++) {
                int16_t z = k3q_kda_z9(zd[c], zg[c], dt[c], e_dt, &cnt[0], &err);
                alpha[c] = k3q_kda_alpha(z, ea[c / dk], branch_a, sig, expg, sp, exp_t, &cnt[0]);
            }
            for (uint32_t h = 0; h < heads; h++) beta[h] = k3q_kda_beta(bd[h], bg[h], sig, &cnt[0], &err);
            int gq = e3[0][0], gk = e3[1][0];
            for (int i = 1; i < 4; i++) {
                gq = e3[0][i] < gq ? e3[0][i] : gq;
                gk = e3[1][i] < gk ? e3[1][i] : gk;
            }
            gq += ew[0] - 15;
            gk += ew[1] - 15;
            for (uint32_t h = 0; h < heads; h++) {
                k3q_l2_obs oq, ok;
                k3q_l2norm_head(pq + h * dk, (int)dk, gq, qn + h * dk, &cnt[2], &oq, &err);
                k3q_l2norm_head(pk + h * dk, (int)dk, gk, kn + h * dk, &cnt[2], &ok, &err);
                for (uint32_t j = 0; j < dk; j++) qn[h * dk + j] = k3q_q_scale(qn[h * dk + j], q_scale);
                int sh = oq.sh > ok.sh ? oq.sh : ok.sh, ng = oq.neg_g2 > ok.neg_g2 ? oq.neg_g2 : ok.neg_g2;
                if (sh > mag[2]) mag[2] = sh;
                if (ng > mag[3]) mag[3] = ng;
                if (oq.zero || ok.zero) present[4] = 1;
            }
            for (size_t c = 0; c < d; c++) {
                int16_t g9;
                k3q_q69_elem(gv[c], gb, &g9, &cnt[3], &g_am, &err);
                gate[c] = sig[(uint16_t)g9];
            }
            mag[0] = k3q_amax_cap(a_pre);
            mag[1] = k3q_amax_cap(a_store);
            mag[4] = 1;
            mag[5] = k3q_amax_cap(g_am);
            mag[6] = vmax;
            free(pq);
            free(pk);
        } else {
#ifdef K3Q_EMULATE
            int32_t *win = malloc(9 * d * 4), win_base[9];
            for (int p = 0; p < 3; p++)
                for (int i = 0; i < 3; i++) {
                    int slot = (int)((ring + (uint32_t)i) % 3);
                    memcpy(win + ((size_t)p * 3 + slot) * d, wv + ((size_t)p * 3 + i) * d, d * 4);
                    win_base[p * 3 + slot] = wb[p * 3 + i];
                }
            uint64_t *ob = malloc(heads * K3Q_K9_OBS_WORDS * 8);
            int *errs = malloc(heads * sizeof(int));
            /* Poisoned first: a kernel that fails to write an output must not inherit the header pass's value. */
            for (size_t c = 0; c < d; c++) {
                alpha[c] = 0xBEEF;
                qn[c] = kn[c] = (int16_t)0x7ABC;
                v[c] = INT32_MIN;
                gate[c] = INT64_MIN;
            }
            for (uint32_t h = 0; h < heads; h++) beta[h] = 0xBEEF;
            for (size_t i = 0; i < heads * K3Q_K9_OBS_WORDS; i++) ob[i] = 0xDEADBEEFull;
            emu_kda_prep((int)heads, (int)dk, (int)ring, cur, cur_base, win, win_base, taps, ew[0], ew[1], ew[2], zd, zg, dt,
                         e_dt, ea, branch_a, bd, bg, gv, &gb, q_scale, sig, expg, sp, exp_t, alpha, beta, qn, kn, v, gate, ob,
                         errs);
            for (uint32_t h = 0; h < heads; h++) {
                const uint64_t *o = ob + h * K3Q_K9_OBS_WORDS;
                cnt[0] += o[0];
                cnt[1] += o[1];
                cnt[2] += o[2];
                cnt[3] += o[8];
                int64_t m[7] = {(int64_t)o[3], (int64_t)o[4], (int64_t)o[5], (int64_t)o[6], 1, (int64_t)o[9], (int64_t)o[10]};
                for (int i = 0; i < 7; i++)
                    if (m[i] > mag[i]) mag[i] = m[i];
                if (o[7]) present[4] = 1;
                if (errs[h]) err = 1;
            }
            /* The windows after the push: slot ring holds the current projection and its base; the others unchanged. */
            for (int p = 0; p < 3; p++)
                for (int i = 0; i < 3; i++) {
                    int slot = (int)((ring + (uint32_t)i) % 3);
                    const int32_t *want = i == 0 ? cur + (size_t)p * d : wv + ((size_t)p * 3 + i) * d;
                    int32_t want_base = i == 0 ? cur_base[p] : wb[p * 3 + i];
                    if (memcmp(win + ((size_t)p * 3 + slot) * d, want, d * 4) != 0) fail("K9 window values after the push", rec, p * 3 + i);
                    if (win_base[p * 3 + slot] != want_base) fail("K9b window base after the push", rec, p * 3 + i);
                }
            free(win);
            free(ob);
            free(errs);
#else
            break;
#endif
        }
        char what[64];
        for (size_t c = 0; c < d; c++) {
            if (alpha[c] != w_alpha[c]) { snprintf(what, sizeof what, "K alpha (%s)", who); fail(what, rec, (long)c); }
            if (qn[c] != w_qn[c]) { snprintf(what, sizeof what, "K qn (%s)", who); fail(what, rec, (long)c); }
            if (kn[c] != w_kn[c]) { snprintf(what, sizeof what, "K kn (%s)", who); fail(what, rec, (long)c); }
            if (v[c] != w_v[c]) { snprintf(what, sizeof what, "K v (%s)", who); fail(what, rec, (long)c); }
            if ((uint16_t)gate[c] != w_gate[c]) { snprintf(what, sizeof what, "K gate (%s)", who); fail(what, rec, (long)c); }
        }
        for (uint32_t h = 0; h < heads; h++)
            if (beta[h] != w_beta[h]) { snprintf(what, sizeof what, "K beta (%s)", who); fail(what, rec, h); }
        for (int i = 0; i < 4; i++)
            if (cnt[i] != w_cnt[i]) { snprintf(what, sizeof what, "K counter %d (%s)", i, who); fail(what, rec, -1); }
        for (int i = 0; i < 7; i++) {
            if (w_present[i] != (uint8_t)present[i]) { snprintf(what, sizeof what, "%s present (%s)", obs_name[i], who); fail(what, rec, -1); continue; }
            if (!present[i]) continue;
            double got = (double)(uint64_t)mag[i] * exp2((double)obs_grid[i]);
            uint64_t gbits;
            memcpy(&gbits, &got, 8);
            if (gbits != w_bits[i]) { snprintf(what, sizeof what, "%s (%s)", obs_name[i], who); fail(what, rec, -2); }
        }
        if (err) { snprintf(what, sizeof what, "K an asserted bound (%s)", who); fail(what, rec, -1); }
    }
    free(cur); free(wv); free(taps); free(zd); free(zg); free(dt); free(ea); free(bd); free(bg); free(gv);
    free(w_alpha); free(w_beta); free(w_gate); free(w_qn); free(w_kn); free(w_v);
    free(alpha); free(beta); free(qn); free(kn); free(v); free(gate);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: check_kprep <kprep_vectors.bin>\n");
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
        fprintf(stderr, "check_kprep: read failed\n");
        return 2;
    }
    fclose(f);
    need(8);
    if (memcmp(buf, "K3QKP1\0\0", 8) != 0) {
        fprintf(stderr, "check_kprep: bad magic\n");
        return 2;
    }
    pos = 8;
    /* The two conversions the Rust saturates must saturate here too, with NO error flag (the GPU backend discards a
     * run whose err is set). These are hand-picked rows, not vector records: the cross-backend contract is value +
     * counter + clear flag. */
    {
        uint64_t sat = 0;
        int e = 0;
        int32_t af1 = k3q_kf19_encode(k3q_from_i64(16384), 117, 17, &sat, &e);
        if (af1 != 4194176 || sat != 1 || e != 0) fail("AF1 store at grid 117", 0, 0);
        sat = 0;
        e = 0;
        af1 = k3q_kf19_encode(k3q_from_i64(16384), 91, 17, &sat, &e);
        if (af1 != 4194176 || sat != 1 || e != 0) fail("AF1 store at grid 91 (control)", 0, 0);
        uint64_t clamp = 0;
        e = 0;
        int16_t z = k3q_kda_z9(16384, 100, 16384, 100, &clamp, &e);
        if (z != 32767 || clamp != 1 || e != 0) fail("kda_z9 at grid 100", 0, 0);
        clamp = 0;
        e = 0;
        z = k3q_kda_z9(16384, 80, 16384, 80, &clamp, &e);
        if (z != 32767 || clamp != 1 || e != 0) fail("kda_z9 at grid 80 (control)", 0, 0);
    }
    long rec = 0, nc = 0, nl = 0, nz = 0, nb = 0, nk = 0, tables = 0;
    for (;;) {
        uint8_t tag = rd_u8();
        if (tag == 0) break;
        rec++;
        int err = 0;
        if (tag == 'T') {
            rd(sig, sizeof sig);
            rd(expg, sizeof expg);
            rd(sp, sizeof sp);
            rd(exp_t, sizeof exp_t);
            tables = 1;
            continue;
        }
        if (!tables) {
            fprintf(stderr, "check_kprep: a record before the tables\n");
            return 2;
        }
        if (tag == 'C') {
            nc++;
            uint32_t d = rd_u32();
            uint8_t exact = rd_u8();
            int32_t e[4];
            for (int t = 0; t < 4; t++) e[t] = rd_i32();
            int32_t e_w = rd_i32();
            int32_t *vals = malloc(4 * (size_t)d * 4);
            int16_t *taps = malloc(4 * (size_t)d * 2);
            rd(vals, 4 * (size_t)d * 4);
            rd(taps, 4 * (size_t)d * 2);
            int e_min = e[0];
            for (int t = 1; t < 4; t++) e_min = e[t] < e_min ? e[t] : e_min;
            uint64_t lut = 0, sat = 0;
            k3q_i128 amax_pre = {0, 0}, amax_store = {0, 0};
            if (exact) {
                int32_t grid = rd_i32();
                if (grid != e_min + e_w - 15) fail("conv exact grid", rec, -1);
                for (uint32_t j = 0; j < d; j++) {
                    int32_t v4[4] = {vals[j], vals[d + j], vals[2 * d + j], vals[3 * d + j]};
                    k3q_i128 q69;
                    k3q_i128 got = k3q_conv4_silu_exact(v4, e, taps + 4 * j, e_w, sig, &lut, &q69, &err);
                    k3q_i128 want = rd_i128();
                    if (!k3q_eq(got, want)) fail("conv exact value", rec, j);
                }
                if (rd_u64() != lut) fail("conv exact lut_domain_clamp", rec, -1);
            } else {
                for (uint32_t j = 0; j < d; j++) {
                    int32_t v4[4] = {vals[j], vals[d + j], vals[2 * d + j], vals[3 * d + j]};
                    int32_t got = k3q_conv4_silu_store(v4, e, taps + 4 * j, e_w, sig, &lut, &sat, &amax_pre, &amax_store, &err);
                    if (got != rd_i32()) fail("conv store value", rec, j);
                }
                if (rd_u64() != sat) fail("conv kda_v saturations", rec, -1);
                if (rd_u64() != lut) fail("conv store lut_domain_clamp", rec, -1);
                check_obs("conv_preact_q69", rec, 1, k3q_amax_cap(amax_pre), -9);
                check_obs("kda_v_preclamp", rec, 1, k3q_amax_cap(amax_store), K3Q_CONV_SILU_GRID);
            }
            free(vals);
            free(taps);
        } else if (tag == 'L') {
            nl++;
            uint32_t n = rd_u32();
            int32_t g = rd_i32();
            int64_t scale = rd_i64();
            k3q_i128 *x = malloc((size_t)n * sizeof(k3q_i128));
            for (uint32_t i = 0; i < n; i++) x[i] = rd_i128();
            int16_t *out = malloc((size_t)n * 2);
            uint64_t rsat = 0;
            k3q_l2_obs o;
            k3q_l2norm_head(x, (int)n, g, out, &rsat, &o, &err);
            for (uint32_t i = 0; i < n; i++) {
                int16_t got = scale ? k3q_q_scale(out[i], scale) : out[i];
                int16_t want;
                rd(&want, 2);
                if (got != want) fail("l2norm value", rec, i);
            }
            if (rd_u64() != rsat) fail("l2norm_round_sat", rec, -1);
            check_obs("l2norm_sh", rec, 1, o.sh, 0);
            check_obs("l2norm_neg_g2", rec, 1, o.neg_g2, 0);
            check_obs("l2norm_zero_head", rec, o.zero, 1, 0);
            free(x);
            free(out);
        } else if (tag == 'Z') {
            nz++;
            uint32_t heads = rd_u32(), dk = rd_u32();
            uint8_t branch_a = rd_u8();
            int32_t e_dt = rd_i32();
            size_t n = (size_t)heads * dk;
            int64_t *dots = malloc(n * 8);
            int32_t *grids = malloc(n * 4);
            for (size_t i = 0; i < n; i++) {
                dots[i] = rd_i64();
                grids[i] = rd_i32();
            }
            int16_t *dt = malloc(n * 2), *ea = malloc((size_t)heads * 2);
            rd(dt, n * 2);
            rd(ea, (size_t)heads * 2);
            uint64_t clamp = 0;
            for (size_t i = 0; i < n; i++) {
                int16_t z = k3q_kda_z9(dots[i], grids[i], dt[i], e_dt, &clamp, &err);
                int16_t want;
                rd(&want, 2);
                if (z != want) fail("z9", rec, (long)i);
                dots[i] = z; /* kept for α below */
            }
            for (size_t i = 0; i < n; i++) {
                uint16_t a = k3q_kda_alpha((int16_t)dots[i], ea[i / dk], branch_a, sig, expg, sp, exp_t, &clamp);
                uint16_t want;
                rd(&want, 2);
                if (a != want) fail(branch_a ? "alpha (a)" : "alpha (b)", rec, (long)i);
            }
            if (rd_u64() != clamp) fail("decay lut_domain_clamp", rec, -1);
            free(dots);
            free(grids);
            free(dt);
            free(ea);
        } else if (tag == 'B') {
            nb++;
            uint32_t heads = rd_u32();
            int64_t *dots = malloc((size_t)heads * 8);
            int32_t *grids = malloc((size_t)heads * 4);
            for (uint32_t i = 0; i < heads; i++) {
                dots[i] = rd_i64();
                grids[i] = rd_i32();
            }
            uint64_t clamp = 0;
            for (uint32_t i = 0; i < heads; i++) {
                uint16_t b = k3q_kda_beta(dots[i], grids[i], sig, &clamp, &err);
                uint16_t want;
                rd(&want, 2);
                if (b != want) fail("beta", rec, i);
            }
            if (rd_u64() != clamp) fail("beta lut_domain_clamp", rec, -1);
            free(dots);
            free(grids);
        } else if (tag == 'K') {
            nk++;
            check_layer(rec);
        } else {
            fprintf(stderr, "check_kprep: unknown tag %d at %zu\n", tag, pos - 1);
            return 2;
        }
        if (err) fail("an asserted bound (err)", rec, -1);
    }
    /* A1, A2a and A2b: the arithmetic at its boundaries — the negative score shift (A1), the softmax difference in 128
     * bits (A2a), and the sum of squares' per-term bound (A2b) — with NO error flag (the backend discards a
     * run whose err is set, so the C must give the CPU's value). */
    {
        uint64_t den = 100000;
        int e = 0;
        k3q_i128 ss = {0, 0}, dot = {65536, 0};
        int64_t q = k3q_mix_score(ss, dot, 4, K3Q_P_GRID, -148, den, &e);
        if (q != 0 || e != 0) fail("A1: the AttnRes score at e_w -148", -1, -1);
        int64_t logits[2] = {INT64_MIN, INT64_MAX};
        uint16_t out[2];
        uint64_t clamp = 0;
        e = 0;
        int64_t sum = k3q_softmax_num(logits, 2, -10, exp_t, out, &clamp, &e);
        if (e != 0 || clamp != 1 || out[0] != exp_t[(uint16_t)(int16_t)-32768] || out[1] != exp_t[0] || sum != (int64_t)out[0] + (int64_t)out[1]) {
            fail("A2a: the softmax i64::MIN/MAX pair", -1, -1);
        }
        int64_t vals[4] = {1LL << 49, 1LL << 49, 1LL << 49, 1LL << 49};
        e = 0;
        (void)k3q_norm_sumsq(vals, 4, 0, -28, &e);
        if (e == 0) fail("A2b: the sum of squares past 2^100", -1, -1);
        /* S6, the A1 family: the signed-shift helper's contract — the −147 denominator and
         * 3/(2^128+4) (beside A1's −148 rows), the positive shift the fast path cannot materialize, the
         * zero numerator at any shift, i32::MIN, the 1.5 tie, an invalid denominator and a result past i64. */
        e = 0;
        { int64_t v = k3q_div_rne_shift(k3q_from_i64(3), k3q_add(k3q_shl(k3q_from_i64(1), 126), k3q_from_i64(1)), -2, &e);
          if (v != 0 || e != 0) fail("A1: 3/(2^128+4)", -1, -1); }
        e = 0;
        { int64_t v = k3q_div_rne_shift(k3q_from_i64(983040000), k3q_from_i64(61440366), -127, &e);
          if (v != 0 || e != 0) fail("A1: the -147 denominator", -1, -1); }
        e = 0;
        { int64_t v = k3q_div_rne_shift(k3q_from_i64(1), k3q_shl(k3q_from_i64(1), 100), 128, &e);
          if (v != (1LL << 28) || e != 0) fail("S6: 1·2^128/2^100", -1, -1); }
        e = 0;
        { int64_t v = k3q_div_rne_shift(k3q_from_i64(0), k3q_from_i64(5), 128, &e);
          if (v != 0 || e != 0) fail("S6: the zero numerator at k=128", -1, -1); }
        e = 0;
        { int64_t v = k3q_div_rne_shift(k3q_from_i64(1), k3q_from_i64(1), INT32_MIN, &e);
          if (v != 0 || e != 0) fail("S6: k=i32::MIN", -1, -1); }
        e = 0;
        { int64_t v = k3q_div_rne_shift(k3q_from_i64(3), k3q_from_i64(2), 0, &e);
          if (v != 2 || e != 0) fail("S6: the 1.5 tie", -1, -1); }
        e = 0;
        { int64_t v = k3q_div_rne_shift(k3q_from_i64(1), k3q_from_i64(0), 0, &e);
          if (v != 0 || e == 0) fail("S6: a zero denominator", -1, -1); }
        e = 0;
        { int64_t v = k3q_div_rne_shift(k3q_from_i64(1), k3q_from_i64(1), INT32_MAX, &e);
          if (v != 0 || e == 0) fail("S6: the result overflow", -1, -1); }
        /* The 2^49 case sums to exactly 2^100, which a final-only check already rejects, so it cannot tell that
         * check from the per-term one. The four i64::MIN values wrap the final u128 sum to 0 (a final-only check sees
         * nothing); the per-term check must set the flag as the terms accumulate. */
        int64_t wrap[4] = {INT64_MIN, INT64_MIN, INT64_MIN, INT64_MIN};
        e = 0;
        (void)k3q_norm_sumsq(wrap, 4, 0, -28, &e);
        if (e == 0) fail("A2b: the wraparound sum (four i64::MIN)", -1, -1);
    }
    printf("C: %ld conv records\nL: %ld l2norm records\nZ: %ld decay records\nB: %ld beta records\nK: %ld layers%s\n", nc, nl, nz,
           nb, nk,
#ifdef K3Q_EMULATE
           " (the header and the emulated K9)"
#else
           " (the header)"
#endif
    );
    printf("KPREP_FAILS: %ld\n", fails);
    return fails ? 1 : 0;
}
