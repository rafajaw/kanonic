/* check_mla.c: the MLA attention core (the header's k3q_mla_core_head and kernel K18) against the Rust
 * machine, on the vectors tests/exact.rs writes from the machine's own ops::mla_attention_core.
 *
 *   check_mla <mla_vectors.bin>    prints "C: R cores (H heads, P positions) …" and "MLA_FAILS: F"; exit 0 only if F = 0
 *
 * The file: "K3QML1\0\0", then records, each a tag byte (0 ends the file):
 *   'T'  the softmax's exp table: 65,536 u16 (once, first)
 *   'C'  u32 h_n, dn, dr, dvh, T, P; i32 q_e; i64 scale; q (h_n·(dn + dr) i32); the set (T i32, positions < P); k_pass
 *        (P·h_n·dn i32); k_rot (P·dr i32); v (P·h_n·dvh i32); the gate (h_n·dvh u16); expected: gated (h_n·dvh i32), the
 *        gated KF19 saturations u64, the logits' |max| i64, the softmax clamps u64
 *
 * Each record: the header, head by head (sequential); with -DK3Q_EMULATE also kernel K18 run on the CPU (or, linked with
 * the CUDA shim, on a GPU), its outputs poisoned first. */
#include "k3q_exact.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef K3Q_EMULATE
void emu_mla_core(const int32_t *q, int q_e, const int32_t *att, int T, const int32_t *k_pass, const int32_t *k_rot,
                  const int32_t *v, const uint16_t *gate, int h_n, int dn, int dr, int dvh, int64_t scale, const uint16_t *exp_t,
                  int32_t *gated, uint64_t *obs, int P);
#endif

static unsigned char *buf;
static size_t len, pos;
static uint16_t exp_t[65536];

static void need(size_t n) {
    if (pos + n > len) {
        fprintf(stderr, "check_mla: truncated vectors at %zu\n", pos);
        exit(2);
    }
}
static uint8_t rd_u8(void) { need(1); return buf[pos++]; }
static uint32_t rd_u32(void) { uint32_t v; need(4); memcpy(&v, buf + pos, 4); pos += 4; return v; }
static int32_t rd_i32(void) { int32_t v; need(4); memcpy(&v, buf + pos, 4); pos += 4; return v; }
static int64_t rd_i64(void) { int64_t v; need(8); memcpy(&v, buf + pos, 8); pos += 8; return v; }
static uint64_t rd_u64(void) { uint64_t v; need(8); memcpy(&v, buf + pos, 8); pos += 8; return v; }
static void rd(void *dst, size_t n) { need(n); memcpy(dst, buf + pos, n); pos += n; }
static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) { fprintf(stderr, "check_mla: out of memory\n"); exit(2); } return p; }

static long fails;
static void fail(const char *what, long rec, long idx) {
    if (fails++ < 10) fprintf(stderr, "C record %ld: %s differs (at %ld)\n", rec, what, idx);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: check_mla <mla_vectors.bin>\n");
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
    buf = xmalloc(len);
    if (fread(buf, 1, len, f) != len) {
        fprintf(stderr, "check_mla: read failed\n");
        return 2;
    }
    fclose(f);
    need(8);
    if (memcmp(buf, "K3QML1\0\0", 8) != 0) {
        fprintf(stderr, "check_mla: not an MLA vectors file\n");
        return 2;
    }
    pos = 8;
    long rec = 0, heads = 0, positions = 0;
    int tables = 0;
    for (;;) {
        uint8_t tag = rd_u8();
        if (tag == 0) break;
        if (tag == 'T') {
            rd(exp_t, sizeof exp_t);
            tables = 1;
            continue;
        }
        if (tag != 'C' || !tables) {
            fprintf(stderr, "check_mla: unexpected tag %u (or a record before the table)\n", tag);
            return 2;
        }
        rec++;
        int h_n = (int)rd_u32(), dn = (int)rd_u32(), dr = (int)rd_u32(), dvh = (int)rd_u32(), T = (int)rd_u32(), P = (int)rd_u32();
        int q_e = rd_i32();
        int64_t scale = rd_i64();
        size_t nq = (size_t)h_n * (dn + dr), nkp = (size_t)P * h_n * dn, nkr = (size_t)P * dr, nv = (size_t)P * h_n * dvh, ng = (size_t)h_n * dvh;
        int32_t *q = xmalloc(4 * nq), *att = xmalloc(4 * (size_t)T), *kp = xmalloc(4 * nkp), *kr = xmalloc(4 * nkr), *v = xmalloc(4 * nv);
        uint16_t *gate = xmalloc(2 * ng);
        int32_t *want = xmalloc(4 * ng), *got = xmalloc(4 * ng);
        rd(q, 4 * nq);
        rd(att, 4 * (size_t)T);
        rd(kp, 4 * nkp);
        rd(kr, 4 * nkr);
        rd(v, 4 * nv);
        rd(gate, 2 * ng);
        rd(want, 4 * ng);
        uint64_t want_sat = rd_u64();
        int64_t want_amax = rd_i64();
        uint64_t want_clamp = rd_u64();
        heads += h_n;
        positions += T;
        /* the header, head by head */
        {
            int64_t *lg = xmalloc(8 * (size_t)T);
            uint16_t *eh = xmalloc(2 * (size_t)T);
            uint64_t sat = 0, clamp = 0;
            int64_t amax = 0;
            int err = 0;
            for (size_t i = 0; i < ng; i++) got[i] = INT32_MIN;
            for (int h = 0; h < h_n; h++)
                k3q_mla_core_head(q, q_e, att, T, kp, kr, v, gate, h, h_n, dn, dr, dvh, scale, exp_t, lg, eh, got, &sat, &amax, &clamp, &err);
            for (size_t i = 0; i < ng; i++)
                if (got[i] != want[i]) { fail("gated (header)", rec, (long)i); break; }
            if (sat != want_sat) fail("gated saturations (header)", rec, -1);
            if (amax != want_amax) fail("logit |max| (header)", rec, -1);
            if (clamp != want_clamp) fail("softmax clamps (header)", rec, -1);
            if (err) fail("a bound (header)", rec, -1);
            free(lg);
            free(eh);
        }
#ifdef K3Q_EMULATE
        {
            uint64_t *obs = xmalloc(8 * 4 * (size_t)h_n);
            for (size_t i = 0; i < ng; i++) got[i] = INT32_MIN; /* poisoned: nothing inherited from the header pass */
            memset(obs, 0xA5, 8 * 4 * (size_t)h_n);
            emu_mla_core(q, q_e, att, T, kp, kr, v, gate, h_n, dn, dr, dvh, scale, exp_t, got, obs, P);
            uint64_t sat = 0, clamp = 0, amax = 0, err = 0;
            for (int h = 0; h < h_n; h++) {
                amax = obs[4 * h] > amax ? obs[4 * h] : amax;
                clamp += obs[4 * h + 1];
                sat += obs[4 * h + 2];
                err |= obs[4 * h + 3];
            }
            for (size_t i = 0; i < ng; i++)
                if (got[i] != want[i]) { fail("gated (K18)", rec, (long)i); break; }
            if (sat != want_sat) fail("gated saturations (K18)", rec, -1);
            if ((int64_t)amax != want_amax) fail("logit |max| (K18)", rec, -1);
            if (clamp != want_clamp) fail("softmax clamps (K18)", rec, -1);
            if (err) fail("a bound (K18)", rec, -1);
            free(obs);
        }
#endif
        free(q); free(att); free(kp); free(kr); free(v); free(gate); free(want); free(got);
    }
    if (pos != len) {
        fprintf(stderr, "check_mla: %zu trailing bytes\n", len - pos);
        return 2;
    }
    printf("C: %ld cores (%ld heads, %ld positions in their sets), %ld fail\n", rec, heads, positions, fails);
    printf("MLA_FAILS: %ld\n", fails);
    return fails ? 1 : 0;
}
