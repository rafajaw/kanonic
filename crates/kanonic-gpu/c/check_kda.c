/* check_kda.c: the header's KDA head step (k3q_kda_head_step) against the Rust machine, on the R vectors
 * that tests/exact.rs writes from the machine's own ops::kda_head_step.
 *
 *   check_kda <kda_vectors.bin>     prints "R: N records checked, F fail" and "KDA_FAILS: F"; exit 0 only if F = 0
 *
 * Each record: dk, dv, the machine's derived shifts (SK_RSHR, V_TO_SK_ALIGN, passed to the header as it takes them),
 * the state before, α, β, k, q, v; the expected state after, o, the saturation count and the state's amax. */
#include "k3q_exact.h"

/* With -DK3Q_EMULATE the record goes through kernel K6 run on the CPU (emu_kernels.cpp), not the header's sequential
 * k3q_kda_head_step. */
#ifdef K3Q_EMULATE
int64_t emu_kda_head_step(int32_t *st, int dk, int dv, const uint16_t *alpha, uint16_t beta, const int16_t *k,
                          const int16_t *q, const int32_t *v, unsigned sk_rshr, unsigned v_align, int64_t *o,
                          uint64_t *sat);
#define K3Q_KDA emu_kda_head_step
#else
#define K3Q_KDA k3q_kda_head_step
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *buf;
static size_t len, pos;

static void need(size_t n) {
    if (pos + n > len) {
        fprintf(stderr, "check_kda: truncated vectors at %zu\n", pos);
        exit(2);
    }
}
static uint8_t rd_u8(void) { need(1); return buf[pos++]; }
static uint32_t rd_u32(void) { uint32_t v; need(4); memcpy(&v, buf + pos, 4); pos += 4; return v; }
static void rd(void *dst, size_t n) { need(n); memcpy(dst, buf + pos, n); pos += n; }

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: check_kda <kda_vectors.bin>\n");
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
        fprintf(stderr, "check_kda: read failed\n");
        return 2;
    }
    fclose(f);
    if (len < 8 || memcmp(buf, "K3QRV1\0\0", 8) != 0) {
        fprintf(stderr, "check_kda: not an R vectors file\n");
        return 2;
    }
    pos = 8;
    long checked = 0, fails = 0;
    for (;;) {
        uint8_t tag = rd_u8();
        if (tag == 0) break;
        if (tag != 'R') {
            fprintf(stderr, "check_kda: unknown record %u\n", tag);
            return 2;
        }
        int dk = (int)rd_u32(), dv = (int)rd_u32();
        unsigned sk_rshr = rd_u32(), v_align = rd_u32();
        size_t n = (size_t)dk * (size_t)dv;
        int32_t *st = malloc(4 * n), *want_st = malloc(4 * n), *v = malloc(4 * (size_t)dv);
        uint16_t *alpha = malloc(2 * (size_t)dk), beta;
        int16_t *k = malloc(2 * (size_t)dk), *q = malloc(2 * (size_t)dk);
        int64_t *o = malloc(8 * (size_t)dv), *want_o = malloc(8 * (size_t)dv), *sk = malloc(8 * (size_t)dv), *delta = malloc(8 * (size_t)dv);
        uint64_t want_sat, sat = 0;
        int64_t want_amax;
        rd(st, 4 * n);
        rd(alpha, 2 * (size_t)dk);
        rd(&beta, 2);
        rd(k, 2 * (size_t)dk);
        rd(q, 2 * (size_t)dk);
        rd(v, 4 * (size_t)dv);
        rd(want_st, 4 * n);
        rd(want_o, 8 * (size_t)dv);
        rd(&want_sat, 8);
        rd(&want_amax, 8);
        int64_t amax = K3Q_KDA(st, dk, dv, alpha, beta, k, q, v, sk_rshr, v_align, o, &sat);
        int bad = 0;
        for (size_t i = 0; i < n && !bad; i++)
            if (st[i] != want_st[i]) {
                printf("MISMATCH record %ld (dk %d dv %d): state[%zu] %d, machine %d\n", checked, dk, dv, i, st[i], want_st[i]);
                bad = 1;
            }
        for (int j = 0; j < dv && !bad; j++)
            if (o[j] != want_o[j]) {
                printf("MISMATCH record %ld: o[%d] %lld, machine %lld\n", checked, j, (long long)o[j], (long long)want_o[j]);
                bad = 1;
            }
        if (!bad && (sat != want_sat || amax != want_amax)) {
            printf("MISMATCH record %ld: sat %llu/%llu amax %lld/%lld\n", checked, (unsigned long long)sat,
                   (unsigned long long)want_sat, (long long)amax, (long long)want_amax);
            bad = 1;
        }
        checked++;
        fails += bad;
        free(st); free(want_st); free(v); free(alpha); free(k); free(q); free(o); free(want_o); free(sk); free(delta);
    }
    printf("R: %ld records checked, %ld fail\n", checked, fails);
    printf("KDA_FAILS: %ld\n", fails);
    free(buf);
    return fails == 0 && checked > 0 ? 0 : 1;
}
