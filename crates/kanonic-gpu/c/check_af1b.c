/* check_af1b.c: the batched AF1 store (K2B) against the Rust machine, on the vectors tests/exact.rs writes
 * from the machine's own RawRows::to_af1.
 *
 *   check_af1b <af1b_vectors.bin>    prints "AF1B: B batches (V vectors) checked, F fail" and "AF1B_FAILS: F"; exit 0
 *                                    only if F = 0
 *
 * The file: u32 batches; each batch: u32 vecs, u32 n; vecs·n dots (i64) and grids (i32); the expected AF1 values
 * (vecs·n i32); then per vector the expected base (i32), saturation count (u64), the store's observation (the aligned
 * amax as u64 lo, u64 hi; the finest grid, i32), all zero for an all-zero vector.
 *
 * Without -DK3Q_EMULATE each vector goes through the header's sequential k3q_to_af1_obs; with it, each BATCH goes
 * through kernel K2B run on the CPU (emu_kernels.cpp, a block per vector), so the batching itself is what is checked. */
#include "k3q_exact.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef K3Q_EMULATE_MULTIB
/* Each BATCH through kernel K2MB (vecs·G blocks, three launches) at G = 1, 2, 7 and 64, outputs poisoned
 * before every run. */
void emu_to_af1_multib(const int64_t *dots, const int32_t *grids, int n, int vecs, int G, int32_t *out, int32_t *base,
                       uint64_t *sat, uint64_t *amax_lo, uint64_t *amax_hi, int32_t *gmin, int *err);
#define K3Q_EMULATE
#define K3Q_MULTIB 1
#endif
#ifdef K3Q_EMULATE_MULTI
/* Each vector through kernel K2M (one vector over G blocks, three launches) at G = 1, 2, 7 and 64. */
void emu_to_af1_multi(const int64_t *dots, const int32_t *grids, int n, int G, int32_t *out, int32_t *base, uint64_t *sat,
                      uint64_t *amax_lo, uint64_t *amax_hi, int32_t *gmin, int *err);
#define K3Q_EMULATE
#define K3Q_MULTI 1
#endif
#ifdef K3Q_EMULATE
void emu_to_af1_batch(const int64_t *dots, const int32_t *grids, int n, int vecs, int32_t *out, int32_t *base,
                      uint64_t *sat, uint64_t *amax_lo, uint64_t *amax_hi, int32_t *gmin, int *err);
#endif

static unsigned char *buf;
static size_t len, pos;

static void need(size_t n) {
    if (pos + n > len) {
        fprintf(stderr, "check_af1b: truncated vectors at %zu\n", pos);
        exit(2);
    }
}
static uint32_t rd_u32(void) { uint32_t v; need(4); memcpy(&v, buf + pos, 4); pos += 4; return v; }
static void rd(void *dst, size_t n) { need(n); memcpy(dst, buf + pos, n); pos += n; }

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: check_af1b <af1b_vectors.bin>\n");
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
        fprintf(stderr, "check_af1b: read failed\n");
        return 2;
    }
    fclose(f);
    uint32_t batches = rd_u32();
    unsigned long checked_vecs = 0, fails = 0;
    for (uint32_t b = 0; b < batches; b++) {
        int vecs = (int)rd_u32(), n = (int)rd_u32();
        size_t vn = (size_t)vecs * (size_t)n;
        int64_t *dots = malloc(8 * vn);
        int32_t *grids = malloc(4 * vn), *want = malloc(4 * vn), *got = malloc(4 * vn);
        int32_t *wbase = malloc(4 * (size_t)vecs), *wgmin = malloc(4 * (size_t)vecs);
        uint64_t *wsat = malloc(8 * (size_t)vecs), *wlo = malloc(8 * (size_t)vecs), *whi = malloc(8 * (size_t)vecs);
        int32_t *gbase = malloc(4 * (size_t)vecs), *ggmin = malloc(4 * (size_t)vecs);
        uint64_t *gsat = calloc((size_t)vecs, 8), *glo = malloc(8 * (size_t)vecs), *ghi = malloc(8 * (size_t)vecs);
        int *gerr = calloc((size_t)vecs, sizeof(int));
        rd(dots, 8 * vn);
        rd(grids, 4 * vn);
        rd(want, 4 * vn);
        for (int k = 0; k < vecs; k++) {
            rd(&wbase[k], 4);
            rd(&wsat[k], 8);
            rd(&wlo[k], 8);
            rd(&whi[k], 8);
            rd(&wgmin[k], 4);
        }
#if defined(K3Q_MULTIB)
        {
            static const int GS[4] = {1, 2, 7, 64};
            for (int gi = 0; gi < 4; gi++) {
                memset(got, 0xA5, 4 * vn);
                memset(gbase, 0xA5, 4 * (size_t)vecs);
                memset(glo, 0xA5, 8 * (size_t)vecs);
                memset(ghi, 0xA5, 8 * (size_t)vecs);
                memset(ggmin, 0xA5, 4 * (size_t)vecs);
                memset(gsat, 0xA5, 8 * (size_t)vecs);
                memset(gerr, 0xA5, sizeof(int) * (size_t)vecs);
                emu_to_af1_multib(dots, grids, n, vecs, GS[gi], got, gbase, gsat, glo, ghi, ggmin, gerr);
                for (int k = 0; k < vecs; k++) {
                    size_t off = (size_t)k * (size_t)n;
                    int bad = memcmp(got + off, want + off, 4 * (size_t)n) != 0 || gbase[k] != wbase[k] || gsat[k] != wsat[k] ||
                              glo[k] != wlo[k] || ghi[k] != whi[k] || ggmin[k] != wgmin[k] || gerr[k];
                    if (bad) {
                        if (fails < 10) fprintf(stderr, "batch %u vector %d of %d (n %d) at G = %d: differs\n", b, k, vecs, n, GS[gi]);
                        fails++;
                    }
                    checked_vecs++;
                }
            }
            free(dots); free(grids); free(want); free(got); free(wbase); free(wgmin); free(wsat); free(wlo); free(whi);
            free(gbase); free(ggmin); free(gsat); free(glo); free(ghi); free(gerr);
            continue;
        }
#elif defined(K3Q_MULTI)
        {
            static const int GS[4] = {1, 2, 7, 64};
            for (int k = 0; k < vecs; k++) {
                size_t off = (size_t)k * (size_t)n;
                for (int gi = 0; gi < 4; gi++) {
                    int32_t b1, g1;
                    uint64_t s1, l1, h1;
                    int e1;
                    emu_to_af1_multi(dots + off, grids + off, n, GS[gi], got + off, &b1, &s1, &l1, &h1, &g1, &e1);
                    int bad = memcmp(got + off, want + off, 4 * (size_t)n) != 0 || b1 != wbase[k] || s1 != wsat[k] ||
                              l1 != wlo[k] || h1 != whi[k] || g1 != wgmin[k] || e1;
                    if (bad) {
                        if (fails < 10) fprintf(stderr, "batch %u vector %d (n %d) at G = %d: differs\n", b, k, n, GS[gi]);
                        fails++;
                    }
                    checked_vecs++;
                }
            }
            free(dots); free(grids); free(want); free(got); free(wbase); free(wgmin); free(wsat); free(wlo); free(whi);
            free(gbase); free(ggmin); free(gsat); free(glo); free(ghi); free(gerr);
            continue;
        }
#elif defined(K3Q_EMULATE)
        emu_to_af1_batch(dots, grids, n, vecs, got, gbase, gsat, glo, ghi, ggmin, gerr);
#else
        for (int k = 0; k < vecs; k++) {
            size_t off = (size_t)k * (size_t)n;
            k3q_i128 amax;
            int32_t g;
            gbase[k] = k3q_to_af1_obs(dots + off, grids + off, n, got + off, &gsat[k], &amax, &g, &gerr[k]);
            glo[k] = amax.lo;
            ghi[k] = amax.hi;
            ggmin[k] = g;
        }
#endif
        for (int k = 0; k < vecs; k++) {
            size_t off = (size_t)k * (size_t)n;
            int bad = memcmp(got + off, want + off, 4 * (size_t)n) != 0 || gbase[k] != wbase[k] || gsat[k] != wsat[k] ||
                      glo[k] != wlo[k] || ghi[k] != whi[k] || ggmin[k] != wgmin[k] || gerr[k];
            if (bad) {
                if (fails < 10)
                    fprintf(stderr,
                            "batch %u vector %d (n %d): base %d/%d sat %llu/%llu amax %llx:%llx/%llx:%llx gmin %d/%d "
                            "err %d vals %s\n",
                            b, k, n, gbase[k], wbase[k], (unsigned long long)gsat[k], (unsigned long long)wsat[k],
                            (unsigned long long)ghi[k], (unsigned long long)glo[k], (unsigned long long)whi[k],
                            (unsigned long long)wlo[k], ggmin[k], wgmin[k], gerr[k],
                            memcmp(got + off, want + off, 4 * (size_t)n) ? "DIFFER" : "equal");
                fails++;
            }
            checked_vecs++;
        }
        free(dots); free(grids); free(want); free(got); free(wbase); free(wgmin); free(wsat); free(wlo); free(whi);
        free(gbase); free(ggmin); free(gsat); free(glo); free(ghi); free(gerr);
    }
    if (pos != len) {
        fprintf(stderr, "check_af1b: %zu trailing bytes\n", len - pos);
        return 2;
    }
    printf("AF1B: %u batches (%lu vectors) checked, %lu fail\n", batches, checked_vecs, fails);
    printf("AF1B_FAILS: %lu\n", fails);
    return fails ? 1 : 0;
}
