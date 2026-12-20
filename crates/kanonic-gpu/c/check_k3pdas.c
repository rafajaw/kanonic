/* check_k3pdas.c: K3PDAS (an expert batch whose items come from the router's ids on the device and the layer's resident
 * table) against the header's sequential row dot (k3q_mxfp4_row_any, held to the machine by the K3P vectors), through the
 * emulated kernels (emu_kernels.cpp). Five experts, each tensor packed or doubled (mixed in one table), three slots,
 * rows not a multiple of a block's rows, widths of 2 and 112 MXFP8 blocks. Cases:
 * - batch 1: w1 and w3 of each slot over the latent;
 * - batch 2: w2 of each slot over its own activation;
 * - an id out of range: the error flag set and that slot's outputs untouched;
 * - a slot repeated.
 *
 *   check_k3pdas   prints "K3PDAS: R rows, F fail, E error flags as expected"; exit 0 only if F = 0 and every error case
 *                  set its flag */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "k3q_exact.h"

void emu_k3pda_sel(const uint64_t *table, const int32_t *sel, int k, int n_experts, int which, int rows, int cols, int opitch,
                   const uint32_t *planes, const int32_t *ahat, const int16_t *xse, int64_t *d0, int32_t *e0, int64_t *d1,
                   int32_t *e1, uint32_t *spread, uint64_t *hits, int *errs);
void emu_planes(const int32_t *ahat, int n, int vecs, uint32_t *planes);

static uint64_t rng = 0x853C49E6748FEA9Bull;
static uint64_t next(void) {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return rng >> 11;
}
static const int8_t E2M1[8] = {0, 1, 2, 3, 4, 6, 8, 12};

/* One tensor of rows x cols: its doubled codes (one byte a value), its packed bytes (two a byte), its scale exponents. */
struct tensor {
    int8_t *dbl;
    uint8_t *pk;
    int16_t *wse;
    int packed;
};
static struct tensor make(int rows, int cols, int packed) {
    struct tensor t;
    size_t n = (size_t)rows * (size_t)cols;
    t.dbl = malloc(n);
    t.pk = malloc(n / 2);
    t.wse = malloc(2 * (size_t)rows * (size_t)(cols / 32));
    t.packed = packed;
    for (size_t i = 0; i < n; i += 2) {
        int a = (int)(next() % 16), b = (int)(next() % 16);
        t.dbl[i] = (int8_t)((a & 8 ? -1 : 1) * E2M1[a & 7]);
        t.dbl[i + 1] = (int8_t)((b & 8 ? -1 : 1) * E2M1[b & 7]);
        t.pk[i / 2] = (uint8_t)(a | (b << 4));
    }
    for (size_t j = 0; j < (size_t)rows * (size_t)(cols / 32); j++) t.wse[j] = (int16_t)((int)(next() % 13) - 6);
    return t;
}

static unsigned long rows_checked, fails;
static void check_rows(const struct tensor *t, int rows, int cols, const int32_t *ahat, const int16_t *xse, const int64_t *d,
                       const int32_t *ea, const char *what, int slot) {
    for (int r = 0; r < rows; r++) {
        int32_t e_ref = 0;
        const void *row = t->packed ? (const void *)(t->pk + (size_t)r * (size_t)(cols / 2)) : (const void *)(t->dbl + (size_t)r * (size_t)cols);
        int64_t ref = k3q_mxfp4_row_any(row, t->packed, t->wse + (size_t)r * (size_t)(cols / 32), ahat, xse, cols, &e_ref);
        if (ref != d[r] || e_ref != ea[r]) {
            if (fails < 10) fprintf(stderr, "%s slot %d row %d: dot %lld/%lld grid %d/%d\n", what, slot, r, (long long)d[r], (long long)ref, ea[r], e_ref);
            fails++;
        }
        rows_checked++;
    }
}

int main(void) {
    const int NE = 5, K = 3;
    static const int NBS[2] = {2, 112};
    unsigned long err_cases = 0, err_set = 0;
    for (int wi = 0; wi < 2; wi++) {
        int cols = 32 * NBS[wi], rows = 37, rows2 = 21; /* w1, w3: rows x cols; w2: rows2 x rows... widths a multiple of 32 */
        int cols2 = 64;                                  /* w2's width (its activation's): 2 blocks */
        struct tensor w[5][3];
        uint64_t table[5 * 3 * 3];
        for (int e = 0; e < NE; e++)
            for (int m = 0; m < 3; m++) {
                int packed = (e + m) % 2;
                w[e][m] = m < 2 ? make(rows, cols, packed) : make(rows2, cols2, packed);
                table[3 * (3 * e + m)] = (uint64_t)(uintptr_t)(packed ? (void *)w[e][m].pk : (void *)w[e][m].dbl);
                table[3 * (3 * e + m) + 1] = (uint64_t)(uintptr_t)w[e][m].wse;
                table[3 * (3 * e + m) + 2] = (uint64_t)packed;
            }
        int32_t *lat = malloc(4 * (size_t)cols);
        int16_t *lxse = malloc(2 * (size_t)(cols / 32));
        uint32_t *lpl = malloc(12 * (size_t)(cols / 4));
        for (int i = 0; i < cols; i++) lat[i] = (int32_t)(next() % 458753) - 229376;
        for (int b = 0; b < cols / 32; b++) lxse[b] = (int16_t)((int)(next() % 9) - 4);
        emu_planes(lat, cols, 1, lpl);
        int32_t *act = malloc(4 * (size_t)K * (size_t)cols2);
        int16_t *axse = malloc(2 * (size_t)K * (size_t)(cols2 / 32));
        uint32_t *apl = malloc(12 * (size_t)K * (size_t)(cols2 / 4));
        for (int i = 0; i < K * cols2; i++) act[i] = (int32_t)(next() % 458753) - 229376;
        for (int b = 0; b < K * (cols2 / 32); b++) axse[b] = (int16_t)((int)(next() % 9) - 4);
        emu_planes(act, cols2, K, apl);
        for (int sc = 0; sc < 3; sc++) {
            int32_t sel[3] = {4, 0, 2};
            if (sc == 1) sel[2] = 4;            /* a slot repeated */
            if (sc == 2) sel[1] = NE;           /* an id out of range */
            int64_t *d0 = malloc(8 * (size_t)K * rows), *d1 = malloc(8 * (size_t)K * rows), *d2 = malloc(8 * (size_t)K * rows2);
            int32_t *e0 = malloc(4 * (size_t)K * rows), *e1 = malloc(4 * (size_t)K * rows), *e2 = malloc(4 * (size_t)K * rows2);
            memset(d0, 0x5A, 8 * (size_t)K * rows); memset(d1, 0x5A, 8 * (size_t)K * rows); memset(d2, 0x5A, 8 * (size_t)K * rows2);
            memset(e0, 0x5A, 4 * (size_t)K * rows); memset(e1, 0x5A, 4 * (size_t)K * rows); memset(e2, 0x5A, 4 * (size_t)K * rows2);
            uint32_t sp = 0;
            uint64_t hi = 0;
            int errs = 0, errs2 = 0;
            emu_k3pda_sel(table, sel, K, NE, 0, rows, cols, rows, lpl, lat, lxse, d0, e0, d1, e1, &sp, &hi, &errs);
            emu_k3pda_sel(table, sel, K, NE, 1, rows2, cols2, rows2, apl, act, axse, d2, e2, d2, e2, &sp, &hi, &errs2);
            for (int s = 0; s < K; s++) {
                int e = sel[s];
                if (e < 0 || e >= NE) {
                    /* untouched: still the poison */
                    for (int r = 0; r < rows; r++)
                        if (d0[s * rows + r] != (int64_t)0x5A5A5A5A5A5A5A5Allu) { fails++; break; }
                    continue;
                }
                check_rows(&w[e][0], rows, cols, lat, lxse, d0 + s * rows, e0 + s * rows, "batch 1 w1", s);
                check_rows(&w[e][1], rows, cols, lat, lxse, d1 + s * rows, e1 + s * rows, "batch 1 w3", s);
                check_rows(&w[e][2], rows2, cols2, act + s * cols2, axse + s * (cols2 / 32), d2 + s * rows2, e2 + s * rows2, "batch 2 w2", s);
            }
            if (sc == 2) {
                err_cases += 2;
                err_set += (errs != 0) + (errs2 != 0);
            } else if (errs || errs2) {
                fprintf(stderr, "case %d: an error flag with every id in range\n", sc);
                fails++;
            }
            free(d0); free(d1); free(d2); free(e0); free(e1); free(e2);
        }
        free(lat); free(lxse); free(lpl); free(act); free(axse); free(apl);
    }
    printf("K3PDAS: %lu rows, %lu fail, %lu of %lu error flags as expected\n", rows_checked, fails, err_set, err_cases);
    return fails || err_set != err_cases || !err_cases ? 1 : 0;
}
