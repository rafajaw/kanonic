/* check_k3dp8.c: K3PDA's two-plane form (a group of 32 MXFP8 blocks whose every Â is a multiple of 8, marked by
 * k3q_planes) against the header's sequential row dot (k3q_mxfp4_row_any, held to the machine by the K3P vectors). The
 * rows go through the emulated k3q_planes and K3PDA (emu_kernels.cpp). Cases:
 * - widths of 2, 32, 96, 112 and 128 blocks (a last group of 16 blocks at 112);
 * - every group marked, none, alternate groups, one Â not a multiple of 8 at a group's first or last place, an Â past
 *   two bytes after the division, all-zero groups, Â at ±229,376.
 * The marks are counted from the planes themselves, so a run where nothing was marked cannot pass as a check of the
 * marked form.
 *
 *   check_k3dp8   prints "K3DP8: R rows, M marked groups, U unmarked groups, F fail"; exit 0 only if F = 0, M > 0, U > 0 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "k3q_exact.h"

int64_t emu_mxfp4_row_dp4a(const uint8_t *bytes, const int16_t *w_se, const int32_t *ahat, const int16_t *x_se, int cols,
                           int32_t *e_acc, uint32_t *spread, uint64_t *hits);
void emu_planes(const int32_t *ahat, int n, int vecs, uint32_t *planes);

static uint64_t rng = 0x5DEECE66Dull;
static uint64_t next(void) {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return rng >> 11;
}

int main(void) {
    static const int NB[5] = {2, 32, 96, 112, 128};
    unsigned long rows_checked = 0, marked = 0, unmarked = 0, fails = 0;
    for (int wi = 0; wi < 5; wi++) {
        int nb = NB[wi], cols = 32 * nb, nw = cols / 4, ng = (nw + 255) / 256;
        int32_t *ahat = malloc(4 * (size_t)cols);
        uint32_t *planes = malloc(12 * (size_t)nw);
        int16_t *x_se = malloc(2 * (size_t)nb);
        for (int form = 0; form < 8; form++) {
            for (int i = 0; i < cols; i++) {
                int32_t y = (int32_t)(next() % 57345) - 28672; /* |y| <= 28,672: y·8 within ±229,376 */
                int g = i / 1024;
                int div8 = form == 0 || (form == 2 && g % 2 == 0) || form >= 3;
                ahat[i] = div8 ? 8 * y : (int32_t)(next() % 458753) - 229376;
                if (form == 6 && (i / 32) % 3 == 0) ahat[i] = 0;             /* whole zero blocks */
                if (form == 7) ahat[i] = (next() & 1) ? 229376 : -229376;    /* the extremes, multiples of 8 */
            }
            if (form == 3) ahat[0] = 8 * 5 + 1;                               /* the first group's first place breaks it */
            if (form == 4) ahat[(cols < 1024 ? cols : 1024) - 1] += 3;        /* the first group's last place */
            if (form == 5) ahat[cols - 1] = 8 * 40000;                        /* past two bytes after the division */
            for (int b = 0; b < nb; b++) x_se[b] = (int16_t)((int)(next() % 9) - 4);
            emu_planes(ahat, cols, 1, planes);
            for (int g = 0; g < ng; g++) {
                if (planes[2 * nw + 256 * g] == K3Q_PLANES_DIV8) marked++;
                else unmarked++;
            }
            for (int r = 0; r < 7; r++) {
                uint8_t *bytes = malloc((size_t)cols / 2);
                int16_t *w_se = malloc(2 * (size_t)nb);
                for (int j = 0; j < cols / 2; j++) bytes[j] = (uint8_t)next();
                for (int b = 0; b < nb; b++) w_se[b] = (int16_t)((int)(next() % 13) - 6);
                int32_t e_ref = 0, e_dev = 0;
                uint32_t sp = 0;
                uint64_t hi = 0;
                int64_t ref = k3q_mxfp4_row_any(bytes, 1, w_se, ahat, x_se, cols, &e_ref);
                int64_t dev = emu_mxfp4_row_dp4a(bytes, w_se, ahat, x_se, cols, &e_dev, &sp, &hi);
                if (ref != dev || e_ref != e_dev) {
                    if (fails < 10) fprintf(stderr, "width %d blocks form %d row %d: dot %lld/%lld grid %d/%d\n", nb, form, r,
                                            (long long)dev, (long long)ref, e_dev, e_ref);
                    fails++;
                }
                rows_checked++;
                free(bytes);
                free(w_se);
            }
        }
        free(ahat);
        free(planes);
        free(x_se);
    }
    printf("K3DP8: %lu rows, %lu marked groups, %lu unmarked groups, %lu fail\n", rows_checked, marked, unmarked, fails);
    return fails || !marked || !unmarked ? 1 : 0;
}
