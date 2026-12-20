/* check_kvstore.c: K22 (the MLA cache's fixed-base KF19 stores, emulated: emu_kernels.cpp) against a sequential
 * reference written here from the header's k3q_kf19_encode (held to the machine by the KF19 vectors) and the machine's
 * own pre-clamp formula, (double)|dot| · exp2(grid) (model.rs's encode_cache_row and store_kv): the values, the wide copy,
 * and the four words (the two pre-clamp maxima as f64 bits, 0 for a row with none; the saturations; the stored maxima).
 *   check_kvstore   prints "KVSTORE: C cases (V values), F fail"; exit 0 only if F = 0
 * Cases at 1, 3 and 64 blocks:
 * - the cache row's shape (one head of 512 + 64) and the kv store's (96 heads of 128 + 128);
 * - an odd shape (3 heads of 5 + 7) with two bases; two heads of k values alone, and of v values alone (the other
 *   maximum's word stays 0);
 * - dots from 0 to INT64_MIN and INT64_MAX, grids from -60 to 60 (saturations at the rail), all-zero heads. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "k3q_exact.h"

void emu_kv_store(const int64_t *dots, const int32_t *grids, int h_n, int dn, int dvh, int base_k, int base_v, int32_t *out_k,
                  int32_t *out_v, int64_t *out_wide, unsigned blocks, uint64_t *words);

static uint64_t rng = 0xDA3E39CB94B95BDBull;
static uint64_t next(void) {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return rng >> 11;
}

int main(void) {
    static const int SH[5][5] = {{1, 512, 64, -13, -13}, {96, 128, 128, -13, -13}, {3, 5, 7, -13, -10}, {2, 9, 0, -13, -13}, {2, 0, 9, -13, -13}};
    static const unsigned BL[3] = {1, 3, 64};
    unsigned long cases = 0, values = 0, fails = 0;
    for (int si = 0; si < 5; si++) {
        int h_n = SH[si][0], dn = SH[si][1], dvh = SH[si][2], bk = SH[si][3], bv = SH[si][4], w = dn + dvh, n = h_n * w;
        for (int form = 0; form < 3; form++) {
            int64_t *dots = malloc(8 * (size_t)n);
            int32_t *grids = malloc(4 * (size_t)n);
            for (int i = 0; i < n; i++) {
                int bits = (int)(next() % 64);
                int64_t m = bits ? (int64_t)((next() << 11 ^ next()) >> (64 - bits)) : 0;
                dots[i] = (next() & 1) ? m : -m;
                grids[i] = form == 0 ? -20 + (int32_t)(next() % 10) : (int32_t)(next() % 121) - 60;
                if (form == 2 && i / w == 0) dots[i] = 0;                    /* an all-zero first head */
            }
            if (form == 1) {
                dots[0] = INT64_MIN;
                dots[n - 1] = INT64_MAX;
            }
            /* The reference, value by value. */
            int32_t *rk = calloc((size_t)(h_n * dn) + 1, 4), *rv = calloc((size_t)(h_n * dvh) + 1, 4);
            double fk = 0.0, fv = 0.0;
            uint32_t km = 0, vm = 0;
            uint64_t rs = 0;
            int e = 0;
            for (int i = 0; i < n; i++) {
                int h = i / w, d = i % w;
                uint64_t m = dots[i] < 0 ? (uint64_t)0 - (uint64_t)dots[i] : (uint64_t)dots[i];
                double mag = (double)m * exp2((double)grids[i]);
                int32_t v = k3q_kf19_encode(k3q_from_i64(dots[i]), grids[i], d < dn ? bk : bv, &rs, &e);
                uint32_t a = (uint32_t)(v < 0 ? -v : v);
                if (d < dn) {
                    rk[h * dn + d] = v;
                    if (a > km) km = a;
                    if (mag > fk) fk = mag;
                } else {
                    rv[h * dvh + d - dn] = v;
                    if (a > vm) vm = a;
                    if (mag > fv) fv = mag;
                }
            }
            for (int bi = 0; bi < 3; bi++) {
                unsigned blocks = BL[bi];
                int32_t *ok_ = malloc(4 * (size_t)(h_n * dn) + 4), *ov = malloc(4 * (size_t)(h_n * dvh) + 4);
                int64_t *owide = malloc(8 * (size_t)(h_n * dn) + 8);
                memset(ok_, 0xA5, 4 * (size_t)(h_n * dn));
                memset(ov, 0xA5, 4 * (size_t)(h_n * dvh));
                uint64_t w[4];
                emu_kv_store(dots, grids, h_n, dn, dvh, bk, bv, ok_, ov, owide, blocks, w);
                double gfk, gfv;
                memcpy(&gfk, &w[0], 8);
                memcpy(&gfv, &w[1], 8);
                int bad = memcmp(ok_, rk, 4 * (size_t)(h_n * dn)) || memcmp(ov, rv, 4 * (size_t)(h_n * dvh)) || gfk != fk || gfv != fv ||
                          (uint32_t)w[3] != km || (uint32_t)(w[3] >> 32) != vm || w[2] != rs;
                for (int i = 0; i < h_n * dn && !bad; i++) bad = owide[i] != (int64_t)rk[i];
                if (bad) {
                    if (fails < 10) fprintf(stderr, "shape %d form %d blocks %u: differs (sat %llu/%llu)\n", si, form, blocks,
                                            (unsigned long long)w[2], (unsigned long long)rs);
                    fails++;
                }
                cases++;
                values += (unsigned long)n;
                free(ok_); free(ov); free(owide);
            }
            free(dots); free(grids); free(rk); free(rv);
        }
    }
    printf("KVSTORE: %lu cases (%lu values), %lu fail\n", cases, values, fails);
    return fails ? 1 : 0;
}
