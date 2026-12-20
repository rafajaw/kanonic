/* check_k2f.c: K2F (the AF1 store in ONE launch) against K2M (three) on the vectors where they could part: the device's
 * alignment limit. K2M aligns every row to the finest nonzero grid and raises its error flag when a row's bit length plus
 * its shift passes 127 bits; K2F must raise it in exactly the same vectors. Where neither raises it, every output word
 * must be equal: the values, the base, the saturations, the observation (the aligned amax, the finest grid). K2M is the
 * anchor here: on the vectors the machine can store, tests/exact.rs holds both to the machine.
 *
 *   check_k2f     prints "K2F_EDGE: C cases (E with the error flag, Z without), F fail"; exit 0 only if F = 0 and
 *                 both E and Z are positive
 *
 * The cases, at G = 1, 2, 7 and 64 blocks: two rows, the finest at grid 0 and a row d at grid S with
 * bitlen|d| + S in {126, 127, 128, 129}, |d| a power of two, one more, or all ones below the next power, for bit lengths
 * 1, 2, 17, 40, 63 and INT64_MIN's 64, alone and among small random rows, at n = 2, 257 and 7,168; then random vectors
 * with wide grids (-60 ... 140), zero rows and all-zero vectors. Built with emu_kernels.cpp (the kernels on the CPU). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void emu_to_af1_multi(const int64_t *dots, const int32_t *grids, int n, int G, int32_t *out, int32_t *base, uint64_t *sat,
                      uint64_t *amax_lo, uint64_t *amax_hi, int32_t *gmin, int *err);
void emu_to_af1_fused(const int64_t *dots, const int32_t *grids, int n, int G, int32_t *out, int32_t *base, uint64_t *sat,
                      uint64_t *amax_lo, uint64_t *amax_hi, int32_t *gmin, int *err);

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint64_t next(void) {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return rng >> 11;
}

static unsigned long cases, with_err, without_err, fails;

static void one(const int64_t *d, const int32_t *g, int n, const char *what) {
    static const int GS[4] = {1, 2, 7, 64};
    int32_t *o1 = malloc(4 * (size_t)n), *o2 = malloc(4 * (size_t)n);
    for (int gi = 0; gi < 4; gi++) {
        int32_t b1, b2, m1, m2;
        uint64_t s1, s2, l1, l2, h1, h2;
        int e1, e2;
        memset(o1, 0xA5, 4 * (size_t)n);
        memset(o2, 0x5A, 4 * (size_t)n);
        emu_to_af1_multi(d, g, n, GS[gi], o1, &b1, &s1, &l1, &h1, &m1, &e1);
        emu_to_af1_fused(d, g, n, GS[gi], o2, &b2, &s2, &l2, &h2, &m2, &e2);
        int bad = (e1 != 0) != (e2 != 0);
        if (!e1 && !bad)
            bad = memcmp(o1, o2, 4 * (size_t)n) || b1 != b2 || s1 != s2 || l1 != l2 || h1 != h2 || m1 != m2;
        if (bad) {
            if (fails < 10)
                fprintf(stderr, "%s (n %d, G %d): K2M err %d base %d sat %llu gmin %d | K2F err %d base %d sat %llu gmin %d\n", what, n,
                        GS[gi], e1, b1, (unsigned long long)s1, m1, e2, b2, (unsigned long long)s2, m2);
            fails++;
        }
        cases++;
        if (e1) with_err++;
        else without_err++;
    }
    free(o1);
    free(o2);
}

int main(void) {
    static const int NS[3] = {2, 257, 7168};
    static const int BITS[6] = {1, 2, 17, 40, 63, 64};
    for (int ni = 0; ni < 3; ni++) {
        int n = NS[ni];
        int64_t *d = malloc(8 * (size_t)n);
        int32_t *g = malloc(4 * (size_t)n);
        for (int bi = 0; bi < 6; bi++) {
            int B = BITS[bi];
            for (int form = 0; form < 3; form++) {
                if (B == 64 && form > 0) continue; /* INT64_MIN alone has 64 bits */
                int64_t m;
                if (B == 64) m = INT64_MIN;
                else if (form == 0) m = (int64_t)1 << (B - 1);                      /* a power of two: ⌈log2⌉ = B − 1 */
                else if (form == 1) m = B > 1 ? ((int64_t)1 << (B - 1)) + 1 : 1;   /* one more */
                else m = B < 63 ? ((int64_t)1 << B) - 1 : INT64_MAX;               /* all ones */
                for (int tot = 126; tot <= 129; tot++) {
                    for (int among = 0; among < 2; among++) {
                        for (int i = 0; i < n; i++) {
                            d[i] = among ? (int64_t)(next() % 2001) - 1000 : 0;
                            g[i] = among ? (int32_t)(next() % 8) : 0;
                        }
                        d[0] = 1;
                        g[0] = 0;
                        d[n - 1] = (next() & 1) ? m : (m == INT64_MIN ? m : -m);
                        g[n - 1] = tot - B;
                        char what[96];
                        snprintf(what, sizeof what, "edge bits %d form %d total %d %s", B, form, tot, among ? "among rows" : "alone");
                        one(d, g, n, what);
                    }
                }
            }
        }
        free(d);
        free(g);
    }
    /* Random wide vectors: grids -60 ... 140, a quarter of the rows zero, some vectors all zero. */
    for (int k = 0; k < 200; k++) {
        int n = 1 + (int)(next() % 700);
        int64_t *d = malloc(8 * (size_t)n);
        int32_t *g = malloc(4 * (size_t)n);
        int zero = k % 17 == 0;
        for (int i = 0; i < n; i++) {
            int bits = (int)(next() % 64);
            uint64_t v = bits ? (next() << 11 ^ next()) >> (64 - bits) : 0;
            d[i] = zero || next() % 4 == 0 ? 0 : ((next() & 1) ? (int64_t)v : -(int64_t)v);
            g[i] = (int32_t)(next() % 201) - 60;
        }
        one(d, g, n, zero ? "random all-zero" : "random wide");
        free(d);
        free(g);
    }
    printf("K2F_EDGE: %lu cases (%lu with the error flag, %lu without), %lu fail\n", cases, with_err, without_err, fails);
    return fails || !with_err || !without_err ? 1 : 0;
}
