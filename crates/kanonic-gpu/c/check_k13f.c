/* check_k13f.c: K13F (the router in ONE launch, its ranking in two stages) against K13M (three launches, every expert
 * ranked against every other) where the machine's records are few: K3.1's 896 experts and other sizes, top k from 1 to
 * 32, with ties ACROSS groups at the k-th place, whole groups tied, and keys at the extremes. Every output must be equal:
 * the scores, the selection in order, the weights, the clamp count, the error flag. K13M is the anchor here; on the
 * machine's own records tests/exact.rs holds both to the machine (check_moe.c).
 *
 *   check_k13f    prints "K13F_EDGE: C cases, T with a tie at the k-th place, F fail"; exit 0 only if F = 0 and T > 0
 *
 * Built with emu_kernels.cpp (the kernels on the CPU). The σ table is a ramp (the arithmetic is the same for any table). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void emu_router_multi(const int64_t *dots, const int32_t *grids, const int64_t *bias, int n, int k, int renorm,
                      const uint16_t *sig, int G, int64_t *r, int32_t *sel, int64_t *w, uint64_t *obs, int *errs);
void emu_router_fused(const int64_t *dots, const int32_t *e_rows, int32_t gbase, const int64_t *bias, int n, int k, int renorm,
                      const uint16_t *sig, int64_t *r, int32_t *sel, int64_t *w, uint64_t *obs, int *errs);

static uint64_t rng = 0x2545F4914F6CDD1Dull;
static uint64_t next(void) {
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    return rng >> 11;
}

int main(void) {
    static uint16_t sig[65536];
    for (int i = 0; i < 65536; i++) sig[i] = (uint16_t)(i >> 1);
    static const int NS[7] = {896, 900, 1024, 128, 17, 8, 1000};
    static const int KS[5] = {16, 1, 8, 32, 2};
    unsigned long cases = 0, ties = 0, fails = 0;
    for (int ni = 0; ni < 7; ni++) {
        int n = NS[ni];
        for (int ki = 0; ki < 5; ki++) {
            int k = KS[ki];
            if (k > n) continue;
            for (int form = 0; form < 6; form++) {
                int64_t *dots = malloc(8 * (size_t)n), *bias = malloc(8 * (size_t)n), *r1 = malloc(8 * (size_t)n), *r2 = malloc(8 * (size_t)n);
                int32_t *grids = malloc(4 * (size_t)n), *er = malloc(4 * (size_t)n);
                int32_t s1[64], s2[64];
                int64_t w1[64], w2[64];
                uint64_t o1 = 0, o2 = 0;
                int e1 = 0, e2 = 0;
                for (int i = 0; i < n; i++) {
                    dots[i] = (int64_t)(next() % (1ull << 36)) - (1ll << 35);
                    grids[i] = -(int32_t)(next() % 30);
                    bias[i] = form == 2 ? 0 : (int64_t)(next() % 4001) - 2000;
                }
                if (form == 1 || form == 2) {
                    /* Equal keys everywhere (form 2: the same dot, grid and no bias): the index decides every place. */
                    for (int i = 0; i < n; i++) {
                        dots[i] = dots[0];
                        grids[i] = grids[0];
                        if (form == 1) bias[i] = bias[0];
                    }
                }
                /* The keys the router ranks: K13M's scores plus the bias (score with K13M first, then tie across groups). */
                emu_router_multi(dots, grids, bias, n, k, 1, sig, 1, r1, s1, w1, &o1, &e1);
                if (form >= 3 && n > k) {
                    /* A tie at the k-th place between two experts in DIFFERENT groups (form 3: the lower index ahead; form 4:
                     * the tie moved to the other end of the array; form 5: three-way, one more just below). */
                    int a = s1[k - 1];
                    int gs = (n + 7) / 8;
                    int b = (a + gs * (1 + (int)(next() % 7))) % n;
                    for (int tries = 0; tries < n && (b == a || b / gs == a / gs); tries++) b = (b + 1) % n;
                    if (b != a && b / gs != a / gs) {
                        bias[b] = r1[a] + bias[a] - r1[b];
                        if (form == 5) {
                            int c = (b + gs) % n;
                            if (c != a && c != b) bias[c] = r1[a] + bias[a] - r1[c];
                        }
                        ties++;
                    }
                }
                for (int i = 0; i < n; i++) er[i] = grids[i] - 37;
                memset(s1, 0x7F, sizeof s1);
                memset(s2, 0x6E, sizeof s2);
                emu_router_multi(dots, grids, bias, n, k, (form & 1), sig, 1, r1, s1, w1, &o1, &e1);
                emu_router_fused(dots, er, 37, bias, n, k, (form & 1), sig, r2, s2, w2, &o2, &e2);
                int bad = memcmp(r1, r2, 8 * (size_t)n) || memcmp(s1, s2, 4 * (size_t)k) || memcmp(w1, w2, 8 * (size_t)k) || o1 != o2 ||
                          e1 != e2;
                if (bad) {
                    if (fails < 10) fprintf(stderr, "n %d k %d form %d: K13F differs from K13M (sel[0] %d/%d)\n", n, k, form, s1[0], s2[0]);
                    fails++;
                }
                cases++;
                free(dots); free(bias); free(r1); free(r2); free(grids); free(er);
            }
        }
    }
    printf("K13F_EDGE: %lu cases, %lu with a tie at the k-th place, %lu fail\n", cases, ties, fails);
    return fails || !ties ? 1 : 0;
}
