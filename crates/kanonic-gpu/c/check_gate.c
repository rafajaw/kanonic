/* check_gate.c: K23 (the MLA gate, emulated: emu_kernels.cpp) and the header's sequential k3q_af1_to_q69 + the LUT,
 * both against vectors the MACHINE writes (tests/exact.rs: the_mla_gate_matches_the_machine, from ops::sig_gate_q115
 * and the Sites it records).
 *   check_gate FILE   prints "GATE: R records (V values), F fail"; exit 0 only if F = 0
 * The file: u32 R, then the sigmoid LUT (65,536 u16), then R records: u32 n, i32 e, i32 vals[n], u16 want[n],
 * u64 sat (the "af1_q69" saturations), f64 amax (the "af1_q69_preclamp" Site). Each record runs at 1, 3 and 64 blocks. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "k3q_exact.h"

void emu_sig_gate(const int32_t *vals, const int32_t *base, int n, const uint16_t *sig_t, uint16_t *out, unsigned blocks,
                  uint64_t *words);

static void need(FILE *f, void *p, size_t sz, size_t k) {
    if (fread(p, sz, k, f) != k) {
        fprintf(stderr, "check_gate: the vector file is short\n");
        exit(2);
    }
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 2;
    uint32_t R;
    need(f, &R, 4, 1);
    uint16_t *sig = malloc(2 * 65536);
    need(f, sig, 2, 65536);
    unsigned long fails = 0, values = 0;
    static const unsigned BL[3] = {1, 3, 64};
    for (uint32_t r = 0; r < R; r++) {
        uint32_t n;
        int32_t e;
        need(f, &n, 4, 1);
        need(f, &e, 4, 1);
        int32_t *vals = malloc(4 * (size_t)n + 4);
        uint16_t *want = malloc(2 * (size_t)n + 2), *got = malloc(2 * (size_t)n + 2);
        int16_t *q = malloc(2 * (size_t)n + 2);
        uint64_t sat;
        double amax;
        need(f, vals, 4, n);
        need(f, want, 2, n);
        need(f, &sat, 8, 1);
        need(f, &amax, 8, 1);
        /* the header, sequentially */
        uint64_t hs = 0;
        int64_t ha = 0;
        int err = 0;
        k3q_af1_to_q69(vals, (int)n, e, q, &hs, &ha, &err);
        int bad = err != 0 || hs != sat || (double)ha * exp2(-9.0) != amax;
        for (uint32_t i = 0; i < n && !bad; i++) bad = sig[(uint16_t)q[i]] != want[i];
        if (bad) {
            if (fails < 10) fprintf(stderr, "record %u (n %u, e %d): the header differs\n", r, n, e);
            fails++;
        }
        for (int bi = 0; bi < 3; bi++) {
            uint64_t w[3];
            memset(got, 0xA5, 2 * (size_t)n);
            emu_sig_gate(vals, &e, (int)n, sig, got, BL[bi], w);
            int b = memcmp(got, want, 2 * (size_t)n) || w[0] != sat || (double)(int64_t)w[1] * exp2(-9.0) != amax || w[2] != 0;
            if (b) {
                if (fails < 10) fprintf(stderr, "record %u (n %u, e %d) at %u blocks: K23 differs (sat %llu/%llu)\n", r, n, e, BL[bi],
                                        (unsigned long long)w[0], (unsigned long long)sat);
                fails++;
            }
        }
        values += n;
        free(vals); free(want); free(got); free(q);
    }
    fclose(f);
    printf("GATE: %u records (%lu values), %lu fail\n", R, values, fails);
    return fails ? 1 : 0;
}
