/* check_k3dp.c: the header's byte-plane dp4a block sum against the
 * int32 block sum it replaces (k3q_mxfp4_block_sum_packed, checked against the machine by the K3P vectors), and its two
 * parts against independent references written here: the code decode over ALL 65,536 16-bit words against the E2M1
 * table, and the balanced split over every Â in [-229,376, 229,376]. Exit 0 only with 0 differences.
 *
 *   gcc -O2 -std=c11 -o check_k3dp check_k3dp.c && ./check_k3dp [millions of random blocks]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "k3q_exact.h"

static uint64_t rng = 0x6a10d0a4u;
static uint64_t next64(void) {
    uint64_t z = (rng += 0x9e3779b97f4a7c15u);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return z ^ (z >> 31);
}

static long fails = 0;

int main(int argc, char **argv) {
    long m = argc > 1 ? atol(argv[1]) : 1;
    static const int MAG[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    /* 1. the decode, every 16-bit word */
    long dec = 0;
    for (uint32_t w = 0; w < 65536; w++) {
        uint32_t c = k3q_codes4(w);
        for (int k = 0; k < 4; k++) {
            uint32_t n = (w >> (4 * k)) & 15u;
            int want = (n & 8) ? -MAG[n & 7] : MAG[n & 7];
            int got = (int8_t)(uint8_t)(c >> (8 * k));
            dec++;
            if (got != want && fails++ < 10) fprintf(stderr, "DECODE w=%04x code %d: %d want %d\n", w, k, got, want);
        }
    }
    /* 2. the balanced split, every Â in range */
    long spl = 0;
    for (int32_t a = -229376; a <= 229376; a++) {
        int32_t a0, a1, a2;
        k3q_ahat_digits(a, &a0, &a1, &a2);
        spl++;
        if ((a0 < -128 || a0 > 127 || a1 < -128 || a1 > 127 || a2 < -4 || a2 > 4 || a0 + 256 * a1 + 65536 * a2 != a) && fails++ < 10)
            fprintf(stderr, "SPLIT %d: %d %d %d\n", a, a0, a1, a2);
    }
    /* 3. the block sum: random blocks, and the edges (every Â at ±229,376; digit carries at ±128, ±32,768) */
    long blk = 0;
    static const int32_t EDGE[] = {229376, -229376, 128, -128, 127, -127, 129, -129, 32768, -32768, 32767, -32895, 65535, -65536, 0};
    int ne = (int)(sizeof EDGE / sizeof EDGE[0]);
    for (long i = 0; i < m * 1000000 + 4 * ne; i++) {
        uint8_t bytes[16];
        int32_t ahat[32];
        for (int k = 0; k < 16; k++) bytes[k] = (uint8_t)next64();
        long mode = i < 4 * ne ? i % 4 : (long)(next64() % 4);
        for (int j = 0; j < 32; j++) {
            if (i < 4 * ne) ahat[j] = mode == 0 ? EDGE[i / 4] : mode == 1 ? -EDGE[i / 4] : mode == 2 ? (j & 1 ? EDGE[i / 4] : -EDGE[i / 4]) : EDGE[(i / 4 + j) % ne];
            else if (mode == 0) ahat[j] = (int32_t)(next64() % 458753) - 229376;
            else if (mode == 1) ahat[j] = (next64() & 1) ? 229376 : -229376;
            else if (mode == 2) ahat[j] = (int32_t)(next64() % 513) - 256;
            else ahat[j] = EDGE[next64() % (uint64_t)ne];
        }
        uint32_t p0[8], p1[8], p2[8];
        k3q_ahat_plane_words(ahat, 0, p0);
        k3q_ahat_plane_words(ahat, 1, p1);
        k3q_ahat_plane_words(ahat, 2, p2);
        int64_t want = k3q_mxfp4_block_sum_packed(bytes, ahat);
        int64_t got = k3q_mxfp4_block_sum_dp4a(bytes, p0, p1, p2);
        uint32_t w4[4];
        memcpy(w4, bytes, 16);
        int64_t gotw = k3q_mxfp4_block_sum_dp4a_w(w4, p0, p1, p2);
        blk++;
        if ((got != want || gotw != want) && fails++ < 10)
            fprintf(stderr, "BLOCK %ld: %lld / %lld (words) want %lld\n", i, (long long)got, (long long)gotw, (long long)want);
    }
    printf("K3DP: %ld codes decoded, %ld splits, %ld blocks checked\n", dec, spl, blk);
    printf("K3DP_FAILS: %ld\n", fails);
    return fails ? 1 : 0;
}
