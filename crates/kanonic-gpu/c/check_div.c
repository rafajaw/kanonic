/* check_div.c: the header's fast division and its one-division KF19 fit
 * against independent references, over random and edge inputs. Exit 0 only with 0 differences.
 *
 *   gcc -O2 -std=c11 -o check_div check_div.c && ./check_div [millions]
 *
 * The references are written HERE, not taken from the header: the bit-at-a-time division and the bit-at-a-time bit
 * length (the header's earlier code, restated), and the KF19 fit as eight divisions through the header's
 * k3q_div_rne (whose own division the first check covers). The fast path is also required to TAKE every input in its
 * range (d < 2^64 and n.hi < d): a decline there is counted as a failure, because a fast path that falls back costs
 * time and is invisible to every value check. */
#include <stdio.h>
#include <stdlib.h>

#include "k3q_exact.h"

static uint64_t rng = 0x9e3779b97f4a7c15u;
static uint64_t next64(void) {
    uint64_t z = (rng += 0x9e3779b97f4a7c15u);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return z ^ (z >> 31);
}
/* A random value of exactly `bits` bits (0 for bits = 0). */
static k3q_i128 rand_bits(int bits) {
    k3q_i128 v = {next64(), next64()};
    if (bits <= 0) {
        v.lo = v.hi = 0;
        return v;
    }
    if (bits <= 64) {
        v.hi = 0;
        v.lo = bits == 64 ? v.lo : v.lo & (((uint64_t)1 << bits) - 1);
        v.lo |= (uint64_t)1 << (bits - 1);
    } else {
        v.hi = bits == 128 ? v.hi : v.hi & (((uint64_t)1 << (bits - 64)) - 1);
        v.hi |= (uint64_t)1 << (bits - 65);
    }
    return v;
}

static int ref_bitlen64(uint64_t x) {
    int n = 0;
    while (x) {
        n++;
        x >>= 1;
    }
    return n;
}
static int ref_ubitlen(k3q_i128 a) { return a.hi ? 64 + ref_bitlen64(a.hi) : ref_bitlen64(a.lo); }

static void ref_udivmod(k3q_i128 n, k3q_i128 d, k3q_i128 *q, k3q_i128 *r) {
    k3q_i128 qq = {0, 0}, rr = {0, 0};
    for (int i = ref_ubitlen(n) - 1; i >= 0; i--) {
        rr = k3q_shl(rr, 1);
        rr.lo |= i >= 64 ? (n.hi >> (i - 64)) & 1 : (n.lo >> i) & 1;
        if (k3q_ucmp(rr, d) >= 0) {
            rr = k3q_sub(rr, d);
            if (i >= 64) qq.hi |= (uint64_t)1 << (i - 64);
            else qq.lo |= (uint64_t)1 << i;
        }
    }
    *q = qq;
    *r = rr;
}

static long fails = 0, declines = 0, checked_div = 0, checked_fit = 0, checked_bl = 0, fit_ties = 0, fit_neg = 0, fit_sat = 0;

static void one_div(k3q_i128 n, k3q_i128 d) {
    if (k3q_is_zero(d)) return;
    k3q_i128 q1, r1, q2, r2;
    int err = 0;
    k3q_udivmod128(n, d, &q1, &r1, &err);
    ref_udivmod(n, d, &q2, &r2);
    checked_div++;
    if (err || !k3q_eq(q1, q2) || !k3q_eq(r1, r2)) {
        if (fails++ < 10)
            fprintf(stderr, "DIV n=%016llx%016llx d=%016llx%016llx: q %016llx%016llx vs %016llx%016llx\n", (unsigned long long)n.hi,
                    (unsigned long long)n.lo, (unsigned long long)d.hi, (unsigned long long)d.lo, (unsigned long long)q1.hi,
                    (unsigned long long)q1.lo, (unsigned long long)q2.hi, (unsigned long long)q2.lo);
    }
    if (d.hi == 0 && n.hi < d.lo) {
        uint64_t qf, rf;
        if (!k3q_udiv128_64(n, d.lo, &qf, &rf)) {
            if (declines++ < 10)
                fprintf(stderr, "DECLINE n=%016llx%016llx d=%016llx\n", (unsigned long long)n.hi, (unsigned long long)n.lo,
                        (unsigned long long)d.lo);
        }
    }
}

/* The reference fit: candidate 0 through div_rne, then the eight divisions (the header's _ref, which is the earlier
 * loop kept verbatim). */
static void one_fit(k3q_i128 n, k3q_i128 d, int k) {
    if (k3q_is_neg(d) || k3q_is_zero(d)) return;
    int e1 = 0, e2 = 0;
    uint64_t s1 = 0, s2 = 0;
    int64_t q0a, q0b;
    int32_t a = k3q_kf19_encode_div_q0(n, d, k, &s1, &q0a, &e1);
    q0b = k >= 0 ? k3q_div_rne(n, d, (unsigned)k, &e2) : k3q_div_rne(n, k3q_shl(d, (unsigned)(-k)), 0, &e2);
    int32_t b = k3q_kf19_encode_div_ref(n, d, k, &s2, &e2);
    checked_fit++;
    if (k3q_is_neg(n)) fit_neg++;
    if (s2) fit_sat++;
    if (e1 != e2 || (!e2 && (a != b || s1 != s2 || q0a != q0b))) {
        if (fails++ < 10)
            fprintf(stderr, "FIT n=%016llx%016llx d=%016llx k=%d: %d/%lld/%llu/%d vs %d/%lld/%llu/%d\n", (unsigned long long)n.hi,
                    (unsigned long long)n.lo, (unsigned long long)d.lo, k, a, (long long)q0a, (unsigned long long)s1, e1, b,
                    (long long)q0b, (unsigned long long)s2, e2);
    }
}

static k3q_i128 neg(k3q_i128 a) {
    k3q_i128 z = {0, 0};
    return k3q_sub(z, a);
}

int main(int argc, char **argv) {
    long m = argc > 1 ? atol(argv[1]) : 1;
    /* bit length: every power of two and its neighbours, and random values */
    for (int i = 0; i < 64; i++) {
        uint64_t p = (uint64_t)1 << i, c[3] = {p, p - 1, p + 1};
        for (int j = 0; j < 3; j++) {
            checked_bl++;
            if (k3q_bitlen64(c[j]) != ref_bitlen64(c[j]) && fails++ < 10) fprintf(stderr, "BITLEN %llx\n", (unsigned long long)c[j]);
        }
    }
    for (long i = 0; i < 1000000; i++) {
        uint64_t x = next64() >> (next64() % 64);
        checked_bl++;
        if (k3q_bitlen64(x) != ref_bitlen64(x) && fails++ < 10) fprintf(stderr, "BITLEN %llx\n", (unsigned long long)x);
    }
    checked_bl++;
    if (k3q_bitlen64(~(uint64_t)0) != 64 || k3q_bitlen64(0) != 0) fails++;

    /* division: random bit lengths of n (1..127) and d (1..127), m million pairs */
    for (long i = 0; i < m * 1000000; i++) {
        int bn = 1 + (int)(next64() % 127), bd = 1 + (int)(next64() % 127);
        if (i & 1) bd = 1 + (int)(next64() % 64); /* half the pairs in the fast path's divisor range */
        one_div(rand_bits(bn), rand_bits(bd));
    }
    /* division edges */
    uint64_t ds[] = {1, 2, 3, 0xffffffffu, 0x100000000u, 0x100000001u, ((uint64_t)1 << 63), ((uint64_t)1 << 63) + 1, ~(uint64_t)0,
                     ~(uint64_t)0 - 1, 0x8000000000000001u, 0x00000001ffffffffu};
    for (unsigned i = 0; i < sizeof ds / sizeof ds[0]; i++) {
        uint64_t d = ds[i];
        k3q_i128 dd = {d, 0};
        k3q_i128 ns[10];
        ns[0] = (k3q_i128){0, 0};
        ns[1] = (k3q_i128){d - 1, 0};
        ns[2] = (k3q_i128){d, 0};
        ns[3] = (k3q_i128){~(uint64_t)0, d - 1};         /* the largest n the fast path takes */
        ns[4] = (k3q_i128){0, d - 1};
        ns[5] = (k3q_i128){0, d};                        /* n.hi == d: the quotient is 2^64, out of the fast range */
        ns[6] = (k3q_i128){~(uint64_t)0, ~(uint64_t)0 >> 1};
        ns[7] = k3q_umul64(d, 0x123456789abcdefu);       /* an exact multiple */
        ns[8] = k3q_add(k3q_umul64(d, ~(uint64_t)0 >> 3), (k3q_i128){d - 1, 0}); /* r = d - 1 */
        ns[9] = (k3q_i128){next64(), next64() % d};
        for (int j = 0; j < 10; j++) one_div(ns[j], dd);
    }

    /* the KF19 fit: random n (both signs, 1..100 bits), d (1..64 bits), k in -40..60 */
    for (long i = 0; i < m * 1000000; i++) {
        int bd = 1 + (int)(next64() % 64), k = (int)(next64() % 101) - 40, bn;
        if (i & 1) {
            bn = 1 + (int)(next64() % 100);
        } else {
            /* half aimed at Q = n·2^k / d of 0..24 bits: the candidates that fit, the boundaries and the rail */
            bn = bd + (int)(next64() % 25) - k;
            if (bn < 1) bn = 1;
            if (bn > 100) bn = 100;
        }
        k3q_i128 n = rand_bits(bn), d = rand_bits(bd);
        if (next64() & 1) n = neg(n);
        one_fit(n, d, k);
    }
    /* the fit at every x boundary and at exact halves: d a power of two (Q exact), n around 32767·2^x with low bits
     * 0, h - 1, h, h + 1, 2^x - 1, both signs */
    for (int x = 0; x <= K3Q_KF19_X_MAX + 1; x++) {
        for (int base = 32760; base <= 32775; base++) {
            for (int sh = 0; sh < 6; sh++) {
                int64_t h = x ? ((int64_t)1 << (x - 1)) : 0, top = x ? ((int64_t)1 << x) - 1 : 0;
                int64_t lows[5] = {0, h ? h - 1 : 0, h, h + 1, top};
                for (int li = 0; li < 5; li++) {
                    for (int sg = 0; sg < 2; sg++) {
                        int64_t v = (int64_t)base * ((int64_t)1 << x) + lows[li];
                        k3q_i128 n = k3q_from_i64(sg ? -v : v);
                        k3q_i128 d = {(uint64_t)1 << sh, 0};
                        /* Q = n·2^k / 2^sh: k = sh gives Q = n exactly */
                        one_fit(n, d, sh);
                        if (lows[li] == h && x) fit_ties++;
                        /* and with a remainder just above / below the half: an odd divisor */
                        k3q_i128 d3 = {3, 0};
                        one_fit(k3q_add(k3q_mul64(sg ? -v : v, 3), k3q_from_i64(1)), d3, 0);
                        one_fit(k3q_sub(k3q_mul64(sg ? -v : v, 3), k3q_from_i64(1)), d3, 0);
                    }
                }
            }
        }
    }
    /* the fit's guards: a huge shifted divisor (the reference path), a numerator overflow (an error), k extremes */
    {
        k3q_i128 d = rand_bits(64), n = rand_bits(40);
        one_fit(n, d, -70);
        one_fit(n, d, 100);
        one_fit(neg(n), d, -63);
        one_fit(rand_bits(126), (k3q_i128){7, 0}, 3);
    }
    printf("BITLEN %ld checked; DIV %ld checked, %ld fast-path declines in range; FIT %ld checked (%ld negative, %ld saturated, %ld "
           "exact-half cases)\n",
           checked_bl, checked_div, declines, checked_fit, fit_neg, fit_sat, fit_ties);
    printf("DIV_FAILS: %ld\n", fails + declines);
    return fails + declines ? 1 : 0;
}
