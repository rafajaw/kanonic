/* check_dsa.c: the DSA indexer's scores (the header's k3q_dsa_score and kernel K19) against the Rust
 * machine and the §11 domain, on the vectors tests/exact.rs writes from the machine's own arithmetic.
 *
 *   check_dsa <dsa_vectors.bin>    prints "S: R score sets (P positions, F flagged) ..." and "DSA_FAILS: F"; exit 0 only if F = 0
 *
 * The file: "K3QDS1\0\0", then records, each a tag byte (0 ends the file):
 *   'S'  u32 heads, d, n; q (heads·d i32); w (heads i32); the keys (n·d i32); expected: n scores (i64, 0 where flagged)
 *        and n flags (u8: 1 where the checked scorer refused: a key outside the §11 domain, or a score past i64)
 *
 * Each record: the header, position by position; with -DK3Q_EMULATE also kernel K19 run on the CPU (or, linked with the
 * CUDA shim, on a GPU), its outputs poisoned first. A flag must match exactly (the device's count against the machine's).
 *
 * **The coverage boundary:** K19 reports one launch-wide refusal count; `dsa_scores` requires zero before it
 * returns any scores. The S records carry one expected flag per position and the header's checks compare flags per row,
 * but K19's own check compares their SUM and the scores at the expected valid positions. Swapping two equally flagged
 * rows changes nothing; moving a flag from an invalid row to a valid row with the same observable (0) score changes
 * neither the sum nor the scores. The pair/singleton control (counts 1, 1, 0) distinguishes the two named boundary
 * keys; no general per-row attribution is claimed. Reopen per-position output only if a future caller needs to
 * diagnose individual rows after a refusal. */
#include "k3q_exact.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef K3Q_EMULATE
void emu_dsa_scores(const int32_t *q, const int32_t *w, const int32_t *keys, int n, int heads, int d, int64_t *scores, uint64_t *err);
#endif

static unsigned char *buf;
static size_t len, pos;

static void need(size_t n) {
    if (pos + n > len) {
        fprintf(stderr, "check_dsa: truncated vectors at %zu\n", pos);
        exit(2);
    }
}
static uint8_t rd_u8(void) { need(1); return buf[pos++]; }
static uint32_t rd_u32(void) { uint32_t v; need(4); memcpy(&v, buf + pos, 4); pos += 4; return v; }
static void rd(void *dst, size_t n) { need(n); memcpy(dst, buf + pos, n); pos += n; }
static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) { fprintf(stderr, "check_dsa: out of memory\n"); exit(2); } return p; }

static long fails;
static void fail(const char *what, long rec, long idx) {
    if (fails++ < 10) fprintf(stderr, "S record %ld: %s differs (at %ld)\n", rec, what, idx);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: check_dsa <dsa_vectors.bin>\n");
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
    buf = xmalloc(len);
    if (fread(buf, 1, len, f) != len) {
        fprintf(stderr, "check_dsa: read failed\n");
        return 2;
    }
    fclose(f);
    need(8);
    if (memcmp(buf, "K3QDS1\0\0", 8) != 0) {
        fprintf(stderr, "check_dsa: not a DSA vectors file\n");
        return 2;
    }
    pos = 8;
    long rec = 0, positions = 0, flagged = 0;
    for (;;) {
        uint8_t tag = rd_u8();
        if (tag == 0) break;
        if (tag != 'S') {
            fprintf(stderr, "check_dsa: unexpected tag %u\n", tag);
            return 2;
        }
        rec++;
        int heads = (int)rd_u32(), d = (int)rd_u32(), n = (int)rd_u32();
        int32_t *q = xmalloc(4 * (size_t)heads * d), *w = xmalloc(4 * (size_t)heads), *k = xmalloc(4 * (size_t)n * d);
        int64_t *want = xmalloc(8 * (size_t)n), *got = xmalloc(8 * (size_t)n);
        uint8_t *wflag = xmalloc((size_t)n);
        rd(q, 4 * (size_t)heads * d);
        rd(w, 4 * (size_t)heads);
        rd(k, 4 * (size_t)n * d);
        rd(want, 8 * (size_t)n);
        rd(wflag, (size_t)n);
        long nflag = 0;
        for (int s = 0; s < n; s++) nflag += wflag[s];
        positions += n;
        flagged += nflag;
        /* the header, position by position */
        for (int s = 0; s < n; s++) {
            int err = 0;
            int64_t v = k3q_dsa_score(q, w, k + (size_t)s * d, heads, d, &err);
            if (err != wflag[s]) { fail("a bound flag (header)", rec, s); break; }
            if (!err && v != want[s]) { fail("a score (header)", rec, s); break; }
        }
#ifdef K3Q_EMULATE
        {
            uint64_t err = 0xA5A5A5A5u;
            for (int s = 0; s < n; s++) got[s] = (int64_t)0x5A5A5A5A5A5A5A5Aull; /* poisoned */
            emu_dsa_scores(q, w, k, n, heads, d, got, &err);
            if ((long)err != nflag) fail("the bound count (K19)", rec, -1);
            for (int s = 0; s < n; s++)
                if (!wflag[s] && got[s] != want[s]) { fail("a score (K19)", rec, s); break; }
        }
#endif
        free(q); free(w); free(k); free(want); free(got); free(wflag);
    }
    if (pos != len) {
        fprintf(stderr, "check_dsa: %zu trailing bytes\n", len - pos);
        return 2;
    }
    printf("S: %ld score sets (%ld positions, %ld flagged: a domain refusal or the i64 bound), %ld fail\n", rec, positions, flagged, fails);
    printf("DSA_FAILS: %ld\n", fails);
    return fails ? 1 : 0;
}
