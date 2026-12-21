/* check_exact.c: runs k3q_exact.h's K1, K2 and K3 on a vector file written by the Rust machine
 * (crates/kanonic-gpu/tests/exact.rs) and compares every output. Prints per-kernel counts and `EXACT_FAILS: n`.
 * Each K3 record is also run packed (K3P: its codes packed two to a byte, as the checkpoint ships them), and, when
 * emulated, sampled K1 records through the batched kernels K1C and K1D with T = 2 activations, x and −x.
 * Exit 0 when nothing differs, 1 when something does, 2 when the file is not a vector file.
 *
 * File (little-endian): "K3QXV1\0\0", then records, each a tag byte:
 *   1  K1: u32 rows, u32 cols, i32 x_e, i32 x[cols]; per row: i32 e_row, i16 q[cols], i64 dot, i32 grid
 *   2  K2: u32 n, i64 dots[n], i32 grids[n], i32 vals[n], i32 base, u64 sat
 *   3  K3: u32 rows, u32 cols, i32 ahat[cols], i16 x_se[cols/32]; per row: i8 codes[cols], i16 w_se[cols/32],
 *          i64 dot, i32 e_acc
 *   0  end
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "k3q_exact.h"

/* With -DK3Q_EMULATE the three calls go through the CUDA kernels run on the CPU (emu_kernels.cpp), not the header's
 * sequential reference: the same vectors, the same comparison. */
#ifdef K3Q_EMULATE
int64_t emu_dense_dot(const int16_t *q, const int32_t *x, int n);
int32_t emu_to_af1(const int64_t *dots, const int32_t *grids, int n, int32_t *out, uint64_t *sat, int *err);
int64_t emu_mxfp4_row(const int8_t *codes, const int16_t *w_se, const int32_t *ahat, const int16_t *x_se, int cols, int32_t *e_acc);
void emu_k1c_dense(const int16_t *q, const int32_t *x, int rows, int cols, int T, int64_t *dots);
void emu_k1_rows(const int16_t *q, const int32_t *x, int rows, int cols, int64_t *dots);
void emu_k1d_dense(const int16_t *q, const int32_t *x, int rows, int cols, int T, int64_t *dots);
void emu_k1m_dense(const int16_t *q, const int32_t *x, int rows, int cols, int T, int64_t *dots);
int64_t emu_mxfp4_row_dp4a(const uint8_t *bytes, const int16_t *w_se, const int32_t *ahat, const int16_t *x_se, int cols,
                           int32_t *e_acc, uint32_t *spread, uint64_t *hits);
int64_t emu_mxfp4_row_align(const int8_t *codes, const int16_t *w_se, const int32_t *ahat, const int16_t *x_se,
                            int cols, int32_t *e_acc, uint32_t *spread, uint64_t *hits);
void emu_k3pda_many_rows(const uint8_t *packed, const int16_t *w_se, int n_rows, const int32_t *ahat, const int16_t *x_se,
                         int cols, const int *sizes, int n_sizes, int64_t *dots, int32_t *e_acc, uint32_t *spread,
                         uint64_t *hits, int *n_items);
#define K3Q_K1 emu_dense_dot
#define K3Q_K2 emu_to_af1
#define K3Q_K3 emu_mxfp4_row
/* No kernel runs packed codes without the planes: the packed rows' kernel is K3PDA, checked
 * below on the same rows; K3P's records stay on the header's packed reference. */
#define K3Q_K3P k3q_mxfp4_row_packed
#else
#define K3Q_K1 k3q_dense_dot
#define K3Q_K2 k3q_to_af1
#define K3Q_K3 k3q_mxfp4_row
#define K3Q_K3P k3q_mxfp4_row_packed
#endif

/* The nibble of one doubled E2M1 value (bit 3 the sign), or -1 when the value is not one: the inverse of
 * k3q_packed_code, except that -0 packs as +0. */
static int pack_code(int8_t c) {
    static const int8_t levels[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    int m = c < 0 ? -c : c;
    for (int i = 0; i < 8; i++)
        if (levels[i] == m) return c < 0 ? (i | 8) : i;
    return -1;
}

static unsigned char *buf;
static size_t len, at;

static void need(size_t n) {
    if (at + n > len) {
        fprintf(stderr, "FORMAT: truncated at byte %zu (need %zu)\n", at, n);
        exit(2);
    }
}
static void take(void *dst, size_t n) {
    need(n);
    memcpy(dst, buf + at, n);
    at += n;
}
static uint32_t u32(void) { uint32_t v; take(&v, 4); return v; }
static int32_t i32(void) { int32_t v; take(&v, 4); return v; }
static int64_t i64(void) { int64_t v; take(&v, 8); return v; }
static uint64_t u64(void) { uint64_t v; take(&v, 8); return v; }

/* Index 0 K1C; 1-3 K1-K3; 4 K3P; 5 K1M; 6 K3A/K3PDA; 7 K1D; 10 K3PDAM (8, 9: unused). */
static long fails[11], checked[11], bound_errors, unpackable;
#ifdef K3Q_EMULATE
static long k3pdam_items, k3pdam_launches; /* K3PDAM: checked[10], fails[10] */
#endif

/* K3Q_EXACT_ONLY=K1C,K1D: run the EMULATED K1-family kernels only for the names listed (a kernel that changed is
 * checked without paying for the others). Unset or empty runs all of them. K2 and K3 are always run. */
#ifdef K3Q_EMULATE
static int want_kernel(const char *name) {
    const char *s = getenv("K3Q_EXACT_ONLY");
    return !s || !*s || strstr(s, name) != NULL;
}
#endif

#ifdef K3Q_EMULATE
/* The T = 2 vectors above exercise ONE token group. The batched kernels' token tiling (K1C's 4-token groups, K1D's
 * 16-token warps) is invisible there, so a dedicated case runs 64 rows x 128 tokens (the whole K1D tile) with a
 * plain-loop reference: a warp that writes the wrong tokens leaves a range unwritten. */
static long tiling_checked[2], tiling_failed[2];
static void tiling_check(void) {
    enum { R = 64, C = 96, T = 128 };
    static int16_t q[R * C];
    static int32_t x[T * C];
    static int64_t got[T * R], want[T * R];
    unsigned s = 12345u;
    for (int i = 0; i < R * C; i++) { s = s * 1664525u + 1013904223u; q[i] = (int16_t)(s >> 16); }
    for (int i = 0; i < T * C; i++) { s = s * 1664525u + 1013904223u; x[i] = (int32_t)(s % 8388351u) - 4194175; }
    for (int k = 0; k < T; k++)
        for (int r = 0; r < R; r++) {
            long long v = 0;
            for (int c = 0; c < C; c++) v += (long long)q[r * C + c] * (long long)x[k * C + c];
            want[k * R + r] = v;
        }
    const char *names[2] = {"K1C", "K1D"};
    for (int w = 0; w < 2; w++) {
        if (!want_kernel(names[w])) continue;
        for (int i = 0; i < T * R; i++) got[i] = 0x5A5A5A5A5A5A5A5A;
        if (w == 0) emu_k1c_dense(q, x, R, C, T, got);
        else emu_k1d_dense(q, x, R, C, T, got);
        int bad = 0;
        for (int i = 0; i < T * R; i++)
            if (got[i] != want[i]) bad++;
        tiling_checked[w]++;
        tiling_failed[w] += bad != 0;
        if (bad) printf("  tiling %s: %d of %d outputs differ (first at %d)\n", names[w], bad, T * R, 0);
    }
}
#endif
#ifdef K3Q_EMULATE
/* K1 over many rows in ONE launch at the card's block (a warp a row, 8 rows a block): the per-record check above runs
 * one row a launch, so the row index across warps and blocks, a last block with fewer rows, and the scalar path (a row or
 * an activation not 16-byte aligned, a row shorter than 8) are only seen here. Synthetic rows with a plain-loop
 * reference, the extremes of i16 and of the i32 bound included. */
static long k1_rows_checked, k1_rows_failed;
static void k1_rows_check(void) {
    if (!want_kernel("K1")) return;
    /* rows, cols, the activation shifted by this many i32 (16-byte alignment broken when odd) */
    static const int shapes[][3] = {{19, 96, 0}, {19, 100, 0}, {19, 96, 1}, {9, 7, 0}, {8, 8, 0}, {1, 16384, 0}, {17, 264, 3}};
    unsigned s = 777u;
    for (unsigned k = 0; k < sizeof shapes / sizeof shapes[0]; k++) {
        int R = shapes[k][0], C = shapes[k][1], sh = shapes[k][2];
        int16_t *q = malloc(2 * (size_t)R * (size_t)C);
        int32_t *xb = malloc(4 * ((size_t)C + 8)), *x = xb + sh;
        int64_t *got = malloc(8 * (size_t)R);
        for (int i = 0; i < R * C; i++) {
            s = s * 1664525u + 1013904223u;
            q[i] = (int16_t)(s >> 16);
            if (i % 97 == 0) q[i] = (i / 97) % 2 ? 32767 : -32768;
        }
        for (int c = 0; c < C; c++) {
            s = s * 1664525u + 1013904223u;
            x[c] = (int32_t)(s % 8388351u) - 4194175;
            if (c % 89 == 0) x[c] = (c / 89) % 2 ? 4194303 : -4194303;
        }
        for (int r = 0; r < R; r++) got[r] = 0x5A5A5A5A5A5A5A5A;
        emu_k1_rows(q, x, R, C, got);
        int bad = 0;
        for (int r = 0; r < R; r++) {
            long long v = 0;
            for (int c = 0; c < C; c++) v += (long long)q[(size_t)r * C + c] * (long long)x[c];
            if (got[r] != v) {
                if (!bad) printf("  K1 rows %dx%d (shift %d): row %d got %lld want %lld\n", R, C, sh, r, (long long)got[r], v);
                bad++;
            }
        }
        k1_rows_checked++;
        k1_rows_failed += bad != 0;
        free(q);
        free(xb);
        free(got);
    }
}
/* K1M over many rows and T activations in ONE launch at the card's block: the record loop above runs one row at T = 2,
 * so every token count (2 to 16: each is its own instance of the kernel), the row index across warps and blocks, a last
 * block of fewer rows, and
 * the scalar path (a row or an activation not 16-byte aligned, cols % 4 != 0 leaving the odd activation rows
 * unaligned, a row shorter than 8) are only seen here. Synthetic values with a plain-loop reference, the extremes of i16
 * and of the i32 bound included; every output slot is pre-filled, so a token or a row left unwritten differs. */
static long k1m_checked, k1m_failed;
static void k1m_check(void) {
    if (!want_kernel("K1M")) return;
    /* rows, cols, the activations shifted by this many i32 (16-byte alignment broken when not a multiple of 4) */
    static const int shapes[][3] = {{19, 96, 0}, {19, 100, 0}, {19, 98, 0}, {19, 96, 1}, {9, 7, 0}, {8, 8, 0}, {1, 16384, 0}, {17, 264, 3}};
    static const int ts[] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    unsigned s = 4242u;
    for (unsigned k = 0; k < sizeof shapes / sizeof shapes[0]; k++)
        for (unsigned ti = 0; ti < sizeof ts / sizeof ts[0]; ti++) {
            int R = shapes[k][0], C = shapes[k][1], sh = shapes[k][2], T = ts[ti];
            int16_t *q = malloc(2 * (size_t)R * (size_t)C);
            int32_t *xb = malloc(4 * ((size_t)T * (size_t)C + 8)), *x = xb + sh;
            int64_t *got = malloc(8 * (size_t)T * (size_t)R);
            for (int i = 0; i < R * C; i++) {
                s = s * 1664525u + 1013904223u;
                q[i] = (int16_t)(s >> 16);
                if (i % 97 == 0) q[i] = (i / 97) % 2 ? 32767 : -32768;
            }
            for (int i = 0; i < T * C; i++) {
                s = s * 1664525u + 1013904223u;
                x[i] = (int32_t)(s % 8388351u) - 4194175;
                if (i % 89 == 0) x[i] = (i / 89) % 2 ? 4194303 : -4194303;
            }
            for (int i = 0; i < T * R; i++) got[i] = 0x5A5A5A5A5A5A5A5A;
            emu_k1m_dense(q, x, R, C, T, got);
            int bad = 0;
            for (int j = 0; j < T; j++)
                for (int r = 0; r < R; r++) {
                    long long v = 0;
                    for (int c = 0; c < C; c++) v += (long long)q[(size_t)r * C + c] * (long long)x[(size_t)j * C + c];
                    if (got[(size_t)j * R + r] != v) {
                        if (!bad) printf("  K1M %dx%d T %d (shift %d): token %d row %d got %lld want %lld\n", R, C, T, sh, j, r,
                                         (long long)got[(size_t)j * R + r], v);
                        bad++;
                    }
                }
            k1m_checked++;
            k1m_failed += bad != 0;
            free(q);
            free(xb);
            free(got);
        }
}
static long spread_rows, hit_rows; /* the alignment records */
#endif
static int shown;

static void fail(int k, const char *what, long idx, long long got, long long want) {
    fails[k]++;
    if (shown++ < 8) printf("MISMATCH K%d %s at %ld: got %lld want %lld\n", k, what, idx, got, want);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: check_exact VECTORS\n");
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
    buf = malloc(len ? len : 1);
    if (fread(buf, 1, len, f) != len) {
        fprintf(stderr, "short read\n");
        return 2;
    }
    fclose(f);
    need(8);
    if (memcmp(buf, "K3QXV1\0\0", 8) != 0) {
        fprintf(stderr, "FORMAT: not a vector file\n");
        return 2;
    }
    at = 8;
    for (;;) {
        unsigned char tag;
        take(&tag, 1);
        if (tag == 0) break;
        if (tag == 1) {
            uint32_t rows = u32(), cols = u32();
            int32_t xe = i32();
            int32_t *x = malloc(sizeof(int32_t) * cols);
            int16_t *q = malloc(sizeof(int16_t) * cols);
            take(x, 4 * (size_t)cols);
            for (uint32_t r = 0; r < rows; r++) {
                int32_t e_row = i32();
                take(q, 2 * (size_t)cols);
                int64_t want = i64();
                int32_t want_g = i32();
                int64_t got = K3Q_K1(q, x, (int)cols);
                checked[1]++;
                if (got != want) fail(1, "dot", (long)r, (long long)got, (long long)want);
                if (e_row + xe != want_g) fail(1, "grid", (long)r, e_row + xe, want_g);
#ifdef K3Q_EMULATE
                /* The batched K1 kernels are emulated on a SAMPLE of the record's rows (every 64th, the first and the
                 * last): each emulated launch spawns a thread per lane, and the vectors carry thousands of rows, so
                 * per-row batches were 8,000+ launches — where the emulator's barrier loses a wakeup intermittently
                 * (observed at ~700 K1C launches, at 32 and at 256 threads). The per-row dot itself is still
                 * checked against the machine above, on every row. */
                if (r % 64 == 0 || r + 1 == rows) {
                    int32_t *x2 = malloc(8 * (size_t)cols);
                    for (uint32_t j = 0; j < cols; j++) {
                        x2[j] = x[j];
                        x2[cols + j] = -x[j];
                    }
                    int64_t d3[2];
                    if (want_kernel("K1C")) {
                    emu_k1c_dense(q, x2, 1, (int)cols, 2, d3);
                    checked[0]++;
                    if (d3[0] != want) fail(0, "k1c dot(x)", (long)r, (long long)d3[0], (long long)want);
                    if (d3[1] != -want) fail(0, "k1c dot(-x)", (long)r, (long long)d3[1], -(long long)want);
                    }
                    int64_t d4[2];
                    if (want_kernel("K1D")) {
                    emu_k1d_dense(q, x2, 1, (int)cols, 2, d4);
                    checked[7]++;
                    if (d4[0] != want) fail(7, "k1d dot(x)", (long)r, (long long)d4[0], (long long)want);
                    if (d4[1] != -want) fail(7, "k1d dot(-x)", (long)r, (long long)d4[1], -(long long)want);
                    }
                    int64_t d5[2];
                    if (want_kernel("K1M")) {
                    emu_k1m_dense(q, x2, 1, (int)cols, 2, d5);
                    checked[5]++;
                    if (d5[0] != want) fail(5, "k1m dot(x)", (long)r, (long long)d5[0], (long long)want);
                    if (d5[1] != -want) fail(5, "k1m dot(-x)", (long)r, (long long)d5[1], -(long long)want);
                    }
                    free(x2);
                }
#endif
            }
            free(x);
            free(q);
        } else if (tag == 2) {
            uint32_t n = u32();
            int64_t *d = malloc(8 * (size_t)n + 8);
            int32_t *g = malloc(4 * (size_t)n + 4), *want = malloc(4 * (size_t)n + 4), *got = malloc(4 * (size_t)n + 4);
            take(d, 8 * (size_t)n);
            take(g, 4 * (size_t)n);
            take(want, 4 * (size_t)n);
            int32_t want_b = i32();
            uint64_t want_sat = u64();
            uint64_t sat = 0;
            int err = 0;
            int32_t b = K3Q_K2(d, g, (int)n, got, &sat, &err);
            if (err) bound_errors++;
            checked[2]++;
            if (b != want_b) fail(2, "base", -1, b, want_b);
            if (sat != want_sat) fail(2, "sat", -1, (long long)sat, (long long)want_sat);
            for (uint32_t i = 0; i < n; i++)
                if (got[i] != want[i]) fail(2, "val", (long)i, got[i], want[i]);
            free(d);
            free(g);
            free(want);
            free(got);
        } else if (tag == 3) {
            uint32_t rows = u32(), cols = u32();
            uint32_t nb = cols / K3Q_MXFP8_BLOCK;
            int32_t *ahat = malloc(4 * (size_t)cols);
            int16_t *xse = malloc(2 * (size_t)nb + 2), *wse = malloc(2 * (size_t)nb + 2);
            int8_t *codes = malloc((size_t)cols);
            uint8_t *packed = malloc((size_t)cols / 2 + 1);
            take(ahat, 4 * (size_t)cols);
            take(xse, 2 * (size_t)nb);
#ifdef K3Q_EMULATE
            /* K3PDAM: the record's packable rows, kept for ONE many-item launch at the record's end. */
            uint8_t *m_packed = malloc((size_t)rows * (cols / 2) + 1);
            int16_t *m_wse = malloc((size_t)rows * 2 * nb + 2);
            int64_t *m_want = malloc((size_t)rows * 8 + 8);
            int32_t *m_want_e = malloc((size_t)rows * 4 + 4);
            uint32_t m_spread = 0;
            uint64_t m_hits = 0;
            int m_n = 0;
#endif
            for (uint32_t r = 0; r < rows; r++) {
                take(codes, (size_t)cols);
                take(wse, 2 * (size_t)nb);
                int64_t want = i64();
                int32_t want_e = i32();
                int32_t e = 0;
                int64_t got = K3Q_K3(codes, wse, ahat, xse, (int)cols, &e);
                checked[3]++;
                if (got != want) fail(3, "dot", (long)r, (long long)got, (long long)want);
                if (e != want_e) fail(3, "e_acc", (long)r, e, want_e);
#ifdef K3Q_EMULATE
                {
                    /* K3A's alignment words against the header's restatement of ops::mxfp4_align. */
                    uint32_t hs = 0, ks = 0;
                    uint64_t hh = 0, kh = 0;
                    int32_t ea = 0;
                    k3q_mxfp4_row_align(codes, 0, wse, ahat, xse, (int)cols, &hs, &hh);
                    int64_t ga = emu_mxfp4_row_align(codes, wse, ahat, xse, (int)cols, &ea, &ks, &kh);
                    checked[6]++;
                    if (ga != want || ea != want_e) fail(6, "K3A dot/e_acc", (long)r, (long long)ga, (long long)want);
                    if (ks != hs) fail(6, "K3A spread", (long)r, ks, hs);
                    if (kh != hh) fail(6, "K3A hits", (long)r, (long long)kh, (long long)hh);
                    if (hs > 24) spread_rows++;
                    if (hh > 0) hit_rows++;
                }
#endif
                int ok = 1;
                for (uint32_t k = 0; k < cols / 2 && ok; k++) {
                    int lo = pack_code(codes[2 * k]), hi = pack_code(codes[2 * k + 1]);
                    if (lo < 0 || hi < 0) ok = 0;
                    else packed[k] = (uint8_t)(lo | (hi << 4));
                }
                if (!ok) {
                    unpackable++;
                } else {
                    int32_t ep = 0;
                    int64_t gp = K3Q_K3P(packed, wse, ahat, xse, (int)cols, &ep);
                    checked[4]++;
                    if (gp != want) fail(4, "dot", (long)r, (long long)gp, (long long)want);
                    if (ep != want_e) fail(4, "e_acc", (long)r, ep, want_e);
#ifdef K3Q_EMULATE
                    {
                        uint32_t hs = 0;
                        uint64_t hh = 0;
                        k3q_mxfp4_row_align(packed, 1, wse, ahat, xse, (int)cols, &hs, &hh);
                        /* K3PDA (the planes kernel, then the dp4a block sums) against the machine's dot
                         * and the header's alignment words. */
                        uint32_t ds = 0;
                        uint64_t dh = 0;
                        int32_t de = 0;
                        int64_t gd = emu_mxfp4_row_dp4a(packed, wse, ahat, xse, (int)cols, &de, &ds, &dh);
                        checked[6]++;
                        if (gd != want || de != want_e) fail(6, "K3PDA dot/e_acc", (long)r, (long long)gd, (long long)want);
                        if (ds != hs) fail(6, "K3PDA spread", (long)r, ds, hs);
                        if (dh != hh) fail(6, "K3PDA hits", (long)r, (long long)dh, (long long)hh);
                        memcpy(m_packed + (size_t)m_n * (cols / 2), packed, (size_t)cols / 2);
                        memcpy(m_wse + (size_t)m_n * nb, wse, 2 * (size_t)nb);
                        m_want[m_n] = want;
                        m_want_e[m_n] = want_e;
                        if (hs > m_spread) m_spread = hs;
                        m_hits += hh;
                        m_n++;
                    }
#endif
                }
            }
#ifdef K3Q_EMULATE
            if (m_n > 0 && cols % 4 == 0 && cols <= 32 * 256) {
                /* K3PDAM: the record's packable rows as items of 1, 7, 8, 9 and 17 rows in ONE launch, after a decoy
                 * item over a zero activation: each dot and grid the machine's, the alignment words the rows' own. */
                static const int sizes[5] = {1, 7, 8, 9, 17};
                int64_t *gd = malloc((size_t)m_n * 8);
                int32_t *ge = malloc((size_t)m_n * 4);
                uint32_t gs = 0;
                uint64_t gh = 0;
                int n_items = 0;
                emu_k3pda_many_rows(m_packed, m_wse, m_n, ahat, xse, (int)cols, sizes, 5, gd, ge, &gs, &gh, &n_items);
                for (int r = 0; r < m_n; r++) {
                    checked[10]++;
                    if (gd[r] != m_want[r] || ge[r] != m_want_e[r]) fail(10, "K3PDAM dot/e_acc", (long)r, (long long)gd[r], (long long)m_want[r]);
                }
                if (gs != m_spread) fail(10, "K3PDAM spread", -1, gs, m_spread);
                if (gh != m_hits) fail(10, "K3PDAM hits", -1, (long long)gh, (long long)m_hits);
                k3pdam_items += n_items;
                k3pdam_launches++;
                free(gd);
                free(ge);
            }
            free(m_packed);
            free(m_wse);
            free(m_want);
            free(m_want_e);
#endif
            free(ahat);
            free(xse);
            free(wse);
            free(codes);
            free(packed);
        } else {
            fprintf(stderr, "FORMAT: unknown tag %u at byte %zu\n", tag, at - 1);
            return 2;
        }
    }
    if (at != len) {
        fprintf(stderr, "FORMAT: %zu trailing bytes\n", len - at);
        return 2;
    }
    printf("K1: %ld rows checked, %ld fail\n", checked[1], fails[1]);
    printf("K2: %ld vectors checked, %ld fail\n", checked[2], fails[2]);
    printf("K3: %ld rows checked, %ld fail\n", checked[3], fails[3]);
    printf("K3P: %ld rows checked, %ld fail, %ld rows not packable (codes outside E2M1)\n", checked[4], fails[4], unpackable);
    printf("K1C: %ld rows checked, %ld fail\n", checked[0], fails[0]);
    printf("K1D: %ld rows checked, %ld fail\n", checked[7], fails[7]);
#ifdef K3Q_EMULATE
    printf("K1M: %ld rows checked (T 2, x and -x), %ld fail\n", checked[5], fails[5]);
    k1m_check();
    if (k1m_checked) printf("K1M (multi-row launches, T 2 to 16): %ld cases, %ld fail\n", k1m_checked, k1m_failed);
    fails[5] += k1m_failed;
    k1_rows_check();
    if (k1_rows_checked) printf("K1 rows (multi-row launches): %ld cases, %ld fail\n", k1_rows_checked, k1_rows_failed);
    fails[1] += k1_rows_failed;
    tiling_check();
    for (int w = 0; w < 2; w++) {
        const char *names[2] = {"K1C", "K1D"};
        if (tiling_checked[w]) printf("%s tiling (64 rows x 128 tokens): %ld fail\n", names[w], tiling_failed[w]);
    }
    for (int w = 0; w < 2; w++) fails[0] += tiling_failed[w];
#endif
#ifdef K3Q_EMULATE
    printf("K3A: %ld rows checked (%ld with a spread past 24, %ld with clamp hits), %ld fail\n", checked[6], spread_rows, hit_rows, fails[6]);
    printf("K3PDAM: %ld rows checked (%ld items, a decoy each, in %ld launches), %ld fail\n", checked[10], k3pdam_items, k3pdam_launches, fails[10]);
#endif
    printf("BOUND_ERRORS: %ld\n", bound_errors);
    /* EVERY counter counts: fails[0] and [7] are the batched K1 family and the tiling case, and leaving them out
     * would make the harness print a failing kernel beside "EXACT_FAILS: 0". */
    long total = fails[0] + fails[1] + fails[2] + fails[3] + fails[4] + fails[5] + fails[6] + fails[7] + fails[8] + fails[9] + fails[10] + bound_errors;
    printf("EXACT_FAILS: %ld\n", total);
    return total ? 1 : 0;
}
