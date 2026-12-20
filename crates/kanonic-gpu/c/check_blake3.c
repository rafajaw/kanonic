/* check_blake3.c: K24 (BLAKE3 of a prefix and int32 values read in place, emulated: emu_kernels.cpp) against digests
 * the Rust side computes (tests/exact.rs: the_state_leaf_hash_matches_the_tree, kanonic-tree's value_leaf for the
 * TREE_LEAF prefix and the blake3 crate for the others).
 *   check_blake3 FILE   prints "BLAKE3: R records, F fail"; exit 0 only if F = 0
 * The file: u32 R, then R records: u32 plen, the prefix's bytes, u64 elems, i32 values[elems], the 32-byte digest.
 * Each record runs as TWO messages (the values twice, a stride of elems apart) so the per-block offset is exercised. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void emu_blake3_leaves(const uint8_t *prefix, int plen, const int32_t *data, long long stride, long long elems, int leaves,
                       uint32_t *out);

static void need(FILE *f, void *p, size_t sz, size_t k) {
    if (k && fread(p, sz, k, f) != k) {
        fprintf(stderr, "check_blake3: the vector file is short\n");
        exit(2);
    }
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 2;
    uint32_t R;
    need(f, &R, 4, 1);
    unsigned long fails = 0;
    for (uint32_t r = 0; r < R; r++) {
        uint32_t plen;
        uint64_t elems;
        need(f, &plen, 4, 1);
        uint8_t *prefix = malloc(plen + 1);
        need(f, prefix, 1, plen);
        need(f, &elems, 8, 1);
        int32_t *data = malloc(8 * (size_t)elems + 8);
        need(f, data, 4, (size_t)elems);
        memcpy(data + elems, data, 4 * (size_t)elems);
        uint8_t want[32];
        need(f, want, 1, 32);
        uint32_t out[16];
        memset(out, 0xA5, sizeof out);
        emu_blake3_leaves(prefix, (int)plen, data, (long long)elems, (long long)elems, 2, out);
        for (int m = 0; m < 2; m++) {
            uint8_t got[32];
            for (int i = 0; i < 8; i++)
                for (int k = 0; k < 4; k++) got[4 * i + k] = (uint8_t)(out[8 * m + i] >> (8 * k));
            if (memcmp(got, want, 32)) {
                if (fails < 10) fprintf(stderr, "record %u (prefix %u bytes, %llu values), message %d: K24 differs\n", r, plen,
                                        (unsigned long long)elems, m);
                fails++;
            }
        }
        free(prefix);
        free(data);
    }
    fclose(f);
    printf("BLAKE3: %u records, %lu fail\n", R, fails);
    return fails ? 1 : 0;
}
