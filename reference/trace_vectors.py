#!/usr/bin/env python3
"""Trace-root conformance vectors (spec §8.3), from an independent reference written from the
spec's TEXT: BLAKE3 from the BLAKE3 specification (the same code as `commit_vectors.py`, copied so this file stands
alone), then the tree rules and the trace record.
  value_leaf(b)  = BLAKE3(TREE_LEAF ‖ b); node(l, r) = BLAKE3(TREE_NODE ‖ l ‖ r); a tree pairs left to right and
                   promotes an odd last node unchanged
  record(T, fs)  = BLAKE3(T ‖ tree(fs)); list(T, xs) = BLAKE3(T ‖ len(xs) as u64 ‖ tree(xs)), BLAKE3(T ‖ 0) if empty
  a vector's leaf = value_leaf(its values, each as an i64 little-endian)
  trace root R   = record(TRACE, [leaf(v_0), list(LAYER_TRACES, per layer l: record(LAYER_TRACE, [leaf(m_l),
                   leaf(v_{l+1})]))]): v_0 the embedding residual, m_l layer l's post-attention residual, v_{l+1} its
                   output
Writes spec/trace_vectors.json:
  leaves:   [{vals, leaf}]                   a vector's leaf
  layers:   [{mid, out, record}]             a layer's record from its two leaves
  traces:   [{n, width, seed, root}]  n stages (n − 1 layers); value i of stage j = ((i·2654435761 + j·40503 +
            seed·97) mod 2^40) − 2^39, value i of layer l's mid = ((i·2654435761 + l·40503 + seed·97 + 7919) mod
            2^40) − 2^39
"""
import json
import random
import sys

M32 = 0xFFFFFFFF
IV = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19]
PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
CHUNK_START, CHUNK_END, PARENT, ROOT = 1, 2, 4, 8


def rotr(x, n):
    return ((x >> n) | (x << (32 - n))) & M32


def g(s, a, b, c, d, x, y):
    s[a] = (s[a] + s[b] + x) & M32; s[d] = rotr(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & M32;     s[b] = rotr(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b] + y) & M32; s[d] = rotr(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & M32;     s[b] = rotr(s[b] ^ s[c], 7)


def compress(cv, m, counter, block_len, flags):
    s = list(cv) + IV[:4] + [counter & M32, (counter >> 32) & M32, block_len, flags]
    m = list(m)
    for r in range(7):
        g(s, 0, 4, 8, 12, m[0], m[1]); g(s, 1, 5, 9, 13, m[2], m[3])
        g(s, 2, 6, 10, 14, m[4], m[5]); g(s, 3, 7, 11, 15, m[6], m[7])
        g(s, 0, 5, 10, 15, m[8], m[9]); g(s, 1, 6, 11, 12, m[10], m[11])
        g(s, 2, 7, 8, 13, m[12], m[13]); g(s, 3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[i] for i in PERM]
    return [s[i] ^ s[i + 8] for i in range(8)] + [s[i + 8] ^ cv[i] for i in range(8)]


def words(block):
    block = block.ljust(64, b"\0")
    return [int.from_bytes(block[4 * i:4 * i + 4], "little") for i in range(16)]


def blake3(data: bytes) -> bytes:
    chunks = [data[i:i + 1024] for i in range(0, len(data), 1024)] or [b""]

    def chunk_out(idx, chunk):                     # the last block's compression inputs, not yet compressed
        cv = IV
        blocks = [chunk[i:i + 64] for i in range(0, len(chunk), 64)] or [b""]
        for j, blk in enumerate(blocks):
            flags = (CHUNK_START if j == 0 else 0) | (CHUNK_END if j == len(blocks) - 1 else 0)
            if j == len(blocks) - 1:
                return cv, words(blk), idx, len(blk), flags
            cv = compress(cv, words(blk), idx, 64, flags)[:8]

    def cv_of(out):
        return compress(*out)[:8]

    def subtree(lo, n):
        if n == 1:
            return chunk_out(lo, chunks[lo])
        left = 1 << ((n - 1).bit_length() - 1)     # the largest power of two < n
        lcv, rcv = cv_of(subtree(lo, left)), cv_of(subtree(lo + left, n - left))
        return IV, lcv + rcv, 0, 64, PARENT

    cv, m, counter, bl, flags = subtree(0, len(chunks))
    return b"".join(w.to_bytes(4, "little") for w in compress(cv, m, counter, bl, flags | ROOT)[:8])


assert blake3(b"").hex() == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262", "BLAKE3 empty input"


# The domain tags, typed from spec §12's `tags` block (not imported from the Rust: a typo must not be shared).
TREE_LEAF = b"kanonic:k3q:tree-leaf:v1"
TREE_NODE = b"kanonic:k3q:tree-node:v1"
TRACE = b"kanonic:k3q:trace:v1"
LAYER_TRACES = b"kanonic:k3q:layer-traces:v1"
LAYER_TRACE = b"kanonic:k3q:layer-trace:v1"
U64 = (1 << 64) - 1


def le64(w):
    return (w & U64).to_bytes(8, "little")


def tree(nodes):
    level = list(nodes)
    while len(level) > 1:
        level = [blake3(TREE_NODE + level[i] + level[i + 1]) if i + 1 < len(level) else level[i] for i in range(0, len(level), 2)]
    return level[0]


def record(tag, fields):
    return blake3(tag + tree(fields))


def list_root(tag, items):
    return blake3(tag + le64(len(items)) + (tree(items) if items else b""))


def vector_leaf(vals):
    return blake3(TREE_LEAF + b"".join(le64(v) for v in vals))


def layer_record(mid, out):
    return record(LAYER_TRACE, [mid, out])


def value(seed, j, i):
    return ((i * 2654435761 + j * 40503 + seed * 97) % (1 << 40)) - (1 << 39)


def value_mid(seed, l, i):
    return ((i * 2654435761 + l * 40503 + seed * 97 + 7919) % (1 << 40)) - (1 << 39)


def trace_root(n, width, seed):
    outs = [vector_leaf([value(seed, j, i) for i in range(width)]) for j in range(n)]
    mids = [vector_leaf([value_mid(seed, l, i) for i in range(width)]) for l in range(n - 1)]
    return record(TRACE, [outs[0], list_root(LAYER_TRACES, [layer_record(mids[l], outs[l + 1]) for l in range(n - 1)])])


assert all(len(t) <= 55 and t.startswith(b"kanonic:k3q:") for t in (TREE_LEAF, TREE_NODE, TRACE, LAYER_TRACES, LAYER_TRACE))


def main():
    rng = random.Random(20261121 + 26)
    leaves = []
    for vals in [[0], [-1], [1, -1, 2, -2, 3], [(1 << 63) - 1, -(1 << 63), 0, 12345],
                 [rng.randrange(-(1 << 40), 1 << 40) for _ in range(64)]]:
        leaves.append({"vals": vals, "leaf": vector_leaf(vals).hex()})
    rng2 = random.Random(20261123 + 264)
    layers = []
    for _ in range(3):
        mid = bytes(rng2.getrandbits(8) for _ in range(32))
        out = bytes(rng2.getrandbits(8) for _ in range(32))
        layers.append({"mid": mid.hex(), "out": out.hex(), "record": layer_record(mid, out).hex()})
    traces = []
    for n, width, seed in [(1, 8, 1), (2, 8, 2), (3, 16, 3), (9, 1024, 4), (94, 64, 5)]:
        traces.append({"n": n, "width": width, "seed": seed, "root": trace_root(n, width, seed).hex()})
    out = sys.argv[1] if len(sys.argv) > 1 else "spec/trace_vectors.json"
    with open(out, "w") as f:
        json.dump({"leaves": leaves, "layers": layers, "traces": traces},
                  f, separators=(",", ":"), sort_keys=True)
        f.write("\n")
    print(f"leaves {len(leaves)} | layers {len(layers)} | traces {len(traces)}")


if __name__ == "__main__":
    main()
