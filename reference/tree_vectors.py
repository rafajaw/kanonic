#!/usr/bin/env python3
"""The tree rules' conformance vectors (spec §8, the tree rules), from an independent reference written from the rules'
TEXT: BLAKE3 from the BLAKE3 specification (the same code as
`commit_vectors.py`, copied so this file stands alone), then the rules.

  value leaf  = BLAKE3(TREE_LEAF ‖ value bytes)            a fixed record's field, or a list's item value
  inner node  = BLAKE3(TREE_NODE ‖ left ‖ right)           pairs left to right, an odd last node promoted unchanged
  record root = BLAKE3(record tag ‖ merkle(field nodes))   fields are value leaves or child roots, in schema order
  list root   = BLAKE3(list tag ‖ count as u64 ‖ merkle(item nodes)), and BLAKE3(list tag ‖ 0 as u64) when empty

Writes spec/tree_vectors.json:
  leaves:  [{value, leaf}]
  nodes:   [{left, right, node}]
  merkles: [{nodes: [hex], root}]
  records: [{tag, fields: [hex], root}]
  lists:   [{tag, items: [hex], root}]
  paths:   [{count, index, siblings: [hex], root}]   the items are value_leaf(pattern(8, i)); siblings bottom-up, none
           where an odd last node is promoted
    python3 -I reference/tree_vectors.py [out]
"""
import json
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

TREE_LEAF = b"kanonic:k3q:tree-leaf:v1"
TREE_NODE = b"kanonic:k3q:tree-node:v1"


def value_leaf(value: bytes) -> bytes:
    return blake3(TREE_LEAF + value)


def inner_node(left: bytes, right: bytes) -> bytes:
    return blake3(TREE_NODE + left + right)


def merkle_of(nodes):
    assert nodes, "merkle_of is defined on a non-empty list"
    level = list(nodes)
    while len(level) > 1:
        level = [inner_node(level[i], level[i + 1]) if i + 1 < len(level) else level[i] for i in range(0, len(level), 2)]
    return level[0]


def record_root(tag: bytes, field_nodes) -> bytes:
    return blake3(tag + merkle_of(field_nodes))


def list_root(tag: bytes, item_nodes) -> bytes:
    count = len(item_nodes).to_bytes(8, "little")
    return blake3(tag + count + (merkle_of(item_nodes) if item_nodes else b""))


def merkle_path(nodes, index):
    """The siblings from node `index` up to the root, bottom-up; a promoted odd last node has none at that level."""
    path, level, i = [], list(nodes), index
    while len(level) > 1:
        sib = i ^ 1
        if sib < len(level):
            path.append(level[sib])
        level = [inner_node(level[j], level[j + 1]) if j + 1 < len(level) else level[j] for j in range(0, len(level), 2)]
        i //= 2
    return path


def pattern(n: int, seed: int) -> bytes:
    return bytes((31 * i + seed) % 251 for i in range(n))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "spec/tree_vectors.json"
    leaves = [{"value": pattern(n, n).hex(), "leaf": value_leaf(pattern(n, n)).hex()} for n in (0, 1, 8, 31, 32, 33, 64, 1023, 1024, 1025)]
    digests = [value_leaf(pattern(8, s)) for s in range(17)]
    nodes = [{"left": digests[0].hex(), "right": digests[1].hex(), "node": inner_node(digests[0], digests[1]).hex()}]
    merkles = [{"nodes": [d.hex() for d in digests[:n]], "root": merkle_of(digests[:n]).hex()} for n in range(1, 18)]
    records = [{"tag": "tree-rules-test:record", "fields": [d.hex() for d in digests[:n]],
                "root": record_root(b"tree-rules-test:record", digests[:n]).hex()} for n in (1, 2, 3, 5, 7)]
    lists = [{"tag": "tree-rules-test:list", "items": [d.hex() for d in digests[:n]],
              "root": list_root(b"tree-rules-test:list", digests[:n]).hex()} for n in (0, 1, 2, 3, 4, 5, 16, 17)]
    # A nested case: a record whose second field is a list root, the list's items value leaves.
    inner = list_root(b"tree-rules-test:list", digests[:3])
    records.append({"tag": "tree-rules-test:record", "fields": [digests[5].hex(), inner.hex()],
                    "root": record_root(b"tree-rules-test:record", [digests[5], inner]).hex()})
    paths = []
    for count in (1, 2, 3, 5, 7, 8, 9, 16, 17):
        items = [value_leaf(pattern(8, i)) for i in range(count)]
        root = merkle_of(items)
        for index in range(count):
            paths.append({"count": count, "index": index, "siblings": [d.hex() for d in merkle_path(items, index)], "root": root.hex()})
    json.dump({"leaves": leaves, "nodes": nodes, "merkles": merkles, "records": records, "lists": lists, "paths": paths},
              open(out, "w"), indent=1)
    print(f"{out}: {len(leaves)} leaves, {len(nodes)} nodes, {len(merkles)} merkles, {len(records)} records, {len(lists)} lists, {len(paths)} paths")


if __name__ == "__main__":
    main()
