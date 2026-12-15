#!/usr/bin/env python3
"""The weight commitment's conformance vectors (spec §8, files), from an independent reference: BLAKE3 written here from
the BLAKE3 specification (the compression function, 1,024-byte chunks of 64-byte blocks, chunk counters, the
left-complete binary tree of chaining values, the PARENT and ROOT flags), then the file rules written from the spec's
text, in chunk indices (the implementation works in byte offsets).

  file entry   = record(FILE, [value_leaf(name, UTF-8), value_leaf(length as u64), value_leaf(BLAKE3(bytes))])
  model_root = list(MODEL, the entries of config.json, model.safetensors.index.json if present and every
                 *.safetensors file, in byte-wise ascending name order)
  spec root    = list(SPEC, the entries of the spec's files in the spec's fixed order)
  a slice      = the chunks covering a byte range, and the chaining value of every subtree of the file's BLAKE3 tree
                 that does not meet them, in pre-order (left before right); the tree's shape follows from the length.

Writes spec/commit_vectors.json: blake3 [{len, hash}], files [{len, seed, name, hash, entry}], slices [{len, seed,
start, slice_len, chunks_from, chunks_to, cvs}], dirs [{files, committed, root}], specs [{files, root}].
    python3 -I reference/commit_vectors.py [out]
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


def chunk_out(idx, chunk):                         # a chunk's last compression's inputs, not yet compressed
    cv = IV
    blocks = [chunk[i:i + 64] for i in range(0, len(chunk), 64)] or [b""]
    for j, blk in enumerate(blocks):
        flags = (CHUNK_START if j == 0 else 0) | (CHUNK_END if j == len(blocks) - 1 else 0)
        if j == len(blocks) - 1:
            return cv, words(blk), idx, len(blk), flags
        cv = compress(cv, words(blk), idx, 64, flags)[:8]


def largest_power_of_two_below(n):
    return 1 << ((n - 1).bit_length() - 1)


def subtree_out(chunks, lo, n):                    # chunks lo .. lo+n-1 as one subtree, not yet compressed
    if n == 1:
        return chunk_out(lo, chunks[lo])
    left = largest_power_of_two_below(n)
    return IV, cv_of(subtree_out(chunks, lo, left)) + cv_of(subtree_out(chunks, lo + left, n - left)), 0, 64, PARENT


def cv_of(out):                                    # a non-root chaining value, as 8 words
    return compress(*out)[:8]


def root_of(out):                                  # the ROOT flag on the same compression, as 32 bytes
    cv, m, counter, bl, flags = out
    return b"".join(w.to_bytes(4, "little") for w in compress(cv, m, counter, bl, flags | ROOT)[:8])


def cv_bytes(out):
    return b"".join(w.to_bytes(4, "little") for w in cv_of(out))


def chunks_of(data):
    return [data[i:i + 1024] for i in range(0, len(data), 1024)] or [b""]


def blake3(data: bytes) -> bytes:
    chunks = chunks_of(data)
    return root_of(subtree_out(chunks, 0, len(chunks)))


assert blake3(b"").hex() == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262", "BLAKE3 empty input"


def content(seed, n):
    return bytes((31 * i + seed) % 251 for i in range(n))


TREE_LEAF = b"kanonic:k3q:tree-leaf:v1"
TREE_NODE = b"kanonic:k3q:tree-node:v1"
FILE = b"kanonic:k3q:file:v1"
MODEL = b"kanonic:k3q:model:v1"
SPEC = b"kanonic:k3q:spec:v1"


def value_leaf(v):
    return blake3(TREE_LEAF + v)


def merkle_of(nodes):
    level = list(nodes)
    while len(level) > 1:
        level = [blake3(TREE_NODE + level[i] + level[i + 1]) if i + 1 < len(level) else level[i] for i in range(0, len(level), 2)]
    return level[0]


def record_root(tag, fields):
    return blake3(tag + merkle_of(fields))


def list_root(tag, items):
    return blake3(tag + len(items).to_bytes(8, "little") + (merkle_of(items) if items else b""))


def file_entry(name, data):
    return record_root(FILE, [value_leaf(name.encode()), value_leaf(len(data).to_bytes(8, "little")), value_leaf(blake3(data))])


def in_weight_set(name):                           # the spec's file set: config.json, the index, every .safetensors
    return name in ("config.json", "model.safetensors.index.json") or name.endswith(".safetensors")


def open_slice(data, start, length):
    """The covering chunks' byte range and the sibling chaining values, in pre-order."""
    chunks = chunks_of(data)
    first, last = start // 1024, (start + length - 1) // 1024
    cvs = []

    def walk(lo, n):
        if first <= lo and lo + n <= last + 1:
            return                                 # inside the covered chunks: revealed
        if lo + n <= first or lo > last:
            cvs.append(cv_bytes(subtree_out(chunks, lo, n)))
            return
        left = largest_power_of_two_below(n)
        walk(lo, left)
        walk(lo + left, n - left)

    walk(0, len(chunks))
    return first * 1024, min((last + 1) * 1024, len(data)), cvs


def verify_slice(file_hash, total, start, length, covered, cvs):
    """The range's bytes if `covered` and `cvs` open it against `file_hash`, else None."""
    if total == 0 or length == 0 or start + length > total:
        return None
    first, last = start // 1024, (start + length - 1) // 1024
    if len(covered) != min((last + 1) * 1024, total) - first * 1024:
        return None
    n_chunks = (total + 1023) // 1024
    chunks = {first + i: covered[i * 1024:(i + 1) * 1024] for i in range(last - first + 1)}
    queue = list(cvs)

    def out(lo, n):                                # the subtree's output, or None when it is a sibling
        if first <= lo and lo + n <= last + 1:
            return subtree_out(chunks, lo, n)
        if lo + n <= first or lo > last:
            return None
        left = largest_power_of_two_below(n)
        parts = []
        for sub_lo, sub_n in ((lo, left), (lo + left, n - left)):
            o = out(sub_lo, sub_n)
            if o is None:
                if not queue:
                    raise ValueError("too few chaining values")
                cv = queue.pop(0)
                parts += [int.from_bytes(cv[4 * i:4 * i + 4], "little") for i in range(8)]
            else:
                parts += cv_of(o)
        return IV, parts, 0, 64, PARENT

    try:
        root = out(0, n_chunks)
    except ValueError:
        return None
    if queue or root_of(root) != file_hash:
        return None
    off = start - first * 1024
    return covered[off:off + length]


def main():
    lens = [0, 1, 63, 64, 65, 127, 128, 129, 1023, 1024, 1025, 2048, 2049, 3072, 3073, 4096, 4097, 5120, 5121, 6144,
            6145, 7168, 7169, 8192, 8193, 16384, 31744, 102400]
    b3 = [{"len": n, "hash": blake3(bytes(i % 251 for i in range(n))).hex()} for n in lens]
    flens = [0, 1, 1023, 1024, 1025, 2048, 2049, 3 * 1024 + 5, 4096, 4097, 5 * 1024, 7 * 1024 + 1, 8 * 1024,
             9 * 1024 + 300, 16 * 1024, 17 * 1024, 33 * 1024 + 9, 100 * 1024 + 7]
    files, slices = [], []
    for seed, n in enumerate(flens):
        data, name = content(seed, n), f"f{seed}.bin"
        files.append({"len": n, "seed": seed, "name": name, "hash": blake3(data).hex(), "entry": file_entry(name, data).hex()})
        ranges = [(0, 1), (0, n), (n - 1, 1), (1023, 2), (1024, 1024), (n // 3, n // 2), (5000, 3000), (n - 1100, 1100)]
        for start, length in sorted(set(r for r in ranges if r[1] > 0 and r[0] >= 0 and r[0] + r[1] <= n)):
            lo, hi, cvs = open_slice(data, start, length)
            assert verify_slice(blake3(data), n, start, length, data[lo:hi], cvs) == data[start:start + length]
            assert verify_slice(blake3(data), n, start, length, data[lo:hi], cvs[:-1]) is None or not cvs
            slices.append({"len": n, "seed": seed, "start": start, "slice_len": length, "chunks_from": lo, "chunks_to": hi,
                           "cvs": [c.hex() for c in cvs]})
    dirs = []
    for shape in ([("model-00001-of-00003.safetensors", 5000), ("model-00002-of-00003.safetensors", 4096),
                   ("model-00003-of-00003.safetensors", 12289), ("model.safetensors.index.json", 300),
                   ("config.json", 50), ("tokenizer.json", 70), ("model-00001-of-00003.bin", 99)],
                  [("model-00002-of-00002.safetensors", 1), ("model-00001-of-00002.safetensors", 8193),
                   ("model.safetensors.index.json", 0), ("generation_config.json", 10), ("config.json", 3)],
                  [("model.safetensors", 4097), ("README.md", 20), ("config.json", 7)],
                  [("shard-2.safetensors", 300), ("shard-10.safetensors", 200), ("config.json", 9), ("alog.json", 5)]):
        fl = [{"name": n, "len": ln, "seed": 100 + i} for i, (n, ln) in enumerate(shape)]
        chosen = sorted((f for f in fl if in_weight_set(f["name"])), key=lambda f: f["name"].encode())
        root = list_root(MODEL, [file_entry(f["name"], content(f["seed"], f["len"])) for f in chosen])
        dirs.append({"files": fl, "committed": [f["name"] for f in chosen], "root": root.hex()})
    specs = []
    for shape in ([("K3Q-SPEC.md", 900)], [("K3Q-SPEC.md", 2000), ("luts/L_sig.bin", 1025), ("b_vectors.txt", 0)],
                  [("z.json", 5), ("a.json", 6)]):
        fl = [{"name": n, "len": ln, "seed": 200 + i} for i, (n, ln) in enumerate(shape)]
        specs.append({"files": fl, "root": list_root(SPEC, [file_entry(f["name"], content(f["seed"], f["len"])) for f in fl]).hex()})
    out = sys.argv[1] if len(sys.argv) > 1 else "spec/commit_vectors.json"
    with open(out, "w") as f:
        json.dump({"blake3": b3, "files": files, "slices": slices, "dirs": dirs, "specs": specs}, f, separators=(",", ":"),
                  sort_keys=True)
        f.write("\n")
    print(f"blake3 {len(b3)} lengths | files {len(files)} | slices {len(slices)} | dirs {len(dirs)} | specs {len(specs)}")


if __name__ == "__main__":
    main()
