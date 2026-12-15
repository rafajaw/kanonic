#!/usr/bin/env python3
"""State-bytes conformance vectors (spec §8, and §4.1's KF19 "Serialization (§8)" sentence), from an independent
serializer written from the TEXT, not from state.rs / ops.rs.

KF19 (§4.1): a canonical wide value w = m·2^x, x = max(0, bitlen|w| − 15), |m| < 2^15, and 2^14 ≤ |m| when x > 0. A
vector serializes as its mantissas (int16 LE), then its exponents packed 3 bits each, LSB first, in value order, the
last byte zero-padded: here the exponents are summed into ONE little-endian integer Σ x_j·2^(3j). A nonzero pad bit
or a non-canonical pair is not a valid encoding.

S_t (§8), fixed order, little-endian:
  8.1 every KDA layer ascending: S as int32, [heads][dk][dv]
  8.2 every KDA layer ascending: its nine conv windows (3 positions oldest first × proj q, k, v), each a KF19 vector,
      then that layer's nine bases as int32 in the same order (the per-layer reading)
  8.3 every MLA layer ascending: per cached position, c_kv, k_rot, and idx_k when the layer has one, each a KF19 vector
  8.4 empty; 8.5 the position counter u64, then 8 zero bytes

The state ROOT (§8, the state by layer), each state's "root", from the tree rules with BLAKE3 written here from its
specification:
  state       = record(STATE, [u64_leaf(position), list(LAYER_STATES, the layers in model order)])
  a KDA layer = record(KDA_LAYER_STATE, [list(KDA_HEADS, value_leaf(S[h] as int32, [dk][dv]) per head),
                                         list(CONV_WINDOWS, value_leaf(KF19(window) ‖ base int32) per window, in the
                                         serialization's order: position oldest first, then proj q, k, v)])
  an MLA layer = record(MLA_LAYER_STATE, [list(MLA_CACHE, value_leaf(KF19(c_kv) ‖ KF19(k_rot) [‖ KF19(idx_k)]) per
                                          cached position)])

Writes spec/state_vectors.json: {"kf19": [...], "parse": [...], "states": [...]}.
"""
import json
import random
import struct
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
STATE = b"kanonic:k3q:state:v1"
LAYER_STATES = b"kanonic:k3q:layer-states:v1"
KDA_LAYER_STATE = b"kanonic:k3q:kda-layer-state:v1"
KDA_HEADS = b"kanonic:k3q:kda-heads:v1"
CONV_WINDOWS = b"kanonic:k3q:conv-windows:v1"
MLA_LAYER_STATE = b"kanonic:k3q:mla-layer-state:v1"
MLA_CACHE = b"kanonic:k3q:mla-cache:v1"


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


def state_root(st):
    kda, mla = iter(st["kda"]), iter(st["mla"])
    dd = st["head_dim"] * st["head_dim"]
    layers = []
    for is_kda in st["layer_is_kda"]:
        if is_kda:
            L = next(kda)
            heads = [value_leaf(struct.pack(f"<{dd}i", *L["s"][h * dd:(h + 1) * dd])) for h in range(st["heads"])]
            windows = [value_leaf(kf19_bytes(L["conv"][proj][pos]["vals"]) + struct.pack("<i", L["conv"][proj][pos]["e"]))
                       for pos in range(3) for proj in range(3)]
            layers.append(record_root(KDA_LAYER_STATE, [list_root(KDA_HEADS, heads), list_root(CONV_WINDOWS, windows)]))
        else:
            L = next(mla)
            entries = [value_leaf(kf19_bytes(L["c_kv"][p]) + kf19_bytes(L["k_rot"][p]) + (kf19_bytes(L["idx_k"][p]) if L["idx_k"] else b""))
                       for p in range(len(L["c_kv"]))]
            layers.append(record_root(MLA_LAYER_STATE, [list_root(MLA_CACHE, entries)]))
    return record_root(STATE, [value_leaf(st["pos"].to_bytes(8, "little")), list_root(LAYER_STATES, layers)])


def split(w):
    x = max(0, abs(w).bit_length() - 15)
    return w >> x, x                                  # exact: w is a multiple of 2^x for a canonical value


def canonical(m, x):
    return -(1 << 15) < m < (1 << 15) and 0 <= x <= 7 and (x == 0 or abs(m) >= 1 << 14)


def kf19_bytes(ws):
    if not ws:
        return b""
    pairs = [split(w) for w in ws]
    assert all(canonical(m, x) and m << x == w for (m, x), w in zip(pairs, ws)), "not canonical"
    mant = b"".join(struct.pack("<h", m) for m, _ in pairs)
    e = sum(x << (3 * j) for j, (_, x) in enumerate(pairs))
    return mant + e.to_bytes((3 * len(ws) + 7) // 8, "little")


def kf19_parse(b, n):
    need = 2 * n + (3 * n + 7) // 8
    if len(b) < need:
        return None
    e = int.from_bytes(b[2 * n:need], "little")
    if e >> (3 * n):
        return None                                   # a nonzero pad bit
    out = []
    for j in range(n):
        m = struct.unpack("<h", b[2 * j:2 * j + 2])[0]
        x = (e >> (3 * j)) & 7
        if not canonical(m, x):
            return None
        out.append(m << x)
    return out


def serialize(st):
    out = b""
    for L in st["kda"]:
        out += struct.pack(f"<{len(L['s'])}i", *L["s"])
    for L in st["kda"]:
        for pos in range(3):
            for proj in range(3):
                out += kf19_bytes(L["conv"][proj][pos]["vals"])
        for pos in range(3):
            for proj in range(3):
                out += struct.pack("<i", L["conv"][proj][pos]["e"])
    for L in st["mla"]:
        for p in range(len(L["c_kv"])):
            out += kf19_bytes(L["c_kv"][p]) + kf19_bytes(L["k_rot"][p])
            if L["idx_k"]:
                out += kf19_bytes(L["idx_k"][p])
    return out + struct.pack("<Q", st["pos"]) + bytes(8)


def main():
    rng = random.Random(20261120 + 5)
    xs_seen, pads_seen = set(), set()

    def kw():                                          # a random canonical wide value
        r = rng.random()
        if r < 0.1:
            return 0
        if r < 0.15:
            return rng.choice([1, -1]) * (32767 << 7)    # the rail
        x = rng.randint(0, 7)
        m = rng.randint(-32767, 32767) if x == 0 else rng.choice([1, -1]) * rng.randint(1 << 14, (1 << 15) - 1)
        return m << x

    kf19 = []
    for n in range(0, 18):
        for _ in range(12):
            ws = [kw() for _ in range(n)]
            kf19.append({"wide": ws, "hex": kf19_bytes(ws).hex()})
            xs_seen |= {split(w)[1] for w in ws}
            if n:
                pads_seen.add((8 - (3 * n) % 8) % 8)
    parse = []
    for _ in range(150):                               # valid encodings
        n = rng.randint(1, 12); ws = [kw() for _ in range(n)]
        parse.append({"n": n, "hex": kf19_bytes(ws).hex(), "wide": ws})
    bad_pad = bad_pair = bad_short = bad_m = 0
    for _ in range(80):                                # a nonzero pad bit
        n = rng.choice([k for k in range(1, 13) if (3 * k) % 8]); ws = [kw() for _ in range(n)]
        b = bytearray(kf19_bytes(ws)); pad = 8 - (3 * n) % 8
        b[-1] |= 1 << (8 - 1 - rng.randrange(pad))
        assert kf19_parse(bytes(b), n) is None
        parse.append({"n": n, "hex": bytes(b).hex(), "wide": None}); bad_pad += 1
    for _ in range(80):                                # a non-canonical pair: x > 0, |m| < 2^14
        n = rng.randint(1, 12); ws = [kw() for _ in range(n)]
        b = bytearray(kf19_bytes(ws)); j = rng.randrange(n)
        m = rng.randint(-(1 << 14) + 1, (1 << 14) - 1)
        b[2 * j:2 * j + 2] = struct.pack("<h", m)
        e = int.from_bytes(b[2 * n:], "little") & ~(7 << (3 * j)) | (rng.randint(1, 7) << (3 * j))
        b[2 * n:] = e.to_bytes(len(b) - 2 * n, "little")
        assert kf19_parse(bytes(b), n) is None
        parse.append({"n": n, "hex": bytes(b).hex(), "wide": None}); bad_pair += 1
    for _ in range(20):                                # m = −2^15 at any x: |m| < 2^15 fails
        n = rng.randint(1, 8); ws = [kw() for _ in range(n)]
        b = bytearray(kf19_bytes(ws)); j = rng.randrange(n)
        b[2 * j:2 * j + 2] = struct.pack("<h", -32768)
        assert kf19_parse(bytes(b), n) is None
        parse.append({"n": n, "hex": bytes(b).hex(), "wide": None}); bad_m += 1
    for _ in range(30):                                # a short buffer
        n = rng.randint(1, 12); b = kf19_bytes([kw() for _ in range(n)])
        b = b[:rng.randrange(len(b))]
        parse.append({"n": n, "hex": b.hex(), "wide": None}); bad_short += 1

    states = []
    n_mut = 0
    for _ in range(60):
        kinds = [rng.random() < 0.5 for _ in range(rng.randint(1, 5))]
        h, d = rng.randint(1, 2), rng.randint(1, 3)
        ckv, krot = rng.randint(1, 5), rng.randint(1, 5)
        idxk = rng.choice([0, rng.randint(1, 5)])
        t = rng.randint(0, 3)
        st = {"layer_is_kda": kinds, "heads": h, "head_dim": d, "mla_ckv": ckv, "mla_krot": krot, "mla_idx_k": idxk,
              "pos": rng.choice([0, 1, rng.getrandbits(32), rng.getrandbits(64), (1 << 64) - 1]), "kda": [], "mla": []}
        for kda in kinds:
            if kda:
                st["kda"].append({"s": [rng.randint(-(1 << 31), (1 << 31) - 1) for _ in range(h * d * d)],
                                  "conv": [[{"vals": [kw() for _ in range(h * d)], "e": rng.randint(-60, 10)}
                                            for _pos in range(3)] for _proj in range(3)]})
            else:
                st["mla"].append({"c_kv": [[kw() for _ in range(ckv)] for _ in range(t)],
                                  "k_rot": [[kw() for _ in range(krot)] for _ in range(t)],
                                  "idx_k": [[kw() for _ in range(idxk)] for _ in range(t)] if idxk else []})
        b = serialize(st)
        st["hex"] = b.hex()
        st["root"] = state_root(st).hex()
        bad = [b + b"\x00", b[:-1], b[:-1] + b"\x01"]
        # a nonzero pad bit in the first cache row's c_kv, when that vector has pad bits
        if st["mla"] and t and (3 * ckv) % 8:
            off = sum(len(struct.pack(f"<{len(L['s'])}i", *L["s"])) for L in st["kda"])
            off += sum(9 * len(kf19_bytes([0] * (h * d))) + 36 for _ in st["kda"])
            off += 2 * ckv + (3 * ckv + 7) // 8 - 1
            m = bytearray(b); m[off] |= 0x80
            row0 = off - (2 * ckv + (3 * ckv + 7) // 8 - 1)
            assert kf19_parse(bytes(b[row0:]), ckv) is not None and kf19_parse(bytes(m[row0:]), ckv) is None
            bad.append(bytes(m))
        st["bad"] = [x.hex() for x in bad]
        n_mut += len(bad)
        states.append(st)

    assert xs_seen == set(range(8)), xs_seen
    assert pads_seen == set(range(8)), pads_seen
    assert bad_pad and bad_pair and bad_m and bad_short
    n_pad_mut = sum(len(s["bad"]) == 4 for s in states)
    assert n_pad_mut >= 10, n_pad_mut
    assert any(s["mla"] and s["mla_idx_k"] and any(L["c_kv"] for L in s["mla"]) for s in states)
    assert any(s["kda"] for s in states) and any(not s["kda"] for s in states)
    # The §11 key domain: a state holding a DSA indexer key k is a state only when k = 0 or
    # |k| · H · d · 2^30 < 2^63, with H the indexer's head count and d its key width (spec §8.7: a referee's pre-state
    # holding another is VOID). At K3.1's H = 32 and d = 128 the edge is |k| < 2^21, inside KF19's range. One MLA layer;
    # the keys canonical KF19 values; each state either inside the domain (some at its edge, 2^21 − 64) or holding ONE
    # key past it (2^21 and beyond). From its own generator, after every record above.
    rd = random.Random(77)

    def is_in_domain(k, h, d):
        return k == 0 or abs(k) * h * d * (1 << 30) < 1 << 63

    def draw_key_inside():
        x = rd.randint(0, 6)
        m = rd.randint(-32767, 32767) if x == 0 else rd.choice([1, -1]) * rd.randint(1 << 14, (1 << 15) - 1)
        return m << x                                  # canonical, |k| < 2^21

    domain = []
    for case in range(24):
        H, d = 32, 128
        ckv, krot, t = rd.randint(1, 4), rd.randint(1, 4), rd.randint(1, 3)
        keys = [[draw_key_inside() for _ in range(d)] for _ in range(t)]
        if case % 3 == 0:                              # the edge, inside: (2^15 − 1) · 2^6 = 2^21 − 64
            keys[rd.randrange(t)][rd.randrange(d)] = rd.choice([1, -1]) * (((1 << 15) - 1) << 6)
        if case % 2 == 1:                              # one key past the edge: 2^21 = 2^14 · 2^7, or more
            keys[rd.randrange(t)][rd.randrange(d)] = rd.choice([1, -1]) * (rd.choice([1 << 14, (1 << 14) + 1, (1 << 15) - 1]) << 7)
        assert all(split(k) is not None for row in keys for k in row)
        ok = all(is_in_domain(k, H, d) for row in keys for k in row)
        assert ok == (case % 2 == 0), case
        st = {"layer_is_kda": [False], "heads": 1, "head_dim": 1, "mla_ckv": ckv, "mla_krot": krot, "mla_idx_k": d,
              "index_heads": H, "pos": t, "kda": [],
              "mla": [{"c_kv": [[kw() for _ in range(ckv)] for _ in range(t)], "k_rot": [[kw() for _ in range(krot)] for _ in range(t)],
                       "idx_k": keys}]}
        st["hex"] = serialize(st).hex()
        st["root"] = state_root(st).hex() if ok else None
        st["in_domain"] = ok
        domain.append(st)
    assert sum(s["in_domain"] for s in domain) == 12
    out = sys.argv[1] if len(sys.argv) > 1 else "spec/state_vectors.json"
    with open(out, "w") as f:
        json.dump({"kf19": kf19, "parse": parse, "states": states, "domain": domain}, f, separators=(",", ":"), sort_keys=True)
        f.write("\n")
    print(f"kf19 {len(kf19)} | parse {len(parse)} (pad {bad_pad}, pair {bad_pair}, m=-2^15 {bad_m}, short {bad_short}) "
          f"| states {len(states)} with {n_mut} mutations ({n_pad_mut} carry a pad-bit mutation)")


if __name__ == "__main__":
    main()
