#!/usr/bin/env python3
"""DSA indexer conformance vectors (spec §4.1 op-input format, §6.2′), from an independent reference written from the TEXT,
not from ops.rs. Exact integers throughout.

  in16(v)  = RNE(v / 2^7), ties to even (both signs)
  score    = Σ_h in16(w_h) · max(0, Σ_j in16(q_{h,j}) · k_j); NONE when the result leaves i64 (the machine sums
             exactly in i128, checked; at these magnitudes only the final i64 conversion can fail)
  S        = every position when n ≤ k, else the first k in (score desc, position asc), returned ascending
  τ        = the k-th score in descending order; i64::MIN when n ≤ k
  the threshold rule s ∈ S ⇔ score_s > τ ∨ (score_s = τ ∧ eq[s] < k − gt[n]) is asserted equal to S on every case.

Writes spec/dsa_vectors.txt:
  I v in16(v)
  S H d q,.. w,.. k,.. score|NONE
  K k scores tau n_selected selection      scores: L:<list> or G:<seed>:<n>:<mode>; selection: the list (n ≤ 64) or
                                           blake3:<hex of the comma-joined ascending list>
"""
import random
import sys
from fractions import Fraction

# BLAKE3, from the BLAKE3 specification: the same code as trace_vectors.py and commit_vectors.py, copied so this file
# stands alone.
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

I64_MIN, I64_MAX, M64 = -(1 << 63), (1 << 63) - 1, (1 << 64) - 1


def in16(v):
    return round(Fraction(v, 1 << 7))          # Python's round on a Fraction is round-half-to-even


def score(q, w, k, H, d):
    fits = lambda x: I64_MIN <= x <= I64_MAX
    acc = 0
    for h in range(H):
        dot = 0
        for j in range(d):
            dot += in16(q[h * d + j]) * k[j]
        acc += in16(w[h]) * max(0, dot)
    return acc if fits(acc) else None


def topk(sc, k):
    n = len(sc)
    if n <= k:
        return list(range(n))
    order = sorted(range(n), key=lambda i: (-sc[i], i))
    return sorted(order[:k])


def threshold(sc, k):
    return I64_MIN if len(sc) <= k else sorted(sc, reverse=True)[k - 1]


def by_threshold(sc, k, tau):
    n = len(sc)
    gt_n = sum(1 for s in sc if s > tau)
    need, eq, out = k - gt_n, 0, []
    for s_i, s in enumerate(sc):
        if s > tau or (s == tau and eq < need):
            out.append(s_i)
        if s == tau:
            eq += 1
    return out


def splitmix64(state):
    state = (state + 0x9E3779B97F4A7C15) & M64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return state, z ^ (z >> 31)


def gen_scores(seed, n, mode):
    """n scores from splitmix64(seed): z per position. mode 0: (z >> 40) (dense, few ties); mode 1: ReLU-like, 0 when
    z & 3 != 0 else (z >> 52) (most positions score exactly 0); mode 2: (z >> 60) (16 values, ties everywhere).
    The Rust test reproduces this exactly."""
    st, out = seed & M64, []
    for _ in range(n):
        st, z = splitmix64(st)
        out.append((z >> 40) if mode == 0 else ((0 if z & 3 else z >> 52) if mode == 1 else z >> 60))
    return out


def main():
    rng = random.Random(20261120 + 2)
    lines = ["# generated by reference/dsa_vectors.py; do not edit"]
    cls = {"i_half": 0, "i_rail": 0, "i_random": 0, "s_random": 0, "s_negdots": 0, "s_none": 0,
           "k_all": 0, "k_eq": 0, "k_plus1": 0, "k_ties_at_tau": 0, "k_2048": 0}
    # I: in16
    for m in range(-40, 41):
        v = (2 * m + 1) * 64                     # exact halves of 2^7
        lines.append(f"I {v} {in16(v)}"); cls["i_half"] += 1
    for v in (32767 * 128, -32767 * 128, 32767 * 128 - 64, -32767 * 128 + 64, 0, 1, -1, 63, -63, 64, -64, 65, -65):
        lines.append(f"I {v} {in16(v)}"); cls["i_rail"] += 1
    for _ in range(300):
        v = rng.randint(-(1 << 40), 1 << 40)
        lines.append(f"I {v} {in16(v)}"); cls["i_random"] += 1
    # S: the score
    def S(H, d, q, w, k, tag):
        s = score(q, w, k, H, d)
        lines.append(f"S {H} {d} {','.join(map(str, q))} {','.join(map(str, w))} {','.join(map(str, k))} {'NONE' if s is None else s}")
        cls[tag] += 1
        return s
    for _ in range(300):
        H, d = rng.randint(1, 4), rng.randint(1, 8)
        S(H, d, [rng.randint(-32767 * 128, 32767 * 128) for _ in range(H * d)],
          [rng.randint(-32767 * 128, 32767 * 128) for _ in range(H)], [rng.randint(-(1 << 21), 1 << 21) for _ in range(d)], "s_random")
    for _ in range(60):                          # every head dot negative or zero → the score is exactly 0
        H, d = rng.randint(1, 4), rng.randint(1, 8)
        k = [rng.randint(1, 1 << 20) for _ in range(d)]
        S(H, d, [-rng.randint(0, 32767 * 128) for _ in range(H * d)], [rng.randint(-32767 * 128, 32767 * 128) for _ in range(H)], k, "s_negdots")
    found = 0
    while found < 40:                            # past i64: huge k values (the machine's contract returns None)
        H, d = rng.randint(1, 4), rng.randint(1, 8)
        k = [rng.randint(1 << 50, 1 << 62) for _ in range(d)]
        s = score([32767 * 128] * (H * d), [32767 * 128] * H, k, H, d)
        if s is None:
            S(H, d, [32767 * 128] * (H * d), [32767 * 128] * H, k, "s_none"); found += 1
    # K: the selection
    def K(k, sc, tag, gspec=None):
        sel = topk(sc, k)
        tau = threshold(sc, k)
        assert by_threshold(sc, k, tau) == sel, "the threshold rule must equal the top-k"
        sel_s = ",".join(map(str, sel))
        sel_f = sel_s if len(sc) <= 64 else "blake3:" + blake3(sel_s.encode()).hex()
        sc_f = gspec or ("L:" + ",".join(map(str, sc)))
        lines.append(f"K {k} {sc_f} {tau} {len(sel)} {sel_f if sel_f else '-'}")
        cls[tag] += 1
        return sel, tau
    for _ in range(80):
        n = rng.randint(1, 30); K(rng.randint(n, n + 5), [rng.randint(0, 50) for _ in range(n)], "k_all")
    for _ in range(40):
        n = rng.randint(2, 40); K(n, [rng.randint(0, 9) for _ in range(n)], "k_eq")
    for _ in range(40):
        n = rng.randint(2, 40); K(n - 1, [rng.randint(0, 9) for _ in range(n)], "k_plus1")
    found = 0
    while found < 120:                           # ties AT τ that straddle the k boundary
        n = rng.randint(6, 60); k = rng.randint(2, n - 1)
        sc = [rng.choice([0, 0, 0, 5, 5, 9]) for _ in range(n)]
        tau = threshold(sc, k)
        if sum(1 for s in sc if s > tau) < k < sum(1 for s in sc if s >= tau):
            K(k, sc, "k_ties_at_tau"); found += 1
    for seed, n, mode in [(1, 2112, 1), (2, 2112, 2), (3, 2112, 0), (4, 4096, 1), (5, 4096, 2), (20261120, 2112, 1), (6, 2048, 1), (7, 2049, 1)]:
        K(2048, gen_scores(seed, n, mode), "k_2048", gspec=f"G:{seed}:{n}:{mode}")
    out = sys.argv[1] if len(sys.argv) > 1 else "spec/dsa_vectors.txt"
    open(out, "w").write("\n".join(lines) + "\n")
    print("classes:", cls, "| lines:", len(lines) - 1)
    for c, v in cls.items():
        assert v > 0, f"class {c} is empty"


if __name__ == "__main__":
    main()
