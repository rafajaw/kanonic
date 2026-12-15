#!/usr/bin/env python3
"""Sampler conformance vectors (spec §7), from an independent reference written from the SPEC TEXT, not from sampler.rs.

Exact integers throughout; no float.
  - ChaCha20 per RFC 8439 §2.3 (asserted against the RFC's own §2.3.2 keystream before anything is emitted);
  - u = little-endian u64 of keystream bytes 0..8 of block t, key = σ (32 bytes), nonce = 96 zero bits, counter = t;
  - the order: ê descending, index ascending (a total order);
  - D = Σ ê; θ = rshr(top_p_q16 · D, 16) (RNE right shift, ties to even);
  - kept = the minimal NON-EMPTY prefix of the order with Σ ê ≥ θ; D' = its sum;
  - r = (u · D') >> 64 (exact, a 128-bit product); the token = the first index in order whose cumulative ê > r.
The precondition the real softmax gives (the maximum numerator is L_exp(0) = 65535) holds in every vector; with
top_p_q16 ≥ 1 it makes θ ≥ rshr(65535, 16) = 1.

The TEMPERATURE path (§7.1–§7.2, from the request's integers to the token):
  - t_inv = RNE(2^24 / temperature_q12) for temperature_q12 >= 1, 0 (greedy) for 0; temperature_q12 >= 2^25 refused;
  - greedy: the highest logit, the lower index on a tie;
  - sampled: s_i = mulh(l_i, t_inv, 8) = RNE(l_i * t_inv / 2^8) (both signs, spec §2), the Q9.6 logits on Q5.10;
    ê_i = L_exp(max(s_i - max s, -32768)) from spec/luts/L_exp.bin (the table indexed by the input's i16 bit pattern,
    spec §5; the table itself is pinned by its manifest and reference/lut_vectors.py), then the draw above.

Writes spec/sampler_vectors.txt:
  V sigma_hex t top_p ehat u D theta kept Dp r token   -- the full draw from (σ, t)
  R u top_p ehat D theta kept Dp r token               -- the selection from a GIVEN u (reaches u = 0 and 2^64 - 1)
  T sigma_hex t temperature_q12 top_p L:logits t_inv ehat|- token -- the temperature path, from the logits (- greedy)
  N temperature_q12                                    -- a temperature the request refuses (>= 2^25)
  ehat is either L:<comma-separated u16> or G:<seed>:<n> -- n numerators from splitmix64 (see gen_ehat), max forced 65535
"""
import os
import random
import sys

M32, M64 = (1 << 32) - 1, (1 << 64) - 1


# ---------------------------------------------------------------- RFC 8439 §2.3 ChaCha20 block
def rotl(x, n):
    return ((x << n) | (x >> (32 - n))) & M32


def quarter(s, a, b, c, d):
    s[a] = (s[a] + s[b]) & M32; s[d] = rotl(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & M32; s[b] = rotl(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b]) & M32; s[d] = rotl(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & M32; s[b] = rotl(s[b] ^ s[c], 7)


def chacha20_block(key: bytes, counter: int, nonce: bytes) -> bytes:
    assert len(key) == 32 and len(nonce) == 12 and 0 <= counter <= M32
    le = lambda b: [int.from_bytes(b[i:i + 4], "little") for i in range(0, len(b), 4)]
    init = [0x61707865, 0x3320646E, 0x79622D32, 0x6B206574] + le(key) + [counter] + le(nonce)
    s = list(init)
    for _ in range(10):
        quarter(s, 0, 4, 8, 12); quarter(s, 1, 5, 9, 13); quarter(s, 2, 6, 10, 14); quarter(s, 3, 7, 11, 15)
        quarter(s, 0, 5, 10, 15); quarter(s, 1, 6, 11, 12); quarter(s, 2, 7, 8, 13); quarter(s, 3, 4, 9, 14)
    return b"".join(((s[i] + init[i]) & M32).to_bytes(4, "little") for i in range(16))


# RFC 8439 §2.3.2: key 00:01:..:1f, nonce 00:00:00:09:00:00:00:4a:00:00:00:00, counter 1; the RFC's serialized block.
RFC_232 = bytes.fromhex(
    "10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4e"
    "d2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e")
assert chacha20_block(bytes(range(32)), 1, bytes.fromhex("000000090000004a00000000")) == RFC_232, "RFC 8439 §2.3.2"


def draw_u(sigma: bytes, t: int) -> int:
    return int.from_bytes(chacha20_block(sigma, t, bytes(12))[:8], "little")


# ---------------------------------------------------------------- §7 selection
def rshr(x, k):  # RNE right shift by k, ties to even (spec §2), x >= 0 here
    q, r = x >> k, x & ((1 << k) - 1)
    half = 1 << (k - 1)
    return q + 1 if r > half or (r == half and q & 1) else q


def select(ehat, top_p, u):
    D = sum(ehat)
    theta = rshr(top_p * D, 16)
    order = sorted(range(len(ehat)), key=lambda i: (-ehat[i], i))
    s, kept = 0, None
    for m, i in enumerate(order):
        s += ehat[i]
        if s >= theta:
            kept = m + 1
            break
    assert kept is not None, "a prefix reaching θ always exists (Σ over all = D ≥ θ)"
    Dp = sum(ehat[i] for i in order[:kept])
    r = (u * Dp) >> 64
    c = 0
    for i in order[:kept]:
        c += ehat[i]
        if c > r:
            return D, theta, kept, Dp, r, i
    raise AssertionError("r < D' by construction")


# ---------------------------------------------------------------- §7.1–§7.2: the temperature path
L_EXP = None


def read_l_exp(x):
    """The table L_exp (spec §5) at a Q5.10 input in [-32768, 0], indexed by the input's i16 bit pattern."""
    global L_EXP
    if L_EXP is None:
        b = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "spec", "luts", "L_exp.bin"), "rb").read()
        assert len(b) == 131072
        L_EXP = [int.from_bytes(b[2 * i:2 * i + 2], "little") for i in range(65536)]
    assert -32768 <= x <= 0
    return L_EXP[x & 0xFFFF]


def round_shift_right_signed(x, s):  # spec §2: RNE(x / 2^s) on the real quotient, for both signs
    if s == 0:
        return x
    q = x >> s
    r = x - (q << s)
    half = 1 << (s - 1)
    return q + 1 if r > half or (r == half and q & 1) else q


def compute_t_inv(tq):  # spec §7.1
    assert 0 <= tq < 1 << 25
    if tq == 0:
        return 0
    q, r = divmod(1 << 24, tq)
    return q + 1 if 2 * r > tq or (2 * r == tq and q & 1) else q


def draw_at_temperature(sigma, t, tq, top_p, logits):
    """(t_inv, ê or None for greedy, the token) from the request's integers and the Q9.6 logits."""
    ti = compute_t_inv(tq)
    if ti == 0:
        return ti, None, min(range(len(logits)), key=lambda i: (-logits[i], i))
    s = [round_shift_right_signed(l * ti, 8) for l in logits]
    m = max(s)
    e = [read_l_exp(max(x - m, -32768)) for x in s]
    return ti, e, select(e, top_p, draw_u(sigma, t))[5]


# ---------------------------------------------------------------- generators
def splitmix64(state):
    state = (state + 0x9E3779B97F4A7C15) & M64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return state, z ^ (z >> 31)


def gen_ehat(seed, n):
    """n numerators: z = splitmix64 outputs from `seed`; e_i = (z >> 48) & 0xFFFF, zeroed when z & 7 == 0; then the
    entry at index (seed mod n) is set to 65535 (the softmax maximum). The Rust test must reproduce this exactly."""
    st, out = seed & M64, []
    for _ in range(n):
        st, z = splitmix64(st)
        out.append(0 if z & 7 == 0 else (z >> 48) & 0xFFFF)
    out[seed % n] = 65535
    return out


def main():
    rng = random.Random(20261120)
    lines = ["# generated by reference/sampler_vectors.py; do not edit"]
    cls = {"random": 0, "ties": 0, "theta_on_prefix": 0, "r_on_cumulative": 0, "u_extreme": 0, "top_p_1": 0,
           "top_p_all": 0, "zeros": 0, "n1": 0, "n2": 0, "full_vocab": 0, "t_high": 0,
           "temp_random": 0, "temp_named": 0, "temp_greedy": 0, "temp_clamp": 0, "temp_max": 0, "temp_refused": 0}

    def ehat_str(e):
        return "L:" + ",".join(map(str, e))

    def V(sigma, t, top_p, e, tag, estr=None):
        u = draw_u(sigma, t)
        D, th, kept, Dp, r, tok = select(e, top_p, u)
        lines.append(f"V {sigma.hex()} {t} {top_p} {estr or ehat_str(e)} {u} {D} {th} {kept} {Dp} {r} {tok}")
        cls[tag] += 1
        return D, th, kept, Dp, r, tok

    def R(u, top_p, e, tag):
        D, th, kept, Dp, r, tok = select(e, top_p, u)
        lines.append(f"R {u} {top_p} {ehat_str(e)} {D} {th} {kept} {Dp} {r} {tok}")
        cls[tag] += 1
        return D, th, kept, Dp, r, tok

    def rand_e(n, zero_frac=0.2, small=False):
        e = [0 if rng.random() < zero_frac else rng.randint(1, 16 if small else 65535) for _ in range(n)]
        e[rng.randrange(n)] = 65535
        return e

    sig = lambda: bytes(rng.randrange(256) for _ in range(32))
    tt = lambda: rng.randrange(1 << 32)
    for _ in range(400):                                          # random small vocabularies
        V(sig(), tt(), rng.randint(1, 65536), rand_e(rng.randint(3, 64)), "random")
    for _ in range(60):                                           # ties: all equal, and equal runs
        n = rng.randint(3, 40)
        e = [65535] * n if rng.random() < 0.3 else sorted([65535] + [rng.choice([7, 7, 7, 300, 300, 0]) for _ in range(n - 1)])
        V(sig(), tt(), rng.randint(1, 65536), e, "ties")
    found = 0                                                     # θ exactly on a prefix sum
    while found < 80:
        e = rand_e(rng.randint(3, 12), small=True)
        D = sum(e); order = sorted(range(len(e)), key=lambda i: (-e[i], i))
        pref = set(); s = 0
        for i in order:
            s += e[i]; pref.add(s)
        hits = [p for p in range(1, 65537) if rshr(p * D, 16) in pref]
        if hits:
            V(sig(), tt(), rng.choice(hits), e, "theta_on_prefix"); found += 1
    found = 0                                                     # r exactly on a cumulative sum (select's strict ">")
    while found < 80:
        e = [65535] + [rng.randint(1, 3) for _ in range(rng.randint(2, 6))]
        top_p = 65536
        D, th, kept, Dp, _, _ = select(e, top_p, 0)
        order = sorted(range(len(e)), key=lambda i: (-e[i], i))
        cums = []; c = 0
        for i in order[:kept]:
            c += e[i]; cums.append(c)
        target = rng.choice(cums[:-1]) if len(cums) > 1 else None
        if target is None:
            continue
        u = -(-(target << 64) // Dp)                              # the least u with (u·D') >> 64 == target
        if u <= M64 and (u * Dp) >> 64 == target:
            R(u, top_p, e, "r_on_cumulative"); found += 1
    for u in (0, 1, M64, M64 - 1):                                # u at its extremes
        for _ in range(5):
            R(u, rng.randint(1, 65536), rand_e(rng.randint(2, 30)), "u_extreme")
    for _ in range(20):
        V(sig(), tt(), 1, rand_e(rng.randint(2, 40)), "top_p_1")
        V(sig(), tt(), 65536, rand_e(rng.randint(2, 40)), "top_p_all")
        V(sig(), tt(), rng.randint(1, 65536), rand_e(rng.randint(2, 40), zero_frac=0.7), "zeros")
    for _ in range(10):
        V(sig(), tt(), rng.randint(1, 65536), [65535], "n1")
        V(sig(), tt(), rng.randint(1, 65536), rand_e(2), "n2")
        V(sig(), rng.choice([M32, M32 - 1, M32 - 2]), rng.randint(1, 65536), rand_e(rng.randint(2, 30)), "t_high")
    for seed in (1, 2, 3, 20261120, M64):                         # the full vocabulary, 163,840
        n = 163840  # CONFIG-ANCHOR: kimi-k3-full-config.json:text_config.vocab_size
        V(sig(), tt(), rng.choice([1, 58982, 65536, rng.randint(1, 65536)]), gen_ehat(seed, n), "full_vocab",
          estr=f"G:{seed}:{n}")

    # The temperature path, appended after every earlier record, from its OWN generator: the records above are
    # the same bytes as before it.
    rt = random.Random(77)

    def append_t_record(tq, top_p, logits, tag):
        sigma, t = bytes(rt.randrange(256) for _ in range(32)), rt.randrange(1 << 32)
        ti, e, tok = draw_at_temperature(sigma, t, tq, top_p, logits)
        es = "-" if e is None else ehat_str(e)
        lines.append(f"T {sigma.hex()} {t} {tq} {top_p} L:{','.join(map(str, logits))} {ti} {es} {tok}")
        cls[tag] += 1

    logit = lambda span: rt.randint(-span, span)
    for _ in range(200):                                          # random temperatures and Q9.6 logits
        append_t_record(rt.randint(1, 4 * 4096), rt.randint(1, 65536), [logit(2000) for _ in range(rt.randint(2, 48))], "temp_random")
    for tq in (1, 2, 3, 2867, 4095, 4096, 4097, 8192, 40960):     # named temperatures (τ = 0.7 is 2867)
        for _ in range(6):
            append_t_record(tq, rt.randint(1, 65536), [logit(3000) for _ in range(rt.randint(2, 40))], "temp_named")
    for _ in range(30):                                           # greedy, with ties at the maximum
        n = rt.randint(2, 30)
        ls = [logit(500) for _ in range(n)]
        top = max(ls)
        for j in rt.sample(range(n), rt.randint(1, min(3, n))):
            ls[j] = top
        append_t_record(0, rt.randint(1, 65536), ls, "temp_greedy")
    for _ in range(30):                                           # spans past the table's domain: the -32768 clamp
        append_t_record(rt.choice([1, 64, 4096]), rt.randint(1, 65536), [logit(1 << 30) for _ in range(rt.randint(2, 30))], "temp_clamp")
    for _ in range(10):                                           # the largest admitted temperature: t_inv = 1
        append_t_record((1 << 25) - 1, rt.randint(1, 65536), [logit(5000) for _ in range(rt.randint(2, 20))], "temp_max")
    for tq in (1 << 25, (1 << 25) + 1, 1 << 40):                  # refused at the request
        lines.append(f"N {tq}")
        cls["temp_refused"] += 1
    open(sys.argv[1] if len(sys.argv) > 1 else "spec/sampler_vectors.txt", "w").write("\n".join(lines) + "\n")
    print("classes:", cls, "| lines:", len(lines) - 1)
    for k, v in cls.items():
        assert v > 0, f"class {k} is empty: the vectors would be vacuous there"


if __name__ == "__main__":
    main()
