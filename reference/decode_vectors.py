#!/usr/bin/env python3
"""Weight-decode conformance vectors (spec §3.1–§3.3), from an independent reference written from the TEXT, not from
the loader. Exact Fractions; IEEE binary32 / bfloat16 decoding written out here.

  F  f32 → bf16, round to nearest, ties to even (§3.3 "f32 → bf16 by RNE"); overflow to ±∞ per IEEE.
  Q  §3.2 per row: e_row = max ⌈log2|w_j|⌉ − 14 (−40 for a zero row); ŵ_j = sat16(RNE(w_j / 2^e_row)); ERR if a word
     is not finite.
  U  §3.1: low nibble = even column, bit 3 = sign, magnitude code → {0, ½, 1, 1½, 2, 3, 4, 6}, doubled; per 32-block
     scale byte s_w, recorded as the exponent s_w − 127 (value = doubled · 2^(exponent − 1) = Ŵ · 2^(s_w − 128)).
  X  §3.3 fake-quant per 32-block along the row: t = ⌈log2(amax / 6)⌉ (smallest t with amax ≤ 6·2^t); each element
     |w| / 2^t to the nearest E2M1 level, midpoint ties toward the LARGER magnitude, sign kept, doubled; the exponent
     recorded is t (value = doubled · 2^(t − 1)). An all-zero block records −127 (the code's ZERO_BLOCK_SCALE_EXP: the
     spec is silent there).

Writes spec/decode_vectors.txt:
  F <f32 hex> <bf16 hex>
  Q rows cols <bf16 hex,..> <e_row,..> <ŵ,..>          or  Q rows cols <bf16 hex,..> ERR
  U rows cols <packed hex> <scale bytes hex> <doubled,..> <exponent,..>
  X rows cols <bf16 hex,..> <doubled,..> <exponent,..>
"""
import random
import sys
from fractions import Fraction as Fr

LEVELS = [Fr(0), Fr(1, 2), Fr(1), Fr(3, 2), Fr(2), Fr(3), Fr(4), Fr(6)]


# ---------------------------------------------------------------- IEEE decoding
def f32_value(bits):
    s = -1 if bits >> 31 else 1
    e, m = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    if e == 0xFF:
        return s * float("inf") if m == 0 else None
    return s * (Fr(m, 1 << 149) if e == 0 else Fr((1 << 23) + m) * Fr(2) ** (e - 150))


def bf16_value(w):
    s = -1 if w >> 15 else 1
    e, m = (w >> 7) & 0xFF, w & 0x7F
    if e == 0xFF:
        return None                                  # not finite
    return s * (Fr(m, 1 << 133) if e == 0 else Fr(128 + m) * Fr(2) ** (e - 134))


def floor_log2(x: Fr) -> int:                        # x > 0
    t = x.numerator.bit_length() - x.denominator.bit_length()
    while Fr(2) ** t > x:
        t -= 1
    while Fr(2) ** (t + 1) <= x:
        t += 1
    return t


def ceil_log2(x: Fr) -> int:                         # the smallest c with x ≤ 2^c
    f = floor_log2(x)
    return f if Fr(2) ** f == x else f + 1


def bf16_encode(v: Fr, neg: bool) -> int:
    """An exactly representable magnitude v ≥ 0 (or ≥ 2^128 → ∞) to bf16 bits."""
    sign = 0x8000 if neg else 0
    if v == 0:
        return sign
    if v >= Fr(2) ** 128:
        return sign | 0x7F80
    if v < Fr(2) ** -126:
        n = v * Fr(2) ** 133
        assert n.denominator == 1 and n < 128
        return sign | int(n)
    E = floor_log2(v)
    M = v / Fr(2) ** (E - 7) - 128
    assert M.denominator == 1 and 0 <= M < 128
    return sign | ((E + 127) << 7) | int(M)


def f32_to_bf16(bits):
    v = f32_value(bits)
    neg = bool(bits >> 31)
    if isinstance(v, float):                         # ±∞
        return (0x8000 if neg else 0) | 0x7F80
    a = abs(v)
    if a == 0:
        return 0x8000 if neg else 0
    ulp = Fr(2) ** -133 if a < Fr(2) ** -126 else Fr(2) ** (floor_log2(a) - 7)
    return bf16_encode(round(a / ulp) * ulp, neg)    # round() on a Fraction: half to even


def sat16(x):
    return max(-32768, min(32767, x))


def quant_rows(words, rows, cols):
    vals = [bf16_value(w) for w in words]
    if any(v is None for v in vals):
        return None
    e_rows, q = [], []
    for r in range(rows):
        row = vals[r * cols:(r + 1) * cols]
        nz = [abs(v) for v in row if v != 0]
        e = max(ceil_log2(a) for a in nz) - 14 if nz else -40
        e_rows.append(e)
        q += [sat16(round(v / Fr(2) ** e)) for v in row]
    return e_rows, q


def unpack(packed, scales, rows, cols):
    doubled = []
    for byte in packed:
        for nib in (byte & 0xF, byte >> 4):          # low nibble = the even column
            mag = 2 * LEVELS[nib & 7]
            doubled.append(int(-mag if nib & 8 else mag))
    return doubled, [b - 127 for b in scales]


def nearest_level(y: Fr) -> Fr:                      # y ∈ [0, 6]; midpoint ties toward the larger level
    for lo, hi in zip(LEVELS, LEVELS[1:]):
        mid = (lo + hi) / 2
        if y < mid:
            return lo
        if y == mid:
            return hi
    return LEVELS[-1]


def fake_quant(words, rows, cols):
    vals = [bf16_value(w) for w in words]
    doubled, exps = [], []
    for r in range(rows):
        for b in range(cols // 32):
            blk = vals[r * cols + 32 * b: r * cols + 32 * b + 32]
            amax = max(abs(v) for v in blk)
            if amax == 0:
                exps.append(-127)
                doubled += [0] * 32
                continue
            t = ceil_log2(amax / 6)
            assert amax <= 6 * Fr(2) ** t and not amax <= 6 * Fr(2) ** (t - 1)
            exps.append(t)
            for v in blk:
                lv = nearest_level(abs(v) / Fr(2) ** t)
                doubled.append(int(2 * lv) * (-1 if v < 0 else 1))
    # the doubled values must be in the doubled level set, by construction
    return doubled, exps


def main():
    rng = random.Random(20261120 + 4)
    lines = ["# generated by reference/decode_vectors.py; do not edit"]
    cls = {k: 0 for k in ["f_random", "f_tie", "f_carry", "f_overflow", "f_zero", "f_sub", "f_inf",
                          "q_random", "q_pow2", "q_half", "q_zero", "q_sub", "q_max", "q_tiny", "q_err",
                          "u_random", "u_allbytes", "u_scale_ff", "x_random", "x_band", "x_exact6", "x_ulp6", "x_mid", "x_zero",
                          "x_tiny", "x_large"]}
    hx = lambda ws: ",".join(f"{w:04x}" for w in ws)
    js = lambda xs: ",".join(map(str, xs))

    def F(bits, tag):
        lines.append(f"F {bits:08x} {f32_to_bf16(bits):04x}"); cls[tag] += 1

    def finite_f32():
        while True:
            b = rng.getrandbits(32)
            if (b >> 23) & 0xFF != 0xFF:
                return b
    for _ in range(400):
        F(finite_f32(), "f_random")
    for _ in range(120):                              # exact ties: low 16 bits = 0x8000, both lsb parities
        F((finite_f32() & 0xFFFF0000) | 0x8000, "f_tie")
    for _ in range(30):                               # mantissa top 7 bits all ones, rounding up → exponent bump
        e = rng.randint(1, 253)
        F((rng.getrandbits(1) << 31) | (e << 23) | 0x7F0000 | rng.choice([0x8000, 0x8001, 0xFFFF]), "f_carry")
    for b in (0x7F7FFFFF, 0xFF7FFFFF, 0x7F7F8000, 0x7F7F7FFF, 0x7F7E8000, 0x7F7F0000):
        F(b, "f_overflow")
    for b in (0x00000000, 0x80000000):
        F(b, "f_zero")
    for _ in range(40):
        F((rng.getrandbits(1) << 31) | rng.randint(1, 0x7FFFFF), "f_sub")
    for b in (0x7F800000, 0xFF800000):
        F(b, "f_inf")

    def finite_bf16():
        while True:
            w = rng.getrandbits(16)
            if (w >> 7) & 0xFF != 0xFF:
                return w

    def Q(words, rows, cols, tag):
        res = quant_rows(words, rows, cols)
        lines.append(f"Q {rows} {cols} {hx(words)} " + ("ERR" if res is None else f"{js(res[0])} {js(res[1])}"))
        cls[tag] += 1

    def band_bf16(lo, hi):                            # a finite bf16 with exponent field in [lo, hi]
        return (rng.getrandbits(1) << 15) | (rng.randint(lo, hi) << 7) | rng.getrandbits(7)
    for _ in range(200):
        rows, cols = rng.randint(1, 4), rng.randint(1, 16)
        Q([finite_bf16() for _ in range(rows * cols)], rows, cols, "q_random")
    for _ in range(100):                              # a narrow exponent band: most elements keep many bits
        rows, cols = rng.randint(1, 3), rng.randint(2, 16)
        c = rng.randint(100, 150)
        Q([band_bf16(c - 10, c) for _ in range(rows * cols)], rows, cols, "q_random")
    for _ in range(60):                               # powers of two at the row max
        cols = rng.randint(1, 12); c = rng.randint(2, 252)
        ws = [(rng.getrandbits(1) << 15) | (c << 7)] + [band_bf16(max(1, c - 12), c - 1) for _ in range(cols - 1)]
        rng.shuffle(ws); Q(ws, 1, cols, "q_pow2")
    found = 0
    while found < 80:                                 # RNE halves of w / 2^e_row
        e_row = rng.randint(-120, 100)
        top = Fr(2) ** (e_row + 14)                   # a power of two: ⌈log2⌉ = e_row + 14 exactly
        others = []
        for _ in range(rng.randint(1, 8)):
            k = rng.randint(0, 120)
            v = (2 * k + 1) * Fr(2) ** (e_row - 1)    # (2k+1)/2 after the division: an exact half
            if v < Fr(2) ** -133 or v >= top:
                continue
            try:
                others.append(bf16_encode(v, rng.random() < 0.5))
            except AssertionError:
                continue
        if not others or top >= Fr(2) ** 128 or top < Fr(2) ** -126:
            continue
        ws = [bf16_encode(top, False)] + others
        rng.shuffle(ws)
        Q(ws, 1, len(ws), "q_half"); found += 1
    for _ in range(10):
        cols = rng.randint(1, 8)
        Q([rng.choice([0, 0x8000]) for _ in range(cols)], 1, cols, "q_zero")
    for _ in range(20):
        cols = rng.randint(1, 8)
        Q([(rng.getrandbits(1) << 15) | rng.randint(0, 127) for _ in range(cols)], 1, cols, "q_sub")
    for _ in range(10):
        cols = rng.randint(1, 8)
        Q([0x7F7F] + [finite_bf16() for _ in range(cols - 1)], 1, cols, "q_max")
    for _ in range(20):
        c = rng.randint(140, 250)
        Q([band_bf16(c, c)] + [band_bf16(1, c - 40) for _ in range(5)], 1, 6, "q_tiny")
    for w in (0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x7F81):
        Q([0x3F80, w, 0x4000], 1, 3, "q_err")
    for w in (0x7F80, 0x7FC0):
        Q([0x3F80, 0x4000, 0x4040, w], 2, 2, "q_err")

    def U(rows, cols, packed, scales, tag):
        d, e = unpack(packed, scales, rows, cols)
        lines.append(f"U {rows} {cols} {bytes(packed).hex()} {bytes(scales).hex()} {js(d)} {js(e)}"); cls[tag] += 1
    for _ in range(100):
        rows, nb = rng.randint(1, 3), rng.randint(1, 2)
        cols = 32 * nb
        U(rows, cols, [rng.getrandbits(8) for _ in range(rows * cols // 2)],
          [rng.choice([0, 1, 127, 254, rng.randint(0, 254)]) for _ in range(rows * nb)], "u_random")
    U(1, 512, list(range(256)), [0, 1, 127, 254, 2, 100, 200, 126, 128, 253, 3, 50, 150, 250, 10, 20], "u_allbytes")

    def X(rows, cols, words, tag):
        d, e = fake_quant(words, rows, cols)
        lines.append(f"X {rows} {cols} {hx(words)} {js(d)} {js(e)}"); cls[tag] += 1
        return d, e

    def blk_band(lo, hi):
        return [band_bf16(lo, hi) for _ in range(32)]
    for _ in range(80):
        X(1, 32, [finite_bf16() for _ in range(32)], "x_random")
    for _ in range(150):
        c = rng.randint(20, 230); rows, nb = rng.randint(1, 2), rng.randint(1, 2)
        X(rows, 32 * nb, [band_bf16(c - 4, c) for _ in range(32 * nb * rows)], "x_band")
    for _ in range(40):                               # amax = 6·2^t exactly
        t = rng.randint(-100, 100)
        top = bf16_encode(6 * Fr(2) ** t, rng.random() < 0.5)
        c = (top >> 7) & 0xFF
        ws = [top] + [band_bf16(max(1, c - 4), c - 1) for _ in range(31)]
        rng.shuffle(ws); X(1, 32, ws, "x_exact6")
    for _ in range(40):                               # one ulp either side of 6·2^t
        t = rng.randint(-100, 100)
        six = bf16_encode(6 * Fr(2) ** t, False)
        top = six + rng.choice([1, -1])
        c = (top >> 7) & 0xFF
        ws = [top] + [band_bf16(max(1, c - 4), c - 1) for _ in range(31)]
        rng.shuffle(ws); X(1, 32, ws, "x_ulp6")
    ties = 0
    MIDS = [(LEVELS[i] + LEVELS[i + 1]) / 2 for i in range(7)]
    for _ in range(40):                               # every midpoint exactly, both signs, beside amax = 6·2^t
        t = rng.randint(-60, 60)
        ws = [bf16_encode(6 * Fr(2) ** t, False)]
        for m in MIDS:
            ws.append(bf16_encode(m * Fr(2) ** t, False)); ws.append(bf16_encode(m * Fr(2) ** t, True))
        ws.append(bf16_encode(Fr(1, 8) * Fr(2) ** t, False))      # below the first midpoint → 0
        while len(ws) < 32:
            ws.append(bf16_encode(rng.choice(LEVELS[1:]) * Fr(2) ** t, rng.random() < 0.5))
        rng.shuffle(ws)
        X(1, 32, ws, "x_mid")
        ties += sum(1 for w in ws if abs(bf16_value(w)) / Fr(2) ** t in MIDS)
    assert ties >= 40 * 14, f"only {ties} exact E2M1 midpoints"
    for _ in range(10):
        X(1, 32, [rng.choice([0, 0x8000]) for _ in range(32)], "x_zero")
    for _ in range(10):                               # subnormal amax: t < −127, below every E8M0 byte (item 3)
        d, e = X(1, 32, [(rng.getrandbits(1) << 15) | rng.randint(0, 127) for _ in range(32)], "x_tiny")
        assert e[0] < -127 or e[0] == -127, e
    for _ in range(10):
        X(1, 32, blk_band(240, 254), "x_large")
    # The scale byte 0xFF: s = 128, not special-cased (§3.3). Appended after every earlier record, from its
    # OWN generator, so the records above are the same bytes as before it.
    rf = random.Random(77)
    for _ in range(12):
        rows, nb = rf.randint(1, 2), rf.randint(1, 2)
        cols = 32 * nb
        scales = [0xFF] + [rf.choice([0xFF, 0xFF, 0, 127, 254]) for _ in range(rows * nb - 1)]
        U(rows, cols, [rf.getrandbits(8) for _ in range(rows * cols // 2)], scales, "u_scale_ff")
    out = sys.argv[1] if len(sys.argv) > 1 else "spec/decode_vectors.txt"
    open(out, "w").write("\n".join(lines) + "\n")
    print("classes:", cls, "| exact E2M1 midpoints:", ties, "| lines:", len(lines) - 1)
    for c, v in cls.items():
        assert v > 0, f"class {c} is empty"


if __name__ == "__main__":
    main()
