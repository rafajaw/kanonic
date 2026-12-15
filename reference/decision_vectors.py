#!/usr/bin/env python3
"""Decision-score conformance vectors (spec §8.8), from an independent reference written from the TEXT.

Writes spec/decision_vectors.json: for each case, the Q9.6 logits, the option ids, the request's `temperature_q12`,
and the reference's Q0.16 probabilities (in the option order) and margin — integers, exact.

The arithmetic, from the spec's text alone (§8.8, §7.2's `mulh_rne`, §5's `L_exp`, §2's RNE):
    temp_q12 = 0 if temperature_q12 == 0 else RNE(2^24 / temperature_q12)        the sampler's inverse
    s_i      = mulh_rne(logits[option_i], temp_q12, 8)                           RNE(x·m >> 8)
    m        = max(s)
    ê_i      = L_exp[clamp(s_i - m, -32768, 0)]                                  the machine's table, indexed by the
                                                                                 two's-complement of the i16
    p_i      = divRNE(ê_i · 2^16, Σ ê)                                           Q0.16
    margin   = top - second, ties to the lower OPTION index
`temperature_q12 == 0` is the one-hot limit: the largest logit's option gets 65536 (ties to the lower option index),
the margin is 65536.

The table is read from spec/luts/L_exp.bin (the blob the spec hash pins), 65,536 little-endian u16 entries.
Run from the repository root:  python3 reference/decision_vectors.py [OUT]
"""
import json
import struct
import sys


def rshr(x, s):
    """RNE right shift by s (ties to even), any sign: floor, canonical remainder, round up by the tie rule."""
    if s == 0:
        return x
    q = x >> s
    r = x - (q << s)  # in [0, 2^s) for both signs
    half = 1 << (s - 1)
    if r > half or (r == half and (q & 1)):
        q += 1
    return q


def mulh_rne(x, m, s):
    return rshr(x * m, s)


def div_rne(n, d, k):
    """RNE(n · 2^k / d), d > 0: floor, canonical remainder, round up iff r > d/2 or (r == d/2 and q odd)."""
    num = n << k
    q = num // d
    r = num - q * d
    if r > d - r or (r == d - r and (q & 1)):
        q += 1
    return q


def inverse_temperature(temperature_q12):
    """The sampler's inverse (spec §7.2): 0 for the greedy sentinel, else RNE(2^24 / temperature_q12)."""
    if temperature_q12 == 0:
        return 0
    return div_rne(1 << 24, temperature_q12, 0)


def load_exp(path="spec/luts/L_exp.bin"):
    raw = open(path, "rb").read()
    assert len(raw) == 65536 * 2, f"L_exp.bin is {len(raw)} bytes, not 65536 u16"
    return list(struct.unpack("<65536H", raw))


def exp_lookup(table, q):
    """L_exp at a Q5.10 input: the domain clamps to [-32768, 0], the index is the i16's two's complement."""
    q = max(-32768, min(0, q))
    return table[q & 0xFFFF]


def score(logits, options, temperature_q12, table):
    assert 2 <= len(options) <= 8
    assert len(set(options)) == len(options)
    assert all(0 <= o < len(logits) for o in options)
    if temperature_q12 == 0:
        best = 0
        for i in range(1, len(options)):
            if logits[options[i]] > logits[options[best]]:
                best = i
        probs = [0] * len(options)
        probs[best] = 65536
        return probs, 65536
    inv = inverse_temperature(temperature_q12)
    s = [mulh_rne(logits[o], inv, 8) for o in options]
    m = max(s)
    e = [exp_lookup(table, si - m) for si in s]
    den = sum(e)
    assert den > 0
    probs = [div_rne(ei << 16, den, 0) for ei in e]
    order = sorted(range(len(probs)), key=lambda i: (-probs[i], i))
    margin = probs[order[0]] - probs[order[1]]
    return probs, margin


def cases():
    """A deterministic spread: the temperatures, the answer-space sizes, ties, the clamp, the order, the edges."""
    c = []
    def add(logits, options, t):
        c.append({"logits": list(logits), "options": list(options), "temperature_q12": t})

    # Two options, the temperatures of §7.2 and the greedy limit.
    for t in (0, 1000, 4096, 16000, 40960):
        add([0, 4 << 6, 1 << 6], [0, 1], t)
    # Three to eight options, the answer spaces of a decision.
    add([0, 3 << 6, 1 << 6, -2 << 6], [0, 1, 2, 3], 4096)
    add([2 << 6, 0, -1 << 6, 3 << 6, 1 << 6], [0, 1, 2, 3, 4], 4096)
    add([0, 1 << 6, 2 << 6, 3 << 6, 4 << 6, 5 << 6, 6 << 6, 7 << 6], list(range(8)), 4096)
    # A tie at the top: the margin is 0 and the order is the request's.
    add([5 << 6, 5 << 6, 1 << 6], [0, 1, 2], 4096)
    add([5 << 6, 5 << 6, 1 << 6], [2, 0, 1], 4096)
    # The greedy tie: the LOWER option index of the two equal maxima.
    add([0, 7 << 6, 0, 7 << 6], [3, 1], 0)
    add([0, 7 << 6, 0, 7 << 6], [1, 3], 0)
    # The option ORDER binds the vector.
    add([0, 2 << 6, 1 << 6], [0, 1, 2], 4096)
    add([0, 2 << 6, 1 << 6], [2, 1, 0], 4096)
    add([0, 2 << 6, 1 << 6], [1, 0, 2], 4096)
    # The edges of the table's domain: a difference below -32768 clamps (the option keeps no mass).
    add([0, -400 << 6], [0, 1], 4096)
    add([0, -400 << 6], [1, 0], 4096)
    add([-32768, -32768 + 1, 0], [0, 1, 2], 16000)
    # The maximum at the first and at the last option.
    add([9 << 6, 0, 0], [0, 1, 2], 4096)
    add([0, 0, 9 << 6], [0, 1, 2], 4096)
    # The largest temperature the request admits.
    add([0, 1 << 6], [0, 1], (1 << 25) - 1)
    return c


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "spec/decision_vectors.json"
    table = load_exp()
    items = []
    for i, case in enumerate(cases()):
        probs, margin = score(case["logits"], case["options"], case["temperature_q12"], table)
        items.append({"case": i, **case, "probs": probs, "margin": margin})
    with open(out, "w") as f:
        json.dump({"cases": items}, f, indent=1)
        f.write("\n")
    print(f"wrote {out}: {len(items)} cases")


if __name__ == "__main__":
    main()
