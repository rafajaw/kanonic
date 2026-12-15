#!/usr/bin/env python3
"""An independent reference for the eight nonlinearity tables (spec §5): every entry of every `spec/luts/L_*.bin`
recomputed with Python's `decimal` (the standard library's arbitrary-precision arithmetic) and compared.

Each entry is `RNE(f(x) * 2^out)` of the exact real value, saturated to the output's range. This script evaluates `f`
at 60 significant digits and refuses to round a value that lies within 1e-25 of a rounding boundary (none does: a
transcendental function of a nonzero rational input is irrational, and the entries at zero are exact).

Usage, from the repository root:  python3 -I reference/lut_vectors.py [spec/luts]
Exit 0: every entry of the eight tables agrees. Exit 1: a mismatch, a table of the wrong size, or a value too close
to a rounding boundary to decide.
"""
import sys
from decimal import Decimal, getcontext, ROUND_FLOOR
from pathlib import Path

getcontext().prec = 60
ONE = Decimal(1)
HALF = Decimal("0.5")
GUARD = Decimal("1e-25")


class TooClose(Exception):
    pass


def rne(v):
    """Round `v` to the nearest integer, ties to even. A value within GUARD of a tie that is not an exact tie cannot be
    decided at this precision and is refused."""
    lo = v.to_integral_value(rounding=ROUND_FLOOR)
    frac = v - lo
    if frac == HALF:
        return int(lo) + (int(lo) & 1)
    if abs(frac - HALF) < GUARD:
        raise TooClose(str(v))
    return int(lo) + (1 if frac > HALF else 0)


def sigmoid(x):
    return ONE / (ONE + (-x).exp())


def tanh(y):
    e = (2 * y).exp()
    return (e - ONE) / (e + ONE)


def signed(i):
    """The int16 a table index stands for: the index is the input's 16-bit pattern."""
    return i - 65536 if i >= 32768 else i


def bf16_value(word):
    """The exact value of a bf16 word, or None for an infinity or a NaN."""
    sign, exp, man = word >> 15, (word >> 7) & 0xFF, word & 0x7F
    if exp == 255:
        return None
    mag = Decimal(man) / 128 * Decimal(2) ** -126 if exp == 0 else (ONE + Decimal(man) / 128) * Decimal(2) ** (exp - 127)
    return -mag if sign else mag


def sat(v, lo, hi):
    return max(lo, min(hi, v))


def entry_sig(i):
    return sat(rne(sigmoid(Decimal(signed(i)) / 512) * 32768), 0, 32767)


def entry_silu(i):
    x = Decimal(signed(i)) / 512
    return sat(rne(x * sigmoid(x) * 512), -32768, 32767)


def entry_exp(i):
    x = min(signed(i), 0)  # the input clamp [-32768, 0]: past it the entry is the boundary's
    return sat(rne((Decimal(x) / 1024).exp() * 65536), 0, 65535)


def entry_tanh4(i):
    return sat(rne(4 * tanh(Decimal(signed(i)) / 512 / 4) * 4096), -32768, 32767)


def entry_tanh25(i):
    return sat(rne(25 * tanh(Decimal(signed(i)) / 512 / 25) * 1024), -32768, 32767)


def entry_expg(i):
    x = sat(signed(i), -20480, 0)  # the input clamp [-5, 0] on Q3.12
    return sat(rne((Decimal(x) / 4096).exp() * 65536), 0, 65535)


def entry_sp(i):
    return sat(rne((ONE + (Decimal(signed(i)) / 512).exp()).ln() * 512), -32768, 32767)


def entry_alog(word):
    x = bf16_value(word)
    if x is None:
        return 0  # a non-finite word has no value: its entry is 0 and is never read (spec §3.4)
    if x > 50:
        return 32767  # e^50 * 2^11 is far past the rail
    if x < -50:
        return 0  # e^-50 * 2^11 is far below one half
    return sat(rne(x.exp() * 2048), -32768, 32767)


# name, the entry function, whether the stored words are signed
TABLES = [
    ("L_sig", entry_sig, False),
    ("L_silu", entry_silu, True),
    ("L_exp", entry_exp, False),
    ("L_tanh4", entry_tanh4, True),
    ("L_tanh25", entry_tanh25, True),
    ("L_expg", entry_expg, False),
    ("L_sp", entry_sp, True),
    ("L_alog", entry_alog, True),
]


def main():
    luts = Path(sys.argv[1] if len(sys.argv) > 1 else "spec/luts")
    fails = 0
    for name, entry, is_signed in TABLES:
        blob = (luts / f"{name}.bin").read_bytes()
        if len(blob) != 131072:
            print(f"{name}: {len(blob)} bytes, not 131072")
            fails += 1
            continue
        bad = 0
        for i in range(65536):
            stored = int.from_bytes(blob[2 * i:2 * i + 2], "little", signed=is_signed)
            try:
                want = entry(i)
            except TooClose as e:
                print(f"{name}[{i}]: {e} is too close to a rounding boundary to decide")
                bad += 1
                continue
            if stored != want:
                if bad < 5:
                    print(f"{name}[{i}]: the table holds {stored}, the reference computes {want}")
                bad += 1
        print(f"{name}: 65536 entries, {bad} mismatches")
        fails += bad
    print(f"LUT_REFERENCE_FAILS: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
