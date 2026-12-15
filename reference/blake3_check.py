#!/usr/bin/env python3
"""Every reference BLAKE3 copy (each generator in reference/ that defines its own `blake3`, written from the BLAKE3
specification) against the BLAKE3 team's OFFICIAL test vectors (`reference/blake3_test_vectors.json`, git blob f6da917…):
every case, the plain hash mode the references implement, its first 32 bytes. The copies are found by scanning, not
listed, so a generator that adds its own BLAKE3 is checked without being named here.

    python3 -I reference/blake3_check.py          prints "BLAKE3_CHECK: <copy> N cases, F fail" per copy; exit 0 iff all 0"""
import hashlib
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# In reference/, NOT spec/: these are the BLAKE3 team's vectors for the hash function itself, not a conformance artifact
# of this spec (which names BLAKE3), so the spec hash does not bind them and spec/'s coverage gate does not apply.
PATH = os.path.join(HERE, "blake3_test_vectors.json")
# The file is pinned to the official one, so a shrunken or altered file cannot pass (with the last case dropped, a
# check without this pin passes on 34 cases). The SHA-256 is the third-party file identity recorded at the fetch.
OFFICIAL_SHA256 = "dcb91ea8accc77e6d6e632af7cdc1a99a9f3ae78cf648da595c7d064db32f624"
raw = open(PATH, "rb").read()
if hashlib.sha256(raw).hexdigest() != OFFICIAL_SHA256:
    sys.exit(f"BLAKE3_CHECK: {PATH} is not the official file (sha256 {hashlib.sha256(raw).hexdigest()})")
V = json.loads(raw)
if len(V["cases"]) != 35:
    sys.exit(f"BLAKE3_CHECK: {len(V['cases'])} cases, not the official 35")
bad = 0
COPIES = sorted(f[:-3] for f in os.listdir(HERE) if f.endswith(".py") and f != os.path.basename(__file__)
                and "\ndef blake3(" in open(os.path.join(HERE, f), encoding="utf-8").read())
if len(COPIES) < 6:
    sys.exit(f"BLAKE3_CHECK: found only {COPIES}: the scan is not reaching the generators")
for name in COPIES:
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fails = 0
    for c in V["cases"]:
        data = bytes(i % 251 for i in range(c["input_len"]))
        if mod.blake3(data).hex() != c["hash"][:64]:
            fails += 1
    bad += fails
    print(f"BLAKE3_CHECK: {name}.blake3 {len(V['cases'])} cases, {fails} fail")
sys.exit(1 if bad else 0)
