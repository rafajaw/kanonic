#!/usr/bin/env python3
"""The request's conformance vectors (spec §7.1, §7.2, §8.4), from an independent reference written from the rules'
TEXT: BLAKE3 from the BLAKE3 specification (the same code as `tree_vectors.py`, copied so this file stands alone), then
the tree rules, then the records.

  start           = record(START, [spec_root, model_root, state_root])
  tokens(ids)     = list(TOKENS, u64_leaf(id) per id)
  request         = record(INFERENCE_REQUEST, [start, tokens(input), u64_leaf(max_output_tokens),
                           u64_leaf(temperature_q12), u64_leaf(top_p_q16), value_leaf(client_nonce),
                           u64_leaf(state_commit_interval)])
  sampler_seed    = BLAKE3(SAMPLER_SEED ‖ request)
  the bytes       = spec_root ‖ model_root ‖ state_root ‖ n_in ‖ input tokens ‖ max_output_tokens ‖ temperature_q12
                    ‖ top_p_q16 ‖ client_nonce ‖ state_commit_interval      (u64 little-endian, digests 32 bytes)

The decision claim (spec §8.8):
  options         = list(DECISION_OPTIONS, u64_leaf(id) per option)
  decision        = record(DECISION_REQUEST, [start, tokens(input), options, u64_leaf(temperature_q12),
                           value_leaf(client_nonce), u64_leaf(state_commit_interval)])
  its bytes       = DECISION_REQUEST ‖ spec_root ‖ model_root ‖ state_root ‖ n_in ‖ input tokens ‖ n_opts ‖ options
                    ‖ temperature_q12 ‖ client_nonce ‖ state_commit_interval
  score           = list(DECISION_SCORE, u64_leaf(p) per probability)
  its last post   = record(DECISION_POST, [u64_leaf(m), ops_root, score])
  that post's bytes = DECISION_POST ‖ m ‖ ops_root ‖ k ‖ p_1 … p_k

Writes spec/request_vectors.json:
  starts:      [{spec_root, model_root, state_root, root}]
  requests:    [{start, input_tokens, max_output_tokens, temperature_q12, top_p_q16, client_nonce,
                 state_commit_interval, root, sampler_seed, encoded}]          (start: an index into starts)
  temperatures: [{temperature_q12, inverse_q12 | null}]   the machine's inverse RNE(2^24 / t), ties to even (exact
                 rational rounding); null where refused (t >= 2^25: the inverse would round to 0, the greedy sentinel)
  top_ps:      [{top_p_q16, valid}]                       valid 1 ..= 65536
  decision_requests: [{start, input_tokens, options, temperature_q12, client_nonce, state_commit_interval, root, encoded}]
  decision_posts:    [{index, ops_root, score, root, encoded}]
    python3 -I reference/request_vectors.py [out]
"""
import json
import struct
import sys
from fractions import Fraction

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
START = b"kanonic:k3q:start:v1"
TOKENS = b"kanonic:k3q:tokens:v1"
INFERENCE_REQUEST = b"kanonic:k3q:inference-request:v1"
DECISION_REQUEST = b"kanonic:k3q:decision-request:v1"
DECISION_OPTIONS = b"kanonic:k3q:decision-options:v1"
DECISION_SCORE = b"kanonic:k3q:decision-score:v1"
DECISION_POST = b"kanonic:k3q:decision-post:v1"
SAMPLER_SEED = b"kanonic:k3q:sampler-seed:v1"


def value_leaf(value: bytes) -> bytes:
    return blake3(TREE_LEAF + value)


def u64_leaf(n: int) -> bytes:
    return value_leaf(n.to_bytes(8, "little"))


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


def tokens_root(ids):
    return list_root(TOKENS, [u64_leaf(t) for t in ids])


def start_root(s):
    return record_root(START, [s["spec_root"], s["model_root"], s["state_root"]])


def request_root(r, starts):
    return record_root(INFERENCE_REQUEST, [
        start_root(starts[r["start"]]),
        tokens_root(r["input_tokens"]),
        u64_leaf(r["max_output_tokens"]),
        u64_leaf(r["temperature_q12"]),
        u64_leaf(r["top_p_q16"]),
        value_leaf(r["client_nonce"]),
        u64_leaf(r["state_commit_interval"]),
    ])


def encode_request(r, starts):
    """The request's bytes of spec 8.4, written from its text alone: u64 little-endian integers, 32-byte digests, the
    token list prefixed by its count."""
    s = starts[r["start"]]
    u64 = lambda v: struct.pack("<Q", v)
    out = s["spec_root"] + s["model_root"] + s["state_root"]
    out += u64(len(r["input_tokens"])) + b"".join(u64(t) for t in r["input_tokens"])
    out += u64(r["max_output_tokens"]) + u64(r["temperature_q12"]) + u64(r["top_p_q16"])
    out += r["client_nonce"] + u64(r["state_commit_interval"])
    return out


def decision_root(d, starts):
    return record_root(DECISION_REQUEST, [
        start_root(starts[d["start"]]),
        tokens_root(d["input_tokens"]),
        list_root(DECISION_OPTIONS, [u64_leaf(o) for o in d["options"]]),
        u64_leaf(d["temperature_q12"]),
        value_leaf(d["client_nonce"]),
        u64_leaf(d["state_commit_interval"]),
    ])


def encode_decision_request(d, starts):
    """The decision request's bytes of spec 8.8: its tag, then the token request's layout with the options (count
    first) in place of max_output_tokens and top_p_q16."""
    s = starts[d["start"]]
    u64 = lambda v: struct.pack("<Q", v)
    out = DECISION_REQUEST + s["spec_root"] + s["model_root"] + s["state_root"]
    out += u64(len(d["input_tokens"])) + b"".join(u64(t) for t in d["input_tokens"])
    out += u64(len(d["options"])) + b"".join(u64(o) for o in d["options"])
    out += u64(d["temperature_q12"]) + d["client_nonce"] + u64(d["state_commit_interval"])
    return out


def decision_post_root(p):
    return record_root(DECISION_POST, [u64_leaf(p["index"]), p["ops_root"], list_root(DECISION_SCORE, [u64_leaf(x) for x in p["score"]])])


def encode_decision_post(p):
    u64 = lambda v: struct.pack("<Q", v)
    return DECISION_POST + u64(p["index"]) + p["ops_root"] + u64(len(p["score"])) + b"".join(u64(x) for x in p["score"])


def inverse_q12(t):
    """The machine's inverse temperature from the request's tau x 4096: 0 for greedy, RNE(2^24 / t) otherwise, None
    where refused. Python's round() on a Fraction rounds half to even."""
    if t == 0:
        return 0
    if t >= 2 ** 25:
        return None
    return round(Fraction(2 ** 24, t))


def pattern(n: int, seed: int) -> bytes:
    return bytes((31 * i + seed) % 251 for i in range(n))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "spec/request_vectors.json"
    starts = [
        {"spec_root": pattern(32, 1), "model_root": pattern(32, 2), "state_root": pattern(32, 3)},
        {"spec_root": pattern(32, 1), "model_root": pattern(32, 2), "state_root": pattern(32, 4)},
        {"spec_root": bytes(32), "model_root": bytes(32), "state_root": bytes(32)},
    ]
    # The edges: no input, one token, the largest ids; greedy, tau = 1, the largest valid temperature; top-p at its two
    # ends; a zero nonce; K at 1, 4 and the cap 1024; max_output_tokens 0 and 2^64 - 1.
    requests = [
        {"start": 0, "input_tokens": [5, 6, 7], "max_output_tokens": 4, "temperature_q12": 4096, "top_p_q16": 58982,
         "client_nonce": pattern(32, 9), "state_commit_interval": 4},
        {"start": 1, "input_tokens": [5, 6, 7], "max_output_tokens": 4, "temperature_q12": 4096, "top_p_q16": 58982,
         "client_nonce": pattern(32, 9), "state_commit_interval": 4},
        {"start": 0, "input_tokens": [], "max_output_tokens": 0, "temperature_q12": 0, "top_p_q16": 65536,
         "client_nonce": bytes(32), "state_commit_interval": 1},
        {"start": 2, "input_tokens": [163839, 0, 2**32], "max_output_tokens": 2**64 - 1, "temperature_q12": 2**25 - 1,
         "top_p_q16": 1, "client_nonce": pattern(32, 200), "state_commit_interval": 1024},
        {"start": 0, "input_tokens": list(range(100, 108)), "max_output_tokens": 2, "temperature_q12": 4096,
         "top_p_q16": 58982, "client_nonce": pattern(32, 9), "state_commit_interval": 4},
        {"start": 0, "input_tokens": [1], "max_output_tokens": 2, "temperature_q12": 0, "top_p_q16": 65536,
         "client_nonce": bytes(32), "state_commit_interval": 4},
    ]
    for r in requests:
        r["root"] = request_root(r, starts)
        r["sampler_seed"] = blake3(SAMPLER_SEED + r["root"])
        r["encoded"] = encode_request(r, starts)
        assert len(r["encoded"]) == 32 * 3 + 8 + 8 * len(r["input_tokens"]) + 8 * 3 + 32 + 8, "spec 8.4: the request's bytes"
    for s in starts:
        s["root"] = start_root(s)
    assert len({r["root"] for r in requests}) == len(requests), "every vector request differs"

    temps = [0, 1, 2, 3, 7, 4095, 4096, 4097, 8192, 12288, 2 ** 23, 2 ** 24 - 1, 2 ** 24, 2 ** 24 + 1, 3 * 2 ** 23,
             2 ** 25 - 1, 2 ** 25, 2 ** 25 + 1, 2 ** 32, 2 ** 64 - 1]
    temperatures = [{"temperature_q12": t, "inverse_q12": inverse_q12(t)} for t in temps]
    assert inverse_q12(4096) == 4096 and inverse_q12(8192) == 2048 and inverse_q12(2 ** 25 - 1) == 1
    top_ps = [{"top_p_q16": v, "valid": 1 <= v <= 65536} for v in [0, 1, 2, 58982, 65535, 65536, 65537, 2 ** 32, 2 ** 64 - 1]]

    # The decision claim's records: two and eight options, the options' ORDER (two requests that differ only by it),
    # greedy and the largest temperature, one input token, the cadences 1 and 1024, the largest vocabulary id.
    decisions = [
        {"start": 0, "input_tokens": [5, 6, 7], "options": [7, 11], "temperature_q12": 4096, "client_nonce": pattern(32, 9),
         "state_commit_interval": 4},
        {"start": 0, "input_tokens": [5, 6, 7], "options": [11, 7], "temperature_q12": 4096, "client_nonce": pattern(32, 9),
         "state_commit_interval": 4},
        {"start": 1, "input_tokens": [1], "options": [0, 1, 2, 3, 4, 5, 6, 163839], "temperature_q12": 0,
         "client_nonce": bytes(32), "state_commit_interval": 1},
        {"start": 2, "input_tokens": list(range(100, 110)), "options": [163839, 2], "temperature_q12": 2 ** 25 - 1,
         "client_nonce": pattern(32, 77), "state_commit_interval": 1024},
    ]
    for d in decisions:
        d["root"] = decision_root(d, starts)
        d["encoded"] = encode_decision_request(d, starts)
        assert d["encoded"].startswith(DECISION_REQUEST), "spec 8.8: the kind's tag first"
    assert len({d["root"] for d in decisions}) == len(decisions), "the options' order is bound by the root"
    decision_posts = [
        {"index": 1, "ops_root": pattern(32, 50), "score": [65536, 0]},
        {"index": 2, "ops_root": pattern(32, 51), "score": [32768, 32768]},
        {"index": 1024, "ops_root": bytes(32), "score": [8192] * 8},
        {"index": 3, "ops_root": pattern(32, 52), "score": [0, 65536]},
    ]
    for p in decision_posts:
        p["root"] = decision_post_root(p)
        p["encoded"] = encode_decision_post(p)
        assert len(p["encoded"]) == len(DECISION_POST) + 8 + 32 + 8 + 8 * len(p["score"]), "spec 8.8: the post's bytes"

    h = lambda b: b.hex()
    doc = {
        "starts": [{k: h(v) for k, v in s.items()} for s in starts],
        "requests": [{**r, "client_nonce": h(r["client_nonce"]), "root": h(r["root"]), "sampler_seed": h(r["sampler_seed"]),
                      "encoded": h(r["encoded"])} for r in requests],
        "temperatures": temperatures,
        "top_ps": top_ps,
        "decision_requests": [{**d, "client_nonce": h(d["client_nonce"]), "root": h(d["root"]), "encoded": h(d["encoded"])}
                              for d in decisions],
        "decision_posts": [{**p, "ops_root": h(p["ops_root"]), "root": h(p["root"]), "encoded": h(p["encoded"])}
                           for p in decision_posts],
    }
    with open(out, "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print(f"starts {len(starts)} | requests {len(requests)} | temperatures {len(temperatures)} | top_ps {len(top_ps)} | "
          f"decision requests {len(decisions)} | decision posts {len(decision_posts)} -> {out}")


if __name__ == "__main__":
    main()
