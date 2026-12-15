#!/usr/bin/env python3
"""The conformance vectors of the posts (a claim published one post per trench of K passes) and of the layout of a
trench's tree, which a dispute navigates. An independent reference written from the rules stated here: BLAKE3 from the
BLAKE3 specification (the same code as `tree_vectors.py`, copied so this file stands alone), then the tree rules
(spec §8.3), then the posts, the stream's checks, and the layout.

  trace R_q     = record(TRACE, [leaf v_0, list(LAYER_TRACES, record(LAYER_TRACE, [leaf m_l, leaf v_{l+1}]) per layer)])
  state         = record(STATE, [u64_leaf(position), list(LAYER_STATES, the layers' record roots)])
  ops_root      = record(TRENCH_OPS, [list(TRACES, the trench's R_q), state])
  post root     = record(TRENCH_POST, [u64_leaf(j), tokens(ids), ops_root])
  derived root  = list(TRENCH_POSTS, [request root, post root 1, ..., post root j])

The layout names every node a dispute can navigate. Its children, left to right:
  Ops               Traces, State
  Traces            the two halves of the tree over Trace(0) .. Trace(T - 1)   (the one item, when T = 1)
  Trace(q)          V0(q), LayerTraces(q)
  LayerTraces(q)    the two halves of the tree over LayerTrace(q, 0) .. LayerTrace(q, L - 1)
  LayerTrace(q, l)  Mid(q, l), Out(q, l)
  State             Pos, LayerStates
  LayerStates       the two halves of the tree over Layer(0) .. Layer(L - 1)
  Span(list, lo, k) its two halves: the items lo .. lo + 2^k of the list, clipped at its count
A half that holds one item is that item; a half whose second half would start past the list's end is promoted
unchanged, so it is its own first half (the navigation skips it). V0, Mid, Out, Pos and Layer(l) are the RULE POINTS:
they have no children. A reveal of a node is its BRANCHES: the nodes four levels below it, or a rule point where one
is met sooner. The game's evidence climbs from an input to the first node the transcript made known, with
every other child on the way as a sibling.

Writes spec/posts_vectors.json:
  posts:    [{request (a root), k, trenches: [{index, ids, trace_roots, state_root, ops_root, post_root, derived_root, bytes}]}]
            a post's bytes (spec 8.5): j ‖ count ‖ ids ‖ ops_root, u64 little-endian
  streams:  [{input, k, max_output_tokens, stop, vocab, posts: [[ids]], accepted, causes, complete, passes}]
  trees:    [{passes, layers, position, traces: [{out, mid}], layer_roots, ops_root,
              nodes: [{node, depth, digest, children, branches, rule}], siblings: [{node, known, siblings}]}]
  shapes:   [{passes, layers, nodes, rule_points, widest_branches, deepest_trace, deepest_state,
              samples: [{node, chain, branches}], evidence: [{at, descent_to, inputs: [[node, siblings]]}]}]
    python3 -I reference/posts_vectors.py [out]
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
TOKENS = b"kanonic:k3q:tokens:v1"
TRACES = b"kanonic:k3q:traces:v1"
TRACE = b"kanonic:k3q:trace:v1"
LAYER_TRACES = b"kanonic:k3q:layer-traces:v1"
LAYER_TRACE = b"kanonic:k3q:layer-trace:v1"
STATE = b"kanonic:k3q:state:v1"
LAYER_STATES = b"kanonic:k3q:layer-states:v1"
TRENCH_OPS = b"kanonic:k3q:trench-ops:v1"
TRENCH_POST = b"kanonic:k3q:trench-post:v1"
TRENCH_POSTS = b"kanonic:k3q:trench-posts:v1"


def value_leaf(value: bytes) -> bytes:
    return blake3(TREE_LEAF + value)


def u64_leaf(n: int) -> bytes:
    return value_leaf(n.to_bytes(8, "little"))


def inner_node(left: bytes, right: bytes) -> bytes:
    return blake3(TREE_NODE + left + right)


def merkle_of(nodes):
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


def pattern(n: int, seed: int) -> bytes:
    return bytes((31 * i + seed) % 251 for i in range(n))


# ---- the posts, by the flat formulas ------------------------------------------------------------------------------

def trace_root(out, mid):
    return record_root(TRACE, [out[0], list_root(LAYER_TRACES, [record_root(LAYER_TRACE, [mid[l], out[l + 1]]) for l in range(len(mid))])])


def state_root(position, layer_roots):
    return record_root(STATE, [u64_leaf(position), list_root(LAYER_STATES, layer_roots)])


def ops_root(trace_roots, state):
    return record_root(TRENCH_OPS, [list_root(TRACES, trace_roots), state])


def post_root(index, ids, ops):
    return record_root(TRENCH_POST, [u64_leaf(index), tokens_root(ids), ops])


def derived_root(request, post_roots):
    return list_root(TRENCH_POSTS, [request] + post_roots)


# ---- the stream's checks, from the rules' text --------------------------------------------------------------------

def stream(input_len, k, max_out, stop, vocab, posts):
    """Offer posts 1, 2, ... in order until one is refused. Returns (accepted, causes, complete, passes or None).
    A post is accepted exactly when no rule fails (spec §8.5: the rules are a conjunction, not a sequence); `causes` is
    EVERY rule that fails at the refused post, each judged on its own for the stream's next trench j = accepted + 1, in
    the spec's listing (empty when every post is accepted). Pass p draws the reply's next id when input_len - 1 <= p,
    until the reply ends: at the stop id, or at max_out ids. The pass that consumes the reply's last id draws nothing.
    Trench j is the passes (j - 1) k .. j k - 1."""
    output, n, accepted = [], (input_len if max_out == 0 else None), 0
    complete = lambda: n is not None and accepted == -(-n // k)
    for index, ids in posts:
        j = accepted + 1
        causes = []
        if complete():
            causes.append("AfterEnd")
        if index != j:
            causes.append("Index")
        if any(t >= vocab for t in ids):
            causes.append("TokenOutOfVocab")
        if n is not None:
            if ids:
                causes.append("Count")
        else:
            first = max((j - 1) * k, input_len - 1)
            full = max(j * k - first, 0)
            left = max_out - len(output)
            want = min(full, left)
            has_stop = stop in ids
            if len(ids) > want and len(ids) > left:
                causes.append("TooLong")
            if has_stop and ids.index(stop) != len(ids) - 1:
                causes.append("AfterStop")
            if (not has_stop and len(ids) != want) or len(ids) > want:
                causes.append("Count")
        if causes:
            return accepted, causes, complete(), n
        output += ids
        if n is None and ((output and output[-1] == stop) or len(output) == max_out):
            n = input_len + len(output)
        accepted += 1
    return accepted, [], complete(), n


# ---- the layout ----------------------------------------------------------------------------------------------------

RULE_POINTS = ("V0", "Mid", "Out", "Pos", "Layer")


def name(node):
    def one(x):
        return x[0] if len(x) == 1 else f"{x[0]}({', '.join(one(a) if isinstance(a, tuple) else str(a) for a in x[1:])})"
    return one(node)


class Layout:
    def __init__(self, passes, layers):
        self.T, self.L = passes, layers
        self._nodes, self._parents = None, None

    def count(self, lst):
        return self.T if lst[0] == "Traces" else self.L

    def item(self, lst, i):
        return {"Traces": ("Trace", i), "LayerStates": ("Layer", i)}.get(lst[0]) or ("LayerTrace", lst[1], i)

    def half(self, lst, lo, k):
        """The node over the list's items lo .. lo + 2^k: promotions skipped, one item standing for itself."""
        n = self.count(lst)
        while k > 0 and lo + (1 << (k - 1)) >= n:
            k -= 1
        return self.item(lst, lo) if k == 0 else ("Span", lst, lo, k)

    def top(self, lst):
        n = self.count(lst)
        return self.half(lst, 0, (n - 1).bit_length())

    def children(self, node):
        kind = node[0]
        if kind == "Ops":
            return [("Traces",), ("State",)]
        if kind == "Trace":
            return [("V0", node[1]), ("LayerTraces", node[1])]
        if kind == "LayerTrace":
            return [("Mid", node[1], node[2]), ("Out", node[1], node[2])]
        if kind == "State":
            return [("Pos",), ("LayerStates",)]
        if kind in ("Traces", "LayerTraces", "LayerStates"):
            top = self.top(node)
            return self.children(top) if top[0] == "Span" else [top]
        if kind == "Span":
            _, lst, lo, k = node
            return [self.half(lst, lo, k - 1), self.half(lst, lo + (1 << (k - 1)), k - 1)]
        assert kind in RULE_POINTS, node
        return []

    def branches(self, node, levels=4):
        out = []

        def walk(n, depth):
            kids = self.children(n)
            if depth == levels or not kids:
                out.append(n)
            else:
                for c in kids:
                    walk(c, depth + 1)
        for c in self.children(node):
            walk(c, 1)
        return out

    def nodes(self):
        """Every node with its depth, in tree order (a node, then its children left to right)."""
        if self._nodes is None:
            out, parents, stack = [], {}, [(("Ops",), 0)]
            while stack:
                n, d = stack.pop()
                out.append((n, d))
                kids = self.children(n)
                for c in kids:
                    parents[c] = n
                stack.extend((c, d + 1) for c in reversed(kids))
            self._nodes, self._parents = out, parents
        return self._nodes

    def chain(self, node):
        """The nodes from Ops down to `node`."""
        self.nodes()
        out = [node]
        while out[-1] in self._parents:
            out.append(self._parents[out[-1]])
        return out[::-1]

    def siblings(self, node, known):
        """Climbing from `node` to its first ancestor in `known`: every other child on the way, in order."""
        if node in known:
            return []
        out, chain = [], self.chain(node)
        for parent, cur in zip(chain[-2::-1], chain[::-1]):
            out += [c for c in self.children(parent) if c != cur]
            if parent in known:
                return out
        raise AssertionError("no known ancestor")

    def known_after(self, target):
        """What a descent to `target` makes known: the root, and every node's branches revealed on the way."""
        chain, known, cur, reveals = set(self.chain(target)), [("Ops",)], ("Ops",), 0
        while cur != target:
            f = self.branches(cur)
            known += f
            cur = next(n for n in f if n in chain)
            reveals += 1
        return known, reveals


def digest(lay, data, node):
    """A node's digest by the layout's own grammar (the flat formulas above must give the same root)."""
    kind = node[0]
    if kind == "V0":
        return data["traces"][node[1]]["out"][0]
    if kind == "Mid":
        return data["traces"][node[1]]["mid"][node[2]]
    if kind == "Out":
        return data["traces"][node[1]]["out"][node[2] + 1]
    if kind == "Pos":
        return u64_leaf(data["position"])
    if kind == "Layer":
        return data["layer_roots"][node[1]]
    kids = [digest(lay, data, c) for c in lay.children(node)]
    tree = inner_node(*kids) if len(kids) == 2 else kids[0]
    if kind == "Span":
        return tree
    if kind in ("Traces", "LayerTraces", "LayerStates"):
        tag = {"Traces": TRACES, "LayerTraces": LAYER_TRACES, "LayerStates": LAYER_STATES}[kind]
        return blake3(tag + lay.count(node).to_bytes(8, "little") + tree)
    tag = {"Ops": TRENCH_OPS, "Trace": TRACE, "LayerTrace": LAYER_TRACE, "State": STATE}[kind]
    return blake3(tag + tree)


def block_starts_below(block, l):
    return [s for s in range(0, l, block)]


def attention_inputs(block, q, l):
    """A layer's attention half reads v_l and the snapshots v_s at the block starts s < l (spec §8.3)."""
    stages = [l] + block_starts_below(block, l)
    return [("V0", q) if s == 0 else ("Out", q, s - 1) for s in stages]


def ffn_inputs(block, q, l):
    """A layer's FFN half reads m_l and the snapshots at the block starts s <= l."""
    return [("Mid", q, l)] + [("V0", q) if s == 0 else ("Out", q, s - 1) for s in range(0, l + 1, block)]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "spec/posts_vectors.json"
    hx = lambda b: b.hex()
    # The posts of two requests: K = 4 over 10 passes (a short last trench) and K = 1.
    posts = []
    for seed, k, n, ids_by_trench in [(3, 4, 10, [[11, 12], [13, 14, 15, 16], [17]]), (9, 1, 3, [[], [5], []])]:
        request = pattern(32, seed)
        trenches, roots = [], []
        for j, ids in enumerate(ids_by_trench, start=1):
            passes = range((j - 1) * k, min(j * k, n))
            trace_roots = [pattern(32, 40 + seed + p) for p in passes]
            st = pattern(32, 90 + seed + j)
            ops = ops_root(trace_roots, st)
            roots.append(post_root(j, ids, ops))
            encoded = struct.pack("<QQ", j, len(ids)) + b"".join(struct.pack("<Q", i) for i in ids) + ops
            assert len(encoded) == 48 + 8 * len(ids), "spec 8.5: a post is 48 + 8k bytes"
            trenches.append({"index": j, "ids": ids, "trace_roots": [hx(t) for t in trace_roots], "state_root": hx(st),
                             "ops_root": hx(ops), "post_root": hx(roots[-1]), "derived_root": hx(derived_root(request, roots)),
                             "bytes": hx(encoded)})
        posts.append({"request": hx(request), "k": k, "trenches": trenches})

    # The stream's checks: the honest edges, then each refusal.
    EOS, V = 163586, 163840
    cases = [
        (4, 4, 8, [(1, [EOS]), (2, [])]),                               # the stop id on a trench's last pass
        (4, 3, 8, [(1, []), (2, [EOS])]),                               # the stop id mid-trench
        (4, 4, 5, [(1, [7]), (2, [7, 7, 7, 7]), (3, [])]),              # the cap on a boundary
        (6, 4, 0, [(1, []), (2, [])]),                                  # prompt only
        (4, 4, 8, [(1, [7]), (2, [7, 7, 7, 7]), (3, [7, 7, 7])]),       # the cap mid-trench
        (4, 4, 8, [(1, [7]), (2, [7, 7, 7, 7])]),                       # a prefix: accepted, not complete
        (1, 1, 3, [(1, [7]), (2, [7]), (3, [7]), (4, [])]),             # K = 1 from a one-token input
        (4, 4, 8, [(2, [7])]),                                          # out of order
        (4, 4, 8, [(1, [7]), (1, [7])]),                                # a duplicate
        (4, 4, 8, [(1, [7]), (3, [7])]),                                # a gap
        (4, 4, 8, [(1, [7]), (2, [7, 7, 7])]),                          # a short trench
        (4, 4, 8, [(1, [7, 7])]),                                       # a long trench
        (4, 4, 8, [(1, [V])]),                                          # out of the vocabulary
        (4, 4, 8, [(1, [7]), (2, [EOS, 7, 7, 7])]),                     # an id after the stop id
        (4, 4, 8, [(1, [EOS]), (2, [7])]),                              # ids after the end
        (4, 4, 5, [(1, [7]), (2, [7, 7, 7, 7, 7])]),                    # past the cap
        (4, 4, 8, [(1, [EOS]), (2, []), (3, [])]),                      # a post after completion
        (4, 4, 8, [(2, [V])]),                                          # out of the vocabulary at the wrong index
        (4, 4, 8, [(1, [7]), (2, [EOS, V, 7, 7])]),                     # an id after the stop id, out of the vocabulary
        (4, 4, 8, [(1, [EOS]), (2, []), (4, [])]),                      # after completion, at the wrong index
        (6, 4, 0, [(1, [7])]),                                          # an id at cap 0: the reply ended before post 1
    ]
    streams = []
    for input_len, k, max_out, ps in cases:
        accepted, causes, complete, n = stream(input_len, k, max_out, EOS, V, ps)
        streams.append({"input": input_len, "k": k, "max_output_tokens": max_out, "stop": EOS, "vocab": V,
                        "posts": [{"index": i, "ids": ids} for i, ids in ps], "accepted": accepted, "causes": causes,
                        "complete": complete, "passes": n})

    # Small trees, every node: its digest by the grammar, its children, its branches.
    trees = []
    for passes, layers, position in [(1, 1, 1), (1, 2, 7), (2, 3, 4), (3, 8, 3), (4, 8, 12), (5, 3, 5), (6, 8, 6), (7, 5, 21)]:
        lay = Layout(passes, layers)
        data = {
            "position": position,
            "traces": [{"out": [pattern(32, 1 + 100 * q + 2 * s) for s in range(layers + 1)],
                        "mid": [pattern(32, 2 + 100 * q + 2 * l) for l in range(layers)]} for q in range(passes)],
            "layer_roots": [pattern(32, 77 + 3 * l) for l in range(layers)],
        }
        flat = ops_root([trace_root(t["out"], t["mid"]) for t in data["traces"]], state_root(position, data["layer_roots"]))
        assert digest(lay, data, ("Ops",)) == flat, "the layout's root is the flat formula's"
        nodes = []
        for node, depth in lay.nodes():
            f = lay.branches(node)
            assert len(f) <= 16, (name(node), len(f))
            nodes.append({"node": name(node), "depth": depth, "digest": hx(digest(lay, data, node)),
                          "children": [name(c) for c in lay.children(node)], "branches": [name(c) for c in f],
                          "rule": node[0] in RULE_POINTS})
        # Paths: from the first, a middle and the last trace value and a layer root, after a descent elsewhere.
        last = passes - 1
        sibs = []
        for target, node in [(("Mid", last, layers - 1), ("V0", 0)), (("Mid", last, layers - 1), ("Out", last, 0)),
                             (("V0", 0), ("Out", last, layers - 1)), (("Pos",), ("Layer", layers - 1)), (("Layer", 0), ("Mid", 0, 0))]:
            known, _ = lay.known_after(target)
            sibs.append({"node": name(node), "known": [name(k) for k in known], "siblings": [name(s) for s in lay.siblings(node, known)]})
        root_only = [("Ops",)]
        sibs.append({"node": name(("Out", last, layers - 1)), "known": ["Ops"], "siblings": [name(s) for s in lay.siblings(("Out", last, layers - 1), root_only)]})
        trees.append({"passes": passes, "layers": layers, "position": position,
                      "traces": [{"out": [hx(d) for d in t["out"]], "mid": [hx(d) for d in t["mid"]]} for t in data["traces"]],
                      "layer_roots": [hx(d) for d in data["layer_roots"]], "ops_root": hx(flat), "nodes": nodes, "siblings": sibs})

    # Shapes with no data: the counts, and what the evidence of a rule is made of after the descent to it.
    shapes = []
    for passes, layers, block in [(4, 8, 4), (6, 8, 4), (1024, 93, 12)]:
        lay = Layout(passes, layers)
        all_nodes = lay.nodes()
        rule = [(n, d) for n, d in all_nodes if n[0] in RULE_POINTS]
        widest = max(len(lay.branches(n)) for n, _ in all_nodes if n[0] not in RULE_POINTS)
        last, top = passes - 1, layers - 1
        samples = [{"node": name(n), "chain": [name(c) for c in lay.chain(n)], "branches": [name(c) for c in lay.branches(n)]}
                   for n in [("Ops",), ("Traces",), ("Trace", last), ("LayerTraces", 0), ("LayerTraces", last), ("State",), ("LayerStates",)]]
        evidence = []
        for at, inputs in [(("Mid", last, top), [i for q in range(passes) for i in attention_inputs(block, q, top)]),
                           (("Out", 0, 0), ffn_inputs(block, 0, 0)),
                           (("Out", last, top), ffn_inputs(block, last, top)),
                           (("Layer", top), [i for q in range(passes) for i in attention_inputs(block, q, top)]),
                           (("V0", last), []), (("Pos",), [])]:
            known, reveals = lay.known_after(at)
            known = set(known)
            counts = [len(lay.siblings(i, known)) for i in inputs]
            evidence.append({"at": name(at), "reveals": reveals, "inputs": len(inputs), "siblings": sum(counts),
                             "first": [[name(i), c] for i, c in list(zip(inputs, counts))[:12]],
                             "last": [[name(i), c] for i, c in list(zip(inputs, counts))[-12:]]})
        head = attention_inputs(block, last - 1 if passes > 1 else 0, layers)
        root_only = {("Ops",)}
        evidence.append({"at": f"Token({last - 1 if passes > 1 else 0})", "reveals": 0, "inputs": len(head),
                         "siblings": sum(len(lay.siblings(i, root_only)) for i in head),
                         "first": [[name(i), len(lay.siblings(i, root_only))] for i in head[:12]], "last": []})
        shapes.append({"passes": passes, "layers": layers, "block": block, "nodes": len(all_nodes), "rule_points": len(rule),
                       "widest_branches": widest,
                       "deepest_trace": max(d for n, d in rule if n[0] in ("V0", "Mid", "Out")),
                       "deepest_state": max(d for n, d in rule if n[0] in ("Pos", "Layer")),
                       "samples": samples, "evidence": evidence})

    with open(out, "w", encoding="utf-8") as f:
        json.dump({"posts": posts, "streams": streams, "trees": trees, "shapes": shapes}, f, indent=1)
        f.write("\n")
    print(f"wrote {out}: {len(posts)} post sets, {len(streams)} streams, {len(trees)} trees "
          f"({sum(len(t['nodes']) for t in trees)} nodes), {len(shapes)} shapes")


if __name__ == "__main__":
    main()
