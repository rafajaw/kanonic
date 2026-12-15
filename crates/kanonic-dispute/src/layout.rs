//! **The layout of a trench's operations tree** (spec §8.7): which node is where, a function of public data
//! only (the trench's pass count, the model's layer count and its attention-residual block). The referee derives every
//! tag, count and stopping point from it, so a defender never states a shape.
//!
//! Above the rule points the tree is a short grammar:
//!
//! ```text
//! Ops              record(TRENCH_OPS, [Traces, State])
//! Traces           list(TRACES, Trace(q) for q < T)
//! Trace(q)         record(TRACE, [V0(q), LayerTraces(q)])
//! LayerTraces(q)   list(LAYER_TRACES, LayerTrace(q, l) for l < L)
//! LayerTrace(q, l) record(LAYER_TRACE, [Mid(q, l), Out(q, l)])
//! State            record(STATE, [Pos, LayerStates])
//! LayerStates      list(LAYER_STATES, Layer(l) for l < L)
//! ```
//!
//! The **rule points**, where a descent stops and a K3-Q rule adjudicates, are `V0`, `Mid`, `Out`, `Pos` and `Layer(l)`:
//! a layer's whole state record, so its heads, windows and cache rows are never navigated. An inner node of a list's
//! tree is a [`Node::Span`] of its items. A promoted node (an odd last node, carried up unchanged) is its child's
//! digest, so the navigation skips it.
//!
//! A reveal of a node is the digests of its [`Shape::branches`]: the nodes up to four binary levels below it, at most
//! 16, stopping at rule points. [`Shape::recompute`] is the referee's check that a reveal hashes to the node.

use crate::trace::TraceDigests;
use kanonic_tree::merkle::DIGEST;
use kanonic_tree::rules::{self, from_words, Digest};
use std::collections::HashMap;

/// How many binary levels a reveal spans.
pub const REVEAL_LEVELS: u32 = 4;

/// The most digests one reveal carries: the protocol's bound, fixed, so a deeper reveal is caught rather than allowed.
pub const MAX_REVEAL: usize = 16;

/// A list of the tree.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum List {
    Traces,
    LayerTraces(u64),
    LayerStates,
}

/// A navigable node. `q` is a pass's offset in the trench, `l` a layer.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Node {
    Ops,
    Traces,
    Trace(u64),
    V0(u64),
    LayerTraces(u64),
    LayerTrace(u64, u32),
    Mid(u64, u32),
    Out(u64, u32),
    State,
    Pos,
    LayerStates,
    Layer(u32),
    /// An inner node of `list`'s tree: its items `lo .. lo + 2^k`, clipped at the list's count.
    Span(List, u64, u32),
}

/// The rule that adjudicates a rule point.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Rule {
    /// `V0(q)`: the embedding of the token pass `q` consumes.
    Embed { q: u64 },
    /// `Mid(q, l)`: layer `l`'s attention half at pass `q`, replayed from the trench's start.
    LayerAttn { q: u64, l: u32 },
    /// `Out(q, l)`: layer `l`'s FFN half at pass `q`.
    LayerFfn { q: u64, l: u32 },
    /// `Layer(l)`: layer `l`'s record of the trench's end state, replayed over the whole trench.
    LayerState { l: u32 },
    /// `Pos`: the end state's position, from the schedule.
    Position,
}

/// The shape of one trench's tree.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Shape {
    /// `T`, the trench's passes (at least 1).
    pub passes: u64,
    /// `L`, the model's layers (at least 1).
    pub layers: u32,
    /// The attention-residual block size (the snapshot cadence).
    pub block: usize,
}

/// What the defender holds for a trench: every pass's trace digests, and the end state's position and layer roots.
pub struct TrenchData<'a> {
    pub traces: &'a [TraceDigests],
    pub position: u64,
    pub layer_roots: &'a [[u64; DIGEST]],
}

/// Every node's digest of one trench, each inner node hashed ONCE from its children's ([`Shape::keep`]): what a party
/// holds while it builds many paths, so that a path's sibling is read and not recomputed. A referee never needs one: it
/// hashes only what a move carries.
pub type Kept = HashMap<Node, Digest>;

#[cfg(test)]
thread_local! {
    /// The inner nodes combined on this thread (the tests' count of the tree's hashing work).
    pub(crate) static COMBINES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// A trench's digests as a party keeps them: the owned form of [`TrenchData`]. A start state's (what trench 1 starts
/// from) has no trace.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TrenchDigests {
    pub traces: Vec<TraceDigests>,
    pub position: u64,
    pub layer_roots: Vec<[u64; DIGEST]>,
}

impl TrenchDigests {
    pub fn data(&self) -> TrenchData<'_> {
        TrenchData { traces: &self.traces, position: self.position, layer_roots: &self.layer_roots }
    }

    /// A state's position and layer roots, with no trace.
    pub fn of_state(st: &kanonic_machine::state::State) -> TrenchDigests {
        let c = crate::state_tree::commit_state(st);
        TrenchDigests { traces: Vec::new(), position: c.position, layer_roots: c.layers.iter().map(|l| l.root()).collect() }
    }

    /// Do the counts fit `shape`: one trace per pass, each of `L + 1` outputs and `L` mids, and `L` layer roots?
    pub fn fits(&self, shape: &Shape) -> bool {
        let l = shape.layers as usize;
        self.traces.len() as u64 == shape.passes && self.layer_roots.len() == l && self.traces.iter().all(|t| t.out.len() == l + 1 && t.mid.len() == l)
    }

    /// `u64 position ‖ u64 L ‖ L layer roots ‖ per pass: L + 1 output digests ‖ L mid digests`, little-endian: a
    /// party's own file, with no protocol field. Every trace must have `L + 1` outputs and `L` mids.
    pub fn to_bytes(&self) -> Vec<u8> {
        let l = self.layer_roots.len();
        let mut b = self.position.to_le_bytes().to_vec();
        b.extend_from_slice(&(l as u64).to_le_bytes());
        let mut put = |d: &[u64; DIGEST]| d.iter().for_each(|w| b.extend_from_slice(&w.to_le_bytes()));
        self.layer_roots.iter().for_each(&mut put);
        for t in &self.traces {
            assert!(t.out.len() == l + 1 && t.mid.len() == l, "a trace of {l} layers");
            t.out.iter().for_each(&mut put);
            t.mid.iter().for_each(&mut put);
        }
        b
    }

    /// The digests from their bytes; `None` for bytes that are not exactly a whole number of traces.
    pub fn from_bytes(bytes: &[u8]) -> Option<TrenchDigests> {
        const D: usize = 8 * DIGEST;
        let word = |at: usize| -> Option<u64> { Some(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?)) };
        let position = word(0)?;
        let l = usize::try_from(word(8)?).ok()?;
        let body = bytes.len().checked_sub(16)?;
        // Every count is checked against the bytes present before anything is reserved.
        if l == 0 || l > body / D {
            return None;
        }
        let per_trace = (2 * l + 1).checked_mul(D)?;
        let rest = body - l * D;
        if rest % per_trace != 0 {
            return None;
        }
        let digest = |i: usize| -> [u64; DIGEST] {
            let mut d = [0u64; DIGEST];
            for (w, v) in d.iter_mut().enumerate() {
                let at = 16 + i * D + 8 * w;
                *v = u64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"));
            }
            d
        };
        let layer_roots = (0..l).map(digest).collect();
        let traces = (0..rest / per_trace)
            .map(|t| {
                let at = l + t * (2 * l + 1);
                TraceDigests { out: (0..=l).map(|i| digest(at + i)).collect(), mid: (0..l).map(|i| digest(at + l + 1 + i)).collect() }
            })
            .collect();
        Some(TrenchDigests { traces, position, layer_roots })
    }
}

fn ceil_log2(n: u64) -> u32 {
    if n <= 1 {
        0
    } else {
        64 - (n - 1).leading_zeros()
    }
}

impl Shape {
    fn count(&self, list: List) -> u64 {
        match list {
            List::Traces => self.passes,
            List::LayerTraces(_) | List::LayerStates => self.layers as u64,
        }
    }

    fn item(&self, list: List, i: u64) -> Node {
        match list {
            List::Traces => Node::Trace(i),
            List::LayerTraces(q) => Node::LayerTrace(q, i as u32),
            List::LayerStates => Node::Layer(i as u32),
        }
    }

    /// The node covering `list`'s items `lo .. lo + 2^k`, with promotions skipped.
    fn canonical(&self, list: List, lo: u64, mut k: u32) -> Node {
        let n = self.count(list);
        while k > 0 && lo + (1u64 << (k - 1)) >= n {
            k -= 1;
        }
        if k == 0 {
            self.item(list, lo)
        } else {
            Node::Span(list, lo, k)
        }
    }

    /// The tree root of `list`: a span, or its single item.
    fn top(&self, list: List) -> Node {
        self.canonical(list, 0, ceil_log2(self.count(list)))
    }

    fn list_of(node: Node) -> Option<List> {
        match node {
            Node::Traces => Some(List::Traces),
            Node::LayerTraces(q) => Some(List::LayerTraces(q)),
            Node::LayerStates => Some(List::LayerStates),
            _ => None,
        }
    }

    /// The rule of a rule point; `None` for any other node.
    pub fn rule(&self, node: Node) -> Option<Rule> {
        match node {
            Node::V0(q) => Some(Rule::Embed { q }),
            Node::Mid(q, l) => Some(Rule::LayerAttn { q, l }),
            Node::Out(q, l) => Some(Rule::LayerFfn { q, l }),
            Node::Layer(l) => Some(Rule::LayerState { l }),
            Node::Pos => Some(Rule::Position),
            _ => None,
        }
    }

    /// A node's navigation children, left to right: none for a rule point.
    pub fn children(&self, node: Node) -> Vec<Node> {
        match node {
            Node::Ops => vec![Node::Traces, Node::State],
            Node::Trace(q) => vec![Node::V0(q), Node::LayerTraces(q)],
            Node::LayerTrace(q, l) => vec![Node::Mid(q, l), Node::Out(q, l)],
            Node::State => vec![Node::Pos, Node::LayerStates],
            Node::Traces | Node::LayerTraces(_) | Node::LayerStates => {
                let list = Shape::list_of(node).expect("a list");
                match self.top(list) {
                    span @ Node::Span(..) => self.children(span),
                    item => vec![item],
                }
            }
            Node::Span(list, lo, k) => vec![self.canonical(list, lo, k - 1), self.canonical(list, lo + (1u64 << (k - 1)), k - 1)],
            Node::V0(_) | Node::Mid(..) | Node::Out(..) | Node::Pos | Node::Layer(_) => Vec::new(),
        }
    }

    /// A node's digest from its children's (the tree rules, with the layout's tags and counts).
    fn combine(&self, node: Node, kids: &[Digest]) -> Digest {
        #[cfg(test)]
        COMBINES.with(|c| c.set(c.get() + 1));
        let pair = || {
            assert_eq!(kids.len(), 2, "a record of two fields, or an inner node");
            [kids[0], kids[1]]
        };
        let tree = || if kids.len() == 2 { rules::inner_node(&kids[0], &kids[1]) } else { kids[0] };
        match node {
            Node::Ops => rules::record_root(kanonic_tags::TRENCH_OPS, &pair()),
            Node::Trace(_) => rules::record_root(kanonic_tags::TRACE, &pair()),
            Node::LayerTrace(..) => rules::record_root(kanonic_tags::LAYER_TRACE, &pair()),
            Node::State => rules::record_root(kanonic_tags::STATE, &pair()),
            Node::Traces => rules::list_root_from_tree(kanonic_tags::TRACES, self.passes, Some(&tree())),
            Node::LayerTraces(_) => rules::list_root_from_tree(kanonic_tags::LAYER_TRACES, self.layers as u64, Some(&tree())),
            Node::LayerStates => rules::list_root_from_tree(kanonic_tags::LAYER_STATES, self.layers as u64, Some(&tree())),
            Node::Span(..) => {
                let [l, r] = pair();
                rules::inner_node(&l, &r)
            }
            _ => unreachable!("a rule point has no children"),
        }
    }

    /// **The defender's side**: a node's digest from the trench's data. It recomputes the node's whole subtree.
    pub fn digest(&self, data: &TrenchData<'_>, node: Node) -> Digest {
        self.digest_with(data, node, None)
    }

    /// [`Shape::digest`], read from `kept` where it holds the node (or a node under it).
    pub fn digest_with(&self, data: &TrenchData<'_>, node: Node, kept: Option<&Kept>) -> Digest {
        if let Some(d) = kept.and_then(|k| k.get(&node)) {
            return *d;
        }
        match node {
            Node::V0(q) => from_words(&data.traces[q as usize].out[0]),
            Node::Mid(q, l) => from_words(&data.traces[q as usize].mid[l as usize]),
            Node::Out(q, l) => from_words(&data.traces[q as usize].out[l as usize + 1]),
            Node::Pos => rules::u64_leaf(data.position),
            Node::Layer(l) => from_words(&data.layer_roots[l as usize]),
            _ => {
                let kids: Vec<Digest> = self.children(node).into_iter().map(|c| self.digest_with(data, c, kept)).collect();
                self.combine(node, &kids)
            }
        }
    }

    /// Every node's digest, bottom-up: each inner node is combined once, from its children's digests.
    pub fn keep(&self, data: &TrenchData<'_>) -> Kept {
        fn walk(s: &Shape, data: &TrenchData<'_>, n: Node, out: &mut Kept) -> Digest {
            let kids = s.children(n);
            let d = if kids.is_empty() {
                s.digest(data, n)
            } else {
                let below: Vec<Digest> = kids.into_iter().map(|c| walk(s, data, c, out)).collect();
                s.combine(n, &below)
            };
            out.insert(n, d);
            d
        }
        let mut out = Kept::new();
        walk(self, data, Node::Ops, &mut out);
        out
    }

    /// The nodes a reveal of `x` carries, left to right: up to [`REVEAL_LEVELS`] binary levels below `x`, stopping at
    /// rule points. Empty for a rule point (it is adjudicated, not opened).
    pub fn branches(&self, x: Node) -> Vec<Node> {
        fn walk(s: &Shape, n: Node, depth: u32, out: &mut Vec<Node>) {
            let kids = s.children(n);
            if depth == REVEAL_LEVELS || kids.is_empty() {
                out.push(n);
            } else {
                for c in kids {
                    walk(s, c, depth + 1, out);
                }
            }
        }
        let mut out = Vec::new();
        for c in self.children(x) {
            walk(self, c, 1, &mut out);
        }
        out
    }

    /// The defender's reveal of `x`: its branches' digests.
    pub fn reveal(&self, data: &TrenchData<'_>, x: Node) -> Vec<Digest> {
        self.branches(x).into_iter().map(|n| self.digest(data, n)).collect()
    }

    /// **The referee's check**: the digest `x` has under a reveal of its branches, or `None` for a reveal of the wrong
    /// length or of a rule point.
    pub fn recompute(&self, x: Node, revealed: &[Digest]) -> Option<Digest> {
        let nodes = self.branches(x);
        if nodes.is_empty() || revealed.len() != nodes.len() {
            return None;
        }
        let mut at = 0usize;
        fn up(s: &Shape, n: Node, depth: u32, revealed: &[Digest], at: &mut usize) -> Digest {
            let kids = s.children(n);
            if depth == REVEAL_LEVELS || kids.is_empty() {
                let d = revealed[*at];
                *at += 1;
                return d;
            }
            let ds: Vec<Digest> = kids.into_iter().map(|c| up(s, c, depth + 1, revealed, at)).collect();
            s.combine(n, &ds)
        }
        let kids: Vec<Digest> = self.children(x).into_iter().map(|c| up(self, c, 1, revealed, &mut at)).collect();
        Some(self.combine(x, &kids))
    }

    /// Every node, in tree order (depth first, left to right).
    pub fn nodes(&self) -> Vec<Node> {
        fn walk(s: &Shape, n: Node, out: &mut Vec<Node>) {
            out.push(n);
            for c in s.children(n) {
                walk(s, c, out);
            }
        }
        let mut out = Vec::new();
        walk(self, Node::Ops, &mut out);
        out
    }

    /// The trace value `out[s]` of pass `q`, as a node: `V0(q)` for `s = 0`, else `Out(q, s − 1)`.
    pub(crate) fn out_node(q: u64, s: usize) -> Node {
        if s == 0 {
            Node::V0(q)
        } else {
            Node::Out(q, (s - 1) as u32)
        }
    }

    /// A rule's tree inputs at its own pass, by the referee's own selection. Its
    /// other inputs come earlier: the trench's earlier passes, the state at the trench's start (the previous post), the
    /// posted tokens, the request and the weights.
    pub fn tree_inputs(&self, rule: Rule) -> Vec<Node> {
        match rule {
            Rule::Embed { .. } | Rule::Position => Vec::new(),
            Rule::LayerAttn { q, l } => {
                crate::stage::attn_input_stages(self.block, l as usize).into_iter().map(|s| Shape::out_node(q, s)).collect()
            }
            Rule::LayerFfn { q, l } => std::iter::once(Node::Mid(q, l))
                .chain(crate::stage::ffn_snapshot_stages(self.block, l as usize).into_iter().map(|s| Shape::out_node(q, s)))
                .collect(),
            Rule::LayerState { l } => crate::stage::attn_input_stages(self.block, l as usize)
                .into_iter()
                .map(|s| Shape::out_node(self.passes - 1, s))
                .collect(),
        }
    }

    /// **The layout's checker**, which needs no data:
    /// - every navigable node without children is a rule point;
    /// - each rule's tree inputs come strictly before it in tree order;
    /// - every node has at most 16 branches.
    ///
    /// Returns the deepest rule point's depth, for a trace value and for a layer record.
    pub fn check(&self) -> Result<(u32, u32), String> {
        let order = self.nodes();
        let index: std::collections::HashMap<Node, usize> = order.iter().enumerate().map(|(i, &n)| (n, i)).collect();
        if index.len() != order.len() {
            return Err("a node is reached twice".into());
        }
        let (mut trace_depth, mut state_depth) = (0u32, 0u32);
        let mut depth: std::collections::HashMap<Node, u32> = std::collections::HashMap::new();
        depth.insert(Node::Ops, 0);
        for &n in &order {
            let d = depth[&n];
            let kids = self.children(n);
            if kids.is_empty() {
                let Some(rule) = self.rule(n) else { return Err(format!("{n:?} has no children and no rule")) };
                for i in self.tree_inputs(rule) {
                    let at = *index.get(&i).ok_or_else(|| format!("{rule:?} reads {i:?}, which is not in the tree"))?;
                    if at >= index[&n] {
                        return Err(format!("{rule:?} reads {i:?}, which does not come before it"));
                    }
                }
                match n {
                    Node::Layer(_) | Node::Pos => state_depth = state_depth.max(d),
                    _ => trace_depth = trace_depth.max(d),
                }
            } else {
                if self.rule(n).is_some() {
                    return Err(format!("{n:?} is a rule point with children"));
                }
                let w = self.branches(n).len();
                if w > MAX_REVEAL {
                    return Err(format!("{n:?} has {w} branches"));
                }
                for c in kids {
                    depth.insert(c, d + 1);
                }
            }
        }
        Ok((trace_depth, state_depth))
    }
}

impl Shape {
    /// Is `b` in `a`'s subtree (`a` included)?
    pub fn covers(&self, a: Node, b: Node) -> bool {
        if a == b {
            return true;
        }
        let span_has = |lo: u64, k: u32, x: u64| x >= lo && x < lo + (1u64 << k);
        match a {
            Node::Ops => true,
            Node::Traces => matches!(
                b,
                Node::Trace(_) | Node::V0(_) | Node::LayerTraces(_) | Node::LayerTrace(..) | Node::Mid(..) | Node::Out(..) | Node::Span(List::Traces, ..) | Node::Span(List::LayerTraces(_), ..)
            ),
            Node::Trace(q) => match b {
                Node::V0(x) | Node::LayerTraces(x) | Node::LayerTrace(x, _) | Node::Mid(x, _) | Node::Out(x, _) => x == q,
                Node::Span(List::LayerTraces(x), ..) => x == q,
                _ => false,
            },
            Node::LayerTraces(q) => match b {
                Node::LayerTrace(x, _) | Node::Mid(x, _) | Node::Out(x, _) => x == q,
                Node::Span(List::LayerTraces(x), ..) => x == q,
                _ => false,
            },
            Node::LayerTrace(q, l) => matches!(b, Node::Mid(x, y) | Node::Out(x, y) if x == q && y == l),
            Node::State => matches!(b, Node::Pos | Node::LayerStates | Node::Layer(_) | Node::Span(List::LayerStates, ..)),
            Node::LayerStates => matches!(b, Node::Layer(_) | Node::Span(List::LayerStates, ..)),
            Node::Span(list, lo, k) => match (list, b) {
                (List::Traces, Node::Trace(q) | Node::V0(q) | Node::LayerTraces(q) | Node::LayerTrace(q, _) | Node::Mid(q, _) | Node::Out(q, _)) => span_has(lo, k, q),
                (List::Traces, Node::Span(List::LayerTraces(q), ..)) => span_has(lo, k, q),
                (List::LayerTraces(q), Node::LayerTrace(x, l) | Node::Mid(x, l) | Node::Out(x, l)) => x == q && span_has(lo, k, l as u64),
                (List::LayerStates, Node::Layer(l)) => span_has(lo, k, l as u64),
                (_, Node::Span(l2, lo2, k2)) => l2 == list && k2 < k && span_has(lo, k, lo2),
                _ => false,
            },
            _ => false,
        }
    }

    /// The nodes from `Ops` down to `node`, both included; empty when `node` is not in the tree.
    pub fn chain(&self, node: Node) -> Vec<Node> {
        let mut out = vec![Node::Ops];
        let mut cur = Node::Ops;
        while cur != node {
            match self.children(cur).into_iter().find(|&c| self.covers(c, node)) {
                Some(c) => {
                    out.push(c);
                    cur = c;
                }
                None => return Vec::new(),
            }
        }
        out
    }

    /// Does `a` come before `b` in tree order, neither under the other?
    pub fn precedes(&self, a: Node, b: Node) -> bool {
        let (ca, cb) = (self.chain(a), self.chain(b));
        // Both chains start at `Ops`, so they part below a common parent, unless one node is the other's ancestor.
        let Some(i) = (0..ca.len().min(cb.len())).find(|&i| ca[i] != cb[i]) else { return false };
        let kids = self.children(ca[i - 1]);
        kids.iter().position(|&c| c == ca[i]) < kids.iter().position(|&c| c == cb[i])
    }

    /// **The referee's path check**: `node`, known by `digest`, climbed with `siblings` (each level's other children,
    /// left to right, skipping those in `forced`, whose digests are the referee's own) up to its first ancestor in
    /// `known`, must arrive at that ancestor's digest, with every sibling used.
    pub fn climb(&self, node: Node, digest: Digest, siblings: &[Digest], known: &HashMap<Node, Digest>, forced: &HashMap<Node, Digest>) -> bool {
        if let Some(k) = known.get(&node) {
            return *k == digest && siblings.is_empty();
        }
        let chain = self.chain(node);
        if chain.is_empty() {
            return false;
        }
        let (mut cur, mut d, mut used) = (node, digest, 0usize);
        for &parent in chain.iter().rev().skip(1) {
            let mut ds = Vec::new();
            for c in self.children(parent) {
                if c == cur {
                    ds.push(d);
                } else if let Some(f) = forced.get(&c) {
                    ds.push(*f);
                } else {
                    let Some(s) = siblings.get(used) else { return false };
                    ds.push(*s);
                    used += 1;
                }
            }
            d = self.combine(parent, &ds);
            cur = parent;
            if let Some(k) = known.get(&cur) {
                return *k == d && used == siblings.len();
            }
        }
        false
    }

    /// How many siblings [`Shape::climb`] reads for `node`: the other children of every node on its path up to its first
    /// ancestor in `known`, those in `forced` left out. A function of the layout and of WHICH nodes are known, so the
    /// referee derives it and no evidence states it. `None` when `node` is not in the tree or no ancestor is known.
    pub fn siblings_needed(&self, node: Node, known: &HashMap<Node, Digest>, forced: &HashMap<Node, Digest>) -> Option<usize> {
        if known.contains_key(&node) {
            return Some(0);
        }
        let (mut cur, mut n) = (node, 0usize);
        for &parent in self.chain(node).iter().rev().skip(1) {
            n += self.children(parent).into_iter().filter(|&c| c != cur && !forced.contains_key(&c)).count();
            cur = parent;
            if known.contains_key(&cur) {
                return Some(n);
            }
        }
        None
    }

    /// The siblings [`Shape::climb`] needs for `node`, from a party's own data, up to its first ancestor in `known`.
    pub fn siblings_up(&self, data: &TrenchData<'_>, node: Node, known: &HashMap<Node, Digest>, forced: &HashMap<Node, Digest>) -> Vec<Digest> {
        self.siblings_up_with(data, node, known, forced, None)
    }

    /// [`Shape::siblings_up`], each sibling read from `kept` where it is there. A party that builds many paths of one
    /// trench keeps the trench's digests once ([`Shape::keep`]): without them every sibling's subtree is recomputed
    /// for every path that passes it.
    pub fn siblings_up_with(&self, data: &TrenchData<'_>, node: Node, known: &HashMap<Node, Digest>, forced: &HashMap<Node, Digest>, kept: Option<&Kept>) -> Vec<Digest> {
        let mut out = Vec::new();
        if known.contains_key(&node) {
            return out;
        }
        let mut cur = node;
        for &parent in self.chain(node).iter().rev().skip(1) {
            for c in self.children(parent) {
                if c != cur && !forced.contains_key(&c) {
                    out.push(self.digest_with(data, c, kept));
                }
            }
            cur = parent;
            if known.contains_key(&cur) {
                break;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::honest::load_model_rooted;
    use crate::harness::{run, N, PROMPT};

    /// Every trench of honest runs (K = 1, 3, 4 and prompt-only, a short last trench included).
    #[test]
    fn the_layout_reproduces_every_post_and_every_reveal_authenticates() {
        let model = load_model_rooted();
        let (layers, block) = (model.cfg.num_hidden_layers as u32, model.cfg.attn_res_block_size);
        let (mut trenches, mut nodes) = (0usize, 0usize);
        for (k, prompt) in [(1u64, PROMPT), (3, PROMPT), (4, PROMPT), (4, N)] {
            let r = run(&model, model.new_state(), None, k, prompt, &|_, _| {});
            let posts = r.posts.clone();
            let n = r.values.len() as u64;
            for post in &posts {
                let passes = crate::posts::trench_passes(post.index, k, n);
                let shape = Shape { passes: passes.end - passes.start, layers, block };
                let end = crate::state_tree::commit_state(&r.states[passes.end as usize]);
                let roots: Vec<[u64; DIGEST]> = end.layers.iter().map(|c| c.root()).collect();
                let data = TrenchData { traces: &r.leaves[passes.start as usize + 1..=passes.end as usize], position: end.position, layer_roots: &roots };
                assert_eq!(shape.digest(&data, Node::Ops), post.ops_root, "K = {k}, trench {}: the layout's root is the post's", post.index);
                for x in shape.nodes() {
                    if shape.children(x).is_empty() {
                        continue;
                    }
                    let branches = shape.branches(x);
                    assert!(!branches.is_empty() && branches.len() <= MAX_REVEAL, "{x:?}: {} branches", branches.len());
                    let rev = shape.reveal(&data, x);
                    let want = shape.digest(&data, x);
                    assert_eq!(shape.recompute(x, &rev), Some(want), "K = {k}, {x:?}: the honest reveal");
                    for i in 0..rev.len() {
                        let mut bad = rev.clone();
                        bad[i][0] ^= 1;
                        assert_ne!(shape.recompute(x, &bad), Some(want), "K = {k}, {x:?}: digest {i} changed");
                    }
                    assert_eq!(shape.recompute(x, &rev[..rev.len() - 1]), None, "a short reveal");
                    let mut long = rev.clone();
                    long.push(rev[0]);
                    assert_eq!(shape.recompute(x, &long), None, "a long reveal");
                    nodes += 1;
                }
                trenches += 1;
            }
        }
        eprintln!("{trenches} trenches reproduced; {nodes} reveals authenticate, and every one-digest change is refused");
    }

    /// The checker passes at the fixture's shape and at K3.1's (T = 1024, L = 93, block 12), with the depths.
    #[test]
    fn the_layout_checker_passes_at_the_fixture_and_at_k31() {
        let model = load_model_rooted();
        for t in [1u64, 2, 3, 4, 5] {
            let s = Shape { passes: t, layers: model.cfg.num_hidden_layers as u32, block: model.cfg.attn_res_block_size };
            s.check().unwrap_or_else(|e| panic!("the fixture at T = {t}: {e}"));
        }
        let k31 = Shape { passes: 1024, layers: 93, block: 12 };
        let (trace, state) = k31.check().expect("K3.1's shape");
        assert_eq!((trace, state), (20, 9), "the deepest trace value and layer record");
        let rounds = |d: u32| d.div_ceil(REVEAL_LEVELS);
        eprintln!("K3.1 at K = 1024: trace depth {trace} ({} round trips), state depth {state} ({} round trips)", rounds(trace), rounds(state));
        assert_eq!((rounds(trace), rounds(state)), (5, 3));
    }

    /// `spec/posts_vectors.json`, made by an independent reference (`reference/posts_vectors.py`: its own BLAKE3, the
    /// tree rules, the posts, the stream's checks and the layout, written from the spec's text). This code must
    /// reproduce every root, every accepted and refused stream, every node's digest, children and branches, every path,
    /// and what each rule's evidence is made of, at the fixture's shapes and at K3.1's.
    #[test]
    fn posts_vectors_conform() {
        use crate::adjudicate::{head_inputs, needed_inputs};
        use crate::request::{InferenceRequest, Start};
        use crate::posts::{derived_root_of, ops_root, PostStream, TrenchPost};
        use kanonic_tree::rules::to_words;
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../spec/posts_vectors.json");
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).expect("spec/posts_vectors.json")).expect("json");
        let bytes_of = |x: &serde_json::Value| -> Vec<u8> {
            let s = x.as_str().expect("a hex string");
            (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex")).collect()
        };
        let hex = |x: &serde_json::Value| -> Digest {
            let s = x.as_str().expect("a hex string");
            assert_eq!(s.len(), 64, "a digest is 32 bytes");
            let mut d = [0u8; 32];
            for (i, b) in d.iter_mut().enumerate() {
                *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex");
            }
            d
        };
        let list = |x: &serde_json::Value| -> Vec<serde_json::Value> { x.as_array().expect("an array").clone() };
        let num = |x: &serde_json::Value| x.as_u64().expect("a number");
        let names = |x: &serde_json::Value| -> Vec<String> { list(x).iter().map(|n| n.as_str().expect("a name").to_string()).collect() };
        let show = |ns: &[Node]| -> Vec<String> { ns.iter().map(|n| format!("{n:?}")).collect() };

        // The posts' roots.
        let mut posts_checked = 0usize;
        for set in list(&v["posts"]) {
            let request = hex(&set["request"]);
            let mut posts = Vec::new();
            for t in list(&set["trenches"]) {
                let traces: Vec<[u64; DIGEST]> = list(&t["trace_roots"]).iter().map(|d| to_words(&hex(d))).collect();
                let ops = ops_root(&traces, &to_words(&hex(&t["state_root"])));
                assert_eq!(ops, hex(&t["ops_root"]), "a trench's operations root");
                let post = TrenchPost { index: num(&t["index"]), tokens: list(&t["ids"]).iter().map(|i| num(i) as usize).collect(), ops_root: ops };
                assert_eq!(post.root(), hex(&t["post_root"]), "a post's root");
                // A post's bytes (spec §8.5), written by the reference from the text alone: this encoder's bytes, and
                // this decoder's reading of them, are the reference's.
                let want = bytes_of(&t["bytes"]);
                assert_eq!(crate::wire::encode_post(&post).ok().as_ref(), Some(&want), "post {}'s bytes", post.index);
                assert_eq!(crate::wire::decode_post(&want).ok().as_ref(), Some(&post), "post {}'s bytes read back", post.index);
                posts.push(post);
                assert_eq!(derived_root_of(&request, &posts), hex(&t["derived_root"]), "the root derived over the posts so far");
                posts_checked += 1;
            }
        }

        // The stream's checks (spec §8.5, orderless): which posts are accepted, that a refusal comes exactly where the
        // vectors owe one, completeness and the pass count; the refusal's hint is one of the rules the vectors list as
        // failing at that post (`causes`, each judged on its own: which one is named is not specified).
        let mut streams = 0usize;
        let mut several = 0usize;
        for s in list(&v["streams"]) {
            let request = InferenceRequest {
                start: Start { spec_root: [1; 32], model_root: [2; 32], state_root: [0; DIGEST] },
                input_tokens: vec![5; num(&s["input"]) as usize],
                max_output_tokens: num(&s["max_output_tokens"]),
                temperature_q12: 0,
                top_p_q16: 65_536,
                client_nonce: [3; 32],
                state_commit_interval: num(&s["k"]),
            };
            let mut stream = PostStream::new(request, Some(num(&s["stop"]) as usize), num(&s["vocab"])).expect("a vector's cadence");
            let mut hint: Option<String> = None;
            for post in list(&s["posts"]) {
                let post = TrenchPost { index: num(&post["index"]), tokens: list(&post["ids"]).iter().map(|i| num(i) as usize).collect(), ops_root: [0; 32] };
                if let Err(e) = stream.accept(post) {
                    // The hint's name: the variant, without its fields.
                    let text = format!("{:?}", e.hint);
                    hint = Some(text.split([' ', '{']).next().expect("a name").to_string());
                    break;
                }
            }
            let causes: Vec<String> = list(&s["causes"]).iter().map(|c| c.as_str().expect("a rule's name").to_string()).collect();
            assert_eq!(stream.posts().len() as u64, num(&s["accepted"]), "stream {streams}: the posts accepted");
            assert_eq!(hint.is_some(), !causes.is_empty(), "stream {streams}: a refusal exactly where one is owed (hint {hint:?}, causes {causes:?})");
            if let Some(h) = &hint {
                assert!(causes.contains(h), "stream {streams}: the hint {h} is not among the failing rules {causes:?}");
            }
            several += usize::from(causes.len() > 1);
            assert_eq!(stream.is_complete(), s["complete"].as_bool().expect("a flag"), "stream {streams}: complete");
            assert_eq!(stream.passes(), s["passes"].as_u64(), "stream {streams}: the pass count");
            streams += 1;
        }

        // The trees: every node's digest, children and branches, and the paths.
        let none = HashMap::new();
        let mut nodes_checked = 0usize;
        for t in list(&v["trees"]) {
            let shape = Shape { passes: num(&t["passes"]), layers: num(&t["layers"]) as u32, block: 4 };
            let traces: Vec<TraceDigests> = list(&t["traces"])
                .iter()
                .map(|x| TraceDigests { out: list(&x["out"]).iter().map(|d| to_words(&hex(d))).collect(), mid: list(&x["mid"]).iter().map(|d| to_words(&hex(d))).collect() })
                .collect();
            let roots: Vec<[u64; DIGEST]> = list(&t["layer_roots"]).iter().map(|d| to_words(&hex(d))).collect();
            let data = TrenchData { traces: &traces, position: num(&t["position"]), layer_roots: &roots };
            assert_eq!(shape.digest(&data, Node::Ops), hex(&t["ops_root"]), "the tree's root");
            let kept = shape.keep(&data);
            let mine = shape.nodes();
            let by_name: HashMap<String, Node> = mine.iter().map(|&n| (format!("{n:?}"), n)).collect();
            let theirs = list(&t["nodes"]);
            assert_eq!(show(&mine), theirs.iter().map(|n| n["node"].as_str().expect("a name").to_string()).collect::<Vec<_>>(), "every node, in tree order");
            for (n, want) in mine.iter().zip(&theirs) {
                assert_eq!(shape.chain(*n).len() as u64 - 1, num(&want["depth"]), "{n:?}: its depth");
                assert_eq!(shape.digest(&data, *n), hex(&want["digest"]), "{n:?}: its digest");
                assert_eq!(kept.get(n), Some(&hex(&want["digest"])), "{n:?}: its kept digest");
                assert_eq!(show(&shape.children(*n)), names(&want["children"]), "{n:?}: its children");
                assert_eq!(show(&shape.branches(*n)), names(&want["branches"]), "{n:?}: its branches");
                assert_eq!(shape.rule(*n).is_some(), want["rule"].as_bool().expect("a flag"), "{n:?}: a rule point");
                if shape.rule(*n).is_none() {
                    assert_eq!(shape.recompute(*n, &shape.reveal(&data, *n)), Some(hex(&want["digest"])), "{n:?}: its reveal recomputes it");
                }
                nodes_checked += 1;
            }
            for s in list(&t["siblings"]) {
                let node = by_name[s["node"].as_str().expect("a name")];
                let known: HashMap<Node, Digest> = names(&s["known"]).iter().map(|k| (by_name[k], shape.digest(&data, by_name[k]))).collect();
                let want: Vec<Digest> = names(&s["siblings"]).iter().map(|k| shape.digest(&data, by_name[k])).collect();
                let got = shape.siblings_up(&data, node, &known, &none);
                assert_eq!(got, want, "{node:?}: its path's siblings, in order");
                assert_eq!(shape.siblings_up_with(&data, node, &known, &none, Some(&kept)), want, "{node:?}: the same path read from the kept digests");
                assert_eq!(shape.siblings_needed(node, &known, &none), Some(want.len()), "{node:?}: how many");
                assert!(shape.climb(node, shape.digest(&data, node), &got, &known, &none), "{node:?}: the path authenticates");
            }
        }

        // The shapes with no data: the counts, and what a rule's evidence is made of after the descent to it.
        let known_after = |shape: &Shape, target: Node| -> (HashMap<Node, Digest>, u64) {
            let chain = shape.chain(target);
            let mut known: HashMap<Node, Digest> = [(Node::Ops, [0; 32])].into();
            let (mut cur, mut reveals) = (Node::Ops, 0u64);
            while cur != target {
                let branches = shape.branches(cur);
                known.extend(branches.iter().map(|&n| (n, [0; 32])));
                cur = *branches.iter().find(|n| chain.contains(n)).expect("the target's path runs through one of the branches");
                reveals += 1;
            }
            (known, reveals)
        };
        for s in list(&v["shapes"]) {
            let shape = Shape { passes: num(&s["passes"]), layers: num(&s["layers"]) as u32, block: num(&s["block"]) as usize };
            let mine = shape.nodes();
            let by_name: HashMap<String, Node> = mine.iter().map(|&n| (format!("{n:?}"), n)).collect();
            assert_eq!(mine.len() as u64, num(&s["nodes"]), "the node count");
            assert_eq!(mine.iter().filter(|&&n| shape.rule(n).is_some()).count() as u64, num(&s["rule_points"]), "the rule points");
            assert_eq!(mine.iter().map(|&n| shape.branches(n).len()).max().unwrap_or(0) as u64, num(&s["widest_branches"]), "the most branches of any node");
            assert_eq!(shape.check(), Ok((num(&s["deepest_trace"]) as u32, num(&s["deepest_state"]) as u32)), "the deepest rule points");
            for x in list(&s["samples"]) {
                let n = by_name[x["node"].as_str().expect("a name")];
                assert_eq!(show(&shape.chain(n)), names(&x["chain"]), "{n:?}: its chain");
                assert_eq!(show(&shape.branches(n)), names(&x["branches"]), "{n:?}: its branches");
            }
            for e in list(&s["evidence"]) {
                let at = e["at"].as_str().expect("a name");
                let (inputs, known, reveals) = match at.strip_prefix("Token(").and_then(|r| r.strip_suffix(')')) {
                    Some(q) => (head_inputs(&shape, q.parse().expect("a pass")), [(Node::Ops, [0u8; 32])].into(), 0),
                    None => {
                        let node = by_name[at];
                        let (known, reveals) = known_after(&shape, node);
                        (needed_inputs(&shape, shape.rule(node).expect("a rule point")), known, reveals)
                    }
                };
                let counts: Vec<usize> = inputs.iter().map(|&i| shape.siblings_needed(i, &known, &none).expect("an input of the tree")).collect();
                assert_eq!(reveals, num(&e["reveals"]), "{at}: the reveals of its descent");
                assert_eq!(inputs.len() as u64, num(&e["inputs"]), "{at}: its inputs");
                assert_eq!(counts.iter().sum::<usize>() as u64, num(&e["siblings"]), "{at}: its paths' siblings");
                let pairs: Vec<(String, u64)> = inputs.iter().zip(&counts).map(|(i, &c)| (format!("{i:?}"), c as u64)).collect();
                let want = |x: &serde_json::Value| -> Vec<(String, u64)> { list(x).iter().map(|p| (p[0].as_str().expect("a name").to_string(), num(&p[1]))).collect() };
                let (first, last) = (want(&e["first"]), want(&e["last"]));
                assert_eq!(&pairs[..first.len()], &first[..], "{at}: its first inputs");
                assert_eq!(&pairs[pairs.len() - last.len()..], &last[..], "{at}: its last inputs");
            }
        }
        assert!(posts_checked >= 6 && streams >= 20 && several >= 6 && nodes_checked >= 700, "the premise: {posts_checked} posts, {streams} streams ({several} failing several rules), {nodes_checked} nodes");
        eprintln!("posts vectors: {posts_checked} posts, {streams} streams, {nodes_checked} nodes of {} trees and {} shapes conform", list(&v["trees"]).len(), list(&v["shapes"]).len());
    }

    /// What a game knows after an honest descent to `target`: the root, and the digests of every branch revealed.
    fn known_after(shape: &Shape, target: Node, kept: &Kept) -> HashMap<Node, Digest> {
        let chain = shape.chain(target);
        let mut known: HashMap<Node, Digest> = [(Node::Ops, kept[&Node::Ops])].into();
        let mut cur = Node::Ops;
        while cur != target {
            let branches = shape.branches(cur);
            known.extend(branches.iter().map(|&n| (n, kept[&n])));
            cur = *branches.iter().find(|n| chain.contains(n)).expect("the target's path runs through one of the branches");
        }
        known
    }

    /// A trench's kept digests are the recomputed ones, node by node, and every path read from them is the path
    /// recomputed without them: every trench of honest runs at K = 1, 3, 4 and 1000 (one trench shorter than K).
    #[test]
    fn the_kept_digests_are_the_recomputed_ones() {
        let model = load_model_rooted();
        let (layers, block) = (model.cfg.num_hidden_layers as u32, model.cfg.attn_res_block_size);
        let none = HashMap::new();
        let (mut nodes, mut points, mut paths) = (0usize, 0usize, 0usize);
        for k in [1u64, 3, 4, 1000] {
            let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
            let n = r.values.len() as u64;
            for post in &r.posts {
                let passes = crate::posts::trench_passes(post.index, k, n);
                let shape = Shape { passes: passes.end - passes.start, layers, block };
                let end = crate::state_tree::commit_state(&r.states[passes.end as usize]);
                let roots: Vec<[u64; DIGEST]> = end.layers.iter().map(|c| c.root()).collect();
                let data = TrenchData { traces: &r.leaves[passes.start as usize + 1..=passes.end as usize], position: end.position, layer_roots: &roots };
                let kept = shape.keep(&data);
                let all = shape.nodes();
                assert_eq!(kept.len(), all.len(), "K = {k}, trench {}: one digest per node", post.index);
                assert_eq!(kept[&Node::Ops], post.ops_root, "K = {k}, trench {}: the kept root is the post's", post.index);
                for &x in &all {
                    assert_eq!(kept[&x], shape.digest(&data, x), "K = {k}, trench {}: {x:?}", post.index);
                    assert_eq!(shape.digest_with(&data, x, Some(&kept)), kept[&x], "K = {k}: {x:?} read from the kept digests");
                    nodes += 1;
                }
                // Every rule point's path, up to the root and up to an ancestor halfway: read from the kept digests it
                // is the recomputed path, and it authenticates.
                for &x in all.iter().filter(|&&x| shape.rule(x).is_some()) {
                    let chain = shape.chain(x);
                    assert_eq!((chain.first(), chain.last()), (Some(&Node::Ops), Some(&x)), "the premise: a chain runs from the root to the node");
                    points += 1;
                    for anchor in [Node::Ops, chain[chain.len() / 2]] {
                        if anchor == x {
                            continue;
                        }
                        let known: HashMap<Node, Digest> = [(anchor, kept[&anchor])].into();
                        let plain = shape.siblings_up(&data, x, &known, &none);
                        let read = shape.siblings_up_with(&data, x, &known, &none, Some(&kept));
                        assert_eq!(read, plain, "K = {k}: {x:?} up to {anchor:?}");
                        assert!(shape.climb(x, kept[&x], &read, &known, &none), "K = {k}: {x:?} up to {anchor:?} authenticates");
                        paths += 1;
                    }
                }
            }
        }
        assert!(points > 0 && paths >= points, "the premise: every rule point has a path ({points} points, {paths} paths)");
        eprintln!("{nodes} kept digests are the recomputed ones; {paths} paths of {points} rule points read from them are the recomputed paths");
    }

    /// Synthetic digests at K3.1's shape (T = 1024, L = 93, block 12): every leaf distinct, no model.
    fn k31_synthetic() -> (Shape, Vec<TraceDigests>, Vec<[u64; DIGEST]>) {
        let shape = Shape { passes: 1024, layers: 93, block: 12 };
        let traces = (0..shape.passes).map(|q| TraceDigests { out: (0..94u64).map(|s| [q, s, 1, 0]).collect(), mid: (0..93u64).map(|l| [q, l, 2, 0]).collect() }).collect();
        (shape, traces, (0..93u64).map(|l| [l, 0, 3, 0]).collect())
    }

    /// At K3.1's shape, keeping the trench combines each inner node ONCE; the paths of the largest evidence
    /// (the last layer's attention at the last pass: 9,216 inputs after the descent) and of a token's (9 inputs,
    /// climbing to the root) are then READ: nothing is combined again. The counts are the independent reference's.
    #[test]
    fn the_kept_cost_at_k31_shape() {
        let (shape, traces, roots) = k31_synthetic();
        let data = TrenchData { traces: &traces, position: 1024, layer_roots: &roots };
        let all = shape.nodes();
        let inner = all.iter().filter(|&&n| shape.rule(n).is_none()).count() as u64;
        assert_eq!((all.len(), inner), (383_163, 191_581), "the premise: K3.1's node counts (the reference's)");
        COMBINES.with(|c| c.set(0));
        let kept = shape.keep(&data);
        let built = COMBINES.with(|c| c.get());
        assert_eq!((kept.len(), built), (all.len(), inner), "one digest per node; each inner node combined once");
        let none = HashMap::new();
        let target = Node::Mid(1023, 92);
        let after_descent = known_after(&shape, target, &kept);
        let root_only: HashMap<Node, Digest> = [(Node::Ops, kept[&Node::Ops])].into();
        let attention = crate::adjudicate::needed_inputs(&shape, shape.rule(target).expect("a rule point"));
        let head = crate::adjudicate::head_inputs(&shape, 1023);
        for (what, inputs, known, want) in [("the attention rule", &attention, &after_descent, (9_216usize, 131_264usize)), ("a token", &head, &root_only, (9, 167))] {
            COMBINES.with(|c| c.set(0));
            let siblings: usize = inputs.iter().map(|&n| shape.siblings_up_with(&data, n, known, &none, Some(&kept)).len()).sum();
            assert_eq!((inputs.len(), siblings), want, "{what}: its inputs and their siblings (the reference's counts)");
            assert_eq!(COMBINES.with(|c| c.get()), 0, "{what}: a path read from the kept digests combines nothing");
        }
        eprintln!("K3.1 at K = 1024: {} nodes, {built} inner nodes combined once; 9,216 + 9 paths read with no further combine", all.len());
    }

    /// The same attention evidence WITHOUT the kept digests: how many inner nodes a party combines for its paths (a
    /// count of work, not a time). The run stops once the count passes 10^9.
    #[test]
    #[ignore = "a probe: it combines on the order of 10^8 inner nodes"]
    fn probe_the_unkept_cost_at_k31_shape() {
        let (shape, traces, roots) = k31_synthetic();
        let data = TrenchData { traces: &traces, position: 1024, layer_roots: &roots };
        let kept = shape.keep(&data);
        let target = Node::Mid(1023, 92);
        let known = known_after(&shape, target, &kept);
        let none = HashMap::new();
        let inputs = crate::adjudicate::needed_inputs(&shape, shape.rule(target).expect("a rule point"));
        COMBINES.with(|c| c.set(0));
        let mut done = 0usize;
        for &n in &inputs {
            let _ = shape.siblings_up(&data, n, &known, &none);
            done += 1;
            if COMBINES.with(|c| c.get()) > 1_000_000_000 {
                break;
            }
        }
        eprintln!("probe: without kept digests, {} inner nodes combined for {done} of {} paths", COMBINES.with(|c| c.get()), inputs.len());
    }
}
