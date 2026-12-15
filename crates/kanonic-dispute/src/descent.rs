//! **The game's descent** (spec §8.7): one strictly descending path through one trench's tree, from its posted
//! `ops_root` to a rule point. Every shape comes from the layout ([`crate::layout::Shape`]), never from a party:
//! - a reveal is the digests of the pointed node's branches, checked by [`Shape::recompute`] against the digest the
//!   node is already known by (the posted root, or the previous reveal's); a reveal that does not recompute is void,
//!   and anyone may answer again;
//! - a point names one of the branches just revealed, by its index, so the path only descends, and a descent makes
//!   at most `⌈depth / 4⌉` reveals;
//! - at a rule point the descent stops ([`Phase::AtRule`]), and a K3-Q rule adjudicates the node's digest.
//!
//! The honest challenger points at the first branch whose digest differs from its own
//! ([`first_difference`]). On a false trench a differing node always has a difference under it, so the descent ends
//! at the first differing rule point in tree order.

use crate::layout::{Node, Shape, TrenchData};
use kanonic_tree::rules::Digest;
use std::collections::HashMap;

/// Where a descent stands.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Phase {
    /// The pointed node's reveal is awaited. Anyone may answer.
    AwaitReveal { node: Node, digest: Digest },
    /// The challenger's point at one of these branches is awaited.
    AwaitPoint { branches: Vec<(Node, Digest)> },
    /// The descent reached a rule point, known by this digest: a rule adjudicates it.
    AtRule { node: Node, digest: Digest },
}

/// Why a reveal was not taken. Nothing changes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RevealError {
    /// It does not recompute the pointed node's digest: void.
    Void,
    /// No reveal is awaited.
    OutOfTurn,
}

/// Why a point was refused. Nothing changes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PointError {
    /// No point is awaited.
    OutOfTurn,
    /// The index names none of the branches just revealed.
    NotABranch { index: usize },
}

/// One trench's descent.
#[derive(Clone, Debug)]
pub(crate) struct Descent {
    shape: Shape,
    phase: Phase,
    reveals: u32,
    path: Vec<(Node, Digest)>,
    known: HashMap<Node, Digest>,
}

impl Descent {
    /// A descent of the trench whose posted operations root is `ops_root`: the reveal of `Ops` is awaited.
    pub fn open(shape: Shape, ops_root: Digest) -> Descent {
        Descent { shape, phase: Phase::AwaitReveal { node: Node::Ops, digest: ops_root }, reveals: 0, path: vec![(Node::Ops, ops_root)], known: [(Node::Ops, ops_root)].into() }
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn phase(&self) -> &Phase {
        &self.phase
    }

    /// The reveals accepted so far.
    pub fn reveals(&self) -> u32 {
        self.reveals
    }

    /// Every node the descent has authenticated, with its digest: the posted root and every branch it accepted. A
    /// rule's evidence climbs to these (`crate::adjudicate`).
    pub fn known(&self) -> &HashMap<Node, Digest> {
        &self.known
    }

    /// A reveal of the pointed node: its branches' digests, in order.
    pub fn answer_reveal(&mut self, revealed: &[Digest]) -> Result<(), RevealError> {
        let Phase::AwaitReveal { node, digest } = self.phase.clone() else { return Err(RevealError::OutOfTurn) };
        if self.shape.recompute(node, revealed) != Some(digest) {
            return Err(RevealError::Void);
        }
        let branches: Vec<(Node, Digest)> = self.shape.branches(node).into_iter().zip(revealed.iter().copied()).collect();
        self.known.extend(branches.iter().copied());
        self.phase = Phase::AwaitPoint { branches };
        self.reveals += 1;
        Ok(())
    }

    /// The challenger's point: the `index`-th of the branches just revealed.
    pub fn point(&mut self, index: usize) -> Result<(), PointError> {
        let Phase::AwaitPoint { branches } = &self.phase else { return Err(PointError::OutOfTurn) };
        let Some(&(node, digest)) = branches.get(index) else { return Err(PointError::NotABranch { index }) };
        self.path.push((node, digest));
        self.phase = if self.shape.rule(node).is_some() { Phase::AtRule { node, digest } } else { Phase::AwaitReveal { node, digest } };
        Ok(())
    }
}

/// **The honest challenger's point**: the first branch whose revealed digest differs from its own.
pub fn first_difference(shape: &Shape, branches: &[(Node, Digest)], own: &TrenchData<'_>) -> Option<usize> {
    branches.iter().position(|&(n, d)| shape.digest(own, n) != d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::honest::load_model_rooted;
    use crate::harness::{run, PROMPT};
    use crate::trace::TraceDigests;
    use kanonic_tree::merkle::DIGEST;

    /// The honest trenches of K = 1, 3 and 4: each one's shape, data and posted root.
    fn trenches() -> Vec<(u64, Shape, Vec<TraceDigests>, u64, Vec<[u64; DIGEST]>, Digest)> {
        let model = load_model_rooted();
        let (layers, block) = (model.cfg.num_hidden_layers as u32, model.cfg.attn_res_block_size);
        let mut out = Vec::new();
        for k in [1u64, 3, 4] {
            let r = run(&model, model.new_state(), None, k, PROMPT, &|_, _| {});
            let n = r.values.len() as u64;
            for post in r.posts.clone() {
                let passes = crate::posts::trench_passes(post.index, k, n);
                let end = crate::state_tree::commit_state(&r.states[passes.end as usize]);
                let roots: Vec<[u64; DIGEST]> = end.layers.iter().map(|c| c.root()).collect();
                let traces = r.leaves[passes.start as usize + 1..=passes.end as usize].to_vec();
                out.push((k, Shape { passes: passes.end - passes.start, layers, block }, traces, end.position, roots, post.ops_root));
            }
        }
        out
    }

    /// Each node's depth (from `Ops`) and its parent.
    fn tree_of(shape: &Shape) -> (std::collections::HashMap<Node, u32>, std::collections::HashMap<Node, Node>) {
        let (mut depth, mut parent) = (std::collections::HashMap::new(), std::collections::HashMap::new());
        depth.insert(Node::Ops, 0);
        for n in shape.nodes() {
            for c in shape.children(n) {
                depth.insert(c, depth[&n] + 1);
                parent.insert(c, n);
            }
        }
        (depth, parent)
    }

    /// Every rule point of every honest trench is reached on its own path, every honest reveal accepted, in
    /// exactly ⌈depth / 4⌉ reveals.
    #[test]
    fn every_rule_point_is_reached_in_ceil_depth_over_four_reveals() {
        let mut reached = 0usize;
        for (k, shape, traces, position, roots, ops_root) in trenches() {
            let data = TrenchData { traces: &traces, position, layer_roots: &roots };
            let (depth, parent) = tree_of(&shape);
            for target in shape.nodes().into_iter().filter(|&n| shape.rule(n).is_some()) {
                let mut chain = vec![target];
                while let Some(&p) = parent.get(chain.last().unwrap()) {
                    chain.push(p);
                }
                let mut d = Descent::open(shape, ops_root);
                loop {
                    match d.phase().clone() {
                        Phase::AwaitReveal { node, .. } => d.answer_reveal(&shape.reveal(&data, node)).unwrap_or_else(|e| panic!("K = {k}: an honest reveal of {node:?}: {e:?}")),
                        Phase::AwaitPoint { branches } => {
                            let i = branches.iter().position(|(n, _)| chain.contains(n)).expect("the target's path runs through one of the branches");
                            d.point(i).expect("a branch");
                        }
                        Phase::AtRule { node, digest } => {
                            assert_eq!(node, target, "K = {k}: the descent ends at its target");
                            assert_eq!(digest, shape.digest(&data, target), "K = {k}: known by its own digest");
                            break;
                        }
                    }
                }
                assert_eq!(d.reveals(), depth[&target].div_ceil(crate::layout::REVEAL_LEVELS), "K = {k}: {target:?} at depth {}", depth[&target]);
                reached += 1;
            }
        }
        eprintln!("{reached} rule points reached, each in ceil(depth / 4) reveals");
    }

    /// Void and refused moves leave the phase unchanged.
    #[test]
    fn void_and_refused_moves_change_nothing() {
        let (_, shape, traces, position, roots, ops_root) = trenches().into_iter().find(|t| t.1.passes == 4).expect("a trench of 4 passes");
        let data = TrenchData { traces: &traces, position, layer_roots: &roots };
        let mut d = Descent::open(shape, ops_root);
        assert_eq!(d.point(0), Err(PointError::OutOfTurn), "a point while a reveal is awaited");
        let rev = shape.reveal(&data, Node::Ops);
        let before = d.phase().clone();
        let mut bad = rev.clone();
        bad[0][0] ^= 1;
        assert_eq!(d.answer_reveal(&bad), Err(RevealError::Void), "one digest changed");
        assert_eq!(d.answer_reveal(&rev[..rev.len() - 1]), Err(RevealError::Void), "a short reveal");
        let mut long = rev.clone();
        long.push(rev[0]);
        assert_eq!(d.answer_reveal(&long), Err(RevealError::Void), "a long reveal");
        assert_eq!(d.answer_reveal(&shape.reveal(&data, Node::State)), Err(RevealError::Void), "another node's branches");
        assert_eq!(*d.phase(), before, "nothing moved");
        d.answer_reveal(&rev).expect("the honest reveal");
        assert_eq!(d.answer_reveal(&rev), Err(RevealError::OutOfTurn), "a reveal while a point is awaited");
        let Phase::AwaitPoint { branches } = d.phase().clone() else { panic!("a point is awaited") };
        let before = d.phase().clone();
        assert_eq!(d.point(branches.len()), Err(PointError::NotABranch { index: branches.len() }), "past the last branch");
        assert_eq!(*d.phase(), before, "nothing moved");
        assert_eq!(d.reveals(), 1);
    }

    /// The challenger's honest descent against a defender answering from `forged`; where it ends.
    fn honest_descent(shape: &Shape, own: &TrenchData<'_>, forged: &TrenchData<'_>) -> Node {
        let mut d = Descent::open(*shape, shape.digest(forged, Node::Ops));
        loop {
            match d.phase().clone() {
                Phase::AwaitReveal { node, .. } => d.answer_reveal(&shape.reveal(forged, node)).expect("the defender's own reveal"),
                Phase::AwaitPoint { branches } => d.point(first_difference(shape, &branches, own).expect("a difference below")).expect("a branch"),
                Phase::AtRule { node, .. } => return node,
            }
        }
    }

    /// The honest challenger's descent ends at the FIRST differing rule point in tree order.
    #[test]
    fn the_honest_descent_ends_at_the_first_difference() {
        let (_, shape, traces, position, roots, _) = trenches().into_iter().find(|t| t.1.passes == 4).expect("a trench of 4 passes");
        let own = TrenchData { traces: &traces, position, layer_roots: &roots };
        let (last, top) = (shape.passes - 1, shape.layers - 1);
        let forge = |early: bool, late: bool| {
            let mut t = traces.clone();
            if early {
                t[0].mid[0][0] ^= 1;
            }
            if late {
                t[last as usize].out[top as usize + 1][0] ^= 1;
            }
            t
        };
        for (early, late, want) in [(true, true, Node::Mid(0, 0)), (true, false, Node::Mid(0, 0)), (false, true, Node::Out(last, top))] {
            let t = forge(early, late);
            let forged = TrenchData { traces: &t, position, layer_roots: &roots };
            assert_eq!(honest_descent(&shape, &own, &forged), want, "forged early {early}, late {late}");
        }
        eprintln!("the honest descent ends at the first difference (two forgeries, and each alone)");
    }
}
