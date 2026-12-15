//! The Merkle tree the state and the trace commitments share: one tree, one builder, one opening rule, over a
//! [`TreeHash`] (the tree rules' node, `crate::rules::RulesNode`). Odd levels promote the last node unchanged. A path
//! is VERIFIED only with its shape derived from the claimed index and the leaf count (`crate::rules::root_from_path`),
//! never by folding whatever direction bits a prover supplies.

/// Digest width, in 64-bit words (32 bytes).
pub const DIGEST: usize = 4;

/// The two primitives a tree needs, so the tree itself is written once.
pub trait TreeHash {
    fn hash_leaf(&self, data: &[u64]) -> [u64; DIGEST];
    fn compress(&self, l: &[u64; DIGEST], r: &[u64; DIGEST]) -> [u64; DIGEST];
}

/// A Merkle tree over leaf digests. Odd levels promote the last node
/// unchanged (normative: no duplicate-last-node, which is a second-preimage
/// footgun in Bitcoin-style trees).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tree {
    pub levels: Vec<Vec<[u64; DIGEST]>>,
}

impl Tree {
    pub fn build_with(leaves: Vec<[u64; DIGEST]>, h: &dyn TreeHash) -> Self {
        assert!(!leaves.is_empty(), "empty tree has no root");
        let mut levels = vec![leaves];
        while levels.last().unwrap().len() > 1 {
            let cur = levels.last().unwrap();
            let mut nxt = Vec::with_capacity(cur.len().div_ceil(2));
            for pair in cur.chunks(2) {
                nxt.push(if pair.len() == 2 {
                    h.compress(&pair[0], &pair[1])
                } else {
                    pair[0]
                });
            }
            levels.push(nxt);
        }
        Self { levels }
    }

    pub fn root(&self) -> [u64; DIGEST] {
        self.levels.last().unwrap()[0]
    }

    /// Sibling digests bottom-up, with the direction bit at each level
    /// (`true` = the node is the RIGHT child, so the sibling is on the left).
    pub fn open(&self, mut idx: usize) -> Vec<([u64; DIGEST], bool)> {
        let mut path = Vec::new();
        for lvl in &self.levels[..self.levels.len() - 1] {
            let sib = idx ^ 1;
            if sib < lvl.len() {
                path.push((lvl[sib], idx & 1 == 1));
            }
            idx /= 2;
        }
        path
    }
}
