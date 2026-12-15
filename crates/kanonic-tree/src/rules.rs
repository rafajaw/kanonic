//! The tree rules every claim-commitment root is built from (spec §8, the tree rules), over BLAKE3:
//!
//! - a **value leaf** `BLAKE3(TREE_LEAF ‖ value)`: a fixed record's field, or a list item's value;
//! - an **inner node** `BLAKE3(TREE_NODE ‖ left ‖ right)`;
//! - the **tree** of a list of nodes: pairs left to right, an odd last node promoted unchanged;
//! - a **record root** `BLAKE3(record tag ‖ tree(fields))`: a FIXED schema, so the tag names the fields, their order
//!   and their sizes, and no type, length or count is hashed;
//! - a **list root** `BLAKE3(list tag ‖ count as u64 ‖ tree(items))`, and `BLAKE3(list tag ‖ 0 as u64)` when empty:
//!   the count is hashed because the tree alone does not fix it (`[a, b, c]` and `[node(a, b), c]` have one tree).
//!
//! Openings ([`merkle_path`], [`root_from_path`]) carry sibling digests only: every left/right step is DERIVED from
//! the node's index and the tree's node count, so a prover never chooses a direction.

/// A 32-byte BLAKE3 digest.
pub type Digest = [u8; 32];

fn hash(parts: &[&[u8]]) -> Digest {
    let mut h = blake3::Hasher::new();
    for p in parts {
        h.update(p);
    }
    *h.finalize().as_bytes()
}

/// `BLAKE3(TREE_LEAF ‖ value)`. The value's length is not hashed: the schema that places a value fixes its size, or
/// the value carries its own lengths.
pub fn value_leaf(value: &[u8]) -> Digest {
    hash(&[kanonic_tags::TREE_LEAF, value])
}

/// `BLAKE3(TREE_NODE ‖ left ‖ right)`.
pub fn inner_node(left: &Digest, right: &Digest) -> Digest {
    hash(&[kanonic_tags::TREE_NODE, left, right])
}

/// The tree over `nodes`, pairing left to right and promoting an odd last node unchanged; `None` for no nodes.
pub(crate) fn merkle_of(nodes: &[Digest]) -> Option<Digest> {
    let mut level = nodes.to_vec();
    if level.is_empty() {
        return None;
    }
    while level.len() > 1 {
        level = level.chunks(2).map(|pair| if pair.len() == 2 { inner_node(&pair[0], &pair[1]) } else { pair[0] }).collect();
    }
    Some(level[0])
}

/// `BLAKE3(tag ‖ tree(fields))`. A record schema always has at least one field; an empty one is a programming error.
pub fn record_root(tag: &[u8], fields: &[Digest]) -> Digest {
    let tree = merkle_of(fields).expect("a record schema has at least one field");
    hash(&[tag, &tree])
}

/// `BLAKE3(tag ‖ count as u64 ‖ tree(items))`, or `BLAKE3(tag ‖ 0 as u64)` for an empty list.
pub fn list_root(tag: &[u8], items: &[Digest]) -> Digest {
    list_root_from_tree(tag, items.len() as u64, merkle_of(items).as_ref())
}

/// A list root from its count and its tree's root (`None` for an empty list): what a verifier rebuilds when it holds
/// the tree's root and derives the count itself.
pub fn list_root_from_tree(tag: &[u8], count: u64, tree: Option<&Digest>) -> Digest {
    let count = count.to_le_bytes();
    match tree {
        Some(tree) => hash(&[tag, &count, tree]),
        None => hash(&[tag, &count]),
    }
}

/// `value_leaf(n as u64, little-endian)`: a fixed-size integer field.
pub fn u64_leaf(n: u64) -> Digest {
    value_leaf(&n.to_le_bytes())
}

/// A file's entry: `record(FILE, [value_leaf(name as UTF-8), u64_leaf(length), value_leaf(BLAKE3 of the bytes)])`. The
/// name is bound, so contents cannot move between names; the length is bound, so a slice verifier takes the tree's
/// shape from the entry and never from a prover.
pub fn file_entry_root(name: &str, length: u64, blake3_hash: &[u8; 32]) -> Digest {
    record_root(kanonic_tags::FILE, &[value_leaf(name.as_bytes()), u64_leaf(length), value_leaf(blake3_hash)])
}

/// The tree rules' inner node as a [`crate::merkle::TreeHash`], so the shared [`crate::merkle::Tree`] (its builder, its
/// openings, an incremental append) builds these rules' trees: pairs left to right, an odd last node promoted
/// unchanged, exactly [`merkle_of`]. Digests as four little-endian `u64` words, the shared tree's form.
pub struct RulesNode;

/// A digest's four little-endian `u64` words, and back.
pub fn to_words(d: &Digest) -> [u64; 4] {
    std::array::from_fn(|i| u64::from_le_bytes(d[8 * i..8 * i + 8].try_into().unwrap()))
}
pub fn from_words(w: &[u64; 4]) -> Digest {
    let mut out = [0u8; 32];
    for (i, v) in w.iter().enumerate() {
        out[8 * i..8 * i + 8].copy_from_slice(&v.to_le_bytes());
    }
    out
}

impl crate::merkle::TreeHash for RulesNode {
    fn hash_leaf(&self, data: &[u64]) -> [u64; 4] {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        to_words(&value_leaf(&bytes))
    }
    fn compress(&self, l: &[u64; 4], r: &[u64; 4]) -> [u64; 4] {
        to_words(&inner_node(&from_words(l), &from_words(r)))
    }
}

/// The sibling digests from node `index` up to the tree's root, bottom-up, none at a level where the node is an odd
/// last one (promoted); `None` when `index` is out of range.
pub fn merkle_path(nodes: &[Digest], index: usize) -> Option<Vec<Digest>> {
    if index >= nodes.len() {
        return None;
    }
    let (mut path, mut level, mut i) = (Vec::new(), nodes.to_vec(), index);
    while level.len() > 1 {
        if let Some(sibling) = level.get(i ^ 1) {
            path.push(*sibling);
        }
        level = level.chunks(2).map(|pair| if pair.len() == 2 { inner_node(&pair[0], &pair[1]) } else { pair[0] }).collect();
        i /= 2;
    }
    Some(path)
}

/// The tree root a node at `index` of a `count`-node tree reaches through `siblings`, every step's side derived from
/// `(index, count)`. `None` when the opening does not fit that shape: `index` out of range, or a sibling too few or
/// too many.
pub(crate) fn root_from_path(node: &Digest, index: usize, count: usize, siblings: &[Digest]) -> Option<Digest> {
    if index >= count {
        return None;
    }
    let (mut current, mut i, mut width, mut used) = (*node, index, count, 0usize);
    while width > 1 {
        if i ^ 1 < width {
            let sibling = siblings.get(used)?;
            used += 1;
            current = if i & 1 == 1 { inner_node(sibling, &current) } else { inner_node(&current, sibling) };
        }
        i /= 2;
        width = width.div_ceil(2);
    }
    (used == siblings.len()).then_some(current)
}

/// Field `index` of a `field_count`-field record under `tag` is `field`, given `siblings`.
#[cfg(test)]
pub(crate) fn verify_record_field(tag: &[u8], root: &Digest, field_count: usize, index: usize, field: &Digest, siblings: &[Digest]) -> bool {
    root_from_path(field, index, field_count, siblings).is_some_and(|tree| hash(&[tag, &tree]) == *root)
}

/// Item `index` of a `count`-item list under `tag` is `item`, given `siblings`. The count is hashed into the root, so a
/// wrong count fails here.
pub fn verify_list_item(tag: &[u8], root: &Digest, count: usize, index: usize, item: &Digest, siblings: &[Digest]) -> bool {
    root_from_path(item, index, count, siblings)
        .is_some_and(|tree| hash(&[tag, &(count as u64).to_le_bytes(), &tree]) == *root)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECORD: &[u8] = b"tree-rules-test:record";
    const LIST: &[u8] = b"tree-rules-test:list";

    fn hex32(s: &str) -> Digest {
        let mut out = [0u8; 32];
        for (i, byte) in out.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex");
        }
        out
    }

    fn hex_bytes(s: &str) -> Vec<u8> {
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex")).collect()
    }

    fn digests(e: &serde_json::Value) -> Vec<Digest> {
        e.as_array().expect("array").iter().map(|x| hex32(x.as_str().expect("hex"))).collect()
    }

    fn items(count: usize) -> Vec<Digest> {
        (0..count).map(|i| value_leaf(&[i as u8; 8])).collect()
    }

    /// `spec/tree_vectors.json`, made by an independent reference (`reference/tree_vectors.py`, its own BLAKE3, written
    /// from the rules' text): every leaf, node, tree, record, list and path agrees.
    #[test]
    fn tree_vectors_conform() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../spec/tree_vectors.json");
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).expect("spec/tree_vectors.json")).expect("json");
        let (mut checked, mut fails) = (0usize, 0usize);
        // Each KIND's count, pinned to the file's: one global count let a whole kind vanish unseen.
        let kinds: [(&str, usize); 6] = [("leaves", 10), ("nodes", 1), ("merkles", 17), ("records", 6), ("lists", 8), ("paths", 68)];
        for (kind, n) in kinds {
            assert_eq!(v[kind].as_array().map_or(0, |a| a.len()), n, "spec/tree_vectors.json: {kind}");
        }
        let mut check = |ok: bool| {
            checked += 1;
            fails += (!ok) as usize;
        };
        for e in v["leaves"].as_array().expect("leaves") {
            check(value_leaf(&hex_bytes(e["value"].as_str().unwrap())) == hex32(e["leaf"].as_str().unwrap()));
        }
        for e in v["nodes"].as_array().expect("nodes") {
            let (l, r) = (hex32(e["left"].as_str().unwrap()), hex32(e["right"].as_str().unwrap()));
            check(inner_node(&l, &r) == hex32(e["node"].as_str().unwrap()));
        }
        for e in v["merkles"].as_array().expect("merkles") {
            check(merkle_of(&digests(&e["nodes"])) == Some(hex32(e["root"].as_str().unwrap())));
        }
        for e in v["records"].as_array().expect("records") {
            let tag = e["tag"].as_str().unwrap().as_bytes();
            check(record_root(tag, &digests(&e["fields"])) == hex32(e["root"].as_str().unwrap()));
        }
        for e in v["lists"].as_array().expect("lists") {
            let tag = e["tag"].as_str().unwrap().as_bytes();
            check(list_root(tag, &digests(&e["items"])) == hex32(e["root"].as_str().unwrap()));
        }
        for e in v["paths"].as_array().expect("paths") {
            let (count, index) = (e["count"].as_u64().unwrap() as usize, e["index"].as_u64().unwrap() as usize);
            let nodes: Vec<Digest> = (0..count).map(|i| value_leaf(&(0..8).map(|j| ((31 * j + i) % 251) as u8).collect::<Vec<_>>())).collect();
            let (siblings, root) = (digests(&e["siblings"]), hex32(e["root"].as_str().unwrap()));
            check(merkle_path(&nodes, index).as_deref() == Some(&siblings[..]));
            check(root_from_path(&nodes[index], index, count, &siblings) == Some(root));
        }
        eprintln!("TREE_VECTORS: {checked} checked, TREE_FAILS: {fails}");
        assert_eq!(checked, 10 + 1 + 17 + 6 + 8 + 2 * 68, "every record of every kind was checked");
        assert_eq!(fails, 0, "TREE_FAILS: {fails}");
    }

    /// An opening that does not fit the shape is refused: a sibling too many or too few, an index out of range, another
    /// index's node, a wrong count, a wrong field index.
    #[test]
    fn paths_refuse_what_does_not_fit() {
        let mut refused = 0usize;
        for count in 1..=17usize {
            let nodes = items(count);
            let tree = merkle_of(&nodes).unwrap();
            let list = list_root(LIST, &nodes);
            let record = record_root(RECORD, &nodes);
            for index in 0..count {
                let path = merkle_path(&nodes, index).unwrap();
                assert_eq!(root_from_path(&nodes[index], index, count, &path), Some(tree), "count {count} index {index}");
                assert!(verify_list_item(LIST, &list, count, index, &nodes[index], &path));
                assert!(verify_record_field(RECORD, &record, count, index, &nodes[index], &path));
                let mut longer = path.clone();
                longer.push(nodes[0]);
                assert_eq!(root_from_path(&nodes[index], index, count, &longer), None, "a sibling too many");
                refused += 1;
                if !path.is_empty() {
                    assert_eq!(root_from_path(&nodes[index], index, count, &path[..path.len() - 1]), None, "a sibling too few");
                    refused += 1;
                }
                assert!(!verify_list_item(LIST, &list, count + 1, index, &nodes[index], &path), "a wrong count");
                assert!(!verify_list_item(RECORD, &list, count, index, &nodes[index], &path), "another tag");
                refused += 2;
                if count > 1 {
                    let other = (index + 1) % count;
                    assert!(!verify_list_item(LIST, &list, count, other, &nodes[index], &path), "another index");
                    assert!(!verify_record_field(RECORD, &record, count, index, &nodes[other], &path), "another field");
                    refused += 2;
                }
            }
            assert_eq!(root_from_path(&nodes[0], count, count, &[]), None, "an index out of range");
            assert_eq!(merkle_path(&nodes, count), None);
            refused += 2;
        }
        eprintln!("TREE_PATHS: {refused} malformed openings refused");
    }

    /// Why a list hashes its count and a record does not need to: two lists with one tree differ by their counts; the
    /// leaf and node domains differ; an empty list has a root.
    #[test]
    fn the_rules_separate_what_the_tree_alone_does_not() {
        let n = items(3);
        let paired = [inner_node(&n[0], &n[1]), n[2]];
        assert_eq!(merkle_of(&n), merkle_of(&paired), "the premise: one tree for both");
        assert_ne!(list_root(LIST, &n), list_root(LIST, &paired), "the count separates them");
        let mut both = n[0].to_vec();
        both.extend_from_slice(&n[1]);
        assert_ne!(value_leaf(&both), inner_node(&n[0], &n[1]), "a leaf is never read as a node");
        assert_ne!(list_root(LIST, &[]), list_root(LIST, &n[..1]));
        assert_ne!(record_root(RECORD, &n), record_root(LIST, &n), "the tag is hashed");
    }
}
