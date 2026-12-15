//! The kanonic protocol's domain tags, in one place.
//!
//! Every protocol hash starts with one of these byte strings, followed directly by its data (no length in between).
//! The rules, enforced by this crate's guard test (`tests/guard.rs`):
//! - grammar `kanonic:<machine>:<object>:v<N>`; test-harness seeds `kanonic:<machine>:test:<name>` (no version);
//! - unique, and **prefix-free** (no tag is a prefix of another): with raw concatenation a prefix would let one
//!   domain's input be read as another's;
//! - at most 55 bytes, so a Merkle node (tag ‖ two 32-byte children) stays two compression blocks;
//! - no crate outside this one spells a `kanonic:` tag literal, nor the retired `kanonic/` form.
//!
//! Every tag is at v1: nothing has been deployed. The separator is `:`, so that a tag does not read as a file
//! path; the `/` form is retired.

/// The spec root's tag (`kanonic_machine::spec::spec_hash`): a claim's start binds the spec root.
pub const SPEC: &[u8] = b"kanonic:k3q:spec:v1";


/// The tree rules (`kanonic_tree::rules`): a value leaf and an inner node, distinct so a leaf is never read as a node.
/// A record or a list root hashes its own tag over the tree of its fields or items.
pub const TREE_LEAF: &[u8] = b"kanonic:k3q:tree-leaf:v1";
pub const TREE_NODE: &[u8] = b"kanonic:k3q:tree-node:v1";
/// A file's entry (name, length, BLAKE3 hash), and the checkpoint's weights list over those entries
/// (`kanonic_tree::rules::file_entry_root`, `kanonic_commit`). The spec root is the list of the spec's files under [`SPEC`].
pub const FILE: &[u8] = b"kanonic:k3q:file:v1";
pub const MODEL: &[u8] = b"kanonic:k3q:model:v1";
/// The state by layer (`kanonic_dispute::state_tree`): the state record (position, the layers list), a KDA layer's record
/// (its heads list, its conv windows list), an MLA layer's record (its cache list).
pub const STATE: &[u8] = b"kanonic:k3q:state:v1";
pub const LAYER_STATES: &[u8] = b"kanonic:k3q:layer-states:v1";
pub const KDA_LAYER_STATE: &[u8] = b"kanonic:k3q:kda-layer-state:v1";
pub const KDA_HEADS: &[u8] = b"kanonic:k3q:kda-heads:v1";
pub const CONV_WINDOWS: &[u8] = b"kanonic:k3q:conv-windows:v1";
pub const MLA_LAYER_STATE: &[u8] = b"kanonic:k3q:mla-layer-state:v1";
pub const MLA_CACHE: &[u8] = b"kanonic:k3q:mla-cache:v1";

/// The request (`kanonic_dispute::request`): the start, a token list, the request, the sampler's seed. And the list
/// of a trench's trace roots.
pub const START: &[u8] = b"kanonic:k3q:start:v1";
pub const TOKENS: &[u8] = b"kanonic:k3q:tokens:v1";
pub const INFERENCE_REQUEST: &[u8] = b"kanonic:k3q:inference-request:v1";
pub const SAMPLER_SEED: &[u8] = b"kanonic:k3q:sampler-seed:v1";
pub const TRACES: &[u8] = b"kanonic:k3q:traces:v1";
/// The posts (`kanonic_dispute::posts`): a trench's operations root (its traces and the state after it), one post's
/// root, and the root derived over the request and the posts (never posted).
pub const TRENCH_OPS: &[u8] = b"kanonic:k3q:trench-ops:v1";
pub const TRENCH_POST: &[u8] = b"kanonic:k3q:trench-post:v1";
pub const TRENCH_POSTS: &[u8] = b"kanonic:k3q:trench-posts:v1";
/// The trace of one transition (`kanonic_dispute::trace`): its record (the embedding output, the layers list), the
/// layers list, and one layer's record (its post-attention residual, its output).
pub const TRACE: &[u8] = b"kanonic:k3q:trace:v1";
pub const LAYER_TRACES: &[u8] = b"kanonic:k3q:layer-traces:v1";
pub const LAYER_TRACE: &[u8] = b"kanonic:k3q:layer-trace:v1";

/// The decision claim (spec §8.8, `kanonic_dispute::request` and `kanonic_dispute::posts`): its request record, the
/// option list inside it, the score vector a decision's last post carries, and that post's record.
pub const DECISION_REQUEST: &[u8] = b"kanonic:k3q:decision-request:v1";
pub const DECISION_OPTIONS: &[u8] = b"kanonic:k3q:decision-options:v1";
pub const DECISION_SCORE: &[u8] = b"kanonic:k3q:decision-score:v1";
pub const DECISION_POST: &[u8] = b"kanonic:k3q:decision-post:v1";

/// Format labels written into output files (not hashed), same grammar.
pub mod label {
    pub const MODEL_COMMITMENT: &str = "kanonic:k3q:model-commitment:v1";
    pub const CLAIM_SERVE_PATH: &str = "kanonic:k3q:claim-serve-path:v1";
}

/// Every tag above, with its name, for the guard test and the table diff.
pub const ALL: &[(&str, &[u8])] = &[
    ("SPEC", SPEC),
    ("TREE_LEAF", TREE_LEAF),
    ("TREE_NODE", TREE_NODE),
    ("FILE", FILE),
    ("MODEL", MODEL),
    ("START", START),
    ("TOKENS", TOKENS),
    ("INFERENCE_REQUEST", INFERENCE_REQUEST),
    ("SAMPLER_SEED", SAMPLER_SEED),
    ("TRACES", TRACES),
    ("TRENCH_OPS", TRENCH_OPS),
    ("TRENCH_POST", TRENCH_POST),
    ("TRENCH_POSTS", TRENCH_POSTS),
    ("STATE", STATE),
    ("LAYER_STATES", LAYER_STATES),
    ("KDA_LAYER_STATE", KDA_LAYER_STATE),
    ("KDA_HEADS", KDA_HEADS),
    ("CONV_WINDOWS", CONV_WINDOWS),
    ("MLA_LAYER_STATE", MLA_LAYER_STATE),
    ("MLA_CACHE", MLA_CACHE),
    ("TRACE", TRACE),
    ("LAYER_TRACES", LAYER_TRACES),
    ("LAYER_TRACE", LAYER_TRACE),
    ("DECISION_REQUEST", DECISION_REQUEST),
    ("DECISION_OPTIONS", DECISION_OPTIONS),
    ("DECISION_SCORE", DECISION_SCORE),
    ("DECISION_POST", DECISION_POST),
    ("label::MODEL_COMMITMENT", label::MODEL_COMMITMENT.as_bytes()),
    ("label::CLAIM_SERVE_PATH", label::CLAIM_SERVE_PATH.as_bytes()),
];
