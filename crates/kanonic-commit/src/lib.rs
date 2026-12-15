//! The weight commitment (spec §3.5; its JSON's label is `kanonic:k3q:model-commitment:v1`).
//!
//! Every file the machine reads is committed by its PLAIN BLAKE3 hash (what `b3sum` prints), its name and its length:
//! [`FileEntry::root`], a record under the tree rules (`kanonic_tree::rules`). A checkpoint's `model_root` is the list
//! of those entries in byte-wise ascending name order, over `config.json`, `model.safetensors.index.json` when present,
//! and every `*.safetensors` file ([`in_weight_set`]). A file's entry opens against `model_root` by its list path
//! ([`FileProof`]); any byte range of the file opens against the entry's hash as a BLAKE3 VERIFIED SLICE
//! ([`open_slices_with`], [`verify_slice`]), the tree's shape taken from the entry's committed length.
//!
//! The binary and application verifiers share this implementation, so no verifier-local copy can drift.
//!
//! **A referee that keeps no weights** holds the pinned `model_root` and loads a model PACKAGE once: the
//! commitment ([`COMMITMENT_FILE`]), whose entries must fold to that root, and the Merkle nodes file
//! ([`MERKLE_NODES_FILE`]): each weight file's [`MerkleNodes`] at 1 MiB groups, which must fold to the file's committed
//! hash. It then reads any byte range of the weights from untrusted sources ([`WeightSource`]) through
//! [`VerifiedFiles`], which checks every 1 MiB group it fetched against its node before the loader sees a byte.

use blake3::hazmat::{left_subtree_len, merge_subtrees_non_root, merge_subtrees_root, HasherExt, Mode};
use kanonic_tree::rules::{self, Digest};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// BLAKE3's chunk length.
pub const CHUNK: u64 = blake3::CHUNK_LEN as u64;

/// The level of a file's BLAKE3 tree [`file_hash`] hashes at, and the Merkle nodes file holds: groups of 2^10 chunks
/// (1 MiB).
pub(crate) const MERKLE_NODES_K: u32 = 10;
const HASH_K: u32 = MERKLE_NODES_K;
/// The bytes of one group at [`MERKLE_NODES_K`].
pub const MERKLE_NODES_GROUP: u64 = CHUNK << MERKLE_NODES_K;
/// A model package's commitment: [`CheckpointCommitment::to_json`].
pub const COMMITMENT_FILE: &str = "commit.json";
/// A model package's Merkle nodes file ([`merkle_nodes_file`]).
pub const MERKLE_NODES_FILE: &str = "merkle-nodes.bin";
/// The largest commitment a referee reads (K3.1 Pro's, 98 files, is ~15 KB).
pub(crate) const MAX_COMMITMENT_BYTES: u64 = 1 << 20;
/// The Merkle nodes file's format: its first 8 bytes.
pub(crate) const MERKLE_NODES_MAGIC: &[u8; 8] = b"KNNODES1";
/// The Merkle nodes file's header: the magic, the `model_root` it belongs to, then its node count (u64 LE).
pub(crate) const MERKLE_NODES_HEADER: u64 = 8 + 32 + 8;
/// The most nodes a referee reads: a checkpoint of up to 16 TiB (2^24 groups of 1 MiB), so a nodes file of at most
/// 512 MiB and its header. K3.1 Pro's 1.56 TB is about 1.5 million nodes (~48 MB).
pub(crate) const MAX_MERKLE_NODES: u64 = 1 << 24;

/// `blake3::Hash` on a wire, as 64 hex characters (the transcript is the artifact, so it stays readable).
pub mod hash_hex {
    pub fn serialize<S: serde::Serializer>(h: &blake3::Hash, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&h.to_hex())
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<blake3::Hash, D::Error> {
        let text: String = serde::Deserialize::deserialize(d)?;
        blake3::Hash::from_hex(&text).map_err(serde::de::Error::custom)
    }
}

/// `Vec<blake3::Hash>` as a list of hex strings.
pub mod hash_hex_vec {
    pub fn serialize<S: serde::Serializer>(v: &[blake3::Hash], s: S) -> Result<S::Ok, S::Error> {
        let hex: Vec<String> = v.iter().map(|h| h.to_hex().to_string()).collect();
        serde::Serialize::serialize(&hex, s)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<blake3::Hash>, D::Error> {
        let hex: Vec<String> = serde::Deserialize::deserialize(d)?;
        hex.iter().map(|t| blake3::Hash::from_hex(t).map_err(serde::de::Error::custom)).collect()
    }
}

/// `Vec<[u8; 32]>` (tree digests, chaining values) as a list of hex strings.
pub mod digest_hex_vec {
    pub fn serialize<S: serde::Serializer>(v: &[[u8; 32]], s: S) -> Result<S::Ok, S::Error> {
        let hex: Vec<String> = v.iter().map(|d| blake3::Hash::from_bytes(*d).to_hex().to_string()).collect();
        serde::Serialize::serialize(&hex, s)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<[u8; 32]>, D::Error> {
        let hex: Vec<String> = serde::Deserialize::deserialize(d)?;
        hex.iter().map(|t| blake3::Hash::from_hex(t).map(|h| *h.as_bytes()).map_err(serde::de::Error::custom)).collect()
    }
}

/// One committed file: its name, its length and its plain BLAKE3 hash.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Eq, PartialEq)]
pub struct FileEntry {
    pub name: String,
    pub bytes: u64,
    #[serde(with = "hash_hex")]
    pub blake3: blake3::Hash,
}

impl FileEntry {
    /// `record(FILE, [name, length, hash])`.
    pub fn root(&self) -> Digest {
        rules::file_entry_root(&self.name, self.bytes, self.blake3.as_bytes())
    }
}

/// The weights list's root over `files`, in the order given (the commitment's order is byte-wise by name).
pub fn model_root(files: &[FileEntry]) -> Digest {
    rules::list_root(kanonic_tags::MODEL, &files.iter().map(FileEntry::root).collect::<Vec<_>>())
}

/// The files of a checkpoint directory the commitment covers: `config.json`, `model.safetensors.index.json` and every
/// `*.safetensors` file (the files the machine reads).
pub(crate) fn in_weight_set(name: &str) -> bool {
    name == "config.json" || name == "model.safetensors.index.json" || name.ends_with(".safetensors")
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointCommitment {
    pub files: Vec<FileEntry>,
    pub model_root: Digest,
}

/// A file's entry with its path in the weights list: item `index` of `count`.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Eq, PartialEq)]
pub struct FileProof {
    pub entry: FileEntry,
    pub index: u64,
    pub count: u64,
    #[serde(with = "digest_hex_vec")]
    pub siblings: Vec<Digest>,
}

impl FileProof {
    /// The entry is item `index` of the `count`-item weights list whose root is `model_root`.
    pub fn verify(&self, model_root: &Digest) -> bool {
        let (Ok(index), Ok(count)) = (usize::try_from(self.index), usize::try_from(self.count)) else { return false };
        rules::verify_list_item(kanonic_tags::MODEL, model_root, count, index, &self.entry.root(), &self.siblings)
    }
}

/// A BLAKE3 verified slice of one file: the bytes of the chunks covering `[start, start + len)` and the chaining value
/// of every subtree of the file's tree that does not meet them, in pre-order (left before right).
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, Eq, PartialEq)]
pub struct SliceOpening {
    pub start: u64,
    pub len: u64,
    pub chunks: Vec<u8>,
    #[serde(with = "digest_hex_vec")]
    pub cvs: Vec<Digest>,
}

/// The covering chunks of `[start, start + len)` in a `total`-byte file: their first byte and one past their last.
fn cover(total: u64, start: u64, len: u64) -> Option<(u64, u64)> {
    let end = start.checked_add(len)?;
    if len == 0 || end > total {
        return None;
    }
    Some((start / CHUNK * CHUNK, end.div_ceil(CHUNK).saturating_mul(CHUNK).min(total)))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    /// Inside the covered chunks: its bytes are in the opening.
    Inside,
    /// Disjoint from them: its chaining value is in the opening.
    Beside,
    /// Partly covered: split.
    Across,
}

fn place(offset: u64, size: u64, from: u64, to: u64) -> Place {
    if from <= offset && offset + size <= to {
        Place::Inside
    } else if offset + size <= from || offset >= to {
        Place::Beside
    } else {
        Place::Across
    }
}

/// The chaining value of the subtree whose bytes are `bytes`, starting at byte `offset` (a chunk boundary).
fn subtree_cv(offset: u64, bytes: &[u8]) -> Digest {
    let mut h = blake3::Hasher::new();
    h.set_input_offset(offset);
    h.update(bytes);
    h.finalize_non_root()
}

/// The BLAKE3 hash the opening `o` reaches for a `total`-byte file, the tree's shape derived from `total`, with the
/// range's bytes. Errors: `SliceRange` (the range does not fit the file, or the chunks are not exactly its cover),
/// `SliceOpening` (a chaining value too few or too many).
pub(crate) fn slice_root(total: u64, o: &SliceOpening) -> Result<(blake3::Hash, Vec<u8>), &'static str> {
    let (from, to) = cover(total, o.start, o.len).ok_or("SliceRange")?;
    if o.chunks.len() as u64 != to - from {
        return Err("SliceRange");
    }
    fn go(offset: u64, size: u64, from: u64, to: u64, o: &SliceOpening, next: &mut usize) -> Result<Digest, &'static str> {
        match place(offset, size, from, to) {
            Place::Inside => Ok(subtree_cv(offset, &o.chunks[(offset - from) as usize..(offset - from + size) as usize])),
            Place::Beside => {
                let cv = o.cvs.get(*next).ok_or("SliceOpening")?;
                *next += 1;
                Ok(*cv)
            }
            Place::Across if size <= CHUNK => Err("SliceOpening"),
            Place::Across => {
                let split = left_subtree_len(size);
                let left = go(offset, split, from, to, o, next)?;
                let right = go(offset + split, size - split, from, to, o, next)?;
                Ok(merge_subtrees_non_root(&left, &right, Mode::Hash))
            }
        }
    }
    let mut next = 0usize;
    let root = match place(0, total, from, to) {
        Place::Inside => blake3::hash(&o.chunks),
        _ => {
            let split = left_subtree_len(total);
            let left = go(0, split, from, to, o, &mut next)?;
            let right = go(split, total - split, from, to, o, &mut next)?;
            merge_subtrees_root(&left, &right, Mode::Hash)
        }
    };
    if next != o.cvs.len() {
        return Err("SliceOpening");
    }
    let skip = (o.start - from) as usize;
    Ok((root, o.chunks[skip..skip + o.len as usize].to_vec()))
}

/// The opened range's bytes, if `o` opens it against `entry`'s hash; the tree's shape is derived from `entry.bytes`.
/// Errors: those of [`slice_root`], and `SliceOpening` when the root differs.
pub fn verify_slice(entry: &FileEntry, o: &SliceOpening) -> Result<Vec<u8>, &'static str> {
    let (root, bytes) = slice_root(entry.bytes, o)?;
    if root != entry.blake3 {
        return Err("SliceOpening");
    }
    Ok(bytes)
}

/// **One level of a file's own BLAKE3 tree:** the Merkle node (chaining value) of every aligned group of 2^k chunks
/// (the last may be short). It is not a second hash: the nodes fold, by BLAKE3's own merges, to the file's plain
/// BLAKE3 hash (what `b3sum` prints). Used to hash a file in parallel ([`file_hash`]) and, cached, to open slices
/// without reading the whole file ([`open_slices_with`]). It carries no trust: it must fold to the committed hash at
/// every load, or it is rebuilt. An opening made with it is bit-identical to one made without it (the test
/// `cached_merkle_node_openings_equal_direct_openings` is the anchor).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MerkleNodes {
    pub k: u32,
    pub file_bytes: u64,
    pub nodes: Vec<Digest>,
}

/// The per-file sidecar's tag ([`MerkleNodes::write`]; a player's cache, not the model's Merkle nodes file).
const SIDECAR_MAGIC: &[u8; 8] = b"KNMNOD03";

impl MerkleNodes {
    pub fn group_bytes(&self) -> u64 {
        CHUNK << self.k
    }

    /// One streaming pass, the groups of each window hashed in parallel.
    pub fn build(path: &Path, k: u32) -> std::io::Result<MerkleNodes> {
        let group = (CHUNK << k) as usize;
        let window_groups = (64usize << 20).div_ceil(group).max(1);
        let mut f = fs::File::open(path)?;
        let mut buf = vec![0u8; group * window_groups];
        let (mut nodes, mut total) = (Vec::new(), 0u64);
        loop {
            let mut n = 0usize;
            while n < buf.len() {
                let got = f.read(&mut buf[n..])?;
                if got == 0 {
                    break;
                }
                n += got;
            }
            if n == 0 {
                break;
            }
            let base = total;
            nodes.par_extend(
                buf[..n].par_chunks(group).enumerate().map(|(i, bytes)| subtree_cv(base + (i * group) as u64, bytes)),
            );
            total += n as u64;
            if n < buf.len() {
                break;
            }
        }
        Ok(MerkleNodes { k, file_bytes: total, nodes })
    }

    /// The chaining value of the subtree `[offset, offset + size)` with `size` at least one group: a whole number of
    /// aligned groups (and the short last one), which every such subtree of a BLAKE3 tree is.
    fn cv(&self, offset: u64, size: u64) -> Option<Digest> {
        let group = self.group_bytes();
        if offset % group != 0 {
            return None;
        }
        if size <= group {
            return self.nodes.get((offset / group) as usize).copied();
        }
        let split = left_subtree_len(size);
        Some(merge_subtrees_non_root(&self.cv(offset, split)?, &self.cv(offset + split, size - split)?, Mode::Hash))
    }

    /// The file's BLAKE3 hash, folded from the nodes; `None` for a file of one group or less, whose root is not
    /// derivable from a chaining value.
    pub fn root(&self) -> Option<blake3::Hash> {
        if self.nodes.len() < 2 {
            return None;
        }
        let split = left_subtree_len(self.file_bytes);
        Some(merge_subtrees_root(&self.cv(0, split)?, &self.cv(split, self.file_bytes - split)?, Mode::Hash))
    }

    pub fn write(&self, path: &Path) -> std::io::Result<()> {
        let mut out = Vec::with_capacity(28 + self.nodes.len() * 32);
        out.extend_from_slice(SIDECAR_MAGIC);
        out.extend_from_slice(&self.k.to_le_bytes());
        out.extend_from_slice(&self.file_bytes.to_le_bytes());
        out.extend_from_slice(&(self.nodes.len() as u64).to_le_bytes());
        for cv in &self.nodes {
            out.extend_from_slice(cv);
        }
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }
        fs::write(path, out)
    }

    pub fn read(path: &Path) -> std::io::Result<MerkleNodes> {
        let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
        let raw = fs::read(path)?;
        if raw.len() < 28 || &raw[..8] != SIDECAR_MAGIC {
            return Err(bad("not a Merkle-nodes sidecar of this format"));
        }
        let k = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        let file_bytes = u64::from_le_bytes(raw[12..20].try_into().unwrap());
        let n = u64::from_le_bytes(raw[20..28].try_into().unwrap()) as usize;
        if k > 40 || raw.len() != 28 + n.saturating_mul(32) {
            return Err(bad("Merkle-nodes sidecar length does not match its node count"));
        }
        let nodes = raw[28..].chunks(32).map(|c| c.try_into().unwrap()).collect();
        Ok(MerkleNodes { k, file_bytes, nodes })
    }

    /// The sidecar if it is this file's nodes at this `k` and folds to the COMMITTED hash; else one build, checked
    /// against that hash, written. A file of one group or less is rebuilt every time (at most 2^k chunks are read) and
    /// checked by hashing it. Returns whether it was built.
    pub fn load_or_build(file: &Path, sidecar: &Path, k: u32, committed: &blake3::Hash) -> std::io::Result<(MerkleNodes, bool)> {
        let file_bytes = fs::metadata(file)?.len();
        if let Ok(f) = Self::read(sidecar) {
            if f.k == k && f.file_bytes == file_bytes && f.root().as_ref() == Some(committed) {
                return Ok((f, false));
            }
        }
        let f = Self::build(file, k)?;
        let folds = match f.root() {
            Some(root) => root == *committed,
            None => blake3::hash(&fs::read(file)?) == *committed,
        };
        if !folds {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{} does not hash to the committed BLAKE3", file.display()),
            ));
        }
        if f.nodes.len() >= 2 {
            f.write(sidecar)?;
        }
        Ok((f, true))
    }
}

/// A file's plain BLAKE3 hash and length, its 1 MiB groups hashed in parallel (equal to `b3sum`).
pub(crate) fn file_hash(path: &Path) -> std::io::Result<(blake3::Hash, u64)> {
    let f = MerkleNodes::build(path, HASH_K)?;
    let hash = match f.root() {
        Some(root) => root,
        None => blake3::hash(&fs::read(path)?),
    };
    Ok((hash, f.file_bytes))
}

/// Slices of one file, opened with cached Merkle nodes (`Some`) or by reading every sibling subtree (`None`); the two are
/// bit-identical.
pub fn open_slices_with(path: &Path, cached_merkle_nodes: Option<&MerkleNodes>, ranges: &[(u64, u64)]) -> std::io::Result<Vec<SliceOpening>> {
    let invalid = |m: String| std::io::Error::new(std::io::ErrorKind::InvalidInput, m);
    let total = fs::metadata(path)?.len();
    if let Some(f) = cached_merkle_nodes {
        if f.file_bytes != total || f.nodes.len() as u64 != total.div_ceil(f.group_bytes()) {
            return Err(invalid(format!("the cached Merkle nodes do not describe {} ({total} bytes)", path.display())));
        }
    }
    let mut file = fs::File::open(path)?;
    let mut read_at = |offset: u64, size: u64| -> std::io::Result<Vec<u8>> {
        let mut bytes = vec![0u8; size as usize];
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    };
    let mut out = Vec::with_capacity(ranges.len());
    for &(start, len) in ranges {
        let (from, to) = cover(total, start, len).ok_or_else(|| invalid(format!("range {start}+{len} outside a {total}-byte file")))?;
        let mut cvs = Vec::new();
        if place(0, total, from, to) != Place::Inside {
            let split = left_subtree_len(total);
            let mut stack = vec![(split, total - split), (0, split)];
            while let Some((offset, size)) = stack.pop() {
                match place(offset, size, from, to) {
                    Place::Inside => {}
                    Place::Beside => {
                        let cv = match cached_merkle_nodes.filter(|f| size >= f.group_bytes()) {
                            Some(f) => f.cv(offset, size).ok_or_else(|| invalid("a subtree off the cached nodes' groups".into()))?,
                            None => subtree_cv(offset, &read_at(offset, size)?),
                        };
                        cvs.push(cv);
                    }
                    Place::Across => {
                        let split = left_subtree_len(size);
                        stack.push((offset + split, size - split));
                        stack.push((offset, split));
                    }
                }
            }
        }
        out.push(SliceOpening { start, len, chunks: read_at(from, to - from)?, cvs });
    }
    Ok(out)
}

/// Commit a checkpoint directory: its [`in_weight_set`] files (regular files, symlinks followed), in byte-wise ascending
/// name order. `config.json` and at least one `*.safetensors` file are required.
pub fn commit_checkpoint(dir: &Path) -> std::io::Result<CheckpointCommitment> {
    commit_checkpoint_with_nodes(dir).map(|(c, _)| c)
}

/// [`commit_checkpoint`] and its Merkle nodes file ([`merkle_nodes_file`]), from ONE pass: each file's hash is folded
/// from the very nodes the file records.
///
/// Every directory entry is read, and every one whose name is in the weight set must be a readable REGULAR file (a
/// symlink to one reads): an entry that cannot be read, a broken link, or a weight-set name that is a directory or a
/// pipe is an ERROR naming it. They were skipped silently, so a publisher could commit a model missing a shard it could
/// not read and never know. A name that is not UTF-8 is never a weight-set name (they are ASCII) and is
/// left out, as every other name outside the set is.
pub fn commit_checkpoint_with_nodes(dir: &Path) -> std::io::Result<(CheckpointCommitment, Vec<u8>)> {
    let mut names: Vec<String> = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry.map_err(|e| std::io::Error::new(e.kind(), format!("{}: an entry cannot be read: {e}", dir.display())))?;
        let Ok(name) = entry.file_name().into_string() else { continue };
        if !in_weight_set(&name) {
            continue;
        }
        let meta = fs::metadata(entry.path()).map_err(|e| std::io::Error::new(e.kind(), format!("{}: {name} cannot be read: {e}", dir.display())))?;
        if !meta.is_file() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{}: {name} is not a regular file", dir.display())));
        }
        names.push(name);
    }
    names.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    if !names.iter().any(|n| n == "config.json") || !names.iter().any(|n| n.ends_with(".safetensors")) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("{}: a checkpoint needs config.json and at least one .safetensors file", dir.display()),
        ));
    }
    let mut files = Vec::with_capacity(names.len());
    let mut nodes = Vec::new();
    for name in names {
        let path = dir.join(&name);
        let f = MerkleNodes::build(&path, MERKLE_NODES_K)?;
        let blake3 = match f.root() {
            Some(root) => root,
            None => blake3::hash(&fs::read(&path)?),
        };
        if f.nodes.len() >= 2 {
            for cv in &f.nodes {
                nodes.extend_from_slice(cv);
            }
        }
        files.push(FileEntry { name, bytes: f.file_bytes, blake3 });
    }
    let model_root = model_root(&files);
    let mut file = Vec::with_capacity(MERKLE_NODES_HEADER as usize + nodes.len());
    file.extend_from_slice(MERKLE_NODES_MAGIC);
    file.extend_from_slice(&model_root);
    file.extend_from_slice(&(nodes.len() as u64 / 32).to_le_bytes());
    file.extend_from_slice(&nodes);
    Ok((CheckpointCommitment { files, model_root }, file))
}

/// **The Merkle nodes file's node count**, from the commitment alone: ⌈length / 1 MiB⌉ for every file of more than one
/// group. `None` when the sum leaves u64 (a commitment no checkpoint has).
pub(crate) fn merkle_nodes_count(c: &CheckpointCommitment) -> Option<u64> {
    c.files
        .iter()
        .filter(|f| f.bytes > MERKLE_NODES_GROUP)
        .try_fold(0u64, |n, f| n.checked_add(f.bytes.div_ceil(MERKLE_NODES_GROUP)))
}

/// **The Merkle nodes file's exact length**, from the commitment alone: the header, then 32 bytes per node
/// ([`merkle_nodes_count`]). `None` when it leaves u64.
pub(crate) fn merkle_nodes_len(c: &CheckpointCommitment) -> Option<u64> {
    merkle_nodes_count(c)?.checked_mul(32)?.checked_add(MERKLE_NODES_HEADER)
}

/// **The Merkle nodes file** of a commitment, from each file's nodes:
/// - [`MERKLE_NODES_MAGIC`] (8 bytes), the commitment's `model_root` (32 bytes), the node count (u64 LE, 8 bytes);
/// - then, for every file of more than one group in the commitment's order, its ⌈length / 1 MiB⌉ nodes of 32 bytes.
///
/// The count is CHECKED, never believed: a reader compares it with the count the commitment derives
/// ([`merkle_nodes_count`]) before it reads a node, and every node is checked by folding ([`parse_merkle_nodes`]).
pub fn merkle_nodes_file(c: &CheckpointCommitment, nodes: &BTreeMap<String, MerkleNodes>) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(usize::try_from(merkle_nodes_len(c)?).ok()?);
    out.extend_from_slice(MERKLE_NODES_MAGIC);
    out.extend_from_slice(&c.model_root);
    out.extend_from_slice(&merkle_nodes_count(c)?.to_le_bytes());
    for f in c.files.iter().filter(|f| f.bytes > MERKLE_NODES_GROUP) {
        let n = nodes.get(&f.name)?;
        if n.k != MERKLE_NODES_K || n.file_bytes != f.bytes {
            return None;
        }
        for cv in &n.nodes {
            out.extend_from_slice(cv);
        }
    }
    Some(out)
}

/// **The commitment a first load may size a read by**: its root is the `model_root` the claim commits (its entries fold
/// to that root: [`CheckpointCommitment::from_json_str`]), and the nodes it derives are at most [`MAX_MERKLE_NODES`].
/// Returns that count. Nothing a source says sizes a read before this passes.
pub(crate) fn checked_node_count(c: &CheckpointCommitment, model_root: &Digest) -> Result<u64, String> {
    if c.model_root != *model_root {
        return Err("the commitment belongs to another model (its root is not the claim's model root)".to_string());
    }
    match merkle_nodes_count(c) {
        Some(n) if n <= MAX_MERKLE_NODES => Ok(n),
        Some(n) => Err(format!("the commitment derives {n} Merkle nodes, past the {MAX_MERKLE_NODES} a referee reads")),
        None => Err("the commitment's node count leaves u64".to_string()),
    }
}

/// **The Merkle nodes file's header** (its first [`MERKLE_NODES_HEADER`] bytes), against the `model_root` the claim
/// commits and the node count its checked commitment derives ([`checked_node_count`]): the magic, then the root, then
/// the count. A reader runs this before it reads a node.
pub(crate) fn check_merkle_nodes_header(header: &[u8], model_root: &Digest, count: u64) -> Result<(), String> {
    if header.len() < MERKLE_NODES_HEADER as usize || &header[..8] != MERKLE_NODES_MAGIC {
        return Err("not a Merkle nodes file of this format (its magic)".to_string());
    }
    if header[8..40] != model_root[..] {
        return Err("the Merkle nodes file belongs to another model (its header's root is not the claim's model root)".to_string());
    }
    let stated = u64::from_le_bytes(header[40..48].try_into().expect("8 bytes"));
    if stated != count {
        return Err(format!("the Merkle nodes file's header counts {stated} nodes; the commitment derives {count}"));
    }
    Ok(())
}

/// **The first load's check of a Merkle nodes file**, against the commitment `c` (whose entries fold to `c.model_root`:
/// [`CheckpointCommitment::from_json_str`]) and the `model_root` the claim commits. In this order:
/// 1. the commitment's root is `model_root`, and its node count is at most [`MAX_MERKLE_NODES`] ([`checked_node_count`]);
/// 2. the header: its magic is [`MERKLE_NODES_MAGIC`], its root is `model_root`, its count is the commitment's
///    ([`check_merkle_nodes_header`]);
/// 3. its length is the one the commitment derives ([`merkle_nodes_len`]);
/// 4. each file's nodes fold, by BLAKE3's own merges, to that file's committed hash: with 1 to 3, the nodes fold to the
///    header's root.
///
/// Returns each such file's nodes.
pub fn parse_merkle_nodes(c: &CheckpointCommitment, model_root: &Digest, bytes: &[u8]) -> Result<BTreeMap<String, MerkleNodes>, String> {
    let count = checked_node_count(c, model_root)?;
    check_merkle_nodes_header(bytes, model_root, count)?;
    let want = MERKLE_NODES_HEADER + 32 * count;
    if bytes.len() as u64 != want {
        return Err(format!("the Merkle nodes file is {} bytes; the commitment derives {want}", bytes.len()));
    }
    let mut out = BTreeMap::new();
    let mut at = MERKLE_NODES_HEADER as usize;
    for f in c.files.iter().filter(|f| f.bytes > MERKLE_NODES_GROUP) {
        let n = f.bytes.div_ceil(MERKLE_NODES_GROUP) as usize;
        let nodes: Vec<Digest> = bytes[at..at + 32 * n].chunks(32).map(|c| c.try_into().expect("32 bytes")).collect();
        at += 32 * n;
        let m = MerkleNodes { k: MERKLE_NODES_K, file_bytes: f.bytes, nodes };
        if m.root() != Some(f.blake3) {
            return Err(format!("the Merkle nodes of `{}` do not fold to its committed hash", f.name));
        }
        out.insert(f.name.clone(), m);
    }
    Ok(out)
}

impl CheckpointCommitment {

    /// File `index`'s entry with its path in the weights list.
    pub fn file_proof(&self, index: usize) -> Option<FileProof> {
        let items: Vec<Digest> = self.files.iter().map(FileEntry::root).collect();
        Some(FileProof {
            entry: self.files.get(index)?.clone(),
            index: index as u64,
            count: items.len() as u64,
            siblings: rules::merkle_path(&items, index)?,
        })
    }

    /// The tracked weight-commitment JSON (what `kanonic model-root --out` writes and [`Self::read_json`] reads back).
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "format": kanonic_tags::label::MODEL_COMMITMENT,
            "files": self.files.iter().map(|f| serde_json::json!({
                "name": f.name, "bytes": f.bytes, "blake3": f.blake3.to_hex().to_string(),
            })).collect::<Vec<_>>(),
            "model_root": blake3::Hash::from_bytes(self.model_root).to_hex().to_string(),
        })
    }

    /// Read the weight-commitment JSON back: the PLAYER's cache. The referee never reads it: it holds `model_root` and
    /// verifies every opening against that. A file of another format, or whose entries do not fold to the recorded root,
    /// is refused rather than trusted.
    pub fn read_json(path: &Path) -> std::io::Result<CheckpointCommitment> {
        let raw = fs::read_to_string(path)?;
        Self::from_json_str(&raw)
            .map_err(|m| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {m}", path.display())))
    }

    /// [`Self::read_json`] from the JSON's text: the format label, the entries, and their fold to the recorded root.
    pub fn from_json_str(raw: &str) -> Result<CheckpointCommitment, String> {
        let bad = |m: String| m;
        let v: serde_json::Value = serde_json::from_str(raw).map_err(|e| bad(e.to_string()))?;
        if v.get("format").and_then(|f| f.as_str()) != Some(kanonic_tags::label::MODEL_COMMITMENT) {
            return Err(bad(format!("not a {} file", kanonic_tags::label::MODEL_COMMITMENT)));
        }
        let files = v.get("files").and_then(|f| f.as_array()).ok_or_else(|| bad("no `files`".into()))?;
        let mut out = Vec::with_capacity(files.len());
        for f in files {
            let name = f.get("name").and_then(|n| n.as_str()).ok_or_else(|| bad("file without `name`".into()))?;
            let hash = f.get("blake3").and_then(|r| r.as_str()).ok_or_else(|| bad(format!("{name}: no `blake3`")))?;
            let blake3 = blake3::Hash::from_hex(hash).map_err(|_| bad(format!("{name}: blake3 is not 64 hex chars")))?;
            let bytes = f.get("bytes").and_then(|b| b.as_u64()).ok_or_else(|| bad(format!("{name}: no `bytes`")))?;
            out.push(FileEntry { name: name.to_string(), bytes, blake3 });
        }
        let root = v.get("model_root").and_then(|r| r.as_str()).ok_or_else(|| bad("no `model_root`".into()))?;
        let recorded = blake3::Hash::from_hex(root).map_err(|_| bad("model_root is not 64 hex chars".into()))?;
        if model_root(&out) != *recorded.as_bytes() {
            return Err(bad("the recorded model_root does not fold from the recorded entries".into()));
        }
        Ok(CheckpointCommitment { files: out, model_root: *recorded.as_bytes() })
    }

    /// Was this commitment made under the CURRENT definition, of THIS directory's file set? A cache check for generated
    /// fixtures: the file set's names must be the recorded ones, and the SMALLEST recorded file's hash is recomputed.
    /// The format label and the fold are checked by [`Self::read_json`]. Not an audit: the other files' bytes are not
    /// re-read (a changed byte fails at the opening, against the root the referee holds).
    pub fn is_current_definition(&self, dir: &Path) -> bool {
        let mut on_disk: Vec<String> = match fs::read_dir(dir) {
            Ok(rd) => rd
                .filter_map(|e| e.ok())
                .filter(|e| e.path().is_file())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| in_weight_set(n))
                .collect(),
            Err(_) => return false,
        };
        on_disk.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
        let recorded: Vec<&str> = self.files.iter().map(|f| f.name.as_str()).collect();
        if on_disk != recorded {
            return false;
        }
        let Some(f) = self.files.iter().min_by_key(|f| (f.bytes, f.name.clone())) else { return false };
        matches!(file_hash(&dir.join(&f.name)), Ok((hash, bytes)) if hash == f.blake3 && bytes == f.bytes)
    }

}

/// **A source of a checkpoint's RAW bytes**: anything that serves files by name and byte range (a directory, a mirror, a
/// cache, a peer). It is NOT trusted: every byte it serves is checked against the committed hashes by [`VerifiedFiles`]
/// before the loader sees it. An implementation reports what it could not serve; it never decides what is valid.
pub trait WeightSource: Send + Sync {
    /// A short name for messages.
    fn name(&self) -> String;
    /// The file's length, as this source claims it.
    fn len(&self, file: &str) -> Result<u64, String>;
    /// Bytes `[start, start + len)` of the file, as this source serves them.
    fn read(&self, file: &str, start: u64, len: u64) -> Result<Vec<u8>, String>;
}

/// A directory of raw files, as a [`WeightSource`]: untrusted like any other.
pub struct DirSource(pub PathBuf);

impl WeightSource for DirSource {
    fn name(&self) -> String {
        self.0.display().to_string()
    }

    fn len(&self, file: &str) -> Result<u64, String> {
        check_regular_file(&self.0.join(file)).map(|m| m.len()).map_err(|e| format!("{file}: {e}"))
    }

    fn read(&self, file: &str, start: u64, len: u64) -> Result<Vec<u8>, String> {
        check_regular_file(&self.0.join(file)).map_err(|e| format!("{file}: {e}"))?;
        let mut f = fs::File::open(self.0.join(file)).map_err(|e| format!("{file}: {e}"))?;
        f.seek(SeekFrom::Start(start)).map_err(|e| format!("{file}: seek to {start}: {e}"))?;
        let n = usize::try_from(len).map_err(|_| format!("{file}: a {len}-byte read"))?;
        let mut buf = Vec::with_capacity(n);
        f.take(len).read_to_end(&mut buf).map_err(|e| format!("{file}: {len} bytes at {start}: {e}"))?;
        Ok(buf)
    }
}

/// **A model's files, fetched from untrusted sources and checked against its root**.
///
/// Made once per model by [`VerifiedFiles::first_load`] from the pinned `model_root`. Then every read
/// ([`kanonic_load::files::CheckpointFiles::read`]):
/// - fetches the 1 MiB groups covering the range from the first source;
/// - hashes each group as its subtree of the file's BLAKE3 tree, and compares it with the group's node;
/// - on any error, short or long reply, or mismatch, tries the next source;
/// - returns only the requested bytes.
///
/// A file of one group or less (`config.json`, the index) is fetched whole and hashed against its committed entry.
/// When every source fails one range, the read unwinds with [`kanonic_load::files::Unavailable`]: the referee could not
/// rule (never a void, never a ruling).
pub struct VerifiedFiles {
    commitment: CheckpointCommitment,
    entries: BTreeMap<String, FileEntry>,
    nodes: BTreeMap<String, MerkleNodes>,
    sources: Vec<Box<dyn WeightSource>>,
    whole: Mutex<BTreeMap<String, Arc<Vec<u8>>>>,
    /// The referee's keep directory ([`VerifiedFiles::first_load_kept`]), if it keeps the model's package.
    keep: Option<PathBuf>,
    /// Bytes the sources served (accepted or not), and the reads that served them: for measurement.
    pub fetched_bytes: AtomicU64,
    pub fetches: AtomicU64,
}

/// Is `name` one of the files a keeping referee keeps: every committed file that is not a weight shard
/// (`config.json`, the index). The shards are fetched per ruling, never kept.
pub(crate) fn is_kept_file(name: &str) -> bool {
    !name.ends_with(".safetensors")
}

/// A name the keep directory can hold as one plain file: no separator, not hidden. A committed name that is not is
/// fetched as usual and not kept.
fn keepable(name: &str) -> bool {
    !name.is_empty() && !name.starts_with('.') && !name.contains('/') && !name.contains('\\')
}

/// Write checked bytes to `dir/name`: a temporary name, then a rename, so a reader never sees a partial file (and
/// checks what it reads anyway). A failure is a warning: keeping saves a fetch, it is never a condition of ruling.
fn keep_write(dir: &Path, name: &str, bytes: &[u8]) {
    if !keepable(name) {
        return;
    }
    let tmp = dir.join(format!(".{name}.{}.tmp", std::process::id()));
    let r = fs::create_dir_all(dir).and_then(|_| fs::write(&tmp, bytes)).and_then(|_| fs::rename(&tmp, dir.join(name)));
    if let Err(e) = r {
        let _ = fs::remove_file(&tmp);
        eprintln!("warning: could not keep `{name}` in {}: {e} (the ruling goes on; it will be fetched again)", dir.display());
    }
}

impl VerifiedFiles {
    /// **The first load**: the first source whose package checks against `model_root`. A package is
    /// [`COMMITMENT_FILE`] (at most [`MAX_COMMITMENT_BYTES`], its entries folding to its recorded root, which must be
    /// `model_root` before anything is sized by it: [`checked_node_count`]) and [`MERKLE_NODES_FILE`] (its header
    /// checked before a node is read, then [`parse_merkle_nodes`]). An error names what each source did: the referee
    /// could not rule.
    pub fn first_load(model_root: &Digest, sources: Vec<Box<dyn WeightSource>>) -> Result<VerifiedFiles, String> {
        Self::first_load_from(model_root, sources).map(|(v, _)| v)
    }

    /// The first load, and the raw package that passed (`commit.json`'s bytes, the nodes file's).
    fn first_load_from(model_root: &Digest, sources: Vec<Box<dyn WeightSource>>) -> Result<(VerifiedFiles, (Vec<u8>, Vec<u8>)), String> {
        let mut why = Vec::new();
        for s in &sources {
            match package_from(model_root, s.as_ref()) {
                Ok((commitment, nodes, raw)) => return Ok((Self::made(commitment, nodes, sources, None), raw)),
                Err(e) => why.push(format!("{}: {e}", s.name())),
            }
        }
        Err(format!("no source served a model package that checks against the model root ({})", why.join("; ")))
    }

    fn made(commitment: CheckpointCommitment, nodes: BTreeMap<String, MerkleNodes>, sources: Vec<Box<dyn WeightSource>>, keep: Option<PathBuf>) -> VerifiedFiles {
        let entries = commitment.files.iter().map(|f| (f.name.clone(), f.clone())).collect();
        VerifiedFiles {
            commitment,
            entries,
            nodes,
            sources,
            whole: Mutex::new(BTreeMap::new()),
            keep,
            fetched_bytes: AtomicU64::new(0),
            fetches: AtomicU64::new(0),
        }
    }

    /// **The first load of a referee that KEEPS the model's package** in `keep`: [`COMMITMENT_FILE`],
    /// [`MERKLE_NODES_FILE`], and every committed file that is not a weight shard ([`is_kept_file`]: `config.json`,
    /// the index).
    ///
    /// Every kept file is CHECKED AT EVERY USE, exactly as a source's would be: the kept package by [`first_load`]'s
    /// checks against `model_root`, a kept small file by its committed length and hash. A kept file that is absent or
    /// fails is fetched from `sources`, checked, written to `keep`, and used. So the sources serve the package and the
    /// small files once per model, and the weights per ruling. A failed write is a warning, never a failed load.
    ///
    /// [`first_load`]: VerifiedFiles::first_load
    pub fn first_load_kept(model_root: &Digest, keep: impl Into<PathBuf>, sources: Vec<Box<dyn WeightSource>>) -> Result<VerifiedFiles, String> {
        let keep = keep.into();
        match package_from(model_root, &DirSource(keep.clone())) {
            Ok((commitment, nodes, _)) => Ok(Self::made(commitment, nodes, sources, Some(keep))),
            Err(kept) => {
                let (mut v, (commit, nodes)) =
                    Self::first_load_from(model_root, sources).map_err(|e| format!("{e}; the kept package in {}: {kept}", keep.display()))?;
                keep_write(&keep, COMMITMENT_FILE, &commit);
                keep_write(&keep, MERKLE_NODES_FILE, &nodes);
                v.keep = Some(keep);
                Ok(v)
            }
        }
    }

    /// The commitment the package checked against.
    pub fn commitment(&self) -> &CheckpointCommitment {
        &self.commitment
    }

    fn fetch(&self, s: &dyn WeightSource, file: &str, start: u64, len: u64) -> Result<Vec<u8>, String> {
        let b = s.read(file, start, len)?;
        self.fetches.fetch_add(1, Ordering::Relaxed);
        self.fetched_bytes.fetch_add(b.len() as u64, Ordering::Relaxed);
        if b.len() as u64 != len {
            return Err(format!("{} bytes served for {len}", b.len()));
        }
        Ok(b)
    }

    fn unavailable(&self, what: String, why: &[String]) -> ! {
        std::panic::panic_any(kanonic_load::files::Unavailable(format!("{what}: {}", why.join("; "))))
    }

    /// A whole file, held for the process: a file of one group or less, or a kept file ([`is_kept_file`]). From the
    /// keep directory when its copy has the committed length and hash; else fetched and checked (whole against its
    /// hash, or group by group against its nodes), then kept.
    fn whole(&self, e: &FileEntry) -> Arc<Vec<u8>> {
        if let Some(w) = self.whole.lock().expect("the cache").get(&e.name) {
            return Arc::clone(w);
        }
        let kept = self.keep.as_ref().filter(|_| is_kept_file(&e.name) && keepable(&e.name));
        if let Some(dir) = kept {
            if let Some(b) = read_kept(&dir.join(&e.name), e.bytes) {
                if blake3::hash(&b) == e.blake3 {
                    return self.hold(e, b);
                }
            }
        }
        let b = match self.nodes.get(&e.name) {
            Some(n) => self.groups(e, n, 0, e.bytes),
            None => self.fetch_whole(e),
        };
        if let Some(dir) = kept {
            keep_write(dir, &e.name, &b);
        }
        self.hold(e, b)
    }

    fn hold(&self, e: &FileEntry, b: Vec<u8>) -> Arc<Vec<u8>> {
        let w = Arc::new(b);
        self.whole.lock().expect("the cache").insert(e.name.clone(), Arc::clone(&w));
        w
    }

    /// A file of one group or less from the sources, checked against its entry's hash.
    fn fetch_whole(&self, e: &FileEntry) -> Vec<u8> {
        let mut why = Vec::new();
        for s in &self.sources {
            match self.fetch(s.as_ref(), &e.name, 0, e.bytes) {
                Ok(b) if blake3::hash(&b) == e.blake3 => return b,
                Ok(_) => why.push(format!("{}: its bytes do not hash to the committed entry", s.name())),
                Err(x) => why.push(format!("{}: {x}", s.name())),
            }
        }
        self.unavailable(format!("`{}` (whole, {} bytes)", e.name, e.bytes), &why)
    }

    /// Bytes `[start, end)` of a file with nodes: its covering groups, each checked against its node.
    fn groups(&self, e: &FileEntry, n: &MerkleNodes, start: u64, end: u64) -> Vec<u8> {
        let g = MERKLE_NODES_GROUP;
        let (g0, g1) = (start / g, end.div_ceil(g));
        let (from, to) = (g0 * g, (g1 * g).min(e.bytes));
        let mut why = Vec::new();
        'source: for s in &self.sources {
            let b = match self.fetch(s.as_ref(), &e.name, from, to - from) {
                Ok(b) => b,
                Err(x) => {
                    why.push(format!("{}: {x}", s.name()));
                    continue;
                }
            };
            for i in g0..g1 {
                let off = i * g;
                let glen = g.min(e.bytes - off);
                let at = (off - from) as usize;
                if subtree_cv(off, &b[at..at + glen as usize]) != n.nodes[i as usize] {
                    why.push(format!("{}: group {i} does not hash to its node", s.name()));
                    continue 'source;
                }
            }
            return b[(start - from) as usize..(end - from) as usize].to_vec();
        }
        self.unavailable(format!("`{}` bytes {start}..{end} (groups {g0}..{g1})", e.name), &why)
    }
}

/// **A kept file, read no further than its committed length**: `None` when its length on disk is not
/// `want` (refused before a byte is read), or when it yields other than `want` bytes (a file that grew or shrank since:
/// at most `want + 1` are read). An oversized local copy costs nothing before the honest source is tried.
fn read_kept(path: &Path, want: u64) -> Option<Vec<u8>> {
    if check_regular_file(path).ok()?.len() != want {
        return None;
    }
    read_bounded(fs::File::open(path).ok()?, want)
}

/// A path's metadata when it is a REGULAR file, else an error: `File::open` on a named pipe blocks until a writer
/// appears, so a FIFO among a source's files (a source is untrusted) or in the keep directory would hang the referee
/// before it rules, and the next source would never be tried. Checked before every open.
fn check_regular_file(path: &Path) -> std::io::Result<fs::Metadata> {
    let m = fs::metadata(path)?;
    if !m.is_file() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "not a regular file (a pipe, a device or a directory is never read)"));
    }
    Ok(m)
}

/// Exactly `want` bytes of `r`, reading at most `want + 1`; `None` on an error or another length.
fn read_bounded(r: impl Read, want: u64) -> Option<Vec<u8>> {
    let mut b = Vec::with_capacity(usize::try_from(want).ok()?);
    r.take(want.checked_add(1)?).read_to_end(&mut b).ok()?;
    (b.len() as u64 == want).then_some(b)
}

/// One source's model package: its commitment and its Merkle nodes, both checked against `model_root`, and the raw
/// bytes of both (for a keeping referee).
type Package = (CheckpointCommitment, BTreeMap<String, MerkleNodes>, (Vec<u8>, Vec<u8>));

fn package_from(model_root: &Digest, s: &dyn WeightSource) -> Result<Package, String> {
    let len = s.len(COMMITMENT_FILE)?;
    if len > MAX_COMMITMENT_BYTES {
        return Err(format!("{COMMITMENT_FILE} is {len} bytes, past the {MAX_COMMITMENT_BYTES} a referee reads"));
    }
    let raw = s.read(COMMITMENT_FILE, 0, len)?;
    if raw.len() as u64 != len {
        return Err(format!("{COMMITMENT_FILE}: {} bytes served for {len}", raw.len()));
    }
    let text = std::str::from_utf8(&raw).map_err(|e| format!("{COMMITMENT_FILE}: {e}"))?;
    let commitment = CheckpointCommitment::from_json_str(text).map_err(|e| format!("{COMMITMENT_FILE}: {e}"))?;
    // The commitment is checked against the pinned root BEFORE anything is sized by it: a source
    // serving another, self-consistent commitment with huge entries made the referee reserve and read petabytes.
    let count = checked_node_count(&commitment, model_root).map_err(|e| format!("{COMMITMENT_FILE}: {e}"))?;
    let want = MERKLE_NODES_HEADER + 32 * count;
    let served = s.len(MERKLE_NODES_FILE)?;
    if served != want {
        return Err(format!("{MERKLE_NODES_FILE} is {served} bytes; the commitment derives {want}"));
    }
    // The header first: its magic, root and count, before a node is read.
    let mut raw_nodes = s.read(MERKLE_NODES_FILE, 0, MERKLE_NODES_HEADER)?;
    if raw_nodes.len() as u64 != MERKLE_NODES_HEADER {
        return Err(format!("{MERKLE_NODES_FILE}: {} header bytes served for {MERKLE_NODES_HEADER}", raw_nodes.len()));
    }
    check_merkle_nodes_header(&raw_nodes, model_root, count).map_err(|e| format!("{MERKLE_NODES_FILE}: {e}"))?;
    raw_nodes.extend(s.read(MERKLE_NODES_FILE, MERKLE_NODES_HEADER, want - MERKLE_NODES_HEADER)?);
    let nodes = parse_merkle_nodes(&commitment, model_root, &raw_nodes).map_err(|e| format!("{MERKLE_NODES_FILE}: {e}"))?;
    Ok((commitment, nodes, (raw, raw_nodes)))
}

impl kanonic_load::files::CheckpointFiles for VerifiedFiles {
    fn has(&self, file: &str) -> bool {
        self.entries.contains_key(file)
    }

    fn len(&self, file: &str) -> kanonic_load::Result<u64> {
        self.entries.get(file).map(|e| e.bytes).ok_or_else(|| format!("`{file}` is not a committed file"))
    }

    fn read(&self, file: &str, start: u64, len: u64) -> kanonic_load::Result<Vec<u8>> {
        let e = self.entries.get(file).ok_or_else(|| format!("`{file}` is not a committed file"))?;
        let end = start
            .checked_add(len)
            .filter(|&end| end <= e.bytes)
            .ok_or_else(|| format!("`{file}`: {len} bytes at {start} run past its {} bytes", e.bytes))?;
        if len == 0 {
            return Ok(Vec::new());
        }
        Ok(match self.nodes.get(file) {
            Some(n) if !is_kept_file(file) => self.groups(e, n, start, end),
            _ => self.whole(e)[start as usize..end as usize].to_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn content(seed: u64, n: u64) -> Vec<u8> {
        (0..n).map(|i| ((31 * i + seed) % 251) as u8).collect()
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("kanonic-commit-{tag}-{}", std::process::id()));
        fs::create_dir_all(&d).expect("temp dir");
        d
    }

    fn entry_of(name: &str, data: &[u8]) -> FileEntry {
        FileEntry { name: name.into(), bytes: data.len() as u64, blake3: blake3::hash(data) }
    }

    // ---- The model package, VerifiedFiles and the sources ----

    use kanonic_load::files::{CheckpointFiles, Unavailable};

    /// An in-memory source: what it holds, served exactly (an honest mirror), or nothing.
    #[derive(Clone)]
    struct MemSource(BTreeMap<String, Vec<u8>>);

    impl WeightSource for MemSource {
        fn name(&self) -> String {
            "memory".into()
        }
        fn len(&self, file: &str) -> Result<u64, String> {
            self.0.get(file).map(|b| b.len() as u64).ok_or_else(|| format!("{file}: absent"))
        }
        fn read(&self, file: &str, start: u64, len: u64) -> Result<Vec<u8>, String> {
            let b = self.0.get(file).ok_or_else(|| format!("{file}: absent"))?;
            let (s, e) = (start as usize, (start + len).min(b.len() as u64) as usize);
            Ok(b.get(s..e).ok_or("past the end")?.to_vec())
        }
    }

    /// A source that lies about ONE weight file (it serves the package honestly): how it lies.
    #[derive(Clone, Copy, Debug)]
    enum Lie {
        /// One byte of the file, at this offset, flipped.
        Flip(u64),
        /// Every reply one byte short.
        Short,
        /// Every reply one byte long.
        Long,
        /// The bytes of another file at the same range.
        Other,
    }

    struct Lying {
        inner: MemSource,
        file: String,
        lie: Lie,
        other: String,
    }

    impl WeightSource for Lying {
        fn name(&self) -> String {
            format!("lying ({:?} on {})", self.lie, self.file)
        }
        fn len(&self, file: &str) -> Result<u64, String> {
            self.inner.len(file)
        }
        fn read(&self, file: &str, start: u64, len: u64) -> Result<Vec<u8>, String> {
            if file != self.file {
                return self.inner.read(file, start, len);
            }
            match self.lie {
                Lie::Flip(at) => {
                    let mut b = self.inner.read(file, start, len)?;
                    if (start..start + len).contains(&at) {
                        b[(at - start) as usize] ^= 0x01;
                    }
                    Ok(b)
                }
                Lie::Short => self.inner.read(file, start, len.saturating_sub(1)),
                Lie::Long => {
                    let mut b = self.inner.read(file, start, len)?;
                    b.push(0);
                    Ok(b)
                }
                Lie::Other => self.inner.read(&self.other, start, len),
            }
        }
    }

    const G: u64 = MERKLE_NODES_GROUP;

    /// A model package over synthetic files at the group edges: `config.json` (small: fetched whole), a file of three
    /// groups and a short fourth, one of exactly two groups, one of one group and a byte, and one of EXACTLY one group
    /// (no nodes: fetched whole). `salt` makes another model of the same shape. Returns the raw files, the commitment and
    /// the nodes file.
    fn package(tag: &str, salt: u64) -> (BTreeMap<String, Vec<u8>>, CheckpointCommitment, Vec<u8>) {
        let dir = temp_dir(tag);
        let raw: BTreeMap<String, Vec<u8>> = [
            ("config.json", content(1 + salt, 1430)),
            ("a.safetensors", content(2 + salt, 3 * G + 123)),
            ("b.safetensors", content(3 + salt, 2 * G)),
            ("c.safetensors", content(4 + salt, G + 1)),
            ("d.safetensors", content(5 + salt, G)),
        ]
        .into_iter()
        .map(|(n, b)| (n.to_string(), b))
        .collect();
        for (n, b) in &raw {
            fs::write(dir.join(n), b).expect("write");
        }
        let (c, nodes) = commit_checkpoint_with_nodes(&dir).expect("commit");
        fs::remove_dir_all(&dir).expect("remove");
        (raw, c, nodes)
    }

    /// The package and the weights as one honest source.
    fn honest(raw: &BTreeMap<String, Vec<u8>>, c: &CheckpointCommitment, nodes: &[u8]) -> MemSource {
        let mut all = raw.clone();
        all.insert(COMMITMENT_FILE.into(), serde_json::to_vec(&c.to_json()).expect("json"));
        all.insert(MERKLE_NODES_FILE.into(), nodes.to_vec());
        MemSource(all)
    }

    /// The nodes file's layout: the magic, the model root, the node count, then the nodes of every file of more than one
    /// group, in the commitment's order, and nothing else. A stated count that is not the derived one is refused by
    /// name, however well the nodes fold.
    #[test]
    fn the_merkle_nodes_file_is_its_magic_its_root_its_count_and_the_nodes() {
        let (_, c, nodes) = package("nodes-layout", 0);
        assert_eq!(&nodes[..8], MERKLE_NODES_MAGIC);
        assert_eq!(nodes[8..40], c.model_root[..]);
        // a: 4 nodes, b: 2, c: 2; config.json and d (exactly one group) have none.
        assert_eq!(nodes[40..48], 8u64.to_le_bytes());
        assert_eq!(nodes.len() as u64, 48 + 32 * (4 + 2 + 2));
        assert_eq!(merkle_nodes_count(&c), Some(8));
        assert_eq!(merkle_nodes_len(&c), Some(nodes.len() as u64));
        let parsed = parse_merkle_nodes(&c, &c.model_root, &nodes).expect("the honest nodes fold");
        assert_eq!(parsed.keys().cloned().collect::<Vec<_>>(), ["a.safetensors", "b.safetensors", "c.safetensors"]);
        // The nodes ARE the file's own: rebuilt from the bytes, they write the same file.
        assert_eq!(merkle_nodes_file(&c, &parsed), Some(nodes.clone()));
        for stated in [7u64, 9, 0, u64::MAX] {
            let mut v = nodes.clone();
            v[40..48].copy_from_slice(&stated.to_le_bytes());
            let err = parse_merkle_nodes(&c, &c.model_root, &v).err().unwrap_or_else(|| panic!("a stated count of {stated} parsed"));
            assert!(err.contains(&format!("header counts {stated} nodes; the commitment derives 8")), "{stated}: {err}");
        }
        // The derived length is checked arithmetic: 2^15 entries of u64::MAX bytes derive 2^59 nodes, whose 32-byte
        // nodes leave u64 (and are far past the bound).
        let huge: Vec<FileEntry> = (0..1u64 << 15)
            .map(|i| FileEntry { name: format!("s{i:05}.safetensors"), bytes: u64::MAX, blake3: blake3::hash(&i.to_le_bytes()) })
            .collect();
        let huge = CheckpointCommitment { model_root: model_root(&huge), files: huge };
        assert_eq!(merkle_nodes_count(&huge), Some(1u64 << 59));
        assert_eq!(merkle_nodes_len(&huge), None, "the length leaves u64");
        let err = checked_node_count(&huge, &huge.model_root).expect_err("past the bound");
        assert!(err.contains("past the 16777216 a referee reads"), "{err}");
    }

    /// **The kept small files**: a kept copy is read no further than its committed length. A reader that
    /// would yield forever is read for at most `want + 1` bytes (it counts, and panics past twice that); a file whose
    /// length on disk is not `want` (a sparse 64 GiB one) is refused before a byte is read; an exact copy reads back.
    #[test]
    fn a_kept_file_is_read_no_further_than_its_committed_length() {
        struct Endless(u64, u64);
        impl Read for Endless {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                self.0 += buf.len() as u64;
                assert!(self.0 <= 2 * self.1 + 2 * 8192, "read {} bytes for a file of {}", self.0, self.1);
                buf.fill(7);
                Ok(buf.len())
            }
        }
        assert_eq!(read_bounded(Endless(0, 1430), 1430), None, "an endless reader: refused after want + 1 bytes");
        assert_eq!(read_bounded(&[7u8; 1430][..], 1430), Some(vec![7u8; 1430]), "exactly want bytes");
        assert_eq!(read_bounded(&[7u8; 1429][..], 1430), None, "one short");
        let dir = temp_dir("kept-read");
        let (big, exact) = (dir.join("big.json"), dir.join("exact.json"));
        fs::File::create(&big).and_then(|f| f.set_len(64 << 30)).expect("a sparse 64 GiB file");
        fs::write(&exact, [5u8; 1430]).expect("an exact copy");
        assert_eq!(read_kept(&big, 1430), None, "a 64 GiB kept copy of a 1430-byte file");
        assert_eq!(read_kept(&exact, 1430), Some(vec![5u8; 1430]));
        assert_eq!(read_kept(&exact, 1431), None, "a length one off");
        fs::remove_dir_all(&dir).expect("remove");
    }

    /// **A named pipe among a source's files, or in the keep directory, is refused, never opened.**
    /// `File::open` on a pipe blocks until a writer appears: a source (untrusted) holding one hung the referee before it
    /// ruled, and the next source was never tried. Each read runs on a thread with a deadline, so a hang fails the test
    /// instead of hanging it.
    #[test]
    fn a_pipe_among_a_sources_files_or_in_the_keep_directory_is_refused_never_opened() {
        let dir = temp_dir("pipes");
        let pipe = dir.join(COMMITMENT_FILE);
        let _ = fs::remove_file(&pipe);
        assert!(std::process::Command::new("mkfifo").arg(&pipe).status().expect("mkfifo runs").success(), "the premise: a pipe");
        let (tx, rx) = std::sync::mpsc::channel();
        let (p, d) = (pipe.clone(), dir.clone());
        std::thread::spawn(move || {
            let src = DirSource(d);
            let _ = tx.send((src.len(COMMITMENT_FILE), src.read(COMMITMENT_FILE, 0, 0), read_kept(&p, 0)));
        });
        let (len, read, kept) = rx.recv_timeout(std::time::Duration::from_secs(30)).expect("HUNG: a read waited on the pipe");
        assert!(len.as_ref().is_err_and(|e| e.contains("not a regular file")), "the source's length of a pipe: {len:?}");
        assert!(read.as_ref().is_err_and(|e| e.contains("not a regular file")), "the source's read of a pipe: {read:?}");
        assert_eq!(kept, None, "a pipe in the keep directory is no kept copy");
        fs::remove_dir_all(&dir).expect("remove");
    }

    /// **A weight file the commitment cannot read is an error, never left out.** A broken link
    /// named as a shard, and a directory named as one, each fail the commitment by name; before, each was skipped and
    /// the model committed without it. A name outside the weight set (a README, a `.git` directory) stays ignored.
    #[test]
    fn a_weight_file_the_commitment_cannot_read_is_an_error_never_left_out() {
        let dir = temp_dir("unreadable");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("dir");
        fs::write(dir.join("config.json"), b"{}").expect("config");
        fs::write(dir.join("model-00001.safetensors"), content(3, 4096)).expect("a shard");
        fs::write(dir.join("README.md"), b"not a weight").expect("a readme");
        fs::create_dir_all(dir.join(".git")).expect("a directory outside the set");
        let control = commit_checkpoint(&dir).expect("the control: a readable checkpoint commits");
        assert_eq!(control.files.len(), 2, "the premise: config.json and the shard, nothing else");
        std::os::unix::fs::symlink(dir.join("gone.bin"), dir.join("model-00002.safetensors")).expect("a broken link");
        let e = commit_checkpoint(&dir).expect_err("a shard that cannot be read");
        assert!(e.to_string().contains("model-00002.safetensors cannot be read"), "by name: {e}");
        fs::remove_file(dir.join("model-00002.safetensors")).expect("remove the link");
        fs::create_dir_all(dir.join("model-00003.safetensors")).expect("a directory named as a shard");
        let e = commit_checkpoint(&dir).expect_err("a shard that is a directory");
        assert!(e.to_string().contains("model-00003.safetensors is not a regular file"), "by name: {e}");
        fs::remove_dir_all(&dir).expect("remove");
    }

    /// A source that records every request it gets, and serves `inner`; for the nodes file it may state another length
    /// (`nodes_len`). It never serves a read over 1 GiB: it records it and refuses, so a seeded run cannot exhaust the
    /// machine.
    struct Recording {
        inner: MemSource,
        nodes_len: Option<u64>,
        asked: std::sync::Arc<Mutex<Vec<(String, u64, u64)>>>,
    }

    impl WeightSource for Recording {
        fn name(&self) -> String {
            "recording".into()
        }
        fn len(&self, file: &str) -> Result<u64, String> {
            self.asked.lock().unwrap().push((format!("len {file}"), 0, 0));
            match (file, self.nodes_len) {
                (MERKLE_NODES_FILE, Some(n)) => Ok(n),
                _ => self.inner.len(file),
            }
        }
        fn read(&self, file: &str, start: u64, len: u64) -> Result<Vec<u8>, String> {
            self.asked.lock().unwrap().push((file.to_string(), start, len));
            if len > 1 << 30 {
                return Err(format!("refused: {len} bytes asked"));
            }
            self.inner.read(file, start, len)
        }
    }

    /// **Nothing a source says sizes a read before it is checked.** The first load compares the
    /// commitment's root with the pinned one and bounds its node count BEFORE it asks for the nodes file, and reads the
    /// nodes file's header (magic, root, count) before a node. Cases, each through `VerifiedFiles::first_load`:
    /// - another model's commitment, self-consistent, with 64 files of `u64::MAX` bytes (2^55 bytes of nodes): refused
    ///   as another model's, the nodes file never asked for (it was: a 32 PiB read, before any root was compared);
    /// - the same commitment PINNED (a referee of a model past the bound): refused by the bound, the nodes file never
    ///   asked for;
    /// - the honest package with its header's count one too many: refused by name after the 48-byte header, no node
    ///   read;
    /// - the header served one byte short: refused by name;
    /// - the honest control: it loads, the nodes file read as its header and then its nodes, and nothing else.
    #[test]
    fn a_source_cannot_size_the_first_read() {
        let (raw, c, nodes) = package("first-read", 0);
        let asked = std::sync::Arc::new(Mutex::new(Vec::new()));
        let source = |inner: MemSource, nodes_len: Option<u64>| {
            asked.lock().unwrap().clear();
            Box::new(Recording { inner, nodes_len, asked: asked.clone() }) as Box<dyn WeightSource>
        };
        let nodes_asks = || asked.lock().unwrap().iter().filter(|(f, _, _)| f.contains(MERKLE_NODES_FILE)).cloned().collect::<Vec<_>>();
        let mut failures = Vec::new();

        let files: Vec<FileEntry> = (0..64u64)
            .map(|i| FileEntry { name: format!("s{i:02}.safetensors"), bytes: u64::MAX, blake3: blake3::hash(&i.to_le_bytes()) })
            .collect();
        let alien = CheckpointCommitment { model_root: model_root(&files), files };
        let mut src = honest(&raw, &c, &nodes);
        src.0.insert(COMMITMENT_FILE.into(), serde_json::to_vec(&alien.to_json()).expect("json"));
        let derived = MERKLE_NODES_HEADER + 32 * merkle_nodes_count(&alien).expect("2^50 nodes");
        for (what, pinned, want) in [
            ("another model's huge commitment", c.model_root, "the commitment belongs to another model"),
            ("a pinned model past the bound", alien.model_root, "past the 16777216 a referee reads"),
        ] {
            match VerifiedFiles::first_load(&pinned, vec![source(src.clone(), Some(derived))]) {
                Ok(_) => failures.push(format!("{what}: loaded")),
                Err(e) if !e.contains(want) => failures.push(format!("{what}: refused for another reason: {e}")),
                Err(_) => {}
            }
            if !nodes_asks().is_empty() {
                failures.push(format!("{what}: the nodes file was asked for before the commitment was checked: {:?}", nodes_asks()));
            }
        }

        let mut v = nodes.clone();
        v[40..48].copy_from_slice(&9u64.to_le_bytes());
        let mut src = honest(&raw, &c, &nodes);
        src.0.insert(MERKLE_NODES_FILE.into(), v);
        match VerifiedFiles::first_load(&c.model_root, vec![source(src, None)]) {
            Ok(_) => failures.push("a wrong count: loaded".into()),
            Err(e) if !e.contains("header counts 9 nodes; the commitment derives 8") => failures.push(format!("a wrong count: {e}")),
            Err(_) => {}
        }
        let reads: Vec<(u64, u64)> = nodes_asks().into_iter().filter(|(f, _, _)| f == MERKLE_NODES_FILE).map(|(_, s, l)| (s, l)).collect();
        if reads != [(0, MERKLE_NODES_HEADER)] {
            failures.push(format!("a wrong count: the nodes file's reads were {reads:?}, owed only its header"));
        }

        let short = Lying { inner: honest(&raw, &c, &nodes), file: MERKLE_NODES_FILE.into(), lie: Lie::Short, other: String::new() };
        match VerifiedFiles::first_load(&c.model_root, vec![Box::new(short)]) {
            Ok(_) => failures.push("a short header: loaded".into()),
            Err(e) if !e.contains("47 header bytes served for 48") => failures.push(format!("a short header: {e}")),
            Err(_) => {}
        }

        match VerifiedFiles::first_load(&c.model_root, vec![source(honest(&raw, &c, &nodes), None)]) {
            Ok(_) => {
                let reads: Vec<(u64, u64)> = nodes_asks().into_iter().filter(|(f, _, _)| f == MERKLE_NODES_FILE).map(|(_, s, l)| (s, l)).collect();
                if reads != [(0, 48), (48, 8 * 32)] {
                    failures.push(format!("the honest control: the nodes file's reads were {reads:?}"));
                }
            }
            Err(e) => failures.push(format!("the honest control: {e}")),
        }
        assert!(failures.is_empty(), "the first read:\n  {}", failures.join("\n  "));
    }

    /// **The groups at the edges**: every read through `VerifiedFiles` equals the raw bytes: the first byte; a range
    /// straddling a group boundary; a whole group, exactly on its boundaries; inside one group; the last byte; inside
    /// the short last group and ending at the file's end; the whole file; an empty range. Small files whole. A range
    /// past the end is refused (a caller's error, not a source's).
    #[test]
    fn verified_reads_equal_the_raw_bytes_at_every_group_edge() {
        let (raw, c, nodes) = package("edges", 0);
        let vf = VerifiedFiles::first_load(&c.model_root, vec![Box::new(honest(&raw, &c, &nodes))]).expect("the first load");
        let mut compared = 0;
        for (name, bytes) in &raw {
            let n = bytes.len() as u64;
            let mut ranges = vec![(0, 1), (n - 1, 1), (0, n), (n / 2, 0)];
            if n > G {
                ranges.extend([(G - 1, 2), (G, G.min(n - G)), (G + 5, 10), (n - 200, 200), ((n - 1) / G * G, n - (n - 1) / G * G)]);
            }
            for (s, l) in ranges.into_iter().filter(|&(s, l)| s + l <= n) {
                assert_eq!(vf.read(name, s, l).expect("a read"), bytes[s as usize..(s + l) as usize], "{name}: {l} bytes at {s}");
                compared += 1;
            }
            assert_eq!(vf.len(name), Ok(n));
            assert!(vf.read(name, n - 1, 2).is_err(), "{name}: a range past the end is refused");
        }
        assert!(compared >= 30, "the premise: {compared} ranges compared");
        assert!(!vf.has("absent.safetensors") && vf.has("a.safetensors"));
    }

    /// **The first load**: the honest package loads; each wrong one is refused by name, and an honest second
    /// source then loads it.
    #[test]
    fn a_first_load_refuses_each_wrong_package_by_name() {
        let (raw, c, nodes) = package("first-load", 0);
        let good = honest(&raw, &c, &nodes);
        let root = c.model_root;
        let first_node = MERKLE_NODES_HEADER as usize;
        let mut other_c = c.clone();
        other_c.files[1].blake3 = blake3::hash(b"another model");
        other_c.model_root = model_root(&other_c.files);
        let mut cases: Vec<(&str, MemSource, &str)> = Vec::new();
        let with = |f: &str, b: Vec<u8>| {
            let mut s = good.clone();
            s.0.insert(f.into(), b);
            s
        };
        let mut v = nodes.clone();
        v[0] ^= 1;
        cases.push(("a wrong magic", with(MERKLE_NODES_FILE, v), "its magic"));
        let mut v = nodes.clone();
        v[8..40].copy_from_slice(&other_c.model_root);
        cases.push(("another model's root in the header", with(MERKLE_NODES_FILE, v), "belongs to another model (its header"));
        cases.push(("another model's commitment", with(COMMITMENT_FILE, serde_json::to_vec(&other_c.to_json()).unwrap()), "the commitment belongs to another model"));
        let mut j = c.to_json();
        j["files"][1]["blake3"] = serde_json::json!(blake3::hash(b"x").to_hex().to_string());
        cases.push(("an altered entry under the old root", with(COMMITMENT_FILE, serde_json::to_vec(&j).unwrap()), "does not fold"));
        let mut v = nodes.clone();
        v[first_node + 32] ^= 1;
        cases.push(("one node altered", with(MERKLE_NODES_FILE, v), "the Merkle nodes of `a.safetensors` do not fold"));
        let mut v = nodes.clone();
        v[first_node..first_node + 4 * 32].rotate_left(32);
        cases.push(("the nodes shifted by one", with(MERKLE_NODES_FILE, v), "do not fold"));
        let mut v = nodes.clone();
        v[40..48].copy_from_slice(&7u64.to_le_bytes());
        cases.push(("a count one too few in the header", with(MERKLE_NODES_FILE, v), "header counts 7 nodes; the commitment derives 8"));
        cases.push(("truncated", with(MERKLE_NODES_FILE, nodes[..nodes.len() - 32].to_vec()), "the commitment derives"));
        let mut v = nodes.clone();
        v.extend_from_slice(&[0; 32]);
        cases.push(("extended", with(MERKLE_NODES_FILE, v), "the commitment derives"));
        let (raw2, c2, nodes2) = package("first-load-other", 1);
        let _ = (raw2, c2);
        let mut v = nodes2.clone();
        v[8..40].copy_from_slice(&root);
        let mut alien = vec![0u8; nodes.len()];
        alien[..v.len().min(nodes.len())].copy_from_slice(&v[..v.len().min(nodes.len())]);
        alien[first_node..].iter_mut().enumerate().for_each(|(i, b)| *b = (i % 253) as u8);
        cases.push(("another model's nodes under this root", with(MERKLE_NODES_FILE, alien), "do not fold"));
        // A WHOLE other model's package, consistent in itself, with only its nodes file's header root forged to the
        // pinned one: its commitment's root is not the pinned root, so it is refused (else another model would load).
        let (raw3, c3, nodes3) = package("first-load-forged", 2);
        let mut forged = nodes3.clone();
        forged[8..40].copy_from_slice(&root);
        cases.push(("another model's whole package under a forged header root", honest(&raw3, &c3, &forged), "the commitment belongs to another model"));
        // EVERY case is checked and every failure reported (a seed must not hide behind an earlier case's wrong reason).
        let mut failures = Vec::new();
        for (what, src, want) in cases {
            match VerifiedFiles::first_load(&root, vec![Box::new(src.clone())]) {
                Ok(_) => failures.push(format!("{what}: loaded")),
                Err(err) if !err.contains(want) => failures.push(format!("{what}: refused for another reason: {err}")),
                Err(_) => {}
            }
            if let Err(e) = VerifiedFiles::first_load(&root, vec![Box::new(src), Box::new(good.clone())]) {
                failures.push(format!("{what}, then an honest source: {e}"));
            }
        }
        assert!(failures.is_empty(), "the first load:\n  {}", failures.join("\n  "));
        let mut other_root = root;
        other_root[0] ^= 1;
        let err = VerifiedFiles::first_load(&other_root, vec![Box::new(good.clone())]).err().expect("another pinned root");
        assert!(err.contains("belongs to another model"), "{err}");
    }

    /// **A lying source, at the loader's level**: it flips a byte (in a full group, in the SECOND group of a read
    /// that straddles two, in the SHORT last group, in a small file), replies short (in the short last group too) or
    /// long, or serves another file's bytes. With an honest
    /// second source every read equals the raw bytes. With none, the read unwinds with `Unavailable`: never a value.
    #[test]
    fn a_lying_source_is_passed_over_and_with_none_left_the_read_is_unavailable() {
        let (raw, c, nodes) = package("lies", 0);
        let good = honest(&raw, &c, &nodes);
        let a_len = raw["a.safetensors"].len() as u64;
        let cases: Vec<(&str, Lie, (u64, u64))> = vec![
            ("a.safetensors", Lie::Flip(G + 7), (G, 100)),
            ("a.safetensors", Lie::Flip(G + 5), (G - 10, 20)),
            ("a.safetensors", Lie::Flip(a_len - 1), (a_len - 50, 50)),
            ("a.safetensors", Lie::Short, (a_len - 50, 50)),
            ("a.safetensors", Lie::Short, (0, 10)),
            ("a.safetensors", Lie::Long, (0, 10)),
            ("a.safetensors", Lie::Other, (0, 10)),
            ("config.json", Lie::Flip(3), (0, 1430)),
            ("d.safetensors", Lie::Flip(G - 1), (G - 4, 4)),
        ];
        for (file, lie, (s, l)) in cases {
            let lying = || Lying { inner: good.clone(), file: file.into(), lie, other: "b.safetensors".into() };
            let want = &raw[file][s as usize..(s + l) as usize];
            let vf = VerifiedFiles::first_load(&c.model_root, vec![Box::new(lying()), Box::new(good.clone())]).expect("the package");
            assert_eq!(vf.read(file, s, l).expect("a read"), want, "{file} {lie:?}: passed over");
            let vf = VerifiedFiles::first_load(&c.model_root, vec![Box::new(lying())]).expect("the package");
            let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| vf.read(file, s, l)));
            let payload = got.err().unwrap_or_else(|| panic!("{file} {lie:?}: a lying source alone was believed"));
            let u = payload.downcast_ref::<Unavailable>().unwrap_or_else(|| panic!("{file} {lie:?}: not Unavailable"));
            assert!(u.0.contains(file), "{file} {lie:?}: {}", u.0);
        }
    }

    /// `spec/commit_vectors.json`, made by an independent reference (`reference/commit_vectors.py`: BLAKE3 from its
    /// specification, the slices in chunk indices from the spec's text): every BLAKE3 hash, file hash and entry, slice
    /// (both its chunks and its chaining values, and it opens), model root and file set agrees.
    #[test]
    fn commit_matches_the_independent_reference() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../spec/commit_vectors.json");
        let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(p).expect("spec/commit_vectors.json")).expect("json");
        let hex = |s: &serde_json::Value| blake3::Hash::from_hex(s.as_str().expect("hex")).expect("64 hex");
        let dir = temp_dir("conformance");
        let mut n = [0usize; 5];
        for r in v["blake3"].as_array().unwrap() {
            let len = r["len"].as_u64().unwrap();
            let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            assert_eq!(blake3::hash(&data), hex(&r["hash"]), "BLAKE3 at length {len}");
            n[0] += 1;
        }
        for r in v["files"].as_array().unwrap() {
            let (len, seed) = (r["len"].as_u64().unwrap(), r["seed"].as_u64().unwrap());
            let path = dir.join(r["name"].as_str().unwrap());
            fs::write(&path, content(seed, len)).expect("write");
            let (hash, bytes) = file_hash(&path).expect("file_hash");
            assert_eq!((hash, bytes), (hex(&r["hash"]), len), "file_hash, length {len}");
            let e = FileEntry { name: r["name"].as_str().unwrap().into(), bytes, blake3: hash };
            assert_eq!(e.root(), *hex(&r["entry"]).as_bytes(), "the file entry, length {len}");
            n[1] += 1;
        }
        for r in v["slices"].as_array().unwrap() {
            let (len, seed) = (r["len"].as_u64().unwrap(), r["seed"].as_u64().unwrap());
            let (start, slice_len) = (r["start"].as_u64().unwrap(), r["slice_len"].as_u64().unwrap());
            let data = content(seed, len);
            let path = dir.join(format!("s{seed}.bin"));
            fs::write(&path, &data).expect("write");
            let want_cvs: Vec<Digest> = r["cvs"].as_array().unwrap().iter().map(|c| *hex(c).as_bytes()).collect();
            let (lo, hi) = (r["chunks_from"].as_u64().unwrap() as usize, r["chunks_to"].as_u64().unwrap() as usize);
            let reference = SliceOpening { start, len: slice_len, chunks: data[lo..hi].to_vec(), cvs: want_cvs };
            let ours = open_slices_with(&path, None, &[(start, slice_len)]).expect("open").remove(0);
            assert_eq!(ours, reference, "the opening, length {len}, range {start}+{slice_len}");
            assert_eq!(
                verify_slice(&entry_of("s", &data), &reference),
                Ok(data[start as usize..(start + slice_len) as usize].to_vec()),
                "the reference's opening verifies, length {len}, range {start}+{slice_len}"
            );
            n[2] += 1;
        }
        for (i, r) in v["dirs"].as_array().unwrap().iter().enumerate() {
            let d = dir.join(format!("ckpt{i}"));
            fs::create_dir_all(&d).expect("ckpt dir");
            for f in r["files"].as_array().unwrap() {
                fs::write(d.join(f["name"].as_str().unwrap()), content(f["seed"].as_u64().unwrap(), f["len"].as_u64().unwrap()))
                    .expect("write");
            }
            let c = commit_checkpoint(&d).expect("commit_checkpoint");
            let names: Vec<&str> = c.files.iter().map(|f| f.name.as_str()).collect();
            let want: Vec<&str> = r["committed"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
            assert_eq!(names, want, "the committed file set, directory {i}");
            assert_eq!(c.model_root, *hex(&r["root"]).as_bytes(), "model_root, directory {i}");
            n[3] += 1;
        }
        for r in v["specs"].as_array().unwrap() {
            let entries: Vec<Digest> = r["files"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| {
                    let data = content(f["seed"].as_u64().unwrap(), f["len"].as_u64().unwrap());
                    rules::file_entry_root(f["name"].as_str().unwrap(), data.len() as u64, blake3::hash(&data).as_bytes())
                })
                .collect();
            assert_eq!(rules::list_root(kanonic_tags::SPEC, &entries), *hex(&r["root"]).as_bytes(), "a spec root");
            n[4] += 1;
        }
        fs::remove_dir_all(&dir).expect("remove the temp dir");
        eprintln!("COMMIT_VECTORS: blake3 {} files {} slices {} dirs {} specs {}", n[0], n[1], n[2], n[3], n[4]);
        assert!(n[0] >= 25 && n[1] >= 15 && n[2] >= 100 && n[3] >= 4 && n[4] >= 3, "short vector file: {n:?}");
    }

    /// A slice opened with cached Merkle nodes at k = 0 … 4 equals the direct one, and the nodes fold to the file's hash,
    /// over lengths on and around group and chunk boundaries.
    #[test]
    fn cached_merkle_node_openings_equal_direct_openings() {
        let dir = temp_dir("merkle-nodes");
        let mut compared = 0usize;
        for (seed, len) in [1u64, 1023, 1024, 1025, 2048, 3 * 1024 + 1, 8 * 1024, 8 * 1024 + 7, 17 * 1024, 31 * 1024 + 512, 64 * 1024 + 3]
            .into_iter()
            .enumerate()
        {
            let data = content(seed as u64, len);
            let path = dir.join(format!("f{seed}.bin"));
            fs::write(&path, &data).expect("write");
            let ranges: Vec<(u64, u64)> = [(0, 1), (len / 2, 1), (len - 1, 1), (0, len), (len / 3, len / 3 + 1), (1000, 2100)]
                .into_iter()
                .filter(|&(s, l)| l > 0 && s + l <= len)
                .collect();
            let direct = open_slices_with(&path, None, &ranges).expect("direct");
            for k in 0..=4 {
                let f = MerkleNodes::build(&path, k).expect("Merkle nodes");
                if let Some(root) = f.root() {
                    assert_eq!(root, blake3::hash(&data), "the nodes at k {k} fold, length {len}");
                }
                assert_eq!(open_slices_with(&path, Some(&f), &ranges).expect("with"), direct, "k {k}, length {len}");
                compared += 1;
            }
            for (o, &(s, l)) in direct.iter().zip(&ranges) {
                assert_eq!(verify_slice(&entry_of("f", &data), o), Ok(data[s as usize..(s + l) as usize].to_vec()));
            }
        }
        fs::remove_dir_all(&dir).expect("remove");
        assert!(compared >= 50);
    }

    /// What does not open is refused: a changed byte, a changed or missing or extra chaining value, a shifted range,
    /// another length or hash in the entry, a short chunk run.
    #[test]
    fn slices_refuse_what_does_not_open() {
        let dir = temp_dir("refuse");
        let data = content(7, 9 * 1024 + 300);
        let path = dir.join("f.bin");
        fs::write(&path, &data).expect("write");
        let e = entry_of("f", &data);
        let o = open_slices_with(&path, None, &[(2000, 3000)]).expect("open").remove(0);
        assert_eq!(verify_slice(&e, &o), Ok(data[2000..5000].to_vec()));
        let mut refused = 0usize;
        let mut expect = |what: &str, o: &SliceOpening, e: &FileEntry, err: &str| {
            assert_eq!(verify_slice(e, o), Err(err), "{what}");
            refused += 1;
        };
        let mut byte = o.clone();
        byte.chunks[17] ^= 1;
        expect("a changed byte", &byte, &e, "SliceOpening");
        let mut cv = o.clone();
        cv.cvs[0][0] ^= 1;
        expect("a changed chaining value", &cv, &e, "SliceOpening");
        let mut fewer = o.clone();
        fewer.cvs.pop();
        expect("a chaining value too few", &fewer, &e, "SliceOpening");
        let mut more = o.clone();
        more.cvs.push([0u8; 32]);
        expect("a chaining value too many", &more, &e, "SliceOpening");
        let mut shifted = o.clone();
        shifted.start += 1024;
        expect("the range moved by a chunk", &shifted, &e, "SliceOpening");
        let mut short = o.clone();
        short.chunks.pop();
        expect("a short chunk run", &short, &e, "SliceRange");
        let reshaped = FileEntry { bytes: 5 * CHUNK, ..e.clone() };
        expect("a length that reshapes the tree around the range", &o, &reshaped, "SliceOpening");
        // A slice binds BYTES AT OFFSETS; the length is the file proof's to bind (it is hashed into the entry). A length
        // that keeps the tree's shape around the range (here any length from 8,193 to 16,384 bytes: the range lies in the
        // left 8,192-byte subtree, the right one is a supplied chaining value) opens the same, true bytes.
        for same_shape in [e.bytes + 1, e.bytes - 1, 16 * CHUNK] {
            let other = FileEntry { bytes: same_shape, ..e.clone() };
            assert_eq!(verify_slice(&other, &o), Ok(data[2000..5000].to_vec()), "length {same_shape}: the same true bytes");
        }
        let other = FileEntry { blake3: blake3::hash(b"other"), ..e.clone() };
        expect("another hash", &o, &other, "SliceOpening");
        let mut outside = o.clone();
        outside.start = e.bytes - 10;
        expect("a range past the end", &outside, &e, "SliceRange");
        fs::remove_dir_all(&dir).expect("remove");
        eprintln!("SLICE_REFUSALS: {refused}");
    }

    /// A file proof opens its entry against the model root, and a changed name, length, hash, index or count does not.
    #[test]
    fn file_proofs_open_against_the_model_root() {
        let files: Vec<FileEntry> = (0..5).map(|i| entry_of(&format!("model-{i}.safetensors"), &content(i, 100 + i))).collect();
        let c = CheckpointCommitment { model_root: model_root(&files), files };
        for i in 0..5 {
            let p = c.file_proof(i).expect("proof");
            assert!(p.verify(&c.model_root), "file {i}");
            let mut name = p.clone();
            name.entry.name.push('x');
            let mut bytes = p.clone();
            bytes.entry.bytes += 1;
            let mut hash = p.clone();
            hash.entry.blake3 = blake3::hash(b"x");
            let mut index = p.clone();
            index.index = (index.index + 1) % 5;
            let mut count = p.clone();
            count.count += 1;
            for (what, bad) in [("name", name), ("length", bytes), ("hash", hash), ("index", index), ("count", count)] {
                assert!(!bad.verify(&c.model_root), "a changed {what}, file {i}");
            }
        }
        assert!(c.file_proof(5).is_none());
    }
}
