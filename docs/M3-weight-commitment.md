# The checkpoint commitment

The normative definition is the spec's §3.5, with the tree rules of §8.3. This note says what it is for and how to
reproduce it.

**What it binds.** It binds the stored BYTES of every file the machine reads: `config.json`,
`model.safetensors.index.json` when present, and every `*.safetensors` file of the checkpoint directory, as downloaded
(header and metadata included). No file is parsed to commit it, and any changed byte anywhere changes the root.

**How.** Each file is committed by its plain BLAKE3 hash, its name and its length: `record(FILE, [name, length,
BLAKE3])`. `model_root` is the list of those entries in byte-wise ascending name order. Anyone can reproduce every file
hash with `b3sum`, and the root from the entries. `reference/commit_vectors.py` is an independent implementation;
`kanonic model-root <dir>` is this one.

**What a claim does with it.** The request's start names `model_root`, so a request about other weights has another
root and another sampler seed. Every check and every ruling takes the root its caller trusts, computed once from the
caller's own copy of the weights, and never the root a post or a party supplies.

**Reading part of a file without the checkpoint.** A party that holds `model_root` and nothing of the checkpoint can
verify part of one file:
- it is given one file's entry by its list path, then the bytes it needs (a tensor header, a row) as a BLAKE3
  verified slice against the entry's hash: the covering 1,024-byte chunks and the chaining values of the subtrees
  beside them (`kanonic_commit::open_slices_with`, `verify_slice`);
- the tree's shape comes from the committed length, never from the sender.

These openings are for a party given one file's entry. The game's referee instead fetches whole 1 MiB groups, checked
against the model's Merkle nodes file (below).

**Cached Merkle nodes for slice openings.** `kanonic_commit::MerkleNodes` keeps one level of a file's own BLAKE3 tree:
the Merkle node (chaining value) of every aligned group of 2^k chunks, so an opening reads one group's window instead
of the whole file. The same nodes, built in parallel and folded, are how `kanonic model-root` hashes a file. It carries no trust: it must fold to the
committed hash at every load, and an opening made with it is bit-identical to one made without it.

**The model's Merkle nodes file** (`kanonic model-root --nodes FILE`, published as `merkle-nodes.bin` beside
`commit.json`) lets a referee rule without storing the checkpoint.
- Its bytes: the 8-byte magic `KNNODES1`, the 32-byte model root, the node count (u64 little-endian), then the
  `MerkleNodes` (k = 10: one per aligned 1 MiB group) of every file longer than 1 MiB, in the commitment's order. The
  commitment gives every file and length, so the count and the file's length are derived from it; the stated count is
  checked against the derived one, never believed.
- **The first load** (`kanonic_commit::VerifiedFiles::first_load`) takes the root the referee pinned and its untrusted
  sources. For each source, in this order, and nothing is sized by a source before step 2:
  1. its `commit.json` (at most 1 MiB) folds to its recorded root;
  2. that root is the pinned one, and the commitment derives at most 2^24 nodes (a checkpoint of up to 16 TiB);
  3. its nodes file has exactly the derived length, and its 48-byte header (the magic, the pinned root, the derived
     count) is read and checked before any node;
  4. each file's nodes fold to its committed hash.

  The first source that passes is used.
- **Every read** then fetches the groups covering the range, hashes each as its subtree of the file's tree, and compares
  it with its node. On a mismatch, an error or a reply of the wrong length it tries the next source. A file of one group
  or less is fetched whole and hashed. When no source serves a range that checks, the read unwinds with
  `kanonic_load::files::Unavailable`, which a ruling returns as `RefereeFailure::Unavailable`: the referee could not
  rule (`SECURITY_CONSIDERATIONS.md` §4).
- At K3.1 Pro the file is ~48 MB: 32 bytes per MiB of weights.
- **A referee keeps the package** (`VerifiedFiles::first_load_kept`): `commit.json`, the nodes file, and every committed
  file that is not a weight shard (`config.json`, the index). A kept file is checked like a fetched one at every use,
  and fetched again when it fails; the weights are fetched for every ruling and never kept.
