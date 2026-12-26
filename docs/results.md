# Results

Measured on the first supported model, Kimi K3.1 Pro, and on this tree's synthetic fixture.

- **The whole Kimi K3.1 Pro model, checked:** the published 1.56 TB checkpoint, byte for byte; a falsified weight
  convicted through the dispute game on all 93 layers; the ruling re-checked by a third party in **3.8 s with 1.7 GB**.
- **Fidelity:** **~99% top-1 agreement** with the publisher's own served model (446 of 451 positions), every
  difference a near coin flip for the model itself ([fidelity](fidelity.md)).
- **Byte-identical on CPU and GPU, on one card or several:** a claim's posts are the same bytes on the CPU, on one
  GPU, and split across two GPUs.

Below: what was measured on the real model, then what this tree reproduces with a command.

## Measured on Kimi K3.1 Pro

### The whole model on one GPU

On one NVIDIA H200, with the published checkpoint at revision `d9e99b0` (an earlier version of this code; the machine
and the game are the same):
- **The checkpoint:** all 96 shards (1,562,501,528,748 bytes) equal to the publisher's SHA-256. Its model root
  (`kanonic model-root`) is `69d0f8a691144d8dc7455ae5f847537453909354dc7779dcc1667589338676b0`.
- **A falsified weight, convicted:** the operator's run altered one weight of layer 0's attention (`v_proj`).
  `kanonic dispute` played the game over the whole 93-layer checkpoint, found the first value that differs (layer 0's
  attention output at pass 1) and ruled **Fraud**; the dispute's run, the operator's side included, took 394 s on the
  CPU. **`kanonic verify` re-checked the ruling from the game's transcript in 3.8 s with 1.7 GB of memory** on the CPU,
  and on the GPU with the same ruling.
- **Fidelity:** ~99% top-1 agreement with the publisher's own served model, at 446 of 451 positions of an 8-turn
  conversation ([fidelity](fidelity.md)).
- **The whole model decodes on the card** under an expert budget (`--gpu-expert-budget-mb`): the dense weights stay
  on the card and the routed experts are read as the router selects them.
- **The card:** its qualification passed before it served, six seeded kernel faults were each caught through the
  binary, and the fixture's claims and replays on the card equal the CPU's.

### Several GPUs

`--gpu-devices N` spreads the model over N cards, split by layers: each card holds a contiguous range of layers, the
last one also the head, and a sequence passes through the cards in turn. On two NVIDIA A40 cards, with an earlier
version of this code, on the fixture:
- each card passed its qualification before it served;
- a token claim (also with the heads run as separate calls) and a decision claim posted the CPU's bytes exactly;
- `check-tokens` and `challenge` gave the CPU's verdicts on an honest and on a faked claim;
- each card ran its own layers, and three devices asked of two cards were refused.

### Single real layers

On real layers over 128 positions of real text, with earlier versions of this code:
- **H100 SXM:** every layer run byte-identical to the CPU machine's, at layers 1, 12 and 92, one token a call and in
  chunks of 128; one token a call, about 2.26 / 2.17 / 2.63 ms a token at layers 1 / 12 / 92 (the medians of tokens
  17–128, one run per variant). On the same card, the qualification passed (47,959 buffer readbacks, in 1.9 s) and each
  of eleven seeded kernel faults was refused when the card opened; on the fixture, `kanonic verify --gpu` on four fraud
  cases gave the CPU's rulings and exit codes, and a decision claim and token claims at K = 1 and 4 (the KDA heads
  hashed on the card) posted the CPU's bytes.
- **A100-SXM4-80GB:** layer 1 (KDA) and layer 92 (MLA with the DSA indexer) byte-identical to the CPU machine's
  outputs, their saturation counters equal where compared; one layer preloaded on the device, about 3.8 ms a token at
  layer 1 and 7.8–8.4 ms a token at layer 92 (steady medians from token 16).
- **A100:** layers 1, 12 and 92 byte-identical; a claim posted through the GPU engine byte-identical to the CPU
  machine's; the qualification and the FP64 route's first-use check passed on the card.
- **H100 SXM:** every run byte-identical: 27 layer runs at layers 1, 12 and 92 and the head's logits and draws, and on
  the fixture `kanonic verify --gpu` on four fraud cases (the CPU's rulings and exit codes) and a decision claim's
  posts. One token a call, about 2.37 / 2.24 / 5.20 ms a token at layers 1 / 12 / 92 (the medians of tokens 17–128, one
  run per variant).

## Reproducible from this tree

Every number here comes from a command in this repository, run on the synthetic fixture: K3.1 Pro's architecture at
small widths, with seeded weights, written to `out/` on first use (`kanonic-fixture`).

**The spec root** of this tree is `9379c820d7f47189e855540ccedc49685e084b4742c3788e37dfb701b93d61b8` (`kanonic_machine::spec::spec_hash`; the test
`docs_results_states_this_trees_spec_root` checks this line).

**The test suites** (`RUST_TEST_THREADS=1 cargo test --release`): 454 tests pass, and 34 are ignored by default
(opt-in tests that need a file the model's publisher ships, a C compiler or a GPU, and probes). By crate:
`kanonic-dispute` 116, `kanonic-machine` 115, `kanonic-gpu` 79, `kanonic-cli` 64 (the roles through the binaries,
below), `kanonic-load` 28, `kanonic-commit` 13, `kanonic-fixture` 13, `kanonic-api` 8, `kanonic-tokenizer` 7,
`kanonic-lutgen` 4, `kanonic-tags` 4, `kanonic-tree` 3.

**The roles through the binaries** (`cargo test --release -p kanonic-cli`) run `kanonic` as separate processes, and
`kanonic-tools` where a run lies on purpose or a tool runs:
- the release binary: no lying flag (each refused as unknown), no tool, no TESTING switch (its verifier prints no
  marker, its host device fails at no call, with the switch set); no default model, input or output; every flag value
  that does not parse refused by name before anything loads; no library reads the environment (`--test flags`);
- an honest claim posted trench by trench, and its replay finding nothing (`--test posts`);
- an output's ids checked alone, with no regard for trenches (`--test check_tokens`): the honest ids match as posts
  and as a list, whole and as a prefix, at three chunk sizes; a wrong id is named at the first, a middle and the last
  place and at a chunk's last and first pass, with the honest claim's id as the one the machine draws; lists the
  request cannot have, and a check of nothing, are refused. Right ids under a garbage root are a match for the check
  and a divergence for the replay: the check's limit, held by a test;
- the replay and the token check on the host device, to the CPU's verdicts (`--test check_tokens`): the replay
  brings the device's states back before it hashes one;
- an honest early stop at the stop token, posted and replayed at `K = 1`, 3 and 4 (`--test early_stop`);
- malformed requests and replies refused by name, before any replay: a media token in the input, a truncated reply,
  an empty reply, an id after the reply's end, and an id after the stop token inside one post. The operator's own
  check names each before it exits (`--test requests`);
- the client's check that post 0 is its own request: each of six changed fields named, and two nonces giving two
  different requests (`--test requests`);
- the game played to its end (`--test dispute`):
  - an honest claim: nothing to dispute;
  - false claims a consistent operator commits, each convicted at a rule point of its own kind: a weight of a
    layer's FFN, a hidden state changed between passes, a forged layer root of the end state, a forged
    post-attention digest;
  - a substituted token convicted by the head, with no reveal;
  - a posted root with no tree under it: no valid reveal, so no ruling (the embedder's deadline rules);
  - a lying challenger refuted by a defender holding the operator's snapshots and no digests, and by one holding
    nothing at all;
  - every ruled game's transcript given to `kanonic verify` in another process, which loads one piece of the model
    and reads the same ruling; a transcript one byte short, one byte long, or replayed against other posts rules
    nothing;
  - the same transcripts verified with `--gpu host`: the same ruling; a device that fails at its first, a middle or
    its last memory call, or a GPU that does not open, leaves the rule to the CPU, which rules the same;
  - the same transcripts verified by a referee that keeps no weights (`--weights DIR --model-root HEX`): the same
    ruling from fetched and checked bytes; corrupted weights, or a `config.json` one space longer: could not rule
    (exit 3), never a ruling; the package kept and the shard alone served: the same ruling;
  - a referee whose weight source fails inside the rule: the piece loads, and the routed experts an MoE layer's FFN
    rule reads do not check (only groups that hold nothing but routed experts are corrupted): could not rule (exit 3),
    on the CPU and on `--gpu host` (the CPU does not rerun it); the honest files: the same ruling;
- a claim from an authorized start (a 3-token prefix): admitted under the verifier's set and refused without it, a
  fault convicted by a rule that reads the authorized start's state, and a forced token challenge refuted
  (`--test start_roots`);
- an operator's snapshots: every trench recomputed from every snapshot at or before its start is the kept trench,
  whose root is the post's (`--test snapshots`);
- a decision claim (`--test decision`): posted, and a forged score convicted; the score's game, and its transcript
  verified; the challenger's check of the client's expected request; the operator's authorized start roots; the
  claim's tree disputed, and its prefix disputed before the score is published; the forced targets honoured, and the
  wrong ones refused before any load; a transcript bounded by the size the game derives; an unreadable published post
  reported, never read as the end of the prefix; the same claim on the host device, chunked and not, posting the CPU's
  bytes;
- a prompt read in chunks posts the same claim as one read a token at a time (`--test chunked_prefill`);
- every protocol command refuses a flag it does not read (`--test flags`);
- the four tools run on the fixture (`--test tools`).

**A referee from fetched weights** (`cargo test --release -p kanonic-dispute --test fetched_weights`): every piece a
referee loads (each layer's attention half and FFN half, and the globals) through fetched and checked bytes equals the
piece from the directory; an embedding row alone equals that row of the table (the first and the last row, one inside
a 1 MiB group, one straddling a group boundary), and the head's load holds no embedding; a lie inside a packed expert
is passed over when an honest source follows, and leaves the read unavailable when none does; a kept package is
reused, and the sources then serve only the weights; a bad kept file is never believed; a keep directory that cannot
be written, or a lying source, keeps nothing wrong.

**The game's library tests** (`cargo test --release -p kanonic-dispute --lib`), on the fixture:
- an honest claim is never convicted: a false challenge at every rule point of every trench and at every drawn
  token is refuted, at `K = 1`, 3, 4 and 1000, from the empty start and from an authorized one;
- false claims convicted by the library's own play, each at its own rule point: forged values at the first and the
  last pass of the first, a middle and the last trench, at the first and the last layer, and in the end state;
  hidden-state faults; substituted tokens; the token finish; and a stream whose reply has not ended;
- every seed kind the machine keeps a hook for, convicted in a trench of passes that consume input tokens:
  - the MoE router's selection;
  - the DSA indexer's attention set, pick, score and threshold;
  - an activation store at two KDA projections, a KDA key dot and a stale convolution-window read;
  - an MXFP4 alignment in an expert and the dense FFN;
  - an MLA cache row and a DSA key changed at a trench's end;
- refused and void moves change nothing; no string of another length is read (45 of them), and every single-bit flip
  over honest moves is void (1,480 flips);
- a defender needs only what it kept: its digests, or a state to recompute them from;
- a game's transcript replays to the game's own ruling under a referee holding only the piece it names, and to
  nothing when a byte is missing, added or changed;
- the rules alone: every honest rule point refuted, each rule's own fault convicted, void evidence never ruling, and
  a referee holding one half of one layer;
- the layout: its roots against the posts', every reveal recomputing its node, its checker at the fixture's shapes
  and at K3.1 Pro's (383,163 nodes at `K = 1024` and 93 layers, at most 16 branches a node), and the independent
  vectors;
- a trench's digests kept once: each is the recomputed one and the reference's, and every path read from them is the
  recomputed path. At K3.1 Pro's shape, on synthetic digests, keeping the trench combines its 191,581 inner nodes
  once and the largest evidence's 9,216 paths are then read with no further hashing; without it the same paths
  combine 194,505,632 nodes (a count of work, not a time).

**Claim, dispute and verify through `kanonic-api` alone** (`--test operator`): an honest claim and a false one (a forged
mid digest kept as committed) made by the library's operator, admitted, the false one convicted at that layer by a
referee holding the layer alone, its transcript verified, the honest one refuted; the test names no crate but the API.

**The decode's fast paths, each with the same outputs** (`cargo test --release -p kanonic-gpu`, `-p kanonic-api`, and
the C harness): a batch's expert products in ONE launch (K3PDAM: the harness against the machine's dots, with a decoy
item; a qualification pin); an MLA pass's products grouped by their input, and those it stores to AF1 stored where
they are computed (the posts and Sites of the one-by-one path; each stored product against the machine's store of the
raw product, values and Sites); the trace hashed on a worker thread (the in-step hashing's posts); and a drafted claim (an oracle,
a spoiled oracle and noise as drafters: the plain claim's posts, kept trenches, snapshots, reply and Sites; through the
binaries, `claim --draft 4` by prompt lookup and the tools binary's replay of a plain run's tokens, spoiled or not).

**Through the embedder's facade** (`cargo test --release -p kanonic-api`): the posts admitted, a faulted claim's game
ruled by a model loaded from the game's own answer (one half of one layer), its transcript replayed to the same
ruling, and an honest claim defended by replay alone.

**The GPU engine on a host device** (`kanonic claim --gpu host`): a Rust host device that calls the machine's CPU
functions for the heavy products gives posts and kept digests byte-identical to the CPU machine's, on the fixture
(`--test start_roots`), and so do 2, 3 and 8 host devices splitting the model by layers (`--gpu-devices N`) or its
products by rows (`--gpu-shard N`, and on 3 with each expert's w2 placed whole, `--gpu-w2-placed`;
`--test check_tokens`). The engine's C kernels are exercised separately by the opt-in emulation tests.

**The qualification a card passes before it serves** (`kanonic_gpu::qualify`; `docs/limits.md`), on this tree, has run on
the host device: the nine vector sets the machine writes are the compiled manifest's, and so are the nine files the tree
holds (`k3q/gpu-test-vectors/`); all nine run through the device's methods with 26,588 buffer readbacks compared, the 50
kernel counts a host device can reach are the pinned ones (a card's 52 include the two batched dense kernels; every
multi-block AF1 store is checked as K2M's three launches, as K2F's one and in K2FR's rows form, the router as K13M and
as K13F, the expert dot's two-plane form against K3A, the experts routed from the router's ids on the device, the MLA
cache's stores and the cache row's against the machine's, the MLA gate against the machine's, the KDA recurrence as K6
and as K6P against the machine's, the state tree's leaves (BLAKE3) against the tree's), and an admitted device holds no
buffer of it (its buffers peak at 13.8 MB). That checks the corpus, the runner and the open path, not a kernel. On
cards, earlier versions of it passed on an H100 NVL (53 pins, K1M qualified at 2 to 15 activations: 48,421 buffer
readbacks, in 1.4 s), an H100 SXM (47,959, in 1.9 s), two NVIDIA A40s and an H200.

**The conformance vectors** (`spec/*_vectors.*`) are generated by independent references in `reference/` (Python,
exact integers, written from the spec's text) and read by the machine's tests. What they pin is listed in spec §13.
`sh reference/check.sh` regenerates every file and compares it byte for byte with the one in `spec/`, and runs the
table and BLAKE3 checks (14 references, 0 failed on this tree).
The BLAKE3 driver is checked against the BLAKE3 team's official test vectors (a pinned file); the Python reference's
BLAKE3 copies share the tree's own code, so the anchor is the vectors, not a second implementation.
