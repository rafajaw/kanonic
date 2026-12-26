# The `kanonic` command line

Two binaries over one library (`crates/kanonic-cli`), one subcommand per role:
- **`kanonic`, the release binary: what a user runs.** It has no flag that makes a run lie, and it reads no TESTING
  switch (it names one set as such, and runs as if it were unset).
- **`kanonic-tools`: the machine's own tools and the testers.** `fixture`, `lutgen`, `dump`, `layer` and `stream`, and
  the user commands with the lying flags and the TESTING switches enabled. The same library code, so a lie it posts is
  ruled by the code `kanonic verify` runs.

Each subcommand's own usage, flags and exit codes are in the comment at the top of its file under
`crates/kanonic-cli/src/cmd/`. This page says what is common to them: the exit codes, how arguments are read, which
flags make a run lie on purpose, which flags route or report a run, which environment switches exist, and which files
an operator keeps.

**One exit table for every command** (`kanonic`, `kanonic-tools`, `kanonic-gpu-check`; each uses the rows that apply):

| exit | meaning | nothing was decided? |
|---|---|---|
| 0 | the claim stands against this check: Refuted, no divergence, the tokens match, nothing to dispute, the card qualifies; or the command did its job | no: this is the result |
| 1 | the check finds the claim false: Fraud, a divergence, a token mismatch; the card does not qualify | no: this is the result |
| 2 | **refused**: the call is wrong. Usage; a flag or its value; a combination the command does not take; an input of the job (posts, transcript, token list, start state, accepted starts, expected request) that is missing, unreadable or not acceptable | yes: fix the call |
| 3 | **this machine failed**: the model (its directory, commitment or weights) could not be loaded, fetched or checked; a device (its PTX, test vectors or card) could not be opened or qualified; memory; an output could not be written; evidence could not be built | yes: run it again, elsewhere if need be. For `verify`, COULD NOT RULE |
| 4 | **void** (`verify`, `dispute`): the transcript or the evidence does not count. Never a ruling: the move stays owed | no: the move is still owed |
| 5 | **no valid reveal** (`dispute`): the defender cannot reveal from the operator's data | yes: the request stays open; the claim loses only if the embedder's deadline passes with no valid reveal |
| 6 | **referee defect** (`verify`, `dispute`): an unexpected failure while ruling (an internal assertion, a bug). No legitimate path leads here | yes: hold the dispute and confirm on an independent CPU referee (SECURITY_CONSIDERATIONS.md §5, duty 17) |
| 101 | a panic outside a ruling: a defect, or a failure no row covers | yes |

A process the operating system kills (out of memory) has no exit code of its own: nothing was decided. The machine's
own tools in `kanonic-tools` (`fixture`, `lutgen`, `dump`, `layer`, `stream`) run on their operator's own files: one
of those files that fails (the model, an input, an output) stops them with a panic (101), not with 3.

**No command has a default model, input or output, and none edits a file it reads.** Every command that runs
the machine names it: `--model DIR`, its commitment `--commitment FILE`, and the root you trust `--model-root HEX`
(the commitment's root must equal it, else exit 3). `claim` names its token file, the requester's nonce, its posts'
folder and its length, and every field of the request: the cadence `--state-commit-interval K` and the bound
`--max-output-tokens m`, in the decoding mode the sampler's `--temp τ` and `--top-p p`, and in a decision claim `--temp τ`
and `--state-commit-interval K` (none has a default). A verifier's accepted starts are a file it writes itself (`--accepted-starts FILE`), and
`start-root` only prints a start's line for it.

An integrator should call the library (`kanonic-api`) rather than a binary: an operator's run
(`operator::run_token_claim`), every admission, the game and the verifier are there. If you drive the binary, read
`SECURITY_CONSIDERATIONS.md` §5, duty 14.

| subcommand | binary | role |
|---|---|---|
| `claim` | `kanonic` | the operator: run the machine and publish a claim's posts (a token claim, or a decision claim with `--options`) |
| `challenge` | `kanonic` | the challenger: replay a claim's posts and report the first difference |
| `check-tokens` | `kanonic` | anyone holding the model: check an output's tokens against the machine's own draws |
| `dispute` | `kanonic` | the game played to its end: challenger, defender and referee in one process |
| `verify` | `kanonic` | the third party: rule on a game's transcript, holding one piece of the model |
| `model-root` | `kanonic` | a checkpoint's model root; with `--out` its commitment file, with `--nodes` its Merkle nodes file |
| `start-root` | `kanonic` | a saved state's `HEX POSITION` line, for your `--accepted-starts` file |
| `fixture`, `lutgen`, `dump`, `layer`, `stream` | `kanonic-tools` | the machine's own tools |

`kanonic-tools` runs the user commands too: `kanonic-tools claim --seed-fraud ...` and `kanonic-tools dispute
--force-...` are how the tests make a lying operator and a lying challenger.

`check-tokens` answers one question: are these the tokens the machine draws for this request? It runs the input and
the output once, in chunks of its own (`--chunk`; a claim's trenches and its `K` play no part), and names the first
id that is not the machine's. On a full match, the pass count and the Sites digest (`--sites-digest 1`) agree across
chunk sizes. On a mismatch, the count ends at the pass whose draw differs, while the chunk that holds it was evaluated
whole, so the Sites digest depends on `--chunk`. The rate (passes a second) is a measured time and varies on any run. The output is the ids of the posts present (the reply need not have ended) or a list
(`--output-tokens FILE`). It is not a replay: it reads no root, and what it finds is confirmed, and a game opened,
from `challenge` (`docs/limits.md`).

`stream` runs a model too large for memory one layer per process (`stream embed`, `stream layer`, `stream head`), the
residual stream passed between them in a state file: it is how real layers are run and timed. `--chunk N` runs N
positions a call, as `check-tokens` runs them; the default, 1, is one position a call, as a generation runs. A chunked
`stream layer` needs `--capture 0` (a capture declines every chunked step), and its `GPU` line counts the chunked steps
taken. A split one (`--gpu-shard N`) needs it too: a capture declines the split's layer step, as `--gpu-off layer`
does, and the step it falls back to holds each selected expert whole on the home card. With `--capture 0` the router's
choice is not captured, so `--routing-out` writes no selection. `stream head --temp τ --top-p p` also draws each
position, one draw a call at `--chunk 1` and a chunk's draws in parallel otherwise.

## How arguments are read

Every argument is a `--name value` pair (after the subcommand's positional arguments, where it has any):
- **The argument after a flag is always its value**, whatever it holds. A value that starts with `--` is still a
  value, so a party's text passed as one argument can never become a flag.
- **Refused by name, exit 2, before anything else is done:**
  - a flag the subcommand does not read (in the release binary, the lying flags are such flags);
  - a flag value that does not parse: `kanonic <cmd>: --<name> `<value>` is not <what>`, read before anything loads;
  - anything but the positional arguments of the two tools that take no flag, `fixture <seed> <out-dir>` and
    `lutgen <out-dir>`: another count of arguments, or one that starts with `--` (and a seed that is not a number);
  - a flag given twice (the later copy would silently replace the earlier one);
  - a bare argument where a flag belongs;
  - a flag with no value.
- **A party's files are read only if they are regular files.** A named pipe, a device or a directory where a post, a
  transcript, a kept trench, a snapshot, a start state, the start-root set given to `challenge`, `dispute` or `verify`,
  or a weight source's file belongs is refused by name, never opened (opening a pipe waits for a writer forever). Your
  own inputs are read as given: `claim --tokens`, and the model you name (SECURITY_CONSIDERATIONS.md §1.1).
- **Weights that do not load are this machine's failure, not a crash.** `verify` loads its piece through `kanonic-api`: weights
  outside the load bound, weight files that do not parse, or fetched files that do not match the trusted root are
  "could not rule" (exit 3), never a panic. A `config.json` the loader refuses, in your own model directory or the
  pinned model's own, stops the commands that admit posts (`verify`, `challenge`, `check-tokens`, `dispute`) and
  `start-root` with exit 3 before the model loads (this machine failed). It is a trusted input (SECURITY_CONSIDERATIONS.md §1.1).

## A GPU: `--gpu` and `--gpu-test-vectors`

`claim` (a token claim and a decision claim), `stream layer`, `stream head`, `verify`, `challenge` and `check-tokens` take `--gpu host` (the host device: the machine's
own functions behind the
engine's interface, no card) or `--gpu FILE.ptx` (a CUDA card running the PTX built from `crates/kanonic-gpu/c/`).
- **A card is qualified before it serves.** `--gpu FILE.ptx` goes with `--gpu-test-vectors DIR`, a directory holding
  the nine known-answer sets (`exact`, `af1b`, `norm`, `dense`, `kprep`, `mix`, `moe`, `mla`, `dsa`, each
  `<set>_vectors.bin`). The binary carries their BLAKE3 digests: a missing, short or altered file, a kernel the PTX
  lacks, or one value that differs refuses the card (`docs/limits.md`).
- `claim`, `stream layer`, `stream head`, `challenge` and `check-tokens` stop (exit 2) on `--gpu FILE.ptx` with no
  `--gpu-test-vectors`. They also stop (exit 3) on a card that does not open or qualify: a replay or
  a check that fell back to the CPU would be read, and timed, as the card's. `verify` says why the card did not open
  and rules on the CPU. `--gpu-test-vectors` with `--gpu host`, or with no `--gpu`, is refused (exit 2). `dispute`
  takes no device.
- **The sets are in this tree, under `k3q/gpu-test-vectors/`** (39 MB; one folder a machine): from the repository
  root, `--gpu FILE.ptx --gpu-test-vectors k3q/gpu-test-vectors`. They are test data for a card, not model data: a
  command that opens no card reads none of it. The engine's tests write the same nine files from the machine's own
  functions, under `out/`, and a test holds the folder to the digests in the binary.

## Testing and demonstration flags: a run that lies on purpose

These flags exist for the tests and the demonstrations, in `kanonic-tools` only: the release binary refuses each as an
unknown flag (exit 2). A run that uses one says so first, on stderr, with a line starting `TESTING FLAG`.

| flag | subcommand | what the run does |
|---|---|---|
| `--seed-fraud KIND` | `claim` | publishes a FALSE claim (a forged root, trace, state, token, or a perturbed weight) |
| `--draft-tokens FILE` | `claim` | with `--draft N`, drafts from a `{"ids": [...]}` file's tokens at the next positions instead of by prompt lookup (a test of draft and verify through the binary: the posts are the plain run's) |
| `--prefill 0` | `claim` | reads the prompt pass by pass instead of chunked (a test of the chunked prefill: the posts, kept trenches and snapshots are the same) |
| `--force-trench J` | `dispute` | challenges trench `J` whatever its replay found (a lying challenger) |
| `--force-token P` | `dispute` | challenges the token drawn at pass `P` whatever its replay found |
| `--force-score P` | `dispute` | challenges a decision claim's score whatever its replay found |

Diagnostics that change no output a party relies on: `claim --timing FILE` (the run's timing), `claim --check-every N`
(the incremental state root checked against a full recomputation every `N` positions).

## Run and device flags

Every switch that routes or reports a run is a FLAG of the commands that read it. None changes a value the protocol
commits: the tests check the routed runs byte-identical.

| flag | read by | what it does |
|---|---|---|
| `--threads N` | every command that runs the machine | the worker threads of a parallel load or step |
| `--section-times 1` | every command that runs the machine | print the per-section timing at the end (`TIMING` lines) |
| `--kernel-times 1` | every command with `--gpu` | on a card, time each kernel (`KTIME` lines); it records a pair of events around every launch and reads them back every 8,192 launches, so it slows the run it measures. `stream layer` and `stream head` count the timed calls alone (not the card's qualification, `--preload` or `--warmup`); on a row split, the home card's kernels |
| `--gpu-off LIST` | every command with `--gpu` | kernel families off, comma-separated: `mid` (the MoE middle: its products on the CPU), `kda`, `norm`, `shared`, `katt`, `layer` (the whole-layer step), `mla`, `dsa`, `chunk` (the chunked layer steps: every token through the one-token step; the card's A/B), `k2f` (the AF1 stores in one launch: off, each takes K2M's three; the card's A/B), `k13f` (the router in one launch: off, K13M's three; the card's A/B), `k6p` (the KDA recurrence with several threads a state column: off, K6's thread a column; the card's A/B) |
| `--gpu-fp64 1` | every command with `--gpu` | the opt-in FP64 dense route on a card with FP64 and cuBLAS, for chunks of 512 tokens or more (a prompt's, a replay's); a replay then runs in 2,048-token tiles. Checked against the integer ALU on its first use; its exactness bound (every partial sum below 2^53) checked on every call |
| `--gpu-expert-budget-mb N` | every command with `--gpu` | the device memory the experts may hold |
| `--gpu-shard N` | `claim`, `check-tokens`, `challenge`, `stream layer`, `stream head` (with `--gpu`) | the cards the products are split over by rows (every dense product but the router's, and the routed experts): card 0 (the home card) runs everything else and gathers the exact dots; each card holds only its rows of those matrices, and of the routed experts from a layer's first MoE step; `--gpu host` makes N host devices, a PTX opens cards 0 to N−1, each qualified on `--gpu-test-vectors`; the cards' copies are self-tested first (a copy that does not bring a pattern back refuses the cards: this machine failed); the chunked steps are off; not with `--gpu-devices` or `--gpu-expert-budget-mb`; 1 when absent. The posts are the same bytes at any N |
| `--gpu-w2-placed LIST` | `claim`, `check-tokens`, `challenge`, `stream layer`, `stream head` (with `--gpu-shard N`, N of 2 or more) | every routed expert's w2 placed WHOLE on the cards, its batches run there instead of on the row split (w1 and w3 stay split; no w2 row slice is loaded): expert e's on card e mod N, and a second placement N / 2 cards further for each expert LIST names (comma-separated ids, or `none`); each selected expert's w2 runs on its less loaded placement, its output gathered home; a placed w2 is uploaded at the layer's first MoE step (`--preload` does not place it). The posts are the same bytes |
| `--gpu-devices N` | `claim`, `check-tokens`, `challenge` (with `--gpu`) | the devices the model is spread over, split by layers: each holds a contiguous range of layers, the last also the head; `--gpu host` makes N host devices, a PTX opens cards 0 to N−1, each qualified on `--gpu-test-vectors`; the expert budget is each device's; 1 when absent. The posts are the same bytes at any N |
| `--by-layer DIR` | `challenge`, `dispute` | the replay runs every pass through one layer, then through the next, with one layer's weights in memory at a time, for a machine that does not hold the model. The values between layers are files under `DIR` (a directory that exists; there is no default), each unlinked as soon as it is open, so a run that ends or is killed leaves no data there: at most 10 vectors a token for `challenge` and 94 for `dispute`, by K3.1 Pro's dimensions 0.29 MB and 2.7 MB. Each vector read back is checked against its digest: a damaged one stops the run (exit 3). In memory, beside the layer's weights and by the same dimensions: the digests, 8 KB a token and 4 KB a trench; the layer's own state, on an attention layer with a cache (MLA) 3 KB a token, and the rows derived from it for the attention, at most 2,048 between passes and 4,097 while one runs (0.4 GB); and every layer's start state, 0.5 GB, to which `--start-state` adds 0.07 MB for each token before the claim (8.25 GiB for 131,072), with the file's own bytes beside it while it is read. Every pass the posts cover goes through every layer before the first comparison. In `dispute` the referee loads only the piece its rule reads, and the operator's snapshots are not read. On the CPU: not with `--gpu` or a flag that goes with it. The divergence, the evidence and the ruling are the same |
| `--sites-digest 1` | `check-tokens`, `claim` | print `SITES <hex>`, the BLAKE3 digest of the run's Sites (an A/B: chunked and not, CPU and device) |
| `--draft N` | `claim` | draft and verify: after each drawn token of the reply, up to N tokens proposed by prompt lookup (the tokens that followed the latest earlier occurrence of the context's last 3, 2 or 1 tokens) run as ONE chunk, and kept as far as the machine's own draws agree (the same posts; 0, the default: no drafting) |

## Environment switches

The libraries read no environment variable (a test holds them to it), and no switch routes or reports a run (those
are flags, above). What is left are TESTING switches, which make a run fail on purpose or trace it: `kanonic-tools`
reads them, and the release binary does not. At the start of every run, both binaries name on stderr, on a line
starting `SWITCH`, each `K3Q_*` variable set in the environment: what it does (in the release binary: that it is a
TESTING switch it does not read), that only the tests read it, or that no switch has that name (a typo, or a retired
switch, is a switch that silently did nothing).

| switch | read by | what it does |
|---|---|---|
| `K3Q_GPU_HOST_FAULT_AT` | `kanonic-tools` (the host device) | TESTING: its n-th memory call, and every later one, fails |
| `K3Q_GPU_LIFETIME` | `kanonic-tools`, `kanonic-gpu-check` | TESTING: `1`: one stderr line, `LIFETIME <call> -> <code>`, for each creation and destruction of the CUDA context and the cuBLAS handle (a destruction's code is otherwise dropped) |
| `K3Q_GPU_FP64` | `kanonic-gpu-check` only | `1`: the FP64 route its `--fp64-lifetime` run exercises (the binaries' flag is `--gpu-fp64 1`) |
| `K3Q_VERIFY_COUNTS` | `kanonic-tools` (the verifier) | TESTING: when exactly `1`, one exact stderr marker at each preflight, model load and adjudication (`VERIFY_PREFLIGHT`, `VERIFY_MODEL_LOAD`, `VERIFY_ADJUDICATION`) |

Read only by the tests (setting one changes nothing in the binary): `K3Q_EMU_K13F`, `K3Q_EMU_K2F`, `K3Q_EMU_K6P`,
`K3Q_EMU_THREADS`, `K3Q_EXPERTS`, `K3Q_K31_CKPT`, `K3Q_K31_CONFIG`, `K3Q_K31_FETCH`, `K3Q_K31_HALF`, `K3Q_K31_KEEP`,
`K3Q_K31_PIECE`, `K3Q_K31_TIKTOKEN`, `K3Q_K31_TOKENIZER_CONFIG`, `K3Q_K31_TOKENIZER_VECTORS`, `K3Q_LAYER`, `K3Q_PASSES`,
`K3Q_SHARD_DIR`, `K3Q_SHIM_HOST`; and by the C checker `check_exact.c`, `K3Q_EXACT_ONLY`.

## The operator's files

`kanonic claim` (its run is the library's `operator::run_token_claim`, which writes no file) writes its posts, kept trenches and snapshots atomically (beside each as `<name>.partial`, then
renamed; its `--timing` file and final state are written directly), and refuses a directory that already holds a file
of the kind it writes there: posts an earlier, longer claim left would read as this claim's tail. A directory is the
operator's own, with one writer (SECURITY_CONSIDERATIONS.md §1.1).

```
posts/                     published (--posts)
├── post-0.bin             the request
└── post-1.bin …           one per trench; a decision claim's last post carries the score
operator/                  the operator's own, never published, kept until the dispute window closes
├── trench-1.bin …         --trenches-dir: each trench's digests (token and decision claims alike)
└── snapshot-<t>.bin       --snapshot-every M --snapshots-dir: the whole state every M passes
```

- **A kept trench** holds the position, the layer roots and, per pass, `2L + 1` digests of 32 bytes: 5,984 bytes a pass
  at K3.1 Pro's 93 layers, 6.1 MB a trench at `K = 1,024`, about 6 GB per million positions.
- **A snapshot** is the whole state: K3.1 Pro's KDA state alone is about 450 MB, and the MLA cache grows with the
  position.
- **Both are optional.** `kanonic dispute --operator DIR` answers a reveal from the kept trench when its digests fold
  to the POSTED root; a file that is absent, does not parse, does not fold, or is not a regular file is set aside (the
  run says why), and the trench is replayed from the nearest snapshot or from the request's start.
