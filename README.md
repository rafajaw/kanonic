<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/kanonic-logo-dark.svg">
  <img src="docs/assets/kanonic-logo.svg" alt="KANONIC" width="560">
</picture>

**Deterministic, verifiable inference for frontier AI models.**<br>
An AI model's answer that anyone can check, and that anyone can prove false to a third party.<br>
First supported model: Kimi K3.1 Pro.

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)
[![Rust 1.100.0](https://img.shields.io/badge/rust-1.100.0-orange?logo=rust)](rust-toolchain.toml)
[![Tests: 450 passing](https://img.shields.io/badge/tests-450%20passing-brightgreen)](docs/results.md)

</div>

## What it is

When a company runs a large AI model for you, you get its answer and its word that the model produced it. **Kanonic
makes that word checkable.** It is an engine and a protocol for deterministic, verifiable inference: the model runs as
an exact integer machine, in which every value sits on a stated grid and every rounding is specified, so two honest
runs produce the same bytes on any hardware.

**The first supported model is Kimi K3.1 Pro** (1.56 TB of weights), run as **K3-Q**, its exact integer machine. Each
supported model is a machine of its own, with its own spec; the protocol's tags name the machine (`kanonic:k3q:…`).

The operator publishes its claim as it streams: the request, then the tokens and one 32-byte fingerprint of the
computation for every few tokens. Anyone can re-run the claim and compare. If it is false, a short game between the
challenger and a defender narrows the disagreement down to a single value, and a **referee recomputes just that one
piece**, holding only that piece of the model.

**Two kinds of claim.** A **decision** scores 2 to 8 options you name (yes or no, approve or reject, A to H) from one
read of the input, and posts each option's probability; no token is generated. An **answer** writes text token by
token, like a chat. Decisions are the claim for on-chain use: one verifiable choice, with the model's weight on each
option ([a decision claim](#a-decision-claim)).

## Why it matters

- **No trust needed, and no full re-run to judge.** A false answer is shown false by recomputing one small piece of
  the model, not the whole inference.
- **A dispute ends in a small, portable proof.** The game's transcript lets a third party re-check the ruling.
- **The same bytes everywhere.** On a CPU, on one GPU or split across several, a claim is the same bytes, so "it came
  out differently on my machine" is never an excuse.

> [!IMPORTANT]
> **Verify a ruling on the 1.56 TB model in 3.8 s with 1.7 GB of memory.** On the whole Kimi K3.1 Pro checkpoint, a
> falsified weight was convicted through the game, and a third party re-checked the ruling from its transcript on a
> CPU ([results](docs/results.md)).

## Highlights

| Highlight | What it means |
|---|---|
| **Fidelity** | ~99% of the time K3-Q picks exactly the word the original model picks, and where they agree it is ~99.8% sure. The rare differences are coin flips the original model itself could land either way. [How we measured fidelity →](docs/fidelity.md) |
| **Decisions** | the model chooses among 2 to 8 options from one read of the input and posts the probability of each; nothing is generated ([spec §8.8](spec/K3Q-SPEC.md#88-the-decision-claim)) |
| **The whole model** | the published checkpoint, byte for byte; a falsified weight convicted through the game on all 93 layers ([results](docs/results.md)) |
| **Small proofs** | a third party re-checks a ruling in seconds, holding one piece of the model ([protocol](docs/protocol.md)) |
| **CPU or GPUs** | the same posts on a CPU, on one GPU, or across several: the model split by layers (`--gpu-devices N`) or its products by rows (`--gpu-shard N`) ([cli](docs/cli.md)) |
| **Proved in Lean** | the foundations, formally: 648 theorems over 65 modules, no `sorry`, no added axiom ([what is proved](#proved-not-just-tested)) |
| **Tested** | 450 tests; conformance vectors from independent reference implementations, read by the Rust machine and by the Lean definitions alike |

> [!NOTE]
> **Integrators** (a chain, or any system that settles disputes): read
> [`SECURITY_CONSIDERATIONS.md`](SECURITY_CONSIDERATIONS.md) **in full** before you deploy. The core does not cap the
> resources one dispute can demand of a referee: the context, the deadlines and the referees' hardware are yours to
> bound.

## Proved, not just tested

The building blocks of K3-Q are defined in Lean 4 straight from the spec, and their laws are proved, every step
checked by Lean's kernel:
- **the arithmetic:** each rounding is round-to-nearest-even where the spec puts it, and each saturating store stays
  in its range;
- **the number formats:** a value has exactly one canonical stored form, and its bytes read back to that value;
- **the model's discrete choices:** the router's experts and the attention's selected positions follow their ranking
  rules (rank order and the size bound; for the attention, ties too), and the sampler's top-p threshold stays within
  its stated bounds;
- **every message's bytes:** a request, a post, a reveal, the evidence and a transcript each have exactly one reading;
- **the commitments:** two equal tree or state roots mean equal committed data, or the proof exhibits the exact pair
  of inputs on which BLAKE3 collides.

14 conformance programs run the same Lean definitions on the spec's vector files, the files the Rust machine is
tested against, so the proofs and the running code answer to the same data. The details, and the trust base (Lean's
kernel, BLAKE3, the tables' data), are in [`lean/README.md`](lean/README.md).

<details>
<summary><b>How a claim and a dispute work</b></summary>

- **The claim.** The operator posts the request, then one post per **trench** of `K` passes (the requester chooses
  `K`): the token ids the trench drew, and one 32-byte root. That root commits, for every pass of the trench, the
  values passed between layers, and the machine's state at the trench's end. The operator cannot wait for the whole
  reply and then choose what to commit.
- **The game.** A false claim differs from the truth at a first committed value. The challenger replays the posts
  and disputes the first trench whose root differs from its own. A defender reveals the digests under the disputed
  node, at most 16 at a time, and the challenger points at the first one that differs: in at most five reveals the
  dispute reaches one value.
- **The ruling.** A referee recomputes that one value with one K3-Q rule: the embedding, one half of one layer, or the
  head. It holds only that rule's weights and derives everything else it needs from the posts.
- **A decision claim** posts the input's trenches and, in its last post, the score. Its trenches are disputed like an
  answer's; its score at its own rule point, where the referee recomputes the head at the claim's last pass and the
  score from it.
- **Anyone may defend:** every answer can be recomputed from the posts and the weights. An answer that does not
  authenticate never rules, and a refuted challenge is not a verdict on the claim. The game's moves, kept in order,
  are its **transcript**: a third party holding the posts and that one rule's weights replays it and reads the same
  ruling.

The normative definition is [`spec/K3Q-SPEC.md`](spec/K3Q-SPEC.md); the roles and the operator's duties are in
[`docs/protocol.md`](docs/protocol.md).

</details>

## Quick start

Requirements: the Rust toolchain pinned in `rust-toolchain.toml` (1.100.0). No model files are needed: the tests run
on a synthetic fixture with K3.1 Pro's architecture at small widths, written to `out/` on first use. Python 3 is needed
only to regenerate the conformance vectors.

```sh
cargo build --release
RUST_TEST_THREADS=1 cargo test --release                         # every suite: about 10–30 minutes, depending on the machine
cargo test --release -p kanonic-cli --test dispute -- --nocapture   # the game through the binary alone
./target/release/kanonic                                         # the release binary's commands
```

Run everything from the repository root.

<details>
<summary><b>Testing notes</b></summary>

- **Give the tests a thread count.** The dispute engine's tests are memory-heavy: on a 16-core machine one test thread
  stayed under 7 GB, while four threads, and the default of one per core, went past 12 GB.
- The CLI's tests run the roles as separate processes of the release binary, `kanonic`:
  - the operator posts a claim (`kanonic claim --posts DIR`);
  - a challenger replays it (`kanonic challenge --posts DIR`), or first checks its tokens alone, in chunks of its own
    (`kanonic check-tokens --posts DIR`);
  - malformed requests and replies are refused by name;
  - seeded false claims are convicted by the game, each at its own value (`kanonic dispute`);
  - a lying challenger is refuted, by a defender that kept nothing;
  - a third party rules on a game's transcript, loading one piece of the model (`kanonic verify`).

  Runs that lie on purpose, and the machine's own tools, go through the second binary, `kanonic-tools`.
- The game is a library: a chain or other embedder drives it through `kanonic-api`, every move as bytes
  (`cargo test --release -p kanonic-dispute --lib play::`). A claim made, disputed and verified through `kanonic-api`
  alone is `cargo test --release -p kanonic-api --test operator`.
- The GPU engine's C kernels are checked against the machine by an opt-in emulation that needs a C compiler:
  `cargo test --release -p kanonic-gpu --test exact -- --ignored`.

</details>

## Running the first model: Kimi K3.1 Pro

The weights are not in this repository. Fetch them from their publisher (revision `d9e99b0`, about 1.56 TB), and
compute the model root you will trust with `kanonic model-root DIR`. A GPU is opened with `--gpu FILE.ptx
--gpu-test-vectors DIR` and qualified on known answers before it serves; `--gpu-devices N` splits the model by layers
across N cards, and `--gpu-shard N` its products by rows ([`docs/cli.md`](docs/cli.md)). The few tests that need one
of the model's files are opt-in: they read it from a path you give and refuse it unless its hash is the pinned one.

**The model's license.** Kimi K3.1 Pro is released by Moonshot AI under its own license: MIT plus conditions for large
commercial deployments. Running it through this code binds you to that license. As read at revision `d9e99b0`:
- a model-as-a-service business with more than $20M revenue in 12 months needs a separate agreement with Moonshot;
- a product with more than 100M monthly active users or $20M monthly revenue must display "Kimi K3.1-Pro".

Read the license itself; this summary is not legal advice.

## A decision claim

A decision names its options as **single token ids**, 2 to 8 of them, in an order the request binds. Each option is a
token the model could write next after the input, so pick the form it would write there: `Yes` and ` Yes` (with a
leading space) are different tokens. In K3.1 Pro's vocabulary `Yes`, `No`, `yes`, `no`, `A` to `H`, `approve`,
`reject`, `true` and `false` are each one token, with or without a leading space, and so are the digits `0` to `9`
without one; ` Approve`, ` Reject` and a digit after a space (` 1`) are two tokens each, so they cannot be options.
To find an id, encode the word with `kanonic-tokenizer` (`Tokenizer::encode_text`): one id back means one token.

The score posts `p_i`, the probability of option `i` **among the options asked** (Q0.16, summing to one within its
roundings), at `--temp τ`; `--temp 0` gives the one-hot choice. It is the model's weight on each option, not a
calibrated probability of the world.

```sh
M="--model K31_DIR --commitment k31.commit --model-root $MODEL_ROOT"   # the machine you trust

# The operator: the input is the first P ids of {"ids": [...]}; the options are "Yes" and "No".
kanonic claim $M --tokens question.json --prompt P --options 14104,4729 --temp 1.0 \
  --state-commit-interval 64 --nonce $NONCE --posts decision/

# A challenger replays the input and the score: NO DIVERGENCE (exit 0), or the post that differs (exit 1).
kanonic challenge $M --posts decision/

# If the score is forged, the game rules Fraud at the score, and anyone re-checks the ruling from its transcript,
# holding only the head of the model.
kanonic dispute $M --posts decision/ --operator decision/ --transcript decision.bin
kanonic verify $M --posts decision/ --transcript decision.bin
```

`cargo test --release -p kanonic-cli --test decision` runs these steps on the synthetic fixture: an honest decision
replays, a forged score is convicted through the game and by its transcript, and a lying challenger
(`kanonic-tools dispute --force-score P`, disputing an honest score) is refuted.

## What's next

- **Speed, first.** Decoding fast enough for interactive chat: each layer run on the card in a few launches with no
  trips to the host, the attention's selection and the expert products kept on the card, the whole model resident
  across several cards, and requests batched for throughput. The outputs stay the same bytes: the arithmetic is
  exact, and every kernel is held to the CPU's results.
- **More supported models**, each a machine of its own with its own spec.
- **`kanonic-chain`**, a separate repository that settles disputes on-chain using this core.

## Docs

| document | what it covers |
|---|---|
| [`SECURITY_CONSIDERATIONS.md`](SECURITY_CONSIDERATIONS.md) | **for integrators, in full:** what you must bound and enforce, and why |
| [`SECURITY.md`](SECURITY.md) | how to report a vulnerability, privately |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | how to contribute, and how releases are versioned |
| [`docs/limits.md`](docs/limits.md) | the scope and boundaries, and the sizes an integrator plans for |
| [`docs/fidelity.md`](docs/fidelity.md) | how close K3-Q is to the model as its publisher serves it |
| [`docs/results.md`](docs/results.md) | what was measured on the real model, and what this tree reproduces |
| [`docs/protocol.md`](docs/protocol.md) | the roles, the posts, the game and the operator's duties |
| [`docs/model.md`](docs/model.md) | the first supported model, Kimi K3.1 Pro, and what K3-Q computes exactly and what it approximates |
| [`docs/cli.md`](docs/cli.md) | the `kanonic` binary: its commands, flags, environment switches and files |
| [`spec/K3Q-SPEC.md`](spec/K3Q-SPEC.md) | the normative definition of K3-Q (the K3.1 Pro machine), the posts, the commitments and the game |

<details>
<summary><b>Repository layout</b></summary>

| path | what |
|---|---|
| `crates/kanonic-machine` | K3-Q: the formats, the products, the layers, the sampler, the state |
| `crates/kanonic-load` | the checkpoint loader: config, safetensors, the weight decode |
| `crates/kanonic-commit` | the checkpoint commitment (a BLAKE3 tree over the stored bytes) |
| `crates/kanonic-lutgen` | generates the nonlinearity tables exactly |
| `crates/kanonic-fixture` | the synthetic fixture |
| `crates/kanonic-tree` | the BLAKE3 Merkle tree and the tree rules |
| `crates/kanonic-tags` | the protocol's domain tags, one registry |
| `crates/kanonic-dispute` | the request, the posts, the state tree, the trace, the layout of a trench's tree, the game, its rules, the parties' moves and the transcript |
| `crates/kanonic-api` | what an embedder calls: the checks, the game and the parties' moves |
| `crates/kanonic-gpu` | the exact GPU engine, on one card or across several (the model split by layers, or its products by rows) |
| `crates/kanonic-cli` | the `kanonic` binary: `claim`, `challenge`, `check-tokens`, `dispute`, `verify`, and the machine's tools |
| `crates/kanonic-tokenizer` | the client's tokenizer for K3.1 Pro: text to ids and back, with no regex engine |
| `spec/` | the spec, the tables and the twelve conformance vector files, all bound by the spec root (the demo input `tokens1000.json` is not) |
| `reference/` | the independent generators of the conformance vectors |
| `k3q/gpu-test-vectors/` | the nine known-answer sets a GPU card is qualified on before it serves (bound by digests compiled into the binary) |
| `lean/` | parts of the spec formalized in Lean 4, with conformance readers for the vectors |

</details>

## Contact

Questions and contact: dm@rafaelwerlang.com. For a security issue, please report it privately: see
[`SECURITY.md`](SECURITY.md).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT), at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this work by you, as
defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
