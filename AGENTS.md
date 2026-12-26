# AGENTS.md: working in this repository

For contributors, human or AI. The README says what this is; `docs/` has the details.

## Build and test

- **The toolchain is pinned** in `rust-toolchain.toml` (stable 1.100.0). Run with `RUSTUP_AUTO_INSTALL=0`, so a missing
  toolchain fails instead of being downloaded.
- **One workspace** at the root, every crate under `crates/`:
  - the reference machine: `kanonic-machine`, `kanonic-load`, `kanonic-commit`, `kanonic-lutgen`, `kanonic-fixture`;
  - the tree rules and the domain tags: `kanonic-tree`, `kanonic-tags`;
  - the dispute engine, `kanonic-dispute`: the request, the posts, the state and trace roots, the layout of a trench's
    tree, the game, its rules, the parties' moves and the transcript;
  - the embedder's facade, `kanonic-api` (what a chain imports);
  - the command line, `kanonic-cli`: the release binary `kanonic` and the tools binary `kanonic-tools`;
  - the client's tokenizer, `kanonic-tokenizer`;
  - the GPU engine, `kanonic-gpu`, with its standalone card checker `kanonic-gpu-check`. Its C checks are opt-in and
    need a C compiler: `cargo test --release -p kanonic-gpu --test exact -- --ignored`. That builds the CUDA shim in
    host mode and links it into seven of the sixteen checks; `K3Q_SHIM_HOST=1` also RUNS those seven through it
    (minutes more). The tree holds the nine test vector sets a card is qualified on under `k3q/gpu-test-vectors/`;
    the engine's tests write the same files under `out/`, never into that folder: a changed set is a commit of the file
    with its digest in `kanonic_gpu::qualify::MANIFEST`.
- **Build:** `cargo build --release --offline` at the root. `--offline` because no build may fetch anything. **Use one
  build directory per checkout** (`CARGO_TARGET_DIR`): cargo decides what is up to date by file times, so a second
  checkout sharing the directory is handed the first one's units, and tests that fix their root at compile time then
  read and write the other checkout's files.
- **Test:** `RUST_TEST_THREADS=1 cargo test --release --offline`, about 10–30 minutes depending on the machine, most of it `kanonic-dispute` and
  `kanonic-cli` (about 7) and `kanonic-gpu` (about 3). The tests are memory-heavy: one thread stayed under 7 GB on a
  16-core machine, while more threads went past 12 GB. On a shared machine, run them inside a memory limit (for
  example `systemd-run --user --scope -p MemoryMax=12G -- …`), one heavy job at a time.
  - The game through the binary: `cargo test --release --offline -p kanonic-cli --test dispute -- --nocapture`.
  - The game's library tests: `cargo test --release --offline -p kanonic-dispute --lib play::`.
- **Opt-in tests (`--ignored`) need files this repository never ships.** They read each from a path you give,
  or from `out/k31-real`. The config and tokenizer tests check the file's pinned hash before use (BLAKE3; Hugging Face's
  own SHA-256 for its LFS files); the layer tests (`K3Q_K31_CKPT`) and those of `out/k31-real` read the files as given:
  - `K3Q_K31_CONFIG` (K3.1 Pro's `config.json`): `k31_pro_config_passes_the_fixed_value_check`;
  - `K3Q_K31_CKPT` (K3.1 Pro's layer-1 shard): `k31_layer1_halves_partition`, `k31_layer1_one_half`;
  - `K3Q_K31_TIKTOKEN`, `K3Q_K31_TOKENIZER_CONFIG` and vectors derived from the model's vocabulary (not shipped):
    `k31_tokenizer_matches_the_official_engine`;
  - `K3Q_K31_TOKENIZER_CONFIG` and `K3Q_K31_CONFIG` (both pinned): `the_control_token_table_is_the_models_own`;
  - `out/k31-real/shards` (K3.1 Pro's shards at hand): `the_real_shards_load_as_the_whole_read_does`; with a stream `kanonic-tools stream`
    kept (`out/k31-real/stream`) and its token file (`out/k31-real/tokens.json`): `the_real_layers_give_the_kept_stream`;
  - `K3Q_K31_FETCH`, `K3Q_K31_PIECE` (K3.1 Pro's shards and a local commitment of them): `k31_one_piece_fetched`.

  The others are timing probes, the GPU engine's C checks, and `skipped_paths_cannot_move_the_claim` (a long fixture
  property).
- **Three binaries** (`docs/cli.md`). `kanonic <command>` (`kanonic` alone lists them): `claim` (the operator),
  `challenge` (the challenger's replay), `check-tokens`, `dispute` (the game played to its end), `verify` (a third party
  ruling on a game's transcript), `model-root` and `start-root`. `kanonic-tools`: the same commands with the testing
  flags, and the machine's own tools (`fixture`, `lutgen`, `dump`, `layer`, `stream`). `kanonic-gpu-check`: a card's
  checks and its load-time qualification, alone.
- **The binaries run from the repository root.** Data paths are relative to it (`spec/luts`, `out/…`); generated data
  lives in `out/`, which is never committed.

## Working rules

- **Ask before downloading or installing anything:** packages, crates, toolchains, archives, models.
- **Double-check every command before running it:** process patterns that match their own shell (never `pgrep -f` or
  `pkill -f`), variables expanded through `systemd-run`, `ssh` or `bash -c`, nested heredocs, blanket replacements.
- **One change per check.** A hole is found on a tree with one change on it.
- **A check never observed failing is not a check.** Seed the defect it guards against, through the production path
  (the binary, not a unit standing in for it), and see it caught. Then restore from a COPY and run an honest control.
- **Model the attacker from BOTH sides, always.** Before building a rule, a message, a format, a resource bound or a
  check, write down two attackers:
  - **a malicious challenger trying to convict an honest claim.** Can any input it supplies end in a Fraud ruling
    against the honest party?
  - **a fraudulent claim trying to escape.** Can it end the dispute with no ruling (void, a panic, a timeout, a
    resource limit, a refused model) or with a Refuted ruling?

  Either one succeeding is a finding, and a ruling for the liar is the worst outcome. Seed the lies.
- **Read code before ranking work on it.** Read logs by their verdict lines; read scripts whole.
- **A claim of absence needs a search for the PROPERTY,** not for one spelling of it.
- **Comments explain the code:** the reason for a rule, an invariant, a bound, a spec section. A change's history
  belongs in its commit message, not in a comment.
- **A function's name starts with a verb**, in every language here (Rust, Python, Lean): `get_first_control_token`,
  `compute_router_q69`, `check_kda_z9_exponents`, `sortByDsaOrder`; a predicate with `is`, `has` or `are`
  (`is_fp64_exact`, `isKeyInDomain`). A theorem is named after the definition it is about (`sortByDsaOrder_perm`).
  An accessor (a method that only returns part of its value's state) keeps a plain name: `root()`, `children()`,
  `replay_tile()`; one whose plain name would read as a command takes `get_` and names what it returns
  (`get_one_shot_fault_slot()`).

## What is never committed here

- Model weights.
- Moonshot's files: configs, tokenizer, code. The opt-in tests read them from this machine; the list above says
  which of them check the pinned hash.
- Private fixtures.
