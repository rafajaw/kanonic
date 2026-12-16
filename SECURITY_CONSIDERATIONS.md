# Security considerations for integrators

**Read this file in full before you deploy Kanonic in a chain, or in any other system that settles disputes.**

This repository (the core) defines what a claim is and how a dispute is ruled. **It deliberately does not cap the
resources one dispute can demand of a referee. Your system must.**

Without the limits and duties below, an attacker can:
- end a dispute with **no ruling**, by making your referees run out of memory or time;
- tie an honest operator up in disputes it cannot win quickly.

What fails then is not a ruling: it is your deployment's ability to reach one. The choices in §5 are yours, and so are the consequences of not making them.

Read with:
- [`docs/limits.md`](docs/limits.md): the scope and boundaries, and the sizes you plan for;
- [`docs/protocol.md`](docs/protocol.md): the roles and the game;
- the embedder's duties in `crates/kanonic-api/src/lib.rs`.

## 1. What the core enforces, and what it leaves to you

**Enforced by the core:**
- **The request** (spec §8.4): its spec and model roots are yours; its start is the empty state or one you
  authorized; the cadence `K` is from 1 to **1024**; the sampler fields are valid; the input is not empty, holds at
  most 2^24 tokens (the wire's bound), holds no media token and is in the vocabulary. It may hold every other control
  token (duty 16). A decision request (§8.8) also
  has 2 to 8 options, distinct, each in the vocabulary.
- **Each post** (spec §8.5): its index is the next one; its ids are in the vocabulary; their count is what the
  trench's passes draw; nothing follows the stop token (the model config's `eos_token_id`: K3.1's `<|end_of_msg|>`,
  163586, not the tokenizer's `[EOS]`); the reply does not exceed `max_output_tokens`; and nothing is
  accepted after the stream is complete. A decision claim's posts (§8.8): every trench before the last draws nothing,
  and the last carries one probability per option, each at most 65536, summing to 65536 within the roundings.
- **A refusal says only that the request or the post is refused.** The rules above are a CONJUNCTION, not a sequence:
  a request or a post passes exactly when every rule holds, and an implementation may check them in any order. A
  refusal (`Refusal { hint }`) names ONE rule that failed; which one, when several fail, is not specified (spec §8.4,
  §8.5). The library never branches on the hint (the CLI prints it), and nothing in your system may (§5, duty 12).
- **Each move of the game** (spec §8.7):
  - the referee derives each move's exact length and refuses any other before parsing;
  - it derives which inputs a rule reads;
  - every input must authenticate against what the game has already seen;
  - **void comes before any ruling:** every check that can make a move or its evidence void runs before the rule's
    value is compared, so evidence that is void is never ruled on, whatever value it would give. Forged evidence that
    also differs is void, never fraud. This is the only order the protocol fixes: it is between OUTCOMES. Which void
    reason is named (`Invalid`) is a hint, like a refusal's.
- **The machine's domain:** every bound a party's value can reach is a typed refusal, checked before the operation it
  bounds: a rule input outside the residual's 32-bit range (`Invalid::Inputs`, before any arithmetic); a pre-state
  holding a stored key outside the §11 domain, or a convolution window base outside the AF1 range [−47, 17]
  (`Invalid::PreState`, when it is read, before it is authenticated or used); a sampled draw past the 32-bit block
  counter (`Invalid::OutOfDomain`, before the draw). Each is **void**: it changes nothing, and the move stays owed. Void
  is never a ruling, for either side. The machine's internal assertions guard the machine itself: on the published
  checkpoint no party's value reaches one, and one that fires is the referee's failure (§4), never a void.
- **The referee's backend changes no outcome it signals a failure for.** A referee may run its rules on this CPU or on
  a GPU (`Model::set_backend`; `kanonic verify --gpu`):
  - the GPU's answer counts only when it is a ruling;
  - on anything else (a device error, memory the device refused, any other failure of its run, a void), `adjudicate`
    runs the WHOLE rule again on the CPU, from the evidence, and the CPU's answer is the referee's. So a GPU referee
    voids exactly where a CPU referee does;
  - a weight source that fails is not the GPU's failure: the CPU reads the same sources, so the referee could not rule,
    with no rerun (§4, the weights);
  - each rule's GPU run starts from an empty device, so what it needs there never depends on earlier disputes. If a
    free itself fails during that release, the device can keep buffers the backend no longer tracks: the backend is
    then RETIRED (`GpuBackend::is_retired`), refuses every later release, and so every later rule on it runs on the
    CPU. The same holds for a **multi-buffer upload** that fails after some buffers were made: the group owner
    (`FreeOnDrop`) frees them on the unwind, and a free that fails on NORMAL return retires the backend and is
    surfaced (with per-buffer owners, a four-table upload failing at the 2nd/3rd/4th write would leave
    131,072/262,144/393,216 bytes live through a release and a retry; a swallowed free would leave bytes live with the
    backend active). Give the next ruling a fresh backend (`§5 duty 6`). A GPU **mirror's map
    entry** is published only after its writes succeed: a different state into the existing capacity leaves the entry
    invalid (tag 0) until the last write, so a failed write is never answered for the old state; a grow detaches and
    frees the old entry, and a failed replacement free retires; the KDA recurrence state is uploaded through ONE
    owner-guarded path, and `on_device` is published only after the insertion. Give the next ruling a fresh backend
    to use the GPU again;
  - `Model::backend_run` says which path decided;
  - what this does NOT cover: a GPU ruling is accepted as it is, so a device that returns a wrong value WITHOUT an
    error is not detected (§6); and a weight the referee cannot read leaves the ruling altogether (could not rule,
    §4), on either backend.

**NOT enforced by the core. Each of these is yours to decide:**
- **The context**, meaning how many positions a claim may reach:
  - the input may hold up to 2^24 tokens (the wire decoder's bound);
  - `max_output_tokens` is any 64-bit value;
  - an authorized start adds its own position.

  Nothing refuses a position past the model's configured maximum, 1,048,576 for K3.1 Pro.
- **A lower cadence cap** than 1024, if you want one.
- **Deadlines**, bonds, fees, rate limits, and who may submit.
- **Who referees**, on what hardware, and with which copy of the weights.

### 1.1 What is trusted, and by whom

The core defends against what an ADVERSARY in a dispute supplies at dispute time, and only that: a claim's posts, both
parties' moves and evidence, a transcript, and weight bytes fetched from a source the referee does not trust. Each is
checked before it is used; a lie in it ends in a refusal, a void, or a ruling against the liar.

Everything else is trusted by configuration. The core does not check it again, and protecting it is yours:
- **The binary.** Each party runs a build it trusts. Pin its hash (a reproducible build) as you pin the spec root: the
  core cannot check the code that runs it.
- **The model.** The model root you pin makes its checkpoint's values trusted. Admit a model once, checked: its
  config's fixed values and the load checks of spec §11. The load checks are:
  - **the weight exponent bound:** every row and block exponent the weight mappings yield lies in `[−56, 16]`, the
    measured range of the published K3.1 Pro checkpoint (rows `−39 … −10`, blocks `−18 … −3`) with at least 16
    binades of margin on each side. It is checked on every operand a load builds, and on a packed expert when it is
    first decoded;
  - each KDA layer's **q and k convolution tap exponent** in `[−58, −2]` (the L2 input grid `e_min + e_w − 15` then
    stays in `[−120, 0]` for every window base; the v convolution does not feed L2);
  - each KDA layer's decay-input pair (`kda_z9`'s alignment).

  The machine's arithmetic is specified for checkpoints inside these bounds, and spec §11 states its bounds for
  them. It is not claimed total over every bf16 value: an internal assertion that an admitted checkpoint still
  reaches stops the machine on that model, for every party alike (the referee's failure, `Unexpected`, §4). That is a
  property of the model you pinned, not an input a counterparty supplies.
  **Admitting a checkpoint other than the published one requires three admission checks first,** which the load bound
  does not make and the published checkpoint passes: the DSA indexer's key-norm gain and bias keep every key a replay
  computes inside the §11 domain (a key bias of 256 already makes one at `2^21`); the head's logits stay in 64 bits
  through the sampler's scaling at the smallest temperature; and the KDA head's RMSNorm sum of squares stays below
  `2^100` (a head dimension of 128 leaves one bit). Without them a party's in-range value can reach an internal
  assertion on that checkpoint: the referee's failure, never a ruling.
  The loader's per-row bias `i64` is a load-path expect, not a grid a rule reaches. The AttnRes score's division
  (`fx::div_rne_shift`) is exact with a zero numerator and with a negative shift (0 or ±1 where the scaled
  denominator reaches 2^128); a positive shift whose exact score leaves i64 is the spec §11 bound, not a value. If no
  source serves bytes that check against the pinned root, the read is `Unavailable`: the referee **could not rule**
  (never a void, never a ruling; §4).
- **The authorized start roots.** An authorized start's state is never checked again. Authorize only a state you
  computed yourself, by running its prefix from the empty state with the pinned model (`docs/protocol.md`).
  `authorize` refuses a state that fails the model's checks (spec §8.4: layers, rows, widths, keys, window bases, the
  position), but no check of bytes shows that a run reaches a state: a recurrence state or a cache row in range proves
  nothing about its history. The claim binds the start's ROOT, not its preimage: obtaining the state's §8.2 bytes for a
  replay is the deployment's/chain's problem, and a verifier that follows this bullet already has its own copy. A
  party without the bytes cannot replay from that start (no ruling, not a detection).
- **Each party's own machine:** an operator's posts directory, kept trenches and snapshots; a verifier's start-root
  file; the files and arguments a tool is given on its own command line. The tools refuse what they cheaply can (a file
  that is not regular where a party's file belongs, a kept trench that does not fold to its posted root, an output
  directory holding another run's files), and assume one writer per directory and files that do not change underneath
  them. A party that lets others write its directories has handed them its ability to defend in time.

## 2. What one dispute can demand of a referee

A dispute ends at one **rule point**, and the referee runs one K3-Q rule there:
- the embedding;
- one layer's attention half;
- one layer's FFN half;
- the head (a posted token, or a decision's score);
- or the schedule.

**The one rule that grows with the context is the attention half of a DSA layer** (K3.1 Pro's MLA layers with the
lightning indexer; 24 of its 93 layers), at a trench's LAST pass. It is the heaviest in memory:
- the referee replays that layer over up to `K` passes, from the layer's state at the trench's start;
- a pass before the disputed one only appends its cache row and its indexer key (`Model::layer_attn_state`): no rule
  compares its output, so it scores nothing;
- at the disputed pass the indexer scores **every cached position**, once;
- so its time grows with `N`, the context at the trench (one scoring, and the cache the referee reads and checks), plus
  `K` small appends.

**The other rules are bounded independently of the context.** The slowest of them on a CPU is a KDA layer's attention
half at `K = 1024`, which replays up to 1024 passes of its recurrence: on the Zen 4 it took ~24 s, LONGER than the DSA
rule at one million positions (14.6 s, §2.3).

### 2.1 Storage

- **A referee must be able to read any piece of the checkpoint, ~1.56 TB.** The rule point is not known before the
  dispute. It can store the whole checkpoint, or fetch each ruling's piece from sources it does not trust
  (`kanonic verify --weights DIR --model-root HEX`; `kanonic_commit::VerifiedFiles` over your own `WeightSource`s).
- **What a fetching referee keeps:** the model root it pinned, and the model's package in its keep directory
  (`kanonic verify --keep DIR`; without it nothing is kept):
  - the commitment (`commit.json`, at most 1 MiB);
  - the model's Merkle nodes file (`kanonic model-root --nodes`; ~48 MB at K3.1 Pro, 32 bytes per MiB of weights);
  - `config.json` and the index (59.8 MB at K3.1 Pro).

  It fetches them once, from any source. Each is checked against the pinned root at EVERY use, and fetched again when
  absent or wrong: a wrong `config.json` would make the referee compute another model. Every byte of the weights comes
  in the 1 MiB groups that cover it, each hashed and compared with its node (`docs/M3-weight-commitment.md`).
- **The referee loads one piece per ruling** (`load_verifier_model`, `game::Game::needs`). A fetching referee fetches
  that piece, rounded out to 1 MiB groups, plus each shard's header:
  - ONE ROW of the embedding table for the embedding rule: 14,336 bytes, in one 1 MiB group (two for ~1.4% of rows);
  - 2.35 GB for the head (a posted token's rule, a decision's score);
  - 0.48 GB for a DSA layer's attention half;
  - 0.89 GB for a KDA layer's attention half;
  - 1.45 GB for the dense layer 0's FFN;
  - an MoE layer's FFN half: 16.1 GB of expert tensors on disk, of which a pass reads the 16 experts its router picks
    (~0.66 GB). A fetching referee reads those experts during the rule, so its sources must answer inside the window.

  Measured at K3.1 Pro's real shards from a local source (the bytes, not a download time): a KDA attention half
  fetched 1.025× its tensors' bytes, a DSA one 1.044×, the head 1.0014×; an embedding row 3 MiB, or 4 MiB when it
  straddles two groups (its group or groups, and the shard header's group read twice); 16 decoded experts 1.37× (each
  matrix is two reads, its codes and its scales, each rounded out to whole groups). A fetched piece is copied where a
  local one is mapped: the head's load peaked at 5.0 GiB of memory, for 2.2 GiB of tensors.

### 2.2 The evidence a referee receives

Computed sizes at K3.1 Pro's shape (the test `the_move_sizes_at_k31_shape`):
- **An attention rule** reads up to nine vectors for every pass up to the disputed one: **528.5 MB at `K = 1024`**. It
  also reads the layer's state at the trench's start:
  - a KDA layer: 6.6 MB;
  - an MLA layer: its whole cache, 1,672 bytes a cached position, so **1.67 GB at one million positions**.
- **The head:** 516,096 bytes of values.
- **An FFN half:** at most nine vectors of one pass.

**Your transport and your deadlines must carry ~2.2 GB of evidence at `K = 1024` and one million positions.**

### 2.3 Memory and time, measured

Measured with the referee's own `adjudicate`, on real K3.1 Pro layers, by a benchmark harness that is not in this
tree. **A pass before the disputed one scores nothing** (§2), so a DSA rule's time is one scoring of the context plus
`K` small appends, not `K` scorings.
- **The Zen 4 column** is this referee's; each DSA figure is a whole call.
- **The other two columns are upper bounds:** they were measured with a referee that scored every pass (a per-pass
  time × 1024). Scoring only the disputed pass removes work, so their DSA figures bound this referee's from above.

| the rule (at a trench's last pass) | 8-core Zen 4 CPU¹ | 8-core Zen 3 CPU² (upper bound) | GPU³ (upper bound) | RAM⁴ |
|---|---|---|---|---|
| DSA attention, `N` = 8 K, `K` = 1024 | **1.8 s** | not run | ≤ ~3.2 min | ~3 GB |
| DSA attention, `N` = 128 K | **2.0 s** at `K` = 256⁵ | ≤ ~13 min | ≤ ~2 min | ~3.6 GB |
| **DSA attention, `N` = 1 M, `K` = 1024 (the most memory)** | **14.6 s** | ≤ ~2 h⁶ | ≤ ~6.8 min | **~8 GB** |
| KDA attention (any `N`), `K` = 1024 | 23 ms a pass, **~24 s** | 65 ms, ~67 s | 2.9 ms, ~3 s | ~2.5–3 GB |
| an FFN half, one pass | ≤ 0.13 s | not run | ≤ 0.14 s | ~2–2.4 GB |
| the head, one token | ≤ 0.07 s | not run | 0.22 s with its first upload | ~5.1 GB |

¹ An AMD Ryzen 9 8945HS (8 cores, 16 threads) in a virtual machine, 16 threads.
² An AMD Ryzen 7 5700X (8 cores, 16 threads), 16 threads.
³ An NVIDIA RTX 4070 Ti, with the referee's model on the GPU backend (`Model::set_backend` with
`kanonic_gpu::backend::GpuBackend`). The largest device memory any rule used was 2.4 GB. An RTX 4060 has about half its
memory bandwidth and about 40% of its compute. If a GPU's run fails, the CPU then runs
the whole rule (§4): that rule costs the GPU's time up to the failure plus the CPU's column.
⁴ The process's peak during the call: an upper bound on the referee's own (the piece, the evidence, the call's
growth). At 1 M and `K` = 1024 the process peaked at 11.8 GB, of which ~3.7 GB was the harness's own data, so the
referee's share is ~8 GB. Give a referee at least 16 GB.
⁵ At 128 K only `K` = 256 was measured. At 1 M, 768 more passes added 2.8 s (11.8 s at `K` = 256, 14.6 s at 1024).
⁶ An upper bound. On the cases both machines ran with the same referee, the Zen 3 took 2–3.6× the Zen 4's time.
Scaled by that, its 1 M case would be ~0.5–1 min (derived).

**Read the table for what it is:**
- **Each figure is one run on one machine.** Measure your own referees at your own caps.
- **The 128 K and 1 M caches were synthetic:** 128 real positions' rows repeated, with perturbed indexer keys. A real
  context may select, and re-derive, differently.
- **Two 8-core CPUs differed by up to 3.6×.** Do not size a CPU-only referee from a core count.
- **At large `N` the time is the work on the layer's cache:** reading, checking and hashing the pre-state (§2.2), and
  ONE scoring of every cached position at the disputed pass. Both are linear in `N`: double the context and you
  roughly double the worst case. `K` adds about 4 ms a pass on the Zen 4.
- **The slowest CPU rule at `K` = 1024 is KDA's** (~24 s on the Zen 4), not the DSA rule's.

## 3. Who can steer a dispute to the worst case

**Assume the worst case is the case you will get.** Both attackers can force it:
- **A fraudulent operator chooses where its claim is false.** It can place its first false value at a DSA layer's
  attention, at the last pass of a trench, at the largest context you allow (the most memory), or at a KDA layer's
  attention at `K = 1024` (the slowest on a CPU). If it is also the requester (nothing
  stops an operator from requesting its own claims), it chooses `K = 1024` and the longest input and output you admit.
- **A malicious challenger can force it on an HONEST claim.** At every reveal the challenger points at the node it
  says differs. It can point down to any rule point it likes, and submit evidence there. The ruling will be Refuted,
  but your referee pays the worst case and the honest defender pays its reveals, once for every challenge.
- **Repetition:**
  - a refuted challenge is not a verdict on the claim, so challenges can be repeated;
  - a defender that kept nothing re-replays the claim from its start for every dispute (`docs/limits.md`, Sizes and costs).
- **The context is the requester's choice,** within what you admit: the input length, `max_output_tokens`, and the
  start you authorized.

## 4. What happens when a referee lacks what a dispute demands

| what is missing | what the core does | the effect on the dispute |
|---|---|---|
| **memory** | The operating system kills the referee process, or an allocation failure aborts it. An abort is not a panic: it is not caught, and no `Invalid` is returned. | No ruling at all. |
| **the piece** (storage), or **the config** | The referee's model does not hold the rule's piece, or is of another config than the game's: the referee **could not rule** (`RefereeFailure::Unavailable`, `kanonic verify` exits 3). Never a void. | No ruling. Re-run it on a referee that holds the piece. |
| **the weights** (no source serves bytes that check against the model root) | The read fails, in a GPU's run and the CPU's alike, and the referee returns `RefereeFailure::Unavailable`: it **could not rule** (`kanonic verify` exits 3). Never a void: the evidence is not at fault. Never a ruling. | No ruling. Re-run it with other sources. |
| **time** | The ruling is computed after your deadline. | No ruling yet, and never the owing party's silence: a submission received in time keeps its receipt and the time it had left, and is ruled again (duty 5). |
| **a working GPU** (driver error, device memory, another program holding it) | The GPU's run gives no ruling, so `adjudicate` discards it and runs the whole rule again on the CPU, from the evidence. | **The CPU's ruling or void**, exactly a CPU referee's, or the CPU's own failure (could not rule, or a defect: the rows above). It costs the GPU's time up to the failure, plus the CPU's (§2.3). |
| **threads** (the operating system refuses one) | The refused worker's share of the rule runs on the calling thread: the same values, more slowly. | The ruling, later (your window, duty 4). |
| **a working referee** (an internal assertion fires, or another panic, in the referee's run: decoding the submission, sizing it, or the rule on the CPU) | The referee returns `RefereeFailure::Unexpected` (`kanonic verify` exits 6). No legitimate path leads here: it is a defect of the referee's release or of its machine. | No ruling, and no void. Hold the dispute (duty 17). |
| **unwinding** (built with `panic = "abort"`) | `kanonic-dispute` does not compile: the build is refused, because a failure inside a rule's run would halt the process instead of being caught. | No such referee can be built. |

**Every other row ends in no ruling, and no ruling is an escape.**
- **A fraud** whose dispute is never ruled is not convicted by that dispute.
- **An honest operator** held in a dispute that is never ruled is tied up for as long as your rules allow.

Neither outcome is a wrong ruling. Both are failures of the deployment.

**A source of the weights can fail, never lie.** A group that does not hash to its node is passed over for the next
source, and a source that serves only wrong bytes leaves the read unavailable. So whoever serves the weights decides
WHETHER a ruling happens, never what it is (§5, duty 9).

## 5. What you must decide and enforce

1. **Cap the context at admission,** before you accept a request: the start's position + the input's length +
   `max_output_tokens` ≤ your `N_max`. Never set it above the model's 1,048,576.
2. **Cap the cadence if 1024 is too much for your referees.** The core admits 1 to 1024.
3. **Set a minimum referee machine, and measure the worst case on it:** a DSA attention rule at `K_max` and `N_max`
   (the most memory, and the time that grows with the context), AND a KDA attention rule at `K_max` (the slowest on a
   CPU at `K = 1024`, §2.3). Use §2.3 as a guide, not as your measurement. If you allow CPU-only referees, measure the
   slowest CPU you accept.
4. **Set the referee's window above the slower of the two,** with margin. Add the transfer of the evidence (§2.2).
   Set the parties' reveal and challenge windows separately (`docs/protocol.md`). A fetching referee's I/O deadline
   must also hold every source that fails before a healthy one answers (each is tried in turn), and a GPU referee's
   must hold a failed GPU run followed by the CPU's rerun of the whole rule (duty 6).
5. **Never count a referee's failure as a party's silence.** A referee that could not rule, failed (exit 6), crashed,
   ran out of memory or missed its window has not ruled. Keep the submission's exact bytes from its receipt (a digest
   cannot be ruled again), and re-run the ruling elsewhere on them. Do not let it lapse the challenge, and do not let it
   convict the claim: stop the owing party's clock while its move waits on a referee, and a retry never resets the
   move's window (keep the time it had left). `kanonic verify` exits 0
   (Refuted) or 1 (Fraud) for a ruling and 4 for a void; 2 (refused), 3 (could not rule), 6 (a referee defect),
   101 (a panic) and a killed process are no outcome at all (`docs/cli.md`, the exit table).
6. **Size a GPU referee for the CPU's rule too.** The referee chooses its backend: the CPU (its threads,
   `--threads N`), or a GPU (`Model::set_backend` with `kanonic_gpu::backend::GpuBackend`, `kanonic verify --gpu`).
   - Any failure of the GPU's run, except a failing weight source, makes the CPU run the whole rule (§4). So a GPU
     referee needs the CPU referee's RAM (§2.3).
   - Its window must hold a failed GPU run followed by the CPU's.
   - Never catch a ruling's panic yourself and call it a void: the core returns what is void, and its own failures,
     typed.
7. **Isolate each ruling:**
   - run it in its own process, with a memory limit below the machine's, so that an out-of-memory kills the ruling
     and nothing else on the machine;
   - build with `panic = "unwind"`, Rust's default. Unwinding is how the referee's failure is returned instead of
     halting the process, and how a failed GPU run is handed to the CPU. `kanonic-dispute` refuses to compile with
     `panic = "abort"`.
8. **Price the challenge:** a challenger bond, or a fee, that covers your referee's worst-case cost and the defender's
   reveals, forfeited on a Refuted ruling. Limit the concurrent disputes on one claim.
9. **Make the weights available to your referees inside the window, from sources the operator does not control.**
   - A referee stores the whole checkpoint, or fetches each piece (§2.1). Every fetched byte is checked against the
     model root you pinned, so a source can only fail. A STORED checkpoint is not checked at a ruling: check it
     against the pinned root (`kanonic model-root DIR`) when you install it, and protect it. A wrong or corrupted copy
     rules with other weights.
   - But a source can WITHHOLD. An operator that serves the only copy can refuse exactly the bytes of the piece its
     fraud is at, and its claim is never ruled (§4). Keep copies it cannot withdraw: your own, or several independent
     mirrors. Publish the commitment and the Merkle nodes file (`kanonic model-root --nodes`) with the model. A referee
     that has ruled on this model once keeps the package and the small files, so it then needs a source only for the
     weights.
   - Pin the model root you computed yourself (`kanonic model-root`); never take it from a party.
   - **Keep a pin while any dispute it names is open.** A claim names its model root in its request, and a referee
     rules only on the model it pinned: rotating the pin under a pending dispute leaves that dispute with no referee
     that can rule. A referee process holds what it fetched per (weights directory, pinned root, keep directory), so a
     new pin at the same paths is a new load, never the old model.
   - **A referee that could not rule may retry in the same process.** A failed fetch leaves no state behind (the next
     load starts over); a GPU backend whose release failed partway is retired and refuses every later rule (§1), so give
     the retry a fresh backend or the CPU. A retry is a new attempt at the same ruling: count it inside the window.
10. **Make sure someone can challenge at your caps.** A challenger must replay a claim to find its first difference,
    which at a long context is the full model over that context. If no one can afford that at your `N_max`, false
    claims at that length go unchallenged. The core cannot see this. `kanonic check-tokens` is a cheaper first look
    (the output's ids against the machine's draws, in the checker's own chunks), not a replay: it reads no root, so
    it cannot stand in for the replay where a root is relied on, such as a state you authorize as a start.
11. **Authorized starts add positions and are not private.** A start's position counts toward the context. Its state
    is given to every challenger, and an MLA cache can be inverted back to its prompt.
12. **Act on the outcome, never on its reason.** Your chain, your contracts and your referees branch only on:
    - whether a request is admitted, and whether a post is accepted;
    - whether a move is ruled (Fraud or Refuted) or void, or the referee failed (`RefereeFailure`: could not rule, or
      a defect, by its kind).

    Never on a refusal's hint, a void's reason (`Invalid`) or a failure's message. Which failing rule is named is not
    specified when several fail (§1), so two conforming implementations can name different rules for the same input:
    the core and yours, a chain's referee and an off-chain checker. A bond, fee, penalty, deadline or message keyed to
    the hint turns that difference into a disagreement between them.
    - **If you implement these checks yourself** (a referee in another language, a contract), it must admit and refuse
      exactly what the core does. Test the posts against `spec/posts_vectors.json`: the accepted count, a refusal
      exactly where one is owed, completeness and `n`. A refused case's `causes` list EVERY rule that fails there: any
      one of them is an acceptable hint, and none is the expected one. The request's admission (§8.4, §8.8) has no
      refusal vectors: check it rule by rule against the spec, with requests that break two rules at once.
    - The core cannot see your code. Nothing in this repository checks that your system ignores the hint (§6).
13. **Accept a point and a token finish only from the challenger.** Anyone may send a reveal or the evidence: each is
    checked by its content. A point and a token finish are CHOICES, and the game has no notion of a sender: it takes
    any revealed branch or drawing pass. Authenticate them as the challenger's own (its signature, its account). A
    point sent by another party, the claim's operator for one, can steer the descent to a branch its tree got right
    and end an honest challenge Refuted, with the challenger's bond (spec §8.7).
14. **If you drive the `kanonic` binary rather than the library, its arguments and environment are your attack
    surface** (`docs/cli.md`):
    - pass the arguments as an ARRAY, one element per argument, never as one shell string. The binary reads the
      element after a flag as its value whatever it holds, so a party's text in its own element is never a flag;
      split by a shell, a party's text holding a space and `--posts …` becomes one;
    - use a fixed set of flags that you choose; never let a party's value choose a flag or a path;
    - deploy the release binary, `kanonic`, never `kanonic-tools`: the release binary refuses the testing flags
      (`--seed-fraud`, `--force-trench`, `--force-token`, `--force-score`: the run lies on purpose) as unknown flags
      and reads no TESTING switch. Reject any run whose stderr carries a `TESTING FLAG` line;
    - name every input yourself: the model and the root you trust (`--model`, `--commitment`, `--model-root`), and
      every file; no command has a default for them;
    - set the environment yourself: no `K3Q_*` switch you did not choose. Each one set is named on stderr at the start
      of the run.

    The binary refuses a flag it does not read, a flag given twice, a bare argument, and a file that is not a regular
    file. It does not know who called it. Through the library, the `Model`'s seed hooks (public fields of the one build,
    for the tests) are armed by no party's input, and a referee whose model has one armed does not rule
    (`Unavailable`).
15. **Compute the empty state's root once, before serving disputes in parallel** (`kanonic_dispute::request::empty_state_root`,
    one call at startup per model). It hashes the whole empty state (about 450 MB at K3.1 Pro, about 80 ms on one
    core) and is then cached for the process; disputes that open at the same moment before it is cached each compute
    it, with a transient copy each (16 at once take about 7 GB). Never a wrong value: only memory and time.

16. **Requests carry ids, control tokens included.** K3.1 reserves the 256 ids `163584 … 163839` for control tokens;
    16 are named (`kanonic_dispute::request::K31_CONTROL_TOKENS`, with where each comes from in the model's official
    files). The core gives ONE a meaning and refuses one kind:
    - the stop token, `<|end_of_msg|>` (163586, the model config's `eos_token_id`): a reply ends at the first one the
      model draws; in a prompt it ends nothing (the chat template ends every message with it). `[EOS]` (163585) is
      NOT the stop token: a reply never ends at it;
    - the media tokens (163602–163605): refused in a request's input (K3-Q has no image path).

    Every other control token is an ordinary id to the core: the chat template's markup (`<|open|>`, `<|close|>`,
    `<|sep|>`), the tokens no official code uses (`[BOS]`, `[EOS]`, `[start_header_id]`, `[end_header_id]`, `[EOT]`,
    `<osagent_mode>`, `[UNK]`, `[PAD]`), and the 240 unnamed ones. A decision option may be any id of the vocabulary.

    The chat template (the model's own `encoding_k3.py`) writes a conversation as tags of control tokens:
    `<|open|>message role="user"<|sep|>` … `<|close|>message<|sep|><|end_of_msg|>`, and likewise the system and tool
    messages, the assistant's `think` and `response` channels, and its tool calls. A person who can put those tokens
    into your request can end their own message and forge another: a system message, a tool call or a tool result,
    the assistant's reasoning or answer. The protocol still proves the computation on those ids faithfully; what
    breaks is your application's meaning. If your system builds requests from people's text:
    - encode every text a person, a tool or a document wrote as TEXT (`kanonic_tokenizer::Tokenizer::encode_text`), and
      only the template's own markup with control tokens (`encode_with_specials`), segment by segment, as
      `encoding_k3.py` does;
    - never render the template to one string and tokenize that string with control tokens on: a `<|open|>` a user
      typed becomes a real one;
    - gate a token sequence you did not build yourself with `kanonic_dispute::request::get_first_control_token(ids,
      allowed)`, an ALLOWLIST (re-exported by `kanonic-api`): `&[]` for a person's text, `K31_TEMPLATE_TOKENS` for a
      template your own code rendered. Every control token you did not list is caught, the unnamed ones and any a
      later revision names included. A blocklist would pass the one you forgot.

17. **Hold a dispute on a referee defect** (`RefereeFailure::Unexpected`, `kanonic verify` exit 6). It means an
    unexpected failure while ruling: no legitimate path leads there, so it is a defect, never an outcome.
    - At the FIRST 6, hold the dispute: stop both parties' clocks, keep both bonds locked and the claim unsettled.
    - Confirm it on an independent referee: a clean CPU machine, the pinned build, verified inputs, and sources and
      provisioning of its own (a shared bad configuration reproduces too). A failure there that is local is duty 5's
      retry. A reproduced one is a defect: keep the dispute suspended until a release fixes it.
    - Keep the pending submission's exact bytes (duty 5): only they can be ruled again after the repair.
    - After the repair, rule those bytes from the saved state under the original pins, and apply the result once:
      Fraud defeats the claim; Refuted ends this challenge; a void leaves the same move owed, with the time it had left
      and no fresh window.

    Who decides a suspension, and how, is your chain's.

## 6. What this file does not cover

- **Whole disputes.** The measurements above are single rules on real layers. On the full model, a whole dispute has
  been run end to end: a falsified weight, ruled Fraud, and the ruling re-checked from its transcript in 3.8 s with
  1.7 GB (`docs/results.md`).
- **The parties' own costs** (the operator's reveals, the challenger's replay) are in `docs/limits.md` (Sizes and costs). Their
  hardware is not sized here.
- **Slices finer than a group** are not built: a fetching referee reads the whole 1 MiB groups covering the bytes a rule
  reads, each checked against its node (§2.1), not just those bytes. They would lower the numbers in §2.1, not the
  duties in §5. A cheaper DSA scorer on the CPU is not planned.
- **A GPU that computes a wrong value WITHOUT an error is not detected.** A GPU's ruling is accepted as it is. Its
  exactness against the CPU is checked by an opt-in C emulation of its kernels (`cargo test -p kanonic-gpu --test
  exact -- --ignored`, outside `cargo test`), by runs on GPUs (`docs/limits.md`) and, when a card is opened
  (`--gpu <ptx> --gpu-test-vectors DIR`), by a known-answer qualification of that card's loaded module on nine test
  vector sets before it serves (`docs/limits.md`, "a card is qualified before it serves"). None of these runs at each
  ruling. The qualification narrows the risk to arithmetic no record reaches and to a card that turns wrong after it
  opened; it does not remove it. The vector sets are a local input you supply with the binary (§1.1; the source tree
  holds them under `k3q/gpu-test-vectors/`): their manifest is compiled in, so altering them can only leave the card
  unopened, never admit it. The host device (`--gpu host`) runs the
  machine's own functions in place of the kernels, so its tests say nothing about the kernels. The rerun covers every
  GPU run that FAILS, not one that returns a wrong value.
- **A GPU's memory is not reserved before its run.** A failure mid-run costs that run's time; the CPU then decides.
- **Nothing here tests code outside this repository.** Whether a chain's referee, a contract or any other
  implementation acts on a refusal's hint or a void's reason (§5, duty 12) is not checked by anything in this
  repository. Only your own review and tests can establish it.
- **The vectors' `causes` are checked complete only by the Lean conformance, which `cargo test` does not run.** The
  core's tests check that its own hint is AMONG a refused case's `causes`, not that the list names every rule that
  fails. Only `lean/conformance/WireVectors.lean` compares each list with every failing check, each judged on its own
  (Lean's `postRefusals`; run from `lean/` with `lake env lean conformance/WireVectors.lean`, see `lean/README.md`). It
  is not part of `cargo test`, so a vector file that lists too few causes passes every Rust
  test. If you test your implementation's hints against `causes`, run that conformance too, or derive the failing
  rules independently.
