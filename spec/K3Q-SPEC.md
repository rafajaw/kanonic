# K3-Q: a bit-exact integer reference machine for Kimi K3.1 Pro

K3-Q defines one function, exactly. Two implementations that follow this document produce identical bytes for every
output it names, on every input. It is the machine a claim of inference is made against: an operator states that
running K3-Q on committed weights, a committed prompt and a public seed produced a token sequence, and anyone can
check that statement or prove it false.

This document is normative. The hash of its text, the nonlinearity tables (§5) and the conformance vectors (§13) is
compiled into every implementation and absorbed into every claim (§8.6), so a claim made under another version of
this document does not verify.

Each section names the code that implements it (`crate::module::function`) and the conformance vectors that pin it.
Where the two disagree, this document is wrong or the code is wrong; neither wins by default, and the disagreement is
a defect.

---

## 0. Scope and notation

**The function.** K3-Q maps `(W, request) → (T, S_0 … S_n)`:

- `W`, the model's checkpoint bytes, bound by the model root (§3.5);
- the request (§7.1): the input token ids, the sampling parameters (temperature, top-p), the length bound
  `max_output_tokens`, the client's nonce and the state cadence; the sampling seed is derived from it (§7.2);
- `T`, the generated token ids, and `S_t`, the machine state after each pass, which the claim commits to (§8).

Every operation is an operation on integers. There is no floating-point arithmetic anywhere in the function. The
nonlinearity tables (§5) and the per-head decay constants (§3.4) are computed once, exactly, from published bytes,
by integer fixed-point arithmetic; they are data, not computation.

**Out of scope.** The vision tower and every media path: a prompt holding a media token is refused (§7.4).
Speculative decoding: decoding is one token at a time. The chunkwise form of the KDA recurrence, which is not
bit-identical to the step form and so is not K3-Q.

**Notation.**
- All values are two's-complement integers. A value `v` "on grid `g`" represents the real number `v · 2^g`.
- `RNE(r)` rounds a real `r` to the nearest integer, ties to even. It is the only rounding mode.
- `⌈log2 m⌉` for an integer `m > 0` is the smallest `k` with `2^k ≥ m`.
- "Exact" means the computation is carried in integers wide enough that no bit is lost; §11 gives the bounds that
  make each width sufficient.

## 1. The model

The machine is parameterized by the checkpoint's `config.json` (its `text_config`; a container config nests it
there), which the model root binds (§3.5). Implemented in `kanonic_load::config::K3Config::from_file`; the model
refuses a config it does not implement (`kanonic_machine::model::Model::new`) rather than run different numerics.

**Layers.** `num_hidden_layers` layers, each either **KDA** (linear attention) or **MLA** (latent attention):
`linear_attn_config.full_attn_layers` lists the MLA layers ONE-BASED, and `kda_layers` (one-based) the KDA layers, or
the complement when absent. A layer listed in both or neither is refused. A layer is **MoE** iff
`l ≥ first_k_dense_replace` and `l mod moe_layer_freq = 0` (0-based); the others have the dense FFN.

**The DSA indexer** (`dsa_config`, present on K3.1): `dsa_layers` (one-based) must equal the MLA layers exactly, and
the config is refused unless `index_rope_dim = 0`, `index_k_norm_type = "layernorm"`, `index_topk_freq = 1` (every
DSA layer selects its own top-k), `index_head_dim` is a power of two, and `index_topk > 0`. `index_num_heads`,
`index_head_dim` and `index_topk` are read.

**Read and used.** `hidden_size`, `vocab_size`, `num_attention_heads`, `q_lora_rank`, `kv_lora_rank`,
`qk_nope_head_dim`, `qk_rope_head_dim`, `v_head_dim` (MLA); `linear_attn_config.{num_heads, head_dim}` (KDA); `num_experts`, `num_experts_per_token`, `num_shared_experts`, `moe_intermediate_size`,
`intermediate_size`, `routed_expert_hidden_size` (the latent width), `latent_moe_use_norm` (default false),
`moe_renormalize`; `attn_res_block_size`; `eos_token_id` (the stop token, §7.3). `moe_layer_freq` and
`attn_res_block_size` are divisors: a config with either 0 is refused by name.

**Not read.** `max_position_embeddings` (1,048,576 on K3.1 Pro). K3-Q has no positional encoding: no key or query is
rotated (§6.5), and a pass sees its position only as the length and the order of the MLA caches. The state's position
counter (§8.1) is committed and is never an operand. On a config with the DSA indexer every sum over the context has
at most `index_topk` terms (§6.5), so no bound of §11 grows with the position. The machine therefore computes a pass
at position 2,000,000 by the same function as a pass at position 2; what a model's output is worth beyond the context
it was trained for is not a property of the machine.

**Refused unless exact.**
- `linear_attn_config.gate_lower_bound`, when present, must be exactly `−5.0`. It selects the lower-bound sigmoid
  decay gate (§6.4); absent, the softplus gate. There is no default: an absent bound is a different formula.
- `linear_attn_config.use_full_rank_gate` must be true.
- `linear_attn_config.short_conv_kernel_size` must be 4: the KDA short convolution has four taps (§6.4, §8.1's three
  windows plus the pass's own row).

**Fixed by the machine, refused otherwise** (`kanonic_machine::model::check_fixed_config`, called first by
`Model::new`). The machine computes one value of each. A config naming another value describes a different function,
so it is refused by name. Absent means the model code's own default:

| field | required value | when absent |
|---|---|---|
| `rms_norm_eps` | `10^−5` (§6.2; the KDA L2 norm's ε, `10^−6`, is not a config value) | refused (missing field) |
| `activation_situ_beta`, `activation_situ_linear_beta` | 4 and 25, the betas of `L_tanh4` and `L_tanh25` (§5) | refused (missing field) |
| `hidden_act` | `"situ"` | refused: the model code's default is `"silu"` |
| `moe_router_activation_func` | `"sigmoid"` | accepted (the default is `"sigmoid"`) |
| `topk_method` | `"noaux_tc"`: the selection adds the correction bias, the weights do not (§6.6) | accepted (the default) |
| `use_grouped_topk`, `num_expert_group`, `topk_group` | ungrouped, or grouped with one group of which one is kept | accepted (the default is grouped, 1, 1) |
| `routed_scaling_factor` | 1.0 | accepted (the default) |
| `tie_word_embeddings` | false: `lm_head` is its own tensor | accepted |
| `mla_use_nope` | true: no part of an MLA query or key is rotated (§6.5) | refused: the model code's default is false |
| `mla_use_output_gate` | true: the MLA output is gated (§6.5, step 8) | refused: the model code's default is false |
| `rope_theta`, `rope_scaling` | absent: the MLA has no rotation to parameterize | accepted (refused when present and not null) |

**K3.1 Pro's values** (from its `config.json` at revision `d9e99b0`, BLAKE3 `e4160f5e…`; checked value by value by
the opt-in test `k31_pro_config_passes_the_fixed_value_check`): 93 layers, of which 24 MLA with DSA and 69 KDA; hidden size 7168;
vocabulary 163840; KDA 96 heads × 128; MLA 96 heads, `q_lora` 1536, `kv_lora` 512, `qk_nope` 128, `qk_rope` 64, `v`
128; DSA on all 24 MLA layers with 32 index heads × 128 and top-k 2048; layer 0 dense (FFN width 33792), layers
1–92 MoE with 896 routed experts, top-16, 2 shared experts, latent width 3584, expert width 3072; AttnRes block size
12; stop token 163586 (`<|end_of_msg|>`). `dsa_config.index_skip_topk_offset` is read and has no effect when
`index_topk_freq = 1`.

## 2. Integer primitives

Implemented in `kanonic_machine::fx`; pinned by the unit tests in that module and, transitively, by every vector file.

- **`rshr(x, s) = RNE(x / 2^s)`.** Right shift with round-half-even on the shifted-out bits, defined on the real
  quotient for both signs: `rshr(−3, 1) = −2`, `rshr(−1, 1) = 0`. `rshr(x, 0) = x`. No rounding anywhere in K3-Q
  uses an arithmetic shift's floor semantics.
- **`regrid(x, from, to)`** moves an exact value from grid `from` to grid `to`: an exact left shift when `from ≥ to`,
  `rshr` by `to − from` otherwise.
- **`sat_w(x)`** clamps to `[−2^(w−1), 2^(w−1) − 1]`. Every saturating store is a named site (§10) and is counted,
  never silent; a site listed as FORBIDDEN must not fire on honest data.
- **`divRNE(n, d, k) = RNE(n · 2^k / d)`** for `d > 0`, computed exactly (the floor quotient and its canonical
  remainder, then the half-even decision). Its result must fit 64 bits; a larger result is a violated bound (§11),
  not a value.
- **`isqrt(v) = ⌊√v⌋`**, exact, with the witness property `r² ≤ v < (r + 1)²`.
- **`mulh(x, m, s) = RNE(x · m / 2^s)`**: the product exact, then `rshr`. Every grid change by a non-power-of-two
  factor is a `mulh`; a power-of-two change is a `regrid`.

## 2.5 The two activation formats

### KF19: a 16-bit mantissa with a 3-bit exponent

A KF19 value on base `b` is `m · 2^(x + b)` with a mantissa `|m| < 2^15` and an exponent `x ∈ 0..=7`. It is carried as
the **wide integer** `w = m · 2^x` on grid `b`, so `|w| < 2^22`.

- **Canonical.** `x` is the SMALLEST exponent at which the mantissa fits: for `x > 0`, `2^14 ≤ |m| < 2^15`.
  Equivalently `x = max(0, bitlen|w| − 15)` and `w` is a multiple of `2^x` (`kanonic_machine::ops::kf19_split`).
- **Encoding an exact value** `v` (on any grid) onto base `b`: for `x = 0, 1, …, 7` in order, round the EXACT value to
  grid `b + x` (`regrid`, or `divRNE` for a rational value), and take the first `x` whose result fits 15 magnitude
  bits. The result is `round · 2^x`. If no exponent fits, the value saturates to the rail `±(2^15 − 1) · 2^7`, which
  is a counted site. Each candidate rounds the exact value, never a previous rounding, so a value that rounds up to
  `2^15` at `x = 0` moves to `x = 1` instead of overflowing (`kf19_encode_i128`, `kf19_encode_div`).
- **Scaling by a Q1.15 factor** (the σ gates): the exact product `w · g` on grid `b − 15`, re-encoded onto base `b`
  (`kf19_scale_q115`). It is not one rounding to the base: a rounded product is not canonical in general.
- **Bytes** (`kf19_serialize_into`, `kf19_parse`): for a vector of `n` values, the `n` mantissas as i16
  little-endian, then the `n` exponents packed 3 bits each, least-significant bit first in value order, the last byte
  zero-padded: `2n + ⌈3n/8⌉` bytes (0 for an empty vector). A parser rejects a short buffer, a nonzero pad bit, and a
  non-canonical pair: a mantissa of `−2^15` at any `x` (it fails `|m| < 2^15`), or `x > 0` with `|m| < 2^14`. So the
  bytes of a commitment have exactly one reading (`spec/state_vectors.json` pins every case).
- **The fixed base** `b = −13` holds the RMSNorm outputs (§6.2) and the attention caches (§6.5).

Pinned by `spec/kf19_vectors.txt` (generated by `reference/kf19_vectors.py`).

### AF1: a KF19 vector with a floating base

An AF1 vector is one exponent per (tensor, token) and its values, used for the hidden stream and every non-expert
activation. From the exact values `v_j` on grid `g` (`kanonic_machine::ops::af1_store_i128`):

- `amax = max_j |v_j|`. An all-zero vector has `e = −40` and base `−47`, with every value 0.
- `e = clamp(⌈log2 amax⌉ + g − 14, −40, 24)`, so `|v / 2^e| ≤ 2^14` whenever the clamp does not bind.
- The **base** is `b = e − 7`, and every value is the KF19 encoding of `v_j` onto `b`. Where the clamp does not bind,
  `|v / 2^b| ≤ 2^21` and the exponent `x = 7` always fits. Where `e ≤ 24` binds, a value may pass `2^21` at the base
  and still fit (one dot `3` on grid 37 is stored as 3,145,728 at base 17, unsaturated), or saturate to the rail
  `±(2^15 − 1) · 2^7` (a counted site, §10). Every AF1 value is below `2^22` at its base.
- A consumer multiplies by `2^b`: the base, not `e`, is the vector's grid.

## 3. Weights: checkpoint bytes to integer operands

The machine starts from the checkpoint's stored bytes and maps them to integer operands by the exact rules below.
The mapping is part of the machine: there is no separate artifact of "quantized weights". Implemented in
`kanonic_load::weights::load_weights_with`.

### 3.1 Which tensors

- A tensor's canonical name is its stored name without a leading `language_model.`
  (`kanonic_load::weights::canonical_name`).
- Tensors under `vision_tower.` and `mm_projector.` are outside K3-Q and are not loaded.
- A routed expert's tensors contain `block_sparse_moe.experts.` (§3.3); `…self_attn.A_log` is the KDA decay
  parameter (§3.4); every other tensor follows §3.2.

### 3.2 Non-expert tensors: bf16 to a per-row int16 grid

**Stored dtypes.**
- bf16 is used as stored.
- f32 is first rounded to bf16 by RNE (round to nearest, ties to even, on the 16 dropped bits).
- f16 is widened to f32 exactly, then rounded to bf16.
- A non-finite value (Inf or NaN) is refused: the checkpoint does not load (`kanonic_load::bf16::bf16_to_dyadic`).
- Every bf16 value is then taken as its EXACT dyadic value `±sig · 2^exp`; subnormals are exact too.

**The grid** (`quantize_rows_bf16`). A 2-D tensor is mapped row by row; a 1-D tensor, and a convolution tensor of
shape `[D, 1, W]`, is mapped as one row. For a row `w_1 … w_n`:

```
e_row = max_j ⌈log2 |w_j|⌉ − 14        over the nonzero w_j; e_row = −40 for an all-zero row
ŵ_j   = sat_16(RNE(w_j / 2^e_row))
```

`⌈log2⌉` and the division are exact operations on the dyadic, so no float arithmetic is involved. The operand is
`(ŵ, e_row)` per row. The rule keeps 15 significant bits of the row's largest element, so the machine's non-expert
weights are a pinned 16-bit quantization of the checkpoint's bf16 values, not those values themselves. The mapping is
defined for every finite value; a CHECKPOINT whose `e_row`, or whose block exponent `s` of §3.3, leaves `[−56, 16]`
is refused (§11, the weight exponent bound).

**The AttnRes pairs.** For every `<prefix>_res_norm.weight` with a sibling `<prefix>_res_proj.weight`, the machine
also holds `<prefix>_res_combined`. It is the elementwise EXACT product of the two bf16 vectors (as dyadics), mapped
as one row by the same rule (`quantize_dyadics_per_tensor`). It is computed from the stored bf16 words, not from the
two quantized operands.

### 3.3 Routed experts: MXFP4

An expert operand is, per row, the **doubled codes** `Ŵ_j ∈ {0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}` (twice the E2M1 values
`{0, ±½, ±1, ±1½, ±2, ±3, ±4, ±6}`) and one scale exponent `s` per 32-column block. The element's value is
`Ŵ_j · 2^(s − 1)`.

- **Stored packed** (K3.1's storage: `…weight_packed`, U8 `[rows, cols/2]`, and `…weight_scale`, U8
  `[rows, cols/32]`; `kanonic_load::weights::mxfp4_unpack`):
  - each byte holds two elements, the LOW nibble first (the even column);
  - in a nibble, bit 3 is the sign and bits 0–2 index the magnitudes `[0, 1, 2, 3, 4, 6, 8, 12]`;
  - a scale byte `u` gives `s = u − 127`; the byte `0xFF` is not special-cased.
  - A packed tensor and its scale must lie in the same shard file, or the checkpoint does not load.
- **Stored dense** (bf16, or f32 rounded to bf16 first; `mxfp4_fake_quant`), per 32-block along the input
  dimension:
  - `s = ⌈log2(amax / 6)⌉`, by exact dyadic comparison, so the block's largest normalized magnitude lies in `(3, 6]`
    and never saturates;
  - an all-zero block has `s = −127`;
  - each element's doubled normalized magnitude `|w| · 2^(1 − s)` is rounded to the nearest doubled level, with a
    tie at a midpoint going to the LARGER magnitude, and the sign is reapplied.

### 3.4 The KDA decay constant

`A_log` is stored with at least `num_heads` entries. The entries beyond `num_heads` must be zero, or the checkpoint
does not load, and they are dropped. Each entry is taken as its bf16 word (an f32 value rounded to bf16 by RNE first).
The decay scale `exp(A_log[h])` is transcendental, so no implementation may compute it with a floating-point library:
it is the table `L_alog` of §5, indexed by the word's 16 bits (`kanonic_machine::lut::Luts::exp_a_log_q411`):

```
q_h = L_alog[word(A_log[h])] = sat_16(RNE(exp(A_log[h]) · 2^11))      Q4.11, saturating to 32767
```

A word whose exponent bits are all ones (an infinity or a NaN) has no value: the machine refuses the checkpoint,
naming the layer and the head (`kanonic_machine::model::Model::new`). Nothing beside the checkpoint carries a decay
constant, so the model root (§3.5) fixes every one.

### 3.5 The checkpoint commitment

The commitment binds the stored BYTES of every file the machine reads (the safetensors containers as downloaded,
header and metadata included, the index and `config.json`), so any change to any byte changes the root
(`kanonic_commit::commit_checkpoint`). It is built from the tree rules of §8:

```
file entry    record(FILE, [value_leaf(name as UTF-8), u64_leaf(length), value_leaf(BLAKE3(bytes))])
              BLAKE3 is the plain hash (what b3sum prints); the length fixes the file's BLAKE3 tree
file set      config.json, model.safetensors.index.json (if present) and every *.safetensors file in the
              directory, in byte-wise ascending order of the name; config.json and one .safetensors are required
model_root    list(MODEL, the file set's entries)
```

**The inventory** (`kanonic_load::weights::load_weights_with`), checked before any tensor is read: every name in the
index maps to a plain `*.safetensors` file of the checkpoint's own directory (a name, never a path); no two stored
names load as one operand (a name with and without the publisher's `language_model.` prefix; a plain expert weight
beside its packed pair); every stored `…weight_scale` has the `…weight_packed` of the same stored name beside it, in
the same shard, and every `…weight_packed` its `…weight_scale` (§3.3), so a scale of no tensor, or a second scale of one
tensor, is refused; and every shard the machine opens holds exactly the tensors the index maps to it. A checkpoint
that fails any of these does not load. These are checks of the index's names: no tensor byte is read for them.

A byte range of a file opens against its entry's hash as a BLAKE3 VERIFIED SLICE: the bytes of the 1,024-byte chunks
covering the range, and the chaining value of every subtree of the file's BLAKE3 tree that does not meet them, in
pre-order (left before right). The verifier derives the tree's shape from the entry's length (BLAKE3's left subtree
holds the largest power-of-two number of chunks below the whole), hashes the covered chunks at their offsets, merges
upward and compares the root, with the ROOT flag, to the entry's hash; it requires every chaining value to be used.
An entry opens against `model_root` by its list path (§8).

Pinned by `spec/commit_vectors.json` (generated by `reference/commit_vectors.py`).

## 4. Products

### 4.1 The dense matmul

A non-expert weight `(ŵ, e_row)` (§3.2) times an AF1 vector `(x̂, b)` (§2.5): for each row `r`, the dot
`d_r = Σ_j ŵ_{r,j} · x̂_j`, exact in 64 bits, on grid `e_row + b` (`kanonic_machine::ops::matmul_bf16`). The grid is
uniform within a row, so no alignment is needed inside a dot. The bound: `|ŵ| < 2^15` and `|x̂| < 2^22` give
`|d_r| < 2^37 · N`, inside 64 bits for every width K3.1 uses (§11). (An AF1 value is below `2^22` at its base, §2.5, and a
product also reads the norm outputs, fixed-base KF19 vectors whose wide values reach the rail `(2^15 − 1) · 2^7`.)

The rows of one matmul carry different grids. They leave the matmul in one of two ways:

- **As AF1** (`RawRows::to_af1`): stored by the AF1 rule (§2.5) from the rows' EXACT values, each on its own grid:
  `amax` is the largest magnitude over the nonzero rows, compared exactly, and every row is encoded from its own exact
  value. No bound on the spread of the rows' grids applies. An all-zero result is the all-zero AF1 vector.
- **On a fixed grid `t`** (`RawRows::to_fixed`): each row is regridded to `t`, one regrid per row: an `rshr` from a
  finer grid, an exact left shift from a coarser one (a head row with `e_row > 7`). The logits use this (§6.8).

### 4.2 Fixed-grid conversions

`to_fixed_i16(v, from, to)` regrids an exact value to grid `to` and saturates to int16, counting the saturation at
the caller's named site (§10). The tables' input grid is **Q6.9** (grid `2^−9`): an AF1 value enters a table as
`to_fixed_i16(v, b, −9)` (`af1_to_q69`). A σ gate is `L_sig` of that Q6.9 value, a Q1.15 unsigned value
(`sig_gate_q115`).

### 4.3 MXFP8 activations (the routed experts' input)

An AF1 vector is re-encoded per 32-block as E4M3 values with one shared scale exponent (`af1_to_mxfp8`). The
element is carried as the exact integer `Â = e4m3 · 2^9` (so `|Â| ≤ 448 · 2^9 = 229376`) on grid `s − 9`.

- `s = ⌈log2(amax / 448)⌉` for the block's largest magnitude, by exact dyadic comparison. The block's largest
  normalized magnitude then lies in `(224, 448]` and never saturates.
- An all-zero block has `s = −127`, and its elements are 0.
- Each element's magnitude, scaled to `Â` units, is rounded to the nearest E4M3 level, ties to an even mantissa
  (`encode_e4m3_mag`). Subnormals are kept. A magnitude above 448 clamps, a FORBIDDEN site (§10).

### 4.4 The expert matmul: MXFP4 × MXFP8

For each row `r` of an expert matrix (doubled codes `Ŵ`, scale `s_w` per block; §3.3) and an MXFP8 vector (`Â`, `s_a`
per block) (`matmul_mxfp4`, `mxfp4_row_dot`):

1. **Block sums.** For each 32-block `k`, `S_k = Σ_j Ŵ_j · Â_j`, exact, on grid `g_k = (s_w − 1) + (s_a − 9)`
   (`mxfp4_block_grid`). Bound: `|S_k| ≤ 32 · 12 · 229376 < 2^26.4`.
2. **Alignment** (`mxfp4_align`). Let `E = max g_k` over the blocks with `S_k ≠ 0`. The accumulator grid is
   `e_acc = E − 24` (`Δmax = 24`, normative). Each nonzero block sum moves to `e_acc`: a left shift (exact) when
   `g_k ≥ e_acc`, otherwise `rshr`. A block more than 24 below `E` loses its low bits deterministically, a counted
   site (§10).
3. **The row's result** is the sum of the aligned block sums on grid `e_acc`; a row whose block sums are all zero is
   `(0, 0)`.

The rows then leave as in §4.1.

**Not pinned by a conformance vector file.** The decode of the operands is (`spec/decode_vectors.txt`, §3), but no
vector file exercises these products. They are covered by the machine's unit tests and the end-to-end demo; §13 lists what no
vector file pins.

## 5. The nonlinearity tables

Every transcendental function is a 65,536-entry table indexed by the 16-bit pattern of its (clamped) int16 input:
the entry for input `x` is at index `x as u16` (`L_alog`'s input is a raw bf16 word, §3.4). The blobs are
`spec/luts/L_*.bin`, little-endian, 131,072 bytes each, with their BLAKE3 hashes in `spec/luts/manifest.json`. All
eight are compiled into every implementation and into the spec root (§8.6), and nothing reads a table from disk
(`kanonic_machine::lut::Luts::from_spec`).

| table | function | input | input clamp | output |
|---|---|---|---|---|
| `L_sig` | σ(x) | Q6.9 | none (the full int16 range) | Q1.15 u16, saturating at 32767 |
| `L_silu` | x · σ(x) | Q6.9 | none | Q6.9 i16 |
| `L_exp` | e^x | Q5.10 | `[−32768, 0]` | Q0.16 u16, saturating (e^0 stores 65535) |
| `L_tanh4` | 4 · tanh(x / 4) | Q6.9 | none | Q3.12 i16 |
| `L_tanh25` | 25 · tanh(x / 25) | Q6.9 | none | Q5.10 i16 |
| `L_expg` | e^x | Q3.12 | `[−20480, 0]` (that is, [−5, 0]) | Q0.16 u16, saturating (e^0 stores 65535) |
| `L_sp` | softplus(x) = ln(1 + e^x) | Q6.9 | none | Q6.9 i16 |
| `L_alog` | e^x, x the word's bf16 value | a bf16 word | none; a non-finite word is refused (§3.4) | Q4.11 i16, saturating at 32767 |

**The entries are exact.** Each entry is `RNE(f(x) · 2^out)` of the exact real value, saturated to the output's
range (`kanonic_lutgen`). `kanonic_lutgen` computes each entry in integer fixed point at 320 fractional bits, with a rounding accepted only when
the value lies farther than 2^−128 output units from the boundary, and its own test regenerates every blob byte for
byte. An independent reference recomputes every entry of the eight tables in decimal arithmetic at 60 significant
digits, accepting a rounding only when the value lies farther than 10^−25 output units from the boundary, and compares
(`reference/lut_vectors.py`). For `L_alog`, saturation (x > 3) and underflow to 0 (x < −9) are
decided on the word's exact value, and a non-finite word's entry is 0, never read. An input clamp is part of the
function (it is a table site in §10, allowed to fire). Outside the clamped
domain, an entry stores the boundary entry, so indexing the blob directly and clamping first agree.

## 6. The forward pass

### 6.0 One token through the model

`kanonic_machine::model::Model::step_chunk`, `layer_body`, `embed_chunk`, `head_one`. For a token at position `t`:

1. **Embedding.** The token's row `(ŵ, e_row)` of `model.embed_tokens.weight` (§3.2), read as an AF1 vector on base
   `e_row`, becomes the residual `p` on the P grid (§6.1).
2. **For each layer `l` = 0 … L−1**, with `B` the token's list of block snapshots (empty at the start):
   1. `x = mix(p, B, l's self_attention_res pair)` (§6.3), or `x = p` while `B` is empty.
   2. If `l mod attn_res_block_size = 0`: `p` is appended to `B` and the residual RESTARTS. The attention output of
      step 5 becomes the new `p`, instead of being added to the old one.
   3. `xn = RMSNorm(x, input_layernorm)` (§6.2).
   4. `a` = the layer's attention: KDA (§6.4) or MLA with the DSA indexer (§6.5).
   5. `p ← p + a` (or `p ← a` after a restart), on the P grid.
   6. `x2 = mix(p, B, l's mlp_res pair)`, then `x2n = RMSNorm(x2, post_attention_layernorm)`.
   7. `m` = the MoE (§6.6) on a MoE layer, else the dense FFN (§6.7).
   8. `p ← p + m`.
3. **The head** (§6.8): `mix(p, B, output_attn_res pair)`, `RMSNorm(model.norm)`, `lm_head`, the logits.

The layers advance the per-layer state (§8) exactly once per token, in token order.

### 6.1 The residual stream

`p` is a vector of `hidden_size` int32 values on the fixed **P grid, `2^−16`**. An AF1 vector `a` is added into it
element by element (`add_af1_into_p`): `p_j ← sat_32(p_j + regrid(a_j, base(a), −16))`, the saturation a counted
site (§10). A residual that restarts is `0 + a` by the same rule.

### 6.2 The norms

**RMSNorm** (`kanonic_machine::ops::rmsnorm`, `rms_scale_arg`). Input: exact values `x̂_j` on grid `2^g`, and a
per-tensor weight `(ŵ, e_w)` (§3.2); `D` is the vector's length.

1. **The norm-input rule** (`norm_input`). The input grid is `g_in = max(g_rep, −28)`:
   - `g_rep` is the input's AF1 EXPONENT (`base + 7`) for the three norms that read an AF1 vector (the routed
     experts' latent norm, `q_a_layernorm`, and the DSA indexer's key norm);
   - for every other norm it is the stored grid.

   The values are regridded ONCE, from the stored grid to `g_in`. No norm computes on a grid below `−28`. (The DSA
   indexer's key LayerNorm, below, applies this rule twice: once to the key, from its base to `g_in`, and once more,
   inside its RMSNorm, to the centered vector, whose grid `g_in − log2 n` is moved up to `−28` when it lies below.)
2. `ss = Σ_j x̂_j²`, exact (`< 2^100`, asserted).
3. `v = RNE(ss · 2^20 / D) + ε̂`, with `ε̂ = RNE(2^(20 − 2·g_in) / 10^5)`, that is ε = 10^−5 at the input's own grid
   (`eps_hat`).
4. `s = isqrt(v)`, so that `s ≈ rms(x) · 2^(10 − g_in)`. If `s = 0` the output is all zeros.
5. Each output is the KF19 encoding, on the fixed base `2^−13` (§2.5), of the exact rational
   `x̂_j · ŵ_j · 2^(e_w + 10 + 13) / s` (`kf19_encode_div`).

**LayerNorm with a bias** (the DSA indexer's key norm; `layernorm_bias`). The length `n` must be a power of two. The
centered vector `c_j = n · x̂_j − Σ_i x̂_i` is exact and lies on the power-of-two grid `g − log2 n`, where `g` is the
key's `g_in`. Its RMSNorm by the rule above (the same ε, the same rounding; the centered vector's stored grid is
`g − log2 n`, so it is regridded to `max(g − log2 n, −28)`, a second rounding when that floor binds) is the
normalized KF19 vector `y`. The bias, a per-tensor weight, is regridded to `2^−13` (an `rshr`, or an exact left shift
when its grid is coarser), added to `y` exactly, and the exact sum is re-encoded as KF19 on base `2^−13`; the rail is
a counted site.

**The L2 norm** (the KDA query and key; `l2norm_q015_exact`). Input: EXACT values `x_j` on grid `2^g`, `g ≤ 0`.
1. Let `sh = max(0, bitlen(max |x|) − 46)` and `g₂ = g + sh`. The values are moved to `2^g₂` (`rshr` by `sh`), so
   each fits 64 bits.
2. `ss = Σ x̂_j²`, exact.
3. `ε̂ = RNE(2^(−2·g₂) / 10^6)` when `20 ≤ −2·g₂ ≤ 126`; `2^127 − 1` when `−2·g₂ ≥ 127`; else 0 (ε = 10^−6 at the
   vector's own grid; below `2^−20` it is under one unit). From `−2·g₂ = 127` on, the exact `ε̂` passes `2^107` and
   dominates any sum of squares of values below `2^46`; `2^127 − 1` keeps it dominant within 128 bits, and every output
   there is 0. The runs measured stay far outside the band (the largest `−2·g₂` recorded is 47); the band is defined
   so that every implementation agrees wherever a value reaches it.
4. `s = isqrt(ss + ε̂)`; if `s = 0` the output is all zeros.
5. Each output is `sat_16(divRNE(x̂_j, s, 15))`, on Q0.15. An output that rounds to `2^15` saturates, a counted site
   that is allowed to fire.

**The scale constant** `inv_sqrt_q15(n) = divRNE(isqrt(n · 2^80), n · 2^40, 15) ≈ RNE(2^15 / √n)`: the KDA query
scale (`n = head_dim`) and the MLA softmax scale (`n = qk_nope + qk_rope`).

### 6.3 Softmax and the AttnRes mix

**Softmax** never materializes probabilities (`softmax_numerators_q510`, `softmax_aggregate`). For scores `z_i` on
grid `2^e`:
1. `m = max z`.
2. Each numerator is `ê_i = L_exp(clamp(regrid(z_i − m, e, −10), −32768, 0))` (Q5.10 in, Q0.16 out). The clamp is a
   counted table site.
3. A weighted sum of rows `v_i` (all on one grid) is `out_j = divRNE(Σ_i ê_i · v_ij, Σ_i ê_i, 0)`, on the rows'
   grid. A zero denominator is impossible (the maximum's numerator is 65535) and is asserted.

**The AttnRes mix** `mix(p, B, pair)` (`Model::mix`). The entries are the snapshots `B` and then `p`, all on the P
grid; `ŵ` is the pair's `_res_combined` vector (§3.2), with grid `e_w`. For each entry `v`:
1. `s = isqrt(RNE(Σv̂² · 2^20 / D) + ε̂)`, the RMSNorm core of §6.2 at grid `−16`.
2. The score is `divRNE(Σ_d v̂_d · ŵ_d, s, 20 + e_w)` on Q5.10 (`2^−10`); a negative shift moves to the denominator,
   exactly.
3. The mix is the softmax-weighted sum of the RAW entries (not of their normalized forms), on the P grid,
   saturating to int32 (counted).

### 6.4 KDA: the linear-attention step

`Model::kda_step`; per-layer state: the recurrent matrix `S` per head (`[dk × dv]`, int32 on grid `2^−16`) and three
convolution windows (the previous `conv_k − 1 = 3` projection vectors of q, k and v, as AF1). The input is `xn` (KF19
on base `2^−13`), read as an AF1 vector `xa` with base `−13`.

1. **Projections.** `pq`, `pk`, `pv` = the AF1 results of `q_proj`, `k_proj`, `v_proj` on `xa` (§4.1).
2. **The short causal convolution with SiLU** (`conv4_silu_exact`, `conv4_silu`), per channel `j`, over the window
   and the current vector (4 entries):
   - `acc_j = Σ_t taps_{j,t} · x_t[j]`, exact, each entry first aligned exactly to the finest of the four bases;
     the result is on grid `g = e_min + e_taps`;
   - `σ_j = L_sig(clamp(regrid(acc_j, g, −9)))` (the clamp a counted table site);
   - **q and k** keep the EXACT product `acc_j · σ_j` on grid `g − 15`;
   - **v** stores it as KF19 on base `2^−13`.

   The window then shifts: the current PROJECTION vector (before the convolution) replaces the oldest.
3. **The decay gate.**
   - `mid` = `f_a_proj` on `xa` (AF1); `z` = `f_b_proj` on `mid` (raw rows).
   - `z9_j = sat_16(regrid(z_j + dt_bias_j, ·, −9))` (Q6.9): the sum is taken exactly at the finer of the two grids,
     and the clamp is a counted table site. A checkpoint whose exponents would let that alignment pass 128 bits is
     refused at load (§11).
   - Per head `h`, with `E_h = exp(A_log[h])` from `L_alog` (Q4.11, §3.4), and per key dimension `d`:
     - **with `gate_lower_bound = −5`:** `σ = L_sig(clamp(mulh(z9, E_h, 11)))` (Q6.9 in, Q1.15 out),
       `g = rshr(−5 · σ, 3)` (Q3.12, in `[−20479, 0]`), and `α = L_expg(g)` (Q0.16);
     - **without it:** `g = −rshr(E_h · L_sp(z9), 10)` (Q5.10, `≤ 0`, clamped at `−32768`, counted), and
       `α = L_exp(g)` (Q0.16).
4. **The update gate** `β_h = L_sig(clamp(regrid(b_proj row h, ·, −9)))`, one Q1.15 value per head.
5. **Query and key.** Per head, `q̂` and `k̂` = the L2 norm (§6.2) of the convolution's exact q and k slices (Q0.15),
   and `q̂ ← mulh(q̂, inv_sqrt_q15(head_dim), 15)`.
6. **The recurrence**, per head (all products exact before each named rounding):
   1. decay: `S_ij ← mulh(S_ij, α_i, 16)`, per key dimension `i`;
   2. `sk_j = rshr(Σ_i S_ij · k̂_i, 14)` (grid `2^−17`);
   3. `δ_j = mulh(β, (v_j · 2^4) − sk_j, 15)`, the `2^4` aligning `v` (`2^−13`) to `2^−17`;
   4. `S_ij ← sat_32(S_ij + rshr(k̂_i · δ_j, 16))`, the saturation a counted, FORBIDDEN site;
   5. `o_j = rshr(Σ_i S_ij · q̂_i, 7)` (grid `2^−24`).
7. **Per-head output.** `on` = RMSNorm(`o`, grid `−24`, `o_norm`) (§6.2), KF19 on base `2^−13`. The gate
   `γ = σ(g_proj on xa)`, as Q1.15 per element (§4.2), scales it: `o'_{h,j} = KF19-scale(on_j, γ_{h,j})` (§2.5).
8. **Output:** `a` = `o_proj` on `o'` (read as AF1 with base `−13`), as AF1.

The chunkwise form of this recurrence is a different function (§9).

### 6.5 MLA with the DSA indexer: the latent-attention step

`Model::mla_step`, `derive_kv`, `dsa_select`; the `dsa_*` functions in `kanonic_machine::ops`. Per-layer state, one entry
per cached position:
- **committed** (§8): `c_kv` (`kv_lora_rank` values), `k_rot` (`qk_rope_head_dim` values) and, on a DSA layer,
  `idx_k` (`index_head_dim` values), all KF19 on base `2^−13`;
- **derived**: `k_pass` and `v` per head, recomputed from `c_kv` and the weights, so a party's cache is always
  `f(c_kv, W)` (`rederive_mla_cache`).

The input is `xn`, read as AF1 `xa` with base `−13`. All heads share one `k_rot`, which is NEVER rotated: the
position enters only through the cache's order.

1. **Query.** `qa` = `q_a_proj` on `xa` (AF1); `qan` = RMSNorm(`qa`, `q_a_layernorm`), an AF1-input norm (§6.2);
   `q` = `q_b_proj` on `qan` (AF1), laid out per head as `[nope ‖ rope]`.
2. **The new cache entry.** The rows of `kv_a_proj_with_mqa` on `xa` give `kv_lora_rank + qk_rope_head_dim` exact
   dots. The first `kv_lora_rank` become `c_kv`, the rest `k_rot`, each KF19 on base `2^−13`; the saturation is a
   counted, FORBIDDEN site.
3. **Its derived part.** `n` = RMSNorm(`c_kv`, grid `−13`, `kv_a_layernorm`); the rows of `kv_b_proj` on `n` give, per
   head, `qk_nope_head_dim` values of `k_pass` then `v_head_dim` values of `v`, each KF19 of its exact dot on base
   `2^−13` (`mla_kv_store`; saturation FORBIDDEN).
4. **The attention set.** On a DSA layer, the indexer's selection (step 5); otherwise every cached position,
   ascending.
5. **The DSA indexer** (DSA layers only):
   - `qI` = `indexer.wq_b` on `qan` (AF1, `index_num_heads × index_head_dim`);
   - `kI` = LayerNorm(`indexer.wk` on `xa`, `indexer.k_norm` weight and bias) (§6.2), appended to `idx_k`;
   - `wI` = `indexer.weights_proj` on `xa` (AF1, one value per index head).

   A stored `idx_k` outside the domain of §11 makes the state, or the referee's pre-state that holds it, VOID; it is
   never computed and never a panic.

   **The score** of each cached position `i` (`dsa_score`), exact in 64 bits:
   `Σ_h in16(wI_h) · max(0, Σ_j in16(qI_{h,j}) · idx_k_i[j])`, where `in16(v) = rshr(v, 7)` reads a stored AF1 value
   as its 16-bit mantissa at the vector's exponent. The engines' factor `(head_dim · heads)^(−1/2)` is positive and
   common to all positions, so it cannot change the selection, and it is omitted.

   **The selection** (`dsa_topk`): every position when there are at most `index_topk`; otherwise the `index_topk`
   highest scores, a tie going to the LOWER position, returned in ascending order. Equivalently
   (`dsa_select_by_threshold`): with `τ` the `index_topk`-th largest score, every position scoring above `τ`, then
   the lowest positions scoring exactly `τ` until `index_topk` are chosen.
6. **The logits**, per head `h` and selected position `i`:
   `acc = Σ_d q_{h,d} · k_pass_{i,h,d} + Σ_d q_{h,nope+d} · k_rot_{i,d}`, exact; both keys lie on `2^−13`, so no
   alignment is needed. Then `ℓ = mulh(acc, inv_sqrt_q15(qk_nope + qk_rope), 18 − base(q))` onto Q5.10, an exact left
   shift when that shift is negative.
7. **Attention.** The softmax of §6.3 over `ℓ` (grid `−10`), aggregating the selected positions' `v` slices for head
   `h`, gives a vector on `v`'s grid, `2^−13`.
8. **Gate and output.** `γ = σ(g_proj on xa)` (Q1.15 per element); `o'_{h,j} = KF19-scale(agg_{h,j}, γ_{h,j})`;
   `a` = `o_proj` on `o'` (AF1 with base `−13`), as AF1.

Pinned by `spec/dsa_vectors.txt` (the score, the selection and its threshold form; `reference/dsa_vectors.py`).

### 6.6 The MoE

`Model::moe_step`, `moe_tail`; `kanonic_machine::ops::router_score`, `router_select`, `router_weights`. The input is
`x2n`, read as AF1 `xa` with base `−13`.

1. **Router scores.** For each of the `num_experts` rows of `gate.weight`: `r_i = L_sig(clamp(regrid(dot_i, grid_i,
   −9)))`, a Q1.15 score; the clamp is a counted table site.
2. **The correction bias** `b̂_i` = `e_score_correction_bias` (a per-tensor weight, §3.2) regridded to `2^−15`
   (`bias_q115_from_row`).
3. **Selection.** The first `num_experts_per_token` experts in the order (`r_i + b̂_i` descending, index ascending),
   kept in that RANK order. The bias moves the choice only, never a weight.
4. **Weights.** With `moe_renormalize` and more than one expert per token:
   `w_i = divRNE(r_i, (Σ_sel r) + 1, 15)` (Q1.15; the `+1` guards a zero sum). Otherwise `w_i = r_i`.
5. **The latent.** `λ` = `routed_expert_down_proj` on `xa` (AF1, width `routed_expert_hidden_size`), re-encoded as
   MXFP8 (§4.3).
6. **Each selected expert `e`, in rank order:**
   - `g` = `experts.e.w1` ⊗ `λ` and `u` = `experts.e.w3` ⊗ `λ` (§4.4), each as AF1;
   - the activation is SiTU-GLU(Q6.9(`g`), Q6.9(`u`)) (§6.7), on grid `2^−21`, stored as AF1 and re-encoded as MXFP8;
   - `h_e` = `experts.e.w2` ⊗ that, as AF1.
7. **Aggregation.** Over the experts whose output is nonzero:
   - with `g_min` and `g_top` the smallest and largest bases, the floor is `g_f = max(g_min, g_top − 24)`;
   - `acc_j = Σ_e w_e · align(h_e[j] → g_f)`, exact: a left shift, or `rshr` (a counted site) when the base is below
     `g_f`;
   - `agg` = the AF1 store of `acc` on grid `g_f − 15`.

   If every expert's output is zero, `agg` is the all-zero AF1 vector.
8. **The tail.** With `latent_moe_use_norm`: `agg` ← RMSNorm(`agg`, `routed_expert_norm`), an AF1-input norm (§6.2),
   on base `−13`. Then `routed` = `routed_expert_up_proj` on it, as AF1.
9. **The shared experts.** One dense FFN (§6.7) with `shared_experts.{gate,up,down}_proj` on `xa`. The checkpoint
   stores the `num_shared_experts` shared experts as one fused FFN.
10. **The output** `m` = the AF1 store of `align(routed) + align(shared)`, both aligned to
    `max(min base, max base − 24)` over the nonzero of the two (exact left shifts, `rshr` below the floor, counted).

Pinned by `spec/router_vectors.txt` (steps 1–4; `reference/router_vectors.py`). Steps 5–10 are not pinned by a vector
file (§13).

### 6.7 The dense FFN and SiTU-GLU

**The dense FFN** (`Model::mlp_bf16`; layer 0 and the shared experts):
- `g` = `gate_proj` on the input, and `u` = `up_proj` on it, each as AF1;
- the activation is SiTU-GLU(Q6.9(`g`), Q6.9(`u`)), stored as AF1 from grid `2^−21`;
- the output is `down_proj` on that, as AF1.

The Q6.9 conversions are counted fixed-grid sites (§4.2).

**SiTU-GLU** (`situ_glu`), per element, with `g` and `u` in Q6.9:
`t = mulh(L_tanh4(g) · L_sig(g), 1, 16)`, which is Q4.11 (Q3.12 × Q1.15 = `2^−27`, shifted by 16). The output is
`t · L_tanh25(u)`, exact on `2^−21` (Q4.11 × Q5.10). That is `[4·tanh(g/4)·σ(g)] ⊙ [25·tanh(u/25)]`.

### 6.8 The head

`hf = mix(p, B, model.output_attn_res pair)`, then `hn = RMSNorm(hf, model.norm)` (on base `2^−13`), then
`lm_head` (§4.1). Each row is moved to the fixed **Q9.6 logit grid (`2^−6`)** by one `rshr`. The logits are a vector
of `vocab_size` int64 values (`head_one`).

## 7. Sampling and stopping

### 7.1 The request

A client's request (`kanonic_dispute::request::InferenceRequest`) is chosen, and can be committed, BEFORE the inference:

- the start (§8.4): the spec root, the model root and the start state's root;
- the input tokens, at least one;
- `max_output_tokens`, the client's bound on the reply's length;
- `temperature_q12 = τ · 2^12`, where `0` means greedy;
- `top_p_q16 = p · 2^16`, valid in `[1, 65536]`;
- `client_nonce`, 32 bytes (zeros for a reproducible reply);
- `state_commit_interval`, the cadence `K` of §8.4.

The machine reads only these integers. Its inverse temperature is derived (`SamplerParams::from_request`):
`t_inv = RNE(2^24 / temperature_q12)` for `temperature_q12 ≥ 1`, and `t_inv = 0` (greedy) for `temperature_q12 = 0`;
a `temperature_q12 ≥ 2^25` is refused, because its inverse would round to the greedy sentinel.

### 7.2 One draw

`kanonic_machine::sampler::sample`, on the Q9.6 logits `ℓ` of pass `p` (§6.8):

- **Greedy** (`t_inv = 0`): the highest logit, the lower index on a tie.
- **Sampled:**
  1. `s_i = mulh(ℓ_i, t_inv, 8)`, the logits on Q5.10 by one rounding;
  2. `ê_i` = the softmax numerators of §6.3 over `s` (grid `−10`), and `D = Σ ê`;
  3. `θ = rshr(top_p_q16 · D, 16)`;
  4. the order is `ê` descending, index ascending; the kept prefix is the shortest prefix of that order whose `ê` sum
     is at least `θ`, and `D'` is its sum;
  5. `u` = the first 8 bytes, little-endian, of the ChaCha20 block (RFC 8439 §2.3; key the sampler seed, nonce zero,
     counter `p`, which must be below 2^32);
  6. `r = ⌊u · D' / 2^64⌋`, and the token is the first in the kept prefix whose cumulative `ê` exceeds `r`.

The counter `p` is the request-local index of the pass whose logits are drawn from: pass 0 consumes the request's
first input token, whatever the start, so the first draw has `p = |input| − 1`. From the empty start `p` equals the
position counter of the state the pass starts from (§8.1). From an authorized start at position `P` (§8.4) that
counter is `P + p`, and the sampler still uses `p`: the seed is the request's own (below), so each of the request's
draws has its own block. A sampled draw at `p ≥ 2^32` is past the block counter and outside the machine: no token is
drawn there, and the referee's token rule there is void (§8.7). The embedder's context cap keeps a request below it
(`SECURITY_CONSIDERATIONS.md` §5, duty 1).

**The sampler seed** (`InferenceRequest::sampler_seed`): `seed = BLAKE3(SAMPLER_SEED ‖ request_root)`, the tag's
bytes then the request record's 32-byte root (§8.4). It is derived from the whole request, so no party can choose it
once the request is fixed, and it is carried by nothing: every reader recomputes it.

Pinned by `spec/sampler_vectors.txt` (the ChaCha20 block against RFC 8439, the temperature, top-p and selection;
`reference/sampler_vectors.py`) and by `spec/request_vectors.json` (the inverse temperature and the seed).

### 7.3 Stopping

The stop token is the config's `eos_token_id` (§1). A reply's tokens (the ids the posts carry, §8.5) must satisfy
(`kanonic_dispute::posts::PostStream::accept`):

- at most `max_output_tokens` of them (`TooLong`);
- no token after the first stop token (`AfterStop` inside a post, `Count` in a later one);
- the reply ENDS at the stop token, or at exactly `max_output_tokens` ids. Until it ends, every pass from the last
  input pass on owes one draw, so a post that carries fewer ids than its trench's passes draw is refused (`Count`).

An EMPTY reply ends only when `max_output_tokens = 0`. Where the verifier's config names no stop token, a reply ends
only at `max_output_tokens` ids. The operator stops at the stop token.

### 7.4 Media tokens

K3-Q has no media path. A request whose input holds a media token (`<|media_begin|>`, `<|media_content|>`,
`<|media_end|>`, `<|media_pad|>`: ids 163602–163605 in K3.1, `kanonic_dispute::request::MEDIA_TOKENS`) is refused
(`MediaToken`, in `kanonic_dispute::posts::verify_request`). A generated token is not checked against this list.

## 8. State, claims and commitments

### 8.1 The state

`kanonic_machine::state::State`. After each position the machine holds:

- **for each KDA layer:** the recurrent matrix `S`, `[heads][dk][dv]` int32 on `2^−16`, initially zero; and the
  convolution windows, the last 3 projection vectors of q, k and v (AF1), initially zero vectors with base `−47`;
- **for each MLA layer:** per cached position, `c_kv`, `k_rot` and (on a DSA layer) `idx_k` (§6.5), in append order;
- **the position counter** `pos`, the number of tokens consumed.

The derived `k_pass` and `v` (§6.5) are not state. The AttnRes block snapshots never cross a token and are not state.

### 8.2 The state's bytes

`State::serialize`; little-endian; pinned by `spec/state_vectors.json` (`reference/state_vectors.py`):

1. every KDA layer's `S`, ascending layer index, as i32;
2. every KDA layer's windows, ascending layer index: the nine windows in the order (position oldest first) × (q, k,
   v), each a KF19 vector (§2.5), then the nine bases in the same order, as i32;
3. every MLA layer's cache, ascending layer index: per position, `c_kv`, then `k_rot`, then `idx_k` if present, each
   a KF19 vector;
4. `pos` as u64, then 8 zero bytes.

### 8.3 The hash, the tree rules and the state root

**The hash** is BLAKE3. Every protocol hash begins with a **domain tag**: an ASCII string from the `tags` block of §12,
hashed as its bytes, with no length before it (the tag set is prefix-free, so no input of one domain is an input of
another). A digest is 32 bytes (carried as four little-endian u64 words where code needs words).

**The tree rules** (`kanonic_tree::rules`; vectors `spec/tree_vectors.json`):
- a **value leaf** `blake3(TREE_LEAF ‖ value bytes)`; an **inner node** `blake3(TREE_NODE ‖ left ‖ right)`;
- the **tree** of a list of nodes pairs them left to right and promotes an odd last node unchanged;
- a **record root** `blake3(tag ‖ tree(fields))`: a FIXED schema, so the tag names the fields, their order and sizes,
  and no type, length or count is hashed;
- a **list root** `blake3(tag ‖ count as u64 ‖ tree(items))`, and `blake3(tag ‖ 0 as u64)` for an empty list: the
  count is hashed because a tree alone does not fix it;
- an **opening** carries the sibling digests; each step's direction is DERIVED from the index and the list's count,
  and a verifier requires the path's SHAPE (its length and every bit, odd-promotion skips included) to be the one
  `(index, count)` derives. The serialized form of a state's opening also carries the direction bits, and they must
  equal the derived ones.

**The state root** (`kanonic_dispute::state_tree`; vectors: each state of `spec/state_vectors.json` carries its
`root`), the state BY LAYER:

```
state        = record(STATE, [u64_leaf(pos), list(LAYER_STATES, one record per layer, in model order)])
a KDA layer  = record(KDA_LAYER_STATE, [list(KDA_HEADS, value_leaf(S[h] as i32, [dk][dv]) per head),
                                        list(CONV_WINDOWS, value_leaf(the window as a KF19 vector ‖ its base as i32)
                                             per window, position oldest first, then proj q, k, v)])
an MLA layer = record(MLA_LAYER_STATE, [list(MLA_CACHE, value_leaf(c_kv ‖ k_rot ‖ idx_k, each a KF19 vector)
                                        per cached position)])
```

Each leaf's value is that piece's bytes in §8.2's serialization (the leaves, in order, rebuild it: the windows' bases,
which §8.2 groups after a layer's nine windows, travel at the end of each window's leaf). A party's piece is turned
into those bytes only if every value is in range and canonical KF19; anything else is refused. The position is a field
of the state record and every list hashes its count, so a state of another position, another layer count, another
head or window count or another cache length has another root.

The state root is what a trench's post commits of the state after the trench's last pass; the trace root below is
what it commits of each pass (§8.5).

**The trace root** (`kanonic_dispute::trace`). The transition that consumes a token passes `L + 1` vectors between
layers, each on the P grid: `v_0`, the embedding residual (layer 0's input), and `v_{l+1}`, layer `l`'s output `p`
(§6.0). Every AttnRes snapshot is one of them: the incoming residual of a block's first layer. Inside each layer one
more vector is committed: `m_l`, layer `l`'s post-attention residual (`p_new`, §6.0), where the attention half ends
and the FFN half begins. So:
- layer `l`'s attention half is a function of `v_l`, the snapshots `v_s` for block starts `s < l`, and its own state,
  and it produces `m_l`;
- its FFN half is a function of `m_l` and the snapshots `v_s` for block starts `s ≤ l` (at a block start, `v_l`
  itself), with no state, and it produces `v_{l+1}`;
- the head is a function of `v_L` and the snapshots for `s < L`.

The trace root, under the tree rules (§8.3):
- a vector's leaf is `value_leaf` of its values, each as an i64 little-endian;
- layer `l`'s record is `record(LAYER_TRACE, [leaf(m_l), leaf(v_{l+1})])`;
- the trace root `R = record(TRACE, [leaf(v_0), list(LAYER_TRACES, the L layer records, in order)])`. A layer's place
  in the list binds its index, and the record fixes which leaf is the mid and which the output.

Pinned by `spec/trace_vectors.json` (`reference/trace_vectors.py`).

### 8.4 The request and the start

`kanonic_dispute::request`. A claim states that running K3-Q from the start state, on the committed model and the
request, produced the output tokens, the per-pass traces and the states. Its request, under the tree rules of §8.3:

```
start         record(START, [spec_root, model_root, state_root])
tokens(ids)   list(TOKENS, [u64_leaf(id) for each id])
request       record(INFERENCE_REQUEST, [start, tokens(input), u64_leaf(max_output_tokens),
                u64_leaf(temperature_q12), u64_leaf(top_p_q16), value_leaf(client_nonce), u64_leaf(K)])
```

- `n` is the number of passes, one per consumed token: `n = |input| + |output|`. Pass `p` consumes token `p` of the
  input followed by the output. Pass `p` **draws** the next output token (§7.2) when `|input| − 1 ≤ p < n − 1`: the
  last pass consumes the reply's last token and draws nothing.
- **The cadence** `K = state_commit_interval` is the client's: any integer from 1 to 1024
  (`MAX_STATE_COMMIT_INTERVAL`), a power of two or not. It sets the trench (§8.5): a dispute's attention rule replays
  up to `K` passes of one layer half.
- **The start** is the empty state's (computed from the verifier's own config), or an **authorized start**:
  - its start root (`Start::root`, which binds the spec root, the model root and the start state's root) is in the
    verifier's own set (`kanonic_dispute::start_roots::AuthorizedStartRoots`), kept by the verifier and never taken
    from a claim;
  - each entry records the start state's position counter `P`; the state after `t` passes is at position `P + t`, and
    the referee derives that counter, while the sampler's counter stays the request-local pass index (§7.2);
  - **the verifier authorizes only a state it computed itself**, by running the start's prefix from the empty state
    with the pinned model: the set is trusted configuration, and no check of a state's bytes shows that a run reaches
    it (SECURITY_CONSIDERATIONS.md §1.1);
  - the state passes the model's checks (`kanonic_dispute::start_roots::check_start_state`, run by
    `AuthorizedStartRoots::authorize`, against the model's state dimensions): the layer count and kinds; every MLA
    layer's `P` rows of `c_kv` and `k_rot`, and of `idx_k` on a model with the DSA indexer (none without it), each of
    its part's width, every key in §11's domain; every KDA layer's sizes and each convolution window's width and AF1
    base (in `[−47, 17]`); and `P < 2^62`. They are necessary for a state a run reaches, not sufficient. The game
    sizes an MLA layer's evidence by the position, and a window base outside the AF1 range makes every rule of its
    layer void, so a state failing one would leave a fault unruled;
  - a replay starts from the start state's bytes (§8.2), given to every challenger, and refuses a state whose root is
    not the request's start root;
  - **a start's prompt is not private:** every challenger is given its state, and an MLA cache can be inverted back
    to the tokens that produced it.
- **A request is admitted** (`kanonic_dispute::posts::verify_request`) exactly when every rule below holds; otherwise
  it is **refused** (`Refusal { hint }`). The rules are a conjunction, not a sequence: a refusal's hint names ONE rule
  that failed, which one is not specified when several fail, and nothing may depend on it (only that the request was
  refused). An implementation checks them in any order:
  1. its spec root and model root are the verifier's (`SpecRoot`, `ModelRoot`);
  2. its start is permitted (`StartRoot`);
  3. `K` is in `1 ..= 1024` (`Cadence`);
  4. the sampler fields are valid (§7.1; `Sampler`);
  5. the input is not empty (`EmptyInput`);
  6. the input holds at most `2^24` tokens, the wire's bound (`InputTooLong`), so a typed request and its bytes are
     admitted alike;
  7. the input holds no media token (§7.4; `MediaToken`);
  8. every input token is below the model's `vocab_size` (`TokenOutOfVocab`).
- **The client's check:** post 0 is the client's own request, every field it chose, its nonce included: the request's
  root is the client's.
- **The request's bytes** (`kanonic_dispute::wire::encode_request`). Integers are u64 little-endian, digests 32 bytes,
  and the token list is prefixed by its count:

  ```
  spec_root ‖ model_root ‖ start state root ‖ n_in ‖ input tokens ‖ max_output_tokens ‖ temperature_q12 ‖ top_p_q16
  ‖ client_nonce ‖ state_commit_interval
  ```

  A decoder refuses a count above `2^24` or past the bytes left, a short buffer and trailing bytes, so a request has
  exactly one encoding.

**Printed digests.** A digest is written as the 64 lowercase hex characters of its 32 bytes, in byte order: the form
the request JSON reads and every tool prints.

### 8.5 The posts

`kanonic_dispute::posts`. An operator publishes a claim AS IT STREAMS, on a chain (or any medium) that stores, orders
and addresses what is posted. Post 0 is the request. Then one post per **trench**:

```
trench j      the passes (j − 1)·K … min(j·K, n) − 1, for j = 1 … m, m = ⌈n / K⌉
ops_root_j    record(TRENCH_OPS, [list(TRACES, the trench's trace roots R_p), C_j])
              C_j: the state root (§8.3) after the trench's last pass
post j        (j, ids_j, ops_root_j)      ids_j: the tokens the trench's passes draw (§7.2), in order
```

A post is its index, the trench's ids and one 32-byte root: `48 + 8k` bytes for `k` ids (its bytes, below). There is
no root over the whole claim: the posts ARE the claim, the stop rule
(§7.3) marks its end, and the medium's order is its history. Where one digest must name a prefix of the posts, anyone
derives it (`derived_root`); it is never posted:

```
post root     record(TRENCH_POST, [u64_leaf(j), tokens(ids_j), ops_root_j])
derived root  list(TRENCH_POSTS, [request root, post root 1, …, post root j])
```

- **A trench's passes.** A token belongs to the trench of the pass that DRAWS it; the pass that consumes it may be the
  next trench's. So the last post can carry no id at all: the stop token drawn on a trench's last pass, or the output
  cap reached on a boundary, leaves one more trench whose single pass consumes the last token.
- **The checks at posting time** (`PostStream::accept`), on public data alone. A post is accepted exactly when every
  check below holds; otherwise it is **refused** and nothing changes. As for a request (§8.4), the checks are a
  conjunction: a refusal's hint names one failing check, which one is not specified when several fail, and nothing may
  depend on it. Each check is judged on its own, for the stream's NEXT trench `j` (one more than the posts accepted),
  whatever index the post names:
  1. nothing is accepted after the stream is complete (`AfterEnd`);
  2. the index is the next one, so the accepted posts are a contiguous prefix (`Index`);
  3. every id is below the vocabulary (`TokenOutOfVocab`);
  4. once the reply has ended, a post carries no id (`Count`);
  5. before that: a trench draws one id per drawing pass, or fewer only by ending the reply. The ids never exceed
     what `max_output_tokens` leaves (`TooLong`), the stop token is a post's last id (`AfterStop`), and a post without
     the stop token holds exactly its drawing passes' ids, up to the cap (`Count`).
- **The end.** The reply ends at the stop token or at `max_output_tokens` ids (§7.3); then `n` is known. The stream is
  **complete** when the reply has ended and posts `1 … ⌈n / K⌉` are accepted.
- **A post's bytes** (`kanonic_dispute::wire::encode_post`): `j ‖ count ‖ ids ‖ ops_root`, u64 little-endian, under
  the request's decoding rules.
- **The checks say a stream is well formed.** Whether it is TRUE is what replaying it decides
  (`kanonic_dispute::posts::replay_posts`): a challenger re-runs K3-Q over the posts' own tokens from the start, and
  compares each trench's `ops_root` and each drawn token with its own.

Pinned by `spec/posts_vectors.json` (`reference/posts_vectors.py`); its streams give, at a refused post, EVERY check
that fails there (`causes`), and a conforming hint is any one of them.

### 8.6 The spec root

`kanonic_machine::spec::spec_hash`: `list(SPEC, [record(FILE, [name, length, BLAKE3(bytes)]) for each file, in a fixed
order])`, the file entries of §3.5 under the tree rules, over this document, the table manifest, the eight tables
(§5) and the twelve conformance vector files (§13). The files are compiled into every implementation; a test checks that
the compiled copies are the files on disk and that every `spec/*_vectors.*` file is covered. The start binds the spec
root, so a request made under another spec has another root and another sampler seed.

### 8.7 Disputing the posts: the game

`kanonic_dispute::game`. A dispute is about ONE trench of an accepted stream, or one posted token. It needs no
complete stream: the posts accepted so far are what it is about. The referee derives everything it rules with from
public data: the request, the accepted posts, its own config, and its own authorized starts. It holds the weights of
the ONE rule it ends at: half of one layer, one row of the embedding, or the head.

**A trench's tree** (`kanonic_dispute::layout`). `ops_root_j` is the root of a tree whose shape is a function of the
trench's pass count `T`, the layer count `L` and nothing else. Its nodes, each with its children, left to right:

| node | is | children |
|---|---|---|
| `Ops` | `record(TRENCH_OPS, …)` | `Traces`, `State` |
| `Traces` | `list(TRACES, …)` of `T` items | the two halves of the tree over `Trace(0) … Trace(T − 1)` |
| `Trace(q)` | pass `q`'s trace root (§8.3) | `V0(q)`, `LayerTraces(q)` |
| `LayerTraces(q)` | `list(LAYER_TRACES, …)` of `L` items | the two halves of the tree over `LayerTrace(q, 0) …` |
| `LayerTrace(q, l)` | `record(LAYER_TRACE, …)` | `Mid(q, l)`, `Out(q, l)` |
| `State` | the end state's root (§8.3) | `Pos`, `LayerStates` |
| `LayerStates` | `list(LAYER_STATES, …)` of `L` items | the two halves of the tree over `Layer(0) … Layer(L − 1)` |
| `Span(list, lo, k)` | an inner node of a list's tree: its items `lo … lo + 2^k − 1`, clipped at the count | its two halves |

`q` is a pass's offset in the trench. A half that holds one item is that item. A half whose own second half would
start past the list's end was promoted unchanged (§8.3), so it is its first half, and the navigation skips it. A list
of one item has that item as its only child. A list node's digest wraps its tree's root with its tag and count; the
layout supplies both, so no party states a shape.

**The rule points** are the nodes with no children: `V0(q)` (the leaf of `v_0`), `Mid(q, l)` (of `m_l`), `Out(q, l)`
(of `v_{l+1}`), `Pos` (the end state's position leaf) and `Layer(l)` (layer `l`'s whole state record: its heads,
windows and cache rows are never navigated). A K3-Q rule recomputes each:

| rule point | rule | recomputes it from |
|---|---|---|
| `V0(q)` | `Embed` | the token the pass consumes: an input token, or a posted id |
| `Mid(q, l)` | `LayerAttn` | layer `l`'s state at the trench's start, and `v_l` with the snapshots `v_s` (`s < l`) of every pass `0 … q` of the trench: the rule replays those passes |
| `Out(q, l)` | `LayerFfn` | `m_l` and the snapshots `v_s` (`s ≤ l`) of pass `q` |
| `Layer(l)` | `LayerState` | the same as `Mid` at the trench's last pass: the rule replays the whole trench |
| `Pos` | `Position` | the schedule: `P + (the trench's last pass + 1)` |
| a posted token | `Head` | `v_L` and the snapshots of its drawing pass, the request's sampler fields and seed, the request-local counter (§7.2) |

Every tree input of a rule comes strictly before its rule point in tree order (`Shape::check`). The state at the
trench's start is the previous trench's end state (under `ops_root_{j−1}`), or the request's start state for trench 1.

**The moves.**
0. **A challenge opens** at `Trench(j)`, or at `Token(p)`: the token drawn at pass `p`, its trench's root not
   disputed. The referee checks the request again (§8.4), and refuses a trench the accepted posts do not hold and a
   pass that draws no posted token.
1. **A reveal.** A defender answers the pointed node (first `Ops`) with the digests of its **branches**: the nodes
   four levels below it, or a rule point where one is met sooner; at most 16. The referee recomputes the pointed
   node's digest from them, with the layout's tags and counts. A reveal that does not recompute is void.
2. **A point.** The challenger names one of those branches by its index. A branch that is a rule point ends the
   descent; any other awaits its own reveal. The path only descends, so a descent makes `⌈depth / 4⌉` reveals: at
   most 5 at `T = 1024`, `L = 93`.
   **The token finish.** While a point is awaited, the challenger may instead name a token drawn in this trench.
3. **The evidence.** At a rule point or a token, anyone submits the rule's inputs: each input's values, with the
   other children of every node on its path up to the first node the game already authenticated (the posted root, or
   a revealed digest); and, for a rule that reads state, the layer's leaves at the trench's start with the path of its
   layer root to the previous post's root (or to the request's start state root). The referee derives WHICH nodes the
   rule reads and the previous end state's position; the evidence carries neither. It recomputes the value and
   compares:
   - a different digest (or token) is **fraud**: the claim is false;
   - an equal one means **this challenge is refuted**;
   - evidence that does not authenticate, has another count of inputs, holds a pre-state that is not the previous
     end state's, or leaves the machine's domain is **void**.

**The moves' bytes** (`kanonic_dispute::moves`). No move states a length:
- a reveal is its branches' digests, 32 bytes each, in order;
- the evidence is, for each input in the rule's order, the vector as `hidden_size` i64 little-endian (the trace
  leaf's preimage, §8.3) and then its siblings, 32 bytes each; then, for a rule that reads state, the layer's leaves'
  value bytes in leaf order (§8.3) and the siblings of the layer root's path.

The referee derives each move's exact length from the layout, the transcript and its config
(`Game::reveal_len`, `Game::evidence_len`), and a string of any other length is void before anything is parsed. A
state leaf is parsed by the canonical parsers of §2.5 and §8.2, so a byte string has one reading.

**The outcomes.**
- **Fraud** names the trench, the rule point or token, and what differed: `output`, `state`, `position` or `token`;
  a decision claim's score game (§8.8) names `score`.
- **Refuted** is not a verdict on the claim: another challenge may still convict it.
- **Void is never a ruling.** Nothing changes, and the move stays owed.
- **Void comes before any ruling.** Every check that can make a move or evidence void runs before the rule's value is
  compared, so evidence that is void is never ruled on, whatever value it would recompute to (forged evidence that
  also differs is void, not fraud). This precedence is between OUTCOMES only: among void reasons, which one is named
  (`Invalid`) is a hint, not specified when several apply.
- **Who owes the next move** (`Game::owes`): a defender while a reveal is awaited, the challenger otherwise. Anyone may
  send a reveal or the evidence: each is checked by its content, so every valid one is the same bytes, whoever sends
  it. **A point and a token finish are the challenger's alone.** They are choices, not values a check can test: the
  game takes any revealed branch or drawing pass, and it has no notion of a sender. The embedder accepts them only
  from the challenger whose challenge it is. A point sent by another party, the claim's operator for one, can steer
  the descent to a branch the operator's tree got right and end an honest challenge `Refuted`.
- **The game has no clock.** The embedder enforces each move's deadline and rules on silence. No valid reveal in time
  loses the claim: a posted root with no tree under it has no valid reveal, and only that deadline ends it. A
  challenger that does not move lets its challenge lapse.

**The domain.** A rule is total over the machine's domain, and evidence outside it is refused, typed, before the
operation it bounds: a rule input outside the residual's 32 bits, before any arithmetic (`Invalid::Inputs`); a
pre-state holding a stored key outside the §11 domain, or a convolution window base outside the AF1 range `[−47, 17]`
(§2.5), refused when it is read, before it is authenticated or used (`Invalid::PreState`); a sampled draw past the
32-bit block counter, before the draw (§7, `Invalid::OutOfDomain`). Each is void, never a ruling. Honest evidence is
never void: its inputs are the machine's own values.

**The referee's failure is neither a ruling nor a void** (`RefereeFailure`). The referee could not rule
(`Unavailable`: its weight sources serve no bytes that check, its model does not hold the rule's piece or is of
another config than the game's), or an unwind escaped the referee's run (`Unexpected`: an internal assertion of §11
or another panic, which no party's value reaches on the published checkpoint: a defect). It judges nothing and
changes no game; the same move goes to a referee that can rule. On a backend, only the CPU's run of the rule can give
`Unexpected`: the backend's own failures hand the rule to the CPU, and a failing weight source is `Unavailable` from
either run. The boundary is a panic boundary, so it needs panics to unwind, which is Rust's default: `kanonic-dispute`
refuses to build with `panic = "abort"`.

**Why a false claim loses.**
- An honest challenger replays the posts' own tokens from the start (`replay_posts_kept`) and disputes the first
  trench whose root differs from its own, or the first drawn token that differs where the root agrees.
- A digest changes when anything under it changes. At each reveal the challenger points at the FIRST branch that
  differs from its own, so the descent ends at the first rule point, in tree order, that differs.
- Every tree input of that rule comes earlier in tree order, so it equals the challenger's own value, and so does the
  state at the trench's start (an earlier trench). The challenger's own values therefore authenticate against the
  digests the game has seen: under a matching node it builds the path from its own tree, and above it the transcript
  supplies the siblings.
- The rule recomputes the honest value from those inputs. It differs from the committed digest: fraud.
- A wrong token whose head inputs are the challenger's own is convicted the same way, by the head.

**Why a true claim never loses.** Every committed value is the machine's, so every rule any challenger reaches
recomputes it and the challenge is refuted. Honest evidence authenticates and lies in the domain. Anyone holding the
model can build every reveal and all evidence by replaying the posts, because the machine is deterministic (§0). The
operator's absence therefore cannot lose a true claim.

**What the argument relies on:**
- the referee holds the weights the request's model root commits, for the rule's half;
- the rules' arithmetic is the machine's own code, one implementation. That it computes the function this document
  defines is tested by the conformance vectors (§13), which pin only part of it. It is not proven;
- some honest party replays the posts (the challenger's cost is the machine's);
- a defender produces each reveal: the operator, from the digests it kept, or anyone, by replay;
- a rule costs at most `K` passes of one layer half. An MLA rule derives the cache's `k_pass` and `v` only for the rows
  each step's attention reads (`Model::prepare_lazy_mla`), so its memory grows with the attention set, not the
  context. Its evidence grows with `K` and, on an MLA layer, with the context: the rule reads the layer's whole state.

The game is exercised on the fixture, from the empty start and from an authorized start (§8.4).

**A game as one artifact** (`kanonic_dispute::transcript`). A transcript is a game's target and then the bytes of every
move that counted, in order: the target and a point are a tag byte and a u64 little-endian (`0 ‖ j` a trench, `1 ‖ p`
the token drawn at pass `p`; `0 ‖ index` a point, `1 ‖ p` the token finish), and a reveal and the evidence are their
bytes above. Nothing states a length, so a transcript has one reading. A third party holding the accepted posts and
the one piece of the model the last move needs replays it and reads the game's own ruling
(`transcript::needs`, `transcript::verify`): a transcript that ends in fraud is a portable proof that the claim is
false. Its reveals need no signature: a reveal that recomputes the posted root is an opening of what the operator
posted, whoever relays it. A transcript that does not replay exactly is void.

**What enforces it** (tests in `kanonic_dispute`):
- `play::tests::an_honest_claim_is_never_convicted`: a false challenge at every rule point of every trench and at
  every drawn token, at `K = 1`, 3, 4 and 1000, from the empty start and from an authorized one;
- `play::tests::every_fault_is_convicted_by_the_librarys_own_play`: forged values at the edges (the first and the
  last pass of the first, a middle and the last trench, the first and the last layer, the end state), hidden-state
  faults, substituted tokens, the token finish, and a stream whose reply has not ended;
- `play::tests::every_seed_kind_is_convicted_by_the_librarys_own_play`: every seed kind the machine keeps a hook
  for, the discrete selections among them, each in a trench of passes that consume input tokens;
- `play::tests::refused_and_void_moves_change_nothing`, `no_other_length_is_read` and
  `every_bit_is_bound`: the moves' order, their lengths and their bytes;
- `play::tests::a_defender_needs_only_what_it_kept`: a defender's digests, kept or recomputed from a kept state;
- `play::tests::a_transcript_replays_to_the_games_ruling_and_nothing_else_does`: a game as one artifact;
- `adjudicate::tests`: the rules alone: every honest rule point refuted, each rule's own fault, void evidence, and a
  referee holding one half of one layer;
- `layout::tests`: the layout: its roots against the posts', every reveal, its checker at the fixture's shapes and at
  K3.1 Pro's, and the independent vectors (`posts_vectors_conform`).

### 8.8 The decision claim

A **decision claim** asks the machine to score a bounded answer space at the position after the input. Its request is
its own record, so the token claim's request, root and sampler seed are untouched (within one spec root: a spec
revision changes the start it binds, and so the token request's root and seed):

```text
options  = list(DECISION_OPTIONS, the option ids as u64 leaves)
decision = record(DECISION_REQUEST, [start, tokens(input), options, temperature_q12, client_nonce,
                  state_commit_interval])
```

- The options are **single token ids**: 2 to 8 of them, distinct, each below the vocabulary. Their ORDER is the
  request's and is bound by the request root; it is the order of the score and of the tie-break.
- `temperature_q12` is τ × 4096, the score's τ (`0` = greedy, the one-hot limit). Top-p is not read by a score.
- The claim is **prompt-only**: `n = |input|` passes and no token is drawn. Its posts are the prompt-only trenches of
  §8.5, except the last, which carries the score:

```text
post m   = record(DECISION_POST, [u64_leaf(m), ops_root_m, score])
score    = list(DECISION_SCORE, p_1 … p_k)
```

`p_i` is Q0.16: the probability of option `i` **among the options asked**, in the request's order. It is not a
calibrated probability of the world; the machine certifies its own arithmetic only.

**Their bytes** (`kanonic_dispute::wire::{encode_decision_request, encode_decision_post}`): u64 little-endian, digests
32 bytes, read under §8.4's decoding rules (each count bounded before anything is reserved, no trailing byte):

```text
decision request = DECISION_REQUEST ‖ spec_root ‖ model_root ‖ start state root ‖ n_in ‖ input ids
                   ‖ n_opts ‖ option ids ‖ temperature_q12 ‖ client_nonce ‖ state_commit_interval
last post        = DECISION_POST ‖ m ‖ ops_root ‖ k ‖ p_1 … p_k
```

Each begins with its kind's tag (§12), which is how a reader tells a decision request from a token request (§8.4,
which begins with the spec root) and the last post from a trench post (§8.5, which begins with its index).

**The score** is defined at the claim's last pass (`n − 1`), from that pass's logits `l` (Q9.6, §6.8):

```text
temp_q12 = RNE(2^24 / temperature_q12)            the sampler's inverse (§7.2); 0 is the greedy sentinel
s_i   = mulh_rne(l[o_i], temp_q12, 8)             the sampler's line (§7.2), one rounding
ê_i   = L_exp(sat(s_i − max))                      the machine's table (§5)
p_i   = divRNE(ê_i · 2^16, Σ ê)                    Q0.16, one exact RNE division each
```

`temperature_q12 = 0` is the one-hot limit: the option with the largest logit gets 65536, ties to the LOWER option
index, and the margin is 65536. The **margin** is `max(p) − second(p)`, ties to the lower option index: a derived
signal, never carried.

**Admission.** The request's rules of §8.4, and: 2 to 8 options; no repeated option; every option below the
vocabulary. As in §8.4, admitted exactly when every rule holds; a refusal's hint names one failing rule. The decision
posts' checks are a conjunction too (§8.5): the index, the stream's end, no id before the last post, and the score's
length, range and sum. A score is admissible with one entry per option, each at most 65536, summing to 65536 within the
roundings (`|sum − 65536| ≤ k / 2`).

**The rule point.** A dispute of a decision claim recomputes the head (§6.8) at the claim's last pass from the
trench's authenticated inputs — the token rule's own evidence — and the score above. A vector that differs is fraud;
one that agrees is refuted; evidence that does not authenticate, or a pass other than the last, is void.

**What enforces it** (tests in `kanonic_dispute` and `kanonic_cli`):
- `request::tests::the_decision_check_refuses_each_rule_by_name_and_admits_the_edges`: each rule alone refused with
  its own hint, every pair refused with one of the two, and the edges (two and eight options);
- `posts::tests::an_honest_decision_replays_and_a_forged_score_is_a_divergence`: the honest claim replays; a forged
  score and a forged operations root are each a divergence; the option order binds the score;
- `adjudicate::tests::the_decision_score_rule_refutes_the_honest_score_and_convicts_a_forged_one`: the rule alone, the
  honest vector refuted, a forged one fraud, the pass before the last void;
- `tests/decision.rs::a_decision_claim_is_posted_and_a_forged_score_is_convicted`: through the binary, a forged score
  exits 1 at its post.

**The conformance vectors** (`spec/decision_vectors.json`, made by `reference/decision_vectors.py` from the rules'
text) pin the score's integers: the temperatures, the answer-space sizes, the ties, the greedy limit and the table's
clamp.

**As one transcript.** A score game's transcript is its target — tag 2 and the claim's last pass — then the evidence's
bytes; `kanonic verify --posts DIR --transcript FILE` replays it holding only the head (`transcript::verify_decision`).
The token transcript's tags 0 and 1 are unchanged.

**What it does not cover.** Multi-token options (a word split over several tokens, whose probability is a sequence
product over several passes) are not in this version. The score is a property of the pinned logits, not of the world.

## 9. Prefill

The normative semantics is token at a time: each position runs §6.0 in full, in order. An implementation may
reorder the loops to process a chunk of prompt tokens layer by layer (`Model::step_chunk`), because every layer
advances its state exactly once per token, in token order, and every other quantity of a token depends only on that
token's own values and on the state. The result is identical by construction, not by tolerance.

The chunkwise form of the KDA recurrence (computing a chunk's `S` updates as matrix products) is NOT this function:
it rounds differently and is not bit-identical, so it is not K3-Q.

## 10. Saturating sites

Every place a value can leave its format's range is a named, COUNTED site (`kanonic_machine::sites::Sites`); none is a
silent clamp, and none panics on data. Two classes:

**FORBIDDEN** (must stay zero on honest data; a firing site means the format is wrong for the model, and is a spec
revision, not a warning):
- an AF1 store hitting its exponent clamp (§2.5);
- the KDA state store (§6.4, step 6.4);
- the MLA cache store and the derived `k_pass`/`v` store (§6.5);
- every fixed-grid store (a KF19 rail or an int16 saturation at a named grid: the Q6.9 table inputs that feed SiLU or
  tanh, the norm outputs, the KDA `v` and the gated outputs, the LayerNorm bias sum);
- the P-grid residual (§6.1);
- the E4M3 clamp at ±448 (§4.3).

**ALLOWED** (part of the function; they fire on honest data and are counted):
- a table input clamped to its domain (§5), where the function is flat or the rounding is defined to saturate;
- an L2-norm output rounding to `2^15` (§6.2);
- the MXFP4 cross-block alignment dropping the low bits of a block more than 24 below the top (§4.4);
- the MoE aggregation's alignment floor (§6.6, steps 7 and 10);
- the norm-input floor at `−28` (§6.2).

## 11. Bounds

Every exact intermediate fits its integer type; where a bound depends on the data, the code either asserts it (an
internal invariant) or refuses a party-supplied value that violates it. An internal assertion stops the machine
instead of producing a value (in a referee, the referee's failure, §8.7: never a void); a bound on a stored or
authenticated value makes the state or the rule VOID, never a panic. A sum or product that a value could push past
its type is CHECKED arithmetic, so that an overflow stops the rule the same way in every build and on every backend,
never wraps into a value. The bounds the widths rest on, by the
function that relies on each (`kanonic_machine::ops` unless named):

- **The residual's domain.** Every vector a rule reads (a trace leaf: `v_j`, `m_l`, an AttnRes block) is the residual
  stream, which the machine saturates to 32 bits at every write (§6.1's adds, §6.3's mix). A rule input holding a value
  outside `[−2^31, 2^31 − 1]` is no value any run writes: the evidence is VOID before any arithmetic reads it. Inside
  it, `Σx̂² < 2^75` over K3.1's width, far inside the RMSNorm bound below.
- **A convolution window's base** (§8.1) is a stored value, in the AF1 range `[−47, 17]` or the pre-state is void
  (§8.7). So the four bases a convolution reads (three stored, the pass's own) spread at most 64 above the least of
  them, and the products they scale fit: `acc ≤ 2^103`, `acc · σ ≤ 2^118`. The spread's assertion under 80 and the
  checked products (`conv4_silu_exact`, `conv4_silu`) guard that invariant.
- **The AF1 store** (§4.1, `RawRows::to_af1`) has no bound on the spread of its rows' grids: each row is encoded from its
  own exact value.
- **A regrid's left shift** (`regrid_i128`, the exact move of a value to a finer grid) is below 100 and exact, both
  asserted: an internal invariant of the formats' ranges. A regrid whose result is then SATURATED or clamped, at a
  site whose left shift is not bounded below 100, uses `regrid_i128_sat` instead (where it is bounded, as in
  `to_fixed_i16` and the residual add, the exact regrid gives the same value): exact where the shifted value fits 127
  bits, saturating past it, and total over its arguments, so it gives the rail or the clamp its section defines. Nine
  call sites: the KF19 store (§2.5,
  `kf19_encode_i128`); the Q6.9 conversions of the KDA decay input (`kda_z9`), of the KDA update gate (`kda_beta`),
  of the convolution's sum (`conv4_silu_exact`, `conv4_silu`) and of the router's score (`compute_router_q69`)
  (§6.4, §6.6); the convolution's product on its output grid (`conv4_silu`); the LayerNorm bias on the norm's output
  grid (§6.2, `layernorm_bias`); and the softmax numerator's Q5.10 (§6.3, `softmax_numerators_q510`).
- **The KDA decay input** (§6.4, `kda_z9`): the `f_b` row's dot (`|d| < 2^37 · cols`, on grid `e_r + b_x`, `b_x` the
  AF1 base of `f_a`'s output, in `[−47, 17]`) and `dt_bias` (`|dt| < 2^15`, on grid `e_dt`) meet at the finer grid by an
  exact left shift. A checkpoint is refused at load unless, for every row,
  `e_r + 17 − e_dt ≤ 127 − (37 + bitlen(cols))` and `e_dt − (e_r − 47) ≤ 111`; the shift itself is checked.
- **The KDA q and k convolution taps** (§6.4, `check_conv_tap_exponents`, called by `Model::new`): the L2 input grid
  is `e_min + e_w − 15`, with `e_min` the smallest of the three stored window bases and the current AF1's base, all in
  `[−47, 17]` (§8.1, §2.5). The L2's guard requires it in `[−120, 0]`, so `e_w ∈ [−58, −2]` (`CONV_TAP_E_MIN` to
  `CONV_TAP_E_MAX`); a checkpoint with a q or k tap outside is refused at load. The v tap is NOT bound: it does not
  feed L2, and its product is below `2^118` independently of the tap exponent.
- **The weight exponent bound** (`kanonic_load::weights::check_row_exponents`, `check_block_exponents`): every
  exponent the mappings of §3 yield for a checkpoint, a row's `e_row` (§3.2, the AttnRes product's included) and a
  block's `s` (§3.3), lies in `[−56, 16]` (`WEIGHT_EXP_MIN` to `WEIGHT_EXP_MAX`). A checkpoint with one outside is
  refused where the operand is built: at load, and for a packed expert at its first decode. An all-zero row
  (`e_row = −40`) is inside the range; an all-zero block (`s = −127` and every code 0) has no magnitude and is
  admitted. The range is the measured one of the published K3.1 Pro checkpoint (rows `−39 … −10`, blocks
  `−18 … −3`) with at least 16 binades of margin on each side. **It is the domain the machine's arithmetic is
  specified for:** the bounds of this section are stated for checkpoints inside it, and no site is required to be
  total over the bf16 exponent range. An internal assertion that an admitted checkpoint still reaches stops the
  machine on that model, a trusted input (`SECURITY_CONSIDERATIONS.md` §1.1); it does not produce a value (in a
  referee, the referee's failure, §8.7).

- KF19 wide values `|w| < 2^22`; AF1 values `< 2^22` at the base (`≤ 2^21` wherever §2.5's exponent clamp does
  not bind).
- A dense dot (§4.1, `matmul_bf16`): `|ŵ| < 2^15` and `|x̂| < 2^22` (an AF1 value is below `2^22` at its base; a norm
  output, a fixed-base KF19 vector, reaches the rail `(2^15 − 1) · 2^7`), so `|d| < 2^37 · N`, inside 64 bits for every
  K3.1 width (the widest activation, the dense FFN's 33792, gives `< 2^52.1`).
- An MXFP4 block sum (§4.4, `mxfp4_row_dot`): `< 2^26.4`; aligned and summed over at most `cols / 32` blocks with `Δmax = 24`, inside
  64 bits.
- RMSNorm (`rms_scale_arg`): `Σx̂² < 2^100`, asserted, and `ε̂ < 2^59.4` at the floor grid `−28`, so the isqrt argument
  `RNE(Σx̂² · 2^20 / D) + ε̂` is below `2^121` (a 128-bit isqrt). For a norm that reads an AF1 vector at its exponent
  (`|x̂| ≤ 2^14` wherever §2.5's exponent clamp does not bind, `< 2^15` where it does) it stays below `2^59.42`; NOT for
  the DSA indexer's key LayerNorm, whose centered input (`|c| ≤ 2 · n · 2^14`) can put it near `2^64`, nor for a
  fixed-grid input.
- The DSA score (§6.5, `dsa_score`): `|q̂|, |ŵ| ≤ 32767`, and the stored key `k̂` satisfies
  `|k̂| · H · d · 2^30 < 2^63` (equivalently `|k̂| < 2^63 / (H · d · 2^30)`, which is `2^21` at K3.1, H 32 and d 128).
  The bound is SUFFICIENT for the score to fit 64 bits; the machine does not rely on it for exactness — `dsa_score`
  checks each product, both accumulations and the conversion. It is also the machine's DOMAIN: a stored key outside it
  makes the state, or the referee's pre-state that holds it, VOID — a typed refusal, never a panic.
- `divRNE` and `mulh` results must fit 64 bits (`kanonic_machine::fx::div_rne`, `mulh_rne`); a larger one is a bound
  violation, asserted.

## 12. The normative constants

Every constant this document states, under the name the code gives it. A test (`spec_constants_match_the_code`)
parses this block from the compiled-in text of this document and fails on any entry whose value differs from the
code's, any entry it cannot resolve, and any constant on its list that the block omits.

```constants
AF1_E_MIN = -40
AF1_E_MAX = 24
AF1_BASE_OFFSET = 7
KF19_BASE = -13
KF19_X_MAX = 7
RMS_OUT_GRID = -13
RMS_EPS_E_MIN = -28
RMS_EPS_DEN = 100000
L2_EPS_DEN = 1000000
P_GRID = -16
KDA_STATE_GRID = -16
KDA_SK_GRID = -17
KDA_KN_GRID = -15
SK_RSHR = 14
V_TO_SK_ALIGN = 4
CONV_SILU_GRID = -13
CONV_TAP_E_MIN = -58
CONV_TAP_E_MAX = -2
MLA_CACHE_GRID = -13
MLA_KPASS_GRID = -13
MLA_V_GRID = -13
MXFP8_BLOCK = 32
E4M3_MAX_AHAT = 229376
MXFP4_DMAX = 24
AGG_ALIGN_DMAX = 24
LUT_ENTRIES = 65536
EXPG_MIN = -20480
TEMP_SHIFT = 8
TOP_P_ONE = 65536
SITU_BETA = 4
SITU_LINEAR_BETA = 25
ZERO_ROW_EXP = -40
ZERO_BLOCK_SCALE_EXP = -127
WEIGHT_EXP_MIN = -56
WEIGHT_EXP_MAX = 16
MXFP4_BLOCK = 32
BLAKE3_CHUNK = 1024
MAX_STATE_COMMIT_INTERVAL = 1024
MAX_CLAIM_POSITIONS = 16777216
```

**The hash.** Every protocol hash in this document is BLAKE3 (the tagged ones by §8.3's `H[T]`, the file entries of §3.5
and §8.6, the table manifest). The one SHA-256 in an implementation checks a
third party's artifact against the hash its publisher published (Hugging Face's LFS hash of `tiktoken.model`); it is
never part of what a claim or a key binds.

**The domain tags** (`kanonic_tags`). Every protocol hash begins with one of these strings, hashed as its ASCII bytes.
They follow one grammar, `kanonic:<machine>:<object>:v<N>`; they are unique, prefix-free and at most 55 bytes, so a Merkle node (tag ‖ two 32-byte children) is two compression
blocks. A test (`spec_tags_match_the_registry`) parses this block from the compiled-in text and fails on any entry
whose value differs from the registry's, any entry the registry lacks, and any registry tag the block omits. The
labels are not hashed: they name the format of an output file.

```tags
SPEC = kanonic:k3q:spec:v1
TREE_LEAF = kanonic:k3q:tree-leaf:v1
TREE_NODE = kanonic:k3q:tree-node:v1
FILE = kanonic:k3q:file:v1
MODEL = kanonic:k3q:model:v1
START = kanonic:k3q:start:v1
TOKENS = kanonic:k3q:tokens:v1
INFERENCE_REQUEST = kanonic:k3q:inference-request:v1
SAMPLER_SEED = kanonic:k3q:sampler-seed:v1
TRACES = kanonic:k3q:traces:v1
TRENCH_OPS = kanonic:k3q:trench-ops:v1
TRENCH_POST = kanonic:k3q:trench-post:v1
TRENCH_POSTS = kanonic:k3q:trench-posts:v1
STATE = kanonic:k3q:state:v1
LAYER_STATES = kanonic:k3q:layer-states:v1
KDA_LAYER_STATE = kanonic:k3q:kda-layer-state:v1
KDA_HEADS = kanonic:k3q:kda-heads:v1
CONV_WINDOWS = kanonic:k3q:conv-windows:v1
MLA_LAYER_STATE = kanonic:k3q:mla-layer-state:v1
MLA_CACHE = kanonic:k3q:mla-cache:v1
TRACE = kanonic:k3q:trace:v1
LAYER_TRACES = kanonic:k3q:layer-traces:v1
LAYER_TRACE = kanonic:k3q:layer-trace:v1
DECISION_REQUEST = kanonic:k3q:decision-request:v1
DECISION_OPTIONS = kanonic:k3q:decision-options:v1
DECISION_SCORE = kanonic:k3q:decision-score:v1
DECISION_POST = kanonic:k3q:decision-post:v1
label::MODEL_COMMITMENT = kanonic:k3q:model-commitment:v1
label::CLAIM_SERVE_PATH = kanonic:k3q:claim-serve-path:v1
```

## 13. Coverage, and what is open

**What the conformance vectors pin.** Each file is generated by an independent reference written from this
document's text (`reference/*_vectors.py`; Python, exact integers), and the machine's tests read it:

| file | pins |
|---|---|
| `kf19_vectors.txt` | §2.5 the KF19 encoding of a value (`I`) and of a quotient (`D`); the bytes of KF19 vectors are pinned by `state_vectors.json` |
| `decode_vectors.txt` | §3.2–§3.3 the weight decode (f32 to bf16, the per-row grid, MXFP4 packed, its scale byte `0xFF` included, and dense) |
| `commit_vectors.json` | §3.5 the checkpoint commitment (file entries, slices, the model root) and §8.6 the spec root |
| `dsa_vectors.txt` | §6.5 the DSA score, the selection and its threshold form |
| `router_vectors.txt` | §6.6 steps 1–4: the router's scores (the Q6.9 value before its clamp included), selection and weights |
| `sampler_vectors.txt` | §7.2 the ChaCha20 block, top-p and the draw, from the numerators; §7.1–§7.2 the temperature path, from the request's `temperature_q12` and the Q9.6 logits (the inverse temperature, the scaling, the numerators, the greedy arm with its ties, the clamp at the table's domain) to the token, and the temperatures a request refuses |
| `state_vectors.json` | §8.2 the state's bytes and roots (read through `commit_serialized_unchecked`, a second implementation; the game's own `commit_state` is tied to it by the machine's tests); the §11 key domain at K3.1's indexer shape, read through the checked `commit_serialized` (states inside it, at its edge, and one key past it); the game's pre-state reader and the start-state reader do not call it, they share its predicate (`dsa_key_in_domain`), so the records pin the predicate's edge, not those readers |
| `tree_vectors.json` | §8.3 the tree rules: value leaves, inner nodes, record and list roots, paths |
| `trace_vectors.json` | §8.3 the trace leaf, the layer record and the trace root |
| `request_vectors.json` | §7.1 the request's temperature and top-p as the machine's parameters; §7.2 the sampler seed; §8.4 the start, the request, and the request's bytes; §8.8 the decision request and its last post: their roots and bytes |
| `posts_vectors.json` | §8.5 the posts: a trench's operations root, a post's root and bytes, the root derived over the posts, and the stream's checks (at a refused post, every check that fails); §8.7 the layout of a trench's tree: every node's digest, children and branches, the paths, and what a rule's evidence is made of |
| `decision_vectors.json` | §8.8 the decision score: the Q0.16 probabilities and the margin over single-token options, the temperatures, the answer-space sizes, the ties and the greedy limit |

**The eight tables (§5)** are pinned entry by entry by `reference/lut_vectors.py`, which reads the blobs themselves
and writes no vector file. `sh reference/check.sh` runs every reference but the two tokenizer ones (they need the publisher's files): each regenerates its file, byte-identical to
the one here, and the table check and the BLAKE3 check pass.

**What no vector file pins** (covered by the machine's unit tests and the end-to-end demo test, but by no
independent reference in this repository):
- the AF1 store and the Q1.15 scaling (§2.5);
- the embedding read and the residual add (§6.0–§6.1);
- the products (§4);
- the norms (§6.2);
- the AttnRes mix (§6.3);
- the KDA step (§6.4);
- MLA attention (§6.5, steps 1–4 and 6–8);
- the experts and the MoE tail (§6.6, steps 5–10);
- the dense FFN (§6.7);
- the head (§6.8);
- request admission's refusals (§8.4: the vectors hold admitted requests only);
- the moves' and the transcript's bytes (§8.7);
- the decision posts' checks (§8.8: the vectors hold their roots and bytes).

A full forward pass on a fixed input is not pinned by an independent reference either.

**The game (§8.7)** is argued in prose and tested on the fixture. The argument is not machine-checked.

**Open defects:** `docs/limits.md` lists them.
