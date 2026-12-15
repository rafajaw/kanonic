# K3-Q in Lean 4

This is the Lean formalization of the specification (`../spec/K3Q-SPEC.md`):
the spec's normative functions are defined here and
their laws and composition are proved. The Rust machine is **not** linked by a
proof — no refinement, no extraction. The shipped machine stays anchored to the
spec by the conformance vectors and the independent references.

## Building without installing anything on the host

The toolchain (elan + Lean 4.36.0 + mathlib) lives **only** in a Podman image.
Nothing is installed on the host: `lean`, `lake` and `elan` are absent from the
host's `PATH`, and the package/build cache (`lean/.lake`, several GB) is
gitignored.

```sh
# once: build the image (downloads elan, Lean 4.36.0 and mathlib's cache)
lean/docker/build.sh

# then, from the repository root:
lean/docker/lake.sh build          # compile the whole development
lean/docker/lake.sh env lean K3Q/Primitives.lean   # type-check one file
```

Every file is a Lean `module` with `public import`s and a `public section`;
the definitions an exported theorem unfolds carry `@[expose]`. Without these
the module system keeps imported declarations private and rejects exported
definitional proofs.

**The conformance files** (`conformance/*.lean`, not imported) evaluate the
definitions on the vector files: `lean/docker/lake.sh env lean
conformance/WireVectors.lean`, run from `lean/`. Each prints one line per record
family and EXITS NONZERO when any record differs, a family's count differs from its
LITERAL expected count, a known-tag line has the wrong number of fields, a tag is
unrecognized, or a record is unreadable (`verdict`; the counts are the vectors'
pinned records, written in each reader). A run counts only with exit 0. `KF19EncodeVectors` gates `I`
and `D` separately; `SamplerVectors` gates `V` and `R` separately and checks the `T`/`N`
framing. What a run does NOT catch: a deletion balanced by a duplication of another
valid record in the same family (the byte-level pins cover file identity).

The text readers share one dispatch rule (`K3Q/TextVectors.lean`): trim the line's
outer whitespace, treat a blank (including whitespace-only) or `#`-comment line as the
file's framing, and split the remaining fields on spaces. An INDENTED record is therefore
a record, not a blank line; an indented unknown tag, a tag alone, or an owned record with
a missing or extra field exits 1 with `file:line: tag: reason` (the same shape on value
and arity failures). Owned fields are parsed where they are owned: Router `T`'s
renormalization flag is exactly `0` or `1`, and a hashed DSA `K` row still parses its
`τ` as a signed integer even though the threshold is not evaluated there. The readers also
gate each required partition with its own literal count, independently of the family total:
Decode's 10 zero rows, Router's 510 small-`moeSel` selections of 518, DSA's 8 hashed
selections of 288, State's 12 inside and 12 outside domain records of 24, and the posts'
2 groups of exactly 3 trenches (the group-shape control refuses both an added empty group
and a 2 + 4 split of the same 6).

The checked state view takes ONE named layout (`MlaLayerLayout`: `c_kv`, `k_rot`, row
count, and an indexer with positive head count and key width); it derives the structural
widths from it, tests each indexed row's named key at that layout's geometry, and leaves a
plain two-part row with no key. The indexed-key walk consumes `c_kv`, `k_rot` and the key
in ONE pass over the flat cache (each key component visited once), and refuses an incomplete
triple or a leftover part. The two-row indexed fixture (widths 1/2/64, H=64, its
second row's non-key part `2^21`) recovers all six parts exactly; a `±2^21` second key is
refused at H=64/d=64 and parses at H=32/d=64, `2^16` parses, a missing final key part
(trailer intact) and an extra byte are refused, and a first-row-only checker is shown to
accept the bad second-row key that the full walk refuses (`STATE_LAYOUT_CONTROLS: 19 cases`).

Also: `K3Q/DsaSorted.lean` (`selectDsaTopKBySorting`, proved equal to
`dsaTopK` by `selectDsaTopKBySorting_eq`: the 8 long DSA selections are checked by
VALUE, their `τ` still not evaluated); `storeKF19` and `storeKF19Div` in `Encoder.lean`
(the rail's stored value, compared with a literal written in `KF19EncodeVectors.lean`:
the records carry only `SAT+`/`SAT-`); `parseStateChecked` in `StateParse.lean` (the
§11 key domain, under the premise that the indexer's `H` and `d` are positive, as a
validated config gives: `isKeyInDomain 0 d k` is true, where Rust refuses zero heads).

The pinned versions are `lean/lean-toolchain` (`leanprover/lean4:v4.36.0`),
`lean/docker/Dockerfile` (`LEAN_VERSION=4.36.0`, `ELAN_VERSION=4.4.0`) and
`lean/lakefile.toml` (mathlib `v4.36.0`). Keep them equal.

## Trust base

The proofs trust:

* Lean's kernel;
* **BLAKE3** — assumed collision resistant. It is modelled as an opaque
  `blake3 : List UInt8 → Digest`. Global injectivity on all byte lists is
  **impossible** (a 32-byte codomain), and "a collision exists somewhere" is
  already true by cardinality. The comparison-derived statements are
  `valueLeaf_eq_or_collision` and `innerNode_eq_or_collision` (a collision on
  the two tagged encodings actually compared) and
  `listRoot_eq_inputs_or_collision` (equal list-root inputs, or a collision on
  those inputs). The tree/list/state injectivity theorems remain **conditional**
  on the injectivity idealization. The tree case is **unconditional** and
  LOCATED: the path structure in `TreeExtract.lean` (`root_eq_or_TCol`) plus
  `toTree_sameShape` and `toTree_inj` give `tree_eq_or_TCol` — equal roots on
  equal-length lists, with different lists, give the two trees and a `TCol` on
  them: a node whose two children's roots are distinct pairs with equal
  `TREE_NODE` digests. The state level is `stateRoot_eq_or_TCol`: equal state
  roots on different states (positions and layer counts below `2^64`) expose a
  `StateCmpLocated` among the compared record, inner-node, position-leaf and
  list-root-input encodings, or the located tree node. A digest-only form,
  whose colliding digests are tied to nothing, is true of every function by
  pigeonhole: none is stated.
  `u64LE_inj` (in `ListRoot.lean`) is **bounded** to positions below `2^64`.
  There is no hidden injectivity axiom. For EVALUATION only, `blake3` carries an
  `@[implemented_by]` implementation of BLAKE3's hash mode (`K3Q/Blake3Impl.lean`,
  checked against the BLAKE3 team's 35 official vectors by
  `conformance/Blake3Vectors.lean`): the kernel never unfolds it, so no proof uses it
  (`#print axioms` is unchanged); it lets the conformance files evaluate the
  commitment definitions on the vectors.
* the **LUT data** — the eight tables are data, not computation; their values
  are anchored independently by `../reference/lut_vectors.py`.

Its scope is the spec's functions and encodings. The GPU kernels, the LUT values
and BLAKE3 are checked elsewhere (the kernels' emulation against the machine, the
independent references, the official BLAKE3 vectors); the game's rules are stated in
spec §8.7.

**What the conditional theorems are worth.** Global injectivity of a 32-byte hash
is FALSE, so a theorem whose hypothesis is `Function.Injective blake3` holds of any
conclusion: the `*_binds` and `*_inj` theorems state what would hold under that
idealization, and a seed that drops a field cannot make one of them fail for a
reason of the real function. Only the comparison-derived statements (a collision
between the two encodings actually compared, `Collision.lean`, the LOCATED
`tree_eq_or_TCol` and `stateRoot_eq_or_TCol`) say something about BLAKE3 itself;
the request, post, derived, trace, operations, spec and model roots have the
conditional form only.

## What is proved

`K3Q/Primitives.lean` (spec §2) — compiled, no `sorry`:

| name | statement |
|---|---|
| `rneDiv_spec` | `rneDiv n d` is nearest and even at an exact half |
| `rshr_zero` | `rshr x 0 = x` |
| `rshr_mul_pow` | an exact multiple of the quantum survives: `rshr (x·2^s) s = x` |
| `regrid_self`, `regrid_of_ge`, `regrid_of_lt` | the grid move is exact when `from ≥ to`, one `rshr` otherwise |
| `satW_lower`, `satW_upper`, `satW_eq_of_mem`, `satW_idem` | the `w`-bit clamp's range and idempotence |
| `regridSat`, `regridSat_of_fits`, `abs_regridSat_le` | spec §11's saturating regrid (`regrid_i128_sat`): the exact `regrid` wherever it fits 127 bits, `±(2^127 − 1)` past it |
| `satW_regridSat` | a `w`-bit store, `w ≤ 127`, gives the same value through `regridSat` as through `regrid` |
| `divRNE_spec` | `divRNE n d k = RNE(n·2^k/d)` is nearest |
| `isqrt_witness` | `r² ≤ v < (r+1)²` |
| examples | the spec's own `rshr(−3,1)=−2`, `rshr(−1,1)=0`, `rshr(3,1)=2`, `rshr(1,1)=0` |

`K3Q/KF19.lean` (spec §2.5) — compiled, no `sorry`:

| name | statement |
|---|---|
| `kf19Exp_le_seven` | for `n < 2^22` the canonical exponent is `≤ 7` |
| `kf19Mag_lt` | the canonical mantissa fits 15 bits (for every `n`) |
| `kf19Mag_ge` | if the exponent is positive the mantissa is `≥ 2^14` (the exponent is the smallest that fits) |
| `kf19Mag_mul` | reconstruction: `kf19Mag n · 2^exp = n` when `2^exp ∣ n` |
| `kf19_split_spec` | the four canonical-split properties together |
| `KF19.value_abs_lt` | a canonical pair's wide value fits 22 bits |

`K3Q/Bytes.lean` (spec §2.5, §8.2) — compiled, no `sorry`: little-endian bytes
(`bytesToNat_bytesLE`: `len` bytes denote `P % 256^len`) and signed 16-bit
(`i16Decode_i16LE` on `[−32768, 32768)`).

`K3Q/StateBytes.lean` (spec §8.2) — compiled, no `sorry`: i32LE, the KDA/MLA
layer byte records, `serializeState` in the spec's order, its exact byte length,
and the trailing `pos` + zeros.

`K3Q/Forward.lean` (spec §6.4–§6.8) — compiled, no `sorry`: SiTU-GLU, the KDA
convolution/decay gates/sk/delta/update/output (with zero-state and
zero-query laws), the MLA accumulator/logit, the MoE weight (nonnegativity), and
the head's Q9.6 logit with `toFixedI16`'s idempotence.

`K3Q/Head.lean` (spec §6.8) — compiled, no `sorry`: the head as a composition, `hf = mix(…)`, the final RMSNorm onto
base `2^−13`, each `lm_head` row's exact dot moved to Q9.6 (`headLogits`, `head`); one logit per row
(`headLogits_length`); over the weight domain and a hidden width of at most `2^16`, every logit fits i64
(`headLogit_fits_i64`, `headLogits_fit_i64`: the machine's `to_fixed` asserts it); a worked example equal to the
machine's own outputs (`head_example`, one row through a left shift).

`K3Q/Dense.lean` (spec §6.7) — compiled, no `sorry`: the dense FFN as a composition (`denseFfn`: the gate and up
products stored as AF1 (`matRows`, `af1StoreRows`), SiTU-GLU of their Q6.9 reads (`af1ToQ69`), stored as AF1 from
`2^−21`, the down product stored as AF1); one output per `down_proj` row, every output below `2^22`
(`denseFfn_length`, `denseFfn_abs_lt`); a zero input gives the all-zero AF1 vector given `L_tanh4(0) = 0`
(`denseFfn_zero`); a worked example equal to the machine's own output, the six table values it reads as hypotheses
(`denseFfn_example`).

`K3Q/Compose.lean` (spec §6.0, §9) — compiled, no `sorry`: the token step and
the two chunk orders, the structural facts (a layer advances its state once per
token; outputs depend only on the token and that state), and
**`layerMajor_eq_tokenMajor`**: layer-major equals token-at-a-time. It is proved
for an ARBITRARY step function `f : α → σ → α × σ`; no module passes a K3-Q layer
to it, so it is the fold identity §9 relies on, not a theorem about K3-Q's layers.

`K3Q/Serialize.lean` (spec §2.5) — compiled, no `sorry`: the KF19 serializer
(mantissas i16 LE then the 3-bit exponent block), its length
`2n + ⌈3n/8⌉`, and **`serializeKF19_injective`** — the bytes have exactly one
reading on canonical vectors. A canonical pair is §4.1's (`canonicalPair_iff_KF19`:
exactly the `KF19` structure's pairs, `|m| < 2^15` and `2^14 ≤ |m|` when `x > 0`).
The i16 and 3-bit ranges alone, which every decoded pair meets, would make the parser's
"non-canonical pair" refusal (and `parseState_mla_canonical`) say nothing; 100 of the
vectors' 210 refusals depend on the canonical form. **Conformance**
(`conformance/KF19Vectors.lean`, not imported): `spec/state_vectors.json`'s 216 KF19
serializations and 360 parses (210 of them refusals) all equal.

**Conformance of the weights' decode** (`conformance/DecodeVectors.lean`, not
imported): §3.2's dense row quantization (`bf16Decode`, `rowGrid`, `quantizeElem`;
the row scaled by `2^133` onto grid 0, exactly) equals all 507 `Q` records of
`spec/decode_vectors.txt` (non-finite words refused; 10 zero rows at the spec's
`e_row = −40`, which `rowGrid` states), and §3.1's MXFP4 unpacking (`unpackByte`,
`mxfp4Scale`) all 113 `U` records; the nibble order has no law (seeded high nibble
first: 101 of 101 differ). The `F` records: `f32ToBf16` (`K3Q/Decode.lean`, the
machine's `f32_to_bf16` as written: NaN kept with the quiet bit, else the increment
trick), with `trick_rne` and `f32ToBf16_rne` (off NaN, the sign and the magnitude
rounded half-even at 16 bits), equals all 600 (the vectors hold no NaN).
**`f32ToBf16_value`** states §3.3's "f32 → bf16 by RNE" at the VALUE: for a normal f32
whose rounding does not overflow, the bf16 decodes to the f32 significand rounded
half-even at 16 bits, with its sign, on the grid `E − 134` (the carry into the exponent
included; `bf16Decode_word` decodes a composed word); the edge
`f32ToBf16_max_overflows` shows the overflow hypothesis is needed (`0x7F7FFFFF` rounds
to infinity); `f32ToBf16_subnormal` covers the subnormal inputs (exponent field 0): on
bf16's grid `2^−133` the result is `RNE(M / 2^16)` units with the sign, still subnormal
or carried into the first normal binade.

**Conformance of the MoE router** (`conformance/RouterVectors.lean`, not imported,
`L_sig` read from `spec/luts/L_sig.bin`): `routerScore` equals all 510 `C` records of
`spec/router_vectors.txt`, `routerBias` (§6.6 step 2, `K3Q/MoE.lean`; no law: a bias
seeded onto grid −14 differs on 244 of 260) all 260 `B` records, and the selection in rank order with its weights
(`moeSel`, `dsaRank`, `moeWeights`) all 518 `T` records, 510 of them through `moeSel`
itself and the 896-expert ones through an array-backed twin proved equal
(`biasedArr_eq`); a run counts only with exit 0. A selection seeded to ignore the bias
keeps every law and differs on 387 of 518. `L_sig` is 0 at both −32768 and −32767
(and 32767 at both rails above), so the clamp's rails are not visible through `r`.

**Conformance of the DSA indexer** (`conformance/DsaVectors.lean`, not imported):
`dsaIn16` equals all 394 `I` records of `spec/dsa_vectors.txt`, `dsaScore` all 400 `S`
records (in i64, or out of it where the vectors say `NONE`), and `dsaTopK` all 288 `K`
selections and their `τ` (`dsaTau`, `K3Q/DsaThreshold.lean`); the 8 selections written as
a BLAKE3 hash (2,048 to 4,096 positions) are checked by VALUE through
`selectDsaTopKBySorting` (`K3Q/DsaSorted.lean`, proved equal to `dsaTopK`) and their
BLAKE3; their `τ` is not evaluated.

`K3Q/ModelRoot.lean` (spec §3.5, the checkpoint commitment) — compiled, no `sorry`: the
file set (`inFileSet`, `fileSet`: `config.json`, the index, every `.safetensors`, in
byte-wise ascending name order; `fileSetOk`: `config.json` and one `.safetensors`
required) and `model_root = list(MODEL, the file set's entries)` (`modelRoot`, over
`SpecRoot.lean`'s `fileEntry`); `modelRootOf_binds`: under the one assumption, equal
model roots have equal entries, file by file and in order (names, lengths, BLAKE3s).
**Conformance** (`conformance/CommitVectors.lean`, with the evaluation-only BLAKE3): all
of `spec/commit_vectors.json` but the verified slices: 28 hashes, 18 file entries, 3
spec roots, 4 model roots with their file sets' selection and order, and the 111
verified slices: `Blake3Impl.openSlice` (the covering chunks and the sibling chaining
values, in pre-order) and `Blake3Impl.verifySlice` (the range's bytes, or a refusal)
equal the vectors, and 305 tampered openings are refused (a changed chaining value,
covered bytes one short, an extra chaining value: accepting leftovers would pass every
positive vector and is caught by the last only). **Not every record is read by Lean**:
`request_vectors.json`'s temperatures, top-ps, sampler seeds and decision records,
`posts_vectors.json`'s trees, shapes and post bytes, and the 8 hashed DSA selection
records' `τ` are pinned by the Rust tests alone.
The selection,
the order and the tag have no law: each seeded (the index dropped; descending; tag
`v2`) keeps every law and differs on 2, 4 and 4 of the 4 model roots.

`K3Q/StateRootOf.lean` (spec §8.3, the state BY LAYER from its bytes) — compiled, no
`sorry`: `stateRootOf` builds the state root from `StateBytes` (`S` cut into its
heads' `[dk][dv]` blocks; each window's leaf its KF19 vector then its base, the base
travelling with its window unlike §8.2's grouping; each MLA position's leaf its parts;
the layers interleaved back into model order by their kinds, `interleave_length`).
**Conformance** (`conformance/StateVectors.lean`): all 60 states' bytes read back, the
214 malformed variants are refused, and all 60 roots equal `stateRootOf` on the parsed
bytes. A window leaf with its base first, or the layers left un-interleaved, keeps every
law and differs on 51 and 31 of the 60.

`K3Q/StateRootBinds.lean` (spec §8.3) — compiled, no `sorry`: **the state root binds the
state's bytes** (`stateRootOf_binds`): under the one assumption, two states that fit one
shape (whose layer kinds, heads and MLA parts are the shape's) and have the same
`stateRootOf` are the same state: the position, every KDA layer's `S` and windows,
every MLA cache. On the way: `stateRoot_inj`, `interleave_inj`, `flatMap_i32LE_inj`,
`flatMap_serializeKF19_inj`, `kdaRootOf_inj`, `mlaRootOf_inj`. With `StateParse` and
`StateConverse`, a state's bytes, its parse and its root are one object. Seeded: the
windows left out of a KDA record, or the position out of the state record, make the
theorem false and it fails (and the state vectors differ, 51 of 60 each).

`K3Q/RootsBind.lean` (spec §8.4–§8.5) — compiled, no `sorry`: **every root binds its
content**, under the one assumption with u64 fields below `2^64` and lists shorter than
`2^64`: `tokensRoot_binds`, `startRoot_binds`, `requestRoot_binds` (every field, the
nonce included), `postRoot_binds`, `derivedRoot_binds`, `traceRoot_binds`. With
`opsRoot_binds`, `stateRootOf_binds`, `modelRootOf_binds` and `specRoot_binds`, a party
that matches a posted root has committed to exactly the content the spec names, under
the injectivity idealization (which is false of any 32-byte hash: see the trust base).
A request without its nonce field, or a post without its index, is seen by the roots
conformance (it differs); the theorems' proofs break by shape, not for a reason of the
real function.

`K3Q/OpsRoot.lean` (spec §8.5, a trench's operations root) — compiled, no `sorry`:
`ops_root_j = record(TRENCH_OPS, [list(TRACES, the trench's trace roots), C_j])`
(`opsRoot`; `Commit.lean`'s `postRoot` took it as given) and `tokens(ids)`
(`tokensRoot`); `opsRoot_binds`: under the one assumption, equal operations roots have
the same trace roots, pass by pass, and the same end state. **Conformance**
(`conformance/RootVectors.lean`, with the evaluation-only BLAKE3): every record of
`spec/trace_vectors.json` (5 leaves, 3 layer records, 5 whole trace roots over the
reference's generated stages), the 3 start roots and 6 request roots of
`spec/request_vectors.json`, and the 6 trenches' operations, post and derived roots of
`spec/posts_vectors.json`. Two seeds keep every law and are seen by the vectors only:
the TRACES tag `v2` (6 of 6 trenches) and `traceRoot`'s fields swapped (5 of 5).

**Conformance of the tree rules** (`conformance/TreeVectors.lean`, not imported, with the
evaluation-only BLAKE3): `valueLeaf`, `innerNode`, `tree`, `recordRoot`, `listRoot` and
`openRoot` equal every record of `spec/tree_vectors.json` (10 leaves, 1 node, 17
Merkle trees, 6 records, 8 lists, 68 paths). The domain tags have no law: a node tag
seeded to `v2` keeps every law and differs on 95 of the 110 records.

**Conformance of the encoder** (`conformance/KF19EncodeVectors.lean`, not imported):
`encodeKF19` equals `spec/kf19_vectors.txt` on all 44,238 `I` records (an
exact-rational encoder written from the format text: the boundaries `2^(15+x)` ±3 at
every `x`, the carry window, random values on shifted grids, the rail), and
`encodeKF19Div` (`K3Q/Encoder.lean`: the machine's `kf19_encode_div`, the exact quotient
`n·2^k/d`, with its first-fit specification `encodeDivFrom_spec` and
`encodeKF19Div_one`: at `d = 1` it IS `encodeKF19`) all 40,000 `D` records.

`K3Q/Packing.lean` (spec §2.5) — compiled, no `sorry`: the 3-bit exponent
packing as a base-8 integer, the round-trip `unpackDigits_pack`, the fit
`packDigits_lt` (`pack xs < 8^n`), and the byte length `⌈3n/8⌉`.

`K3Q/MXFP4.lean` (spec §3.3) — compiled, no `sorry`: the packed byte's two
nibbles (low first), the nine doubled codes, `mxfp4Nibble_mem` (no byte decodes
outside the format), and the scale `s = u − 127`.

`K3Q/FakeQuant.lean` (spec §3.3, a routed expert stored dense) — compiled, no
`sorry`: the block scale `s = ⌈log2(amax/6)⌉` is the ONLY integer with
`3·2^s < amax ≤ 6·2^s` (`mxScale_spec`, `mxScale_unique`, `mxScale_least`); the
doubled-level rounding is a nearest level for every input, the LARGER one at each
of the seven midpoints, monotone, and 12 from 12 up (`roundDoubled_*`); every
code is one of the packed format's (`fqElem_mem`), so dense and packed storage
give one operand set; each element's value `code·2^(s−1)` is a NEAREST point of
its block's grid (`fqElem_nearest`, `fqBlock_nearest`); no element of a block
reaches the clamp (`fqBlock_no_saturation`), the block's largest lies in `(6, 12]`
doubled (`fq_amax_range`); an all-zero block has scale `−127` and codes `0`
(`fqBlock_zero`). **Conformance** (`conformance/FakeQuantVectors.lean`, not
imported: `lake env lean conformance/FakeQuantVectors.lean`): the definitions,
evaluated on every `X` record of `spec/decode_vectors.txt` (the independent
reference the machine's `mxfp4_fake_quant` is tested against), give its codes
and scales: 380 of 380.

`K3Q/ALog.lean` (spec §3.4) — compiled, no `sorry`: the KDA decay constants are
refused EXACTLY when a layer has fewer than `num_heads` words, a padding word is
not zero (`±0`), or a kept word is non-finite (`aLogConsts_eq_none_iff`);
otherwise there is one per head (`aLogConsts_length`), the `L_alog` entry at the
head's own 16-bit word (`aLogConsts_getElem`, `aLogConsts_index_eq`), in
`[0, 32767]` when the table's entries are (`aLogConsts_range`; the entries are
data, the trust base).

`K3Q/MXFP8.lean` (spec §4.3) — compiled, no `sorry`: the E4M3 levels in `Â`
units (`IsE4M3`: `m · 2^i`, `m < 16`, `i = 0` or `8 ≤ m`, at most 229376); the
machine's rounding to a multiple of the binade's step `2^max(⌊log2 y⌋ − 3, 0)`,
ties to even, IS an E4M3 level for `0 ≤ y ≤ 229376` (`e4m3Round_isE4M3`), a
NEAREST one among all of them (`e4m3Round_nearest`: every level is a multiple of
the step or below `8 · 2^k ≤ y`), even at an exact midpoint
(`e4m3Round_tie_even`), and never reaches the clamp (`e4m3Round_no_clamp`); the
rational RNE is nearest among all integers (`rneQ_nearest`); the block scale
`⌈log2(amax/448)⌉` is the only integer with `224 · 2^s < amax ≤ 448 · 2^s`
(`mx8Scale_spec`, `mx8Scale_unique`); inside a block nothing reaches the
forbidden clamp (`mx8_no_saturation`) and every element is `±` a level
(`mx8Elem_isE4M3`).

`K3Q/Align.lean` (spec §4.4) — compiled, no `sorry`: the block grid
`(s_w − 1) + (s_a − 9)`; the row's alignment to `e_acc = E − Δ`: an all-zero row
is `(0, 0)` (`alignRow_zero`); no nonzero block moves left by more than `Δ`
(`alignRow_shift_le`); EXACT when every nonzero block is within `Δ` of the top
(`alignRow_exact`: `acc · 2^e_acc = Σ S_k · 2^g_k`); otherwise within half a
quantum of `e_acc` per nonzero block (`alignRow_error`). Its magnitude (spec §11): a right shift never grows a value
(`abs_rshr_le`), so the accumulator over `n` blocks of magnitude at most `B` is at most `n · B · 2^Δ`
(`alignRow_abs_le`), below `2^60` at 512 blocks and `Δ = 24` (`alignRow_fits_k31`). A block whose sum is zero changes
nothing whatever its grid (`alignRow_zero_block`): spec §11's all-zero block (`s = −127`) is admitted outside the weight
domain because it reaches no arithmetic.

`K3Q/TopP.lean` (spec §7.1–§7.3) — compiled, no `sorry`: a `temperature_q12` in
`[1, 2^25)` has a positive inverse and `2^25` rounds to the greedy sentinel 0, why
it is refused (`tempInv_pos`, `tempInv_at_refusal`); `θ ≤ D` for
`top_p_q16 ≤ 2^16`, `θ = D` at `2^16`, `θ ≥ 1` when `D ≥ 65535`; the draw order
(numerator descending, index ascending) is a strict total order on distinct
indices (`orderLe_antisymm`) and `drawOrder` a sorted permutation, so it is
canonical; the kept prefix is the SHORTEST non-empty one reaching `θ`
(`keptLen_sum_ge`, `keptLen_minimal`); `pick` is the FIRST position whose
cumulative sum exceeds `r` (`pick_spec`), inside the kept prefix
(`draw_in_kept`); a valid reply is prefix-closed, nothing valid extends an ENDED
reply (`ended_no_valid_extension`), and an empty reply ends only at
`max_output_tokens = 0`. **Conformance** (`conformance/SamplerVectors.lean`, not
imported): the ChaCha20 block equals RFC 8439 §2.3.2's, and the selection
(`topPThreshold`, `drawOrder` through `drawOrder_eq_array`, `keptLen`,
`drawIndex`, `pick`) reproduces the 735 `V` and `R` records of `spec/sampler_vectors.txt` (its 324 `T` and 3 `N`
records, the temperature path, are read by Rust only)
(the independent reference from the spec text).

`K3Q/Opening.lean` (spec §8.3, openings) — compiled, no `sorry`: each step's
direction DERIVED from `(index, count)` (`stepDir`: a right child, a left child,
or the promoted odd last node, skipped); the parent of `xs[i]` in `pairUp xs` is
`xs[i]` with its derived sibling (`pairUp_getElem`); the honest opening
recomputes the root of every non-empty list (`openRoot_complete`); under an
injective `blake3`, an opening that recomputes the root opens the COMMITTED leaf
(`openRoot_binding`); an accepted opening carries exactly the derived number of
siblings (`openRoot_length`), so a path of another shape is refused.

`K3Q/StateParse.lean` (spec §8.2, the parser) — compiled, no `sorry`: the inverse
of `serializeState` under the SHAPE the verifier derives from its config (per KDA
layer `|S|` and the nine windows' widths, per MLA layer its cache vectors'
widths), in §8.2's order (every KDA layer's `S`; then per KDA layer the nine
windows, then the nine bases, `pWins`; then the MLA caches; then the trailer).
This is not the per-layer LEAF-VALUE layout of §8.3/§8.7 (`serializeKda`/`pKda`, which
the evidence uses): in that order, 0 of the vectors' 51 states with KDA layers would
read back; in §8.2's, 60 of 60 do (`conformance/StateVectors.lean`, with the 214
malformed variants refused). Its laws: each piece's parser reads exactly its serializer's bytes
(`pI32_append`, `pKF19_append`, `pMany_append`, `pSeq_append`); a state that
fits the shape round-trips (`parseState_serialize`); trailing bytes are refused
(`parseState_append_ne_nil`); every KF19 pair of a parsed MLA cache is canonical
(`parseState_mla_canonical`); an i32 in range round-trips (`i32Decode_i32LE`).

`K3Q/Config.lean` (spec §1, the layers) — compiled, no `sorry`: the layer kinds
from the one-based lists are accepted EXACTLY when every layer is in exactly one
of them (`layerKinds_eq_some_iff`), always when `kda_layers` is absent (the
complement, `layerKinds_absent`); then layer `l` is MLA iff `l + 1` is listed
(`layerKinds_getElem`); an accepted DSA list names exactly the MLA layers
(`dsaOk_mla`); at K3.1 Pro's `first_k_dense_replace = moe_layer_freq = 1`, layer
0 is dense and every later layer MoE (`isMoe_k31`). The fixed-value table of §1
is a list of equalities with no law to prove, and is not formalized.

`K3Q/NormOut.lean` (spec §6.1, §6.2) — compiled, no `sorry`: the residual add
`sat_32(p + regrid(a, base, −16))` is EXACT when the AF1 grid is at or above the P
grid and the sum fits (`addIntoP_exact`), always an i32 (`addIntoP_range`); no
norm computes on a grid below `−28` (`normInputGrid_ge`); the LayerNorm's
centered vector sums to exactly 0 (`center_sum`); every L2-norm input is at most
its scale in magnitude (`l2_input_le`), so each output before saturation is at
most `2^15` and `sat_16` fires only at exactly `±2^15` (`l2_out_le`).
The embedding read (§6.0 step 1, `embedRead`): the exact left shift `ŵ · 2^(e_row + 16)` at `e_row ∈ [−16, 0]`
(`embedRead_exact`), one `rshr` below `−16` (`embedRead_coarse`), so the counted `sat_32` is reachable only for
`e_row > 0`; `embedRead_example` equals the machine's `af1_to_p`. The full RMSNorm and the LayerNorm with a bias as functions (`rmsNorm`, steps 2–5, the output the KF19 quotient store
at `e_w + 23` on base `−13`; `rmsNormStored`, the norm-input rule before it; `layerNormBias`): their lengths
(`rmsNorm_length`, `layerNormBias_length`), every output below `2^22` at its base (`rmsNorm_abs_lt`,
`layerNormBias_abs_lt`), a zero input normalized to zeros (`rmsNorm_zero_input`), the all-zeros branch `s = 0` reached
by no nonzero input of at most `2^20` values (`normScale_pos`), and a stored grid at or above the floor not regridded
(`rmsNormStored_eq`).
Three worked examples pin the composition to the machine's own outputs (`rmsNorm_example`, `rmsNorm_example_floor` at
the floor grid where `ε̂` dominates, `layerNormBias_example`): no conformance vector pins the norms (spec §13).

`K3Q/Admission.lean` (spec §8.4, the admission) — compiled, no `sorry`: the rules
are a CONJUNCTION, not a sequence: a refusal's
hint names one failing rule, which one is not specified. Admitted exactly when
every rule holds (`admit_none_iff`, `admit_none_iff_refusals` over `admitRefusals`,
every failing rule judged on its own); `admit`, the first failing rule in the
spec's listing (the Rust's order), names a failing rule (`admit_mem`) and conforms
(`admit_conforms`); any two conforming admissions admit exactly the same requests
(`admitConforms_same`). Rule 6 (at most `2^24` input tokens, the wire's bound)
fails exactly when the input is longer, whatever else fails
(`inputTooLong_mem_iff`), never at exactly `2^24` (`inputTooLong_not_at_bound`).

`K3Q/Trench.lean` (spec §8.5, the trenches) — compiled, no `sorry`: pass `p < n`
lies in trench `p / K + 1` and in no other (`inTrench_trenchOf`,
`trenchOf_unique`): the trenches partition the passes; that trench is one of the
`⌈n / K⌉` (`trenchOf_le_count`); every trench up to `⌈n / K⌉` holds a pass, none
beyond (`trench_nonempty`, `trench_beyond`).

`K3Q/SpecRoot.lean` (spec §8.6 over §3.5's file entries) — compiled, no `sorry`:
under an injective `blake3`, a file entry binds its name, length and hash
(`fileEntry_inj`), and one spec root binds one file list, in order
(`specRoot_binds`).

`K3Q/RequestWire.lean` (spec §8.4, the request's bytes) — compiled, no `sorry`: a
well-formed request round-trips through its bytes (`decodeRequest_encode`);
trailing bytes are refused (`decodeRequest_append_ne_nil`); a count above `2^24`
is refused whatever follows (`decodeRequest_count_above`); every ACCEPTED string
is the encoding of the well-formed request it decodes to (`encodeRequest_decode`):
**exactly one encoding**.

`K3Q/PostWire.lean` (spec §8.5, a trench post's bytes) — compiled, no `sorry`: a
well-formed post round-trips (`decodePost_encode`), trailing bytes are refused
(`decodePost_append_ne_nil`), and every accepted string is the encoding of the
well-formed post it decodes to (`encodePost_decode`): exactly one encoding.

`K3Q/PostStream.lean` (spec §8.5, the posts' checks) — compiled, no `sorry`:
`PostStream::accept` as a state machine, checking in the Rust's order, one order
the spec allows (`K3Q/PostOrder.lean`; the stop token's first-position rule stated
as "no stop token before the last id"): every accepted
post is the next index (`accept_posts`); along ANY accepted sequence the reply
never exceeds `max_output_tokens` (`reachable_len`); once the reply has ended a
post with an id is refused (`accept_after_end`), and once the stream is complete
every post is refused (`accept_after_complete`); for `max_output_tokens > 0`, along
every accepted sequence no id follows a stop token, `n` is set EXACTLY when the
reply has ended, to `|input| + |output|` (`reachable_inv`), and the reply is
`ReplyValid` (`reachable_replyValid`); at `max_output_tokens = 0` the first accepted
post carries no id and the reply ends empty with `n = |input|`
(`accept_first_zero_cap`).

`K3Q/PostOrder.lean` (spec §8.5, §8.8, the posts' checks in any order) —
compiled, no `sorry`: a post is accepted EXACTLY when no check fails, each judged
on its own for the stream's next trench (`postRefusals`, `acceptPost_ok_iff`), and
a refusal names one of the failing checks (`acceptPost_error_mem`); `Conforms`
states what §8.5 asks of an implementation, `acceptPost` conforms
(`conforms_acceptPost`), and any two conforming implementations accept the same
posts and reach the same state along any sequence of offered posts
(`conforms_same`, `conforms_run`): the order changes only a refusal's hint. The
decision posts the same (`decAccept_ok_iff`, `decAccept_error_mem`,
`decAcceptLast_ok_iff`, `decAcceptLast_error_mem`). `conformance/WireVectors.lean`
checks `postRefusals` against the vectors' `causes` (every failing check at a
refused post): 20 / 20.

`K3Q/DecisionAdmission.lean` (spec §8.8, the decision claim's admission) —
compiled, no `sorry`: admitted exactly when every request rule holds and there are
2 to 8 options, none repeated, each below the vocabulary
(`decisionAdmit_none_iff`), that is when no rule fails, each judged on its own
(`decisionRefusals`, `decisionAdmit_none_iff_refusals`); `decisionAdmit` (the
request's rules, then the options') names a failing rule (`decisionAdmit_mem`);
two and eight pass, one and nine are refused (`decisionAdmit_edges`).

`K3Q/DecisionWire.lean` (spec §8.8, the decision request's bytes) — compiled, no
`sorry`: the tag, the request's fields with the options (each a `u32`) for
`max_output_tokens`/`top_p`; a well-formed decision request round-trips
(`decodeDecision_encode`), trailing bytes are refused
(`decodeDecision_append_ne_nil`), and every accepted string is the encoding of the
well-formed request it decodes to (`encodeDecision_decode`): exactly one encoding.

`K3Q/DecisionPostWire.lean` (spec §8.8, a decision post's bytes) — compiled, no
`sorry`: a well-formed decision post round-trips (`decodeDecPost_encode`), trailing
bytes are refused (`decodeDecPost_append_ne_nil`), and every accepted string is the
encoding of the post it decodes to (`encodeDecPost_decode`): exactly one encoding.

**Conformance of the bytes and the post stream** (`conformance/WireVectors.lean`, not
imported: `lake env lean conformance/WireVectors.lean`): `encodeRequest` gives exactly
the `encoded` bytes of every record of `spec/request_vectors.json` and `decodeRequest`
reads them back to its fields (6/6); `acceptPost`, fed each case of
`spec/posts_vectors.json`'s `streams`, gives its accepted count, a refusal exactly where
the case lists failing checks with the hint among them, its completeness and `n`
(21/21); `postRefusals` gives exactly each refused post's `causes` (21/21). It proves
nothing; it ties the definitions to the vectors the machine is tested against, which
no law can: a completeness test off by one (`(n + K) / K`) leaves every Lean law true
and differs on 2 of the cases. Six cases fail two checks at once (the wrong index with
the next trench's count; too long and the count; the vocabulary with the index or the
stop token; after the end at the wrong index): §8.5's checks are a conjunction, and
these pin that any one of the failing checks may be named.

`K3Q/DsaThreshold.lean` (spec §6.5, the selection by threshold) — compiled, no
`sorry`: the spec's "Equivalently (`dsa_select_by_threshold`)" PROVED. A position's rank
is the positions scoring above it plus the earlier ones scoring the same
(`rank_split`); for `1 ≤ k ≤ n` some position has rank `k − 1` (`exists_rank`); with
`τ` its score, the threshold rule (`s ∈ S ⇔ score_s > τ ∨ (score_s = τ ∧ eq[s] < k −
gt[n])`, the machine's prefix counts) IS the top-k selection (`thrSel_eq_dsaSel`); at
the machine's `τ` (`dsaTau`: i64's minimum when `n ≤ k`) for `1 ≤ k < n`
(`dsaTau_select`) and, for scores in i64, `n ≤ k` (`dsaTau_all`). The DSA conformance
checks `τ` through `dsaTau` (280 of 288; the 8 hashed: their selections by value, `τ` not evaluated).

`K3Q/DecisionScore.lean` (spec §8.8, the score whole) — compiled, no `sorry`:
`decisionScore` composes the sampler's inverse temperature and line, §6.3's numerator
and `scoreProb` as `kanonic_machine::decision::score` does (the one-hot at
`temperature_q12 = 0`, ties to the lower option position), with the margin
(`scoreMargin`). **An honest score is admissible** (`decisionScore_admissible`): one
value per option, each in `[0, 65536]`, `2·|Σ p − 65536| ≤ k`, for any logits and
temperature, from two facts of the table's data (`L_exp(0) > 0`, entries `≥ 0`), so
the decision post's checks never refuse an honest operator. **Conformance**
(`conformance/DecisionVectors.lean`, not imported, the table read from
`spec/luts/L_exp.bin`): all 21 cases of `spec/decision_vectors.json` (the
probabilities and the margin) equal; the margin has no law, and a margin seeded to the
top value differs on 14 of 21.

`K3Q/DecisionStream.lean` (spec §8.8, the decision claim's posts as a state machine)
— compiled, no `sorry`: `T = ⌈|input|/K⌉` is the ceiling (`trenches_cover`); an
accepted trench is the next index, never the `T`-th, and draws nothing
(`decAccept_ok`); an accepted decision post is the `T`-th, with one value per option,
each at most 65536, summing to within `m/2` of 65536 (`decAcceptLast_ok`, the bound
stated outright, not through the check's own definition); along any accepted sequence
fewer than `T` trenches are accepted and, with the last post, exactly `T − 1`
(`decReachable_inv`), so `is_complete` is exactly "the last post is accepted"
(`decReachable_complete_iff`); nothing is accepted after it; an empty input accepts
no post, and with `T = 1` the first post must be the decision post.

`K3Q/TranscriptWire.lean` (spec §8.7, a transcript's framing) — compiled, no `sorry`:
the game is modeled as any state machine (what it awaits: a reveal of a given length, a
choice, or no more moves; transitions that may refuse); a choice is a tag 0 or 1 and a
u64, and any other tag is refused (`pChoice_tag`); a run's bytes replay to that run
whatever follows them (`replay_run`); every successful replay read a run and the bytes
are its encoding and what is left (`replay_out`); **two runs whose bytes coincide are
the same run, with the same end state and remainder** (`one_reading`), and with the
target, a whole transcript has one reading (`transcript_one_reading`). A decision
transcript's first byte 2 is the score game's target, any other a trench's: what the
target parser accepts is a target's encoding (`pDecTarget_out`), and two decision
transcripts whose bytes coincide have the same target, a score's never read as a
trench's (`decision_one_reading`, `decision_game_one_reading`).

`K3Q/EvidenceWire.lean` (spec §8.7, the game's moves: a reveal's and the evidence's
bytes) — compiled, no `sorry`: a reveal round-trips, an accepted one is the encoding of
what it decodes to, and a string is accepted exactly when its length is `32 · count`
(`decodeReveal_isSome_iff`); **an honest party's evidence has exactly the referee's
derived length** (`encodeEvidence_length`), so the length check never refuses it; the
evidence round-trips (`decodeEvidence_encode`), and an accepted string is the encoding
of the evidence it decodes to, which fits the layout, with every byte consumed
(`decodeEvidence_converse`: the Rust's `debug_assert_eq!(r.at, bytes.len())` as a
theorem); the pre-state's length is `moves::pre_leaves`' sum for a KDA and an MLA layer
(`preLen_kda`, `preLen_mla`). The pre-state is parsed by the state's own parsers.

`K3Q/StateConverse.lean` (spec §8.2, the state's bytes: the converse) — compiled, no
`sorry`. STRUCTURAL: the shape carries no indexer head count, so `parseState` does not
apply the §11 key domain the verifier's reader refuses (`IndexerKeyOutOfDomain`); a
canonical state holding an out-of-domain key parses here and is refused by the Rust.
Every byte string `parseState` accepts under a shape is the serialization of
the state it parses to, and that state fits the shape (`parseState_converse`): with
`parseState_serialize`, a state has exactly one encoding under a shape; a parsed
state's trailer is exactly `pos` and 8 zero bytes, and every KF19 pair of it (the
KDA windows' and the MLA caches') is canonical. Each piece's parser has its out
lemma (`pI32_out`, `pKF19_out`, `pMany_out`, `pSeq_map_out`, `pWindow_out`,
`pKda_out`, `pMla_out`).

`K3Q/KF19Converse.lean` (spec §2.5, a KF19 vector's bytes: the converse) — compiled,
no `sorry`: every byte string of exactly `2n + ⌈3n/8⌉` bytes that `parseKF19` accepts
is the serialization of what it parses to, and has `n` values
(`parseKF19_converse`): with `parseKF19_serialize`, exactly one encoding. On the way:
a number below `8^n` is the packing of its digits (`packDigits_unpack`), two bytes
are the encoding of their signed value (`i16LE_i16Decode`).

`K3Q/AF1.lean` (spec §2.5) — compiled, no `sorry`: the AF1 exponent and base,
the all-zero case (`e = −40`, `b = −47`), and the floating-base bound
(`v ≤ 2^(e − g + 14)` when the clamp does not bind; at the base,
`v ≤ 2^(b − g + 21)`). Spec §11's convolution window: every AF1 base lies in `[−47, 17]`
(`af1Base_mem`), so two stored window bases differ by at most 64 (`af1Base_spread_le`),
inside the spread of 80 the machine asserts. Every exact regrid's left shift is at most 33, inside §11's asserted 100
(`regrid_left_shift_le_33`: the residual add, the Q6.9 read, a bias row, the logits). The AF1 store of rows on their own
grids (§4.1, `RawRows::to_af1`: `af1StoreRows`, `af1RowsBase`): the exponent from the largest key `⌈log2 |d|⌉ + g`,
which follows the exact order (`rowKey_mono`, with `clog_mul_pow`), so no exact comparison is needed; its length, every
value below `2^22`, the base in `[−47, 17]`, an all-zero result the all-zero vector (`af1StoreRows_zero`).

`K3Q/AttnRes.lean` (spec §6.3) — compiled, no `sorry`: the full mix
(`sumSq`, `attnScale`, `divRNEShift`, `attnScore`, `attnWeights`, `mixRow`,
`mix`) and `mix_single`: with no snapshots the mix returns the residual.

`K3Q/Bounds.lean` (spec §11, §6.6) — compiled, no `sorry`: `dot_nonneg_le`,
`softmaxAgg_mem` (the aggregate is a convex combination in `[lo,hi]`),
`satW32_mem`, `kdaUpdateEntry_mem`, `toFixedI16_mem`, and the MoE selection's
length/subset laws. Spec §11's residual sum of squares, `< 2^75` over K3.1's width
(`residual_sum_sq_lt_two_pow_75`, from `sum_sq_le_length_mul_sq` in `Norm`); the KDA decay input's load rule makes
the exact shift fit 127 bits (`kdaDecayInput_shift_fits`); the convolution taps' load rule keeps the L2 input grid in
`[−120, 0]` (`convTap_grid_in_guard`), and is the widest that does (`convTap_rule_tight`).

`K3Q/MLA.lean` (spec §6.5) — compiled, no `sorry`:

* the indexer's op input `in16(v) = rshr v 7` (a stored AF1 value read at its
  exponent) and its mantissa bound with no clamp (`dsaIn16_bound`:
  `|v| ≤ 32767·2^7` ⇒ `|in16 v| ≤ 32767`, the rail included);
* the score `Σ_h in16(w_h)·max(0, Σ_j in16(q_{h,j})·idx_k[j])` — zero weight or
  a nonpositive head dot is zero, nonnegative in nonnegative weights — and
  `dsaScore_fits_i64`: inside an i64 at K3.1's shape (`heads·d ≤ 2^12`) with
  `idx_k` under `2^21`;
  `dsaScore_bound_of_key` and `dsaScore_fits_domain`: the same at ANY shape on spec §11's whole domain
  (`|k̂|·H·d·2^30 < 2^63`), since `32767² < 2^30`;
* the selection as the top `index_topk` by (score descending, position
  ascending): `outranks` is a strict total order, `dsaRank` is strict along it
  and injective (`dsaRank_ne` — ties are broken by the lower position), so the
  ranks are a permutation of `0 … n−1` and **`dsaSel_card_eq`: the selection
  takes exactly `min n k`** (the machine's "first `k` of the order", no
  narrower set satisfies the law); `dsaSel_card_le`, `dsaSel_all` (every
  position when the cache is no longer than `k`, which is also a non-DSA
  layer's set), `dsaSel_tie` (a tie goes to the lower position), `dsaSel_top`
  (no unselected position outranks a selected one), and `dsaTopK` ascending and
  `Nodup`;
* the cache's committed/derived split: `mlaDerivedRows_congr` (`k_pass`/`v`
  are `f(c_kv, W)`), `mlaDerivedRows_length` (one value per PROJECTION row;
  the per-cache count is `rederive_length`), and `lazy_eq_eager` (deriving on
  demand changes no bits);
* the tie's aggregation (`mlaAgg_tie`: equal logits weight the selected
  positions equally, so a constant element comes back unchanged — the logit
  and the value are separate variables) and the Q1.15 gate
  (`kf19Scale_eq_mulh`: below `2^15` the KF19 scale is exactly `mulh w g 15`;
  `kf19Scale_zero_value`: a zero gate stores zero).

**What §6.5 does NOT cover, named as a boundary:** `mlaDerivedRows` is the DOT
stage of `derive_kv` (the projections, their grids, the KF19 store of each
derived value, the saturation counters and the head partition are not composed
here); `kf19Scale` is stated on successful encodings (the machine's rail case,
a FORBIDDEN site, is not modelled); the shaped projections, the norms and the
output projection that the step calls are §4.1/§6.2; and the score's i64 bound
rests on input bounds that are SUFFICIENT for the machine's DOMAIN, not equal to
it. The machine checks one product, `|idx_k| · H · d · 2^30 < 2^63`
(spec §11): the checked scorer refuses (`None`) a key outside
it and the state/pre-state parsers refuse it as a typed VOID. The Lean
hypotheses are two separate bounds, `|idx_k| < 2^21` and `H·d ≤ 2^12`. Together
they imply the machine's product bound. The two coincide at K3.1's 32 × 128, and
elsewhere the Lean hypotheses are the stronger ones.

`K3Q/KDA.lean` (spec §6.4) — compiled, no `sorry`: the linear-attention step's
per-head arithmetic as definitions, with shape and range laws (no vector pins the
KDA step, so a definition that is not the spec's sentence is seen only by reading). The L2 norm (`l2NormQ15`: `sat_16(divRNE(x̂, isqrt(ss+ε̂), 15))`,
with its length and int16 range); the convolution with SiLU (`kdaConvAcc`,
`kdaConvSig`, and the exact `acc·σ` for q/k on grid `g−15`); the window shift
(three vectors kept, the oldest dropped, `kdaWindowShift_length`); the
decay/update gates in their formats from the tables' ranges
(`kdaAlphaBounded_mem`, `kdaAlphaSoftplus_mem` in Q0.16, `kdaBeta_mem` in
Q1.15); the recurrence (`kdaRecur`: decay, row `i` by its own `α_i` → `sk` → `δ` →
the `sat_32` update → the output from the UPDATED state) with its laws
(`kdaRecur_state_length`, `kdaRecur_entries_mem` — every entry in int32,
`kdaRecur_out_length`, `kdaOut_zero_query`), and the per-head composition, each head
with its OWN `q̂`, `k̂`, `v`, `α` and `β` (`KdaHeadIn`, `kdaHeads_length`). Every law
above would also hold of a definition with one `α` per head, or with the same inputs
given to every head, and no vector pins the KDA step: the definition is checked by
reading it against the spec.

**What §6.4 does NOT cover, named as a boundary:** the §4.1 projections, the
§6.2 RMSNorm and the KDA output projection are the inputs the spec's step reads
(their own modules prove their arithmetic); the KF19 store of `v` is §2.5; the
chunkwise form is §9 (`Compose.lean`).

`K3Q/MoE.lean` (spec §6.6) — compiled, no `sorry`: the full MoE step's
arithmetic. The router score (`routerScore`); the biased selection, reusing the
indexer's order (`moeSel`, with `moeSel_card_eq` — exactly `min n k`,
`moeSel_lt`, `moeSel_rank`, `moeSel_top` — the top-k, not merely a set of `k`);
the weights (`moeWeights`, `moeWeights_nonneg`, `moeWeight_le_q115` — a
renormalized weight is in `[0, 2^15]` when its score is at most the selected
sum, the `+1` the zero-sum guard); the aggregation (`moeFloor`, `moeAggEntry`,
`moeAgg`; the all-zero case `moeAggEntry_zero`, and `moeAggEntry_swap` — the
rank order does not change the integer sum); and the output (`moeOut`, its
length).

**What §6.6 does NOT cover:** the §4.1 projections, the MXFP8 stores (§4.3),
the SiTU-GLU (§6.7) and the RMSNorm (§6.2) are the functions the step calls;
the selected experts' outputs are given on their bases (their arithmetic is
§4.4/§6.7); the shared expert is the dense FFN (§6.7).

`K3Q/Collision.lean` (spec §8.3) — compiled, no `sorry`: `CollisionOn a b`
(`a ≠ b ∧ blake3 a = blake3 b`) and the comparison-derived statements
`valueLeaf_eq_or_collision` and `innerNode_eq_or_collision`: equal leaves/nodes
give equal children or a collision on the two tagged encodings compared.
`ListRoot.lean` gives `listRoot_eq_inputs_or_collision` (equal inputs or a
collision on them) and `listRootInput_eq_parts`; the tree and state extractions
are `TreeExtract.lean` and `Commit.lean`, each LOCATED
(`K3Q.PTree.tree_eq_or_TCol`, `stateRoot_eq_or_TCol`: the node that carries the
collision is in the statement). The digest-only corollaries these had
(`tree_eq_or_CollisionOn`, `stateRoot_eq_or_CollisionOn`) concluded a collision
between digests tied to nothing, which holds of every function by pigeonhole;
none is stated.

`K3Q/TreeExtract.lean` (spec §8.3) — compiled, no `sorry`: the pairing tree as
an explicit `PTree`, the path argument `root_eq_or_TCol` (same shape, equal
roots, different trees ⇒ a node whose child pairs are distinct with equal
`innerNode` digests), `toTree_root` (the explicit tree's root is `tree`),
`toTree_sameShape`, `toTree_inj`, the **located** `K3Q.PTree.tree_eq_or_TCol`
(equal roots on equal-length lists, different lists ⇒ the trees, their shape,
equal roots, distinctness and the `TCol` node).

`K3Q/ListRoot.lean` (spec §8.3) — compiled, no `sorry`: `u64LE_inj` below
`2^64`, `treeBytes_inj`, `listRoot_binds_count`, and `listRoot_inj` (a list
root fixes its items and their count exactly).

`K3Q/Attn.lean` (spec §6.3) — compiled, no `sorry`: the softmax numerator, the
weighted aggregate, and `softmaxAgg_const` — a constant row's weighted average
is that constant (via `rneDiv_mul_cancel`).

`K3Q/Encoder.lean` (spec §2.5) — compiled, no `sorry`: the KF19 first-fit
search `encodeFrom` / `encodeKF19`, its specification (`encodeKF19_spec`: the
exponent is ≤ 7, the mantissa is that candidate and fits, and every earlier
exponent failed), and the canonical lower bound, UNCONDITIONAL: `rshr_double` and
`regrid_double_bound` (one step coarser is at most twice the finer value plus
one) give `encodeKF19_canonical` and `encodeKF19_canonical_all` — the output is
a canonical KF19 pair. Every stored value, the rail included, is below `2^22` at its base (`abs_storeKF19_lt`,
`abs_storeKF19Div_lt`): spec §11's AF1 bound whether or not the exponent clamp binds. The store through spec §11's
saturating regrid, as the machine searches (`encodeSatFrom`, `storeKF19Sat`), is the spec's store for every input
(`encodeSatFrom_eq`, `storeKF19Sat_eq`).

`K3Q/Commit.lean` (spec §8.3–§8.5) — compiled, no `sorry`: the layer, state,
trace, start, request, post and derived roots built from the tree rules;
`stateRoot_binds_pos` — different position counters in `[0, 2^64)` give
different state roots, under the collision-resistance idealization and the
bounded `u64LE_inj`; and the comparison-derived state statements, located
(`stateRoot_eq_or_TCol`, `StateCmpLocated`: the `TCol` node where the layer
trees disagree is in the statement), the witnesses derived from the equality.

`K3Q/Products.lean` (spec §4) — compiled, no `sorry`:

* the exact dot and its 64-bit bound at the spec's domain (§11: `|d| ≤ N·2^37` for `|ŵ| < 2^15`,
  `|x̂| < 2^22`, `dot_bound`), the widest K3.1 shape fitting 64 bits (`dense_bound_fits`), the E4M3 element range
  (`≤ 229376`), and the MXFP4 × MXFP8 32-block bound (`< 2^27`); a block of zero codes has a zero sum whatever its
  scale (`dot_zero_left`), and a dot against a zero vector is zero (`dot_zero_right`).

`K3Q/Decode.lean` (spec §3) — compiled, no `sorry`:

* bf16 to its exact dyadic (`±sig·2^exp`, subnormals included); a non-finite
  word refused exactly at exponent field 255; the row grid
  `e_row = ⌈log2 amax⌉ − 14` with `amax ≤ 2^(e_row+14)`; the exact
  round-to-grid rule.
* spec §11's weight exponent bound: the domain `[−56, 16]` (`WeightDomain`), the all-zero row's `−40` inside it
  (`rowGrid_zero_mem`); over bf16 a nonzero row's grid lies in `[−147, 114]` (`rowGrid_bf16_mem`), both ends attained
  (`rowGrid_one`, `rowGrid_bf16_max`) and outside the domain (`weightDomain_proper`): the load's refusal is what keeps a
  checkpoint inside it.

`K3Q/Lut.lean` (spec §5) — compiled, no `sorry`: the `x as u16` index, the
lookup, the input clamp and its laws (`clamp_mem`, `clamp_idem`,
`lookupClamped_idem`), and the `InRange` predicate the tables' data is checked
against. A clamp inside 127 bits gives the same value through spec §11's saturating regrid as through the exact one
(`clamp_regridSat`).

`K3Q/Sampler.lean` (spec §7) — compiled, no `sorry`: greedy correctness (the
highest logit, the lower index on a tie: `greedy_spec`); the inverse
temperature (`tempInv ≥ 0`), the logit scaling, the top-p threshold, and
`drawIndex_lt` (a 64-bit draw stays inside the kept prefix).

`K3Q/Decision.lean` (spec §8.8) — compiled, no `sorry`: the Q0.16 score and its
admission bound `2·|Σ p_i − 2^16| ≤ k` (`scoreProb_admissible`), derived from
`divRNE`'s half-unit bound — the roundings cost at most half a unit per option.

`K3Q/Norm.lean` (spec §6.2) — compiled, no `sorry`: `ε̂`, the RMS scale argument
and `isqrt`, the L2 shift and ε, the scale constant `invSqrtQ15`; `ε̂ ≥ 0` and
`s² ≤ v`. The bounds of spec §11: at every grid the norm-input rule admits (`g_in ≥ −28`), `ε̂` is at most its value
at the floor, `755578637259143234` (`epsHat_le_floor`, below `2^60`); with `Σx̂² < 2^100` the scale argument is below
`2^121` (`rmsScaleArg_lt_two_pow_121`), and for a norm reading an AF1 vector at its exponent (`|x̂| ≤ 2^14`) below
`2^60` (`rmsScaleArg_af1_lt_two_pow_60`). Not covered, as §11 says: the DSA key LayerNorm and a fixed-grid input.

`K3Q/Tree.lean` (spec §8.3) — compiled, no `sorry`:

* `Digest` (a 32-byte subtype), `valueLeaf`, `innerNode`, `pairUp`, `tree`,
  `recordRoot`, `listRoot` and the tag bytes, defined literally;
* `tree` computation lemmas (`tree_singleton`, `tree_pair`, `tree_three`);
* `u64LE_length`, `listRoot_nil`;
* `valueLeaf_injective` and `innerNode_inj` under `Function.Injective blake3`;
* the pairing length (`pairUp_length`), `pairUp_inj`, and **`tree_inj`** — the
  tree root is injective on equal-length lists, so a digest changes when
  anything under it changes (`tree_inj_len` is the call-site form).

## Scope

**Covered:** the integer primitives (§2); the KF19 encoding, canonicality, 3-bit
packing round-trip, bytes, serializer and parser with its refusals, and AF1
(§2.5); the bf16 decode, the MXFP4 codes, the dense
fake quantization and the KDA decay constant (§3.3, §3.4); the dense-dot and MXFP4
bounds, the fixed-grid store, the MXFP8 encoding and the expert alignment (§4); the LUT indexing/domain (§5); the
softmax aggregate law, the full AttnRes mix and its single-entry law (§6.3);
**§6.4 KDA and §6.6 MoE full steps**; **§6.5 MLA/DSA** (the indexer's `in16` read and mantissa bound, the score and
its i64 bound, the selection's rank order with its `k` bound/tie/top laws, the
committed-vs-derived cache, the tie's aggregation, the Q1.15 gate); the
greedy rule, the top-p selection and stopping (§7); the tree and list-root injectivity,
the commitment roots and the position binding, the openings, and the collision-form hash
statements (§8.3); the per-op formulas and their range/convexity laws (§6.4–§6.8,
part); the state bytes, their parser and its converse (§8.2); the request's and the
posts' bytes, admission, the post stream's invariant, the trench and the spec root
(§8.4–§8.6); the decision claim's admission, request and post bytes and its post
stream (§8.8); the game's
bytes: a reveal, the evidence and the transcript's framing (§8.7); and the §9
layer-major = token-major equivalence.

The request, the trench post, the decision request and the decision post, a KF19
vector and the state each have their round trip and their one-encoding converse
(`KF19Converse`, `StateConverse` for the last two). The game's moves have
theirs (`EvidenceWire`: a reveal, the evidence). The transcript's framing has
its one reading (`TranscriptWire`, over any game, the decision transcript's included).
The game's RULES (§8.7: the descent, the rule points, the rulings) are not formalized;
only its bytes are. Every module compiles with no `sorry`, and each theorem's statement
is checked against the spec text.
