//! The full K3-Q integer forward pass (spec §6.0), token at a time (the normative semantics, spec §9), with a chunked
//! driver that is identical by construction.
//!
//! Decisions this file makes where a grid alone would under-determine the arithmetic, each stated in the spec and
//! referred to below by its label:
//!  - D1: the residual addend's realignment to the P grid (2^-16) uses `rshr` (one RNE) when the addend's AF1 grid is
//!    finer, and an exact left shift when coarser (spec §6.4).
//!  - D2: the Q6.9 conversions feeding *sigmoid* inputs count their saturation as table-domain clamps (allowed: σ is
//!    flat there); the conversions feeding SiLU/tanh inputs and the conv pre-activation count under
//!    `fixed_grid_sat` (forbidden: those functions are not flat at ±64) (spec §10).
//!  - embedding rows enter AF1 as their (q, e_row) pair unchanged (spec §6.0).
//!  - D4: the lm_head logits rescale straight from the per-row product grid to the fixed Q9.6 logit grid, one RNE per
//!    row (spec §6.8).
//!  - D5: the MoE output m = routed + shared is combined by exact minimum-grid alignment in i128 and ONE AF1 store,
//!    then added into P (spec §6.6).
//!  - D6: gate_lower_bound, when present, must be exactly −5.0; `g = −5·σ(·)` is then exact in Q1.15·5 → rshr 3 →
//!    Q3.12 (spec §6.4).

use std::collections::BTreeMap;
use std::rc::Rc;

use crate::fx::{mulh_rne, sat32};
use crate::lut::Luts;
use crate::ops::{
    af1_store_i64, af1_to_mxfp8, af1_to_q69, conv4_silu, conv4_silu_exact,
    dsa_topk, inv_sqrt_q15, l2norm_q015_exact, matmul_bf16, matmul_mxfp4, regrid_i128, rmsnorm,
    rmsnorm_af1, sig_gate_q115, situ_glu,
    kf19_scale_q115, Af1, CONV_SILU_GRID, RMS_OUT_GRID,
};
use crate::sites::Sites;
use crate::state::{
    KdaLayerState, LayerState, MlaLayerState, State, KDA_STATE_GRID, MLA_CACHE_GRID,
    MLA_KPASS_GRID, MLA_V_GRID, P_GRID,
};
use crate::Boundary;
use kanonic_load::config::{K3Config, LayerKind};
use kanonic_load::weights::{Int16Tensor, Mxfp4Tensor, Operand, WeightStore};

/// The router's correction bias as the machine sorts with it: one `E`-wide
/// BF16-side row `(q, e_row)` regridded to Q1.15 (spec §6.6). ONE implementation
/// for the loader (`Model::load`) and the dispute referee's `Selection::Rank`
/// leaf, which derives the bias from the row it opens against the
/// checkpoint root — so a referee that regridded differently from the
/// machine is impossible by construction rather than caught by a test.
/// Refuses nothing: the loader
/// asserts the range and the referee bounds it before calling.
pub(crate) fn bias_q115_from_row(q: &[i16], e_row: i32) -> Vec<i64> {
    q.iter()
        .map(|&v| i64::try_from(regrid_i128(v as i128, e_row, -15)).expect("bias in i64"))
        .collect()
}

/// The MoE aggregation's alignment clamp (spec §6.6, a site of spec §10): floors
/// the min-grid alignment at g_top − Δmax so the aligned terms stay bounded. Mirrors the expert matmul's Δmax
/// (spec §4.4).
///
/// **Public on purpose.** The ops, the sites, the GPU engine and the spec's constants test read it: one copy of a
/// normative constant.
pub const AGG_ALIGN_DMAX: i32 = 24;

/// A seeded perturbation of the KDA recurrence itself: `s1` — the post-decay
/// state, before the key dot consumes it — moved by `delta` at one index of
/// one layer's state.
///
/// **Why the machine needs a second fault kind.** Every weight in the KDA path
/// reaches the recurrence THROUGH the prepared operands (α, β, kn, v), so a
/// `WeightFault` always moves a prepared operand first. This models the other fraud: an operator whose recurrence
/// arithmetic is wrong while every weight and every prepared operand is honest. Played through the game by `every_seed_kind_is_convicted_by_the_librarys_own_play`.
#[derive(Clone, Debug)]
pub struct KdaFault {
    pub layer: usize,
    /// Flat index into the layer's `[heads][dk][dv]` state (`S1`), or into
    /// its `[heads][dv]` key dot `sk` (`Sk`).
    pub index: usize,
    pub delta: i64,
    pub stage: KdaFaultStage,
}

/// Where a [`KdaFault`] lands. `Sk`: the key dot's FINAL value is wrong while
/// `s1` and `kn` are honest — no weight fault can make `sk` the first
/// divergence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KdaFaultStage {
    S1,
    Sk,
}

/// One seeded MXFP4 ALIGNMENT fault: the expert matmul of `tensor` aligns
/// row `row`'s block sums with `Δmax = dmax` instead of the normative
/// [`crate::ops::MXFP4_DMAX`] — an operator whose cross-block alignment is
/// wrong while every block sum, every weight code and every activation is
/// honest. A seed kind of its own, for the structural reason the others exist:
/// a weight fault moves a block sum first, so no weight seed reaches the
/// alignment. Applied in [`Model::dots_mxfp4`]. Played through the game by `every_seed_kind_is_convicted_by_the_librarys_own_play`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Mxfp4AlignFault {
    pub tensor: String,
    pub row: usize,
    pub dmax: i32,
}

/// One seeded SELECTION fault: at `layer`, the expert at `rank` of the top-k
/// selection is replaced by `expert` — an operator that RUNS THE WRONG EXPERT
/// while every weight, every gate dot and every `r` is honest. A seed kind of its own: no weight fault reaches the
/// selection alone. Applied by [`Model::apply_sel_fault`] in `moe_step`. Played through the game by `every_seed_kind_is_convicted_by_the_librarys_own_play`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SelFault {
    pub layer: usize,
    pub rank: usize,
    pub expert: usize,
}

/// One seeded AF1-STORE fault: the store `RawRows::to_af1` writes for the
/// matmul of `tensor` is perturbed AFTER the honest store — `e_shift ≠ 0`
/// RE-STORES the raw rows exactly on exponent `e + e_shift`, either side
/// (the fraud that moves `e`, consistent element by element), then `delta` is
/// added to element `index`'s mantissa at its own exponent (`ops::kf19_perturb`; the fraud that moves one value). A seed
/// kind of its own: a weight fault moves the dot first, so no weight seed reaches a store. Applied by
/// [`Model::store_af1`] at the store. Played through the game by `every_seed_kind_is_convicted_by_the_librarys_own_play`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Af1Fault {
    pub tensor: String,
    pub index: usize,
    pub delta: i64,
    pub e_shift: i32,
}

/// One seeded STALE STATE READ: at `layer`, the WORKING copy of the KDA conv
/// window `conv[proj][pos]` has element `index` moved by `delta` (its mantissa at
/// its own exponent: `ops::kf19_perturb`) before the layer emits its `"in"` state boundaries and computes.
/// At an MLA layer the same fields name a cache entry: `proj` 0 = `c_kv`,
/// 1 = `k_rot`, at cache position `pos`, and on a DSA layer 2 = `idx_k`.
/// The `pre` a claim's pre-root is computed from is never touched — an
/// operator that read a stale window under an honest pre-root. Played through the game by `every_seed_kind_is_convicted_by_the_librarys_own_play`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StateReadFault {
    pub layer: usize,
    pub proj: usize,
    pub pos: usize,
    pub index: usize,
    pub delta: i64,
}

/// One seeded WRONG ATTENTION SET: at DSA layer `layer` the attention runs over `S_t` with the
/// selected position `drop` replaced by the unselected position `add`, while
/// `B8_dsa_sel` still emits the honest `S_t` — an operator that attends to a
/// set it did not select. Applied by [`Model::attention_set`]. Played through the game by `every_seed_kind_is_convicted_by_the_librarys_own_play`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AttnSetFault {
    pub layer: usize,
    pub drop: usize,
    pub add: usize,
}

/// One seeded MULTI-ELEMENT weight perturbation in ONE row: `q[row][c] += d`
/// for every `(c, d)` in `cols`. A one-element [`WeightFault`] cannot flip the sign of a head's weight dot on the DSA
/// fixture, so no single element moves the selection; several aligned elements can. Applied by [`Model::tf`] and
/// [`Model::dots_bf16`] as the single fault is. `None` in every honest run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WeightRowFault {
    pub tensor: String,
    pub row: usize,
    pub cols: Vec<(usize, i16)>,
}

/// One seeded WRONG SELECTION: at DSA layer `layer` the indexer's `S_t` itself is wrong, so
/// `B8_dsa_sel` emits the wrong set and the attention follows it. Applied by [`Model::dsa_selected`], which
/// `select_dsa` calls. Played through the game by `every_seed_kind_is_convicted_by_the_librarys_own_play`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DsaSelectFault {
    /// `score[pos] += delta` before the top-k: a wrong SCORE, everything
    /// downstream of it honest.
    Score { layer: usize, pos: usize, delta: i64 },
    /// `drop` replaced by `add` in `S_t`, the scores honest: a wrong PICK.
    Swap { layer: usize, drop: usize, add: usize },
    /// The selection made by the threshold protocol against the `rank`-th
    /// largest score instead of the k-th: a wrong THRESHOLD, counted and
    /// selected consistently against it.
    Tau { layer: usize, rank: usize },
}

/// One seeded weight perturbation: `q[row][col] += delta` in the named
/// tensor, for the duration of a run. See [`Model::fault`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WeightFault {
    pub tensor: String,
    pub row: usize,
    pub col: usize,
    pub delta: i16,
}

/// **Did the seed CHANGE anything?** A seed that changes nothing and a clean result look the same, so this asks.
///
/// `applied` counts the times a fault hook fired for whatever fault is
/// currently seeded; `changed` counts the times the value it wrote actually
/// differed from the honest one at that coordinate. **They are not the same
/// number, and every gap between them is a seed that measured nothing:**
///
/// - [`Model::dots_bf16`] applies a weight fault as `delta * x[col]`, so a
///   column whose activation is zero is a no-op at any delta;
/// - [`Model::dots_mxfp4`] perturbs the quantized code through a *saturating*
///   add and the code enters its block sum multiplied by `x.ahat[col]`, so a
///   code already at ±127, or a zero activation, absorbs the seed entirely;
/// - [`Model::tf`] stores through a saturating `i16` add, so a coordinate
///   already at the encoding's limit does not move;
/// - the [`KdaFault`] hook stores through `sat32`, likewise.
///
/// An ineffective seed and a clean bill of health are the same output. This is
/// the channel that separates them. Diagnostic-only in exactly the sense
/// `bnd` is — nothing in the machine reads it, and the
/// honest path never touches it because the honest path has no fault.
///
/// **What it does NOT distinguish.** It reports that the
/// perturbation entered the computation with a nonzero coefficient, not that
/// it survived to the claim: rounding, clamping and a discrete decision
/// upstream can all absorb a change that this counts as `changed`. Those are
/// findings about the SPAN and the harness measures them separately (logit
/// movement against the top-1 margin). What this rules out is the other
/// explanation, the one that reads identically and is an instrument gap:
/// the seed never perturbed anything at all.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FaultEffect {
    pub applied: u32,
    pub changed: u32,
}

impl FaultEffect {
    /// Hooks fired, and at least one of them moved the value it targeted.
    pub fn is_effective(&self) -> bool {
        self.changed > 0
    }
    /// Hooks fired and NOT ONE of them moved anything — the state this record exists
    /// to make visible. Distinct from `applied == 0`, which is a seed that was
    /// never placed: opposite findings, and reporting them with the same words
    /// hides the first inside the second.
    pub fn is_inert(&self) -> bool {
        self.applied > 0 && self.changed == 0
    }
}

/// The K3-Q machine: config + mapped weights + LUTs + derived constants.
pub struct Model {
    pub cfg: K3Config,
    pub weights: WeightStore,
    pub luts: Luts,
    /// Per 0-based KDA layer: exp(A_log[h]) Q4.11, the checkpoint's raw words through the spec's `L_alog` (spec §3.4).
    pub exp_a_log: BTreeMap<usize, Vec<i16>>,
    /// RNE(2^15/√head_dim) for the KDA q scale (integer-isqrt derived).
    q_scale_q15: i64,
    /// RNE(2^15/√(qk_nope+qk_rope)) MLA softmax scale.
    mla_scale_q15: i64,
    /// Per MoE layer: e_score_correction_bias rescaled to Q1.15 (one RNE at
    /// init — the spec §6.6 b̂ grid).
    bias_q115: BTreeMap<usize, Vec<i64>>,
    /// **Typed boundary capture.**
    /// Keeps `vals` and `grid` SEPARATE and integral (`(v, g)` vs `(2v, g-1)`).
    /// Diagnostic only; emits nothing unless set to `Some`.
    pub bnd: std::cell::RefCell<Option<Vec<Boundary>>>,
    /// Whether a capture into `bnd` includes the STATE boundaries (B6, B7, B8; `tr_state_bnd`). On by default, which
    /// every dispute and trace caller relies on. A caller that reads only other labels turns it off: a KDA layer's
    /// state is 1.57 M values copied twice a token (the stream tool's per-token times carried ~5-22 ms of it).
    pub bnd_state: std::cell::Cell<bool>,
    /// **Seeded weight fault, for the dispute demo and for nothing else.**
    ///
    /// `None` in every normal run, and every gate asserts it. The demo needs a
    /// *fraudulent operator* running the real machine,
    /// and the alternative — a second,
    /// deliberately-wrong implementation — is the copy-paste-then-diverge
    /// failure this crate layout exists to prevent. The same instinct is
    /// already established one level down: `kanonic-tree` generates witnesses
    /// from these normative ops "with cheat hooks for forgeries".
    ///
    /// It is consulted at exactly one place ([`Model::dots_bf16`]) and its
    /// effect is exact: perturbing `q[row][col]` by `delta` changes that row's
    /// dot by `delta * x[col]`, because the dot is a plain integer sum of
    /// products with no intermediate rounding.
    pub fault: std::cell::RefCell<Option<WeightFault>>,
    /// Seeded recurrence fault. See [`KdaFault`]; same rule as `fault` — it
    /// is `None` in every honest run.
    pub kda_fault: std::cell::RefCell<Option<KdaFault>>,
    /// Seeded selection fault. See [`SelFault`]; `None` in every honest run.
    pub sel_fault: std::cell::RefCell<Option<SelFault>>,
    /// Seeded AF1-store fault. See [`Af1Fault`]; `None` in every honest run.
    pub af1_fault: std::cell::RefCell<Option<Af1Fault>>,
    /// Seeded stale state read. See [`StateReadFault`]; `None` in every honest run.
    pub state_read_fault: std::cell::RefCell<Option<StateReadFault>>,
    /// Seeded MXFP4 alignment fault. See [`Mxfp4AlignFault`]; `None` in every honest run.
    pub mxfp4_align_fault: std::cell::RefCell<Option<Mxfp4AlignFault>>,
    /// Seeded wrong attention set. See [`AttnSetFault`]; `None` in every honest run.
    pub attn_set_fault: std::cell::RefCell<Option<AttnSetFault>>,
    /// The seventh hook, [`DsaSelectFault`]. `None` in every honest run.
    pub dsa_select_fault: std::cell::RefCell<Option<DsaSelectFault>>,
    /// The eighth hook, [`WeightRowFault`]. `None` in every honest run.
    pub weight_row_fault: std::cell::RefCell<Option<WeightRowFault>>,
    /// **The fault-effect witness for whichever fault is seeded.** See [`FaultEffect`].
    /// Written by every fault hook, read by the seed harnesses, and reset
    /// by them before the run they want to measure. Never read by the machine.
    fault_effect: std::cell::Cell<FaultEffect>,
    /// The rows a LAZY replay has derived (`MlaLayerState::lazy_kv`), counted for tests.
    pub lazy_kv_derived: std::cell::Cell<u64>,
    /// The cached keys the DSA indexer has scored ([`Model::select_dsa`]), counted for tests and benchmarks.
    pub dsa_rows_scored: std::cell::Cell<u64>,
    /// The token passes of the `step_chunk_with` in progress, one id a token (`pass_of`), and the last id handed out.
    passes: std::cell::RefCell<Vec<u64>>,
    pass_seq: std::cell::Cell<u64>,
    /// The most rows a lazy replay derives in ONE `kv_b_proj` product ([`Model::derive_kv_many`]): 256 (a batch's
    /// products are then at most ~75 MB at K3.1, and a GPU backend's `bf16_many` stays on its integer route). Tests
    /// lower it to cross the batch boundary; 1 is the one-row-at-a-time path exactly. Values never depend on it.
    pub lazy_kv_batch: std::cell::Cell<usize>,
    /// Where the matmuls run when not on this CPU; `None` here. Read ONLY through [`Model::backend`].
    backend: Option<Box<dyn MatmulBackend>>,
    /// Set while [`Model::without_backend`] runs: [`Model::backend`] is then `None`, so every product is this CPU's.
    backend_off: std::cell::Cell<bool>,
    /// What the last referee run of a rule computed on ([`BackendRun`]); set by the referee's entry points.
    backend_run: std::cell::RefCell<BackendRun>,
}

/// **What a referee's run of one rule computed on**: set by `kanonic_dispute::adjudicate` and its siblings,
/// read with [`Model::backend_run`]. The backend's answer counts only when it is a RULING; on anything else the whole
/// rule runs again on this CPU, from the evidence, and the CPU's answer is the referee's, except a weight source that
/// fails: the CPU shares it, so the referee could not rule without a rerun.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BackendRun {
    /// No backend is installed: the CPU ran the rule.
    Cpu,
    /// The backend's run gave the ruling.
    Backend,
    /// The backend's run gave no ruling (`why`: its panic or its `Err`), and the CPU ran the whole rule again.
    CpuAfterBackend(String),
}

/// A device that computes the machine's matmuls: it must return exactly what
/// [`crate::ops::matmul_bf16`] and [`crate::ops::matmul_mxfp4`] return, dot for dot and grid for grid, or `None` to
/// let the CPU compute. `name` is the tensor's checkpoint name, so a device can keep the weights resident under it;
/// the model never hands a backend a seeded tensor (see [`Model::dots_mxfp4`]).
/// What [`MatmulBackend::layer_device`] is given for ONE KDA + MoE layer of one token.
pub struct LayerDeviceArgs<'a, 'm> {
    pub layer: usize,
    /// The token pass this layer belongs to: unique per `Model` for each token a `step_chunk_with` steps, the same for
    /// every layer of that token; 0 when unknown. Within one pass `b_list` only grows (a snapshot, once pushed, never
    /// changes), and a whole layer's `p` is the previous layer's output, so a backend may keep them on its device across
    /// the pass's layers. With 0 it keeps nothing.
    pub pass: u64,
    /// `layer ≡ 0 mod attn_res_block_size`: the residual restarts from the attention's output, and the post-attention
    /// mix also reads the layer's own input (`p`). Ignored for the FFN half alone.
    pub block_start: bool,
    /// The layer's input on the P grid; for the FFN half alone (`state` None), the post-attention residual `p_new`.
    pub p: &'a [i64],
    /// The snapshots so far (the block starts below this layer), ascending; for the FFN half alone, as the FFN half
    /// reads them (at a block start they already hold the layer's own input).
    pub b_list: &'a [Vec<i64>],
    /// The KDA layer's state for the whole layer; `None` for the FFN half alone, any MoE layer.
    pub state: Option<&'a mut crate::state::KdaLayerState>,
    /// A dense tensor by name (`Model::tf`).
    pub tensor: &'a dyn Fn(&str) -> std::borrow::Cow<'m, kanonic_load::weights::Int16Tensor>,
    /// An expert tensor by name (`Model::t4`), asked for only when the backend does not hold that name yet.
    pub expert: &'a dyn Fn(&str) -> std::rc::Rc<kanonic_load::weights::Mxfp4Tensor>,
    pub bias_q115: &'a [i64],
    pub exp_a: &'a [i16],
    pub branch_a: bool,
    pub q_scale: i64,
    pub num_experts: usize,
    pub top_k: usize,
    pub renormalize: bool,
    pub latent_norm: bool,
    pub luts: &'a crate::lut::Luts,
}

/// What [`MatmulBackend::layer_device_chunk`] is given: ONE KDA + MoE layer over a CHUNK of tokens, each token's input
/// and snapshots as [`LayerDeviceArgs`] gives one token's, the layer's state advanced token by token in order.
pub struct LayerChunkArgs<'a, 'm> {
    pub layer: usize,
    /// As [`LayerDeviceArgs::block_start`].
    pub block_start: bool,
    /// Each token's layer input on the P grid, in order.
    pub ps: &'a [Vec<i64>],
    /// Each token's snapshots so far (every token of a chunk has the same count at a layer).
    pub b_lists: &'a [Vec<Vec<i64>>],
    /// The layer's KDA state: `Some` runs the whole KDA + MoE layer; `None` runs the FFN half ALONE (an MLA layer's,
    /// after its attention half ran over the chunk), from each token's post-attention residual in `ps`.
    pub state: Option<&'a mut crate::state::KdaLayerState>,
    pub tensor: &'a dyn Fn(&str) -> std::borrow::Cow<'m, kanonic_load::weights::Int16Tensor>,
    pub expert: &'a dyn Fn(&str) -> std::rc::Rc<kanonic_load::weights::Mxfp4Tensor>,
    pub bias_q115: &'a [i64],
    pub exp_a: &'a [i16],
    pub branch_a: bool,
    pub q_scale: i64,
    pub num_experts: usize,
    pub top_k: usize,
    pub renormalize: bool,
    pub latent_norm: bool,
    pub luts: &'a crate::lut::Luts,
}

/// One DSA layer's indexer scores for the backend (`MatmulBackend::dsa_scores`): the layer's state
/// (its keys `ms.idx_k`, mirrored under `ms.idx_mirror`), the token's q (`heads·d`) and w (`heads`), wide KF19 values.
pub struct DsaArgs<'a> {
    pub layer: usize,
    pub ms: &'a mut crate::state::MlaLayerState,
    pub q: &'a [i32],
    pub w: &'a [i32],
    pub heads: usize,
    pub d: usize,
}

/// One MLA layer's attention core for the backend (`MatmulBackend::mla_attention`). `ms` is the layer's
/// state, whose cache the backend mirrors (`ms.mirror`); `dims` is `(h_n, dn, dr, dvh)`.
pub struct MlaAttnArgs<'a> {
    pub layer: usize,
    pub ms: &'a mut crate::state::MlaLayerState,
    pub q: &'a [i32],
    pub q_e: i32,
    pub att: &'a [usize],
    pub gate: &'a [u16],
    pub dims: (usize, usize, usize, usize),
    pub scale: i64,
    pub luts: &'a crate::lut::Luts,
}

/// [`MatmulBackend::mla_append`]'s arguments: the layer, its state (`ms`, its rows BEFORE this position's), the new
/// position's cache row (`c_kv`, `k_rot`, already stored), the `kv_a_layernorm` and `kv_b_proj` weights (by name; no
/// fault is armed when it is called), and `(h_n, dn, dr, dvh)`.
pub struct MlaAppendArgs<'a> {
    pub layer: usize,
    pub ms: &'a mut crate::state::MlaLayerState,
    pub c_kv: &'a [i32],
    pub k_rot: &'a [i32],
    pub norm: (&'a str, &'a Int16Tensor),
    pub kv_b: (&'a str, &'a Int16Tensor),
    pub dims: (usize, usize, usize, usize),
}

/// [`MatmulBackend::mla_front`]'s arguments: an MLA layer's pass up to its cache row and the row's derived k_pass / v
/// (spec §6.5, the machine's `mla_step`), for the device to run as ONE chain. `xn` is the input norm's store (on
/// `RMS_OUT_GRID`), `ms` the layer's state with its rows BEFORE this position's, `tensor` the dense tensors by name (no
/// fault is armed when it is called), `dims` (h_n, dn, dr, dvh), and on a DSA layer `dsa` the indexer's (heads, head
/// dim, top-k).
pub struct MlaFrontArgs<'a, 'm> {
    pub layer: usize,
    pub xn: &'a [i32],
    pub ms: &'a mut crate::state::MlaLayerState,
    pub tensor: &'a dyn Fn(&str) -> std::borrow::Cow<'m, Int16Tensor>,
    pub dims: (usize, usize, usize, usize),
    pub kv_lora: usize,
    pub dsa: Option<(usize, usize, usize)>,
}

/// What [`MatmulBackend::mla_front`] hands back: the new position's cache row (stored KF19: `c_kv`, `k_rot`), on a DSA
/// layer the indexer key's raw product (the machine makes the key: `Model::make_dsa_key`), and the Sites of everything
/// the front ran. The row's k_pass / v are on the device only, as after `mla_append`.
pub struct MlaFront {
    pub c_kv: Vec<i32>,
    pub k_rot: Vec<i32>,
    pub wk: Option<crate::ops::RawRows>,
    pub sites: Sites,
}

/// [`MatmulBackend::mla_back`]'s arguments: the same layer, its state with the new row and (a DSA layer) the new key
/// pushed, the dense tensors by name, the indexer's top-k (`None`: not a DSA layer, every position attends), the machine's selection over the
/// scores (`Model::dsa_selected`, asked only past top-k), the core's scale and the LUTs.
pub struct MlaBackArgs<'a, 'm> {
    pub layer: usize,
    pub ms: &'a mut crate::state::MlaLayerState,
    pub tensor: &'a dyn Fn(&str) -> std::borrow::Cow<'m, Int16Tensor>,
    pub topk: Option<usize>,
    pub select: &'a dyn Fn(&[i64]) -> Vec<usize>,
    pub scale: i64,
    pub luts: &'a crate::lut::Luts,
}

/// What [`MatmulBackend::mla_back`] hands back: the half's output (`o_proj`'s AF1 store), the selected set, the Sites.
pub struct MlaBack {
    pub out: Af1,
    pub sel: Vec<usize>,
    pub sites: Sites,
}

pub trait MatmulBackend {
    fn bf16(&self, name: &str, w: &kanonic_load::weights::Int16Tensor, x: &Af1) -> Option<crate::ops::RawRows>;
    /// Several BF16 products at once, each exactly what `bf16` returns, for a chunked prefill. `None` (the default)
    /// lets the model compute them one by one; a device picks its kernel by the chunk's size (the measured
    /// crossovers). The order of `xs` is preserved in the result.
    fn bf16_many(
        &self,
        _name: &str,
        _w: &kanonic_load::weights::Int16Tensor,
        _xs: &[Af1],
    ) -> Option<Vec<crate::ops::RawRows>> {
        None
    }
    /// Several BF16 products of ONE activation in one round trip (an MLA pass's products grouped by
    /// their input), each flagged in `stored` AF1-stored where it was computed (on a
    /// device K1 then K2M, only the values, the base and the store's observations read back), the others raw, in the
    /// order of `ws`. A raw product is exactly what `bf16` returns; a stored one is that product then
    /// [`crate::ops::RawRows::to_af1`], its Sites those calls'. `None` (the default): the model computes them one by one.
    fn bf16_shared_stored(
        &self,
        _ws: &[(&str, &kanonic_load::weights::Int16Tensor)],
        _x: &Af1,
        _stored: &[bool],
    ) -> Option<Vec<crate::ops::Dots>> {
        None
    }
    /// An MXFP4 product on the backend, with the alignment Sites its rows record (`ops::mxfp4_align`'s
    /// `max_align_spread` and `align_clamp_hits`; the same in the hooks). `None` (the default) lets the model compute it.
    fn mxfp4(&self, _name: &str, _w: &kanonic_load::weights::Mxfp4Tensor, _x: &crate::ops::Mxfp8Vec) -> Option<(crate::ops::RawRows, Sites)> {
        None
    }
    /// Several MXFP4 products at once, each exactly what `mxfp4` returns, so a device can queue them and
    /// synchronize once. `None` (the default) lets the model compute them one by one.
    fn mxfp4_many(
        &self,
        _items: &[(&str, &kanonic_load::weights::Mxfp4Tensor, &crate::ops::Mxfp8Vec)],
    ) -> Option<(Vec<crate::ops::RawRows>, Sites)> {
        None
    }
    /// The selected experts' whole middle on the device: batch 1 (each `w13` pair of names against
    /// `lat8`), the conversions between the batches (`to_af1`, `af1_to_q69`, `situ_glu`, `af1_store_i64` at −21,
    /// `af1_to_mxfp8`), and batch 2 (each `w2` against its expert's activation). The tensors come by NAME,
    /// and `fetch` gives the host tensor only for a name the backend does not already hold. Returns the w2 products in
    /// order, STORED AS AF1 (each expert's `RawRows::to_af1`, done on the device), and the `Sites` the
    /// conversions and stores recorded (merged by the model). `None` (the default) lets the model run them itself.
    fn moe_experts(
        &self,
        _w13: &[(&str, &str)],
        _w2: &[&str],
        _lat8: &crate::ops::Mxfp8Vec,
        _luts: &crate::lut::Luts,
        _fetch: &dyn Fn(&str) -> Rc<kanonic_load::weights::Mxfp4Tensor>,
    ) -> Option<(Vec<Af1>, Sites)> {
        None
    }
    /// A KDA layer's heads (decay, sk, δ, update, o; ops::kda_head_step without fault hooks) on the device,
    /// the state RESIDENT there: on first use (or when `state` is not `on_device`) the backend uploads `state`'s
    /// host copy and sets `on_device`; afterwards the device's copy is the state. Inputs per head, concatenated: α
    /// (dk), β (1), k, q (dk), v (dv). Returns o (heads × dv, grid 2^-24), the state's amax, and the saturation
    /// count. `None` (the default) lets the model run the heads itself.
    #[allow(clippy::too_many_arguments)]
    fn kda_heads(
        &self,
        _layer: usize,
        _state: &mut crate::state::KdaLayerState,
        _alpha: &[u16],
        _beta: &[u16],
        _k: &[i16],
        _q: &[i16],
        _v: &[i32],
    ) -> Option<(Vec<i64>, i64, u64)> {
        None
    }
    /// A dense MLP (`mlp_bf16`: g and u products, the middle's conversions, the activation's AF1 store at
    /// −21, the down product and its AF1 store) CHAINED on the device, nothing returning to the host between the steps.
    /// `names` and `ws` are gate, up, down. Returns the down product stored as AF1 and the Sites the conversions and
    /// stores recorded. `None` (the default, or a backend that declines) lets the model compute it.
    fn mlp_dense(&self, _names: [&str; 3], _ws: [&Int16Tensor; 3], _xa: &Af1, _luts: &crate::lut::Luts) -> Option<(Af1, Sites)> {
        None
    }
    /// The KDA head norm and gate, `ops::rmsnorm(o_h, e, w, site)` then `kf19_scale_q115(·, gate)` per
    /// element, on the head outputs the LAST `kda_heads` call left on the device (heads × dv). Returns the normed and
    /// the gated values (heads × dv each), the Sites the norms recorded, and the gate's saturation count (the model
    /// adds it at `kda_gated`). `None` (the default, or a backend that declines) lets the model compute them.
    fn kda_norm_gate(
        &self,
        _heads: usize,
        _dv: usize,
        _e: i32,
        _w: &Int16Tensor,
        _gate: &[i64],
        _site: &str,
    ) -> Option<(Vec<i32>, Vec<i32>, Sites, u64)> {
        None
    }
    /// Bring a device-held KDA state back into `state` and clear `on_device` (and also the conv
    /// windows and `conv_on_device`). A backend that never moved a state does nothing.
    fn sync_kda_state(&self, _layer: usize, _state: &mut crate::state::KdaLayerState) {}
    /// The state tree's KDA head leaves (`value_leaf` of each head's `S` as i32 LE `[dk][dv]`, a 32-byte digest) of
    /// `layers`, hashed where the device holds the states, in the order given then head order. `None`
    /// (the default, or a layer not held by this device for its state): the caller syncs and hashes the host copy.
    fn kda_head_leaves(&self, _layers: &[(usize, &crate::state::KdaLayerState)]) -> Option<Vec<[u8; 32]>> {
        None
    }
    /// Bring a device-held KDA layer's conv windows back into `state` and clear `conv_on_device`, the state's `S` left
    /// on the device. A backend that never moved them does nothing.
    fn sync_kda_windows(&self, _layer: usize, _state: &mut crate::state::KdaLayerState) {}
    /// ONE WHOLE KDA + MoE layer of one token on a device: the pre-attention mix, the input
    /// norm, the KDA attention, the residual add, the post-attention mix and norm, the MoE, the residual add. Returns the
    /// layer's output (`p_out`), its post-attention residual (`mid`, B10) and every Site the host path records; the caller
    /// pushes `p` onto the snapshots at a block start. `None` declines, and the halves run.
    /// An MLA layer's attention core (`ops::mla_attention_core`) on the device, the cache MIRRORED there.
    /// Returns the gated values, their KF19 saturations, the logits' |max| and the softmax's LUT clamps; `None` (the
    /// default) lets the model compute it.
    fn mla_attention(&self, _a: MlaAttnArgs<'_>) -> Option<(Vec<i32>, u64, i64, u64)> {
        None
    }
    /// The derived row (`k_pass`, `v`) of the position being appended, computed ON the device and stored straight into
    /// its mirror of the layer's cache, with [`Model::derive_kv`]'s Sites (the append's): `c_kv`'s norm, the `kv_b_proj`
    /// product, the per-head stores. When it answers, the mirror holds the position's row and `ms.mirror` says so; the
    /// machine keeps the row's `k_pass`/`v` EMPTY on its side, and a CPU path that reads them derives them again first
    /// ([`Model::hydrate_mla_rows`]). `None` (the default) lets the machine derive the row.
    fn mla_append(&self, _a: MlaAppendArgs<'_>) -> Option<Sites> {
        None
    }
    /// An MLA layer's pass on the device, in two calls with the machine between them. The FRONT: the
    /// products on `xn` (q_a, kv_a, the gate's g, a DSA layer's wk and weights_proj) and their stores, q_a's norm, the
    /// products on the q latent (q_b, wq_b) and their stores, the cache row's stores (k_rot into the mirror), and the
    /// row's k_pass / v into the mirror (as `mla_append`). The machine then makes the indexer key from `wk` and pushes
    /// the row and the key; the BACK: the key into the device's key mirror and its scores, the selection (the machine's
    /// `select`, past top-k only), the gate, the core and `o_proj`. `None` from the front (the default) lets the machine
    /// run the pass; a front taken is followed by its back, which then must answer.
    fn mla_front(&self, _a: MlaFrontArgs<'_, '_>) -> Option<MlaFront> {
        None
    }
    /// The back of [`MatmulBackend::mla_front`].
    fn mla_back(&self, _a: MlaBackArgs<'_, '_>) -> Option<MlaBack> {
        None
    }
    /// A DSA layer's indexer scores (`ops::dsa_score` of every cached position) on the device, the keys
    /// MIRRORED there. `None` (the default) lets the model compute them.
    fn dsa_scores(&self, _a: DsaArgs<'_>) -> Option<Vec<i64>> {
        None
    }
    /// How many layer states the backend holds on the device (0 for a backend that keeps none).
    fn device_states(&self) -> usize {
        0
    }
    fn layer_device(&self, _a: LayerDeviceArgs<'_, '_>) -> Option<(Vec<i64>, Vec<i64>, Sites)> {
        None
    }
    /// ONE KDA + MoE layer over a CHUNK of two tokens or more on a device: each token's arithmetic the
    /// one-token step's ([`MatmulBackend::layer_device`]), the layer's work batched over the chunk. Returns each token's
    /// layer output and post-attention residual, in order, and every Site; the caller pushes each token's input onto its
    /// snapshots at a block start. `None` (the default, or a backend that declines) runs the one-token step per token.
    fn layer_device_chunk(&self, _a: LayerChunkArgs<'_, '_>) -> Option<(Vec<Vec<i64>>, Vec<Vec<i64>>, Sites)> {
        None
    }
    /// The WHOLE KDA attention of one token on a device, from `xa` (the normed input) to the o_proj
    /// output's AF1 store, the recurrence state and the conv windows resident there (each marked on the device, and
    /// brought back by [`MatmulBackend::sync_kda_state`]). `t` reads a tensor by name. Returns the output and every Site
    /// the host path records; `None` declines, and the host path runs.
    #[allow(clippy::too_many_arguments)]
    fn kda_attention<'m>(
        &self,
        _layer: usize,
        _state: &mut crate::state::KdaLayerState,
        _xa: &Af1,
        _t: &dyn Fn(&str) -> std::borrow::Cow<'m, kanonic_load::weights::Int16Tensor>,
        _exp_a: &[i16],
        _branch_a: bool,
        _q_scale: i64,
        _luts: &crate::lut::Luts,
    ) -> Option<(Af1, Sites)> {
        None
    }
    /// Make an expert tensor resident ahead of use (no product, no output). A backend without residency
    /// does nothing.
    fn preload_mxfp4(&self, _name: &str, _w: &kanonic_load::weights::Mxfp4Tensor) {}
    /// Free EVERY buffer the backend holds on its device (weights, states, mirrors, tables, scratch); the next call
    /// uploads afresh. The referee calls it before each rule's run on the backend, so what a rule needs on the
    /// device never depends on the rules before it. A state still held on the device (`KdaLayerState::on_device`)
    /// loses that copy: sync it first. The default (a backend that holds nothing) does nothing.
    fn release(&self) {}
    /// The tile a replay of KNOWN tokens (a challenger's catch-up, a decision claim's input) runs in, in tokens: the
    /// chunk this backend computes best. The values do not depend on it (a pass's digests are the per-pass path's,
    /// `kanonic_dispute::posts`); only the speed and the memory do. 128 unless a backend says otherwise.
    fn replay_tile(&self) -> usize {
        128
    }
    /// Whether the model runs an MLA layer's attention half over a chunk of `tokens` with this backend's products
    /// ([`Model::mla_chunk_step`]), counted when it does (the model takes the chunk once this says yes).
    /// `false` (the default) keeps every token's half on the one-token path.
    fn take_mla_chunk(&self, _tokens: usize) -> bool {
        false
    }
}

/// Spec §1: the config values K3-Q FIXES instead of reading. A config naming another value describes a different
/// function, so it is refused by name, never run with K3-Q's constants. Absent means the model code's own default:
/// for `hidden_act` that is `"silu"`, so an absent activation is refused; for the router fields it is the value
/// K3-Q implements. Called first by [`Model::new`]; public so the refusals can be tested without weights.
/// Where a trace value comes from (spec §8.3), as [`Model::step_chunk_with`]'s sink receives it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TraceAt {
    /// Stage `j`'s vector `v_j`: 0 is the embedding residual, `l + 1` layer `l`'s output.
    Out(usize),
    /// Layer `l`'s post-attention residual `m_l`, where its attention half ends and its FFN half begins.
    Mid(usize),
}

pub fn check_fixed_config(cfg: &K3Config) -> Result<(), String> {
    let eps = 1.0 / crate::ops::RMS_EPS_DEN as f64;
    if cfg.rms_norm_eps != eps {
        return Err(format!("model: rms_norm_eps = {:e}; K3-Q implements {eps:e} only", cfg.rms_norm_eps));
    }
    let (b, bl) = (crate::lut::SITU_BETA as f64, crate::lut::SITU_LINEAR_BETA as f64);
    if cfg.activation_situ_beta != b || cfg.activation_situ_linear_beta != bl {
        return Err(format!(
            "model: activation_situ_beta = {}, activation_situ_linear_beta = {}; K3-Q implements {b} and {bl} only",
            cfg.activation_situ_beta, cfg.activation_situ_linear_beta
        ));
    }
    if cfg.hidden_act.as_deref() != Some("situ") {
        return Err(format!(
            "model: hidden_act = {:?}; K3-Q implements \"situ\" only (absent means \"silu\" in the model's code)",
            cfg.hidden_act
        ));
    }
    if let Some(f) = cfg.moe_router_activation_func.as_deref().filter(|f| *f != "sigmoid") {
        return Err(format!("model: moe_router_activation_func = {f:?}; K3-Q implements \"sigmoid\" only"));
    }
    if let Some(m) = cfg.topk_method.as_deref().filter(|m| *m != "noaux_tc") {
        return Err(format!("model: topk_method = {m:?}; K3-Q implements \"noaux_tc\" only"));
    }
    let (groups, kept) = (cfg.num_expert_group.unwrap_or(1), cfg.topk_group.unwrap_or(1));
    if cfg.use_grouped_topk.unwrap_or(true) && (groups != 1 || kept != 1) {
        return Err(format!(
            "model: use_grouped_topk with num_expert_group = {groups}, topk_group = {kept}; K3-Q implements one group only"
        ));
    }
    if let Some(r) = cfg.routed_scaling_factor.filter(|r| *r != 1.0) {
        return Err(format!("model: routed_scaling_factor = {r}; K3-Q implements 1.0 only"));
    }
    if cfg.tie_word_embeddings == Some(true) {
        return Err("model: tie_word_embeddings = true; K3-Q implements a separate lm_head only".into());
    }
    // The MLA keeps every query/key part unrotated and applies the output gate. The model code's default for
    // both switches is false, so absent is refused like false.
    if cfg.mla_use_nope != Some(true) {
        return Err(format!("model: mla_use_nope = {:?}; K3-Q implements true only (NoPE; the model code's default is false)", cfg.mla_use_nope));
    }
    if cfg.mla_use_output_gate != Some(true) {
        return Err(format!(
            "model: mla_use_output_gate = {:?}; K3-Q implements true only (the model code's default is false)",
            cfg.mla_use_output_gate
        ));
    }
    if cfg.rope_theta_present {
        return Err("model: rope_theta is present; K3-Q's MLA has no rotation (mla_use_nope)".into());
    }
    if cfg.rope_scaling_present {
        return Err("model: rope_scaling is present; K3-Q's MLA has no rotation (mla_use_nope)".into());
    }
    // The KDA short convolution is four taps: three kept windows (spec §8.1) and the pass's own row. Another size was
    // read and computed as four.
    if cfg.linear_attn.short_conv_kernel_size != 4 {
        return Err(format!(
            "model: linear_attn_config.short_conv_kernel_size = {}; K3-Q implements 4 only",
            cfg.linear_attn.short_conv_kernel_size
        ));
    }
    Ok(())
}

impl Model {
    /// `exp(A_log)` per KDA layer is DERIVED here from the checkpoint's own raw `A_log` words through the spec's `L_alog`
    /// table (spec §3.4): one table every host shares, so no platform `exp` and no sidecar decides a decay constant. A
    /// non-finite word is refused by name.
    pub fn new(cfg: K3Config, weights: WeightStore, luts: Luts) -> Result<Model, String> {
        check_fixed_config(&cfg)?;
        if let Some(lb) = cfg.linear_attn.gate_lower_bound {
            if lb != -5.0 {
                return Err("model: gate_lower_bound, when present, must be -5.0 (D6)".into());
            }
        }
        // Absent gate_lower_bound selects the softplus gate branch (spec §6.4): a DIFFERENT formula, never a defaulted
        // −5.0.
        if !cfg.linear_attn.use_full_rank_gate {
            return Err("model: only use_full_rank_gate = true is implemented".into());
        }
        let mut exp_a_log = BTreeMap::new();
        for (&l, words) in &weights.a_log_words {
            if l >= cfg.num_hidden_layers || cfg.layer_kind(l) != LayerKind::Kda {
                return Err(format!("model: A_log at layer {l}, which is not a KDA layer"));
            }
            let row = words
                .iter()
                .enumerate()
                .map(|(h, &w)| {
                    luts.exp_a_log_q411(w).ok_or_else(|| format!("model: A_log at layer {l} head {h} is not finite (bf16 word 0x{w:04x})"))
                })
                .collect::<Result<Vec<i16>, String>>()?;
            exp_a_log.insert(l, row);
        }
        // Every KDA layer this load holds: kda_z9's alignment exact for every input (spec §11), or the model is refused.
        for l in 0..cfg.num_hidden_layers {
            if cfg.layer_kind(l) != LayerKind::Kda {
                continue;
            }
            let pre = format!("model.layers.{l}.self_attn.");
            // The q and k conv taps: the L2 input grid e_min + e_w − 15 stays in [−120, 0] for every window base
            // (spec §11). The v tap is not bound: it does not feed L2. Each present tap is checked
            // BEFORE the decay pair's `continue`: an incomplete weight store must not skip the q/k range (with only
            // `dt_bias` removed, a loop that `continue`d first would return success).
            for (part, name) in [("q", format!("{pre}q_conv1d.weight")), ("k", format!("{pre}k_conv1d.weight"))] {
                if !weights.tensors.contains_key(&name) {
                    continue;
                }
                let e_w = get_int16(&weights, &name)?.e_rows[0];
                crate::ops::check_conv_tap_exponents(e_w, part).map_err(|e| format!("model: KDA layer {l}: {e}"))?;
            }
            let (fb, dt) = (format!("{pre}f_b_proj.weight"), format!("{pre}dt_bias"));
            if !(weights.tensors.contains_key(&fb) && weights.tensors.contains_key(&dt)) {
                continue;
            }
            let (fb, dt) = (get_int16(&weights, &fb)?, get_int16(&weights, &dt)?);
            crate::ops::check_kda_z9_exponents(&fb.e_rows, fb.cols, dt.e_rows[0]).map_err(|e| format!("model: KDA layer {l}: {e}"))?;
        }
        let mut bias_q115 = BTreeMap::new();
        for l in 0..cfg.num_hidden_layers {
            if !cfg.is_moe(l) {
                continue;
            }
            // A partial load (`LoadOptions::layers`, one layer at a time; `LoadOptions::half`, one half of one) holds
            // only some layers. The bias is the router's, so it belongs to the FFN half: a layer's FFN half is loaded
            // iff its post-attention norm is (`ffn_marker`), and a loaded MoE FFN half still MUST have its bias (the
            // error below stays for that case). An attention-only load needs no bias and holds none.
            if !weights.tensors.contains_key(&kanonic_load::weights::ffn_marker(l)) {
                continue;
            }
            let name = format!("model.layers.{l}.block_sparse_moe.gate.e_score_correction_bias");
            let t = get_int16(&weights, &name)?;
            bias_q115.insert(l, bias_q115_from_row(&t.q, t.e_rows[0]));
        }
        let q_scale_q15 = inv_sqrt_q15(cfg.linear_attn.head_dim);
        let mla_scale_q15 = inv_sqrt_q15(cfg.qk_nope_head_dim + cfg.qk_rope_head_dim);
        Ok(Model {
            cfg,
            weights,
            luts,
            exp_a_log,
            q_scale_q15,
            mla_scale_q15,
            bias_q115,
            bnd: std::cell::RefCell::new(None),
            bnd_state: std::cell::Cell::new(true),
            fault: std::cell::RefCell::new(None),
            kda_fault: std::cell::RefCell::new(None),
            sel_fault: std::cell::RefCell::new(None),
            af1_fault: std::cell::RefCell::new(None),
            state_read_fault: std::cell::RefCell::new(None),
            mxfp4_align_fault: std::cell::RefCell::new(None),
            backend: None,
            attn_set_fault: std::cell::RefCell::new(None),
            dsa_select_fault: std::cell::RefCell::new(None),
            weight_row_fault: std::cell::RefCell::new(None),
            fault_effect: std::cell::Cell::new(FaultEffect::default()),
            lazy_kv_derived: std::cell::Cell::new(0),
            dsa_rows_scored: std::cell::Cell::new(0),
            passes: std::cell::RefCell::new(Vec::new()),
            pass_seq: std::cell::Cell::new(0),
            lazy_kv_batch: std::cell::Cell::new(256),
            backend_off: std::cell::Cell::new(false),
            backend_run: std::cell::RefCell::new(BackendRun::Cpu),
        })
    }

    /// Record one firing of a fault hook, and whether it MOVED the value it
    /// wrote. The single writer of the fault-effect witness: every hook
    /// calls it, and a new hook added without calling it would be a seed kind
    /// whose effectiveness nothing can see — which is why the harness asserts
    /// `applied > 0` for every seed it places rather than trusting the count.
    fn note_fault(&self, changed: bool) {
        let mut e = self.fault_effect.get();
        e.applied += 1;
        e.changed += u32::from(changed);
        self.fault_effect.set(e);
    }

    /// The fault-effect witness accumulated since the last [`Model::reset_fault_effect`].
    pub fn fault_effect(&self) -> FaultEffect {
        self.fault_effect.get()
    }

    /// Zero the fault-effect witness. A harness calls this immediately before the run it
    /// intends to measure — a witness read without a reset in front of it is a
    /// witness for some earlier run, which is the stale-baseline shape.
    pub fn reset_fault_effect(&self) {
        self.fault_effect.set(FaultEffect::default());
    }

    /// **The seed hooks that are ARMED** (any `Some`), by name: empty in every honest run. A referee refuses to rule
    /// while one is (`kanonic_dispute::adjudicate`): the hooks are public fields of one build's `Model`, for the tests
    /// and the demonstrations, so an embedder that arms one by accident must get no ruling from it, never a seeded one.
    pub fn armed_fault_hooks(&self) -> Vec<&'static str> {
        let mut armed = Vec::new();
        let mut note = |on: bool, name: &'static str| {
            if on {
                armed.push(name);
            }
        };
        note(self.fault.borrow().is_some(), "fault");
        note(self.kda_fault.borrow().is_some(), "kda_fault");
        note(self.sel_fault.borrow().is_some(), "sel_fault");
        note(self.af1_fault.borrow().is_some(), "af1_fault");
        note(self.state_read_fault.borrow().is_some(), "state_read_fault");
        note(self.mxfp4_align_fault.borrow().is_some(), "mxfp4_align_fault");
        note(self.attn_set_fault.borrow().is_some(), "attn_set_fault");
        note(self.dsa_select_fault.borrow().is_some(), "dsa_select_fault");
        note(self.weight_row_fault.borrow().is_some(), "weight_row_fault");
        armed
    }

    /// Emit a typed boundary: integral `vals`, separate `grid`. Never
    /// dequantizes. See [`Boundary`].
    fn tr_bnd(&self, label: &str, vals: &[i64], grid: i32) {
        if let Some(b) = self.bnd.borrow_mut().as_mut() {
            b.push(Boundary {
                label: label.to_string(),
                vals: vals.to_vec(),
                grid,
            });
        }
    }

    /// Same, for i16-valued boundaries (AF1 payloads). Widening i16 -> i64 is
    /// exact, so no information is lost; the grid still travels separately.
    fn tr_bnd_i16<T: Copy + Into<i64>>(&self, label: &str, vals: &[T], grid: i32) {
        if self.bnd.borrow().is_some() {
            let v: Vec<i64> = vals.iter().map(|&x| x.into()).collect();
            self.tr_bnd(label, &v, grid);
        }
    }

    /// Emit the state boundaries B6-B9 for layer `l` at token `t`.
    ///
    /// B6–B9 are views of the persistent state, whose canonical form is the KF19
    /// serialization (spec §8). B1–B5/B10 are transient values inside a layer.
    /// This capture authenticates neither kind: it is a diagnostic channel.
    ///
    /// `when` is "in" or "out": B6/B7 are per-layer state read AND written, and
    /// one side alone could not tell "the step read the right prior state" from
    /// "the step wrote the right next state".
    fn tr_state_bnd(&self, l: usize, t: usize, when: &str, st: &LayerState) {
        if self.bnd.borrow().is_none() || !self.bnd_state.get() {
            return;
        }
        match st {
            LayerState::Kda(ks) => {
                let v: Vec<i64> = ks.s().iter().map(|&x| x as i64).collect();
                self.tr_bnd(
                    &format!("l{l}.t{t}.B6_kda_state_{when}"),
                    &v,
                    KDA_STATE_GRID,
                );
                // B7: three projections x three positions, each an AF1 window.
                // Flattened in a FIXED order (proj-major, oldest position first)
                // because the order is what a reconstruction must agree on.
                for (pi, proj) in ks.conv().iter().enumerate() {
                    for (wi, a) in proj.iter().enumerate() {
                        let cv: Vec<i64> = a.vals.iter().map(|&x| x as i64).collect();
                        self.tr_bnd(
                            &format!("l{l}.t{t}.B7_kda_conv_{when}.p{pi}.w{wi}"),
                            &cv,
                            a.e,
                        );
                    }
                }
            }
            LayerState::Mla(ms) => {
                // B8: the APPENDED entry only. The existing cache is immutable,
                // so carrying it whole would both bloat the trace and hide the
                // one thing that matters here — an in-place rewrite of an older
                // entry. Emitting only the tail makes such a rewrite visible as a
                // missing or mismatched append rather than a diff in a blob.
                if let (Some(ck), Some(kr)) = (ms.c_kv.last(), ms.k_rot.last()) {
                    let n = ms.c_kv.len();
                    let cv: Vec<i64> = ck.iter().map(|&x| x as i64).collect();
                    self.tr_bnd(
                        &format!("l{l}.t{t}.B8_mla_append_{when}.ckv.n{n}"),
                        &cv,
                        MLA_CACHE_GRID,
                    );
                    let kv: Vec<i64> = kr.iter().map(|&x| x as i64).collect();
                    self.tr_bnd(
                        &format!("l{l}.t{t}.B8_mla_append_{when}.krot.n{n}"),
                        &kv,
                        MLA_CACHE_GRID,
                    );
                    // On a DSA layer, a DSA layer's entry also carries the
                    // indexer key, on RMS_OUT_GRID. Absent on K3, so K3's
                    // boundary schedule is unchanged.
                    if let Some(ik) = ms.idx_k.last() {
                        let iv: Vec<i64> = ik.iter().map(|&x| x as i64).collect();
                        self.tr_bnd(&format!("l{l}.t{t}.B8_mla_append_{when}.idxk.n{n}"), &iv, RMS_OUT_GRID);
                    }
                }
            }
        }
    }

    /// RNE(2^15/√(qk_nope+qk_rope)) — the spec §6.5 softmax scale, as the exact integer.
    pub fn mla_scale(&self) -> i64 {
        self.mla_scale_q15
    }

    /// One routed expert's (w1, w3, w2) MXFP4 tensors: public weight data.
    /// A consumer must authenticate them against the checkpoint root.
    pub fn expert_mxfp4(&self, l: usize, e: usize) -> (Rc<Mxfp4Tensor>, Rc<Mxfp4Tensor>, Rc<Mxfp4Tensor>) {
        let pre = format!("model.layers.{l}.block_sparse_moe.experts.{e}");
        (
            self.t4(&format!("{pre}.w1.weight")),
            self.t4(&format!("{pre}.w3.weight")),
            self.t4(&format!("{pre}.w2.weight")),
        )
    }

    /// One int16 (BF16-side, spec §3.2) tensor by checkpoint name: public weight data,
    /// as [`Model::expert_mxfp4`] serves the experts. A consumer must authenticate it against the checkpoint root.
    pub fn int16_tensor(&self, name: &str) -> &Int16Tensor {
        self.t(name)
    }

    pub fn new_state(&self) -> State {
        State::empty_for(&self.cfg)
    }

    fn t(&self, name: &str) -> &Int16Tensor {
        get_int16(&self.weights, name).unwrap_or_else(|e| panic!("{e}"))
    }

    /// `t`, with the seeded weight fault applied if it names this tensor.
    /// **The third fault hook.**
    ///
    /// The first two live in [`Model::dots_bf16`] and [`Model::dots_mxfp4`],
    /// which between them cover the BF16 matmuls and the MXFP4 expert bodies.
    /// Everything else — the RMSNorm weights, the AttnRes mix pair, the KDA
    /// conv kernels, `dt_bias`, `o_norm`, the embedding, the final norm — was
    /// read with a bare `t()` and could not be seeded at all.
    ///
    /// **That was not "untested", it was invisible:** a weight family that cannot be seeded is a fraud no seeded test
    /// can show convicted, and nothing lists it as missing. `dt_bias` was one.
    ///
    /// **Same semantics as the first hook, deliberately.** `dots_bf16` adds
    /// `delta * x[col]` to row `row`'s dot, which is exactly what perturbing
    /// `q[row * cols + col]` does to that dot — the two hooks model the same
    /// fraud, so a row seeded through either proves the same thing. Here the
    /// perturbation is applied to the stored quantized weight itself, which is
    /// the only form available where there is no dot to perturb.
    ///
    /// Clones only when the fault names this tensor; the honest path borrows
    /// and copies nothing, exactly as `dots_mxfp4` does.
    /// **Public** so that a tool or test outside the machine (the `stream` tool, the GPU engine's exactness tests) reads
    /// a tensor exactly as the machine does, seeded fault included. Reading `weights.tensors` directly bypasses the
    /// fault hook.
    pub fn tf(&self, name: &str) -> std::borrow::Cow<'_, Int16Tensor> {
        let w = self.t(name);
        let seeded = self.fault.borrow().as_ref().and_then(|f| {
            if f.tensor != name {
                return None;
            }
            assert!(f.row < w.rows && f.col < w.cols, "fault site out of range");
            let mut t = w.clone();
            let i = f.row * w.cols + f.col;
            let before = t.q[i];
            t.q[i] = t.q[i].saturating_add(f.delta);
            // The store SATURATES, so a coordinate already at ±32767
            // absorbs the seed and this hook returns a tensor identical to the
            // honest one. Only the stored value is checkable here — `tf` hands
            // back a whole tensor and cannot know the coefficient its caller
            // will multiply this coordinate by, so a seed that moves the weight
            // into a zero activation still counts as `changed`.
            self.note_fault(t.q[i] != before);
            Some(t)
        });
        let mut out = match seeded {
            Some(t) => std::borrow::Cow::Owned(t),
            None => std::borrow::Cow::Borrowed(w),
        };
        // The eighth hook: several elements of one row, each saturating.
        if let Some(f) = self.weight_row_fault.borrow().as_ref() {
            if f.tensor == name {
                let t = out.to_mut();
                let mut moved = false;
                for &(c, d) in &f.cols {
                    assert!(f.row < t.rows && c < t.cols, "row fault site out of range");
                    let i = f.row * t.cols + c;
                    let before = t.q[i];
                    t.q[i] = t.q[i].saturating_add(d);
                    moved |= t.q[i] != before;
                }
                self.note_fault(moved);
            }
        }
        out
    }

    /// An MXFP4 operand: the eager map (dense-stored experts) or the lazy packed source
    /// (`kanonic_load::weights::LazyExperts`, decoded on demand and LRU-cached).
    /// An `Rc` so both sources hand out the same thing without a copy.
    fn t4(&self, name: &str) -> Rc<Mxfp4Tensor> {
        self.weights
            .mxfp4(name)
            .unwrap_or_else(|| panic!("missing/mistyped MXFP4 tensor `{name}`"))
    }

    // -------------------------------------------------------------------
    // Residual stream helpers (P at i32 grid 2^-16, spec §6.1)
    // -------------------------------------------------------------------

    /// Realign an AF1 vector to the P grid (one RNE per element when the
    /// AF1 grid is finer — decision D1) and add into `p` (sat32 counted).
    pub fn add_af1_into_p(p: &mut [i64], a: &Af1, sites: &mut Sites) {
        assert_eq!(p.len(), a.vals.len());
        let mut amax: i64 = 0;
        for (pj, &av) in p.iter_mut().zip(&a.vals) {
            // Checked in every build: an `as` cast and a `+` would wrap in a release build.
            let add = i64::try_from(regrid_i128(av as i128, a.e, P_GRID)).expect("residual add: the term leaves 64 bits");
            let sum = pj.checked_add(add).expect("residual add: the sum leaves 64 bits");
            let clamped = sat32(sum) as i64;
            if clamped != sum {
                sites.p_grid_sat += 1;
            }
            *pj = clamped;
            amax = amax.max(clamped.abs());
        }
        sites.observe_amax_int("attnres_p", amax, P_GRID);
    }

    pub fn af1_to_p(a: &Af1, sites: &mut Sites) -> Vec<i64> {
        let mut p = vec![0i64; a.vals.len()];
        Self::add_af1_into_p(&mut p, a, sites);
        p
    }

    /// AttnRes mix (spec §6.3, `mix`): entries `[B…, P]` on the P grid;
    /// per entry `k = v/rms(v, 1e-5)` via `rms_scale`, score
    /// `s_j = Σ_d k_jd·ŵ_d` with ŵ the precombined norm⊙proj (§3.2
    /// per-tensor) — computed as one `divRNE(dot_j·2^(20+e_w), s_j)` to
    /// Q5.10; softmax via `L_exp`; output `Σ p_j·v_j` over the RAW entries
    /// (spec §6.3), staying on the P grid.
    pub fn mix(&self, p: &[i64], b: &[Vec<i64>], pair_name: &str, sites: &mut Sites) -> Vec<i64> {
        let w = &self.tf(pair_name);
        let entries: Vec<&[i64]> = b.iter().map(|v| v.as_slice()).chain([p]).collect();
        crate::ops::mix_entries(&entries, w, &self.luts, sites)
    }

    // -------------------------------------------------------------------
    // KDA (spec §6.4, schedule "KDA")
    // -------------------------------------------------------------------

    fn kda_step(
        &self,
        l: usize,
        xn: &[i32], // RMSNorm_in output (KF19 wide values; R11-0: still the RMS_OUT_GRID range)
        ls: &mut KdaLayerState,
        sites: &mut Sites,
    ) -> Af1 {
        let cfg = &self.cfg.linear_attn;
        let (h_n, dk) = (cfg.num_heads, cfg.head_dim);
        let dv = dk;
        let pre = format!("model.layers.{l}.self_attn.");
        let xa = Af1 {
            vals: xn.to_vec(),
            e: RMS_OUT_GRID,
        };

        // The whole attention on the device, unless a fault is armed (its hooks run on the host) or
        // the state boundaries are being captured (they read the host's intermediate values every token).
        if let Some(b) = self.backend() {
            let armed = self.fault.borrow().is_some()
                || self.kda_fault.borrow().is_some()
                || self.af1_fault.borrow().is_some()
                || self.weight_row_fault.borrow().is_some()
                || self.state_read_fault.borrow().is_some();
            let capturing = self.bnd.borrow().is_some() && self.bnd_state.get();
            if !armed && !capturing {
                let _s = crate::timing::span("kda.attention_device");
                let t = |n: &str| self.tf(n);
                if let Some((a, s)) = b.kda_attention(l, ls, &xa, &t, &self.exp_a_log[&l], cfg.gate_lower_bound.is_some(), self.q_scale_q15, &self.luts) {
                    sites.merge(s);
                    return a;
                }
            }
            // The host path reads the windows: bring them back if a device holds them.
            if ls.conv_on_device() {
                b.sync_kda_state(l, ls);
            }
        }
        // Sub-spans, so the host glue of a KDA step can be told from its device calls (self time).
        let s_proj = crate::timing::span("kda.proj");
        // Projections (BF16-matmul -> AF1).
        // `store_af1` is `to_af1` plus the seeded AF1-store fault (`None` in
        // every honest run).
        let (qn, kn_, vn) =
            (format!("{pre}q_proj.weight"), format!("{pre}k_proj.weight"), format!("{pre}v_proj.weight"));
        let pq = self.store_af1(&qn, &self.dots_bf16(&qn, &xa), sites);
        let pk = self.store_af1(&kn_, &self.dots_bf16(&kn_, &xa), sites);
        let pv = self.store_af1(&vn, &self.dots_bf16(&vn, &xa), sites);

        drop(s_proj);
        let s_conv = crate::timing::span("kda.conv");
        // conv4 + SiLU. Round-5 revision (spec §6.4): q/k stay on the EXACT
        // SiLU product grid for the scale-invariant L2-norm; only v takes
        // the Q3.12 ⟨calib⟩ store.
        let (q_ex, gq) = conv4_silu_exact(
            &ls.conv()[0],
            &pq,
            &self.tf(&format!("{pre}q_conv1d.weight")),
            &self.luts,
            sites,
        );
        let (k_ex, gk) = conv4_silu_exact(
            &ls.conv()[1],
            &pk,
            &self.tf(&format!("{pre}k_conv1d.weight")),
            &self.luts,
            sites,
        );
        let v_silu = conv4_silu(
            &ls.conv()[2],
            &pv,
            &self.tf(&format!("{pre}v_conv1d.weight")),
            &self.luts,
            sites,
        );
        ls.push_conv(0, pq);
        ls.push_conv(1, pk);
        ls.push_conv(2, pv);

        drop(s_conv);
        let s_decay = crate::timing::span("kda.decay");
        // Decay input z = W_fb·(W_fa·x) + dt_bias -> Q6.9 (schedule).
        let mid = self.dots_bf16(&format!("{pre}f_a_proj.weight"), &xa).to_af1(sites);
        let zraw = self.dots_bf16(&format!("{pre}f_b_proj.weight"), &mid);
        let dt = &self.tf(&format!("{pre}dt_bias"));
        let z9 = crate::ops::kda_z9(&zraw, dt, sites);
        // Decay α per (head, dk), Q0.16: two normative branches selected by the config's gate_lower_bound (spec §6.4).
        let alpha = crate::ops::kda_alpha(&z9, &self.exp_a_log[&l], h_n, dk, cfg.gate_lower_bound.is_some(), &self.luts, sites);

        // β = σ(W_b·x) per head, Q1.15.
        drop(s_decay);
        let s_beta = crate::timing::span("kda.beta");
        let braw = self.dots_bf16(&format!("{pre}b_proj.weight"), &xa);
        let beta = crate::ops::kda_beta(&braw, h_n, &self.luts, sites);

        // q/k: L2-norm -> Q0.15 (+ q scale); v -> Q3.12 fixed ⟨calib⟩.
        let mut qn = vec![0i16; h_n * dk];
        let mut kn = vec![0i16; h_n * dk];
        drop(s_beta);
        let s_l2 = crate::timing::span("kda.l2norm");
        for h in 0..h_n {
            let qh = l2norm_q015_exact(&q_ex[h * dk..(h + 1) * dk], gq, sites);
            let kh = l2norm_q015_exact(&k_ex[h * dk..(h + 1) * dk], gk, sites);
            for d in 0..dk {
                // mulh by RNE(2^15/√dk): |q|≤1 so no saturation possible.
                qn[h * dk + d] = mulh_rne(qh[d] as i64, self.q_scale_q15, 15) as i16;
                kn[h * dk + d] = kh[d];
            }
        }
        drop(s_l2);
        let s_gate = crate::timing::span("kda.gate");
        // v: the conv+SiLU output is already on its fixed grid ([`CONV_SILU_GRID`]); no further store.
        let v_store = &v_silu;
        // Label is grid-neutral on purpose: a label that names a format goes stale when the format moves. A site
        // label that has to be renamed whenever the schedule changes is a
        // label that will eventually lie.
        sites.observe_amax_int(
            "kda_v_stored",
            v_store.iter()
                .map(|v| v.unsigned_abs() as i64)
                .max()
                .unwrap_or(0),
            CONV_SILU_GRID,
        );

        // Recurrence per head (schedule "KDA": state Q15.16).
        let mut o_all = vec![0i32; h_n * dv]; // gated output per head
        let mut gated_sat = 0u64;
                                              // Output gate σ(W_g·x), Q1.15 per channel.
        let gate = sig_gate_q115(
            &self.dots_bf16(&format!("{pre}g_proj.weight"), &xa).to_af1(sites),
            &self.luts,
            sites,
        );
        let gate64: Vec<i64> = gate.iter().map(|&x| x as i64).collect();
        let o_norm_w = &self.tf(&format!("{pre}o_norm.weight"));
        drop(s_gate);
        let s_rec = crate::timing::span("kda.recurrence");
        // The heads in parallel. A head touches only its own state slice, its own output range and its own
        // counters. Each chunk of heads returns its per-head outputs, its fault notes and its counters; they are
        // applied below IN HEAD ORDER, so `fault_effect` and the counters are the sequential loop's. The seeded
        // fault is read once, before the loop. The arithmetic is the same lines.
        let fault: Option<KdaFault> = self.kda_fault.borrow().clone();
        let o_norm_w: &Int16Tensor = o_norm_w;
        let head_len = dk * dv;
        // The heads on the device, the state resident there, unless a KDA fault is set (its hooks run
        // on the host) or the state boundaries are being captured (they read the state every token). The device's o
        // then goes through the same per-head norm and gate below, in the same chunk shape, so the counters are the
        // host path's.
        let capturing_state = self.bnd.borrow().is_some() && self.bnd_state.get();
        let dev_out = match (&fault, capturing_state, self.backend()) {
            (None, false, Some(b)) => {
                let _s = crate::timing::span("kda.heads_device");
                b.kda_heads(l, ls, &alpha, &beta, &kn, &qn, v_store)
            }
            _ => None,
        };
        let parts = if let Some((o_flat, d_amax, d_sat)) = dev_out {
            assert_eq!(o_flat.len(), h_n * dv, "a backend returned the wrong number of head outputs");
            // The head norm and gate on the device too, on the outputs K6 left there; otherwise the host.
            let normed = self.backend().and_then(|b| {
                let _s = crate::timing::span("kda.norm_device");
                b.kda_norm_gate(h_n, dv, -24, o_norm_w, &gate64, "rms_out_kda_head")
            });
            let s_hn = crate::timing::span("kda.head_norm_gate");
            let mut p = if let Some((on_all, gated_all, ns, gsat)) = normed {
                assert!(on_all.len() == h_n * dv && gated_all.len() == h_n * dv, "a backend returned the wrong number of normed values");
                // One chunk holding every head, in head order: the counters are the host path's.
                let outs: Vec<Vec<i32>> = (0..h_n)
                    .map(|h| gated_all[h * dv..(h + 1) * dv].to_vec())
                    .collect();
                vec![(outs, Vec::<bool>::new(), ns, 0i64, gsat)]
            } else {
                kanonic_load::par::par_chunks_min(h_n, 1, |hr| {
                let mut s = Sites::new();
                let mut gsat = 0u64;
                let outs: Vec<Vec<i32>> = hr
                    .map(|h| {
                        let o = &o_flat[h * dv..(h + 1) * dv];
                        let on = rmsnorm(o, -24, o_norm_w, "rms_out_kda_head", &mut s);
                        (0..dv).map(|j| kf19_scale_q115(on[j], gate[h * dv + j] as i64, &mut gsat)).collect()
                    })
                    .collect();
                (outs, Vec::<bool>::new(), s, 0i64, gsat)
            })
            };
            drop(s_hn);
            // The state's own counters come from the device: its saturations and its amax.
            if let Some(first) = p.first_mut() {
                first.2.kda_state_sat += d_sat;
                first.3 = d_amax;
            }
            p
        } else {
        kanonic_load::par::par_chunks_mut_min(ls.s_mut(), head_len, 1, |hr, sl| {
            let mut s = Sites::new();
            let mut s_amax: i64 = 0;
            let mut gsat = 0u64;
            let mut notes: Vec<bool> = Vec::new();
            let mut outs: Vec<Vec<i32>> = Vec::with_capacity(hr.len());
            for h in hr.clone() {
                let st = &mut sl[(h - hr.start) * head_len..(h - hr.start + 1) * head_len];
                let s_base = h * dk * dv;
                // The head's step is ONE function (ops::kda_head_step), its fault hooks passed in. Each
                // hook records its own "changed" note; they are pushed S1 then Sk, the sequential order.
                let (mut n1, mut n2): (Option<bool>, Option<bool>) = (None, None);
                let (o, amax) = crate::ops::kda_head_step(
                    st,
                    dk,
                    dv,
                    &alpha[h * dk..(h + 1) * dk],
                    beta[h],
                    &kn[h * dk..(h + 1) * dk],
                    &qn[h * dk..(h + 1) * dk],
                    &v_store[h * dv..(h + 1) * dv],
                    // Seeded recurrence fault, applied to s1 between the decay and its consumer. `None` in every
                    // honest run. `sat32` saturates, so an element at the i32 limit
                    // absorbs it.
                    &mut |st: &mut [i32]| {
                        if let Some(f) = fault.as_ref() {
                            if f.stage == KdaFaultStage::S1 && f.layer == l && f.index >= s_base && f.index < s_base + dk * dv {
                                let li = f.index - s_base;
                                let before = st[li];
                                st[li] = sat32(st[li] as i64 + f.delta);
                                n1 = Some(st[li] != before);
                            }
                        }
                    },
                    // Seeded key-dot fault (`KdaFaultStage::Sk`). `None` in every honest run.
                    &mut |sk: &mut [i64]| {
                        if let Some(f) = fault.as_ref() {
                            if f.stage == KdaFaultStage::Sk && f.layer == l && f.index >= h * dv && f.index < (h + 1) * dv {
                                let j = f.index - h * dv;
                                let before = sk[j];
                                sk[j] += f.delta;
                                n2 = Some(sk[j] != before);
                            }
                        }
                    },
                    &mut s.kda_state_sat,
                );
                notes.extend(n1);
                notes.extend(n2);
                s_amax = s_amax.max(amax);
                let on = rmsnorm(&o, -24, o_norm_w, "rms_out_kda_head", &mut s);
                let gated: Vec<i32> = (0..dv).map(|j| kf19_scale_q115(on[j], gate[h * dv + j] as i64, &mut gsat)).collect();
                outs.push(gated);
            }
            (outs, notes, s, s_amax, gsat)
        })
        };
        let mut s_amax: i64 = 0;
        let mut h = 0usize;
        for (outs, notes, s, a, g) in parts {
            for changed in notes {
                self.note_fault(changed);
            }
            for gated in outs {
                o_all[h * dv..(h + 1) * dv].copy_from_slice(&gated);
                h += 1;
            }
            sites.merge(s);
            s_amax = s_amax.max(a);
            gated_sat += g;
        }
        assert_eq!(h, h_n, "kda_step: every head computed exactly once");
        drop(s_rec);
        sites.add_fixed_grid_sat("kda_gated", gated_sat);
        sites.observe_amax_int("kda_state_q1516", s_amax, KDA_STATE_GRID);

        let _s_o = crate::timing::span("kda.o_proj");
        // W_o -> AF1.
        let o_in = Af1 {
            vals: o_all,
            e: RMS_OUT_GRID,
        };
        // Through `store_af1` (the seeded AF1-store fault; `None` in every
        // honest run) — the KDA output's store, `B2_attn_out`.
        {
            let o_w = format!("{pre}o_proj.weight");
            self.store_af1(&o_w, &self.dots_bf16(&o_w, &o_in), sites)
        }
    }

    // -------------------------------------------------------------------
    // MLA (spec §6.5, schedule "MLA")
    // -------------------------------------------------------------------

    /// One cached position's `k_pass`/`v`, derived from its committed `c_kv`
    /// through the same `rmsnorm` → `matmul_bf16` → `to_fixed_i16` the append
    /// performs. **ONE implementation**, called by the append and by
    /// [`Model::rederive_mla_cache`], so the two cannot drift.
    ///
    ///
    /// `observe` is true only for the append: the amax sites and
    /// `mla_cache_sat` are per-APPEND calibration statistics, and a
    /// rederivation that re-observed them would move honest-data numbers.
    #[allow(clippy::too_many_arguments)]
    fn derive_kv(
        &self,
        pre: &str,
        c_kv: &[i32],
        h_n: usize,
        dn: usize,
        dvh: usize,
        sites: &mut Sites,
        observe: bool,
    ) -> (Vec<i32>, Vec<i32>) {
        let x = self.norm_c_kv(pre, c_kv, sites);
        let kv = self.dots_bf16_tf(&format!("{pre}kv_b_proj.weight"), &x);
        Self::store_kv(&kv, h_n, dn, dvh, sites, observe)
    }

    /// [`Model::derive_kv`]'s input: a cached position's `c_kv` normed (`kv_a_layernorm`) onto the grid `kv_b_proj` reads.
    fn norm_c_kv(&self, pre: &str, c_kv: &[i32], sites: &mut Sites) -> Af1 {
        let ckv_wide: Vec<i64> = c_kv.iter().map(|&v| v as i64).collect();
        let ckv_n = rmsnorm(
            &ckv_wide,
            MLA_CACHE_GRID,
            &self.tf(&format!("{pre}kv_a_layernorm.weight")),
            "rms_out_kv_a",
            sites,
        );
        Af1 {
            vals: ckv_n,
            e: RMS_OUT_GRID,
        }
    }

    /// [`Model::derive_kv`]'s row from its `kv_b_proj` product: `k_pass`/`v` stored (`mla_kv_store`), and with `observe`
    /// the append's amax sites and `mla_cache_sat`.
    pub fn store_kv(kv: &crate::ops::RawRows, h_n: usize, dn: usize, dvh: usize, sites: &mut Sites, observe: bool) -> (Vec<i32>, Vec<i32>) {
        if observe && h_n > 0 {
            // Each site's largest value observed ONCE: an amax site keeps the maximum of what it is
            // shown, so this is the per-value loop's result without its 2·h_n·(dn + dvh) calls. A site with no value
            // (dn or dvh zero) is not observed, as the loop would not have.
            let (mut kmax, mut vmax) = (None::<f64>, None::<f64>);
            for h in 0..h_n {
                let base = h * (dn + dvh);
                for d in 0..dn + dvh {
                    let mag = (kv.dots[base + d].unsigned_abs() as f64) * (kv.grids[base + d] as f64).exp2();
                    let m = if d < dn { &mut kmax } else { &mut vmax };
                    *m = Some(m.map_or(mag, |x| if mag > x { mag } else { x }));
                }
            }
            if let Some(m) = kmax {
                sites.observe_amax("mla_kpass_preclamp", m);
            }
            if let Some(m) = vmax {
                sites.observe_amax("mla_v_preclamp", m);
            }
        }
        let mut ctr2 = 0u64;
        let (k_pass, v_row) = mla_kv_store(kv, h_n, dn, dvh, &mut ctr2);
        if observe {
            sites.mla_cache_sat += ctr2;
            sites.observe_amax_int(
                "mla_kpass_store",
                k_pass.iter().map(|v| v.unsigned_abs() as i64).max().unwrap_or(0),
                MLA_KPASS_GRID,
            );
            sites.observe_amax_int(
                "mla_v_store",
                v_row.iter().map(|v| v.unsigned_abs() as i64).max().unwrap_or(0),
                MLA_V_GRID,
            );
        }
        (k_pass, v_row)
    }

    /// [`Model::derive_kv`] for several cached rows at once, with `observe` false (a lazy replay's newly selected rows):
    /// each row's `rmsnorm` in order on this thread (its Sites exactly as one by one), then ONE `kv_b_proj` product for
    /// all of them, then each row's store in parallel (`mla_kv_store`; the lazy path discards its saturation count, as
    /// `derive_kv` does with `observe` false). Each row's values are `derive_kv`'s: the same norm, the same dots
    /// ([`crate::ops::matmul_bf16_many`], or the backend's `bf16_many`, each equal to the single product), the same store.
    ///
    /// **With ANY weight fault armed, or fewer than two rows, it IS the per-row path,** so every seed keeps the hook it
    /// targets and its fault-effect witness counts the same (`tf` notes a fault once a call).
    #[allow(clippy::too_many_arguments)]
    fn derive_kv_many(
        &self,
        pre: &str,
        rows: &[&[i32]],
        h_n: usize,
        dn: usize,
        dvh: usize,
        sites: &mut Sites,
    ) -> Vec<(Vec<i32>, Vec<i32>)> {
        let armed = self.fault.borrow().is_some() || self.weight_row_fault.borrow().is_some();
        if rows.len() < 2 || armed {
            return rows.iter().map(|c| self.derive_kv(pre, c, h_n, dn, dvh, sites, false)).collect();
        }
        self.derive_kv_unfaulted(pre, rows, h_n, dn, dvh, sites)
    }

    /// Rows held only on the device's mirror ([`MatmulBackend::mla_append`]: their `k_pass`/`v` empty here), derived
    /// on this side when a CPU path reads them: EVERY such row of the layer, so a later whole upload of the mirror finds
    /// them all. The device derived them with no fault armed (it is asked only then), so they are derived again from
    /// the UNFAULTED weights whatever is armed now, and their Sites are discarded (the append recorded them).
    ///
    /// Only the rows the state's mirror record names (`ms.mirror.rows`, those a device held for this state): an empty
    /// row past them was never derived (a state read from its bytes and not prepared), and the CPU core still refuses it.
    fn hydrate_mla_rows(&self, l: usize, ms: &mut MlaLayerState) {
        let held = ms.mirror.rows.min(ms.k_pass.len());
        let missing: Vec<usize> = (0..held).filter(|&r| ms.k_pass[r].is_empty()).collect();
        if missing.is_empty() {
            return;
        }
        let cfg = &self.cfg;
        let (h_n, dn, dvh) = (cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.v_head_dim);
        let pre = format!("model.layers.{l}.self_attn.");
        let mut discarded = Sites::new();
        for batch in missing.chunks(self.lazy_kv_batch.get().max(1)) {
            let rows: Vec<&[i32]> = batch.iter().map(|&r| ms.c_kv[r].as_slice()).collect();
            let derived = self.derive_kv_unfaulted(&pre, &rows, h_n, dn, dvh, &mut discarded);
            for (&r, (kp, vr)) in batch.iter().zip(derived) {
                ms.k_pass[r] = kp;
                ms.v[r] = vr;
            }
        }
    }

    /// [`Model::derive_kv_many`]'s rows from the unfaulted weights whatever is armed: each row's `rmsnorm` in order,
    /// ONE `kv_b_proj` product for all of them (the backend's `bf16_many`, else its `bf16` a row, else this CPU's), each
    /// row's store; `derive_kv`'s values (`observe` false).
    fn derive_kv_unfaulted(&self, pre: &str, rows: &[&[i32]], h_n: usize, dn: usize, dvh: usize, sites: &mut Sites) -> Vec<(Vec<i32>, Vec<i32>)> {
        let norm_w = self.t(&format!("{pre}kv_a_layernorm.weight"));
        let xs: Vec<Af1> = rows
            .iter()
            .map(|c| {
                let wide: Vec<i64> = c.iter().map(|&v| v as i64).collect();
                Af1 { vals: rmsnorm(&wide, MLA_CACHE_GRID, norm_w, "rms_out_kv_a", sites), e: RMS_OUT_GRID }
            })
            .collect();
        let name = format!("{pre}kv_b_proj.weight");
        let kvs = {
            let _s = crate::timing::span("bf16.matmul");
            let w = self.t(&name);
            match self.backend() {
                Some(b) => match b.bf16_many(&name, w, &xs) {
                    Some(v) => v,
                    None => xs.iter().map(|x| b.bf16(&name, w, x).unwrap_or_else(|| matmul_bf16(w, x))).collect(),
                },
                None => crate::ops::matmul_bf16_many(w, &xs),
            }
        };
        assert_eq!(kvs.len(), rows.len(), "a backend returned the wrong number of products");
        let parts = kanonic_load::par::par_chunks_min(kvs.len(), 16, |rg| {
            rg.map(|i| {
                let mut discarded = 0u64;
                mla_kv_store(&kvs[i], h_n, dn, dvh, &mut discarded)
            })
            .collect::<Vec<_>>()
        });
        parts.concat()
    }

    /// Rederive every MLA layer's cached `k_pass`/`v` from the COMMITTED
    /// `c_kv` under THIS model's weights. Spec §8.1 commits `(c_kv, k_rot)` only;
    /// `k_pass`/`v` are derived state held in RAM, and they equal
    /// `f(c_kv, W)` only for the weights that appended them. A dispute party's
    /// transition is `T_W(committed pre-state)` by definition. A replay derives the rows lazily instead
    /// ([`Model::prepare_lazy_mla`], the same values); this eager form is the GPU engine's tests' and the lazy replay's
    /// reference, never the serve path's

    ///
    /// On honest data this writes back the value already held.
    /// Observes nothing: calibration statistics are per append.
    /// Whether a device hook of the MLA layer may run: no fault armed (a seeded copy is not what the
    /// device mirrors) and no boundaries captured (the device computes no host intermediates). ONE rule for the
    /// attention core and the DSA scores.
    fn device_hooks_ok(&self) -> bool {
        let armed = self.fault.borrow().is_some()
            || self.kda_fault.borrow().is_some()
            || self.af1_fault.borrow().is_some()
            || self.weight_row_fault.borrow().is_some()
            || self.state_read_fault.borrow().is_some()
            || self.sel_fault.borrow().is_some()
            || self.mxfp4_align_fault.borrow().is_some()
            || self.attn_set_fault.borrow().is_some()
            || self.dsa_select_fault.borrow().is_some();
        let capturing = self.bnd.borrow().is_some();
        !armed && !capturing
    }

    /// Make a copy of a COMMITTED pre-state ready for a replay. Every MLA layer becomes LAZY and holds no derived
    /// row; `mla_step` derives, under THIS model's weights, the rows each step's attention reads, and drops the rest.
    /// The values are `f(c_kv, W)` per row, so the replay's bits are the eager rederivation's
    /// ([`Model::rederive_mla_cache`]), and at K3.1 the derived rows held are one attention set: 2,048 × 96 KiB = 192
    /// MiB, not 12 GiB for a 128 Ki-row cache.
    pub fn prepare_lazy_mla(&self, state: &mut State) {
        for layer in state.layers.iter_mut() {
            let LayerState::Mla(ms) = layer else { continue };
            ms.lazy_kv = true;
            for r in 0..ms.k_pass.len() {
                ms.k_pass[r] = Vec::new();
                ms.v[r] = Vec::new();
            }
            ms.mirror = crate::state::MlaMirror::default();
        }
    }

    pub fn rederive_mla_cache(&self, state: &mut State, sites: &mut Sites) {
        let cfg = &self.cfg;
        let (h_n, dn, dvh) = (cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.v_head_dim);
        for (l, layer) in state.layers.iter_mut().enumerate() {
            let LayerState::Mla(ms) = layer else { continue };
            let pre = format!("model.layers.{l}.self_attn.");
            debug_assert_eq!(ms.c_kv.len(), ms.k_pass.len());
            debug_assert_eq!(ms.c_kv.len(), ms.v.len());
            for i in 0..ms.c_kv.len() {
                let (kp, vr) = self.derive_kv(&pre, &ms.c_kv[i], h_n, dn, dvh, sites, false);
                ms.k_pass[i] = kp;
                ms.v[i] = vr;
            }
            // The rows were rewritten in place, so no device mirror of them is valid any more.
            ms.mirror = crate::state::MlaMirror::default();
        }
    }

    /// **The set the attention RUNS over** at layer `l`, given the selected
    /// set `sel` (ascending) over a cache of `n` positions: `sel` itself, unless
    /// an [`AttnSetFault`] is seeded at `l`, in which case `drop` is replaced
    /// by `add` (re-sorted). Records the fault-effect witness: `changed` only when the swap actually happened.
    fn attention_set(&self, l: usize, sel: &[usize], n: usize) -> Vec<usize> {
        let mut att = sel.to_vec();
        if let Some(f) = self.attn_set_fault.borrow().as_ref() {
            if f.layer == l {
                let moved = match att.iter().position(|&s| s == f.drop) {
                    Some(i) if f.add < n && !att.contains(&f.add) => {
                        att[i] = f.add;
                        att.sort_unstable();
                        true
                    }
                    _ => false,
                };
                self.note_fault(moved);
            }
        }
        att
    }

    /// The scores as the selection reads them and `S_t`, at DSA layer `l`:
    /// `dsa_topk` over the scores, unless a [`DsaSelectFault`] is seeded at
    /// `l`. Records the fault-effect witness.
    fn dsa_selected(&self, l: usize, scores: &[i64], k: usize) -> (Vec<i64>, Vec<usize>) {
        let mut sc = scores.to_vec();
        let fault = self.dsa_select_fault.borrow().clone();
        match fault {
            Some(DsaSelectFault::Score { layer, pos, delta }) if layer == l => {
                let moved = match sc.get_mut(pos) {
                    Some(v) => match v.checked_add(delta) {
                        Some(nv) => {
                            *v = nv;
                            delta != 0
                        }
                        None => false,
                    },
                    None => false,
                };
                self.note_fault(moved);
                let sel = dsa_topk(&sc, k);
                (sc, sel)
            }
            Some(DsaSelectFault::Swap { layer, drop, add }) if layer == l => {
                let mut sel = dsa_topk(&sc, k);
                let moved = match sel.iter().position(|&s| s == drop) {
                    Some(i) if add < sc.len() && !sel.contains(&add) => {
                        sel[i] = add;
                        sel.sort_unstable();
                        true
                    }
                    _ => false,
                };
                self.note_fault(moved);
                (sc, sel)
            }
            Some(DsaSelectFault::Tau { layer, rank }) if layer == l => {
                let honest = dsa_topk(&sc, k);
                let sel = match self.dsa_forced_tau(l, &sc) {
                    Some(tau) => crate::ops::dsa_select_by_threshold(&sc, k, tau).2,
                    None => honest.clone(),
                };
                let _ = rank;
                self.note_fault(sel != honest);
                (sc, sel)
            }
            _ => {
                let sel = dsa_topk(&sc, k);
                (sc, sel)
            }
        }
    }

    /// The threshold a [`DsaSelectFault::Tau`] seeded at `l` forces: the
    /// `rank`-th largest score (1-based). `None` in every honest run.
    fn dsa_forced_tau(&self, l: usize, scores: &[i64]) -> Option<i64> {
        match self.dsa_select_fault.borrow().as_ref() {
            Some(DsaSelectFault::Tau { layer, rank }) if *layer == l && *rank >= 1 && *rank <= scores.len() => {
                let mut sorted = scores.to_vec();
                sorted.sort_unstable_by(|a, b| b.cmp(a));
                Some(sorted[rank - 1])
            }
            _ => None,
        }
    }

    /// **Spec §6.5: the DSA lightning indexer and the selection**: `q_I = W_wq_b · c_q`, `k_I = LN(W_wk · x)` appended to
    /// the cache, `w_I = W_weights_proj · x`, one exact score per cached position, and `S_t` ascending. Here: `S_t` from
    /// the pass's indexer query `qi`, key `ki` and head weights `wi` (made by [`Model::mla_step`] from its grouped
    /// products, and by [`Model::mla_chunk_step`]): the key appended, every
    /// cached position scored (on the device when the backend takes it), and `S_t`. ONE implementation for
    /// [`Model::mla_step`] and [`Model::mla_chunk_step`].
    fn select_dsa(&self, l: usize, qi: &Af1, ki: Vec<i32>, wi: &Af1, ms: &mut MlaLayerState) -> Vec<usize> {
        let d = self.cfg.dsa.as_ref().expect("a DSA layer has a dsa_config");
        let (hh, dd, k) = (d.index_num_heads, d.index_head_dim, d.index_topk);
        assert_eq!(qi.vals.len(), hh * dd, "dsa: wq_b rows != heads * head_dim");
        assert_eq!(wi.vals.len(), hh, "dsa: weights_proj rows != heads");
        ms.idx_k.push(ki);
        // `dsa_score` reads q, w through `dsa_in16`; scores stay i64. On the device when the backend
        // takes it (`device_hooks_ok`), over its mirror of the keys.
        let device = match self.backend() {
            Some(b) if self.device_hooks_ok() => b.dsa_scores(DsaArgs { layer: l, ms: &mut *ms, q: &qi.vals, w: &wi.vals, heads: hh, d: dd }),
            _ => None,
        };
        let scores: Vec<i64> = match device {
            Some(s) => s,
            None => crate::ops::dsa_scores(&qi.vals, &wi.vals, &ms.idx_k, hh, dd),
        };
        self.dsa_rows_scored.set(self.dsa_rows_scored.get() + scores.len() as u64);
        // `dsa_topk(&scores, k)` in every honest run; the seventh hook's door.
        let (_, sel) = self.dsa_selected(l, &scores, k);
        sel
    }

    /// **The DSA indexer's key for one pass** (spec §6.5): `k_I = LayerNorm(W_k·x)`, then CHECKED against the §11
    /// domain before it enters the state ([`crate::ops::dsa_key_checked`]). ONE implementation: [`Model::mla_step`] (a
    /// full pass) and [`Model::layer_attn_state`] (a replay's state-only pass) both append through it. The check is the
    /// scorer's own for this key, made where the key is made: a state-only pass scores nothing, and what a referee
    /// returns must not depend on which of the two it ran. On the published checkpoint a computed key stays inside the
    /// domain (an internal invariant, spec §11), and one outside it would be the referee's failure in both; a STORED
    /// one is refused when the pre-state is read (spec §8.7, "The domain").
    fn dsa_key(&self, pre: &str, xa: &Af1, heads: usize, d: usize, sites: &mut Sites) -> Vec<i32> {
        let kraw = self.dots_bf16(&format!("{pre}indexer.wk.weight"), xa);
        self.make_dsa_key(pre, &kraw, heads, d, sites)
    }

    /// [`Model::dsa_key`] from its `wk` product.
    fn make_dsa_key(&self, pre: &str, kraw: &crate::ops::RawRows, heads: usize, d: usize, sites: &mut Sites) -> Vec<i32> {
        let kraw = kraw.to_af1(sites);
        // The norm-input rule, clause 1: the AF1 key is read at its exponent (`ops::layernorm_af1`).
        let k_norm = format!("{pre}indexer.k_norm.weight");
        let ki = crate::ops::layernorm_af1(
            &kraw,
            &self.tf(&k_norm),
            &self.tf(&format!("{pre}indexer.k_norm.bias")),
            &k_norm,
            "ln_out_dsa_k",
            sites,
        );
        crate::ops::dsa_key_checked(ki, heads, d)
    }

    /// **An MLA layer's cache row for one pass** (spec §6.5, §8.1): `c = W_kva·x`, split into `c_kv | k_rot`, each stored
    /// KF19 on `MLA_CACHE_GRID` from its exact dot. ONE implementation: [`Model::mla_step`] (a full pass) and
    /// [`Model::layer_attn_state`] (a replay's state-only pass) both append through it.
    fn mla_cache_row(&self, pre: &str, xa: &Af1, sites: &mut Sites) -> (Vec<i32>, Vec<i32>) {
        // c = W_kva·x; split (c_kv | k_rot); cache at fixed Q2.13 (spec §8.1).
        let craw = self.dots_bf16(&format!("{pre}kv_a_proj_with_mqa.weight"), xa);
        self.encode_cache_row(&craw, sites)
    }

    /// [`Model::mla_cache_row`] from its `kv_a_proj_with_mqa` product: the row split, each half stored KF19, and its Sites.
    fn encode_cache_row(&self, craw: &crate::ops::RawRows, sites: &mut Sites) -> (Vec<i32>, Vec<i32>) {
        Self::store_cache_row(craw, self.cfg.kv_lora_rank, self.cfg.qk_rope_head_dim, sites)
    }

    /// [`Model::encode_cache_row`] at `kv_lora` + `dr` (a device's host twin calls it too).
    pub fn store_cache_row(craw: &crate::ops::RawRows, kv_lora: usize, dr: usize, sites: &mut Sites) -> (Vec<i32>, Vec<i32>) {
        // Pre-clamp amax survey for the ⟨calib⟩ cache grid (spec §2.5, static
        // grids are frozen from this measurement).
        // The site's largest value observed once, as the per-value loop's maximum.
        let pre_max = (0..kv_lora + dr)
            .map(|d| (craw.dots[d].unsigned_abs() as f64) * (craw.grids[d] as f64).exp2())
            .fold(None::<f64>, |m, v| Some(m.map_or(v, |x| if v > x { v } else { x })));
        if let Some(m) = pre_max {
            sites.observe_amax("mla_ckv_preclamp", m);
        }
        let mut ctr = 0u64;
        // The cache stores KF19 on the base grid, each from its exact dot.
        let c_kv: Vec<i32> = (0..kv_lora)
            .map(|d| crate::ops::kf19_encode_i128(craw.dots[d] as i128, craw.grids[d], MLA_CACHE_GRID, &mut ctr))
            .collect();
        let k_rot: Vec<i32> = (kv_lora..kv_lora + dr)
            .map(|d| crate::ops::kf19_encode_i128(craw.dots[d] as i128, craw.grids[d], MLA_CACHE_GRID, &mut ctr))
            .collect();
        sites.mla_cache_sat += ctr;
        sites.observe_amax_int(
            "mla_ckv_q213",
            c_kv.iter()
                .chain(&k_rot)
                .map(|v| v.unsigned_abs() as i64)
                .max()
                .unwrap(),
            MLA_CACHE_GRID,
        );
        (c_kv, k_rot)
    }

    /// **An MLA layer's state update for one pass, and nothing else** ([`Model::layer_attn_state`]): the cache row, its
    /// derived k/v (an empty placeholder in a lazy replay, as the full lazy step leaves a row outside its attention set;
    /// [`Model::derive_kv`] otherwise, as the full step does) and, on a DSA layer, the indexer key. `sel` is cleared: a
    /// state-only pass selects nothing.
    fn mla_state_step(&self, l: usize, xn: &[i32], ms: &mut MlaLayerState, sites: &mut Sites) {
        let cfg = &self.cfg;
        let (h_n, dn, dvh) = (cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.v_head_dim);
        let pre = format!("model.layers.{l}.self_attn.");
        let xa = Af1 { vals: xn.to_vec(), e: RMS_OUT_GRID };
        let (c_kv, k_rot) = self.mla_cache_row(&pre, &xa, sites);
        let (k_pass, v_row) = if ms.lazy_kv {
            (Vec::new(), Vec::new())
        } else {
            self.derive_kv(&pre, &c_kv, h_n, dn, dvh, sites, true)
        };
        ms.c_kv.push(c_kv);
        ms.k_rot.push(k_rot);
        ms.k_pass.push(k_pass);
        ms.v.push(v_row);
        if cfg.is_dsa(l) {
            let d = cfg.dsa.as_ref().expect("a DSA layer has a dsa_config");
            let ki = self.dsa_key(&pre, &xa, d.index_num_heads, d.index_head_dim, sites);
            ms.idx_k.push(ki);
        }
        ms.sel.clear();
    }

    fn mla_step(
        &self,
        l: usize,
        xn: &[i32], // the input norm's store (KF19 wide values)
        ms: &mut MlaLayerState,
        sites: &mut Sites,
    ) -> Af1 {
        let cfg = &self.cfg;
        let (h_n, dn, dvh) = (cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.v_head_dim);
        let pre = format!("model.layers.{l}.self_attn.");
        if let Some(out) = self.mla_step_device(l, xn, ms, sites) {
            return out;
        }
        let xa = Af1 {
            vals: xn.to_vec(),
            e: RMS_OUT_GRID,
        };

        // Sub-spans (self time), as in kda_step.
        let s_q = crate::timing::span("mla.q");
        // The pass's products grouped by their input: ONE device round trip for the five on `x`
        // (`q_a`, the cache row's `kv_a`, the gate's `g`, and on a DSA layer the indexer's `wk` and `weights_proj`),
        // ONE for the two on the q latent (`q_b`, the indexer's `wq_b`). Each product is consumed below where it was
        // consumed one by one (every `to_af1`, norm and store in the same order), so the values and the Sites are the
        // one-by-one path's.
        // Each product the pass stores to AF1 is stored where it is computed
        // (`q_a`, `g`, `weights_proj`, `q_b`, `wq_b`, `o_proj`); `kv_a` and `wk` stay raw, their consumers read the exact
        // dots (the cache row's KF19 encode, the indexer key).
        let dsa = cfg.is_dsa(l);
        let mut on_x = vec![format!("{pre}q_a_proj.weight"), format!("{pre}kv_a_proj_with_mqa.weight"), format!("{pre}g_proj.weight")];
        let mut x_stored = vec![true, false, true];
        if dsa {
            on_x.push(format!("{pre}indexer.wk.weight"));
            on_x.push(format!("{pre}indexer.weights_proj.weight"));
            x_stored.extend([false, true]);
        }
        let mut x_products = self.dots_bf16_stored(&on_x, &xa, false, &x_stored).into_iter();
        let mut next_x = || x_products.next().expect("one product a name");
        let (qa_raw, kva_raw, g_raw) = (next_x(), next_x(), next_x());
        let dsa_raw = if dsa { Some((next_x(), next_x())) } else { None };
        // q = W_qb·RMSNorm(W_qa·x).
        let qa = qa_raw.to_af1(sites);
        let qan = rmsnorm_af1(
            &qa,
            &self.tf(&format!("{pre}q_a_layernorm.weight")),
            &format!("{pre}q_a_layernorm.weight"),
            "rms_out_q_a",
            sites,
        );
        let mut on_q = vec![format!("{pre}q_b_proj.weight")];
        if dsa {
            on_q.push(format!("{pre}indexer.wq_b.weight"));
        }
        // On a DSA layer the indexer reads the same q latent (spec §6.5).
        let q_stored = vec![true; on_q.len()];
        let mut q_products = self.dots_bf16_stored(&on_q, &Af1 { vals: qan, e: RMS_OUT_GRID }, true, &q_stored).into_iter();
        let q = q_products.next().expect("q_b's product").to_af1(sites);

        drop(s_q);
        let s_kv = crate::timing::span("mla.kv_append");
        let (c_kv, k_rot) = self.encode_cache_row(kva_raw.raw(), sites);

        // Derive k_pass/v ONCE at append. Committed state stays (c_kv, k_rot).
        //
        // The cache is NOT bit-identical to a recomputation by construction:
        // the cached value equals `f(c_kv, W)` only for the weights that
        // appended it. The serve path keeps the cache (it is exact for an
        // operator whose weights do not change); a dispute party rederives
        // its copy from the committed fields under its own weights at entry
        // (`rederive_mla_cache`), which is what makes the transition it
        // defends `T_W(committed pre-state)` by construction.
        // On the device when the backend takes it: the row is then held only in the device's mirror.
        let (norm_name, kvb_name) = (format!("{pre}kv_a_layernorm.weight"), format!("{pre}kv_b_proj.weight"));
        let device = match self.backend() {
            Some(b) if self.device_hooks_ok() && !ms.lazy_kv => b.mla_append(MlaAppendArgs {
                layer: l,
                ms: &mut *ms,
                c_kv: &c_kv,
                k_rot: &k_rot,
                norm: (&norm_name, self.t(&norm_name)),
                kv_b: (&kvb_name, self.t(&kvb_name)),
                dims: (h_n, dn, cfg.qk_rope_head_dim, dvh),
            }),
            _ => None,
        };
        let (k_pass, v_row) = match device {
            Some(s) => {
                sites.merge(s);
                (Vec::new(), Vec::new())
            }
            None => self.derive_kv(&pre, &c_kv, h_n, dn, dvh, sites, true),
        };
        ms.c_kv.push(c_kv);
        ms.k_rot.push(k_rot);
        ms.k_pass.push(k_pass);
        ms.v.push(v_row);

        drop(s_kv);
        let s_sel = crate::timing::span("mla.dsa_select");
        // spec §6.5: on a DSA layer
        // the indexer appends its key and chooses the attention set S_t.
        // Elsewhere S_t is every cached position as spec §6.5 states.
        let sel: Vec<usize> = match dsa_raw {
            // The indexer's steps over the grouped products, in the one-by-one order: the query, the key, the head weights.
            Some((wk_raw, wp_raw)) => {
                let d = cfg.dsa.as_ref().expect("a DSA layer has a dsa_config");
                let qi = q_products.next().expect("wq_b's product").to_af1(sites);
                let ki = self.make_dsa_key(&pre, wk_raw.raw(), d.index_num_heads, d.index_head_dim, sites);
                let wi = wp_raw.to_af1(sites);
                self.select_dsa(l, &qi, ki, &wi, ms)
            }
            None => (0..ms.c_kv.len()).collect(),
        };
        drop(s_sel);
        let gated = self.attend_mla(l, &q, sel, |s| sig_gate_q115(&g_raw.to_af1(s), &self.luts, s), ms, sites);
        let _s_o = crate::timing::span("mla.o_proj");
        let o_in = Af1 {
            vals: gated,
            e: MLA_V_GRID,
        };
        self.dots_bf16_stored(&[format!("{pre}o_proj.weight")], &o_in, false, &[true])[0].to_af1(sites)
    }

    /// [`Model::mla_step`] on the device when the backend takes it ([`MatmulBackend::mla_front`] and
    /// [`MatmulBackend::mla_back`]), the machine's own steps between the two: the row pushed (k_pass / v held by the
    /// device), the indexer key made from its product (`make_dsa_key`) and pushed, the selection (`dsa_selected`) past
    /// top-k, `sel` kept. The values and the Sites are the host pass's. `None`: the host pass runs.
    fn mla_step_device(&self, l: usize, xn: &[i32], ms: &mut MlaLayerState, sites: &mut Sites) -> Option<Af1> {
        let b = self.backend()?;
        if !self.device_hooks_ok() || ms.lazy_kv {
            return None;
        }
        let cfg = &self.cfg;
        let pre = format!("model.layers.{l}.self_attn.");
        let dims = (cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim);
        let dsa = cfg.is_dsa(l).then(|| cfg.dsa.as_ref().expect("a DSA layer has a dsa_config"));
        let tensor = |name: &str| self.tf(name);
        let front = b.mla_front(MlaFrontArgs {
            layer: l,
            xn,
            ms: &mut *ms,
            tensor: &tensor,
            dims,
            kv_lora: cfg.kv_lora_rank,
            dsa: dsa.map(|d| (d.index_num_heads, d.index_head_dim, d.index_topk)),
        })?;
        sites.merge(front.sites);
        ms.c_kv.push(front.c_kv);
        ms.k_rot.push(front.k_rot);
        ms.k_pass.push(Vec::new());
        ms.v.push(Vec::new());
        let topk = match (dsa, front.wk) {
            (Some(d), Some(wk)) => {
                let ki = self.make_dsa_key(&pre, &wk, d.index_num_heads, d.index_head_dim, sites);
                ms.idx_k.push(ki);
                Some(d.index_topk)
            }
            (None, None) => None,
            _ => panic!("GPU backend: the MLA front's indexer product does not match the layer's kind"),
        };
        let select = |scores: &[i64]| self.dsa_selected(l, scores, topk.expect("a selection only at a DSA layer")).1;
        let back = b
            .mla_back(MlaBackArgs { layer: l, ms: &mut *ms, tensor: &tensor, topk, select: &select, scale: self.mla_scale_q15, luts: &self.luts })
            .expect("GPU backend: an MLA pass's back declined after its front was taken");
        if topk.is_some() {
            self.dsa_rows_scored.set(self.dsa_rows_scored.get() + ms.idx_k.len() as u64);
        }
        sites.merge(back.sites);
        ms.sel = back.sel;
        Some(back.out)
    }

    /// The rest of an MLA pass once its cache row is appended and `S_t` chosen, ONE implementation for
    /// [`Model::mla_step`] and [`Model::mla_chunk_step`]: the attention set (`sel` itself in every honest run), `sel`
    /// kept as `ms.sel`, a lazy replay's rows derived, the gate (`gate`, called here so its product keeps its place in the
    /// pass), the core (on the device when the backend takes it), a lazy replay's other rows dropped, and the core's
    /// Sites. Returns the gated values, on `MLA_V_GRID`.
    fn attend_mla(
        &self,
        l: usize,
        q: &Af1,
        sel: Vec<usize>,
        gate: impl FnOnce(&mut Sites) -> Vec<u16>,
        ms: &mut MlaLayerState,
        sites: &mut Sites,
    ) -> Vec<i32> {
        let cfg = &self.cfg;
        let (h_n, dn, dr, dvh) = (cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim);
        let s_sel = crate::timing::span("mla.dsa_select");
        // `ms.sel` (emitted as `B8_dsa_sel`) is the SELECTED set; the attention
        // runs over `attention_set(sel)`, which is `sel` in every honest run.
        let att = self.attention_set(l, &sel, ms.c_kv.len());
        ms.sel = sel;
        // A lazy replay derives the rows its attention reads NOW and holds no other (see `prepare_lazy_mla`).
        // The rows not yet derived, each once, in the set's order, derived in batches (`derive_kv_many`).
        if ms.lazy_kv {
            let pre = format!("model.layers.{l}.self_attn.");
            let mut new: Vec<usize> = Vec::new();
            let mut seen = vec![false; ms.k_pass.len()];
            for &r in &att {
                if ms.k_pass[r].is_empty() && !seen[r] {
                    seen[r] = true;
                    new.push(r);
                }
            }
            for batch in new.chunks(self.lazy_kv_batch.get().max(1)) {
                let rows: Vec<&[i32]> = batch.iter().map(|&r| ms.c_kv[r].as_slice()).collect();
                let derived = self.derive_kv_many(&pre, &rows, h_n, dn, dvh, sites);
                for (&r, (kp, vr)) in batch.iter().zip(derived) {
                    ms.k_pass[r] = kp;
                    ms.v[r] = vr;
                }
                self.lazy_kv_derived.set(self.lazy_kv_derived.get() + batch.len() as u64);
            }
        }

        drop(s_sel);
        let s_att = crate::timing::span("mla.attention");
        // Attention per head over the attention set (all cached positions on K3).
        let gate = gate(sites);
        // The core on the device when the backend takes it (`device_hooks_ok`).
        let device = match self.backend() {
            // A lazy replay runs on this CPU: its rows are derived per step, and the device mirrors whole caches.
            Some(b) if self.device_hooks_ok() && !ms.lazy_kv => b.mla_attention(MlaAttnArgs {
                layer: l,
                ms: &mut *ms,
                q: &q.vals,
                q_e: q.e,
                att: &att,
                gate: &gate,
                dims: (h_n, dn, dr, dvh),
                scale: self.mla_scale_q15,
                luts: &self.luts,
            }),
            _ => None,
        };
        // The CPU core reads every row of the set: a row held only on the device's mirror is derived here first.
        if device.is_none() && !ms.lazy_kv {
            self.hydrate_mla_rows(l, ms);
        }
        let (gated, gated_sat, logit_amax) = match device {
            Some((g, s, a, clamps)) => {
                sites.lut_domain_clamp += clamps;
                (g, s, a)
            }
            None => crate::ops::mla_attention_core(
                &crate::ops::MlaCoreIn { q: &q.vals, q_e: q.e, att: &att, k_pass: &ms.k_pass, k_rot: &ms.k_rot, v: &ms.v, gate: &gate },
                (h_n, dn, dr, dvh),
                self.mla_scale_q15,
                &self.luts,
                sites,
            ),
        };
        // After the step a lazy replay keeps only this step's attention set derived.
        if ms.lazy_kv {
            let mut keep = vec![false; ms.k_pass.len()];
            for &r in &att {
                keep[r] = true;
            }
            for (r, k) in keep.iter().enumerate() {
                if !k {
                    ms.k_pass[r] = Vec::new();
                    ms.v[r] = Vec::new();
                }
            }
        }
        sites.add_fixed_grid_sat("mla_gated", gated_sat);
        sites.observe_amax_int("mla_logits_q510", logit_amax, -10);

        drop(s_att);
        gated
    }

    // -------------------------------------------------------------------
    // FFN: SiTU-GLU MLPs and MoE (spec §6.6, schedule "MoE")
    // -------------------------------------------------------------------

    /// BF16-side SiTU-GLU MLP (dense layer, shared experts): g/u matmuls ->
    /// Q6.9 -> SiTU (grid 2^-21) -> AF1 -> down matmul.
    /// `matmul_bf16` against a named tensor, with the seeded fault applied if
    /// it targets that tensor.
    ///
    /// **Every named BF16 matmul in the machine routes through here**, not just the dense FFN's. A fault that can only be
    /// seeded in one region can only show one region's leaf convicting, and the game's tests need a fault per region. The hook is a
    /// no-op whenever `fault` is `None`, which every gate asserts.
    /// Whether the currently seeded fault names a site the tensor actually
    /// has. A search that walks a ladder of (row, col) will step outside a
    /// small tensor, and the hooks assert on that — correctly, since a fault
    /// placed nowhere is a bug everywhere else. This lets a SEARCH skip such a
    /// site instead of treating "never placed" as "placed and inert", which
    /// are opposite findings.
    pub fn fault_site_exists(&self, name: &str) -> bool {
        let Some(f) = self.fault.borrow().as_ref().map(|f| (f.row, f.col)) else {
            return false;
        };
        self.tensor_shape(name)
            .is_some_and(|(rows, cols)| f.0 < rows && f.1 < cols)
    }

    /// `(rows, cols)` of a named weight tensor, for a seeded search that wants
    /// to sweep a small tensor exhaustively instead of sampling it.
    pub fn tensor_shape(&self, name: &str) -> Option<(usize, usize)> {
        match self.weights.tensors.get(name) {
            Some(Operand::Mxfp4(t)) => Some((t.rows, t.cols)),
            Some(Operand::Int16(t)) => Some((t.rows, t.cols)),
            None => self
                .weights
                .lazy
                .as_ref()
                .and_then(|l| l.info(name))
                .map(|i| (i.rows, i.cols)),
        }
    }

    /// Apply the seeded selection fault at `layer` to a selection (`moe_step`). The fault-effect witness records whether the
    /// substitution changed anything: an `expert` already selected at that rank is a no-op.
    fn apply_sel_fault(&self, layer: usize, sel: &mut Vec<usize>) {
        if let Some(f) = self.sel_fault.borrow().as_ref() {
            if f.layer == layer && f.rank < sel.len() && f.expert < self.cfg.num_experts {
                let before = sel[f.rank];
                sel[f.rank] = f.expert;
                self.note_fault(sel[f.rank] != before);
            }
        }
    }

    /// Apply the seeded [`StateReadFault`] to layer `l`'s working state: a
    /// KDA conv window, or an MLA cache entry half.
    fn apply_state_read_fault(&self, l: usize, st: &mut LayerState) {
        let Some(f) = self.state_read_fault.borrow().clone() else { return };
        if f.layer != l {
            return;
        }
        let v = match st {
            LayerState::Kda(ks) => {
                if f.proj >= 3 || f.pos >= 3 {
                    return;
                }
                ks.conv_mut()[f.proj][f.pos].vals.get_mut(f.index)
            }
            LayerState::Mla(ms) => match f.proj {
                0 => ms.c_kv.get_mut(f.pos).and_then(|e| e.get_mut(f.index)),
                1 => ms.k_rot.get_mut(f.pos).and_then(|e| e.get_mut(f.index)),
                // On a DSA layer, a DSA layer's entry also carries the
                // indexer key.
                2 => ms.idx_k.get_mut(f.pos).and_then(|e| e.get_mut(f.index)),
                _ => return,
            },
        };
        let Some(v) = v else { return };
        let before = *v;
        // In KF19 terms: the delta moves the value's MANTISSA at its own exponent, clamped at the
        // mantissa's limit, and the result stays canonical (`ops::kf19_perturb`; a plain `sat16(v + delta)` would clamp a wide
        // value to ±32,767: not the small move the fault's name says).
        *v = crate::ops::kf19_perturb(*v, f.delta);
        self.note_fault(*v != before);
    }

    /// The AF1 store of `tensor`'s matmul — `raw.to_af1` — with the seeded
    /// [`Af1Fault`] applied if one is seeded for `tensor`. `None` in every honest run.
    fn store_af1(&self, tensor: &str, raw: &crate::ops::RawRows, sites: &mut Sites) -> Af1 {
        let mut out = raw.to_af1(sites);
        let Some(f) = self.af1_fault.borrow().clone() else { return out };
        if f.tensor != tensor || f.index >= out.vals.len() {
            return out;
        }
        let before = out.clone();
        af1_fault_store(raw, &mut out, &f);
        // `sat16` absorbs a `+delta` at the limit, and the clamp can
        // absorb an exponent shift at `AF1_E_MIN`/`AF1_E_MAX`. The witness
        // says which happened rather than assuming.
        self.note_fault(out.vals != before.vals || out.e != before.e);
        out
    }

    /// The router's per-expert correction bias at `layer`, Q1.15 — built at
    /// load from `gate.e_score_correction_bias` (spec §6.6). **Public** for the boundary dump (`dump.rs`), which reports the
    /// key `moe_step` sorts with rather than restating how the bias is
    /// regridded. Read-only; additive.
    pub fn moe_bias_q115(&self, layer: usize) -> &[i64] {
        &self.bias_q115[&layer]
    }

    /// Run the matmuls on `backend` from now on. Every product it returns must equal the CPU's.
    pub fn set_backend(&mut self, backend: Box<dyn MatmulBackend>) {
        self.backend = Some(backend);
    }

    /// The backend work goes to: the installed one, or `None` inside [`Model::without_backend`] (and when none is
    /// installed). EVERY site that hands work to a backend reads it here, so a run without the backend reaches it at
    /// no site (a site that read the field itself would mix a failed device into the CPU's run).
    fn backend(&self) -> Option<&dyn MatmulBackend> {
        if self.backend_off.get() {
            None
        } else {
            self.backend.as_deref()
        }
    }

    /// Free everything the backend holds on its device ([`MatmulBackend::release`]); nothing without one, or inside
    /// [`Model::without_backend`].
    pub fn release_backend(&self) {
        if let Some(b) = self.backend() {
            b.release();
        }
    }

    /// The tile a replay of known tokens runs in ([`MatmulBackend::replay_tile`]): the backend's, else 128.
    pub fn replay_tile(&self) -> usize {
        self.backend().map_or(128, |b| b.replay_tile()).max(1)
    }

    /// Whether a backend is installed (whatever [`Model::without_backend`] says).
    pub fn has_backend(&self) -> bool {
        self.backend.is_some()
    }

    /// `f` run with no backend: every product on this CPU. The switch is restored when `f` returns AND when it unwinds.
    pub fn without_backend<R>(&self, f: impl FnOnce() -> R) -> R {
        struct Restore<'a>(&'a std::cell::Cell<bool>, bool);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        let _restore = Restore(&self.backend_off, self.backend_off.replace(true));
        f()
    }

    /// What the last referee run of a rule computed on ([`BackendRun`]).
    pub fn backend_run(&self) -> BackendRun {
        self.backend_run.borrow().clone()
    }

    /// Recorded by the referee's entry points after each rule.
    pub fn set_backend_run(&self, run: BackendRun) {
        *self.backend_run.borrow_mut() = run;
    }

    /// A dense product under `tf`'s WEIGHT-level fault model (a seeded fault edits a copy of the weight; it is not
    /// `dots_bf16`'s dot-level bump), on the backend when no fault targets this tensor (calling `matmul_bf16` directly,
    /// a GPU run would compute the four sites that call this on the CPU). With the fault on this tensor it is exactly
    /// that call; otherwise `tf` would have returned the honest tensor, which is what the backend gets.
    fn dots_bf16_tf(&self, name: &str, xa: &Af1) -> crate::ops::RawRows {
        if self.fault.borrow().as_ref().is_some_and(|f| f.tensor == name) {
            return matmul_bf16(&self.tf(name), xa);
        }
        let _s = crate::timing::span("bf16.matmul");
        let w = self.t(name);
        match self.backend().and_then(|b| b.bf16(name, w, xa)) {
            Some(rr) => rr,
            None => matmul_bf16(w, xa),
        }
    }

    fn dots_bf16(&self, name: &str, xa: &Af1) -> crate::ops::RawRows {
        let s_mm = crate::timing::span("bf16.matmul");
        let w = self.t(name);
        // The fault hooks below bump the DOTS after the product, so a backend computes the honest product either way.
        let mut rr = match self.backend().and_then(|b| b.bf16(name, w, xa)) {
            Some(rr) => rr,
            None => matmul_bf16(w, xa),
        };
        drop(s_mm);
        if let Some(f) = self.fault.borrow().as_ref() {
            if f.tensor == name {
                assert!(f.row < rr.dots.len() && f.col < xa.vals.len(), "fault site out of range");
                let bump = f.delta as i64 * xa.vals[f.col] as i64;
                rr.dots[f.row] += bump;
                // This hook writes the DOT, not the weight, so the value
                // it targets moves only when the activation it multiplies is
                // nonzero. `xa.vals[col] == 0` makes the seed a no-op at any
                // delta.
                self.note_fault(bump != 0);
            }
        }
        // The eighth hook, the same DOT-level bump as the single fault.
        if let Some(f) = self.weight_row_fault.borrow().as_ref() {
            if f.tensor == name {
                let mut bump = 0i64;
                for &(c, d) in &f.cols {
                    assert!(f.row < rr.dots.len() && c < xa.vals.len(), "row fault site out of range");
                    bump += d as i64 * xa.vals[c] as i64;
                }
                rr.dots[f.row] += bump;
                self.note_fault(bump != 0);
            }
        }
        rr
    }

    /// [`Model::dots_bf16`] for several tensors on ONE activation, in one device round trip when the backend takes it
    /// (part 3's levers 2a and 2b, [`MatmulBackend::bf16_shared_stored`]), each product flagged in `stored` AF1-stored
    /// where it is computed, the rest raw. With any weight fault armed, or no backend taking it, the one-by-one raw
    /// products (`dots_bf16_tf`'s with `tf`), which the caller's `to_af1` stores as before: every seed keeps the hook it
    /// targets, and the values and Sites are the same either way.
    fn dots_bf16_stored(&self, names: &[String], xa: &Af1, tf: bool, stored: &[bool]) -> Vec<crate::ops::Dots> {
        assert_eq!(names.len(), stored.len(), "one flag a product");
        let armed = self.fault.borrow().is_some() || self.weight_row_fault.borrow().is_some();
        if !armed {
            let s_mm = crate::timing::span("bf16.matmul");
            let ws: Vec<(&str, &kanonic_load::weights::Int16Tensor)> = names.iter().map(|n| (n.as_str(), self.t(n))).collect();
            let got = self.backend().and_then(|b| b.bf16_shared_stored(&ws, xa, stored));
            drop(s_mm);
            if let Some(v) = got {
                assert_eq!(v.len(), names.len(), "a backend returned the wrong number of products");
                return v;
            }
        }
        let one = |n: &String| if tf { self.dots_bf16_tf(n, xa) } else { self.dots_bf16(n, xa) };
        names.iter().map(|n| crate::ops::Dots::Raw(one(n))).collect()
    }

    /// Several BF16 products of one tensor at once, each exactly `dots_bf16`'s. With any fault armed for this tensor
    /// (or at all), it falls back to the one-by-one path so every seed keeps the hook it targets.
    fn dots_bf16_many(&self, name: &str, xs: &[Af1]) -> Vec<crate::ops::RawRows> {
        let armed = self.fault.borrow().is_some() || self.weight_row_fault.borrow().is_some();
        if xs.len() < 2 || armed {
            return xs.iter().map(|x| self.dots_bf16(name, x)).collect();
        }
        match self.backend().and_then(|b| b.bf16_many(name, self.t(name), xs)) {
            Some(v) => v,
            None => xs.iter().map(|x| self.dots_bf16(name, x)).collect(),
        }
    }

    /// `matmul_mxfp4` against a named tensor, with the seeded weight fault
    /// applied if it targets that tensor. The MoE expert bodies' counterpart to
    /// [`Model::dots_bf16`].
    ///
    /// **Why a second hook was needed at all.** The expert body is MXFP4, a
    /// different function the BF16 hook does not touch, so without it no expert
    /// weight could be seeded.
    ///
    /// **The fault lands on the quantized CODE, not on the dot.** A weight
    /// fault in this encoding *is* a change to `doubled`, so perturbing it lets
    /// the fault propagate through the exact block sum and the shared-exponent
    /// alignment the way a real weight error would. Adding a delta to the
    /// finished dot would have modelled a different failure — one that skips
    /// every alignment site, i.e. skips the part of MXFP4 most likely to be
    /// wrong. The tensor is cloned only when the fault names it; the honest
    /// path takes the borrow and copies nothing.
    /// Several MXFP4 products at once: each exactly `dots_mxfp4`'s. A backend may queue them and
    /// synchronize once. With a seeded weight or alignment fault set, without a backend, or when the backend declines,
    /// they ARE `dots_mxfp4` calls, one after another, so every fault hook behaves as before.
    pub fn dots_mxfp4_many(&self, names: &[String], xs: &[&crate::ops::Mxfp8Vec], sites: &mut Sites) -> Vec<crate::ops::RawRows> {
        assert_eq!(names.len(), xs.len(), "dots_mxfp4_many: one activation per product");
        let seeded_any = self.fault.borrow().is_some() || self.mxfp4_align_fault.borrow().is_some();
        if let (false, Some(b)) = (seeded_any, self.backend()) {
            let s_fetch = crate::timing::span("mxfp4.fetch");
            let ws: Vec<Rc<kanonic_load::weights::Mxfp4Tensor>> = names.iter().map(|n| self.t4(n)).collect();
            drop(s_fetch);
            let s_mm = crate::timing::span("mxfp4.matmul");
            let items: Vec<(&str, &kanonic_load::weights::Mxfp4Tensor, &crate::ops::Mxfp8Vec)> =
                names.iter().zip(&ws).zip(xs).map(|((n, w), x)| (n.as_str(), &**w, *x)).collect();
            let out = b.mxfp4_many(&items);
            drop(s_mm);
            if let Some((out, s)) = out {
                assert_eq!(out.len(), names.len(), "a backend returned the wrong number of products");
                sites.merge(s);
                return out;
            }
        }
        names.iter().zip(xs).map(|(n, x)| self.dots_mxfp4(n, x, sites)).collect()
    }

    /// The selected experts' middle through the backend, or `None` (a weight or alignment fault set, no
    /// backend, or the backend declines), when the model runs the batches and the conversions itself.
    fn moe_experts_device(
        &self,
        pre: &str,
        sel: &[usize],
        lat8: &crate::ops::Mxfp8Vec,
        sites: &mut Sites,
    ) -> Option<Vec<Af1>> {
        if self.fault.borrow().is_some() || self.mxfp4_align_fault.borrow().is_some() {
            return None;
        }
        let b = self.backend()?;
        let n13: Vec<(String, String)> = sel
            .iter()
            .map(|e| (format!("{pre}experts.{e}.w1.weight"), format!("{pre}experts.{e}.w3.weight")))
            .collect();
        let n2: Vec<String> = sel.iter().map(|e| format!("{pre}experts.{e}.w2.weight")).collect();
        let i13: Vec<(&str, &str)> = n13.iter().map(|(a, c)| (a.as_str(), c.as_str())).collect();
        let i2: Vec<&str> = n2.iter().map(String::as_str).collect();
        // The backend asks for a host tensor only when it does not hold that name yet; each actual fetch
        // is timed as `mxfp4.fetch` (inside `mxfp4.matmul`, which spans the whole device middle).
        let fetch = |n: &str| {
            let _s = crate::timing::span("mxfp4.fetch");
            self.t4(n)
        };
        let s_mm = crate::timing::span("mxfp4.matmul");
        let out = b.moe_experts(&i13, &i2, lat8, &self.luts, &fetch);
        drop(s_mm);
        let (h2, s) = out?;
        assert_eq!(h2.len(), sel.len(), "a backend returned the wrong number of expert products");
        sites.merge(s);
        Some(h2)
    }

    /// Every routed expert tensor of layer `l` (w1, w3 and w2 of each of `num_experts`) handed to the
    /// backend to make resident, so a timed run measures the decode rather than its own first-touch uploads. Returns
    /// how many tensors were handed over (0 without a backend, or at a dense layer).
    pub fn preload_experts(&self, l: usize) -> usize {
        let Some(b) = self.backend() else { return 0 };
        let mut n = 0;
        for e in 0..self.cfg.num_experts {
            for w in ["w1", "w3", "w2"] {
                let name = format!("model.layers.{l}.block_sparse_moe.experts.{e}.{w}.weight");
                if !self.weights.has_mxfp4(&name) {
                    continue;
                }
                b.preload_mxfp4(&name, &self.t4(&name));
                n += 1;
            }
        }
        n
    }

    /// Bring every device-held KDA state in `st` back to the host (each then readable again). Panics if a
    /// state is on a device and this model has no backend to bring it back: that state cannot be trusted.
    /// A commit's KDA side with the states left on the device: when the backend holds EVERY KDA layer's
    /// state, the head leaves hashed there ([`MatmulBackend::kda_head_leaves`], layer then head order) and the conv windows
    /// brought back alone (their leaves are hashed on the host). `None`: nothing moved, and the caller syncs the state.
    pub fn commit_device_heads(&self, st: &mut crate::state::State) -> Option<Vec<[u8; 32]>> {
        let b = self.backend()?;
        let layers: Vec<(usize, &crate::state::KdaLayerState)> =
            st.layers.iter().enumerate().filter_map(|(l, ls)| if let LayerState::Kda(k) = ls { Some((l, k)) } else { None }).collect();
        if layers.is_empty() || !layers.iter().all(|(_, k)| k.on_device()) {
            return None;
        }
        let heads = b.kda_head_leaves(&layers)?;
        for (l, ls) in st.layers.iter_mut().enumerate() {
            if let LayerState::Kda(k) = ls {
                if k.conv_on_device() {
                    b.sync_kda_windows(l, k);
                    assert!(!k.conv_on_device(), "the backend did not bring layer {l}'s conv windows back");
                }
            }
        }
        Some(heads)
    }

    pub fn sync_state(&self, st: &mut crate::state::State) {
        for (l, ls) in st.layers.iter_mut().enumerate() {
            if let LayerState::Kda(k) = ls {
                if k.on_device() || k.conv_on_device() {
                    let b = self.backend().expect("a KDA state is on a device, and no backend holds it");
                    b.sync_kda_state(l, k);
                    assert!(!k.on_device() && !k.conv_on_device(), "the backend did not bring layer {l}'s KDA state back");
                }
            }
        }
    }

    pub fn dots_mxfp4(&self, name: &str, x: &crate::ops::Mxfp8Vec, sites: &mut Sites) -> crate::ops::RawRows {
        let s_fetch = crate::timing::span("mxfp4.fetch");
        let seeded = self.tf4(name, Some(x));
        drop(s_fetch);
        let s_mm = crate::timing::span("mxfp4.matmul");
        // A seeded weight or alignment fault makes a copy that is not the tensor a device keeps under `name`, so with
        // either set the CPU computes. A backend returns the alignment Sites its rows record, merged
        // here, so the Sites are the CPU path's whichever computes.
        let seeded_any = self.fault.borrow().is_some() || self.mxfp4_align_fault.borrow().is_some();
        let device = if seeded_any { None } else { self.backend().and_then(|b| b.mxfp4(name, &seeded, x)) };
        let mut rows = match device {
            Some((r, s)) => {
                sites.merge(s);
                r
            }
            None => matmul_mxfp4(&seeded, x, sites),
        };
        drop(s_mm);
        // Seeded alignment fault: the named row re-aligned with the wrong
        // Δmax — its block sums untouched. `None` in every honest run.
        if let Some(f) = self.mxfp4_align_fault.borrow().as_ref() {
            if f.tensor == name && f.row < rows.dots.len() {
                let (dot, grid) = crate::ops::mxfp4_row_dot(&seeded, x, f.row, f.dmax, &mut Sites::new());
                self.note_fault(dot != rows.dots[f.row] || grid != rows.grids[f.row]);
                rows.dots[f.row] = dot;
                rows.grids[f.row] = grid;
            }
        }
        rows
    }

    /// The MXFP4 tensor a named matmul WOULD use, with the seeded fault
    /// applied — `tf`'s counterpart for the expert bodies.
    ///
    /// A reader of an expert's tensor outside the machine must come through here, not through `t4` (the honest
    /// tensor), or a seeded fault would be invisible to it.
    ///
    /// `x` is optional and only feeds the fault-effect witness: the fault is a no-op
    /// when the activation it multiplies is zero, and a caller that has no
    /// activation to hand (a mirror sectioning the row) must not claim it
    /// observed one.
    fn tf4(
        &self,
        name: &str,
        x: Option<&crate::ops::Mxfp8Vec>,
    ) -> Rc<kanonic_load::weights::Mxfp4Tensor> {
        let w = self.t4(name);
        let seeded = self.fault.borrow().as_ref().and_then(|f| {
            if f.tensor != name {
                return None;
            }
            assert!(f.row < w.rows && f.col < w.cols, "fault site out of range");
            let mut t = (*w).clone();
            let i = f.row * w.cols + f.col;
            // A code plus a delta is a value no 4-bit code holds, so the seeded copy holds doubled values.
            let d = t.doubled_mut();
            let before = d[i];
            d[i] = d[i].saturating_add(f.delta.clamp(-127, 127) as i8);
            let after = d[i];
            // This hook has BOTH routes: the code store saturates at
            // ±127 (and every ladder delta above 127 clamps to it, so a code
            // already there does not move), and the code enters its block sum
            // as `doubled[i] * x.ahat[col]`, which is zero for a zero
            // activation. Both are checked; either one alone would report a
            // no-op as a seed. Only the caller that HAS the activation
            // witnesses it.
            if let Some(x) = x {
                self.note_fault(after != before && x.ahat[f.col] != 0);
            }
            Some(t)
        });
        match seeded {
            Some(t) => Rc::new(t),
            None => w,
        }
    }

    fn mlp_bf16(&self, xa: &Af1, gate_w: &str, up_w: &str, down_w: &str, sites: &mut Sites) -> Af1 {
        // The whole MLP chained on the device when the backend takes it (never with a weight fault set:
        // its hooks run on the host).
        if self.fault.borrow().is_none() {
            if let Some(b) = self.backend() {
                let (gw, uw, dw) = (self.t(gate_w), self.t(up_w), self.t(down_w));
                if let Some((out, s)) = b.mlp_dense([gate_w, up_w, down_w], [gw, uw, dw], xa, &self.luts) {
                    sites.merge(s);
                    return out;
                }
            }
        }
        let g = self.dots_bf16(gate_w, xa).to_af1(sites);
        let u = self.dots_bf16(up_w, xa).to_af1(sites);
        let g9 = af1_to_q69(&g, sites);
        let u9 = af1_to_q69(&u, sites);
        let act = situ_glu(&g9, &u9, &self.luts);
        let act_af1 = af1_store_i64(&act, -21, sites);
        self.dots_bf16(down_w, &act_af1).to_af1(sites)
    }

    fn moe_step(&self, l: usize, xn: &[i32], sites: &mut Sites) -> Af1 {
        let cfg = &self.cfg;
        let pre = format!("model.layers.{l}.block_sparse_moe.");
        let xa = Af1 {
            vals: xn.to_vec(),
            e: RMS_OUT_GRID,
        };

        // Router: r = σ(W_r·x) Q1.15; selection on r + b̂ (exact i64 in
        // Q1.15), ties -> LOWER EXPERT INDEX (spec §6.6).
        let s_router = crate::timing::span("moe.router");
        let rraw = self.dots_bf16(&format!("{pre}gate.weight"), &xa);
        let r: Vec<i64> = (0..cfg.num_experts)
            .map(|i| {
                let (ri, clamped) = crate::ops::router_score(rraw.dots[i], rraw.grids[i], &self.luts);
                if clamped {
                    sites.lut_domain_clamp += 1;
                }
                ri
            })
            .collect();
        let bias = &self.bias_q115[&l];
        // The seeded selection fault, applied after the choice so the substituted
        // expert is what this machine RUNS. `None` in every honest run.
        let sel_owned: Vec<usize> = {
            let mut s = crate::ops::router_select(&r, bias, cfg.num_experts_per_token);
            self.apply_sel_fault(l, &mut s);
            s
        };
        let sel = &sel_owned[..];
        let sel64: Vec<i64> = sel.iter().map(|&i| i as i64).collect();

        // Weights: renormalized RAW scores, +1 ulp guard (spec §6.6);
        // routed_scaling_factor = 1.0 pinned identity.
        let weights_q115: Vec<i64> =
            crate::ops::router_weights(&r, sel, cfg.num_experts_per_token > 1 && cfg.moe_renormalize);

        drop(s_router);
        // B4 (R): the routing witness leaving the R segment — the selection
        // and its renormalized weights. Selection is on grid 0 (indices are
        // counts, not fixed-point); w is Q1.15. Emitted as two boundaries
        // rather than one concatenation so a substitution of either is
        // attributable (every boundary carries (vals, grid)).
        self.tr_bnd(&format!("l{l}.B4_moe_r_sel"), &sel64, 0);
        self.tr_bnd(&format!("l{l}.B4_moe_r_w"), &weights_q115, -15);

        // Latent path.
        let s_lat = crate::timing::span("moe.latent");
        let latent =
            self.dots_bf16(&format!("{pre}routed_expert_down_proj.weight"), &xa).to_af1(sites);
        let lat8 = af1_to_mxfp8(&latent, sites);
        drop(s_lat);
        let ahat64: Vec<i64> = lat8.ahat.iter().map(|&v| v as i64).collect();
        let se64: Vec<i64> = lat8.scale_exps.iter().map(|&v| v as i64).collect();
        // B4 (E): the MXFP8 latent — the E segment's fan-out point, where one
        // value is consumed by every selected expert. Carried as its (ahat,
        // shared-exponent) pair, which IS the (vals, grid) split for MXFP8.
        self.tr_bnd(&format!("l{l}.B4_moe_e_lat8_ahat"), &ahat64, 0);
        self.tr_bnd(&format!("l{l}.B4_moe_e_lat8_se"), &se64, 0);
        let s_exp = crate::timing::span("moe.experts");
        // The whole middle on the device when the backend takes it; otherwise the batches below.
        // The device returns the experts' outputs already STORED as AF1 (each `RawRows::to_af1`, kernel
        // K2B); the host path below stores them itself, exactly as before.
        let expert_outs: Vec<Af1> = match self.moe_experts_device(&pre, sel, &lat8, sites) {
            Some(a) => a,
            None => {
        // The experts' products in two batches, w1 and w3 of every selected expert, then every w2, so a
        // device queues them and synchronizes twice instead of 48 times. Each expert's arithmetic is unchanged.
        let n1: Vec<String> = sel
            .iter()
            .flat_map(|e| [format!("{pre}experts.{e}.w1.weight"), format!("{pre}experts.{e}.w3.weight")])
            .collect();
        let x1: Vec<&crate::ops::Mxfp8Vec> = vec![&lat8; n1.len()];
        let gu = self.dots_mxfp4_many(&n1, &x1, sites);
        // Each expert's conversions (the same functions) in parallel over the experts. Each chunk counts
        // into its own `Sites`, merged in chunk order; `Sites::merge` sums and maxes, so the counts are the
        // sequential loop's.
        let luts: &Luts = &self.luts;
        let parts = kanonic_load::par::par_chunks_min(sel.len(), 1, |rg| {
            let mut s = Sites::new();
            let a: Vec<crate::ops::Mxfp8Vec> = rg
                .map(|k| {
                    let g = gu[2 * k].to_af1(&mut s);
                    let u = gu[2 * k + 1].to_af1(&mut s);
                    let g9 = af1_to_q69(&g, &mut s);
                    let u9 = af1_to_q69(&u, &mut s);
                    let act = situ_glu(&g9, &u9, luts);
                    af1_to_mxfp8(&af1_store_i64(&act, -21, &mut s), &mut s)
                })
                .collect();
            (a, s)
        });
        let mut act8s: Vec<crate::ops::Mxfp8Vec> = Vec::with_capacity(sel.len());
        for (a, s) in parts {
            act8s.extend(a);
            sites.merge(s);
        }
        let n2: Vec<String> = sel.iter().map(|e| format!("{pre}experts.{e}.w2.weight")).collect();
        let x2: Vec<&crate::ops::Mxfp8Vec> = act8s.iter().collect();
        let h2 = self.dots_mxfp4_many(&n2, &x2, sites);
        let parts = kanonic_load::par::par_chunks_min(h2.len(), 1, |rg| {
            let mut s = Sites::new();
            let o: Vec<Af1> = rg.map(|k| h2[k].to_af1(&mut s)).collect();
            (o, s)
        });
        let mut outs: Vec<Af1> = Vec::with_capacity(h2.len());
        for (o, s) in parts {
            outs.extend(o);
            sites.merge(s);
        }
        outs
            }
        };
        drop(s_exp);
        let s_agg = crate::timing::span("moe.agg");

        // agg = Σ w_i·h_i (the aggregation's alignment clamp, spec §6.6): floor the
        // alignment at g_top − 24 (a spec §10 site) so aligned terms stay inside
        // 64 bits (unclamped, the worst case is 2^94). The same floor as the
        // expert matmul's Δmax = 24 (spec §4.4).
        // Every output zero: the zero vector, and straight to the tail, emitting no B4_moe_a_agg.
        let all_zero = !expert_outs.iter().any(|a| a.vals.iter().any(|&v| v != 0));
        let agg = crate::ops::moe_aggregate(&weights_q115, &expert_outs, latent.vals.len(), sites);
        if all_zero {
            return self.moe_tail(&pre, &xa, agg, sites);
        }
        drop(s_agg);
        // B4 (A): the aggregated routed output crossing A -> C.
        self.tr_bnd_i16(&format!("l{l}.B4_moe_a_agg"), &agg.vals, agg.e);

        self.moe_tail(&pre, &xa, agg, sites)
    }

    /// The MoE tail (spec §6.6): latent norm + W_up, shared experts, combine (D5, with the
    /// the aggregation's alignment clamp, a spec §10 site).
    fn moe_tail(&self, pre: &str, xa: &Af1, agg: Af1, sites: &mut Sites) -> Af1 {
        let _s = crate::timing::span("moe.tail");
        let cfg = &self.cfg;
        let routed = if cfg.latent_moe_use_norm {
            let aggn = rmsnorm_af1(
                &agg,
                &self.tf(&format!("{pre}routed_expert_norm.weight")),
                &format!("{pre}routed_expert_norm.weight"),
                "rms_out_moe_latent",
                sites,
            );
            self.dots_bf16_tf(
                &format!("{pre}routed_expert_up_proj.weight"),
                &Af1 {
                    vals: aggn,
                    e: RMS_OUT_GRID,
                },
            )
            .to_af1(sites)
        } else {
            self.dots_bf16(&format!("{pre}routed_expert_up_proj.weight"), &agg).to_af1(sites)
        };

        // Shared experts (BF16-side, full width) + combine (decision D5).
        let s_sh = crate::timing::span("moe.shared"); // the tail's self time is its glue
        let shared = self.mlp_bf16(
            xa,
            &format!("{pre}shared_experts.gate_proj.weight"),
            &format!("{pre}shared_experts.up_proj.weight"),
            &format!("{pre}shared_experts.down_proj.weight"),
            sites,
        );
        drop(s_sh);
        crate::ops::moe_combine(&routed, &shared, sites)
    }

    // -------------------------------------------------------------------
    // Full forward for one token (teacher-forced step)
    // -------------------------------------------------------------------

    /// Run one token through the machine, updating `st`. Returns the full
    /// vocab logits on the fixed Q9.6 grid (decision D4).
    ///
    /// Token-at-a-time (the normative semantics, spec §9) is the chunked driver at
    /// chunk length 1 — for a single token the layer-major loop degenerates
    /// to exactly the original token-major order.
    pub fn step(&self, st: &mut State, token: usize, sites: &mut Sites) -> Vec<i64> {
        self.step_chunk(st, &[token], sites, None).pop().unwrap()
    }

    /// The warm-up: ONE throwaway token (token 0) through the whole model on a SCRATCH state,
    /// its logits, state and Sites discarded, so a backend's first-use allocations, uploads and clocks happen before a
    /// job's first token. It never sees a caller's state, and nothing of it reaches a trace or a claim. It REFUSES once a
    /// job state is on the device: it would overwrite that state's device slot. A state not on the device is
    /// re-uploaded at its first use, so the scratch state's leftovers are harmless.
    pub fn warm_up(&self) {
        if let Some(b) = self.backend() {
            assert_eq!(b.device_states(), 0, "warm_up: a job state is already on the device (warm up before the job's first token)");
        }
        let mut st = self.new_state();
        let mut sites = Sites::new();
        let _ = self.step(&mut st, 0, &mut sites);
    }

    /// The whole layer on the device when the backend takes it: a KDA + MoE layer, no fault
    /// armed, nothing captured (the boundaries, a state snapshot callback). Returns `mid`,
    /// with `p` and `b_list` advanced exactly as the two halves advance them; `None` leaves them untouched.
    /// Token `t`'s pass id in the `step_chunk_with` in progress (0 outside one).
    fn pass_of(&self, t: usize) -> u64 {
        self.passes.borrow().get(t).copied().unwrap_or(0)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_device_step(&self, l: usize, pass: u64, p: &mut Vec<i64>, b_list: &mut Vec<Vec<i64>>, st_layer: &mut LayerState, sites: &mut Sites, snapping: bool) -> Option<Vec<i64>> {
        let b = self.backend()?;
        let cfg = &self.cfg;
        let armed = self.fault.borrow().is_some()
            || self.kda_fault.borrow().is_some()
            || self.af1_fault.borrow().is_some()
            || self.weight_row_fault.borrow().is_some()
            || self.state_read_fault.borrow().is_some()
            || self.sel_fault.borrow().is_some()
            || self.mxfp4_align_fault.borrow().is_some()
            || self.attn_set_fault.borrow().is_some()
            || self.dsa_select_fault.borrow().is_some();
        let capturing = snapping || self.bnd.borrow().is_some();
        if armed || capturing || cfg.layer_kind(l) != LayerKind::Kda || !cfg.is_moe(l) {
            return None;
        }
        let LayerState::Kda(ks) = st_layer else { return None };
        let block_start = l % cfg.attn_res_block_size == 0;
        let tensor = |n: &str| self.tf(n);
        let expert = |n: &str| {
            let _s = crate::timing::span("mxfp4.fetch");
            self.t4(n)
        };
        let _s = crate::timing::span("layer.device");
        let (p_out, mid, s) = b.layer_device(LayerDeviceArgs {
            layer: l,
            pass,
            block_start,
            p,
            b_list,
            state: Some(ks),
            tensor: &tensor,
            expert: &expert,
            bias_q115: &self.bias_q115[&l],
            exp_a: &self.exp_a_log[&l],
            branch_a: cfg.linear_attn.gate_lower_bound.is_some(),
            q_scale: self.q_scale_q15,
            num_experts: cfg.num_experts,
            top_k: cfg.num_experts_per_token,
            renormalize: cfg.num_experts_per_token > 1 && cfg.moe_renormalize,
            latent_norm: cfg.latent_moe_use_norm,
            luts: &self.luts,
        })?;
        sites.merge(s);
        if block_start {
            b_list.push(std::mem::take(p));
        }
        *p = p_out;
        Some(mid)
    }

    /// A KDA + MoE layer over a CHUNK of tokens on the device, under [`Self::layer_device_step`]'s rule (no
    /// fault armed, nothing captured, no snapshot callback) and only for two tokens or more. Returns each token's
    /// post-attention residual, with every `ps[t]` and `b_lists[t]` advanced exactly as the one-token step advances them;
    /// `None` leaves them untouched, and the one-token step runs.
    fn layer_device_chunk_step(&self, l: usize, ps: &mut [Vec<i64>], b_lists: &mut [Vec<Vec<i64>>], st_layer: &mut LayerState, sites: &mut Sites, snapping: bool) -> Option<Vec<Vec<i64>>> {
        if ps.len() < 2 {
            return None;
        }
        let b = self.backend()?;
        let cfg = &self.cfg;
        if !self.device_hooks_ok() || snapping || cfg.layer_kind(l) != LayerKind::Kda || !cfg.is_moe(l) {
            return None;
        }
        let LayerState::Kda(ks) = st_layer else { return None };
        let block_start = l % cfg.attn_res_block_size == 0;
        let tensor = |n: &str| self.tf(n);
        let expert = |n: &str| {
            let _s = crate::timing::span("mxfp4.fetch");
            self.t4(n)
        };
        let _s = crate::timing::span("layer.chunk");
        let (p_outs, mids, s) = b.layer_device_chunk(LayerChunkArgs {
            layer: l,
            block_start,
            ps: &*ps,
            b_lists: &*b_lists,
            state: Some(ks),
            tensor: &tensor,
            expert: &expert,
            bias_q115: &self.bias_q115[&l],
            exp_a: &self.exp_a_log[&l],
            branch_a: cfg.linear_attn.gate_lower_bound.is_some(),
            q_scale: self.q_scale_q15,
            num_experts: cfg.num_experts,
            top_k: cfg.num_experts_per_token,
            renormalize: cfg.num_experts_per_token > 1 && cfg.moe_renormalize,
            latent_norm: cfg.latent_moe_use_norm,
            luts: &self.luts,
        })?;
        assert!(p_outs.len() == ps.len() && mids.len() == ps.len(), "a backend returned the wrong number of tokens for a chunk");
        sites.merge(s);
        for (t, p_out) in p_outs.into_iter().enumerate() {
            if block_start {
                b_lists[t].push(std::mem::take(&mut ps[t]));
            }
            ps[t] = p_out;
        }
        Some(mids)
    }

    /// An MLA layer's attention half over a CHUNK of tokens, under [`Self::layer_device_chunk_step`]'s rule
    /// (no fault armed, nothing captured, no snapshot callback, two tokens or more) and only when the backend takes the
    /// chunk ([`MatmulBackend::take_mla_chunk`]). The half is driven from the host, and each token's values are
    /// [`Self::layer_attn_half`]'s with [`Self::mla_step`]'s; only the products move:
    /// 1. per token, the mix, the snapshot at a block start and the norm;
    /// 2. ONE product per weight over the chunk for each product that reads only a token's own input (q_a,
    ///    kv_a_proj_with_mqa, g_proj, the indexer's wk and weights_proj), then per token the q latent's norm and the cache
    ///    row's encoding and norm;
    /// 3. ONE product per weight for the products of those (q_b and the indexer's wq_b on the normed q latents, kv_b on
    ///    the normed cache rows);
    /// 4. per token IN ORDER: the cache row appended with its derived k/v, the indexer's key appended, every position so
    ///    far scored and `S_t` chosen, the core ([`Self::select_dsa`] and [`Self::attend_mla`], the one-token pass's own):
    ///    token t's query reads the cache up to its own position and no later one;
    /// 5. ONE o_proj product over the chunk, then per token the residual.
    ///
    /// Each product is [`Self::dots_bf16_many`]'s, each equal to the one-token product. Returns each token's
    /// post-attention residual (B10), with every `ps[t]` emptied and `b_lists[t]` advanced as [`Self::layer_attn_half`]
    /// leaves them; `None` leaves everything untouched.
    fn mla_chunk_step(&self, l: usize, ps: &mut [Vec<i64>], b_lists: &mut [Vec<Vec<i64>>], st_layer: &mut LayerState, sites: &mut Sites, snapping: bool) -> Option<Vec<Vec<i64>>> {
        let n = ps.len();
        if n < 2 {
            return None;
        }
        let b = self.backend()?;
        let cfg = &self.cfg;
        if !self.device_hooks_ok() || snapping || cfg.layer_kind(l) != LayerKind::Mla {
            return None;
        }
        let LayerState::Mla(ms) = st_layer else { return None };
        if !b.take_mla_chunk(n) {
            return None;
        }
        let _s = crate::timing::span("layer.mla_chunk");
        let (h_n, dn, dvh) = (cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.v_head_dim);
        let pre = format!("model.layers.{l}.self_attn.");
        let dsa = cfg.is_dsa(l);
        let block_start = l % cfg.attn_res_block_size == 0;
        let many = |name: &str, xs: &[Af1]| {
            let v = self.dots_bf16_many(name, xs);
            assert_eq!(v.len(), xs.len(), "a backend returned the wrong number of products for `{name}`");
            v
        };
        // 1. The half's input per token (`layer_attn_half`'s first lines; its fault hook and boundaries are off here).
        let mut kept: Vec<Option<Vec<i64>>> = Vec::with_capacity(n);
        let mut xas: Vec<Af1> = Vec::with_capacity(n);
        for t in 0..n {
            let x = self.attn_mix(l, &ps[t], &b_lists[t], sites);
            if block_start {
                b_lists[t].push(std::mem::take(&mut ps[t]));
                kept.push(None);
            } else {
                kept.push(Some(std::mem::take(&mut ps[t])));
            }
            xas.push(Af1 { vals: self.attn_norm(l, &x, sites), e: RMS_OUT_GRID });
        }
        // 2. The products of each token's own input; per token the q latent's norm and the cache row.
        let qa = many(&format!("{pre}q_a_proj.weight"), &xas);
        let kva = many(&format!("{pre}kv_a_proj_with_mqa.weight"), &xas);
        let g = many(&format!("{pre}g_proj.weight"), &xas);
        let (wk, wp) = if dsa {
            (many(&format!("{pre}indexer.wk.weight"), &xas), many(&format!("{pre}indexer.weights_proj.weight"), &xas))
        } else {
            (Vec::new(), Vec::new())
        };
        drop(xas);
        let qa_norm = format!("{pre}q_a_layernorm.weight");
        let qa_w = self.tf(&qa_norm);
        let mut qans: Vec<Af1> = Vec::with_capacity(n);
        let mut rows: Vec<(Vec<i32>, Vec<i32>)> = Vec::with_capacity(n);
        let mut ckvs: Vec<Af1> = Vec::with_capacity(n);
        for t in 0..n {
            let qan = rmsnorm_af1(&qa[t].to_af1(sites), &qa_w, &qa_norm, "rms_out_q_a", sites);
            qans.push(Af1 { vals: qan, e: RMS_OUT_GRID });
            let (c_kv, k_rot) = self.encode_cache_row(&kva[t], sites);
            ckvs.push(self.norm_c_kv(&pre, &c_kv, sites));
            rows.push((c_kv, k_rot));
        }
        drop((qa, kva));
        // 3. The products of those.
        let qb = many(&format!("{pre}q_b_proj.weight"), &qans);
        let kvb = many(&format!("{pre}kv_b_proj.weight"), &ckvs);
        let wqb = if dsa { many(&format!("{pre}indexer.wq_b.weight"), &qans) } else { Vec::new() };
        drop((qans, ckvs));
        // 4. Per token in order: the append, the selection over the positions so far, the core.
        let (hh, dd) = cfg.dsa.as_ref().map_or((0, 0), |d| (d.index_num_heads, d.index_head_dim));
        let mut gated: Vec<Af1> = Vec::with_capacity(n);
        for (t, (c_kv, k_rot)) in rows.into_iter().enumerate() {
            let q = qb[t].to_af1(sites);
            let (k_pass, v_row) = Self::store_kv(&kvb[t], h_n, dn, dvh, sites, true);
            ms.c_kv.push(c_kv);
            ms.k_rot.push(k_rot);
            ms.k_pass.push(k_pass);
            ms.v.push(v_row);
            let sel: Vec<usize> = if dsa {
                let qi = wqb[t].to_af1(sites);
                let ki = self.make_dsa_key(&pre, &wk[t], hh, dd, sites);
                let wi = wp[t].to_af1(sites);
                self.select_dsa(l, &qi, ki, &wi, ms)
            } else {
                (0..ms.c_kv.len()).collect()
            };
            let gt = &g[t];
            let vals = self.attend_mla(l, &q, sel, |s| sig_gate_q115(&gt.to_af1(s), &self.luts, s), ms, sites);
            gated.push(Af1 { vals, e: MLA_V_GRID });
        }
        // 5. o_proj over the chunk; per token the residual (`layer_attn_half`'s last lines).
        let os = many(&format!("{pre}o_proj.weight"), &gated);
        let mut mids: Vec<Vec<i64>> = Vec::with_capacity(n);
        for (o, k) in os.iter().zip(kept) {
            let a = o.to_af1(sites);
            mids.push(match k {
                None => Self::af1_to_p(&a, sites),
                Some(mut pv) => {
                    Self::add_af1_into_p(&mut pv, &a, sites);
                    pv
                }
            });
        }
        Some(mids)
    }

    /// ONE token through ONE layer — the per-layer body of [`Self::step_chunk`],
    /// so the full-width runner (`kanonic-tools layer`) can drive a single real layer from a synthetic residual without a
    /// second implementation of the loop.
    /// `step_chunk` calls this, so there is one layer loop.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_body<'a, 'b>(
        &self,
        l: usize,
        t: usize,
        p: &mut Vec<i64>,
        b_list: &mut Vec<Vec<i64>>,
        st_layer: &mut LayerState,
        sites: &mut Sites,
        snap: Option<&'a mut (dyn FnMut(usize, usize, &LayerState) + 'b)>,
    ) {
        let _layer = crate::timing::span("layer");
        if self.layer_device_step(l, self.pass_of(t), p, b_list, st_layer, sites, snap.is_some()).is_some() {
            return;
        }
        let p_new = self.layer_attn_half(l, t, p, b_list, st_layer, sites, snap);
        *p = self.layer_ffn_half(l, t, p_new, b_list, sites);
    }

    /// ONE pass for a BATCH of independent states (request batching): the layer loop is OUTER across the batch, so a
    /// layer's weights serve every state consecutively instead of B separate full-model passes. Each state advances
    /// exactly as [`Self::step`] advances it — the per-state arithmetic, order and boundaries are unchanged — so every
    /// value is the solo run's; only the loop nest moves (the same argument as `step_chunk`, across states).
    ///
    /// The batch is independent requests: nothing is shared between states, and a state mixed with another's would show
    /// in its own state root (the test).
    pub fn step_batch(&self, states: &mut [State], tokens: &[usize], sites: &mut Sites) -> Vec<Vec<i64>> {
        let n = states.len();
        assert_eq!(n, tokens.len(), "one token per state");
        assert!(states.iter().all(|s| s.layers.len() == self.cfg.num_hidden_layers), "a state of another model's shape");
        let mut ps: Vec<Vec<i64>> = tokens.iter().map(|&t| self.embed_chunk(&[t], sites).pop().expect("one row")).collect();
        let mut b_lists: Vec<Vec<Vec<i64>>> = vec![Vec::new(); n];
        for l in 0..self.cfg.num_hidden_layers {
            for s in 0..n {
                self.layer_body(l, 0, &mut ps[s], &mut b_lists[s], &mut states[s].layers[l], sites, None);
            }
        }
        let mut out = Vec::with_capacity(n);
        for s in 0..n {
            let logits = self.head_one(0, states[s].pos, &ps[s], &b_lists[s], sites);
            states[s].pos += 1;
            out.push(logits);
        }
        out
    }

    /// The ATTENTION half of layer `l`: the pre-attention mix (when `b_list` is nonempty), the snapshot at a
    /// block start (`p` pushed onto `b_list`, and the residual restarts from the attention output), the norm, the
    /// state step (KDA or MLA), the residual add. Returns `p_new`, the post-attention residual (boundary B10). It reads
    /// `p`, `b_list`, the layer's state and its attention weights, and leaves `p` empty.
    #[allow(clippy::too_many_arguments)]
    /// The attention half's input (spec §6.0): the AttnRes mix of the block snapshots and `p` when the block list is
    /// non-empty, else `p` itself. ONE implementation for [`Model::layer_attn_half`] and [`Model::layer_attn_state`].
    fn attn_mix(&self, l: usize, p: &[i64], b_list: &[Vec<i64>], sites: &mut Sites) -> Vec<i64> {
        if b_list.is_empty() {
            return p.to_vec();
        }
        let _s = crate::timing::span("layer.mix");
        self.mix(p, b_list, &format!("model.layers.{l}.self_attention_res_combined"), sites)
    }

    /// The attention half's normed input: `input_layernorm` of [`Model::attn_mix`]'s output, from the P grid.
    fn attn_norm(&self, l: usize, x: &[i64], sites: &mut Sites) -> Vec<i32> {
        let _s = crate::timing::span("layer.norm");
        rmsnorm(x, P_GRID, &self.tf(&format!("model.layers.{l}.input_layernorm.weight")), "rms_out_hidden", sites)
    }

    /// **A replay's state-only pass of layer `l`'s attention half**: the layer's state after the pass, exactly as
    /// [`Model::layer_attn_half`] leaves it, WITHOUT the pass's output. A dispute's attention rule compares only the
    /// output at its own pass (or the end state), so a pass before it needs only what it appends.
    ///
    /// - A KDA layer runs [`Model::layer_attn_half`] and drops the output: its recurrence updates the state every pass.
    /// - An MLA layer runs the half's input ([`Model::attn_mix`], [`Model::attn_norm`]), the seeded state read and the
    ///   state boundaries where the half runs them, then appends the cache row ([`Model::mla_cache_row`]) and, on a DSA
    ///   layer, the indexer key ([`Model::dsa_key`]). The query, the scoring, the selection, the attention set's k/v, the
    ///   attention core, `o_proj` and the residual are not computed: they feed only the pass's output.
    ///
    /// **Its outcomes are the full half's** (spec §8.7): of the assertions in the code it skips, only the §11 domain of
    /// the key appended at the pass depends on the data (a KF19 value reaches 4,194,176, just below `2^22`; the domain
    /// is `2^21` at K3.1's 32 × 128; on the published checkpoint a computed key stays inside it), and
    /// [`Model::dsa_key`] checks it at append in both paths, so both stop alike. Every other one is fixed by the
    /// config's shapes or bounded by the formats of the normed input and the cache.
    pub fn layer_attn_state(&self, l: usize, p: &[i64], b_list: &[Vec<i64>], st_layer: &mut LayerState, sites: &mut Sites) {
        if !matches!(self.cfg.layer_kind(l), LayerKind::Mla) {
            let (mut p, mut b_list) = (p.to_vec(), b_list.to_vec());
            self.layer_attn_half(l, 0, &mut p, &mut b_list, st_layer, sites, None);
            return;
        }
        let x = self.attn_mix(l, p, b_list, sites);
        let xn = self.attn_norm(l, &x, sites);
        self.apply_state_read_fault(l, &mut *st_layer);
        self.tr_state_bnd(l, 0, "in", &*st_layer);
        let LayerState::Mla(ms) = &mut *st_layer else {
            unreachable!()
        };
        self.mla_state_step(l, &xn, ms, sites);
        self.tr_state_bnd(l, 0, "out", &*st_layer);
    }

    pub fn layer_attn_half<'a, 'b>(
        &self,
        l: usize,
        t: usize,
        p: &mut Vec<i64>,
        b_list: &mut Vec<Vec<i64>>,
        st_layer: &mut LayerState,
        sites: &mut Sites,
        mut snap: Option<&'a mut (dyn FnMut(usize, usize, &LayerState) + 'b)>,
    ) -> Vec<i64> {
        let cfg = &self.cfg;
        let x = self.attn_mix(l, p, b_list, sites);
        // Snapshot at ℓ ≡ 0 mod block_size, with prefix reset.
        let mut p_opt: Option<Vec<i64>> = if l % cfg.attn_res_block_size == 0 {
            b_list.push(std::mem::take(p));
            None
        } else {
            Some(std::mem::take(p))
        };

        self.tr_bnd(&format!("l{l}.t{t}.B1_x_attn_in"), &x, P_GRID);
        let xn = self.attn_norm(l, &x, sites);
        // Seeded stale state read (`None` in every honest run): applied to the
        // WORKING state before it is emitted and used.
        self.apply_state_read_fault(l, &mut *st_layer);
        let s_bnd = crate::timing::span("layer.state_bnd");
        self.tr_state_bnd(l, t, "in", &*st_layer);
        drop(s_bnd);
        let s_attn = crate::timing::span("layer.attn");
        let a = match cfg.layer_kind(l) {
            LayerKind::Kda => {
                let LayerState::Kda(ls) = st_layer else {
                    unreachable!()
                };
                self.kda_step(l, &xn, ls, sites)
            }
            LayerKind::Mla => {
                let LayerState::Mla(ms) = st_layer else {
                    unreachable!()
                };
                self.mla_step(l, &xn, ms, sites)
            }
        };
        drop(s_attn);
        let s_bnd = crate::timing::span("layer.state_bnd");
        self.tr_state_bnd(l, t, "out", &*st_layer);
        drop(s_bnd);
        // spec §6.5: a DSA layer's attention set, as its own typed boundary (`B8_dsa_sel`).
        if cfg.is_dsa(l) {
            if let LayerState::Mla(ms) = &*st_layer {
                let sel: Vec<i64> = ms.sel.iter().map(|&s| s as i64).collect();
                self.tr_bnd(&format!("l{l}.t{t}.B8_dsa_sel"), &sel, 0);
            }
        }
        if let Some(cb) = snap.as_deref_mut() {
            cb(l, t, &*st_layer);
        }
        self.tr_bnd_i16(&format!("l{l}.t{t}.B2_attn_out"), &a.vals, a.e);
        let p_new = match p_opt.take() {
            None => Self::af1_to_p(&a, sites),
            Some(mut pv) => {
                Self::add_af1_into_p(&mut pv, &a, sites);
                pv
            }
        };

        // B10: the post-attention residual.
        // This is `p + attn_out` — after attention, BEFORE the FFN is
        // added — and it is what the post-attention mix consumes on
        // the next line. B3 is that mix's OUTPUT and B5 is emitted only
        // after the FFN, so no other boundary carries this value.
        //
        // Kept explicit rather than derived from B2 + the incoming
        // residual: an implicit derivation would add another
        // grid-alignment site. This channel is diagnostic/internal;
        // it is not operator-published protocol data.
        self.tr_bnd(&format!("l{l}.t{t}.B10_p_postattn"), &p_new, P_GRID);
        p_new
    }

    /// The FFN half of a MoE layer on the backend, when it takes it (never with a fault armed or anything
    /// captured: the device computes no intermediate the host could record). `None` runs the host path.
    fn ffn_device_step(&self, l: usize, pass: u64, p_new: &[i64], b_list: &[Vec<i64>], sites: &mut Sites) -> Option<Vec<i64>> {
        let b = self.backend()?;
        let cfg = &self.cfg;
        let armed = self.fault.borrow().is_some()
            || self.kda_fault.borrow().is_some()
            || self.af1_fault.borrow().is_some()
            || self.weight_row_fault.borrow().is_some()
            || self.state_read_fault.borrow().is_some()
            || self.sel_fault.borrow().is_some()
            || self.mxfp4_align_fault.borrow().is_some()
            || self.attn_set_fault.borrow().is_some()
            || self.dsa_select_fault.borrow().is_some();
        let capturing = self.bnd.borrow().is_some();
        if armed || capturing || !cfg.is_moe(l) {
            return None;
        }
        let tensor = |n: &str| self.tf(n);
        let expert = |n: &str| {
            let _s = crate::timing::span("mxfp4.fetch");
            self.t4(n)
        };
        let _s = crate::timing::span("layer.ffn_device");
        let (p_out, _mid, s) = b.layer_device(LayerDeviceArgs {
            layer: l,
            pass,
            block_start: false,
            p: p_new,
            b_list,
            state: None,
            tensor: &tensor,
            expert: &expert,
            bias_q115: &self.bias_q115[&l],
            exp_a: &[],
            branch_a: false,
            q_scale: 0,
            num_experts: cfg.num_experts,
            top_k: cfg.num_experts_per_token,
            renormalize: cfg.num_experts_per_token > 1 && cfg.moe_renormalize,
            latent_norm: cfg.latent_moe_use_norm,
            luts: &self.luts,
        })?;
        sites.merge(s);
        Some(p_out)
    }

    /// The FFN halves of a CHUNK of an MoE layer on the backend (an MLA layer's per-token FFN halves were ~22% of a
    /// check on a card), under [`Self::ffn_device_step`]'s rule (no fault armed, nothing captured) and only for two
    /// tokens or more: `mids` are each token's post-attention residual, `b_lists` the snapshots as each token's FFN half
    /// reads them. Returns each token's layer output, every value [`Self::layer_ffn_half`]'s; `None` runs the per-token
    /// path.
    fn ffn_device_chunk_step(&self, l: usize, mids: &[Vec<i64>], b_lists: &[Vec<Vec<i64>>], sites: &mut Sites) -> Option<Vec<Vec<i64>>> {
        if mids.len() < 2 {
            return None;
        }
        let b = self.backend()?;
        let cfg = &self.cfg;
        if !self.device_hooks_ok() || !cfg.is_moe(l) {
            return None;
        }
        let tensor = |n: &str| self.tf(n);
        let expert = |n: &str| {
            let _s = crate::timing::span("mxfp4.fetch");
            self.t4(n)
        };
        let _s = crate::timing::span("layer.ffn_chunk");
        let (p_outs, _mids, s) = b.layer_device_chunk(LayerChunkArgs {
            layer: l,
            block_start: false,
            ps: mids,
            b_lists,
            state: None,
            tensor: &tensor,
            expert: &expert,
            bias_q115: &self.bias_q115[&l],
            exp_a: &[],
            branch_a: false,
            q_scale: 0,
            num_experts: cfg.num_experts,
            top_k: cfg.num_experts_per_token,
            renormalize: cfg.num_experts_per_token > 1 && cfg.moe_renormalize,
            latent_norm: cfg.latent_moe_use_norm,
            luts: &self.luts,
        })?;
        assert!(p_outs.len() == mids.len(), "a backend returned the wrong number of tokens for a chunk's FFN halves");
        sites.merge(s);
        Some(p_outs)
    }

    /// The FFN half of layer `l`: the post-attention mix over `b_list` (always), the norm, the MoE (or the
    /// dense MLP at a dense layer), the residual add. Returns the layer's output `p_out` (boundary B5). It reads ONLY
    /// `p_new`, the snapshots `b_list` (at a block start they hold the layer's own input) and its FFN weights: no state.
    pub fn layer_ffn_half(&self, l: usize, t: usize, mut p_new: Vec<i64>, b_list: &[Vec<i64>], sites: &mut Sites) -> Vec<i64> {
        if let Some(p_out) = self.ffn_device_step(l, self.pass_of(t), &p_new, b_list, sites) {
            return p_out;
        }
        let cfg = &self.cfg;
        let lpre = format!("model.layers.{l}.");
        // Post-attn mix always.
        let s_mix = crate::timing::span("layer.mix");
        let x2 = self.mix(&p_new, b_list, &format!("{lpre}mlp_res_combined"), sites);
        drop(s_mix);
        self.tr_bnd(&format!("l{l}.t{t}.B3_x_ffn_in"), &x2, P_GRID);
        let s_norm = crate::timing::span("layer.norm");
        let x2n = rmsnorm(
            &x2,
            P_GRID,
            &self.tf(&format!("{lpre}post_attention_layernorm.weight")),
            "rms_out_hidden",
            sites,
        );
        drop(s_norm);
        let s_ffn = crate::timing::span("layer.ffn");
        let m = if cfg.is_moe(l) {
            self.moe_step(l, &x2n, sites)
        } else {
            self.mlp_bf16(
                &Af1 {
                    vals: x2n,
                    e: RMS_OUT_GRID,
                },
                &format!("{lpre}mlp.gate_proj.weight"),
                &format!("{lpre}mlp.up_proj.weight"),
                &format!("{lpre}mlp.down_proj.weight"),
                sites,
            )
        };
        drop(s_ffn);
        Self::add_af1_into_p(&mut p_new, &m, sites);
        self.tr_bnd(&format!("l{l}.t{t}.B5_p_out"), &p_new, P_GRID);
        p_new
    }

    /// Chunked layer-major prefill (spec §9): process `tokens` as
    /// one chunk — for each layer, for each token IN ORIGINAL ORDER, advance
    /// that layer's sequential state (KDA S + conv windows, MLA cache).
    /// Per-token dataflow (P residual, AttnRes block snapshots `b_list`) is
    /// carried per token across the layer loop. This reorganizes loop order
    /// ONLY; every arithmetic op is identical to token-at-a-time.
    ///
    /// `snap`, when given, is called as `snap(l, t, &st.layers[l])`
    /// immediately after layer `l` has advanced token index `t` of the
    /// chunk: a harness uses it to serialize per-position per-layer
    /// state components mid-chunk.
    ///
    /// Returns the Q9.6 logits per token.
    pub fn step_chunk(
        &self,
        st: &mut State,
        tokens: &[usize],
        sites: &mut Sites,
        snap: Option<&mut dyn FnMut(usize, usize, &LayerState)>,
    ) -> Vec<Vec<i64>> {
        self.step_chunk_with(st, tokens, sites, snap, None)
    }

    /// [`Self::step`] with a sink for the transition's inter-layer values (see [`Self::step_chunk_with`]).
    pub fn step_with(
        &self,
        st: &mut State,
        token: usize,
        sites: &mut Sites,
        sink: &mut dyn FnMut(TraceAt, usize, &[i64]),
    ) -> Vec<i64> {
        self.step_chunk_with(st, &[token], sites, None, Some(sink)).pop().unwrap()
    }

    /// [`Self::step_chunk`] with a SINK for the values the trace commits to (spec §8.3), each on the P grid:
    /// `sink(Out(0), t, v)` receives token `t`'s embedding residual (layer 0's input); for each layer `l`,
    /// `sink(Mid(l), t, m)` receives its post-attention residual, then `sink(Out(l + 1), t, v)` its output. The `Out`
    /// vectors are the whole dataflow between layers: every AttnRes snapshot is one of them (the incoming residual of
    /// a block's first layer). The `Mid` vectors split each layer into an attention half (state) and an FFN half (no
    /// state). The sink observes; it changes nothing the machine computes.
    pub fn step_chunk_with(
        &self,
        st: &mut State,
        tokens: &[usize],
        sites: &mut Sites,
        mut snap: Option<&mut dyn FnMut(usize, usize, &LayerState)>,
        mut sink: Option<&mut dyn FnMut(TraceAt, usize, &[i64])>,
    ) -> Vec<Vec<i64>> {
        let cfg = &self.cfg;
        let n = tokens.len();
        // One fresh pass id a token, cleared when this call ends (and when it unwinds): a direct `step_layer_chunk`
        // outside it sees none.
        struct Passes<'a>(&'a std::cell::RefCell<Vec<u64>>);
        impl Drop for Passes<'_> {
            fn drop(&mut self) {
                self.0.borrow_mut().clear();
            }
        }
        *self.passes.borrow_mut() = (0..n)
            .map(|_| {
                self.pass_seq.set(self.pass_seq.get() + 1);
                self.pass_seq.get()
            })
            .collect();
        let _passes = Passes(&self.passes);
        let mut ps: Vec<Vec<i64>> = self.embed_chunk(tokens, sites);
        let mut b_lists: Vec<Vec<Vec<i64>>> = vec![Vec::new(); n];
        if let Some(s) = sink.as_deref_mut() {
            for (t, p) in ps.iter().enumerate() {
                s(TraceAt::Out(0), t, p);
            }
        }

        for l in 0..cfg.num_hidden_layers {
            self.step_layer_chunk(l, &mut ps, &mut b_lists, &mut st.layers[l], sites, snap.as_deref_mut(), sink.as_deref_mut());
        }

        // Final output mix, final norm, lm_head -> fixed Q9.6 logits (D4). The per-token mixes and norms stay per
        // token; one tensor's product over the chunk (the head) can be batched.
        let out = self.head_chunk(&ps, &b_lists, st.pos, sites);
        st.pos += n as u64;
        out
    }

    /// ONE layer over a CHUNK of tokens: the body of [`Self::step_chunk_with`]'s layer loop, which calls it once per layer
    /// (so there is one layer loop), and the per-layer runner (`kanonic-tools stream layer --chunk N`) calls it too.
    /// In order: a KDA + MoE layer over the whole chunk on a device; an MLA layer's attention half over the
    /// chunk, each token's FFN half after it; otherwise each token through [`Self::layer_body`]'s two
    /// halves. `t` is a token's index in the chunk; `snap` and `sink` are [`Self::step_chunk_with`]'s (the sink receives
    /// each token's `Mid(l)`, then its `Out(l + 1)`). `ps` and `b_lists` hold one entry per token, advanced in place.
    #[allow(clippy::too_many_arguments)]
    pub fn step_layer_chunk<'a, 'b, 'c, 'd>(
        &self,
        l: usize,
        ps: &mut [Vec<i64>],
        b_lists: &mut [Vec<Vec<i64>>],
        st_layer: &mut LayerState,
        sites: &mut Sites,
        mut snap: Option<&'a mut (dyn FnMut(usize, usize, &LayerState) + 'b)>,
        mut sink: Option<&'c mut (dyn FnMut(TraceAt, usize, &[i64]) + 'd)>,
    ) {
        let n = ps.len();
        assert_eq!(b_lists.len(), n, "step_layer_chunk: one AttnRes block list per token");
        // A KDA + MoE layer over the whole chunk on a device, where the one-token step would have taken the
        // device for every token: the same values, the layer's work batched over the chunk.
        if let Some(mids) = self.layer_device_chunk_step(l, ps, b_lists, st_layer, sites, snap.is_some()) {
            if let Some(s) = sink.as_deref_mut() {
                for t in 0..n {
                    s(TraceAt::Mid(l), t, &mids[t]);
                    s(TraceAt::Out(l + 1), t, &ps[t]);
                }
            }
            return;
        }
        // An MLA layer's attention half over the whole chunk; each token's FFN half after it, as the
        // one-token step runs it (the FFN half reads no state).
        if let Some(mids) = self.mla_chunk_step(l, ps, b_lists, st_layer, sites, snap.is_some()) {
            // Its FFN halves over the chunk on the device, else each token's as the one-token step runs it.
            let outs = self.ffn_device_chunk_step(l, &mids, b_lists, sites);
            for (t, mid) in mids.into_iter().enumerate() {
                if let Some(s) = sink.as_deref_mut() {
                    s(TraceAt::Mid(l), t, &mid);
                }
                ps[t] = match &outs {
                    Some(o) => o[t].clone(),
                    None => self.layer_ffn_half(l, t, mid, &b_lists[t], sites),
                };
                if let Some(s) = sink.as_deref_mut() {
                    s(TraceAt::Out(l + 1), t, &ps[t]);
                }
            }
            return;
        }
        for t in 0..n {
            // `layer_body`'s two halves, with the sink between them (the same calls, the same `layer` span).
            let _layer = crate::timing::span("layer");
            if let Some(mid) = self.layer_device_step(l, self.pass_of(t), &mut ps[t], &mut b_lists[t], st_layer, sites, snap.is_some()) {
                if let Some(s) = sink.as_deref_mut() {
                    s(TraceAt::Mid(l), t, &mid);
                }
            } else {
                let p_new = self.layer_attn_half(l, t, &mut ps[t], &mut b_lists[t], st_layer, sites, snap.as_deref_mut());
                if let Some(s) = sink.as_deref_mut() {
                    s(TraceAt::Mid(l), t, &p_new);
                }
                ps[t] = self.layer_ffn_half(l, t, p_new, &b_lists[t], sites);
            }
            drop(_layer);
            if let Some(s) = sink.as_deref_mut() {
                s(TraceAt::Out(l + 1), t, &ps[t]);
            }
        }
    }

    /// The embedding of a chunk of tokens: each token's residual `p` on the P grid, layer 0's
    /// input. Extracted VERBATIM from [`Model::step_chunk`], which calls it, so a
    /// layer-STREAMING runner runs the same code.
    pub fn embed_chunk(&self, tokens: &[usize], sites: &mut Sites) -> Vec<Vec<i64>> {
        const EMBED: &str = kanonic_load::weights::EMBED_TOKENS;
        // Embedding rows enter AF1 as their (q, e_row) pairs (spec §3.2).
        if self.weights.tensors.contains_key(EMBED) {
            let emb = &self.tf(EMBED);
            return tokens
                .iter()
                .map(|&token| {
                    assert!(token < emb.rows, "token id {token} out of vocab");
                    let h0 = Af1 {
                        vals: emb.q[token * emb.cols..(token + 1) * emb.cols].iter().map(|&v| v as i32).collect(),
                        e: emb.e_rows[token],
                    };
                    Self::af1_to_p(&h0, sites)
                })
                .collect();
        }
        tokens
            .iter()
            .map(|&token| {
                let (vals, e) = self.embed_row_held(token);
                Self::af1_to_p(&Af1 { vals, e }, sites)
            })
            .collect()
    }

    /// Token `token`'s embedding row, for a referee that holds only rows (`WeightStore::embed_rows`): its
    /// values and its grid exponent, with [`Self::tf`]'s two weight hooks applied when they target that row. A row the
    /// model does not hold is a missing tensor (the referee's rule checks it holds the row first).
    fn embed_row_held(&self, token: usize) -> (Vec<i32>, i32) {
        const EMBED: &str = kanonic_load::weights::EMBED_TOKENS;
        let rows = self.weights.embed_rows.as_ref().unwrap_or_else(|| panic!("missing tensor `{EMBED}`"));
        assert!(token < rows.vocab, "token id {token} out of vocab");
        let (q, e) = rows.rows.get(&token).unwrap_or_else(|| panic!("missing row {token} of `{EMBED}`"));
        let mut q = q.clone();
        if let Some(f) = self.fault.borrow().as_ref().filter(|f| f.tensor == EMBED && f.row == token) {
            assert!(f.col < rows.cols, "fault site out of range");
            let before = q[f.col];
            q[f.col] = q[f.col].saturating_add(f.delta);
            self.note_fault(q[f.col] != before);
        }
        if let Some(f) = self.weight_row_fault.borrow().as_ref().filter(|f| f.tensor == EMBED && f.row == token) {
            let mut moved = false;
            for &(c, d) in &f.cols {
                assert!(c < rows.cols, "row fault site out of range");
                let before = q[c];
                q[c] = q[c].saturating_add(d);
                moved |= q[c] != before;
            }
            self.note_fault(moved);
        }
        (q.iter().map(|&v| v as i32).collect(), *e)
    }

    /// The output head for a CHUNK: per token the output mix, the sampler boundary and the final norm; then ONE
    /// batched `lm_head` product over the chunk (through [`Self::dots_bf16_many`], which declines to the per-token
    /// path when a fault is armed, when the backend has no batch kernel, or for a single token). `pos0` is the first
    /// position; token t records `pos0 + t`. The logits are identical to [`Self::head_one`]'s, token for token.
    pub fn head_chunk(&self, ps: &[Vec<i64>], b_lists: &[Vec<Vec<i64>>], pos0: u64, sites: &mut Sites) -> Vec<Vec<i64>> {
        let n = ps.len();
        let mut xs: Vec<Af1> = Vec::with_capacity(n);
        for t in 0..n {
            let hf = self.mix(&ps[t], &b_lists[t], "model.output_attn_res_combined", sites);
            self.tr_bnd(&format!("t{t}.B9_sampler_pos"), &[(pos0 + t as u64) as i64], 0);
            let hn = rmsnorm(&hf, P_GRID, &self.tf("model.norm.weight"), "rms_out_final", sites);
            xs.push(Af1 { vals: hn, e: RMS_OUT_GRID });
        }
        let mut out = Vec::with_capacity(n);
        for raw in self.dots_bf16_many("lm_head.weight", &xs) {
            let logits = raw.to_fixed(-6);
            sites.observe_amax_int("logits_q96", logits.iter().map(|l| l.abs()).max().unwrap(), -6);
            out.push(logits);
        }
        out
    }

    /// The output head for ONE position after the last layer: the output AttnRes mix, the final
    /// RMSNorm, `lm_head`, Q9.6 logits. Extracted VERBATIM from [`Model::step_chunk`], which
    /// calls it; `pos` is the position the sampler boundary records.
    pub fn head_one(&self, t: usize, pos: u64, p: &[i64], b_list: &[Vec<i64>], sites: &mut Sites) -> Vec<i64> {
        let hf = self.mix(p, b_list, "model.output_attn_res_combined", sites);
        // B9: the position counter (spec §8.1) — the position counter. Integral and on
        // its own grid (0: it is a count, not a fixed-point value), so the
        // typed channel carries it exactly like every other boundary.
        self.tr_bnd(&format!("t{t}.B9_sampler_pos"), &[pos as i64], 0);
        let hn = rmsnorm(
            &hf,
            P_GRID,
            &self.tf("model.norm.weight"),
            "rms_out_final",
            sites,
        );
        let logits = self
            .dots_bf16(
                "lm_head.weight",
                &Af1 {
                    vals: hn,
                    e: RMS_OUT_GRID,
                },
            )
            .to_fixed(-6);
        sites.observe_amax_int(
            "logits_q96",
            logits.iter().map(|l| l.abs()).max().unwrap(),
            -6,
        );
        logits
    }
}

/// Greedy argmax with lower-index
/// tie-break (spec §7 greedy rule).
/// The `k_pass`/`v` STORE of one cached position from its `kv_b` dots (KF19 on the base grid,
/// each element re-encoded from its exact dot). Called by the model's `derive_kv`.
/// Returns `(k_pass [h_n·dn], v [h_n·dvh])`; saturations add to `sat` (the forbidden `mla_cache_sat`).
fn mla_kv_store(kv: &crate::ops::RawRows, h_n: usize, dn: usize, dvh: usize, sat: &mut u64) -> (Vec<i32>, Vec<i32>) {
    let mut k_pass = vec![0i32; h_n * dn];
    let mut v_row = vec![0i32; h_n * dvh];
    for h in 0..h_n {
        let base = h * (dn + dvh);
        for d in 0..dn {
            k_pass[h * dn + d] =
                crate::ops::kf19_encode_i128(kv.dots[base + d] as i128, kv.grids[base + d], MLA_KPASS_GRID, sat);
        }
        for d in 0..dvh {
            v_row[h * dvh + d] =
                crate::ops::kf19_encode_i128(kv.dots[base + dn + d] as i128, kv.grids[base + dn + d], MLA_V_GRID, sat);
        }
    }
    (k_pass, v_row)
}

pub fn argmax(logits: &[i64]) -> usize {
    let mut best = 0usize;
    for (i, &l) in logits.iter().enumerate() {
        if l > logits[best] {
            best = i;
        }
    }
    best
}

fn get_int16<'a>(w: &'a WeightStore, name: &str) -> Result<&'a Int16Tensor, String> {
    match w.tensors.get(name) {
        Some(Operand::Int16(t)) => Ok(t),
        Some(_) => Err(format!("tensor `{name}` is not int16-mapped")),
        None => Err(format!("missing tensor `{name}`")),
    }
}



/// **The seeded AF1 fault's store, one rule:** `out` is the honest store of `raw`; a nonzero `e_shift` re-encodes every
/// row onto the shifted exponent's base from its OWN grid, then the targeted `delta` perturbs one value. Kept out of
/// [`Model`] so its fixed point is testable without a checkpoint.
fn af1_fault_store(raw: &crate::ops::RawRows, out: &mut Af1, f: &Af1Fault) {
    if f.e_shift != 0 && raw.dots.iter().any(|&d| d != 0) {
        // `out.e` is the BASE; the forged AF1 EXPONENT is base + offset + shift, and the store re-encodes floating-base
        // KF19 at that exponent's base (its saturations not counted: a fault). The forged exponent is computed in a
        // widened type before the clamp.
        let e = (i64::from(out.e) + i64::from(crate::ops::AF1_BASE_OFFSET) + i64::from(f.e_shift))
            .clamp(i64::from(crate::ops::AF1_E_MIN), i64::from(crate::ops::AF1_E_MAX)) as i32;
        let b = e - crate::ops::AF1_BASE_OFFSET;
        let mut fault_sat = 0u64;
        out.vals = raw
            .dots
            .iter()
            .zip(&raw.grids)
            .map(|(&d, &g)| {
                if d == 0 {
                    return 0;
                }
                // Each dot is encoded from its OWN grid onto the forged base, as the honest store does. The fault's raw
                // rows are not the AF1 stores' operands: §11 admits a spread wider than [−47, 17], and aligning them to a
                // common g_min (with an assert) broke a valid seeded fault.
                crate::ops::kf19_encode_i128(d as i128, g, b, &mut fault_sat)
            })
            .collect();
        out.e = b;
    }
    out.vals[f.index] = crate::ops::kf19_perturb(out.vals[f.index], f.delta); // in KF19 terms
}

#[cfg(test)]
mod af1_fault_tests {
    use super::af1_fault_store;
    use crate::model::Af1Fault;
    use crate::ops::{RawRows, AF1_BASE_OFFSET};
    use crate::sites::Sites;

    /// **The AF1 hook re-encodes each dot from its own grid, and the forged base is the shifted
    /// store's.** Dots [1, 1] on grids [0, 80] give the honest base 17; an exponent shift of −1 gives base 16 and rows
    /// [0, 4194176] (the second saturates at the KF19 rail, as the honest store does). A narrow-grid nonzero delta keeps
    /// the hook's previous behavior: one honest value perturbed.
    #[test]
    fn the_af1_fault_encodes_each_dot_from_its_own_grid() {
        let mut sites = Sites::new();
        let raw = RawRows { dots: vec![1, 1], grids: vec![0, 80] };
        let honest = raw.to_af1(&mut sites);
        assert_eq!(honest.e, 17, "the honest base (AF1_E_MAX − AF1_BASE_OFFSET)");
        let mut forged = honest.clone();
        af1_fault_store(&raw, &mut forged, &Af1Fault { tensor: "t".into(), index: 0, delta: 0, e_shift: -1 });
        assert_eq!(forged.e, 16, "the forged base");
        assert_eq!(forged.vals, vec![0, 4_194_176], "each dot from its own grid (the second at the KF19 rail)");
        assert_eq!(16 + AF1_BASE_OFFSET, 23, "the forged EXPONENT is 23, inside AF1_E_MAX");
        let raw = RawRows { dots: vec![5, 6], grids: vec![0, 0] };
        let honest = raw.to_af1(&mut sites);
        let mut forged = honest.clone();
        af1_fault_store(&raw, &mut forged, &Af1Fault { tensor: "t".into(), index: 0, delta: 1, e_shift: 0 });
        let mut expect = honest.clone();
        expect.vals[0] = crate::ops::kf19_perturb(expect.vals[0], 1);
        assert_eq!(forged.e, expect.e, "no shift: the honest base stays");
        assert_eq!(forged.vals, expect.vals, "a narrow-grid delta perturbs only its target");
    }
}
