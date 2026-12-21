//! The machine's matmuls on a device: an implementation of
//! [`kanonic_machine::model::MatmulBackend`].
//!
//! Each weight tensor is uploaded once, under its checkpoint name, and stays resident: dense `i16` rows for K1, an
//! expert's packed bytes for K3PDA (or its doubled codes for K3A), with its scale exponents. Per call, the activation goes
//! into grow-only scratch buffers, one kernel runs over every row, and the dots (and an expert's accumulator grids)
//! come back. A dense row's grid is `e_row + x.e`, as `matmul_bf16` computes it.
//!
//! The backend is written against [`Device`], with two implementations:
//! - [`CudaDevice`], the GPU through our own driver FFI and the PTX of `c/k3q_kernels.cu`;
//! - [`HostDevice`], buffers in host memory and each kernel's result computed on the CPU by the machine's own row
//!   functions. It exists to test this file's bookkeeping (residency, buffer sizes, the packed-or-doubled choice, the
//!   grids) on real layers without a GPU; the kernels themselves are checked on the vectors (`kanonic-gpu-check`).
//!
//! A device error panics: a backend that fell back to the CPU on an error would report a GPU run that did not happen.
//! It declines (`None`) only a shape the kernels do not take (an expert row of more than 512 blocks).
//!
//! The expert products are served inside the steps that hold them (the whole layer, its chunk, the MoE middle), never
//! one product a call: with those steps declined (`--gpu-off mid`, a seeded weight), the model computes the products
//! on the CPU. A slice of a buffer is `b + byte offset` on both devices.
//!
//! Spans (`--section-times 1`, `kanonic_machine::timing::switch_on`): `gpu.upload` (first-touch weight uploads), `gpu.write`, `gpu.kernel` (launches and a
//! synchronize) and `gpu.read`.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::rc::Rc;
use kanonic_load::weights::{Int16Tensor, Mxfp4Tensor};
use kanonic_machine::lut::Luts;
use kanonic_machine::model::{DsaArgs, LayerChunkArgs, LayerDeviceArgs, MatmulBackend, MlaAppendArgs, MlaAttnArgs, MlaBack, MlaBackArgs, MlaFront,
                              MlaFrontArgs};
use kanonic_machine::ops::{af1_store_i64, af1_to_mxfp8, af1_to_q69, conv4_silu, conv4_silu_exact, kda_alpha, kda_beta, kda_head_step,
                           kda_z9, kf19_scale_q115, l2norm_q015_exact, mix_entries, moe_aggregate, moe_combine, rmsnorm, rmsnorm_af1,
                           router_score, router_select, router_weights, sig_gate_q115, situ_glu, Af1, Dots, Mxfp8Vec, RawRows,
                           CONV_SILU_GRID, RMS_EPS_DEN, RMS_EPS_E_MIN, RMS_OUT_GRID, SK_RSHR, V_TO_SK_ALIGN};
use kanonic_machine::state::{KdaLayerState, MLA_CACHE_GRID, MLA_KPASS_GRID, MLA_V_GRID};
use kanonic_machine::sites::Sites;

use crate::cuda::{arg, Cuda};

/// `K3Q_THREADS` and `K3Q_MAX_BLOCKS` in the kernels.
const THREADS: u32 = 256;
const K3_MAX_BLOCKS: usize = 512;
/// The widest row K3PDA takes, in blocks of 32 (its planes are staged a block a lane).
const DP4A_MAX_BLOCKS: usize = 256;

/// A device buffer: a device address for CUDA; for the host device, its index · 2^40 + a byte offset. On both, a slice
/// starting `k` bytes into a buffer is `b + k`.
pub(crate) type Buf = u64;

/// One K3PDA product of a K3PDAM launch: the arguments of one [`Device::k3pda`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct K3pdaItem {
    pub codes: Buf,
    pub w_se: Buf,
    pub planes: Buf,
    pub x_se: Buf,
    pub rows: usize,
    pub cols: usize,
    pub dots: Buf,
    pub e_acc: Buf,
}

impl K3pdaItem {
    /// The kernel's table for `items` (`struct k3q_k3pda_item` in `k3q_kernels.cu`, its layout asserted there: 64 bytes
    /// an item, the six pointers at 0, 8, ..., 40, then rows at 48, cols at 52, the item's first block at 56 and a zero
    /// pad), its items' blocks at `rows_per_block` rows a block, and the launch's block count.
    pub fn table(items: &[K3pdaItem], rows_per_block: usize) -> (Vec<u8>, u32) {
        let mut t = Vec::with_capacity(64 * items.len());
        let mut block0 = 0usize;
        for it in items {
            for p in [it.codes, it.w_se, it.planes, it.x_se, it.dots, it.e_acc] {
                t.extend_from_slice(&p.to_le_bytes());
            }
            for v in [it.rows, it.cols, block0, 0] {
                t.extend_from_slice(&i32::try_from(v).expect("a K3PDAM item's integer fits an i32").to_le_bytes());
            }
            block0 += it.rows.div_ceil(rows_per_block);
        }
        (t, u32::try_from(block0).expect("a K3PDAM grid fits a u32"))
    }
}

const HOST_SHIFT: u32 = 40;

/// K5's and K5D's block (`K3Q_K5_THREADS`, the kernels' `__launch_bounds__`): 16 warps a vector.
pub const K5_THREADS: u32 = 512;

fn host_split(b: Buf) -> (usize, usize) {
    ((b >> HOST_SHIFT) as usize, (b & ((1u64 << HOST_SHIFT) - 1)) as usize)
}

fn span(name: &'static str) -> kanonic_machine::timing::Span {
    kanonic_machine::timing::span(name)
}

/// The batched dense kernels: K1 over several activations in one launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dense {
    /// K1's shape with an accumulator a token, the weights read once a launch: 2..=[`K1M_MAX`] activations a launch.
    K1M,
    /// 32 rows x 32 tokens a block, staged in shared memory.
    K1C,
}

/// The most activations one K1M launch takes (`K3Q_K1M_MAX` in the kernels).
pub(crate) const K1M_MAX: usize = 16;

/// The most activations one call takes on K1M (in launches of at most [`K1M_MAX`]); K1C from the next.
const K1M_UP_TO: usize = 63;

/// Which batched dense kernel a chunk of `t` activations takes, and the most activations one call covers. `None` means
/// the per-token K1 (one activation). Measured on an H100 NVL, a KDA layer's dense products weighted by their count, two
/// runs each: K1M fastest from 2 to 48 activations in both runs, K1C at 96 and 128 in both, the two split at 64 (one
/// run each); 49 to 63 not measured.
pub(crate) fn dense_batch(t: usize) -> Option<(Dense, usize)> {
    if t < 2 {
        None
    } else if t <= K1M_UP_TO {
        Some((Dense::K1M, K1M_UP_TO))
    } else {
        Some((Dense::K1C, 128))
    }
}

/// K1M's launches over `t` activations, `(first activation, count)`: pieces of [`K1M_MAX`] from the first, the last
/// piece the rest. A last piece of ONE activation is K1's (K1M takes two or more).
pub(crate) fn k1m_pieces(t: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..t).step_by(K1M_MAX).map(move |b| (b, (t - b).min(K1M_MAX)))
}

/// A per-vector argument of a batched kernel: vector v's at `base + v·stride` (bytes). A chunk's rows,
/// bases and observation words sit at uniform strides, so a batched launch needs no table of addresses.
#[derive(Clone, Copy, Debug)]
pub struct Strided {
    pub base: Buf,
    pub stride: usize,
}

impl Strided {
    pub fn of(base: Buf, stride: usize) -> Strided {
        Strided { base, stride }
    }
    /// Vector `v`'s address.
    pub fn locate(&self, v: usize) -> Buf {
        self.base + (v * self.stride) as Buf
    }
    /// A written argument's vectors do not overlap: `bytes` a vector, `vecs` of them (a device that computes on the host
    /// runs the vectors one after another, where an overlap agrees; on a card they run at once).
    pub fn assert_apart(&self, what: &str, bytes: usize, vecs: usize) {
        assert!(vecs <= 1 || self.stride >= bytes, "GPU backend: a batched kernel's `{what}` vectors are {} bytes apart and each writes {bytes}", self.stride);
    }
}

/// What the backend needs from a device.
pub trait Device {
    fn name(&self) -> String;
    /// Make this device's context the thread's current one, for a library that uses the CURRENT context (cuBLAS).
    /// A no-op by default (the host device has none); the device's own driver calls bind themselves.
    fn bind(&self) {}
    fn alloc(&self, bytes: usize) -> Buf;
    fn free(&self, b: Buf);
    fn write(&self, b: Buf, data: &[u8]);
    fn read(&self, b: Buf, bytes: usize) -> Vec<u8>;
    /// Copy `bytes` from `src` to `dst` on the device, after every launch before it: the layout glue of a chunked
    /// step, which moves values and computes none.
    fn copy(&self, dst: Buf, src: Buf, bytes: usize);
    /// Copy `bytes` from `src` on `from` (another device of this kind) to `dst` here, after the launches before it on
    /// both: the exchange between the cards of a sharded backend. This default goes through the host, a read there and a
    /// write here (the host devices' copy). A card copies peer to peer.
    fn copy_from(&self, dst: Buf, from: &Self, src: Buf, bytes: usize)
    where
        Self: Sized,
    {
        let v = from.read(src, bytes);
        self.write(dst, &v);
    }
    /// `rows` copies of `width` bytes from `from` (its row i at `src + i·spitch`) to here (row i at `dst + i·dpitch`).
    /// This default copies row by row ([`Device::copy_from`]); a card in one driver call.
    #[allow(clippy::too_many_arguments)]
    fn copy2d_from(&self, dst: Buf, dpitch: usize, from: &Self, src: Buf, spitch: usize, width: usize, rows: usize)
    where
        Self: Sized,
    {
        for i in 0..rows {
            self.copy_from(dst + (i * dpitch) as Buf, from, src + (i * spitch) as Buf, width);
        }
    }
    /// Let this device address `peer`'s memory directly, when it can (a card's peer access; once a pair). `false` changes
    /// nothing but the copies' speed: [`Device::copy_from`] is correct either way.
    fn enable_peer(&self, _peer: &Self) -> bool
    where
        Self: Sized,
    {
        false
    }
    /// `rows` copies of `width` bytes, row i from `src + i·spitch` to `dst + i·dpitch`, after every launch before it: a
    /// chunk's per-token layout glue in one call. A device without a 2-D copy (this default) copies row by row.
    fn copy2d(&self, dst: Buf, dpitch: usize, src: Buf, spitch: usize, width: usize, rows: usize) {
        for i in 0..rows {
            self.copy(dst + (i * dpitch) as Buf, src + (i * spitch) as Buf, width);
        }
    }
    /// K1: `dots[r] = Σ q[r][j] · x[j]` for `rows` rows of `cols` (q `i16`, x `i32`, dots `i64`).
    fn k1(&self, q: Buf, x: Buf, rows: usize, cols: usize, dots: Buf);
    /// Whether this device has the FP64 tensor-core route (a real GPU with cuBLAS).
    fn has_fp64(&self) -> bool {
        false
    }
    /// `out[i] = (double) in[i]`, i16 to f64.
    fn i16_to_f64(&self, _in: Buf, _out: Buf, _n: usize) {
        unreachable!("this device has no FP64 conversion")
    }
    /// The activations (i32, token-major `[t][c]`) to cublas' COLUMN-major T x cols operand (`(t,c)` at `t + c*T`).
    fn i32_to_f64_cm(&self, _in: Buf, _out: Buf, _t: usize, _cols: usize) {
        unreachable!("this device has no FP64 conversion")
    }
    /// The route's output (`c`, `t × m` doubles, column major) into `dots` (`[t][rows]` i64) at rows `r0..r0 + m`:
    /// `dots[k·rows + r0 + r] = c[k + r·t]`, each an exact integer (the route's bound).
    fn f64_cm_to_dots(&self, _c: Buf, _t: usize, _m: usize, _dots: Buf, _rows: usize, _r0: usize) {
        unreachable!("this device has no FP64 conversion")
    }
    /// K1 over `t` activations in one launch or more (`x` is `[t][cols]`, `dots` is `[t][rows]`): each dot exactly
    /// `k1`'s. `None` when the device has no batch kernel (the caller then runs `k1` a token at a time).
    fn k1_many(&self, _q: Buf, _x: Buf, _rows: usize, _cols: usize, _t: usize, _dots: Buf) -> Option<()> {
        None
    }
    /// K3A: one MXFP4 row dot per row over DOUBLED codes (one byte a value), `dots` `i64` and `e_acc` `i32`, and
    /// `ops::mxfp4_align`'s two Sites of every row folded into two words: the largest spread (u32 at `spread`, by max)
    /// and the clamp hits (u64 at `hits`, by sum), zeroed by the caller.
    #[allow(clippy::too_many_arguments)]
    fn k3a(&self, codes: Buf, w_se: Buf, ahat: Buf, x_se: Buf, rows: usize, cols: usize, dots: Buf, e_acc: Buf, spread: Buf, hits: Buf);
    /// K18: the MLA attention core of h_n heads over the set `att` (t i32 positions) of a cache of `p`
    /// positions on the device (k_pass `[p][h_n·dn]`, k_rot `[p][dr]`, v `[p][h_n·dvh]`, i32), q (`h_n·(dn + dr)` i32 on
    /// grid `q_e`), the gate (`h_n·dvh` u16), the exp table: the gated values (i32) at `gated` and 4 u64 a head at `obs`
    /// (logit |max|, clamps, saturations, error; zeroed by the caller).
    #[allow(clippy::too_many_arguments)]
    fn k18(&self, q: Buf, q_e: i32, att: Buf, t: usize, kp: Buf, kr: Buf, v: Buf, gate: Buf, dims: (usize, usize, usize, usize), p: usize,
           scale: i64, exp_t: Buf, gated: Buf, obs: Buf, luts: &Luts);
    /// K19: the DSA scores of `n` cached positions (keys `[n][d]` i32 on the device) for one token's q
    /// (`heads·d` i32) and w (`heads` i32): n i64 at `scores`, and at `err` (one u64, zeroed by the caller) how many
    /// positions hit the bound the machine asserts.
    #[allow(clippy::too_many_arguments)]
    fn k19(&self, q: Buf, w: Buf, keys: Buf, n: usize, heads: usize, d: usize, scores: Buf, err: Buf);
    /// `vecs` activations of `n` mantissas (i32) as their three balanced byte planes (k3q_planes' layout:
    /// vector v's plane p word q at `out` + 4·(v·3·(n/4) + p·(n/4) + q)).
    fn planes(&self, ahat: Buf, n: usize, vecs: usize, out: Buf);
    /// K3PDA: K3A over PACKED codes with the activation as ONE vector's planes (`planes`, k3q_planes'
    /// layout), `cols` at most 32 · 256. The alignment words as K3A's.
    #[allow(clippy::too_many_arguments)]
    fn k3pda(&self, codes: Buf, w_se: Buf, planes: Buf, x_se: Buf, rows: usize, cols: usize, dots: Buf, e_acc: Buf, spread: Buf,
             hits: Buf);
    /// K3PDAM: every item's [`Self::k3pda`], the alignment words folded into one `spread` / `hits`
    /// pair. By default one `k3pda` an item (the host device); a card launches them all at once.
    fn k3pda_many(&self, items: &[K3pdaItem], spread: Buf, hits: Buf) {
        for it in items {
            self.k3pda(it.codes, it.w_se, it.planes, it.x_se, it.rows, it.cols, it.dots, it.e_acc, spread, hits);
        }
    }
    /// Wait for every launched kernel (the host device's kernels are done when they return).
    fn sync(&self) {}
    /// K3PDAS: one batch of an expert chain's products with its items taken from the router's selection ON THE DEVICE
    /// (`sel`, `k` slots) and `table`, the layer's resident experts: for each of `n_experts` and each of w1, w3, w2, at
    /// 3·(3e + m), the codes' buffer, the scale exponents' buffer and the form (nonzero: packed, K3PDA on the
    /// activation's planes; zero: doubled codes, K3A on its values), u64 each.
    /// - `which` 0: w1 and w3 of every slot over the latent (`planes`, `ahat`, `xse`), into `dots[0]` / `eacc[0]` (w1)
    ///   and `dots[1]` / `eacc[1]` (w3) at slot·opitch (`opitch` = `rows` for whole matrices; a sharded card's slices
    ///   written into the home card's vectors use the whole matrix's rows).
    /// - `which` 1: w2 of every slot over its own activation (planes at slot·3·(cols/4) words, values at slot·cols,
    ///   scales at slot·(cols/32)), into `dots[0]` / `eacc[0]`.
    /// An id out of range sets `errs` (an i32 flag) and its products are not run. This default reads `sel` and the table
    /// back and runs K3PDA or K3A item by item (the host device's bookkeeping).
    #[allow(clippy::too_many_arguments)]
    fn k3pda_sel(&self, table: Buf, sel: Buf, k: usize, n_experts: usize, which: usize, rows: usize, cols: usize, opitch: usize,
                 planes: Buf, ahat: Buf, xse: Buf, dots: [Buf; 2], eacc: [Buf; 2], spread: Buf, hits: Buf, errs: Buf) {
        let s: Vec<i32> = vec_of(&self.read(sel, 4 * k));
        let t: Vec<u64> = vec_of(&self.read(table, 8 * 3 * 3 * n_experts));
        for (slot, &e) in s.iter().enumerate() {
            if e < 0 || e as usize >= n_experts {
                self.write(errs, &1i32.to_le_bytes());
                continue;
            }
            let mats: &[usize] = if which == 0 { &[0, 1] } else { &[2] };
            for &m in mats {
                let te = 3 * (3 * e as usize + m);
                let (pl, ah, xs) = if which == 0 {
                    (planes, ahat, xse)
                } else {
                    (planes + (4 * 3 * (cols / 4) * slot) as Buf, ahat + (4 * cols * slot) as Buf, xse + (2 * (cols / 32) * slot) as Buf)
                };
                let o = usize::from(m == 1);
                let (d, ea) = (dots[o] + (8 * slot * opitch) as Buf, eacc[o] + (4 * slot * opitch) as Buf);
                if t[te + 2] != 0 {
                    self.k3pda(t[te], t[te + 1], pl, xs, rows, cols, d, ea, spread, hits);
                } else {
                    self.k3a(t[te], t[te + 1], ah, xs, rows, cols, d, ea, spread, hits);
                }
            }
        }
    }
    /// K22: the MLA cache's fixed-base KF19 stores of `h_n` heads of `dn + dvh` dots (head-major: i64 at `dots`, their
    /// grids i32 at `grids`): the first `dn` of a head onto `base_k` into `out_k` (h_n·dn i32; and into `out_wide` as i64
    /// when it is not 0), the rest onto `base_v` into `out_v` (h_n·dvh i32), over `blocks` blocks. A GPU leaves its
    /// observations in the four u64 at `words` (zeroed by the caller; [`kv_obs_to_sites`]) and returns `None`. This
    /// default runs the machine's own store (`Model::store_kv`, the append's) and returns its Sites.
    #[allow(clippy::too_many_arguments)]
    fn kv_store(&self, dots: Buf, grids: Buf, h_n: usize, dn: usize, dvh: usize, base_k: i32, base_v: i32, out_k: Buf, out_v: Buf,
                out_wide: Buf, blocks: usize, words: Buf) -> Option<Sites> {
        let _ = (blocks, words);
        assert_eq!((base_k, base_v), (MLA_KPASS_GRID, MLA_V_GRID), "the host device stores on the machine's bases");
        let n = h_n * (dn + dvh);
        let kv = RawRows { dots: vec_of(&self.read(dots, 8 * n)), grids: vec_of(&self.read(grids, 4 * n)) };
        let mut sites = Sites::new();
        let (k, v) = kanonic_machine::model::Model::store_kv(&kv, h_n, dn, dvh, &mut sites, true);
        self.write(out_k, bytes_of(&k));
        self.write(out_v, bytes_of(&v));
        if out_wide != 0 {
            let w: Vec<i64> = k.iter().map(|&x| x as i64).collect();
            self.write(out_wide, bytes_of(&w));
        }
        Some(sites)
    }
    /// K23: the MLA gate (`ops::sig_gate_q115`) of `n` AF1 values (at `vals`, their base at `base`, `e` on the host)
    /// into `out` (n u16) over `blocks` blocks, through the sigmoid LUT at `sig_t` (`tables4`'s first). A GPU leaves
    /// three words at `words` (zeroed by the caller; [`gate_obs_to_sites`]) and returns `None`. This default runs the
    /// machine's own gate and returns its Sites.
    #[allow(clippy::too_many_arguments)]
    fn sig_gate(&self, vals: Buf, base: Buf, e: i32, n: usize, sig_t: Buf, out: Buf, blocks: usize, words: Buf, luts: &Luts) -> Option<Sites> {
        let _ = (base, sig_t, blocks, words);
        let x = Af1 { vals: vec_of(&self.read(vals, 4 * n)), e };
        let mut sites = Sites::new();
        let g = kanonic_machine::ops::sig_gate_q115(&x, luts, &mut sites);
        self.write(out, bytes_of(&g));
        Some(sites)
    }
    /// K22 as the cache row's stores (`Model::store_cache_row`): ONE head of `kv_lora` + `dr` dots (`dots`, `grids`)
    /// onto the cache grid, c_kv into `out_c` (and into `out_wide` as i64, its norm's input), k_rot into `out_rot`, over
    /// `blocks` blocks. A GPU leaves K22's four words at `words` ([`cache_row_obs_to_sites`]) and returns `None`. This
    /// default runs the machine's own store and returns its Sites.
    #[allow(clippy::too_many_arguments)]
    fn cache_row_store(&self, dots: Buf, grids: Buf, kv_lora: usize, dr: usize, out_c: Buf, out_wide: Buf, out_rot: Buf, blocks: usize,
                       words: Buf) -> Option<Sites> {
        let _ = (blocks, words);
        let n = kv_lora + dr;
        let kv = RawRows { dots: vec_of(&self.read(dots, 8 * n)), grids: vec_of(&self.read(grids, 4 * n)) };
        let mut sites = Sites::new();
        let (c, r) = kanonic_machine::model::Model::store_cache_row(&kv, kv_lora, dr, &mut sites);
        self.write(out_c, bytes_of(&c));
        let wide: Vec<i64> = c.iter().map(|&x| x as i64).collect();
        self.write(out_wide, bytes_of(&wide));
        self.write(out_rot, bytes_of(&r));
        Some(sites)
    }
    /// K24: BLAKE3 of `leaves` messages, message m the prefix (`prefix` on the device, `prefix_host` its bytes) and then
    /// `elems` int32 values LE at `data` + m·stride (elements), each digest's 32 bytes at `out` + 32m, a block a message.
    /// This default reads the values back and hashes prefix ‖ bytes with the blake3 crate (for `TREE_LEAF` that is the
    /// tree's `value_leaf`).
    #[allow(clippy::too_many_arguments)]
    fn blake3_leaves(&self, prefix: Buf, prefix_host: &[u8], data: Buf, stride: usize, elems: usize, leaves: usize, out: Buf) {
        let _ = prefix;
        for m in 0..leaves {
            let bytes = self.read(data + (4 * stride * m) as Buf, 4 * elems);
            let mut h = blake3::Hasher::new();
            h.update(prefix_host);
            h.update(&bytes);
            self.write(out + (32 * m) as Buf, h.finalize().as_bytes());
        }
    }
    /// The per-kernel device timer, when the device has one and it is on (`--kernel-times 1`).
    fn ktimer(&self) -> Option<Rc<crate::cuda::KTimer>> {
        None
    }
    /// Store AF1 through K2F / K2FB (ONE launch a store) when `on`, through K2M / K2MB (three) otherwise: the card's
    /// A/B (`--gpu-off k2f`). Both give the machine's bytes; the qualification checks both at open. A device that
    /// computes on the host (this default) has one store.
    fn set_fused_store(&self, _on: bool) {}
    /// Route through K13F (ONE launch, the ranking in two stages) when `on`, through `grids_from_base` and K13M's three
    /// launches otherwise (`--gpu-off k13f`). A device that computes on the host (this default) has one router.
    fn set_fused_router(&self, _on: bool) {}
    /// Run the KDA recurrence as K6P (several threads a state column) when `on`, as K6 (a thread a column) otherwise
    /// (`--gpu-off k6p`): the card's A/B. Both give the machine's bytes; the qualification checks both at open. A device
    /// that computes on the host (this default) has one recurrence.
    fn set_k6p(&self, _on: bool) {}
    /// K5: `experts` MoE middles, expert k's batch-1 rows at `gd`/`gg` and `ud`/`ug` + k·n, its MXFP8
    /// activation written to `ahat` + k·n and `se` + k·n/32. A device that computes on the host returns the Sites the
    /// conversions recorded; a GPU launches without waiting, returns `None`, and leaves `k3q_mid_stats` per expert in
    /// `stats` and an error flag per expert in `errs` (read after the next `sync`).
    #[allow(clippy::too_many_arguments)]
    fn moe_middle(&self, gd: Buf, gg: Buf, ud: Buf, ug: Buf, n: usize, experts: usize, luts: &Luts, tables: [Buf; 3],
                  work: &MidWork, ahat: Buf, se: Buf) -> Option<Sites>;
    /// K6: `heads` KDA head steps, the state at `st` (heads × dk × dv int32) updated IN PLACE; inputs α
    /// (u16, heads × dk), β (u16, heads), k, q (i16, heads × dk), v (i32, heads × dv); outputs o (i64, heads × dv),
    /// each head's amax (i64) and saturation count (u64). The shifts are the machine's derived constants.
    #[allow(clippy::too_many_arguments)]
    fn k6(&self, st: Buf, dk: usize, dv: usize, heads: usize, alpha: Buf, beta: Buf, k: Buf, q: Buf, v: Buf, o: Buf,
          amax: Buf, sat: Buf);
    /// K2B: `vecs` vectors of `n` raw rows (dots i64 at `dots`, grids i32 at `grids`, vector k at k·n)
    /// STORED AS AF1, each `RawRows::to_af1`: the values (i32) at `out` + k·n and the bases (i32) at `obs.base`. A
    /// device that computes on the host returns the Sites the stores recorded; a GPU launches without waiting, returns
    /// `None`, and leaves per vector the saturations, the store's observation and an error flag in `obs` (read after
    /// the next `sync`; `obs.sat` and `obs.errs` are zeroed by the caller).
    fn to_af1_batch(&self, dots: Buf, grids: Buf, n: usize, vecs: usize, out: Buf, obs: &Af1Obs) -> Option<Sites>;
    /// K8: `heads` KDA head norms and gates on the head outputs at `o` (i64, heads × dv, grid `e`): the
    /// normed values (i32) at `on` and the gated values (i32) at `gated`, the weight (per-tensor i16, grid `e_w`) at `w`,
    /// the gate (i64 Q1.15, heads × dv) at `gate`. A device that computes on the host returns the Sites the norms
    /// recorded (at `site`) and the gate's saturations; a GPU launches without waiting, returns `None`, and leaves 8 u64
    /// of observations per head at `obs` and an error flag per head at `errs` (`errs` zeroed by the caller).
    /// K5D: `vecs` DENSE middles (as K5, stopping at the activation's AF1 store): the AF1 values at `aa`
    /// (+ k·n), the bases (i32) at `abase`. A device that computes on the host returns the Sites; a GPU launches without
    /// waiting, returns `None`, and leaves `k3q_mid_stats` and an error flag per vector in `work`.
    #[allow(clippy::too_many_arguments)]
    fn k5d(&self, gd: Buf, gg: Buf, ud: Buf, ug: Buf, n: usize, vecs: usize, luts: &Luts, tables: [Buf; 3], work: &MidWork,
           aa: Buf, abase: Buf) -> Option<Sites>;
    /// `out[r] = e_rows[r] + *base` for n rows (i32), on the device: the down product's row grids from the
    /// activation's base, so the chain does not stop for the host.
    fn grids_from_base(&self, e_rows: Buf, base: Buf, n: usize, out: Buf);
    /// KGRB: the grids for `vecs` vectors in ONE launch, vector v's base and output at [`Strided::locate`],
    /// the row exponents every vector's. A device without it (this default) writes them a vector at a time.
    fn grids_from_base_b(&self, e_rows: Buf, base: Strided, n: usize, vecs: usize, out: Strided) {
        for v in 0..vecs {
            self.grids_from_base(e_rows, base.locate(v), n, out.locate(v));
        }
    }
    /// K2M: ONE vector's `to_af1` over `g` blocks (three launches), the values at `out`, the base and the
    /// store's observation in `obs` (its `sat` and `errs` zeroed by the caller), partials in `parts`. A device that
    /// computes on the host returns the Sites; a GPU returns `None`.
    #[allow(clippy::too_many_arguments)]
    fn k2m(&self, dots: Buf, grids: Buf, n: usize, g: usize, parts: &K2mParts, out: Buf, obs: &Af1Obs) -> Option<Sites>;
    /// K2M with each row's grid `e_rows[r] + *gbase` (a product's row exponents and its input's base on the device).
    /// `grids` is n i32 of scratch. This default writes the grids there (`grids_from_base`), then stores through
    /// [`Device::k2m`]. A card on its fused stores runs K2FR instead: the grids computed inside the store, no launch before it.
    #[allow(clippy::too_many_arguments)]
    fn k2m_rows(&self, dots: Buf, e_rows: Buf, gbase: Buf, grids: Buf, n: usize, g: usize, parts: &K2mParts, out: Buf, obs: &Af1Obs) -> Option<Sites> {
        self.grids_from_base(e_rows, gbase, n, grids);
        self.k2m(dots, grids, n, g, parts, out, obs)
    }
    /// K2MB: K2M for `vecs` vectors of `n` at once, over vecs·`g` blocks (three launches): the values at
    /// `out` (+ k·n), vector k's observation at index k of `obs`, as K2B's (its `sat` and `errs` zeroed by the caller),
    /// the partials in `parts` (vecs·g entries each). A device that computes on the host returns the Sites; a GPU, `None`.
    #[allow(clippy::too_many_arguments)]
    fn k2mb(&self, dots: Buf, grids: Buf, n: usize, vecs: usize, g: usize, parts: &K2mParts, out: Buf, obs: &Af1Obs) -> Option<Sites>;
    /// [`Device::k2mb`] at the KDA layer's one-token Q/K/V and g stores: on a card K2MB's three launches there whatever
    /// [`Device::set_fused_store`] says (K2FB's one launch is slower there). This default: [`Device::k2mb`].
    #[allow(clippy::too_many_arguments)]
    fn k2mb_kda(&self, dots: Buf, grids: Buf, n: usize, vecs: usize, g: usize, parts: &K2mParts, out: Buf, obs: &Af1Obs) -> Option<Sites> {
        self.k2mb(dots, grids, n, vecs, g, parts, out, obs)
    }
    /// The dense middle's two passes over `g` blocks, after K2M stored g and u: the element-wise Q6.9
    /// conversions and SiTU-GLU, then the activation's AF1 store (values at `mid.aa`, base at `mid.abase`). A device that
    /// computes on the host returns the Sites; a GPU leaves the counters and observations in `mid`.
    #[allow(clippy::too_many_arguments)]
    fn mid_passes(&self, ga: Buf, gbase: Buf, ua: Buf, ubase: Buf, n: usize, g: usize, luts: &Luts, tables: [Buf; 3],
                  mid: &MidPasses) -> Option<Sites>;
    #[allow(clippy::too_many_arguments)]
    fn k8(&self, o: Buf, dv: usize, heads: usize, e: i32, w: Buf, e_w: i32, gate: Buf, on: Buf, gated: Buf, obs: Buf,
          errs: Buf, site: &str) -> Option<(Sites, u64)>;
    /// K9 + K9b: the KDA prep of `heads` heads of `dk` at `block` threads a block (a power of two, ≥ dk),
    /// the windows' oldest slot at `ring`; the buffers per [`KdaPrepBufs`]. Afterwards slot `ring` holds the current
    /// projections and their bases. A device that computes on the host returns the Sites the machine's functions
    /// recorded; a GPU launches without waiting, returns `None`, and leaves [`K9_OBS`] words and an error flag a head
    /// (`errs` zeroed by the caller).
    #[allow(clippy::too_many_arguments)]
    fn k9(&self, heads: usize, dk: usize, ring: usize, block: u32, b: &KdaPrepBufs, c: &KdaPrepConsts, luts: &Luts) -> Option<Sites>;
    /// K11: one AttnRes mix of `nent` entries of n (i64, entry-major: the snapshots, then p) with the
    /// per-tensor weight `w` (n i16, grid `e_w`) into `out` (n i64); `obs` 2 words (p_grid_sat, σ clamps), `errs` 1.
    #[allow(clippy::too_many_arguments)]
    fn k11(&self, entries: Buf, nent: usize, n: usize, w: Buf, e_w: i32, exp_t: Buf, out: Buf, obs: Buf, errs: Buf, luts: &Luts) -> Option<Sites>;
    /// K11M: K11's mix over `g` blocks (three launches), the same outputs and observation words; scratch
    /// `part` 32·nent·g bytes, `mw` 8·17. A device that computes on the host (this default) runs it as K11.
    #[allow(clippy::too_many_arguments)]
    fn k11m(&self, entries: Buf, nent: usize, n: usize, w: Buf, e_w: i32, exp_t: Buf, g: usize, part: Buf, mw: Buf, out: Buf,
            obs: Buf, errs: Buf, luts: &Luts) -> Option<Sites> {
        let _ = (g, part, mw);
        self.k11(entries, nent, n, w, e_w, exp_t, out, obs, errs, luts)
    }
    /// K11MB: K11M over `vecs` vectors in the same three launches, vector v's `entries`, `w`, `part`
    /// (32·nent·g bytes), `mw` (8·17), `out`, `obs` (2 words) and `errs` each at [`Strided::locate`] (a stride of 0
    /// shares an argument), every written one checked apart. A device that computes on the host (this default) runs K11M
    /// a vector and returns their Sites merged (`None` if any returned `None`).
    #[allow(clippy::too_many_arguments)]
    fn k11mb(&self, entries: Strided, nent: usize, n: usize, w: Strided, e_w: i32, exp_t: Buf, g: usize, vecs: usize, part: Strided, mw: Strided,
             out: Strided, obs: Strided, errs: Strided, luts: &Luts) -> Option<Sites> {
        for (what, x, bytes) in [("part", &part, 32 * nent * g), ("mw", &mw, 8 * 17), ("out", &out, 8 * n), ("obs", &obs, 16), ("errs", &errs, 4)] {
            x.assert_apart(what, bytes, vecs);
        }
        let mut all = Some(Sites::new());
        for v in 0..vecs {
            let s = self.k11m(entries.locate(v), nent, n, w.locate(v), e_w, exp_t, g, part.locate(v), mw.locate(v), out.locate(v), obs.locate(v),
                              errs.locate(v), luts);
            all = match (all, s) {
                (Some(mut x), Some(y)) => {
                    x.merge(y);
                    Some(x)
                }
                _ => None,
            };
        }
        all
    }
    /// K12: the residual add dst = src (n i64; from zero when `zero_first`; src may be dst) + a (n i32) on the base at
    /// `a_base`, over `grid` blocks; `obs` 2 words a block (p_grid_sat, |p| max), `errs` 1.
    #[allow(clippy::too_many_arguments)]
    fn k12(&self, src: Buf, dst: Buf, a: Buf, a_base: Buf, n: usize, zero_first: bool, grid: u32, obs: Buf, errs: Buf) -> Option<Sites>;
    /// K12B: K12 over `vecs` vectors in ONE launch of vecs·`grid` blocks, vector v's `src`, `dst`, `a`,
    /// `a_base`, `obs` (2 words a block, as K12's) and `errs` (1) each at [`Strided::locate`]. A device that computes on
    /// the host (this default) runs K12 a vector and returns their Sites merged (`None` if any returned `None`).
    #[allow(clippy::too_many_arguments)]
    fn k12b(&self, src: Strided, dst: Strided, a: Strided, a_base: Strided, n: usize, zero_first: bool, vecs: usize, grid: u32, obs: Strided,
            errs: Strided) -> Option<Sites> {
        let mut all = Some(Sites::new());
        for v in 0..vecs {
            let s = self.k12(src.locate(v), dst.locate(v), a.locate(v), a_base.locate(v), n, zero_first, grid, obs.locate(v), errs.locate(v));
            all = match (all, s) {
                (Some(mut x), Some(y)) => {
                    x.merge(y);
                    Some(x)
                }
                _ => None,
            };
        }
        all
    }
    /// K13: the router over n experts (gate dots i64, grids i32, bias i64) into r (n i64), sel (k i32), w (k i64); `obs`
    /// 1 word (σ clamps), `errs` 1.
    #[allow(clippy::too_many_arguments)]
    fn k13(&self, dots: Buf, grids: Buf, bias: Buf, n: usize, k: usize, renorm: bool, sig: Buf, r: Buf, sel: Buf, w: Buf,
           obs: Buf, errs: Buf, luts: &Luts) -> Option<Sites>;
    /// The router with each expert's grid `e_rows[i] + *gbase` (the gate's row exponents and its input's base on the
    /// device); `grids` is n i32 of scratch. This default writes the grids there (`grids_from_base`) and routes through
    /// [`Device::k13m`]; a card on its fused router runs K13F instead (no launch before it, one for the router).
    #[allow(clippy::too_many_arguments)]
    fn k13m_rows(&self, dots: Buf, e_rows: Buf, gbase: Buf, grids: Buf, bias: Buf, n: usize, k: usize, renorm: bool, sig: Buf, g: usize,
                 part: Buf, r: Buf, sel: Buf, w: Buf, obs: Buf, errs: Buf, luts: &Luts) -> Option<Sites> {
        self.grids_from_base(e_rows, gbase, n, grids);
        self.k13m(dots, grids, bias, n, k, renorm, sig, g, part, r, sel, w, obs, errs, luts)
    }
    /// K13M: K13 over `g` blocks (three launches), the same outputs and observation word; scratch `part`
    /// 8·g bytes. A device that computes on the host (this default) runs K13.
    #[allow(clippy::too_many_arguments)]
    fn k13m(&self, dots: Buf, grids: Buf, bias: Buf, n: usize, k: usize, renorm: bool, sig: Buf, g: usize, part: Buf, r: Buf, sel: Buf,
            w: Buf, obs: Buf, errs: Buf, luts: &Luts) -> Option<Sites> {
        let _ = (g, part);
        self.k13(dots, grids, bias, n, k, renorm, sig, r, sel, w, obs, errs, luts)
    }
    /// K13MB: K13M over `vecs` vectors in the same three launches, vector v's `dots`, `grids`, `bias`, `part`
    /// (8·g bytes), `r`, `sel`, `w`, `obs` and `errs` each at [`Strided::locate`] (a stride of 0 shares an argument). A
    /// device that computes on the host (this default) runs K13M a vector and returns their Sites merged (`None` if any
    /// returned `None`).
    #[allow(clippy::too_many_arguments)]
    fn k13mb(&self, dots: Strided, grids: Strided, bias: Strided, n: usize, k: usize, renorm: bool, sig: Buf, g: usize, vecs: usize,
             part: Strided, r: Strided, sel: Strided, w: Strided, obs: Strided, errs: Strided, luts: &Luts) -> Option<Sites> {
        for (what, x, bytes) in [("part", &part, 8 * g), ("r", &r, 8 * n), ("sel", &sel, 4 * k), ("w", &w, 8 * k), ("obs", &obs, 8), ("errs", &errs, 4)] {
            x.assert_apart(what, bytes, vecs);
        }
        let mut all = Some(Sites::new());
        for v in 0..vecs {
            let s = self.k13m(dots.locate(v), grids.locate(v), bias.locate(v), n, k, renorm, sig, g, part.locate(v), r.locate(v), sel.locate(v),
                              w.locate(v), obs.locate(v), errs.locate(v), luts);
            all = match (all, s) {
                (Some(mut x), Some(y)) => {
                    x.merge(y);
                    Some(x)
                }
                _ => None,
            };
        }
        all
    }
    /// K14 (`combine` false: k experts' outputs with Q1.15 weights `w`) or K15 (`combine` true: routed then shared, `w`
    /// two unit weights): `vals` (k × dim i32, entry-major), `bases` (k i32) into `out` (dim i32); `acc` dim i128 of
    /// scratch; `obs` 9 words, `errs` 1.
    #[allow(clippy::too_many_arguments)]
    fn k14(&self, w: Buf, vals: Buf, bases: Buf, k: usize, dim: usize, combine: bool, acc: Buf, out: Buf, obs: Buf, errs: Buf) -> Option<Sites>;
    /// K14M / K15M: K14 / K15 over `g` blocks (three launches), the same outputs and observation words;
    /// scratch `nzp` 64·g bytes, `part` 24·g. A device that computes on the host (this default) runs K14 / K15.
    #[allow(clippy::too_many_arguments)]
    fn k14m(&self, w: Buf, vals: Buf, bases: Buf, k: usize, dim: usize, combine: bool, g: usize, nzp: Buf, part: Buf, acc: Buf,
            out: Buf, obs: Buf, errs: Buf) -> Option<Sites> {
        let _ = (g, nzp, part);
        self.k14(w, vals, bases, k, dim, combine, acc, out, obs, errs)
    }
    /// K14MB / K15MB: K14M / K15M over `vecs` vectors in the same three launches, vector v's `w`, `vals`,
    /// `bases`, `nzp` (64·g bytes), `part` (24·g), `acc` (16·dim), `out`, `obs` (9 words) and `errs` each at
    /// [`Strided::locate`] (a stride of 0 shares an argument), every written one checked apart. A device that computes on
    /// the host (this default) runs K14M a vector and returns their Sites merged (`None` if any returned `None`).
    #[allow(clippy::too_many_arguments)]
    fn k14mb(&self, w: Strided, vals: Strided, bases: Strided, k: usize, dim: usize, combine: bool, g: usize, vecs: usize, nzp: Strided,
             part: Strided, acc: Strided, out: Strided, obs: Strided, errs: Strided) -> Option<Sites> {
        for (what, x, bytes) in [("nzp", &nzp, 64 * g), ("part", &part, 24 * g), ("acc", &acc, 16 * dim), ("out", &out, 4 * dim), ("obs", &obs, 72), ("errs", &errs, 4)] {
            x.assert_apart(what, bytes, vecs);
        }
        let mut all = Some(Sites::new());
        for v in 0..vecs {
            let s = self.k14m(w.locate(v), vals.locate(v), bases.locate(v), k, dim, combine, g, nzp.locate(v), part.locate(v), acc.locate(v),
                              out.locate(v), obs.locate(v), errs.locate(v));
            all = match (all, s) {
                (Some(mut x), Some(y)) => {
                    x.merge(y);
                    Some(x)
                }
                _ => None,
            };
        }
        all
    }
    /// K16: MXFP8 of n values on the base at `base` into ahat (n i32) and the scale exponents (n/32 i16), over `grid`
    /// blocks; `obs` 1 word a block (E4M3 clamps).
    #[allow(clippy::too_many_arguments)]
    fn k16(&self, vals: Buf, base: Buf, n: usize, grid: u32, ahat: Buf, se: Buf, obs: Buf) -> Option<Sites>;
    /// K16B: K16 over `vecs` vectors in ONE launch of vecs·`grid` blocks, vector v's `vals`, `base`, `ahat`,
    /// `se` and `obs` (1 word a block, as K16's) each at [`Strided::locate`]. A device that computes on the host (this
    /// default) runs K16 a vector and returns their Sites merged (`None` if any returned `None`).
    #[allow(clippy::too_many_arguments)]
    fn k16b(&self, vals: Strided, base: Strided, n: usize, vecs: usize, grid: u32, ahat: Strided, se: Strided, obs: Strided) -> Option<Sites> {
        let mut all = Some(Sites::new());
        for v in 0..vecs {
            let s = self.k16(vals.locate(v), base.locate(v), n, grid, ahat.locate(v), se.locate(v), obs.locate(v));
            all = match (all, s) {
                (Some(mut x), Some(y)) => {
                    x.merge(y);
                    Some(x)
                }
                _ => None,
            };
        }
        all
    }
    /// K17: `rmsnorm_af1` of n values on the base at `base` with the per-tensor weight `w` (n i16, grid `e_w`) into `out`
    /// (n i32); `scratch` n i64; `obs` K8's 8 words, `errs` 1. `weight` names the norm (an AF1-input norm), `site` its site.
    #[allow(clippy::too_many_arguments)]
    fn k17(&self, vals: Buf, base: Buf, n: usize, w: Buf, e_w: i32, scratch: Buf, out: Buf, obs: Buf, errs: Buf, weight: &str,
           site: &str) -> Option<Sites>;
    /// KNM: ONE RMSNorm of `n` over `g` blocks (three launches), with K8's outputs and observation words
    /// (8 at `obs`, the error flag at `errs`, zeroed by the caller). K8's input mode when `af1_base` is `None` (`x` i64 on
    /// grid `e`), K17's when it is `Some` (`x` the AF1 i32 values on that base). Scratch: `scratch` 8·n bytes, `part`
    /// 16·g, `part2` 24·g. A device that computes on the host (this default) runs it as K8 (one head; `gate` / `gated`
    /// a unit gate and its unused output) or as K17, and returns the Sites; a GPU launches and returns `None`.
    #[allow(clippy::too_many_arguments)]
    /// KNMB: KNM in its AF1-input mode (K17's: no gate) over `vecs` vectors in the same three launches,
    /// vector v's values `x`, `base`, weight `w`, `scratch` (8·n bytes), `part` (16·g), `part2` (24·g), `out`, `obs` (K8's
    /// 8 words) and `errs` each at [`Strided::locate`] (a stride of 0 shares an argument), every written one checked
    /// apart. A device that computes on the host (this default) runs K17 a vector and returns their Sites merged (`None`
    /// if any returned `None`).
    #[allow(clippy::too_many_arguments)]
    fn knmb(&self, x: Strided, base: Strided, n: usize, w: Strided, e_w: i32, g: usize, vecs: usize, scratch: Strided, part: Strided,
            part2: Strided, out: Strided, obs: Strided, errs: Strided, weight: &str, site: &str) -> Option<Sites> {
        for (what, a, bytes) in [("scratch", &scratch, 8 * n), ("part", &part, 16 * g), ("part2", &part2, 24 * g), ("out", &out, 4 * n), ("obs", &obs, 64), ("errs", &errs, 4)] {
            a.assert_apart(what, bytes, vecs);
        }
        let mut all = Some(Sites::new());
        for v in 0..vecs {
            let s = self.k17(x.locate(v), base.locate(v), n, w.locate(v), e_w, scratch.locate(v), out.locate(v), obs.locate(v), errs.locate(v), weight, site);
            all = match (all, s) {
                (Some(mut a), Some(b)) => {
                    a.merge(b);
                    Some(a)
                }
                _ => None,
            };
        }
        all
    }
    fn knm(&self, x: Buf, af1_base: Option<Buf>, e: i32, n: usize, w: Buf, e_w: i32, gate: Buf, gated: Buf, g: usize,
           scratch: Buf, part: Buf, part2: Buf, out: Buf, obs: Buf, errs: Buf, weight: &str, site: &str) -> Option<Sites> {
        let _ = (g, part, part2);
        match af1_base {
            None => self.k8(x, n, 1, e, w, e_w, gate, out, gated, obs, errs, site).map(|(s, _)| s),
            Some(b) => self.k17(x, b, n, w, e_w, scratch, out, obs, errs, weight, site),
        }
    }
}

/// K8's observations for one head (8 u64) into a Sites, through the SAME calls the machine's `rmsnorm` makes: the
/// norm-input rule's count, `observe_norm_isqrt(site, v)`, and, only when the scale was nonzero, `rms_out`'s saturations
/// and `observe_amax_int(site, amax, RMS_OUT_GRID)`. Returns the head's gate saturations (the model adds them at
/// `kda_gated`).
pub(crate) fn k8_obs_to_sites(ob: &[u64], site: &str, sites: &mut Sites) -> u64 {
    sites.rms_eps_floor += ob[0];
    sites.observe_norm_isqrt(site, (ob[1] as u128) | ((ob[2] as u128) << 64));
    if ob[5] != 0 {
        sites.add_fixed_grid_sat("rms_out", ob[3]);
        sites.observe_amax_int(site, ob[4] as i64, RMS_OUT_GRID);
    }
    ob[6]
}

/// K22's four words into a Sites through the calls `Model::store_kv` makes with `observe` (the append's): the
/// pre-clamp maxima of the k and of the v values (f64 bits; observed only when the row has such values, `has_k` /
/// `has_v`, as the machine's `None` is not), then the saturations and the stored maxima (k low, v high).
pub(crate) fn kv_obs_to_sites(w: &[u64], has_k: bool, has_v: bool, sites: &mut Sites) {
    if has_k {
        sites.observe_amax("mla_kpass_preclamp", f64::from_bits(w[0]));
    }
    if has_v {
        sites.observe_amax("mla_v_preclamp", f64::from_bits(w[1]));
    }
    sites.mla_cache_sat += w[2];
    sites.observe_amax_int("mla_kpass_store", (w[3] as u32) as i64, MLA_KPASS_GRID);
    sites.observe_amax_int("mla_v_store", (w[3] >> 32) as i64, MLA_V_GRID);
}

/// K22's four words as the CACHE ROW's, through `Model::store_cache_row`'s site calls: the pre-clamp maximum over c_kv
/// and k_rot together (`mla_ckv_preclamp`; the magnitudes are non-negative, so the larger f64), the saturations, and
/// the stored maximum over both on the cache grid (`mla_ckv_q213`).
pub(crate) fn cache_row_obs_to_sites(w: &[u64], sites: &mut Sites) {
    sites.observe_amax("mla_ckv_preclamp", f64::from_bits(w[0].max(w[1])));
    sites.mla_cache_sat += w[2];
    sites.observe_amax_int("mla_ckv_q213", (w[3] as u32).max((w[3] >> 32) as u32) as i64, MLA_CACHE_GRID);
}

/// K23's three words into a Sites through `ops::af1_to_q69`'s site calls (the gate's conversion), after the regrid's
/// error word the machine asserts.
pub(crate) fn gate_obs_to_sites(w: &[u64], sites: &mut Sites) {
    assert!(w[2] as u32 == 0, "GPU backend: K23 hit a bound the machine asserts");
    sites.add_fixed_grid_sat("af1_q69", w[0]);
    sites.observe_amax_int("af1_q69_preclamp", w[1] as i64, -9);
}

/// The append's work block ([`GpuBackend::launch_kv_append`]): the normed row, its unused gated copy, KNM's scratch
/// and partials, the kv_b product's dots.
fn kv_append_layout(lora: usize, rows: usize) -> Packed {
    let g = lora.div_ceil(THREADS as usize).clamp(1, 256);
    packed(&[4 * lora, 4 * lora, 8 * lora, 16 * g, 24 * g, 8 * rows])
}

/// The append's 13 words (KNM's 8, its error flag, K22's 4) into a Sites, through `derive_kv`'s site calls, or the host
/// twins' Sites where they answered.
fn decode_kv_append(rd: &[u8], knm_s: Option<Sites>, kv_s: Option<Sites>, dn: usize, dvh: usize) -> Sites {
    let w64 = |k: usize| u64::from_le_bytes(rd[8 * k..8 * k + 8].try_into().unwrap());
    let mut sites = Sites::new();
    match knm_s {
        Some(x) => sites.merge(x),
        None => {
            assert!(w64(8) as u32 == 0, "GPU backend: the c_kv norm hit a bound the machine asserts");
            let words: Vec<u64> = (0..8).map(w64).collect();
            k8_obs_to_sites(&words, "rms_out_kv_a", &mut sites);
        }
    }
    match kv_s {
        Some(x) => sites.merge(x),
        None => {
            let words: Vec<u64> = (9..13).map(w64).collect();
            kv_obs_to_sites(&words, dn > 0, dvh > 0, &mut sites);
        }
    }
    sites
}

/// One AF1 store's six words (K2M's `Af1Obs` from `at`) into a Sites, through the machine's `to_af1` site calls, or the
/// host twin's Sites; and the store's base.
fn decode_store(rd: &[u8], at: usize, host: Option<Sites>) -> (i32, Sites) {
    let w64 = |k: usize| u64::from_le_bytes(rd[8 * k..8 * k + 8].try_into().unwrap());
    let base = w64(at) as u32 as i32;
    match host {
        Some(h) => (base, h),
        None => {
            assert!(w64(at + 5) as u32 == 0, "GPU backend: K2M hit a bound the machine asserts");
            let mut s = Sites::new();
            af1b_obs_to_sites(w64(at + 1), w64(at + 2), w64(at + 3), w64(at + 4) as u32 as i32, &mut s);
            (base, s)
        }
    }
}

/// What an MLA front leaves on the device for its back ([`GpuBackend::mla_front`]): the layer, q and its base, the
/// indexer's q and weights (a DSA layer: heads, head dim), the gate's g and its base, the shapes.
/// What the whole-layer step's residual rows hold: the pass they belong to (0: none), how many of its
/// leading rows are that pass's snapshots as the machine holds them, the last layer a WHOLE step ran for it, where that
/// step left its output, and the rows' buffer and width (a reallocated buffer or another width holds nothing).
#[derive(Clone, Copy, Default)]
struct ResidualRec {
    pass: u64,
    rows: usize,
    last_whole: Option<usize>,
    out: Buf,
    buf: Buf,
    hid: usize,
}

struct MlaPend {
    layer: usize,
    q: Buf,
    q_e: i32,
    qi: Buf,
    wi: Buf,
    g: Buf,
    g_base: Buf,
    g_e: i32,
    dims: (usize, usize, usize, usize),
    dsa: Option<(usize, usize)>,
    hid: usize,
}

/// K2M's per-block partials (each sized for its block count): found, finest grid, aligned amax lo / hi.
pub struct K2mParts {
    pub found: Buf,
    pub gmin: Buf,
    pub lo: Buf,
    pub hi: Buf,
}

/// The dense middle's passes' buffers: the activation (i64), the per-block partials (6 u64 a block), the Q6.9
/// saturations (u64), the activation's AF1 values (i32) and base (i32), the two capped Q6.9 amaxes (i64), the
/// activation's amax lo / hi (u64), its grid (i32), its store's saturations (u64), an error flag (i32).
pub struct MidPasses {
    pub act: Buf,
    pub part: Buf,
    pub q69_sat: Buf,
    pub aa: Buf,
    pub abase: Buf,
    pub q69_amax: Buf,
    pub act_lo: Buf,
    pub act_hi: Buf,
    pub act_grid: Buf,
    pub act_sat: Buf,
    pub err: Buf,
}

/// K2B's per-vector outputs (each sized for the batch): base i32, saturations u64, the aligned amax as two u64 (lo, hi),
/// the finest grid i32, an error flag i32.
pub struct Af1Obs {
    pub base: Buf,
    pub sat: Buf,
    pub amax_lo: Buf,
    pub amax_hi: Buf,
    pub gmin: Buf,
    pub errs: Buf,
}

/// K2B's observations for one vector into a Sites, through the SAME calls the machine's `af1_store_i128` makes: its
/// saturations, and `observe_amax("af1_store", amax as f64 · 2^gmin)` unless the vector was all zero (amax 0).
pub(crate) fn af1b_obs_to_sites(sat: u64, amax_lo: u64, amax_hi: u64, gmin: i32, sites: &mut Sites) {
    sites.af1_store_sat += sat;
    let amax = (amax_lo as u128) | ((amax_hi as u128) << 64);
    if amax != 0 {
        sites.observe_amax("af1_store", amax as f64 * (gmin as f64).exp2());
    }
}

/// K9's buffers, all on the device, d = heads·dk: the current projections `cur` (3·d i32: q, k, v) and
/// their bases (3 i32); the windows (3 proj × 3 slots × d i32; the oldest at slot `ring`) and their bases (3 × 3 i32);
/// the taps (3 × 4·d i16, per channel 4); the f_b rows' dots (d i64) and grids (d i32); dt (d i16); exp(A_log) (heads
/// i16); the b rows' dots and grids (heads); the gate's AF1 values (d i32) and base (1 i32); the tables σ (u16), expg
/// (u16), sp (i16), exp (u16), 65,536 entries each; the outputs α (d u16), β (heads u16), qn, kn (d i16), v (d i32), the
/// gate (d i64), [`K9_OBS`] words a head, an error flag a head.
pub struct KdaPrepBufs {
    pub cur: Buf,
    pub cur_base: Buf,
    pub win: Buf,
    pub win_base: Buf,
    pub taps: Buf,
    pub zdots: Buf,
    pub zgrids: Buf,
    pub dt: Buf,
    pub exp_a: Buf,
    pub bdots: Buf,
    pub bgrids: Buf,
    pub gvals: Buf,
    pub gbase: Buf,
    pub tables: [Buf; 4],
    pub alpha: Buf,
    pub beta: Buf,
    pub qn: Buf,
    pub kn: Buf,
    pub v: Buf,
    pub gate: Buf,
    pub obs: Buf,
    pub errs: Buf,
}

/// K9's constants: the three taps' grids, dt's grid, the decay branch (`gate_lower_bound` present), the q scale.
#[derive(Clone, Copy, Debug)]
pub struct KdaPrepConsts {
    pub ew: [i32; 3],
    pub e_dt: i32,
    pub branch_a: bool,
    pub q_scale: i64,
}

/// The dense chain's input: the host's AF1, or values already on the device with their host-known base
/// and width.
pub(crate) enum DenseInput<'a> {
    Host(&'a Af1),
    Device(Buf, i32, usize),
}

impl DenseInput<'_> {
    fn base(&self) -> i32 {
        match self {
            DenseInput::Host(a) => a.e,
            DenseInput::Device(_, e, _) => *e,
        }
    }
    fn len(&self) -> usize {
        match self {
            DenseInput::Host(a) => a.vals.len(),
            DenseInput::Device(_, _, n) => *n,
        }
    }
}

/// What a launched dense chain left on the device, for its finish.
pub(crate) struct DensePending {
    blk: Buf,
    lay: Packed,
    h: usize,
    hs: Vec<Option<Sites>>,
    redirected: bool,
}

/// The latent's MXFP8 for the expert chain: the host's, or already on the device (Â i32, scale exps i16).
pub(crate) enum LatentInput<'a> {
    Host(&'a Mxfp8Vec),
    Device(Buf, Buf),
}

/// What a launched expert chain left on the device, for its finish.
pub(crate) struct ExpPending {
    blk: Buf,
    lay: Packed,
    e: usize,
    n2: usize,
    rows2: usize,
    host_sites: Option<Sites>,
    host_sites2: Option<Sites>,
    /// The other cards' alignment words of a routed chain sharded over cards (spread, hits): folded into the Sites at
    /// the finish (max, sum), as one card's atomics fold them.
    card_align: Vec<(u32, u64)>,
}

/// A layer's routed experts resident on the device in one table (`GpuBackend::get_expert_table`): for each of
/// `n_experts` and each of w1, w3, w2, the codes' buffer, the scale exponents' buffer and the form (1 packed, 0 doubled
/// codes), u64 each at 3·(3e + m); w1 and w3 are `n` rows of `cols`, w2 `n2` rows of `n`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ExpertTable {
    table: Buf,
    n_experts: usize,
    n: usize,
    cols: usize,
    n2: usize,
}

/// An expert chain routed on the device: the layer's table, the router's `k` ids where it left them (`sel`), and the
/// flag an id out of range sets (`errs`, the router's error word). On a sharded backend `cards` holds each card's table
/// of its row slices (card 0's is `t.table`, `t`'s shapes the whole matrices'); empty otherwise.
pub(crate) struct ExpertRoute {
    t: ExpertTable,
    sel: Buf,
    k: usize,
    errs: Buf,
    cards: Vec<Buf>,
    /// With w2 placed (`with_w2_placed`): each card's table of the WHOLE w2 it holds (its other entries zero); empty
    /// when w2 is striped by rows like w1 and w3.
    placed: Vec<Buf>,
}

/// The normed input of a whole KDA attention: the host's, or the values of one already on the device (the input norm's
/// output, so on RMS_OUT_GRID).
pub(crate) enum KattInput<'a> {
    Host(&'a Af1),
    Device(Buf),
}

type KattHs = (Option<Sites>, Option<Sites>, Option<Sites>, Option<Sites>, Option<(Sites, u64)>, Option<Sites>);

/// What a launched whole KDA attention left on the device, for its finish.
pub(crate) struct KattPending {
    blk: Buf,
    lay: Packed,
    heads: usize,
    hid: usize,
    hs: KattHs,
}

/// `K3Q_K9_OBS` in the kernels: the words K9 leaves a head.
pub(crate) const K9_OBS: usize = 12;

/// K9's observations, every head's, into a Sites through the SAME calls `Model::kda_step` makes: the σ-domain clamps,
/// the `kda_v` and `af1_q69` saturations, the L2 round saturations, the conv's pre-activation and v-store maxima, the L2
/// renorm shift and −g2, an all-zero head, the gate's Q6.9 pre-clamp maximum, `kda_v_stored`.
pub(crate) fn k9_obs_to_sites(ob: &[u64], heads: usize, sites: &mut Sites) {
    let w = |h: usize, k: usize| ob[h * K9_OBS + k];
    let sum = |k: usize| (0..heads).map(|h| w(h, k)).sum::<u64>();
    let max = |k: usize| (0..heads).map(|h| w(h, k) as i64).max().unwrap_or(0);
    sites.lut_domain_clamp += sum(0);
    sites.add_fixed_grid_sat("kda_v", sum(1));
    sites.l2norm_round_sat += sum(2);
    sites.observe_amax_int("conv_preact_q69", max(3), -9);
    sites.observe_amax_int("kda_v_preclamp", max(4), CONV_SILU_GRID);
    if heads > 0 {
        sites.observe_amax_int("l2norm_sh", max(5), 0);
        sites.observe_amax_int("l2norm_neg_g2", max(6), 0);
    }
    if sum(7) > 0 {
        sites.observe_amax_int("l2norm_zero_head", 1, 0);
    }
    sites.observe_amax_int("kda_v_stored", max(10), CONV_SILU_GRID);
    sites.add_fixed_grid_sat("af1_q69", sum(8));
    sites.observe_amax_int("af1_q69_preclamp", max(9), -9);
}

/// K5's work buffers (each sized for `experts` × n) and its per-expert outputs.
pub struct MidWork {
    pub ga: Buf,
    pub ua: Buf,
    pub g9: Buf,
    pub u9: Buf,
    pub act: Buf,
    pub aa: Buf,
    pub stats: Buf,
    pub errs: Buf,
}

/// `k3q_mid_stats`' C layout (k3q_exact.h): three u64 counters, three {lo, hi} amaxes from byte 24, three i32 grids from
/// 72, two i64 from 88; 104 bytes.
pub const MID_STATS: usize = 104;

/// One expert's `k3q_mid_stats` into a Sites, through the SAME calls the machine's conversions make (observe_amax with
/// `u128 as f64 · 2^grid`, observe_amax_int at −9, add_fixed_grid_sat at "af1_q69"); a zero amax is a store that
/// observed nothing (an all-zero vector).
pub(crate) fn mid_stats_to_sites(s: &[u8], sites: &mut Sites) {
    let u64at = |o: usize| u64::from_le_bytes(s[o..o + 8].try_into().unwrap());
    let i32at = |o: usize| i32::from_le_bytes(s[o..o + 4].try_into().unwrap());
    sites.af1_store_sat += u64at(0);
    sites.add_fixed_grid_sat("af1_q69", u64at(8));
    sites.e4m3_clamp += u64at(16);
    for j in 0..3 {
        let amax = (u64at(24 + 16 * j) as u128) | ((u64at(32 + 16 * j) as u128) << 64);
        if amax != 0 {
            sites.observe_amax("af1_store", amax as f64 * (i32at(72 + 4 * j) as f64).exp2());
        }
    }
    for j in 0..2 {
        sites.observe_amax_int("af1_q69_preclamp", u64at(88 + 8 * j) as i64, -9);
    }
}

pub(crate) fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: a slice of plain integers viewed as its bytes, for the slice's own lifetime.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

pub(crate) fn vec_of<T: Copy + Default>(bytes: &[u8]) -> Vec<T> {
    let n = bytes.len() / std::mem::size_of::<T>();
    let mut v = vec![T::default(); n];
    // SAFETY: `v` holds exactly `n` plain integers, and `bytes` holds at least their bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>()) };
    v
}

/// Regions packed into ONE buffer, each starting at a 256-byte boundary. A chained call then moves its
/// inputs (and zeroes its observations) in one write, and brings its observations and outputs back in one read. Each
/// small synchronous transfer costs ~10 µs on the A100 (measured).
struct Packed {
    off: Vec<usize>,
    end: usize,
}

fn packed(sizes: &[usize]) -> Packed {
    let mut off = Vec::with_capacity(sizes.len());
    let mut p = 0usize;
    for &s in sizes {
        off.push(p);
        p += s.div_ceil(256) * 256;
    }
    Packed { off, end: p.max(1) }
}

/// The KDA call's buffer (shared by `kda_heads`, which writes it, and `kda_norm_gate`, which reads K6's output from
/// it): alpha, beta, k, q, v (written); o, amax, sat (read).
/// The whole-layer step's observation words: slots 0..=70 (`layer_device`'s map), then the two residual adds' block words
/// (2·gh each) and K16's (gl). ONE constant for the one-token step and the chunked one.
const LSTEP_NOBS: usize = 96;

/// The whole-layer step's observation words (`rd`: one token's block from word 0) into a Sites, through the SAME site
/// calls the host path makes, after the asserts on its error words. `whole` false is the FFN half alone. ONE decoding for
/// the one-token step and each token of the chunked one.
fn layer_obs_sites(rd: &[u8], whole: bool, nb: usize, gh: usize, gl: usize, latent_norm: bool) -> Sites {
    const NOBS: usize = LSTEP_NOBS;
    let w64 = |k: usize| u64::from_le_bytes(rd[8 * k..8 * k + 8].try_into().unwrap());
    let mut sites = Sites::new();
    let attn_slots: &[usize] = if whole { &[65, 10, 67] } else { &[] };
    for &k in attn_slots.iter().chain(&[66usize, 21, 23, 29, 39, 48, 54, 64, 68]) {
        assert!(w64(k) as u32 == 0, "GPU backend: the layer step hit a bound the machine asserts (slot {k})");
    }
    let mix = |k: usize, s: &mut Sites| {
        s.p_grid_sat += w64(k);
        s.lut_domain_clamp += w64(k + 1);
    };
    let residual = |base: usize, s: &mut Sites| {
        let words: Vec<u64> = (0..2 * gh).map(|i| u64::from_le_bytes(rd[8 * (base + i)..8 * (base + i) + 8].try_into().unwrap())).collect();
        s.p_grid_sat += (0..gh).map(|i| words[2 * i]).sum::<u64>();
        s.observe_amax_int("attnres_p", (0..gh).map(|i| words[2 * i + 1] as i64).max().unwrap_or(0), kanonic_machine::state::P_GRID);
    };
    let agg_like = |k: usize, hist: bool, s: &mut Sites| {
        s.agg_align_clamp += w64(k);
        if hist && w64(k + 7) == 0 {
            *s.agg_spread_hist.entry(w64(k + 5) as u32).or_insert(0) += 1;
            *s.agg_acc_bits_hist.entry(w64(k + 6) as u32).or_insert(0) += 1;
        }
        af1b_obs_to_sites(w64(k + 1), w64(k + 2), w64(k + 3), w64(k + 8) as u32 as i32, s);
    };
    if whole {
        if nb > 0 {
            mix(0, &mut sites);
        }
        let n1: Vec<u64> = (2..10).map(w64).collect();
        k8_obs_to_sites(&n1, "rms_out_hidden", &mut sites);
        residual(NOBS, &mut sites);
    }
    mix(11, &mut sites);
    let n2w: Vec<u64> = (13..21).map(w64).collect();
    k8_obs_to_sites(&n2w, "rms_out_hidden", &mut sites);
    sites.lut_domain_clamp += w64(22);
    af1b_obs_to_sites(w64(25), w64(26), w64(27), w64(28) as u32 as i32, &mut sites);
    sites.e4m3_clamp += (0..gl).map(|i| u64::from_le_bytes(rd[8 * (NOBS + 4 * gh + i)..8 * (NOBS + 4 * gh + i) + 8].try_into().unwrap())).sum::<u64>();
    agg_like(30, true, &mut sites);
    if latent_norm {
        let n3: Vec<u64> = (40..48).map(w64).collect();
        k8_obs_to_sites(&n3, "rms_out_moe_latent", &mut sites);
    }
    af1b_obs_to_sites(w64(50), w64(51), w64(52), w64(53) as u32 as i32, &mut sites);
    agg_like(55, false, &mut sites);
    residual(NOBS + 2 * gh, &mut sites);
    sites
}

/// An expert chain's block (`experts_launch`): the latent (0) and its scale exponents (1), K5's statistics (2) and errors
/// (3), the outputs' bases (4), the stores' observations (5..=9), the alignment words (10), the outputs' AF1 values (11).
fn exp_lay(cols: usize, e: usize, rows2: usize) -> Packed {
    packed(&[4 * cols, 2 * (cols / 32), MID_STATS * e, 4 * e, 4 * e, 8 * e, 8 * e, 8 * e, 4 * e, 4 * e, 16, 4 * rows2])
}

/// The observation arrays of a multi-vector store (K2MB, K2B) over `vecs` vectors, in one block: the bases (i32), the
/// saturations (u64), the aligned amax's low and high words (u64), the finest grids (i32), the error flags (i32), each
/// vector's at its index.
fn store_lay(vecs: usize) -> Packed {
    packed(&[4 * vecs, 8 * vecs, 8 * vecs, 8 * vecs, 4 * vecs, 4 * vecs])
}

/// The observation pointers of the store whose first vector is `v0` in a [`store_lay`] block.
fn store_obs(blk: Buf, lay: &Packed, v0: usize) -> Af1Obs {
    let at = |k: usize, w: usize| blk + (lay.off[k] + w * v0) as Buf;
    Af1Obs { base: at(0, 4), sat: at(1, 8), amax_lo: at(2, 8), amax_hi: at(3, 8), gmin: at(4, 4), errs: at(5, 4) }
}

/// A chunk's stores into the Sites: the handles' own Sites when every one has them (a host device), otherwise every
/// vector's words of the [`store_lay`] block `r` (a GPU), after the assert on its error flag, through the same calls the
/// one-token step's decodings make (`af1b_obs_to_sites`).
fn merge_or_decode_stores(hs: Vec<Option<Sites>>, r: &[u8], lay: &Packed, vecs: usize, what: &str, sites: &mut Sites) {
    if hs.iter().all(|h| h.is_some()) {
        for h in hs.into_iter().flatten() {
            sites.merge(h);
        }
        return;
    }
    let u64at = |k: usize, v: usize| u64::from_le_bytes(r[lay.off[k] + 8 * v..lay.off[k] + 8 * v + 8].try_into().unwrap());
    let i32at = |k: usize, v: usize| i32::from_le_bytes(r[lay.off[k] + 4 * v..lay.off[k] + 4 * v + 4].try_into().unwrap());
    for v in 0..vecs {
        assert!(i32at(5, v) == 0, "GPU backend: {what}'s store {v} hit a bound the machine asserts");
        af1b_obs_to_sites(u64at(1, v), u64at(2, v), u64at(3, v), i32at(4, v), sites);
    }
}

/// What a chunk's KDA attention launch leaves for its reading: each token's handles (the stores' empty: they
/// are the chunk's), the stores' handles and their [`store_lay`] block of `vecs` vectors (q/k/v 3n token-major, f_a n,
/// g n, o_proj n), and where each token's output base sits (`out_bases + 4·k`).
struct KattChunk {
    hs: Vec<KattHs>,
    store_hs: Vec<Option<Sites>>,
    stores: Buf,
    stores_lay: Packed,
    vecs: usize,
    out_bases: Buf,
}

/// A whole KDA attention's one-token block (`kda_attention_launch`): x (0), the two scalars (1); the observation words
/// of the five stores q, k, v, f_a, g (2..=7), K9's (8, 9), K6's (10, 11), K8's (12, 13), the output store's (14); the
/// output (15). The chunked launch gives each token the slots 2..=14 of this layout.
fn katt_lay(hid: usize, heads: usize) -> Packed {
    packed(&[4 * hid, 8, 20, 40, 40, 40, 20, 20, 8 * K9_OBS * heads, 4 * heads, 8 * heads, 8 * heads, 64 * heads, 4 * heads, 48, 4 * hid])
}

fn kda_packed(heads: usize, dk: usize, dv: usize) -> Packed {
    packed(&[2 * heads * dk, 2 * heads, 2 * heads * dk, 2 * heads * dk, 4 * heads * dv, 8 * heads * dv, 8 * heads, 8 * heads])
}

/// The GPU, through the driver and the kernels' PTX.
pub struct CudaDevice {
    cu: Cuda,
    k1: *mut c_void,
    k1c: *mut c_void,
    k1m: *mut c_void,
    k5: *mut c_void,
    k6: *mut c_void,
    k2b: *mut c_void,
    k8: *mut c_void,
    k5d: *mut c_void,
    kgr: *mut c_void,
    k2m: [*mut c_void; 3],
    k2mb: [*mut c_void; 3],
    /// K2F, K2FB and K2FR: K2M, K2MB and `grids_from_base` + K2M in one launch each; taken while `fused_store` holds
    /// (the default).
    k2f: *mut c_void,
    k2fb: *mut c_void,
    k2fr: *mut c_void,
    fused_store: Cell<bool>,
    /// K13F: the router in one launch (rows form); taken while `fused_router` holds (the default) and the shape is within
    /// its bounds (n <= 1,024 experts, k <= 32).
    k13f: *mut c_void,
    fused_router: Cell<bool>,
    /// K6P: the KDA recurrence with several threads a state column, and whether it runs instead of K6.
    k6p: *mut c_void,
    k6p_on: Cell<bool>,
    k3a: *mut c_void,
    kpl: *mut c_void,
    k3pda: *mut c_void,
    /// K3PDAM, and its table's device buffer and capacity (grown, never shrunk; freed with the context).
    k3pdam: *mut c_void,
    /// K3PDAS: K3PDAM over the items the router's selection names on the device.
    k3pdas: *mut c_void,
    /// K22: the MLA cache's fixed-base KF19 stores.
    kvs: *mut c_void,
    /// K23: the MLA gate.
    sgate: *mut c_void,
    /// K24: BLAKE3 of the state's leaves.
    kb3: *mut c_void,
    k3pdam_table: std::cell::RefCell<(Buf, usize)>,
    k18: *mut c_void,
    k19: *mut c_void,
    knm: [*mut c_void; 3],
    k11m: [*mut c_void; 3],
    k14m: [*mut c_void; 3],
    k13m: [*mut c_void; 3],
    kmid: [*mut c_void; 2],
    k9: [*mut c_void; 2],
    /// K11, K12, K13, K14, K15, K16, K17.
    kl: [*mut c_void; 7],
    /// The batched per-vector kernels: K12B, K16B, KGRB, K13MB (three).
    k12b: *mut c_void,
    k16b: *mut c_void,
    kgrb: *mut c_void,
    k13mb: [*mut c_void; 3],
    k14mb: [*mut c_void; 3],
    knmb: [*mut c_void; 3],
    k11mb: [*mut c_void; 3],
    /// The FP64 route's conversions: the weights and the activations to doubles, and its output to a chunk's dots.
    conv16: *mut c_void,
    conv32: *mut c_void,
    convd: *mut c_void,
}

impl CudaDevice {
    /// The device a PTX opens, QUALIFIED: the vector sets under `vectors` are authenticated against the compiled
    /// manifest before the driver is touched, the PTX's module is loaded, and the known-answer runner
    /// ([`crate::qualify`]) runs every set through this module on this context, its coverage held to
    /// [`crate::qualify::PINS`]. A set that is absent or altered, a symbol that does not load, a value that differs,
    /// a kernel that compared nothing and a driver failure are each a refusal: no device is returned.
    pub fn open(ptx: &str, vectors: &std::path::Path) -> Result<CudaDevice, String> {
        Self::open_with(ptx, vectors, crate::cuda::CudaOptions::default())
    }

    /// [`Self::open`] with the caller's context options (the kernel timer; TESTING: the lifetime lines).
    pub fn open_with(ptx: &str, vectors: &std::path::Path, opts: crate::cuda::CudaOptions) -> Result<CudaDevice, String> {
        crate::qualify::open_qualified(vectors, || Self::load_with(ptx, opts), &crate::qualify::PINS)
    }

    /// The PTX's module and symbols on a fresh context, NOT qualified: only [`Self::open`] and the checker's own
    /// qualification run reach it.
    pub(crate) fn load(ptx: &str) -> Result<CudaDevice, String> {
        Self::load_with(ptx, crate::cuda::CudaOptions::default())
    }

    /// [`Self::load`] with the caller's context options.
    pub(crate) fn load_with(ptx: &str, opts: crate::cuda::CudaOptions) -> Result<CudaDevice, String> {
        let cu = Cuda::open_with(opts)?;
        let m = cu.module(ptx)?;
        let k1 = cu.function(m, "k3q_k1_dense")?;
        let (k1c, k1m) = (cu.function(m, "k3q_k1c_dense")?, cu.function(m, "k3q_k1m_dense")?);
        let k3a = cu.function(m, "k3q_k3a_mxfp4")?;
        let (conv16, conv32) = (cu.function(m, "k3q_i16_to_f64")?, cu.function(m, "k3q_i32_to_f64_cm")?);
        let convd = cu.function(m, "k3q_f64_cm_to_dots")?;
        let k12b = cu.function(m, "k3q_k12b_add_af1_p")?;
        let k16b = cu.function(m, "k3q_k16b_af1_to_mxfp8")?;
        let kgrb = cu.function(m, "k3q_grids_from_base_b")?;
        let k13mb = [cu.function(m, "k3q_k13mb_score")?, cu.function(m, "k3q_k13mb_rank")?, cu.function(m, "k3q_k13mb_weights")?];
        let k14mb = [cu.function(m, "k3q_aggmb_nz")?, cu.function(m, "k3q_aggmb_acc")?, cu.function(m, "k3q_aggmb_store")?];
        let knmb = [cu.function(m, "k3q_knmb_sumsq")?, cu.function(m, "k3q_knmb_elems")?, cu.function(m, "k3q_knmb_final")?];
        let k11mb = [cu.function(m, "k3q_k11mb_parts")?, cu.function(m, "k3q_k11mb_score")?, cu.function(m, "k3q_k11mb_out")?];
        let (kpl, k3pda) = (cu.function(m, "k3q_planes")?, cu.function(m, "k3q_k3pda_mxfp4")?);
        let k3pdam = cu.function(m, "k3q_k3pda_many")?;
        let k3pdas = cu.function(m, "k3q_k3pda_sel")?;
        let kvs = cu.function(m, "k3q_kv_store")?;
        let sgate = cu.function(m, "k3q_sig_gate")?;
        let kb3 = cu.function(m, "k3q_blake3_leaves")?;
        let k18 = cu.function(m, "k3q_k18_mla_core")?;
        let k19 = cu.function(m, "k3q_k19_dsa_scores")?;
        let k5 = cu.function(m, "k3q_k5_moe_middle")?;
        let k6 = cu.function(m, "k3q_k6_kda_heads")?;
        let k2b = cu.function(m, "k3q_k2b_to_af1")?;
        let k8 = cu.function(m, "k3q_k8_kda_norm_gate")?;
        let k5d = cu.function(m, "k3q_k5d_dense_middle")?;
        let kgr = cu.function(m, "k3q_grids_from_base")?;
        let k2m = [cu.function(m, "k3q_k2m_grid")?, cu.function(m, "k3q_k2m_amax")?, cu.function(m, "k3q_k2m_encode")?];
        let k2mb = [cu.function(m, "k3q_k2mb_grid")?, cu.function(m, "k3q_k2mb_amax")?, cu.function(m, "k3q_k2mb_encode")?];
        let (k2f, k2fb, k2fr) = (cu.function(m, "k3q_k2f")?, cu.function(m, "k3q_k2fb")?, cu.function(m, "k3q_k2fr")?);
        let k13f = cu.function(m, "k3q_k13f")?;
        let k6p = cu.function(m, "k3q_k6p_kda_heads")?;
        let knm = [cu.function(m, "k3q_knm_sumsq")?, cu.function(m, "k3q_knm_elems")?, cu.function(m, "k3q_knm_final")?];
        let k11m = [cu.function(m, "k3q_k11m_parts")?, cu.function(m, "k3q_k11m_score")?, cu.function(m, "k3q_k11m_out")?];
        let k14m = [cu.function(m, "k3q_aggm_nz")?, cu.function(m, "k3q_aggm_acc")?, cu.function(m, "k3q_aggm_store")?];
        let k13m = [cu.function(m, "k3q_k13m_score")?, cu.function(m, "k3q_k13m_rank")?, cu.function(m, "k3q_k13m_weights")?];
        let kmid = [cu.function(m, "k3q_mid_act")?, cu.function(m, "k3q_mid_store")?];
        let k9 = [cu.function(m, "k3q_k9_kda_prep")?, cu.function(m, "k3q_k9b_window_bases")?];
        let kl = [
            cu.function(m, "k3q_k11_mix")?,
            cu.function(m, "k3q_k12_add_af1_p")?,
            cu.function(m, "k3q_k13_router")?,
            cu.function(m, "k3q_k14_moe_aggregate")?,
            cu.function(m, "k3q_k15_moe_combine")?,
            cu.function(m, "k3q_k16_af1_to_mxfp8")?,
            cu.function(m, "k3q_k17_rmsnorm_af1")?,
        ];
        Ok(CudaDevice { cu, k1, k1c, k1m, k5, k6, k2b, k8, k5d, kgr, k2m, k2mb, k2f, k2fb, k2fr, fused_store: Cell::new(true), k13f, fused_router: Cell::new(true), k6p, k6p_on: Cell::new(true), k3a, kpl, k3pda, k3pdam, k3pdas, kvs, sgate, kb3, k3pdam_table: std::cell::RefCell::new((0, 0)), k18, k19, knm, k11m, k14m, k13m, kmid, k9, kl, k12b, k16b, kgrb, k13mb, k14mb, knmb, k11mb, conv16, conv32, convd })
    }
}

fn ok<T>(r: Result<T, String>) -> T {
    r.unwrap_or_else(|e| panic!("GPU backend: {e}"))
}

impl Device for CudaDevice {
    fn name(&self) -> String {
        self.cu.device_name().unwrap_or_default()
    }
    fn bind(&self) {
        // A failure here resurfaces at the next driver call, which binds again and checks.
        let _ = self.cu.bind();
    }
    fn ktimer(&self) -> Option<Rc<crate::cuda::KTimer>> {
        self.cu.ktimer.clone()
    }
    fn alloc(&self, bytes: usize) -> Buf {
        ok(self.cu.alloc(bytes))
    }
    fn free(&self, b: Buf) {
        ok(self.cu.free(b))
    }
    fn write(&self, b: Buf, data: &[u8]) {
        ok(self.cu.write(b, data))
    }
    fn read(&self, b: Buf, bytes: usize) -> Vec<u8> {
        ok(self.cu.download::<u8>(b, bytes))
    }
    fn copy(&self, dst: Buf, src: Buf, bytes: usize) {
        ok(self.cu.copy(dst, src, bytes))
    }
    fn copy2d(&self, dst: Buf, dpitch: usize, src: Buf, spitch: usize, width: usize, rows: usize) {
        ok(self.cu.copy2d(dst, dpitch, src, spitch, width, rows))
    }
    fn k1(&self, q: Buf, x: Buf, rows: usize, cols: usize, dots: Buf) {
        let (mut q, mut x, mut d) = (q, x, dots);
        let (mut r, mut c) = (rows as i32, cols as i32);
        // A warp a row (`k3q_k1_dense`): THREADS / 32 rows a block.
        let blocks = rows.div_ceil(THREADS as usize / 32) as u32;
        ok(self.cu.launch(self.k1, blocks, THREADS, &mut [arg(&mut q), arg(&mut x), arg(&mut r), arg(&mut c), arg(&mut d)]));
    }
    fn has_fp64(&self) -> bool {
        true
    }
    fn i16_to_f64(&self, inb: Buf, outb: Buf, n: usize) {
        let (mut i, mut o, mut nn) = (inb, outb, n as i64);
        ok(self.cu.launch(self.conv16, 4096, 256, &mut [arg(&mut i), arg(&mut o), arg(&mut nn)]));
    }
    fn i32_to_f64_cm(&self, inb: Buf, outb: Buf, t: usize, cols: usize) {
        let (mut i, mut o, mut tt, mut cc) = (inb, outb, t as i32, cols as i32);
        ok(self.cu.launch(self.conv32, 4096, 256, &mut [arg(&mut i), arg(&mut o), arg(&mut tt), arg(&mut cc)]));
    }
    fn f64_cm_to_dots(&self, c: Buf, t: usize, m: usize, dots: Buf, rows: usize, r0: usize) {
        let (mut cb, mut tt, mut mm, mut d, mut rr, mut r) = (c, t as i32, m as i32, dots, rows as i32, r0 as i32);
        ok(self.cu.launch(self.convd, 4096, 256, &mut [arg(&mut cb), arg(&mut tt), arg(&mut mm), arg(&mut d), arg(&mut rr), arg(&mut r)]));
    }
    /// The batched kernel [`dense_batch`] names for `t` activations: K1M in the launches [`k1m_pieces`] lists (a piece
    /// of one activation by K1), or K1C in one launch.
    fn k1_many(&self, q: Buf, x: Buf, rows: usize, cols: usize, t: usize, dots: Buf) -> Option<()> {
        let (kernel, _) = dense_batch(t)?;
        match kernel {
            Dense::K1M => {
                for (base, n) in k1m_pieces(t) {
                    let (xb, db) = (x + (4 * cols * base) as Buf, dots + (8 * rows * base) as Buf);
                    if n == 1 {
                        self.k1(q, xb, rows, cols, db);
                        continue;
                    }
                    let (mut q, mut x, mut d) = (q, xb, db);
                    let (mut r, mut c, mut n) = (rows as i32, cols as i32, n as i32);
                    // A warp a row, as K1.
                    let grid = rows.div_ceil(THREADS as usize / 32) as u32;
                    ok(self.cu.launch(self.k1m, grid, THREADS, &mut [arg(&mut q), arg(&mut x), arg(&mut r), arg(&mut c), arg(&mut n), arg(&mut d)]));
                }
            }
            Dense::K1C => {
                let (mut q, mut x, mut d) = (q, x, dots);
                let (mut r, mut c, mut n) = (rows as i32, cols as i32, t as i32);
                let grid = (rows.div_ceil(32) * t.div_ceil(32)) as u32;
                ok(self.cu.launch(self.k1c, grid, THREADS, &mut [arg(&mut q), arg(&mut x), arg(&mut r), arg(&mut c), arg(&mut n), arg(&mut d)]));
            }
        }
        Some(())
    }
    fn k3a(&self, codes: Buf, w_se: Buf, ahat: Buf, x_se: Buf, rows: usize, cols: usize, dots: Buf, e_acc: Buf, spread: Buf, hits: Buf) {
        let (mut c, mut w, mut a, mut x, mut d, mut e, mut sp, mut h) = (codes, w_se, ahat, x_se, dots, e_acc, spread, hits);
        let (mut r, mut n) = (rows as i32, cols as i32);
        // A warp a row: THREADS / 32 rows a block.
        let grid = rows.div_ceil(THREADS as usize / 32) as u32;
        ok(self.cu.launch(self.k3a, grid, THREADS, &mut [arg(&mut c), arg(&mut w), arg(&mut a), arg(&mut x), arg(&mut r), arg(&mut n), arg(&mut d),
            arg(&mut e), arg(&mut sp), arg(&mut h)]));
    }
    fn k18(&self, q: Buf, q_e: i32, att: Buf, t: usize, kp: Buf, kr: Buf, v: Buf, gate: Buf, dims: (usize, usize, usize, usize), _p: usize,
           scale: i64, exp_t: Buf, gated: Buf, obs: Buf, _luts: &Luts) {
        let (h_n, dn, dr, dvh) = dims;
        let (mut qb, mut qe, mut ab, mut ti, mut kpb, mut krb, mut vb, mut gb) = (q, q_e, att, t as i32, kp, kr, v, gate);
        let (mut hi, mut dni, mut dri, mut dvi, mut sc, mut et, mut gd, mut ob) = (h_n as i32, dn as i32, dr as i32, dvh as i32, scale, exp_t, gated, obs);
        ok(self.cu.launch(self.k18, h_n as u32, THREADS, &mut [arg(&mut qb), arg(&mut qe), arg(&mut ab), arg(&mut ti), arg(&mut kpb), arg(&mut krb),
            arg(&mut vb), arg(&mut gb), arg(&mut hi), arg(&mut dni), arg(&mut dri), arg(&mut dvi), arg(&mut sc), arg(&mut et), arg(&mut gd), arg(&mut ob)]));
    }
    fn k19(&self, q: Buf, w: Buf, keys: Buf, n: usize, heads: usize, d: usize, scores: Buf, err: Buf) {
        let (mut qb, mut wb, mut kb, mut ni, mut hi, mut di, mut sb, mut eb) = (q, w, keys, n as i32, heads as i32, d as i32, scores, err);
        let grid = n.div_ceil(THREADS as usize / 32) as u32;
        ok(self.cu.launch(self.k19, grid, THREADS, &mut [arg(&mut qb), arg(&mut wb), arg(&mut kb), arg(&mut ni), arg(&mut hi), arg(&mut di),
            arg(&mut sb), arg(&mut eb)]));
    }
    fn planes(&self, ahat: Buf, n: usize, vecs: usize, out: Buf) {
        let (mut a, mut ni, mut vi, mut o) = (ahat, n as i32, vecs as i32, out);
        // A block a (vector, group of 256 words): k3q_planes decides each group's form in one block.
        let grid = (vecs * (n / 4).div_ceil(256)).clamp(1, 1024) as u32;
        ok(self.cu.launch(self.kpl, grid, THREADS, &mut [arg(&mut a), arg(&mut ni), arg(&mut vi), arg(&mut o)]));
    }
    fn k3pda(&self, codes: Buf, w_se: Buf, planes: Buf, x_se: Buf, rows: usize, cols: usize, dots: Buf, e_acc: Buf, spread: Buf,
             hits: Buf) {
        assert!(cols <= 32 * 256, "GPU backend: K3PDA stages at most 256 blocks a row");
        let (mut c, mut w, mut p, mut x, mut d, mut e, mut sp, mut h) = (codes, w_se, planes, x_se, dots, e_acc, spread, hits);
        let (mut r, mut n) = (rows as i32, cols as i32);
        let grid = rows.div_ceil(THREADS as usize / 32) as u32;
        ok(self.cu.launch(self.k3pda, grid, THREADS, &mut [arg(&mut c), arg(&mut w), arg(&mut p), arg(&mut x), arg(&mut r), arg(&mut n),
            arg(&mut d), arg(&mut e), arg(&mut sp), arg(&mut h)]));
    }
    /// ONE launch over every item: the table written to the device buffer (a synchronous copy on the launches' stream,
    /// so a running launch never reads a table being rewritten), then `ceil(rows / 8)` blocks an item.
    fn k3pda_many(&self, items: &[K3pdaItem], spread: Buf, hits: Buf) {
        if items.is_empty() {
            return;
        }
        assert!(items.iter().all(|it| it.cols <= 32 * 256), "GPU backend: K3PDAM stages at most 256 blocks a row");
        let (table, blocks) = K3pdaItem::table(items, THREADS as usize / 32);
        let mut t = self.k3pdam_table.borrow_mut();
        if t.1 < table.len() {
            if t.1 > 0 {
                self.free(t.0);
            }
            let cap = table.len().next_power_of_two();
            *t = (self.alloc(cap), cap);
        }
        self.write(t.0, &table);
        let (mut tb, mut n, mut sp, mut h) = (t.0, items.len() as i32, spread, hits);
        ok(self.cu.launch(self.k3pdam, blocks, THREADS, &mut [arg(&mut tb), arg(&mut n), arg(&mut sp), arg(&mut h)]));
    }
    fn k3pda_sel(&self, table: Buf, sel: Buf, k: usize, n_experts: usize, which: usize, rows: usize, cols: usize, opitch: usize,
                 planes: Buf, ahat: Buf, xse: Buf, dots: [Buf; 2], eacc: [Buf; 2], spread: Buf, hits: Buf, errs: Buf) {
        assert!(cols <= 32 * 256, "GPU backend: K3PDAS stages at most 256 blocks a row");
        let items = if which == 0 { 2 * k } else { k };
        let blocks = (items * rows.div_ceil(THREADS as usize / 32)) as u32;
        if blocks == 0 {
            return;
        }
        let (mut tb, mut sb, mut ki, mut ne, mut wh, mut ri, mut ci, mut oi) =
            (table, sel, k as i32, n_experts as i32, which as i32, rows as i32, cols as i32, opitch as i32);
        let (mut pl, mut ah, mut xs, mut d0, mut e0, mut d1, mut e1, mut sp, mut h, mut er) =
            (planes, ahat, xse, dots[0], eacc[0], dots[1], eacc[1], spread, hits, errs);
        ok(self.cu.launch(self.k3pdas, blocks, THREADS, &mut [
            arg(&mut tb), arg(&mut sb), arg(&mut ki), arg(&mut ne), arg(&mut wh), arg(&mut ri), arg(&mut ci), arg(&mut oi), arg(&mut pl), arg(&mut ah),
            arg(&mut xs), arg(&mut d0), arg(&mut e0), arg(&mut d1), arg(&mut e1), arg(&mut sp), arg(&mut h), arg(&mut er),
        ]));
    }
    fn kv_store(&self, dots: Buf, grids: Buf, h_n: usize, dn: usize, dvh: usize, base_k: i32, base_v: i32, out_k: Buf, out_v: Buf,
                out_wide: Buf, blocks: usize, words: Buf) -> Option<Sites> {
        assert!(h_n * (dn + dvh) < i32::MAX as usize && blocks > 0, "GPU backend: K22 indexes its values in an int");
        let (mut d, mut g, mut hi, mut dni, mut dvi, mut bk, mut bv) = (dots, grids, h_n as i32, dn as i32, dvh as i32, base_k, base_v);
        let (mut ok_, mut ov, mut ow, mut w) = (out_k, out_v, out_wide, words);
        ok(self.cu.launch(self.kvs, blocks as u32, THREADS, &mut [
            arg(&mut d), arg(&mut g), arg(&mut hi), arg(&mut dni), arg(&mut dvi), arg(&mut bk), arg(&mut bv), arg(&mut ok_), arg(&mut ov),
            arg(&mut ow), arg(&mut w),
        ]));
        None
    }
    fn sig_gate(&self, vals: Buf, base: Buf, _e: i32, n: usize, sig_t: Buf, out: Buf, blocks: usize, words: Buf, _luts: &Luts) -> Option<Sites> {
        assert!(n < i32::MAX as usize && blocks > 0, "GPU backend: K23 indexes its values in an int");
        let (mut vb, mut bb, mut ni, mut tb, mut ob, mut w) = (vals, base, n as i32, sig_t, out, words);
        ok(self.cu.launch(self.sgate, blocks as u32, THREADS, &mut [arg(&mut vb), arg(&mut bb), arg(&mut ni), arg(&mut tb), arg(&mut ob), arg(&mut w)]));
        None
    }
    fn cache_row_store(&self, dots: Buf, grids: Buf, kv_lora: usize, dr: usize, out_c: Buf, out_wide: Buf, out_rot: Buf, blocks: usize,
                       words: Buf) -> Option<Sites> {
        self.kv_store(dots, grids, 1, kv_lora, dr, MLA_CACHE_GRID, MLA_CACHE_GRID, out_c, out_rot, out_wide, blocks, words)
    }
    fn blake3_leaves(&self, prefix: Buf, prefix_host: &[u8], data: Buf, stride: usize, elems: usize, leaves: usize, out: Buf) {
        // K3Q_B3_MAX_CHUNKS (128) chunks of 1 KiB a message at most; a block a message, a thread a chunk.
        assert!(prefix_host.len() + 4 * elems <= 128 * 1024, "GPU backend: K24 hashes at most 128 KiB a message");
        if leaves == 0 {
            return;
        }
        let (mut pb, mut pl, mut db, mut st, mut el, mut ob) = (prefix, prefix_host.len() as i32, data, stride as i64, elems as i64, out);
        ok(self.cu.launch(self.kb3, leaves as u32, 128, &mut [arg(&mut pb), arg(&mut pl), arg(&mut db), arg(&mut st), arg(&mut el), arg(&mut ob)]));
    }
    fn sync(&self) {
        ok(self.cu.sync())
    }
    fn moe_middle(&self, gd: Buf, gg: Buf, ud: Buf, ug: Buf, n: usize, experts: usize, _luts: &Luts, tables: [Buf; 3],
                  w: &MidWork, ahat: Buf, se: Buf) -> Option<Sites> {
        let (mut gd, mut gg, mut ud, mut ug, mut ni) = (gd, gg, ud, ug, n as i32);
        let [mut t4, mut sg, mut t25] = tables;
        let (mut ga, mut ua, mut g9, mut u9, mut act, mut aa) = (w.ga, w.ua, w.g9, w.u9, w.act, w.aa);
        let (mut ah, mut se, mut st, mut er) = (ahat, se, w.stats, w.errs);
        ok(self.cu.launch(self.k5, experts as u32, K5_THREADS, &mut [
            arg(&mut gd), arg(&mut gg), arg(&mut ud), arg(&mut ug), arg(&mut ni), arg(&mut t4), arg(&mut sg), arg(&mut t25),
            arg(&mut ga), arg(&mut ua), arg(&mut g9), arg(&mut u9), arg(&mut act), arg(&mut aa), arg(&mut ah), arg(&mut se),
            arg(&mut st), arg(&mut er),
        ]));
        None
    }
    fn k6(&self, st: Buf, dk: usize, dv: usize, heads: usize, alpha: Buf, beta: Buf, k: Buf, q: Buf, v: Buf, o: Buf,
          amax: Buf, sat: Buf) {
        let (mut st, mut a, mut b, mut kk, mut qq, mut vv, mut o, mut am, mut sa) = (st, alpha, beta, k, q, v, o, amax, sat);
        let (mut dki, mut dvi, mut skr, mut va) = (dk as i32, dv as i32, SK_RSHR, V_TO_SK_ALIGN);
        // A block a head. K6P (the default, its shared memory for dv <= 512): 512 threads, several a state column (4 at
        // dv = 128). K6: dv threads at most
        // (a thread a state column), rounded up to a power of two for the reductions.
        let (f, block) = if self.k6p_on.get() && dv <= 512 { (self.k6p, 512u32) } else { (self.k6, (dv.next_power_of_two() as u32).min(THREADS)) };
        ok(self.cu.launch(f, heads as u32, block, &mut [
            arg(&mut st), arg(&mut dki), arg(&mut dvi), arg(&mut a), arg(&mut b), arg(&mut kk), arg(&mut qq), arg(&mut vv),
            arg(&mut skr), arg(&mut va), arg(&mut o), arg(&mut am), arg(&mut sa),
        ]));
    }
    fn to_af1_batch(&self, dots: Buf, grids: Buf, n: usize, vecs: usize, out: Buf, obs: &Af1Obs) -> Option<Sites> {
        let (mut d, mut g, mut ni, mut o) = (dots, grids, n as i32, out);
        let (mut b, mut s, mut lo, mut hi, mut gm, mut er) = (obs.base, obs.sat, obs.amax_lo, obs.amax_hi, obs.gmin, obs.errs);
        // A block a vector (K2B): the body is K2's, which reduces over the block.
        ok(self.cu.launch(self.k2b, vecs as u32, THREADS, &mut [
            arg(&mut d), arg(&mut g), arg(&mut ni), arg(&mut o), arg(&mut b), arg(&mut s), arg(&mut lo), arg(&mut hi),
            arg(&mut gm), arg(&mut er),
        ]));
        None
    }
    fn k8(&self, o: Buf, dv: usize, heads: usize, e: i32, w: Buf, e_w: i32, gate: Buf, on: Buf, gated: Buf, obs: Buf,
          errs: Buf, _site: &str) -> Option<(Sites, u64)> {
        let (mut o, mut w, mut g, mut on, mut gt, mut ob, mut er) = (o, w, gate, on, gated, obs, errs);
        let (mut dvi, mut ei, mut ewi, mut og, mut emin) = (dv as i32, e, e_w, RMS_OUT_GRID, RMS_EPS_E_MIN);
        let mut den = RMS_EPS_DEN as u64;
        // A block a head; its reductions need a power of two, at most THREADS.
        let block = (dv.next_power_of_two() as u32).min(THREADS);
        ok(self.cu.launch(self.k8, heads as u32, block, &mut [
            arg(&mut o), arg(&mut dvi), arg(&mut ei), arg(&mut w), arg(&mut ewi), arg(&mut og), arg(&mut emin), arg(&mut den),
            arg(&mut g), arg(&mut on), arg(&mut gt), arg(&mut ob), arg(&mut er),
        ]));
        None
    }
    fn k9(&self, heads: usize, dk: usize, ring: usize, block: u32, b: &KdaPrepBufs, c: &KdaPrepConsts, _luts: &Luts) -> Option<Sites> {
        let (mut dki, mut ri) = (dk as i32, ring as i32);
        let (mut cur, mut cb, mut win, mut wb, mut taps) = (b.cur, b.cur_base, b.win, b.win_base, b.taps);
        let (mut ewq, mut ewk, mut ewv, mut edt, mut ba, mut qs) = (c.ew[0], c.ew[1], c.ew[2], c.e_dt, c.branch_a as i32, c.q_scale);
        let (mut zd, mut zg, mut dt, mut ea, mut bd, mut bg, mut gv, mut gb) = (b.zdots, b.zgrids, b.dt, b.exp_a, b.bdots, b.bgrids, b.gvals, b.gbase);
        let [mut t0, mut t1, mut t2, mut t3] = b.tables;
        let (mut al, mut be, mut qn, mut kn, mut v, mut ga, mut ob, mut er) = (b.alpha, b.beta, b.qn, b.kn, b.v, b.gate, b.obs, b.errs);
        ok(self.cu.launch(self.k9[0], heads as u32, block, &mut [
            arg(&mut dki), arg(&mut ri), arg(&mut cur), arg(&mut cb), arg(&mut win), arg(&mut wb), arg(&mut taps), arg(&mut ewq),
            arg(&mut ewk), arg(&mut ewv), arg(&mut zd), arg(&mut zg), arg(&mut dt), arg(&mut edt), arg(&mut ea), arg(&mut ba),
            arg(&mut bd), arg(&mut bg), arg(&mut gv), arg(&mut gb), arg(&mut qs), arg(&mut t0), arg(&mut t1), arg(&mut t2),
            arg(&mut t3), arg(&mut al), arg(&mut be), arg(&mut qn), arg(&mut kn), arg(&mut v), arg(&mut ga), arg(&mut ob), arg(&mut er),
        ]));
        let (mut ri2, mut cb2, mut wb2) = (ring as i32, b.cur_base, b.win_base);
        ok(self.cu.launch(self.k9[1], 1, 32, &mut [arg(&mut ri2), arg(&mut cb2), arg(&mut wb2)]));
        None
    }
    fn k11m(&self, entries: Buf, nent: usize, n: usize, w: Buf, e_w: i32, exp_t: Buf, g: usize, part: Buf, mw: Buf, out: Buf,
            obs: Buf, errs: Buf, _luts: &Luts) -> Option<Sites> {
        let (mut en, mut ne, mut ni, mut wb, mut gi, mut pt, mut er) = (entries, nent as i32, n as i32, w, g as i32, part, errs);
        ok(self.cu.launch(self.k11m[0], g as u32, THREADS, &mut [arg(&mut en), arg(&mut ne), arg(&mut ni), arg(&mut wb), arg(&mut gi),
            arg(&mut pt), arg(&mut er)]));
        let (mut ew, mut den, mut et, mut m, mut ob) = (e_w, RMS_EPS_DEN as u64, exp_t, mw, obs);
        ok(self.cu.launch(self.k11m[1], 1, THREADS, &mut [arg(&mut ne), arg(&mut ni), arg(&mut ew), arg(&mut den), arg(&mut et),
            arg(&mut gi), arg(&mut pt), arg(&mut m), arg(&mut ob), arg(&mut er)]));
        let mut o = out;
        ok(self.cu.launch(self.k11m[2], g as u32, THREADS, &mut [arg(&mut en), arg(&mut ne), arg(&mut ni), arg(&mut gi), arg(&mut m),
            arg(&mut o), arg(&mut ob), arg(&mut er)]));
        None
    }
    fn k11mb(&self, entries: Strided, nent: usize, n: usize, w: Strided, e_w: i32, exp_t: Buf, g: usize, vecs: usize, part: Strided, mw: Strided,
             out: Strided, obs: Strided, errs: Strided, _luts: &Luts) -> Option<Sites> {
        if vecs == 0 {
            return None;
        }
        for (what, x, bytes) in [("part", &part, 32 * nent * g), ("mw", &mw, 8 * 17), ("out", &out, 8 * n), ("obs", &obs, 16), ("errs", &errs, 4)] {
            x.assert_apart(what, bytes, vecs);
        }
        let st = |x: &Strided| x.stride as i64;
        let (mut en, mut ens, mut ne, mut ni, mut wb, mut ws, mut gi) = (entries.base, st(&entries), nent as i32, n as i32, w.base, st(&w), g as i32);
        let (mut pt, mut ps, mut er, mut es, mut ew, mut den, mut et) = (part.base, st(&part), errs.base, st(&errs), e_w, RMS_EPS_DEN as u64, exp_t);
        let (mut m, mut mws, mut ob, mut os, mut o, mut outs) = (mw.base, st(&mw), obs.base, st(&obs), out.base, st(&out));
        let grid = (vecs * g) as u32;
        ok(self.cu.launch(self.k11mb[0], grid, THREADS, &mut [arg(&mut en), arg(&mut ens), arg(&mut ne), arg(&mut ni), arg(&mut wb), arg(&mut ws),
            arg(&mut gi), arg(&mut pt), arg(&mut ps), arg(&mut er), arg(&mut es)]));
        ok(self.cu.launch(self.k11mb[1], vecs as u32, THREADS, &mut [arg(&mut ne), arg(&mut ni), arg(&mut ew), arg(&mut den), arg(&mut et), arg(&mut gi),
            arg(&mut pt), arg(&mut ps), arg(&mut m), arg(&mut mws), arg(&mut ob), arg(&mut os), arg(&mut er), arg(&mut es)]));
        ok(self.cu.launch(self.k11mb[2], grid, THREADS, &mut [arg(&mut en), arg(&mut ens), arg(&mut ne), arg(&mut ni), arg(&mut gi), arg(&mut m),
            arg(&mut mws), arg(&mut o), arg(&mut outs), arg(&mut ob), arg(&mut os), arg(&mut er), arg(&mut es)]));
        None
    }
    fn k11(&self, entries: Buf, nent: usize, n: usize, w: Buf, e_w: i32, exp_t: Buf, out: Buf, obs: Buf, errs: Buf, _luts: &Luts) -> Option<Sites> {
        let (mut en, mut ne, mut ni, mut wb, mut ew, mut den, mut et, mut o, mut ob, mut er) =
            (entries, nent as i32, n as i32, w, e_w, RMS_EPS_DEN as u64, exp_t, out, obs, errs);
        ok(self.cu.launch(self.kl[0], 1, THREADS, &mut [arg(&mut en), arg(&mut ne), arg(&mut ni), arg(&mut wb), arg(&mut ew),
            arg(&mut den), arg(&mut et), arg(&mut o), arg(&mut ob), arg(&mut er)]));
        None
    }
    fn k12(&self, src: Buf, dst: Buf, a: Buf, a_base: Buf, n: usize, zero_first: bool, grid: u32, obs: Buf, errs: Buf) -> Option<Sites> {
        let (mut sb, mut pb, mut ab, mut abase, mut ni, mut zf, mut ob, mut er) = (src, dst, a, a_base, n as i32, zero_first as i32, obs, errs);
        ok(self.cu.launch(self.kl[1], grid, THREADS, &mut [arg(&mut sb), arg(&mut pb), arg(&mut ab), arg(&mut abase), arg(&mut ni),
            arg(&mut zf), arg(&mut ob), arg(&mut er)]));
        None
    }
    fn k12b(&self, src: Strided, dst: Strided, a: Strided, a_base: Strided, n: usize, zero_first: bool, vecs: usize, grid: u32, obs: Strided,
            errs: Strided) -> Option<Sites> {
        if vecs == 0 {
            return None;
        }
        let st = |x: &Strided| x.stride as i64;
        let (mut sb, mut ss, mut pb, mut ps, mut ab, mut as_) = (src.base, st(&src), dst.base, st(&dst), a.base, st(&a));
        let (mut bb, mut bs, mut ni, mut zf, mut ob, mut os, mut er, mut es, mut g) =
            (a_base.base, st(&a_base), n as i32, zero_first as i32, obs.base, st(&obs), errs.base, st(&errs), grid as i32);
        ok(self.cu.launch(self.k12b, (vecs as u32) * grid, THREADS, &mut [arg(&mut sb), arg(&mut ss), arg(&mut pb), arg(&mut ps), arg(&mut ab),
            arg(&mut as_), arg(&mut bb), arg(&mut bs), arg(&mut ni), arg(&mut zf), arg(&mut ob), arg(&mut os), arg(&mut er), arg(&mut es), arg(&mut g)]));
        None
    }
    fn k13m(&self, dots: Buf, grids: Buf, bias: Buf, n: usize, k: usize, renorm: bool, sig: Buf, g: usize, part: Buf, r: Buf, sel: Buf,
            w: Buf, obs: Buf, errs: Buf, _luts: &Luts) -> Option<Sites> {
        let (mut d, mut gr, mut b, mut ni, mut ki, mut rn, mut sg, mut gi, mut pt, mut rb, mut sb, mut wb, mut ob, mut er) =
            (dots, grids, bias, n as i32, k as i32, renorm as i32, sig, g as i32, part, r, sel, w, obs, errs);
        ok(self.cu.launch(self.k13m[0], g as u32, THREADS, &mut [arg(&mut d), arg(&mut gr), arg(&mut ni), arg(&mut sg), arg(&mut rb),
            arg(&mut pt), arg(&mut er)]));
        ok(self.cu.launch(self.k13m[1], g as u32, THREADS, &mut [arg(&mut rb), arg(&mut b), arg(&mut ni), arg(&mut ki), arg(&mut sb)]));
        ok(self.cu.launch(self.k13m[2], 1, 32, &mut [arg(&mut rb), arg(&mut sb), arg(&mut ki), arg(&mut rn), arg(&mut gi), arg(&mut pt),
            arg(&mut wb), arg(&mut ob), arg(&mut er)]));
        None
    }
    fn k13mb(&self, dots: Strided, grids: Strided, bias: Strided, n: usize, k: usize, renorm: bool, sig: Buf, g: usize, vecs: usize,
             part: Strided, r: Strided, sel: Strided, w: Strided, obs: Strided, errs: Strided, _luts: &Luts) -> Option<Sites> {
        if vecs == 0 {
            return None;
        }
        for (what, x, bytes) in [("part", &part, 8 * g), ("r", &r, 8 * n), ("sel", &sel, 4 * k), ("w", &w, 8 * k), ("obs", &obs, 8), ("errs", &errs, 4)] {
            x.assert_apart(what, bytes, vecs);
        }
        let st = |x: &Strided| x.stride as i64;
        let (mut d, mut ds, mut gr, mut gs, mut b, mut bs) = (dots.base, st(&dots), grids.base, st(&grids), bias.base, st(&bias));
        let (mut ni, mut ki, mut rn, mut sg, mut gi) = (n as i32, k as i32, renorm as i32, sig, g as i32);
        let (mut pb, mut ps, mut rb, mut rs, mut sb, mut ss) = (part.base, st(&part), r.base, st(&r), sel.base, st(&sel));
        let (mut wb, mut ws, mut ob, mut os, mut er, mut es) = (w.base, st(&w), obs.base, st(&obs), errs.base, st(&errs));
        let grid = (vecs * g) as u32;
        ok(self.cu.launch(self.k13mb[0], grid, THREADS, &mut [arg(&mut d), arg(&mut ds), arg(&mut gr), arg(&mut gs), arg(&mut ni), arg(&mut sg),
            arg(&mut rb), arg(&mut rs), arg(&mut pb), arg(&mut ps), arg(&mut er), arg(&mut es), arg(&mut gi)]));
        ok(self.cu.launch(self.k13mb[1], grid, THREADS, &mut [arg(&mut rb), arg(&mut rs), arg(&mut b), arg(&mut bs), arg(&mut ni), arg(&mut ki),
            arg(&mut sb), arg(&mut ss), arg(&mut gi)]));
        ok(self.cu.launch(self.k13mb[2], vecs as u32, 32, &mut [arg(&mut rb), arg(&mut rs), arg(&mut sb), arg(&mut ss), arg(&mut ki), arg(&mut rn),
            arg(&mut gi), arg(&mut pb), arg(&mut ps), arg(&mut wb), arg(&mut ws), arg(&mut ob), arg(&mut os), arg(&mut er), arg(&mut es)]));
        None
    }
    fn k13(&self, dots: Buf, grids: Buf, bias: Buf, n: usize, k: usize, renorm: bool, sig: Buf, r: Buf, sel: Buf, w: Buf,
           obs: Buf, errs: Buf, _luts: &Luts) -> Option<Sites> {
        let (mut d, mut g, mut b, mut ni, mut ki, mut rn, mut sg, mut rb, mut sb, mut wb, mut ob, mut er) =
            (dots, grids, bias, n as i32, k as i32, renorm as i32, sig, r, sel, w, obs, errs);
        ok(self.cu.launch(self.kl[2], 1, THREADS, &mut [arg(&mut d), arg(&mut g), arg(&mut b), arg(&mut ni), arg(&mut ki),
            arg(&mut rn), arg(&mut sg), arg(&mut rb), arg(&mut sb), arg(&mut wb), arg(&mut ob), arg(&mut er)]));
        None
    }
    fn k14m(&self, w: Buf, vals: Buf, bases: Buf, k: usize, dim: usize, combine: bool, g: usize, nzp: Buf, part: Buf, acc: Buf,
            out: Buf, obs: Buf, errs: Buf) -> Option<Sites> {
        let kk = if combine { 2 } else { k as i32 };
        let (mut wb, mut v, mut b, mut ki, mut di, mut gi, mut nz, mut pt, mut a, mut o, mut ob, mut er) =
            (w, vals, bases, kk, dim as i32, g as i32, nzp, part, acc, out, obs, errs);
        let (mut goff, mut z0) = if combine { (0i32, 0i32) } else { (-15, 1) };
        ok(self.cu.launch(self.k14m[0], g as u32, THREADS, &mut [arg(&mut v), arg(&mut ki), arg(&mut di), arg(&mut gi), arg(&mut nz), arg(&mut er)]));
        ok(self.cu.launch(self.k14m[1], g as u32, THREADS, &mut [arg(&mut wb), arg(&mut v), arg(&mut b), arg(&mut ki), arg(&mut di),
            arg(&mut gi), arg(&mut nz), arg(&mut a), arg(&mut pt), arg(&mut ob), arg(&mut er)]));
        ok(self.cu.launch(self.k14m[2], g as u32, THREADS, &mut [arg(&mut b), arg(&mut ki), arg(&mut di), arg(&mut goff), arg(&mut z0),
            arg(&mut gi), arg(&mut nz), arg(&mut a), arg(&mut pt), arg(&mut o), arg(&mut ob), arg(&mut er)]));
        None
    }
    fn k14mb(&self, w: Strided, vals: Strided, bases: Strided, k: usize, dim: usize, combine: bool, g: usize, vecs: usize, nzp: Strided,
             part: Strided, acc: Strided, out: Strided, obs: Strided, errs: Strided) -> Option<Sites> {
        if vecs == 0 {
            return None;
        }
        for (what, x, bytes) in [("nzp", &nzp, 64 * g), ("part", &part, 24 * g), ("acc", &acc, 16 * dim), ("out", &out, 4 * dim), ("obs", &obs, 72), ("errs", &errs, 4)] {
            x.assert_apart(what, bytes, vecs);
        }
        let st = |x: &Strided| x.stride as i64;
        let kk = if combine { 2 } else { k as i32 };
        let (mut goff, mut z0) = if combine { (0i32, 0i32) } else { (-15, 1) };
        let (mut wb, mut ws, mut vb, mut vs, mut bb, mut bs) = (w.base, st(&w), vals.base, st(&vals), bases.base, st(&bases));
        let (mut ki, mut di, mut gi) = (kk, dim as i32, g as i32);
        let (mut nb, mut ns, mut pb, mut ps, mut ab, mut as_) = (nzp.base, st(&nzp), part.base, st(&part), acc.base, st(&acc));
        let (mut ob_, mut outs, mut obb, mut os, mut er, mut es) = (out.base, st(&out), obs.base, st(&obs), errs.base, st(&errs));
        let grid = (vecs * g) as u32;
        ok(self.cu.launch(self.k14mb[0], grid, THREADS, &mut [arg(&mut vb), arg(&mut vs), arg(&mut ki), arg(&mut di), arg(&mut gi), arg(&mut nb),
            arg(&mut ns), arg(&mut er), arg(&mut es)]));
        ok(self.cu.launch(self.k14mb[1], grid, THREADS, &mut [arg(&mut wb), arg(&mut ws), arg(&mut vb), arg(&mut vs), arg(&mut bb), arg(&mut bs),
            arg(&mut ki), arg(&mut di), arg(&mut gi), arg(&mut nb), arg(&mut ns), arg(&mut ab), arg(&mut as_), arg(&mut pb), arg(&mut ps),
            arg(&mut obb), arg(&mut os), arg(&mut er), arg(&mut es)]));
        ok(self.cu.launch(self.k14mb[2], grid, THREADS, &mut [arg(&mut bb), arg(&mut bs), arg(&mut ki), arg(&mut di), arg(&mut goff), arg(&mut z0),
            arg(&mut gi), arg(&mut nb), arg(&mut ns), arg(&mut ab), arg(&mut as_), arg(&mut pb), arg(&mut ps), arg(&mut ob_), arg(&mut outs),
            arg(&mut obb), arg(&mut os), arg(&mut er), arg(&mut es)]));
        None
    }
    fn k14(&self, w: Buf, vals: Buf, bases: Buf, k: usize, dim: usize, combine: bool, acc: Buf, out: Buf, obs: Buf, errs: Buf) -> Option<Sites> {
        let (mut wb, mut v, mut b, mut ki, mut di, mut a, mut o, mut ob, mut er) = (w, vals, bases, k as i32, dim as i32, acc, out, obs, errs);
        if combine {
            ok(self.cu.launch(self.kl[4], 1, THREADS, &mut [arg(&mut wb), arg(&mut v), arg(&mut b), arg(&mut di), arg(&mut a),
                arg(&mut o), arg(&mut ob), arg(&mut er)]));
        } else {
            ok(self.cu.launch(self.kl[3], 1, THREADS, &mut [arg(&mut wb), arg(&mut v), arg(&mut b), arg(&mut ki), arg(&mut di),
                arg(&mut a), arg(&mut o), arg(&mut ob), arg(&mut er)]));
        }
        None
    }
    fn k16(&self, vals: Buf, base: Buf, n: usize, grid: u32, ahat: Buf, se: Buf, obs: Buf) -> Option<Sites> {
        let (mut v, mut b, mut ni, mut ah, mut s, mut ob) = (vals, base, n as i32, ahat, se, obs);
        ok(self.cu.launch(self.kl[5], grid, THREADS, &mut [arg(&mut v), arg(&mut b), arg(&mut ni), arg(&mut ah), arg(&mut s), arg(&mut ob)]));
        None
    }
    fn k16b(&self, vals: Strided, base: Strided, n: usize, vecs: usize, grid: u32, ahat: Strided, se: Strided, obs: Strided) -> Option<Sites> {
        if vecs == 0 {
            return None;
        }
        let st = |x: &Strided| x.stride as i64;
        let (mut vb, mut vs, mut bb, mut bs, mut ni) = (vals.base, st(&vals), base.base, st(&base), n as i32);
        let (mut ab, mut as_, mut sb, mut ss, mut ob, mut os, mut g) = (ahat.base, st(&ahat), se.base, st(&se), obs.base, st(&obs), grid as i32);
        ok(self.cu.launch(self.k16b, (vecs as u32) * grid, THREADS, &mut [arg(&mut vb), arg(&mut vs), arg(&mut bb), arg(&mut bs), arg(&mut ni),
            arg(&mut ab), arg(&mut as_), arg(&mut sb), arg(&mut ss), arg(&mut ob), arg(&mut os), arg(&mut g)]));
        None
    }
    fn knm(&self, x: Buf, af1_base: Option<Buf>, e: i32, n: usize, w: Buf, e_w: i32, _gate: Buf, _gated: Buf, g: usize,
           scratch: Buf, part: Buf, part2: Buf, out: Buf, obs: Buf, errs: Buf, _weight: &str, _site: &str) -> Option<Sites> {
        // K8's mode: x64 = x, vals = base = NULL; K17's: x64 = NULL, vals = x, base. No gate (NULL): the layer norms'
        // unit gate only ever fed an unused output, and its saturation word stays 0, as K8's with the unit gate.
        let (mut x64, mut vals, mut base) = match af1_base { None => (x, 0, 0), Some(b) => (0, x, b) };
        let (mut ei, mut ni, mut emin, mut gi) = (e, n as i32, RMS_EPS_E_MIN, g as i32);
        let (mut sc, mut pt, mut er) = (scratch, part, errs);
        ok(self.cu.launch(self.knm[0], g as u32, THREADS, &mut [arg(&mut x64), arg(&mut vals), arg(&mut base), arg(&mut ei), arg(&mut ni),
            arg(&mut emin), arg(&mut gi), arg(&mut sc), arg(&mut pt), arg(&mut er)]));
        let (mut wb, mut ew, mut og, mut den, mut gate, mut o, mut gated, mut p2, mut ob) =
            (w, e_w, RMS_OUT_GRID, RMS_EPS_DEN as u64, 0u64, out, 0u64, part2, obs);
        ok(self.cu.launch(self.knm[1], g as u32, THREADS, &mut [arg(&mut x64), arg(&mut base), arg(&mut ei), arg(&mut ni), arg(&mut wb),
            arg(&mut ew), arg(&mut og), arg(&mut emin), arg(&mut den), arg(&mut gate), arg(&mut sc), arg(&mut gi), arg(&mut pt),
            arg(&mut o), arg(&mut gated), arg(&mut p2), arg(&mut ob), arg(&mut er)]));
        ok(self.cu.launch(self.knm[2], 1, 32, &mut [arg(&mut gi), arg(&mut p2), arg(&mut ob)]));
        None
    }
    fn knmb(&self, x: Strided, base: Strided, n: usize, w: Strided, e_w: i32, g: usize, vecs: usize, scratch: Strided, part: Strided,
            part2: Strided, out: Strided, obs: Strided, errs: Strided, _weight: &str, _site: &str) -> Option<Sites> {
        if vecs == 0 {
            return None;
        }
        for (what, a, bytes) in [("scratch", &scratch, 8 * n), ("part", &part, 16 * g), ("part2", &part2, 24 * g), ("out", &out, 4 * n), ("obs", &obs, 64), ("errs", &errs, 4)] {
            a.assert_apart(what, bytes, vecs);
        }
        let st = |a: &Strided| a.stride as i64;
        let (mut vb, mut vs, mut bb, mut bs, mut ni, mut emin, mut gi) = (x.base, st(&x), base.base, st(&base), n as i32, RMS_EPS_E_MIN, g as i32);
        let (mut sc, mut ss, mut pb, mut ps, mut er, mut es) = (scratch.base, st(&scratch), part.base, st(&part), errs.base, st(&errs));
        let (mut wb, mut ws, mut ew, mut og, mut den) = (w.base, st(&w), e_w, RMS_OUT_GRID, RMS_EPS_DEN as u64);
        let (mut ob_, mut os, mut p2, mut p2s, mut obb, mut obss) = (out.base, st(&out), part2.base, st(&part2), obs.base, st(&obs));
        let grid = (vecs * g) as u32;
        ok(self.cu.launch(self.knmb[0], grid, THREADS, &mut [arg(&mut vb), arg(&mut vs), arg(&mut bb), arg(&mut bs), arg(&mut ni), arg(&mut emin),
            arg(&mut gi), arg(&mut sc), arg(&mut ss), arg(&mut pb), arg(&mut ps), arg(&mut er), arg(&mut es)]));
        ok(self.cu.launch(self.knmb[1], grid, THREADS, &mut [arg(&mut bb), arg(&mut bs), arg(&mut ni), arg(&mut wb), arg(&mut ws), arg(&mut ew),
            arg(&mut og), arg(&mut emin), arg(&mut den), arg(&mut sc), arg(&mut ss), arg(&mut gi), arg(&mut pb), arg(&mut ps), arg(&mut ob_),
            arg(&mut os), arg(&mut p2), arg(&mut p2s), arg(&mut obb), arg(&mut obss), arg(&mut er), arg(&mut es)]));
        ok(self.cu.launch(self.knmb[2], vecs as u32, 32, &mut [arg(&mut gi), arg(&mut p2), arg(&mut p2s), arg(&mut obb), arg(&mut obss)]));
        None
    }
    fn k17(&self, vals: Buf, base: Buf, n: usize, w: Buf, e_w: i32, scratch: Buf, out: Buf, obs: Buf, errs: Buf, _weight: &str,
           _site: &str) -> Option<Sites> {
        let (mut v, mut b, mut ni, mut wb, mut ew, mut og, mut emin, mut den, mut sc, mut o, mut ob, mut er) =
            (vals, base, n as i32, w, e_w, RMS_OUT_GRID, RMS_EPS_E_MIN, RMS_EPS_DEN as u64, scratch, out, obs, errs);
        ok(self.cu.launch(self.kl[6], 1, THREADS, &mut [arg(&mut v), arg(&mut b), arg(&mut ni), arg(&mut wb), arg(&mut ew),
            arg(&mut og), arg(&mut emin), arg(&mut den), arg(&mut sc), arg(&mut o), arg(&mut ob), arg(&mut er)]));
        None
    }
    fn k5d(&self, gd: Buf, gg: Buf, ud: Buf, ug: Buf, n: usize, vecs: usize, _luts: &Luts, tables: [Buf; 3], w: &MidWork,
           aa: Buf, abase: Buf) -> Option<Sites> {
        let (mut gd, mut gg, mut ud, mut ug, mut ni) = (gd, gg, ud, ug, n as i32);
        let [mut t4, mut sg, mut t25] = tables;
        let (mut ga, mut ua, mut g9, mut u9, mut act, mut a) = (w.ga, w.ua, w.g9, w.u9, w.act, aa);
        let (mut ab, mut st, mut er) = (abase, w.stats, w.errs);
        ok(self.cu.launch(self.k5d, vecs as u32, K5_THREADS, &mut [
            arg(&mut gd), arg(&mut gg), arg(&mut ud), arg(&mut ug), arg(&mut ni), arg(&mut t4), arg(&mut sg), arg(&mut t25),
            arg(&mut ga), arg(&mut ua), arg(&mut g9), arg(&mut u9), arg(&mut act), arg(&mut a), arg(&mut ab), arg(&mut st),
            arg(&mut er),
        ]));
        None
    }
    fn grids_from_base(&self, e_rows: Buf, base: Buf, n: usize, out: Buf) {
        let (mut e, mut b, mut ni, mut o) = (e_rows, base, n as i32, out);
        ok(self.cu.launch(self.kgr, 1, THREADS, &mut [arg(&mut e), arg(&mut b), arg(&mut ni), arg(&mut o)]));
    }
    fn grids_from_base_b(&self, e_rows: Buf, base: Strided, n: usize, vecs: usize, out: Strided) {
        if vecs == 0 {
            return;
        }
        let (mut e, mut b, mut bs, mut ni, mut o, mut os) = (e_rows, base.base, base.stride as i64, n as i32, out.base, out.stride as i64);
        ok(self.cu.launch(self.kgrb, vecs as u32, THREADS, &mut [arg(&mut e), arg(&mut b), arg(&mut bs), arg(&mut ni), arg(&mut o), arg(&mut os)]));
    }
    fn copy_from(&self, dst: Buf, from: &Self, src: Buf, bytes: usize) {
        ok(self.cu.copy_peer(dst, &from.cu, src, bytes));
    }
    fn copy2d_from(&self, dst: Buf, dpitch: usize, from: &Self, src: Buf, spitch: usize, width: usize, rows: usize) {
        ok(self.cu.copy2d_peer(dst, dpitch, &from.cu, src, spitch, width, rows));
    }
    fn enable_peer(&self, peer: &Self) -> bool {
        ok(self.cu.enable_peer(&peer.cu))
    }
    fn set_fused_store(&self, on: bool) {
        self.fused_store.set(on);
    }
    fn set_k6p(&self, on: bool) {
        self.k6p_on.set(on);
    }
    fn set_fused_router(&self, on: bool) {
        self.fused_router.set(on);
    }
    fn k13m_rows(&self, dots: Buf, e_rows: Buf, gbase: Buf, grids: Buf, bias: Buf, n: usize, k: usize, renorm: bool, sig: Buf, g: usize,
                 part: Buf, r: Buf, sel: Buf, w: Buf, obs: Buf, errs: Buf, luts: &Luts) -> Option<Sites> {
        // K13F's bounds (k3q_kernels.cu: K3Q_K13F_NMAX, K3Q_K13F_KMAX); beyond them, the three-launch router.
        if !self.fused_router.get() || n > 1024 || k > 32 || k == 0 {
            self.grids_from_base(e_rows, gbase, n, grids);
            return self.k13m(dots, grids, bias, n, k, renorm, sig, g, part, r, sel, w, obs, errs, luts);
        }
        let (mut d, mut er, mut gb, mut ni, mut b, mut ki, mut rn, mut sg) = (dots, e_rows, gbase, n as i32, bias, k as i32, renorm as i32, sig);
        let (mut rb, mut sb, mut wb, mut ob, mut eb) = (r, sel, w, obs, errs);
        ok(self.cu.launch(self.k13f, 1, THREADS, &mut [
            arg(&mut d), arg(&mut er), arg(&mut gb), arg(&mut ni), arg(&mut b), arg(&mut ki), arg(&mut rn), arg(&mut sg), arg(&mut rb),
            arg(&mut sb), arg(&mut wb), arg(&mut ob), arg(&mut eb),
        ]));
        None
    }
    fn k2m_rows(&self, dots: Buf, e_rows: Buf, gbase: Buf, grids: Buf, n: usize, g: usize, p: &K2mParts, out: Buf, obs: &Af1Obs) -> Option<Sites> {
        if !self.fused_store.get() {
            self.grids_from_base(e_rows, gbase, n, grids);
            return self.k2m(dots, grids, n, g, p, out, obs);
        }
        let (mut d, mut er, mut gb, mut ni, mut gi) = (dots, e_rows, gbase, n as i32, g as i32);
        let (mut o, mut b, mut lo, mut hi, mut gm, mut s, mut ef) = (out, obs.base, obs.amax_lo, obs.amax_hi, obs.gmin, obs.sat, obs.errs);
        ok(self.cu.launch(self.k2fr, g as u32, THREADS, &mut [
            arg(&mut d), arg(&mut er), arg(&mut gb), arg(&mut ni), arg(&mut gi), arg(&mut o), arg(&mut b), arg(&mut lo), arg(&mut hi),
            arg(&mut gm), arg(&mut s), arg(&mut ef),
        ]));
        None
    }
    fn k2m(&self, dots: Buf, grids: Buf, n: usize, g: usize, p: &K2mParts, out: Buf, obs: &Af1Obs) -> Option<Sites> {
        let (mut d, mut gr, mut ni, mut gi) = (dots, grids, n as i32, g as i32);
        let (mut pf, mut pg, mut pl, mut ph) = (p.found, p.gmin, p.lo, p.hi);
        let (mut o, mut b, mut lo, mut hi, mut gm, mut s, mut er) = (out, obs.base, obs.amax_lo, obs.amax_hi, obs.gmin, obs.sat, obs.errs);
        if self.fused_store.get() {
            ok(self.cu.launch(self.k2f, g as u32, THREADS, &mut [
                arg(&mut d), arg(&mut gr), arg(&mut ni), arg(&mut gi), arg(&mut o), arg(&mut b), arg(&mut lo), arg(&mut hi), arg(&mut gm),
                arg(&mut s), arg(&mut er),
            ]));
            return None;
        }
        ok(self.cu.launch(self.k2m[0], g as u32, THREADS, &mut [arg(&mut d), arg(&mut gr), arg(&mut ni), arg(&mut gi), arg(&mut pf), arg(&mut pg)]));
        ok(self.cu.launch(self.k2m[1], g as u32, THREADS, &mut [
            arg(&mut d), arg(&mut gr), arg(&mut ni), arg(&mut gi), arg(&mut pf), arg(&mut pg), arg(&mut pl), arg(&mut ph), arg(&mut er),
        ]));
        ok(self.cu.launch(self.k2m[2], g as u32, THREADS, &mut [
            arg(&mut d), arg(&mut gr), arg(&mut ni), arg(&mut gi), arg(&mut pf), arg(&mut pg), arg(&mut pl), arg(&mut ph), arg(&mut o),
            arg(&mut b), arg(&mut lo), arg(&mut hi), arg(&mut gm), arg(&mut s), arg(&mut er),
        ]));
        None
    }
    fn k2mb_kda(&self, dots: Buf, grids: Buf, n: usize, vecs: usize, g: usize, p: &K2mParts, out: Buf, obs: &Af1Obs) -> Option<Sites> {
        // K2MB's three launches here, the fused stores kept for every other store.
        let fused = self.fused_store.replace(false);
        let h = self.k2mb(dots, grids, n, vecs, g, p, out, obs);
        self.fused_store.set(fused);
        h
    }
    fn k2mb(&self, dots: Buf, grids: Buf, n: usize, vecs: usize, g: usize, p: &K2mParts, out: Buf, obs: &Af1Obs) -> Option<Sites> {
        let (mut d, mut gr, mut ni, mut gi) = (dots, grids, n as i32, g as i32);
        let (mut pf, mut pg, mut pl, mut ph) = (p.found, p.gmin, p.lo, p.hi);
        let (mut o, mut b, mut lo, mut hi, mut gm, mut s, mut er) = (out, obs.base, obs.amax_lo, obs.amax_hi, obs.gmin, obs.sat, obs.errs);
        let grid = (vecs * g) as u32;
        if self.fused_store.get() {
            ok(self.cu.launch(self.k2fb, grid, THREADS, &mut [
                arg(&mut d), arg(&mut gr), arg(&mut ni), arg(&mut gi), arg(&mut o), arg(&mut b), arg(&mut lo), arg(&mut hi), arg(&mut gm),
                arg(&mut s), arg(&mut er),
            ]));
            return None;
        }
        ok(self.cu.launch(self.k2mb[0], grid, THREADS, &mut [arg(&mut d), arg(&mut gr), arg(&mut ni), arg(&mut gi), arg(&mut pf), arg(&mut pg)]));
        ok(self.cu.launch(self.k2mb[1], grid, THREADS, &mut [
            arg(&mut d), arg(&mut gr), arg(&mut ni), arg(&mut gi), arg(&mut pf), arg(&mut pg), arg(&mut pl), arg(&mut ph), arg(&mut er),
        ]));
        ok(self.cu.launch(self.k2mb[2], grid, THREADS, &mut [
            arg(&mut d), arg(&mut gr), arg(&mut ni), arg(&mut gi), arg(&mut pf), arg(&mut pg), arg(&mut pl), arg(&mut ph), arg(&mut o),
            arg(&mut b), arg(&mut lo), arg(&mut hi), arg(&mut gm), arg(&mut s), arg(&mut er),
        ]));
        None
    }
    fn mid_passes(&self, ga: Buf, gbase: Buf, ua: Buf, ubase: Buf, n: usize, g: usize, _luts: &Luts, tables: [Buf; 3],
                  m: &MidPasses) -> Option<Sites> {
        let (mut ga, mut gb, mut ua, mut ub, mut ni, mut gi) = (ga, gbase, ua, ubase, n as i32, g as i32);
        let [mut t4, mut sg, mut t25] = tables;
        let (mut act, mut part, mut qs, mut aa, mut ab) = (m.act, m.part, m.q69_sat, m.aa, m.abase);
        let (mut qa, mut lo, mut hi, mut gr, mut s, mut er) = (m.q69_amax, m.act_lo, m.act_hi, m.act_grid, m.act_sat, m.err);
        ok(self.cu.launch(self.kmid[0], g as u32, THREADS, &mut [
            arg(&mut ga), arg(&mut gb), arg(&mut ua), arg(&mut ub), arg(&mut ni), arg(&mut gi), arg(&mut t4), arg(&mut sg),
            arg(&mut t25), arg(&mut act), arg(&mut part), arg(&mut qs), arg(&mut er),
        ]));
        ok(self.cu.launch(self.kmid[1], g as u32, THREADS, &mut [
            arg(&mut act), arg(&mut ni), arg(&mut gi), arg(&mut part), arg(&mut aa), arg(&mut ab), arg(&mut qa), arg(&mut lo),
            arg(&mut hi), arg(&mut gr), arg(&mut s), arg(&mut er),
        ]));
        None
    }
}

/// **The owner of a group of allocations until they are registered:** every buffer is pushed the moment its alloc
/// succeeds, INCLUDING before its write, so a device error at any step frees the whole group, never the ones before it
/// (with an owner for the current buffer only, a four-table upload failing at the 2nd/3rd/4th write would leave
/// 131,072/262,144/393,216 bytes live). The caller transfers with `take` only after the group is
/// in the cache. A free that fails on NORMAL return RETIRES the backend and is resumed (surfaced); during an unwind it
/// retires and is swallowed, so a second panic never aborts the process (a guard that swallowed a normal-return
/// failure would leave bytes live through `release_all` with the backend active).
struct FreeOnDrop<'a, D: Device> {
    g: &'a GpuBackend<D>,
    bufs: Vec<Buf>,
}

impl<'a, D: Device> FreeOnDrop<'a, D> {
    fn new(g: &'a GpuBackend<D>) -> Self {
        FreeOnDrop { g, bufs: Vec::new() }
    }
    fn alloc(&mut self, bytes: usize) -> Buf {
        let b = self.g.dev.alloc(bytes);
        self.bufs.push(b);
        b
    }
    fn upload(&mut self, data: &[u8]) -> Buf {
        let b = self.alloc(data.len().max(1));
        self.g.dev.write(b, data);
        // The ONE accounting site: every successful transfer, single or grouped.
        self.g.stats.bytes_uploaded.set(self.g.stats.bytes_uploaded.get() + data.len() as u64);
        b
    }
    fn take(&mut self) -> Vec<Buf> {
        std::mem::take(&mut self.bufs)
    }
}

impl<D: Device> Drop for FreeOnDrop<'_, D> {
    fn drop(&mut self) {
        for b in self.bufs.drain(..) {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.g.dev.free(b)));
            if let Err(p) = r {
                self.g.retired.set(true);
                if !std::thread::panicking() {
                    std::panic::resume_unwind(p);
                }
            }
        }
    }
}

/// Buffers in host memory, each kernel's result computed by the machine's own row functions: the bookkeeping check.
///
/// **Its fault seed**: with `K3Q_GPU_HOST_FAULT_AT=<n>`, its n-th memory call (alloc, free, write or read,
/// counted from 1; a kernel reads and writes through them) and EVERY later one fail as a driver error does, through
/// [`ok`]: a broken device stays broken. Unset, nothing fails.
pub struct HostDevice {
    bufs: RefCell<Vec<Option<Vec<u8>>>>,
    calls: Rc<Cell<u64>>,
    fault_at: Option<u64>,
    /// A ONE-shot fault ([`HostDevice::get_one_shot_fault_slot`]): that memory call fails and later ones succeed
    /// (a device that recovers), unlike `K3Q_GPU_HOST_FAULT_AT`'s.
    once: Rc<Cell<Option<u64>>>,
    mem: Rc<HostMemory>,
}

impl<D: Device> Drop for GpuBackend<D> {
    fn drop(&mut self) {
        // The cuBLAS handle is the context's child: destroy it BEFORE the device, whose context it uses (the fields'
        // own order would drop the device context first, then the handle). With several cards, bind this one's first.
        if self.fp64.is_some() {
            self.dev.bind();
        }
        drop(self.fp64.take());
    }
}

/// The host device's memory, shared (it stays readable after the device moves into a backend): the bytes in live
/// buffers now, and the most there have been (a test resets `peak` to measure one run).
#[derive(Default)]
pub struct HostMemory {
    pub live: Cell<usize>,
    pub peak: Cell<usize>,
}

impl Default for HostDevice {
    fn default() -> HostDevice {
        HostDevice { bufs: RefCell::default(), calls: Rc::new(Cell::new(0)), fault_at: None, once: Rc::default(), mem: Rc::default() }
    }
}

impl HostDevice {
    /// TESTING: a host device whose `n`-th memory call, and every later one, fails (the CLI's `K3Q_GPU_HOST_FAULT_AT`;
    /// The library reads no environment).
    pub fn fail_from(n: u64) -> HostDevice {
        HostDevice { fault_at: Some(n), ..HostDevice::default() }
    }
}

impl HostDevice {
    /// The count of its memory calls (alloc, free, write, read), shared: it stays readable after the device moves
    /// into a backend.
    pub fn calls(&self) -> Rc<Cell<u64>> {
        self.calls.clone()
    }

    /// Its memory's live and peak bytes ([`HostMemory`]), shared.
    pub fn memory(&self) -> Rc<HostMemory> {
        self.mem.clone()
    }

    /// The one-shot fault's SLOT, shared: set it to `Some(n)` and memory call `n` alone fails, as a driver error does.
    pub fn get_one_shot_fault_slot(&self) -> Rc<Cell<Option<u64>>> {
        self.once.clone()
    }

    /// One memory call: counted, and failed as a driver error from the seeded call on.
    fn tick(&self) {
        let n = self.calls.get() + 1;
        self.calls.set(n);
        if self.once.get() == Some(n) {
            self.once.set(None);
            ok::<()>(Err(format!("host device: the seeded one-shot fault (memory call {n})")));
        }
        if self.fault_at.is_some_and(|f| n >= f) {
            ok::<()>(Err(format!("host device: the seeded device fault (memory call {n}, K3Q_GPU_HOST_FAULT_AT)")));
        }
    }
}

impl HostDevice {
    /// The machine's own `mxfp4_row_dot` per row over the doubled codes or the packed bytes at `codes` (K3A's and K3PDA's
    /// results), its alignment Sites folded into the two words.
    #[allow(clippy::too_many_arguments)]
    fn compute_mxfp4_rows(&self, packed: bool, codes: Buf, w_se: Buf, ahat: Buf, x_se: Buf, rows: usize, cols: usize, dots: Buf, e_acc: Buf,
                  spread: Buf, hits: Buf) {
        let nb = cols / 32;
        let w = if packed {
            Mxfp4Tensor::from_packed(vec![rows, cols], rows, cols, self.read(codes, rows * cols / 2), vec_of(&self.read(w_se, 2 * rows * nb)))
        } else {
            Mxfp4Tensor::from_doubled(vec![rows, cols], rows, cols, vec_of::<i8>(&self.read(codes, rows * cols)), vec_of(&self.read(w_se, 2 * rows * nb)))
        };
        let x = Mxfp8Vec { ahat: vec_of(&self.read(ahat, 4 * cols)), scale_exps: vec_of(&self.read(x_se, 2 * nb)) };
        let mut sites = kanonic_machine::sites::Sites::new();
        let (d, e): (Vec<i64>, Vec<i32>) = (0..rows)
            .map(|r| kanonic_machine::ops::mxfp4_row_dot(&w, &x, r, kanonic_machine::ops::MXFP4_DMAX, &mut sites))
            .unzip();
        self.write(dots, bytes_of(&d));
        self.write(e_acc, bytes_of(&e));
        let sp = u32::from_le_bytes(self.read(spread, 4).try_into().unwrap()).max(sites.max_align_spread);
        let h = u64::from_le_bytes(self.read(hits, 8).try_into().unwrap()) + sites.align_clamp_hits;
        self.write(spread, &sp.to_le_bytes());
        self.write(hits, &h.to_le_bytes());
    }
}

impl Device for HostDevice {
    fn name(&self) -> String {
        "host (the bookkeeping check)".to_string()
    }
    fn alloc(&self, bytes: usize) -> Buf {
        self.tick();
        self.mem.live.set(self.mem.live.get() + bytes);
        self.mem.peak.set(self.mem.peak.get().max(self.mem.live.get()));
        let mut b = self.bufs.borrow_mut();
        b.push(Some(vec![0u8; bytes]));
        ((b.len() - 1) as Buf) << HOST_SHIFT
    }
    fn free(&self, b: Buf) {
        self.tick();
        let (i, off) = host_split(b);
        assert_eq!(off, 0, "host device: a slice freed");
        let gone = self.bufs.borrow_mut()[i].take().expect("host device: a buffer freed twice");
        self.mem.live.set(self.mem.live.get() - gone.len());
    }
    fn write(&self, b: Buf, data: &[u8]) {
        self.tick();
        let (i, off) = host_split(b);
        let mut bufs = self.bufs.borrow_mut();
        let buf = bufs[i].as_mut().expect("a live buffer");
        assert!(off + data.len() <= buf.len(), "host device: {} bytes written at {off} into a {}-byte buffer", data.len(), buf.len());
        buf[off..off + data.len()].copy_from_slice(data);
    }
    fn read(&self, b: Buf, bytes: usize) -> Vec<u8> {
        self.tick();
        let (i, off) = host_split(b);
        let bufs = self.bufs.borrow();
        let buf = bufs[i].as_ref().expect("a live buffer");
        assert!(off + bytes <= buf.len(), "host device: {bytes} bytes read at {off} from a {}-byte buffer", buf.len());
        buf[off..off + bytes].to_vec()
    }
    fn copy(&self, dst: Buf, src: Buf, bytes: usize) {
        let v = self.read(src, bytes);
        self.write(dst, &v);
    }
    fn k1(&self, q: Buf, x: Buf, rows: usize, cols: usize, dots: Buf) {
        let qv: Vec<i16> = vec_of(&self.read(q, 2 * rows * cols));
        let xv: Vec<i32> = vec_of(&self.read(x, 4 * cols));
        let out: Vec<i64> = (0..rows)
            .map(|r| qv[r * cols..(r + 1) * cols].iter().zip(&xv).map(|(&a, &b)| a as i64 * b as i64).sum())
            .collect();
        self.write(dots, bytes_of(&out));
    }
    /// The machine's own `ops::mla_attention_core` over the mirror's rows on the device (the mirror's plumbing checked).
    fn k18(&self, q: Buf, q_e: i32, att: Buf, t: usize, kp: Buf, kr: Buf, v: Buf, gate: Buf, dims: (usize, usize, usize, usize), p: usize,
           scale: i64, _exp_t: Buf, gated: Buf, obs: Buf, luts: &Luts) {
        let (h_n, dn, dr, dvh) = dims;
        let rows = |b: Buf, w: usize| -> Vec<Vec<i32>> {
            let flat: Vec<i32> = vec_of(&self.read(b, 4 * p * w));
            flat.chunks(w.max(1)).take(p).map(|r| r.to_vec()).collect()
        };
        let (kpr, krr, vr) = (rows(kp, h_n * dn), rows(kr, dr), rows(v, h_n * dvh));
        let qv: Vec<i32> = vec_of(&self.read(q, 4 * h_n * (dn + dr)));
        let av: Vec<usize> = vec_of::<i32>(&self.read(att, 4 * t)).into_iter().map(|a| a as usize).collect();
        let gv: Vec<u16> = vec_of(&self.read(gate, 2 * h_n * dvh));
        let mut sites = Sites::new();
        let x = kanonic_machine::ops::MlaCoreIn { q: &qv, q_e, att: &av, k_pass: &kpr, k_rot: &krr, v: &vr, gate: &gv };
        let (g, sat, amax) = kanonic_machine::ops::mla_attention_core(&x, dims, scale, luts, &mut sites);
        self.write(gated, bytes_of(&g));
        // the totals in head 0's words (the caller sums and maxes over the heads)
        let mut w = vec![0u64; 4 * h_n];
        w[0] = amax as u64;
        w[1] = sites.lut_domain_clamp;
        w[2] = sat;
        self.write(obs, bytes_of(&w));
    }
    /// The machine's own `ops::dsa_score_checked` over the mirror's keys on the device (the mirror's plumbing checked).
    fn k19(&self, q: Buf, w: Buf, keys: Buf, n: usize, heads: usize, d: usize, scores: Buf, err: Buf) {
        let wide = |v: Vec<i32>| v.into_iter().map(|x| x as i64).collect::<Vec<i64>>();
        let qv = wide(vec_of(&self.read(q, 4 * heads * d)));
        let wv = wide(vec_of(&self.read(w, 4 * heads)));
        let kv: Vec<i32> = vec_of(&self.read(keys, 4 * n * d));
        let mut bad = 0u64;
        let s: Vec<i64> = kv
            .chunks(d.max(1))
            .take(n)
            .map(|k| {
                kanonic_machine::ops::dsa_score_checked(&qv, &wv, &wide(k.to_vec()), heads, d).unwrap_or_else(|| {
                    bad += 1;
                    0
                })
            })
            .collect();
        self.write(scores, bytes_of(&s));
        self.write(err, bytes_of(&[bad]));
    }
    /// The balanced digits of every mantissa (the kernel's rule, `k3q_ahat_digits`), in k3q_planes' layout; the host
    /// device never marks a group (K3PDA's two-plane form of a group divided by 8 is the card's alone).
    fn planes(&self, ahat: Buf, n: usize, vecs: usize, out: Buf) {
        let a: Vec<i32> = vec_of(&self.read(ahat, 4 * n * vecs));
        let nw = n / 4;
        let mut w = vec![0u32; 3 * nw * vecs];
        for v in 0..vecs {
            for q in 0..nw {
                for k in 0..4 {
                    let x = a[v * n + 4 * q + k];
                    let a0 = ((x + 128) & 255) - 128;
                    let r = (x - a0) >> 8;
                    let a1 = ((r + 128) & 255) - 128;
                    let a2 = (r - a1) >> 8;
                    for (p, d) in [a0, a1, a2].into_iter().enumerate() {
                        w[v * 3 * nw + p * nw + q] |= ((d as i8) as u8 as u32) << (8 * k);
                    }
                }
            }
        }
        self.write(out, bytes_of(&w));
    }
    /// Â rebuilt from ONE vector's planes (a0 + 2^8·a1 + 2^16·a2), then `k3a`'s twin: a wrong planes offset or layout in
    /// the chain shows as a wrong product here.
    fn k3pda(&self, codes: Buf, w_se: Buf, planes: Buf, x_se: Buf, rows: usize, cols: usize, dots: Buf, e_acc: Buf, spread: Buf,
             hits: Buf) {
        let nw = cols / 4;
        let w: Vec<u32> = vec_of(&self.read(planes, 4 * 3 * nw));
        let digit = |p: usize, i: usize| ((w[p * nw + i / 4] >> (8 * (i % 4))) as u8 as i8) as i32;
        let ahat: Vec<i32> = (0..cols).map(|i| digit(0, i) + 256 * digit(1, i) + 65536 * digit(2, i)).collect();
        let ab = self.alloc(4 * cols);
        self.write(ab, bytes_of(&ahat));
        self.compute_mxfp4_rows(true, codes, w_se, ab, x_se, rows, cols, dots, e_acc, spread, hits);
        self.free(ab);
    }
    /// The machine's own `mxfp4_row_dot` per row over doubled codes, its alignment Sites folded into the two words.
    fn k3a(&self, codes: Buf, w_se: Buf, ahat: Buf, x_se: Buf, rows: usize, cols: usize, dots: Buf, e_acc: Buf, spread: Buf, hits: Buf) {
        self.compute_mxfp4_rows(false, codes, w_se, ahat, x_se, rows, cols, dots, e_acc, spread, hits);
    }
    /// The machine's own conversions per expert (the bookkeeping check: the slices, the order, the wiring).
    fn moe_middle(&self, gd: Buf, gg: Buf, ud: Buf, ug: Buf, n: usize, experts: usize, luts: &Luts, _tables: [Buf; 3],
                  _w: &MidWork, ahat: Buf, se: Buf) -> Option<Sites> {
        let mut sites = Sites::new();
        let nb = n / 32;
        for k in 0..experts {
            let rows = |d: Buf, g: Buf| RawRows {
                dots: vec_of(&self.read(d + (8 * k * n) as Buf, 8 * n)),
                grids: vec_of(&self.read(g + (4 * k * n) as Buf, 4 * n)),
            };
            let ga = rows(gd, gg).to_af1(&mut sites);
            let ua = rows(ud, ug).to_af1(&mut sites);
            let g9 = af1_to_q69(&ga, &mut sites);
            let u9 = af1_to_q69(&ua, &mut sites);
            let a8 = af1_to_mxfp8(&af1_store_i64(&situ_glu(&g9, &u9, luts), -21, &mut sites), &mut sites);
            self.write(ahat + (4 * k * n) as Buf, bytes_of(&a8.ahat));
            self.write(se + (2 * k * nb) as Buf, bytes_of(&a8.scale_exps));
        }
        Some(sites)
    }
    /// The machine's own ops::kda_head_step per head, on the state held in this device's buffer (the residency
    /// bookkeeping check: the state uploaded once, updated in place, brought back on sync).
    fn k6(&self, st: Buf, dk: usize, dv: usize, heads: usize, alpha: Buf, beta: Buf, k: Buf, q: Buf, v: Buf, o: Buf,
          amax: Buf, sat: Buf) {
        let n = dk * dv;
        let (al, be): (Vec<u16>, Vec<u16>) = (vec_of(&self.read(alpha, 2 * heads * dk)), vec_of(&self.read(beta, 2 * heads)));
        let (kk, qq): (Vec<i16>, Vec<i16>) = (vec_of(&self.read(k, 2 * heads * dk)), vec_of(&self.read(q, 2 * heads * dk)));
        let vv: Vec<i32> = vec_of(&self.read(v, 4 * heads * dv));
        let (mut os, mut ams, mut sats) = (Vec::with_capacity(heads * dv), Vec::with_capacity(heads), Vec::with_capacity(heads));
        for h in 0..heads {
            let mut s: Vec<i32> = vec_of(&self.read(st + (4 * h * n) as Buf, 4 * n));
            let mut c = 0u64;
            let (oh, a) = kda_head_step(&mut s, dk, dv, &al[h * dk..(h + 1) * dk], be[h], &kk[h * dk..(h + 1) * dk],
                                        &qq[h * dk..(h + 1) * dk], &vv[h * dv..(h + 1) * dv], &mut |_: &mut [i32]| {},
                                        &mut |_: &mut [i64]| {}, &mut c);
            self.write(st + (4 * h * n) as Buf, bytes_of(&s));
            os.extend(oh);
            ams.push(a);
            sats.push(c);
        }
        self.write(o, bytes_of(&os));
        self.write(amax, bytes_of(&ams));
        self.write(sat, bytes_of(&sats));
    }
    /// The machine's own `RawRows::to_af1` per vector (the bookkeeping check: the slices, the order, the wiring).
    fn to_af1_batch(&self, dots: Buf, grids: Buf, n: usize, vecs: usize, out: Buf, obs: &Af1Obs) -> Option<Sites> {
        let mut sites = Sites::new();
        let mut bases = Vec::with_capacity(vecs);
        for k in 0..vecs {
            let raw = RawRows {
                dots: vec_of(&self.read(dots + (8 * k * n) as Buf, 8 * n)),
                grids: vec_of(&self.read(grids + (4 * k * n) as Buf, 4 * n)),
            };
            let a = raw.to_af1(&mut sites);
            self.write(out + (4 * k * n) as Buf, bytes_of(&a.vals));
            bases.push(a.e);
        }
        self.write(obs.base, bytes_of(&bases));
        Some(sites)
    }
    /// The machine's own `rmsnorm` and `kf19_scale_q115` per head (the bookkeeping check: the slices and the wiring).
    fn k8(&self, o: Buf, dv: usize, heads: usize, e: i32, w: Buf, e_w: i32, gate: Buf, on: Buf, gated: Buf, _obs: Buf,
          _errs: Buf, site: &str) -> Option<(Sites, u64)> {
        let ov: Vec<i64> = vec_of(&self.read(o, 8 * heads * dv));
        let gv: Vec<i64> = vec_of(&self.read(gate, 8 * heads * dv));
        let wq: Vec<i16> = vec_of(&self.read(w, 2 * dv));
        let wt = Int16Tensor { shape: vec![dv], rows: 1, cols: dv, q: wq, e_rows: vec![e_w], per_tensor: true };
        let (mut sites, mut gsat) = (Sites::new(), 0u64);
        let (mut on_all, mut gt_all) = (Vec::with_capacity(heads * dv), Vec::with_capacity(heads * dv));
        for h in 0..heads {
            let n = rmsnorm(&ov[h * dv..(h + 1) * dv], e, &wt, site, &mut sites);
            gt_all.extend((0..dv).map(|j| kf19_scale_q115(n[j], gv[h * dv + j], &mut gsat)));
            on_all.extend(n);
        }
        self.write(on, bytes_of(&on_all));
        self.write(gated, bytes_of(&gt_all));
        Some((sites, gsat))
    }
    /// The machine's own functions, composed as `Model::kda_step` composes them (the bookkeeping check: the buffers, the
    /// window slots, the wiring).
    fn k9(&self, heads: usize, dk: usize, ring: usize, _block: u32, b: &KdaPrepBufs, c: &KdaPrepConsts, luts: &Luts) -> Option<Sites> {
        let d = heads * dk;
        let cur: Vec<i32> = vec_of(&self.read(b.cur, 12 * d));
        let cb: Vec<i32> = vec_of(&self.read(b.cur_base, 12));
        let mut win: Vec<i32> = vec_of(&self.read(b.win, 36 * d));
        let mut wb: Vec<i32> = vec_of(&self.read(b.win_base, 36));
        let taps: Vec<i16> = vec_of(&self.read(b.taps, 24 * d));
        let slot = |i: usize| (ring + i) % 3;
        let af1 = |p: usize, i: usize| Af1 { vals: win[(p * 3 + slot(i)) * d..(p * 3 + slot(i) + 1) * d].to_vec(), e: wb[p * 3 + slot(i)] };
        let windows: Vec<[Af1; 3]> = (0..3).map(|p| [af1(p, 0), af1(p, 1), af1(p, 2)]).collect();
        let curs: Vec<Af1> = (0..3).map(|p| Af1 { vals: cur[p * d..(p + 1) * d].to_vec(), e: cb[p] }).collect();
        let tap = |p: usize| Int16Tensor { shape: vec![d, 1, 4], rows: 1, cols: 4 * d, q: taps[p * 4 * d..(p + 1) * 4 * d].to_vec(), e_rows: vec![c.ew[p]], per_tensor: true };
        let mut sites = Sites::new();
        let (q_ex, gq) = conv4_silu_exact(&windows[0], &curs[0], &tap(0), luts, &mut sites);
        let (k_ex, gk) = conv4_silu_exact(&windows[1], &curs[1], &tap(1), luts, &mut sites);
        let v = conv4_silu(&windows[2], &curs[2], &tap(2), luts, &mut sites);
        let zraw = RawRows { dots: vec_of(&self.read(b.zdots, 8 * d)), grids: vec_of(&self.read(b.zgrids, 4 * d)) };
        let dt = Int16Tensor { shape: vec![d], rows: 1, cols: d, q: vec_of(&self.read(b.dt, 2 * d)), e_rows: vec![c.e_dt], per_tensor: true };
        let exp_a: Vec<i16> = vec_of(&self.read(b.exp_a, 2 * heads));
        let z9 = kda_z9(&zraw, &dt, &mut sites);
        let alpha = kda_alpha(&z9, &exp_a, heads, dk, c.branch_a, luts, &mut sites);
        let braw = RawRows { dots: vec_of(&self.read(b.bdots, 8 * heads)), grids: vec_of(&self.read(b.bgrids, 4 * heads)) };
        let beta = kda_beta(&braw, heads, luts, &mut sites);
        let (mut qn, mut kn) = (vec![0i16; d], vec![0i16; d]);
        for h in 0..heads {
            let qh = l2norm_q015_exact(&q_ex[h * dk..(h + 1) * dk], gq, &mut sites);
            let kh = l2norm_q015_exact(&k_ex[h * dk..(h + 1) * dk], gk, &mut sites);
            for j in 0..dk {
                qn[h * dk + j] = kanonic_machine::fx::mulh_rne(qh[j] as i64, c.q_scale, 15) as i16;
                kn[h * dk + j] = kh[j];
            }
        }
        sites.observe_amax_int("kda_v_stored", v.iter().map(|x| x.unsigned_abs() as i64).max().unwrap_or(0), CONV_SILU_GRID);
        let g = Af1 { vals: vec_of(&self.read(b.gvals, 4 * d)), e: vec_of::<i32>(&self.read(b.gbase, 4))[0] };
        let gate: Vec<i64> = sig_gate_q115(&g, luts, &mut sites).iter().map(|&x| x as i64).collect();
        for p in 0..3 {
            win[(p * 3 + slot(0)) * d..(p * 3 + slot(0) + 1) * d].copy_from_slice(&cur[p * d..(p + 1) * d]);
            wb[p * 3 + slot(0)] = cb[p];
        }
        self.write(b.win, bytes_of(&win));
        self.write(b.win_base, bytes_of(&wb));
        self.write(b.alpha, bytes_of(&alpha));
        self.write(b.beta, bytes_of(&beta));
        self.write(b.qn, bytes_of(&qn));
        self.write(b.kn, bytes_of(&kn));
        self.write(b.v, bytes_of(&v));
        self.write(b.gate, bytes_of(&gate));
        Some(sites)
    }
    fn k11(&self, entries: Buf, nent: usize, n: usize, w: Buf, e_w: i32, _exp_t: Buf, out: Buf, _obs: Buf, _errs: Buf, luts: &Luts) -> Option<Sites> {
        let all: Vec<i64> = vec_of(&self.read(entries, 8 * nent * n));
        let rows: Vec<&[i64]> = (0..nent).map(|i| &all[i * n..(i + 1) * n]).collect();
        let wq: Vec<i16> = vec_of(&self.read(w, 2 * n));
        let wt = Int16Tensor { shape: vec![n], rows: 1, cols: n, q: wq, e_rows: vec![e_w], per_tensor: true };
        let mut sites = Sites::new();
        let o = mix_entries(&rows, &wt, luts, &mut sites);
        self.write(out, bytes_of(&o));
        Some(sites)
    }
    fn k12(&self, src: Buf, dst: Buf, a: Buf, a_base: Buf, n: usize, zero_first: bool, _grid: u32, _obs: Buf, _errs: Buf) -> Option<Sites> {
        let mut pv: Vec<i64> = if zero_first { vec![0; n] } else { vec_of(&self.read(src, 8 * n)) };
        let av = Af1 { vals: vec_of(&self.read(a, 4 * n)), e: vec_of::<i32>(&self.read(a_base, 4))[0] };
        let mut sites = Sites::new();
        kanonic_machine::model::Model::add_af1_into_p(&mut pv, &av, &mut sites);
        self.write(dst, bytes_of(&pv));
        Some(sites)
    }
    fn k13(&self, dots: Buf, grids: Buf, bias: Buf, n: usize, k: usize, renorm: bool, _sig: Buf, r: Buf, sel: Buf, w: Buf,
           _obs: Buf, _errs: Buf, luts: &Luts) -> Option<Sites> {
        let (dv, gv, bv): (Vec<i64>, Vec<i32>, Vec<i64>) = (vec_of(&self.read(dots, 8 * n)), vec_of(&self.read(grids, 4 * n)), vec_of(&self.read(bias, 8 * n)));
        let mut sites = Sites::new();
        let rv: Vec<i64> = (0..n)
            .map(|i| {
                let (x, c) = router_score(dv[i], gv[i], luts);
                sites.lut_domain_clamp += c as u64;
                x
            })
            .collect();
        let s = router_select(&rv, &bv, k);
        let wv = router_weights(&rv, &s, renorm);
        let s32: Vec<i32> = s.iter().map(|&i| i as i32).collect();
        self.write(r, bytes_of(&rv));
        self.write(sel, bytes_of(&s32));
        self.write(w, bytes_of(&wv));
        Some(sites)
    }
    fn k14(&self, w: Buf, vals: Buf, bases: Buf, k: usize, dim: usize, combine: bool, _acc: Buf, out: Buf, _obs: Buf, _errs: Buf) -> Option<Sites> {
        let all: Vec<i32> = vec_of(&self.read(vals, 4 * k * dim));
        let bs: Vec<i32> = vec_of(&self.read(bases, 4 * k));
        let outs: Vec<Af1> = (0..k).map(|i| Af1 { vals: all[i * dim..(i + 1) * dim].to_vec(), e: bs[i] }).collect();
        let mut sites = Sites::new();
        let a = if combine {
            moe_combine(&outs[0], &outs[1], &mut sites)
        } else {
            let wv: Vec<i64> = vec_of(&self.read(w, 8 * k));
            moe_aggregate(&wv, &outs, dim, &mut sites)
        };
        self.write(out, bytes_of(&a.vals));
        // The output's base, where the GPU leaves it (obs word 4): the host device writes it there too.
        self.write(_obs + 32, &(a.e as u32 as u64).to_le_bytes());
        Some(sites)
    }
    fn k16(&self, vals: Buf, base: Buf, n: usize, _grid: u32, ahat: Buf, se: Buf, _obs: Buf) -> Option<Sites> {
        let x = Af1 { vals: vec_of(&self.read(vals, 4 * n)), e: vec_of::<i32>(&self.read(base, 4))[0] };
        let mut sites = Sites::new();
        let m = af1_to_mxfp8(&x, &mut sites);
        self.write(ahat, bytes_of(&m.ahat));
        self.write(se, bytes_of(&m.scale_exps));
        Some(sites)
    }
    fn k17(&self, vals: Buf, base: Buf, n: usize, w: Buf, e_w: i32, _scratch: Buf, out: Buf, _obs: Buf, _errs: Buf, weight: &str,
           site: &str) -> Option<Sites> {
        let x = Af1 { vals: vec_of(&self.read(vals, 4 * n)), e: vec_of::<i32>(&self.read(base, 4))[0] };
        let wt = Int16Tensor { shape: vec![n], rows: 1, cols: n, q: vec_of(&self.read(w, 2 * n)), e_rows: vec![e_w], per_tensor: true };
        let mut sites = Sites::new();
        let o = rmsnorm_af1(&x, &wt, weight, site, &mut sites);
        self.write(out, bytes_of(&o));
        Some(sites)
    }
    /// The machine's own conversions of `mlp_bf16` per vector (the bookkeeping check: the slices and the wiring).
    fn k5d(&self, gd: Buf, gg: Buf, ud: Buf, ug: Buf, n: usize, vecs: usize, luts: &Luts, _tables: [Buf; 3], _w: &MidWork,
           aa: Buf, abase: Buf) -> Option<Sites> {
        let mut sites = Sites::new();
        let mut bases = Vec::with_capacity(vecs);
        for k in 0..vecs {
            let rows = |d: Buf, g: Buf| RawRows {
                dots: vec_of(&self.read(d + (8 * k * n) as Buf, 8 * n)),
                grids: vec_of(&self.read(g + (4 * k * n) as Buf, 4 * n)),
            };
            let ga = rows(gd, gg).to_af1(&mut sites);
            let ua = rows(ud, ug).to_af1(&mut sites);
            let g9 = af1_to_q69(&ga, &mut sites);
            let u9 = af1_to_q69(&ua, &mut sites);
            let a = af1_store_i64(&situ_glu(&g9, &u9, luts), -21, &mut sites);
            self.write(aa + (4 * k * n) as Buf, bytes_of(&a.vals));
            bases.push(a.e);
        }
        self.write(abase, bytes_of(&bases));
        Some(sites)
    }
    fn grids_from_base(&self, e_rows: Buf, base: Buf, n: usize, out: Buf) {
        let e: Vec<i32> = vec_of(&self.read(e_rows, 4 * n));
        let b: Vec<i32> = vec_of(&self.read(base, 4));
        let g: Vec<i32> = e.iter().map(|&x| x + b[0]).collect();
        self.write(out, bytes_of(&g));
    }
    /// The machine's own `RawRows::to_af1` (the bookkeeping check of the wiring; the partials are not used here).
    fn k2m(&self, dots: Buf, grids: Buf, n: usize, _g: usize, _p: &K2mParts, out: Buf, obs: &Af1Obs) -> Option<Sites> {
        let raw = RawRows { dots: vec_of(&self.read(dots, 8 * n)), grids: vec_of(&self.read(grids, 4 * n)) };
        let mut sites = Sites::new();
        let a = raw.to_af1(&mut sites);
        self.write(out, bytes_of(&a.vals));
        self.write(obs.base, bytes_of(&[a.e]));
        Some(sites)
    }
    /// The machine's own `RawRows::to_af1` per vector, as `to_af1_batch` (the partials are not used here).
    fn k2mb(&self, dots: Buf, grids: Buf, n: usize, vecs: usize, _g: usize, _p: &K2mParts, out: Buf, obs: &Af1Obs) -> Option<Sites> {
        self.to_af1_batch(dots, grids, n, vecs, out, obs)
    }
    /// The machine's own conversions from the stored g and u (af1_to_q69, situ_glu, af1_store_i64 at −21).
    fn mid_passes(&self, ga: Buf, gbase: Buf, ua: Buf, ubase: Buf, n: usize, _g: usize, luts: &Luts, _tables: [Buf; 3],
                  m: &MidPasses) -> Option<Sites> {
        let rd = |v: Buf, b: Buf| Af1 { vals: vec_of(&self.read(v, 4 * n)), e: vec_of::<i32>(&self.read(b, 4))[0] };
        let (gaf, uaf) = (rd(ga, gbase), rd(ua, ubase));
        let mut sites = Sites::new();
        let g9 = af1_to_q69(&gaf, &mut sites);
        let u9 = af1_to_q69(&uaf, &mut sites);
        let a = af1_store_i64(&situ_glu(&g9, &u9, luts), -21, &mut sites);
        self.write(m.aa, bytes_of(&a.vals));
        self.write(m.abase, bytes_of(&[a.e]));
        Some(sites)
    }
}

/// What the backend did, readable after it is handed to the model.
#[derive(Default, Debug)]
pub struct GpuStats {
    pub dense_calls: Cell<u64>,
    pub expert_calls: Cell<u64>,
    /// MoE middles served whole (batch 1, K5, batch 2); their products are in `expert_calls` too.
    pub mid_calls: Cell<u64>,
    /// Host tensors the MoE middle had to fetch (names the backend did not hold yet).
    pub host_fetches: Cell<u64>,
    /// KDA head steps served (K6, one a token a layer), and the state uploads and syncs they needed.
    pub kda_calls: Cell<u64>,
    pub kda_uploads: Cell<u64>,
    pub kda_syncs: Cell<u64>,
    /// KDA head norms and gates served (K8, one a token a layer).
    pub norm_calls: Cell<u64>,
    /// Dense MLPs served whole, chained on the device (K1, K5D, K1, K2B; the shared expert).
    pub shared_calls: Cell<u64>,
    /// The transfers the chained calls make (moe_experts, mlp_dense, kda_heads, kda_norm_gate): one write
    /// and one read each by design.
    pub transfers: Cell<u64>,
    pub declined: Cell<u64>,
    /// Whole KDA attentions run on the device.
    pub katt_calls: Cell<u64>,
    /// Whole KDA + MoE layers run on the device.
    pub layer_calls: Cell<u64>,
    /// FFN halves run on the device alone (MLA layers, and any MoE layer whose whole step declined).
    pub ffn_calls: Cell<u64>,
    /// Chunked KDA + MoE layer steps and the token-layers they covered; each token's layer is ALSO one
    /// whole-layer step in `layer_calls`, as the one-token step counts it.
    pub chunk_calls: Cell<u64>,
    pub chunk_tokens: Cell<u64>,
    /// The (token, slot) expert pairs run by the chunk's grouped expert chain.
    pub grouped_pairs: Cell<u64>,
    /// FFN halves run ALONE over a chunk (an MLA layer's, after its attention halves), and their
    /// token-layers.
    pub ffn_chunk_calls: Cell<u64>,
    pub ffn_chunk_tokens: Cell<u64>,
    /// Expert products taken by K3PDA (packed codes, the activation's byte planes, dp4a).
    pub dp4a_products: Cell<u64>,
    /// K3PDAM calls (one a batch of dp4a products) and the products they carried.
    pub k3pdam_calls: Cell<u64>,
    pub k3pdam_items: Cell<u64>,
    /// Expert batches launched from the router's ids on the device (K3PDAS: no mid-layer read).
    pub k3pdas_calls: Cell<u64>,
    /// With w2 placed: the slots whose w2 ran on a placement, and those served by a second placement.
    pub w2_placed_slots: Cell<u64>,
    pub w2_second_slots: Cell<u64>,
    /// Dense products split by rows over a sharded backend's cards ([`GpuBackend::with_shards`]).
    pub shard_products: Cell<u64>,
    /// Routed expert batches split by rows over a sharded backend's cards.
    pub shard_expert_batches: Cell<u64>,
    /// BF16 products grouped by their activation, one round trip a group.
    pub bf16_groups: Cell<u64>,
    /// BF16 products AF1-stored on the device where they were computed.
    pub bf16_stored: Cell<u64>,
    /// MLA attention cores on the device (K18), and the cache rows uploaded to their mirrors.
    pub mla_calls: Cell<u64>,
    pub mla_rows: Cell<u64>,
    /// MLA rows derived ON the device into their mirrors (`mla_append`, K22), and the mirrors grown on the device.
    pub mla_appends: Cell<u64>,
    pub mla_grows: Cell<u64>,
    /// MLA passes run on the device as ONE chain (`mla_front` + `mla_back`), and the score reads their selections made.
    pub mla_halves: Cell<u64>,
    pub mla_score_reads: Cell<u64>,
    /// The state tree's leaves hashed on the device (K24).
    pub leaf_hashes: Cell<u64>,
    /// The whole-layer step's residual rows: written from the host, and kept on the device (the pass's
    /// snapshots it already held, and a whole layer's input taken from the previous layer's output there).
    pub residual_rows_written: Cell<u64>,
    pub residual_rows_kept: Cell<u64>,
    /// DSA score sets on the device (K19), and the keys uploaded to their mirrors.
    pub dsa_calls: Cell<u64>,
    pub dsa_rows: Cell<u64>,
    /// Expert tensors evicted under the budget, the expert bytes resident now, and their peak after each
    /// insert's eviction pass (which the budget bounds).
    pub expert_evictions: Cell<u64>,
    pub expert_bytes: Cell<u64>,
    pub expert_bytes_peak: Cell<u64>,
    pub tensors_uploaded: Cell<u64>,
    pub bytes_uploaded: Cell<u64>,
    /// The per-kernel device timer (`--kernel-times 1` on a CUDA device), read at the end of a run.
    pub ktime: RefCell<Option<Rc<crate::cuda::KTimer>>>,
    /// The FP64 route: whether this backend holds it (`--gpu-fp64 1` on a device with FP64 and cuBLAS), every
    /// `cublasDgemm` call it made (its first-use check's included), and that check's verdict once it is made.
    pub fp64_enabled: Cell<bool>,
    pub fp64_dgemms: Cell<u64>,
    pub fp64_checked: Cell<Option<bool>>,
    /// The device-resident path's first-use check (a chunk's products from 512 tokens), once it is made.
    pub fp64_dev_checked: Cell<Option<bool>>,
}

impl GpuStats {
    /// What is said of the FP64 route after a run, when this backend holds it: its DGEMM calls and its first-use
    /// check. `None` without the route, so a run on the integer route says nothing of it.
    pub fn fp64_line(&self) -> Option<String> {
        if !self.fp64_enabled.get() {
            return None;
        }
        let check = match self.fp64_checked.get() {
            Some(true) => "passed",
            Some(false) => "REFUSED",
            None => "not reached",
        };
        let dev = match self.fp64_dev_checked.get() {
            Some(true) => "; the device-resident path's check passed",
            Some(false) => "; the device-resident path's check REFUSED",
            None => "",
        };
        Some(format!("FP64 route: {} DGEMM call(s); first-use check {check}{dev}", self.fp64_dgemms.get()))
    }
}

struct Resident {
    weights: Buf,
    w_se: Option<Buf>,
    rows: usize,
    cols: usize,
    packed: bool,
}

/// A grow-only device buffer.
#[derive(Default)]
struct Scratch {
    buf: Option<(Buf, usize)>,
}

/// Free every buffer of a set of scratch buffers, and forget them (the next `get` allocates).
fn release_scratch(dev: &dyn Device, set: &mut [Scratch]) {
    for s in set {
        if let Some((b, _)) = s.buf.take() {
            dev.free(b);
        }
    }
}

impl Scratch {
    /// A scratch buffer of at least `bytes`. A grow frees the old buffer through the backend's ownership rule: a
    /// failed free leaves the device possibly holding it, so the backend RETIRES before the failure is surfaced
    /// (`free_owned`'s rule, which `Scratch` cannot call because it holds only the device).
    fn get(&mut self, dev: &dyn Device, retired: &std::cell::Cell<bool>, bytes: usize) -> Buf {
        match self.buf {
            Some((b, capacity)) if capacity >= bytes => b,
            _ => {
                if let Some((b, _)) = self.buf.take() {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| dev.free(b)));
                    if let Err(p) = r {
                        retired.set(true);
                        if !std::thread::panicking() {
                            std::panic::resume_unwind(p);
                        }
                    }
                }
                let b = dev.alloc(bytes.max(1));
                self.buf = Some((b, bytes.max(1)));
                b
            }
        }
    }
}

/// The backend's routing, chosen by its CALLER (the library reads no environment; the CLI maps its flags
/// here). The default runs every kernel the backend has, on the integer route, with no expert budget. Turning a kernel
/// OFF never changes a value: each declines to the path below it. It is the A/B of a measurement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuOptions {
    /// The mid-layer kernels off.
    pub off_mid: bool,
    /// The KDA kernels off.
    pub off_kda: bool,
    /// The norm kernels off.
    pub off_norm: bool,
    /// The shared-expert kernels off.
    pub off_shared: bool,
    /// The KDA attention kernels off.
    pub off_katt: bool,
    /// The whole-layer device step off.
    pub off_layer: bool,
    /// The MLA kernels off.
    pub off_mla: bool,
    /// The DSA kernels off.
    pub off_dsa: bool,
    /// The chunked layer steps off (the KDA layer's, the MLA halves', the FFN halves').
    pub off_chunk: bool,
    /// The one-launch AF1 stores off (K2F, K2FB, K2FR): every store through K2M / K2MB's three launches.
    pub off_k2f: bool,
    /// The one-launch router off (K13F): `grids_from_base` and K13M's three launches.
    pub off_k13f: bool,
    /// The KDA recurrence's several-threads-a-column form off (K6P): K6, a thread a state column.
    pub off_k6p: bool,
    /// The device memory the experts may hold, in MiB (none: no budget).
    pub expert_budget_mb: Option<usize>,
    /// The opt-in FP64 dense route on a card with FP64 and cuBLAS.
    pub fp64: bool,
    /// TESTING: say each creation and destruction of the cuBLAS handle.
    pub say_lifetime: bool,
}

impl GpuOptions {
    /// Turn off the kernel family `name` (`mid`, `kda`, `norm`, `shared`, `katt`, `layer`, `mla`, `dsa`,
    /// `chunk`, `k2f`, `k13f`, `k6p`): `false` for a name it does not know.
    pub fn turn_off(&mut self, name: &str) -> bool {
        let f = match name {
            "mid" => &mut self.off_mid,
            "kda" => &mut self.off_kda,
            "norm" => &mut self.off_norm,
            "shared" => &mut self.off_shared,
            "katt" => &mut self.off_katt,
            "layer" => &mut self.off_layer,
            "mla" => &mut self.off_mla,
            "dsa" => &mut self.off_dsa,
            "chunk" => &mut self.off_chunk,
            "k2f" => &mut self.off_k2f,
            "k13f" => &mut self.off_k13f,
            "k6p" => &mut self.off_k6p,
            _ => return false,
        };
        *f = true;
        true
    }
}

/// The machine's matmuls on a [`Device`].
pub struct GpuBackend<D: Device> {
    dev: D,
    resident: RefCell<HashMap<String, Resident>>,
    scratch: RefCell<[Scratch; 5]>,
    stats: Rc<GpuStats>,
    /// `--gpu-off mid`: decline the whole MoE middle (an A/B switch: the model then runs the two batches).
    nomid: bool,
    /// An MLA mirror's least capacity in rows (256; a test lowers it to reach the growth path).
    mla_min_capacity: usize,
    /// `--gpu-off mla`: the MLA attention core declined alone (the step otherwise unchanged), for an A/B within one run.
    nomla: bool,
    /// `--gpu-off dsa`: the DSA scores declined alone, for an A/B within one run.
    nodsa: bool,
    /// The byte budget for resident EXPERT tensors (`None`: unlimited, nothing evicted), each expert entry's
    /// LRU stamp and size, and the current launch's epoch (entries stamped with it are pinned).
    expert_budget: Option<usize>,
    expert_lru: RefCell<HashMap<String, (u64, usize)>>,
    /// Each MoE layer's expert table (by its `block_sparse_moe.` prefix): `Some` once every routed expert of the layer
    /// is resident, with the count of uploaded tensors when it was last looked at (a `None` is looked at again only
    /// after more tensors were uploaded).
    expert_tables: RefCell<HashMap<String, (Option<ExpertTable>, u64)>>,
    /// The cards a sharded backend splits the FFN half's products over, besides its own device (card 0, the home card):
    /// empty for one card ([`GpuBackend::with_shards`]).
    shards: Vec<D>,
    /// Each card's resident row slice of a sharded matrix, by (name, card); card 0's on this backend's own device.
    shard_res: RefCell<HashMap<(String, usize), Buf>>,
    /// Each extra card's scratch: a product's input and its dots (0, 1); a routed batch's planes, values, scales and
    /// ids (2-5), its dots and grids (6-9), its alignment and error words (10).
    shard_scratch: RefCell<Vec<[Scratch; 11]>>,
    /// Each card's resident row slice of an expert tensor, by (name, card): codes, scale exponents, packed, and the whole
    /// tensor's rows and columns.
    shard_exp: RefCell<HashMap<(String, usize), (Buf, Buf, bool, usize, usize)>>,
    /// Each MoE layer's per-card expert tables (by its prefix), with the uploads counted when last looked at.
    shard_tables: RefCell<HashMap<String, (Option<(ExpertTable, Vec<Buf>)>, u64)>>,
    /// w2 PLACED whole on the cards instead of striped by rows: the experts given a second placement;
    /// `None`: striped. Each MoE layer's per-card placed tables, and the home card's scratch for its own slots.
    w2_twice: Option<std::collections::BTreeSet<usize>>,
    placed_tables: RefCell<HashMap<String, Vec<Buf>>>,
    w2p: RefCell<[Scratch; 6]>,
    epoch: Cell<u64>,
    /// The FP64 route (cuBLAS), when `--gpu-fp64 1` (`GpuOptions::fp64`) and the device has it; and its one-time self-test verdict.
    fp64: Option<crate::cublas::Cublas>,
    fp64_ok: Cell<Option<bool>>,
    /// The device-resident path's own first-use verdict (its output conversion is a kernel of its own).
    fp64_dev_ok: Cell<Option<bool>>,
    /// Set while [`GpuBackend::release_all`] runs and cleared when it completes: a free that fails partway leaves it
    /// set, and the backend RETIRED: its maps were drained as it freed, so the device may still hold buffers no
    /// record names, and a later release could not free them. A retired backend refuses every later release, so the
    /// referee's next rule on it fails on the device and runs on the CPU (`kanonic_dispute::adjudicate`). Give the next
    /// ruling a fresh backend.
    retired: Cell<bool>,
    /// The SiTU-GLU tables (tanh4, sig, tanh25) on the device, uploaded on the first middle.
    tables: RefCell<Option<[Buf; 3]>>,
    /// The middle's buffers, grow-only: gd, gg, ud, ug, ga, ua, g9, u9, act, aa, ahat, se, w2 dots, w2 grids; then the
    /// packed buffer of what crosses the bus (`moe_experts`).
    mid: RefCell<[Scratch; 18]>,
    /// `--gpu-off kda`: decline the KDA heads (an A/B switch).
    nokda: bool,
    /// Each KDA layer's resident state (its buffer and its length in values), by layer.
    kda_state: RefCell<HashMap<usize, (Buf, usize)>>,
    /// Each KDA layer's slot record, `(tag, version)`: which state's content the slots (`kda_state`, `kwin`)
    /// hold. A state carries the same record while it owns them (`KdaLayerState::device_record`).
    kda_rec: RefCell<HashMap<usize, (u64, u64)>>,
    kda_tag: Cell<u64>,
    /// Grow-only, each PACKED: K6's buffer (`kda_packed`), then K8's (w, gate, errs, on, gated, obs).
    kda: RefCell<[Scratch; 2]>,
    /// `--gpu-off norm`: decline the KDA head norm and gate (an A/B switch).
    nonorm: bool,
    /// The (heads, dv) of the last `kda_heads` call, whose outputs K8 reads where K6 left them.
    last_kda: Cell<Option<(usize, usize)>>,
    /// `--gpu-off shared`: decline the chained dense MLP (an A/B switch).
    noshared: bool,
    /// The chained dense MLP's buffers, grow-only (`mlp_dense`): the packed buffer of what crosses the bus, then
    /// the products, stores, middle passes and K2M partials, which stay on the device.
    dense: RefCell<[Scratch; 14]>,
    /// Per KDA layer, its conv windows on the device (values, bases), the oldest slot, and d.
    kwin: RefCell<HashMap<usize, (Buf, Buf, usize, usize)>>,
    tables4: RefCell<Option<[Buf; 4]>>,
    katt: RefCell<[Scratch; 27]>,
    nokatt: bool,
    /// The layer step's buffers. The step is the DEFAULT (`--gpu-off layer`, or `with_layer_step(false)`,
    /// declines it). It was opt-in while it measured slower than the hybrid (6.7 against 5.65 ms/token at preloaded
    /// layer 1); with the fast division it measured 4.78 against the hybrid's 5.88 in ONE run on the same GPU.
    lstep: RefCell<[Scratch; 30]>,
    /// The chunked step's buffers (the layer's, and its KDA attention's), grow-only, sized by the chunk.
    lchunk: RefCell<[Scratch; 48]>,
    kchunk: RefCell<[Scratch; 32]>,
    /// The chunk's grouped expert chain's buffers.
    echunk: RefCell<[Scratch; 20]>,
    /// `--gpu-off chunk` (or `with_chunk(false)`): the chunked step declined, every token through the one-token step;
    /// an A/B within one run on a card.
    nochunk: bool,
    /// Each MLA layer's cache mirror (tag, rows held, capacity in rows, k_pass, k_rot, v) and its scratch
    /// (q, the set, the gate, gated, the words); the next tag.
    mla: RefCell<HashMap<usize, (u64, usize, usize, Buf, Buf, Buf)>>,
    mla_s: RefCell<[Scratch; 5]>,
    /// `mla_append`'s two blocks: the one written and read (c_kv, the observation words), the work (the norm's, the
    /// product's, the store's).
    mla_a: RefCell<[Scratch; 2]>,
    /// `mla_front` / `mla_back`'s blocks (the front's written-and-read words, its work, the back's) and what the front
    /// left for its back.
    mla_h: RefCell<[Scratch; 3]>,
    mla_pend: RefCell<Option<MlaPend>>,
    /// The whole-layer step's residual rows, kept for a token pass, and what they hold.
    lres: RefCell<Scratch>,
    lres_rec: Cell<ResidualRec>,
    mla_tag: Cell<u64>,
    /// Each DSA layer's key mirror (tag, rows held, capacity in rows, the keys) and its scratch (q, w,
    /// the scores, the error word). Tags come from `mla_tag` (unique across both mirrors).
    dsa: RefCell<HashMap<usize, (u64, usize, usize, Buf)>>,
    dsa_s: RefCell<[Scratch; 4]>,
    layer_step: bool,
}

/// The FP64 route's tiles, `(tokens, rows)`: the largest whose temporaries stay within the route's caps (the
/// weights' doubles and the activations' at most 1.6 GB, the products' at most 2 GB, as before), so a product of any
/// size runs in tiles instead of being refused. `None` only for an empty product or a row too wide for one tile.
pub(crate) fn fp64_tiles(t: usize, rows: usize, cols: usize) -> Option<(usize, usize)> {
    const OPERAND: u64 = 1_600_000_000;
    const PRODUCT: u64 = 2_000_000_000;
    if t == 0 || rows == 0 || cols == 0 || (cols as u64) * 8 > OPERAND {
        return None;
    }
    let per_operand = (OPERAND / (cols as u64 * 8)) as usize;
    let rt = rows.min(per_operand);
    let tt = t.min(per_operand).min((PRODUCT / (rt as u64 * 8)) as usize);
    (tt >= 1 && rt >= 1).then_some((tt, rt))
}

/// **The FP64 route is exact** while every partial sum of every dot stays below 2^53, where a double holds every integer:
/// `|Σ q·x| ≤ cols · 2^15 · max|x|` (int16 weights), checked from the activations' own largest magnitude before the route
/// is taken (it was a comment). With AF1's 22 bits, any width below 2^16 passes.
pub fn is_fp64_exact(xs: &[Af1], cols: usize) -> bool {
    let mx = xs.iter().flat_map(|x| x.vals.iter()).map(|v| v.unsigned_abs() as u128).max().unwrap_or(0);
    mx * (1u128 << 15) * (cols as u128) < (1u128 << 53)
}

/// **The FP64 route's bound from the formats alone**, for activations the host never reads: every AF1 value is
/// a KF19 value, at most `KF19_W_MAX = (2^15 − 1)·2^7` in magnitude, and the weights are int16, so every partial sum of a
/// dot is at most `cols · 2^15 · KF19_W_MAX`: exact in a double while that is below 2^53 (any width up to 2^16 and a
/// little past it). [`is_fp64_exact`] at the format's largest value, without reading a value.
pub fn fp64_exact_by_format(cols: usize) -> bool {
    (cols as u128) * (1u128 << 15) * (kanonic_machine::ops::KF19_W_MAX as u128) < (1u128 << 53)
}

/// The two operands of the FP64 route's `dgemm_nt`, in its documented order: A the activations (`T × cols`, column
/// major), B the weights (`cols × rows`: the row-major int16 matrix read column-major). One function, so the host
/// reference of the call ([`compute_dgemm_nt_reference`]) is fed exactly as the device is.
pub fn order_fp64_operands<T>(activations: T, weights: T) -> (T, T) {
    (activations, weights)
}

/// The dots of token `k` from the route's output (`C`, `T × rows`, column major: `(k, r)` at `k + r·T`).
pub fn read_fp64_dots(c: &[f64], t: usize, rows: usize, k: usize) -> Vec<i64> {
    (0..rows).map(|r| c[k + r * t] as i64).collect()
}

/// **cuBLAS's `dgemm(N, N, m = T, n = rows, k = cols, A, lda = T, B, ldb = cols, C, ldc = T)` on the host**, from its
/// documented column-major definition `C(i, j) = Σ_l A(i, l) · B(l, j)`, `A(i, l)` at `i + l·lda`: the reference the
/// route's operand order and read-back are tested against (no card here).
pub fn compute_dgemm_nt_reference(t: usize, rows: usize, cols: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; t * rows];
    for j in 0..rows {
        for i in 0..t {
            c[i + j * t] = (0..cols).map(|l| a[i + l * t] * b[l + j * cols]).sum();
        }
    }
    c
}

impl<D: Device> GpuBackend<D> {
    /// The FP64 route for one tensor over `xs` (cuBLAS DGEMM after the device conversions). Exact while every partial
    /// sum is < 2^53; the ONE-TIME self-test in `fp64_many` is what makes that a claim about this card, not about FP64.
    /// The shapes are capped so the three f64 operands fit a GPU's memory.
    fn fp64_run(&self, name: &str, w: &Int16Tensor, xs: &[Af1]) -> Option<Vec<RawRows>> {
        let cu = self.fp64.as_ref()?;
        let (t, rows, cols) = (xs.len(), w.rows, w.cols);
        if !is_fp64_exact(xs, cols) {
            return None;
        }
        // A product whose temporaries pass the caps is TILED over tokens and rows (each tile's dots are the
        // exact sums the whole product's are: every partial stays below 2^53, `is_fp64_exact`), not refused.
        let (tt, rt) = fp64_tiles(t, rows, cols)?;
        let (q16, _, _) = self.resident(name, rows, cols, || Resident {
            weights: self.upload(bytes_of(&w.q)),
            w_se: None,
            rows,
            cols,
            packed: false,
        });
        // The four temporaries belong to the guard from BEFORE the first alloc (a guard constructed after all four
        // would leak the ones before a failure at the 2nd/3rd/4th alloc); each buffer is
        // pushed as its alloc succeeds, and the normal end frees them all (a failed free retires and surfaces). Sized for
        // the largest tile.
        let mut _guard = FreeOnDrop::new(self);
        let qfd = _guard.alloc(rt * cols * 8);
        let xflat = _guard.alloc(tt * cols * 4);
        let xfd = _guard.alloc(tt * cols * 8);
        let cfd = _guard.alloc(tt * rt * 8);
        for x in xs {
            assert_eq!(x.vals.len(), cols, "GPU backend: dim mismatch for `{name}`");
        }
        let mut dots: Vec<Vec<i64>> = vec![vec![0i64; rows]; t];
        let mut t0 = 0usize;
        while t0 < t {
            let t1 = (t0 + tt).min(t);
            let n = t1 - t0;
            let mut flat: Vec<i32> = Vec::with_capacity(n * cols);
            for x in &xs[t0..t1] {
                flat.extend_from_slice(&x.vals);
            }
            self.dev.write(xflat, bytes_of(&flat));
            self.dev.i32_to_f64_cm(xflat, xfd, n, cols);
            let mut r0 = 0usize;
            while r0 < rows {
                let r1 = (r0 + rt).min(rows);
                let m = r1 - r0;
                self.dev.i16_to_f64(q16 + (2 * r0 * cols) as Buf, qfd, m * cols);
                // cuBLAS's A is the activations and its B the weights (`dgemm_nt`'s documented operands): they were passed
                // swapped, which no card could pass the self-test with (and which read past the activations' buffer).
                let (a, b) = order_fp64_operands(xfd, qfd);
                self.dev.bind();
                let st = cu.dgemm_nt(n, m, cols, a, b, cfd);
                self.dev.sync();
                if st != 0 {
                    eprintln!("FP64 route REFUSED: cuBLAS {}", crate::cublas::Cublas::status_name(st));
                    return None;
                }
                self.stats.fp64_dgemms.set(self.stats.fp64_dgemms.get() + 1);
                let c: Vec<f64> = vec_of(&self.dev.read(cfd, n * m * 8));
                for k in 0..n {
                    dots[t0 + k][r0..r1].copy_from_slice(&read_fp64_dots(&c, n, m, k));
                }
                r0 = r1;
            }
            t0 = t1;
        }
        self.stats.dense_calls.set(self.stats.dense_calls.get() + t as u64);
        Some(
            dots.into_iter()
                .zip(xs)
                .map(|(d, x)| RawRows { dots: d, grids: (0..rows).map(|r| w.e_rows[r] + x.e).collect() })
                .collect(),
        )
    }

    /// [`Self::fp64_run`] behind the one-time self-test: the first call runs ONE token through both the integer ALU (the
    /// host tensor) and the FP64 route, and refuses the route by name unless the dots and grids are equal. The verdict is
    /// cached; a refused route never runs again in the process.
    fn fp64_many(&self, name: &str, w: &Int16Tensor, xs: &[Af1]) -> Option<Vec<RawRows>> {
        self.fp64.as_ref()?;
        if self.fp64_ok.get().is_none() {
            let x0 = xs.first()?;
            let alu = kanonic_machine::ops::matmul_bf16(w, x0);
            let got = self.fp64_run(name, w, std::slice::from_ref(x0)).and_then(|mut v| v.pop());
            let ok = matches!(&got, Some(rr) if rr.dots == alu.dots && rr.grids == alu.grids);
            self.fp64_ok.set(Some(ok));
            self.stats.fp64_checked.set(Some(ok));
            if !ok {
                eprintln!("FP64 route REFUSED: its first dot differs from the integer ALU (the self-test)");
            }
        }
        if self.fp64_ok.get() != Some(true) {
            return None;
        }
        self.fp64_run(name, w, xs)
    }

    /// The backend over `dev` with the default options ([`GpuOptions::default`]: every kernel on, the integer route).
    pub fn new(dev: D) -> GpuBackend<D> {
        Self::build(dev, GpuOptions::default())
    }

    /// The backend over `dev` with the caller's routing (the library reads no environment).
    pub fn build(dev: D, opts: GpuOptions) -> GpuBackend<D> {
        let GpuOptions { off_mid: nomid, off_kda: nokda, off_norm: nonorm, off_shared: noshared, off_katt: nokatt, off_layer, off_mla: nomla,
                         off_dsa: nodsa, off_chunk: nochunk, off_k2f, off_k13f, off_k6p, expert_budget_mb, fp64: fp64_asked, say_lifetime } = opts;
        let layer_step = !off_layer;
        dev.set_fused_store(!off_k2f);
        dev.set_fused_router(!off_k13f);
        dev.set_k6p(!off_k6p);
        let expert_budget = expert_budget_mb.map(|mb| mb << 20);
        let ktimer = dev.ktimer();
        let fp64 = if dev.has_fp64() && fp64_asked {
            // The handle belongs to the context current at its creation: this device's.
            dev.bind();
            match crate::cublas::Cublas::open(say_lifetime) {
                Ok(c) => {
                    eprintln!("FP64 route enabled (cuBLAS); it will self-test against the integer ALU on first use");
                    Some(c)
                }
                Err(e) => {
                    eprintln!("FP64 route REFUSED: {e}");
                    None
                }
            }
        } else {
            None
        };
        let b = GpuBackend {
            dev,
            fp64,
            fp64_ok: Cell::new(None),
            fp64_dev_ok: Cell::new(None),
            retired: Cell::new(false),
            resident: RefCell::new(HashMap::new()),
            scratch: RefCell::new(Default::default()),
            stats: Rc::default(),
            nomid,
            mla_min_capacity: 256,
            nomla,
            nodsa,
            expert_budget,
            expert_lru: RefCell::new(HashMap::new()),
            expert_tables: RefCell::new(HashMap::new()),
            shards: Vec::new(),
            shard_res: RefCell::new(HashMap::new()),
            shard_scratch: RefCell::new(Vec::new()),
            shard_exp: RefCell::new(HashMap::new()),
            shard_tables: RefCell::new(HashMap::new()),
            w2_twice: None,
            placed_tables: RefCell::new(HashMap::new()),
            w2p: RefCell::new(std::array::from_fn(|_| Scratch::default())),
            epoch: Cell::new(0),
            tables: RefCell::new(None),
            mid: RefCell::new(Default::default()),
            nokda,
            kda_state: RefCell::new(HashMap::new()),
            kda_rec: RefCell::new(HashMap::new()),
            kda_tag: Cell::new(0),
            kda: RefCell::new(Default::default()),
            nonorm,
            last_kda: Cell::new(None),
            noshared,
            dense: RefCell::new(std::array::from_fn(|_| Scratch::default())),
            kwin: RefCell::new(HashMap::new()),
            tables4: RefCell::new(None),
            katt: RefCell::new(std::array::from_fn(|_| Scratch::default())),
            nokatt,
            lstep: RefCell::new(std::array::from_fn(|_| Scratch::default())),
            lchunk: RefCell::new(std::array::from_fn(|_| Scratch::default())),
            kchunk: RefCell::new(std::array::from_fn(|_| Scratch::default())),
            echunk: RefCell::new(std::array::from_fn(|_| Scratch::default())),
            nochunk,
            mla: RefCell::new(HashMap::new()),
            mla_s: RefCell::new(std::array::from_fn(|_| Scratch::default())),
            mla_a: RefCell::new(std::array::from_fn(|_| Scratch::default())),
            mla_h: RefCell::new(std::array::from_fn(|_| Scratch::default())),
            mla_pend: RefCell::new(None),
            lres: RefCell::new(Scratch::default()),
            lres_rec: Cell::new(ResidualRec::default()),
            mla_tag: Cell::new(0),
            dsa: RefCell::new(HashMap::new()),
            dsa_s: RefCell::new(std::array::from_fn(|_| Scratch::default())),
            layer_step,
        };
        *b.stats.ktime.borrow_mut() = ktimer;
        b.stats.fp64_enabled.set(b.fp64.is_some());
        b
    }

    /// Declines the experts' chained middle (as `--gpu-off mid` does), so the MoE runs through the `mxfp4_many` /
    /// `mxfp4` hooks (and the whole-layer step, which needs the chain, declines too).
    pub fn with_nomid(mut self, on: bool) -> GpuBackend<D> {
        self.nomid = on;
        self
    }
    /// A byte budget for resident expert tensors (least recently used evicted beyond it; the current
    /// launch's experts pinned). The default is unlimited.
    pub fn with_expert_budget(mut self, bytes: usize) -> GpuBackend<D> {
        self.expert_budget = Some(bytes);
        self
    }
    /// An MLA mirror's least capacity in rows (default 256); a test lowers it to reach the growth path.
    pub fn with_mla_min_capacity(mut self, rows: usize) -> GpuBackend<D> {
        self.mla_min_capacity = rows.max(1);
        self
    }
    /// Turns the chunked layer step on or off, whatever `--gpu-off chunk` said (default on).
    pub fn with_chunk(mut self, on: bool) -> GpuBackend<D> {
        self.nochunk = !on;
        self
    }
    /// Turns the whole-layer step on or off, whatever `--gpu-off layer` said (default on).
    pub fn with_layer_step(mut self, on: bool) -> GpuBackend<D> {
        self.layer_step = on;
        self
    }

    /// LAUNCHES the whole KDA attention of one token (nothing synchronized or read): `x` is the normed input,
    /// the host's (written here with its base) or already on the device (i32 values, i32 base). The caller synchronizes,
    /// then [`Self::kda_attention_finish`] reads the output and the observations. `None`: declined (counted).
    #[allow(clippy::too_many_arguments)]
    fn kda_attention_launch<'m>(
        &self,
        layer: usize,
        state: &mut KdaLayerState,
        x: KattInput<'_>,
        hid: usize,
        t: &dyn Fn(&str) -> std::borrow::Cow<'m, Int16Tensor>,
        exp_a: &[i16],
        branch_a: bool,
        q_scale: i64,
        luts: &Luts,
    ) -> Option<KattPending> {
        // The WHOLE KDA attention of one token on the device. One write (x, two scalars, the zeroed
        // observation words), then K1 (q, k, v) and their grids, K2B (the three stores), K1 + K2B (f_a), K1 (f_b) on
        // its AF1, K1 (b), K1 + K2B (g), K9 + K9b, K6, K8, K1 (o_proj) on the gated values, K2M (the output's store);
        // one sync; one read (the observations and the output). The state and the windows stay on the device.
        if self.nokatt || self.nokda || self.nonorm {
            return None;
        }
        let (heads, dk) = (state.heads, state.head_dim);
        let (dv, d) = (dk, heads * dk);
        let pre = format!("model.layers.{layer}.self_attn.");
        let names: Vec<String> =
            ["q_proj", "k_proj", "v_proj", "f_a_proj", "f_b_proj", "b_proj", "g_proj", "o_proj"].iter().map(|n| format!("{pre}{n}.weight")).collect();
        let ws: Vec<std::borrow::Cow<'m, Int16Tensor>> = names.iter().map(|n| t(n)).collect();
        let taps: Vec<std::borrow::Cow<'m, Int16Tensor>> = ["q_conv1d", "k_conv1d", "v_conv1d"].iter().map(|n| t(&format!("{pre}{n}.weight"))).collect();
        let (dt, onw) = (t(&format!("{pre}dt_bias")), t(&format!("{pre}o_norm.weight")));
        let fa = ws[3].rows;
        if !Self::katt_accepts(t, layer, heads, dk, hid, exp_a.len()) {
            self.stats.declined.set(self.stats.declined.get() + 1);
            return None;
        }
        // The row exponents here; the products' values through k1_sharded (whole on this card, or by rows over the
        // shards).
        let res: Vec<(Buf, Buf)> = names.iter().zip(&ws).map(|(n, w)| (0, self.resident_erows(n, w))).collect();
        let tapsb = {
            let all: Vec<i16> = taps.iter().flat_map(|x| x.q.iter().copied()).collect();
            self.resident_i16(&format!("{pre}#conv_taps"), &all)
        };
        let dtb = self.resident_i16(&format!("{pre}dt_bias#k9"), &dt.q);
        let eab = self.resident_i16(&format!("{pre}#exp_a"), exp_a);
        let onb = self.resident_i16(&format!("{pre}o_norm.weight#k8"), &onw.q);
        let tables = self.tables4(luts);
        // The recurrence state, resident (as `kda_heads` keeps it), for the state that owns the slots.
        self.kda_owner(layer, state);
        let st = {
            let n = heads * dk * dv;
            self.kda_state_upload(layer, state, n);
            self.kda_state.borrow().get(&layer).expect("a resident state").0
        };
        let (win, winb, ring) = self.kda_windows(layer, state, d);
        let blocks = |n: usize| n.div_ceil(THREADS as usize).clamp(1, 256);
        let go = blocks(hid);
        let mut s = self.katt.borrow_mut();
        // The one write/read block: x (0), the two scalars x.e and RMS_OUT_GRID (1); then, zeroed, the stores'
        // observations for five vectors (q, k, v, f_a, g): base (2), sat (3), amax lo (4), hi (5), finest grid (6),
        // error (7); K9's words (8) and errors (9); K6's amax (10) and saturations (11); K8's words (12) and errors (13);
        // the output store's observation slots (14: base, sat, lo, hi, grid, error, 8 bytes each); the output (15).
        let lay = katt_lay(hid, heads);
        let blk = s[0].get(&self.dev, &self.retired, lay.end);
        let at = |k: usize| blk + lay.off[k] as Buf;
        let sizes = [24 * d, 12 * d, 12 * d, 8 * fa, 4 * fa, 4 * fa, 8 * d, 4 * d, 8 * heads, 4 * heads, 8 * d, 4 * d, 4 * d, 2 * d, 2 * heads,
                     2 * d, 2 * d, 4 * d, 8 * d, 8 * d, 4 * d, 4 * d, 8 * hid, 4 * hid, 32 * go];
        let b: Vec<Buf> = sizes.iter().enumerate().map(|(k, &sz)| s[1 + k].get(&self.dev, &self.retired, sz)).collect();
        let (dqkv, cur, fad, mid, zd, zg, bd, gd, gv) = (b[0], b[2], b[3], b[5], b[6], b[7], b[8], b[10], b[12]);
        // x is the input norm's output, on RMS_OUT_GRID (asserted below for a host input; a device input is the layer
        // step's input norm, whose base is that constant): the grids of the six stores over x are resident (`e_rows + RMS_OUT_GRID`, as the MLA
        // pass's), q/k/v's as one buffer (the K2MB's three vectors), not derived each token. z's (over f_a's store) is.
        let gqkv = self.resident(&format!("{}#qkv-grids{RMS_OUT_GRID}", names[0]), 1, 3 * d, || {
            let gr: Vec<i32> = ws[..3].iter().flat_map(|w| w.e_rows.iter().map(|&r| r + RMS_OUT_GRID)).collect();
            Resident { weights: self.upload(bytes_of(&gr)), w_se: None, rows: 1, cols: 3 * d, packed: false }
        })
        .0;
        let (fag, bg, gg) =
            (self.resident_grids(&names[3], &ws[3], RMS_OUT_GRID), self.resident_grids(&names[5], &ws[5], RMS_OUT_GRID), self.resident_grids(&names[6], &ws[6], RMS_OUT_GRID));
        let (alpha, beta, qn, kn, v, gate, o, on, gated, od, og, part) = (b[13], b[14], b[15], b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23], b[24]);
        let obs_at = |i: usize| Af1Obs {
            base: at(2) + (4 * i) as Buf,
            sat: at(3) + (8 * i) as Buf,
            amax_lo: at(4) + (8 * i) as Buf,
            amax_hi: at(5) + (8 * i) as Buf,
            gmin: at(6) + (4 * i) as Buf,
            errs: at(7) + (4 * i) as Buf,
        };
        let (o_qkv, o_fa, o_g) = (obs_at(0), obs_at(3), obs_at(4));
        let slot = |k: usize| at(14) + (8 * k) as Buf;
        let o_out = Af1Obs { base: slot(0), sat: slot(1), amax_lo: slot(2), amax_hi: slot(3), gmin: slot(4), errs: slot(5) };
        let parts = K2mParts { found: part, gmin: part + (4 * go) as Buf, lo: part + (8 * go) as Buf, hi: part + (16 * go) as Buf };
        // The input: written here with its base (the hook), or already on the device (the layer step). Either way the
        // observation words are zeroed by this write and RMS_OUT_GRID placed beside x's base.
        let (xb, og_scalar) = match x {
            KattInput::Host(xa) => {
                assert_eq!(xa.e, RMS_OUT_GRID, "GPU backend: a KDA attention's input is the input norm's output, on RMS_OUT_GRID");
                let _t = span("gpu.write");
                let mut w = vec![0u8; lay.off[15]];
                w[..4 * hid].copy_from_slice(bytes_of(&xa.vals));
                w[lay.off[1]..lay.off[1] + 4].copy_from_slice(&xa.e.to_le_bytes());
                w[lay.off[1] + 4..lay.off[1] + 8].copy_from_slice(&RMS_OUT_GRID.to_le_bytes());
                self.tx_write(blk, &w);
                (at(0), at(1) + 4)
            }
            KattInput::Device(xv) => {
                let _t = span("gpu.write");
                let mut w = vec![0u8; lay.off[15] - lay.off[1]];
                w[4..8].copy_from_slice(&RMS_OUT_GRID.to_le_bytes());
                self.tx_write(at(1), &w);
                (xv, at(1) + 4)
            }
        };
        let c = KdaPrepConsts { ew: [taps[0].e_rows[0], taps[1].e_rows[0], taps[2].e_rows[0]], e_dt: dt.e_rows[0], branch_a, q_scale };
        let kb = KdaPrepBufs {
            cur,
            cur_base: o_qkv.base,
            win,
            win_base: winb,
            taps: tapsb,
            zdots: zd,
            zgrids: zg,
            dt: dtb,
            exp_a: eab,
            bdots: bd,
            bgrids: bg,
            gvals: gv,
            gbase: o_g.base,
            tables,
            alpha,
            beta,
            qn,
            kn,
            v,
            gate,
            obs: at(8),
            errs: at(9),
        };
        let block = (dk.next_power_of_two().max(32) as u32).min(THREADS);
        let hs;
        {
            let _t = span("gpu.kernel");
            for k in 0..3 {
                self.k1_sharded(&names[k], &ws[k], xb, dqkv + (8 * k * d) as Buf);
            }
            // Q/k/v and g (each d long) over many blocks (K2MB), the partials in s[26].
            let gq = blocks(d);
            let bp = s[26].get(&self.dev, &self.retired, 24 * 3 * gq);
            let bparts = |nb: usize| K2mParts { found: bp, gmin: bp + (4 * nb) as Buf, lo: bp + (8 * nb) as Buf, hi: bp + (16 * nb) as Buf };
            let h_qkv = self.dev.k2mb_kda(dqkv, gqkv, d, 3, gq, &bparts(3 * gq), cur, &o_qkv);
            self.k1_sharded(&names[3], &ws[3], xb, fad);
            let h_fa = self.dev.to_af1_batch(fad, fag, fa, 1, mid, &o_fa);
            self.k1_sharded(&names[4], &ws[4], mid, zd);
            self.dev.grids_from_base(res[4].1, o_fa.base, d, zg);
            self.k1_sharded(&names[5], &ws[5], xb, bd);
            self.k1_sharded(&names[6], &ws[6], xb, gd);
            let h_g = self.dev.k2mb_kda(gd, gg, d, 1, gq, &bparts(gq), gv, &o_g);
            let h_k9 = self.dev.k9(heads, dk, ring, block, &kb, &c, luts);
            self.dev.k6(st, dk, dv, heads, alpha, beta, kn, qn, v, o, at(10), at(11));
            let h_k8 = self.dev.k8(o, dv, heads, -24, onb, onw.e_rows[0], gate, on, gated, at(12), at(13), "rms_out_kda_head");
            self.k1_sharded(&names[7], &ws[7], gated, od);
            let h_out = self.dev.k2m_rows(od, res[7].1, og_scalar, og, hid, go, &parts, at(15), &o_out);
            hs = (h_qkv, h_fa, h_g, h_k9, h_k8, h_out);
        }
        drop(s);
        Some(KattPending { blk, lay, heads, hid, hs })
    }

    /// A KDA layer's conv windows on the device (values, bases): uploaded oldest first (ring 0) when the host holds
    /// them; and the slot this token's prep overwrites. The ring advances by one each call: ONE call a token, in order
    /// (the one-token launch and the chunked one both).
    fn kda_windows(&self, layer: usize, state: &mut KdaLayerState, d: usize) -> (Buf, Buf, usize) {
        let mut m = self.kwin.borrow_mut();
        if !state.conv_on_device() {
            // The pair is one group from the first alloc through the writes and the cache insertion (a failure at
            // the second buffer/write frees the first; the removed entry is already gone
            // from the map, so a later release cannot free it twice).
            let mut g = FreeOnDrop::new(self);
            let (wbuf, bbuf) = match m.get(&layer) {
                Some(&(w, b, _, dd)) if dd == d => (w, b),
                _ => {
                    if let Some((w, b, _, _)) = m.remove(&layer) {
                        self.free_owned(w);
                        self.free_owned(b);
                    }
                    (g.alloc(36 * d), g.alloc(36))
                }
            };
            let (mut vals, mut bases) = (Vec::with_capacity(9 * d), Vec::with_capacity(9));
            for p in 0..3 {
                for i in 0..3 {
                    vals.extend_from_slice(&state.conv()[p][i].vals);
                    bases.push(state.conv()[p][i].e);
                }
            }
            self.dev.write(wbuf, bytes_of(&vals));
            self.dev.write(bbuf, bytes_of(&bases));
            m.insert(layer, (wbuf, bbuf, 0, d));
            g.take(); // the cache owns the pair
            state.set_conv_on_device(true);
            self.stats.kda_uploads.set(self.stats.kda_uploads.get() + 1);
        }
        let e = m.get_mut(&layer).expect("resident windows");
        let r = e.2;
        e.2 = (r + 1) % 3;
        (e.0, e.1, r)
    }

    /// K1 over `t` activations (`x` is `[t][cols]` i32) into `dots` (`[t][rows]` i64): the batched kernels in tiles of at
    /// most 128 tokens where the device takes the tile (`k1_many`, the measured crossovers), K1 token by token otherwise.
    /// Every dot is K1's (the batched kernels are exact against the machine: the emulation harness).
    fn k1_chunk(&self, q: Buf, x: Buf, rows: usize, cols: usize, t: usize, dots: Buf) {
        // A long chunk on the FP64 route, as `bf16_many` takes it (it pays on long chunks only, so it is gated on size).
        if t >= 512 && self.fp64_chunk(q, x, rows, cols, t, dots) {
            return;
        }
        let mut base = 0usize;
        while base < t {
            let n = (t - base).min(128);
            let (xb, db) = (x + (4 * cols * base) as Buf, dots + (8 * rows * base) as Buf);
            if self.dev.k1_many(q, xb, rows, cols, n, db).is_none() {
                for k in 0..n {
                    self.dev.k1(q, xb + (4 * cols * k) as Buf, rows, cols, db + (8 * rows * k) as Buf);
                }
            }
            base += n;
        }
    }

    /// [`Self::k1_chunk`] on the FP64 route, the activations and the dots staying on the device: per tile of
    /// tokens and rows ([`fp64_tiles`]) the activations and the weights converted to doubles on the device, cuBLAS's
    /// DGEMM, and its output converted into `dots` (`f64_cm_to_dots`). Exact while every partial sum is below 2^53, which
    /// [`fp64_exact_by_format`] bounds from the width (the host never reads these activations). The first use checks the
    /// first and the last token's dots against K1's on this card; the verdict holds for the process, and a refusal is
    /// said by name. `false`: not taken (no route, a width past the bound, a refused check, a cuBLAS failure), and the
    /// caller fills `dots`.
    fn fp64_chunk(&self, q: Buf, x: Buf, rows: usize, cols: usize, t: usize, dots: Buf) -> bool {
        let Some(cu) = self.fp64.as_ref() else { return false };
        if t == 0 || self.fp64_dev_ok.get() == Some(false) || !fp64_exact_by_format(cols) {
            return false;
        }
        let Some((tt, rt)) = fp64_tiles(t, rows, cols) else { return false };
        let mut guard = FreeOnDrop::new(self);
        let qfd = guard.alloc(rt * cols * 8);
        let xfd = guard.alloc(tt * cols * 8);
        let cfd = guard.alloc(tt * rt * 8);
        let mut t0 = 0usize;
        while t0 < t {
            let n = (t - t0).min(tt);
            self.dev.i32_to_f64_cm(x + (4 * cols * t0) as Buf, xfd, n, cols);
            let mut r0 = 0usize;
            while r0 < rows {
                let m = (rows - r0).min(rt);
                self.dev.i16_to_f64(q + (2 * r0 * cols) as Buf, qfd, m * cols);
                let (a, b) = order_fp64_operands(xfd, qfd);
                self.dev.bind();
                let st = cu.dgemm_nt(n, m, cols, a, b, cfd);
                if st != 0 {
                    self.dev.sync();
                    eprintln!("FP64 route REFUSED: cuBLAS {}", crate::cublas::Cublas::status_name(st));
                    return false;
                }
                self.stats.fp64_dgemms.set(self.stats.fp64_dgemms.get() + 1);
                self.dev.f64_cm_to_dots(cfd, n, m, dots + (8 * rows * t0) as Buf, rows, r0);
                r0 += m;
            }
            t0 += n;
        }
        self.dev.sync();
        if self.fp64_dev_ok.get().is_none() {
            // The first use: the first and the last token against K1 on this card (an index error that leaves token 0
            // right shows at the last).
            let k1d = guard.alloc(2 * rows * 8);
            self.dev.k1(q, x, rows, cols, k1d);
            self.dev.k1(q, x + (4 * cols * (t - 1)) as Buf, rows, cols, k1d + (8 * rows) as Buf);
            self.dev.sync();
            let k1 = self.dev.read(k1d, 2 * rows * 8);
            let mut got = self.dev.read(dots, rows * 8);
            got.extend(self.dev.read(dots + (8 * rows * (t - 1)) as Buf, rows * 8));
            let ok = got == k1;
            self.fp64_dev_ok.set(Some(ok));
            self.stats.fp64_dev_checked.set(Some(ok));
            if !ok {
                eprintln!("FP64 route REFUSED on the device-resident path: its dots differ from K1's (the first-use check)");
                return false;
            }
        }
        true
    }

    /// The whole KDA attention's shape rule, ONE for the one-token launch and the chunked one: the eight products, the
    /// three conv taps, dt, the head norm, the decay table, and the kernels' head width (a power of two, at most THREADS).
    fn katt_accepts<'m>(t: &dyn Fn(&str) -> std::borrow::Cow<'m, Int16Tensor>, layer: usize, heads: usize, dk: usize, hid: usize, exp_a_len: usize) -> bool {
        let (dv, d) = (dk, heads * dk);
        let pre = format!("model.layers.{layer}.self_attn.");
        let ws: Vec<std::borrow::Cow<'m, Int16Tensor>> =
            ["q_proj", "k_proj", "v_proj", "f_a_proj", "f_b_proj", "b_proj", "g_proj", "o_proj"].iter().map(|n| t(&format!("{pre}{n}.weight"))).collect();
        let taps: Vec<std::borrow::Cow<'m, Int16Tensor>> = ["q_conv1d", "k_conv1d", "v_conv1d"].iter().map(|n| t(&format!("{pre}{n}.weight"))).collect();
        let (dt, onw) = (t(&format!("{pre}dt_bias")), t(&format!("{pre}o_norm.weight")));
        let fa = ws[3].rows;
        [0usize, 1, 2, 6].iter().all(|&i| ws[i].rows == d && ws[i].cols == hid)
            && ws[3].cols == hid
            && ws[4].rows == d
            && ws[4].cols == fa
            && ws[5].rows == heads
            && ws[5].cols == hid
            && ws[7].rows == hid
            && ws[7].cols == d
            && taps.iter().all(|x| x.rows == 1 && x.cols == 4 * d && x.e_rows.len() == 1)
            && dt.q.len() == d
            && dt.e_rows.len() == 1
            && onw.q.len() == dv
            && onw.e_rows.len() == 1
            && exp_a_len == heads
            && dk <= THREADS as usize
            && dk.is_power_of_two()
    }

    /// The whole-layer step's shape rule beyond the KDA attention's own ([`Self::katt_accepts`]): the norms and mix weights
    /// per tensor, at most 16 mix entries, the router, the latent's width and block bound, the latent norm, the shared
    /// expert. `whole` false is the FFN half alone. ONE rule for the one-token step and the chunked one.
    #[allow(clippy::too_many_arguments)]
    fn layer_shapes_ok<'m>(t: &dyn Fn(&str) -> std::borrow::Cow<'m, Int16Tensor>, layer: usize, whole: bool, block_start: bool, hid: usize,
                           nb: usize, num_experts: usize, top_k: usize, latent_norm: bool, bias_len: usize) -> bool {
        let lpre = format!("model.layers.{layer}.");
        let mpre = format!("{lpre}block_sparse_moe.");
        let block_start = block_start && whole;
        let per_tensor = |w: &Int16Tensor, n: usize| w.q.len() == n && w.e_rows.len() == 1;
        let w_in = whole.then(|| t(&format!("{lpre}input_layernorm.weight")));
        let w_post = t(&format!("{lpre}post_attention_layernorm.weight"));
        let w_mix1 = (whole && nb > 0).then(|| t(&format!("{lpre}self_attention_res_combined")));
        let w_mix2 = t(&format!("{lpre}mlp_res_combined"));
        let gate = t(&format!("{mpre}gate.weight"));
        let down = t(&format!("{mpre}routed_expert_down_proj.weight"));
        let up = t(&format!("{mpre}routed_expert_up_proj.weight"));
        let lnorm = latent_norm.then(|| t(&format!("{mpre}routed_expert_norm.weight")));
        let sh: Vec<std::borrow::Cow<'m, Int16Tensor>> =
            ["gate_proj", "up_proj", "down_proj"].iter().map(|n| t(&format!("{mpre}shared_experts.{n}.weight"))).collect();
        let lat = down.rows;
        let n_post = if block_start { nb + 2 } else { nb + 1 };
        n_post <= 16
            && w_in.as_ref().is_none_or(|w| per_tensor(w, hid))
            && per_tensor(&w_post, hid)
            && per_tensor(&w_mix2, hid)
            && w_mix1.as_ref().is_none_or(|w| per_tensor(w, hid))
            && gate.rows == num_experts
            && gate.cols == hid
            && down.cols == hid
            && lat % 32 == 0
            && lat / 32 <= K3_MAX_BLOCKS
            && up.rows == hid
            && up.cols == lat
            && lnorm.as_ref().is_none_or(|w| per_tensor(w, lat))
            && top_k >= 1
            && top_k <= 16
            && bias_len == num_experts
            && sh[0].cols == hid
            && sh[1].rows == sh[0].rows
            && sh[1].cols == hid
            && sh[2].rows == hid
            && sh[2].cols == sh[0].rows
    }

    /// LAUNCHES the whole KDA attention of a CHUNK of `n` tokens (nothing synchronized or read), from the normed inputs
    /// `xn` (`[n][hid]` i32, every one on RMS_OUT_GRID, whose value is the i32 at `og_scalar`) to the outputs' AF1 values
    /// at `out` (`[n][hid]` i32). Over the chunk: the eight dense products ([`Self::k1_chunk`]) and their
    /// stores: f_a's as ONE K2B over the chunk, q, k and v's as ONE K2MB over 3n vectors in token-major order (K9 reads a
    /// token's three as one block), g's and o_proj's as ONE K2MB each; the row grids every token shares written from the
    /// host. Per token IN ORDER, each exactly as [`Self::kda_attention_launch`] runs it for one token: f_b's grids from the
    /// token's f_a base, the prep (K9, the windows' ring advanced token by token), the recurrence (K6) and the head norm
    /// and gate (K8). Token k's K9, K6 and K8 observation words are the one-token block's slots 8..=13 ([`katt_lay`]) at
    /// `obs + k · (off[15] − off[2])`, zeroed by the caller; the stores' observations are the returned arrays, zeroed
    /// here. The caller has checked [`Self::katt_accepts`].
    #[allow(clippy::too_many_arguments)]
    fn kda_attention_chunk_launch<'m>(
        &self,
        layer: usize,
        state: &mut KdaLayerState,
        xn: Buf,
        og_scalar: Buf,
        n: usize,
        hid: usize,
        t: &dyn Fn(&str) -> std::borrow::Cow<'m, Int16Tensor>,
        exp_a: &[i16],
        branch_a: bool,
        q_scale: i64,
        luts: &Luts,
        out: Buf,
        obs: Buf,
    ) -> KattChunk {
        let (heads, dk) = (state.heads, state.head_dim);
        let (dv, d) = (dk, heads * dk);
        let pre = format!("model.layers.{layer}.self_attn.");
        let names: Vec<String> =
            ["q_proj", "k_proj", "v_proj", "f_a_proj", "f_b_proj", "b_proj", "g_proj", "o_proj"].iter().map(|n| format!("{pre}{n}.weight")).collect();
        let ws: Vec<std::borrow::Cow<'m, Int16Tensor>> = names.iter().map(|n| t(n)).collect();
        let taps: Vec<std::borrow::Cow<'m, Int16Tensor>> = ["q_conv1d", "k_conv1d", "v_conv1d"].iter().map(|n| t(&format!("{pre}{n}.weight"))).collect();
        let (dt, onw) = (t(&format!("{pre}dt_bias")), t(&format!("{pre}o_norm.weight")));
        let fa = ws[3].rows;
        let res: Vec<(Buf, Buf)> = names.iter().zip(&ws).map(|(n, w)| self.resident_rows(n, w)).collect();
        let tapsb = {
            let all: Vec<i16> = taps.iter().flat_map(|x| x.q.iter().copied()).collect();
            self.resident_i16(&format!("{pre}#conv_taps"), &all)
        };
        let dtb = self.resident_i16(&format!("{pre}dt_bias#k9"), &dt.q);
        let eab = self.resident_i16(&format!("{pre}#exp_a"), exp_a);
        let onb = self.resident_i16(&format!("{pre}o_norm.weight#k8"), &onw.q);
        let tables = self.tables4(luts);
        let blocks = |m: usize| m.div_ceil(THREADS as usize).clamp(1, 256);
        let (go, gq) = (blocks(hid), blocks(d));
        let lay = katt_lay(hid, heads);
        let ol = lay.off[15] - lay.off[2];
        let c = KdaPrepConsts { ew: [taps[0].e_rows[0], taps[1].e_rows[0], taps[2].e_rows[0]], e_dt: dt.e_rows[0], branch_a, q_scale };
        let block = (dk.next_power_of_two().max(32) as u32).min(THREADS);
        // The stores' vectors, in order: q, k, v (3n, token-major), f_a (n), g (n), o_proj (n).
        let vecs = 6 * n;
        let sl = store_lay(vecs);
        let mut s = self.kchunk.borrow_mut();
        let sizes = [
            8 * 3 * d * n,                         // 0 q, k, v's dots, each [n][d]
            8 * fa * n,                            // 1 f_a's dots
            4 * fa * n,                            // 2 f_a's AF1 (f_b's input)
            8 * d * n,                             // 3 f_b's dots
            8 * heads * n,                         // 4 b's dots
            8 * d * n,                             // 5 g's dots
            4 * d * n,                             // 6 the gated values (o_proj's input)
            8 * hid * n,                           // 7 o_proj's dots
            4 * (4 * d + fa + hid) * n,            // 8 the row grids, a copy a token: q|k|v [n][3][d], f_a, g, o_proj
            4 * heads,                             // 9 b's row grids (every token's)
            8 * 3 * d * n,                         // 10 q, k, v's dots token-major, [n][3][d]
            4 * 3 * d * n,                         // 11 q, k, v's stores, [n][3][d]
            4 * d * n,                             // 12 g's stores
            4 * d * n,                             // 13 f_b's row grids, a row a token
            2 * d, 2 * heads, 2 * d, 2 * d, 4 * d, 8 * d, 8 * d, 4 * d,   // 14..=21 α, β, qn, kn, v, gate; o; normed
            24 * (3 * n * gq).max(n * go),         // 22 the stores' partials
            sl.end,                                // 23 the stores' observation arrays
        ];
        let b: Vec<Buf> = sizes.iter().enumerate().map(|(k, &sz)| s[k].get(&self.dev, &self.retired, sz)).collect();
        let (dq3, dfa, afa, dfb, db, dg, gated, od) = (b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
        let (grep, gb, dqkv, cur, gv, zg) = (b[8], b[9], b[10], b[11], b[12], b[13]);
        let (alpha, beta, qn, kn, v, gate, o, on, part, sobs) = (b[14], b[15], b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]);
        let (gr_qkv, gr_fa, gr_g, gr_out) =
            (grep, grep + (4 * 3 * d * n) as Buf, grep + (4 * (3 * d + fa) * n) as Buf, grep + (4 * (4 * d + fa) * n) as Buf);
        let at = |k: usize, slot: usize| obs + (k * ol + lay.off[slot] - lay.off[2]) as Buf;
        let parts_of = |nv: usize, g: usize| K2mParts { found: part, gmin: part + (4 * nv * g) as Buf, lo: part + (8 * nv * g) as Buf, hi: part + (16 * nv * g) as Buf };
        let sob = |v0: usize| store_obs(sobs, &sl, v0);
        {
            // The row grids every token shares (each input on RMS_OUT_GRID: `e_rows + RMS_OUT_GRID`, as the one-token
            // launch computes them on the device), a copy a token; the stores' observation arrays zeroed.
            let _t = span("gpu.write");
            let rg = |w: &Int16Tensor| -> Vec<i32> { w.e_rows.iter().map(|&e| e + RMS_OUT_GRID).collect() };
            let (g_q, g_k, g_v, g_fa, g_g, g_o) = (rg(&ws[0]), rg(&ws[1]), rg(&ws[2]), rg(&ws[3]), rg(&ws[6]), rg(&ws[7]));
            let mut g: Vec<i32> = Vec::with_capacity((4 * d + fa + hid) * n);
            for _ in 0..n {
                g.extend_from_slice(&g_q);
                g.extend_from_slice(&g_k);
                g.extend_from_slice(&g_v);
            }
            for row in [&g_fa, &g_g, &g_o] {
                for _ in 0..n {
                    g.extend_from_slice(row);
                }
            }
            self.tx_write(grep, bytes_of(&g));
            self.tx_write(sobs, &vec![0u8; sl.end]);
        }
        // The products over the chunk.
        for (i, (q, _)) in res[..3].iter().enumerate() {
            self.k1_chunk(*q, xn, d, hid, n, dq3 + (8 * i * d * n) as Buf);
        }
        self.k1_chunk(res[3].0, xn, fa, hid, n, dfa);
        self.k1_chunk(res[5].0, xn, heads, hid, n, db);
        self.dev.grids_from_base(res[5].1, og_scalar, heads, gb);
        self.k1_chunk(res[6].0, xn, d, hid, n, dg);
        // The stores over the chunk: f_a's (f_b's input), then f_b over the chunk; q, k and v's token-major; g's.
        let h_fa = self.dev.to_af1_batch(dfa, gr_fa, fa, n, afa, &sob(3 * n));
        self.k1_chunk(res[4].0, afa, d, fa, n, dfb);
        // q, k and v token-major: each product's n rows into every third row of the chunk's block.
        for i in 0..3 {
            self.dev.copy2d(dqkv + (8 * i * d) as Buf, 24 * d, dq3 + (8 * i * n * d) as Buf, 8 * d, 8 * d, n);
        }
        let h_qkv = self.dev.k2mb(dqkv, gr_qkv, d, 3 * n, gq, &parts_of(3 * n, gq), cur, &sob(0));
        let h_g = self.dev.k2mb(dg, gr_g, d, n, gq, &parts_of(n, gq), gv, &sob(4 * n));
        // Token by token, in order: f_b's grids from this token's f_a base; the prep with the ring this token owns; the
        // recurrence on the resident state; the head norm and gate into this token's gated row.
        let mut hs: Vec<KattHs> = Vec::with_capacity(n);
        self.dev.grids_from_base_b(res[4].1, Strided::of(sob(3 * n).base, 4), d, n, Strided::of(zg, 4 * d));
        for k in 0..n {
            self.kda_owner(layer, state);
            let st = {
                self.kda_state_upload(layer, state, heads * dk * dv);
                self.kda_state.borrow().get(&layer).expect("a resident state").0
            };
            let (win, winb, ring) = self.kda_windows(layer, state, d);
            let kb = KdaPrepBufs {
                cur: cur + (12 * d * k) as Buf,
                cur_base: sob(0).base + (12 * k) as Buf,
                win,
                win_base: winb,
                taps: tapsb,
                zdots: dfb + (8 * d * k) as Buf,
                zgrids: zg + (4 * d * k) as Buf,
                dt: dtb,
                exp_a: eab,
                bdots: db + (8 * heads * k) as Buf,
                bgrids: gb,
                gvals: gv + (4 * d * k) as Buf,
                gbase: sob(4 * n).base + (4 * k) as Buf,
                tables,
                alpha,
                beta,
                qn,
                kn,
                v,
                gate,
                obs: at(k, 8),
                errs: at(k, 9),
            };
            let h_k9 = self.dev.k9(heads, dk, ring, block, &kb, &c, luts);
            self.dev.k6(st, dk, dv, heads, alpha, beta, kn, qn, v, o, at(k, 10), at(k, 11));
            let h_k8 = self.dev.k8(o, dv, heads, -24, onb, onw.e_rows[0], gate, on, gated + (4 * d * k) as Buf, at(k, 12), at(k, 13), "rms_out_kda_head");
            // The stores are the chunk's (read from the arrays), so the token's own handles for them are empty.
            hs.push((Some(Sites::new()), Some(Sites::new()), Some(Sites::new()), h_k9, h_k8, Some(Sites::new())));
        }
        // o_proj over the chunk, then ONE store over every token.
        self.k1_chunk(res[7].0, gated, hid, d, n, od);
        let h_out = self.dev.k2mb(od, gr_out, hid, n, go, &parts_of(n, go), out, &sob(5 * n));
        let out_bases = sob(5 * n).base;
        drop(s);
        KattChunk { hs, store_hs: vec![h_qkv, h_fa, h_g, h_out], stores: sobs, stores_lay: sl, vecs, out_bases }
    }

    /// The expert chains of a CHUNK's tokens, GROUPED BY EXPERT. Each (token, slot) pair of the selection `sel`
    /// (`[n][top_k]`, token-major) is one expert's product, exactly as that token's own chain ([`Self::experts_launch`])
    /// computes it, on that token's latent MXFP8 (`lat_a` `[n][lat]`, `lat_se` `[n][lat / 32]`). Each selected expert's w1
    /// and w3 launches run back to back over its pairs; ONE middle (K5) over every pair; each expert's w2 launches back to
    /// back; ONE store (K2MB) over every pair. The block is [`exp_lay`]'s for `n · top_k` experts, so pair p's output and
    /// base sit where a chain of `n · top_k` experts puts expert p's, and [`Self::experts_decode`] reads it. For a caller
    /// with no expert budget: nothing is evicted between the launches. Called after the chunk's attention ran, so a shape
    /// the chain does not take is a panic, as the one-token step's is.
    #[allow(clippy::too_many_arguments)]
    fn experts_chunk_launch(&self, mpre: &str, sel: &[i32], top_k: usize, n: usize, lat: usize, lat_a: Buf, lat_se: Buf, luts: &Luts,
                            fetch: &dyn Fn(&str) -> Rc<Mxfp4Tensor>) -> ExpPending {
        let pairs = n * top_k;
        assert_eq!(sel.len(), pairs, "GPU backend: a chunk's selection of the wrong length");
        self.stats.grouped_pairs.set(self.stats.grouped_pairs.get() + pairs as u64);
        self.epoch.set(self.epoch.get() + 1);
        let mut union: Vec<i32> = sel.to_vec();
        union.sort_unstable();
        union.dedup();
        type R = (Buf, Buf, bool, usize, usize);
        let mut res: HashMap<i32, (R, R, R)> = HashMap::new();
        for &u in &union {
            let w1 = self.resident_mxfp4_named(&format!("{mpre}experts.{u}.w1.weight"), fetch);
            let w3 = self.resident_mxfp4_named(&format!("{mpre}experts.{u}.w3.weight"), fetch);
            let w2 = self.resident_mxfp4_named(&format!("{mpre}experts.{u}.w2.weight"), fetch);
            res.insert(u, (w1, w3, w2));
        }
        let ne = res[&union[0]].0 .3;
        let shapes = ne % 32 == 0
            && res.values().all(|(a, c, w)| {
                Self::takes_shape(a.4) && Self::takes_shape(c.4) && a.3 == ne && c.3 == ne && a.4 == lat && c.4 == lat && Self::takes_shape(w.4) && w.4 == ne && w.3 == lat
            });
        assert!(shapes, "GPU backend: the chunk's experts are not of one shape the chain takes (after its attention ran)");
        let nb = ne / 32;
        let tables = self.tables(luts);
        let lay = exp_lay(lat, pairs, pairs * lat);
        let g2 = lat.div_ceil(THREADS as usize).clamp(1, 256);
        let mut m = self.echunk.borrow_mut();
        // As `experts_launch`'s buffers, for `pairs` experts; then the block, the latents' planes, the activations' planes,
        // the store's partials.
        let sizes = [8 * pairs * ne, 4 * pairs * ne, 8 * pairs * ne, 4 * pairs * ne, 4 * pairs * ne, 4 * pairs * ne, 2 * pairs * ne,
                     2 * pairs * ne, 8 * pairs * ne, 4 * pairs * ne, 4 * pairs * ne, 2 * pairs * nb, 8 * pairs * lat, 4 * pairs * lat,
                     lay.end, 3 * lat * n, 3 * ne * pairs, 24 * pairs * g2];
        let b: Vec<Buf> = sizes.iter().enumerate().map(|(i, &sz)| m[i].get(&self.dev, &self.retired, sz)).collect();
        let (gd, gg, ud, ug, blk) = (b[0], b[1], b[2], b[3], b[14]);
        let at = |k: usize| blk + lay.off[k] as Buf;
        let work = MidWork { ga: b[4], ua: b[5], g9: b[6], u9: b[7], act: b[8], aa: b[9], stats: at(2), errs: at(3) };
        let (ahat, se, od, og, lpl, epl, bp) = (b[10], b[11], b[12], b[13], b[15], b[16], b[17]);
        let obs = Af1Obs { base: at(4), sat: at(5), amax_lo: at(6), amax_hi: at(7), gmin: at(8), errs: at(9) };
        let (aspread, ahits) = (at(10), at(10) + 8);
        let parts2 = K2mParts { found: bp, gmin: bp + (4 * pairs * g2) as Buf, lo: bp + (8 * pairs * g2) as Buf, hi: bp + (16 * pairs * g2) as Buf };
        {
            // The observation words and the alignment words, zeroed (the latents are already on the device).
            let _t = span("gpu.write");
            self.tx_write(at(2), &vec![0u8; lay.off[11] - lay.off[2]]);
        }
        // A packed expert is resident packed only within K3PDA's width (`resident_mxfp4`), so packed means K3PDA and K3A
        // only ever sees doubled codes.
        let dp4a = |packed: bool, width: usize| {
            assert!(!packed || width <= 32 * DP4A_MAX_BLOCKS, "GPU backend: a packed expert wider than K3PDA takes");
            packed
        };
        if res.values().any(|(a, c, _)| dp4a(a.2, lat) || dp4a(c.2, lat)) {
            self.dev.planes(lat_a, lat, n, lpl);
        }
        // Batch 1, expert by expert over its pairs: w1 into the pair's gate rows, w3 into its up rows; the dp4a products
        // in ONE K3PDAM launch.
        let mut many = Vec::with_capacity(2 * pairs);
        for &u in &union {
            let ((c1, s1, p1, _, _), (c3, s3, p3, _, _), _) = res[&u];
            for p in (0..pairs).filter(|&p| sel[p] == u) {
                let t = p / top_k;
                let (o8, o4) = ((8 * p * ne) as Buf, (4 * p * ne) as Buf);
                let (pl, xa, xs) = (lpl + (3 * lat * t) as Buf, lat_a + (4 * lat * t) as Buf, lat_se + (2 * (lat / 32) * t) as Buf);
                for (c, sw, pk, d, g) in [(c1, s1, p1, gd + o8, gg + o4), (c3, s3, p3, ud + o8, ug + o4)] {
                    if dp4a(pk, lat) {
                        self.stats.dp4a_products.set(self.stats.dp4a_products.get() + 1);
                        many.push(K3pdaItem { codes: c, w_se: sw, planes: pl, x_se: xs, rows: ne, cols: lat, dots: d, e_acc: g });
                    } else {
                        self.dev.k3a(c, sw, xa, xs, ne, lat, d, g, aspread, ahits);
                    }
                }
            }
        }
        self.launch_k3pda_many(&many, aspread, ahits);
        // ONE middle over every pair (K5 takes the pairs as its experts), then the activations' planes.
        let host_sites = self.dev.moe_middle(gd, gg, ud, ug, ne, pairs, luts, tables, &work, ahat, se);
        if res.values().any(|(_, _, w)| dp4a(w.2, ne)) {
            self.dev.planes(ahat, ne, pairs, epl);
        }
        // Batch 2, expert by expert over its pairs: w2 into the pair's output rows; the dp4a products in ONE K3PDAM launch.
        let mut many = Vec::with_capacity(pairs);
        for &u in &union {
            let (_, _, (cw, sw, pw, wrows, _)) = res[&u];
            for p in (0..pairs).filter(|&p| sel[p] == u) {
                let (a, x) = (ahat + (4 * p * ne) as Buf, se + (2 * p * nb) as Buf);
                let (d, g) = (od + (8 * lat * p) as Buf, og + (4 * lat * p) as Buf);
                if dp4a(pw, ne) {
                    self.stats.dp4a_products.set(self.stats.dp4a_products.get() + 1);
                    many.push(K3pdaItem { codes: cw, w_se: sw, planes: epl + (3 * ne * p) as Buf, x_se: x, rows: wrows, cols: ne, dots: d, e_acc: g });
                } else {
                    self.dev.k3a(cw, sw, a, x, wrows, ne, d, g, aspread, ahits);
                }
            }
        }
        self.launch_k3pda_many(&many, aspread, ahits);
        // ONE store over every pair.
        let host_sites2 = self.dev.k2mb(od, og, lat, pairs, g2, &parts2, at(11), &obs);
        drop(m);
        ExpPending { blk, lay, e: pairs, n2: lat, rows2: pairs * lat, host_sites, host_sites2, card_align: Vec::new() }
    }

    /// ONE KDA + MoE layer over a CHUNK of tokens on the device, stage by stage over the chunk, every token's
    /// arithmetic the one-token step's (`layer_device`), the layer's dense products batched over the chunk
    /// ([`Self::k1_chunk`]) and its stores and hidden norms too:
    /// 1. per token, the pre-attention mix; ONE K8 for every token's input norm (a head a token: what KNM runs on the host);
    /// 2. the KDA attention over the chunk ([`Self::kda_attention_chunk_launch`]);
    /// 3. per token, the residual add and the post-attention mix; ONE K8 for every token's post-attention norm;
    /// 4. over the chunk: the router's, the latent's and the shared expert's gate and up products; the latents' stores
    ///    (ONE K2MB); the shared expert's middles (ONE K5D); its down product. Per token: the router's selection, the
    ///    latent's MXFP8;
    /// 5. ONE read of every token's selected experts (their buffers are bound by name);
    /// 6. the experts, grouped by expert over the chunk ([`Self::experts_chunk_launch`]) or, under an expert budget,
    ///    each token's own chain in its own block; per token the aggregation and the latent norm; over the chunk the
    ///    up product, then the up and shared-down stores as ONE K2MB over 2n interleaved vectors (each token's two rows and
    ///    two bases side by side, as the combination reads them); per token the combination and the residual add;
    /// 7. ONE read of the outputs, the post-attention residuals and every observation.
    ///
    /// Returns each token's layer output and post-attention residual, and the Sites. `None`: declined before anything ran
    /// (every shape rule is checked first), and the model takes the one-token step.
    fn layer_device_chunk_run(&self, a: LayerChunkArgs<'_, '_>) -> Option<(Vec<Vec<i64>>, Vec<Vec<i64>>, Sites)> {
        if self.nochunk {
            return None;
        }
        if !self.layer_step || self.nokatt || self.nokda || self.nonorm || self.nomid || self.noshared {
            return None;
        }
        let LayerChunkArgs { layer, block_start, ps, b_lists, mut state, tensor: t, expert, bias_q115, exp_a, branch_a, q_scale, num_experts, top_k, renormalize, latent_norm, luts } = a;
        // `state` None: the FFN half ALONE, from each token's post-attention residual in `ps`, as the one-token
        // step runs `state: None` (no pre-attention mix, no input norm, no attention, no residual add, no block start).
        let whole = state.is_some();
        let block_start = block_start && whole;
        let n = ps.len();
        if n < 2 || b_lists.len() != n {
            return None;
        }
        let (hid, nb) = (ps[0].len(), b_lists[0].len());
        let uniform = ps.iter().all(|p| p.len() == hid) && b_lists.iter().all(|b| b.len() == nb && b.iter().all(|v| v.len() == hid));
        // Every rule BEFORE anything runs: the whole step's (or the FFN half's) and the attention's.
        if !uniform
            || !Self::layer_shapes_ok(t, layer, whole, block_start, hid, nb, num_experts, top_k, latent_norm, bias_q115.len())
            || state.as_ref().is_some_and(|s| !Self::katt_accepts(t, layer, s.heads, s.head_dim, hid, exp_a.len()))
        {
            self.stats.declined.set(self.stats.declined.get() + 1);
            return None;
        }
        let heads = state.as_ref().map_or(0, |s| s.heads);
        let lpre = format!("model.layers.{layer}.");
        let mpre = format!("{lpre}block_sparse_moe.");
        let mix1_name = format!("{lpre}self_attention_res_combined");
        let mix2_name = format!("{lpre}mlp_res_combined");
        let w_in = whole.then(|| t(&format!("{lpre}input_layernorm.weight")));
        let w_post = t(&format!("{lpre}post_attention_layernorm.weight"));
        let w_mix1 = (whole && nb > 0).then(|| t(&mix1_name));
        let w_mix2 = t(&mix2_name);
        let names_m = [format!("{mpre}gate.weight"), format!("{mpre}routed_expert_down_proj.weight"), format!("{mpre}routed_expert_up_proj.weight")];
        let (gate, down, up) = (t(&names_m[0]), t(&names_m[1]), t(&names_m[2]));
        let lnorm_name = format!("{mpre}routed_expert_norm.weight");
        let lnorm = latent_norm.then(|| t(&lnorm_name));
        let sh_names = [format!("{mpre}shared_experts.gate_proj.weight"), format!("{mpre}shared_experts.up_proj.weight"), format!("{mpre}shared_experts.down_proj.weight")];
        let sh: Vec<std::borrow::Cow<'_, Int16Tensor>> = sh_names.iter().map(|x| t(x)).collect();
        let (lat, i_sh) = (down.rows, sh[0].rows);
        let n_post = if block_start { nb + 2 } else { nb + 1 };
        // Residency under the one-token step's names, so either step finds the other's uploads.
        let rb = |name: &str, bytes: &[u8], len: usize| -> Buf {
            self.resident(name, 1, len, || Resident { weights: self.upload(bytes), w_se: None, rows: 1, cols: len, packed: false }).0
        };
        let w_in_b = w_in.as_ref().map(|w| self.resident_i16(&format!("{lpre}input_layernorm.weight#ld"), &w.q));
        let w_post_b = self.resident_i16(&format!("{lpre}post_attention_layernorm.weight#ld"), &w_post.q);
        let w_mix1_b = w_mix1.as_ref().map(|w| self.resident_i16(&format!("{mix1_name}#ld"), &w.q));
        let w_mix2_b = self.resident_i16(&format!("{mix2_name}#ld"), &w_mix2.q);
        let bias_b = rb(&format!("{mpre}#bias_q115"), bytes_of(bias_q115), num_experts);
        let (gate_q, gate_e) = self.resident_rows(&names_m[0], &gate);
        let (down_q, _down_e) = self.resident_rows(&names_m[1], &down);
        let (up_q, up_e) = self.resident_rows(&names_m[2], &up);
        let lnorm_b = lnorm.as_ref().map(|w| self.resident_i16(&format!("{lnorm_name}#ld"), &w.q));
        // K8's unit gate for n heads (its gated output is unused).
        let unit_gate_n: Vec<i64> = vec![32768; hid * n];
        let unit_n = rb(&format!("#unit_gate{hid}x{n}"), bytes_of(&unit_gate_n), hid * n);
        let unit_w = rb("#unit_weights2", bytes_of(&[1i64, 1i64]), 2);
        let sres: Vec<Buf> = sh_names
            .iter()
            .zip(sh.iter())
            .map(|(name, w)| self.resident(name, w.rows, w.cols, || Resident { weights: self.upload(bytes_of(&w.q)), w_se: None, rows: w.rows, cols: w.cols, packed: false }).0)
            .collect();
        let tables4 = self.tables4(luts);
        let tables3 = self.tables(luts);
        let blocks = |m: usize| m.div_ceil(THREADS as usize).clamp(1, 256);
        let (gh, gl) = (blocks(hid), blocks(lat / 32));
        // A token's observation words: the one-token step's (`layer_obs_sites`; the slots of what moved to the chunk's
        // arrays stay zero, which decode to nothing); its KDA attention's (slots 2..=14 of `katt_lay`); its expert chain's
        // block under a budget (`exp_lay`). The chunk's arrays: the two norms' K8 words, the stores' arrays (the latents' n
        // vectors, then the up and shared-down stores' 2n), the shared middles' statistics and error flags.
        let ol = (8 * LSTEP_NOBS + 32 * gh + 8 * gl).div_ceil(256) * 256;
        // The attention's observations: none for the FFN half alone.
        let kl = whole.then(|| katt_lay(hid, heads));
        let kol = kl.as_ref().map_or(0, |kl| kl.off[15] - kl.off[2]);
        let el = exp_lay(lat, top_k, top_k * lat);
        let eol = el.end;
        let svecs = 3 * n;
        let sl = store_lay(svecs);
        let rows_per = nb + 2;
        let mut s = self.lchunk.borrow_mut();
        let sizes = [
            8 * hid * rows_per * n,   // 0 each token's entries: its snapshots, its input, a spare row
            8,                        // 1 RMS_OUT_GRID
            ol * n,                   // 2 the layer's observations
            (kol * n).max(8),         // 3 the attention's observations (none for the FFN half alone)
            8 * hid * n,              // 4 the mixes' outputs (the norms' inputs)
            4 * hid * n,              // 5 the input norms (the attention's input)
            4 * hid * n,              // 6 K8's unused gated output
            8 * 8 * n + 4 * n,        // 7 the input norms' K8 words and error flags
            (32 * 16 * gh + 8 * 17) * n, // 8 the mixes' partials and words, a row each a token
            4 * hid * n,              // 9 the attention's outputs
            8 * hid * n,              // 10 the post-attention residuals
            4 * hid * n,              // 11 the post-attention norms (the FFN's input)
            8 * num_experts * n,      // 12 the router's dots
            4 * num_experts,          // 13 the router's grids (every token's)
            8 * (num_experts + blocks(num_experts)) * n, // 14 the router's scores and its partials, a row each a token
            4 * top_k * n,            // 15 the selections
            8 * top_k * n,            // 16 the weights
            8 * lat * n,              // 17 the latents' dots
            4 * lat * n,              // 18 their row grids, a copy a token
            4 * lat * n,              // 19 the latents' stores
            4 * lat * n,              // 20 the latents' MXFP8 values
            2 * (lat / 32) * n,       // 21 the latents' scale exponents
            16 * lat.max(hid) * n,    // 22 the aggregations' accumulators, a row a token
            4 * lat * n,              // 23 the aggregations, a row a token
            4 * lat * n,              // 24 the up product's inputs
            (8 * lat + 40 * gh) * n,  // 25 the latent norms' scratch and partials, a row each a token
            8 * hid * n,              // 26 the up product's dots
            8 * 8 * n + 4 * n,        // 27 the post-attention norms' K8 words and error flags
            4 * 2 * hid * n,          // 28 each token's routed and shared outputs, side by side
            4 * hid * n,              // 29 the combinations, a row a token
            24 * (n * blocks(lat)).max(2 * n * gh).max(gh), // 30 the stores' partials
            88 * gh * n,              // 31 the aggregations' flags and partials, a row each a token
            8 * i_sh * n,             // 32 the shared gate's dots
            8 * i_sh * n,             // 33 the shared up's dots
            24 * i_sh * n,            // 34 the shared middles' work: g, u (AF1), g, u (Q6.9), the activation, its AF1
            (MID_STATS + 4) * n,      // 35 the shared middles' statistics and error flags
            4 * n,                    // 36 the shared activations' bases
            4 * i_sh * n,             // 37 the shared activations (the down product's input)
            4 * (2 * i_sh * n + hid), // 38 the shared gate's and up's row grids (a copy a token), the down's row exponents
            8 * hid * n,              // 39 the shared down's dots
            8 * 2 * hid * n,          // 40 the up and shared-down dots, interleaved a token
            4 * 2 * hid * n,          // 41 their row grids, interleaved a token
            eol * n,                  // 42 each token's expert block (under a budget)
            sl.end,                   // 43 the stores' observation arrays
            8 * hid * n,              // 44 the outputs
        ];
        let b: Vec<Buf> = sizes.iter().enumerate().map(|(i, &sz)| s[i].get(&self.dev, &self.retired, sz)).collect();
        let (rows, og_scalar, lobs, kobs, xmix, xn, ungated, nw1, mscr, av, mids) = (b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10]);
        let (x2n, gd, gg, r, sel, wts, ld, lg, lv, lat_a, lat_se) = (b[11], b[12], b[13], b[14], b[15], b[16], b[17], b[18], b[19], b[20], b[21]);
        let (acc, agg, aggn, lscr, ud, nw2, comb, m, part, ascr) = (b[22], b[23], b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]);
        let (sgd, sud, swork, sstat, sabase, saa, sgrid, sdd, dots2, grids2, eblk, sobs, pout) =
            (b[32], b[33], b[34], b[35], b[36], b[37], b[38], b[39], b[40], b[41], b[42], b[43], b[44]);
        let row = |k: usize, i: usize| rows + (8 * hid * (rows_per * k + i)) as Buf;
        // The post-attention residual: from zero at a block start (the spare row), otherwise the input's row in place.
        let mid_row = |k: usize| if block_start { row(k, nb + 1) } else { row(k, nb) };
        let ob = |k: usize, i: usize| lobs + (ol * k + 8 * i) as Buf;
        let (k17s, npart, npart2) = (lscr, lscr + (8 * lat * n) as Buf, lscr + ((8 * lat + 16 * gh) * n) as Buf);
        let (mpart, mwords) = (mscr, mscr + (32 * 16 * gh * n) as Buf);
        let (anz, apart) = (ascr, ascr + (64 * gh * n) as Buf);
        let parts_of = |nv: usize, g: usize| K2mParts { found: part, gmin: part + (4 * nv * g) as Buf, lo: part + (8 * nv * g) as Buf, hi: part + (16 * nv * g) as Buf };
        let sob = |v0: usize| store_obs(sobs, &sl, v0);
        let (sgg, sug, sdw_e) = (sgrid, sgrid + (4 * i_sh * n) as Buf, sgrid + (8 * i_sh * n) as Buf);
        let work5 = MidWork {
            ga: swork,
            ua: swork + (4 * i_sh * n) as Buf,
            g9: swork + (8 * i_sh * n) as Buf,
            u9: swork + (10 * i_sh * n) as Buf,
            act: swork + (12 * i_sh * n) as Buf,
            aa: swork + (20 * i_sh * n) as Buf,
            stats: sstat,
            errs: sstat + (MID_STATS * n) as Buf,
        };
        let (ne1, ne2) = (nw1 + (64 * n) as Buf, nw2 + (64 * n) as Buf);
        {
            let _t = span("gpu.write");
            let mut w = vec![0u8; 8 * hid * rows_per * n];
            for k in 0..n {
                for (i, v) in b_lists[k].iter().chain(std::iter::once(&ps[k])).enumerate() {
                    let o = 8 * hid * (rows_per * k + i);
                    w[o..o + 8 * hid].copy_from_slice(bytes_of(v));
                }
            }
            self.tx_write(rows, &w);
            self.tx_write(og_scalar, &RMS_OUT_GRID.to_le_bytes());
            self.tx_write(lobs, &vec![0u8; ol * n]);
            if whole {
                self.tx_write(kobs, &vec![0u8; kol * n]);
            }
            self.tx_write(sobs, &vec![0u8; sl.end]);
            self.tx_write(nw1, &vec![0u8; 68 * n]);
            self.tx_write(nw2, &vec![0u8; 68 * n]);
            self.tx_write(sstat, &vec![0u8; (MID_STATS + 4) * n]);
            // The row grids every token shares, a copy a token (each input on RMS_OUT_GRID, as the one-token step computes
            // them on the device): the latent's; the shared expert's gate and up; then the shared down's row exponents.
            let rg = |w: &Int16Tensor| -> Vec<i32> { w.e_rows.iter().map(|&e| e + RMS_OUT_GRID).collect() };
            let (g_lat, g_sg, g_su) = (rg(&down), rg(&sh[0]), rg(&sh[1]));
            let mut g: Vec<i32> = Vec::with_capacity(lat * n);
            for _ in 0..n {
                g.extend_from_slice(&g_lat);
            }
            self.tx_write(lg, bytes_of(&g));
            let mut g: Vec<i32> = Vec::with_capacity(2 * i_sh * n + hid);
            for row in [&g_sg, &g_su] {
                for _ in 0..n {
                    g.extend_from_slice(row);
                }
            }
            g.extend_from_slice(&sh[2].e_rows);
            self.tx_write(sgrid, bytes_of(&g));
        }
        let mut host: Vec<Sites> = Vec::new();
        let mut keep = |h: Option<Sites>| {
            if let Some(x) = h {
                host.push(x);
            }
        };
        let (mut kc, mut hn1) = (None, None);
        let (hn2, h5d, h_lat) = {
            let _t = span("gpu.kernel");
            let rs = 8 * hid * rows_per;
            if let Some(state) = state.as_deref_mut() {
            // 1. Per token, the pre-attention mix (none without snapshots: the input itself); ONE K8 for the input norms.
            if nb > 0 {
                keep(self.dev.k11mb(Strided::of(row(0, 0), 8 * hid * rows_per), nb + 1, hid, Strided::of(w_mix1_b.expect("a mix weight"), 0),
                                    w_mix1.as_ref().map_or(0, |w| w.e_rows[0]), tables4[3], gh, n, Strided::of(mpart, 32 * 16 * gh), Strided::of(mwords, 8 * 17),
                                    Strided::of(xmix, 8 * hid), Strided::of(ob(0, 0), ol), Strided::of(ob(0, 65), ol), luts));
            } else {
                self.dev.copy2d(xmix, 8 * hid, row(0, nb), 8 * hid * rows_per, 8 * hid, n);
            }
            hn1 = self.dev.k8(xmix, hid, n, kanonic_machine::state::P_GRID, w_in_b.expect("the whole layer"), w_in.as_ref().expect("the whole layer").e_rows[0], unit_n, xn, ungated, nw1, ne1, "rms_out_hidden");
            // 2. The attention over the chunk.
            let c = self.kda_attention_chunk_launch(layer, state, xn, og_scalar, n, hid, t, exp_a, branch_a, q_scale, luts, av, kobs);
            // 3. Per token: the residual add, the post-attention mix (over the snapshots, the input at a block start, and the
            //    residual); ONE K8 for the post-attention norms.
            keep(self.dev.k12b(Strided::of(row(0, nb), rs), Strided::of(mid_row(0), rs), Strided::of(av, 4 * hid), Strided::of(c.out_bases, 4), hid,
                               block_start, n, gh as u32, Strided::of(ob(0, LSTEP_NOBS), ol), Strided::of(ob(0, 67), ol)));
            kc = Some(c);
            }
            // The FFN half alone starts here: its input row IS the post-attention residual (`mid_row` is the input's row).
            self.dev.copy2d(mids, 8 * hid, mid_row(0), rs, 8 * hid, n);
            keep(self.dev.k11mb(Strided::of(row(0, 0), rs), n_post, hid, Strided::of(w_mix2_b, 0), w_mix2.e_rows[0], tables4[3], gh, n,
                                Strided::of(mpart, 32 * 16 * gh), Strided::of(mwords, 8 * 17), Strided::of(xmix, 8 * hid), Strided::of(ob(0, 11), ol),
                                Strided::of(ob(0, 66), ol), luts));
            let hn2 = self.dev.k8(xmix, hid, n, kanonic_machine::state::P_GRID, w_post_b, w_post.e_rows[0], unit_n, x2n, ungated, nw2, ne2, "rms_out_hidden");
            // 4. Over the chunk: the router's, the latent's and the shared expert's gate and up products (every input on
            //    RMS_OUT_GRID); the latents' stores; the shared middles; the shared down product. Per token: the router's
            //    selection and weights, the latent's MXFP8.
            self.k1_chunk(gate_q, x2n, num_experts, hid, n, gd);
            self.dev.grids_from_base(gate_e, og_scalar, num_experts, gg);
            self.k1_chunk(down_q, x2n, lat, hid, n, ld);
            self.k1_chunk(sres[0], x2n, i_sh, hid, n, sgd);
            self.k1_chunk(sres[1], x2n, i_sh, hid, n, sud);
            let h_lat = self.dev.k2mb(ld, lg, lat, n, blocks(lat), &parts_of(n, blocks(lat)), lv, &sob(0));
            let rpart = r + (8 * num_experts * n) as Buf;
            keep(self.dev.k13mb(Strided::of(gd, 8 * num_experts), Strided::of(gg, 0), Strided::of(bias_b, 0), num_experts, top_k, renormalize, tables4[0],
                                blocks(num_experts), n, Strided::of(rpart, 8 * blocks(num_experts)), Strided::of(r, 8 * num_experts), Strided::of(sel, 4 * top_k),
                                Strided::of(wts, 8 * top_k), Strided::of(ob(0, 22), ol), Strided::of(ob(0, 23), ol), luts));
            keep(self.dev.k16b(Strided::of(lv, 4 * lat), Strided::of(sob(0).base, 4), lat, n, gl as u32, Strided::of(lat_a, 4 * lat),
                               Strided::of(lat_se, 2 * (lat / 32)), Strided::of(ob(0, LSTEP_NOBS + 4 * gh), ol)));
            let h5d = self.dev.k5d(sgd, sgg, sud, sug, i_sh, n, luts, tables3, &work5, saa, sabase);
            self.k1_chunk(sres[2], saa, hid, i_sh, n, sdd);
            self.dev.sync();
            (hn2, h5d, h_lat)
        };
        // 5. ONE read of every token's selected experts.
        let sel_all: Vec<i32> = {
            let _t = span("gpu.read");
            vec_of(&self.tx_read(sel, 4 * top_k * n))
        };
        assert!(sel_all.iter().all(|&e| e >= 0 && (e as usize) < num_experts), "GPU backend: the router selected no valid expert: {sel_all:?}");
        let mut eps: Vec<ExpPending> = Vec::with_capacity(n);
        let mut grouped: Option<ExpPending> = None;
        let h_comb;
        {
            let _t = span("gpu.kernel");
            // 6. The experts: without an expert budget, grouped by expert over the whole chunk; under one, each
            //    token's chain in its own block with a wait between tokens. Then per token the aggregation and the
            //    latent norm.
            if self.expert_budget.is_none() {
                grouped = Some(self.experts_chunk_launch(&mpre, &sel_all, top_k, n, lat, lat_a, lat_se, luts, expert));
            }
            let mut upbase: Vec<Buf> = Vec::with_capacity(n);
            let mut outs: Vec<(Buf, Buf)> = Vec::with_capacity(n);
            for k in 0..n {
                let (evals, ebases) = if let Some(g) = &grouped {
                    let (v, bs) = Self::experts_output(g);
                    (v + (4 * lat * top_k * k) as Buf, bs + (4 * top_k * k) as Buf)
                } else {
                    let sk = &sel_all[top_k * k..top_k * (k + 1)];
                    let n13: Vec<(String, String)> = sk.iter().map(|e| (format!("{mpre}experts.{e}.w1.weight"), format!("{mpre}experts.{e}.w3.weight"))).collect();
                    let n2: Vec<String> = sk.iter().map(|e| format!("{mpre}experts.{e}.w2.weight")).collect();
                    let i13: Vec<(&str, &str)> = n13.iter().map(|(x, y)| (x.as_str(), y.as_str())).collect();
                    let i2: Vec<&str> = n2.iter().map(|x| x.as_str()).collect();
                    let lat_in = LatentInput::Device(lat_a + (4 * lat * k) as Buf, lat_se + (2 * (lat / 32) * k) as Buf);
                    let ep = self
                        .experts_launch(&i13, &i2, lat_in, luts, expert, Some((eblk + (eol * k) as Buf, eol)), None)
                        .expect("GPU backend: a token's experts were declined after the chunk's attention ran");
                    assert!(ep.n2 == lat && ep.rows2 == top_k * lat, "GPU backend: the experts' outputs ({} of {}) are not the chunk's latent ({lat})", ep.rows2, ep.n2);
                    let out = Self::experts_output(&ep);
                    eps.push(ep);
                    out
                };
                outs.push((evals, ebases));
                if grouped.is_none() {
                    // Under a budget the next token's launch may evict this token's experts: its kernels finish first.
                    self.dev.sync();
                }
            }
            // ONE aggregation over the chunk (K14MB): each token's experts' outputs at a uniform stride (checked: the grouped
            // chain's rows, or each token's own block), each token's into its own row.
            let ostride = |f: fn(&(Buf, Buf)) -> Buf| (f(&outs[1]) - f(&outs[0])) as usize;
            let (ev, eb) = (Strided::of(outs[0].0, ostride(|o| o.0)), Strided::of(outs[0].1, ostride(|o| o.1)));
            assert!((0..n).all(|k| ev.locate(k) == outs[k].0 && eb.locate(k) == outs[k].1), "GPU backend: the experts' outputs are not at a uniform stride");
            keep(self.dev.k14mb(Strided::of(wts, 8 * top_k), ev, eb, top_k, lat, false, blocks(lat), n, Strided::of(anz, 64 * gh), Strided::of(apart, 24 * gh),
                                Strided::of(acc, 16 * lat.max(hid)), Strided::of(agg, 4 * lat), Strided::of(ob(0, 30), ol), Strided::of(ob(0, 39), ol)));
            for k in 0..n {
                upbase.push(if lnorm_b.is_some() { og_scalar } else { ob(k, 30) + 32 });
            }
            // The latent norms over the chunk (KNMB), each token's on its aggregation's base.
            if let Some(lb) = lnorm_b {
                keep(self.dev.knmb(Strided::of(agg, 4 * lat), Strided::of(ob(0, 30) + 32, ol), lat, Strided::of(lb, 0), lnorm.as_ref().map_or(0, |w| w.e_rows[0]),
                                   blocks(lat), n, Strided::of(k17s, 8 * lat), Strided::of(npart, 16 * gh), Strided::of(npart2, 24 * gh), Strided::of(aggn, 4 * lat),
                                   Strided::of(ob(0, 40), ol), Strided::of(ob(0, 48), ol), &lnorm_name, "rms_out_moe_latent"));
            }
            if lnorm_b.is_none() {
                self.dev.copy(aggn, agg, 4 * lat * n);
            }
            // The up product over the chunk; then the up and shared-down products side by side a token (routed, shared)
            // with their row grids, ONE store over the 2n, the combination and the residual add into the token's output.
            self.k1_chunk(up_q, aggn, hid, lat, n, ud);
            self.dev.copy2d(dots2, 16 * hid, ud, 8 * hid, 8 * hid, n);
            self.dev.copy2d(dots2 + (8 * hid) as Buf, 16 * hid, sdd, 8 * hid, 8 * hid, n);
            // The up product's base a token: the latent norm's output grid (every token's), else the aggregation's base.
            let up_base = if lnorm_b.is_some() { Strided::of(og_scalar, 0) } else { Strided::of(ob(0, 30) + 32, ol) };
            assert!((0..n).all(|k| up_base.locate(k) == upbase[k]), "GPU backend: the up product's bases are not at a uniform stride");
            self.dev.grids_from_base_b(up_e, up_base, hid, n, Strided::of(grids2, 8 * hid));
            self.dev.grids_from_base_b(sdw_e, Strided::of(sabase, 4), hid, n, Strided::of(grids2 + (4 * hid) as Buf, 8 * hid));
            h_comb = self.dev.k2mb(dots2, grids2, hid, 2 * n, gh, &parts_of(2 * n, gh), comb, &sob(n));
            keep(self.dev.k14mb(Strided::of(unit_w, 0), Strided::of(comb, 8 * hid), Strided::of(sob(n).base, 8), 2, hid, true, gh, n, Strided::of(anz, 64 * gh),
                                Strided::of(apart, 24 * gh), Strided::of(acc, 16 * lat.max(hid)), Strided::of(m, 4 * hid), Strided::of(ob(0, 55), ol),
                                Strided::of(ob(0, 64), ol)));
            keep(self.dev.k12b(Strided::of(mid_row(0), 8 * hid * rows_per), Strided::of(pout, 8 * hid), Strided::of(m, 4 * hid), Strided::of(ob(0, 55) + 32, ol),
                               hid, false, n, gh as u32, Strided::of(ob(0, LSTEP_NOBS + 2 * gh), ol), Strided::of(ob(0, 68), ol)));
            self.dev.sync();
        }
        // 7. ONE read of each kind: the residuals, the outputs, the observations.
        let (mid_v, pout_v, lrd, krd, erd, srd, nrd1, nrd2, mrd, ksrd) = {
            let _t = span("gpu.read");
            (
                vec_of::<i64>(&self.tx_read(mids, 8 * hid * n)),
                vec_of::<i64>(&self.tx_read(pout, 8 * hid * n)),
                self.tx_read(lobs, ol * n),
                if whole { self.tx_read(kobs, kol * n) } else { Vec::new() },
                if grouped.is_some() { Vec::new() } else { self.tx_read(eblk, eol * n) },
                self.tx_read(sobs, sl.end),
                self.tx_read(nw1, 68 * n),
                self.tx_read(nw2, 68 * n),
                self.tx_read(sstat, (MID_STATS + 4) * n),
                kc.as_ref().map_or_else(Vec::new, |c| self.tx_read(c.stores, c.stores_lay.end)),
            )
        };
        drop(s);
        let mut sites = Sites::new();
        if let (Some(KattChunk { hs: khs, store_hs: kstore_hs, stores_lay: ksl, vecs: kvecs, .. }), Some(kl)) = (kc, kl.as_ref()) {
            for (k, h) in khs.into_iter().enumerate() {
                let (_, ks) = Self::katt_sites(&krd[kol * k..kol * (k + 1)], kl, heads, h);
                sites.merge(ks);
            }
            // The chunk's attention's stores (q/k/v, f_a, g, o_proj).
            merge_or_decode_stores(kstore_hs, &ksrd, &ksl, kvecs, "the chunk's attention", &mut sites);
        }
        // The FFN's stores (the latents, the up and shared-down).
        merge_or_decode_stores(vec![h_lat, h_comb], &srd, &sl, svecs, "the chunk's FFN", &mut sites);
        // The hidden norms' K8 words, a head a token: the input norm's only for the whole layer.
        let norms: Vec<(_, &Vec<u8>)> = if whole { vec![(hn1, &nrd1), (hn2, &nrd2)] } else { vec![(hn2, &nrd2)] };
        for (h, words) in norms {
            match h {
                Some((x, _)) => sites.merge(x),
                None => {
                    for k in 0..n {
                        let err = i32::from_le_bytes(words[64 * n + 4 * k..64 * n + 4 * k + 4].try_into().unwrap());
                        assert!(err == 0, "GPU backend: the chunk's norm hit a bound the machine asserts (token {k})");
                        let ob: Vec<u64> = (0..8).map(|j| u64::from_le_bytes(words[64 * k + 8 * j..64 * k + 8 * j + 8].try_into().unwrap())).collect();
                        k8_obs_to_sites(&ob, "rms_out_hidden", &mut sites);
                    }
                }
            }
        }
        // The shared middles (K5D's statistics a vector, as the experts' K5).
        match h5d {
            Some(x) => sites.merge(x),
            None => {
                for k in 0..n {
                    let e0 = MID_STATS * n + 4 * k;
                    assert!(i32::from_le_bytes(mrd[e0..e0 + 4].try_into().unwrap()) == 0, "GPU backend: the chunk's shared middle hit a bound the machine asserts (token {k})");
                    mid_stats_to_sites(&mrd[MID_STATS * k..MID_STATS * (k + 1)], &mut sites);
                }
            }
        }
        for (k, ep) in eps.into_iter().enumerate() {
            let e0 = eol * k + el.off[2];
            let (_, es) = self.experts_decode(&erd[e0..e0 + el.off[11] + 4 * top_k * lat - el.off[2]], ep);
            sites.merge(es);
        }
        if let Some(g) = grouped {
            let r = {
                let _t = span("gpu.read");
                self.tx_read(g.blk + g.lay.off[2] as Buf, g.lay.off[11] - g.lay.off[2])
            };
            let es = self.experts_decode_sites(&r, g);
            sites.merge(es);
            // One middle a token, as the one-token step counts them (`experts_decode` counted one).
            self.stats.mid_calls.set(self.stats.mid_calls.get() + n as u64 - 1);
        }
        if !host.is_empty() {
            // A host device: every kernel above returned the machine's own Sites.
            for x in host {
                sites.merge(x);
            }
        } else {
            for k in 0..n {
                sites.merge(layer_obs_sites(&lrd[ol * k..ol * (k + 1)], whole, nb, gh, gl, latent_norm));
            }
        }
        let nt = n as u64;
        self.stats.dense_calls.set(self.stats.dense_calls.get() + 3 * nt);
        self.stats.shared_calls.set(self.stats.shared_calls.get() + nt);
        if whole {
            self.stats.layer_calls.set(self.stats.layer_calls.get() + nt);
            self.stats.katt_calls.set(self.stats.katt_calls.get() + nt);
            self.stats.kda_calls.set(self.stats.kda_calls.get() + nt);
            self.stats.chunk_calls.set(self.stats.chunk_calls.get() + 1);
            self.stats.chunk_tokens.set(self.stats.chunk_tokens.get() + nt);
        } else {
            // As the one-token step counts an FFN half alone, a token each; and the chunk that ran them.
            self.stats.ffn_calls.set(self.stats.ffn_calls.get() + nt);
            self.stats.ffn_chunk_calls.set(self.stats.ffn_chunk_calls.get() + 1);
            self.stats.ffn_chunk_tokens.set(self.stats.ffn_chunk_tokens.get() + nt);
        }
        let mids: Vec<Vec<i64>> = mid_v.chunks(hid).map(|c| c.to_vec()).collect();
        let p_outs: Vec<Vec<i64>> = pout_v.chunks(hid).map(|c| c.to_vec()).collect();
        Some((p_outs, mids, sites))
    }

    /// The output's device buffers of a launched KDA attention: its AF1 values (hid i32) and its base (i32), valid until
    /// the next launch.
    fn katt_output(p: &KattPending) -> (Buf, Buf) {
        (p.blk + p.lay.off[15] as Buf, p.blk + p.lay.off[14] as Buf)
    }

    /// After the caller's sync: the launched KDA attention's output and every Site the host path records.
    fn kda_attention_finish(&self, pend: KattPending) -> (Af1, Sites) {
        let KattPending { blk, lay, heads, hid, hs } = pend;
        let _t = span("gpu.read");
        let r = self.tx_read(blk + lay.off[2] as Buf, lay.end - lay.off[2]);
        let vals: Vec<i32> = vec_of(&r[lay.off[15] - lay.off[2]..lay.off[15] - lay.off[2] + 4 * hid]);
        let (base, sites) = Self::katt_sites(&r, &lay, heads, hs);
        self.stats.katt_calls.set(self.stats.katt_calls.get() + 1);
        self.stats.kda_calls.set(self.stats.kda_calls.get() + 1);
        (Af1 { vals, e: base }, sites)
    }

    /// A whole KDA attention's observation words (`r`: its block from slot 2, at least through slot 14) and the handles
    /// its launch returned, into the output's base and every Site the host path records. ONE decoding for the one-token
    /// launch and for each token of the chunked one.
    fn katt_sites(r: &[u8], lay: &Packed, heads: usize, hs: KattHs) -> (i32, Sites) {
        let sl = |k: usize, len: usize| &r[lay.off[k] - lay.off[2]..lay.off[k] - lay.off[2] + len];
        let w14 = |k: usize| u64::from_le_bytes(sl(14, 48)[8 * k..8 * k + 8].try_into().unwrap());
        let base = w14(0) as u32 as i32;
        let mut sites = Sites::new();
        let (h_qkv, h_fa, h_g, h_k9, h_k8, h_out) = hs;
        // The stores (q, k, v, f_a, g).
        let stores: Vec<Option<Sites>> = vec![h_qkv, h_fa, h_g];
        if stores.iter().all(|x| x.is_some()) {
            for x in stores.into_iter().flatten() {
                sites.merge(x);
            }
        } else {
            let errs: Vec<i32> = vec_of(sl(7, 20));
            assert!(errs.iter().all(|&x| x == 0), "GPU backend: K2B hit a bound the machine asserts (KDA attention)");
            let (sat, lo, hi): (Vec<u64>, Vec<u64>, Vec<u64>) = (vec_of(sl(3, 40)), vec_of(sl(4, 40)), vec_of(sl(5, 40)));
            let gmin: Vec<i32> = vec_of(sl(6, 20));
            for k in 0..5 {
                af1b_obs_to_sites(sat[k], lo[k], hi[k], gmin[k], &mut sites);
            }
        }
        // K9.
        match h_k9 {
            Some(x) => sites.merge(x),
            None => {
                let errs: Vec<i32> = vec_of(sl(9, 4 * heads));
                assert!(errs.iter().all(|&x| x == 0), "GPU backend: K9 hit a bound the machine asserts");
                k9_obs_to_sites(&vec_of::<u64>(sl(8, 8 * K9_OBS * heads)), heads, &mut sites);
            }
        }
        // K6 (both devices write its maxima and saturations).
        let (amax, sat): (Vec<i64>, Vec<u64>) = (vec_of(sl(10, 8 * heads)), vec_of(sl(11, 8 * heads)));
        sites.kda_state_sat += sat.iter().sum::<u64>();
        // K8.
        let gsat = match h_k8 {
            Some((x, g)) => {
                sites.merge(x);
                g
            }
            None => {
                let errs: Vec<i32> = vec_of(sl(13, 4 * heads));
                assert!(errs.iter().all(|&x| x == 0), "GPU backend: K8 hit a bound the machine asserts (KDA attention)");
                let ob: Vec<u64> = vec_of(sl(12, 64 * heads));
                (0..heads).map(|h| k8_obs_to_sites(&ob[h * 8..(h + 1) * 8], "rms_out_kda_head", &mut sites)).sum()
            }
        };
        sites.add_fixed_grid_sat("kda_gated", gsat);
        sites.observe_amax_int("kda_state_q1516", amax.into_iter().max().unwrap_or(0), kanonic_machine::state::KDA_STATE_GRID);
        // The output's store.
        match h_out {
            Some(x) => sites.merge(x),
            None => {
                assert!(w14(5) as u32 == 0, "GPU backend: K2M (o_proj) hit a bound the machine asserts");
                af1b_obs_to_sites(w14(1), w14(2), w14(3), w14(4) as u32 as i32, &mut sites);
            }
        }
        (base, sites)
    }

    /// LAUNCHES the expert chain (K3P w1/w3, K5, K3P w2, K2B) of the selected experts on the latent's MXFP8,
    /// the host's (written here) or already on the device (Â, scale exponents). The caller synchronizes, then
    /// [`Self::experts_finish`] reads. `None`: declined as a whole.
    fn experts_launch(&self, w13: &[(&str, &str)], w2: &[&str], lat: LatentInput<'_>, luts: &Luts, fetch: &dyn Fn(&str) -> Rc<Mxfp4Tensor>,
                      blk_at: Option<(Buf, usize)>, route: Option<&ExpertRoute>) -> Option<ExpPending> {
        // Declined as a whole (the model then runs the batches): the A/B flag, an empty or mismatched selection, or a
        // shape K3P or K5 does not take. By name; a name this backend does not hold is fetched once. With `route`, the
        // selection is the router's on the device and every expert is resident (`get_expert_table`): no name at all.
        if self.nomid || (route.is_none() && (w13.is_empty() || w13.len() != w2.len())) {
            return None;
        }
        self.epoch.set(self.epoch.get() + 1); // this launch's experts are pinned
        type R = (Buf, Buf, bool, usize, usize);
        let (res13, res2): (Vec<(R, R)>, Vec<R>) = if route.is_some() {
            (Vec::new(), Vec::new())
        } else {
            (w13.iter().map(|(a, c)| (self.resident_mxfp4_named(a, fetch), self.resident_mxfp4_named(c, fetch))).collect(),
             w2.iter().map(|w| self.resident_mxfp4_named(w, fetch)).collect())
        };
        // Every tensor this launch resolved must still be resident, with the buffer it resolved to, before
        // any kernel reads it. A pinning hole would otherwise read freed device memory: on a GPU, SILENTLY.
        if self.expert_budget.is_some() {
            let res = self.resident.borrow();
            let names = w13.iter().flat_map(|(a, c)| [*a, *c]).chain(w2.iter().copied());
            let bufs = res13.iter().flat_map(|(a, c)| [a.0, c.0]).chain(res2.iter().map(|r| r.0));
            for (n, b) in names.zip(bufs) {
                assert!(res.get(n).is_some_and(|r| r.weights == b), "GPU backend: `{n}` was evicted inside the launch that uses it");
            }
        }
        let (n, cols, n2, e) = match route {
            Some(rt) => (rt.t.n, rt.t.cols, rt.t.n2, rt.k),
            None => {
                let (n, cols) = (res13[0].0 .3, res13[0].0 .4);
                let shapes_ok = res13.iter().all(|(a, c)| Self::takes_shape(a.4) && Self::takes_shape(c.4) && a.3 == n && c.3 == n && a.4 == cols && c.4 == cols)
                    && res2.iter().all(|w| Self::takes_shape(w.4) && w.4 == n && w.3 == res2[0].3)
                    && n % 32 == 0;
                if !shapes_ok {
                    return None;
                }
                (n, cols, res2[0].3, w13.len())
            }
        };
        if let LatentInput::Host(l8) = lat {
            assert_eq!(cols, l8.ahat.len(), "GPU backend: the latent's width is not the experts'");
        }
        let nb = n / 32;
        let tables = self.tables(luts);
        let rows2 = e * n2;
        let mut m = self.mid.borrow_mut();
        let sizes = [8 * e * n, 4 * e * n, 8 * e * n, 4 * e * n, 4 * e * n, 4 * e * n, 2 * e * n, 2 * e * n, 8 * e * n,
                     4 * e * n, 4 * e * n, 2 * e * nb, 8 * rows2, 4 * rows2];
        let b: Vec<Buf> = sizes.iter().enumerate().map(|(i, &s)| m[i].get(&self.dev, &self.retired, s)).collect();
        let (gd, gg, ud, ug) = (b[0], b[1], b[2], b[3]);
        // What crosses the bus in ONE buffer: the latent (written), K5's and K2B's observations (zeroed by
        // the same write), the w2 outputs' AF1 values (read back with the observations).
        // Slot 10 the experts' alignment words (u32 spread, 4 bytes of padding, u64 clamp hits), zeroed with the
        // other observations; the outputs at 11.
        let lay = exp_lay(cols, e, rows2);
        // The block: this chain's own scratch, or one a chunked step gives each token (its capacity checked first).
        let blk = match blk_at {
            Some((b, cap)) => {
                assert!(lay.end <= cap, "GPU backend: an expert chain's block of {} bytes in a caller's {cap}", lay.end);
                b
            }
            None => m[14].get(&self.dev, &self.retired, lay.end),
        };
        let at = |k: usize| blk + lay.off[k] as Buf;
        let (lab, lxb, av) = (at(0), at(1), at(11));
        let (aspread, ahits) = (at(10), at(10) + 8);
        let work = MidWork { ga: b[4], ua: b[5], g9: b[6], u9: b[7], act: b[8], aa: b[9], stats: at(2), errs: at(3) };
        let (ahat, se, od, og) = (b[10], b[11], b[12], b[13]);
        let obs = Af1Obs { base: at(4), sat: at(5), amax_lo: at(6), amax_hi: at(7), gmin: at(8), errs: at(9) };
        // The latent: written here (the hook), or already on the device (the layer step); the observation words zeroed
        // by this write either way.
        let (lab, lxb) = match lat {
            LatentInput::Host(l8) => {
                let _t = span("gpu.write");
                let mut w = vec![0u8; lay.off[11]];
                for (k, bytes) in [(0usize, bytes_of(&l8.ahat)), (1, bytes_of(&l8.scale_exps))] {
                    w[lay.off[k]..lay.off[k] + bytes.len()].copy_from_slice(bytes);
                }
                self.tx_write(blk, &w);
                (lab, lxb)
            }
            LatentInput::Device(a, x) => {
                let _t = span("gpu.write");
                let w = vec![0u8; lay.off[11] - lay.off[2]];
                self.tx_write(at(2), &w);
                (a, x)
            }
        };
        let host_sites;
        let host_sites2;
        let mut card_align = Vec::new();
        // Packed weights of at most 256 blocks a row take K3PDA, on the activations' byte planes (the
        // latent's once, m[16]; the experts' activations' after the middle, m[17]).
        // A packed expert is resident packed only within K3PDA's width (`resident_mxfp4`), so packed means K3PDA and K3A
        // only ever sees doubled codes.
        let dp4a = |packed: bool, width: usize| {
            assert!(!packed || width <= 32 * DP4A_MAX_BLOCKS, "GPU backend: a packed expert wider than K3PDA takes");
            packed
        };
        let (lpl, epl) = (m[16].get(&self.dev, &self.retired, 3 * cols), m[17].get(&self.dev, &self.retired, 3 * e * n));
        {
            let _t = span("gpu.kernel");
            if route.is_some() || res13.iter().any(|(a, c)| dp4a(a.2, cols) || dp4a(c.2, cols)) {
                self.dev.planes(lab, cols, 1, lpl);
            }
            // Batch 1: every expert's w1 and w3; the dp4a products in ONE K3PDAM launch.
            if let Some(rt) = route {
                self.routed_batch(rt, 0, e, n, cols, [lpl, lab, lxb], [gd, ud], [gg, ug], aspread, ahits, &mut card_align);
            } else {
                let mut many = Vec::with_capacity(2 * res13.len());
                for (k, ((c1, s1, p1, _, _), (c3, s3, p3, _, _))) in res13.iter().enumerate() {
                    let (o8, o4) = ((8 * k * n) as Buf, (4 * k * n) as Buf);
                    if dp4a(*p1, cols) {
                        self.stats.dp4a_products.set(self.stats.dp4a_products.get() + 1);
                        many.push(K3pdaItem { codes: *c1, w_se: *s1, planes: lpl, x_se: lxb, rows: n, cols, dots: gd + o8, e_acc: gg + o4 });
                    } else {
                        self.dev.k3a(*c1, *s1, lab, lxb, n, cols, gd + o8, gg + o4, aspread, ahits);
                    }
                    if dp4a(*p3, cols) {
                        self.stats.dp4a_products.set(self.stats.dp4a_products.get() + 1);
                        many.push(K3pdaItem { codes: *c3, w_se: *s3, planes: lpl, x_se: lxb, rows: n, cols, dots: ud + o8, e_acc: ug + o4 });
                    } else {
                        self.dev.k3a(*c3, *s3, lab, lxb, n, cols, ud + o8, ug + o4, aspread, ahits);
                    }
                }
                self.launch_k3pda_many(&many, aspread, ahits);
            }
            host_sites = self.dev.moe_middle(gd, gg, ud, ug, n, e, luts, tables, &work, ahat, se);
            if route.is_some() || res2.iter().any(|w| dp4a(w.2, n)) {
                self.dev.planes(ahat, n, e, epl);
            }
            // Batch 2: every expert's w2; the dp4a products in ONE K3PDAM launch.
            if let Some(rt) = route {
                self.routed_batch(rt, 1, e, n2, n, [epl, ahat, se], [od, od], [og, og], aspread, ahits, &mut card_align);
            } else {
                let mut r0 = 0usize;
                let mut many = Vec::with_capacity(res2.len());
                for (k, (cw, sw, pw, wrows, _)) in res2.iter().enumerate() {
                    let (a, x) = (ahat + (4 * k * n) as Buf, se + (2 * k * nb) as Buf);
                    if dp4a(*pw, n) {
                        self.stats.dp4a_products.set(self.stats.dp4a_products.get() + 1);
                        let pk = epl + (4 * 3 * (n / 4) * k) as Buf;
                        many.push(K3pdaItem { codes: *cw, w_se: *sw, planes: pk, x_se: x, rows: *wrows, cols: n, dots: od + (8 * r0) as Buf, e_acc: og + (4 * r0) as Buf });
                    } else {
                        self.dev.k3a(*cw, *sw, a, x, *wrows, n, od + (8 * r0) as Buf, og + (4 * r0) as Buf, aspread, ahits);
                    }
                    r0 += *wrows;
                }
                self.launch_k3pda_many(&many, aspread, ahits);
            }
            // The e outputs (each n2 long) over many blocks (K2MB), the partials in m[15].
            let g2 = n2.div_ceil(THREADS as usize).clamp(1, 256);
            let bp = m[15].get(&self.dev, &self.retired, 24 * e * g2);
            let parts2 = K2mParts { found: bp, gmin: bp + (4 * e * g2) as Buf, lo: bp + (8 * e * g2) as Buf, hi: bp + (16 * e * g2) as Buf };
            host_sites2 = self.dev.k2mb(od, og, n2, e, g2, &parts2, av, &obs);
        }
        drop(m);
        Some(ExpPending { blk, lay, e, n2, rows2, host_sites, host_sites2, card_align })
    }

    /// The launched chain's outputs on the device: the experts' AF1 values (e × n2 i32, expert-major) and bases (e i32).
    fn experts_output(p: &ExpPending) -> (Buf, Buf) {
        (p.blk + p.lay.off[11] as Buf, p.blk + p.lay.off[4] as Buf)
    }

    /// After the caller's sync: the experts' AF1 outputs and the Sites.
    fn experts_finish(&self, pend: ExpPending) -> (Vec<Af1>, Sites) {
        let _t = span("gpu.read");
        let r = self.tx_read(pend.blk + pend.lay.off[2] as Buf, pend.lay.off[11] + 4 * pend.rows2 - pend.lay.off[2]);
        self.experts_decode(&r, pend)
    }

    /// [`Self::experts_finish`] for a caller that keeps only the Sites (the whole-layer step, whose aggregation reads
    /// the w2 outputs on the device): the block's words up to the outputs, which are NOT read back (at K3.1 16 × 3,584
    /// × 4 bytes a MoE layer).
    fn experts_finish_sites(&self, pend: ExpPending) -> Sites {
        let _t = span("gpu.read");
        let r = self.tx_read(pend.blk + pend.lay.off[2] as Buf, pend.lay.off[11] - pend.lay.off[2]);
        self.experts_decode_sites(&r, pend)
    }

    /// A launched expert chain's block (`r`: from its slot 2 through its outputs) into the w2 outputs' AF1 and the Sites,
    /// as [`Self::experts_finish`] reads them: ONE decoding for the one-token chain and each token of the chunked step.
    fn experts_decode(&self, r: &[u8], pend: ExpPending) -> (Vec<Af1>, Sites) {
        let (o11, o4, e, n2, rows2) = (pend.lay.off[11] - pend.lay.off[2], pend.lay.off[4] - pend.lay.off[2], pend.e, pend.n2, pend.rows2);
        let vals: Vec<i32> = vec_of(&r[o11..o11 + 4 * rows2]);
        let bases: Vec<i32> = vec_of(&r[o4..o4 + 4 * e]);
        let sites = self.experts_decode_sites(r, pend);
        let out: Vec<Af1> = (0..e).map(|k| Af1 { vals: vals[k * n2..(k + 1) * n2].to_vec(), e: bases[k] }).collect();
        (out, sites)
    }

    /// The Sites of a launched expert chain's block (`r`: from its slot 2, at least up to its outputs), and the chain's
    /// counts: [`Self::experts_decode`]'s, for a caller that does not read the outputs.
    fn experts_decode_sites(&self, r: &[u8], pend: ExpPending) -> Sites {
        let ExpPending { lay, e, host_sites, host_sites2, card_align, .. } = pend;
        let sl = |k: usize, len: usize| &r[lay.off[k] - lay.off[2]..lay.off[k] - lay.off[2] + len];
        let aw = sl(10, 16);
        let (spread, hits) = (u32::from_le_bytes(aw[0..4].try_into().unwrap()), u64::from_le_bytes(aw[8..16].try_into().unwrap()));
        let mut sites = match host_sites {
            Some(s) => s,
            None => {
                let errs: Vec<i32> = vec_of(sl(3, 4 * e));
                assert!(errs.iter().all(|&x| x == 0), "GPU backend: K5 hit a bound the machine asserts");
                let st = sl(2, MID_STATS * e);
                let mut s = Sites::new();
                for k in 0..e {
                    mid_stats_to_sites(&st[k * MID_STATS..(k + 1) * MID_STATS], &mut s);
                }
                s
            }
        };
        match host_sites2 {
            Some(s) => sites.merge(s),
            None => {
                let errs: Vec<i32> = vec_of(sl(9, 4 * e));
                assert!(errs.iter().all(|&x| x == 0), "GPU backend: K2B hit a bound the machine asserts");
                let sat: Vec<u64> = vec_of(sl(5, 8 * e));
                let (lo, hi): (Vec<u64>, Vec<u64>) = (vec_of(sl(6, 8 * e)), vec_of(sl(7, 8 * e)));
                let gmin: Vec<i32> = vec_of(sl(8, 4 * e));
                for k in 0..e {
                    af1b_obs_to_sites(sat[k], lo[k], hi[k], gmin[k], &mut sites);
                }
            }
        }
        // The products' alignment Sites, with `Sites::merge`'s rule (the spread by max, the hits by sum).
        sites.max_align_spread = sites.max_align_spread.max(spread);
        sites.align_clamp_hits += hits;
        for (s, h) in card_align {
            sites.max_align_spread = sites.max_align_spread.max(s);
            sites.align_clamp_hits += h;
        }
        self.stats.expert_calls.set(self.stats.expert_calls.get() + 3 * e as u64);
        self.stats.mid_calls.set(self.stats.mid_calls.get() + 1);
        sites
    }

    /// LAUNCHES the chained dense MLP (the shared expert; layer 0's FFN) on `x`, the host's or one already on
    /// the device (values, and its host-known base), the output stored in the block's own region or at `out` (values,
    /// base). The caller synchronizes, then [`Self::dense_finish`] reads (the values only when not redirected).
    fn dense_launch(&self, names: [&str; 3], ws: [&Int16Tensor; 3], x: DenseInput<'_>, out: Option<(Buf, Buf)>, luts: &Luts) -> Option<DensePending> {
        // MULTI-BLOCK: the dense MLP chained on the device, every vector-wide reduction spread
        // over ceil(n / THREADS) blocks (one block a vector starved the A100, measured). K1 (gate), K1 (up),
        // K2M (g), K2M (u), the middle's two passes, the down grids from the activation's base, K1 (down, on the
        // activation's AF1 values), K2M (down). One sync; only the final AF1 values come back.
        let [gw, uw, dw] = ws;
        let (i, h) = (gw.rows, gw.cols);
        if self.noshared || uw.rows != i || uw.cols != h || dw.rows != h || dw.cols != i || x.len() != h {
            return None;
        }
        let blocks = |n: usize| n.div_ceil(THREADS as usize).clamp(1, 256);
        let (gi, gh) = (blocks(i), blocks(h));
        let gmax = gi.max(gh);
        let tables = self.tables(luts);
        let mut s = self.dense.borrow_mut();
        // What crosses the bus in ONE buffer: x, the gate and up row grids, the down row exponents
        // (written), 27 observation slots of 8 bytes (zeroed by the same write), the output's AF1 values (read back with
        // the slots). The slots: g's store (base, sat, amax lo, amax hi, finest grid, error) 0-5, u's 6-11, down's
        // 12-17; the middle's Q6.9 saturations 18, the activation's base 19, the two Q6.9 amaxes 20-21, the
        // activation's amax lo/hi 22-23, its grid 24, its store's saturations 25, the middle's error 26.
        let lay = packed(&[4 * h, 4 * i, 4 * i, 4 * h, 8 * 27, 4 * h]);
        let blk = s[0].get(&self.dev, &self.retired, lay.end);
        let at = |k: usize| blk + lay.off[k] as Buf;
        let slot = |k: usize| at(4) + (8 * k) as Buf;
        let sizes = [8 * i, 8 * i, 4 * i, 4 * i, 4 * h, 8 * h, 8 * i, 48 * gi, 4 * i, 4 * gmax, 4 * gmax, 8 * gmax, 8 * gmax];
        let b: Vec<Buf> = sizes.iter().enumerate().map(|(k, &sz)| s[1 + k].get(&self.dev, &self.retired, sz)).collect();
        let (gd, ud, ga, ua, dgr, ddots) = (b[0], b[1], b[2], b[3], b[4], b[5]);
        let mid = MidPasses { act: b[6], part: b[7], q69_sat: slot(18), aa: b[8], abase: slot(19), q69_amax: slot(20),
                              act_lo: slot(22), act_hi: slot(23), act_grid: slot(24), act_sat: slot(25), err: slot(26) };
        let obs = |k: usize| Af1Obs { base: slot(k), sat: slot(k + 1), amax_lo: slot(k + 2), amax_hi: slot(k + 3), gmin: slot(k + 4), errs: slot(k + 5) };
        let (og, ou, od) = (obs(0), obs(6), obs(12));
        let parts = K2mParts { found: b[9], gmin: b[10], lo: b[11], hi: b[12] };
        let xe = x.base();
        let gg: Vec<i32> = (0..i).map(|r| gw.e_rows[r] + xe).collect();
        let ug: Vec<i32> = (0..i).map(|r| uw.e_rows[r] + xe).collect();
        // x: written here (the hook) or already on the device (the layer step); the grids from its (host-known) base.
        let xb = {
            let _t = span("gpu.write");
            let mut w = vec![0u8; lay.off[5]];
            if let DenseInput::Host(xa) = x {
                w[..4 * h].copy_from_slice(bytes_of(&xa.vals));
            }
            for (k, bytes) in [(1usize, bytes_of(&gg)), (2, bytes_of(&ug)), (3, bytes_of(&dw.e_rows))] {
                w[lay.off[k]..lay.off[k] + bytes.len()].copy_from_slice(bytes);
            }
            match x {
                DenseInput::Host(_) => {
                    self.tx_write(blk, &w);
                    at(0)
                }
                DenseInput::Device(v, _, _) => {
                    self.tx_write(at(1), &w[lay.off[1]..]);
                    v
                }
            }
        };
        // The output: the block's own region, or where the caller wants it (values, and its base in place of slot 12).
        let (ov, ob) = match out {
            Some((v, b)) => (v, b),
            None => (at(5), slot(12)),
        };
        let od = Af1Obs { base: ob, ..od };
        let hs: Vec<Option<Sites>>;
        {
            let _t = span("gpu.kernel");
            self.k1_sharded(names[0], ws[0], xb, gd);
            self.k1_sharded(names[1], ws[1], xb, ud);
            let h1 = self.dev.k2m(gd, at(1), i, gi, &parts, ga, &og);
            let h2 = self.dev.k2m(ud, at(2), i, gi, &parts, ua, &ou);
            let h3 = self.dev.mid_passes(ga, og.base, ua, ou.base, i, gi, luts, tables, &mid);
            self.k1_sharded(names[2], ws[2], mid.aa, ddots);
            let h4 = self.dev.k2m_rows(ddots, at(3), mid.abase, dgr, h, gh, &parts, ov, &od);
            hs = vec![h1, h2, h3, h4];
        }
        drop(s);
        Some(DensePending { blk, lay, h, hs, redirected: out.is_some() })
    }

    /// After the caller's sync: the dense chain's output (its values empty when redirected; the base from slot 12, or the
    /// caller's) and its Sites.
    fn dense_finish(&self, pend: DensePending) -> (Af1, Sites) {
        let DensePending { blk, lay, h, hs, redirected } = pend;
        let at = |k: usize| blk + lay.off[k] as Buf;
        let _t = span("gpu.read");
        let r = self.tx_read(at(4), lay.off[5] + 4 * h - lay.off[4]);
        let w32 = |k: usize| i32::from_le_bytes(r[8 * k..8 * k + 4].try_into().unwrap());
        let vals: Vec<i32> = if redirected { Vec::new() } else { vec_of(&r[lay.off[5] - lay.off[4]..lay.off[5] - lay.off[4] + 4 * h]) };
        let base = w32(12);
        let sites = Self::dense_sites(&r, hs);
        self.stats.dense_calls.set(self.stats.dense_calls.get() + 3);
        self.stats.shared_calls.set(self.stats.shared_calls.get() + 1);
        (Af1 { vals, e: base }, sites)
    }

    /// The shared expert's chain: its 27 observation slots (`r`, 8 bytes each) and its handles into the Sites the host path
    /// records, as [`Self::dense_finish`] reads them: ONE decoding for the one-token chain and each token of the chunked
    /// step.
    fn dense_sites(r: &[u8], hs: Vec<Option<Sites>>) -> Sites {
        let w64 = |k: usize| u64::from_le_bytes(r[8 * k..8 * k + 8].try_into().unwrap());
        let w32 = |k: usize| i32::from_le_bytes(r[8 * k..8 * k + 4].try_into().unwrap());
        let mut sites = Sites::new();
        if hs.iter().all(|x| x.is_some()) {
            for x in hs.into_iter().flatten() {
                sites.merge(x);
            }
        } else {
            // The GPU's observations, through the SAME site calls the machine's conversions make.
            for k in [0usize, 6] {
                assert!(w32(k + 5) == 0, "GPU backend: K2M hit a bound the machine asserts");
                af1b_obs_to_sites(w64(k + 1), w64(k + 2), w64(k + 3), w32(k + 4), &mut sites);
            }
            assert!(w32(26) == 0, "GPU backend: the dense middle hit a bound the machine asserts");
            sites.add_fixed_grid_sat("af1_q69", w64(18));
            for v in [w64(20) as i64, w64(21) as i64] {
                sites.observe_amax_int("af1_q69_preclamp", v, -9);
            }
            af1b_obs_to_sites(w64(25), w64(22), w64(23), w32(24), &mut sites);
            assert!(w32(17) == 0, "GPU backend: K2M (down) hit a bound the machine asserts");
            af1b_obs_to_sites(w64(13), w64(14), w64(15), w32(16), &mut sites);
        }
        sites
    }

    /// The KDA residency's OWNERSHIP check, before a device step of `layer`. A state whose truth is on the device
    /// (either flag) must carry the slots' record; otherwise another state's upload or step has overwritten its device
    /// copy (or it is a clone its original already stepped), its truth is lost, and this PANICS instead of stepping on
    /// the other state's values. A state with neither flag set will upload: it takes a fresh tag. The step about to run
    /// advances both versions.
    fn kda_owner(&self, layer: usize, state: &mut KdaLayerState) {
        let mut rec = self.kda_rec.borrow_mut();
        if state.on_device() || state.conv_on_device() {
            let held = rec.get(&layer).copied();
            assert!(
                held == Some(state.device_record()),
                "GPU backend: layer {layer}'s KDA state on the device was overwritten by another state (or this is a clone its \
                 original already stepped): sync a state before switching states (record {:?}, the slot's {held:?})",
                state.device_record()
            );
        } else {
            self.kda_tag.set(self.kda_tag.get() + 1);
            rec.insert(layer, (self.kda_tag.get(), 0));
        }
        let e = rec.get_mut(&layer).expect("a slot record");
        e.1 += 1;
        state.set_device_record(*e);
    }

    /// The KDA prep's four tables (σ, expg, sp, exp), uploaded once.
    fn tables4(&self, luts: &Luts) -> [Buf; 4] {
        if let Some(t) = *self.tables4.borrow() {
            return t;
        }
        let sig: Vec<u16> = (0..=u16::MAX).map(|x| luts.sig(x as i16)).collect();
        let expg: Vec<u16> = (0..=u16::MAX).map(|x| luts.expg(x as i16)).collect();
        let sp: Vec<i16> = (0..=u16::MAX).map(|x| luts.sp(x as i16)).collect();
        let exp: Vec<u16> = (0..=u16::MAX).map(|x| luts.exp(x as i16)).collect();
        // One group owner for the four tables: a failure at any write frees the ones before it.
        // The array is built from the guarded handles and INSERTED first; the guard is disarmed only after the cache
        // owns it (a panic between the disarm and the assignment would leak the tables).
        let mut g = FreeOnDrop::new(self);
        g.upload(bytes_of(&sig));
        g.upload(bytes_of(&expg));
        g.upload(bytes_of(&sp));
        g.upload(bytes_of(&exp));
        let t: [Buf; 4] = g.bufs[..].try_into().expect("four tables");
        *self.tables4.borrow_mut() = Some(t);
        g.take();
        t
    }

    /// An i16 array resident under `name` (the bytes uploaded on first use only).
    /// Bytes resident under `name` (a tag a kernel reads).
    fn resident_i16_bytes(&self, name: &str, data: &[u8]) -> Buf {
        self.resident(name, 1, data.len(), || Resident { weights: self.upload(data), w_se: None, rows: 1, cols: data.len(), packed: false }).0
    }

    fn resident_i16(&self, name: &str, data: &[i16]) -> Buf {
        self.resident(name, 1, data.len(), || Resident { weights: self.upload(bytes_of(data)), w_se: None, rows: 1, cols: data.len(), packed: false }).0
    }

    /// A matrix's int16 values and its row exponents, resident under its name (and `name#e_rows`).
    fn resident_rows(&self, name: &str, w: &Int16Tensor) -> (Buf, Buf) {
        let q = self.resident(name, w.rows, w.cols, || Resident { weights: self.upload(bytes_of(&w.q)), w_se: None, rows: w.rows, cols: w.cols, packed: false }).0;
        let e = self.resident(&format!("{name}#e_rows"), w.rows, 1, || Resident { weights: self.upload(bytes_of(&w.e_rows)), w_se: None, rows: w.rows, cols: 1, packed: false }).0;
        (q, e)
    }

    pub fn device_name(&self) -> String {
        self.dev.name()
    }

    /// **Free every device buffer this backend holds** ([`MatmulBackend::release`]):
    /// - the resident weights and their scales, and the expert LRU;
    /// - the KDA states, their slot records and conv windows, and the last heads' outputs;
    /// - the MLA and DSA mirrors;
    /// - the constant tables;
    /// - every grow-only scratch buffer.
    ///
    /// The device is synced first (no launched kernel may still read a freed buffer). The tags stay monotonic, so no
    /// host record made before can match a slot made after: the next call uploads afresh. A host state still marked as
    /// held here (`KdaLayerState::on_device`) loses its device copy: sync it first.
    pub fn release_all(&self) {
        assert!(
            !self.retired.get(),
            "GPU backend: retired: an earlier release failed partway, so the device may hold buffers this backend no longer records (give the next ruling a fresh backend)"
        );
        // Set for the whole release: a free that fails unwinds with it set, which retires the backend.
        self.retired.set(true);
        let dev: &dyn Device = &self.dev;
        dev.sync();
        for (_, r) in self.resident.borrow_mut().drain() {
            dev.free(r.weights);
            if let Some(se) = r.w_se {
                dev.free(se);
            }
        }
        self.expert_lru.borrow_mut().clear();
        for (_, (t, _)) in self.expert_tables.borrow_mut().drain() {
            if let Some(t) = t {
                dev.free(t.table);
            }
        }
        for ((_, c), b) in self.shard_res.borrow_mut().drain() {
            if c == 0 {
                dev.free(b);
            } else {
                self.shards[c - 1].free(b);
            }
        }
        for (c, set) in self.shard_scratch.borrow_mut().iter_mut().enumerate() {
            release_scratch(&self.shards[c], &mut set[..]);
        }
        for ((_, c), (codes, scales, ..)) in self.shard_exp.borrow_mut().drain() {
            for b in [codes, scales] {
                if c == 0 {
                    dev.free(b);
                } else {
                    self.shards[c - 1].free(b);
                }
            }
        }
        for (_, cards) in self.placed_tables.borrow_mut().drain() {
            for (c, b) in cards.into_iter().enumerate() {
                if c == 0 {
                    dev.free(b);
                } else {
                    self.shards[c - 1].free(b);
                }
            }
        }
        release_scratch(dev, &mut self.w2p.borrow_mut()[..]);
        for (_, (t, _)) in self.shard_tables.borrow_mut().drain() {
            if let Some((_, cards)) = t {
                for (c, b) in cards.into_iter().enumerate() {
                    if c == 0 {
                        dev.free(b);
                    } else {
                        self.shards[c - 1].free(b);
                    }
                }
            }
        }
        self.stats.expert_bytes.set(0);
        for (_, (b, _)) in self.kda_state.borrow_mut().drain() {
            dev.free(b);
        }
        self.kda_rec.borrow_mut().clear();
        for (_, (vals, bases, _, _)) in self.kwin.borrow_mut().drain() {
            dev.free(vals);
            dev.free(bases);
        }
        self.last_kda.set(None);
        for (_, (_, _, _, kp, kr, v)) in self.mla.borrow_mut().drain() {
            dev.free(kp);
            dev.free(kr);
            dev.free(v);
        }
        for (_, (_, _, _, keys)) in self.dsa.borrow_mut().drain() {
            dev.free(keys);
        }
        if let Some(t) = self.tables.borrow_mut().take() {
            t.into_iter().for_each(|b| dev.free(b));
        }
        if let Some(t) = self.tables4.borrow_mut().take() {
            t.into_iter().for_each(|b| dev.free(b));
        }
        release_scratch(dev, &mut self.scratch.borrow_mut()[..]);
        release_scratch(dev, &mut self.mid.borrow_mut()[..]);
        release_scratch(dev, &mut self.kda.borrow_mut()[..]);
        release_scratch(dev, &mut self.dense.borrow_mut()[..]);
        release_scratch(dev, &mut self.katt.borrow_mut()[..]);
        release_scratch(dev, &mut self.lstep.borrow_mut()[..]);
        release_scratch(dev, &mut self.lchunk.borrow_mut()[..]);
        release_scratch(dev, &mut self.kchunk.borrow_mut()[..]);
        release_scratch(dev, &mut self.echunk.borrow_mut()[..]);
        release_scratch(dev, &mut self.mla_s.borrow_mut()[..]);
        release_scratch(dev, &mut self.mla_a.borrow_mut()[..]);
        release_scratch(dev, &mut self.mla_h.borrow_mut()[..]);
        *self.mla_pend.borrow_mut() = None;
        release_scratch(dev, std::slice::from_mut(&mut *self.lres.borrow_mut()));
        self.lres_rec.set(ResidualRec::default());
        release_scratch(dev, &mut self.dsa_s.borrow_mut()[..]);
        self.retired.set(false);
    }

    /// Whether a release failed partway on this backend ([`GpuBackend::release_all`]): it refuses every later release.
    pub fn is_retired(&self) -> bool {
        self.retired.get()
    }
    /// **Free a buffer whose ownership is being transferred away from a cache:** a failed free leaves the device
    /// possibly holding it, so the backend RETIRES before the failure is surfaced (the release path's
    /// rule). During an unwind the original error is preserved and the retirement recorded.
    fn free_owned(&self, b: Buf) {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.dev.free(b)));
        if let Err(p) = r {
            self.retired.set(true);
            if !std::thread::panicking() {
                std::panic::resume_unwind(p);
            }
        }
    }

    /// **The KDA recurrence state through ONE upload implementation:** fresh buffer in a group, write, insert, then
    /// disarm and publish `on_device` (a first-write failure on a four-element recurrence left 16 bytes
    /// live; both callers allocated before writing and registered afterward).
    fn kda_state_upload(&self, layer: usize, state: &mut kanonic_machine::state::KdaLayerState, n: usize) {
        let mut m = self.kda_state.borrow_mut();
        if state.on_device() {
            return;
        }
        let mut group = FreeOnDrop::new(self);
        let buf = match m.get(&layer) {
            Some(&(b, len)) if len == n => b,
            _ => {
                if let Some((b, _)) = m.remove(&layer) {
                    self.free_owned(b);
                }
                group.alloc(4 * n)
            }
        };
        {
            let _t = span("gpu.upload");
            self.dev.write(buf, bytes_of(state.s()));
        }
        m.insert(layer, (buf, n));
        group.take(); // the map owns the buffer
        state.set_on_device(true);
        self.stats.kda_uploads.set(self.stats.kda_uploads.get() + 1);
    }

    /// The counters, shared, so they stay readable once the backend belongs to the model.
    pub fn stats(&self) -> Rc<GpuStats> {
        Rc::clone(&self.stats)
    }

    fn upload(&self, data: &[u8]) -> Buf {
        let _t = span("gpu.upload");
        let mut guard = FreeOnDrop::new(self);
        guard.upload(data);
        guard.take().pop().expect("the buffer")
    }

    /// The resident copy of `name`, uploaded by `make` on first use; its shape must not change under one name.
    fn resident(&self, name: &str, rows: usize, cols: usize, make: impl FnOnce() -> Resident) -> (Buf, Option<Buf>, bool) {
        let (out, fresh) = {
            let mut res = self.resident.borrow_mut();
            let mut fresh = false;
            let r = res.entry(name.to_string()).or_insert_with(|| {
                self.stats.tensors_uploaded.set(self.stats.tensors_uploaded.get() + 1);
                fresh = true;
                make()
            });
            assert!(r.rows == rows && r.cols == cols, "GPU backend: `{name}` changed shape under one name");
            ((r.weights, r.w_se, r.packed), fresh)
        };
        // An expert entry under a budget is stamped with the current epoch (pinned for this launch); a
        // fresh one is counted and the budget restored.
        if self.expert_budget.is_some() && name.contains(".experts.") {
            let bytes = (if out.2 { rows * cols / 2 } else { rows * cols }) + 2 * rows * (cols / 32);
            let mut lru = self.expert_lru.borrow_mut();
            let e = lru.entry(name.to_string()).or_insert((0, bytes));
            e.0 = self.epoch.get();
            if fresh {
                self.stats.expert_bytes.set(self.stats.expert_bytes.get() + bytes as u64);
            }
            drop(lru);
            if fresh {
                self.evict_experts();
            }
        }
        out
    }

    /// Restore the expert budget. The device is synced first (no launched kernel may still read an evicted
    /// buffer); then the least recently used entries NOT stamped with the current epoch are freed until the resident
    /// expert bytes fit. If the current launch's pinned experts alone exceed the budget, this PANICS: the budget is
    /// below one layer-token's experts.
    fn evict_experts(&self) {
        let Some(budget) = self.expert_budget else { return };
        if self.stats.expert_bytes.get() as usize > budget {
            self.dev.sync();
            let now = self.epoch.get();
            let mut cands: Vec<(u64, String, usize)> =
                self.expert_lru.borrow().iter().filter(|(_, &(st, _))| st < now).map(|(n, &(st, b))| (st, n.clone(), b)).collect();
            cands.sort();
            for (_, n, b) in cands {
                if self.stats.expert_bytes.get() as usize <= budget {
                    break;
                }
                let r = self.resident.borrow_mut().remove(&n).expect("an LRU entry is resident");
                self.free_owned(r.weights);
                if let Some(se) = r.w_se {
                    self.free_owned(se);
                }
                self.expert_lru.borrow_mut().remove(&n);
                self.stats.expert_bytes.set(self.stats.expert_bytes.get() - b as u64);
                self.stats.expert_evictions.set(self.stats.expert_evictions.get() + 1);
            }
            assert!(
                self.stats.expert_bytes.get() as usize <= budget,
                "GPU backend: the expert budget ({budget} bytes) is below one launch's pinned experts ({} bytes)",
                self.stats.expert_bytes.get()
            );
        }
        self.stats.expert_bytes_peak.set(self.stats.expert_bytes_peak.get().max(self.stats.expert_bytes.get()));
    }

    /// An expert tensor's resident copy: its packed bytes (or doubled codes) and its scale exponents. The codes/scales
    /// guard stays armed through the insertion into the vacant resident entry, is disarmed once the cache owns the
    /// handles and BEFORE eviction can panic (a panic in eviction while the guard still owns the same
    /// handles would free them twice; disarming before insertion would leak them if the insertion panicked).
    fn resident_mxfp4(&self, name: &str, w: &Mxfp4Tensor) -> (Buf, Buf, bool) {
        if let Some(r) = self.resident.borrow().get(name) {
            assert!(r.rows == w.rows && r.cols == w.cols, "GPU backend: `{name}` changed shape under one name");
            let h = (r.weights, r.w_se.expect("an expert has scales"), r.packed);
            if self.expert_budget.is_some() && name.contains(".experts.") {
                if let Some(e) = self.expert_lru.borrow_mut().get_mut(name) {
                    e.0 = self.epoch.get();
                }
            }
            return h;
        }
        // One group owner for the expert's codes and scales: a failure at the second upload frees
        // the first, never leaves it to the process.
        let mut g = FreeOnDrop::new(self);
        // A packed expert goes to K3PDA, which stages at most DP4A_MAX_BLOCKS (256) blocks a row; K3.1's experts are 112
        // and 96 blocks (3,584 and 3,072 columns), and the qualification's widest K3 record is 224 (7,168 columns). An
        // unpacked one (the DenseBf16 fixture's fake-quantized experts) is uploaded as its doubled codes, for K3A. A packed
        // expert wider than K3PDA stages has no card route: K3A is qualified on no record that wide, and no model has
        // such an expert.
        let packed = w.packed().is_some();
        assert!(!packed || w.cols <= 32 * DP4A_MAX_BLOCKS, "GPU backend: `{name}`: a packed expert wider than K3PDA's {DP4A_MAX_BLOCKS} blocks has no card route");
        let _ = match w.packed() {
            Some(p) if packed => g.upload(p),
            _ => g.upload(bytes_of(&w.doubled()[..])),
        };
        let _ = g.upload(bytes_of(&w.scale_exps));
        let (codes, scales) = (g.bufs[0], g.bufs[1]);
        {
            let mut res = self.resident.borrow_mut();
            assert!(!res.contains_key(name), "GPU backend: `{name}` inserted twice");
            res.insert(name.to_string(), Resident { weights: codes, w_se: Some(scales), rows: w.rows, cols: w.cols, packed });
        }
        g.take(); // the cache owns the handles; disarm before eviction
        self.stats.tensors_uploaded.set(self.stats.tensors_uploaded.get() + 1); // counted once the cache holds it
        if self.expert_budget.is_some() && name.contains(".experts.") {
            let bytes = (if packed { w.rows * w.cols / 2 } else { w.rows * w.cols }) + 2 * w.rows * (w.cols / 32);
            let mut lru = self.expert_lru.borrow_mut();
            let e = lru.entry(name.to_string()).or_insert((0, bytes));
            e.0 = self.epoch.get();
            drop(lru);
            self.stats.expert_bytes.set(self.stats.expert_bytes.get() + bytes as u64);
            self.evict_experts();
        }
        (codes, scales, packed)
    }

    /// An expert tensor's resident copy by NAME; the host tensor is fetched (and counted) only when this
    /// backend does not hold the name yet. Returns (codes, scales, packed, rows, cols).
    fn resident_mxfp4_named(&self, name: &str, fetch: &dyn Fn(&str) -> Rc<Mxfp4Tensor>) -> (Buf, Buf, bool, usize, usize) {
        let hit = self.resident.borrow().get(name).map(|r| (r.weights, r.w_se.expect("an expert has scales"), r.packed, r.rows, r.cols));
        if let Some(h) = hit {
            // A HIT is stamped too, so it is pinned for this launch. (Found by the 3 MB claim run: an
            // unstamped hit was evicted by a later miss of the same launch, and the launch read the freed buffer.)
            if let Some(e) = self.expert_lru.borrow_mut().get_mut(name) {
                e.0 = self.epoch.get();
            }
            return h;
        }
        self.stats.host_fetches.set(self.stats.host_fetches.get() + 1);
        let w = fetch(name);
        let (c, s, p) = self.resident_mxfp4(name, &w);
        (c, s, p, w.rows, w.cols)
    }

    /// Layer `mpre`'s routed experts in one device table ([`ExpertTable`]) when no budget can evict them and every one
    /// of them is resident with the shapes the chain takes. The layer step then routes on the device. Built once a
    /// layer and freed with the backend's buffers; `None` is looked at again only after more tensors were uploaded.
    fn get_expert_table(&self, mpre: &str, num_experts: usize) -> Option<ExpertTable> {
        if self.expert_budget.is_some() || self.nomid || num_experts == 0 {
            return None;
        }
        let uploaded = self.stats.tensors_uploaded.get();
        if let Some(&(t, at)) = self.expert_tables.borrow().get(mpre) {
            if t.is_some() || at == uploaded {
                return t;
            }
        }
        let built = (|| {
            let res = self.resident.borrow();
            let mut words: Vec<u64> = Vec::with_capacity(9 * num_experts);
            let mut shape = [(0usize, 0usize); 3];
            for e in 0..num_experts {
                for (m, w) in ["w1", "w3", "w2"].iter().enumerate() {
                    let r = res.get(&format!("{mpre}experts.{e}.{w}.weight"))?;
                    if e == 0 {
                        shape[m] = (r.rows, r.cols);
                    } else if shape[m] != (r.rows, r.cols) {
                        return None;
                    }
                    words.extend([r.weights, r.w_se?, u64::from(r.packed)]);
                }
            }
            let ((n, cols), (n3, c3), (n2, c2)) = (shape[0], shape[1], shape[2]);
            let ok = n3 == n && c3 == cols && c2 == n && n % 32 == 0 && Self::takes_shape(cols) && Self::takes_shape(n);
            ok.then_some((words, n, cols, n2))
        })();
        let t = built.map(|(words, n, cols, n2)| ExpertTable { table: self.upload(bytes_of(&words)), n_experts: num_experts, n, cols, n2 });
        self.expert_tables.borrow_mut().insert(mpre.to_string(), (t, uploaded));
        t
    }

    /// **Shard the FFN half's dense products** over `devices` besides this backend's own (card 0, the home card).
    /// - A product's rows are split as equally as integers allow, and card c holds only its slice (resident once).
    /// - Each dot is K1's whichever card computes it; only where it runs moves.
    /// - The chunked step is turned off: every token takes the one-token step, whose FFN products are the sharded ones.
    /// - Peer access is enabled where the cards allow it. Then every card's copies are tested both ways, a 1-D and a
    ///   2-D pattern home → card → home: a copy that does not bring the pattern back refuses the cards (`Err`).
    /// w2 placed WHOLE on the cards instead of striped by rows: expert e's on card e mod N, and on a second
    /// card (N / 2 further) for each expert `twice` names. A selected expert's w2 batch runs on one of its placements, the
    /// less loaded so far in the token's slot order. Only with shards (`with_shards`); w2 is then never sliced.
    pub fn with_w2_placed(mut self, twice: &[usize]) -> GpuBackend<D> {
        self.w2_twice = Some(twice.iter().copied().collect());
        self
    }

    /// Expert `e`'s w2 placements over the `n` cards: the primary, and a second for an expert `w2_twice` names.
    fn w2_homes(&self, e: usize, n: usize) -> (usize, Option<usize>) {
        let a = e % n;
        let second = self.w2_twice.as_ref().filter(|t| t.contains(&e) && n > 1).map(|_| (a + (n / 2).max(1)) % n);
        (a, second.filter(|&b| b != a))
    }

    pub fn with_shards(mut self, devices: Vec<D>) -> Result<GpuBackend<D>, String> {
        for d in &devices {
            self.dev.enable_peer(d);
            d.enable_peer(&self.dev);
        }
        self.shard_scratch = RefCell::new(devices.iter().map(|_| Default::default()).collect());
        self.shards = devices;
        self.nochunk = true;
        self.check_shard_copies()?;
        Ok(self)
    }

    /// The cards' copies, home → card → home, of a 1-D pattern (4,099 bytes) and a 2-D one (9 rows of 37 bytes at
    /// pitches 64 there and 53 back), each read back and compared byte for byte; every buffer freed after.
    fn check_shard_copies(&self) -> Result<(), String> {
        let pat: Vec<u8> = (0..4099u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        for (c, d) in self.shards.iter().enumerate() {
            let (h0, d0, h1) = (self.dev.alloc(pat.len()), d.alloc(64 * 9), self.dev.alloc(pat.len()));
            self.dev.write(h0, &pat);
            let d1 = d.alloc(pat.len());
            d.copy_from(d1, &self.dev, h0, pat.len());
            let there = d.read(d1, pat.len());
            self.dev.copy_from(h1, d, d1, pat.len());
            let back = self.dev.read(h1, pat.len());
            d.copy2d_from(d0, 64, &self.dev, h0, 37, 37, 9);
            self.dev.copy2d_from(h1, 53, d, d0, 64, 37, 9);
            let back2 = self.dev.read(h1, 53 * 8 + 37);
            for b in [h0, h1] {
                self.dev.free(b);
            }
            for b in [d0, d1] {
                d.free(b);
            }
            let rows_ok = (0..9).all(|r| back2[53 * r..53 * r + 37] == pat[37 * r..37 * r + 37]);
            if there != pat || back != pat || !rows_ok {
                return Err(format!("the copies between card 0 and card {} do not bring a pattern back", c + 1));
            }
        }
        Ok(())
    }

    /// A matrix's row exponents alone, resident under `name#e_rows`: a sharded product's values live in its cards'
    /// slices, and the stores after it read the exponents here.
    fn resident_erows(&self, name: &str, w: &Int16Tensor) -> Buf {
        self.resident(&format!("{name}#e_rows"), w.rows, 1, || Resident { weights: self.upload(bytes_of(&w.e_rows)), w_se: None, rows: w.rows, cols: 1, packed: false }).0
    }

    /// The rows card c computes of a `rows`-row product: [c·rows/N, (c+1)·rows/N) over N = 1 + the shards.
    fn shard_cut(&self, rows: usize, c: usize) -> (usize, usize) {
        let n = self.shards.len() + 1;
        (c * rows / n, (c + 1) * rows / n)
    }

    /// Card c's resident slice of `name` (its rows r0..r1 of `w`), uploaded on first use.
    fn shard_slice(&self, c: usize, name: &str, w: &Int16Tensor, r0: usize, r1: usize) -> Buf {
        if let Some(&b) = self.shard_res.borrow().get(&(name.to_string(), c)) {
            return b;
        }
        let bytes = bytes_of(&w.q[r0 * w.cols..r1 * w.cols]);
        let b = if c == 0 {
            self.upload(bytes)
        } else {
            let d = &self.shards[c - 1];
            let b = d.alloc(bytes.len().max(1));
            d.write(b, bytes);
            b
        };
        self.stats.tensors_uploaded.set(self.stats.tensors_uploaded.get() + 1);
        self.shard_res.borrow_mut().insert((name.to_string(), c), b);
        b
    }

    /// A sharded backend's first MoE step at a layer: every routed expert tensor of the layer (fetched by name) sliced
    /// to the cards, as `preload_experts` does before a timed run. With w2 placed, w2 is placed whole instead.
    fn shard_preload_layer(&self, mpre: &str, num_experts: usize, fetch: &dyn Fn(&str) -> Rc<Mxfp4Tensor>) {
        let placed = self.w2_twice.is_some();
        for e in 0..num_experts {
            for w in ["w1", "w3", "w2"] {
                if w == "w2" && placed {
                    continue;
                }
                let name = format!("{mpre}experts.{e}.{w}.weight");
                if !self.shard_exp.borrow().contains_key(&(name.clone(), 0)) {
                    let t = fetch(&name);
                    self.preload_mxfp4(&name, &t);
                }
            }
        }
        if placed {
            self.place_w2_layer(mpre, num_experts, fetch);
        }
    }

    /// With w2 placed: layer `mpre`'s whole w2 on each card that holds it (under `name#whole`), fetched by name.
    fn place_w2_layer(&self, mpre: &str, num_experts: usize, fetch: &dyn Fn(&str) -> Rc<Mxfp4Tensor>) {
        let n = self.shards.len() + 1;
        for e in 0..num_experts {
            let name = format!("{mpre}experts.{e}.w2.weight");
            let (a, b) = self.w2_homes(e, n);
            for c in std::iter::once(a).chain(b) {
                let key = format!("{name}#whole");
                if !self.shard_exp.borrow().contains_key(&(key.clone(), c)) {
                    let t = fetch(&name);
                    self.shard_mxfp4(c, &key, &t, 0, t.rows);
                }
            }
        }
    }

    /// With w2 placed: each card's table of layer `mpre`'s w2 placements (the [`ExpertTable`] layout; an expert's w2
    /// entry its whole w2 on the cards holding it, zero elsewhere, and every w1 / w3 entry zero), built once every
    /// placement is resident.
    fn get_placed_w2_tables(&self, mpre: &str, num_experts: usize) -> Option<Vec<Buf>> {
        self.w2_twice.as_ref()?;
        if let Some(t) = self.placed_tables.borrow().get(mpre) {
            return Some(t.clone());
        }
        let n = self.shards.len() + 1;
        let mut words: Vec<Vec<u64>> = vec![vec![0u64; 9 * num_experts]; n];
        {
            let res = self.shard_exp.borrow();
            for e in 0..num_experts {
                let (a, b) = self.w2_homes(e, n);
                for c in std::iter::once(a).chain(b) {
                    let &(codes, scales, packed, _, _) = res.get(&(format!("{mpre}experts.{e}.w2.weight#whole"), c))?;
                    words[c][3 * (3 * e + 2)..3 * (3 * e + 2) + 3].copy_from_slice(&[codes, scales, u64::from(packed)]);
                }
            }
        }
        let bufs: Vec<Buf> = words
            .iter()
            .enumerate()
            .map(|(c, w)| {
                if c == 0 {
                    self.upload(bytes_of(w))
                } else {
                    let d = &self.shards[c - 1];
                    let b = d.alloc(8 * w.len());
                    d.write(b, bytes_of(w));
                    b
                }
            })
            .collect();
        self.placed_tables.borrow_mut().insert(mpre.to_string(), bufs.clone());
        Some(bufs)
    }

    /// Card c's resident slice of the expert tensor `name` (its rows r0..r1): codes (packed when the tensor is, else
    /// doubled), scale exponents and the form; uploaded on first use.
    fn shard_mxfp4(&self, c: usize, name: &str, w: &Mxfp4Tensor, r0: usize, r1: usize) -> (Buf, Buf, bool) {
        if let Some(&(codes, scales, packed, _, _)) = self.shard_exp.borrow().get(&(name.to_string(), c)) {
            return (codes, scales, packed);
        }
        let packed = w.packed().is_some();
        assert!(!packed || w.cols <= 32 * DP4A_MAX_BLOCKS, "GPU backend: `{name}`: a packed expert wider than K3PDA's {DP4A_MAX_BLOCKS} blocks has no card route");
        let codes: Vec<u8> = match w.packed() {
            Some(p) => p[r0 * (w.cols / 2)..r1 * (w.cols / 2)].to_vec(),
            None => {
                let dbl = w.doubled();
                bytes_of(&dbl[r0 * w.cols..r1 * w.cols]).to_vec()
            }
        };
        let scales = bytes_of(&w.scale_exps[r0 * (w.cols / 32)..r1 * (w.cols / 32)]).to_vec();
        let up = |data: &[u8]| -> Buf {
            if c == 0 {
                self.upload(data)
            } else {
                let d = &self.shards[c - 1];
                let b = d.alloc(data.len().max(1));
                d.write(b, data);
                b
            }
        };
        let h = (up(&codes), up(&scales), packed);
        self.stats.tensors_uploaded.set(self.stats.tensors_uploaded.get() + 1);
        self.shard_exp.borrow_mut().insert((name.to_string(), c), (h.0, h.1, h.2, w.rows, w.cols));
        h
    }

    /// Each card's table of layer `mpre`'s routed expert slices (the layout of [`ExpertTable`], over the card's slices),
    /// when every card holds a nonempty slice of every expert's w1, w3 and w2 with one shape and no budget can evict
    /// them. `t` holds the whole matrices' shapes and card 0's table; `None` is looked at again only after more uploads.
    fn get_shard_expert_tables(&self, mpre: &str, num_experts: usize) -> Option<(ExpertTable, Vec<Buf>)> {
        if self.shards.is_empty() || self.expert_budget.is_some() || self.nomid || num_experts == 0 {
            return None;
        }
        let uploaded = self.stats.tensors_uploaded.get();
        if let Some((t, at)) = self.shard_tables.borrow().get(mpre) {
            if t.is_some() || *at == uploaded {
                return t.clone();
            }
        }
        let cards = self.shards.len() + 1;
        let placed = self.w2_twice.is_some();
        let built = (|| {
            let res = self.shard_exp.borrow();
            let mut shape = [(0usize, 0usize); 3];
            let mut words: Vec<Vec<u64>> = vec![Vec::with_capacity(9 * num_experts); cards];
            for e in 0..num_experts {
                for (m, w) in ["w1", "w3", "w2"].iter().enumerate() {
                    for (c, wc) in words.iter_mut().enumerate() {
                        // With w2 placed no card holds a w2 slice: its entries are zero (the w2 batch reads the
                        // placements' own tables), its shape its primary placement's.
                        let key = if m == 2 && placed {
                            (format!("{mpre}experts.{e}.w2.weight#whole"), self.w2_homes(e, cards).0)
                        } else {
                            (format!("{mpre}experts.{e}.{w}.weight"), c)
                        };
                        let &(codes, scales, packed, rows, cols) = res.get(&key)?;
                        if e == 0 && c == 0 {
                            shape[m] = (rows, cols);
                        } else if shape[m] != (rows, cols) {
                            return None;
                        }
                        if m == 2 && placed {
                            wc.extend([0, 0, 0]);
                        } else {
                            wc.extend([codes, scales, u64::from(packed)]);
                        }
                    }
                }
            }
            let ((n, cols), (n3, c3), (n2, c2)) = (shape[0], shape[1], shape[2]);
            let ok = n3 == n && c3 == cols && c2 == n && n % 32 == 0 && Self::takes_shape(cols) && Self::takes_shape(n)
                && (0..cards).all(|c| self.shard_cut(n, c).0 < self.shard_cut(n, c).1 && (placed || self.shard_cut(n2, c).0 < self.shard_cut(n2, c).1));
            ok.then_some((words, n, cols, n2))
        })();
        let t = built.map(|(words, n, cols, n2)| {
            let bufs: Vec<Buf> = words
                .iter()
                .enumerate()
                .map(|(c, w)| {
                    if c == 0 {
                        self.upload(bytes_of(w))
                    } else {
                        let d = &self.shards[c - 1];
                        let b = d.alloc(8 * w.len());
                        d.write(b, bytes_of(w));
                        b
                    }
                })
                .collect();
            (ExpertTable { table: bufs[0], n_experts: num_experts, n, cols, n2 }, bufs)
        });
        self.shard_tables.borrow_mut().insert(mpre.to_string(), (t.clone(), uploaded));
        t
    }

    /// One routed batch (K3PDAS, [`Device::k3pda_sel`]) of `e` slots, `rows` rows of `cols` an item, over `ins` =
    /// [planes, values, scales] on this card, into `dots` / `eacc` here at slot·rows. Unsharded: one launch on the
    /// whole table. Sharded:
    /// - every card computes its rows of every item from its slices, the inputs and `sel` copied to it;
    /// - this card's rows are written in place, the other cards' gathered (one 2-D copy a vector a card);
    /// - their alignment words come back in `card_align`, folded into the Sites at the finish;
    /// - an id one of them found out of range raises the route's error word here.
    #[allow(clippy::too_many_arguments)]
    fn routed_batch(&self, rt: &ExpertRoute, which: usize, e: usize, rows: usize, cols: usize, ins: [Buf; 3], dots: [Buf; 2], eacc: [Buf; 2],
                    spread: Buf, hits: Buf, card_align: &mut Vec<(u32, u64)>) {
        self.stats.k3pdas_calls.set(self.stats.k3pdas_calls.get() + 1);
        let [pl, ah, xs] = ins;
        if which == 1 && !rt.placed.is_empty() {
            self.routed_w2_placed(rt, e, rows, cols, ins, dots, eacc, spread, hits, card_align);
            return;
        }
        if rt.cards.is_empty() {
            self.dev.k3pda_sel(rt.t.table, rt.sel, e, rt.t.n_experts, which, rows, cols, rows, pl, ah, xs, dots, eacc, spread, hits, rt.errs);
            return;
        }
        // Batch 1 reads the latent (one vector), batch 2 every slot's own activation.
        let vecs = if which == 0 { 1 } else { e };
        let (plb, ahb, xsb) = (3 * cols * vecs, 4 * cols * vecs, 2 * (cols / 32) * vecs);
        self.dev.sync();
        let mut pend = Vec::new();
        for c in 0..rt.cards.len() {
            let (r0, r1) = self.shard_cut(rows, c);
            if r0 == r1 {
                continue;
            }
            if c == 0 {
                self.dev.k3pda_sel(rt.cards[0], rt.sel, e, rt.t.n_experts, which, r1 - r0, cols, rows, pl, ah, xs, dots, eacc, spread, hits, rt.errs);
                continue;
            }
            let d = &self.shards[c - 1];
            let w = r1 - r0;
            let buf = |i: usize, bytes: usize| self.shard_scratch.borrow_mut()[c - 1][i].get(d, &self.retired, bytes);
            let (pc, ac, xc, sc) = (buf(2, plb), buf(3, ahb), buf(4, xsb), buf(5, 4 * e));
            let (d0, d1, e0, e1, words) = (buf(6, 8 * e * w), buf(7, 8 * e * w), buf(8, 4 * e * w), buf(9, 4 * e * w), buf(10, 24));
            d.write(words, &[0u8; 24]);
            d.copy_from(pc, &self.dev, pl, plb);
            d.copy_from(ac, &self.dev, ah, ahb);
            d.copy_from(xc, &self.dev, xs, xsb);
            d.copy_from(sc, &self.dev, rt.sel, 4 * e);
            d.k3pda_sel(rt.cards[c], sc, e, rt.t.n_experts, which, w, cols, w, pc, ac, xc, [d0, d1], [e0, e1], words, words + 8, words + 16);
            pend.push((c, r0, w, [d0, d1], [e0, e1], words));
        }
        for (c, r0, w, cd, ce, words) in pend {
            let d = &self.shards[c - 1];
            d.sync();
            for o in 0..if which == 0 { 2 } else { 1 } {
                self.dev.copy2d_from(dots[o] + (8 * r0) as Buf, 8 * rows, d, cd[o], 8 * w, 8 * w, e);
                self.dev.copy2d_from(eacc[o] + (4 * r0) as Buf, 4 * rows, d, ce[o], 4 * w, 4 * w, e);
            }
            let wv = d.read(words, 24);
            card_align.push((u32::from_le_bytes(wv[0..4].try_into().unwrap()), u64::from_le_bytes(wv[8..16].try_into().unwrap())));
            if i32::from_le_bytes(wv[16..20].try_into().unwrap()) != 0 {
                self.dev.write(rt.errs, &1i32.to_le_bytes());
            }
        }
        self.stats.shard_expert_batches.set(self.stats.shard_expert_batches.get() + 1);
    }

    /// The w2 batch with w2 placed: the router's ids read here (the sharded batch has just synchronized
    /// for its copies anyway), each slot given to one of its expert's w2 placements (the less loaded so far, slots in
    /// order; ties to the primary), and on each card one K3PDAS over its slots in slot order, its whole w2 from its placed
    /// table, the slots' activations copied to it compactly. Each slot's dots and grids are copied back into its router
    /// slot here; the cards' alignment words come back in `card_align` (the home card's into `spread` / `hits`); an id
    /// out of range raises the route's error word and runs nothing for that slot, as K3PDAS's own check does.
    #[allow(clippy::too_many_arguments)]
    fn routed_w2_placed(&self, rt: &ExpertRoute, e: usize, rows: usize, cols: usize, ins: [Buf; 3], dots: [Buf; 2], eacc: [Buf; 2],
                        spread: Buf, hits: Buf, card_align: &mut Vec<(u32, u64)>) {
        let [pl, ah, xs] = ins;
        let n = self.shards.len() + 1;
        self.dev.sync();
        let sel: Vec<i32> = vec_of(&self.dev.read(rt.sel, 4 * e));
        let mut load = vec![0usize; n];
        let mut assign: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (slot, &id) in sel.iter().enumerate() {
            if id < 0 || id as usize >= rt.t.n_experts {
                self.dev.write(rt.errs, &1i32.to_le_bytes());
                continue;
            }
            let (a, b) = self.w2_homes(id as usize, n);
            let c = match b {
                Some(b) if load[b] < load[a] => {
                    self.stats.w2_second_slots.set(self.stats.w2_second_slots.get() + 1);
                    b
                }
                _ => a,
            };
            load[c] += 1;
            assign[c].push(slot);
            self.stats.w2_placed_slots.set(self.stats.w2_placed_slots.get() + 1);
        }
        // A slot's activation: its planes (3·cols bytes), values (4·cols), scales (2·cols / 32).
        let (plb, ahb, xsb) = (3 * cols, 4 * cols, 2 * (cols / 32));
        let mut pend = Vec::new();
        for (c, slots) in assign.iter().enumerate() {
            let k = slots.len();
            if k == 0 {
                continue;
            }
            let ids: Vec<i32> = slots.iter().map(|&s| sel[s]).collect();
            if c == 0 {
                let mut sc = self.w2p.borrow_mut();
                let (pc, ac, xc, ic) = (sc[0].get(&self.dev, &self.retired, plb * k), sc[1].get(&self.dev, &self.retired, ahb * k),
                                        sc[2].get(&self.dev, &self.retired, xsb * k), sc[3].get(&self.dev, &self.retired, 4 * k));
                let (d0, e0) = (sc[4].get(&self.dev, &self.retired, 8 * rows * k), sc[5].get(&self.dev, &self.retired, 4 * rows * k));
                drop(sc);
                self.dev.write(ic, bytes_of(&ids));
                for (j, &s) in slots.iter().enumerate() {
                    self.dev.copy(pc + (plb * j) as Buf, pl + (plb * s) as Buf, plb);
                    self.dev.copy(ac + (ahb * j) as Buf, ah + (ahb * s) as Buf, ahb);
                    self.dev.copy(xc + (xsb * j) as Buf, xs + (xsb * s) as Buf, xsb);
                }
                self.dev.k3pda_sel(rt.placed[0], ic, k, rt.t.n_experts, 1, rows, cols, rows, pc, ac, xc, [d0, d0], [e0, e0], spread, hits, rt.errs);
                for (j, &s) in slots.iter().enumerate() {
                    self.dev.copy(dots[0] + (8 * rows * s) as Buf, d0 + (8 * rows * j) as Buf, 8 * rows);
                    self.dev.copy(eacc[0] + (4 * rows * s) as Buf, e0 + (4 * rows * j) as Buf, 4 * rows);
                }
                continue;
            }
            let d = &self.shards[c - 1];
            let buf = |i: usize, bytes: usize| self.shard_scratch.borrow_mut()[c - 1][i].get(d, &self.retired, bytes);
            let (pc, ac, xc, ic) = (buf(2, plb * k), buf(3, ahb * k), buf(4, xsb * k), buf(5, 4 * k));
            let (d0, e0, words) = (buf(6, 8 * rows * k), buf(8, 4 * rows * k), buf(10, 24));
            d.write(words, &[0u8; 24]);
            d.write(ic, bytes_of(&ids));
            for (j, &s) in slots.iter().enumerate() {
                d.copy_from(pc + (plb * j) as Buf, &self.dev, pl + (plb * s) as Buf, plb);
                d.copy_from(ac + (ahb * j) as Buf, &self.dev, ah + (ahb * s) as Buf, ahb);
                d.copy_from(xc + (xsb * j) as Buf, &self.dev, xs + (xsb * s) as Buf, xsb);
            }
            d.k3pda_sel(rt.placed[c], ic, k, rt.t.n_experts, 1, rows, cols, rows, pc, ac, xc, [d0, d0], [e0, e0], words, words + 8, words + 16);
            pend.push((c, d0, e0, words));
        }
        for (c, d0, e0, words) in pend {
            let d = &self.shards[c - 1];
            d.sync();
            for (j, &s) in assign[c].iter().enumerate() {
                self.dev.copy_from(dots[0] + (8 * rows * s) as Buf, d, d0 + (8 * rows * j) as Buf, 8 * rows);
                self.dev.copy_from(eacc[0] + (4 * rows * s) as Buf, d, e0 + (4 * rows * j) as Buf, 4 * rows);
            }
            let wv = d.read(words, 24);
            card_align.push((u32::from_le_bytes(wv[0..4].try_into().unwrap()), u64::from_le_bytes(wv[8..16].try_into().unwrap())));
            if i32::from_le_bytes(wv[16..20].try_into().unwrap()) != 0 {
                self.dev.write(rt.errs, &1i32.to_le_bytes());
            }
        }
        self.stats.shard_expert_batches.set(self.stats.shard_expert_batches.get() + 1);
    }

    /// A dense product `dots = q·x` (q the matrix `name`, x `w.cols` i32 on this device, dots `w.rows` i64 here). With
    /// shards: each card computes its rows from its own slice (x copied to it first), every card's work launched before
    /// any is gathered, then each card's dots gathered into `dots` at its rows. Without shards: K1 on this card's whole
    /// matrix. Every dot is K1's either way.
    /// The layer's cache mirror made to hold `ms`'s rows with room for `extra` more; returns (tag, capacity, k_pass,
    /// k_rot, v), `widths` being a row's bytes in each. The mirror is this state's when its tag and row count are the
    /// state's record: then only the rows appended since are uploaded, and when the room runs out it grows ON the device
    /// (the rows it holds copied into buffers twice the size, the old entry valid until they are). Otherwise every row is
    /// uploaded under a fresh tag. A row to upload that the host does not hold whole (`mla_append` leaves its rows on the
    /// device only) declines (`None`) before anything changes, and the machine's CPU path derives it. Afterwards the map
    /// and `ms.mirror` say (tag, the state's rows).
    ///
    /// The buffers are one group from the first alloc through the writes and the map's insertion, and a replaced entry is
    /// removed before its buffers are freed: a failure must leave neither the old entry (a later release would free it
    /// twice) nor the new buffers. A different state into the existing capacity keeps the pointers in the map but makes the
    /// entry INVALID (tag 0, rows 0) BEFORE row 0 is overwritten: a failed write leaves it invalid, releasable and
    /// needing a whole upload on retry.
    fn get_mla_mirror(&self, layer: usize, ms: &mut kanonic_machine::state::MlaLayerState, widths: (usize, usize, usize), extra: usize)
        -> Option<(u64, usize, Buf, Buf, Buf)> {
        let (wkp, wkr, wv) = widths;
        let n = ms.k_pass.len();
        let mut mirrors = self.mla.borrow_mut();
        let m = mirrors.get(&layer).copied();
        let valid = matches!(m, Some((tag, rows, capacity, ..)) if tag != 0 && tag == ms.mirror.tag && rows == ms.mirror.rows && rows <= n && rows <= capacity);
        let from = if valid { m.map_or(0, |e| e.1) } else { 0 };
        if ms.k_rot.len() != n || ms.v.len() != n || (from..n).any(|i| 4 * ms.k_pass[i].len() != wkp || 4 * ms.k_rot[i].len() != wkr || 4 * ms.v[i].len() != wv) {
            return None;
        }
        let need = n + extra;
        let mut group = FreeOnDrop::new(self);
        let (tag, capacity, kp, kr, v) = match m {
            Some((tag, rows, capacity, kp, kr, v)) if valid => {
                if need <= capacity {
                    (tag, capacity, kp, kr, v)
                } else {
                    let grown = (2 * need).max(self.mla_min_capacity);
                    let (nkp, nkr, nv) = (group.alloc(wkp * grown), group.alloc(wkr * grown), group.alloc(wv * grown));
                    if rows > 0 {
                        self.dev.copy(nkp, kp, wkp * rows);
                        self.dev.copy(nkr, kr, wkr * rows);
                        self.dev.copy(nv, v, wv * rows);
                    }
                    mirrors.remove(&layer);
                    for b in [kp, kr, v] {
                        self.free_owned(b);
                    }
                    self.stats.mla_grows.set(self.stats.mla_grows.get() + 1);
                    (tag, grown, nkp, nkr, nv)
                }
            }
            _ => {
                let (capacity, kp, kr, v) = match m {
                    Some((_, _, capacity, kp, kr, v)) if need <= capacity => {
                        if let Some(e) = mirrors.get_mut(&layer) {
                            *e = (0, 0, capacity, kp, kr, v);
                        }
                        (capacity, kp, kr, v)
                    }
                    Some((_, _, _, kp, kr, v)) => {
                        mirrors.remove(&layer);
                        for b in [kp, kr, v] {
                            self.free_owned(b);
                        }
                        let capacity = (2 * need).max(self.mla_min_capacity);
                        (capacity, group.alloc(wkp * capacity), group.alloc(wkr * capacity), group.alloc(wv * capacity))
                    }
                    None => {
                        let capacity = (2 * need).max(self.mla_min_capacity);
                        (capacity, group.alloc(wkp * capacity), group.alloc(wkr * capacity), group.alloc(wv * capacity))
                    }
                };
                self.mla_tag.set(self.mla_tag.get() + 1);
                (self.mla_tag.get(), capacity, kp, kr, v)
            }
        };
        {
            let _t = span("gpu.write");
            for i in from..n {
                self.dev.write(kp + (wkp * i) as Buf, bytes_of(&ms.k_pass[i]));
                self.dev.write(kr + (wkr * i) as Buf, bytes_of(&ms.k_rot[i]));
                self.dev.write(v + (wv * i) as Buf, bytes_of(&ms.v[i]));
            }
        }
        self.stats.mla_rows.set(self.stats.mla_rows.get() + (n - from) as u64);
        mirrors.insert(layer, (tag, n, capacity, kp, kr, v));
        group.take(); // the map owns the three buffers
        ms.mirror = kanonic_machine::state::MlaMirror { tag, rows: n };
        Some((tag, capacity, kp, kr, v))
    }

    /// The append's chain launched, no sync (`mla_append`, `mla_front`): `ckv64` (c_kv as i64 on the cache grid) normed
    /// by KNM into `work` ([`kv_append_layout`]), the kv_b product, K22 into the mirror's row `n` (k_pass at `kp`, v at
    /// `v`). Its 13 words at `ob` (zeroed by the caller; [`decode_kv_append`]). Returns the host twins' Sites.
    #[allow(clippy::too_many_arguments)]
    fn launch_kv_append(&self, ckv64: Buf, norm: (&str, &Int16Tensor), kv_b: (&str, &Int16Tensor), hd: (usize, usize, usize), n: usize,
                        kp: Buf, v: Buf, work: Buf, ob: Buf) -> (Option<Sites>, Option<Sites>) {
        let ((norm_name, nw), (kvb_name, bw), (h_n, dn, dvh)) = (norm, kv_b, hd);
        let (lora, rows) = (nw.q.len(), h_n * (dn + dvh));
        let blocks = |m: usize| m.div_ceil(THREADS as usize).clamp(1, 256);
        let (g, g2) = (blocks(lora), blocks(rows));
        let rb = |name: &str, bytes: &[u8], len: usize| -> Buf {
            self.resident(name, 1, len, || Resident { weights: self.upload(bytes), w_se: None, rows: 1, cols: len, packed: false }).0
        };
        let w_norm = self.resident_i16(&format!("{norm_name}#mla"), &nw.q);
        let unit_b = rb(&format!("#unit_gate{lora}"), bytes_of(&vec![32768i64; lora]), lora);
        let grids: Vec<i32> = bw.e_rows.iter().map(|&e| e + RMS_OUT_GRID).collect();
        let grids_b = rb(&format!("{kvb_name}#grids_rms"), bytes_of(&grids), rows);
        let wk = kv_append_layout(lora, rows);
        let w_at = |k: usize| work + wk.off[k] as Buf;
        let knm_s = self.dev.knm(ckv64, None, MLA_CACHE_GRID, lora, w_norm, nw.e_rows[0], unit_b, w_at(1), g, w_at(2), w_at(3), w_at(4), w_at(0),
                                 ob, ob + 64, "", "rms_out_kv_a");
        self.k1_sharded(kvb_name, bw, w_at(0), w_at(5));
        let kv_s = self.dev.kv_store(w_at(5), grids_b, h_n, dn, dvh, MLA_KPASS_GRID, MLA_V_GRID, kp + (4 * h_n * dn * n) as Buf,
                                     v + (4 * h_n * dvh * n) as Buf, 0, g2, ob + 72);
        (knm_s, kv_s)
    }

    /// The layer's KEY mirror made to hold `ms`'s keys (`idx_k`, `d` each): (the keys, the capacity). The same rules as
    /// the cache's ([`GpuBackend::get_mla_mirror`]): this state's when its tag and rows are the state's record, then only
    /// the keys appended since are uploaded; otherwise every key under a fresh tag. The host holds every key, so a key of
    /// another length is the only decline.
    fn get_dsa_mirror(&self, layer: usize, ms: &mut kanonic_machine::state::MlaLayerState, d: usize) -> Option<(Buf, usize)> {
        let n = ms.idx_k.len();
        if ms.idx_k.iter().any(|r| r.len() != d) {
            return None;
        }
        let wk = 4 * d;
        let mut mirrors = self.dsa.borrow_mut();
        let m = mirrors.get(&layer).copied();
        let valid = matches!(m, Some((tag, rows, capacity, _)) if tag != 0 && tag == ms.idx_mirror.tag && rows == ms.idx_mirror.rows && rows <= n && n <= capacity);
        // The new buffer is one group from its alloc through the writes and the insertion; the replaced entry is
        // removed before its buffer is freed (a failure below must leave neither a stale entry nor a live buffer).
        let mut group = FreeOnDrop::new(self);
        let (tag, from, capacity, keys) = if valid {
            let (tag, rows, capacity, keys) = m.unwrap();
            (tag, rows, capacity, keys)
        } else {
            // A different state into the existing capacity: the entry INVALID (tag 0, rows 0) before row 0 is
            // overwritten; a grow: the old entry detached and freed, the new buffer guarded.
            let (capacity, keys) = match m {
                Some((_, _, capacity, keys)) if n <= capacity => {
                    if let Some(e) = mirrors.get_mut(&layer) {
                        *e = (0, 0, capacity, keys);
                    }
                    (capacity, keys)
                }
                Some((_, _, _, keys)) => {
                    mirrors.remove(&layer);
                    self.free_owned(keys);
                    let capacity = (2 * n).max(self.mla_min_capacity);
                    (capacity, group.alloc(wk * capacity))
                }
                None => {
                    let capacity = (2 * n).max(self.mla_min_capacity);
                    (capacity, group.alloc(wk * capacity))
                }
            };
            self.mla_tag.set(self.mla_tag.get() + 1);
            (self.mla_tag.get(), 0, capacity, keys)
        };
        {
            let _t = span("gpu.write");
            for i in from..n {
                self.dev.write(keys + (wk * i) as Buf, bytes_of(&ms.idx_k[i]));
            }
        }
        self.stats.dsa_rows.set(self.stats.dsa_rows.get() + (n - from) as u64);
        mirrors.insert(layer, (tag, n, capacity, keys));
        group.take(); // the map owns the buffer
        ms.idx_mirror = kanonic_machine::state::MlaMirror { tag, rows: n };
        Some((keys, capacity))
    }

    /// The whole-layer step's residual rows for `pass`: the buffer (room for at least 32 rows, so a pass
    /// keeps one buffer), how many leading snapshots it already holds for this pass (at most `nb`), and whether `p` is the
    /// previous layer's output where that step left it (`out`): a whole layer directly after a whole layer of the same
    /// pass. Anything else (no pass, another pass, a new buffer, another width) holds nothing.
    fn get_residual_rows(&self, pass: u64, layer: usize, nb: usize, hid: usize, whole: bool, out: Buf) -> (Buf, usize, bool) {
        let rec = self.lres_rec.get();
        let buf = self.lres.borrow_mut().get(&self.dev, &self.retired, 8 * hid * (nb + 2).max(32));
        let same = pass != 0 && rec.pass == pass && rec.buf == buf && rec.hid == hid;
        if !same {
            return (buf, 0, false);
        }
        let p_dev = whole && layer > 0 && rec.last_whole == Some(layer - 1) && rec.out == out && rec.rows == nb;
        (buf, rec.rows.min(nb), p_dev)
    }

    /// A product's per-row grids for an input on grid `e` (`e_rows[r] + e`, the store's grids), resident under its
    /// name and `e`.
    fn resident_grids(&self, name: &str, w: &Int16Tensor, e: i32) -> Buf {
        let gr: Vec<i32> = w.e_rows.iter().map(|&r| r + e).collect();
        self.resident(&format!("{name}#grids{e}"), 1, w.rows, || Resident { weights: self.upload(bytes_of(&gr)), w_se: None, rows: 1, cols: w.rows, packed: false }).0
    }

    fn k1_sharded(&self, name: &str, w: &Int16Tensor, x: Buf, dots: Buf) {
        let (rows, cols) = (w.rows, w.cols);
        if self.shards.is_empty() {
            let q = self.resident(name, rows, cols, || Resident { weights: self.upload(bytes_of(&w.q)), w_se: None, rows, cols, packed: false }).0;
            self.dev.k1(q, x, rows, cols, dots);
            return;
        }
        // x complete on this card before any card copies it (each context's launches are ordered only among themselves).
        self.dev.sync();
        let mut pend = Vec::new();
        for c in 0..=self.shards.len() {
            let (r0, r1) = self.shard_cut(rows, c);
            if r0 == r1 {
                continue;
            }
            let q = self.shard_slice(c, name, w, r0, r1);
            if c == 0 {
                self.dev.k1(q, x, r1 - r0, cols, dots + (8 * r0) as Buf);
                continue;
            }
            let d = &self.shards[c - 1];
            let (xc, dc) = {
                let mut s = self.shard_scratch.borrow_mut();
                let pair = &mut s[c - 1];
                (pair[0].get(d, &self.retired, 4 * cols), pair[1].get(d, &self.retired, 8 * (r1 - r0)))
            };
            d.copy_from(xc, &self.dev, x, 4 * cols);
            d.k1(q, xc, r1 - r0, cols, dc);
            pend.push((c, r0, r1, dc));
        }
        for (c, r0, r1, dc) in pend {
            let d = &self.shards[c - 1];
            d.sync();
            self.dev.copy_from(dots + (8 * r0) as Buf, d, dc, 8 * (r1 - r0));
        }
        self.stats.shard_products.set(self.stats.shard_products.get() + 1);
    }

    fn takes_shape(cols: usize) -> bool {
        cols % 32 == 0 && cols / 32 <= K3_MAX_BLOCKS
    }

    fn takes(w: &Mxfp4Tensor) -> bool {
        w.cols % 32 == 0 && w.cols / 32 <= K3_MAX_BLOCKS
    }

    /// A batch's dp4a products in ONE K3PDAM call, counted; nothing for an empty batch.
    fn launch_k3pda_many(&self, items: &[K3pdaItem], spread: Buf, hits: Buf) {
        if items.is_empty() {
            return;
        }
        self.stats.k3pdam_calls.set(self.stats.k3pdam_calls.get() + 1);
        self.stats.k3pdam_items.set(self.stats.k3pdam_items.get() + items.len() as u64);
        self.dev.k3pda_many(items, spread, hits);
    }

    /// The SiTU-GLU tables on the device, from the machine's own accessors over every u16 pattern (uploaded once).
    /// A chained call's write, counted in `GpuStats::transfers`.
    fn tx_write(&self, b: Buf, data: &[u8]) {
        self.stats.transfers.set(self.stats.transfers.get() + 1);
        self.dev.write(b, data);
    }
    /// A chained call's read, counted in `GpuStats::transfers`.
    fn tx_read(&self, b: Buf, bytes: usize) -> Vec<u8> {
        self.stats.transfers.set(self.stats.transfers.get() + 1);
        self.dev.read(b, bytes)
    }
    fn tables(&self, luts: &Luts) -> [Buf; 3] {
        if let Some(t) = *self.tables.borrow() {
            return t;
        }
        let tanh4: Vec<i16> = (0..=u16::MAX).map(|x| luts.tanh4(x as i16)).collect();
        let sig: Vec<u16> = (0..=u16::MAX).map(|x| luts.sig(x as i16)).collect();
        let tanh25: Vec<i16> = (0..=u16::MAX).map(|x| luts.tanh25(x as i16)).collect();
        // One group owner for the three tables. The array is inserted into the cache before the
        // guard is disarmed (a panic between the disarm and the assignment would leak the tables).
        let mut g = FreeOnDrop::new(self);
        g.upload(bytes_of(&tanh4));
        g.upload(bytes_of(&sig));
        g.upload(bytes_of(&tanh25));
        let t: [Buf; 3] = g.bufs[..].try_into().expect("three tables");
        *self.tables.borrow_mut() = Some(t);
        g.take();
        t
    }
}

impl<D: Device> MatmulBackend for GpuBackend<D> {
    fn bf16(&self, name: &str, w: &Int16Tensor, x: &Af1) -> Option<RawRows> {
        assert_eq!(w.cols, x.vals.len(), "GPU backend: dim mismatch for `{name}`");
        let mut s = self.scratch.borrow_mut();
        let xb = s[0].get(&self.dev, &self.retired, 4 * w.cols);
        let db = s[1].get(&self.dev, &self.retired, 8 * w.rows);
        {
            let _t = span("gpu.write");
            self.dev.write(xb, bytes_of(&x.vals));
        }
        {
            let _t = span("gpu.kernel");
            self.k1_sharded(name, w, xb, db);
            self.dev.sync();
        }
        let _t = span("gpu.read");
        let dots: Vec<i64> = vec_of(&self.dev.read(db, 8 * w.rows));
        let grids = (0..w.rows).map(|r| w.e_rows[r] + x.e).collect();
        self.stats.dense_calls.set(self.stats.dense_calls.get() + 1);
        Some(RawRows { dots, grids })
    }

    /// Several BF16 products of ONE activation in one round trip: the activation written once, K1
    /// once a weight, one synchronize. Each product flagged in `stored` is AF1-stored by K2M
    /// on its rows' grids (written here, `e_row + x.e`) where K1 left its dots: only its
    /// values, its base and the store's observation words come back, decoded through the machine's own site calls
    /// ([`af1b_obs_to_sites`]; a device that computes on the host hands its Sites back). The others come back as their
    /// raw dots, each `bf16`'s. A group of one is not counted as a group.
    fn bf16_shared_stored(&self, ws: &[(&str, &Int16Tensor)], x: &Af1, stored: &[bool]) -> Option<Vec<Dots>> {
        assert_eq!(ws.len(), stored.len(), "GPU backend: one flag a product");
        let cols = x.vals.len();
        let blocks = |n: usize| n.div_ceil(THREADS as usize).clamp(1, 256);
        let mut offs = Vec::with_capacity(ws.len());
        let mut total = 0usize;
        for (name, w) in ws {
            assert_eq!(w.cols, cols, "GPU backend: dim mismatch for `{name}`");
            offs.push(total);
            total += w.rows;
        }
        let n_stored = stored.iter().filter(|&&s| s).count();
        let g_max = ws.iter().zip(stored).filter(|(_, &s)| s).map(|((_, w), _)| blocks(w.rows)).max().unwrap_or(1);
        // One block: the rows' grids (4·total), the stored values (4·total), K2M's partials (32 a block), then each
        // stored product's observation (six 8-byte slots: base, saturations, amax lo, hi, finest grid, error), zeroed.
        let pad8 = |n: usize| n.div_ceil(8) * 8;
        let (o_g, o_v) = (0usize, pad8(4 * total));
        let o_p = o_v + pad8(4 * total);
        let o_o = o_p + 32 * g_max;
        let end = o_o + 48 * n_stored.max(1);
        let mut grids: Vec<i32> = Vec::with_capacity(total);
        for (_, w) in ws {
            grids.extend((0..w.rows).map(|r| w.e_rows[r] + x.e));
        }
        let mut s = self.scratch.borrow_mut();
        let xb = s[0].get(&self.dev, &self.retired, 4 * cols);
        let db = s[1].get(&self.dev, &self.retired, 8 * total);
        let blk = s[2].get(&self.dev, &self.retired, end);
        {
            let _t = span("gpu.write");
            let mut w = vec![0u8; end];
            w[o_g..o_g + 4 * total].copy_from_slice(bytes_of(&grids));
            self.dev.write(xb, bytes_of(&x.vals));
            self.dev.write(blk, &w);
        }
        let mut hs: Vec<Option<Sites>> = Vec::with_capacity(n_stored);
        {
            let _t = span("gpu.kernel");
            // Each product through k1_sharded (its values resident whole here, or by rows over the shards).
            for ((name, w), off) in ws.iter().zip(&offs) {
                self.k1_sharded(name, w, xb, db + (8 * off) as Buf);
            }
            let mut j = 0usize;
            for (((_, w), off), &st) in ws.iter().zip(&offs).zip(stored) {
                if !st {
                    continue;
                }
                let slot = |k: usize| blk + (o_o + 48 * j + 8 * k) as Buf;
                let obs = Af1Obs { base: slot(0), sat: slot(1), amax_lo: slot(2), amax_hi: slot(3), gmin: slot(4), errs: slot(5) };
                let g = blocks(w.rows);
                let parts = K2mParts { found: blk + o_p as Buf, gmin: blk + (o_p + 4 * g) as Buf, lo: blk + (o_p + 8 * g) as Buf, hi: blk + (o_p + 16 * g) as Buf };
                hs.push(self.dev.k2m(db + (8 * off) as Buf, blk + (o_g + 4 * off) as Buf, w.rows, g, &parts, blk + (o_v + 4 * off) as Buf, &obs));
                j += 1;
            }
            self.dev.sync();
        }
        let _t = span("gpu.read");
        let all: Vec<i64> = if n_stored < ws.len() { vec_of(&self.dev.read(db, 8 * total)) } else { Vec::new() };
        let r = if n_stored > 0 { self.dev.read(blk, end) } else { Vec::new() };
        let w64 = |at: usize| u64::from_le_bytes(r[at..at + 8].try_into().unwrap());
        let w32 = |at: usize| i32::from_le_bytes(r[at..at + 4].try_into().unwrap());
        let mut hs = hs.into_iter();
        let mut j = 0usize;
        let mut out = Vec::with_capacity(ws.len());
        for (((_, w), off), &st) in ws.iter().zip(&offs).zip(stored) {
            if !st {
                out.push(Dots::Raw(RawRows { dots: all[*off..*off + w.rows].to_vec(), grids: grids[*off..*off + w.rows].to_vec() }));
                continue;
            }
            let at = o_o + 48 * j;
            let vals: Vec<i32> = vec_of(&r[o_v + 4 * off..o_v + 4 * (off + w.rows)]);
            let sites = match hs.next().expect("one store a stored product") {
                Some(h) => h,
                None => {
                    // The GPU's observation, through the SAME site calls the machine's `to_af1` makes.
                    assert!(w32(at + 40) == 0, "GPU backend: K2M hit a bound the machine asserts");
                    let mut s = Sites::new();
                    af1b_obs_to_sites(w64(at + 8), w64(at + 16), w64(at + 24), w32(at + 32), &mut s);
                    s
                }
            };
            out.push(Dots::Stored(Af1 { vals, e: w32(at) }, sites));
            j += 1;
        }
        self.stats.dense_calls.set(self.stats.dense_calls.get() + ws.len() as u64);
        if ws.len() > 1 {
            self.stats.bf16_groups.set(self.stats.bf16_groups.get() + 1);
        }
        self.stats.bf16_stored.set(self.stats.bf16_stored.get() + n_stored as u64);
        Some(out)
    }

    /// A chunk of BF16 products on the batched kernels ([`dense_batch`]: K1M from 2 activations, K1C from 64, at most
    /// 128 a call; a longer chunk is tiled), and a tail of one activation by `bf16`.
    fn bf16_many(&self, name: &str, w: &Int16Tensor, xs: &[Af1]) -> Option<Vec<RawRows>> {
        // A sharded backend keeps no whole matrix on one card: its chunks run a token at a time (each product sharded).
        if !self.shards.is_empty() {
            return None;
        }
        let t = xs.len();
        // The FP64 route pays on LONG chunks only (6.9x at T=2048, 0.35x at T=128 end to end), so it is gated on size.
        if t >= 512 {
            if let Some(v) = self.fp64_many(name, w, xs) {
                return Some(v);
            }
        }
        let (_, n_max) = dense_batch(t)?;
        for x in xs {
            assert_eq!(w.cols, x.vals.len(), "GPU backend: dim mismatch for `{name}`");
        }
        let (q, _, _) = self.resident(name, w.rows, w.cols, || Resident {
            weights: self.upload(bytes_of(&w.q)),
            w_se: None,
            rows: w.rows,
            cols: w.cols,
            packed: false,
        });
        let mut out: Vec<RawRows> = Vec::with_capacity(t);
        let mut base = 0usize;
        while base < t {
            let n = (t - base).min(n_max);
            if dense_batch(n).is_none() {
                for x in &xs[base..] {
                    out.push(self.bf16(name, w, x)?);
                }
                break;
            }
            let mut flat: Vec<i32> = Vec::with_capacity(n * w.cols);
            for x in &xs[base..base + n] {
                flat.extend_from_slice(&x.vals);
            }
            let mut s = self.scratch.borrow_mut();
            let xb = s[0].get(&self.dev, &self.retired, 4 * w.cols * n);
            let db = s[1].get(&self.dev, &self.retired, 8 * w.rows * n);
            {
                let _t = span("gpu.write");
                self.dev.write(xb, bytes_of(&flat));
            }
            {
                let _t = span("gpu.kernel");
                self.dev.k1_many(q, xb, w.rows, w.cols, n, db)?;
                self.dev.sync();
            }
            let _t = span("gpu.read");
            let dots: Vec<i64> = vec_of(&self.dev.read(db, 8 * w.rows * n));
            for k in 0..n {
                let e = xs[base + k].e;
                out.push(RawRows {
                    dots: dots[k * w.rows..(k + 1) * w.rows].to_vec(),
                    grids: (0..w.rows).map(|r| w.e_rows[r] + e).collect(),
                });
            }
            self.stats.dense_calls.set(self.stats.dense_calls.get() + n as u64);
            base += n;
        }
        Some(out)
    }

    fn moe_experts(
        &self,
        w13: &[(&str, &str)],
        w2: &[&str],
        lat8: &Mxfp8Vec,
        luts: &Luts,
        fetch: &dyn Fn(&str) -> Rc<Mxfp4Tensor>,
    ) -> Option<(Vec<Af1>, Sites)> {
        let pend = self.experts_launch(w13, w2, LatentInput::Host(lat8), luts, fetch, None, None)?;
        {
            let _t = span("gpu.kernel");
            self.dev.sync();
        }
        Some(self.experts_finish(pend))
    }

    fn kda_heads(
        &self,
        layer: usize,
        state: &mut KdaLayerState,
        alpha: &[u16],
        beta: &[u16],
        k: &[i16],
        q: &[i16],
        v: &[i32],
    ) -> Option<(Vec<i64>, i64, u64)> {
        if self.nokda {
            return None;
        }
        let (heads, dk) = (state.heads, state.head_dim);
        let dv = dk;
        let n = heads * dk * dv;
        assert!(alpha.len() == heads * dk && beta.len() == heads && k.len() == heads * dk && q.len() == heads * dk && v.len() == heads * dv,
                "GPU backend: the KDA inputs do not match layer {layer}'s state");
        // Residency: upload the host copy unless the device already holds this layer's state (`on_device`), and only
        // for the state that owns the slot.
        self.kda_owner(layer, state);
        let st = {
            self.kda_state_upload(layer, state, n);
            self.kda_state.borrow().get(&layer).expect("a resident state").0
        };
        let mut s = self.kda.borrow_mut();
        // The inputs in one write, the outputs in one read (`kda_packed`).
        let lay = kda_packed(heads, dk, dv);
        let blk = s[0].get(&self.dev, &self.retired, lay.end);
        let at = |i: usize| blk + lay.off[i] as Buf;
        {
            let _t = span("gpu.write");
            let mut w = vec![0u8; lay.off[5]];
            for (i, bytes) in [(0usize, bytes_of(alpha)), (1, bytes_of(beta)), (2, bytes_of(k)), (3, bytes_of(q)), (4, bytes_of(v))] {
                w[lay.off[i]..lay.off[i] + bytes.len()].copy_from_slice(bytes);
            }
            self.tx_write(blk, &w);
        }
        {
            let _t = span("gpu.kernel");
            self.dev.k6(st, dk, dv, heads, at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7));
            self.dev.sync();
        }
        let _t = span("gpu.read");
        let r = self.tx_read(at(5), lay.end - lay.off[5]);
        let sl = |i: usize, len: usize| &r[lay.off[i] - lay.off[5]..lay.off[i] - lay.off[5] + len];
        let o: Vec<i64> = vec_of(sl(5, 8 * heads * dv));
        let amax: Vec<i64> = vec_of(sl(6, 8 * heads));
        let sat: Vec<u64> = vec_of(sl(7, 8 * heads));
        self.stats.kda_calls.set(self.stats.kda_calls.get() + 1);
        self.last_kda.set(Some((heads, dv)));
        Some((o, amax.into_iter().max().unwrap_or(0), sat.into_iter().sum()))
    }

    fn mlp_dense(&self, names: [&str; 3], ws: [&Int16Tensor; 3], xa: &Af1, luts: &Luts) -> Option<(Af1, Sites)> {
        let pend = self.dense_launch(names, ws, DenseInput::Host(xa), None, luts)?;
        {
            let _t = span("gpu.kernel");
            self.dev.sync();
        }
        Some(self.dense_finish(pend))
    }

    fn kda_norm_gate(&self, heads: usize, dv: usize, e: i32, w: &Int16Tensor, gate: &[i64], site: &str) -> Option<(Vec<i32>, Vec<i32>, Sites, u64)> {
        // K6's outputs must be the ones on the device: the last kda_heads call, of this shape.
        if self.nonorm || self.last_kda.get() != Some((heads, dv)) || w.rows != 1 || w.cols != dv || gate.len() != heads * dv {
            return None;
        }
        self.last_kda.set(None);
        let mut s = self.kda.borrow_mut();
        // K6's output, where `kda_heads` left it (the same shape: `last_kda`; dk = dv there).
        let kl = kda_packed(heads, dv, dv);
        let o = s[0].get(&self.dev, &self.retired, kl.end) + kl.off[5] as Buf;
        // The weight, the gate and the zeroed error words in one write; the error words, the normed and
        // gated values and the observations in one read.
        let lay = packed(&[2 * dv, 8 * heads * dv, 4 * heads, 4 * heads * dv, 4 * heads * dv, 64 * heads]);
        let blk = s[1].get(&self.dev, &self.retired, lay.end);
        let at = |i: usize| blk + lay.off[i] as Buf;
        {
            let _t = span("gpu.write");
            let mut wb = vec![0u8; lay.off[3]];
            for (i, bytes) in [(0usize, bytes_of(&w.q)), (1, bytes_of(gate))] {
                wb[lay.off[i]..lay.off[i] + bytes.len()].copy_from_slice(bytes);
            }
            self.tx_write(blk, &wb);
        }
        let host_sites;
        {
            let _t = span("gpu.kernel");
            host_sites = self.dev.k8(o, dv, heads, e, at(0), w.e_rows[0], at(1), at(3), at(4), at(5), at(2), site);
            self.dev.sync();
        }
        let _t = span("gpu.read");
        let r = self.tx_read(at(2), lay.end - lay.off[2]);
        let sl = |i: usize, len: usize| &r[lay.off[i] - lay.off[2]..lay.off[i] - lay.off[2] + len];
        let on: Vec<i32> = vec_of(sl(3, 4 * heads * dv));
        let gated: Vec<i32> = vec_of(sl(4, 4 * heads * dv));
        let (sites, gsat) = match host_sites {
            Some(x) => x,
            None => {
                let errs: Vec<i32> = vec_of(sl(2, 4 * heads));
                assert!(errs.iter().all(|&x| x == 0), "GPU backend: K8 hit a bound the machine asserts");
                let ob: Vec<u64> = vec_of(sl(5, 64 * heads));
                let mut sites = Sites::new();
                let gsat = (0..heads).map(|h| k8_obs_to_sites(&ob[h * 8..(h + 1) * 8], site, &mut sites)).sum();
                (sites, gsat)
            }
        };
        self.stats.norm_calls.set(self.stats.norm_calls.get() + 1);
        Some((on, gated, sites, gsat))
    }

    fn preload_mxfp4(&self, name: &str, w: &Mxfp4Tensor) {
        self.epoch.set(self.epoch.get() + 1); // a preload is its own launch
        if Self::takes(w) {
            if self.shards.is_empty() {
                self.resident_mxfp4(name, w);
            } else if self.w2_twice.is_none() || !name.ends_with(".w2.weight") {
                // Sharded: each card its rows of the tensor, nothing whole on the home card. A placed w2 is placed whole
                // at the layer's first MoE step (`shard_preload_layer`), never sliced.
                for c in 0..=self.shards.len() {
                    let (r0, r1) = self.shard_cut(w.rows, c);
                    if r1 > r0 {
                        self.shard_mxfp4(c, name, w, r0, r1);
                    }
                }
            }
        }
    }

    fn release(&self) {
        self.release_all();
    }

    /// 2,048 tokens on the FP64 route (it pays from long chunks only: 6.9× a layer's dense products at 2,048 on an
    /// H100, 0.35× at 128) unless its self-test refused it; 128 otherwise.
    fn replay_tile(&self) -> usize {
        if self.fp64.is_some() && self.fp64_ok.get() != Some(false) {
            2048
        } else {
            128
        }
    }

    fn sync_kda_state(&self, layer: usize, state: &mut KdaLayerState) {
        // Only the slots' owner may read them back (another state's values would otherwise become this one's).
        if state.on_device() || state.conv_on_device() {
            let held = self.kda_rec.borrow().get(&layer).copied();
            assert!(
                held == Some(state.device_record()),
                "GPU backend: layer {layer}'s KDA state on the device was overwritten by another state: it cannot be synced \
                 (record {:?}, the slot's {held:?})",
                state.device_record()
            );
        }
        if state.on_device() {
            let (buf, n) = *self.kda_state.borrow().get(&layer).expect("a device-held KDA state has its buffer");
            let host: Vec<i32> = {
                let _t = span("gpu.read");
                vec_of(&self.dev.read(buf, 4 * n))
            };
            state.set_on_device(false);
            assert_eq!(host.len(), state.s().len(), "GPU backend: layer {layer}'s state changed size");
            state.s_mut().copy_from_slice(&host);
            self.stats.kda_syncs.set(self.stats.kda_syncs.get() + 1);
        }
        // The conv windows, oldest first from the device's ring.
        if state.conv_on_device() {
            let (win, wb, ring, d) = *self.kwin.borrow().get(&layer).expect("device-held conv windows have their buffers");
            let (vals, bases): (Vec<i32>, Vec<i32>) = {
                let _t = span("gpu.read");
                (vec_of(&self.dev.read(win, 36 * d)), vec_of(&self.dev.read(wb, 36)))
            };
            state.set_conv_on_device(false);
            for p in 0..3 {
                for i in 0..3 {
                    let sl = p * 3 + (ring + i) % 3;
                    state.conv_mut()[p][i] = Af1 { vals: vals[sl * d..(sl + 1) * d].to_vec(), e: bases[sl] };
                }
            }
            self.stats.kda_syncs.set(self.stats.kda_syncs.get() + 1);
        }
    }

    fn kda_head_leaves(&self, layers: &[(usize, &KdaLayerState)]) -> Option<Vec<[u8; 32]>> {
        // Each layer's heads hashed where its state is (the slots' owner only), into ONE buffer; one sync, one read.
        let rec = self.kda_rec.borrow();
        let states = self.kda_state.borrow();
        let mut runs: Vec<(Buf, usize, usize)> = Vec::with_capacity(layers.len());
        for &(layer, state) in layers {
            if !state.on_device() || rec.get(&layer).copied() != Some(state.device_record()) {
                return None;
            }
            let &(buf, n) = states.get(&layer)?;
            let per = state.head_dim * state.head_dim;
            if state.heads == 0 || n != state.heads * per || kanonic_tags::TREE_LEAF.len() + 4 * per > 128 * 1024 {
                return None;
            }
            runs.push((buf, state.heads, per));
        }
        drop((rec, states));
        let total: usize = runs.iter().map(|r| r.1).sum();
        let prefix = self.resident_i16_bytes("#tree_leaf_tag", kanonic_tags::TREE_LEAF);
        let out = {
            let mut s = self.mla_h.borrow_mut();
            s[2].get(&self.dev, &self.retired, 32 * total.max(1))
        };
        {
            let _t = span("gpu.kernel");
            let mut at = 0usize;
            for &(buf, heads, per) in &runs {
                self.dev.blake3_leaves(prefix, kanonic_tags::TREE_LEAF, buf, per, per, heads, out + (32 * at) as Buf);
                at += heads;
            }
            self.dev.sync();
        }
        let rd = {
            let _t = span("gpu.read");
            self.dev.read(out, 32 * total)
        };
        self.stats.leaf_hashes.set(self.stats.leaf_hashes.get() + total as u64);
        Some(rd.chunks(32).map(|c| c.try_into().expect("32 bytes a digest")).collect())
    }

    fn sync_kda_windows(&self, layer: usize, state: &mut KdaLayerState) {
        // The conv half of `sync_kda_state` alone: the windows come back, the state's S stays on the device.
        if !state.conv_on_device() {
            return;
        }
        let held = self.kda_rec.borrow().get(&layer).copied();
        assert!(held == Some(state.device_record()), "GPU backend: layer {layer}'s conv windows on the device were overwritten by another state");
        let (win, wb, ring, d) = *self.kwin.borrow().get(&layer).expect("device-held conv windows have their buffers");
        let (vals, bases): (Vec<i32>, Vec<i32>) = {
            let _t = span("gpu.read");
            (vec_of(&self.dev.read(win, 36 * d)), vec_of(&self.dev.read(wb, 36)))
        };
        state.set_conv_on_device(false);
        for p in 0..3 {
            for i in 0..3 {
                let sl = p * 3 + (ring + i) % 3;
                state.conv_mut()[p][i] = Af1 { vals: vals[sl * d..(sl + 1) * d].to_vec(), e: bases[sl] };
            }
        }
        self.stats.kda_syncs.set(self.stats.kda_syncs.get() + 1);
    }

    fn device_states(&self) -> usize {
        self.kda_state.borrow().len() + self.kwin.borrow().len() + self.mla.borrow().len() + self.dsa.borrow().len()
    }

    fn dsa_scores(&self, a: DsaArgs<'_>) -> Option<Vec<i64>> {
        // The scores on the device over a MIRROR of
        // the keys, under the same rules as the attention's (the tag and the rows both match the state's record, then
        // only appended rows are uploaded; anything else uploads whole under a fresh tag).
        if !self.layer_step || self.nodsa {
            return None;
        }
        let DsaArgs { layer, ms, q, w, heads, d } = a;
        let n = ms.idx_k.len();
        let shapes = n >= 1 && d >= 1 && d <= 128 && q.len() == heads * d && w.len() == heads;
        if !shapes {
            self.stats.declined.set(self.stats.declined.get() + 1);
            return None;
        }
        let Some((keys, capacity)) = self.get_dsa_mirror(layer, ms, d) else {
            self.stats.declined.set(self.stats.declined.get() + 1);
            return None;
        };
        let mut s = self.dsa_s.borrow_mut();
        let (qb, wb, sb, eb) = (s[0].get(&self.dev, &self.retired, 4 * q.len()), s[1].get(&self.dev, &self.retired, 4 * w.len()), s[2].get(&self.dev, &self.retired, 8 * capacity), s[3].get(&self.dev, &self.retired, 8));
        {
            let _t = span("gpu.write");
            self.dev.write(qb, bytes_of(q));
            self.dev.write(wb, bytes_of(w));
            self.dev.write(eb, &[0u8; 8]);
        }
        {
            let _t = span("gpu.kernel");
            self.dev.k19(qb, wb, keys, n, heads, d, sb, eb);
            self.dev.sync();
        }
        let _t = span("gpu.read");
        let scores: Vec<i64> = vec_of(&self.dev.read(sb, 8 * n));
        let bad: Vec<u64> = vec_of(&self.dev.read(eb, 8));
        // K19 counts both refusals the machine's checked scorer makes: a stored key outside the §11
        // domain, and a score past i64.
        assert_eq!(bad[0], 0, "GPU backend: K19 refused a score the machine refuses (an indexer key outside the §11 domain, or a score past i64)");
        self.stats.dsa_calls.set(self.stats.dsa_calls.get() + 1);
        Some(scores)
    }

    fn mla_attention(&self, a: MlaAttnArgs<'_>) -> Option<(Vec<i32>, u64, i64, u64)> {
        // The MLA core on the device over a MIRROR of the cache ([`GpuBackend::get_mla_mirror`]).
        if !self.layer_step || self.nomla {
            return None;
        }
        let MlaAttnArgs { layer, ms, q, q_e, att, gate, dims, scale, luts } = a;
        let (h_n, dn, dr, dvh) = dims;
        let n = ms.k_pass.len();
        let shapes = !att.is_empty()
            && att.len() <= 2048
            && att.iter().all(|&i| i < n)
            && ms.k_rot.len() == n
            && ms.v.len() == n
            && q.len() == h_n * (dn + dr)
            && gate.len() == h_n * dvh
            && ms.k_rot.iter().all(|r| r.len() == dr);
        if !shapes {
            self.stats.declined.set(self.stats.declined.get() + 1);
            return None;
        }
        let Some((_, _, kp, kr, v)) = self.get_mla_mirror(layer, ms, (4 * h_n * dn, 4 * dr, 4 * h_n * dvh), 0) else {
            self.stats.declined.set(self.stats.declined.get() + 1);
            return None;
        };
        let tables = self.tables4(luts);
        let mut s = self.mla_s.borrow_mut();
        // the set's buffer sized once for the largest set: sized to the set, it grew 4 bytes a token (a re-allocation each)
        let (qb, ab, gb, gd, ob) = (s[0].get(&self.dev, &self.retired, 4 * q.len()), s[1].get(&self.dev, &self.retired, 4 * 2048), s[2].get(&self.dev, &self.retired, 2 * gate.len()),
            s[3].get(&self.dev, &self.retired, 4 * h_n * dvh), s[4].get(&self.dev, &self.retired, 32 * h_n));
        let att32: Vec<i32> = att.iter().map(|&i| i as i32).collect();
        {
            let _t = span("gpu.write");
            self.dev.write(qb, bytes_of(q));
            self.dev.write(ab, bytes_of(&att32));
            self.dev.write(gb, bytes_of(gate));
            self.dev.write(ob, &vec![0u8; 32 * h_n]);
        }
        {
            let _t = span("gpu.kernel");
            self.dev.k18(qb, q_e, ab, att.len(), kp, kr, v, gb, dims, n, scale, tables[3], gd, ob, luts);
            self.dev.sync();
        }
        let _t = span("gpu.read");
        let gated: Vec<i32> = vec_of(&self.dev.read(gd, 4 * h_n * dvh));
        let w: Vec<u64> = vec_of(&self.dev.read(ob, 32 * h_n));
        assert!((0..h_n).all(|h| w[4 * h + 3] == 0), "GPU backend: K18 hit a bound the machine asserts");
        let amax = (0..h_n).map(|h| w[4 * h] as i64).max().unwrap_or(0);
        let clamps: u64 = (0..h_n).map(|h| w[4 * h + 1]).sum();
        let sat: u64 = (0..h_n).map(|h| w[4 * h + 2]).sum();
        self.stats.mla_calls.set(self.stats.mla_calls.get() + 1);
        Some((gated, sat, amax, clamps))
    }

    fn mla_append(&self, a: MlaAppendArgs<'_>) -> Option<Sites> {
        // The new position's k_pass / v derived ON the device into the mirror at row n: c_kv's norm (KNM, K8's input
        // mode on the cache grid), the kv_b product (K1, by rows over the shards), the per-head stores (K22) straight
        // into the mirror's row, k_rot written beside them. ONE write (c_kv, the zeroed words), one sync, ONE read
        // (the observation words); the Sites through the calls `derive_kv` makes.
        if !self.layer_step || self.nomla {
            return None;
        }
        let MlaAppendArgs { layer, ms, c_kv, k_rot, norm: (norm_name, nw), kv_b: (kvb_name, bw), dims: (h_n, dn, dr, dvh) } = a;
        let (lora, rows, n) = (c_kv.len(), h_n * (dn + dvh), ms.k_pass.len());
        let shapes = lora > 0
            && rows > 0
            && k_rot.len() == dr
            && nw.q.len() == lora
            && !nw.e_rows.is_empty()
            && (bw.rows, bw.cols) == (rows, lora)
            && bw.e_rows.len() == rows
            && rows < i32::MAX as usize
            && ms.c_kv.len() == n;
        let mirror = if shapes { self.get_mla_mirror(layer, ms, (4 * h_n * dn, 4 * dr, 4 * h_n * dvh), 1) } else { None };
        let Some((tag, capacity, kp, kr, v)) = mirror else {
            self.stats.declined.set(self.stats.declined.get() + 1);
            return None;
        };
        // The written-and-read block: c_kv as i64, then 13 words (K8's 8, its error flag, K22's 4).
        let io = packed(&[8 * lora, 8 * 13]);
        let wk = kv_append_layout(lora, rows);
        let mut s = self.mla_a.borrow_mut();
        let blk = s[0].get(&self.dev, &self.retired, io.end);
        let work = s[1].get(&self.dev, &self.retired, wk.end);
        let ob = blk + io.off[1] as Buf;
        let mut first: Vec<u8> = Vec::with_capacity(io.end);
        for &x in c_kv {
            first.extend_from_slice(&(x as i64).to_le_bytes());
        }
        first.resize(io.end, 0);
        let (knm_s, kv_s) = {
            {
                let _t = span("gpu.write");
                self.dev.write(blk, &first);
                self.dev.write(kr + (4 * dr * n) as Buf, bytes_of(k_rot));
            }
            let _t = span("gpu.kernel");
            let r = self.launch_kv_append(blk, (norm_name, nw), (kvb_name, bw), (h_n, dn, dvh), n, kp, v, work, ob);
            self.dev.sync();
            r
        };
        let rd = {
            let _t = span("gpu.read");
            self.dev.read(ob, 8 * 13)
        };
        let sites = decode_kv_append(&rd, knm_s, kv_s, dn, dvh);
        drop(s);
        // The row is the mirror's: the map and the state's record say n + 1.
        self.mla.borrow_mut().insert(layer, (tag, n + 1, capacity, kp, kr, v));
        ms.mirror = kanonic_machine::state::MlaMirror { tag, rows: n + 1 };
        self.stats.mla_appends.set(self.stats.mla_appends.get() + 1);
        Some(sites)
    }

    fn mla_front(&self, a: MlaFrontArgs<'_, '_>) -> Option<MlaFront> {
        // An MLA pass's FRONT on the device as one chain. ONE write (xn and the zeroed words): the products
        // on xn (q_a, kv_a, g; a DSA layer's wk and weights_proj) and the stores of q_a, g and weights_proj; the cache row's
        // stores (K22: c_kv, its wide copy, k_rot into the mirror's row n); q_a's norm (KNM's AF1 mode on q_a's store);
        // the products on the q latent (q_b; wq_b) and their stores; the row's k_pass / v into the mirror (the append's
        // chain). One sync; the reads: the words, c_kv, k_rot, a DSA layer's wk dots. What the back needs stays on the
        // device ([`MlaPend`]).
        if !self.layer_step || self.nomla {
            return None;
        }
        let MlaFrontArgs { layer, xn, ms, tensor: t, dims, kv_lora: lora, dsa } = a;
        let (h_n, dn, dr, dvh) = dims;
        if dsa.is_some() && self.nodsa {
            return None;
        }
        let nm = |s: &str| format!("model.layers.{layer}.self_attn.{s}.weight");
        let (qa_n, kva_n, g_n, qan_n, qb_n) = (nm("q_a_proj"), nm("kv_a_proj_with_mqa"), nm("g_proj"), nm("q_a_layernorm"), nm("q_b_proj"));
        let (kvan_n, kvb_n, o_n) = (nm("kv_a_layernorm"), nm("kv_b_proj"), nm("o_proj"));
        let (wk_n, wp_n, wqb_n) = (nm("indexer.wk"), nm("indexer.weights_proj"), nm("indexer.wq_b"));
        let (qa, kva, g, qan, qb) = (t(&qa_n), t(&kva_n), t(&g_n), t(&qan_n), t(&qb_n));
        let (kvan, kvb, o) = (t(&kvan_n), t(&kvb_n), t(&o_n));
        let idx = dsa.map(|_| (t(&wk_n), t(&wp_n), t(&wqb_n)));
        let (hid, n, qa_r) = (xn.len(), ms.k_pass.len(), qa.rows);
        let (hh, d, topk) = dsa.unwrap_or((0, 0, 0));
        // The core's set (K18 holds at most 2,048): at most top-k at a DSA layer, every position elsewhere.
        let att_max = if dsa.is_some() { topk.min(n + 1) } else { n + 1 };
        let shapes = hid > 0
            && lora > 0
            && h_n > 0
            && (qa.cols, kva.cols, g.cols) == (hid, hid, hid)
            && kva.rows == lora + dr
            && g.rows == h_n * dvh
            && qan.q.len() == qa_r
            && !qan.e_rows.is_empty()
            && (qb.rows, qb.cols) == (h_n * (dn + dr), qa_r)
            && kvan.q.len() == lora
            && !kvan.e_rows.is_empty()
            && (kvb.rows, kvb.cols) == (h_n * (dn + dvh), lora)
            && (o.rows, o.cols) == (hid, h_n * dvh)
            && ms.c_kv.len() == n
            && att_max >= 1
            && att_max <= 2048
            && match &idx {
                Some((wk, wp, wqb)) => {
                    ms.idx_k.len() == n && (1..=128).contains(&d) && hh >= 1 && (wk.rows, wk.cols) == (d, hid) && (wp.rows, wp.cols) == (hh, hid)
                        && (wqb.rows, wqb.cols) == (hh * d, qa_r)
                }
                None => true,
            };
        let mirror = if shapes { self.get_mla_mirror(layer, ms, (4 * h_n * dn, 4 * dr, 4 * h_n * dvh), 1) } else { None };
        let Some((tag, capacity, kp, kr, v)) = mirror else {
            self.stats.declined.set(self.stats.declined.get() + 1);
            return None;
        };
        let blocks = |m: usize| m.div_ceil(THREADS as usize).clamp(1, 256);
        let gq = blocks(qa_r);
        let gmax = [qa_r, g.rows, hh, qb.rows, hh * d].iter().map(|&r| blocks(r)).max().unwrap_or(1);
        let kvl = kv_append_layout(lora, h_n * (dn + dvh));
        // The work: the seven products' dots, the five stores' values, K2M's partials, c_kv and its wide copy, q_a's
        // normed latent with KNM's scratch, partials and unused gated copy, the append's work.
        let wl = packed(&[8 * qa_r, 8 * (lora + dr), 8 * g.rows, 8 * d, 8 * hh, 8 * qb.rows, 8 * hh * d, 4 * qa_r, 4 * g.rows, 4 * hh,
                          4 * qb.rows, 4 * hh * d, 32 * gmax, 4 * lora, 8 * lora, 4 * qa_r, 8 * qa_r, 16 * gq, 24 * gq, 4 * qa_r, kvl.end]);
        // The written-and-read block: xn, then 56 words: the five stores' six each (q_a, g, weights_proj, q, the indexer's
        // q) at 0, 6, 12, 18, 24; the cache row's K22 four at 30; q_a's norm (K8's 8, its error flag) at 34; the append's
        // 13 at 43.
        const NW: usize = 56;
        let io = packed(&[4 * hid, 8 * NW]);
        let mut s = self.mla_h.borrow_mut();
        let blk = s[0].get(&self.dev, &self.retired, io.end);
        let work = s[1].get(&self.dev, &self.retired, wl.end);
        drop(s);
        let w_at = |k: usize| work + wl.off[k] as Buf;
        let ob = |k: usize| blk + (io.off[1] + 8 * k) as Buf;
        let store = |dots: Buf, grids: Buf, rows: usize, out: Buf, k: usize| -> Option<Sites> {
            let gb = blocks(rows);
            let p0 = w_at(12);
            let parts = K2mParts { found: p0, gmin: p0 + (4 * gb) as Buf, lo: p0 + (8 * gb) as Buf, hi: p0 + (16 * gb) as Buf };
            let obs = Af1Obs { base: ob(k), sat: ob(k + 1), amax_lo: ob(k + 2), amax_hi: ob(k + 3), gmin: ob(k + 4), errs: ob(k + 5) };
            self.dev.k2m(dots, grids, rows, gb, &parts, out, &obs)
        };
        let mut first: Vec<u8> = Vec::with_capacity(io.end);
        first.extend_from_slice(bytes_of(xn));
        first.resize(io.end, 0);
        let unit_q = {
            let unit: Vec<i64> = vec![32768; qa_r];
            self.resident(&format!("#unit_gate{qa_r}"), 1, qa_r, || Resident { weights: self.upload(bytes_of(&unit)), w_se: None, rows: 1, cols: qa_r, packed: false }).0
        };
        let w_qan = self.resident_i16(&format!("{qan_n}#mla"), &qan.q);
        let (h_qa, h_g, h_wp, h_cr, h_qn, h_q, h_qi, h_an, h_kv) = {
            {
                let _t = span("gpu.write");
                self.dev.write(blk, &first);
            }
            let _t = span("gpu.kernel");
            self.k1_sharded(&qa_n, &qa, blk, w_at(0));
            self.k1_sharded(&kva_n, &kva, blk, w_at(1));
            self.k1_sharded(&g_n, &g, blk, w_at(2));
            if let Some((wk, wp, _)) = &idx {
                self.k1_sharded(&wk_n, wk, blk, w_at(3));
                self.k1_sharded(&wp_n, wp, blk, w_at(4));
            }
            let h_qa = store(w_at(0), self.resident_grids(&qa_n, &qa, RMS_OUT_GRID), qa_r, w_at(7), 0);
            let h_g = store(w_at(2), self.resident_grids(&g_n, &g, RMS_OUT_GRID), g.rows, w_at(8), 6);
            let h_wp = idx.as_ref().map(|(_, wp, _)| store(w_at(4), self.resident_grids(&wp_n, wp, RMS_OUT_GRID), hh, w_at(9), 12));
            let h_cr = self.dev.cache_row_store(w_at(1), self.resident_grids(&kva_n, &kva, RMS_OUT_GRID), lora, dr, w_at(13), w_at(14),
                                                kr + (4 * dr * n) as Buf, blocks(lora + dr), ob(30));
            let h_qn = self.dev.knm(w_at(7), Some(ob(0)), 0, qa_r, w_qan, qan.e_rows[0], unit_q, w_at(19), gq, w_at(16), w_at(17), w_at(18),
                                    w_at(15), ob(34), ob(42), &qan_n, "rms_out_q_a");
            self.k1_sharded(&qb_n, &qb, w_at(15), w_at(5));
            let h_q = store(w_at(5), self.resident_grids(&qb_n, &qb, RMS_OUT_GRID), qb.rows, w_at(10), 18);
            let h_qi = idx.as_ref().map(|(_, _, wqb)| {
                self.k1_sharded(&wqb_n, wqb, w_at(15), w_at(6));
                store(w_at(6), self.resident_grids(&wqb_n, wqb, RMS_OUT_GRID), hh * d, w_at(11), 24)
            });
            let (h_an, h_kv) = self.launch_kv_append(w_at(14), (&kvan_n, &kvan), (&kvb_n, &kvb), (h_n, dn, dvh), n, kp, v, w_at(20), ob(43));
            self.dev.sync();
            (h_qa, h_g, h_wp, h_cr, h_qn, h_q, h_qi, h_an, h_kv)
        };
        let (rd, c_kv, k_rot, wk_dots) = {
            let _t = span("gpu.read");
            let rd = self.dev.read(ob(0), 8 * NW);
            let c_kv: Vec<i32> = vec_of(&self.dev.read(w_at(13), 4 * lora));
            let k_rot: Vec<i32> = vec_of(&self.dev.read(kr + (4 * dr * n) as Buf, 4 * dr));
            let wk_dots: Option<Vec<i64>> = idx.as_ref().map(|_| vec_of(&self.dev.read(w_at(3), 8 * d)));
            (rd, c_kv, k_rot, wk_dots)
        };
        let w64 = |k: usize| u64::from_le_bytes(rd[8 * k..8 * k + 8].try_into().unwrap());
        let mut sites = Sites::new();
        sites.merge(decode_store(&rd, 0, h_qa).1);
        let (g_e, sg) = decode_store(&rd, 6, h_g);
        sites.merge(sg);
        if let Some(h) = h_wp {
            sites.merge(decode_store(&rd, 12, h).1);
        }
        let (q_e, sq) = decode_store(&rd, 18, h_q);
        sites.merge(sq);
        if let Some(h) = h_qi {
            sites.merge(decode_store(&rd, 24, h).1);
        }
        match h_cr {
            Some(x) => sites.merge(x),
            None => cache_row_obs_to_sites(&(30..34).map(w64).collect::<Vec<u64>>(), &mut sites),
        }
        match h_qn {
            Some(x) => sites.merge(x),
            None => {
                assert!(w64(42) as u32 == 0, "GPU backend: q_a's norm hit a bound the machine asserts");
                k8_obs_to_sites(&(34..42).map(w64).collect::<Vec<u64>>(), "rms_out_q_a", &mut sites);
            }
        }
        sites.merge(decode_kv_append(&rd[8 * 43..], h_an, h_kv, dn, dvh));
        // The row is the mirror's: the map and the state's record say n + 1.
        self.mla.borrow_mut().insert(layer, (tag, n + 1, capacity, kp, kr, v));
        ms.mirror = kanonic_machine::state::MlaMirror { tag, rows: n + 1 };
        self.stats.mla_appends.set(self.stats.mla_appends.get() + 1);
        *self.mla_pend.borrow_mut() = Some(MlaPend {
            layer,
            q: w_at(10),
            q_e,
            qi: w_at(11),
            wi: w_at(9),
            g: w_at(8),
            g_base: ob(6),
            g_e,
            dims,
            dsa: dsa.map(|(h, dd, _)| (h, dd)),
            hid,
        });
        let wk = idx.as_ref().zip(wk_dots).map(|((wk, _, _), dots)| RawRows { dots, grids: wk.e_rows.iter().map(|&r| r + RMS_OUT_GRID).collect() });
        Some(MlaFront { c_kv, k_rot, wk, sites })
    }

    fn mla_back(&self, a: MlaBackArgs<'_, '_>) -> Option<MlaBack> {
        // The BACK, from what the front left: the new key into the key mirror (the host holds every key)
        // and K19's scores; past top-k one sync to read them and the machine's selection, otherwise every position; the
        // set written; the gate (K23 on g's store), the core (K18 over the mirror), o_proj and its store. One sync; the
        // reads: the words, the output's values.
        let MlaBackArgs { layer, ms, tensor: t, topk, select, scale, luts } = a;
        let p = self.mla_pend.borrow_mut().take()?;
        assert_eq!(p.layer, layer, "GPU backend: an MLA back for another layer than its front's");
        let (h_n, _dn, _dr, dvh) = p.dims;
        let n_all = ms.k_pass.len();
        let (tag, rows, _, kp, kr, v) = self.mla.borrow().get(&layer).copied().expect("the front's mirror");
        assert!(tag == ms.mirror.tag && rows == n_all, "GPU backend: the MLA back's mirror is not its front's");
        let o_n = format!("model.layers.{layer}.self_attn.o_proj.weight");
        let o = t(&o_n);
        let blocks = |m: usize| m.div_ceil(THREADS as usize).clamp(1, 256);
        let (gn, go) = (h_n * dvh, blocks(p.hid));
        let tables = self.tables4(luts);
        // The back's block: the set, the gate, the core's output, o_proj's dots and stored values, K2M's partials, the
        // scores, then the words: the gate's 3 at 0, K19's error at 3, o_proj's store six at 4, K18's four a head at 10.
        let nwords = 10 + 4 * h_n;
        let wl = packed(&[4 * n_all, 2 * gn, 4 * gn, 8 * p.hid, 4 * p.hid, 32 * go, 8 * n_all, 8 * nwords]);
        let mut s = self.mla_h.borrow_mut();
        let bb = s[2].get(&self.dev, &self.retired, wl.end);
        drop(s);
        let at = |k: usize| bb + wl.off[k] as Buf;
        let wo = |k: usize| at(7) + (8 * k) as Buf;
        {
            let _t = span("gpu.write");
            self.dev.write(at(7), &vec![0u8; 8 * nwords]);
        }
        let mut read_scores = false;
        let sel: Vec<usize> = match p.dsa {
            Some((hh, d)) => {
                let k = topk.expect("GPU backend: a DSA layer's back is given its top-k");
                let (keys, _) = self.get_dsa_mirror(layer, ms, d).expect("GPU backend: the key mirror (the host holds every key)");
                {
                    let _t = span("gpu.kernel");
                    self.dev.k19(p.qi, p.wi, keys, n_all, hh, d, at(6), wo(3));
                }
                self.stats.dsa_calls.set(self.stats.dsa_calls.get() + 1);
                if n_all > k {
                    self.dev.sync();
                    let (scores, bad): (Vec<i64>, Vec<u64>) = {
                        let _t = span("gpu.read");
                        (vec_of(&self.dev.read(at(6), 8 * n_all)), vec_of(&self.dev.read(wo(3), 8)))
                    };
                    assert_eq!(bad[0], 0, "GPU backend: K19 refused a score the machine refuses (an indexer key outside the §11 domain, or a score past i64)");
                    read_scores = true;
                    self.stats.mla_score_reads.set(self.stats.mla_score_reads.get() + 1);
                    select(&scores)
                } else {
                    (0..n_all).collect()
                }
            }
            None => (0..n_all).collect(),
        };
        assert!(!sel.is_empty() && sel.len() <= 2048 && sel.iter().all(|&i| i < n_all), "GPU backend: the MLA core's set is out of its bounds");
        let att32: Vec<i32> = sel.iter().map(|&i| i as i32).collect();
        let (hg, ho) = {
            {
                let _t = span("gpu.write");
                self.dev.write(at(0), bytes_of(&att32));
            }
            let _t = span("gpu.kernel");
            let hg = self.dev.sig_gate(p.g, p.g_base, p.g_e, gn, tables[0], at(1), blocks(gn), wo(0), luts);
            self.dev.k18(p.q, p.q_e, at(0), sel.len(), kp, kr, v, at(1), p.dims, n_all, scale, tables[3], at(2), wo(10), luts);
            self.k1_sharded(&o_n, &o, at(2), at(3));
            let parts = K2mParts { found: at(5), gmin: at(5) + (4 * go) as Buf, lo: at(5) + (8 * go) as Buf, hi: at(5) + (16 * go) as Buf };
            let obs = Af1Obs { base: wo(4), sat: wo(5), amax_lo: wo(6), amax_hi: wo(7), gmin: wo(8), errs: wo(9) };
            let ho = self.dev.k2m(at(3), self.resident_grids(&o_n, &o, MLA_V_GRID), p.hid, go, &parts, at(4), &obs);
            self.dev.sync();
            (hg, ho)
        };
        let (rd, vals) = {
            let _t = span("gpu.read");
            (self.dev.read(at(7), 8 * nwords), vec_of::<i32>(&self.dev.read(at(4), 4 * p.hid)))
        };
        let w64 = |k: usize| u64::from_le_bytes(rd[8 * k..8 * k + 8].try_into().unwrap());
        if p.dsa.is_some() && !read_scores {
            assert_eq!(w64(3), 0, "GPU backend: K19 refused a score the machine refuses (an indexer key outside the §11 domain, or a score past i64)");
        }
        let mut sites = Sites::new();
        match hg {
            Some(x) => sites.merge(x),
            None => gate_obs_to_sites(&[w64(0), w64(1), w64(2)], &mut sites),
        }
        assert!((0..h_n).all(|h| w64(10 + 4 * h + 3) == 0), "GPU backend: K18 hit a bound the machine asserts");
        sites.lut_domain_clamp += (0..h_n).map(|h| w64(10 + 4 * h + 1)).sum::<u64>();
        sites.add_fixed_grid_sat("mla_gated", (0..h_n).map(|h| w64(10 + 4 * h + 2)).sum::<u64>());
        sites.observe_amax_int("mla_logits_q510", (0..h_n).map(|h| w64(10 + 4 * h) as i64).max().unwrap_or(0), -10);
        let (e, so) = decode_store(&rd, 4, ho);
        sites.merge(so);
        self.stats.mla_calls.set(self.stats.mla_calls.get() + 1);
        self.stats.mla_halves.set(self.stats.mla_halves.get() + 1);
        Some(MlaBack { out: Af1 { vals, e }, sel, sites })
    }

    fn layer_device_chunk(&self, a: LayerChunkArgs<'_, '_>) -> Option<(Vec<Vec<i64>>, Vec<Vec<i64>>, Sites)> {
        self.layer_device_chunk_run(a)
    }

    fn layer_device(&self, a: LayerDeviceArgs<'_, '_>) -> Option<(Vec<i64>, Vec<i64>, Sites)> {
        // ONE whole KDA + MoE layer of one token on the device. One write; the chain; ONE mid-layer read (the selected experts' ids,
        // so the host can bind their resident buffers by name); one sync; the reads; the Sites through the same calls the
        // host path makes.
        if !self.layer_step || self.nokatt || self.nokda || self.nonorm || self.nomid || self.noshared {
            return None;
        }
        let LayerDeviceArgs { layer, pass, block_start, p, b_list, state, tensor: t, expert, bias_q115, exp_a, branch_a, q_scale, num_experts, top_k, renormalize, latent_norm, luts } = a;
        // `state` None runs the FFN half alone (steps 5-8), from the post-attention residual `p`; the snapshots
        // are as the FFN half reads them, so the post-attention mix runs over b_list and p.
        let whole = state.is_some();
        let block_start = block_start && whole;
        let (hid, nb) = (p.len(), b_list.len());
        let lpre = format!("model.layers.{layer}.");
        let mpre = format!("{lpre}block_sparse_moe.");
        let w_in = whole.then(|| t(&format!("{lpre}input_layernorm.weight")));
        let w_post = t(&format!("{lpre}post_attention_layernorm.weight"));
        let mix1_name = format!("{lpre}self_attention_res_combined");
        let mix2_name = format!("{lpre}mlp_res_combined");
        let w_mix1 = (whole && nb > 0).then(|| t(&mix1_name));
        let w_mix2 = t(&mix2_name);
        let names_m = [format!("{mpre}gate.weight"), format!("{mpre}routed_expert_down_proj.weight"), format!("{mpre}routed_expert_up_proj.weight")];
        let (gate, down, up) = (t(&names_m[0]), t(&names_m[1]), t(&names_m[2]));
        let lnorm_name = format!("{mpre}routed_expert_norm.weight");
        let lnorm = latent_norm.then(|| t(&lnorm_name));
        let sh_names = [format!("{mpre}shared_experts.gate_proj.weight"), format!("{mpre}shared_experts.up_proj.weight"), format!("{mpre}shared_experts.down_proj.weight")];
        let sh: Vec<std::borrow::Cow<'_, Int16Tensor>> = sh_names.iter().map(|n| t(n)).collect();
        let lat = down.rows;
        let n_post = if block_start { nb + 2 } else { nb + 1 };
        let shapes = b_list.iter().all(|v| v.len() == hid)
            && Self::layer_shapes_ok(t, layer, whole, block_start, hid, nb, num_experts, top_k, latent_norm, bias_q115.len());
        if !shapes {
            self.stats.declined.set(self.stats.declined.get() + 1);
            return None;
        }
        // Residency: the norms and mix weights (i16), the router's bias (i64), the matrices and their row exponents, the
        // latent norm, the unit gate K8 is given (32768 a lane: its gated output is unused), the unit weights of K15.
        let rb = |name: &str, bytes: &[u8], n: usize| -> Buf {
            self.resident(name, 1, n, || Resident { weights: self.upload(bytes), w_se: None, rows: 1, cols: n, packed: false }).0
        };
        let w_in_b = w_in.as_ref().map(|w| self.resident_i16(&format!("{lpre}input_layernorm.weight#ld"), &w.q));
        let w_post_b = self.resident_i16(&format!("{lpre}post_attention_layernorm.weight#ld"), &w_post.q);
        let w_mix1_b = w_mix1.as_ref().map(|w| self.resident_i16(&format!("{mix1_name}#ld"), &w.q));
        let w_mix2_b = self.resident_i16(&format!("{mix2_name}#ld"), &w_mix2.q);
        let bias_b = rb(&format!("{mpre}#bias_q115"), bytes_of(bias_q115), num_experts);
        let (gate_q, gate_e) = self.resident_rows(&names_m[0], &gate);
        let down_e = self.resident_erows(&names_m[1], &down);
        let up_e = self.resident_erows(&names_m[2], &up);
        let lnorm_b = lnorm.as_ref().map(|w| self.resident_i16(&format!("{lnorm_name}#ld"), &w.q));
        let unit_gate: Vec<i64> = vec![32768; hid];
        let unit_b = rb(&format!("#unit_gate{hid}"), bytes_of(&unit_gate), hid);
        let unit_w = rb("#unit_weights2", bytes_of(&[1i64, 1i64]), 2);
        let tables4 = self.tables4(luts);
        let blocks = |n: usize| n.div_ceil(THREADS as usize).clamp(1, 256);
        let (gh, gl) = (blocks(hid), blocks(lat / 32));
        // The write/read block: the entries (nb + 2 rows: the snapshots, p, a spare row), RMS_OUT_GRID, then, zeroed,
        // the observation words (one slot of 8 bytes each), then p_out.
        const NOBS: usize = LSTEP_NOBS;
        // The block: (no rows here: they are the pass's, below), RMS_OUT_GRID, the zeroed words, p_out.
        let lay = packed(&[0, 8, 8 * NOBS + 32 * gh + 8 * gl, 8 * hid]);
        let mut s = self.lstep.borrow_mut();
        let blk = s[0].get(&self.dev, &self.retired, lay.end);
        let at = |k: usize| blk + lay.off[k] as Buf;
        // The residual rows (the snapshots, p, a spare) in the buffer kept for the pass: `keep` leading
        // snapshots already there, and p the previous whole layer's output (`p_dev`), copied on the device.
        let (rows0, keep, p_dev) = self.get_residual_rows(pass, layer, nb, hid, whole, at(3));
        let row = |i: usize| rows0 + (8 * hid * i) as Buf;
        let og_scalar = at(1);
        let ob = |k: usize| at(2) + (8 * k) as Buf;
        // The observation slots: [0..2) mix 1, [2..10) norm 1, [10] norm 1 err, [11..13) mix 2, [13..21) norm 2, [21] norm 2 err,
        // [22] router clamps, [23] router err, [24..30) latent store (base, sat, lo, hi, gmin, err), [30..39) K14, [39] K14
        // err, [40..48) K17, [48] K17 err, [49..55) up store, [55..64) K15, [64] K15 err, [65] mix 1 err, [66] mix 2 err,
        // [67] residual 1 err, [68] residual 2 err, [69..71) the two outputs' bases (routed, shared); then K12's per-block
        // words for the two residual adds (2·gh each) and K16's (gl).
        let k12a = ob(NOBS);
        let k12b = ob(NOBS) + (16 * gh) as Buf;
        let k16o = ob(NOBS) + (32 * gh) as Buf;
        let sizes = [8 * hid, 4 * hid, 4 * hid, 8 * hid, 4 * hid, 8 * num_experts, 4 * num_experts, 8 * num_experts, 4 * 16, 8 * 16,
                     8 * lat, 4 * lat, 4 * lat, 4 * lat, 2 * (lat / 32), 16 * lat.max(hid), 4 * lat, 4 * lat, 8 * lat, 8 * hid,
                     4 * hid, 8 * hid, 4 * hid, 4 * 2 * hid, 32 * gh, 8, 8 * hid + 40 * gh, 32 * 16 * gh + 8 * 17, 88 * gh];
        let b: Vec<Buf> = sizes.iter().enumerate().map(|(i, &sz)| s[1 + i].get(&self.dev, &self.retired, sz)).collect();
        let (x, xn, gsc, x2, x2n, gd, gg, r, sel, wts) = (b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9]);
        let (ld, lg, lv, lat_a, lat_se, acc, agg, aggn, k17s, ud) = (b[10], b[11], b[12], b[13], b[14], b[15], b[16], b[17], b[18], b[19]);
        let (ug, ddots_unused, m, comb, part, _spare) = (b[20], b[21], b[22], b[23], b[24], b[25]);
        // KNM's scratch (8·hid), partials (16·gh) and block words (24·gh), shared by the three norms in turn.
        let (nsc, npart, npart2) = (b[26], b[26] + (8 * hid) as Buf, b[26] + (8 * hid + 16 * gh) as Buf);
        // K11M's partials (32 bytes an entry a block, at most 16 entries) and its softmax words, shared by both mixes.
        let (mpart, mwords) = (b[27], b[27] + (32 * 16 * gh) as Buf);
        // K14M / K15M's flags (64 bytes a block) and block words (24 bytes a block), shared by both in turn.
        let (anz, apart) = (b[28], b[28] + (64 * gh) as Buf);
        let _ = ddots_unused;
        let comb_bases = ob(69);
        let lobs = Af1Obs { base: ob(24), sat: ob(25), amax_lo: ob(26), amax_hi: ob(27), gmin: ob(28), errs: ob(29) };
        let upobs = Af1Obs { base: comb_bases, sat: ob(50), amax_lo: ob(51), amax_hi: ob(52), gmin: ob(53), errs: ob(54) };
        let parts = K2mParts { found: part, gmin: part + (4 * gh) as Buf, lo: part + (8 * gh) as Buf, hi: part + (16 * gh) as Buf };
        {
            let _t = span("gpu.write");
            if p_dev {
                self.dev.copy(row(nb), at(3), 8 * hid);
            }
            // The rows the device does not hold yet, contiguous: the new snapshots, then p unless it is already there.
            let upto = if p_dev { nb } else { nb + 1 };
            if keep < upto {
                let mut rw: Vec<u8> = Vec::with_capacity(8 * hid * (upto - keep));
                for v in b_list[keep..].iter().map(|v| v.as_slice()).chain(std::iter::once(p)).take(upto - keep) {
                    rw.extend_from_slice(bytes_of(v));
                }
                self.tx_write(row(keep), &rw);
            }
            self.stats.residual_rows_written.set(self.stats.residual_rows_written.get() + (upto - keep.min(upto)) as u64);
            self.stats.residual_rows_kept.set(self.stats.residual_rows_kept.get() + (keep + usize::from(p_dev)) as u64);
            let mut w = vec![0u8; lay.off[3]];
            w[lay.off[1]..lay.off[1] + 4].copy_from_slice(&RMS_OUT_GRID.to_le_bytes());
            self.tx_write(blk, &w);
        }
        let mid_row = if block_start { row(nb + 1) } else { row(nb) };   // the FFN half alone: p's row (block_start false)
        let mut host: Vec<Sites> = Vec::new();
        let mut keep = |h: Option<Sites>| {
            if let Some(x) = h {
                host.push(x);
            }
        };
        let mut kp = None;
        let sel_v;
        let route;
        {
            let _t = span("gpu.kernel");
            if let Some(state) = state {
            // 1. The pre-attention mix (skipped without snapshots: x is p itself).
            let xin = if nb > 0 {
                keep(self.dev.k11m(rows0, nb + 1, hid, w_mix1_b.expect("a mix weight"), w_mix1.as_ref().map_or(0, |w| w.e_rows[0]), tables4[3], gh, mpart, mwords, x, ob(0), ob(65), luts));
                x
            } else {
                row(nb)
            };
            // 2. The input norm (K8 as ONE head over the hidden width; its gated output unused).
            keep(self.dev.knm(xin, None, kanonic_machine::state::P_GRID, hid, w_in_b.expect("the whole layer"), w_in.as_ref().expect("the whole layer").e_rows[0], unit_b, gsc, gh, nsc, npart, npart2, xn, ob(2), ob(10), "", "rms_out_hidden"));
            // 3. The whole KDA attention, on the normed vector where K8 left it.
            kp = self.kda_attention_launch(layer, state, KattInput::Device(xn), hid, t, exp_a, branch_a, q_scale, luts);
            let kpr = kp.as_ref().expect("GPU backend: the layer step's attention was declined after its shapes were accepted");
            let (av, abase) = Self::katt_output(kpr);
            // 4. The residual add: mid (from zero at a block start, into the spare row; otherwise p's row in place).
            keep(self.dev.k12(row(nb), mid_row, av, abase, hid, block_start, gh as u32, k12a, ob(67)));
            }
            // 5. The post-attention mix over the snapshots (and p at a block start) and mid, then its norm.
            keep(self.dev.k11m(rows0, n_post, hid, w_mix2_b, w_mix2.e_rows[0], tables4[3], gh, mpart, mwords, x2, ob(11), ob(66), luts));
            keep(self.dev.knm(x2, None, kanonic_machine::state::P_GRID, hid, w_post_b, w_post.e_rows[0], unit_b, gsc, gh, nsc, npart, npart2, x2n, ob(13), ob(21), "", "rms_out_hidden"));
            // 6. The router, and the latent with its MXFP8.
            self.dev.k1(gate_q, x2n, num_experts, hid, gd);
            // K13F (K13M over blocks(num_experts) blocks off the fused router); its clamp counts in the K14M block words
            // (free until K14M).
            keep(self.dev.k13m_rows(gd, gate_e, og_scalar, gg, bias_b, num_experts, top_k, renormalize, tables4[0], blocks(num_experts), apart, r, sel, wts, ob(22), ob(23), luts));
            self.k1_sharded(&names_m[1], &down, x2n, ld);
            keep(self.dev.k2m_rows(ld, down_e, og_scalar, lg, lat, blocks(lat), &parts, lv, &lobs));   // K2FR (K2M), blocks(lat) <= gh
            keep(self.dev.k16(lv, lobs.base, lat, gl as u32, lat_a, lat_se, k16o));
            // The router's ids stay on the device when every expert of the layer is resident: K3PDAS takes them there
            // (an id out of range sets the router's error word). Otherwise the ONE mid-layer read, so the host binds the
            // experts' resident buffers by name.
            route = if self.shards.is_empty() {
                self.get_expert_table(&mpre, num_experts).map(|t| ExpertRoute { t, sel, k: top_k, errs: ob(23), cards: Vec::new(), placed: Vec::new() })
            } else {
                // Sharded: the layer's experts are sliced to the cards at its first MoE step (fetched by name), so
                // every step routes sharded and no expert is ever whole on the home card.
                self.get_shard_expert_tables(&mpre, num_experts)
                    .or_else(|| {
                        self.shard_preload_layer(&mpre, num_experts, expert);
                        self.get_shard_expert_tables(&mpre, num_experts)
                    })
                    .map(|(t, cards)| {
                        let placed = if self.w2_twice.is_some() {
                            self.get_placed_w2_tables(&mpre, num_experts)
                                .or_else(|| {
                                    self.place_w2_layer(&mpre, num_experts, expert);
                                    self.get_placed_w2_tables(&mpre, num_experts)
                                })
                                .expect("GPU backend: every w2 placement uploaded")
                        } else {
                            Vec::new()
                        };
                        ExpertRoute { t, sel, k: top_k, errs: ob(23), cards, placed }
                    })
            };
            sel_v = if route.is_some() {
                Vec::new()
            } else {
                self.dev.sync();
                vec_of::<i32>(&self.tx_read(sel, 4 * top_k))
            };
        }
        assert!(sel_v.iter().all(|&e| e >= 0 && (e as usize) < num_experts), "GPU backend: the router selected no valid expert: {sel_v:?}");
        let n13: Vec<(String, String)> = sel_v.iter().map(|e| (format!("{mpre}experts.{e}.w1.weight"), format!("{mpre}experts.{e}.w3.weight"))).collect();
        let n2: Vec<String> = sel_v.iter().map(|e| format!("{mpre}experts.{e}.w2.weight")).collect();
        let i13: Vec<(&str, &str)> = n13.iter().map(|(x, y)| (x.as_str(), y.as_str())).collect();
        let i2: Vec<&str> = n2.iter().map(|x| x.as_str()).collect();
        let (ep, dp);
        {
            let _t = span("gpu.kernel");
            // 7. The experts, on the latent's MXFP8 where K16 left it; the aggregation; the latent norm; the up projection.
            ep = self.experts_launch(&i13, &i2, LatentInput::Device(lat_a, lat_se), luts, expert, None, route.as_ref());
            let epr = ep.as_ref().expect("GPU backend: the layer step's experts were declined after the attention ran");
            let (evals, ebases) = Self::experts_output(epr);
            keep(self.dev.k14m(wts, evals, ebases, top_k, lat, false, blocks(lat), anz, apart, acc, agg, ob(30), ob(39)));
            let agg_base = ob(30) + 32;
            let (upin, upbase) = match lnorm_b {
                Some(lb) => {
                    keep(self.dev.knm(agg, Some(agg_base), 0, lat, lb, lnorm.as_ref().map_or(0, |w| w.e_rows[0]), unit_b, gsc, blocks(lat), k17s, npart, npart2, aggn, ob(40), ob(48), &lnorm_name, "rms_out_moe_latent"));
                    (aggn, og_scalar)
                }
                None => (agg, agg_base),
            };
            self.k1_sharded(&names_m[2], &up, upin, ud);
            keep(self.dev.k2m_rows(ud, up_e, upbase, ug, hid, gh, &parts, comb, &upobs));
            // 8. The shared expert on the normed vector, its output beside the routed one; the combination; the residual.
            let sw: [&Int16Tensor; 3] = [&sh[0], &sh[1], &sh[2]];
            let sn: [&str; 3] = [&sh_names[0], &sh_names[1], &sh_names[2]];
            dp = self.dense_launch(sn, sw, DenseInput::Device(x2n, RMS_OUT_GRID, hid), Some((comb + (4 * hid) as Buf, comb_bases + 4)), luts);
            assert!(dp.is_some(), "GPU backend: the layer step's shared expert was declined after the attention ran");
            keep(self.dev.k14m(unit_w, comb, comb_bases, 2, hid, true, gh, anz, apart, acc, m, ob(55), ob(64)));
            keep(self.dev.k12(mid_row, at(3), m, ob(55) + 32, hid, false, gh as u32, k12b, ob(68)));
            self.dev.sync();
        }
        let _t = span("gpu.read");
        let rd = self.tx_read(at(2), lay.end - lay.off[2]);
        let mid: Vec<i64> = vec_of(&self.tx_read(mid_row, 8 * hid));
        let p_out: Vec<i64> = vec_of(&rd[lay.off[3] - lay.off[2]..lay.off[3] - lay.off[2] + 8 * hid]);
        let katt_sites = match kp.take() {
            Some(k) => self.kda_attention_finish(k).1,
            None => Sites::new(),
        };
        let exp_sites = self.experts_finish_sites(ep.expect("launched"));
        let (_, dense_sites) = self.dense_finish(dp.expect("launched"));
        let mut sites = Sites::new();
        for x in [katt_sites, exp_sites, dense_sites] {
            sites.merge(x);
        }
        if !host.is_empty() {
            // A host device: every kernel above returned the machine's own Sites.
            for x in host {
                sites.merge(x);
            }
        } else {
            sites.merge(layer_obs_sites(&rd, whole, nb, gh, gl, latent_norm));
        }
        if whole {
            self.stats.layer_calls.set(self.stats.layer_calls.get() + 1);
        } else {
            self.stats.ffn_calls.set(self.stats.ffn_calls.get() + 1);
        }
        // What the rows hold now: the snapshots, and at a whole step's block start its input p, which the machine pushes
        // as the next snapshot (no kernel writes p's row there; elsewhere the first residual add writes mid over it).
        let rows_after = if whole && block_start { nb + 1 } else { nb };
        self.lres_rec.set(ResidualRec { pass, rows: rows_after, last_whole: whole.then_some(layer), out: at(3), buf: rows0, hid });
        Some((p_out, mid, sites))
    }

    #[allow(clippy::too_many_arguments)]
    fn kda_attention<'m>(
        &self,
        layer: usize,
        state: &mut KdaLayerState,
        xa: &Af1,
        t: &dyn Fn(&str) -> std::borrow::Cow<'m, Int16Tensor>,
        exp_a: &[i16],
        branch_a: bool,
        q_scale: i64,
        luts: &Luts,
    ) -> Option<(Af1, Sites)> {
        let pend = self.kda_attention_launch(layer, state, KattInput::Host(xa), xa.vals.len(), t, exp_a, branch_a, q_scale, luts)?;
        {
            let _t = span("gpu.kernel");
            self.dev.sync();
        }
        Some(self.kda_attention_finish(pend))
    }
}

#[cfg(test)]
mod fp64_tile_tests {
    use super::fp64_tiles;

    /// The tiles stay within the caps, cover the product, and are the whole product where it fits: the fixture's head at
    /// 2,048 tokens (163,840 rows) runs in two token tiles; K3.1's head (7,168 columns) in row
    /// tiles of 27,901 rows.
    #[test]
    fn the_fp64_tiles_fit_the_caps_and_cover_the_product() {
        for &(t, rows, cols) in &[(2048usize, 163_840usize, 1024usize), (2048, 163_840, 7168), (512, 12_288, 7168), (1, 3, 5), (4096, 1, 1)] {
            let (tt, rt) = fp64_tiles(t, rows, cols).expect("a tile");
            assert!(tt >= 1 && rt >= 1 && tt <= t && rt <= rows, "{t}x{rows}x{cols}: ({tt}, {rt})");
            assert!((rt * cols * 8) as u64 <= 1_600_000_000 && (tt * cols * 8) as u64 <= 1_600_000_000 && (tt * rt * 8) as u64 <= 2_000_000_000, "{t}x{rows}x{cols}: ({tt}, {rt}) past a cap");
        }
        assert_eq!(fp64_tiles(2048, 163_840, 1024), Some((1525, 163_840)), "the fixture's head (1,024 wide): two token tiles");
        assert_eq!(fp64_tiles(2048, 163_840, 7168), Some((2048, 27_901)), "K3.1's head: row tiles");
        assert_eq!(fp64_tiles(512, 12_288, 7168), Some((512, 12_288)), "a dense layer's product fits whole");
        assert_eq!(fp64_tiles(0, 3, 5), None);
        assert_eq!(fp64_tiles(3, 3, 300_000_000), None, "a row too wide for one tile");
    }
}

#[cfg(test)]
mod dense_batch_tests {
    use super::dense_batch;

    /// The boundaries, measured on an H100 NVL: one activation K1; 2–63 K1M (in launches of at most 16); 64 and up
    /// K1C, at most 128 a call.
    #[test]
    fn the_dense_batch_policy_is_the_measured_crossover() {
        use super::Dense;
        assert_eq!(dense_batch(0), None);
        assert_eq!(dense_batch(1), None);
        for t in [2usize, 8, 15, 16, 17, 33, 48, 63] {
            assert_eq!(dense_batch(t), Some((Dense::K1M, 63)), "{t} activations");
        }
        for t in [64usize, 96, 128, 2048] {
            assert_eq!(dense_batch(t), Some((Dense::K1C, 128)), "{t} activations");
        }
    }

    /// K1M's launches cover every activation once, in order, each at most 16; only the last may be shorter, and a
    /// piece of one activation (K1's) only as the last.
    #[test]
    fn k1m_pieces_cover_every_activation_once() {
        use super::{k1m_pieces, K1M_MAX};
        assert_eq!(k1m_pieces(17).collect::<Vec<_>>(), vec![(0, 16), (16, 1)]);
        assert_eq!(k1m_pieces(33).collect::<Vec<_>>(), vec![(0, 16), (16, 16), (32, 1)]);
        assert_eq!(k1m_pieces(63).collect::<Vec<_>>(), vec![(0, 16), (16, 16), (32, 16), (48, 15)]);
        for t in 2..=63usize {
            let p: Vec<(usize, usize)> = k1m_pieces(t).collect();
            let mut next = 0;
            for (i, &(b, n)) in p.iter().enumerate() {
                assert_eq!(b, next, "{t}: piece {i} starts at {b}, not {next}");
                assert!(n >= 1 && n <= K1M_MAX, "{t}: piece {i} has {n}");
                assert!(n == K1M_MAX || i + 1 == p.len(), "{t}: a short piece {i} before the last");
                next = b + n;
            }
            assert_eq!(next, t, "{t}: the pieces end at {next}");
        }
    }
}

#[cfg(test)]
mod release_tests {
    use super::{FreeOnDrop, GpuBackend, HostDevice, Scratch};
    use kanonic_machine::lut::Luts;
    use kanonic_machine::model::MatmulBackend;

    /// **The four tables are ONE group.** A one-shot write failure at the 2nd, 3rd or 4th table frees
    /// the tables before it; after `release_all` the device holds zero. A per-buffer owner would leave 131,072 /
    /// 262,144 / 393,216 bytes live (the earlier successful uploads would have no owner until the whole array was cached).
    #[test]
    fn a_multi_buffer_upload_that_fails_leaves_no_live_bytes() {
        let luts = Luts::from_spec();
        for fail in [4u64, 6, 8] {
            let dev = HostDevice::default();
            let (mem, calls, once) = (dev.memory(), dev.calls(), dev.get_one_shot_fault_slot());
            let b = GpuBackend::new(dev);
            let before = calls.get();
            once.set(Some(before + fail));
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = b.tables4(&luts);
            }));
            assert!(r.is_err(), "the {fail}th memory call fails: the table write");
            b.release_all();
            assert_eq!(mem.live.get(), 0, "the failed {fail}th table write leaves no live bytes");
        }
    }

    /// **A first-write failure on a KDA recurrence leaves no live bytes.** The fresh buffer is in the
    /// group from the alloc; the write fails; the group frees it; `kda_state` holds no entry and the state is not
    /// published; the release returns to zero.
    #[test]
    fn a_first_write_failure_on_a_kda_recurrence_leaves_no_live_bytes() {
        let dev = HostDevice::default();
        let (mem, calls, once) = (dev.memory(), dev.calls(), dev.get_one_shot_fault_slot());
        let b = GpuBackend::new(dev);
        let mut state = kanonic_machine::state::KdaLayerState::new(1, 2);
        let (alpha, beta) = (vec![16384u16; 2], vec![16384u16; 1]);
        let (k, q) = (vec![0i16; 2], vec![0i16; 2]);
        let v = vec![0i32; 2];
        let before = calls.get();
        once.set(Some(before + 2)); // the state's write (the fresh alloc is call 1)
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = b.kda_heads(0, &mut state, &alpha, &beta, &k, &q, &v);
        }));
        assert!(r.is_err(), "the seeded write fault unwinds");
        b.release_all();
        assert_eq!(mem.live.get(), 0, "the recurrence's fresh buffer is freed by its owner");
    }

    /// **Each successful transfer is counted once in the shared upload path.** Four fresh tables
    /// add 524,288 bytes; a cache hit adds 0; a failure on the second table's write counts the first successful 131,072
    /// even though the group frees it.
    #[test]
    fn the_table_upload_counts_each_successful_transfer_once() {
        let luts = Luts::from_spec();
        let b = GpuBackend::new(HostDevice::default());
        let stats = b.stats();
        let _ = b.tables4(&luts);
        assert_eq!(stats.bytes_uploaded.get(), 4 * 131_072, "four fresh tables");
        let _ = b.tables4(&luts);
        assert_eq!(stats.bytes_uploaded.get(), 4 * 131_072, "a cache hit adds 0");
        let dev = HostDevice::default();
        let (calls, once) = (dev.calls(), dev.get_one_shot_fault_slot());
        let b2 = GpuBackend::new(dev);
        let st2 = b2.stats();
        let before = calls.get();
        once.set(Some(before + 4)); // the second table's write
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = b2.tables4(&luts);
        }));
        assert_eq!(st2.bytes_uploaded.get(), 131_072, "the first transfer counted, the failed one not");
        // One expert miss: exactly its codes plus its scales (32 doubled bytes + one i16 scale for a 1x32 tensor).
        let dev = HostDevice::default();
        let be = GpuBackend::new(dev);
        let st3 = be.stats();
        let w = kanonic_load::weights::Mxfp4Tensor::from_doubled(vec![1, 32], 1, 32, vec![0i8; 32], vec![0i16; 1]);
        let before = st3.bytes_uploaded.get();
        let _ = be.resident_mxfp4("model.layers.0.experts.0.weight", &w);
        assert_eq!(st3.bytes_uploaded.get() - before, 34, "one expert miss: 32 code bytes + 2 scale bytes");
    }

    /// **The same at the OTHER recurrence caller:** `kda_attention_launch` uploads its state through the same
    /// owner-guarded path. The fresh four-i32 buffer is in the group, the write fails, the group frees it, the state is
    /// not published, and the same backend permits a clean retry and a release back to zero.
    #[test]
    fn a_first_write_failure_on_the_launch_recurrence_leaves_no_live_bytes() {
        use kanonic_load::weights::Int16Tensor;
        use kanonic_machine::ops::Af1;
        use kanonic_machine::state::KdaLayerState;
        let t = |rows: usize, cols: usize| Int16Tensor { shape: vec![rows, cols], rows, cols, q: vec![1i16; rows * cols], e_rows: vec![0i32; rows], per_tensor: false };
        let luts = Luts::from_spec();
        let fetch = |name: &str| -> std::borrow::Cow<'static, Int16Tensor> {
            let last = name.rsplit('.').next().expect("a name");
            let field = if last == "weight" { name.split('.').rev().nth(1).expect("a weight name") } else { last };
            let w = match field {
                "q_proj" | "k_proj" | "v_proj" => t(2, 2),
                "f_a_proj" => t(2, 2),
                "f_b_proj" => t(2, 2),
                "b_proj" => t(1, 2),
                "g_proj" | "o_proj" => t(2, 2),
                "q_conv1d" | "k_conv1d" | "v_conv1d" => t(1, 8),
                "dt_bias" => t(1, 2),
                "o_norm" => t(1, 2),
                _ => panic!("the test's fetcher was asked for `{name}`"),
            };
            std::borrow::Cow::Owned(w)
        };
        let dev = HostDevice::default();
        let (mem, calls, once) = (dev.memory(), dev.calls(), dev.get_one_shot_fault_slot());
        let b = GpuBackend::new(dev);
        // The input norm's output, on its fixed grid (the attention asserts it).
        let x = Af1 { vals: vec![16i32, 16], e: kanonic_machine::ops::RMS_OUT_GRID };
        let exp_a = [0i16];
        let mut state = KdaLayerState::new(1, 2);
        let before = calls.get();
        // 8 resident row exponents (2 calls each: the matrices' values go through k1_sharded at the products, after the
        // state), 3 taps, dt_bias, exp_a, o_norm, four tables (8): 32; then the state's alloc is 33 and its write 34. The
        // write is the only 16-byte one (the state has four i32).
        once.set(Some(before + 34));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = b.kda_attention_launch(0, &mut state, super::KattInput::Host(&x), 2, &fetch, &exp_a, false, 1, &luts);
        }));
        assert!(r.is_err(), "the seeded state write fails");
        assert!(!state.on_device(), "the recurrence was not published");
        // The same backend retries: the residents/tables are cached, the state is uploaded whole.
        let mut retry = KdaLayerState::new(1, 2);
        let started = b.kda_attention_launch(0, &mut retry, super::KattInput::Host(&x), 2, &fetch, &exp_a, false, 1, &luts);
        assert!(started.is_some(), "a clean retry after the failed write");
        assert!(retry.on_device(), "the retry published its state");
        b.release_all();
        assert_eq!(mem.live.get(), 0, "the failed launch leaves no live bytes after release");
    }

    /// **A failed same-capacity overwrite never leaves the OLD state answerable.** A is uploaded, B
    /// (the same size) starts overwriting the same keys and fails its second row write: the map entry is already invalid
    /// (tag 0), so releasing is safe and a request for A on the SAME backend (no release) uploads A whole and answers
    /// with A's scores, never B's prefix. An append interrupted mid-row and a capacity increase recover the same way.
    #[test]
    fn a_failed_mirror_overwrite_never_answers_for_the_old_dsa_state() {
        use kanonic_machine::model::DsaArgs;
        use kanonic_machine::state::MlaLayerState;
        let (q, w) = ([128i32], [1i32 << 14]);
        fn args<'a>(ms: &'a mut MlaLayerState, q: &'a [i32], w: &'a [i32]) -> DsaArgs<'a> {
            DsaArgs { layer: 0, ms, q, w, heads: 1, d: 1 }
        }
        let state = |keys: &[i32]| {
            let mut ms = MlaLayerState::default();
            ms.idx_k = keys.iter().map(|&k| vec![k]).collect();
            ms
        };

        let dev = HostDevice::default();
        let (mem, calls, once) = (dev.memory(), dev.calls(), dev.get_one_shot_fault_slot());
        let b = GpuBackend::new(dev).with_mla_min_capacity(1);
        let mut a = state(&[1, 2]);
        let a_first = b.dsa_scores(args(&mut a, &q, &w)).expect("a clean call returns the backend's scores");
        // B, the same size: row 0 lands, row 1 fails.
        let mut bx = state(&[9, 9]);
        let before = calls.get();
        once.set(Some(before + 2));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = b.dsa_scores(args(&mut bx, &q, &w));
        }));
        assert!(r.is_err(), "the seeded second row write fails");
        let a_again = b.dsa_scores(args(&mut a, &q, &w)).expect("after the failed overwrite A is uploaded whole");
        assert_eq!(a_again, a_first, "A's scores are A's keys [1, 2], never B's prefix");
        // An append interrupted mid-row, on the SAME map entry: A gains a row; the write of that row fails; the retry
        // rewrites the uncommitted suffix.
        a.idx_k.push(vec![3]);
        let before = calls.get();
        once.set(Some(before + 1));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = b.dsa_scores(args(&mut a, &q, &w));
        }));
        assert!(r.is_err(), "the seeded append write fails");
        let appended = b.dsa_scores(args(&mut a, &q, &w)).expect("the retry rewrites the suffix");
        let mut ctl_ms = state(&[1, 2, 3]);
        let ctl_dev = HostDevice::default();
        let ctl_b = GpuBackend::new(ctl_dev).with_mla_min_capacity(1);
        assert_eq!(appended, ctl_b.dsa_scores(args(&mut ctl_ms, &q, &w)).expect("the fresh control"), "A's appended scores");
        // A capacity increase: A grows past the mirror's capacity; the second write fails; the retry allocates afresh.
        a.idx_k.push(vec![4]);
        let before = calls.get();
        once.set(Some(before + 4));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = b.dsa_scores(args(&mut a, &q, &w));
        }));
        assert!(r.is_err(), "the seeded grow write fails");
        let grown = b.dsa_scores(args(&mut a, &q, &w)).expect("the retry grows and uploads whole");
        let mut ctl_ms = state(&[1, 2, 3, 4]);
        let ctl_b = GpuBackend::new(HostDevice::default()).with_mla_min_capacity(1);
        assert_eq!(grown, ctl_b.dsa_scores(args(&mut ctl_ms, &q, &w)).expect("the fresh control"), "A's grown scores");
        b.release_all();
        assert_eq!(mem.live.get(), 0, "the failed mirrors leave no live bytes after release");
    }

    /// **The same for MLA:** the same transitions over the three buffers. A's `k_pass`/`k_rot`/`v` are 1, 2, 3;
    /// B's same-size overwrite fails after its FIRST buffer (the map entry is tag 0), so a request for A on the same
    /// backend uploads all three again and reproduces A's attention. An append interrupted mid-row and a capacity
    /// increase recover the same way.
    #[test]
    fn a_failed_mirror_overwrite_never_answers_for_the_old_mla_state() {
        use kanonic_machine::lut::Luts;
        use kanonic_machine::model::MlaAttnArgs;
        use kanonic_machine::state::MlaLayerState;
        let luts = Luts::from_spec();
        let (q, gate, att) = ([4096i32, 4096i32], [16_384u16], [0usize, 1usize]);
        let dims = (1usize, 1usize, 1usize, 1usize);
        fn args<'a>(ms: &'a mut MlaLayerState, q: &'a [i32], att: &'a [usize], gate: &'a [u16], dims: (usize, usize, usize, usize), scale: i64, luts: &'a Luts) -> MlaAttnArgs<'a> {
            MlaAttnArgs { layer: 0, ms, q, q_e: 0, att, gate, dims, scale, luts }
        }
        let state = |kp: &[i32], kr: &[i32], v: &[i32]| {
            let mut ms = MlaLayerState::default();
            ms.k_pass = kp.iter().map(|&x| vec![x]).collect();
            ms.k_rot = kr.iter().map(|&x| vec![x]).collect();
            ms.v = v.iter().map(|&x| vec![x]).collect();
            ms
        };

        let dev = HostDevice::default();
        let (mem, calls, once) = (dev.memory(), dev.calls(), dev.get_one_shot_fault_slot());
        let b = GpuBackend::new(dev).with_mla_min_capacity(1);
        let mut a = state(&[4096, 0], &[0, 0], &[3000, 1000]);
        let a_first = b.mla_attention(args(&mut a, &q, &att, &gate, dims, 1, &luts)).expect("a clean call returns the backend's output");
        // B, the same size and a different k_pass at row 0: k_pass lands, k_rot fails; v is never written. The output
        // must read A's two attention positions, so the logits matter (a one-position set would not).
        let mut bx = state(&[0, 0], &[0, 0], &[1, 1]);
        let before = calls.get();
        once.set(Some(before + 2));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = b.mla_attention(args(&mut bx, &q, &att, &gate, dims, 1, &luts));
        }));
        assert!(r.is_err(), "the seeded second buffer write fails");
        let a_again = b.mla_attention(args(&mut a, &q, &att, &gate, dims, 1, &luts)).expect("after the failed overwrite A is uploaded whole");
        assert_eq!(a_again, a_first, "A's attention reads A's k_pass/k_rot/v, never B's k_pass");
        // An append interrupted mid-row (the appended row's k_rot write).
        a.k_pass.push(vec![2048]);
        a.k_rot.push(vec![0]);
        a.v.push(vec![2000]);
        let before = calls.get();
        once.set(Some(before + 2));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = b.mla_attention(args(&mut a, &q, &att, &gate, dims, 1, &luts));
        }));
        assert!(r.is_err(), "the seeded append write fails");
        let appended = b.mla_attention(args(&mut a, &q, &att, &gate, dims, 1, &luts)).expect("the retry rewrites the suffix");
        let mut ctl = state(&[4096, 0], &[0, 0], &[3000, 1000]);
        ctl.k_pass.push(vec![2048]);
        ctl.k_rot.push(vec![0]);
        ctl.v.push(vec![2000]);
        let ctl_b = GpuBackend::new(HostDevice::default()).with_mla_min_capacity(1);
        assert_eq!(appended, ctl_b.mla_attention(args(&mut ctl, &q, &att, &gate, dims, 1, &luts)).expect("the fresh control"), "A's appended attention");
        // A capacity increase: n = 3 -> 5 rows across the mirror's capacity of 4 (min 1: 2n at n = 2).
        for (kp, v) in [(1024, 1500), (512, 500)] {
            a.k_pass.push(vec![kp]);
            a.k_rot.push(vec![0]);
            a.v.push(vec![v]);
        }
        let before = calls.get();
        once.set(Some(before + 8)); // three old frees, three allocs, then the second write
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = b.mla_attention(args(&mut a, &q, &att, &gate, dims, 1, &luts));
        }));
        assert!(r.is_err(), "the seeded grow write fails");
        let grown = b.mla_attention(args(&mut a, &q, &att, &gate, dims, 1, &luts)).expect("the retry grows and uploads whole");
        let mut ctl = state(&[4096, 0], &[0, 0], &[3000, 1000]);
        for (kp, kr, v) in [(2048, 0, 2000), (1024, 0, 1500), (512, 0, 500)] {
            ctl.k_pass.push(vec![kp]);
            ctl.k_rot.push(vec![kr]);
            ctl.v.push(vec![v]);
        }
        let ctl_b = GpuBackend::new(HostDevice::default()).with_mla_min_capacity(1);
        assert_eq!(grown, ctl_b.mla_attention(args(&mut ctl, &q, &att, &gate, dims, 1, &luts)).expect("the fresh control"), "A's grown attention");
        b.release_all();
        assert_eq!(mem.live.get(), 0, "the failed mirrors leave no live bytes after release");
    }

    /// **Scratch growth:** the old buffer's free failing on a grow retires the backend before the
    /// failure is surfaced, so a later release refuses rather than leaving the device possibly holding the buffer.
    #[test]
    fn a_failed_scratch_growth_free_retires_the_backend() {
        let dev = HostDevice::default();
        let (calls, once) = (dev.calls(), dev.get_one_shot_fault_slot());
        let b = GpuBackend::new(dev);
        let mut s = Scratch { buf: None };
        let _ = s.get(&b.dev, &b.retired, 8);
        let before = calls.get();
        once.set(Some(before + 1)); // the grow's free of the 8-byte buffer
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = s.get(&b.dev, &b.retired, 16);
        }));
        assert!(r.is_err(), "the grow's free failure is surfaced");
        assert!(b.is_retired(), "the backend retires on the uncertain free");
        let r2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| b.release_all()));
        assert!(r2.is_err(), "a retired backend refuses the next release");
    }

    /// **A free that fails on NORMAL return retires the backend and is surfaced.** Two buffers held by
    /// one guard, a one-shot at the first free: the guard's drop retires the backend, the panic is resumed, and a later
    /// `release_all` refuses by name. A guard that swallowed the failure would let `release_all` leave the bytes live
    /// with the backend active.
    #[test]
    fn a_free_that_fails_on_normal_return_retires_the_backend() {
        let dev = HostDevice::default();
        let (calls, once) = (dev.calls(), dev.get_one_shot_fault_slot());
        let b = GpuBackend::new(dev);
        let before = calls.get();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut g = FreeOnDrop::new(&b);
            g.alloc(8);
            g.alloc(8);
            // The guard drops after this: call before+3 is its first free.
            once.set(Some(before + 3));
        }));
        assert!(r.is_err(), "the guard's normal-return free failure is surfaced");
        assert!(b.is_retired(), "the backend is retired");
        let r2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| b.release_all()));
        assert!(r2.is_err(), "a retired backend refuses the next release");
    }
}


#[cfg(test)]
mod upload_tests {
    use super::{Device, GpuBackend, HostDevice, DP4A_MAX_BLOCKS};
    use kanonic_load::weights::Mxfp4Tensor;

    /// **A PACKED expert is resident packed, its own bytes, up to K3PDA's width; one block wider has no card route**
    /// (K3A is qualified on no record that wide). Both edges: 256 blocks resident packed with the tensor's bytes, 257
    /// refused by name. An upload is counted
    /// once the cache holds it: one at 256 blocks, none for a cache hit, none for the refused width.
    #[test]
    fn a_packed_expert_is_resident_packed_up_to_k3pdas_width_and_refused_past_it() {
        let make = |blocks: usize| {
            let (rows, cols) = (2, 32 * blocks);
            let bytes: Vec<u8> = (0..rows * cols / 2).map(|i| (i * 37 % 256) as u8).collect();
            (Mxfp4Tensor::from_packed(vec![rows, cols], rows, cols, bytes.clone(), vec![-3i16; rows * blocks]), bytes)
        };
        let name = "model.layers.1.block_sparse_moe.experts.0.w1.weight";
        let (w, bytes) = make(DP4A_MAX_BLOCKS);
        let b = GpuBackend::new(HostDevice::default());
        let (codes, _, packed) = b.resident_mxfp4(name, &w);
        assert!(packed, "{DP4A_MAX_BLOCKS} blocks: resident packed");
        assert_eq!(b.dev.read(codes, bytes.len()), bytes, "{DP4A_MAX_BLOCKS} blocks: the resident bytes are the tensor's own");
        assert_eq!(b.stats.tensors_uploaded.get(), 1, "{DP4A_MAX_BLOCKS} blocks: one upload counted");
        let _ = b.resident_mxfp4(name, &w);
        assert_eq!(b.stats.tensors_uploaded.get(), 1, "{DP4A_MAX_BLOCKS} blocks: a cache hit counts no upload");
        b.release_all();
        let (wide, _) = make(DP4A_MAX_BLOCKS + 1);
        let b = GpuBackend::new(HostDevice::default());
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| b.resident_mxfp4(name, &wide)));
        let msg = refused.expect_err("257 blocks: refused").downcast::<String>().map(|s| *s).unwrap_or_default();
        assert!(msg.contains("has no card route") && msg.contains(name), "257 blocks: refused by name, not elsewhere: {msg}");
        assert_eq!(b.stats.tensors_uploaded.get(), 0, "257 blocks: the refused width counts no upload");
    }
}

#[cfg(test)]
mod card_align_tests {
    use super::{exp_lay, ExpPending, GpuBackend, HostDevice, Sites};

    /// **A sharded routed chain's other cards' alignment words reach the Sites** (max of the spreads, sum of the hits),
    /// as one card's atomics would fold them. The fixture never makes a card's words exceed the home card's (the
    /// sharded runs equal the CPU with or without the fold), so the fold is checked here on words that do: a block whose
    /// own words are zero, and two cards with spreads 7 and 2 and hits 3 and 5.
    #[test]
    fn the_cards_alignment_words_are_folded_into_the_sites() {
        let b = GpuBackend::new(HostDevice::default());
        let (cols, e, rows2) = (64usize, 2usize, 2 * 32usize);
        let lay = exp_lay(cols, e, rows2);
        let r = vec![0u8; lay.off[11] - lay.off[2]];
        let pend = ExpPending {
            blk: 0,
            lay,
            e,
            n2: 32,
            rows2,
            host_sites: Some(Sites::new()),
            host_sites2: Some(Sites::new()),
            card_align: vec![(7, 3), (2, 5)],
        };
        let s = b.experts_decode_sites(&r, pend);
        assert_eq!((s.max_align_spread, s.align_clamp_hits), (7, 8), "the cards' words folded: the max spread, the hits summed");
    }
}
