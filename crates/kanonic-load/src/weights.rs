//! §3 weight domain: checkpoint bytes -> integer operands.
//!
//! - §3.2: every non-expert tensor maps to int16 on a power-of-two grid:
//!   per OUTPUT ROW for 2-D matmul tensors, per TENSOR for 1-D tensors (and
//!   conv taps `[D, 1, W]`). `e_row = max_j ceil_log2|w_j| - 14`, values
//!   `sat16(RNE(w_j / 2^e_row))`, all computed exactly on bf16 dyadics.
//!   Zero rows: `e_row = -40`.
//! - §3.3: routed-expert tensors (`block_sparse_moe.experts.`) stored in
//!   float are fake-quantized to MXFP4 (E2M1 levels, 32-blocks along the
//!   input dim, E8M0 scale `2^ceil(log2(amax/6))` (spec §3.3: the ceil rule, so the block max never saturates).
//!   Everything exact-integer on the dyadics.
//! - `A_log` normalized to `[num_heads]` (verified-zero padding dropped),
//!   plus a precomputed per-head `exp(A_log[h])` table in Q4.11 (computed via
//!   f64 `exp` — flagged, see loader report / spec open items).
//! - AttnRes pairs: `norm.weight ⊙ proj.weight` combined exactly in dyadic
//!   arithmetic, then mapped per-tensor by §3.2 (§6 `mix`).

use std::cmp::Ordering;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::Arc;
use std::path::Path;

use crate::bf16::{
    bf16_to_dyadic, ceil_log2_abs, cmp_sig_pow2_vs_int, rne_div_pow2, sat16, Dyadic,
};
use crate::config::K3Config;
use crate::safetensors_io::{Dtype, SafeTensorsFile};

/// e_row for an all-zero row (§3.2).
pub const ZERO_ROW_EXP: i32 = -40;
/// scale_exp for an all-zero MXFP4 block (§3.3 / ue8m0 byte 0).
pub const ZERO_BLOCK_SCALE_EXP: i16 = -127;
/// MXFP4 block size along the input dimension.
pub const MXFP4_BLOCK: usize = 32;

/// **The weight exponent bound** (spec §11): every exponent a mapping of §3 yields for a checkpoint (a row's, §3.2; a
/// block's, §3.3) lies in `[WEIGHT_EXP_MIN, WEIGHT_EXP_MAX]`, or the checkpoint is refused. The range is the measured
/// one of the published K3.1 Pro checkpoint (`docs/limits.md`) with at least 16 binades of margin on each side. It is
/// ONE rule where operands are built ([`load_weights_from`], and a packed expert's first decode): the machine's
/// arithmetic is specified for checkpoints inside it, and no site is made total over the BF16 exponent range instead.
pub const WEIGHT_EXP_MIN: i32 = -56;
pub const WEIGHT_EXP_MAX: i32 = 16;
// An all-zero row's exponent lies inside the bound, so a row needs no exemption.
const _: () = assert!(WEIGHT_EXP_MIN <= ZERO_ROW_EXP && ZERO_ROW_EXP <= WEIGHT_EXP_MAX);

fn weight_exponent_refusal(name: &str, what: &str, i: usize, e: i32) -> String {
    format!("`{name}`: {what} {i} has exponent {e}, outside [{WEIGHT_EXP_MIN}, {WEIGHT_EXP_MAX}] (spec §11: the weight exponent bound)")
}

/// [`WEIGHT_EXP_MIN`]..=[`WEIGHT_EXP_MAX`] on the row exponents of one §3.2 operand.
pub(crate) fn check_row_exponents(name: &str, e_rows: &[i32]) -> crate::Result<()> {
    match e_rows.iter().position(|e| !(WEIGHT_EXP_MIN..=WEIGHT_EXP_MAX).contains(e)) {
        Some(r) => Err(weight_exponent_refusal(name, "row", r, e_rows[r])),
        None => Ok(()),
    }
}

/// [`WEIGHT_EXP_MIN`]..=[`WEIGHT_EXP_MAX`] on the block exponents of one §3.3 operand. An all-zero block (the exponent
/// [`ZERO_BLOCK_SCALE_EXP`] AND every code 0) has no magnitude and is admitted; its codes are read only then.
pub(crate) fn check_block_exponents(name: &str, t: &Mxfp4Tensor) -> crate::Result<()> {
    for (b, &e) in t.scale_exps.iter().enumerate() {
        if (WEIGHT_EXP_MIN..=WEIGHT_EXP_MAX).contains(&i32::from(e)) {
            continue;
        }
        if e != ZERO_BLOCK_SCALE_EXP || t.code_range(b * MXFP4_BLOCK, (b + 1) * MXFP4_BLOCK).iter().any(|&c| c != 0) {
            return Err(weight_exponent_refusal(name, "block", b, i32::from(e)));
        }
    }
    Ok(())
}

/// One §3.2-mapped tensor: int16 significands + one i32 grid exponent per row
/// (`rows == 1` and `per_tensor == true` for 1-D / conv-tap tensors).
#[derive(Clone, Debug)]
pub struct Int16Tensor {
    /// Original checkpoint shape.
    pub shape: Vec<usize>,
    pub rows: usize,
    pub cols: usize,
    /// Row-major, `rows * cols` entries.
    pub q: Vec<i16>,
    /// One grid exponent per row; value_j = q[r*cols+j] * 2^e_rows[r].
    pub e_rows: Vec<i32>,
    pub per_tensor: bool,
}

/// One §3.3 MXFP4 routed-expert tensor: doubled E2M1 integers (in
/// {0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}) plus one scale exponent per 32-block.
/// value_j = doubled[j] * 2^(scale_exps[b] - 1) for j in block b.
///
/// The codes are held in one of two forms ([`Mxfp4Codes`]) and read through the accessors, so no reader depends on
/// which: a routed expert decoded from the checkpoint keeps the bytes it shipped in (half the memory, and no unpack),
/// the fixture's fake-quantized tensors and a seeded copy hold one doubled value per byte.
#[derive(Clone, Debug)]
pub struct Mxfp4Tensor {
    pub shape: Vec<usize>,
    pub rows: usize,
    pub cols: usize,
    codes: Mxfp4Codes,
    /// Row-major over blocks, `rows * cols / 32` entries.
    pub scale_exps: Vec<i16>,
}

/// The forms of an [`Mxfp4Tensor`]'s codes, all row-major over `rows * cols` values.
#[derive(Clone, Debug)]
pub enum Mxfp4Codes {
    /// One doubled E2M1 value per byte.
    Doubled(Vec<i8>),
    /// Two codes per byte, as the checkpoint ships them (§3.1): the low nibble is the even column, bit 3 the sign.
    Packed(Vec<u8>),
    /// The same two-codes-per-byte form, read in place from a mapping of the shard: no copy.
    Mapped(MappedBytes),
}

/// A byte range of a mapped file, kept alive by its mapping.
#[derive(Clone, Debug)]
pub struct MappedBytes {
    map: Arc<crate::mmap::Mmap>,
    range: std::ops::Range<usize>,
}

impl MappedBytes {
    /// `range` of `map`, refused if it runs past the mapping.
    pub fn new(map: Arc<crate::mmap::Mmap>, range: std::ops::Range<usize>) -> crate::Result<MappedBytes> {
        if range.start > range.end || range.end > map.len() {
            return Err(format!("mapped range {range:?} is outside the {}-byte mapping", map.len()));
        }
        Ok(MappedBytes { map, range })
    }

    pub fn bytes(&self) -> &[u8] {
        &self.map.bytes()[self.range.clone()]
    }
}

/// The two doubled values one packed byte holds, `[even column, odd column]`, for every byte value. Built from
/// [`PACKED_LEVELS`] by the same rule as [`mxfp4_unpack`]'s loop, which stays the independent decoder the conformance
/// vectors and the packed-versus-doubled test check this table against.
pub const MXFP4_PACKED_PAIRS: [[i8; 2]; 256] = {
    let mut out = [[0i8; 2]; 256];
    let mut b = 0usize;
    while b < 256 {
        let nibs = [(b & 0x0F) as u8, (b >> 4) as u8];
        let mut k = 0;
        while k < 2 {
            let mag = PACKED_LEVELS[(nibs[k] & 7) as usize];
            out[b][k] = if nibs[k] & 8 != 0 { -mag } else { mag };
            k += 1;
        }
        b += 1;
    }
    out
};

impl Mxfp4Tensor {
    /// A tensor holding one doubled value per byte.
    pub fn from_doubled(shape: Vec<usize>, rows: usize, cols: usize, doubled: Vec<i8>, scale_exps: Vec<i16>) -> Self {
        assert_eq!(doubled.len(), rows * cols, "Mxfp4Tensor: {} doubled values for {rows}x{cols}", doubled.len());
        Mxfp4Tensor { shape, rows, cols, codes: Mxfp4Codes::Doubled(doubled), scale_exps }
    }

    /// A tensor reading the checkpoint's packed bytes in place from a mapping of the shard.
    pub fn from_mapped(shape: Vec<usize>, rows: usize, cols: usize, packed: MappedBytes, scale_exps: Vec<i16>) -> Self {
        assert!(cols % 2 == 0 && packed.bytes().len() * 2 == rows * cols, "Mxfp4Tensor: {} mapped bytes for {rows}x{cols}", packed.bytes().len());
        Mxfp4Tensor { shape, rows, cols, codes: Mxfp4Codes::Mapped(packed), scale_exps }
    }

    /// The two-codes-per-byte form, wherever it lives; `None` for a doubled tensor.
    pub fn packed(&self) -> Option<&[u8]> {
        match &self.codes {
            Mxfp4Codes::Doubled(_) => None,
            Mxfp4Codes::Packed(p) => Some(p),
            Mxfp4Codes::Mapped(m) => Some(m.bytes()),
        }
    }

    /// A tensor holding the checkpoint's packed bytes, two codes per byte.
    pub fn from_packed(shape: Vec<usize>, rows: usize, cols: usize, packed: Vec<u8>, scale_exps: Vec<i16>) -> Self {
        assert!(cols % 2 == 0 && packed.len() * 2 == rows * cols, "Mxfp4Tensor: {} packed bytes for {rows}x{cols}", packed.len());
        Mxfp4Tensor { shape, rows, cols, codes: Mxfp4Codes::Packed(packed), scale_exps }
    }

    /// The codes in the form this tensor holds them.
    pub fn codes(&self) -> &Mxfp4Codes {
        &self.codes
    }

    /// The doubled value at row-major index `i`.
    pub fn code(&self, i: usize) -> i8 {
        match &self.codes {
            Mxfp4Codes::Doubled(d) => d[i],
            _ => MXFP4_PACKED_PAIRS[self.packed().expect("a packed form")[i / 2] as usize][i % 2],
        }
    }

    /// The doubled values at row-major indices `lo..hi`.
    pub fn code_range(&self, lo: usize, hi: usize) -> std::borrow::Cow<'_, [i8]> {
        match &self.codes {
            Mxfp4Codes::Doubled(d) => std::borrow::Cow::Borrowed(&d[lo..hi]),
            _ => std::borrow::Cow::Owned((lo..hi).map(|i| self.code(i)).collect()),
        }
    }

    /// Every value, doubled.
    pub fn doubled(&self) -> std::borrow::Cow<'_, [i8]> {
        self.code_range(0, self.rows * self.cols)
    }

    /// The doubled store, for a seeded fault (a code plus a delta is a value no 4-bit code holds). A packed tensor is
    /// converted first.
    pub fn doubled_mut(&mut self) -> &mut Vec<i8> {
        if !matches!(self.codes, Mxfp4Codes::Doubled(_)) {
            self.codes = Mxfp4Codes::Doubled(self.doubled().into_owned());
        }
        match &mut self.codes {
            Mxfp4Codes::Doubled(d) => d,
            _ => unreachable!("converted above"),
        }
    }
}

#[derive(Clone, Debug)]
pub enum Operand {
    Int16(Int16Tensor),
    /// Behind an `Rc` so that a lazily decoded expert (`LazyExperts`) and an eagerly mapped one are handed out through
    /// one accessor (`Model::t4`) without copying a tensor per call.
    Mxfp4(Rc<Mxfp4Tensor>),
}

impl Operand {
}

/// Weight store keyed by canonical tensor name (`model.layers.N....`,
/// `lm_head.weight`; the checkpoint's `language_model.` prefix is stripped).
/// Synthetic entries:
/// - `<prefix>_res_combined` for each AttnRes pair (norm ⊙ proj, §3.2
///   per-tensor), e.g. `model.layers.2.self_attention_res_combined`,
///   `model.output_attn_res_combined`.
#[derive(Debug)]
pub struct WeightStore {
    pub tensors: BTreeMap<String, Operand>,
    /// Per 0-based KDA layer: the RAW bf16 words of `A_log[h]`, one per head (a padding tail checked zero and dropped).
    /// The model maps each through the spec's `L_alog` table (spec §3.4) and refuses a non-finite word.
    pub a_log_words: BTreeMap<usize, Vec<u16>>,
    /// Routed experts stored PACKED (K3.1's `weight_packed`/`weight_scale`, spec §3.3) are decoded on demand from
    /// here rather than held in `tensors`: one K3.1 MoE layer's experts are about 15 GB decoded, and a token touches 16
    /// of 896. `None` for checkpoints whose experts are stored dense (BF16/F32), which stay eager in `tensors`.
    pub lazy: Option<LazyExperts>,
    /// The embedding rows a partial load holds instead of the table ([`Globals::EmbedRows`]); `None` otherwise.
    pub embed_rows: Option<EmbedRows>,
}

impl WeightStore {
    /// An MXFP4 operand by canonical name: the eager map first, then the
    /// lazy source. `None` when neither has it.
    ///
    /// A lazy operand the store HAS but cannot read or decode (the referee's own files failing after the load) is the
    /// referee's failure, never the evidence's: it unwinds with [`crate::files::Unavailable`], so the referee could not
    /// rule. Read as `None`, it would become a string panic in the machine: a defect at the referee, where it could not
    /// rule.
    pub fn mxfp4(&self, name: &str) -> Option<Rc<Mxfp4Tensor>> {
        if let Some(Operand::Mxfp4(t)) = self.tensors.get(name) {
            return Some(Rc::clone(t));
        }
        match self.lazy.as_ref() {
            Some(l) if l.has(name) => match l.get(name) {
                Ok(t) => Some(t),
                Err(e) => std::panic::panic_any(crate::files::Unavailable(format!("the lazy expert `{name}`: {e}"))),
            },
            _ => None,
        }
    }

    /// Does an MXFP4 operand of this name exist, eagerly or lazily?
    pub fn has_mxfp4(&self, name: &str) -> bool {
        matches!(self.tensors.get(name), Some(Operand::Mxfp4(_)))
            || self.lazy.as_ref().is_some_and(|l| l.has(name))
    }
}

// ---------------------------------------------------------------------------
// §3.1 packed MXFP4 (the shipped K3 format) and its lazy source
// ---------------------------------------------------------------------------

/// Doubled E2M1 magnitude by 3-bit code (spec §3.3): nibble magnitudes
/// {0, ½, 1, 1½, 2, 3, 4, 6} doubled.
const PACKED_LEVELS: [i8; 8] = [0, 1, 2, 3, 4, 6, 8, 12];

/// Decode `weight_packed` (two nibbles per byte, low nibble = even column,
/// bit 3 = sign) and `weight_scale` (one E8M0 byte per 32-block, scale
/// exponent = byte − 127; byte 0 → [`ZERO_BLOCK_SCALE_EXP`]) into one doubled
/// value per byte (an `Mxfp4Tensor`'s `Doubled` form) and the scale exponents,
/// with `value = doubled · 2^(scale_exp − 1)`.
pub fn mxfp4_unpack(packed: &[u8], scales: &[u8], rows: usize, cols: usize) -> crate::Result<(Vec<i8>, Vec<i16>)> {
    let scale_exps = mxfp4_scale_exps(packed.len(), scales, rows, cols)?;
    // Row chunks in parallel (`crate::par`): each output byte depends on its own packed byte only.
    let half = cols / 2;
    let doubled: Vec<i8> = crate::par::par_chunks(rows, |rg| {
        let mut out = vec![0i8; rg.len() * cols];
        for (i, &byte) in packed[rg.start * half..rg.end * half].iter().enumerate() {
            let lo = byte & 0x0F;
            let hi = byte >> 4;
            for (k, nib) in [lo, hi].into_iter().enumerate() {
                let mag = PACKED_LEVELS[(nib & 7) as usize];
                out[2 * i + k] = if nib & 8 != 0 { -mag } else { mag };
            }
        }
        out
    })
    .concat();
    Ok((doubled, scale_exps))
}

/// The shape checks of a packed tensor and its scales, and the scale exponents (`byte − 127`): what
/// [`mxfp4_unpack`] and the packed decode share.
pub fn mxfp4_scale_exps(packed_len: usize, scales: &[u8], rows: usize, cols: usize) -> crate::Result<Vec<i16>> {
    if cols % MXFP4_BLOCK != 0 || cols % 2 != 0 {
        return Err(format!("mxfp4_unpack: cols {cols} not a multiple of {MXFP4_BLOCK}"));
    }
    if packed_len != rows * cols / 2 {
        return Err(format!("mxfp4_unpack: {packed_len} packed bytes for {rows}x{cols}"));
    }
    let nb = cols / MXFP4_BLOCK;
    if scales.len() != rows * nb {
        return Err(format!("mxfp4_unpack: {} scale bytes for {rows}x{nb} blocks", scales.len()));
    }
    Ok(scales.iter().map(|&b| b as i16 - 127).collect())
}

/// Where a packed expert lives: the shard file and the two raw tensor names.
#[derive(Clone, Debug)]
pub struct PackedExpertInfo {
    pub file: String,
    pub raw_packed: String,
    pub raw_scale: String,
    pub rows: usize,
    pub cols: usize,
}

/// The lazy expert source (decision L3): shard handles opened on first use,
/// the packed/scale locations per canonical operand name, an LRU of decoded
/// tensors, and a decode COUNTER — a cache that never evicts is a leak that
/// reads exactly like a cache, so eviction is asserted by count, not assumed.
pub struct LazyExperts {
    files: Arc<dyn crate::files::CheckpointFiles>,
    shards: RefCell<BTreeMap<String, SafeTensorsFile>>,
    infos: BTreeMap<String, PackedExpertInfo>,
    /// Most recently used LAST.
    cache: RefCell<Vec<(String, Rc<Mxfp4Tensor>)>>,
    capacity: usize,
    pub decodes: Cell<usize>,
    /// One mapping per shard, made on first use; `None` where mapping failed, so that shard is read.
    maps: RefCell<BTreeMap<String, Option<Arc<crate::mmap::Mmap>>>>,
    /// How many decodes read through a mapping rather than a copy.
    pub mapped_decodes: Cell<usize>,
}

impl std::fmt::Debug for LazyExperts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LazyExperts({} packed experts, cache {}/{}, {} decodes)",
               self.infos.len(), self.cache.borrow().len(), self.capacity, self.decodes.get())
    }
}

impl LazyExperts {
    pub fn has(&self, name: &str) -> bool {
        self.infos.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.infos.keys()
    }

    pub fn info(&self, name: &str) -> Option<&PackedExpertInfo> {
        self.infos.get(name)
    }

    /// Decode straight from the bytes, bypassing the cache — the eager twin
    /// the cached path is checked against. The packed bytes are read in place through a mapping of the shard
    ///; where the shard cannot be mapped, they are read ([`Self::decode_read`]).
    pub fn decode_uncached(&self, name: &str) -> crate::Result<Mxfp4Tensor> {
        let info = self.infos.get(name).ok_or_else(|| format!("no packed expert `{name}`"))?.clone();
        let Some(map) = self.map_of(&info.file)? else {
            return self.decode_read(name);
        };
        let shards = self.shards.borrow();
        let st = shards.get(&info.file).expect("opened by map_of");
        let (pi, pr) = st.byte_range(&info.raw_packed)?;
        let (si, sr) = st.byte_range(&info.raw_scale)?;
        if pi.dtype != Dtype::U8 || si.dtype != Dtype::U8 {
            return Err(format!("`{name}`: packed/scale tensors are not U8"));
        }
        let scales = map.bytes().get(sr).ok_or_else(|| format!("`{name}`: its scales run past the end of the shard"))?;
        let scale_exps = mxfp4_scale_exps(pr.len(), scales, info.rows, info.cols).map_err(|e| format!("{name}: {e}"))?;
        let packed_range = pr.start..pr.end;
        let packed = MappedBytes::new(Arc::clone(&map), packed_range).map_err(|e| format!("{name}: {e}"))?;
        self.mapped_decodes.set(self.mapped_decodes.get() + 1);
        let t = Mxfp4Tensor::from_mapped(vec![info.rows, info.cols], info.rows, info.cols, packed, scale_exps);
        check_block_exponents(name, &t)?;
        Ok(t)
    }

    /// The shard's mapping, made on first use; `None` if it cannot be mapped.
    fn map_of(&self, file: &str) -> crate::Result<Option<Arc<crate::mmap::Mmap>>> {
        if let Some(m) = self.maps.borrow().get(file) {
            return Ok(m.clone());
        }
        let mut shards = self.shards.borrow_mut();
        if !shards.contains_key(file) {
            shards.insert(file.to_string(), SafeTensorsFile::open_in(&self.files, file)?);
        }
        let m = shards.get(file).expect("just inserted").map().ok().map(Arc::new);
        self.maps.borrow_mut().insert(file.to_string(), m.clone());
        Ok(m)
    }

    /// Decode by reading the bytes into memory: the path where a shard cannot be mapped, and the reference the
    /// mapped path is checked against.
    pub fn decode_read(&self, name: &str) -> crate::Result<Mxfp4Tensor> {
        let info = self.infos.get(name).ok_or_else(|| format!("no packed expert `{name}`"))?.clone();
        let mut shards = self.shards.borrow_mut();
        if !shards.contains_key(&info.file) {
            shards.insert(info.file.clone(), SafeTensorsFile::open_in(&self.files, &info.file)?);
        }
        let st = shards.get_mut(&info.file).expect("just inserted");
        let (pi, packed) = st.read_raw(&info.raw_packed)?;
        let (si, scales) = st.read_raw(&info.raw_scale)?;
        if pi.dtype != Dtype::U8 || si.dtype != Dtype::U8 {
            return Err(format!("`{name}`: packed/scale tensors are not U8"));
        }
        // The bytes are kept packed: the matmul decodes them as it multiplies (`Mxfp4Codes::Packed`).
        let scale_exps = mxfp4_scale_exps(packed.len(), &scales, info.rows, info.cols).map_err(|e| format!("{name}: {e}"))?;
        let t = Mxfp4Tensor::from_packed(vec![info.rows, info.cols], info.rows, info.cols, packed, scale_exps);
        check_block_exponents(name, &t)?;
        Ok(t)
    }

    pub fn get(&self, name: &str) -> crate::Result<Rc<Mxfp4Tensor>> {
        {
            let mut cache = self.cache.borrow_mut();
            if let Some(pos) = cache.iter().position(|(n, _)| n == name) {
                let entry = cache.remove(pos);
                let rc = Rc::clone(&entry.1);
                cache.push(entry);
                return Ok(rc);
            }
        }
        let t = Rc::new(self.decode_uncached(name)?);
        self.decodes.set(self.decodes.get() + 1);
        let mut cache = self.cache.borrow_mut();
        cache.push((name.to_string(), Rc::clone(&t)));
        while cache.len() > self.capacity {
            cache.remove(0);
        }
        Ok(t)
    }

    pub fn cached(&self) -> usize {
        self.cache.borrow().len()
    }
}

// ---------------------------------------------------------------------------
// §3.2 core
// ---------------------------------------------------------------------------

/// Map `rows x cols` bf16 words (row-major) to the §3.2 grid, one exponent
/// per row.
pub(crate) fn quantize_rows_bf16(words: &[u16], rows: usize, cols: usize) -> crate::Result<(Vec<i16>, Vec<i32>)> {
    let (mut q, mut e_rows) = (Vec::with_capacity(rows * cols), Vec::with_capacity(rows));
    append_quantized_rows(words, rows, cols, &mut q, &mut e_rows)?;
    Ok((q, e_rows))
}

/// [`quantize_rows_bf16`], its rows appended to `q` and `e_rows`. After an error the two hold some of the rows.
fn append_quantized_rows(words: &[u16], rows: usize, cols: usize, q: &mut Vec<i16>, e_rows: &mut Vec<i32>) -> crate::Result<()> {
    if words.len() != rows * cols {
        return Err(format!(
            "quantize_rows_bf16: {} words for {rows}x{cols}",
            words.len()
        ));
    }
    // The rows are independent, so they decode in contiguous chunks on `par::threads()` workers with the same
    // per-row code, and the chunks come back in row order (`par::par_chunks`): bit-identical by construction.
    let parts = crate::par::par_chunks(rows, |range| -> crate::Result<(Vec<i16>, Vec<i32>)> {
        let mut q = Vec::with_capacity(range.len() * cols);
        let mut e_rows = Vec::with_capacity(range.len());
        let mut dy = vec![Dyadic::ZERO; cols];
        for r in range {
            e_rows.push(quantize_row_bf16(&words[r * cols..(r + 1) * cols], &mut dy, &mut q)?);
        }
        Ok((q, e_rows))
    });
    for part in parts {
        let (pq, pe) = part?;
        q.extend_from_slice(&pq);
        e_rows.extend_from_slice(&pe);
    }
    Ok(())
}

/// The file bytes a 2-D tensor is read by at most (128 MiB): a load holds the operand it builds and a few pieces of this
/// size, never the whole tensor's stored bytes or words beside it. A multiple of the 1 MiB group a fetching referee
/// checks, so cutting a tensor into pieces fetches no group twice.
const ROWS_PIECE: u64 = 128 << 20;

/// The 2-D tensor `raw_name` on the §3.2 grid, one exponent per row: [`quantize_rows_bf16`] over the tensor's rows, a
/// piece of the file at a time ([`SafeTensorsFile::read_rows_as_bf16`]). Rows are independent, so the values are the whole
/// tensor's. The first row that does not convert is the error, and only once every piece has been read: a file that
/// cannot be read is that failure first, whatever its rows hold.
fn read_and_quantize_rows(st: &mut SafeTensorsFile, raw_name: &str, canon: &str, rows: usize, cols: usize, piece: u64) -> crate::Result<(Vec<i16>, Vec<i32>)> {
    let mut q: Vec<i16> = Vec::with_capacity(rows * cols);
    let mut e_rows: Vec<i32> = Vec::with_capacity(rows);
    let mut failed: Option<String> = None;
    st.read_rows_as_bf16(raw_name, piece, |words| {
        if failed.is_none() {
            failed = append_quantized_rows(words, words.len() / cols, cols, &mut q, &mut e_rows).err();
        }
    })?;
    match failed {
        Some(e) => Err(format!("{canon}: {e}")),
        None if q.len() == rows * cols && e_rows.len() == rows => Ok((q, e_rows)),
        None => Err(format!("{canon}: {} values and {} rows read for {rows}x{cols}", q.len(), e_rows.len())),
    }
}

/// One row of §3.2: append the row's int16 values to `q` and return its exponent. `dy` is scratch of the row's width.
fn quantize_row_bf16(row: &[u16], dy: &mut [Dyadic], q: &mut Vec<i16>) -> crate::Result<i32> {
    let mut cmax: Option<i32> = None;
    for (j, &w) in row.iter().enumerate() {
        let d = bf16_to_dyadic(w)?;
        if !d.is_zero() {
            let c = ceil_log2_abs(&d)?;
            cmax = Some(cmax.map_or(c, |m| m.max(c)));
        }
        dy[j] = d;
    }
    let e_row = match cmax {
        Some(m) => m - 14,
        None => ZERO_ROW_EXP,
    };
    q.extend(dy.iter().map(|d| sat16(rne_div_pow2(d, e_row))));
    Ok(e_row)
}

/// §3.2 applied to a slice of exact dyadics as ONE row (per-tensor rule).
/// Used for the AttnRes norm⊙proj combination, whose elements are exact
/// products of two bf16 dyadics.
pub(crate) fn quantize_dyadics_per_tensor(vals: &[Dyadic]) -> crate::Result<(Vec<i16>, i32)> {
    let mut cmax: Option<i32> = None;
    for d in vals {
        if !d.is_zero() {
            let c = ceil_log2_abs(d)?;
            cmax = Some(cmax.map_or(c, |m| m.max(c)));
        }
    }
    let e = match cmax {
        Some(m) => m - 14,
        None => ZERO_ROW_EXP,
    };
    Ok((vals.iter().map(|d| sat16(rne_div_pow2(d, e))).collect(), e))
}

// ---------------------------------------------------------------------------
// §3.3 MXFP4 fake-quantization
// ---------------------------------------------------------------------------

/// ceil(log2(sig * 2^exp / 6)) for sig > 0, exact: the smallest t with
/// sig * 2^exp <= 6 * 2^t (spec §3.3's ceil rule —
/// normalized block amax lands in (3, 6], never saturating). Computed as
/// the floor plus one unless 6·2^t equals the dyadic exactly.
fn ceil_log2_div6(sig: u128, exp: i32) -> i32 {
    let f = floor_log2_div6(sig, exp);
    // Exact equality 6·2^f == sig·2^exp <=> ceil == floor.
    let d = f - exp;
    let eq = if d >= 0 {
        d <= 120 && 6u128.checked_shl(d as u32) == Some(sig)
    } else {
        let s = (-d) as u32;
        s <= 120 && sig.checked_shl(s) == Some(6u128)
    };
    if eq { f } else { f + 1 }
}

/// floor(log2(sig * 2^exp / 6)) for sig > 0, exact: the largest t with
/// 6 * 2^t <= sig * 2^exp, found by integer comparisons on the dyadic.
fn floor_log2_div6(sig: u128, exp: i32) -> i32 {
    debug_assert!(sig > 0);
    // 6*2^t <= sig*2^exp  <=>  (with d = t - exp)  6*2^d <= sig  (d >= 0)
    //                          or 6 <= sig*2^(-d)  (d < 0)
    let cond = |t: i32| -> bool {
        let d = t - exp;
        if d >= 0 {
            if d > 120 {
                false
            } else {
                6u128.checked_shl(d as u32).map_or(false, |lhs| lhs <= sig)
            }
        } else {
            let s = (-d) as u32;
            if s > 120 {
                true
            } else {
                sig.checked_shl(s).map_or(true, |lhs| 6u128 <= lhs)
            }
        }
    };
    // Initial guess from bit length, then exact adjustment (few steps).
    let bl = 128 - sig.leading_zeros() as i32;
    let mut t = exp + bl - 3;
    while cond(t + 1) {
        t += 1;
    }
    while !cond(t) {
        t -= 1;
    }
    t
}

/// Doubled E2M1 levels and 2x the midpoints between adjacent doubled levels.
/// Midpoints of doubled levels {0,1,2,3,4,6,8,12} are {.5,1.5,2.5,3.5,5,7,10};
/// doubled again to stay integral: {1,3,5,7,10,14,20}.
const DOUBLED_LEVELS: [i8; 8] = [0, 1, 2, 3, 4, 6, 8, 12];
const MID_X2: [u128; 7] = [1, 3, 5, 7, 10, 14, 20];
/// Tie result at each midpoint: PINNED (spec resolution of the midpoint-tie
/// open item) as ties toward the LARGER magnitude — the
/// `torch.bucketize(right=False)` convention of `kimi3/quant/mxfp.py`. On the
/// level grid: 0.5→1, 1.5→2, 2.5→3, 3.5→4, 5→6, 7→8, 10→12 (doubled here).
const MID_TIE: [i8; 7] = [1, 2, 3, 4, 6, 8, 12];

/// Round the magnitude `sig * 2^e` (the DOUBLED normalized value) to the
/// doubled E2M1 level set, midpoint ties toward the larger magnitude; values
/// above 12 clamp to 12 (equivalent to the [-6, 6] clamp before rounding).
fn round_doubled_e2m1(sig: u128, e: i32) -> i8 {
    if sig == 0 {
        return 0;
    }
    for i in 0..7 {
        // Compare 2*(sig*2^e) = sig*2^(e+1) against MID_X2[i].
        match cmp_sig_pow2_vs_int(sig, e + 1, MID_X2[i]) {
            Ordering::Less => return DOUBLED_LEVELS[i],
            Ordering::Equal => return MID_TIE[i],
            Ordering::Greater => {}
        }
    }
    12
}

/// §3.3 MXFP4 fake-quantization of `rows x cols` bf16 words, 32-blocks along
/// the last (input) dimension.
pub(crate) fn mxfp4_fake_quant(words: &[u16], rows: usize, cols: usize) -> crate::Result<(Vec<i8>, Vec<i16>)> {
    if words.len() != rows * cols {
        return Err(format!("mxfp4_fake_quant: {} words for {rows}x{cols}", words.len()));
    }
    if cols % MXFP4_BLOCK != 0 {
        return Err(format!("mxfp4_fake_quant: cols {cols} not a multiple of {MXFP4_BLOCK}"));
    }
    let blocks_per_row = cols / MXFP4_BLOCK;
    let mut doubled = vec![0i8; rows * cols];
    let mut scale_exps = vec![0i16; rows * blocks_per_row];
    for r in 0..rows {
        for b in 0..blocks_per_row {
            let base = r * cols + b * MXFP4_BLOCK;
            let block = &words[base..base + MXFP4_BLOCK];
            // amax over the block: bf16 magnitude order == order of the low
            // 15 bits of the word.
            let amax_bits = block.iter().map(|&w| w & 0x7fff).max().unwrap();
            if amax_bits == 0 {
                scale_exps[r * blocks_per_row + b] = ZERO_BLOCK_SCALE_EXP;
                continue; // all-zero block, doubled values stay 0
            }
            let amax = bf16_to_dyadic(amax_bits)?;
            let scale_exp = ceil_log2_div6(amax.sig, amax.exp);
            scale_exps[r * blocks_per_row + b] =
                i16::try_from(scale_exp).map_err(|_| "mxfp4 scale_exp out of i16")?;
            for (j, &w) in block.iter().enumerate() {
                let d = bf16_to_dyadic(w)?;
                if d.is_zero() {
                    continue;
                }
                // Doubled normalized magnitude: sig * 2^(exp - scale_exp + 1).
                let lvl = round_doubled_e2m1(d.sig, d.exp - scale_exp + 1);
                doubled[base + j] = d.sign * lvl;
            }
        }
    }
    Ok((doubled, scale_exps))
}

// ---------------------------------------------------------------------------
// Naming / classification
// ---------------------------------------------------------------------------

/// Canonical name: strip the `language_model.` prefix if present. Returns
/// None for tensors outside the K3-Q text model (vision tower, projector).
pub fn canonical_name(raw: &str) -> Option<String> {
    let name = raw.strip_prefix("language_model.").unwrap_or(raw);
    if name.starts_with("vision_tower.") || name.starts_with("mm_projector.") {
        return None;
    }
    Some(name.to_string())
}

fn is_expert_tensor(canonical: &str) -> bool {
    canonical.contains("block_sparse_moe.experts.")
}

fn is_a_log(canonical: &str) -> bool {
    canonical.ends_with(".self_attn.A_log")
}

/// Layer index of a canonical `model.layers.N....` name, if any.
pub fn layer_index(canonical: &str) -> Option<usize> {
    let rest = canonical.strip_prefix("model.layers.")?;
    let dot = rest.find('.')?;
    rest[..dot].parse().ok()
}

/// One half of a layer: what a game's referee loads for one rule.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum LayerHalf {
    /// The pre-attention mix, the input norm, the attention (KDA, or MLA with its DSA indexer).
    Attn,
    /// The post-attention mix, the post-attention norm, the MoE or the dense MLP.
    Ffn,
}

/// The half a canonical per-layer tensor name belongs to, by its family; `None` for a global or a family neither half
/// names (a load filtered by half refuses that, rather than keeping or dropping it unseen).
pub fn layer_half(canonical: &str) -> Option<LayerHalf> {
    let rest = canonical.strip_prefix("model.layers.")?;
    let family = &rest[rest.find('.')? + 1..];
    const ATTN: [&str; 3] = ["self_attn.", "input_layernorm.", "self_attention_res_"];
    const FFN: [&str; 4] = ["post_attention_layernorm.", "mlp_res_", "block_sparse_moe.", "mlp."];
    if ATTN.iter().any(|p| family.starts_with(p)) {
        Some(LayerHalf::Attn)
    } else if FFN.iter().any(|p| family.starts_with(p)) {
        Some(LayerHalf::Ffn)
    } else {
        None
    }
}

/// The tensor whose presence says layer `l`'s attention half is loaded.
pub fn attn_marker(l: usize) -> String {
    format!("model.layers.{l}.input_layernorm.weight")
}

/// The tensor whose presence says layer `l`'s FFN half is loaded (and so its router bias, at an MoE layer).
pub fn ffn_marker(l: usize) -> String {
    format!("model.layers.{l}.post_attention_layernorm.weight")
}

// ---------------------------------------------------------------------------
// Loader
// ---------------------------------------------------------------------------

/// Loader behavior switches. `Default` is the strict, spec-conformant mode.
#[derive(Clone, Debug)]
pub struct LoadOptions {
    /// Accept a NONZERO `A_log` tail beyond `num_heads` by truncating with a
    /// warning, instead of erroring. OFF by default: the spec admits only
    /// verified-zero padding. Needed only for tiny-random smoke checkpoints
    /// (e.g. `kimi-k3-bf16`), never for real K3 weights.
    pub allow_nonzero_a_log_tail: bool,
    /// Decision L4: load only these 0-based layers' tensors (`None` = all).
    pub layers: Option<BTreeSet<usize>>,
    /// Decision L4: which globals (`model.embed_tokens`, `model.norm`, `lm_head`, the final AttnRes pair) a PARTIAL
    /// load holds ([`Globals`]; a load of every layer holds them all). `All` by default; a partial load of one K3
    /// layer says `None`.
    pub globals: Globals,
    /// Decision L3: decoded-expert LRU capacity for packed shards.
    pub expert_cache: usize,
    /// Load only this half of each loaded layer (`None` = both). The globals follow `globals` alone.
    pub half: Option<LayerHalf>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions { allow_nonzero_a_log_tail: false, layers: None, globals: Globals::All, expert_cache: 64, half: None }
    }
}

/// The canonical name of the embedding table.
pub const EMBED_TOKENS: &str = "model.embed_tokens.weight";

/// **Which of the model's global tensors a partial load holds** (a referee loads only what its rule reads).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Globals {
    /// None of them: a layer's piece.
    None,
    /// All of them.
    All,
    /// The head: every global but the embedding table (`lm_head`, `model.norm`, the final AttnRes pair), for a posted
    /// token's rule and a decision's score.
    Head,
    /// These rows of the embedding table and nothing else ([`WeightStore::embed_rows`]): the embedding rule reads one.
    EmbedRows(BTreeSet<usize>),
}

impl Globals {
    /// For a tool's line: `""`, `", the globals"`, `", the head"` or `", the embedding row(s) [..]"`.
    pub fn describe(&self) -> String {
        match self {
            Globals::None => String::new(),
            Globals::All => ", the globals".to_string(),
            Globals::Head => ", the head".to_string(),
            Globals::EmbedRows(r) => format!(", the embedding row(s) {r:?}"),
        }
    }

    /// Whether a partial load under `self` holds the WHOLE global tensor `canon`.
    fn holds(&self, canon: &str) -> bool {
        match self {
            Globals::None | Globals::EmbedRows(_) => false,
            Globals::All => true,
            Globals::Head => canon != EMBED_TOKENS,
        }
    }
}

/// Rows of the embedding table, each mapped by §3.2 on its own (the mapping is per row, so a row read alone is that
/// row of the mapped table): what a referee of the embedding rule holds instead of the 2.35 GB table.
#[derive(Clone, Debug)]
pub struct EmbedRows {
    /// The table's row count (the vocabulary) and width.
    pub vocab: usize,
    pub cols: usize,
    /// Row → its int16 values and its grid exponent.
    pub rows: BTreeMap<usize, (Vec<i16>, i32)>,
}

/// Load and map every text-model tensor of a checkpoint directory
/// (`config.json` + `model.safetensors`), strict (default) options.
pub fn load_weights(ckpt_dir: &Path, cfg: &K3Config) -> crate::Result<WeightStore> {
    load_weights_with(ckpt_dir, cfg, &LoadOptions::default())
}

/// [`load_weights`] with explicit [`LoadOptions`].
pub fn load_weights_with(
    ckpt_dir: &Path,
    cfg: &K3Config,
    opts: &LoadOptions,
) -> crate::Result<WeightStore> {
    load_weights_from(Arc::new(crate::files::Dir(ckpt_dir.to_path_buf())), cfg, opts)
}

/// [`load_weights_with`] over a checkpoint's files ([`crate::files::CheckpointFiles`]): a local directory, or bytes a
/// referee fetches and checks. The index, every header and every tensor are read through `files`.
pub fn load_weights_from(
    files: Arc<dyn crate::files::CheckpointFiles>,
    cfg: &K3Config,
    opts: &LoadOptions,
) -> crate::Result<WeightStore> {
    // Decision L1: the index is the map when it exists; otherwise the single
    // file. Files open on first use and stay open for the load.
    const INDEX: &str = "model.safetensors.index.json";
    let file_of: BTreeMap<String, String> = if files.has(INDEX) {
        let bytes = files.read(INDEX, 0, files.len(INDEX).map_err(|e| format!("index: {e}"))?).map_err(|e| format!("index: {e}"))?;
        let raw = String::from_utf8(bytes).map_err(|e| format!("index: {e}"))?;
        let v: serde_json::Value = serde_json::from_str(&raw).map_err(|e| format!("index: bad JSON: {e}"))?;
        let map = v.get("weight_map").and_then(|m| m.as_object()).ok_or("index: no weight_map")?;
        map.iter()
            .map(|(k, f)| Ok((k.clone(), f.as_str().ok_or("index: file name not a string")?.to_string())))
            .collect::<crate::Result<_>>()?
    } else {
        let st = SafeTensorsFile::open_in(&files, "model.safetensors")?;
        st.names().map(|n| (n.to_string(), "model.safetensors".to_string())).collect()
    };
    // The checkpoint's INVENTORY, checked before any tensor is read. Every file the index names is a plain
    // safetensors file of THIS directory (a name, never a path), whether or not this load opens it; and no two raw names
    // load as one logical operand (a packed pair is one operand by design; a plain tensor beside its packed twin, or one
    // name with and without the publisher's prefix, is two claims on one operand).
    for (name, file) in &file_of {
        let plain = !file.is_empty() && !file.contains('/') && !file.contains('\\') && !file.starts_with('.') && file.ends_with(".safetensors");
        if !plain {
            return Err(format!("index: `{name}` maps to `{file}`, which is not a safetensors file of the checkpoint's directory"));
        }
    }
    // A packed expert is TWO stored names, its codes and its scales (spec §3.3), one logical operand: every
    // `…weight_scale` pairs with exactly one `…weight_packed` of the same stored prefix in the same shard, and every
    // packed tensor has its scale. A scale with no packed twin, or one in another shard, is refused here: read past,
    // it would load nothing, and "no two stored names load as one operand" would say more than the check does.
    // (Two scales of one operand would need two packed twins, which the loop below refuses as one operand.) The names
    // only: no tensor byte is read.
    for (raw, file) in &file_of {
        if let Some(prefix) = raw.strip_suffix(".weight_scale") {
            match file_of.get(&format!("{prefix}.weight_packed")) {
                Some(f) if f == file => {}
                Some(f) => return Err(format!("the checkpoint holds `{raw}` in `{file}` and its `weight_packed` in `{f}`: a packed tensor and its scale lie in one shard")),
                None => return Err(format!("the checkpoint holds `{raw}` with no `{prefix}.weight_packed` beside it: a scale of no tensor")),
            }
        } else if let Some(prefix) = raw.strip_suffix(".weight_packed") {
            if !file_of.contains_key(&format!("{prefix}.weight_scale")) {
                return Err(format!("the checkpoint holds `{raw}` with no `{prefix}.weight_scale` beside it"));
            }
        }
    }
    let mut logical: BTreeMap<String, &String> = BTreeMap::new();
    for raw in file_of.keys() {
        let Some(c) = canonical_name(raw) else { continue };
        if c.ends_with(".weight_scale") {
            continue; // paired with its packed twin above
        }
        let op = match c.strip_suffix(".weight_packed") {
            Some(base) => format!("{base}.weight"),
            None => c,
        };
        if let Some(prev) = logical.insert(op.clone(), raw) {
            return Err(format!("the checkpoint holds `{prev}` and `{raw}`, which both load as `{op}`"));
        }
    }
    let mut expected: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (name, file) in &file_of {
        expected.entry(file.clone()).or_default().insert(name.clone());
    }
    struct ShardSet<'d> {
        files: &'d Arc<dyn crate::files::CheckpointFiles>,
        expected: &'d BTreeMap<String, BTreeSet<String>>,
        open: BTreeMap<String, SafeTensorsFile>,
    }
    impl<'d> ShardSet<'d> {
        fn get(&mut self, file: &str) -> crate::Result<&mut SafeTensorsFile> {
            if !self.open.contains_key(file) {
                let st = SafeTensorsFile::open_in(self.files, file)?;
                // A shard opened by this load holds EXACTLY the tensors the index maps to it.
                let held: BTreeSet<String> = st.names().map(str::to_string).collect();
                let want = self.expected.get(file).cloned().unwrap_or_default();
                if let Some(extra) = held.difference(&want).next() {
                    return Err(format!("`{file}` holds `{extra}`, which the index does not map to it"));
                }
                if let Some(missing) = want.difference(&held).next() {
                    return Err(format!("the index maps `{missing}` to `{file}`, whose header lacks it"));
                }
                self.open.insert(file.to_string(), st);
            }
            Ok(self.open.get_mut(file).expect("just inserted"))
        }
    }
    let mut shards = ShardSet { files: &files, expected: &expected, open: BTreeMap::new() };
    // A partial load reads only the shards that hold the wanted tensors, so
    // a missing shard is an error only when a wanted tensor lives in it.
    let names: Vec<String> = file_of.keys().cloned().collect();

    let wanted = |canon: &str| -> crate::Result<bool> {
        let in_set = match &opts.layers {
            None => true,
            Some(set) => match layer_index(canon) {
                Some(l) => set.contains(&l),
                None => opts.globals.holds(canon),
            },
        };
        match (opts.half, layer_index(canon)) {
            // A load by half keeps only that half's families, and refuses a family it cannot place.
            (Some(h), Some(_)) if in_set => match layer_half(canon) {
                Some(x) => Ok(x == h),
                None => Err(format!("`{canon}`: a per-layer tensor of neither half; a load by half refuses it")),
            },
            _ => Ok(in_set),
        }
    };

    let mut tensors: BTreeMap<String, Operand> = BTreeMap::new();
    let mut a_log_words: BTreeMap<usize, Vec<u16>> = BTreeMap::new();
    let mut packed: BTreeMap<String, PackedExpertInfo> = BTreeMap::new();

    for raw_name in &names {
        let Some(canon_raw) = canonical_name(raw_name) else {
            continue;
        };
        // Decision L2: the packed pair collapses into ONE operand under the
        // name the machine already uses.
        if let Some(base) = canon_raw.strip_suffix(".weight_packed") {
            let canon = format!("{base}.weight");
            if !wanted(&canon)? || !is_expert_tensor(&canon) {
                continue;
            }
            let raw_scale = format!("{}.weight_scale", &raw_name[..raw_name.len() - ".weight_packed".len()]);
            let file = file_of.get(raw_name).expect("in the map").clone();
            let scale_file = file_of.get(&raw_scale).ok_or_else(|| format!("`{canon}`: no `weight_scale` beside `weight_packed`"))?;
            if scale_file != &file {
                return Err(format!("`{canon}`: packed and scale tensors in different shards"));
            }
            let st = shards.get(&file)?;
            let info = st.info(raw_name)?.clone();
            if info.dtype != Dtype::U8 || info.shape.len() != 2 {
                return Err(format!("`{canon}`: weight_packed is not a 2-D U8 tensor: {:?}", info.shape));
            }
            let sinfo = st.info(&raw_scale)?.clone();
            let (rows, cols) = (info.shape[0], info.shape[1] * 2);
            if sinfo.shape != vec![rows, cols / MXFP4_BLOCK] {
                return Err(format!("`{canon}`: weight_scale shape {:?} does not match [{rows}, {}]", sinfo.shape, cols / MXFP4_BLOCK));
            }
            packed.insert(canon, PackedExpertInfo { file, raw_packed: raw_name.clone(), raw_scale, rows, cols });
            continue;
        }
        if canon_raw.ends_with(".weight_scale") {
            continue; // consumed with its packed twin
        }
        let canon = canon_raw;
        if !wanted(&canon)? {
            continue;
        }
        let file = file_of.get(raw_name).expect("in the map").clone();
        let st = shards.get(&file)?;
        // A 2-D matmul tensor (the head is the largest) goes to its operand a piece of rows at a time.
        let info = st.info(raw_name)?.clone();
        let by_rows = info.shape.len() == 2 && info.numel() > 0 && info.dtype != Dtype::U8 && !is_expert_tensor(&canon) && !is_a_log(&canon);
        if by_rows {
            let (rows, cols) = (info.shape[0], info.shape[1]);
            let (q, e_rows) = read_and_quantize_rows(st, raw_name, &canon, rows, cols, ROWS_PIECE)?;
            tensors.insert(canon, Operand::Int16(Int16Tensor { shape: info.shape, rows, cols, q, e_rows, per_tensor: false }));
            continue;
        }
        let (info, mut words) = st.read_as_bf16(raw_name)?;
        let shape = info.shape.clone();

        let op = if is_expert_tensor(&canon) {
            if shape.len() != 2 {
                return Err(format!("expert tensor `{canon}` is not 2-D: {shape:?}"));
            }
            let (rows, cols) = (shape[0], shape[1]);
            let (doubled, scale_exps) = mxfp4_fake_quant(&words, rows, cols)
                .map_err(|e| format!("{canon}: {e}"))?;
            Operand::Mxfp4(Rc::new(Mxfp4Tensor::from_doubled(shape, rows, cols, doubled, scale_exps)))
        } else if is_a_log(&canon) {
            // Normalize to [num_heads]: verify any tail is exactly zero.
            let h = cfg.linear_attn.num_heads;
            if words.len() < h {
                return Err(format!(
                    "`{canon}`: length {} < num_heads {h}",
                    words.len()
                ));
            }
            if words.len() > h {
                if let Some(bad) = words[h..].iter().position(|&w| w & 0x7fff != 0) {
                    if opts.allow_nonzero_a_log_tail {
                        eprintln!(
                            "WARNING: `{canon}`: padding entry {} (word 0x{:04x}) is not zero; \
                             truncating anyway (allow_nonzero_a_log_tail) — NOT spec-conformant",
                            h + bad,
                            words[h + bad]
                        );
                    } else {
                        return Err(format!(
                            "`{canon}`: padding entry {} (word 0x{:04x}) is not zero; refusing to truncate",
                            h + bad,
                            words[h + bad]
                        ));
                    }
                }
                words.truncate(h);
            }
            let layer = layer_index(&canon)
                .ok_or_else(|| format!("`{canon}`: cannot extract layer index"))?;
            a_log_words.insert(layer, words.clone());
            let (q, e_rows) = quantize_rows_bf16(&words, 1, h).map_err(|e| format!("{canon}: {e}"))?;
            Operand::Int16(Int16Tensor { shape: vec![h], rows: 1, cols: h, q, e_rows, per_tensor: true })
        } else {
            // §3.2. Per-row for 2-D matmul tensors; per-tensor for 1-D and
            // conv taps [D, 1, W].
            let numel = words.len();
            let per_tensor = shape.len() == 1 || (shape.len() == 3 && shape[1] == 1);
            let (rows, cols) = if per_tensor {
                (1, numel)
            } else if shape.len() == 2 {
                (shape[0], shape[1])
            } else {
                return Err(format!("`{canon}`: unsupported shape {shape:?}"));
            };
            let (q, e_rows) =
                quantize_rows_bf16(&words, rows, cols).map_err(|e| format!("{canon}: {e}"))?;
            Operand::Int16(Int16Tensor { shape, rows, cols, q, e_rows, per_tensor })
        };
        tensors.insert(canon, op);
    }

    // AttnRes precombination: for every `<prefix>_res_norm.weight` with a
    // sibling `<prefix>_res_proj.weight`, store `<prefix>_res_combined`
    // (norm ⊙ proj, exact dyadic product, §3.2 per-tensor grid). The products
    // are recomputed from the checkpoint bf16 words, not from the quantized
    // operands. The two halves may live in different shards.
    let combined_prefixes: Vec<String> = tensors
        .keys()
        .filter_map(|k| k.strip_suffix("_res_norm.weight").map(String::from))
        .collect();
    for prefix in combined_prefixes {
        let norm_name = format!("{prefix}_res_norm.weight");
        let proj_name = format!("{prefix}_res_proj.weight");
        if !tensors.contains_key(&proj_name) {
            continue;
        }
        let raw_norm = raw_name_for(&names, &norm_name)?;
        let raw_proj = raw_name_for(&names, &proj_name)?;
        let nf = file_of.get(&raw_norm).expect("in the map").clone();
        let pf = file_of.get(&raw_proj).expect("in the map").clone();
        let (_, wn) = shards.get(&nf)?.read_as_bf16(&raw_norm)?;
        let (_, wp) = shards.get(&pf)?.read_as_bf16(&raw_proj)?;
        if wn.len() != wp.len() {
            return Err(format!(
                "AttnRes pair `{prefix}`: norm len {} != proj len {}",
                wn.len(),
                wp.len()
            ));
        }
        let prods: Vec<Dyadic> = wn
            .iter()
            .zip(&wp)
            .map(|(&a, &b)| Ok(bf16_to_dyadic(a)?.mul(&bf16_to_dyadic(b)?)))
            .collect::<crate::Result<_>>()?;
        let (q, e) = quantize_dyadics_per_tensor(&prods)?;
        let n = q.len();
        tensors.insert(
            format!("{prefix}_res_combined"),
            Operand::Int16(Int16Tensor {
                shape: vec![n],
                rows: 1,
                cols: n,
                q,
                e_rows: vec![e],
                per_tensor: true,
            }),
        );
    }

    // The embedding rule's rows: each row's bytes alone, mapped by §3.2 per row.
    let embed_rows = match (&opts.layers, &opts.globals) {
        (Some(_), Globals::EmbedRows(want)) => {
            let raw = raw_name_for(&names, EMBED_TOKENS)?;
            let file = file_of.get(&raw).expect("in the map").clone();
            let st = shards.get(&file)?;
            let info = st.info(&raw)?.clone();
            let [vocab, cols] = info.shape[..] else { return Err(format!("`{EMBED_TOKENS}` is not 2-D: {:?}", info.shape)) };
            let mut rows = BTreeMap::new();
            for &r in want {
                let (_, words) = st.read_row_as_bf16(&raw, r)?;
                let (q, e) = quantize_rows_bf16(&words, 1, cols).map_err(|e| format!("{EMBED_TOKENS} row {r}: {e}"))?;
                rows.insert(r, (q, e[0]));
            }
            Some(EmbedRows { vocab, cols, rows })
        }
        _ => None,
    };

    // The weight exponent bound (spec §11), on every operand this load built. A packed expert is checked when it is
    // decoded ([`LazyExperts`]): its scale bytes are not read here.
    for (name, op) in &tensors {
        match op {
            Operand::Int16(t) => check_row_exponents(name, &t.e_rows)?,
            Operand::Mxfp4(t) => check_block_exponents(name, t)?,
        }
    }
    if let Some((&r, (_, e))) = embed_rows.iter().flat_map(|er| &er.rows).find(|(_, (_, e))| check_row_exponents("", &[*e]).is_err()) {
        return Err(weight_exponent_refusal(EMBED_TOKENS, "row", r, *e));
    }

    let lazy = if packed.is_empty() {
        None
    } else {
        Some(LazyExperts {
            files: Arc::clone(&files),
            shards: RefCell::new(BTreeMap::new()),
            infos: packed,
            cache: RefCell::new(Vec::new()),
            capacity: opts.expert_cache.max(1),
            decodes: Cell::new(0),
            maps: RefCell::new(BTreeMap::new()),
            mapped_decodes: Cell::new(0),
        })
    };
    Ok(WeightStore { tensors, a_log_words, lazy, embed_rows })
}

/// Find the raw checkpoint name that canonicalizes to `canonical`.
fn raw_name_for(names: &[String], canonical: &str) -> crate::Result<String> {
    names
        .iter()
        .find(|n| canonical_name(n).as_deref() == Some(canonical))
        .cloned()
        .ok_or_else(|| format!("no checkpoint tensor canonicalizes to `{canonical}`"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bf16::f32_to_bf16;

    fn b(v: f32) -> u16 {
        f32_to_bf16(v.to_bits())
    }

    #[test]
    fn row_quant_simple() {
        // Row [1.0, -0.5, 0.25]: cmax = ceil(log2 1.0) = 0, e_row = -14.
        let words = [b(1.0), b(-0.5), b(0.25)];
        let (q, e) = quantize_rows_bf16(&words, 1, 3).unwrap();
        assert_eq!(e, vec![-14]);
        assert_eq!(q, vec![16384, -8192, 4096]);
    }

    #[test]
    fn row_quant_non_pow2_max() {
        // Row [1.5]: cmax = 1, e_row = -13, q = RNE(1.5 * 2^13) = 12288.
        let (q, e) = quantize_rows_bf16(&[b(1.5)], 1, 1).unwrap();
        assert_eq!(e, vec![-13]);
        assert_eq!(q, vec![12288]);
    }

    #[test]
    fn zero_row_rule() {
        let (q, e) = quantize_rows_bf16(&[0u16, 0x8000], 1, 2).unwrap();
        assert_eq!(e, vec![ZERO_ROW_EXP]);
        assert_eq!(q, vec![0, 0]);
    }

    #[test]
    fn per_row_independence() {
        let words = [b(1.0), b(0.5), b(4.0), b(1.0)];
        let (q, e) = quantize_rows_bf16(&words, 2, 2).unwrap();
        assert_eq!(e, vec![-14, -12]);
        assert_eq!(q, vec![16384, 8192, 16384, 4096]);
    }

    #[test]
    fn floor_log2_div6_cases() {
        // amax = 6.0 exactly: floor(log2 1) = 0. 6.0 bf16 = 192 * 2^-5.
        assert_eq!(floor_log2_div6(192, -5), 0);
        // amax = 5.99..: below 6 -> -1. Use 5.9375 = 190 * 2^-5.
        assert_eq!(floor_log2_div6(190, -5), -1);
        // amax = 12: exactly 2*6 -> 1.
        assert_eq!(floor_log2_div6(192, -4), 1);
        // amax = 1.0 = 128*2^-7: 1/6 in [2^-3, 2^-2) -> -3.
        assert_eq!(floor_log2_div6(128, -7), -3);
        // amax = 0.75: 0.75/6 = 0.125 = 2^-3 exactly -> -3.
        assert_eq!(floor_log2_div6(192, -8), -3);
    }

    #[test]
    fn ceil_log2_div6_cases() {
        // Exact multiples of 6: ceil == floor.
        assert_eq!(ceil_log2_div6(192, -5), 0); // 6.0
        assert_eq!(ceil_log2_div6(192, -4), 1); // 12.0
        assert_eq!(ceil_log2_div6(192, -8), -3); // 0.75 = 6·2^-3
        // Non-exact: ceil == floor + 1. Normalized amax lands in (3, 6].
        assert_eq!(ceil_log2_div6(190, -5), 0); // 5.9375 -> 0 (norm 5.9375)
        assert_eq!(ceil_log2_div6(128, -7), -2); // 1.0 -> norm 4.0
        // amax = 6.5 = 208·2^-5: ceil -> 1 (norm 3.25).
        assert_eq!(ceil_log2_div6(208, -5), 1);
    }

    #[test]
    fn e2m1_rounding_and_ties() {
        // Doubled value d, expected doubled level. Represent d = sig * 2^e.
        let cases: &[(u128, i32, i8)] = &[
            // Ties go to the larger magnitude (pinned, bucketize right=False).
            (1, -1, 1),   // 0.5 -> tie 0|1 -> 1
            (3, -1, 2),   // 1.5 -> tie 1|2 -> 2
            (5, -1, 3),   // 2.5 -> tie 2|3 -> 3
            (7, -1, 4),   // 3.5 -> tie 3|4 -> 4
            (5, 0, 6),    // 5   -> tie 4|6 -> 6
            (7, 0, 8),    // 7   -> tie 6|8 -> 8
            (10, 0, 12),  // 10  -> tie 8|12 -> 12
            (11, 0, 12),  // 11  -> 12
            (13, 0, 12),  // 13  -> clamp 12
            (100, 0, 12), // clamp
            (9, -3, 1),   // 1.125 -> 1
            (55, -4, 3),  // 3.4375 -> 3
            (1, -6, 0),   // 0.015625 -> 0
            (9, -2, 2),   // 2.25 -> 2 (below the 2.5 midpoint)
        ];
        for &(sig, e, want) in cases {
            assert_eq!(round_doubled_e2m1(sig, e), want, "sig={sig} e={e}");
        }
    }

    #[test]
    fn mxfp4_block_scale_and_zero_block() {
        // One row, 64 cols: first block all zero, second block amax 1.0.
        let mut w = vec![0u16; 64];
        w[32] = b(1.0);
        w[33] = b(-0.25);
        let (dq, se) = mxfp4_fake_quant(&w, 1, 64).unwrap();
        assert_eq!(se[0], ZERO_BLOCK_SCALE_EXP);
        assert!(dq[..32].iter().all(|&x| x == 0));
        // Ceil rule: amax = 1.0 -> scale_exp = ceil(log2(1/6)) = -2,
        // scale = 1/4; normalized 4.0 -> doubled 8, no saturation.
        // -0.25/0.25 = -1 -> doubled -2.
        assert_eq!(se[1], -2);
        assert_eq!(dq[32], 8);
        assert_eq!(dq[33], -2);
    }

    #[test]
    fn canonical_names() {
        assert_eq!(
            canonical_name("language_model.model.layers.2.self_attn.A_log").as_deref(),
            Some("model.layers.2.self_attn.A_log")
        );
        assert_eq!(canonical_name("lm_head.weight").as_deref(), Some("lm_head.weight"));
        assert_eq!(canonical_name("vision_tower.encoder.blocks.0.wo.weight"), None);
        assert_eq!(canonical_name("mm_projector.proj.0.weight"), None);
        assert!(layer_index("model.layers.12.self_attn.A_log") == Some(12));
    }
}

/// The parallel decode equals the per-row sequential decode on a 1,000 × 64 matrix of seeded bf16 words
/// with all-zero rows, subnormals, both signs and extreme exponents. 1,000 rows split into several chunks whenever
/// the machine has two or more threads.
#[cfg(test)]
mod parallel_decode_tests {
    use super::*;

    #[test]
    fn the_parallel_decode_equals_the_per_row_decode() {
        let (rows, cols) = (1000usize, 64usize);
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let words: Vec<u16> = (0..rows * cols)
            .map(|i| {
                let r = i / cols;
                let x = next();
                match r % 10 {
                    0 => 0,                                         // an all-zero row
                    1 => (x as u16) & 0x807f,                       // subnormals and signed zeros
                    2 => ((x as u16) & 0x80ff) | 0x7e00,            // the largest finite exponents
                    _ => {
                        let w = x as u16;
                        if (w >> 7) & 0xff == 0xff { w & 0xfeff } else { w } // any finite word
                    }
                }
            })
            .collect();
        let (q, e) = quantize_rows_bf16(&words, rows, cols).expect("parallel decode");
        let (mut q1, mut e1) = (Vec::new(), Vec::new());
        let mut dy = vec![Dyadic::ZERO; cols];
        for r in 0..rows {
            e1.push(quantize_row_bf16(&words[r * cols..(r + 1) * cols], &mut dy, &mut q1).expect("one row"));
        }
        assert!(crate::par::chunks(rows).len() > 1 || crate::par::threads() == 1, "the test must cross chunks");
        assert_eq!(e, e1, "row exponents");
        assert_eq!(q, q1, "values");
        eprintln!("C1: {rows} x {cols} decoded in {} chunks, equal to the per-row decode", crate::par::chunks(rows).len());
    }
}

/// Conformance family 4: every record of `spec/decode_vectors.txt`, made by an
/// independent reference written from spec §3.2–§3.3's text, is reproduced by `f32_to_bf16`, `quantize_rows_bf16`,
/// `mxfp4_unpack` and `mxfp4_fake_quant` — the functions the loader decodes every weight with.
#[cfg(test)]
mod decode_conformance_tests {
    use super::{mxfp4_fake_quant, mxfp4_unpack, quantize_rows_bf16};
    use crate::bf16::f32_to_bf16;

    fn hex16(f: &str) -> Vec<u16> {
        f.split(',').map(|x| u16::from_str_radix(x, 16).expect("hex u16")).collect()
    }
    fn bytes(f: &str) -> Vec<u8> {
        (0..f.len() / 2).map(|i| u8::from_str_radix(&f[2 * i..2 * i + 2], 16).expect("hex byte")).collect()
    }
    fn joined<T: ToString>(v: &[T]) -> String {
        v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
    }

    #[test]
    fn decode_matches_the_independent_vectors() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../spec/decode_vectors.txt");
        let text = std::fs::read_to_string(p).expect("spec/decode_vectors.txt (reference/decode_vectors.py)");
        let mut n = [0usize; 4];
        for (ln, line) in text.lines().enumerate().filter(|(_, l)| !l.starts_with('#') && !l.is_empty()) {
            let f: Vec<&str> = line.split(' ').collect();
            let rc = || -> (usize, usize) { (f[1].parse().unwrap(), f[2].parse().unwrap()) };
            match f[0] {
                "F" => {
                    let bits = u32::from_str_radix(f[1], 16).unwrap();
                    assert_eq!(format!("{:04x}", f32_to_bf16(bits)), f[2], "line {}: f32_to_bf16", ln + 1);
                    n[0] += 1;
                }
                "Q" => {
                    let (rows, cols) = rc();
                    let got = match quantize_rows_bf16(&hex16(f[3]), rows, cols) {
                        Ok((q, e)) => format!("{} {}", joined(&e), joined(&q)),
                        Err(_) => "ERR".to_string(),
                    };
                    assert_eq!(got, f[4..].join(" "), "line {}: quantize_rows_bf16", ln + 1);
                    n[1] += 1;
                }
                "U" => {
                    let (rows, cols) = rc();
                    let (d, e) = mxfp4_unpack(&bytes(f[3]), &bytes(f[4]), rows, cols).expect("unpack");
                    assert_eq!((joined(&d), joined(&e)), (f[5].to_string(), f[6].to_string()), "line {}: mxfp4_unpack", ln + 1);
                    n[2] += 1;
                }
                "X" => {
                    let (rows, cols) = rc();
                    let (d, e) = mxfp4_fake_quant(&hex16(f[3]), rows, cols).expect("fake quant");
                    assert_eq!((joined(&d), joined(&e)), (f[4].to_string(), f[5].to_string()), "line {}: mxfp4_fake_quant", ln + 1);
                    n[3] += 1;
                }
                other => panic!("line {}: unknown record {other}", ln + 1),
            }
        }
        assert!(n[0] >= 500 && n[1] >= 450 && n[2] >= 100 && n[3] >= 350, "short vector file: {n:?}");
    }
}

/// The loader reads a 2-D tensor in pieces of the file ([`read_and_quantize_rows`]): the operand, the errors and the bytes
/// asked for are those of the whole-tensor read it replaces ([`SafeTensorsFile::read_as_bf16`], then
/// [`quantize_rows_bf16`]).
#[cfg(test)]
mod rows_in_pieces_tests {
    use super::*;
    use std::sync::Mutex;

    type Quantized = crate::Result<(Vec<i16>, Vec<i32>)>;

    /// The read this replaces: the whole tensor's words, then its rows.
    fn whole(st: &mut SafeTensorsFile, name: &str) -> Quantized {
        let (info, words) = st.read_as_bf16(name)?;
        quantize_rows_bf16(&words, info.shape[0], info.shape[1]).map_err(|e| format!("{name}: {e}"))
    }

    fn in_pieces(st: &mut SafeTensorsFile, name: &str, piece: u64) -> Quantized {
        let shape = st.info(name)?.shape.clone();
        read_and_quantize_rows(st, name, name, shape[0], shape[1], piece)
    }

    /// `rows x cols` finite bf16 words: rows of zeros, of subnormals and of the largest exponents among the others.
    fn finite_words(rows: usize, cols: usize, mut s: u64) -> Vec<u16> {
        (0..rows * cols)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let w = s as u16;
                match (i / cols) % 7 {
                    0 => 0,
                    1 => w & 0x807f,
                    2 => (w & 0x80ff) | 0x7e00,
                    _ if (w >> 7) & 0xff == 0xff => w & 0xfeff,
                    _ => w,
                }
            })
            .collect()
    }

    /// The bytes of a checkpoint file: a header of ODD length (so no tensor starts at an even offset), then a 1-D tensor
    /// before and after three 2-D tensors, one of each stored type.
    fn file_bytes(rows: usize, cols: usize) -> Vec<u8> {
        let w = finite_words(rows, cols, 0x9E37_79B9_7F4A_7C15);
        let bf: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        // A bf16 word is an f32 with 16 more bits: some below, at and above the tie. A zero word stays zero.
        let f32s: Vec<u8> = w.iter().enumerate().flat_map(|(i, &x)| ((u32::from(x) << 16) | if x == 0 { 0 } else { [0, 0x7fff, 0x8000, 0x8001][i % 4] }).to_le_bytes()).collect();
        let f16s: Vec<u8> = w.iter().map(|&x| if (x >> 10) & 0x1f == 0x1f { x & 0xbfff } else { x }).flat_map(|x| x.to_le_bytes()).collect();
        let edge = [1u8, 0x3f];
        let parts: [(&str, &str, Vec<usize>, &[u8]); 5] =
            [("a_edge", "BF16", vec![1], &edge), ("bf16", "BF16", vec![rows, cols], &bf), ("f16", "F16", vec![rows, cols], &f16s), ("f32", "F32", vec![rows, cols], &f32s), ("z_edge", "BF16", vec![1], &edge)];
        let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
        for (name, dtype, shape, bytes) in parts {
            header.insert(name.into(), serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [data.len(), data.len() + bytes.len()] }));
            data.extend_from_slice(bytes);
        }
        let mut h = serde_json::to_vec(&serde_json::Value::Object(header)).expect("json");
        if h.len() % 2 == 0 {
            h.push(b' ');
        }
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&h);
        out.extend_from_slice(&data);
        out
    }

    fn write(case: &str, bytes: &[u8]) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("kanonic-load-rows-{case}-{}.safetensors", std::process::id()));
        std::fs::write(&p, bytes).expect("write");
        p
    }

    const TENSORS: [&str; 3] = ["bf16", "f16", "f32"];
    const ROWS: usize = 23;
    const COLS: usize = 5;

    /// The piece sizes that cut a row, a word and nothing: one byte, around a row of each stored width, around the whole
    /// file, and the loader's own.
    fn pieces(file_len: usize) -> Vec<u64> {
        let (r2, r4, n) = ((COLS * 2) as u64, (COLS * 4) as u64, file_len as u64);
        vec![1, 2, 3, r2 - 1, r2, r2 + 1, r4 - 1, r4, r4 + 1, 3 * r4 + 1, n / 2, n - 1, n, n + 1, ROWS_PIECE]
    }

    #[test]
    fn the_operand_is_the_whole_reads_at_every_piece_size() {
        let bytes = file_bytes(ROWS, COLS);
        let p = write("equal", &bytes);
        let mut st = SafeTensorsFile::open(&p).expect("open");
        for name in TENSORS {
            assert_eq!(st.byte_range(name).expect("range").1.start % 2, 1, "the premise: `{name}` starts at an odd offset");
            let want = whole(&mut st, name).expect("finite");
            assert!(want.0.iter().any(|&v| v != 0) && want.1.contains(&ZERO_ROW_EXP), "the premise: `{name}` holds values and a zero row");
            for piece in pieces(bytes.len()) {
                assert!(in_pieces(&mut st, name, piece).as_ref() == Ok(&want), "`{name}` in pieces of {piece} bytes differs from the whole read");
            }
        }
        std::fs::remove_file(&p).expect("remove");
    }

    /// A damaged file fails as the whole read fails, word for word: a word that is not finite (in the first row, in the
    /// last, and in both, where the first is named), a file cut inside the tensor, at its last byte or before it, and
    /// both damages at once, where the read's failure is the one reported.
    #[test]
    fn a_damaged_file_fails_as_the_whole_read_does() {
        let good = file_bytes(ROWS, COLS);
        let p = write("premise", &good);
        let range = SafeTensorsFile::open(&p).expect("open").byte_range("bf16").expect("range").1;
        std::fs::remove_file(&p).expect("remove");
        // The words 0x7f80 (infinity) and 0x7fc1 (not a number), told apart by the message.
        let (first, last) = (range.start + 2, range.end - 2);
        let put = |at: usize, w: u16, b: &mut Vec<u8>| b[at..at + 2].copy_from_slice(&w.to_le_bytes());
        type Case<'a> = (&'a str, Vec<(usize, u16)>, usize, &'a str);
        let n = good.len();
        let cases: Vec<Case> = vec![
            ("first-row", vec![(first, 0x7f80)], n, "bf16: "),
            ("last-row", vec![(last, 0x7fc1)], n, "bf16: "),
            ("both-rows", vec![(first, 0x7f80), (last, 0x7fc1)], n, "bf16: "),
            ("cut-inside", vec![], range.start + 3 * COLS * 2 + 1, "read failed for `bf16`"),
            ("cut-last-byte", vec![], range.end - 1, "read failed for `bf16`"),
            ("cut-before", vec![], range.start, "read failed for `bf16`"),
            ("bad-word-and-cut", vec![(first, 0x7f80)], range.end - 1, "read failed for `bf16`"),
        ];
        for (case, words, len, mark) in cases {
            let mut b = good.clone();
            for (at, w) in words {
                put(at, w, &mut b);
            }
            b.truncate(len);
            let p = write(case, &b);
            let mut st = SafeTensorsFile::open(&p).expect("the header is whole");
            let want = whole(&mut st, "bf16").expect_err("the case is a failure");
            assert!(want.contains(mark), "{case}: the premise: the whole read fails with `{mark}`: {want}");
            for piece in pieces(good.len()) {
                assert_eq!(in_pieces(&mut st, "bf16", piece).expect_err("a failure"), want, "{case}, in pieces of {piece} bytes");
            }
            std::fs::remove_file(&p).expect("remove");
        }
    }

    /// A provider with no local path that records what it is asked for, and stops serving after `serves` reads.
    struct Asked {
        bytes: Vec<u8>,
        asked: Mutex<Vec<(u64, u64)>>,
        serves: usize,
    }

    impl crate::files::CheckpointFiles for Asked {
        fn has(&self, _: &str) -> bool {
            true
        }
        fn len(&self, _: &str) -> crate::Result<u64> {
            Ok(self.bytes.len() as u64)
        }
        fn read(&self, _: &str, start: u64, len: u64) -> crate::Result<Vec<u8>> {
            let mut asked = self.asked.lock().expect("the list");
            if asked.len() >= self.serves {
                return Err("no source serves it".into());
            }
            asked.push((start, start + len));
            Ok(self.bytes[start as usize..(start + len) as usize].to_vec())
        }
    }

    /// The ranges asked for tile the tensor once, in order, and are cut only at multiples of the piece: a provider that
    /// reads in groups dividing the piece fetches exactly the groups one whole read fetches. A provider that fails at any
    /// of them is an error, never a shorter operand.
    #[test]
    fn a_fetched_tensor_is_asked_for_once_and_a_failed_piece_is_an_error() {
        let bytes = file_bytes(ROWS, COLS);
        let open = |serves: usize| {
            let files = Arc::new(Asked { bytes: bytes.clone(), asked: Mutex::new(Vec::new()), serves });
            let st = SafeTensorsFile::open_in(&(Arc::clone(&files) as Arc<dyn crate::files::CheckpointFiles>), "x.safetensors").expect("the header");
            (files, st)
        };
        for name in TENSORS {
            for piece in [1u64, 7, 64, 100, bytes.len() as u64, ROWS_PIECE] {
                let (files, mut st) = open(usize::MAX);
                let range = st.byte_range(name).expect("range").1;
                let header = files.asked.lock().expect("the list").len();
                in_pieces(&mut st, name, piece).expect("served");
                let asked = files.asked.lock().expect("the list")[header..].to_vec();
                assert_eq!((asked[0].0, asked[asked.len() - 1].1), (range.start as u64, range.end as u64), "`{name}`, {piece}: the tensor's own span");
                assert!(asked.windows(2).all(|w| w[0].1 == w[1].0 && w[0].1 % piece == 0), "`{name}`, {piece}: cut elsewhere, or a byte asked for twice: {asked:?}");
                for k in [0, asked.len() / 2, asked.len() - 1] {
                    let (_, mut st) = open(header + k);
                    let e = in_pieces(&mut st, name, piece).expect_err("a piece was not served");
                    assert!(e.contains("read failed") && e.contains("no source serves it"), "`{name}`, {piece}, piece {k}: {e}");
                }
            }
        }
    }

    /// The loader's piece is whole groups of a fetching referee's (1 MiB, `kanonic_commit`): the bytes a referee fetches for
    /// a tensor do not depend on the cut.
    #[test]
    fn the_loaders_piece_is_a_multiple_of_a_mebibyte() {
        assert!(ROWS_PIECE > 0 && ROWS_PIECE % (1 << 20) == 0);
    }

    /// Every 2-D tensor the loader reads by rows, in the real shards present under `out/k31-real/shards`: the operand is the
    /// whole read's.
    #[test]
    #[ignore = "reads the real checkpoint's shards (about 7 GB of memory)"]
    fn the_real_shards_load_as_the_whole_read_does() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../out/k31-real/shards");
        let mut files: Vec<_> = std::fs::read_dir(&dir).expect("the directory").map(|e| e.expect("entry").path()).filter(|p| p.extension().is_some_and(|x| x == "safetensors")).collect();
        files.sort();
        let (mut tensors, mut cut, mut values) = (0usize, 0usize, 0usize);
        for f in &files {
            let mut st = SafeTensorsFile::open(f).expect("open");
            let names: Vec<String> = st.names().map(str::to_string).collect();
            for raw in names {
                let Some(canon) = canonical_name(&raw) else { continue };
                let (info, range) = st.byte_range(&raw).expect("info");
                if info.shape.len() != 2 || info.dtype == Dtype::U8 || is_expert_tensor(&canon) || is_a_log(&canon) {
                    continue;
                }
                let got = in_pieces(&mut st, &raw, ROWS_PIECE).expect("loads");
                assert!(got == whole(&mut st, &raw).expect("loads"), "`{raw}` differs from the whole read");
                tensors += 1;
                values += got.0.len();
                let pieces = (range.end as u64 - 1) / ROWS_PIECE - range.start as u64 / ROWS_PIECE + 1;
                cut += usize::from(pieces > 1);
                if canon == "lm_head.weight" {
                    println!("the head: {:?}, {pieces} pieces, equal", info.shape);
                }
            }
        }
        assert!(tensors > 0 && cut > 0, "the premise: a tensor is cut");
        println!("{} files, {tensors} tensors ({cut} of more than one piece), {values} values: all equal", files.len());
    }
}
