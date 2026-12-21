//! Load-time qualification: before a device serves a caller, it runs the pinned known-answer vectors through the
//! kernels it will run for that caller, and every output must be the machine's.
//!
//! **The corpus** is the nine vector sets `tests/exact.rs` writes from the machine's own functions
//! (`<set>_vectors.bin`). [`MANIFEST`] is their versioned list, compiled in: each set's BLAKE3 digest, its length and
//! what each kernel must compare in it. [`Corpus::open`] takes a directory and returns bytes only after every set is
//! present, of its length and of its digest; nothing is parsed before that. The source tree holds the nine files
//! under [`CORPUS_DIR`], and a test holds that folder to the manifest (`the_tree_holds_the_corpus_of_the_manifest`).
//!
//! **The runner** ([`qualify`]) goes through [`Device`], the methods the backend itself calls, so the symbols it
//! exercises are the ones that will serve. A value that differs is an error naming the set, the kernel, the record and
//! the field. A device or driver failure is an error too. What each kernel compared is returned as [`Coverage`], and
//! [`Qualified::require`] holds it to pinned counts: a kernel that compared nothing, or another number of records
//! than pinned, is not qualified.
//!
//! What this does not establish: a kernel's exactness beyond these records; the FP64 route, which keeps its own
//! first-use comparison against the integer kernels; and anything the coverage does not list.

use std::cell::{Cell, RefCell};
use std::path::Path;
use std::time::Instant;
use kanonic_machine::lut::Luts;
use kanonic_machine::sites::Sites;
use kanonic_machine::ops::RawRows;
use kanonic_machine::state::{MLA_KPASS_GRID, MLA_V_GRID, P_GRID};
use kanonic_machine::ops::{kf19_scale_q115, RMS_EPS_DEN, RMS_EPS_E_MIN, RMS_OUT_GRID};
use crate::backend::{af1b_obs_to_sites, bytes_of, cache_row_obs_to_sites, dense_batch, gate_obs_to_sites, Dense, k8_obs_to_sites, k9_obs_to_sites,
                     kv_obs_to_sites, vec_of, Af1Obs, Buf, CudaDevice, Device, K2mParts, K3pdaItem,
                     KdaPrepBufs, KdaPrepConsts, MidPasses, MidWork, Strided, K9_OBS, MID_STATS};
use crate::vectors::{read, read_af1b, Af1Batch, In, Record, K1, K2, K3};

/// The manifest's version: it changes when a set, a digest or a pinned count does.
pub const MANIFEST_VERSION: u32 = 12;

/// Where the source tree holds the corpus, from the repository root: one folder a machine (`k3q` is this one). It is
/// what `--gpu-test-vectors` is given. No test writes there: a changed corpus is a commit of the files with the
/// manifest.
pub const CORPUS_DIR: &str = "k3q/gpu-test-vectors";

/// One set of the corpus: `<set>_vectors.bin`, its plain BLAKE3 digest (hex) and its length in bytes.
pub struct Entry {
    pub set: &'static str,
    pub blake3: &'static str,
    pub bytes: u64,
}

/// The nine sets a device is qualified on, in the order they run.
pub const MANIFEST: [Entry; 9] = [
    Entry { set: "exact", blake3: "aede3f14e7597edcc5807543359d9a706ef4107d5e7f39ec20bec48856dccf91", bytes: 23_800_231 },
    Entry { set: "af1b", blake3: "3f8c02197b9cb15a619a7f65a594b513ad75337fd2839f8b81d9d910d41d5492", bytes: 3_787_428 },
    Entry { set: "norm", blake3: "e90969f826657ae86444232c69bb44634c54664fe5e842ba643cd9409ca81ace", bytes: 1_654_395 },
    Entry { set: "dense", blake3: "11f3737d1a6406c1d66837c5202ff09d679ca943442c7f4b9d5db9201b2d74f3", bytes: 1_046_037 },
    Entry { set: "kprep", blake3: "d1d13fe87e7b21af5cfcb9ec484c57a3f3e43ad1345ba5f4545453e08d2e1341", bytes: 1_171_427 },
    Entry { set: "mix", blake3: "e80421c2d9a02dec8e64e66f2ce9c9dee6b7f46dca20974f0366de4484c43768", bytes: 764_409 },
    Entry { set: "moe", blake3: "d2bb99f3a696226fa7023d03d0e5b72e8db658f9c6d932e35d8816b1ec835eaa", bytes: 1_394_546 },
    Entry { set: "mla", blake3: "a8226e7f296682aea86fb52a2de7240b0ff08eb6e0b5d3c962c4b898baa78479", bytes: 3_267_758 },
    Entry { set: "dsa", blake3: "1e117e866095140ff8b6c3d3c4c4c1a7c674db03a6195f04a43456b8871e4e32", bytes: 2_277_444 },
];

/// What a card must compare, kernel by kernel: `(set, kernel, count)`, the count in the kernel's own unit (rows for a
/// product, positions for the DSA scores, vectors or records otherwise; a multi-block kernel once a block count, four
/// block counts a record). A device is admitted on exactly this coverage: a kernel that compared nothing or another
/// count, and a kernel that is not listed, are refusals.
pub const PINS: [(&str, &str, u64); 52] = [
    ("exact", "K1", 14_664),
    ("exact", "K1C", 2_815_488),
    ("exact", "K1M", 3_636_672),
    ("exact", "K2M", 1_748),
    ("exact", "K2F", 1_748),
    ("exact", "K2FR", 1_748),
    ("exact", "K22", 3_496),
    ("exact", "K22C", 1_568),
    ("exact", "K3A", 2_432),
    ("exact", "K3PDA", 2_432),
    ("exact", "K3PDA8", 2_432),
    ("exact", "K3PDAS", 14_592),
    ("exact", "K3PDAM", 2_432),
    ("af1b", "K2B", 36),
    ("af1b", "K2MB", 144),
    ("af1b", "K2FB", 144),
    ("af1b", "K2M", 144),
    ("af1b", "K2F", 144),
    ("af1b", "K2FR", 144),
    ("norm", "K8", 40),
    ("norm", "KNM", 160),
    ("dense", "K5D", 33),
    ("dense", "grids", 33),
    ("dense", "KGRB", 66),
    ("dense", "K5M", 132),
    ("kprep", "K9", 7),
    ("kprep", "K6", 9),
    ("kprep", "K6P", 9),
    ("kprep", "K24", 5),
    ("mix", "K11", 9),
    ("mix", "K11M", 36),
    ("mix", "K11MB", 72),
    ("mix", "K12", 6),
    ("mix", "K12B", 48),
    ("moe", "K13", 6),
    ("moe", "K13M", 24),
    ("moe", "K13F", 24),
    ("moe", "K13MB", 48),
    ("moe", "K14", 8),
    ("moe", "K14M", 32),
    ("moe", "K14MB", 64),
    ("moe", "K15", 5),
    ("moe", "K15M", 20),
    ("moe", "K15MB", 40),
    ("moe", "K17", 5),
    ("moe", "KNM (AF1 input)", 20),
    ("moe", "KNMB", 40),
    ("moe", "K16", 4),
    ("moe", "K16B", 32),
    ("mla", "K18", 8),
    ("mla", "K23", 32),
    ("dsa", "K19", 10_301),
];

/// The kernels of [`PINS`] only a device with a batched dense kernel runs (its `k1_many` answers): a card. The host
/// device has none, so it compares nothing under these names and is never admitted on [`PINS`].
pub const BATCHED_DENSE: [&str; 2] = ["K1C", "K1M"];

/// The corpus, authenticated: each set's bytes, in the manifest's order.
pub struct Corpus {
    sets: Vec<Vec<u8>>,
}

impl Corpus {
    /// Every set of the manifest from `dir`, or the first reason one is not usable: absent, of another length (told
    /// from the file's metadata before it is read, and again from what was read), or of another digest.
    pub fn open(dir: &Path) -> Result<Corpus, String> {
        let mut sets = Vec::with_capacity(MANIFEST.len());
        for e in &MANIFEST {
            let path = dir.join(format!("{}_vectors.bin", e.set));
            let what = format!("the {} vectors ({})", e.set, path.display());
            let meta = std::fs::metadata(&path).map_err(|err| format!("{what}: missing: {err}"))?;
            if meta.len() != e.bytes {
                return Err(format!("{what}: {} bytes, the manifest's set is {}", meta.len(), e.bytes));
            }
            let bytes = std::fs::read(&path).map_err(|err| format!("{what}: {err}"))?;
            sets.push(Self::authenticate(e, bytes).map_err(|err| format!("{what}: {err}"))?);
        }
        Ok(Corpus { sets })
    }

    /// One set's bytes against its entry: the length, then the digest.
    fn authenticate(e: &Entry, bytes: Vec<u8>) -> Result<Vec<u8>, String> {
        if bytes.len() as u64 != e.bytes {
            return Err(format!("{} bytes read, the manifest's set is {}", bytes.len(), e.bytes));
        }
        let digest = blake3::hash(&bytes).to_hex();
        if digest.as_str() != e.blake3 {
            return Err(format!("digest {digest}, the manifest's is {} (manifest version {MANIFEST_VERSION})", e.blake3));
        }
        Ok(bytes)
    }

    fn set(&self, name: &str) -> &[u8] {
        let i = MANIFEST.iter().position(|e| e.set == name).expect("a set of the manifest");
        &self.sets[i]
    }
}

/// What one kernel compared in one set: the unit is the kernel's own (rows for a product, vectors for a store).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Coverage {
    pub set: &'static str,
    pub kernel: &'static str,
    pub compared: u64,
}

/// A device that passed: what ran, how many values were read back from it and compared, and how long it took (never
/// part of a timed span).
#[derive(Debug)]
pub struct Qualified {
    pub device: String,
    pub coverage: Vec<Coverage>,
    pub readbacks: u64,
    pub seconds: f64,
}

impl Qualified {
    /// The coverage is exactly `pins`: every pinned kernel compared its pinned count, and nothing else ran. A kernel
    /// that compared nothing, a missing one and an unlisted one are each named.
    pub fn require(&self, pins: &[(&str, &str, u64)]) -> Result<(), String> {
        for &(set, kernel, want) in pins {
            match self.coverage.iter().find(|c| c.set == set && c.kernel == kernel) {
                None => return Err(format!("{set}: kernel {kernel} compared nothing ({want} pinned)")),
                Some(c) if c.compared != want => return Err(format!("{set}: kernel {kernel} compared {}, {want} pinned", c.compared)),
                Some(_) => {}
            }
        }
        if let Some(c) = self.coverage.iter().find(|c| !pins.iter().any(|&(s, k, _)| s == c.set && k == c.kernel)) {
            return Err(format!("{}: kernel {} compared {} and is not pinned", c.set, c.kernel, c.compared));
        }
        Ok(())
    }
}

/// One run: the device, the buffers of the record in hand, and the coverage so far.
struct Run<'a, D: Device> {
    dev: &'a D,
    set: &'static str,
    bufs: RefCell<Vec<Buf>>,
    /// The set's own buffers (its tables), kept across its records.
    kept: RefCell<Vec<Buf>>,
    coverage: RefCell<Vec<Coverage>>,
    /// The readbacks so far, over the whole run, and the one the wrong-answer control alters.
    readbacks: &'a Cell<u64>,
    wrong_readback: Option<u64>,
    /// Where each record a kernel ran ended in the set's bytes, in the order they ran.
    record_ends: RefCell<Vec<usize>>,
}

impl<D: Device> Run<'_, D> {
    /// A zeroed buffer of `bytes` (at least one word, so that an empty record still has an address).
    fn zeros(&self, bytes: usize) -> Buf {
        let n = bytes.max(8);
        let b = self.dev.alloc(n);
        self.bufs.borrow_mut().push(b);
        self.dev.write(b, &vec![0u8; n]);
        b
    }
    fn up<T: Copy>(&self, v: &[T]) -> Buf {
        let data = bytes_of(v);
        let b = self.dev.alloc(data.len().max(8));
        self.bufs.borrow_mut().push(b);
        if !data.is_empty() {
            self.dev.write(b, data);
        }
        b
    }
    /// One buffer readback of `n` values from the device (the unit `Qualified::readbacks` counts). Everything read here
    /// is compared by its caller; the wrong-answer control alters one readback (the low bit of its first byte) between
    /// the device and the comparison.
    fn get<T: Copy + Default>(&self, b: Buf, n: usize) -> Vec<T> {
        let mut bytes = self.dev.read(b, n * std::mem::size_of::<T>());
        let k = self.readbacks.get() + 1;
        self.readbacks.set(k);
        if self.wrong_readback == Some(k) {
            if let Some(first) = bytes.first_mut() {
                *first ^= 1;
            }
        }
        vec_of(&bytes)
    }
    /// A buffer of the set, kept until the set ends.
    fn keep<T: Copy>(&self, v: &[T]) -> Buf {
        let b = self.up(v);
        self.bufs.borrow_mut().pop();
        self.kept.borrow_mut().push(b);
        b
    }
    /// Frees the record's buffers, last first.
    fn release(&self) {
        let bufs: Vec<Buf> = self.bufs.borrow_mut().drain(..).collect();
        for b in bufs.into_iter().rev() {
            self.dev.free(b);
        }
    }
    /// Frees the set's kept buffers.
    fn release_kept(&self) {
        let bufs: Vec<Buf> = self.kept.borrow_mut().drain(..).collect();
        for b in bufs.into_iter().rev() {
            self.dev.free(b);
        }
    }
    /// A kernel's record was read up to byte `end` of the set.
    fn record_ends(&self, end: usize) {
        let mut ends = self.record_ends.borrow_mut();
        if ends.last() != Some(&end) {
            ends.push(end);
        }
    }
    fn compared(&self, kernel: &'static str, n: u64) {
        let mut c = self.coverage.borrow_mut();
        match c.iter_mut().find(|c| c.set == self.set && c.kernel == kernel) {
            Some(c) => c.compared += n,
            None => c.push(Coverage { set: self.set, kernel, compared: n }),
        }
    }
    /// The refusal for a value that differs: the set, the kernel, the record, the field and its place.
    fn differs(&self, kernel: &str, record: usize, field: &str, at: usize, got: i128, want: i128) -> String {
        format!("{}: kernel {kernel}, record {record}, {field} {at}: the device's {got}, the machine's {want}", self.set)
    }
    fn same<T: Copy + Into<i128> + PartialEq>(&self, kernel: &str, record: usize, field: &str, got: &[T], want: &[T]) -> Result<(), String> {
        if got.len() != want.len() {
            return Err(format!("{}: kernel {kernel}, record {record}, {field}: {} values read, {} in the record", self.set, got.len(), want.len()));
        }
        match got.iter().zip(want).position(|(g, w)| g != w) {
            Some(i) => Err(self.differs(kernel, record, field, i, got[i].into(), want[i].into())),
            None => Ok(()),
        }
    }
}

/// K1 on one record: the rows' dots; then the same rows over a chunk of activations, where the device has a batched
/// kernel: K1M at 2 to 16 (each length is its own instance of the kernel) and at 17, 33 and 63 (its launches in
/// pieces of 16: a second piece's offset, a last piece of one activation by K1, a last piece of 15), and K1C at 64
/// and 128. Activation j is x times (j + 1)(−1)^j, so every activation differs from every other and each slot's
/// dot is the record's times that factor, exactly: a kernel that writes a token's dot into another token's slot differs.
fn k1_record<D: Device>(r: &Run<D>, i: usize, v: &K1) -> Result<(), String> {
    if let Some(row) = (0..v.rows).find(|&row| v.e_rows[row] + v.x_e != v.grids[row]) {
        return Err(format!("{}: record {i}, row {row}: the record's own grid is not its row's plus its activation's", r.set));
    }
    let (q, x, d) = (r.up(&v.q), r.up(&v.x), r.zeros(8 * v.rows));
    r.dev.k1(q, x, v.rows, v.cols, d);
    r.dev.sync();
    r.same("K1", i, "dot", &r.get::<i64>(d, v.rows), &v.dots)?;
    r.compared("K1", v.rows as u64);
    let lengths = (2..=16usize).chain([17, 33, 63]).map(|t| (t, Dense::K1M, "K1M")).chain([(64, Dense::K1C, "K1C"), (128, Dense::K1C, "K1C")]);
    let factor = |j: usize| -> i64 { if j % 2 == 0 { j as i64 + 1 } else { -(j as i64 + 1) } };
    for (t, dense, kernel) in lengths {
        if dense_batch(t).map(|(k, _)| k) != Some(dense) {
            return Err(format!("{}: a chunk of {t} activations no longer takes {kernel}: the runner's chunk lengths are stale", r.set));
        }
        let mut xt: Vec<i32> = Vec::with_capacity(t * v.x.len());
        for j in 0..t {
            for &e in &v.x {
                xt.push(i32::try_from(e as i64 * factor(j)).map_err(|_| format!("{}: record {i}: activation {e} times {} leaves i32", r.set, factor(j)))?);
            }
        }
        let (xb, db) = (r.up(&xt), r.zeros(8 * t * v.rows));
        if r.dev.k1_many(q, xb, v.rows, v.cols, t, db).is_none() {
            continue;
        }
        r.dev.sync();
        let got = r.get::<i64>(db, t * v.rows);
        for j in 0..t {
            let want: Vec<i64> = v.dots.iter().map(|&dot| dot * factor(j)).collect();
            r.same(kernel, i, "dot of the scaled activation", &got[j * v.rows..(j + 1) * v.rows], &want)
                .map_err(|e| format!("{e} (activation {j} of {t}, factor {})", factor(j)))?;
        }
        r.compared(kernel, (t * v.rows) as u64);
    }
    Ok(())
}

/// The AF1 store's observation buffers for `vecs` vectors, zeroed.
fn af1_obs<D: Device>(r: &Run<D>, vecs: usize) -> Af1Obs {
    Af1Obs { base: r.zeros(4 * vecs), sat: r.zeros(8 * vecs), amax_lo: r.zeros(8 * vecs), amax_hi: r.zeros(8 * vecs), gmin: r.zeros(4 * vecs), errs: r.zeros(4 * vecs) }
}

/// What a store left, against the record: the values and the bases from the device's buffers; the saturations, the
/// amax and the least grid from its observation words and its error flags (a device that launches), or from the
/// `Sites` it returned (a device that computes on the host), compared with the `Sites` the record's words make
/// through the backend's own conversion.
#[allow(clippy::too_many_arguments)]
fn af1_outcome<D: Device>(r: &Run<D>, kernel: &str, i: usize, sites: Option<Sites>, out: Buf, obs: &Af1Obs, n: usize,
                          want: &[i32], want_obs: &[(i32, u64, u64, u64, i32)]) -> Result<(), String> {
    let vecs = want_obs.len();
    r.dev.sync();
    r.same(kernel, i, "value", &r.get::<i32>(out, vecs * n), want)?;
    let bases: Vec<i32> = want_obs.iter().map(|o| o.0).collect();
    r.same(kernel, i, "base of vector", &r.get::<i32>(obs.base, vecs), &bases)?;
    match sites {
        None => {
            r.same(kernel, i, "error flag of vector", &r.get::<i32>(obs.errs, vecs), &vec![0i32; vecs])?;
            let word = |b: Buf| r.get::<u64>(b, vecs).into_iter().map(|w| w as i128).collect::<Vec<i128>>();
            let pick = |f: fn(&(i32, u64, u64, u64, i32)) -> i128| want_obs.iter().map(f).collect::<Vec<i128>>();
            r.same(kernel, i, "saturations of vector", &word(obs.sat), &pick(|o| o.1 as i128))?;
            r.same(kernel, i, "amax (low word) of vector", &word(obs.amax_lo), &pick(|o| o.2 as i128))?;
            r.same(kernel, i, "amax (high word) of vector", &word(obs.amax_hi), &pick(|o| o.3 as i128))?;
            r.same(kernel, i, "least grid of vector", &r.get::<i32>(obs.gmin, vecs), &want_obs.iter().map(|o| o.4).collect::<Vec<i32>>())
        }
        Some(got) => {
            let mut want_sites = Sites::new();
            for &(_, sat, lo, hi, gmin) in want_obs {
                af1b_obs_to_sites(sat, lo, hi, gmin, &mut want_sites);
            }
            let (g, w) = (format!("{got:?}"), format!("{want_sites:?}"));
            if g != w {
                return Err(format!("{}: kernel {kernel}, record {i}: the device's observation {g}, the machine's {w}", r.set));
            }
            Ok(())
        }
    }
}

/// The block counts a multi-block store runs at: one block, two, seven (it does not divide the widths) and 64.
const MULTI_G: [usize; 4] = [1, 2, 7, 64];

/// The two multi-block stores a card runs, each under its name: K2M / K2MB's three launches, then K2F / K2FB's one
/// (`Device::set_fused_store`; the fused one is the default and stays set after the qualification).
const STORES: [(bool, &str, &str); 2] = [(false, "K2M", "K2MB"), (true, "K2F", "K2FB")];

/// One vector's store through K2M and K2F at every block count of [`MULTI_G`].
fn k2m_vector<D: Device>(r: &Run<D>, i: usize, dots: &[i64], grids: &[i32], want: &[i32], want_obs: (i32, u64, u64, u64, i32)) -> Result<(), String> {
    let n = dots.len();
    let (d, g) = (r.up(dots), r.up(grids));
    for (fused, kernel, _) in STORES {
        r.dev.set_fused_store(fused);
        for blocks in MULTI_G {
            let parts = K2mParts { found: r.zeros(4 * blocks), gmin: r.zeros(4 * blocks), lo: r.zeros(8 * blocks), hi: r.zeros(8 * blocks) };
            let (out, obs) = (r.zeros(4 * n), af1_obs(r, 1));
            let sites = r.dev.k2m(d, g, n, blocks, &parts, out, &obs);
            af1_outcome(r, kernel, i, sites, out, &obs, n, want, &[want_obs]).map_err(|e| format!("{e} (at {blocks} blocks)"))?;
            r.compared(kernel, 1);
        }
    }
    let (er, gb) = get_rows_form(r, grids);
    for blocks in MULTI_G {
        let parts = K2mParts { found: r.zeros(4 * blocks), gmin: r.zeros(4 * blocks), lo: r.zeros(8 * blocks), hi: r.zeros(8 * blocks) };
        let (out, obs, scratch) = (r.zeros(4 * n), af1_obs(r, 1), r.zeros(4 * n));
        let sites = r.dev.k2m_rows(d, er, gb, scratch, n, blocks, &parts, out, &obs);
        af1_outcome(r, "K2FR", i, sites, out, &obs, n, want, &[want_obs]).map_err(|e| format!("{e} (at {blocks} blocks)"))?;
        r.compared("K2FR", 1);
    }
    Ok(())
}

/// A store's grids in the rows form K2FR reads: each grid minus 37 as the row exponents, and 37 as the base, both on
/// the device (the base any value: the grids are their sum).
fn get_rows_form<D: Device>(r: &Run<D>, grids: &[i32]) -> (Buf, Buf) {
    let er: Vec<i32> = grids.iter().map(|&g| g - 37).collect();
    (r.up(&er), r.up(&[37i32]))
}

/// The exact set's K2 record: one vector stored as AF1. The record holds the values, the base and the saturations;
/// the amax and the least grid are not in it, so the store runs through K2M (its base, values, saturations and error
/// flag compared; a device that computes on the host has its saturations compared).
fn k2_record<D: Device>(r: &Run<D>, i: usize, v: &K2) -> Result<(), String> {
    let n = v.dots.len();
    let (d, g) = (r.up(&v.dots), r.up(&v.grids));
    for (fused, kernel, _) in STORES {
        r.dev.set_fused_store(fused);
        for blocks in MULTI_G {
            let parts = K2mParts { found: r.zeros(4 * blocks), gmin: r.zeros(4 * blocks), lo: r.zeros(8 * blocks), hi: r.zeros(8 * blocks) };
            let (out, obs) = (r.zeros(4 * n), af1_obs(r, 1));
            let sites = r.dev.k2m(d, g, n, blocks, &parts, out, &obs);
            r.dev.sync();
            let at = |e: String| format!("{e} (at {blocks} blocks)");
            r.same(kernel, i, "value", &r.get::<i32>(out, n), &v.vals).map_err(at)?;
            r.same(kernel, i, "base", &r.get::<i32>(obs.base, 1), &[v.base]).map_err(at)?;
            let sat = match sites {
                Some(s) => s.af1_store_sat,
                None => {
                    r.same(kernel, i, "error flag", &r.get::<i32>(obs.errs, 1), &[0]).map_err(at)?;
                    r.get::<u64>(obs.sat, 1)[0]
                }
            };
            r.same(kernel, i, "saturations", &[sat as i128], &[v.sat as i128]).map_err(at)?;
            r.compared(kernel, 1);
        }
    }
    // The rows form (K2FR on a card's fused stores): the same record, its grids as row exponents and a base.
    let (er, gb) = get_rows_form(r, &v.grids);
    for blocks in MULTI_G {
        let parts = K2mParts { found: r.zeros(4 * blocks), gmin: r.zeros(4 * blocks), lo: r.zeros(8 * blocks), hi: r.zeros(8 * blocks) };
        let (out, obs, scratch) = (r.zeros(4 * n), af1_obs(r, 1), r.zeros(4 * n));
        let sites = r.dev.k2m_rows(d, er, gb, scratch, n, blocks, &parts, out, &obs);
        r.dev.sync();
        let at = |e: String| format!("{e} (at {blocks} blocks)");
        r.same("K2FR", i, "value", &r.get::<i32>(out, n), &v.vals).map_err(at)?;
        r.same("K2FR", i, "base", &r.get::<i32>(obs.base, 1), &[v.base]).map_err(at)?;
        let sat = match sites {
            Some(s) => s.af1_store_sat,
            None => {
                r.same("K2FR", i, "error flag", &r.get::<i32>(obs.errs, 1), &[0]).map_err(at)?;
                r.get::<u64>(obs.sat, 1)[0]
            }
        };
        r.same("K2FR", i, "saturations", &[sat as i128], &[v.sat as i128]).map_err(at)?;
        r.compared("K2FR", 1);
    }
    kv_record(r, i, v, d, g)
}

/// K22 (the MLA cache's fixed-base stores) on a K2 record's dots and grids, as one head of k values and v values split at
/// half, and as one head of k values alone (the v maximum's word must stay 0), at every block count of [`MULTI_G`]: every
/// value, the wide copy, and the four words, held to the machine's own store (`Model::store_kv`, the append's: its
/// values and its Sites).
fn kv_record<D: Device>(r: &Run<D>, i: usize, v: &K2, d: Buf, g: Buf) -> Result<(), String> {
    let n = v.dots.len();
    for (dn, dvh) in [(n - n / 2, n / 2), (n, 0)] {
        let kv = RawRows { dots: v.dots.clone(), grids: v.grids.clone() };
        let mut want_sites = Sites::new();
        let (wk, wv) = kanonic_machine::model::Model::store_kv(&kv, 1, dn, dvh, &mut want_sites, true);
        let want_wide: Vec<i64> = wk.iter().map(|&x| x as i64).collect();
        for blocks in MULTI_G {
            let at = |e: String| format!("{e} (at {blocks} blocks, {dn} + {dvh})");
            let (ok_, ov, ow, words) = (r.zeros(4 * dn), r.zeros(4 * dvh), r.zeros(8 * dn), r.zeros(32));
            let sites = r.dev.kv_store(d, g, 1, dn, dvh, MLA_KPASS_GRID, MLA_V_GRID, ok_, ov, ow, blocks, words);
            r.dev.sync();
            r.same("K22", i, "k value", &r.get::<i32>(ok_, dn), &wk).map_err(at)?;
            if dvh > 0 {
                r.same("K22", i, "v value", &r.get::<i32>(ov, dvh), &wv).map_err(at)?;
            }
            r.same("K22", i, "wide k value", &r.get::<i64>(ow, dn), &want_wide).map_err(at)?;
            let got = match sites {
                Some(s) => s,
                None => {
                    let w = r.get::<u64>(words, 4);
                    if dvh == 0 {
                        r.same("K22", i, "v maximum's word (no v value)", &[w[1] as i128], &[0]).map_err(at)?;
                    }
                    let mut s = Sites::new();
                    kv_obs_to_sites(&w, dn > 0, dvh > 0, &mut s);
                    s
                }
            };
            let (gs, ws) = (format!("{got:?}"), format!("{want_sites:?}"));
            if gs != ws {
                return Err(at(format!("{}: kernel K22, record {i}: the device's observation {gs}, the machine's {ws}", r.set)));
            }
            r.compared("K22", 1);
        }
        if dvh == 0 {
            continue;
        }
        // The cache row's form of the same split (c_kv | k_rot on the cache grid): held to `Model::store_cache_row`.
        let mut want_sites = Sites::new();
        let (wc, wr) = kanonic_machine::model::Model::store_cache_row(&kv, dn, dvh, &mut want_sites);
        let want_wide: Vec<i64> = wc.iter().map(|&x| x as i64).collect();
        for blocks in MULTI_G {
            let at = |e: String| format!("{e} (at {blocks} blocks, the cache row {dn} + {dvh})");
            let (oc, orot, ow, words) = (r.zeros(4 * dn), r.zeros(4 * dvh), r.zeros(8 * dn), r.zeros(32));
            let sites = r.dev.cache_row_store(d, g, dn, dvh, oc, ow, orot, blocks, words);
            r.dev.sync();
            r.same("K22C", i, "c_kv value", &r.get::<i32>(oc, dn), &wc).map_err(at)?;
            r.same("K22C", i, "k_rot value", &r.get::<i32>(orot, dvh), &wr).map_err(at)?;
            r.same("K22C", i, "wide c_kv value", &r.get::<i64>(ow, dn), &want_wide).map_err(at)?;
            let got = match sites {
                Some(s) => s,
                None => {
                    let w = r.get::<u64>(words, 4);
                    let mut s = Sites::new();
                    cache_row_obs_to_sites(&w, &mut s);
                    s
                }
            };
            let (gs, ws) = (format!("{got:?}"), format!("{want_sites:?}"));
            if gs != ws {
                return Err(at(format!("{}: kernel K22C, record {i}: the device's observation {gs}, the machine's {ws}", r.set)));
            }
            r.compared("K22C", 1);
        }
    }
    Ok(())
}

/// The nibble of one doubled E2M1 value (bit 3 the sign), or `None` when the value is not one.
fn pack_code(c: i8) -> Option<u8> {
    const LEVELS: [i8; 8] = [0, 1, 2, 3, 4, 6, 8, 12];
    let i = LEVELS.iter().position(|&l| l == c.unsigned_abs() as i8)? as u8;
    Some(if c < 0 { i | 8 } else { i })
}

/// K3 on one record, its codes a byte each and then packed two to a byte as a checkpoint ships them: the rows' dots
/// and accumulator grids, through the kernels a layer's experts run on: K3A (doubled codes; it also folds the rows'
/// alignment into two words) and K3PDA (packed codes, the activation as its three byte planes, which
/// the planes kernel makes first). Their dots and accumulator grids are the record's. The record holds no alignment
/// words, so those are compared between the three kernels only: they must agree, and that is not an anchor to the
/// machine. A record whose codes are not all E2M1 values cannot be packed, and that is a refusal.
/// A K3 record's codes packed two to a byte, as a checkpoint ships them; a code that is not an E2M1 value is a refusal.
fn get_packed_codes<D: Device>(r: &Run<D>, i: usize, v: &K3) -> Result<Vec<u8>, String> {
    v.codes.chunks(2).map(|p| Some(pack_code(p[0])? | (pack_code(*p.get(1)?)? << 4))).collect::<Option<_>>()
        .ok_or(format!("{}: record {i}: its codes are not all E2M1 values", r.set))
}

/// Returns the record's alignment words, on which its two aligning kernels agreed.
fn k3_record<D: Device>(r: &Run<D>, i: usize, v: &K3) -> Result<(u32, u64), String> {
    if v.cols / 32 > 512 {
        return Err(format!("{}: record {i}: width {} is over the kernel's 512 blocks", r.set, v.cols));
    }
    let packed = get_packed_codes(r, i, v)?;
    let (ws, ah, xs) = (r.up(&v.w_se), r.up(&v.ahat), r.up(&v.x_se));
    if v.cols % 4 != 0 || v.cols > 32 * 256 {
        return Err(format!("{}: record {i}: width {} is not one the plane kernel takes", r.set, v.cols));
    }
    let mut words: Option<(u32, u64)> = None;
    for kernel in ["K3A", "K3PDA"] {
        let (d, ea, spread, hits) = (r.zeros(8 * v.rows), r.zeros(4 * v.rows), r.zeros(8), r.zeros(8));
        match kernel {
            "K3A" => r.dev.k3a(r.up(&v.codes), ws, ah, xs, v.rows, v.cols, d, ea, spread, hits),
            _ => {
                let planes = r.zeros(3 * v.cols);
                r.dev.planes(ah, v.cols, 1, planes);
                r.dev.k3pda(r.up(&packed), ws, planes, xs, v.rows, v.cols, d, ea, spread, hits)
            }
        }
        r.dev.sync();
        r.same(kernel, i, "dot", &r.get::<i64>(d, v.rows), &v.dots)?;
        r.same(kernel, i, "accumulator grid", &r.get::<i32>(ea, v.rows), &v.e_acc)?;
        let got = (r.get::<u32>(spread, 1)[0], r.get::<u64>(hits, 1)[0]);
        match words {
            None => words = Some(got),
            Some(first) if first != got => {
                return Err(format!("{}: kernel {kernel}, record {i}, alignment words: the device's {got:?}, and K3A's on the same rows {first:?}", r.set));
            }
            Some(_) => {}
        }
        r.compared(kernel, v.rows as u64);
    }
    // K3PDA's two-plane form (a group of 32 blocks whose every Â is a multiple of 8): the record's Â, each clamped to
    // ±32,639 and times 8, so every group qualifies; the record holds no dots for it, so K3PDA is held to K3A on the same
    // rows (K3A just held to the record). A device that never marks a group (the host's) sums three planes and agrees.
    let a8: Vec<i32> = v.ahat.iter().map(|&a| a.clamp(-32_639, 32_639) * 8).collect();
    let ah8 = r.up(&a8);
    let (d8, e8, dk, ek, s8, h8, sk, hk) = (r.zeros(8 * v.rows), r.zeros(4 * v.rows), r.zeros(8 * v.rows), r.zeros(4 * v.rows),
                                            r.zeros(8), r.zeros(8), r.zeros(8), r.zeros(8));
    let planes = r.zeros(3 * v.cols);
    r.dev.planes(ah8, v.cols, 1, planes);
    r.dev.k3pda(r.up(&packed), ws, planes, xs, v.rows, v.cols, d8, e8, s8, h8);
    r.dev.k3a(r.up(&v.codes), ws, ah8, xs, v.rows, v.cols, dk, ek, sk, hk);
    r.dev.sync();
    r.same("K3PDA8", i, "dot (against K3A)", &r.get::<i64>(d8, v.rows), &r.get::<i64>(dk, v.rows))?;
    r.same("K3PDA8", i, "accumulator grid (against K3A)", &r.get::<i32>(e8, v.rows), &r.get::<i32>(ek, v.rows))?;
    r.same("K3PDA8", i, "alignment words (against K3A)", &[r.get::<u32>(s8, 1)[0] as i128, r.get::<u64>(h8, 1)[0] as i128],
           &[r.get::<u32>(sk, 1)[0] as i128, r.get::<u64>(hk, 1)[0] as i128])?;
    r.compared("K3PDA8", v.rows as u64);
    // K3PDAS: the record as every matrix of a one-expert table, picked by the router's id 0 on the device, in both
    // forms (packed: K3PDA's; doubled codes: K3A's) and both batches. Every dot and grid is the record's.
    let (lpl, sel) = (r.zeros(3 * v.cols), r.up(&[0i32]));
    r.dev.planes(ah, v.cols, 1, lpl);
    for form_packed in [true, false] {
        let codes = if form_packed { r.up(&packed) } else { r.up(&v.codes) };
        let tw: Vec<u64> = (0..3).flat_map(|_| [codes, ws, u64::from(form_packed)]).collect();
        let table = r.up(&tw);
        for which in [0usize, 1] {
            let (d0, e0, d1, e1) = (r.zeros(8 * v.rows), r.zeros(4 * v.rows), r.zeros(8 * v.rows), r.zeros(4 * v.rows));
            let (sp, h, er) = (r.zeros(8), r.zeros(8), r.zeros(8));
            r.dev.k3pda_sel(table, sel, 1, 1, which, v.rows, v.cols, v.rows, lpl, ah, xs, [d0, d1], [e0, e1], sp, h, er);
            r.dev.sync();
            let outs: &[(Buf, Buf)] = if which == 0 { &[(d0, e0), (d1, e1)] } else { &[(d0, e0)] };
            for &(d, e) in outs {
                r.same("K3PDAS", i, "dot", &r.get::<i64>(d, v.rows), &v.dots)?;
                r.same("K3PDAS", i, "accumulator grid", &r.get::<i32>(e, v.rows), &v.e_acc)?;
                r.compared("K3PDAS", v.rows as u64);
            }
            r.same("K3PDAS", i, "error flag", &r.get::<i32>(er, 1), &[0])?;
        }
    }
    Ok(words.expect("two kernels ran"))
}

/// K3PDAM: every K3 record as an item of ONE launch, after a DECOY item 0 (the first record's first
/// row over a ZERO activation, into scratch words: a kernel that gave item 0's activation to every item would zero
/// every real dot). Each record's dots and accumulator grids are the record's; the launch's alignment words are the
/// per-record words folded (the largest spread, the hits summed), as the atomics fold them.
fn k3pdam_records<D: Device>(r: &Run<D>, records: &[(usize, &K3)], words: &[(u32, u64)]) -> Result<(), String> {
    let Some(&(i0, v0)) = records.first() else { return Ok(()) };
    let zero_planes = r.zeros(3 * v0.cols);
    let decoy = K3pdaItem {
        codes: r.up(&get_packed_codes(r, i0, v0)?),
        w_se: r.up(&v0.w_se),
        planes: zero_planes,
        x_se: r.zeros(2 * (v0.cols / 32)),
        rows: 1,
        cols: v0.cols,
        dots: r.zeros(8),
        e_acc: r.zeros(4),
    };
    let mut items = vec![decoy];
    for &(i, v) in records {
        let planes = r.zeros(3 * v.cols);
        r.dev.planes(r.up(&v.ahat), v.cols, 1, planes);
        let (dots, e_acc) = (r.zeros(8 * v.rows), r.zeros(4 * v.rows));
        items.push(K3pdaItem { codes: r.up(&get_packed_codes(r, i, v)?), w_se: r.up(&v.w_se), planes, x_se: r.up(&v.x_se), rows: v.rows, cols: v.cols, dots, e_acc });
    }
    let (spread, hits) = (r.zeros(8), r.zeros(8));
    r.dev.k3pda_many(&items, spread, hits);
    r.dev.sync();
    for (&(i, v), it) in records.iter().zip(&items[1..]) {
        r.same("K3PDAM", i, "dot", &r.get::<i64>(it.dots, v.rows), &v.dots)?;
        r.same("K3PDAM", i, "accumulator grid", &r.get::<i32>(it.e_acc, v.rows), &v.e_acc)?;
        r.compared("K3PDAM", v.rows as u64);
    }
    let want = words.iter().fold((0u32, 0u64), |(s, h), &(ws, wh)| (s.max(ws), h + wh));
    let got = (r.get::<u32>(spread, 1)[0], r.get::<u64>(hits, 1)[0]);
    if got != want {
        return Err(format!("{}: kernel K3PDAM, alignment words over {} records: the device's {got:?}, the records' folded {want:?}", r.set, records.len()));
    }
    Ok(())
}

fn run_exact<D: Device>(r: &Run<D>, bytes: &[u8]) -> Result<(), String> {
    let records = read(bytes).map_err(|e| format!("{}: {e}", r.set))?;
    // The exact set ends with its end tag: its last record ends one byte before.
    r.record_ends(bytes.len() - 1);
    let (mut k3s, mut words) = (Vec::new(), Vec::new());
    for (i, rec) in records.iter().enumerate() {
        let out = match rec {
            Record::K1(v) => k1_record(r, i, v),
            Record::K2(v) => k2_record(r, i, v),
            Record::K3(v) => k3_record(r, i, v).map(|w| {
                k3s.push((i, v));
                words.push(w);
            }),
        };
        r.release();
        out?;
    }
    let out = k3pdam_records(r, &k3s, &words);
    r.release();
    out
}

/// The AF1 set: each batch in one K2B launch (a block a vector), then every vector through K2M.
fn run_af1b<D: Device>(r: &Run<D>, bytes: &[u8]) -> Result<(), String> {
    let batches = read_af1b(bytes).map_err(|e| format!("{}: {e}", r.set))?;
    r.record_ends(bytes.len());
    for (i, Af1Batch { vecs, n, dots, grids, want, obs: want_obs }) in batches.iter().enumerate() {
        let (vecs, n) = (*vecs, *n);
        let out: Result<(), String> = (|| {
            let (d, g, out, obs) = (r.up(dots), r.up(grids), r.zeros(4 * vecs * n), af1_obs(r, vecs));
            let sites = r.dev.to_af1_batch(d, g, n, vecs, out, &obs);
            af1_outcome(r, "K2B", i, sites, out, &obs, n, want, want_obs)?;
            r.compared("K2B", vecs as u64);
            r.release();
            // The whole batch through the multi-block stores (K2MB, then K2FB), every vector over the same number of blocks.
            for (fused, _, kernel) in STORES {
                r.dev.set_fused_store(fused);
                for blocks in MULTI_G {
                    let (d, g, out, obs) = (r.up(dots), r.up(grids), r.zeros(4 * vecs * n), af1_obs(r, vecs));
                    let cells = vecs * blocks;
                    let parts = K2mParts { found: r.zeros(4 * cells), gmin: r.zeros(4 * cells), lo: r.zeros(8 * cells), hi: r.zeros(8 * cells) };
                    let sites = r.dev.k2mb(d, g, n, vecs, blocks, &parts, out, &obs);
                    af1_outcome(r, kernel, i, sites, out, &obs, n, want, want_obs).map_err(|e| format!("{e} (at {blocks} blocks)"))?;
                    r.compared(kernel, vecs as u64);
                    r.release();
                }
            }
            for v in 0..vecs {
                k2m_vector(r, i, &dots[v * n..(v + 1) * n], &grids[v * n..(v + 1) * n], &want[v * n..(v + 1) * n], want_obs[v])
                    .map_err(|e| format!("{e} (vector {v} of the batch)"))?;
                r.release();
            }
            Ok(())
        })();
        r.release();
        out?;
    }
    Ok(())
}

/// A norm's observations as a `Sites` holds them at `site`: the floor count, the bit length of the sum of squares,
/// the `rms_out` saturations and the amax's f64 bits.
fn norm_seen(s: &Sites, site: &str) -> (u64, Option<u32>, u64, Option<u64>) {
    (s.rms_eps_floor, s.norm_isqrt_bits.get(site).copied(), s.fixed_grid_by_site.get("rms_out").copied().unwrap_or(0), s.amax.get(site).map(|v| v.to_bits()))
}

/// The norm set's N records through K8, two heads a launch as the backend launches it: a unit gate, then gates across
/// the range with every seventh far out of it. The normed values are the record's; the gated ones are the machine's
/// `kf19_scale_q115` of them; the observations are the record's (the floor count, the sum of squares, the store's
/// saturations and amax) and the gate's saturations. G and Q records are the header's functions alone, not a kernel's.
fn run_norm<D: Device>(r: &Run<D>, bytes: &[u8]) -> Result<(), String> {
    let bad = |e: String| format!("{}: {e}", r.set);
    let mut f = In { b: bytes, at: 0 };
    if f.take(8).map_err(bad)? != b"K3QNV1\0\0" {
        return Err(format!("{}: not the norm vectors", r.set));
    }
    let mut rec = 0usize;
    loop {
        match f.u8().map_err(bad)? {
            0 => break,
            b'G' => {
                f.take(24).map_err(bad)?;
                continue;
            }
            b'Q' => {
                f.take(32).map_err(bad)?;
                continue;
            }
            b'N' => {}
            t => return Err(format!("{}: unknown record tag {t} at byte {}", r.set, f.at - 1)),
        }
        rec += 1;
        let n = f.u32().map_err(bad)? as usize;
        let (e, e_w, out_grid, eps_e_min) = (f.i32().map_err(bad)?, f.i32().map_err(bad)?, f.i32().map_err(bad)?, f.i32().map_err(bad)?);
        let eps_den = f.u64().map_err(bad)?;
        let (vals, w, want) = (f.i64s(n).map_err(bad)?, f.i16s(n).map_err(bad)?, f.i32s(n).map_err(bad)?);
        let (floor_w, vlo, vhi) = (f.u64().map_err(bad)?, f.u64().map_err(bad)?, f.u64().map_err(bad)?);
        let isqrt_bits = f.u32().map_err(bad)?;
        let sat_w = f.u64().map_err(bad)?;
        let amax_present = f.u8().map_err(bad)? as u64;
        let amax_bits = f.u64().map_err(bad)?;
        r.record_ends(f.at);
        if (out_grid, eps_e_min, eps_den) != (RMS_OUT_GRID, RMS_EPS_E_MIN, RMS_EPS_DEN as u64) {
            return Err(format!("{}: record {rec}: its norm constants are not this build's", r.set));
        }
        if u128::BITS - ((vlo as u128) | ((vhi as u128) << 64)).leading_zeros() != isqrt_bits || amax_present > 1 || (amax_present == 0 && amax_bits != 0) {
            return Err(format!("{}: record {rec}: its own bit length is not its sum of squares', or its amax flag and word do not agree", r.set));
        }
        let out: Result<(), String> = (|| {
            let o: Vec<i64> = vals.iter().chain(&vals).copied().collect();
            let gate: Vec<i64> = (0..n)
                .map(|_| 32768i64)
                .chain((0..n).map(|i| if i % 7 == 3 { 1i64 << 40 } else { ((i as u64 * 2654435761 + rec as u64 * 40503) % 32769) as i64 }))
                .collect();
            let (bo, bw, bg) = (r.up(&o), r.up(&w), r.up(&gate));
            let (on, gated, obs, errs) = (r.zeros(8 * n), r.zeros(8 * n), r.zeros(128), r.zeros(8));
            let ret = r.dev.k8(bo, n, 2, e, bw, e_w, bg, on, gated, obs, errs, "qualify");
            r.dev.sync();
            let (g_on, g_gt) = (r.get::<i32>(on, 2 * n), r.get::<i32>(gated, 2 * n));
            let mut gsat = [0u64; 2];
            for h in 0..2 {
                let want_gt: Vec<i32> = (0..n).map(|i| kf19_scale_q115(want[i], gate[h * n + i], &mut gsat[h])).collect();
                r.same("K8", rec, if h == 0 { "normed value (head 0)" } else { "normed value (head 1)" }, &g_on[h * n..(h + 1) * n], &want)?;
                r.same("K8", rec, if h == 0 { "gated value (head 0)" } else { "gated value (head 1)" }, &g_gt[h * n..(h + 1) * n], &want_gt)?;
            }
            match ret {
                None => {
                    r.same("K8", rec, "error flag of head", &r.get::<i32>(errs, 2), &[0, 0])?;
                    let ob = r.get::<u64>(obs, 16);
                    for h in 0..2 {
                        let o = &ob[h * 8..(h + 1) * 8];
                        let words = |v: &[u64]| v.iter().map(|&x| x as i128).collect::<Vec<i128>>();
                        r.same("K8", rec, "observation word (floor, sum of squares, saturations) of a head", &words(&o[..4]), &words(&[floor_w, vlo, vhi, sat_w]))?;
                        r.same("K8", rec, "amax flag of a head", &words(&o[5..6]), &words(&[amax_present]))?;
                        if amax_present == 1 {
                            let got = (o[4] as f64 * (out_grid as f64).exp2()).to_bits();
                            r.same("K8", rec, "amax of a head", &words(&[got]), &words(&[amax_bits]))?;
                        }
                        r.same("K8", rec, "gate saturations of a head", &words(&o[6..7]), &words(&[gsat[h]]))?;
                    }
                }
                Some((sites, total)) => {
                    // A device that computes on the host: the two heads' observations merged in its `Sites`. It holds
                    // the sum of squares only as its bit length, so the two words themselves are not compared here.
                    r.same("K8", rec, "gate saturations", &[total as i128], &[(gsat[0] + gsat[1]) as i128])?;
                    let seen = norm_seen(&sites, "qualify");
                    let want_seen = (2 * floor_w, Some(isqrt_bits), if amax_present == 1 { 2 * sat_w } else { 0 }, (amax_present == 1).then_some(amax_bits));
                    if seen != want_seen {
                        return Err(format!("{}: kernel K8, record {rec}: the device's observation (floor, isqrt bits, saturations, amax) {seen:?}, the machine's {want_seen:?}", r.set));
                    }
                }
            }
            r.compared("K8", 1);
            r.release();
            // The multi-block norm in K8's input mode (the layer's own norms run through it), one vector, a unit gate.
            let want_seen = (floor_w, Some(isqrt_bits), if amax_present == 1 { sat_w } else { 0 }, (amax_present == 1).then_some(amax_bits));
            for blocks in MULTI_G {
                let (bx, bw, bg) = (r.up(&vals), r.up(&w), r.up(&vec![32768i64; n]));
                let (gated, scratch, part, part2) = (r.zeros(4 * n), r.zeros(8 * n), r.zeros(16 * blocks), r.zeros(24 * blocks));
                let (on, obs, errs) = (r.zeros(4 * n), r.zeros(64), r.zeros(8));
                let ret = r.dev.knm(bx, None, e, n, bw, e_w, bg, gated, blocks, scratch, part, part2, on, obs, errs, "", "qualify");
                r.dev.sync();
                let at = |e: String| format!("{e} (at {blocks} blocks)");
                r.same("KNM", rec, "normed value", &r.get::<i32>(on, n), &want).map_err(at)?;
                let got = match ret {
                    Some(s) => s,
                    None => {
                        r.same("KNM", rec, "error flag", &r.get::<i32>(errs, 1), &[0]).map_err(at)?;
                        let mut s = Sites::new();
                        k8_obs_to_sites(&r.get::<u64>(obs, 8), "qualify", &mut s);
                        s
                    }
                };
                let seen = norm_seen(&got, "qualify");
                if seen != want_seen {
                    return Err(at(format!("{}: kernel KNM, record {rec}: the device's observation (floor, isqrt bits, saturations, amax) {seen:?}, the machine's {want_seen:?}", r.set)));
                }
                r.compared("KNM", 1);
                r.release();
            }
            Ok(())
        })();
        r.release();
        out?;
    }
    f.end().map_err(bad)
}

/// A dense middle's observations in the record's terms: the stores' saturations, the Q6.9 conversions' saturations,
/// the largest store amax in real units (none when every store was all zero) and the larger Q6.9 amax.
struct MidSeen {
    sat: u64,
    fixed: u64,
    store: Option<u64>,
    q69: Option<u64>,
}

impl MidSeen {
    /// From the `Sites` a device that computes on the host returned (several calls' sites merged by the caller).
    fn of_sites(all: &[Sites]) -> MidSeen {
        let max = |site: &str| all.iter().filter_map(|s| s.amax.get(site).copied()).fold(None, |a: Option<f64>, v| Some(a.map_or(v, |w| if v > w { v } else { w })));
        MidSeen {
            sat: all.iter().map(|s| s.af1_store_sat).sum(),
            fixed: all.iter().map(|s| s.fixed_grid_sat).sum(),
            store: max("af1_store").map(f64::to_bits),
            q69: max("af1_q69_preclamp").map(f64::to_bits),
        }
    }
    /// From a device's words: each store's amax (lo, hi) at its grid, and the two Q6.9 amaxes.
    fn of_words(sat: u64, fixed: u64, stores: &[(u64, u64, i32)], q69: &[i64]) -> MidSeen {
        let mut store: Option<f64> = None;
        for &(lo, hi, grid) in stores {
            let amax = (lo as u128) | ((hi as u128) << 64);
            if amax != 0 {
                let v = amax as f64 * (grid as f64).exp2();
                store = Some(store.map_or(v, |w| if v > w { v } else { w }));
            }
        }
        let q = q69.iter().map(|&v| v.unsigned_abs() as f64 * (-9f64).exp2()).fold(0.0f64, |a, v| if v > a { v } else { a });
        MidSeen { sat, fixed, store: store.map(f64::to_bits), q69: Some(q.to_bits()) }
    }
    fn same<D: Device>(&self, r: &Run<D>, kernel: &str, rec: usize, want: &MidSeen) -> Result<(), String> {
        let w = |v: Option<u64>| [v.map_or(-1, |x| x as i128)];
        r.same(kernel, rec, "store saturations", &[self.sat as i128], &[want.sat as i128])?;
        r.same(kernel, rec, "Q6.9 saturations", &[self.fixed as i128], &[want.fixed as i128])?;
        r.same(kernel, rec, "largest store amax (its f64 bits, -1 for none)", &w(self.store), &w(want.store))?;
        r.same(kernel, rec, "largest Q6.9 amax (its f64 bits, -1 for none)", &w(self.q69), &w(want.q69))
    }
}

/// The dense set's D records: K5D whole (one launch a record) with the grids kernel on the record's base, then the
/// multi-block chain the backend runs (K2M for g, K2M for u, the two passes) at every block count of [`MULTI_G`].
/// The activation's AF1 values and base are the record's, and so are the counters and the observed maxima.
fn run_dense<D: Device>(r: &Run<D>, bytes: &[u8]) -> Result<(), String> {
    let bad = |e: String| format!("{}: {e}", r.set);
    let mut f = In { b: bytes, at: 0 };
    if f.take(8).map_err(bad)? != b"K3QDV1\0\0" || f.u8().map_err(bad)? != b'L' {
        return Err(format!("{}: not the dense vectors with their tables", r.set));
    }
    let (t4, sg, t25) = (f.i16s(65536).map_err(bad)?, f.u16s(65536).map_err(bad)?, f.i16s(65536).map_err(bad)?);
    let tables = [r.keep(&t4), r.keep(&sg), r.keep(&t25)];
    let luts = Luts::from_spec();
    let mut rec = 0usize;
    loop {
        match f.u8().map_err(bad)? {
            0 => break,
            b'D' => {}
            t => return Err(format!("{}: unknown record tag {t} at byte {}", r.set, f.at - 1)),
        }
        rec += 1;
        let n = f.u32().map_err(bad)? as usize;
        let (gd, gg) = (f.i64s(n).map_err(bad)?, f.i32s(n).map_err(bad)?);
        let (ud, ug) = (f.i64s(n).map_err(bad)?, f.i32s(n).map_err(bad)?);
        let want = f.i32s(n).map_err(bad)?;
        let want_base = f.i32().map_err(bad)?;
        let (sat, fixed) = (f.u64().map_err(bad)?, f.u64().map_err(bad)?);
        let (store, q69) = (flagged(&mut f).map_err(bad)?, flagged(&mut f).map_err(bad)?);
        r.record_ends(f.at);
        let want_seen = MidSeen { sat, fixed, store, q69 };
        let out: Result<(), String> = (|| {
            let (dgd, dgg, dud, dug) = (r.up(&gd), r.up(&gg), r.up(&ud), r.up(&ug));
            // K5D, and the grids kernel on a probe of row exponents against the record's base.
            let (aa, ab) = (r.zeros(4 * n), r.zeros(4));
            let work = MidWork { ga: r.zeros(4 * n), ua: r.zeros(4 * n), g9: r.zeros(2 * n), u9: r.zeros(2 * n), act: r.zeros(8 * n), aa, stats: r.zeros(MID_STATS), errs: r.zeros(4) };
            let sites = r.dev.k5d(dgd, dgg, dud, dug, n, 1, &luts, tables, &work, aa, ab);
            let e_rows: Vec<i32> = (0..n as i32).map(|x| x % 61 - 30).collect();
            let (d_er, d_gr) = (r.up(&e_rows), r.zeros(4 * n));
            r.dev.grids_from_base(d_er, ab, n, d_gr);
            r.dev.sync();
            r.same("K5D", rec, "activation value", &r.get::<i32>(aa, n), &want)?;
            r.same("K5D", rec, "base", &r.get::<i32>(ab, 1), &[want_base])?;
            let seen = match sites {
                Some(s) => MidSeen::of_sites(&[s]),
                None => {
                    r.same("K5D", rec, "error flag", &r.get::<i32>(work.errs, 1), &[0])?;
                    let st = r.get::<u8>(work.stats, MID_STATS);
                    let u64at = |o: usize| u64::from_le_bytes(st[o..o + 8].try_into().unwrap());
                    let i32at = |o: usize| i32::from_le_bytes(st[o..o + 4].try_into().unwrap());
                    let stores: Vec<(u64, u64, i32)> = (0..3).map(|j| (u64at(24 + 16 * j), u64at(32 + 16 * j), i32at(72 + 4 * j))).collect();
                    MidSeen::of_words(u64at(0), u64at(8), &stores, &[u64at(88) as i64, u64at(96) as i64])
                }
            };
            seen.same(r, "K5D", rec, &want_seen)?;
            r.compared("K5D", 1);
            let want_grids: Vec<i32> = e_rows.iter().map(|&e| e + want_base).collect();
            r.same("grids", rec, "row grid", &r.get::<i32>(d_gr, n), &want_grids)?;
            r.compared("grids", 1);
            // KGRB: two vectors in ONE launch, the record's base and the base three below (two ints apart),
            // the outputs at a stride with a poisoned gap.
            let gap = n + 5;
            let (bb, gb) = (r.up(&[want_base, 0x7fff, want_base - 3]), r.up(&vec![i32::MIN; 2 * gap]));
            r.dev.grids_from_base_b(d_er, Strided::of(bb, 8), n, 2, Strided::of(gb, 4 * gap));
            r.dev.sync();
            let g2 = r.get::<i32>(gb, 2 * gap);
            let want_grids1: Vec<i32> = e_rows.iter().map(|&e| e + want_base - 3).collect();
            r.same("KGRB", rec, "row grid (vector 0)", &g2[..n], &want_grids)?;
            r.same("KGRB", rec, "row grid (vector 1)", &g2[gap..gap + n], &want_grids1)?;
            r.same("KGRB", rec, "the gaps past each vector", &[g2[n], g2[gap + n]], &[i32::MIN, i32::MIN])?;
            r.compared("KGRB", 2);
            // The multi-block chain.
            for blocks in MULTI_G {
                let at = |e: String| format!("{e} (at {blocks} blocks)");
                let parts = K2mParts { found: r.zeros(4 * blocks), gmin: r.zeros(4 * blocks), lo: r.zeros(8 * blocks), hi: r.zeros(8 * blocks) };
                let (ga, ua, og, ou) = (r.zeros(4 * n), r.zeros(4 * n), af1_obs(r, 1), af1_obs(r, 1));
                let sg_ = r.dev.k2m(dgd, dgg, n, blocks, &parts, ga, &og);
                let su = r.dev.k2m(dud, dug, n, blocks, &parts, ua, &ou);
                let mid = MidPasses {
                    act: r.zeros(8 * n), part: r.zeros(48 * blocks), q69_sat: r.zeros(8), aa: r.zeros(4 * n), abase: r.zeros(4), q69_amax: r.zeros(16),
                    act_lo: r.zeros(8), act_hi: r.zeros(8), act_grid: r.zeros(4), act_sat: r.zeros(8), err: r.zeros(4),
                };
                let sm = r.dev.mid_passes(ga, og.base, ua, ou.base, n, blocks, &luts, tables, &mid);
                r.dev.sync();
                r.same("K5M", rec, "activation value", &r.get::<i32>(mid.aa, n), &want).map_err(at)?;
                r.same("K5M", rec, "base", &r.get::<i32>(mid.abase, 1), &[want_base]).map_err(at)?;
                let seen = match (sg_, su, sm) {
                    (Some(a), Some(b), Some(c)) => MidSeen::of_sites(&[a, b, c]),
                    (None, None, None) => {
                        let (u1, i1) = (|b: Buf| r.get::<u64>(b, 1)[0], |b: Buf| r.get::<i32>(b, 1)[0]);
                        for (what, flag) in [("error flag of g's store", og.errs), ("error flag of u's store", ou.errs), ("error flag of the passes", mid.err)] {
                            r.same("K5M", rec, what, &[i1(flag)], &[0]).map_err(at)?;
                        }
                        let stores = [(u1(og.amax_lo), u1(og.amax_hi), i1(og.gmin)), (u1(ou.amax_lo), u1(ou.amax_hi), i1(ou.gmin)), (u1(mid.act_lo), u1(mid.act_hi), i1(mid.act_grid))];
                        MidSeen::of_words(u1(og.sat) + u1(ou.sat) + u1(mid.act_sat), u1(mid.q69_sat), &stores, &r.get::<i64>(mid.q69_amax, 2))
                    }
                    _ => return Err(format!("{}: kernel K5M, record {rec}: the device answered some of the chain on the host and some not", r.set)),
                };
                seen.same(r, "K5M", rec, &want_seen).map_err(at)?;
                r.compared("K5M", 1);
            }
            Ok(())
        })();
        r.release();
        out?;
    }
    f.end().map_err(bad)
}

/// The DSA set's S records through K19: a token's scores over a cache's keys. The device's count of refused
/// positions is the record's count of flags, and its score is the record's at EVERY position: the machine's score
/// where the record has no flag, and 0 where it has one (the kernel's contract for a position it refuses). K19 reports
/// one launch-wide count, so a refusal moved between two positions that both read 0 is not told apart here.
fn run_dsa<D: Device>(r: &Run<D>, bytes: &[u8]) -> Result<(), String> {
    let bad = |e: String| format!("{}: {e}", r.set);
    let mut f = In { b: bytes, at: 0 };
    if f.take(8).map_err(bad)? != b"K3QDS1\0\0" {
        return Err(format!("{}: not the DSA vectors", r.set));
    }
    let mut rec = 0usize;
    loop {
        match f.u8().map_err(bad)? {
            0 => break,
            b'S' => {}
            t => return Err(format!("{}: unknown record tag {t} at byte {}", r.set, f.at - 1)),
        }
        rec += 1;
        let (heads, d, n) = (f.u32().map_err(bad)? as usize, f.u32().map_err(bad)? as usize, f.u32().map_err(bad)? as usize);
        let cells = |a: usize, b: usize| a.checked_mul(b).ok_or(format!("{}: record {rec}: a size overflows", r.set));
        let (q, w, keys) = (f.i32s(cells(heads, d)?).map_err(bad)?, f.i32s(heads).map_err(bad)?, f.i32s(cells(n, d)?).map_err(bad)?);
        let want = f.i64s(n).map_err(bad)?;
        let flags = f.take(n).map_err(bad)?.to_vec();
        r.record_ends(f.at);
        let out: Result<(), String> = (|| {
            let (bq, bw, bk, scores, err) = (r.up(&q), r.up(&w), r.up(&keys), r.zeros(8 * n), r.zeros(8));
            r.dev.k19(bq, bw, bk, n, heads, d, scores, err);
            r.dev.sync();
            let refused = flags.iter().filter(|&&x| x != 0).count() as i128;
            r.same("K19", rec, "refused positions", &[r.get::<u64>(err, 1)[0] as i128], &[refused])?;
            if let Some(p) = (0..n).find(|&p| flags[p] != 0 && want[p] != 0) {
                return Err(format!("{}: record {rec}, position {p}: flagged in the record with a score that is not 0", r.set));
            }
            r.same("K19", rec, "score of position", &r.get::<i64>(scores, n), &want)?;
            r.compared("K19", n as u64);
            Ok(())
        })();
        r.release();
        out?;
    }
    f.end().map_err(bad)
}

/// The MLA set's C records through K18: the attention core of a token over a set of cached positions. The gated
/// values are the record's; over the heads' observation words the largest logit magnitude, the softmax clamps and the
/// gate's saturations are the record's, and no head reports an error.
fn run_mla<D: Device>(r: &Run<D>, bytes: &[u8]) -> Result<(), String> {
    let bad = |e: String| format!("{}: {e}", r.set);
    let mut f = In { b: bytes, at: 0 };
    if f.take(8).map_err(bad)? != b"K3QML1\0\0" || f.u8().map_err(bad)? != b'T' {
        return Err(format!("{}: not the MLA vectors with their table first", r.set));
    }
    let exp_t = r.keep(&f.u16s(65536).map_err(bad)?);
    let luts = Luts::from_spec();
    let mut rec = 0usize;
    loop {
        match f.u8().map_err(bad)? {
            0 => break,
            b'C' => {}
            t => return Err(format!("{}: unknown record tag {t} at byte {}", r.set, f.at - 1)),
        }
        rec += 1;
        let mut dim = || f.u32().map(|v| v as usize);
        let (h_n, dn, dr, dvh, t, p) = (dim().map_err(bad)?, dim().map_err(bad)?, dim().map_err(bad)?, dim().map_err(bad)?, dim().map_err(bad)?, dim().map_err(bad)?);
        let (q_e, scale) = (f.i32().map_err(bad)?, f.i64().map_err(bad)?);
        let cells = |a: usize, b: usize| a.checked_mul(b).ok_or(format!("{}: record {rec}: a size overflows", r.set));
        let q = f.i32s(cells(h_n, dn + dr)?).map_err(bad)?;
        let att = f.i32s(t).map_err(bad)?;
        let kp = f.i32s(cells(p, cells(h_n, dn)?)?).map_err(bad)?;
        let kr = f.i32s(cells(p, dr)?).map_err(bad)?;
        let v = f.i32s(cells(p, cells(h_n, dvh)?)?).map_err(bad)?;
        let gate = f.u16s(cells(h_n, dvh)?).map_err(bad)?;
        let want = f.i32s(h_n * dvh).map_err(bad)?;
        let (sat, amax, clamps) = (f.u64().map_err(bad)?, f.i64().map_err(bad)?, f.u64().map_err(bad)?);
        r.record_ends(f.at);
        if att.iter().any(|&a| a < 0 || a as usize >= p) {
            return Err(format!("{}: record {rec}: a position of its set is not in its cache", r.set));
        }
        let out: Result<(), String> = (|| {
            let (bq, ba, bkp, bkr, bv, bg) = (r.up(&q), r.up(&att), r.up(&kp), r.up(&kr), r.up(&v), r.up(&gate));
            let (gated, obs) = (r.zeros(4 * h_n * dvh), r.zeros(32 * h_n));
            r.dev.k18(bq, q_e, ba, t, bkp, bkr, bv, bg, (h_n, dn, dr, dvh), p, scale, exp_t, gated, obs, &luts);
            r.dev.sync();
            r.same("K18", rec, "gated value", &r.get::<i32>(gated, h_n * dvh), &want)?;
            let ob = r.get::<u64>(obs, 4 * h_n);
            let word = |k: usize| ob.iter().skip(k).step_by(4).copied();
            r.same("K18", rec, "error flags over the heads", &[word(3).sum::<u64>() as i128], &[0])?;
            r.same("K18", rec, "largest logit magnitude", &[word(0).max().unwrap_or(0) as i128], &[amax as u64 as i128])?;
            r.same("K18", rec, "softmax clamps", &[word(1).sum::<u64>() as i128], &[clamps as i128])?;
            r.same("K18", rec, "gate saturations", &[word(2).sum::<u64>() as i128], &[sat as i128])?;
            r.compared("K18", 1);
            gate_record(r, rec, h_n * dvh, &luts)
        })();
        r.release();
        out?;
    }
    f.end().map_err(bad)
}

/// K23 (the MLA gate) beside each K18 record: `n` AF1 values (the record's gate width) drawn from the record's number on
/// a base from -40 to 40 (to the Q6.9 saturation and past the i64 cap), at every block count of [`MULTI_G`]; the
/// values and the Sites held to the machine's own gate (`ops::sig_gate_q115`) through the LUT the card is given.
fn gate_record<D: Device>(r: &Run<D>, rec: usize, n: usize, luts: &Luts) -> Result<(), String> {
    const BASES: [i32; 8] = [-40, -21, -13, -9, 0, 9, 20, 40];
    let e = BASES[rec % BASES.len()];
    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ (rec as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let vals: Vec<i32> = (0..n)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let bits = ((x >> 33) % 32) as u32;
            let m = if bits == 0 { 0 } else { ((x >> 1) as i64 >> (63 - bits)) as i32 };
            if x & 1 == 1 { m } else { m.wrapping_neg() }
        })
        .collect();
    let mut want_sites = Sites::new();
    let want = kanonic_machine::ops::sig_gate_q115(&kanonic_machine::ops::Af1 { vals: vals.clone(), e }, luts, &mut want_sites);
    let sig: Vec<u16> = (0..=u16::MAX).map(|v| luts.sig(v as i16)).collect();
    let (bv, bb, bt) = (r.up(&vals), r.up(&[e]), r.up(&sig));
    for blocks in MULTI_G {
        let at = |m: String| format!("{m} (at {blocks} blocks, base {e})");
        let (out, words) = (r.zeros(2 * n), r.zeros(24));
        let sites = r.dev.sig_gate(bv, bb, e, n, bt, out, blocks, words, luts);
        r.dev.sync();
        r.same("K23", rec, "gate", &r.get::<u16>(out, n), &want).map_err(at)?;
        let got = match sites {
            Some(s) => s,
            None => {
                let w = r.get::<u64>(words, 3);
                r.same("K23", rec, "regrid error word", &[w[2] as i128], &[0]).map_err(at)?;
                let mut s = Sites::new();
                gate_obs_to_sites(&w, &mut s);
                s
            }
        };
        let (gs, ws) = (format!("{got:?}"), format!("{want_sites:?}"));
        if gs != ws {
            return Err(at(format!("{}: kernel K23, record {rec}: the device's observation {gs}, the machine's {ws}", r.set)));
        }
        r.compared("K23", 1);
    }
    Ok(())
}

/// The mix set: its M records (one AttnRes mix) through K11 and through K11M at every block count of [`MULTI_G`],
/// and its P records (the residual add onto p) through K12 over three blocks. The values are the record's, and so
/// are the p-grid saturations, the softmax clamps and the largest |p|.
fn run_mix<D: Device>(r: &Run<D>, bytes: &[u8]) -> Result<(), String> {
    let bad = |e: String| format!("{}: {e}", r.set);
    let mut f = In { b: bytes, at: 0 };
    if f.take(8).map_err(bad)? != b"K3QMX1\0\0" {
        return Err(format!("{}: not the mix vectors", r.set));
    }
    let luts = Luts::from_spec();
    let mut exp_t: Option<Buf> = None;
    let mut rec = 0usize;
    loop {
        let tag = f.u8().map_err(bad)?;
        if tag == 0 {
            break;
        }
        if tag == b'T' {
            if exp_t.is_some() {
                return Err(format!("{}: a second table", r.set));
            }
            exp_t = Some(r.keep(&f.u16s(65536).map_err(bad)?));
            continue;
        }
        rec += 1;
        let table = exp_t.ok_or(format!("{}: record {rec} comes before the table", r.set))?;
        let out: Result<(), String> = match tag {
            b'M' => {
                let (nent, n) = (f.u32().map_err(bad)? as usize, f.u32().map_err(bad)? as usize);
                let (e_w, _den) = (f.i32().map_err(bad)?, f.u64().map_err(bad)?);
                let cells = nent.checked_mul(n).ok_or(format!("{}: record {rec}: a size overflows", r.set))?;
                let (entries, w, want) = (f.i64s(cells).map_err(bad)?, f.i16s(n).map_err(bad)?, f.i64s(n).map_err(bad)?);
                let (sat, clamp) = (f.u64().map_err(bad)?, f.u64().map_err(bad)?);
                let once = |kernel: &'static str, blocks: Option<usize>| -> Result<(), String> {
                    let (be, bw, out, obs, errs) = (r.up(&entries), r.up(&w), r.zeros(8 * n), r.zeros(16), r.zeros(8));
                    let sites = match blocks {
                        None => r.dev.k11(be, nent, n, bw, e_w, table, out, obs, errs, &luts),
                        Some(g) => {
                            let (part, mw) = (r.zeros(32 * nent * g), r.zeros(8 * 17));
                            r.dev.k11m(be, nent, n, bw, e_w, table, g, part, mw, out, obs, errs, &luts)
                        }
                    };
                    r.dev.sync();
                    r.same(kernel, rec, "mixed value", &r.get::<i64>(out, n), &want)?;
                    let (got_sat, got_clamp) = match sites {
                        Some(s) => (s.p_grid_sat, s.lut_domain_clamp),
                        None => {
                            r.same(kernel, rec, "error flag", &r.get::<i32>(errs, 1), &[0])?;
                            let ob = r.get::<u64>(obs, 2);
                            (ob[0], ob[1])
                        }
                    };
                    r.same(kernel, rec, "p-grid saturations", &[got_sat as i128], &[sat as i128])?;
                    r.same(kernel, rec, "softmax clamps", &[got_clamp as i128], &[clamp as i128])?;
                    r.compared(kernel, 1);
                    r.release();
                    Ok(())
                };
                // K11MB: the record (vector 0) and its mirror (vector 1: each entry's elements reversed, the weight
                // with them) in ONE batch at every block count of MULTI_G, every argument at a stride with a poisoned gap. The
                // scores are sums over the elements, so the mirror's mix is the record's reversed, with the same observations.
                let batched = || -> Result<(), String> {
                    let (ens, wsr, outs) = (cells + 3, n + 5, n + 7);
                    let mut e2 = vec![0x5a5a5ai64; 2 * ens];
                    for i in 0..nent {
                        e2[i * n..(i + 1) * n].copy_from_slice(&entries[i * n..(i + 1) * n]);
                        e2[ens + i * n..ens + (i + 1) * n].iter_mut().zip(entries[i * n..(i + 1) * n].iter().rev()).for_each(|(x, &y)| *x = y);
                    }
                    let mut w2 = vec![0x7fffi16; 2 * wsr];
                    w2[..n].copy_from_slice(&w);
                    w2[wsr..wsr + n].iter_mut().zip(w.iter().rev()).for_each(|(x, &y)| *x = y);
                    let want_rev: Vec<i64> = want.iter().rev().copied().collect();
                    for g in MULTI_G {
                        let at = |e: String| format!("{e} (at {g} blocks)");
                        let (be, bw, out) = (r.up(&e2), r.up(&w2), r.up(&vec![i64::MIN; 2 * outs]));
                        let (part, mw, obs, errs) = (r.zeros(2 * 32 * nent * g), r.zeros(2 * 8 * 17), r.up(&[0xDEAD_BEEFu64; 8]), r.zeros(16));
                        let sites = r.dev.k11mb(Strided::of(be, 8 * ens), nent, n, Strided::of(bw, 2 * wsr), e_w, table, g, 2, Strided::of(part, 32 * nent * g),
                                                Strided::of(mw, 8 * 17), Strided::of(out, 8 * outs), Strided::of(obs, 32), Strided::of(errs, 8), &luts);
                        r.dev.sync();
                        let got = r.get::<i64>(out, 2 * outs);
                        r.same("K11MB", rec, "mixed value (vector 0)", &got[..n], &want).map_err(at)?;
                        r.same("K11MB", rec, "mixed value (vector 1, the mirror, read back reversed)", &got[outs..outs + n], &want_rev).map_err(at)?;
                        r.same("K11MB", rec, "the gaps past each vector", &[got[n], got[outs + n]], &[i64::MIN, i64::MIN]).map_err(at)?;
                        let (seen, want_obs): (Vec<i128>, Vec<i128>) = match sites {
                            Some(s) => (vec![s.p_grid_sat as i128, s.lut_domain_clamp as i128], vec![2 * sat as i128, 2 * clamp as i128]),
                            None => {
                                r.same("K11MB", rec, "error flags", &r.get::<i32>(errs, 4), &[0, 0, 0, 0]).map_err(at)?;
                                let ob = r.get::<u64>(obs, 8);
                                (vec![ob[0] as i128, ob[1] as i128, ob[4] as i128, ob[5] as i128], vec![sat as i128, clamp as i128, sat as i128, clamp as i128])
                            }
                        };
                        r.same("K11MB", rec, "p-grid saturations and softmax clamps (a vector each, or the two merged)", &seen, &want_obs).map_err(at)?;
                        r.compared("K11MB", 2);
                        r.release();
                    }
                    Ok(())
                };
                once("K11", None)
                    .and_then(|()| MULTI_G.iter().try_for_each(|&g| once("K11M", Some(g)).map_err(|e| format!("{e} (at {g} blocks)"))))
                    .and_then(|()| batched())
            }
            b'P' => {
                let (n, zero_first, ea) = (f.u32().map_err(bad)? as usize, f.u8().map_err(bad)? != 0, f.i32().map_err(bad)?);
                let (p, a, want) = (f.i64s(n).map_err(bad)?, f.i32s(n).map_err(bad)?, f.i64s(n).map_err(bad)?);
                let (sat, want_amax) = (f.u64().map_err(bad)?, flagged(&mut f).map_err(bad)?);
                (|| {
                    const BLOCKS: usize = 3;
                    let (dst, ba, base, obs, errs) = (r.up(&p), r.up(&a), r.up(&[ea]), r.zeros(16 * BLOCKS), r.zeros(8));
                    let sites = r.dev.k12(dst, dst, ba, base, n, zero_first, BLOCKS as u32, obs, errs);
                    r.dev.sync();
                    r.same("K12", rec, "residual value", &r.get::<i64>(dst, n), &want)?;
                    let (got_sat, got_amax) = match sites {
                        Some(s) => (s.p_grid_sat, s.amax.get("attnres_p").map(|v| v.to_bits())),
                        None => {
                            r.same("K12", rec, "error flag", &r.get::<i32>(errs, 1), &[0])?;
                            let ob = r.get::<u64>(obs, 2 * BLOCKS);
                            let amax = (0..BLOCKS).map(|b| ob[2 * b + 1] as i64).fold(0i64, i64::max);
                            ((0..BLOCKS).map(|b| ob[2 * b]).sum(), Some((amax as u64 as f64 * (P_GRID as f64).exp2()).to_bits()))
                        }
                    };
                    r.same("K12", rec, "p-grid saturations", &[got_sat as i128], &[sat as i128])?;
                    let w = |v: Option<u64>| [v.map_or(-1, |x| x as i128)];
                    r.same("K12", rec, "largest |p| (its f64 bits, -1 for none)", &w(got_amax), &w(want_amax))?;
                    r.compared("K12", 1);
                    // K12B: the record (vector 0) and its reverse on the base below (vector 1) in ONE launch at
                    // every block count of MULTI_G, each argument at a stride with a poisoned gap; vector 1's expected values
                    // and observations are the machine's own add (`Model::af1_to_p` / `add_af1_into_p`).
                    let ea1 = ea - 1;
                    let a1 = kanonic_machine::ops::Af1 { vals: a.iter().rev().copied().collect(), e: ea1 };
                    let p1: Vec<i64> = p.iter().rev().copied().collect();
                    let mut s1 = Sites::new();
                    let want1 = if zero_first {
                        kanonic_machine::model::Model::af1_to_p(&a1, &mut s1)
                    } else {
                        let mut q = p1.clone();
                        kanonic_machine::model::Model::add_af1_into_p(&mut q, &a1, &mut s1);
                        q
                    };
                    let want1_amax = s1.amax.get("attnres_p").map(|v| v.to_bits());
                    for g in MULTI_G {
                        let (gap_p, gap_a, os) = (n + 3, n + 5, 16 * g + 32);
                        let mut pp = vec![0x5a5a_5a5a_5a5ai64; 2 * gap_p];
                        pp[..n].copy_from_slice(&p);
                        pp[gap_p..gap_p + n].copy_from_slice(&p1);
                        let mut aa = vec![i32::MAX; 2 * gap_a];
                        aa[..n].copy_from_slice(&a);
                        aa[gap_a..gap_a + n].copy_from_slice(&a1.vals);
                        let (dp, da, db, obs, errs) = (r.up(&pp), r.up(&aa), r.up(&[ea, i32::MAX, ea1, i32::MAX]), r.zeros(2 * os), r.zeros(16));
                        let sites = r.dev.k12b(Strided::of(dp, 8 * gap_p), Strided::of(dp, 8 * gap_p), Strided::of(da, 4 * gap_a), Strided::of(db, 8), n,
                                               zero_first, 2, g as u32, Strided::of(obs, os), Strided::of(errs, 8));
                        r.dev.sync();
                        let at = |e: String| format!("{e} (at {g} blocks)");
                        let got = r.get::<i64>(dp, 2 * gap_p);
                        r.same("K12B", rec, "residual value (vector 0)", &got[..n], &want).map_err(at)?;
                        r.same("K12B", rec, "residual value (vector 1)", &got[gap_p..gap_p + n], &want1).map_err(at)?;
                        r.same("K12B", rec, "the gaps past each vector", &[got[n], got[gap_p + n]], &[0x5a5a_5a5a_5a5a, 0x5a5a_5a5a_5a5a]).map_err(at)?;
                        let (sats, amaxes): (Vec<u64>, Vec<Option<u64>>) = match sites {
                            // A host device's Sites are the two vectors' merged: the sum and the maximum of the two.
                            Some(s) => (vec![s.p_grid_sat], vec![s.amax.get("attnres_p").map(|v| v.to_bits())]),
                            None => {
                                r.same("K12B", rec, "error flags", &r.get::<i32>(errs, 4), &[0, 0, 0, 0]).map_err(at)?;
                                let ob = r.get::<u64>(obs, 2 * os / 8);
                                (0..2)
                                    .map(|v| {
                                        let o = &ob[v * os / 8..v * os / 8 + 2 * g];
                                        let amax = (0..g).map(|b| o[2 * b + 1] as i64).fold(0i64, i64::max);
                                        ((0..g).map(|b| o[2 * b]).sum::<u64>(), Some((amax as u64 as f64 * (P_GRID as f64).exp2()).to_bits()))
                                    })
                                    .unzip()
                            }
                        };
                        let (want_sats, want_amaxes) = if sats.len() == 1 {
                            let m = match (want_amax, want1_amax) {
                                (Some(x), Some(y)) => Some(if f64::from_bits(x) >= f64::from_bits(y) { x } else { y }),
                                (x, None) => x,
                                (None, y) => y,
                            };
                            (vec![sat + s1.p_grid_sat], vec![m])
                        } else {
                            (vec![sat, s1.p_grid_sat], vec![want_amax, want1_amax])
                        };
                        let as128 = |v: &[u64]| v.iter().map(|&x| x as i128).collect::<Vec<i128>>();
                        r.same("K12B", rec, "p-grid saturations (a vector each)", &as128(&sats), &as128(&want_sats)).map_err(at)?;
                        let wv = |v: &[Option<u64>]| v.iter().map(|x| x.map_or(-1, |y| y as i128)).collect::<Vec<i128>>();
                        r.same("K12B", rec, "largest |p| (its f64 bits, a vector each, -1 for none)", &wv(&amaxes), &wv(&want_amaxes)).map_err(at)?;
                        r.compared("K12B", 2);
                    }
                    Ok(())
                })()
            }
            t => Err(format!("{}: unknown record tag {t} at byte {}", r.set, f.at - 1)),
        };
        r.record_ends(f.at);
        r.release();
        out?;
    }
    f.end().map_err(bad)
}

/// An observation a record carries as a presence byte and a word.
fn flagged(f: &mut In) -> Result<Option<u64>, String> {
    let (present, word) = (f.u8()?, f.u64()?);
    if present > 1 || (present == 0 && word != 0) {
        return Err(format!("an observation's presence byte is {present} with the word {word} (byte {})", f.at - 9));
    }
    Ok((present == 1).then_some(word))
}

/// A histogram entry a record carries as a presence byte and a u32.
fn flagged32(f: &mut In) -> Result<Option<u32>, String> {
    let (present, word) = (f.u8()?, f.u32()?);
    if present > 1 || (present == 0 && word != 0) {
        return Err(format!("a histogram entry's presence byte is {present} with the value {word} (byte {})", f.at - 5));
    }
    Ok((present == 1).then_some(word))
}

/// The MoE set's latent norm: the weight's name (the machine's norm-input rule is keyed by it) and its site.
const LATENT_NORM: &str = "model.layers.1.block_sparse_moe.routed_expert_norm.weight";
const LATENT_SITE: &str = "rms_out_moe_latent";

/// What an aggregation or a combine observed, in the record's terms.
#[derive(PartialEq, Debug)]
struct AggSeen {
    sat: u64,
    store: Option<u64>,
    clamp: u64,
    /// The spread and the accumulator-bits histogram entries (an aggregation's; `None` for a combine).
    hist: Option<(Option<u32>, Option<u32>)>,
}

/// One aggregation (K14, `combine` false) or combine (K15, `combine` true) through the single-launch kernel and
/// through the multi-block one at every block count of [`MULTI_G`]: the output's values and base, the store's
/// saturations and amax, the alignment clamps and, for an aggregation, its two histogram entries.
#[allow(clippy::too_many_arguments)]
fn agg_record<D: Device>(r: &Run<D>, rec: usize, combine: bool, k: usize, dim: usize, w: &[i64], vals: &[i32], bases: &[i32],
                         want: &(i32, Vec<i32>), want_seen: &AggSeen) -> Result<(), String> {
    let (single, multi) = if combine { ("K15", "K15M") } else { ("K14", "K14M") };
    let once = |kernel: &'static str, blocks: Option<usize>| -> Result<(), String> {
        let (bw, bv, bb) = (r.up(w), r.up(vals), r.up(bases));
        let (acc, out, obs, errs) = (r.zeros(16 * dim), r.zeros(4 * dim), r.zeros(72), r.zeros(8));
        let sites = match blocks {
            None => r.dev.k14(bw, bv, bb, k, dim, combine, acc, out, obs, errs),
            Some(g) => {
                let (nzp, part) = (r.zeros(64 * g), r.zeros(24 * g));
                r.dev.k14m(bw, bv, bb, k, dim, combine, g, nzp, part, acc, out, obs, errs)
            }
        };
        r.dev.sync();
        r.same(kernel, rec, "value", &r.get::<i32>(out, dim), &want.1)?;
        let ob = r.get::<u64>(obs, 9);
        r.same(kernel, rec, "base", &[ob[4] as u32 as i32], &[want.0])?;
        let one = |m: &std::collections::BTreeMap<u32, u64>| m.keys().next().copied();
        let seen = match sites {
            Some(s) => AggSeen {
                sat: s.af1_store_sat,
                store: s.amax.get("af1_store").map(|v| v.to_bits()),
                clamp: s.agg_align_clamp,
                hist: (!combine).then(|| (one(&s.agg_spread_hist), one(&s.agg_acc_bits_hist))),
            },
            None => {
                r.same(kernel, rec, "error flag", &r.get::<i32>(errs, 1), &[0])?;
                let amax = (ob[2] as u128) | ((ob[3] as u128) << 64);
                AggSeen {
                    sat: ob[1],
                    store: (amax != 0).then(|| (amax as f64 * (ob[8] as u32 as i32 as f64).exp2()).to_bits()),
                    clamp: ob[0],
                    hist: (!combine).then(|| if ob[7] == 0 { (Some(ob[5] as u32), Some(ob[6] as u32)) } else { (None, None) }),
                }
            }
        };
        if seen != *want_seen {
            return Err(format!("{}: kernel {kernel}, record {rec}: the device's observation {seen:?}, the machine's {want_seen:?}", r.set));
        }
        r.compared(kernel, 1);
        r.release();
        Ok(())
    };
    once(single, None)?;
    MULTI_G.iter().try_for_each(|&g| once(multi, Some(g)).map_err(|e| format!("{e} (at {g} blocks)")))?;
    // K14MB / K15MB: the record (vector 0) and its mirror (vector 1: the entries in reverse order, each
    // entry's elements reversed, the weights and the bases with them) in ONE batch at every block count of MULTI_G, every
    // argument at a stride with a poisoned gap. The sum over the entries is exact and order-free and every observation a
    // sum or a maximum, so the mirror's values are the record's reversed and its observations the record's.
    let batched = if combine { "K15MB" } else { "K14MB" };
    let (ws, vs, bs, outs) = (k + 1, k * dim + 5, k + 2, dim + 3);
    let mut w2 = vec![0x5a5ai64; 2 * ws];
    let mut v2 = vec![0x7fffi32; 2 * vs];
    let mut b2 = vec![0x7fffi32; 2 * bs];
    for i in 0..k {
        w2[i] = w[i];
        w2[ws + i] = w[k - 1 - i];
        b2[i] = bases[i];
        b2[bs + i] = bases[k - 1 - i];
        v2[i * dim..(i + 1) * dim].copy_from_slice(&vals[i * dim..(i + 1) * dim]);
        v2[vs + i * dim..vs + (i + 1) * dim].iter_mut().zip(vals[(k - 1 - i) * dim..(k - i) * dim].iter().rev()).for_each(|(x, &y)| *x = y);
    }
    let want_rev: Vec<i32> = want.1.iter().rev().copied().collect();
    for g in MULTI_G {
        let at = |e: String| format!("{e} (at {g} blocks)");
        let (bw, bv, bb) = (r.up(&w2), r.up(&v2), r.up(&b2));
        let (acc, out, obs, errs) = (r.zeros(2 * 16 * dim), r.up(&vec![i32::MIN; 2 * outs]), r.zeros(2 * 88), r.zeros(16));
        let (nzp, part) = (r.zeros(2 * 64 * g), r.zeros(2 * 24 * g));
        let sites = r.dev.k14mb(Strided::of(bw, 8 * ws), Strided::of(bv, 4 * vs), Strided::of(bb, 4 * bs), k, dim, combine, g, 2, Strided::of(nzp, 64 * g),
                                Strided::of(part, 24 * g), Strided::of(acc, 16 * dim), Strided::of(out, 4 * outs), Strided::of(obs, 88), Strided::of(errs, 8));
        r.dev.sync();
        let got = r.get::<i32>(out, 2 * outs);
        r.same(batched, rec, "value (vector 0)", &got[..dim], &want.1).map_err(at)?;
        r.same(batched, rec, "value (vector 1, the mirror, read back reversed)", &got[outs..outs + dim], &want_rev).map_err(at)?;
        r.same(batched, rec, "the gaps past each vector", &[got[dim], got[outs + dim]], &[i32::MIN, i32::MIN]).map_err(at)?;
        let one = |m: &std::collections::BTreeMap<u32, u64>| m.keys().next().copied();
        match sites {
            Some(s) => {
                // A host device's Sites are the two vectors' merged: twice each count, the same maximum and histogram key.
                let seen = AggSeen {
                    sat: s.af1_store_sat / 2,
                    store: s.amax.get("af1_store").map(|v| v.to_bits()),
                    clamp: s.agg_align_clamp / 2,
                    hist: (!combine).then(|| (one(&s.agg_spread_hist), one(&s.agg_acc_bits_hist))),
                };
                if seen != *want_seen || s.af1_store_sat % 2 != 0 || s.agg_align_clamp % 2 != 0 {
                    return Err(format!("{}: kernel {batched}, record {rec}: the merged observation {seen:?}, the machine's {want_seen:?} (at {g} blocks)", r.set));
                }
            }
            None => {
                r.same(batched, rec, "error flags", &r.get::<i32>(errs, 4), &[0, 0, 0, 0]).map_err(at)?;
                let words = r.get::<u64>(obs, 22);
                for v in 0..2 {
                    let ob = &words[11 * v..11 * v + 9];
                    r.same(batched, rec, &format!("base (vector {v})"), &[ob[4] as u32 as i32], &[want.0]).map_err(at)?;
                    let amax = (ob[2] as u128) | ((ob[3] as u128) << 64);
                    let seen = AggSeen {
                        sat: ob[1],
                        store: (amax != 0).then(|| (amax as f64 * (ob[8] as u32 as i32 as f64).exp2()).to_bits()),
                        clamp: ob[0],
                        hist: (!combine).then(|| if ob[7] == 0 { (Some(ob[5] as u32), Some(ob[6] as u32)) } else { (None, None) }),
                    };
                    if seen != *want_seen {
                        return Err(format!("{}: kernel {batched}, record {rec}, vector {v}: the device's observation {seen:?}, the machine's {want_seen:?} (at {g} blocks)", r.set));
                    }
                }
            }
        }
        r.compared(batched, 2);
        r.release();
    }
    Ok(())
}

/// The MoE set: its R records (the router) through K13 and K13M; its A records (the experts' aggregation) through
/// K14 and K14M; its X records (routed plus shared) through K15 and K15M; its N records (the latent norm over an AF1
/// vector) through K17 and through the multi-block norm in its AF1 mode; its F records (AF1 to MXFP8) through K16
/// over three blocks. Every value is the record's and so is every counter and observation the record holds.
fn run_moe<D: Device>(r: &Run<D>, bytes: &[u8]) -> Result<(), String> {
    let bad = |e: String| format!("{}: {e}", r.set);
    let mut f = In { b: bytes, at: 0 };
    if f.take(8).map_err(bad)? != b"K3QMO1\0\0" {
        return Err(format!("{}: not the MoE vectors", r.set));
    }
    let luts = Luts::from_spec();
    let mut sig: Option<Buf> = None;
    let mut rec = 0usize;
    loop {
        let tag = f.u8().map_err(bad)?;
        if tag == 0 {
            break;
        }
        if tag == b'T' {
            if sig.is_some() {
                return Err(format!("{}: a second table", r.set));
            }
            sig = Some(r.keep(&f.u16s(65536).map_err(bad)?));
            continue;
        }
        rec += 1;
        let table = sig.ok_or(format!("{}: record {rec} comes before the table", r.set))?;
        let out: Result<(), String> = match tag {
            b'R' => {
                let (n, k, renorm) = (f.u32().map_err(bad)? as usize, f.u32().map_err(bad)? as usize, f.u8().map_err(bad)? != 0);
                let (mut dots, mut grids) = (Vec::new(), Vec::new());
                for _ in 0..n {
                    dots.push(f.i64().map_err(bad)?);
                    grids.push(f.i32().map_err(bad)?);
                }
                let (bias, want_r) = (f.i64s(n).map_err(bad)?, f.i64s(n).map_err(bad)?);
                let (want_sel, want_w, clamp) = (f.i32s(k).map_err(bad)?, f.i64s(k).map_err(bad)?, f.u64().map_err(bad)?);
                // `fused`: the router a card runs in the layer step, K13F on the rows form (its grids as row exponents and a
                // base); otherwise K13 (one block) or K13M (`blocks`).
                let once = |kernel: &'static str, blocks: Option<usize>, fused: bool| -> Result<(), String> {
                    let (bd, bg, bb) = (r.up(&dots), r.up(&grids), r.up(&bias));
                    let (ro, sel, w, obs, errs) = (r.zeros(8 * n), r.zeros(4 * k), r.zeros(8 * k), r.zeros(8), r.zeros(8));
                    r.dev.set_fused_router(fused);
                    let sites = match blocks {
                        None => r.dev.k13(bd, bg, bb, n, k, renorm, table, ro, sel, w, obs, errs, &luts),
                        Some(g) if fused => {
                            let (er, gb) = get_rows_form(r, &grids);
                            r.dev.k13m_rows(bd, er, gb, r.zeros(4 * n), bb, n, k, renorm, table, g, r.zeros(8 * g), ro, sel, w, obs, errs, &luts)
                        }
                        Some(g) => r.dev.k13m(bd, bg, bb, n, k, renorm, table, g, r.zeros(8 * g), ro, sel, w, obs, errs, &luts),
                    };
                    r.dev.sync();
                    r.same(kernel, rec, "score of expert", &r.get::<i64>(ro, n), &want_r)?;
                    r.same(kernel, rec, "selected expert", &r.get::<i32>(sel, k), &want_sel)?;
                    r.same(kernel, rec, "weight of selection", &r.get::<i64>(w, k), &want_w)?;
                    let got = match sites {
                        Some(s) => s.lut_domain_clamp,
                        None => {
                            r.same(kernel, rec, "error flag", &r.get::<i32>(errs, 1), &[0])?;
                            r.get::<u64>(obs, 1)[0]
                        }
                    };
                    r.same(kernel, rec, "sigmoid clamps", &[got as i128], &[clamp as i128])?;
                    r.compared(kernel, 1);
                    r.release();
                    Ok(())
                };
                // K13MB: the record (vector 0) and its experts in reverse order (vector 1: the dots, the grids and
                // the bias reversed) in ONE batched router at every block count of MULTI_G, each argument at a stride with a
                // poisoned gap; vector 1's expected values are the machine's own router.
                let batched = || -> Result<(), String> {
                    let rev64 = |v: &[i64]| v.iter().rev().copied().collect::<Vec<i64>>();
                    let (d1, g1, b1): (Vec<i64>, Vec<i32>, Vec<i64>) = (rev64(&dots), grids.iter().rev().copied().collect(), rev64(&bias));
                    let mut c1 = 0u64;
                    let r1: Vec<i64> = (0..n)
                        .map(|i| {
                            let (x, c) = kanonic_machine::ops::router_score(d1[i], g1[i], &luts);
                            c1 += c as u64;
                            x
                        })
                        .collect();
                    let s1 = kanonic_machine::ops::router_select(&r1, &b1, k);
                    let w1 = kanonic_machine::ops::router_weights(&r1, &s1, renorm);
                    let s1: Vec<i32> = s1.iter().map(|&i| i as i32).collect();
                    for g in MULTI_G {
                        let at = |e: String| format!("{e} (at {g} blocks)");
                        let (ds, gs, bs, rs, ss, ws) = (n + 3, n + 5, n + 7, n + 2, k + 3, k + 4);
                        let lay = |a: &[i64], b: &[i64], s: usize, fill: i64| -> Vec<i64> {
                            let mut v = vec![fill; 2 * s];
                            v[..a.len()].copy_from_slice(a);
                            v[s..s + b.len()].copy_from_slice(b);
                            v
                        };
                        let mut gg = vec![0x7fffi32; 2 * gs];
                        gg[..n].copy_from_slice(&grids);
                        gg[gs..gs + n].copy_from_slice(&g1);
                        let (bd, bg, bb) = (r.up(&lay(&dots, &d1, ds, 0x5a5a_5a5a)), r.up(&gg), r.up(&lay(&bias, &b1, bs, 0x5a5a_5a5a)));
                        let (ro, sel, w) = (r.up(&vec![i64::MIN; 2 * rs]), r.up(&vec![-7i32; 2 * ss]), r.up(&vec![i64::MIN; 2 * ws]));
                        let (part, obs, errs) = (r.zeros(16 * g), r.zeros(48), r.zeros(16));
                        let sites = r.dev.k13mb(Strided::of(bd, 8 * ds), Strided::of(bg, 4 * gs), Strided::of(bb, 8 * bs), n, k, renorm, table, g, 2,
                                                Strided::of(part, 8 * g), Strided::of(ro, 8 * rs), Strided::of(sel, 4 * ss), Strided::of(w, 8 * ws),
                                                Strided::of(obs, 24), Strided::of(errs, 8), &luts);
                        r.dev.sync();
                        let (gr, gsel, gw) = (r.get::<i64>(ro, 2 * rs), r.get::<i32>(sel, 2 * ss), r.get::<i64>(w, 2 * ws));
                        r.same("K13MB", rec, "score of expert (vector 0)", &gr[..n], &want_r).map_err(at)?;
                        r.same("K13MB", rec, "score of expert (vector 1)", &gr[rs..rs + n], &r1).map_err(at)?;
                        r.same("K13MB", rec, "selected expert (vector 0)", &gsel[..k], &want_sel).map_err(at)?;
                        r.same("K13MB", rec, "selected expert (vector 1)", &gsel[ss..ss + k], &s1).map_err(at)?;
                        r.same("K13MB", rec, "weight of selection (vector 0)", &gw[..k], &want_w).map_err(at)?;
                        r.same("K13MB", rec, "weight of selection (vector 1)", &gw[ws..ws + k], &w1).map_err(at)?;
                        r.same("K13MB", rec, "the gaps past each vector", &[gr[n], gr[rs + n], gw[k], gw[ws + k], gsel[k] as i64, gsel[ss + k] as i64],
                               &[i64::MIN, i64::MIN, i64::MIN, i64::MIN, -7, -7]).map_err(at)?;
                        let (got, want): (Vec<i128>, Vec<i128>) = match sites {
                            Some(s) => (vec![s.lut_domain_clamp as i128], vec![(clamp + c1) as i128]),
                            None => {
                                r.same("K13MB", rec, "error flags", &r.get::<i32>(errs, 4), &[0, 0, 0, 0]).map_err(at)?;
                                let ob = r.get::<u64>(obs, 6);
                                (vec![ob[0] as i128, ob[3] as i128], vec![clamp as i128, c1 as i128])
                            }
                        };
                        r.same("K13MB", rec, "sigmoid clamps (a vector each, or the two merged)", &got, &want).map_err(at)?;
                        r.compared("K13MB", 2);
                        r.release();
                    }
                    Ok(())
                };
                once("K13", None, false)
                    .and_then(|()| MULTI_G.iter().try_for_each(|&g| once("K13M", Some(g), false).map_err(|e| format!("{e} (at {g} blocks)"))))
                    .and_then(|()| MULTI_G.iter().try_for_each(|&g| once("K13F", Some(g), true).map_err(|e| format!("{e} (at {g} blocks)"))))
                    .and_then(|()| batched())
            }
            b'A' | b'X' => {
                let combine = tag == b'X';
                let (k, dim) = if combine { (2, f.u32().map_err(bad)? as usize) } else { (f.u32().map_err(bad)? as usize, f.u32().map_err(bad)? as usize) };
                let w = if combine { vec![1i64, 1] } else { f.i64s(k).map_err(bad)? };
                let (mut bases, mut vals) = (Vec::new(), Vec::new());
                for _ in 0..k {
                    bases.push(f.i32().map_err(bad)?);
                    vals.extend(f.i32s(dim).map_err(bad)?);
                }
                let want = (f.i32().map_err(bad)?, f.i32s(dim).map_err(bad)?);
                let (sat, store, clamp) = (f.u64().map_err(bad)?, flagged(&mut f).map_err(bad)?, f.u64().map_err(bad)?);
                let hist = if combine { None } else { Some((flagged32(&mut f).map_err(bad)?, flagged32(&mut f).map_err(bad)?)) };
                agg_record(r, rec, combine, k, dim, &w, &vals, &bases, &want, &AggSeen { sat, store, clamp, hist })
            }
            b'N' => {
                let (n, base, e_w) = (f.u32().map_err(bad)? as usize, f.i32().map_err(bad)?, f.i32().map_err(bad)?);
                let consts = (f.i32().map_err(bad)?, f.i32().map_err(bad)?, f.u64().map_err(bad)?);
                let (vals, w, want) = (f.i32s(n).map_err(bad)?, f.i16s(n).map_err(bad)?, f.i32s(n).map_err(bad)?);
                let want_seen = (f.u64().map_err(bad)?, f.u32().map_err(bad)?, f.u64().map_err(bad)?, flagged(&mut f).map_err(bad)?);
                if consts != (RMS_OUT_GRID, RMS_EPS_E_MIN, RMS_EPS_DEN as u64) {
                    return Err(format!("{}: record {rec}: its norm constants are not this build's", r.set));
                }
                let once = |kernel: &'static str, blocks: Option<usize>| -> Result<(), String> {
                    let (bv, bb, bw) = (r.up(&vals), r.up(&[base]), r.up(&w));
                    let (scratch, out, obs, errs) = (r.zeros(8 * n), r.zeros(4 * n), r.zeros(64), r.zeros(8));
                    let sites = match blocks {
                        None => r.dev.k17(bv, bb, n, bw, e_w, scratch, out, obs, errs, LATENT_NORM, LATENT_SITE),
                        Some(g) => {
                            let (gate, gated, part, part2) = (r.zeros(8), r.zeros(8), r.zeros(16 * g), r.zeros(24 * g));
                            r.dev.knm(bv, Some(bb), 0, n, bw, e_w, gate, gated, g, scratch, part, part2, out, obs, errs, LATENT_NORM, LATENT_SITE)
                        }
                    };
                    r.dev.sync();
                    r.same(kernel, rec, "normed value", &r.get::<i32>(out, n), &want)?;
                    // A device that launches leaves K8's words: read through the backend's own conversion, as a layer's are.
                    let s = match sites {
                        Some(s) => s,
                        None => {
                            r.same(kernel, rec, "error flag", &r.get::<i32>(errs, 1), &[0])?;
                            let mut s = Sites::new();
                            k8_obs_to_sites(&r.get::<u64>(obs, 8), LATENT_SITE, &mut s);
                            s
                        }
                    };
                    let seen = (s.rms_eps_floor, s.norm_isqrt_bits.get(LATENT_SITE).copied().unwrap_or(0), s.fixed_grid_by_site.get("rms_out").copied().unwrap_or(0),
                                s.amax.get(LATENT_SITE).map(|v| v.to_bits()));
                    if seen != want_seen {
                        return Err(format!("{}: kernel {kernel}, record {rec}: the device's observation (floor, isqrt bits, saturations, amax) {seen:?}, the machine's {want_seen:?}", r.set));
                    }
                    r.compared(kernel, 1);
                    r.release();
                    Ok(())
                };
                // KNMB: the record (vector 0) and a second norm (vector 1: the values and the weight reversed, on
                // the base below) in ONE batch at every block count of MULTI_G, every argument at a stride with a poisoned
                // gap; each vector's expected values and observations are the machine's own `rmsnorm_af1`.
                let batched = || -> Result<(), String> {
                    let tensor = |q: Vec<i16>| kanonic_load::weights::Int16Tensor { shape: vec![n], rows: 1, cols: n, q, e_rows: vec![e_w], per_tensor: true };
                    let (v1, w1): (Vec<i32>, Vec<i16>) = (vals.iter().rev().copied().collect(), w.iter().rev().copied().collect());
                    let (mut s0, mut s1) = (Sites::new(), Sites::new());
                    let o0 = kanonic_machine::ops::rmsnorm_af1(&kanonic_machine::ops::Af1 { vals: vals.clone(), e: base }, &tensor(w.clone()), LATENT_NORM, LATENT_SITE, &mut s0);
                    let o1 = kanonic_machine::ops::rmsnorm_af1(&kanonic_machine::ops::Af1 { vals: v1.clone(), e: base - 1 }, &tensor(w1.clone()), LATENT_NORM, LATENT_SITE, &mut s1);
                    r.same("KNMB", rec, "the machine's norm of the record (its premise)", &o0, &want)?;
                    // The two vectors' Sites merged, as a host device returns them: both norms into one Sites.
                    let mut both = Sites::new();
                    kanonic_machine::ops::rmsnorm_af1(&kanonic_machine::ops::Af1 { vals: vals.clone(), e: base }, &tensor(w.clone()), LATENT_NORM, LATENT_SITE, &mut both);
                    kanonic_machine::ops::rmsnorm_af1(&kanonic_machine::ops::Af1 { vals: v1.clone(), e: base - 1 }, &tensor(w1.clone()), LATENT_NORM, LATENT_SITE, &mut both);
                    let tuple = |s: &Sites| (s.rms_eps_floor, s.norm_isqrt_bits.get(LATENT_SITE).copied().unwrap_or(0), s.fixed_grid_by_site.get("rms_out").copied().unwrap_or(0),
                                             s.amax.get(LATENT_SITE).map(|v| v.to_bits()));
                    for g in MULTI_G {
                        let at = |e: String| format!("{e} (at {g} blocks)");
                        let (vs, wsr, os) = (n + 3, n + 5, n + 7);
                        let mut vv = vec![0x7fffi32; 2 * vs];
                        vv[..n].copy_from_slice(&vals);
                        vv[vs..vs + n].copy_from_slice(&v1);
                        let mut ww = vec![0x7fffi16; 2 * wsr];
                        ww[..n].copy_from_slice(&w);
                        ww[wsr..wsr + n].copy_from_slice(&w1);
                        let (bv, bb, bw) = (r.up(&vv), r.up(&[base, 0x7fff, base - 1, 0x7fff]), r.up(&ww));
                        let (scratch, part, part2) = (r.zeros(2 * 8 * n), r.zeros(2 * 16 * g), r.zeros(2 * 24 * g));
                        let (out, obs, errs) = (r.up(&vec![i32::MIN; 2 * os]), r.zeros(2 * 80), r.zeros(16));
                        let sites = r.dev.knmb(Strided::of(bv, 4 * vs), Strided::of(bb, 8), n, Strided::of(bw, 2 * wsr), e_w, g, 2, Strided::of(scratch, 8 * n),
                                               Strided::of(part, 16 * g), Strided::of(part2, 24 * g), Strided::of(out, 4 * os), Strided::of(obs, 80),
                                               Strided::of(errs, 8), LATENT_NORM, LATENT_SITE);
                        r.dev.sync();
                        let got = r.get::<i32>(out, 2 * os);
                        r.same("KNMB", rec, "normed value (vector 0)", &got[..n], &o0).map_err(at)?;
                        r.same("KNMB", rec, "normed value (vector 1)", &got[os..os + n], &o1).map_err(at)?;
                        r.same("KNMB", rec, "the gaps past each vector", &[got[n], got[os + n]], &[i32::MIN, i32::MIN]).map_err(at)?;
                        let (seen, want): (Vec<_>, Vec<_>) = match sites {
                            Some(s) => (vec![tuple(&s)], vec![tuple(&both)]),
                            None => {
                                r.same("KNMB", rec, "error flags", &r.get::<i32>(errs, 4), &[0, 0, 0, 0]).map_err(at)?;
                                let words = r.get::<u64>(obs, 20);
                                let per: Vec<_> = (0..2)
                                    .map(|v| {
                                        let mut s = Sites::new();
                                        k8_obs_to_sites(&words[10 * v..10 * v + 8], LATENT_SITE, &mut s);
                                        tuple(&s)
                                    })
                                    .collect();
                                (per, vec![tuple(&s0), tuple(&s1)])
                            }
                        };
                        if seen != want {
                            return Err(format!("{}: kernel KNMB, record {rec}: the device's observations {seen:?}, the machine's {want:?} (at {g} blocks)", r.set));
                        }
                        r.compared("KNMB", 2);
                        r.release();
                    }
                    Ok(())
                };
                once("K17", None)
                    .and_then(|()| MULTI_G.iter().try_for_each(|&g| once("KNM (AF1 input)", Some(g)).map_err(|e| format!("{e} (at {g} blocks)"))))
                    .and_then(|()| batched())
            }
            b'F' => {
                let (n, base) = (f.u32().map_err(bad)? as usize, f.i32().map_err(bad)?);
                let (vals, want_ahat, want_se, clamp) = (f.i32s(n).map_err(bad)?, f.i32s(n).map_err(bad)?, f.i16s(n / 32).map_err(bad)?, f.u64().map_err(bad)?);
                (|| {
                    const BLOCKS: usize = 3;
                    let (bv, bb, ahat, se, obs) = (r.up(&vals), r.up(&[base]), r.zeros(4 * n), r.zeros(2 * (n / 32)), r.zeros(8 * BLOCKS));
                    let sites = r.dev.k16(bv, bb, n, BLOCKS as u32, ahat, se, obs);
                    r.dev.sync();
                    r.same("K16", rec, "mantissa", &r.get::<i32>(ahat, n), &want_ahat)?;
                    r.same("K16", rec, "scale exponent of block", &r.get::<i16>(se, n / 32), &want_se)?;
                    let got = match sites {
                        Some(s) => s.e4m3_clamp,
                        None => r.get::<u64>(obs, BLOCKS).iter().sum(),
                    };
                    r.same("K16", rec, "E4M3 clamps", &[got as i128], &[clamp as i128])?;
                    r.compared("K16", 1);
                    // K16B: the record (vector 0) and its 32-blocks in reverse order on the base below
                    // (vector 1) in ONE launch at every block count of MULTI_G, each argument at a stride with a poisoned
                    // gap; vector 1's expected values are the machine's own `af1_to_mxfp8`.
                    let nb32 = n / 32;
                    let v1: Vec<i32> = (0..nb32).rev().flat_map(|b| vals[32 * b..32 * b + 32].iter().copied()).collect();
                    let mut s1 = Sites::new();
                    let m1 = kanonic_machine::ops::af1_to_mxfp8(&kanonic_machine::ops::Af1 { vals: v1.clone(), e: base - 1 }, &mut s1);
                    for g in MULTI_G {
                        let (vs, as_, ss, os) = (n + 32, n + 64, nb32 + 3, g + 2);
                        let mut vv = vec![i32::MAX; 2 * vs];
                        vv[..n].copy_from_slice(&vals);
                        vv[vs..vs + n].copy_from_slice(&v1);
                        let (dv, db) = (r.up(&vv), r.up(&[base, 0x7fff, base - 1, 0x7fff]));
                        let (da, dse, dob) = (r.up(&vec![i32::MIN; 2 * as_]), r.up(&vec![i16::MIN; 2 * ss]), r.zeros(16 * os));
                        let sites = r.dev.k16b(Strided::of(dv, 4 * vs), Strided::of(db, 8), n, 2, g as u32, Strided::of(da, 4 * as_), Strided::of(dse, 2 * ss),
                                               Strided::of(dob, 8 * os));
                        r.dev.sync();
                        let at = |e: String| format!("{e} (at {g} blocks)");
                        let (ah, se2) = (r.get::<i32>(da, 2 * as_), r.get::<i16>(dse, 2 * ss));
                        r.same("K16B", rec, "mantissa (vector 0)", &ah[..n], &want_ahat).map_err(at)?;
                        r.same("K16B", rec, "mantissa (vector 1)", &ah[as_..as_ + n], &m1.ahat).map_err(at)?;
                        r.same("K16B", rec, "scale exponent (vector 0)", &se2[..nb32], &want_se).map_err(at)?;
                        r.same("K16B", rec, "scale exponent (vector 1)", &se2[ss..ss + nb32], &m1.scale_exps).map_err(at)?;
                        r.same("K16B", rec, "the gaps past each vector", &[ah[n], ah[as_ + n], se2[nb32] as i32, se2[ss + nb32] as i32],
                               &[i32::MIN, i32::MIN, i16::MIN as i32, i16::MIN as i32]).map_err(at)?;
                        let (got, want): (Vec<i128>, Vec<i128>) = match sites {
                            Some(s) => (vec![s.e4m3_clamp as i128], vec![(clamp + s1.e4m3_clamp) as i128]),
                            None => {
                                let ob = r.get::<u64>(dob, 2 * os);
                                ((0..2).map(|v| ob[v * os..v * os + g].iter().sum::<u64>() as i128).collect(), vec![clamp as i128, s1.e4m3_clamp as i128])
                            }
                        };
                        r.same("K16B", rec, "E4M3 clamps (a vector each, or the two merged)", &got, &want).map_err(at)?;
                        r.compared("K16B", 2);
                    }
                    Ok(())
                })()
            }
            t => Err(format!("{}: unknown record tag {t} at byte {}", r.set, f.at - 1)),
        };
        r.record_ends(f.at);
        r.release();
        out?;
    }
    f.end().map_err(bad)
}

/// The seven observations a K record carries, in its order.
const KPREP_SITES: [&str; 7] = ["conv_preact_q69", "kda_v_preclamp", "l2norm_sh", "l2norm_neg_g2", "l2norm_zero_head", "af1_q69_preclamp", "kda_v_stored"];

/// `(dot i64, grid i32)` × n, as the writers interleave a matrix's raw rows.
fn raw_rows(f: &mut In, n: usize) -> Result<(Vec<i64>, Vec<i32>), String> {
    let (mut dots, mut grids) = (Vec::new(), Vec::new());
    for _ in 0..n {
        dots.push(f.i64()?);
        grids.push(f.i32()?);
    }
    Ok((dots, grids))
}

/// The KDA prep set: its K records, one whole layer each, through K9 (the convolutions, the L2 norms, the decay and
/// the update gates, the output gate) and the window push. The outputs are the record's, the windows after the push
/// are the record's inputs with the oldest slot replaced by the current projections, and the counters and the seven
/// observations are the record's. The C, L, Z and B records are the header's functions alone, not a kernel's.
fn run_kprep<D: Device>(r: &Run<D>, bytes: &[u8]) -> Result<(), String> {
    let bad = |e: String| format!("{}: {e}", r.set);
    let mut f = In { b: bytes, at: 0 };
    if f.take(8).map_err(bad)? != b"K3QKP1\0\0" {
        return Err(format!("{}: not the KDA prep vectors", r.set));
    }
    let luts = Luts::from_spec();
    let mut tables: Option<[Buf; 4]> = None;
    let mut rec = 0usize;
    loop {
        let tag = f.u8().map_err(bad)?;
        let cells = |a: usize, b: usize| a.checked_mul(b).ok_or(format!("{}: a size of a record overflows", r.set));
        match tag {
            0 => break,
            b'T' => {
                if tables.is_some() {
                    return Err(format!("{}: a second set of tables", r.set));
                }
                let (sig, expg, sp, exp) = (f.u16s(65536).map_err(bad)?, f.u16s(65536).map_err(bad)?, f.i16s(65536).map_err(bad)?, f.u16s(65536).map_err(bad)?);
                tables = Some([r.keep(&sig), r.keep(&expg), r.keep(&sp), r.keep(&exp)]);
            }
            b'C' => {
                let (d, exact) = (f.u32().map_err(bad)? as usize, f.u8().map_err(bad)? != 0);
                let expected = if exact { cells(d, 16)? + 12 } else { cells(d, 4)? + 34 };
                f.take(20 + cells(d, 24)? + expected).map_err(bad)?;
            }
            b'L' => {
                let n = f.u32().map_err(bad)? as usize;
                f.take(12 + cells(n, 18)? + 35).map_err(bad)?;
            }
            b'Z' => {
                let (heads, dk) = (f.u32().map_err(bad)? as usize, f.u32().map_err(bad)? as usize);
                f.take(5 + cells(cells(heads, dk)?, 18)? + cells(heads, 2)? + 8).map_err(bad)?;
            }
            b'B' => {
                let heads = f.u32().map_err(bad)? as usize;
                f.take(cells(heads, 14)? + 8).map_err(bad)?;
            }
            b'K' => {
                rec += 1;
                let tables = tables.ok_or(format!("{}: record {rec} comes before the tables", r.set))?;
                let (heads, dk, ring) = (f.u32().map_err(bad)? as usize, f.u32().map_err(bad)? as usize, f.u32().map_err(bad)? as usize);
                let d = cells(heads, dk)?;
                if ring >= 3 || d == 0 {
                    return Err(format!("{}: record {rec}: ring {ring}, {heads} heads of {dk}", r.set));
                }
                let (branch_a, e_dt) = (f.u8().map_err(bad)? != 0, f.i32().map_err(bad)?);
                let ew = [f.i32().map_err(bad)?, f.i32().map_err(bad)?, f.i32().map_err(bad)?];
                let q_scale = f.i64().map_err(bad)?;
                let (cur, cur_base) = (f.i32s(cells(3, d)?).map_err(bad)?, f.i32s(3).map_err(bad)?);
                let (win_file, wb_file) = (f.i32s(cells(9, d)?).map_err(bad)?, f.i32s(9).map_err(bad)?);
                let taps = f.i16s(cells(12, d)?).map_err(bad)?;
                let (zdots, zgrids) = raw_rows(&mut f, d).map_err(bad)?;
                let (dt, exp_a) = (f.i16s(d).map_err(bad)?, f.i16s(heads).map_err(bad)?);
                let (bdots, bgrids) = raw_rows(&mut f, heads).map_err(bad)?;
                let (gvals, gbase) = (f.i32s(d).map_err(bad)?, f.i32().map_err(bad)?);
                let (want_alpha, want_beta) = (f.u16s(d).map_err(bad)?, f.u16s(heads).map_err(bad)?);
                let (want_qn, want_kn, want_v) = (f.i16s(d).map_err(bad)?, f.i16s(d).map_err(bad)?, f.i32s(d).map_err(bad)?);
                let want_gate: Vec<i64> = f.u16s(d).map_err(bad)?.into_iter().map(i64::from).collect();
                let want_counters = [f.u64().map_err(bad)?, f.u64().map_err(bad)?, f.u64().map_err(bad)?, f.u64().map_err(bad)?];
                let mut want_obs = [None; 7];
                for o in want_obs.iter_mut() {
                    *o = flagged(&mut f).map_err(bad)?;
                }
                r.record_ends(f.at);
                let out: Result<(), String> = (|| {
                    // The windows as the device holds them: position i (oldest first) of a projection at slot (ring + i) % 3.
                    let slot = |i: usize| (ring + i) % 3;
                    let (mut win, mut wb) = (vec![0i32; 9 * d], vec![0i32; 9]);
                    for p in 0..3 {
                        for i in 0..3 {
                            win[(p * 3 + slot(i)) * d..(p * 3 + slot(i) + 1) * d].copy_from_slice(&win_file[(p * 3 + i) * d..(p * 3 + i + 1) * d]);
                            wb[p * 3 + slot(i)] = wb_file[p * 3 + i];
                        }
                    }
                    let b = KdaPrepBufs {
                        cur: r.up(&cur), cur_base: r.up(&cur_base), win: r.up(&win), win_base: r.up(&wb), taps: r.up(&taps),
                        zdots: r.up(&zdots), zgrids: r.up(&zgrids), dt: r.up(&dt), exp_a: r.up(&exp_a), bdots: r.up(&bdots), bgrids: r.up(&bgrids),
                        gvals: r.up(&gvals), gbase: r.up(&[gbase]), tables,
                        alpha: r.zeros(2 * d), beta: r.zeros(2 * heads), qn: r.zeros(2 * d), kn: r.zeros(2 * d), v: r.zeros(4 * d), gate: r.zeros(8 * d),
                        obs: r.zeros(8 * K9_OBS * heads), errs: r.zeros(4 * heads),
                    };
                    let block = (dk.next_power_of_two().max(32) as u32).min(256);
                    let sites = r.dev.k9(heads, dk, ring, block, &b, &KdaPrepConsts { ew, e_dt, branch_a, q_scale }, &luts);
                    r.dev.sync();
                    r.same("K9", rec, "alpha", &r.get::<u16>(b.alpha, d), &want_alpha)?;
                    r.same("K9", rec, "beta of head", &r.get::<u16>(b.beta, heads), &want_beta)?;
                    r.same("K9", rec, "normed q", &r.get::<i16>(b.qn, d), &want_qn)?;
                    r.same("K9", rec, "normed k", &r.get::<i16>(b.kn, d), &want_kn)?;
                    r.same("K9", rec, "v", &r.get::<i32>(b.v, d), &want_v)?;
                    r.same("K9", rec, "gate", &r.get::<i64>(b.gate, d), &want_gate)?;
                    // The push: the oldest slot of each projection now holds the current projection and its base.
                    for p in 0..3 {
                        win[(p * 3 + slot(0)) * d..(p * 3 + slot(0) + 1) * d].copy_from_slice(&cur[p * d..(p + 1) * d]);
                        wb[p * 3 + slot(0)] = cur_base[p];
                    }
                    r.same("K9", rec, "window value after the push", &r.get::<i32>(b.win, 9 * d), &win)?;
                    r.same("K9", rec, "window base after the push", &r.get::<i32>(b.win_base, 9), &wb)?;
                    let s = match sites {
                        Some(s) => s,
                        None => {
                            r.same("K9", rec, "error flag of head", &r.get::<i32>(b.errs, heads), &vec![0i32; heads])?;
                            let mut s = Sites::new();
                            k9_obs_to_sites(&r.get::<u64>(b.obs, K9_OBS * heads), heads, &mut s);
                            s
                        }
                    };
                    let by = |site: &str| s.fixed_grid_by_site.get(site).copied().unwrap_or(0);
                    let counters = [s.lut_domain_clamp, by("kda_v"), s.l2norm_round_sat, by("af1_q69")];
                    let seen: Vec<Option<u64>> = KPREP_SITES.iter().map(|k| s.amax.get(*k).map(|v| v.to_bits())).collect();
                    if counters != want_counters || seen[..] != want_obs[..] {
                        return Err(format!("{}: kernel K9, record {rec}: the device's counters {counters:?} and observations {seen:?}, the machine's {want_counters:?} and {want_obs:?}", r.set));
                    }
                    r.compared("K9", 1);
                    Ok(())
                })();
                r.release();
                out?;
            }
            t => return Err(format!("{}: unknown record tag {t} at byte {}", r.set, f.at - 1)),
        }
    }
    f.end().map_err(bad)?;
    k6_records(r)?;
    leaf_records(r)
}

/// K24 (BLAKE3 of the state tree's leaves): `TREE_LEAF` and int32 values drawn here, at 0, 1, 250, 251 (one
/// chunk, then two, around the tag's 24 bytes) and 16,384 values (K3.1's head, 65 chunks), each as two messages a
/// stride apart; every digest held to the tree's own `value_leaf`.
fn leaf_records<D: Device>(r: &Run<D>) -> Result<(), String> {
    let mut x = 0x9E6C_63D0_676A_9A99u64;
    let tag: &[u8] = kanonic_tags::TREE_LEAF;
    let bt = r.up(tag);
    for (rec, elems) in [0usize, 1, 250, 251, 16_384].into_iter().enumerate() {
        let vals: Vec<i32> = (0..elems)
            .map(|_| {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (x >> 32) as u32 as i32
            })
            .collect();
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let want = kanonic_tree::rules::value_leaf(&bytes);
        let two = [vals.clone(), vals].concat();
        let (bd, bo) = (r.up(&two), r.zeros(64));
        r.dev.blake3_leaves(bt, tag, bd, elems, elems, 2, bo);
        r.dev.sync();
        r.same("K24", rec + 1, "the two digests", &r.get::<u8>(bo, 64), &[want, want].concat()).map_err(|e| format!("{e} ({elems} values)"))?;
        r.compared("K24", 1);
    }
    Ok(())
}

/// K6 and K6P (the KDA recurrence: a thread a state column, and several): records
/// drawn here at (dk, dv) = (128, 128) (K3.1's), (32, 32) and (16, 48) (a width that does not fill K6P's block), each
/// launched as TWO heads (the record in both, so the per-head offsets are exercised), with a state near the i32 rails
/// (the update saturates), α at 0 and at its top, every value held to the machine's `ops::kda_head_step`: the state after
/// the step, o, the amax and the saturations. K6P is left on (the default).
fn k6_records<D: Device>(r: &Run<D>) -> Result<(), String> {
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut next = |lo: i64, hi: i64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        lo + (x % ((hi - lo + 1) as u64)) as i64
    };
    let mut rec = 0usize;
    for (dk, dv) in [(128usize, 128usize), (32, 32), (16, 48)] {
        for case in 0..3 {
            rec += 1;
            let n = dk * dv;
            let st: Vec<i32> = (0..n).map(|_| if case == 2 { next(i32::MAX as i64 - 4096, i32::MAX as i64) as i32 } else { next(-(1 << 30), 1 << 30) as i32 }).collect();
            let alpha: Vec<u16> = (0..dk).map(|i| if i == 0 { 0 } else if i == dk - 1 { u16::MAX } else { next(0, 65535) as u16 }).collect();
            let beta = next(0, 65535) as u16;
            let k: Vec<i16> = (0..dk).map(|_| next(-32768, 32767) as i16).collect();
            let q: Vec<i16> = (0..dk).map(|_| next(-32768, 32767) as i16).collect();
            let v: Vec<i32> = (0..dv).map(|_| next(-32768, 32767) as i32).collect();
            let mut want_st = st.clone();
            let mut want_sat = 0u64;
            let (want_o, want_amax) = kanonic_machine::ops::kda_head_step(&mut want_st, dk, dv, &alpha, beta, &k, &q, &v, &mut |_| {}, &mut |_| {}, &mut want_sat);
            let two = |a: &[i32]| [a, a].concat();
            for (k6p, kernel) in [(false, "K6"), (true, "K6P")] {
                r.dev.set_k6p(k6p);
                let (bst, ba, bb) = (r.up(&two(&st)), r.up(&[alpha.clone(), alpha.clone()].concat()), r.up(&[beta, beta]));
                let (bk, bq, bv) = (r.up(&[k.clone(), k.clone()].concat()), r.up(&[q.clone(), q.clone()].concat()), r.up(&two(&v)));
                let (bo, bam, bsa) = (r.zeros(8 * 2 * dv), r.zeros(16), r.zeros(16));
                r.dev.k6(bst, dk, dv, 2, ba, bb, bk, bq, bv, bo, bam, bsa);
                r.dev.sync();
                let at = |e: String| format!("{e} ({dk} x {dv})");
                r.same(kernel, rec, "state after the step", &r.get::<i32>(bst, 2 * n), &two(&want_st)).map_err(at)?;
                r.same(kernel, rec, "o", &r.get::<i64>(bo, 2 * dv), &[want_o.clone(), want_o.clone()].concat()).map_err(at)?;
                r.same(kernel, rec, "state amax a head", &r.get::<i64>(bam, 2), &[want_amax, want_amax]).map_err(at)?;
                r.same(kernel, rec, "saturations a head", &r.get::<u64>(bsa, 2), &[want_sat, want_sat]).map_err(at)?;
                r.compared(kernel, 1);
            }
            r.release();
        }
    }
    r.dev.set_k6p(true);
    Ok(())
}

/// The sets this build runs, in the manifest's order. A set of the manifest with no runner is a refusal, never a skip.
fn run_set<D: Device>(r: &Run<D>, bytes: &[u8]) -> Result<(), String> {
    match r.set {
        "exact" => run_exact(r, bytes),
        "af1b" => run_af1b(r, bytes),
        "norm" => run_norm(r, bytes),
        "dense" => run_dense(r, bytes),
        "kprep" => run_kprep(r, bytes),
        "mix" => run_mix(r, bytes),
        "moe" => run_moe(r, bytes),
        "mla" => run_mla(r, bytes),
        "dsa" => run_dsa(r, bytes),
        other => Err(format!("{other}: no runner for the set")),
    }
}

/// The runner over the sets named, on `dev`: every record of each through the device's own kernels. A device or
/// driver failure (the device's methods panic on one) is returned as a refusal.
///
/// `wrong_readback` is the control for "a device that answers wrong on intact input": the n-th buffer readback
/// from the device (counted from 1 over the whole run) is altered by one bit before it is compared. With it the run
/// must fail, naming the kernel and the record that readback belongs to; a run that passes with it did not compare
/// that readback, or did not run on the device at all. [`Qualified::readbacks`] of a plain run is the last ordinal.
pub fn qualify_sets<D: Device>(dev: &D, corpus: &Corpus, sets: &[&'static str], wrong_readback: Option<u64>) -> Result<Qualified, String> {
    let t0 = Instant::now();
    let readbacks = Cell::new(0u64);
    let mut coverage = Vec::new();
    for &set in sets {
        coverage.extend(run_guarded(dev, set, corpus.set(set), &readbacks, wrong_readback)?.0);
    }
    if let Some(n) = wrong_readback {
        let total = readbacks.get();
        return Err(if n == 0 || n > total {
            format!("the wrong-answer control: there is no readback {n} (the run has {total})")
        } else {
            format!("the wrong-answer control altered readback {n} of {total} and nothing differed")
        });
    }
    Ok(Qualified { device: dev.name(), coverage, readbacks: readbacks.get(), seconds: t0.elapsed().as_secs_f64() })
}

/// One set on `dev`, a device or driver failure (the device's methods panic on one) returned as a refusal.
fn run_guarded<D: Device>(dev: &D, set: &'static str, bytes: &[u8], readbacks: &Cell<u64>, wrong_readback: Option<u64>) -> Result<(Vec<Coverage>, Vec<usize>), String> {
    let body = std::panic::AssertUnwindSafe(|| {
        let run = Run { dev, set, bufs: RefCell::default(), kept: RefCell::default(), coverage: RefCell::default(), readbacks, wrong_readback, record_ends: RefCell::default() };
        let out = run_set(&run, bytes);
        run.release();
        run.release_kept();
        out.map(|()| (run.coverage.into_inner(), run.record_ends.into_inner()))
    });
    match std::panic::catch_unwind(body) {
        Ok(r) => r,
        Err(p) => {
            let why = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            Err(format!("the device failed during qualification: {why}"))
        }
    }
}

/// ONE set's records from bytes the CALLER vouches for, on `dev`: the runner with no manifest behind it. It admits
/// nothing ([`admit`] and the open path take a [`Corpus`], which only authenticated bytes make). It is here so that a
/// check of the runner can alter a set and see what the runner itself refuses once the digest is out of the way.
/// Returns what ran, and the byte where each record a kernel ran ended (a record's expected values lie just before
/// its end; the exact and the AF1 sets are read whole, and give their last record's end alone).
pub fn run_unauthenticated_set<D: Device>(dev: &D, set: &str, bytes: &[u8]) -> Result<(Vec<Coverage>, Vec<usize>), String> {
    let set = MANIFEST.iter().find(|e| e.set == set).ok_or(format!("{set}: not a set of the manifest"))?.set;
    run_guarded(dev, set, bytes, &Cell::new(0), None)
}

/// Every set of the manifest on `dev`. The caller holds the result to its pins with [`Qualified::require`].
pub fn qualify<D: Device>(dev: &D, corpus: &Corpus) -> Result<Qualified, String> {
    let sets: Vec<&'static str> = MANIFEST.iter().map(|e| e.set).collect();
    qualify_sets(dev, corpus, &sets, None)
}

/// A device admitted to serve: the whole manifest runs on `dev` and its coverage is exactly `pins`. The device comes
/// back only then, with what ran.
pub fn admit<D: Device>(dev: D, corpus: &Corpus, pins: &[(&str, &str, u64)]) -> Result<(D, Qualified), String> {
    let q = qualify(&dev, corpus)?;
    q.require(pins)?;
    Ok((dev, q))
}

/// The open path of a device that serves a caller: the corpus under `vectors` is authenticated FIRST (before `load`
/// touches a driver), then the device `load` makes is admitted on `pins`, and only an admitted device is returned.
/// [`CudaDevice::open`] is this with the PTX's loader and [`PINS`]; it is generic so that the path itself, and not
/// only its parts, runs on the host device.
pub fn open_qualified<D: Device>(vectors: &Path, load: impl FnOnce() -> Result<D, String>, pins: &[(&str, &str, u64)]) -> Result<D, String> {
    let corpus = Corpus::open(vectors)?;
    let (dev, q) = admit(load()?, &corpus, pins)?;
    eprintln!("GPU qualified: {} on the {} vector sets of manifest {MANIFEST_VERSION} ({} buffer readbacks compared, {:.2} s)",
              q.device, MANIFEST.len(), q.readbacks, q.seconds);
    Ok(dev)
}

/// The card a PTX opens, through the runner and [`PINS`], for the standalone checker: what [`CudaDevice::open`]
/// decides, and with `wrong_readback` the wrong-answer control on the card (which must fail at its kernel and record;
/// a control that passes did not run on the device). The corpus is authenticated before the driver is touched.
pub fn check_ptx(ptx: &str, vectors: &Path, wrong_readback: Option<u64>) -> Result<Qualified, String> {
    let corpus = Corpus::open(vectors)?;
    let dev = CudaDevice::load(ptx)?;
    let sets: Vec<&'static str> = MANIFEST.iter().map(|e| e.set).collect();
    let q = qualify_sets(&dev, &corpus, &sets, wrong_readback)?;
    q.require(&PINS)?;
    Ok(q)
}
