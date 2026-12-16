//! Row-parallel loops for K3-Q. `std` only.
//!
//! **Bit-identity by construction.** A caller splits `0..n` rows into contiguous chunks; each chunk runs the SAME
//! per-row code it ran before, and the chunk results come back IN CHUNK ORDER. Nothing that crosses rows is computed
//! here: no sum, no max, no rounding. A per-row value cannot depend on which thread computed it. Whatever a caller
//! accumulates across chunks (site counters) it merges itself, with an operation that is order-independent (sum, max).
//!
//! The thread count is the caller's ([`set_threads`], the CLI's `--threads N`; the library reads no
//! environment), else `available_parallelism`, fixed at its first use. A matrix too
//! small for two chunks of [`MIN_ROWS_PER_CHUNK`] runs as one chunk on the caller's thread.
//!
//! **A thread the OS refuses is not a failure.** Each worker is asked for with `Builder::spawn_scoped`, which returns
//! the refusal (`Scope::spawn` panics on it). A refused chunk runs on the caller's thread, in its place in the chunk
//! order: the same values, more slowly. A referee whose machine is short of threads still rules.

use std::ops::Range;
use std::sync::{Mutex, OnceLock};

/// The fewest rows a chunk is given: below this, a thread spawn costs more than the rows it would compute.
pub const MIN_ROWS_PER_CHUNK: usize = 64;

static N: OnceLock<usize> = OnceLock::new();

/// Fix the worker count for this process (`n` ≥ 1), before the first parallel loop. `false`: already fixed (by an
/// earlier call or a first use), and unchanged.
pub fn set_threads(n: usize) -> bool {
    n >= 1 && N.set(n).is_ok()
}

/// The worker count: the one [`set_threads`] fixed, or the machine's available parallelism.
pub fn threads() -> usize {
    *N.get_or_init(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
}

/// The contiguous chunks `0..n` is split into: `min(threads(), n / MIN_ROWS_PER_CHUNK)` of them, at least one.
pub fn chunks(n: usize) -> Vec<Range<usize>> {
    chunks_min(n, MIN_ROWS_PER_CHUNK)
}

/// [`chunks`] with a caller-given fewest items a chunk (16 experts, each a few hundred microseconds of
/// work, would be one chunk under the 64-row minimum).
pub(crate) fn chunks_min(n: usize, min: usize) -> Vec<Range<usize>> {
    let t = threads().min(n / min.max(1)).max(1);
    let size = n.div_ceil(t).max(1);
    (0..t).map(|i| (i * size).min(n)..((i + 1) * size).min(n)).filter(|r| !r.is_empty() || n == 0).collect()
}

/// A scoped worker running `f`, or `None` when the OS refuses the thread: the caller then runs that chunk itself.
fn spawn_worker<'scope, R: Send + 'scope>(sc: &'scope std::thread::Scope<'scope, '_>, f: impl FnOnce() -> R + Send + 'scope) -> Option<std::thread::ScopedJoinHandle<'scope, R>> {
    #[cfg(test)]
    if tests::is_refused() {
        return None;
    }
    std::thread::Builder::new().spawn_scoped(sc, f).ok()
}

/// Run `f` on each chunk of `0..n` and return the results in chunk order. One chunk runs on the caller's thread; more
/// run under `std::thread::scope`, each on its own worker, or on the caller's thread when the OS refuses the worker. A
/// worker's panic is re-raised here, so an assertion inside `f` still aborts the run.
pub fn par_chunks<R: Send>(n: usize, f: impl Fn(Range<usize>) -> R + Sync) -> Vec<R> {
    par_chunks_min(n, MIN_ROWS_PER_CHUNK, f)
}

/// [`par_chunks_min`] over a mutable slice of whole items (`item_len` elements each): each chunk of items gets its own
/// disjoint mutable sub-slice, split in order with `split_at_mut` (a KDA layer's per-head state). The same
/// contract: chunk order, a worker's panic re-raised.
pub fn par_chunks_mut_min<T: Send, R: Send>(
    data: &mut [T],
    item_len: usize,
    min: usize,
    f: impl Fn(Range<usize>, &mut [T]) -> R + Sync,
) -> Vec<R> {
    let n = if item_len == 0 { 0 } else { data.len() / item_len };
    assert_eq!(n * item_len, data.len(), "par_chunks_mut_min: the slice is not a whole number of items");
    let mut parts: Vec<(Range<usize>, &mut [T])> = Vec::new();
    let mut rest = data;
    for r in chunks_min(n, min) {
        let (a, b) = std::mem::take(&mut rest).split_at_mut(r.len() * item_len);
        parts.push((r, a));
        rest = b;
    }
    if parts.len() <= 1 {
        return parts.into_iter().map(|(r, s)| f(r, s)).collect();
    }
    // Each chunk waits in its slot, so a refused worker leaves its sub-slice for the caller's thread to take.
    let slots: Vec<Mutex<Option<(Range<usize>, &mut [T])>>> = parts.into_iter().map(|p| Mutex::new(Some(p))).collect();
    std::thread::scope(|sc| {
        let f = &f;
        let hs: Vec<_> = slots.iter().map(|slot| spawn_worker(sc, move || {
            let (r, s) = take_chunk(slot);
            f(r, s)
        })).collect();
        hs.into_iter()
            .zip(&slots)
            .map(|(h, slot)| match h {
                Some(h) => h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)),
                None => {
                    let (r, s) = take_chunk(slot);
                    f(r, s)
                }
            })
            .collect()
    })
}

/// The chunk waiting in `slot`: taken once, by its worker or by the caller's thread.
fn take_chunk<'a, T>(slot: &Mutex<Option<(Range<usize>, &'a mut [T])>>) -> (Range<usize>, &'a mut [T]) {
    slot.lock().unwrap_or_else(|p| p.into_inner()).take().expect("each chunk runs once")
}

/// [`par_chunks`] over [`chunks_min`]: the same contract (chunk order, a worker's panic re-raised), a caller-given
/// fewest items a chunk.
pub fn par_chunks_min<R: Send>(n: usize, min: usize, f: impl Fn(Range<usize>) -> R + Sync) -> Vec<R> {
    let cs = chunks_min(n, min);
    if cs.len() <= 1 {
        return cs.into_iter().map(&f).collect();
    }
    std::thread::scope(|s| {
        let f = &f;
        let hs: Vec<_> = cs.into_iter().map(|r| (r.clone(), spawn_worker(s, move || f(r)))).collect();
        hs.into_iter()
            .map(|(r, h)| match h {
                Some(h) => h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)),
                None => f(r),
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    thread_local! {
        /// Refuse every `n`-th worker asked for on this thread (0: none).
        static REFUSE_EVERY: Cell<usize> = const { Cell::new(0) };
        static ASKED: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn is_refused() -> bool {
        let n = REFUSE_EVERY.get();
        let asked = ASKED.get() + 1;
        ASKED.set(asked);
        n > 0 && asked % n == 0
    }

    /// **A worker the OS refuses runs its chunk on the caller's thread**, in its place: both helpers return what they
    /// return with every worker granted, in chunk order, with every worker refused and with every second one refused (a
    /// granted chunk next to a refused one). The refusal is seeded here, where `Builder::spawn_scoped` reports it. Each
    /// chunk records the thread it ran on: granted, none runs on the caller's; refused, some do (or the run proves
    /// nothing).
    #[test]
    fn a_refused_worker_runs_its_chunk_inline_in_chunk_order() {
        let n = 5000;
        assert!(chunks(n).len() > 2, "the premise: several chunks (threads {})", threads());
        let me = std::thread::current().id();
        // The rows in order, and how many chunks of each helper ran on the caller's thread.
        let run = || {
            let parts = par_chunks(n, |r| (std::thread::current().id() == me, r.collect::<Vec<_>>()));
            let mut v = vec![0usize; n * 3];
            let sums = par_chunks_mut_min(&mut v, 3, MIN_ROWS_PER_CHUNK, |r, s| {
                for (i, item) in r.clone().zip(s.chunks_exact_mut(3)) {
                    item.copy_from_slice(&[i, 2 * i, 3 * i]);
                }
                (std::thread::current().id() == me, r.sum::<usize>())
            });
            let inline = (parts.iter().filter(|p| p.0).count(), sums.iter().filter(|p| p.0).count());
            (parts.into_iter().flat_map(|p| p.1).collect::<Vec<_>>(), v, sums.into_iter().map(|p| p.1).collect::<Vec<_>>(), inline)
        };
        let (rows, stamped, sums, inline) = run();
        assert_eq!(rows, (0..n).collect::<Vec<_>>());
        assert_eq!(inline, (0, 0), "granted: every chunk ran on a worker");
        for every in [1, 2] {
            REFUSE_EVERY.set(every);
            ASKED.set(0);
            let got = run();
            REFUSE_EVERY.set(0);
            assert!(got.3 .0 > 0 && got.3 .1 > 0, "every {every}: no chunk ran on the caller's thread ({:?}), so this run proves nothing", got.3);
            assert_eq!(got.0, rows, "par_chunks, every {every}-th worker refused");
            assert_eq!((&got.1, &got.2), (&stamped, &sums), "par_chunks_mut_min, every {every}-th worker refused");
        }
    }

    #[test]
    fn chunks_cover_every_row_once_in_order() {
        for n in [0usize, 1, 63, 64, 65, 127, 128, 1000, 3072, 3584, 7168, 12288] {
            let cs = chunks(n);
            let flat: Vec<usize> = cs.iter().flat_map(|r| r.clone()).collect();
            assert_eq!(flat, (0..n).collect::<Vec<_>>(), "n = {n}: chunks {cs:?}");
        }
    }

    #[test]
    fn par_chunks_returns_chunk_order() {
        let n = 5000;
        let got: Vec<usize> = par_chunks(n, |r| r.collect::<Vec<_>>()).into_iter().flatten().collect();
        assert_eq!(got, (0..n).collect::<Vec<_>>());
    }
}
