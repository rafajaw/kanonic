//! Opt-in wall-clock spans for the machine's phases.
//!
//! Nothing is recorded unless the caller switched it on ([`switch_on`]; the library reads no environment). A span records, when dropped, its
//! INCLUSIVE time and its SELF time (inclusive minus the inclusive time of the spans opened and closed inside it on
//! the same thread), so spans nest and a section's own work can be told from the calls nested in it. A span around a
//! parallel matmul includes that call's thread spawns and its workers' wall time; spans opened on worker threads are
//! recorded in those threads' tables, which [`take`] does not read. No span reads or writes a value the machine
//! computes.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

static ON: AtomicBool = AtomicBool::new(false);

/// Switch the spans on for this process (the CLI's `--section-times 1`). Off by default.
pub fn switch_on() {
    ON.store(true, Ordering::Relaxed);
}

/// Whether the spans are on.
pub fn enabled() -> bool {
    ON.load(Ordering::Relaxed)
}

/// One span name's totals: inclusive seconds, self seconds, calls.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Totals {
    pub incl_s: f64,
    pub self_s: f64,
    pub calls: u64,
}

thread_local! {
    static TABLE: RefCell<Vec<(&'static str, Totals)>> = const { RefCell::new(Vec::new()) };
    /// The open spans' children time so far, innermost last.
    static STACK: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// A running span; it records when dropped.
pub struct Span {
    name: &'static str,
    t0: Option<Instant>,
}

/// Start a span named `name` (a no-op unless timing is on).
pub fn span(name: &'static str) -> Span {
    if !enabled() {
        return Span { name, t0: None };
    }
    STACK.with(|s| s.borrow_mut().push(0.0));
    Span { name, t0: Some(Instant::now()) }
}

impl Drop for Span {
    fn drop(&mut self) {
        let Some(t0) = self.t0 else { return };
        let incl = t0.elapsed().as_secs_f64();
        // Pop this span's frame (its children's time) and charge its inclusive time to its parent's frame. Spans are
        // dropped in reverse order of creation on one thread (scoped guards), so the top frame is this span's.
        let children = STACK.with(|s| {
            let mut s = s.borrow_mut();
            let c = s.pop().expect("a timing span closed with no open frame");
            if let Some(parent) = s.last_mut() {
                *parent += incl;
            }
            c
        });
        let own = (incl - children).max(0.0);
        TABLE.with(|t| {
            let mut t = t.borrow_mut();
            match t.iter_mut().find(|(n, _)| *n == self.name) {
                Some((_, e)) => {
                    e.incl_s += incl;
                    e.self_s += own;
                    e.calls += 1;
                }
                None => t.push((self.name, Totals { incl_s: incl, self_s: own, calls: 1 })),
            }
        });
    }
}

/// The calling thread's spans so far, in first-seen order, and clears them.
pub fn take() -> Vec<(&'static str, Totals)> {
    TABLE.with(|t| std::mem::take(&mut *t.borrow_mut()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn busy(ms: u64) {
        let t = Instant::now();
        while t.elapsed().as_millis() < ms as u128 {
            std::hint::spin_loop();
        }
    }

    /// Self time is inclusive minus the direct children's inclusive time, and the self times of a tree sum to its
    /// root's inclusive time. It switches the spans on itself (no environment), so it always runs.
    #[test]
    fn self_time_subtracts_the_children() {
        switch_on();
        assert!(enabled(), "the premise: the spans are on");
        let _ = take();
        {
            let _root = span("t.root");
            busy(20);
            {
                let _a = span("t.a");
                busy(30);
                {
                    let _b = span("t.b");
                    busy(10);
                }
            }
            busy(5);
        }
        let got: std::collections::BTreeMap<_, _> = take().into_iter().collect();
        let (root, a, b) = (got["t.root"], got["t.a"], got["t.b"]);
        assert!((root.self_s - (root.incl_s - a.incl_s)).abs() < 1e-9, "root self = root - a");
        assert!((a.self_s - (a.incl_s - b.incl_s)).abs() < 1e-9, "a self = a - b");
        assert!((b.self_s - b.incl_s).abs() < 1e-9, "a leaf's self is its inclusive time");
        let sum = root.self_s + a.self_s + b.self_s;
        assert!((sum - root.incl_s).abs() < 1e-9, "the self times sum to the root's inclusive time");
        assert!(a.self_s > 0.025 && b.self_s > 0.008 && root.self_s > 0.02, "each span kept its own work: {got:?}");
    }
}
