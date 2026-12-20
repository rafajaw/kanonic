//! [`MatmulBackend::release`] frees EVERY buffer the GPU backend holds on its device, so what a referee's rule
//! needs there never depends on the rules before it (the referee releases before each rule's run on the backend). On
//! the HOST device, which counts its live bytes:
//! - a fresh backend's run of the rooted fixture (DSA, MLA, KDA, MoE and dense layers, every kind of device buffer:
//!   the premise is checked from the backend's counters) computes the machine's run and leaves buffers held;
//! - after a release the device holds NOTHING;
//! - the next run on the released backend is the machine's run again, peaks exactly as the fresh backend's did, and
//!   leaves exactly what the fresh backend's left;
//! - a release on a backend that holds nothing is a no-op (no memory call).
//!
//! [`MatmulBackend::release`]: kanonic_machine::model::MatmulBackend::release

use kanonic_dispute::honest::{load_model_rooted, tokens_rooted};
use kanonic_gpu::backend::{GpuBackend, HostDevice};
use kanonic_machine::model::Model;
use kanonic_machine::sites::Sites;

const N: usize = 6;

/// The run of the first `N` rooted tokens from an empty state: every token's logits, the final state's bytes (synced
/// from the device first) and the Sites.
fn run(m: &Model, toks: &[usize]) -> (Vec<Vec<i64>>, Vec<u8>, String) {
    let mut st = m.new_state();
    let mut si = Sites::new();
    let logits = toks.iter().map(|&t| m.step(&mut st, t, &mut si)).collect();
    m.sync_state(&mut st);
    (logits, st.serialize(), format!("{si:?}"))
}

#[test]
fn a_release_frees_every_device_buffer_and_the_next_run_is_a_fresh_backends() {
    let toks = tokens_rooted();
    let toks = &toks[..N];
    let want = run(&load_model_rooted(), toks);

    let dev = HostDevice::default();
    let mem = dev.memory();
    let backend = GpuBackend::new(dev).with_layer_step(true);
    let stats = backend.stats();
    let mut model = load_model_rooted();
    model.set_backend(Box::new(backend));
    assert_eq!(mem.live.get(), 0, "the premise: a fresh backend holds nothing");
    assert_eq!(run(&model, toks), want, "the premise: the backend computes the machine's run");
    let (held, peak) = (mem.live.get(), mem.peak.get());
    // Every kind of device buffer was made: resident weights, the KDA layers' states and windows (whole attentions or
    // whole-layer steps), the MLA and DSA mirrors, the experts' middle and the dense MLP's chain (their scratch and
    // tables).
    for (what, n) in [
        ("tensors uploaded", stats.tensors_uploaded.get()),
        ("whole KDA attentions or layer steps", stats.katt_calls.get() + stats.layer_calls.get()),
        ("MLA cores", stats.mla_calls.get()),
        ("DSA score sets", stats.dsa_calls.get()),
        ("expert products", stats.dp4a_products.get() + stats.layer_calls.get()),
    ] {
        assert!(n > 0, "the premise: the run made {what} on the device (0)");
    }
    assert!(held > 0, "the premise: after a run the device holds buffers");

    model.release_backend();
    assert_eq!(mem.live.get(), 0, "after a release the device holds nothing (it held {held} bytes)");

    mem.peak.set(0);
    assert_eq!(run(&model, toks), want, "the run after a release is the machine's run");
    assert_eq!(mem.peak.get(), peak, "the run after a release peaks as the fresh backend's did");
    assert_eq!(mem.live.get(), held, "the run after a release holds what the fresh backend's held");

    // A release on a backend that holds nothing: no memory call, nothing held.
    let dev = HostDevice::default();
    let (mem, calls) = (dev.memory(), dev.calls());
    let mut empty = load_model_rooted();
    empty.set_backend(Box::new(GpuBackend::new(dev)));
    let before = calls.get();
    empty.release_backend();
    assert_eq!((calls.get(), mem.live.get()), (before, 0), "a release on a backend that holds nothing");
    eprintln!("a run of {N} tokens held {held} bytes on the device (peak {peak}); after a release 0, and the next run the same");
}

/// **The split's release frees EVERY device** (multi-GPU, `kanonic_gpu::split`): over three host devices (the rooted
/// fixture's 8 layers split 0-1, 2-4, 5-7) the run is the machine's and every device holds buffers (the premise: each
/// holds its own layers' work); after ONE release every device holds nothing; the next run is the machine's again.
#[test]
fn a_release_frees_every_device_of_a_split() {
    let toks = tokens_rooted();
    let toks = &toks[..N];
    let want = run(&load_model_rooted(), toks);
    let devs: Vec<HostDevice> = (0..3).map(|_| HostDevice::default()).collect();
    let mems: Vec<_> = devs.iter().map(|d| d.memory()).collect();
    let mut model = load_model_rooted();
    let layers = model.cfg.num_hidden_layers;
    let cards = devs.into_iter().map(|d| GpuBackend::new(d).with_layer_step(true)).collect();
    model.set_backend(Box::new(kanonic_gpu::split::SplitBackend::build(cards, layers)));
    assert_eq!(run(&model, toks), want, "the premise: the split computes the machine's run");
    let held: Vec<usize> = mems.iter().map(|m| m.live.get()).collect();
    assert!(held.iter().all(|&h| h > 0), "the premise: after a run every device holds buffers: {held:?}");
    model.release_backend();
    let after: Vec<usize> = mems.iter().map(|m| m.live.get()).collect();
    assert!(after.iter().all(|&a| a == 0), "after a release every device holds nothing: {held:?} -> {after:?}");
    assert_eq!(run(&model, toks), want, "the run after a release is the machine's run");
    eprintln!("a split over 3 devices held {held:?} bytes; after a release {after:?}");
}

/// **A release that fails partway RETIRES the backend.** The release drains its records as it frees, so
/// after a free fails the device may hold buffers no record names, and a later release cannot free them. On the host
/// device with a ONE-shot fault at the release's second memory call (the device recovers after it): the release fails,
/// part of what was held is freed and part is not, and every later release refuses by name ("retired"), so the
/// referee's next rule on this backend fails on the device and runs on the CPU, never on a device in an unknown state.
#[test]
fn a_release_that_fails_partway_retires_the_backend() {
    let toks = tokens_rooted();
    let toks = &toks[..N];
    let dev = HostDevice::default();
    let (mem, calls, once) = (dev.memory(), dev.calls(), dev.get_one_shot_fault_slot());
    let mut model = load_model_rooted();
    model.set_backend(Box::new(GpuBackend::new(dev).with_layer_step(true)));
    let _ = run(&model, toks);
    let held = mem.live.get();
    assert!(held > 0, "the premise: after a run the device holds buffers");
    once.set(Some(calls.get() + 2));
    let first = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| model.release_backend()));
    let msg = |p: Box<dyn std::any::Any + Send>| p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
    let first = first.err().map(msg).expect("the release fails at its second memory call");
    assert!(first.contains("one-shot fault"), "the premise: the seeded fault: {first}");
    let after = mem.live.get();
    assert!(after > 0 && after < held, "partway: {held} bytes held, {after} after the failed release");
    let second = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| model.release_backend()));
    let second = second.err().map(msg).expect("a retired backend refuses the next release");
    assert!(second.contains("retired"), "by name: {second}");
    assert_eq!(mem.live.get(), after, "the retired backend touched nothing");
    eprintln!("a release failed partway: {held} -> {after} bytes held; the backend is retired");
}

/// **A one-shot write failure in an upload leaves no live bytes.** The upload allocates, then writes;
/// the cache inserts only after the write. With the write's memory call failed the allocation belongs to no record, and
/// a release that frees only recorded buffers left eight bytes live through a successful release and a retry. The
/// owner guard frees it on the unwind; the retry and the second release leave nothing.
#[test]
fn a_one_shot_write_failure_in_an_upload_leaves_no_live_bytes() {
    let toks = tokens_rooted();
    let toks = &toks[..N];
    let dev = HostDevice::default();
    let (mem, calls, once) = (dev.memory(), dev.calls(), dev.get_one_shot_fault_slot());
    let mut model = load_model_rooted();
    model.set_backend(Box::new(GpuBackend::new(dev).with_layer_step(true)));
    // The first memory call is the first upload's alloc; the second its write: fail the write.
    once.set(Some(2));
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&model, toks)));
    assert!(failed.is_err(), "the seeded write fault unwinds the run");
    model.release_backend();
    assert_eq!(mem.live.get(), 0, "the failed upload's allocation is freed by its owner");
    // The one-shot fault is spent: the retry and the second release leave nothing live.
    assert_eq!(run(&model, toks).0.len(), N, "the retry runs");
    model.release_backend();
    assert_eq!(mem.live.get(), 0, "the retry and the second release leave nothing");
    assert!(calls.get() > 2, "the premise: the calls were counted");
}

/// **The routed experts' table is freed with the rest** (the layer step's K3PDAS route): with every routed expert of
/// every layer preloaded, the run routes on the device (its table built, one a MoE layer) and is the machine's; after a
/// release the device holds nothing, the tables included.
#[test]
fn a_release_frees_the_routed_experts_tables() {
    let toks = tokens_rooted();
    let toks = &toks[..N];
    let want = run(&load_model_rooted(), toks);
    let dev = HostDevice::default();
    let mem = dev.memory();
    let backend = GpuBackend::new(dev).with_layer_step(true);
    let stats = backend.stats();
    let mut model = load_model_rooted();
    model.set_backend(Box::new(backend));
    let preloaded: usize = (0..model.cfg.num_hidden_layers).map(|l| model.preload_experts(l)).sum();
    assert!(preloaded > 0, "the premise: the fixture has routed experts to preload");
    assert_eq!(run(&model, toks), want, "the routed run is the machine's run");
    assert!(stats.k3pdas_calls.get() > 0, "the premise: the run routed its experts on the device");
    let held = mem.live.get();
    model.release_backend();
    assert_eq!(mem.live.get(), 0, "after a release the device holds nothing, the expert tables included (it held {held} bytes)");
}
