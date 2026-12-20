//! A KDA + MoE layer over a CHUNK of tokens through the backend's `layer_device_chunk`, on the HOST device
//! (each kernel's result computed by the machine's own functions; the chunk's bookkeeping is what is under test: the
//! layout of the chunk's tokens, the state and the conv windows' ring advanced token by token, each token's
//! observations, each token's FFN half). The fixture model with the backend, stepped in chunks, must equal the plain CPU
//! model stepped token by token: every token's logits, the Sites, the final state once synced back. And an MLA
//! layer's attention half over the chunk (the model drives it, its products batched), under the same equalities.

use kanonic_dispute::honest::{load_model_dsa_rooted, load_model_rooted, tokens_rooted};
use kanonic_gpu::backend::{GpuBackend, HostDevice};
use kanonic_load::config::LayerKind;
use kanonic_machine::model::{Model, TraceAt, WeightFault};
use kanonic_machine::sites::Sites;
use kanonic_machine::state::{LayerState, State};

/// The fixture's layers the chunk takes: KDA attention with a MoE FFN.
fn kda_moe_layers(m: &Model) -> u64 {
    (0..m.cfg.num_hidden_layers).filter(|&l| m.cfg.layer_kind(l) == LayerKind::Kda && m.cfg.is_moe(l)).count() as u64
}

/// The fixture's MLA layers, and those of them with the DSA indexer.
fn mla_layers(m: &Model) -> (u64, u64) {
    let mla: Vec<usize> = (0..m.cfg.num_hidden_layers).filter(|&l| m.cfg.layer_kind(l) == LayerKind::Mla).collect();
    (mla.len() as u64, mla.iter().filter(|&&l| m.cfg.is_dsa(l)).count() as u64)
}

/// The same large nonzero recurrence state in every KDA layer of `st` (it saturates the state, and its first upload is
/// not zeros).
fn fill_big(st: &mut State) {
    let mut x: u64 = 0x6a6_5a7;
    for ls in st.layers.iter_mut() {
        if let LayerState::Kda(k) = ls {
            for v in k.s_mut().iter_mut() {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *v = if (x >> 63) == 1 { i32::MAX - (x >> 40) as i32 % 1000 } else { i32::MIN + (x >> 40) as i32 % 1000 };
            }
        }
    }
}

struct Run {
    chunk_calls: u64,
    chunk_tokens: u64,
    layer_calls: u64,
    ffn_calls: u64,
    expert_bytes_peak: u64,
    expert_evictions: u64,
    grouped_pairs: u64,
    mla_chunk_calls: u64,
    mla_chunk_tokens: u64,
    mla_calls: u64,
    dsa_calls: u64,
    ffn_chunk_calls: u64,
    ffn_chunk_tokens: u64,
    dp4a_products: u64,
    k3pdam_calls: u64,
    k3pdam_items: u64,
    k3pdas_calls: u64,
    bf16_groups: u64,
    bf16_stored: u64,
    mla_halves: u64,
}

/// The CPU model token by token against the host device in chunks of `sizes` (cycled) over the fixture's first `n`
/// tokens, with `fault` armed on both for the whole run when given. Asserts every token's logits, every value of the trace
/// (each token's `Mid` and `Out` at every layer: what the posts commit to), the Sites and the final state equal, and
/// returns the device's counters.
fn run(sizes: &[usize], n: usize, big: bool, fault: Option<WeightFault>) -> Run {
    run_budget(sizes, n, big, fault, None, true, None)
}

/// [`run`] with an expert byte budget on the device (each launch's experts pinned, every other one evicted beyond it),
/// the chunk switched on or off, and the DSA top-k overridden on both models when `topk` is given.
#[allow(clippy::too_many_arguments)]
fn run_budget(sizes: &[usize], n: usize, big: bool, fault: Option<WeightFault>, budget: Option<usize>, chunk_on: bool, topk: Option<usize>) -> Run {
    run_opts(sizes, n, big, fault, budget, chunk_on, topk, false)
}

/// [`run_budget`], with every routed expert of every layer made resident before the first token when `preload` (the
/// layer step then routes its experts on the device: K3PDAS).
#[allow(clippy::too_many_arguments)]
fn run_opts(sizes: &[usize], n: usize, big: bool, fault: Option<WeightFault>, budget: Option<usize>, chunk_on: bool, topk: Option<usize>,
            preload: bool) -> Run {
    let load = || if topk.is_some() { load_model_dsa_rooted(topk) } else { load_model_rooted() };
    let cpu = load();
    let mut dev = load();
    let mut backend = GpuBackend::new(HostDevice::default()).with_layer_step(true).with_chunk(chunk_on);
    if let Some(b) = budget {
        backend = backend.with_expert_budget(b);
    }
    let stats = backend.stats();
    dev.set_backend(Box::new(backend));
    if preload {
        let tensors: usize = (0..dev.cfg.num_hidden_layers).map(|l| dev.preload_experts(l)).sum();
        assert!(tensors > 0, "the premise: the fixture has routed experts to preload");
    }
    if let Some(f) = &fault {
        *cpu.fault.borrow_mut() = Some(f.clone());
        *dev.fault.borrow_mut() = Some(f.clone());
    }
    let toks = tokens_rooted();
    let (mut s1, mut s2) = (cpu.new_state(), dev.new_state());
    if big {
        fill_big(&mut s1);
        fill_big(&mut s2);
    }
    let (mut si1, mut si2) = (Sites::new(), Sites::new());
    // The trace, keyed by (where, token): the CPU's a token at a time, the device's chunk by chunk.
    let mut want_trace: std::collections::BTreeMap<(String, usize), Vec<i64>> = Default::default();
    let mut got_trace: std::collections::BTreeMap<(String, usize), Vec<i64>> = Default::default();
    let mut want: Vec<Vec<i64>> = Vec::with_capacity(n);
    for (k, &t) in toks[..n].iter().enumerate() {
        let mut sink = |at: TraceAt, _: usize, v: &[i64]| {
            want_trace.insert((format!("{at:?}"), k), v.to_vec());
        };
        want.push(cpu.step_with(&mut s1, t, &mut si1, &mut sink));
    }
    let mut got: Vec<Vec<i64>> = Vec::with_capacity(n);
    let (mut i, mut c) = (0usize, 0usize);
    while i < n {
        let m = sizes[c % sizes.len()].min(n - i);
        let base = i;
        let mut sink = |at: TraceAt, t: usize, v: &[i64]| {
            got_trace.insert((format!("{at:?}"), base + t), v.to_vec());
        };
        got.extend(dev.step_chunk_with(&mut s2, &toks[i..i + m], &mut si2, None, Some(&mut sink)));
        i += m;
        c += 1;
    }
    let layers = cpu.cfg.num_hidden_layers;
    assert_eq!(want_trace.len(), n * (2 * layers + 1), "the premise: every token's trace, Out(0) and a Mid and an Out a layer");
    assert_eq!(got_trace.keys().collect::<Vec<_>>(), want_trace.keys().collect::<Vec<_>>(), "the trace's entries differ (chunks {sizes:?})");
    for (key, w) in &want_trace {
        let g = &got_trace[key];
        if let Some(j) = (0..w.len().max(g.len())).find(|&j| w.get(j) != g.get(j)) {
            panic!("the trace differs at {key:?}, first at {j}: CPU {:?}, device {:?} (chunks {sizes:?}, big state {big})", w.get(j), g.get(j));
        }
    }
    assert_eq!(got.len(), n);
    for k in 0..n {
        // The first differing logit, not the vectors (a failing assert_eq! printed all 163,840 of them).
        if let Some(i) = (0..want[k].len().max(got[k].len())).find(|&i| want[k].get(i) != got[k].get(i)) {
            panic!("token {k}: the logits differ first at {i}: CPU {:?}, device {:?} (chunks {sizes:?}, big state {big})", want[k].get(i), got[k].get(i));
        }
    }
    dev.sync_state(&mut s2);
    assert_eq!(s1.serialize(), s2.serialize(), "the final state differs (chunks {sizes:?}, big state {big})");
    assert_eq!(format!("{si1:?}"), format!("{si2:?}"), "the Sites differ (chunks {sizes:?}, big state {big})");
    Run {
        chunk_calls: stats.chunk_calls.get(),
        chunk_tokens: stats.chunk_tokens.get(),
        layer_calls: stats.layer_calls.get(),
        ffn_calls: stats.ffn_calls.get(),
        expert_bytes_peak: stats.expert_bytes_peak.get(),
        expert_evictions: stats.expert_evictions.get(),
        grouped_pairs: stats.grouped_pairs.get(),
        mla_chunk_calls: stats.mla_chunk_calls.get(),
        mla_chunk_tokens: stats.mla_chunk_tokens.get(),
        mla_calls: stats.mla_calls.get(),
        dsa_calls: stats.dsa_calls.get(),
        ffn_chunk_calls: stats.ffn_chunk_calls.get(),
        ffn_chunk_tokens: stats.ffn_chunk_tokens.get(),
        dp4a_products: stats.dp4a_products.get(),
        k3pdam_calls: stats.k3pdam_calls.get(),
        k3pdam_items: stats.k3pdam_items.get(),
        k3pdas_calls: stats.k3pdas_calls.get(),
        bf16_groups: stats.bf16_groups.get(),
        bf16_stored: stats.bf16_stored.get(),
        mla_halves: stats.mla_halves.get(),
    }
}

/// **Per product:** a product stored where it is computed is the raw product stored by the machine's
/// `to_af1`, its values, its base AND its Sites, and a raw product in the same group is `bf16`'s. Checked one product at
/// a time because a run's Sites cannot see a store's observation lost: the run's `af1_store` maximum may be held by
/// another store (seeded: a stored product's Sites dropped passed the binary's Sites digest on the fixture). The rows
/// span 41 grid exponents and a zero row, and the second weight saturates (its observation is not the empty one).
#[test]
fn a_stored_product_is_the_raw_product_stored() {
    use kanonic_load::weights::Int16Tensor;
    use kanonic_machine::model::MatmulBackend;
    use kanonic_machine::ops::{Af1, Dots};
    let tensor = |rows: usize, cols: usize, seed: i64, e: &dyn Fn(usize) -> i32| Int16Tensor {
        shape: vec![rows, cols],
        rows,
        cols,
        q: (0..rows * cols).map(|i| if i / cols == 2 { 0 } else { (((i as i64 * 7919 + seed) % 65_535) - 32_767) as i16 }).collect(),
        e_rows: (0..rows).map(e).collect(),
        per_tensor: false,
    };
    let (w1, w2) = (tensor(300, 64, 11, &|r| (r % 41) as i32 - 30), tensor(260, 64, 5, &|_| 40));
    let x = Af1 { vals: (0..64).map(|j| ((j * 977 % 2001) as i32 - 1000) * 4093).collect(), e: -20 };
    let b = GpuBackend::new(HostDevice::default());
    let got = b.bf16_shared_stored(&[("w1", &w1), ("w2", &w2), ("w1raw", &w1)], &x, &[true, true, false]).expect("the backend takes it");
    for (k, (w, d)) in [&w1, &w2, &w1].into_iter().zip(&got).enumerate() {
        let raw = b.bf16(&format!("ref{k}"), w, &x).expect("bf16");
        match (k, d) {
            (0 | 1, Dots::Stored(a, s)) => {
                let mut want = Sites::new();
                let a2 = raw.to_af1(&mut want);
                assert_eq!((&a.vals, a.e), (&a2.vals, a2.e), "product {k}: the stored values or base");
                assert_eq!(format!("{s:?}"), format!("{want:?}"), "product {k}: the store's Sites are to_af1's");
                assert!(!want.amax.is_empty(), "product {k}: the premise, a store that observes");
            }
            (2, Dots::Raw(r)) => assert_eq!((&r.dots, &r.grids), (&raw.dots, &raw.grids), "the raw product is bf16's"),
            _ => panic!("product {k} came back in the wrong form"),
        }
    }
    let mut sat = Sites::new();
    let _ = b.bf16("sat", &w2, &x).expect("bf16").to_af1(&mut sat);
    assert!(sat.af1_store_sat > 0, "the premise: the second weight's store saturates ({} saturations)", sat.af1_store_sat);
}

/// The chunks a run of `n` tokens in `sizes` makes, and the tokens in chunks of two or more.
fn chunks_of(sizes: &[usize], n: usize) -> (u64, u64) {
    let (mut i, mut c, mut calls, mut toks) = (0usize, 0usize, 0u64, 0u64);
    while i < n {
        let m = sizes[c % sizes.len()].min(n - i);
        if m >= 2 {
            calls += 1;
            toks += m as u64;
        }
        i += m;
        c += 1;
    }
    (calls, toks)
}

/// Chunks of 2, 3, 7, 16, 17 and 40 (on a card, 16 and more take the batched kernels; the host device runs K1 token by
/// token into the same layout), and ragged mixes with chunks of one between them: each equal to the CPU token by token,
/// each chunk of two or more observed TAKEN, and every token's layer still one whole-layer step.
#[test]
fn a_chunked_layer_equals_the_cpu_token_by_token() {
    let m = load_model_rooted();
    let layers = kda_moe_layers(&m);
    assert!(layers >= 2, "the premise: the fixture has KDA + MoE layers ({layers})");
    let (mla, dsa) = mla_layers(&m);
    assert!(mla >= 2 && dsa >= 1, "the premise: the fixture has MLA layers ({mla}), with the indexer ({dsa})");
    let n = 40;
    for sizes in [&[2usize][..], &[3], &[7], &[16], &[17], &[40], &[5, 1, 9], &[1, 16, 2]] {
        let r = run(sizes, n, false, None);
        let (calls, toks) = chunks_of(sizes, n);
        assert_eq!(r.chunk_calls, calls * layers, "chunks {sizes:?}: the chunked steps taken");
        assert_eq!(r.chunk_tokens, toks * layers, "chunks {sizes:?}: the token-layers chunked");
        assert_eq!(r.layer_calls, n as u64 * layers, "chunks {sizes:?}: every token's KDA + MoE layer is one whole-layer step");
        // Every chunked token's experts run grouped (no budget): the KDA + MoE layers' and the MLA layers' (their FFN
        // halves chunked).
        assert_eq!(r.grouped_pairs, toks * (layers + mla) * m.cfg.num_experts_per_token as u64, "chunks {sizes:?}: every chunked token's experts run grouped (no budget)");
        assert_eq!(r.ffn_calls, n as u64 * (m.cfg.num_hidden_layers as u64 - layers) - n as u64 * dense_layers(&m), "chunks {sizes:?}: the FFN halves alone are the other MoE layers'");
        assert_eq!((r.mla_chunk_calls, r.mla_chunk_tokens), (calls * mla, toks * mla), "chunks {sizes:?}: the MLA halves chunked");
        assert_eq!((r.mla_calls, r.dsa_calls), (n as u64 * mla, n as u64 * dsa), "chunks {sizes:?}: every token's MLA core and DSA scores on the device");
        // Every chunked MLA attention half's FFN halves ran over the chunk too (the fixture's MLA layers are MoE).
        assert_eq!((r.ffn_chunk_calls, r.ffn_chunk_tokens), (calls * mla, toks * mla), "chunks {sizes:?}: the MLA layers' FFN halves chunked");
        // Every dp4a expert product ran as an item of a K3PDAM call, a call a batch.
        assert!(r.dp4a_products > 0 && r.k3pdam_calls > 0, "chunks {sizes:?}: the premise: dp4a products, in K3PDAM calls");
        assert_eq!(r.k3pdam_items, r.dp4a_products, "chunks {sizes:?}: every dp4a product an item of a K3PDAM call");
        assert!(r.k3pdam_calls < r.k3pdam_items, "chunks {sizes:?}: a K3PDAM call carries a batch, not one product");
    }
}

/// The fixture's dense (non-MoE) layers: their FFN is the dense MLP, never the device's FFN half.
fn dense_layers(m: &Model) -> u64 {
    (0..m.cfg.num_hidden_layers).filter(|&l| !m.cfg.is_moe(l)).count() as u64
}

/// From a large nonzero state (saturating the recurrence), in chunks of 16 and 3.
#[test]
fn a_chunk_from_a_large_state_equals_the_cpu() {
    let r = run(&[16, 3], 22, true, None);
    assert!(r.chunk_calls > 0 && r.mla_chunk_calls > 0, "the chunks were taken");
}

/// A chunk of one is the one-token step, and an armed fault keeps every token on the one-token path (the device declines
/// it as before): both still equal the CPU, and neither takes a chunk.
#[test]
fn a_chunk_of_one_and_an_armed_fault_take_the_one_token_step() {
    let r = run(&[1], 9, false, None);
    assert_eq!((r.chunk_calls, r.chunk_tokens, r.mla_chunk_calls, r.ffn_chunk_calls), (0, 0, 0, 0), "a chunk of one takes the one-token step");
    // A one-token MLA pass runs on the device as ONE chain (`mla_front` + `mla_back`): every MLA layer of every token,
    // its products and their AF1 stores inside the chain, so no product group and no stored product goes through the
    // host's round trip. Every value and Sites equal the CPU's (`run`).
    let (mla, _dsa) = mla_layers(&load_model_rooted());
    assert_eq!(r.mla_halves, 9 * mla, "a one-token MLA pass: one device chain a layer a token");
    assert_eq!((r.bf16_groups, r.bf16_stored), (0, 0), "a one-token MLA pass: no product through the host's round trip");
    let f = WeightFault { tensor: "model.layers.1.self_attn.o_proj.weight".into(), row: 3, col: 5, delta: 900 };
    let r = run(&[8], 9, false, Some(f));
    assert_eq!((r.chunk_calls, r.chunk_tokens, r.mla_chunk_calls, r.ffn_chunk_calls), (0, 0, 0, 0), "an armed fault keeps the one-token path");
    assert_eq!(r.bf16_groups, 0, "an armed fault keeps every product one by one (each hook keeps its product)");
    assert_eq!(r.mla_halves, 0, "an armed fault keeps the MLA pass on the host");
    assert_eq!(r.bf16_stored, 0, "an armed fault stores every product on the host (each hook keeps its product)");
}

/// Under an expert budget of a sixth of what the run touches (measured by an unbound run first, which evicts nothing),
/// the chunk's tokens evict each other's experts (each token's expert chain runs without waiting for the token before
/// it, and waits under a budget): still equal to the CPU, chunked, and evicting.
#[test]
fn a_chunk_under_an_expert_budget_equals_the_cpu() {
    let unbound = run_budget(&[9, 2], 13, false, None, Some(usize::MAX >> 1), true, None);
    assert_eq!(unbound.expert_evictions, 0, "the premise: an unbound budget evicts nothing");
    let r = run_budget(&[9, 2], 13, false, None, Some(unbound.expert_bytes_peak as usize / 6), true, None);
    assert!(r.chunk_calls > 0 && r.ffn_chunk_calls > 0, "the chunks were taken (the MLA layers' FFN halves too)");
    assert!(r.expert_evictions > 0, "the premise: the budget evicts ({} bytes touched)", unbound.expert_bytes_peak);
    // Any budget, the huge one included, keeps each token's own chain (the grouped chain runs with none: the test above).
    assert_eq!((unbound.grouped_pairs, r.grouped_pairs), (0, 0), "under a budget each token's own chain runs");
}

/// **The router's ids used on the device (K3PDAS).** With every routed expert of every layer resident (preloaded, no
/// budget), the one-token step takes the experts from the ids where the router left them, with no mid-layer read and no
/// table built by the host. Still equal to the CPU token by token: the logits, the trace, the Sites and the state. No
/// expert batch goes through the named path.
#[test]
fn a_step_routed_on_the_device_equals_the_cpu() {
    let r = run_opts(&[1], 9, false, None, None, false, None, true);
    assert!(r.layer_calls > 0, "the premise: the one-token whole-layer step ran");
    assert!(r.k3pdas_calls > 0, "the experts were routed on the device");
    assert_eq!(r.k3pdam_calls, 0, "no expert batch went through the named path");
}

/// The card's A/B switch: with the chunk turned off every token takes the one-token step, still equal to the
/// CPU, and no chunk is counted.
#[test]
fn the_chunk_switched_off_takes_the_one_token_step() {
    let r = run_budget(&[16, 3], 19, false, None, None, false, None);
    assert_eq!((r.chunk_calls, r.chunk_tokens, r.grouped_pairs, r.mla_chunk_calls, r.ffn_chunk_calls), (0, 0, 0, 0, 0), "the switch keeps every token on the one-token step");
    assert!(r.layer_calls > 0, "the premise: the one-token whole-layer step ran");
}

/// The MLA chunk where the indexer CHOOSES. The fixture's top-k (4096) is above every position, so its
/// selection is every position so far and the indexer's query and head weights change no output (a fault seeded in
/// either passes the tests above). At a top-k of 3 over 22 positions the scores choose each query's attention set: still equal
/// to the CPU token by token, the MLA chunk taken.
#[test]
fn an_mla_chunk_whose_indexer_chooses_equals_the_cpu() {
    let k = 3;
    let m = load_model_dsa_rooted(Some(k));
    let n = 22;
    assert!(n > k && m.cfg.dsa.as_ref().is_some_and(|d| d.index_topk == k), "the premise: fewer selected than positions");
    let r = run_budget(&[16, 3], n, false, None, None, true, Some(k));
    assert!(r.mla_chunk_calls > 0, "the MLA chunk was taken");
}
