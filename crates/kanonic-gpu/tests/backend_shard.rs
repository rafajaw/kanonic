//! **The products sharded over N cards** (`GpuBackend::with_shards`), on host devices. Each product's rows are split
//! over the cards (card c its own resident slice, the input copied to it, its dots gathered home), so every dot is the
//! same kernel's whichever card computes it, and the run is the machine's: token by token the logits, the trace (each
//! layer's Mid and Out: what the posts commit to), the Sites and the final state equal the CPU's, at 2, 3 and 8 cards.

use kanonic_dispute::honest::{load_model_rooted, tokens_rooted};
use kanonic_gpu::backend::{GpuBackend, HostDevice};
use kanonic_machine::model::TraceAt;
use kanonic_machine::sites::Sites;

/// What a sharded run counted: the dense products and the routed expert batches split over the cards, the expert
/// batches through K3PDAM (the named path), and each extra card's live bytes after the run (the home card's apart).
struct Counts {
    products: u64,
    expert_batches: u64,
    k3pdam_calls: u64,
    held: Vec<usize>,
    home_held: usize,
    w2_placed: u64,
    w2_second: u64,
}

/// The CPU against a backend sharded over `cards` host devices, one token at a time over the fixture's first `n`;
/// with `preload`, every routed expert of every layer is sliced to the cards first (so the experts route sharded).
fn run_sharded(cards: usize, n: usize, preload: bool) -> Counts {
    run_sharded_w2(cards, n, preload, None)
}

/// [`run_sharded`] with w2 placed whole on the cards (`with_w2_placed`) when `twice` is given: the experts
/// it names have a second placement.
fn run_sharded_w2(cards: usize, n: usize, preload: bool, twice: Option<&[usize]>) -> Counts {
    let cpu = load_model_rooted();
    let mut dev = load_model_rooted();
    let extra: Vec<HostDevice> = (1..cards).map(|_| HostDevice::default()).collect();
    let mems: Vec<_> = extra.iter().map(|d| d.memory()).collect();
    let home = HostDevice::default();
    let home_mem = home.memory();
    let mut backend = GpuBackend::new(home).with_layer_step(true).with_shards(extra).expect("the cards' copies");
    if let Some(t) = twice {
        backend = backend.with_w2_placed(t);
    }
    let stats = backend.stats();
    dev.set_backend(Box::new(backend));
    if preload {
        let tensors: usize = (0..dev.cfg.num_hidden_layers).map(|l| dev.preload_experts(l)).sum();
        assert!(tensors > 0, "the premise: the fixture has routed experts to preload");
    }
    let toks = tokens_rooted();
    let (mut s1, mut s2) = (cpu.new_state(), dev.new_state());
    let (mut si1, mut si2) = (Sites::new(), Sites::new());
    for (k, &t) in toks[..n].iter().enumerate() {
        let mut want: Vec<(String, Vec<i64>)> = Vec::new();
        let mut got: Vec<(String, Vec<i64>)> = Vec::new();
        let l1 = cpu.step_with(&mut s1, t, &mut si1, &mut |at: TraceAt, _: usize, v: &[i64]| want.push((format!("{at:?}"), v.to_vec())));
        let l2 = dev.step_with(&mut s2, t, &mut si2, &mut |at: TraceAt, _: usize, v: &[i64]| got.push((format!("{at:?}"), v.to_vec())));
        assert_eq!(want.len(), got.len(), "token {k}: the trace's length ({cards} cards)");
        for ((wa, wv), (ga, gv)) in want.iter().zip(&got) {
            assert_eq!(wa, ga, "token {k}: the trace's order ({cards} cards)");
            if let Some(j) = (0..wv.len().max(gv.len())).find(|&j| wv.get(j) != gv.get(j)) {
                panic!("token {k}: the trace differs at {wa}, first at {j}: CPU {:?}, sharded {:?} ({cards} cards)", wv.get(j), gv.get(j));
            }
        }
        if let Some(i) = (0..l1.len().max(l2.len())).find(|&i| l1.get(i) != l2.get(i)) {
            panic!("token {k}: the logits differ first at {i}: CPU {:?}, sharded {:?} ({cards} cards)", l1.get(i), l2.get(i));
        }
    }
    dev.sync_state(&mut s2);
    assert_eq!(s1.serialize(), s2.serialize(), "the final state differs ({cards} cards)");
    assert_eq!(format!("{si1:?}"), format!("{si2:?}"), "the Sites differ ({cards} cards)");
    Counts {
        products: stats.shard_products.get(),
        expert_batches: stats.shard_expert_batches.get(),
        k3pdam_calls: stats.k3pdam_calls.get(),
        held: mems.iter().map(|m| m.live.get()).collect(),
        home_held: home_mem.live.get(),
        w2_placed: stats.w2_placed_slots.get(),
        w2_second: stats.w2_second_slots.get(),
    }
}

/// **w2 placed whole on the cards** (the alternative to striping it): w1 and w3 striped by rows as before,
/// each selected expert's w2 batch run on a card holding its whole w2, its output copied back into its router slot.
/// Still the machine's run at 2, 3 and 8 cards, with no second placement, with a few experts given one, and with every
/// expert given one (then the second placements serve slots at 2 and 3 cards: the less loaded copy is taken).
#[test]
fn the_w2_placed_over_cards_equals_the_cpu() {
    let experts = load_model_rooted().cfg.num_experts;
    let all: Vec<usize> = (0..experts).collect();
    for cards in [2usize, 3, 8] {
        for (what, twice) in [("none twice", &[][..]), ("a few twice", &[0usize, 1, 2, 5][..]), ("all twice", &all[..])] {
            let r = run_sharded_w2(cards, 5, true, Some(twice));
            assert!(r.w2_placed > 0, "the premise: the w2 batches ran placed ({cards} cards, {what})");
            if what == "none twice" {
                assert_eq!(r.w2_second, 0, "no second placement to serve a slot ({cards} cards)");
            }
            // At 8 cards a token's few slots rarely meet on a primary, and ties go to the primary, so no second copy
            // is needed there; at 2 and 3 cards they meet.
            if what == "all twice" && cards < 8 {
                assert!(r.w2_second > 0, "the second placements served slots ({cards} cards, {what})");
            }
            eprintln!("{cards} cards, {what}: {} slots placed, {} on a second placement", r.w2_placed, r.w2_second);
        }
    }
}

/// **w2 placed whole holds no w2 row slices.** Every card's live bytes after the run, summed (the home card's too), with
/// w2 placed (no second placement) against w2 striped, preloaded or not. The w2 bytes are the same either way (each
/// expert's whole on one card, or its rows over all of them), so the two runs differ only by the placement tables and
/// scratch: far less than the fixture's w2 bytes (`w2`, from the model's tensors in the form the cards hold them),
/// which a placed run that still sliced w2 would hold twice.
#[test]
fn the_w2_placed_holds_no_w2_row_slices() {
    let model = load_model_rooted();
    let mut w2 = 0usize;
    for l in 0..model.cfg.num_hidden_layers {
        for e in 0..model.cfg.num_experts {
            if let Some(t) = model.weights.mxfp4(&format!("model.layers.{l}.block_sparse_moe.experts.{e}.w2.weight")) {
                w2 += t.packed().map_or(t.rows * t.cols, <[u8]>::len) + 2 * t.scale_exps.len();
            }
        }
    }
    assert!(w2 > 0, "the premise: the fixture has routed w2 tensors");
    let mut fails = Vec::new();
    for cards in [2usize, 3, 8] {
        for preload in [false, true] {
            let all = |r: &Counts| r.home_held + r.held.iter().sum::<usize>();
            let (striped, placed) = (all(&run_sharded_w2(cards, 5, preload, None)), all(&run_sharded_w2(cards, 5, preload, Some(&[]))));
            eprintln!("{cards} cards, preloaded {preload}: striped {striped} bytes, placed {placed} bytes, the w2 tensors {w2} bytes");
            if placed >= striped + w2 / 4 {
                fails.push(format!("{cards} cards, preloaded {preload}: placed {placed} bytes against striped {striped} (w2 {w2})"));
            }
        }
    }
    assert!(fails.is_empty(), "w2 held twice:\n{}", fails.join("\n"));
}

#[test]
fn the_ffn_products_sharded_over_cards_equal_the_cpu() {
    for cards in [2usize, 3, 8] {
        let r = run_sharded(cards, 5, false);
        assert!(r.products > 0, "the premise: the FFN products ran sharded ({cards} cards)");
        assert_eq!(r.held.len(), cards - 1, "the premise: the extra cards");
        assert!(r.held.iter().all(|&b| b > 0), "every extra card holds its slices and scratch ({cards} cards): {:?}", r.held);
    }
}

/// **The routed experts sharded too:** every expert sliced to the cards (preloaded), each card runs its rows of every
/// selected expert from the router's ids (K3PDAS on its own table of slices), and the home card gathers them. Still the
/// machine's run at 2, 3 and 8 cards, with no expert batch on the named path.
#[test]
fn the_routed_experts_sharded_over_cards_equal_the_cpu() {
    for cards in [2usize, 3, 8] {
        let r = run_sharded(cards, 5, true);
        assert!(r.expert_batches > 0, "the experts ran sharded over the cards ({cards} cards)");
        assert_eq!(r.k3pdam_calls, 0, "no expert batch went through the named path ({cards} cards)");
        assert!(r.products > 0, "the premise: the dense products ran sharded ({cards} cards)");
    }
}
