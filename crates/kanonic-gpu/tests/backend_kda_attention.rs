//! The WHOLE KDA attention through the backend's `kda_attention` on the HOST device (each kernel's
//! result computed by the machine's own functions; the bookkeeping is what is under test: the residency of the state
//! and the conv windows, the ring of window slots, the chain's buffers, the Sites). The fixture model with the backend
//! must equal the plain CPU model token for token: the logits, the Sites, and the final state once synced back.

use kanonic_dispute::honest::{load_model_rooted, tokens_rooted};
use kanonic_gpu::backend::{GpuBackend, HostDevice};
use kanonic_machine::model::{Model, WeightFault};
use kanonic_machine::sites::Sites;
use kanonic_machine::state::{LayerState, State};

const N: usize = 7;

fn kda_layers(m: &Model) -> usize {
    (0..m.cfg.num_hidden_layers).filter(|&l| m.cfg.layer_kind(l) == kanonic_load::config::LayerKind::Kda).count()
}

/// Steps both models over the fixture's first N tokens, arming `fault` on both before token `at` and disarming it before
/// token `until`; compares every token's logits and, at the end, the Sites and the serialized state (the backend's
/// synced back first).
fn run_pair(fault: Option<(usize, usize, WeightFault)>) -> (u64, u64) {
    run_pair_from(fault, false).0
}

thread_local! {
    /// Set to run the device model's warm-up (`Model::warm_up`) before the pair's first token.
    static WARM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The device's whole-layer steps the warm-up alone took.
    static WARM_LAYERS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Set to decline the experts' chain (`with_nomid`), so the MoE runs through the `mxfp4_many` / `mxfp4` hooks.
    static NOMID: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`run_pair`], optionally from a LARGE nonzero recurrence state in every KDA layer (the same in both models), which
/// saturates the state (K6's counter) and makes the state's first upload nonzero. Returns the counters and the CPU's
/// `kda_state_sat`.
fn run_pair_from(fault: Option<(usize, usize, WeightFault)>, big_state: bool) -> ((u64, u64), u64) {
    let cpu = load_model_rooted();
    let mut dev = load_model_rooted();
    let backend = GpuBackend::new(HostDevice::default()).with_layer_step(true).with_nomid(NOMID.with(|n| n.get()));
    let stats = backend.stats();
    dev.set_backend(Box::new(backend));
    if WARM.with(|w| w.get()) {
        dev.warm_up();
        WARM_LAYERS.with(|c| c.set(stats.layer_calls.get()));
    }
    let toks = tokens_rooted();
    let (mut s1, mut s2): (State, State) = (cpu.new_state(), dev.new_state());
    if big_state {
        let mut x: u64 = 0x6a6_5a7;
        for st in [&mut s1, &mut s2] {
            x = 0x6a6_5a7;
            for ls in st.layers.iter_mut() {
                if let LayerState::Kda(k) = ls {
                    for v in k.s_mut().iter_mut() {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        *v = if (x >> 63) == 1 { i32::MAX - (x >> 40) as i32 % 1000 } else { i32::MIN + (x >> 40) as i32 % 1000 };
                    }
                }
            }
        }
        let _ = x;
    }
    let (mut si1, mut si2) = (Sites::new(), Sites::new());
    for (i, &t) in toks[..N].iter().enumerate() {
        if let Some((at, until, f)) = &fault {
            if *at == i {
                *cpu.fault.borrow_mut() = Some(f.clone());
                *dev.fault.borrow_mut() = Some(f.clone());
            }
            if *until == i {
                *cpu.fault.borrow_mut() = None;
                *dev.fault.borrow_mut() = None;
            }
        }
        let l1 = cpu.step(&mut s1, t, &mut si1);
        let l2 = dev.step(&mut s2, t, &mut si2);
        assert_eq!(l1, l2, "token {i}: the logits differ");
    }
    assert!(
        s2.layers.iter().any(|ls| matches!(ls, LayerState::Kda(k) if k.on_device() || k.conv_on_device())) || fault.is_some(),
        "the device must hold the KDA states at the end of an honest run"
    );
    dev.sync_state(&mut s2);
    assert_eq!(s1.serialize(), s2.serialize(), "the final state differs");
    // NOTHING excused. The experts' alignment Sites (max_align_spread, align_clamp_hits) come from the device's
    // expert products too (K3A / K3PDA's words), so the whole Sites must equal the CPU's.
    assert_eq!(format!("{si1:?}"), format!("{si2:?}"), "the Sites differ");
    LAYER_CALLS.with(|c| c.set(stats.layer_calls.get()));
    FFN_CALLS.with(|c| c.set(stats.ffn_calls.get()));
    DP4A.with(|c| c.set(stats.dp4a_products.get()));
    MLA_CALLS.with(|c| c.set(stats.mla_calls.get()));
    MLA_ROWS.with(|c| c.set(stats.mla_rows.get()));
    MLA_APPENDS.with(|c| c.set(stats.mla_appends.get()));
    MLA_HALVES.with(|c| c.set(stats.mla_halves.get()));
    MLA_SCORE_READS.with(|c| c.set(stats.mla_score_reads.get()));
    DSA_CALLS.with(|c| c.set(stats.dsa_calls.get()));
    DSA_ROWS.with(|c| c.set(stats.dsa_rows.get()));
    ((stats.katt_calls.get(), stats.kda_syncs.get()), si1.kda_state_sat)
}

thread_local! {
    /// The last run's whole-layer device steps.
    static LAYER_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The last run's FFN halves run alone on the device.
    static FFN_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The last run's expert products through K3PDA.
    static DP4A: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The last run's MLA attention cores on the device, and the cache rows uploaded to their mirrors.
    static MLA_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The last run's MLA rows derived on the device into their mirrors (`mla_append`).
    static MLA_APPENDS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The last run's MLA passes on the device as one chain (`mla_front` + `mla_back`), and those that read their scores.
    static MLA_HALVES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static MLA_SCORE_READS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static MLA_ROWS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// The last run's DSA score sets on the device, and the keys uploaded to their mirrors.
    static DSA_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static DSA_ROWS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The fixture's DSA layers (their indexer scores run on the device).
fn dsa_layers(m: &Model) -> usize {
    (0..m.cfg.num_hidden_layers).filter(|&l| m.cfg.layer_kind(l) == kanonic_load::config::LayerKind::Mla && m.cfg.is_dsa(l)).count()
}

/// The fixture's MLA layers (their attention core runs on the device).
fn mla_layers(m: &Model) -> usize {
    (0..m.cfg.num_hidden_layers).filter(|&l| m.cfg.layer_kind(l) == kanonic_load::config::LayerKind::Mla).count()
}

/// Every MLA layer's attention core on the device (K18's host twin over the mirror), equal to the CPU token
/// for token (logits, Sites, state: `run_pair`), and the mirror APPENDED to ON the device: one row a layer a token
/// derived there (`mla_append`: N tokens and the MLA layers, N rows each), none uploaded.
#[test]
fn the_mla_core_runs_on_the_device_over_an_appended_mirror() {
    let m = load_model_rooted();
    let _ = run_pair(None);
    let ml = mla_layers(&m) as u64;
    assert!(ml > 0, "the fixture has MLA layers");
    assert_eq!(MLA_CALLS.with(|c| c.get()), N as u64 * ml, "every MLA layer's every token on the device");
    assert_eq!(MLA_APPENDS.with(|c| c.get()), N as u64 * ml, "the mirror appended on the device: one row a layer a token");
    assert_eq!(MLA_ROWS.with(|c| c.get()), 0, "no row uploaded");
    // Every MLA pass as one device chain. The fixture's top-k is past N, so every position attends and
    // no pass reads its scores (`with_a_small_top_k_the_device_scores_select_equal` reads them).
    assert_eq!(MLA_HALVES.with(|c| c.get()), N as u64 * ml, "every MLA pass on the device as one chain");
    assert_eq!(MLA_SCORE_READS.with(|c| c.get()), 0, "no score read below top-k");
}

/// Every DSA layer's indexer scores on the device (K19's host twin over the key mirror), EQUAL to the
/// CPU token for token (`run_pair`), and the key mirror APPENDED to: one row a layer a token.
#[test]
fn the_dsa_scores_run_on_the_device_over_an_appended_mirror() {
    let m = load_model_rooted();
    let _ = run_pair(None);
    let dl = dsa_layers(&m) as u64;
    assert!(dl > 0, "the fixture has DSA layers");
    assert_eq!(DSA_CALLS.with(|c| c.get()), N as u64 * dl, "every DSA layer's every token on the device");
    assert_eq!(DSA_ROWS.with(|c| c.get()), N as u64 * dl, "the key mirror appended: one row a layer a token");
}

/// The device's scores DECIDE the selection. The fixture's top-k (4,096) keeps every position of a
/// 7-token run whatever the scores, so a wrong score reaches no logit there. Here both models select only 2 positions:
/// from token 2 on, the attention set is the device's top 2 against the CPU's, and every token must still be EQUAL
/// (logits, whole Sites, state). The test CHECKS its premise: the last token's selection at every DSA layer is 2 of
/// N positions.
#[test]
fn with_a_small_top_k_the_device_scores_select_equal() {
    let set_k = |m: &mut Model| m.cfg.dsa.as_mut().expect("the fixture has a DSA config").index_topk = 2;
    let mut cpu = load_model_rooted();
    set_k(&mut cpu);
    let (mut dev, stats) = dev_model();
    set_k(&mut dev);
    let toks = tokens_rooted();
    let (mut s1, mut s2): (State, State) = (cpu.new_state(), dev.new_state());
    let (mut si1, mut si2) = (Sites::new(), Sites::new());
    for (i, &t) in toks[..N].iter().enumerate() {
        assert_eq!(cpu.step(&mut s1, t, &mut si1), dev.step(&mut s2, t, &mut si2), "token {i}: the logits differ (a device score?)");
    }
    dev.sync_state(&mut s2);
    assert_eq!(s1.serialize(), s2.serialize(), "the final state differs");
    assert_eq!(format!("{si1:?}"), format!("{si2:?}"), "the Sites differ");
    let dl = dsa_layers(&cpu);
    let sels: Vec<usize> = s2.layers.iter().filter_map(|ls| if let LayerState::Mla(ms) = ls { (!ms.idx_k.is_empty()).then_some(ms.sel.len()) } else { None }).collect();
    assert_eq!(sels, vec![2; dl], "the premise: the last token selected 2 of {N} positions at every DSA layer");
    assert_eq!(stats.dsa_calls.get(), (N * dl) as u64, "every DSA token on the device");
    // Every MLA pass as one device chain; a DSA pass reads its scores and the machine selects from the
    // third token on (its cache past top-k 2).
    assert_eq!(stats.mla_halves.get(), (N * mla_layers(&cpu)) as u64, "every MLA pass on the device as one chain");
    assert_eq!(stats.mla_score_reads.get(), ((N - 2) * dl) as u64, "a DSA pass reads its scores past top-k only");
}

/// ANOTHER STATE on the same device. At token `at` the device state is synced, cloned, and the CLONE steps first
/// (appending to both mirrors); the original's records (tag, rows) then disagree with the device's, and every token
/// still equals the CPU (the clone's against a CPU clone).
/// - The key mirror is re-uploaded whole: rows a layer `at` (tokens 0..at) + 1 (the clone) + (at + 1) (the original,
///   whole) + (N - 1 - at).
/// - The attention mirror holds rows the host does not (`mla_append` derives every row on the device). The original's
///   token `at` cannot re-upload them, so its append and its core decline: the row is derived on the host, the core
///   runs on the CPU, which derives the device-held rows again first. Its next append re-uploads the at + 1 rows whole.
///   Per layer: N cores on the device (N + 1 tokens, one on the CPU), N rows derived on the device, at + 1 uploaded.
#[test]
fn a_cloned_state_steps_equal() {
    let cpu = load_model_rooted();
    let mut dev = load_model_rooted();
    let backend = GpuBackend::new(HostDevice::default()).with_layer_step(true);
    let stats = backend.stats();
    dev.set_backend(Box::new(backend));
    let toks = tokens_rooted();
    let (mut s1, mut s2): (State, State) = (cpu.new_state(), dev.new_state());
    let (mut si1, mut si2) = (Sites::new(), Sites::new());
    let at = 3usize;
    for (i, &t) in toks[..N].iter().enumerate() {
        if i == at {
            // The rule: sync before switching states (the KDA state's truth is on the device); the MLA and DSA
            // mirrors keep their records through the sync (their host copies are authoritative)
            dev.sync_state(&mut s2);
            let (mut c1, mut c2) = (s1.clone(), s2.clone());
            let (mut ci1, mut ci2) = (Sites::new(), Sites::new());
            assert_eq!(cpu.step(&mut c1, t, &mut ci1), dev.step(&mut c2, t, &mut ci2), "the clone's token: the logits differ");
            assert_eq!(format!("{ci1:?}"), format!("{ci2:?}"), "the clone's token: the Sites differ");
        }
        assert_eq!(cpu.step(&mut s1, t, &mut si1), dev.step(&mut s2, t, &mut si2), "token {i}: the logits differ (a stale mirror?)");
    }
    dev.sync_state(&mut s2);
    assert_eq!(s1.serialize(), s2.serialize(), "the final state differs");
    assert_eq!(format!("{si1:?}"), format!("{si2:?}"), "the Sites differ");
    let (ml, dl) = (mla_layers(&cpu) as u64, dsa_layers(&cpu) as u64);
    let rows = (N + at + 1) as u64;
    assert_eq!(stats.mla_calls.get(), N as u64 * ml, "every MLA token on the device but the original's switch, the clone's included");
    assert_eq!(stats.dsa_calls.get(), (N as u64 + 1) * dl, "every DSA token on the device, the clone's included");
    assert_eq!(stats.mla_appends.get(), N as u64 * ml, "every row derived on the device but the switch's");
    assert_eq!(stats.mla_rows.get(), (at as u64 + 1) * ml, "the original's attention mirror re-uploaded whole once, after the switch");
    assert_eq!(stats.dsa_rows.get(), rows * dl, "the original's key mirror re-uploaded whole once");
}

/// The mirror's OWNERSHIP premise, checked: rows already on the device are rewritten in place only by
/// `Model::rederive_mla_cache`, which resets the state's mirror record, so the next step re-uploads whole. Here the cache's
/// first committed row is replaced (by row 1) in BOTH models and re-derived; the next tokens must still equal the CPU (a stale mirror
/// would attend over the old row 0), and the re-upload must be whole (rows: a whole cache a layer, `at` rows: every row
/// is derived on the device, `mla_append`, so nothing else is uploaded).
#[test]
fn a_rederived_cache_is_re_uploaded_whole() {
    let cpu = load_model_rooted();
    let mut dev = load_model_rooted();
    let backend = GpuBackend::new(HostDevice::default()).with_layer_step(true);
    let stats = backend.stats();
    dev.set_backend(Box::new(backend));
    let toks = tokens_rooted();
    let (mut s1, mut s2): (State, State) = (cpu.new_state(), dev.new_state());
    let (mut si1, mut si2) = (Sites::new(), Sites::new());
    let (at, ml) = (3usize, mla_layers(&cpu) as u64);
    for (i, &t) in toks[..N].iter().enumerate() {
        if i == at {
            let mut changed = 0;
            for st in [&mut s1, &mut s2] {
                for ls in st.layers.iter_mut() {
                    if let LayerState::Mla(ms) = ls {
                        // row 0 := row 1 (a valid committed row, so the re-derivation's own checks hold)
                        ms.c_kv[0] = ms.c_kv[1].clone();
                        changed += 1;
                    }
                }
            }
            assert_eq!(changed, 2 * ml, "row 0 changed at every MLA layer of both states");
            // The premise on the CPU's state: the device's state holds no derived row (they are on the device).
            let row0 = |st: &State| -> Vec<Vec<i32>> { st.layers.iter().filter_map(|ls| if let LayerState::Mla(ms) = ls { Some(ms.k_pass[0].clone()) } else { None }).collect() };
            assert!(row0(&s2).iter().all(|r| r.is_empty()), "the device's state holds no derived row before the rederivation");
            let before = row0(&s1);
            let mut scratch = Sites::new();
            cpu.rederive_mla_cache(&mut s1, &mut scratch);
            dev.rederive_mla_cache(&mut s2, &mut scratch);
            assert_ne!(before, row0(&s1), "the seed changed the derived row 0 (the premise is exercised)");
            assert_eq!(row0(&s1), row0(&s2), "both rederivations give the same row 0");
        }
        let l1 = cpu.step(&mut s1, t, &mut si1);
        let l2 = dev.step(&mut s2, t, &mut si2);
        assert_eq!(l1, l2, "token {i}: the logits differ (a stale mirror?)");
    }
    dev.sync_state(&mut s2);
    assert_eq!(s1.serialize(), s2.serialize(), "the final state differs");
    assert_eq!(stats.mla_calls.get(), N as u64 * ml, "every MLA token on the device");
    // at token `at` each layer's cache holds `at` rows, uploaded whole; every token's row is derived on the device
    assert_eq!(stats.mla_rows.get(), at as u64 * ml, "the rederived caches re-uploaded whole, once");
    assert_eq!(stats.mla_appends.get(), N as u64 * ml, "every row derived on the device");
    // the keys are not rewritten by `rederive_mla_cache`: their mirror only appends
    assert_eq!(stats.dsa_rows.get(), N as u64 * dsa_layers(&cpu) as u64, "the key mirror only appended");
}

/// The fixture's MLA + MoE layers: the ones whose FFN half runs alone on the device.
fn mla_moe_layers(m: &Model) -> usize {
    (0..m.cfg.num_hidden_layers).filter(|&l| m.cfg.layer_kind(l) == kanonic_load::config::LayerKind::Mla && m.cfg.is_moe(l)).count()
}

/// The fixture's KDA + MoE layers: the ones the layer step takes (layer 0 is dense, 3 and 7 are MLA).
fn kda_moe_layers(m: &Model) -> usize {
    (0..m.cfg.num_hidden_layers).filter(|&l| m.cfg.layer_kind(l) == kanonic_load::config::LayerKind::Kda && m.cfg.is_moe(l)).count()
}

/// From a LARGE nonzero recurrence state (near the i32 rails, the same in both models): its first upload and every
/// step equal the CPU's. It was meant to saturate K6 as well and does NOT: the decay shrinks the state before each
/// update, so `kda_state_sat` stays 0 on the fixture and the chain's saturation plumbing is unreached here.
#[test]
fn a_large_nonzero_state_steps_the_same() {
    let ((calls, _), sat) = run_pair_from(None, true);
    eprintln!("large state: {calls} device attentions, equal to the CPU; kda_state_sat {sat} (0: unsaturated)");
}

#[test]
fn the_whole_kda_attention_on_the_host_device_equals_the_cpu() {
    let m = load_model_rooted();
    let (calls, syncs) = run_pair(None);
    assert_eq!(calls, (N * kda_layers(&m)) as u64, "every KDA layer of every token went through kda_attention");
    let layers = LAYER_CALLS.with(|c| c.get());
    assert_eq!(layers, (N * kda_moe_layers(&m)) as u64, "every KDA + MoE layer of every token went through the layer step");
    let dp4a = DP4A.with(|c| c.get());
    assert!(dp4a > 0, "the fixture's packed experts went through K3PDA");
    eprintln!("K3PDA: {dp4a} expert products through K3PDA");
    let ffns = FFN_CALLS.with(|c| c.get());
    assert!(mla_moe_layers(&m) > 0, "the fixture has an MLA + MoE layer (the FFN half alone is exercised)");
    assert_eq!(ffns, (N * mla_moe_layers(&m)) as u64, "every MLA + MoE layer of every token ran its FFN half on the device");
    assert!(syncs > 0, "the final state was brought back");
    eprintln!("host device: {calls} whole KDA attentions, {syncs} syncs, logits/state/Sites equal to the CPU");
}

/// A weight fault armed at token 3 sends every later token down the HOST path while the device holds the windows (and
/// the state): the host path must bring them back first, and the run must still equal the CPU's with the same fault.
#[test]
fn a_fault_mid_run_brings_the_windows_back() {
    let m = load_model_rooted();
    let f = WeightFault { tensor: "model.layers.1.self_attn.o_proj.weight".into(), row: 3, col: 5, delta: 900 };
    let (calls, syncs) = run_pair(Some((3, N, f.clone())));
    assert_eq!(calls, (3 * kda_layers(&m)) as u64, "tokens 0..3 on the device, then the host path");
    // Disarmed again at token 5: the device takes the windows (and the state) back from the host, NONZERO this time,
    // so their upload order is exercised, not only their order coming back.
    let (calls2, _) = run_pair(Some((3, 5, f)));
    assert_eq!(calls2, ((3 + N - 5) * kda_layers(&m)) as u64, "tokens 0..3 and 5.. on the device");
    assert!(syncs > 0, "the host path brought the windows back");
    eprintln!("mid-run fault: {calls} device attentions, then the host path after {syncs} syncs; equal to the CPU");
}

/// A weight fault in an MLA layer's FFN (layer 3's shared expert), armed from token 3 to the end. While it
/// is armed the FFN half must run on the HOST (the device holds the unfaulted weights), so the run equals the CPU's with
/// the same fault; the FFN halves taken on the device are the unfaulted tokens' only.
#[test]
fn a_fault_in_an_mla_ffn_runs_on_the_host() {
    let m = load_model_rooted();
    let f = WeightFault { tensor: "model.layers.3.block_sparse_moe.shared_experts.down_proj.weight".into(), row: 7, col: 11, delta: 900 };
    let _ = run_pair(Some((3, N, f)));
    let ffns = FFN_CALLS.with(|c| c.get());
    assert_eq!(ffns, (3 * mla_moe_layers(&m)) as u64, "the FFN half ran on the device for the 3 unfaulted tokens only");
    eprintln!("MLA FFN fault: {ffns} FFN halves on the device (the unfaulted tokens), equal to the CPU with the fault");
}

/// The warm-up: one throwaway token through the whole model on a scratch state before the job
/// changes NOTHING of the job. The run after it equals the CPU's on the logits, the state and the WHOLE Sites, and the
/// warm-up really ran on the device (its own whole-layer steps counted).
#[test]
fn a_warm_up_pass_changes_nothing() {
    let m = load_model_rooted();
    WARM.with(|w| w.set(true));
    let (calls, _) = run_pair(None);
    WARM.with(|w| w.set(false));
    let warm = WARM_LAYERS.with(|c| c.get());
    assert_eq!(warm, kda_moe_layers(&m) as u64, "the warm-up took one whole-layer step a KDA + MoE layer");
    let layers = LAYER_CALLS.with(|c| c.get());
    assert_eq!(layers, warm + (N * kda_moe_layers(&m)) as u64, "the job's steps came after the warm-up's");
    eprintln!("warm-up: {warm} layer steps, then the job ({calls} attentions) equal to the CPU");
}

/// The warm-up's guard: it refuses once a job state is on the device (it would overwrite that state's device slot).
#[test]
#[should_panic(expected = "warm_up: a job state is already on the device")]
fn warm_up_refuses_after_a_job_state_is_on_the_device() {
    let mut dev = load_model_rooted();
    dev.set_backend(Box::new(GpuBackend::new(HostDevice::default()).with_layer_step(true)));
    let mut st = dev.new_state();
    let mut sites = Sites::new();
    let _ = dev.step(&mut st, tokens_rooted()[0], &mut sites);
    dev.warm_up();
}

/// A gap in the HOOKS, closed: with the experts' chain declined, the MoE runs through `mxfp4_many` / `mxfp4`, and the
/// WHOLE Sites still equal the CPU's (the hooks return the alignment Sites since this stage; before, `max_align_spread`
/// was missing on this path). The whole-layer step declines too (it needs the chain), so this is the hybrid.
#[test]
fn the_hooks_path_reports_the_whole_sites() {
    NOMID.with(|n| n.set(true));
    let _ = run_pair(None);
    NOMID.with(|n| n.set(false));
    assert_eq!(LAYER_CALLS.with(|c| c.get()), 0, "the whole-layer step declined with the chain declined");
}

/// The mirror's GROWTH path (a mirror at least 1 row: capacity 2, then 6, then 14 over the N = 7 tokens), each growth
/// ON the device (the rows held copied into fresh buffers: every row is derived there, `mla_append`, so none is
/// uploaded); every token still equal to the CPU. The key mirror still grows by whole re-uploads: rows a layer 1
/// (token 0), 1, 3 (grown at 3 rows), 1, 1, 1, 7 (grown at 7 rows) = 15.
#[test]
fn the_mirror_grows_and_stays_equal() {
    let cpu = load_model_rooted();
    let mut dev = load_model_rooted();
    let backend = GpuBackend::new(HostDevice::default()).with_layer_step(true).with_mla_min_capacity(1);
    let stats = backend.stats();
    dev.set_backend(Box::new(backend));
    let toks = tokens_rooted();
    let (mut s1, mut s2): (State, State) = (cpu.new_state(), dev.new_state());
    let (mut si1, mut si2) = (Sites::new(), Sites::new());
    for (i, &t) in toks[..N].iter().enumerate() {
        assert_eq!(cpu.step(&mut s1, t, &mut si1), dev.step(&mut s2, t, &mut si2), "token {i}: the logits differ");
    }
    dev.sync_state(&mut s2);
    assert_eq!(s1.serialize(), s2.serialize(), "the final state differs");
    assert_eq!(format!("{si1:?}"), format!("{si2:?}"), "the Sites differ");
    let ml = mla_layers(&cpu) as u64;
    assert_eq!(stats.mla_calls.get(), N as u64 * ml, "every MLA token on the device");
    assert_eq!(stats.mla_rows.get(), 0, "no attention row uploaded");
    assert_eq!(stats.mla_appends.get(), N as u64 * ml, "every row derived on the device");
    assert_eq!(stats.mla_grows.get(), 2 * ml, "two growths a layer, on the device");
    assert_eq!(stats.dsa_rows.get(), 15 * dsa_layers(&cpu) as u64, "the key mirror: two growths, each a whole re-upload");
}

// ---- The KDA residency's ownership record ---------------------------------------------------------------------

/// A device model, and its KDA uploads counter.
fn dev_model() -> (Model, std::rc::Rc<kanonic_gpu::backend::GpuStats>) {
    let mut dev = load_model_rooted();
    let backend = GpuBackend::new(HostDevice::default()).with_layer_step(true);
    let stats = backend.stats();
    dev.set_backend(Box::new(backend));
    (dev, stats)
}

/// Two LIVE states on one backend, stepped alternately. The second's upload overwrites the first's device slots,
/// so the first's next step must PANIC (without the ownership record it would step on the second state's values, silently).
#[test]
#[should_panic(expected = "was overwritten by another state")]
fn two_live_states_alternating_panic() {
    let (dev, _) = dev_model();
    let toks = tokens_rooted();
    let (mut a, mut b) = (dev.new_state(), dev.new_state());
    let mut si = Sites::new();
    let _ = dev.step(&mut a, toks[0], &mut si);
    let _ = dev.step(&mut b, toks[0], &mut si);
    let _ = dev.step(&mut a, toks[1], &mut si);
}

/// A CLONE of a device-resident state, stepped before its original. Both carry one record; the clone's step
/// advances the slot's version, so the original's next step must PANIC.
#[test]
#[should_panic(expected = "was overwritten by another state")]
fn a_clone_stepped_before_its_original_panics() {
    let (dev, _) = dev_model();
    let toks = tokens_rooted();
    let mut s = dev.new_state();
    let mut si = Sites::new();
    let _ = dev.step(&mut s, toks[0], &mut si);
    let mut c = s.clone();
    let _ = dev.step(&mut c, toks[1], &mut si);
    let _ = dev.step(&mut s, toks[1], &mut si);
}

/// Syncing a state whose device slots another state overwrote must PANIC (it would read the other's values).
#[test]
#[should_panic(expected = "was overwritten by another state")]
fn syncing_an_overwritten_state_panics() {
    let (dev, _) = dev_model();
    let toks = tokens_rooted();
    let (mut a, mut b) = (dev.new_state(), dev.new_state());
    let mut si = Sites::new();
    let _ = dev.step(&mut a, toks[0], &mut si);
    let _ = dev.step(&mut b, toks[0], &mut si);
    dev.sync_state(&mut a);
}

/// The RULE that makes a second state safe: sync before switching. The device state is synced at token `at`
/// and cloned; the clone steps (uploading under a fresh tag), then the original continues (uploading again): every token
/// EQUAL to the CPU (the clone's against a CPU clone), the final state and the whole Sites too.
/// KDA uploads (state + windows, 2 a layer each time): token 0, the clone, the original = 6 a KDA layer.
#[test]
fn a_state_synced_before_cloning_steps_equal() {
    let cpu = load_model_rooted();
    let (dev, stats) = dev_model();
    let toks = tokens_rooted();
    let (mut s1, mut s2): (State, State) = (cpu.new_state(), dev.new_state());
    let (mut si1, mut si2) = (Sites::new(), Sites::new());
    let at = 3usize;
    for (i, &t) in toks[..N].iter().enumerate() {
        if i == at {
            dev.sync_state(&mut s2);
            let (mut c1, mut c2) = (s1.clone(), s2.clone());
            let (mut ci1, mut ci2) = (Sites::new(), Sites::new());
            assert_eq!(cpu.step(&mut c1, t, &mut ci1), dev.step(&mut c2, t, &mut ci2), "the clone's token: the logits differ");
            assert_eq!(format!("{ci1:?}"), format!("{ci2:?}"), "the clone's token: the Sites differ");
        }
        assert_eq!(cpu.step(&mut s1, t, &mut si1), dev.step(&mut s2, t, &mut si2), "token {i}: the logits differ");
    }
    dev.sync_state(&mut s2);
    assert_eq!(s1.serialize(), s2.serialize(), "the final state differs");
    assert_eq!(format!("{si1:?}"), format!("{si2:?}"), "the Sites differ");
    assert_eq!(stats.kda_uploads.get(), 6 * kda_layers(&cpu) as u64, "token 0, the clone and the original each uploaded");
}

// ---- expert streaming under a VRAM budget ----------------------------------------------------------------------

/// `n` tokens on the device under an expert budget (`None`: a budget too large to bind, which only measures), each token
/// against the CPU. Returns (resident expert bytes at the end, their peak, evictions).
fn run_budget(budget: Option<usize>, n: usize) -> (u64, u64, u64) {
    let cpu = load_model_rooted();
    let mut dev = load_model_rooted();
    let backend = GpuBackend::new(HostDevice::default()).with_layer_step(true).with_expert_budget(budget.unwrap_or(usize::MAX >> 1));
    let stats = backend.stats();
    dev.set_backend(Box::new(backend));
    let toks = tokens_rooted();
    let (mut s1, mut s2): (State, State) = (cpu.new_state(), dev.new_state());
    let (mut si1, mut si2) = (Sites::new(), Sites::new());
    for (i, &t) in toks[..n].iter().enumerate() {
        assert_eq!(cpu.step(&mut s1, t, &mut si1), dev.step(&mut s2, t, &mut si2), "token {i}: the logits differ (an evicted expert?)");
    }
    dev.sync_state(&mut s2);
    assert_eq!(s1.serialize(), s2.serialize(), "the final state differs");
    assert_eq!(format!("{si1:?}"), format!("{si2:?}"), "the Sites differ");
    (stats.expert_bytes.get(), stats.expert_bytes_peak.get(), stats.expert_evictions.get())
}

/// The experts STREAMED under budgets of 1/2, 1/3, 1/4 and 1/6 of what the run touches. Every token equals the CPU, the
/// budget evicts (evictions > 0), and the resident expert bytes never exceed it after an insert's eviction pass. The
/// unbound run measures the total first, and must itself evict nothing.
#[test]
fn an_expert_budget_evicts_and_stays_equal() {
    // 24 tokens: the 7 of the other tests never produced "a hit, then a miss of the SAME launch evicting it" (a
    // defect that passes 7 tokens and shows only from 24).
    let n = 24;
    let (total, peak0, ev0) = run_budget(None, n);
    assert!(total > 0 && peak0 == total && ev0 == 0, "the unbound run: {total} bytes, peak {peak0}, {ev0} evictions");
    // Several budgets: which entries are hits and which misses inside one launch depends on the budget, and ONE budget
    // passed by luck while a hit evicted by a later miss of the same launch broke another (the 3 MB claim run).
    for div in [2u64, 3, 4, 6] {
        let budget = (total / div) as usize;
        let (now, peak, ev) = run_budget(Some(budget), n);
        eprintln!("expert budget: the run touches {total} expert bytes; budget 1/{div} = {budget}: peak {peak}, {ev} evictions, {now} resident at the end");
        assert!(ev > 0, "a budget of 1/{div} must evict");
        assert!(peak as usize <= budget && now as usize <= budget, "1/{div}: the budget held: peak {peak}, now {now}, budget {budget}");
    }
}

/// A budget BELOW one launch's experts is refused loudly, never met by evicting the launch's own pinned
/// tensors (seed GB9: with the pin ignored, every budget that holds one launch behaves the same, and only this case
/// tells them apart; the seeded code evicts a pinned tensor and the in-launch guard fires with another message).
#[test]
#[should_panic(expected = "is below one launch's pinned experts")]
fn a_budget_below_one_launch_is_refused() {
    let (total, _, _) = run_budget(None, 2);
    let _ = run_budget(Some((total / 64) as usize), 2);
}

/// Capturing boundaries (`Model::bnd`) declines the device fast paths (which compute no host intermediates) and emits
/// the CPU's exact boundaries, logits, state and Sites.
#[test]
fn boundary_capture_declines_the_device_steps_and_matches_the_cpu() {
    let cpu = load_model_rooted();
    let mut dev = load_model_rooted();
    let backend = GpuBackend::new(HostDevice::default()).with_layer_step(true);
    let stats = backend.stats();
    dev.set_backend(Box::new(backend));
    let toks = tokens_rooted();
    let (mut s1, mut s2): (State, State) = (cpu.new_state(), dev.new_state());
    let (mut si1, mut si2) = (Sites::new(), Sites::new());
    for (i, &t) in toks[..3].iter().enumerate() {
        *cpu.bnd.borrow_mut() = Some(Vec::new());
        *dev.bnd.borrow_mut() = Some(Vec::new());
        assert_eq!(cpu.step(&mut s1, t, &mut si1), dev.step(&mut s2, t, &mut si2), "token {i}: the logits differ");
        let b1 = cpu.bnd.borrow_mut().take().expect("cpu boundaries");
        let b2 = dev.bnd.borrow_mut().take().expect("dev boundaries");
        assert!(!b1.is_empty(), "the premise: boundaries were captured");
        assert_eq!(b1, b2, "token {i}: the captured boundaries differ");
    }
    assert_eq!(stats.layer_calls.get(), 0, "the whole-layer step must decline while boundaries are captured");
    assert_eq!(stats.ffn_calls.get(), 0, "the FFN-half step must decline while boundaries are captured");
    assert_eq!(s1.serialize(), s2.serialize(), "the final state differs");
    assert_eq!(format!("{si1:?}"), format!("{si2:?}"), "the Sites differ");
}



/// The rows `mla_append` leaves on the device only, read by a CPU path: every token still equal to the
/// CPU (logits, Sites, state), the device's state rebuilt on the host where it must be.
/// - Token 2 runs with no backend (`without_backend`, a failed device's continuation): its core is the CPU's, which
///   derives the device-held rows 0 and 1 again first (they hold values after it), and the mirror stays this state's, so
///   token 3 uploads only the row token 2 derived on the host.
/// - Before token 5 the backend is released (its mirrors freed): token 5's append and core decline (the device-held rows
///   3 and 4 are nowhere on the device), the CPU derives them, and token 6 re-uploads the six rows whole.
/// Per layer: rows derived on the device 0, 1, 3, 4, 6 (5); uploaded 1 (token 3) + 6 (token 6) = 7; cores on the device
/// all but tokens 2 and 5 (5).
#[test]
fn device_held_rows_are_derived_again_for_the_cpu() {
    let cpu = load_model_rooted();
    let mut dev = load_model_rooted();
    let backend = GpuBackend::new(HostDevice::default()).with_layer_step(true);
    let stats = backend.stats();
    dev.set_backend(Box::new(backend));
    let toks = tokens_rooted();
    let (mut s1, mut s2): (State, State) = (cpu.new_state(), dev.new_state());
    let (mut si1, mut si2) = (Sites::new(), Sites::new());
    let held = |st: &State| -> Vec<usize> {
        st.layers.iter().filter_map(|ls| if let LayerState::Mla(ms) = ls { Some(ms.k_pass.iter().filter(|r| !r.is_empty()).count()) } else { None }).collect()
    };
    let ml = mla_layers(&cpu);
    for (i, &t) in toks[..N].iter().enumerate() {
        let l1 = cpu.step(&mut s1, t, &mut si1);
        let l2 = match i {
            2 => {
                assert_eq!(held(&s2), vec![0; ml], "token 2: the device's state holds no derived row before the CPU step");
                dev.sync_state(&mut s2);
                let l = dev.without_backend(|| dev.step(&mut s2, t, &mut si2));
                assert_eq!(held(&s2), vec![3; ml], "token 2: the CPU step derived the device-held rows and its own");
                l
            }
            5 => {
                dev.sync_state(&mut s2);
                dev.release_backend();
                let l = dev.step(&mut s2, t, &mut si2);
                assert_eq!(held(&s2), vec![6; ml], "token 5: after the release the CPU derived every row");
                l
            }
            _ => dev.step(&mut s2, t, &mut si2),
        };
        assert_eq!(l1, l2, "token {i}: the logits differ");
    }
    dev.sync_state(&mut s2);
    assert_eq!(s1.serialize(), s2.serialize(), "the final state differs");
    assert_eq!(format!("{si1:?}"), format!("{si2:?}"), "the Sites differ");
    let ml = ml as u64;
    assert_eq!(stats.mla_appends.get(), 5 * ml, "rows derived on the device: tokens 0, 1, 3, 4, 6");
    assert_eq!(stats.mla_rows.get(), 7 * ml, "rows uploaded: token 2's at token 3, the six at token 6");
    assert_eq!(stats.mla_calls.get(), 5 * ml, "cores on the device: all but tokens 2 and 5");
}

/// A weight fault on an MLA layer's `kv_b_proj`, armed at token 3 to the end. The rows tokens 0..3 left on the device
/// (`mla_append`) were derived from the unfaulted weights, as the CPU's own rows were at their appends; the CPU core that
/// runs from token 3 (a fault sends every layer to the host) must derive them again from the UNFAULTED weights. Checked on
/// the rows themselves: after token 3 the device state's rows 0..3 of layer 3 are the CPU's, and the PREMISE, a faulted
/// derivation of them (the CPU state's clone rederived under the fault) differs. Every token equal to the CPU.
#[test]
fn a_kv_b_fault_mid_run_derives_the_device_rows_unfaulted() {
    let cpu = load_model_rooted();
    let mut dev = load_model_rooted();
    assert_eq!(cpu.cfg.layer_kind(3), kanonic_load::config::LayerKind::Mla, "the premise: layer 3 is an MLA layer");
    let backend = GpuBackend::new(HostDevice::default()).with_layer_step(true);
    let stats = backend.stats();
    dev.set_backend(Box::new(backend));
    let toks = tokens_rooted();
    let (mut s1, mut s2): (State, State) = (cpu.new_state(), dev.new_state());
    let (mut si1, mut si2) = (Sites::new(), Sites::new());
    let f = WeightFault { tensor: "model.layers.3.self_attn.kv_b_proj.weight".into(), row: 2, col: 3, delta: 9000 };
    let rows = |st: &State| -> (Vec<Vec<i32>>, Vec<Vec<i32>>) {
        match &st.layers[3] {
            LayerState::Mla(ms) => (ms.k_pass[..3].to_vec(), ms.v[..3].to_vec()),
            _ => unreachable!("layer 3 is an MLA layer"),
        }
    };
    for (i, &t) in toks[..N].iter().enumerate() {
        if i == 3 {
            *cpu.fault.borrow_mut() = Some(f.clone());
            *dev.fault.borrow_mut() = Some(f.clone());
        }
        let l1 = cpu.step(&mut s1, t, &mut si1);
        let l2 = dev.step(&mut s2, t, &mut si2);
        assert_eq!(l1, l2, "token {i}: the logits differ");
        if i == 3 {
            assert!(rows(&s2).0.iter().all(|r| !r.is_empty()), "token 3: the device-held rows were derived on the host");
            assert_eq!(rows(&s1), rows(&s2), "token 3: the device's rows 0..3 derived again differ from the CPU's appended ones");
            let mut faulted = s1.clone();
            cpu.rederive_mla_cache(&mut faulted, &mut Sites::new());
            assert_ne!(rows(&faulted), rows(&s1), "the premise: the fault changes rows 0..3 when they are derived under it");
        }
    }
    dev.sync_state(&mut s2);
    assert_eq!(s1.serialize(), s2.serialize(), "the final state differs");
    assert_eq!(format!("{si1:?}"), format!("{si2:?}"), "the Sites differ");
    assert_eq!(stats.mla_appends.get(), 3 * mla_layers(&cpu) as u64, "rows derived on the device: tokens 0..3");
}

/// The CPU path derives again only the rows a device held for the state (its mirror record). An empty row past them was
/// never derived (a state read from its bytes and not prepared), and stepping it on the CPU still fails, as it did
/// before `mla_append`: here row 0 of every MLA layer emptied on a CPU state whose mirror record is empty.
#[test]
fn an_underived_row_outside_the_mirror_record_is_refused() {
    let cpu = load_model_rooted();
    let toks = tokens_rooted();
    let (mut s, mut si) = (cpu.new_state(), Sites::new());
    for &t in &toks[..2] {
        let _ = cpu.step(&mut s, t, &mut si);
    }
    let mut emptied = 0;
    for ls in s.layers.iter_mut() {
        if let LayerState::Mla(ms) = ls {
            assert_eq!(ms.mirror.rows, 0, "the premise: no device ever held this state's rows");
            ms.k_pass[0] = Vec::new();
            ms.v[0] = Vec::new();
            emptied += 1;
        }
    }
    assert_eq!(emptied, mla_layers(&cpu), "row 0 emptied at every MLA layer");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cpu.step(&mut s, toks[2], &mut si)));
    assert!(r.is_err(), "an underived row outside the mirror record is refused, not derived");
}

/// The residual stream on the device within a token pass: every token equal to the CPU (`run_pair`:
/// logits, Sites, state), with rows of the whole-layer step kept on the device. A snapshot once there is not written
/// again, and a whole layer after a whole layer takes its input where the previous one left it. Every layer step still
/// accounts for its nb + 1 rows: written plus kept.
#[test]
fn the_residual_stream_stays_on_the_device_within_a_pass() {
    let backend = GpuBackend::new(HostDevice::default()).with_layer_step(true);
    let stats = backend.stats();
    let cpu = load_model_rooted();
    let mut dev = load_model_rooted();
    dev.set_backend(Box::new(backend));
    let toks = tokens_rooted();
    let (mut s1, mut s2): (State, State) = (cpu.new_state(), dev.new_state());
    let (mut si1, mut si2) = (Sites::new(), Sites::new());
    for (i, &t) in toks[..N].iter().enumerate() {
        assert_eq!(cpu.step(&mut s1, t, &mut si1), dev.step(&mut s2, t, &mut si2), "token {i}: the logits differ");
    }
    dev.sync_state(&mut s2);
    assert_eq!(s1.serialize(), s2.serialize(), "the final state differs");
    assert_eq!(format!("{si1:?}"), format!("{si2:?}"), "the Sites differ");
    let (kept, written) = (stats.residual_rows_kept.get(), stats.residual_rows_written.get());
    assert!(stats.layer_calls.get() > 1, "the premise: whole-layer steps ran");
    assert!(kept > 0, "rows kept on the device within a pass (written {written})");
    eprintln!("residual rows: {kept} kept on the device, {written} written");
}

/// The same with a snapshot the HOST pushes: AttnRes blocks of 3 in both models, so the MLA layer 3 starts a block and
/// its attention half (on the host side of the machine) pushes the snapshot. The FFN half that follows must write that
/// row: the device does not hold it. Every token equal to the CPU.
#[test]
fn the_residual_stream_takes_a_snapshot_the_host_pushed() {
    let set_blocks = |m: &mut Model| m.cfg.attn_res_block_size = 3;
    let mut cpu = load_model_rooted();
    set_blocks(&mut cpu);
    assert_eq!(cpu.cfg.layer_kind(3), kanonic_load::config::LayerKind::Mla, "the premise: layer 3 is an MLA layer");
    let backend = GpuBackend::new(HostDevice::default()).with_layer_step(true);
    let stats = backend.stats();
    let mut dev = load_model_rooted();
    set_blocks(&mut dev);
    dev.set_backend(Box::new(backend));
    let toks = tokens_rooted();
    let (mut s1, mut s2): (State, State) = (cpu.new_state(), dev.new_state());
    let (mut si1, mut si2) = (Sites::new(), Sites::new());
    for (i, &t) in toks[..N].iter().enumerate() {
        assert_eq!(cpu.step(&mut s1, t, &mut si1), dev.step(&mut s2, t, &mut si2), "token {i}: the logits differ");
    }
    dev.sync_state(&mut s2);
    assert_eq!(s1.serialize(), s2.serialize(), "the final state differs");
    assert_eq!(format!("{si1:?}"), format!("{si2:?}"), "the Sites differ");
    assert!(stats.residual_rows_kept.get() > 0 && stats.ffn_calls.get() > 0, "the premise: rows kept, and the MLA layers' FFN halves on the device");
}
