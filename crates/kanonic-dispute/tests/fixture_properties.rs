//! Properties of the machine and of the weight commitment, checked on the synthetic fixture: select-all DSA equals dense
//! MLA bit for bit, the commitment's cached Merkle nodes produce exactly the direct slices and refuse stale or shifted
//! nodes, the fault witness can say both `effective` and `inert`, and a fault on a path the machine skips cannot
//! move the claim. The fixture is generated on first use (`kanonic_dispute::honest`); run from the repository root.

use kanonic_load::config::LayerKind;
use kanonic_machine::model::Model;
use kanonic_machine::sites::Sites;

/// A mid-range level of the cached Merkle nodes, between the two degenerate ends their test also runs (0 and 22).
const MID_K: u32 = 10;

fn test_tokens() -> Vec<usize> {
    let raw = std::fs::read_to_string(kanonic_dispute::honest::repo_root().join("spec/tokens1000.json"))
        .expect("tokens");
    let v: serde_json::Value = serde_json::from_str(&raw).expect("tokens json");
    v["ids"].as_array().expect("ids").iter()
        .map(|x| x.as_u64().expect("id") as usize).collect()
}

/// The DSA fixture's step at `t`, boundaries captured: (logits, every
/// boundary that is NOT a DSA addition, the DSA additions).
fn dsa_split_step(model: &Model, st: &mut kanonic_machine::state::State, tok: usize, sites: &mut Sites)
    -> (Vec<i64>, Vec<kanonic_machine::Boundary>, Vec<kanonic_machine::Boundary>) {
    *model.bnd.borrow_mut() = Some(Vec::new());
    let logits = model.step(st, tok, sites);
    let all = model.bnd.borrow_mut().take().expect("boundary capture");
    let (dsa, rest): (Vec<_>, Vec<_>) =
        all.into_iter().partition(|b| b.label.contains(".idxk.") || b.label.ends_with(".B8_dsa_sel"));
    (logits, rest, dsa)
}

/// **Select-all DSA IS dense MLA, bit for bit.** The DSA fixture at top-k 4096 (every position selected) against its
/// twin without an indexer on the same tokens, t = 0..4: every boundary that is not a DSA addition equal in label, grid
/// and values, in order, and the logits equal. Anchored to the twin's dense attention, a different code path from the
/// selection (the attention loop over `0..n` against the loop over the selected set).
///
/// **Not vacuous, two ways.** (1) The DSA additions are counted and
/// `B8_dsa_sel` is checked to be `[0, t]`: a model that skipped the indexer
/// would fail here, not pass. (2) **The comparison is observed able to
/// fail**: the same fixture at k = 2 must differ from dense somewhere by
/// t = 3 (selection drops a position at t = 2, 3). If it never differs,
/// the comparison is blind and this test says so.
#[test]
fn select_all_dsa_is_dense_mla_bit_for_bit() {
    // The DENSE side is the twin by NAME (no DSA indexer, every shared tensor the DSA fixture's): `load_model_rooted`
    // IS the DSA fixture.
    let dense = kanonic_dispute::honest::load_twin_nodsa_rooted();
    let dsa = kanonic_dispute::honest::load_model_dsa_rooted(Some(4096));
    let narrow = kanonic_dispute::honest::load_model_dsa_rooted(Some(2));
    let dsa_layers = dsa.cfg.dsa.as_ref().expect("dsa_config").layers_0based.len();
    let toks = test_tokens();
    let (mut sd, mut ss, mut sn) = (dense.new_state(), dsa.new_state(), narrow.new_state());
    let (mut xd, mut xs, mut xn) = (Sites::new(), Sites::new(), Sites::new());
    let mut compared = 0usize;
    let mut narrow_differs_at: Option<(usize, String)> = None;
    for t in 0..4 {
        *dense.bnd.borrow_mut() = Some(Vec::new());
        let ld = dense.step(&mut sd, toks[t], &mut xd);
        let bd = dense.bnd.borrow_mut().take().expect("boundary capture");
        let (ls, bs, adds) = dsa_split_step(&dsa, &mut ss, toks[t], &mut xs);
        // (1) the indexer ran, and selected everything
        let sels: Vec<_> = adds.iter().filter(|b| b.label.ends_with(".B8_dsa_sel")).collect();
        assert_eq!(sels.len(), dsa_layers, "t = {t}: one B8_dsa_sel per DSA layer");
        for b in &sels {
            assert_eq!(b.vals, (0..=t as i64).collect::<Vec<_>>(), "t = {t}: {} is not select-all", b.label);
        }
        assert_eq!(adds.len(), dsa_layers * if t == 0 { 2 } else { 3 }, "t = {t}: DSA additions");
        // the value claim
        assert_eq!(bd.len(), bs.len(), "t = {t}: boundary counts, dense vs select-all DSA");
        for (a, b) in bd.iter().zip(&bs) {
            assert_eq!((&a.label, a.grid), (&b.label, b.grid), "t = {t}: label/grid");
            assert_eq!(a.vals, b.vals, "t = {t}: `{}` differs between dense and select-all DSA", a.label);
            compared += 1;
        }
        assert_eq!(ld, ls, "t = {t}: logits differ between dense and select-all DSA");
        // (2) the control: k = 2 must be seen to differ
        let (ln, bn, _) = dsa_split_step(&narrow, &mut sn, toks[t], &mut xn);
        if narrow_differs_at.is_none() {
            if let Some((a, _)) = bd.iter().zip(&bn).find(|(a, b)| a.vals != b.vals) {
                narrow_differs_at = Some((t, a.label.clone()));
            } else if ld != ln {
                narrow_differs_at = Some((t, "logits".to_string()));
            }
        }
    }
    let (tn, lab) = narrow_differs_at.expect(
        "the k = 2 control never differed from dense by t = 3: the comparison cannot see a selection",
    );
    assert!(tn >= 2, "k = 2 differed from dense at t = {tn} < 2, where it still selects every position");
    println!(
        "  select-all DSA = dense MLA over {compared} boundaries + logits at t = 0..4; \
         control: k = 2 first differs at t = {tn}, `{lab}`"
    );
}

/// **The cached Merkle nodes of the weight commitment's slices, seeded at their bindings**, on the
/// fixture's checkpoint. The anchor is the direct opening (every sibling subtree read from the file): every slice the
/// cached nodes produce must EQUAL it bit for bit and verify against the committed entry.
#[test]
fn cached_merkle_node_slices_equal_direct_slices_and_stale_or_shifted_nodes_are_caught() {
    use kanonic_commit::{open_slices_with, verify_slice, MerkleNodes};
    let root = kanonic_dispute::honest::repo_root();
    let file = root.join(kanonic_machine::fixture::DIR).join("model.safetensors");
    let commitment = kanonic_commit::CheckpointCommitment::read_json(&root.join(kanonic_machine::fixture::COMMITMENT)).expect("the tracked commitment");
    // By NAME, not `files[0]`: the commitment holds config.json and the index too.
    let entry = commitment.files.iter().find(|f| f.name == "model.safetensors").expect("the fixture commits model.safetensors").clone();
    let file_bytes = std::fs::metadata(&file).unwrap().len();
    // Ranges: a row at the front, one straddling a group boundary (1 MiB), one in the LAST, partial group, and
    // the file's last bytes.
    let ranges: Vec<(u64, u64)> = vec![
        (54_296 + 2_048 * 3, 2_048),
        (1_048_576 - 100, 300),
        (file_bytes - 500_000, 2_048),
        (file_bytes - 64, 64),
    ];
    let direct = open_slices_with(&file, None, &ranges).expect("the direct opening");
    for o in &direct {
        verify_slice(&entry, o).expect("the direct opening verifies");
    }
    let mut compared = 0usize;
    // The two degenerate ends of the knob (k = 22 is one group: every sibling read), and the registered k.
    for k in [0u32, MID_K, 22] {
        let f = MerkleNodes::build(&file, k).expect("Merkle nodes");
        assert_eq!(f.nodes.len() as u64, file_bytes.div_ceil(kanonic_commit::CHUNK << k), "the node count at k={k}");
        if let Some(folded) = f.root() {
            assert_eq!(folded, entry.blake3, "F0: the k={k} nodes fold to the committed hash");
        }
        let fast = open_slices_with(&file, Some(&f), &ranges).expect("the cached-nodes path");
        assert_eq!(fast, direct, "F0/F4/F5: the slices built from cached nodes must equal the direct ones at k={k}");
        compared += fast.len();
    }
    assert_eq!(compared, 12, "four ranges at three k's");
    // The sidecar round-trips, and load_or_build takes it rather than building.
    let f = MerkleNodes::build(&file, MID_K).unwrap();
    let sidecar = std::env::temp_dir().join(format!("kanonic-merkle-nodes-test-{}.bin", std::process::id()));
    f.write(&sidecar).unwrap();
    assert_eq!(MerkleNodes::read(&sidecar).unwrap(), f, "the sidecar round-trips");
    let (loaded, built) = MerkleNodes::load_or_build(&file, &sidecar, MID_K, &entry.blake3).unwrap();
    assert!(!built && loaded == f, "a sidecar that folds to the committed hash is taken, not rebuilt");
    // STALE nodes: one cached node altered (one the first range's opening uses). At load it no longer
    // folds and is REBUILT; handed to the opener directly, its slice no longer verifies.
    let mut stale = f.clone();
    let g = f.nodes.len() - 1;
    stale.nodes[g][0] ^= 1;
    assert_ne!(stale, f, "the seed F1 changed nothing");
    assert_ne!(stale.root(), Some(entry.blake3), "F1: the stale nodes no longer fold to the committed hash");
    stale.write(&sidecar).unwrap();
    let (_, rebuilt) = MerkleNodes::load_or_build(&file, &sidecar, MID_K, &entry.blake3).unwrap();
    assert!(rebuilt, "F1: a stale sidecar must be REBUILT at load, not trusted");
    let o = open_slices_with(&file, Some(&stale), &ranges[..1]).expect("the stale nodes open").remove(0);
    assert_ne!(o, direct[0], "F1: the altered node reached the opening");
    assert_eq!(verify_slice(&entry, &o), Err("SliceOpening"), "F1: a stale node's slice does not verify");
    // The nodes SHIFTED by one group.
    let mut shifted = f.clone();
    shifted.nodes.rotate_left(1);
    assert_ne!(shifted, f, "the seed F2 changed nothing");
    let o = open_slices_with(&file, Some(&shifted), &ranges[..1]).expect("the shifted nodes open").remove(0);
    assert_eq!(verify_slice(&entry, &o), Err("SliceOpening"), "F2: a slice from shifted nodes does not verify");
    let _ = std::fs::remove_file(&sidecar);
    println!("F0/F4/F5 equal at k = 0, {}, 22 over 4 ranges incl. the partial last group; F1 stale -> rebuilt at load, its slice refused; F2 shifted -> refused", MID_K);
}

/// **The fault witness, and the polarity that says it can report `inert`.**
///
/// A seeded run (the CLI's `--fraud` seeds) reads `Model::fault_effect()` after the run and refuses a seed that
/// changed nothing. That gate is only worth its output if the witness can say BOTH words, so both are asserted here,
/// on the real machine, for each of the three weight hooks.
///
/// **Driven through `Model::step`, never through `note_fault`.** Calling the counter directly would assert that a
/// `+= 1` increments, which is not the claim; the claim is that the machine's own hooks write it, so the machine runs.
///
/// **What it does NOT distinguish:** the inert polarity is
/// constructed with `delta = 0`, i.e. a seeded value that equals the honest
/// one *by arithmetic*. The other route to the same state — a honest value
/// already at the saturation limit, or a zero activation at the seeded
/// column — is not constructible on demand on this fixture, and this test
/// does not claim to have exercised it. What it fixes is that `is_inert()`
/// is reachable at all, in each hook, from a real transition.
#[test]
fn the_fault_witness_says_inert_when_the_seed_writes_the_value_that_was_there() {
    use kanonic_machine::model::{FaultEffect, WeightFault};

    let model = kanonic_dispute::honest::load_model_rooted();
    let toks = test_tokens();
    let mut state = model.new_state();
    let mut sites = Sites::new();
    let _ = model.step(&mut state, toks[0], &mut sites);
    let pre = state.clone();

    // One transition, with whatever fault is currently seeded, and the
    // witness it wrote. The reset is INSIDE: a witness read without one in front of it is a witness for an earlier
    // run.
    let run = |m: &Model| -> FaultEffect {
        let mut s = pre.clone();
        let mut si = Sites::new();
        m.reset_fault_effect();
        let _ = m.step(&mut s, toks[1], &mut si);
        m.fault_effect()
    };

    // (0) The honest polarity. No fault seeded, so no hook may fire — and
    // if one did, every `applied` count below would be measuring the hook
    // firing rather than the seed being placed.
    assert_eq!(
        run(&model),
        FaultEffect::default(),
        "an honest run wrote to the fault witness — a hook fires without a seed"
    );

    let dense = (0..model.cfg.num_hidden_layers)
        .find(|&l| !model.cfg.is_moe(l))
        .expect("a dense layer");
    let kda = (0..model.cfg.num_hidden_layers)
        .find(|&l| model.cfg.layer_kind(l) == LayerKind::Kda)
        .expect("a KDA layer");
    let moe = (0..model.cfg.num_hidden_layers)
        .find(|&l| model.cfg.is_moe(l))
        .expect("a MoE layer");

    // Each hook, named by the tensor that routes to it. The MXFP4 arm has
    // to find the expert this token ROUTES TO — seeding an expert the
    // machine never reads would report `applied == 0`, which is a third
    // state and not the one under test.
    let mut arms: Vec<(&str, String, usize, usize)> = vec![
        ("dots_bf16", format!("model.layers.{dense}.mlp.gate_proj.weight"), 0, 0),
        ("tf", format!("model.layers.{kda}.input_layernorm.weight"), 0, 0),
    ];
    let routed = (0..model.cfg.num_experts)
        .map(|e| format!("model.layers.{moe}.block_sparse_moe.experts.{e}.w1.weight"))
        .find(|t| {
            *model.fault.borrow_mut() =
                Some(WeightFault { tensor: t.clone(), row: 0, col: 0, delta: 64 });
            run(&model).applied > 0
        })
        .expect("this token routes to at least one expert");
    arms.push(("dots_mxfp4", routed, 0, 0));

    for (hook, tensor, _, _) in arms {
        // A coordinate this transition actually PERTURBS, found rather than
        // assumed: `dots_bf16` multiplies the seed by `x[col]`, and the
        // MXFP4 code enters its block sum times `x.ahat[col]`, so (0,0) is
        // not guaranteed to move anything in either.
        let (rows_n, cols_n) = model.tensor_shape(&tensor).expect(&tensor);
        let (live, row, col) = 'search: {
            for r in [0usize, 1, 7].into_iter().filter(|&r| r < rows_n) {
                for c in [0usize, 1, 3, 31].into_iter().filter(|&c| c < cols_n) {
                    *model.fault.borrow_mut() = Some(WeightFault {
                        tensor: tensor.clone(),
                        row: r,
                        col: c,
                        delta: 8192,
                    });
                    let e = run(&model);
                    if e.is_effective() {
                        break 'search (e, r, c);
                    }
                }
            }
            panic!(
                "{hook}: no placement in `{tensor}` moved the value it targeted — the \
                 positive polarity of the witness is unreachable here, so its `inert` \
                 verdict below would be the only word it can say"
            );
        };
        assert!(
            live.applied > 0 && live.is_effective() && !live.is_inert(),
            "{hook}: a seed that perturbs `{tensor}` ({row},{col}) reported {live:?}"
        );

        // THE SAME COORDINATE, seeded with a perturbation of zero: the hook
        // fires exactly as often and writes the value that was already
        // there. This is the shape of an ineffective seed (the value it perturbs already equals the value it perturbs
        // it to), and without this channel it is indistinguishable from a clean run.
        *model.fault.borrow_mut() =
            Some(WeightFault { tensor: tensor.clone(), row, col, delta: 0 });
        let dead = run(&model);
        assert_eq!(
            dead.applied, live.applied,
            "{hook}: the inert seed fired a different number of times than the live one, \
             so the two runs are not comparable"
        );
        assert!(
            dead.is_inert() && !dead.is_effective(),
            "{hook}: a seed that wrote the value already at `{tensor}` ({row},{col}) \
             reported {dead:?} — the witness cannot say `inert`, and a seeded run's gate is then a gate that \
             only ever agrees"
        );
    }
    *model.fault.borrow_mut() = None;
}

/// **A fault on a path the machine skips cannot move the claim.**
///
/// *Fraud in a path a routing or selection decision skips.* The evasion looked for is **a claim that moves while the
/// machine read nothing**: a fault that is both skipped and effective, which would mean the published output depends
/// on a weight the transition never executed.
///
/// Attacked on three routes: every expert's weights (routed and not), the KDA conv weights, and the KDA layer's
/// `A_log` (a placement with no fault site is skipped).
#[test]
#[ignore]
fn skipped_paths_cannot_move_the_claim() {
    use kanonic_machine::model::WeightFault;
    let model = kanonic_dispute::honest::load_model_rooted();
    let toks = test_tokens();
    let mut state = model.new_state();
    let mut sites = Sites::new();
    for t in 0..2 {
        let _ = model.step(&mut state, toks[t], &mut sites);
    }
    let pre = state.clone();
    let token = toks[2];
    let (hr, ht) = {
        let mut st = pre.clone();
        let mut si = Sites::new();
        let lg = model.step(&mut st, token, &mut si);
        (kanonic_dispute::state_tree::commit_state(&st).root, kanonic_machine::model::argmax(&lg) as u64)
    };
    let moe = (0..model.cfg.num_hidden_layers).find(|&l| model.cfg.is_moe(l)).expect("MoE");
    let kda = (0..model.cfg.num_hidden_layers)
        .find(|&l| model.cfg.layer_kind(l) == LayerKind::Kda).expect("KDA");
    let mut targets: Vec<String> = (0..model.cfg.num_experts)
        .flat_map(|e| {
            ["w1", "w2", "w3"].into_iter().map(move |w| {
                format!("model.layers.{moe}.block_sparse_moe.experts.{e}.{w}.weight")
            })
        })
        .collect();
    for c in ["q_conv1d", "k_conv1d", "v_conv1d"] {
        targets.push(format!("model.layers.{kda}.self_attn.{c}.weight"));
    }
    targets.push(format!("model.layers.{kda}.self_attn.A_log"));
    println!("\n== skipped paths: {} skip-candidate tensors ==", targets.len());
    let seeded = kanonic_dispute::honest::load_model_rooted();
    let (mut skipped, mut read, mut both) = (0usize, 0usize, 0usize);
    let mut evasions: Vec<String> = Vec::new();
    for name in &targets {
        for &delta in &[64i16, 8192, 32767] {
            for (row, col) in [(0usize, 0usize), (1, 1), (7, 3)] {
                *seeded.fault.borrow_mut() =
                    Some(WeightFault { tensor: name.clone(), row, col, delta });
                if !seeded.fault_site_exists(name) { continue; }
                seeded.reset_fault_effect();
                let mut st = pre.clone();
                let mut si = Sites::new();
                let lg = seeded.step(&mut st, token, &mut si);
                let r = kanonic_dispute::state_tree::commit_state(&st).root;
                let tk = kanonic_machine::model::argmax(&lg) as u64;
                let eff = seeded.fault_effect();
                let moved = r != hr || tk != ht;
                // The fault witness: did the machine READ the seeded site?
                let was_read = eff.is_effective();
                if was_read { read += 1 } else { skipped += 1 }
                if moved && was_read { both += 1 }
                if moved && !was_read {
                    evasions.push(format!(
                        "{name} ({row},{col},{delta}) MOVED THE CLAIM while the witness says \
                         the machine read nothing ({eff:?})"
                    ));
                }
            }
        }
    }
    println!("  placements the machine READ:    {read}");
    println!("  placements the machine SKIPPED: {skipped}");
    println!("  read AND moved the claim:       {both}");
    assert!(skipped > 0, "no placement was skipped — the test attacked nothing");
    assert!(read > 0, "no placement was read — the witness may be broken");
    assert!(
        evasions.is_empty(),
        "EVASION — the published claim moved on a weight the transition NEVER READ. The \
         output depends on something the machine did not execute.\n{}",
        evasions.join("\n")
    );
}

/// A pass does not compute with the state's position counter (spec §1, "Not read"): two states equal in everything
/// but `pos` step to the same logits, and to the same state bytes once `pos` is set equal again. The counter is
/// committed (it is in the state's bytes), and each pass adds one to it.
#[test]
fn a_pass_does_not_compute_with_the_position_counter() {
    let model = kanonic_dispute::honest::load_model_rooted();
    let toks = test_tokens();
    let mut near = model.new_state();
    let mut sites = Sites::new();
    for &t in &toks[..3] {
        let _ = model.step(&mut near, t, &mut sites);
    }
    let mut far = near.clone();
    far.pos += 1 << 40;
    assert_ne!(near.serialize(), far.serialize(), "the premise: the counter is in the state's bytes");
    for &t in &toks[3..6] {
        let (a, b) = (model.step(&mut near, t, &mut sites), model.step(&mut far, t, &mut Sites::new()));
        assert_eq!(a, b, "the logits depend on the position counter");
    }
    assert_eq!(far.pos, near.pos + (1 << 40), "each pass adds one to the counter");
    far.pos = near.pos;
    assert_eq!(near.serialize(), far.serialize(), "the state after the passes depends on the position counter");
}
