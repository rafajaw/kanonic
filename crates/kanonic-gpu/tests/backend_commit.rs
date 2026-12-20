//! A commit's KDA side with the states left on the device. The heads' state-tree leaves are hashed where
//! the states are (`Model::commit_device_heads`, K24's host twin on the host device), only the conv windows come back,
//! and the run goes on on the device: every token's leaves are the CPU state's own (`kanonic_tree::rules::value_leaf`
//! of each head's S), every token's logits and the final state and Sites the CPU's.
use kanonic_dispute::honest::{load_model_rooted, tokens_rooted};
use kanonic_gpu::backend::{GpuBackend, HostDevice};
use kanonic_machine::sites::Sites;
use kanonic_machine::state::{LayerState, State};

const N: usize = 7;

/// The state tree's KDA head leaves of a HOST state: `value_leaf` of each head's S as i32 LE `[dk][dv]`, layer order then
/// head order.
fn host_heads(st: &State) -> Vec<[u8; 32]> {
    let mut out = Vec::new();
    for ls in &st.layers {
        if let LayerState::Kda(k) = ls {
            let per = k.head_dim * k.head_dim;
            for h in 0..k.heads {
                let bytes: Vec<u8> = k.s()[h * per..(h + 1) * per].iter().flat_map(|v| v.to_le_bytes()).collect();
                out.push(kanonic_tree::rules::value_leaf(&bytes));
            }
        }
    }
    out
}

#[test]
fn a_commit_hashes_the_heads_on_the_device_and_brings_only_the_windows_back() {
    let cpu = load_model_rooted();
    let mut dev = load_model_rooted();
    let backend = GpuBackend::new(HostDevice::default()).with_layer_step(true);
    let stats = backend.stats();
    dev.set_backend(Box::new(backend));
    let toks = tokens_rooted();
    let (mut s1, mut s2): (State, State) = (cpu.new_state(), dev.new_state());
    let (mut si1, mut si2) = (Sites::new(), Sites::new());
    let mut hashed = 0u64;
    for (i, &t) in toks[..N].iter().enumerate() {
        assert_eq!(cpu.step(&mut s1, t, &mut si1), dev.step(&mut s2, t, &mut si2), "token {i}: the logits differ");
        let heads = dev.commit_device_heads(&mut s2).unwrap_or_else(|| panic!("token {i}: every KDA layer's state on the device"));
        assert_eq!(heads, host_heads(&s1), "token {i}: the device's head leaves differ from the CPU state's");
        hashed += heads.len() as u64;
        for (l, (a, b)) in s1.layers.iter().zip(&s2.layers).enumerate() {
            if let (LayerState::Kda(x), LayerState::Kda(y)) = (a, b) {
                assert!(y.on_device() && !y.conv_on_device(), "token {i}, layer {l}: S stays on the device, the windows came back");
                let w = |k: &kanonic_machine::state::KdaLayerState| -> Vec<(Vec<i32>, i32)> {
                    k.conv().iter().flatten().map(|a| (a.vals.clone(), a.e)).collect()
                };
                assert_eq!(w(x), w(y), "token {i}, layer {l}: the windows brought back differ");
            }
        }
    }
    dev.sync_state(&mut s2);
    assert_eq!(s1.serialize(), s2.serialize(), "the final state differs");
    assert_eq!(format!("{si1:?}"), format!("{si2:?}"), "the Sites differ");
    assert!(hashed > 0, "the premise: the fixture has KDA heads");
    assert_eq!(stats.leaf_hashes.get(), hashed, "every head hashed on the device");
}

/// A state the device does not hold (here a CPU model's, no backend) moves nothing: `None`, and the caller syncs and
/// hashes as before.
#[test]
fn a_state_the_device_does_not_hold_is_left_to_the_caller() {
    let cpu = load_model_rooted();
    let toks = tokens_rooted();
    let (mut s, mut si) = (cpu.new_state(), Sites::new());
    let _ = cpu.step(&mut s, toks[0], &mut si);
    assert!(cpu.commit_device_heads(&mut s).is_none(), "no backend: nothing hashed on a device");
}
