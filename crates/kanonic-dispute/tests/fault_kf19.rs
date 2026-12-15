//! The stale-state-read fault in KF19 terms, through the PRODUCTION path.
//!
//! The fixture model steps a few tokens; one MLA cache entry is then set to a WIDE canonical KF19 value (|v| > 32,767:
//! any canonical state is a valid input), the fault is seeded on exactly that entry, and the model steps once more.
//! The fault must LAND (`fault_effect`), move the value to `kf19_perturb(v, delta)` (its mantissa at its own exponent),
//! and leave the state serializable (`State::serialize` refuses a non-canonical KF19 value). A fault of
//! `sat16(v + delta)` would CLAMP the wide value to 32,767 (160,000 -> 32,767): a different fault from its name, and
//! this test fails on it.

use kanonic_load::config::LayerKind;
use kanonic_machine::model::StateReadFault;
use kanonic_machine::ops::{kf19_is_canonical, kf19_perturb, kf19_split};
use kanonic_machine::sites::Sites;
use kanonic_machine::state::LayerState;

#[test]
fn a_stale_read_of_a_wide_cache_value_moves_its_mantissa_and_stays_canonical() {
    let model = kanonic_dispute::honest::load_model_rooted();
    let mla = (0..model.cfg.num_hidden_layers)
        .find(|&l| model.cfg.layer_kind(l) == LayerKind::Mla)
        .expect("the fixture has an MLA layer");
    let mut st = model.new_state();
    for t in [1usize, 2, 3] {
        model.step(&mut st, t, &mut Sites::new());
    }
    let (pos, index) = (1usize, 5usize);
    let wide = 20000i32 << 3; // canonical: a 15-bit mantissa at exponent 3
    assert!(kf19_is_canonical(wide) && wide > 32767, "the planted value is canonical and wide");
    match &mut st.layers[mla] {
        LayerState::Mla(ms) => ms.c_kv[pos][index] = wide,
        _ => unreachable!(),
    }
    // The control: the same entry left wide through an honest step stays canonical (the planted state is valid).
    let mut honest = st.clone();
    model.step(&mut honest, 4, &mut Sites::new());
    let _ = honest.serialize();

    let delta = 64;
    *model.state_read_fault.borrow_mut() = Some(StateReadFault { layer: mla, proj: 0, pos, index, delta });
    model.reset_fault_effect();
    model.step(&mut st, 4, &mut Sites::new());
    *model.state_read_fault.borrow_mut() = None;
    let got = match &st.layers[mla] {
        LayerState::Mla(ms) => ms.c_kv[pos][index],
        _ => unreachable!(),
    };
    let fe = model.fault_effect();
    println!("planted {wide} = {:?}; faulted {got} = {:?}; effect {fe:?}", kf19_split(wide), kf19_split(got));
    assert!(fe.changed >= 1, "the fault did not land: {fe:?}");
    assert_eq!(got, kf19_perturb(wide, delta), "the value moved by delta at its own exponent ((20000 + 64)·2^3)");
    assert_eq!(got, (20000 + 64) << 3);
    assert!(kf19_is_canonical(got), "the faulted value {got} is not canonical KF19");
    let _ = st.serialize(); // panics on a non-canonical value

    // The same fault on a NARROW value is sat16(v + delta): the narrow seeds are unchanged.
    let narrow = 1234i32;
    match &mut st.layers[mla] {
        LayerState::Mla(ms) => ms.c_kv[pos][index] = narrow,
        _ => unreachable!(),
    }
    *model.state_read_fault.borrow_mut() = Some(StateReadFault { layer: mla, proj: 0, pos, index, delta });
    model.step(&mut st, 5, &mut Sites::new());
    *model.state_read_fault.borrow_mut() = None;
    match &st.layers[mla] {
        LayerState::Mla(ms) => assert_eq!(ms.c_kv[pos][index], narrow + delta as i32, "x = 0: v + delta, as before"),
        _ => unreachable!(),
    }
}
