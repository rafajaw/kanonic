//! The KDA state's residency on the backend, on the HOST device
//! (the machine's own `ops::kda_head_step` on the device's buffers), from a NONZERO starting state. The stream tool
//! always starts a stream from a zero state, so a skipped first upload is invisible there; this test is the check that
//! sees it. Three tokens: the state uploaded once, updated in place on the device, and brought back by the sync, each
//! compared with the machine's step run head by head on a reference copy.

use kanonic_gpu::backend::{GpuBackend, HostDevice};
use kanonic_machine::model::MatmulBackend;
use kanonic_machine::ops::kda_head_step;
use kanonic_machine::state::KdaLayerState;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> i64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as i64
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.next().rem_euclid(hi - lo + 1)
    }
}

#[test]
fn a_nonzero_state_is_uploaded_kept_and_brought_back() {
    let (heads, dk) = (3usize, 16usize);
    let dv = dk;
    let mut rng = Lcg(0x6535_6233_2611_2204);
    let mut state = KdaLayerState::new(heads, dk);
    for x in state.s_mut().iter_mut() {
        *x = rng.range(-(1 << 27), 1 << 27) as i32;
    }
    assert!(state.s().iter().any(|&x| x != 0), "the starting state must be nonzero");
    let mut reference = state.s().to_vec();
    let b = GpuBackend::new(HostDevice::default());
    for token in 0..3 {
        let alpha: Vec<u16> = (0..heads * dk).map(|_| rng.range(0, 65535) as u16).collect();
        let beta: Vec<u16> = (0..heads).map(|_| rng.range(0, 32768) as u16).collect();
        let k: Vec<i16> = (0..heads * dk).map(|_| rng.range(-32768, 32767) as i16).collect();
        let q: Vec<i16> = (0..heads * dk).map(|_| rng.range(-32768, 32767) as i16).collect();
        let v: Vec<i32> = (0..heads * dv).map(|_| rng.range(-32768, 32767) as i32).collect();
        let (o, amax, sat) = b.kda_heads(7, &mut state, &alpha, &beta, &k, &q, &v).expect("the host device serves the heads");
        assert!(state.on_device(), "token {token}: the state must be marked as held by the device");
        let (mut want_o, mut want_amax, mut want_sat) = (Vec::new(), 0i64, 0u64);
        for h in 0..heads {
            let (oh, a) = kda_head_step(
                &mut reference[h * dk * dv..(h + 1) * dk * dv],
                dk,
                dv,
                &alpha[h * dk..(h + 1) * dk],
                beta[h],
                &k[h * dk..(h + 1) * dk],
                &q[h * dk..(h + 1) * dk],
                &v[h * dv..(h + 1) * dv],
                &mut |_: &mut [i32]| {},
                &mut |_: &mut [i64]| {},
                &mut want_sat,
            );
            want_o.extend(oh);
            want_amax = want_amax.max(a);
        }
        assert_eq!(o, want_o, "token {token}: o");
        assert_eq!((amax, sat), (want_amax, want_sat), "token {token}: the amax and the saturations");
    }
    b.sync_kda_state(7, &mut state);
    assert!(!state.on_device(), "the sync must bring the state back");
    assert_eq!(state.s(), &reference[..], "the state brought back must be the machine's");
}
