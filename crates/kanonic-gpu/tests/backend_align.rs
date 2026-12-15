//! A gap, closed: the experts' alignment Sites
//! reach the run's Sites through the chain (the device's words → `experts_finish`), INCLUDING `align_clamp_hits`, which no
//! fixture or real-layer data had reached (every spread there is ≤ 13). Crafted experts make it reachable: w1 / w3 are
//! rows of two 32-blocks whose latent blocks' scale exponents differ by 30, so a row with both blocks nonzero aligns one
//! block more than Δmax = 24 below its top; w2 rows are ONE block, so they add no spread. The expected counts are the
//! machine's own `ops::mxfp4_row_dot` over w1 and w3.
use std::rc::Rc;

use kanonic_gpu::backend::{GpuBackend, HostDevice};
use kanonic_load::weights::Mxfp4Tensor;
use kanonic_machine::model::MatmulBackend;
use kanonic_machine::ops::{mxfp4_row_dot, Mxfp8Vec, MXFP4_DMAX};
use kanonic_machine::sites::Sites;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// A packed MXFP4 tensor of `rows` × `cols` with random codes and the given per-block scale exponent.
fn packed(rng: &mut Lcg, rows: usize, cols: usize, se: i16) -> Mxfp4Tensor {
    let bytes: Vec<u8> = (0..rows * cols / 2).map(|_| rng.next() as u8).collect();
    Mxfp4Tensor::from_packed(vec![rows, cols], rows, cols, bytes, vec![se; rows * cols / 32])
}

#[test]
fn clamp_hits_reach_the_sites() {
    let model = kanonic_dispute::honest::load_model_rooted();
    let mut rng = Lcg(0x6a9c_a3d);
    let (n, lat, e) = (32usize, 64usize, 2usize);
    // The latent: two 32-blocks, exponents 0 and 30 (a 30-grid spread between them), nonzero mantissas.
    let lat8 = Mxfp8Vec {
        ahat: (0..lat).map(|i| ((rng.next() % 2001) as i32 - 1000) * if i % 7 == 0 { 1 } else { 37 }).collect(),
        scale_exps: vec![0, 30],
    };
    let mut tensors: Vec<(String, Rc<Mxfp4Tensor>)> = Vec::new();
    let mut names13 = Vec::new();
    let mut names2 = Vec::new();
    for k in 0..e {
        for (w, rows, cols) in [("w1", n, lat), ("w3", n, lat), ("w2", lat, n)] {
            let name = format!("experts.{k}.{w}.weight");
            tensors.push((name.clone(), Rc::new(packed(&mut rng, rows, cols, 0))));
            if w == "w2" {
                names2.push(name);
            }
        }
        names13.push((format!("experts.{k}.w1.weight"), format!("experts.{k}.w3.weight")));
    }
    let find = |name: &str| tensors.iter().find(|(n2, _)| n2 == name).map(|(_, t)| t.clone()).unwrap();
    // The machine's own alignment Sites over w1 and w3 (w2's one-block rows add none).
    let mut want = Sites::new();
    for (a, c) in &names13 {
        for t in [find(a), find(c)] {
            for r in 0..t.rows {
                mxfp4_row_dot(&t, &lat8, r, MXFP4_DMAX, &mut want);
            }
        }
    }
    assert!(want.align_clamp_hits > 0, "the crafted experts must reach a spread past Δmax (they give {})", want.max_align_spread);
    let b = GpuBackend::new(HostDevice::default());
    let w13: Vec<(&str, &str)> = names13.iter().map(|(a, c)| (a.as_str(), c.as_str())).collect();
    let w2: Vec<&str> = names2.iter().map(|s| s.as_str()).collect();
    let (_, got) = b.moe_experts(&w13, &w2, &lat8, &model.luts, &|name: &str| find(name)).expect("the experts' chain takes the crafted experts");
    assert_eq!(got.align_clamp_hits, want.align_clamp_hits, "the clamp hits reach the Sites through the chain");
    assert_eq!(got.max_align_spread, want.max_align_spread, "the largest spread reaches the Sites through the chain");
    eprintln!("alignment hits: {} clamp hits, spread {}, through the experts' chain (K3PDA on the host device)", got.align_clamp_hits, got.max_align_spread);
}
