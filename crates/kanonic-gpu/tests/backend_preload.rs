//! The preload's bookkeeping on the HOST device. Expert tensors preloaded under their names are uploaded once, and a
//! later MoE middle over them fetches no host tensor, uploads no tensor again, and gives what a backend that was not
//! preloaded gives (the middle's values against the CPU are the layer tests': `backend_chunk`, the suite's LAYERS).
//! (A real layer's preload is 2,688 tensors, about 16.7 GB: a real GPU checks that; a small host's RAM cannot hold it
//! on the host device.)

use std::cell::Cell;
use std::rc::Rc;

use kanonic_gpu::backend::{GpuBackend, HostDevice};
use kanonic_load::weights::Mxfp4Tensor;
use kanonic_machine::lut::Luts;
use kanonic_machine::model::MatmulBackend;
use kanonic_machine::ops::Mxfp8Vec;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> i64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as i64
    }
}

fn get_tensor(rng: &mut Lcg, rows: usize, cols: usize) -> Rc<Mxfp4Tensor> {
    let codes = [0i8, 1, -1, 2, -2, 3, -3, 4, -4, 6, -6, 8, -8, 12, -12];
    let doubled: Vec<i8> = (0..rows * cols).map(|_| codes[(rng.next() % 15) as usize]).collect();
    let se: Vec<i16> = (0..rows * cols / 32).map(|_| (rng.next() % 5) as i16 - 6).collect();
    Rc::new(Mxfp4Tensor::from_doubled(vec![rows, cols], rows, cols, doubled, se))
}

#[test]
fn preloaded_experts_are_uploaded_once_and_used() {
    // Two experts: w1 and w3 (n x lat), w2 (lat x n).
    let (lat, n) = (96usize, 64usize);
    let mut rng = Lcg(0x6535_6430_2611_2205);
    let mut ws: Vec<(String, Rc<Mxfp4Tensor>)> = Vec::new();
    for e in 0..2 {
        for (m, r, c) in [("w1", n, lat), ("w3", n, lat), ("w2", lat, n)] {
            ws.push((format!("model.layers.1.block_sparse_moe.experts.{e}.{m}.weight"), get_tensor(&mut rng, r, c)));
        }
    }
    let lat8 = Mxfp8Vec {
        ahat: (0..lat).map(|_| (rng.next() % 200_001) as i32 - 100_000).collect(),
        scale_exps: (0..lat / 32).map(|_| (rng.next() % 3) as i16 - 12).collect(),
    };
    let luts = Luts::from_spec();
    let w13: Vec<(&str, &str)> = (0..2).map(|e| (ws[3 * e].0.as_str(), ws[3 * e + 1].0.as_str())).collect();
    let w2: Vec<&str> = (0..2).map(|e| ws[3 * e + 2].0.as_str()).collect();
    let fetched = Cell::new(0u32);
    let fetch = |name: &str| {
        fetched.set(fetched.get() + 1);
        ws.iter().find(|(n, _)| n == name).expect("a tensor of this test").1.clone()
    };

    // The preloaded backend: every tensor resident once, then the middle fetches and uploads nothing.
    let b = GpuBackend::new(HostDevice::default());
    let st = b.stats();
    for (name, w) in &ws {
        b.preload_mxfp4(name, w);
    }
    let after_preload = (st.tensors_uploaded.get(), st.bytes_uploaded.get());
    assert_eq!(after_preload.0, ws.len() as u64, "every preloaded tensor is resident once");
    let (got, got_sites) = b.moe_experts(&w13, &w2, &lat8, &luts, &fetch).expect("the middle is served");
    assert_eq!(fetched.get(), 0, "the middle asked the host for no preloaded tensor");
    assert_eq!(st.tensors_uploaded.get(), after_preload.0, "a preloaded tensor is not uploaded again");

    // A backend that was not preloaded fetches each tensor once, uploads it, and gives the same outputs and Sites.
    let fresh = GpuBackend::new(HostDevice::default());
    let fst = fresh.stats();
    let (want, want_sites) = fresh.moe_experts(&w13, &w2, &lat8, &luts, &fetch).expect("the middle is served");
    assert_eq!(fetched.get(), ws.len() as u32, "the fresh backend fetched each tensor once (the premise: the closure counts)");
    // Each tensor once and the middle's tables once, on both: the preload moved the tensors' uploads, it added none.
    assert_eq!((st.tensors_uploaded.get(), st.bytes_uploaded.get()), (fst.tensors_uploaded.get(), fst.bytes_uploaded.get()), "the preloaded backend uploaded what the fresh one did");
    assert_eq!(got.len(), 2, "one output a selected expert");
    for (g, w) in got.iter().zip(&want) {
        assert_eq!((&g.vals, g.e), (&w.vals, w.e), "the preloaded middle's output is the fresh one's");
    }
    assert!(got.iter().any(|a| a.vals.iter().any(|&v| v != 0)), "the premise: the outputs are not all zero");
    assert_eq!(format!("{got_sites:?}"), format!("{want_sites:?}"), "the preloaded middle's Sites are the fresh one's");
}
