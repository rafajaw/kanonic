//! A premise of the device's DSA scores, MEASURED before it was ranked: the host cost of the DSA indexer's scores
//! (`ops::dsa_score`, one score per cached position, i128 head sums) at K3.1 Pro's shape (32 index heads of 128) and
//! the contexts the full run needs (128 to 8,192 positions), on THIS box's CPU, single-threaded as `Model::dsa_select`
//! calls it. The inputs sit at their stores' rails' order (q, w: 16-bit mantissas at the AF1 exponent; k: a KF19 norm
//! store, ≤ 32767·2^7), so the i128 path is the one timed. The checksum folds every score, so none is skipped.
//!
//! Opt-in (`--ignored`), no model needed:
//! ```text
//! cargo test --release -p kanonic-machine --test dsa_score_timing -- --ignored --nocapture
//! ```

use std::time::Instant;
use kanonic_machine::ops::dsa_score;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo) as u64) as i64
    }
}

#[test]
#[ignore = "a timing: the DSA scores' host cost at K3.1's shape"]
fn dsa_scores_host_cost_at_k31_shape() {
    let (heads, d) = (32usize, 128usize);
    let mut rng = Lcg(0x6a9b_2001);
    // q, w: floating-base KF19 wide values (|v| ≤ 32767·2^7; dsa_in16 reads them as 16-bit mantissas)
    let q: Vec<i32> = (0..heads * d).map(|_| (rng.range(-32767, 32768) << 7) as i32).collect();
    let w: Vec<i32> = (0..heads).map(|_| (rng.range(-32767, 32768) << 7) as i32).collect();
    let max_n = 8192usize;
    let keys: Vec<Vec<i32>> = (0..max_n).map(|_| (0..d).map(|_| (rng.range(-32767, 32768) << (rng.next() % 8)) as i32).collect()).collect();
    for &n in &[128usize, 512, 2048, 4096, 8192] {
        let mut best = f64::INFINITY;
        let mut sum: i64 = 0;
        for _ in 0..5 {
            let t = Instant::now();
            let s: i64 = keys[..n].iter().map(|k| dsa_score(&q, &w, k, heads, d)).fold(0i64, |a, x| a.wrapping_add(x));
            best = best.min(t.elapsed().as_secs_f64());
            sum = s;
        }
        println!(
            "DSA_SCORES n {n}: best {:.3} ms a layer-token (single thread), x24 DSA layers = {:.1} ms a token; checksum {sum}",
            best * 1e3,
            best * 1e3 * 24.0
        );
    }
}
