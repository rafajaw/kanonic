//! Saturation and alignment site counters, and the amax survey (spec §10).
//!
//! Spec §10 splits saturating sites into ALLOWED ones (part of the function: table domain clamps, the Δmax alignment)
//! and FORBIDDEN ones (must stay zero on honest data: AF1 stores, the KDA state store, the MLA cache store, every
//! fixed grid, the E4M3 clamp). A forbidden site firing means the format is wrong for the model, a spec revision, not
//! a warning. The counters are asserted silent *through this struct*, not by panics, so a full run always completes
//! and reports.
//!
//! The struct also carries the ⟨calib⟩ amax survey: for every pinned static
//! grid, the maximum absolute *real* value observed (diagnostic f64; the
//! survey is reporting, not part of the normative integer path).

use std::collections::BTreeMap;

#[derive(Clone, Debug, Default)]
pub struct Sites {
    // ---- forbidden sites (spec §10: must be zero on real data) ----
    /// Site §10.2: sat16 fired on an AF1 store (after RNE).
    pub af1_store_sat: u64,
    /// Site §10.4: sat32 fired on the KDA state store (Q15.16).
    pub kda_state_sat: u64,
    /// Site §10.5: sat16 fired on an MLA cache-grid store (c_kv / k_rot
    /// Q2.13, derived k_pass Q2.13, derived v Q3.12).
    pub mla_cache_sat: u64,
    /// Schedule ⟨calib⟩ fixed-grid stores outside §10's numbered list:
    /// Q6.9 LUT-input requantizations, KDA v Q3.12, RMSNorm Q2.13 outputs.
    /// Same must-not-fire status (a firing is a ⟨calib⟩ grid revision).
    ///
    /// **This is a TOTAL over several call sites and cannot say which one
    /// fired** — `af1_to_q69`, `rmsnorm_fixed` and `conv4_silu` all add to it.
    /// A count of 132 with `kda_v_q312` sitting exactly at its rail reads as
    /// "132 KDA v clips"; the RMSNorm sites record a PRE-clamp amax, which can
    /// rule them out, but a site with no observer cannot be ruled out. The
    /// rule: *pin per execution path, not per binary.* So
    /// every contributor also counts into `fixed_grid_by_site`, and the
    /// total is kept only because `forbidden_silent()` and the committed
    /// ratchets read it.
    pub fixed_grid_sat: u64,
    /// Per-call-site breakdown of `fixed_grid_sat`. Keys are stable site
    /// labels, and a site with zero events is absent rather than zero — the
    /// survey asserts on the ratio table, not on this.
    pub fixed_grid_by_site: BTreeMap<String, u64>,
    /// AttnRes prefix-sum P store (i32, grid 2^-12, schedule ⟨calib⟩).
    pub p_grid_sat: u64,
    /// The E4M3 ±448 clamp at the expert input. FORBIDDEN: under the ceil scale rule (spec §4.3) no element can
    /// exceed 448, so any hit is a machine bug.
    pub e4m3_clamp: u64,

    // ---- allowed sites (spec §10: semantics, may fire) ----
    /// Site §10.6: LUT input-domain clamps that actually clamped.
    pub lut_domain_clamp: u64,
    /// L2-norm Q0.15 rounding overflow 32768 -> 32767 (schedule: saturating,
    /// deterministic — part of the op definition).
    pub l2norm_round_sat: u64,

    // ---- the expert matmul's alignment telemetry (spec §4.4) ----
    /// Max observed cross-block exponent spread E - (s_w + s_a) over nonzero
    /// blocks (the alignment clamps at Δmax = 24).
    pub max_align_spread: u32,
    /// Number of block contributions whose spread exceeded Δmax = 24 (their
    /// entire block sum rounded to ≤ 1 accumulator ulp). An allowed site (spec §10).
    pub align_clamp_hits: u64,
    /// Entries RNE'd at the MoE aggregation's alignment clamp (g_floor = max(g_min, g_top − 24); spec §6.6). Normative,
    /// expected silent on real data — STANDING assert-and-count so a future
    /// checkpoint/context regime that reaches the clamp is noticed
    /// immediately, not through a divergence hunt.
    pub agg_align_clamp: u64,
    /// The norm-input rule (spec §6.2): norm inputs regridded UP to the floor −28 (`ops::norm_input`, `rmsnorm`).
    /// Allowed: a QUIET input, exact to within one output step. NOT expected silent: real K3.1 text reaches it (at
    /// layers 12 and 48). The name is kept for continuity of the stats JSON.
    pub rms_eps_floor: u64,

    // ---- routed-aggregate telemetry (spec §6.6) ----
    // Reporting only: nothing in the integer path reads either map. They record, on real data, the exponent spread
    // across the routed experts and the width of the pre-store accumulator that spread drives.
    /// Per routed-aggregate call (one per token per MoE layer whose routed
    /// contribution is not all zero): D = g_top − g_min over the NONZERO expert
    /// outputs, the quantity the aggregation clamp compares with `AGG_ALIGN_DMAX`.
    /// Key D -> number of calls.
    pub agg_spread_hist: BTreeMap<u32, u64>,
    /// The same calls: the bit length of max_j |acc_j|, the i128 accumulator
    /// on grid g_floor − 15 BEFORE `af1_store`. An all-zero accumulator is key 0. Key bits -> number of calls.
    pub agg_acc_bits_hist: BTreeMap<u32, u64>,

    /// Per norm SITE label, the max bit length of the RMS core's isqrt argument `v = divRNE(Σx̂², D, 20) + ε̂` (spec
    /// §11 bounds it below 2^59.42 at the floor grid). Real-data runs report the headroom instead of leaving the
    /// premise in a comment.
    pub norm_isqrt_bits: BTreeMap<String, u32>,

    // ---- ⟨calib⟩ amax survey ----
    /// site label -> max |value| in real (dequantized) units.
    pub amax: BTreeMap<String, f64>,
}

impl Sites {
    pub fn new() -> Sites {
        Sites::default()
    }

    /// Fold another `Sites` into this one: the counters and the histograms are SUMMED, and `max_align_spread`,
    /// `norm_isqrt_bits` and `amax` are MAXED. Both are order-independent, so a row-parallel loop that counts in
    /// per-chunk `Sites` ends with exactly the counts the sequential loop had. A
    /// key present in `other` is inserted even at 0, as the sequential `entry().or_insert(0)` would.
    ///
    /// **The destructure is exhaustive on purpose.** A field added to `Sites` later is a compile error here. It is
    /// never a counter the threaded path silently drops, which is the fail-open seed SP5-b exercises.
    pub fn merge(&mut self, other: Sites) {
        let Sites {
            af1_store_sat,
            kda_state_sat,
            mla_cache_sat,
            fixed_grid_sat,
            fixed_grid_by_site,
            p_grid_sat,
            e4m3_clamp,
            lut_domain_clamp,
            l2norm_round_sat,
            max_align_spread,
            align_clamp_hits,
            agg_align_clamp,
            rms_eps_floor,
            agg_spread_hist,
            agg_acc_bits_hist,
            norm_isqrt_bits,
            amax,
        } = other;
        self.af1_store_sat += af1_store_sat;
        self.kda_state_sat += kda_state_sat;
        self.mla_cache_sat += mla_cache_sat;
        self.fixed_grid_sat += fixed_grid_sat;
        for (k, v) in fixed_grid_by_site {
            *self.fixed_grid_by_site.entry(k).or_insert(0) += v;
        }
        self.p_grid_sat += p_grid_sat;
        self.e4m3_clamp += e4m3_clamp;
        self.lut_domain_clamp += lut_domain_clamp;
        self.l2norm_round_sat += l2norm_round_sat;
        self.max_align_spread = self.max_align_spread.max(max_align_spread);
        self.align_clamp_hits += align_clamp_hits;
        self.agg_align_clamp += agg_align_clamp;
        self.rms_eps_floor += rms_eps_floor;
        for (k, v) in agg_spread_hist {
            *self.agg_spread_hist.entry(k).or_insert(0) += v;
        }
        for (k, v) in agg_acc_bits_hist {
            *self.agg_acc_bits_hist.entry(k).or_insert(0) += v;
        }
        for (k, v) in norm_isqrt_bits {
            let e = self.norm_isqrt_bits.entry(k).or_insert(0);
            *e = (*e).max(v);
        }
        for (k, v) in amax {
            let e = self.amax.entry(k).or_insert(0.0);
            if v > *e {
                *e = v;
            }
        }
    }

    /// Record a magnitude observation for a ⟨calib⟩ site. `mag` is the real
    /// value |int| * 2^grid, computed in f64 for reporting only.
    pub fn observe_amax(&mut self, site: &str, mag: f64) {
        // A site already seen is updated in place: no key allocated (a hot path in an MLA pass). A
        // new one starts at 0.0 and takes `mag` when it is larger, as the entry API did.
        if let Some(entry) = self.amax.get_mut(site) {
            if mag > *entry {
                *entry = mag;
            }
            return;
        }
        self.amax.insert(site.to_string(), if mag > 0.0 { mag } else { 0.0 });
    }

    /// Convenience: observe from an integer magnitude on a power-of-two grid.
    pub fn observe_amax_int(&mut self, site: &str, int_mag: i64, grid: i32) {
        self.observe_amax(site, (int_mag.unsigned_abs() as f64) * (grid as f64).exp2());
    }

    /// Record one routed-aggregate call: its expert-exponent spread `d` and
    /// its pre-store accumulator `acc` (§4.3). Reporting only.
    pub fn observe_agg(&mut self, d: u32, acc: &[i128]) {
        *self.agg_spread_hist.entry(d).or_insert(0) += 1;
        let peak = acc.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
        let bits = u128::BITS - peak.leading_zeros();
        *self.agg_acc_bits_hist.entry(bits).or_insert(0) += 1;
    }

    /// Record one norm call's isqrt argument `v` under its site label (max bit length kept).
    pub fn observe_norm_isqrt(&mut self, site: &str, v: u128) {
        let bits = u128::BITS - v.leading_zeros();
        let e = self.norm_isqrt_bits.entry(site.to_string()).or_insert(0);
        if bits > *e {
            *e = bits;
        }
    }

    /// Add `n` fixed-grid saturations attributed to `site`, keeping the total
    /// and the breakdown in step. Every `fixed_grid_sat` increment goes through
    /// here so the two cannot drift apart.
    pub fn add_fixed_grid_sat(&mut self, site: &str, n: u64) {
        self.fixed_grid_sat += n;
        if n > 0 {
            *self.fixed_grid_by_site.entry(site.to_string()).or_insert(0) += n;
        }
    }

    /// Headroom ratio per site that has BOTH a pre-clamp observation and a
    /// declared rail: `rail / peak`. Below 1.0 the site is clipping; the
    /// survey's erosion threshold reads this, not the event counters, because
    /// a margin can decay from 1.60 to 1.40 without a single event firing
    /// (the MLA c_kv cache once did exactly that).
    pub fn headroom(&self, preclamp_site: &str, rail: f64) -> Option<f64> {
        let peak = *self.amax.get(preclamp_site)?;
        if peak <= 0.0 {
            return None;
        }
        Some(rail / peak)
    }

    /// True iff every forbidden site is silent (spec §10).
    pub fn forbidden_silent(&self) -> bool {
        self.af1_store_sat == 0
            && self.kda_state_sat == 0
            && self.mla_cache_sat == 0
            && self.fixed_grid_sat == 0
            && self.p_grid_sat == 0
            && self.e4m3_clamp == 0
    }

    /// JSON report (serde_json Value) for the run dump.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "forbidden": {
                "af1_store_sat": self.af1_store_sat,
                "kda_state_sat": self.kda_state_sat,
                "mla_cache_sat": self.mla_cache_sat,
                "fixed_grid_sat": self.fixed_grid_sat,
                "fixed_grid_by_site": self.fixed_grid_by_site.iter()
                    .map(|(k, v)| (k.clone(), serde_json::json!(v)))
                    .collect::<serde_json::Map<_, _>>(),
                "p_grid_sat": self.p_grid_sat,
                "e4m3_clamp": self.e4m3_clamp,
                "all_silent": self.forbidden_silent(),
            },
            "allowed": {
                "lut_domain_clamp": self.lut_domain_clamp,
                "l2norm_round_sat": self.l2norm_round_sat,
                "align_clamp_hits": self.align_clamp_hits,
                "agg_align_clamp": self.agg_align_clamp,
                "rms_eps_floor": self.rms_eps_floor,
            },
            "max_align_spread": self.max_align_spread,
            "agg_telemetry": {
                "spread_hist": self.agg_spread_hist.iter()
                    .map(|(k, v)| (k.to_string(), serde_json::json!(v)))
                    .collect::<serde_json::Map<_, _>>(),
                "acc_bits_hist": self.agg_acc_bits_hist.iter()
                    .map(|(k, v)| (k.to_string(), serde_json::json!(v)))
                    .collect::<serde_json::Map<_, _>>(),
            },
            "norm_telemetry": {
                "isqrt_bits": self.norm_isqrt_bits.iter()
                    .map(|(k, v)| (k.clone(), serde_json::json!(v)))
                    .collect::<serde_json::Map<_, _>>(),
            },
            "amax_survey": self.amax.iter().map(|(k, v)| (k.clone(), serde_json::json!(v)))
                .collect::<serde_json::Map<_, _>>(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The aggregate's bit-length key around one power of two: 2^55 − 1 must
    /// land at or below 55 and ±2^55 above it; the expected keys are written by
    /// hand from the bit lengths, not from the code.
    #[test]
    fn agg_acc_bits_key_brackets_a_power_of_two() {
        let mut s = Sites::new();
        s.observe_agg(0, &[(1i128 << 55) - 1, 3]);
        s.observe_agg(0, &[-(1i128 << 55)]);
        s.observe_agg(0, &[7, 1i128 << 55, -2]);
        s.observe_agg(0, &[0, 0]);
        let want: BTreeMap<u32, u64> = [(0, 1), (55, 1), (56, 2)].into_iter().collect();
        assert_eq!(s.agg_acc_bits_hist, want);
        // The band above 55 bits, summed.
        let refused: u64 = s.agg_acc_bits_hist.range(56..).map(|(_, n)| n).sum();
        assert_eq!(refused, 2);
    }

    /// The isqrt key at the RMS core's bound (spec §11: the argument stays below 2^60), so 2^60 − 1 must land at 60
    /// and 2^60 at 61; the keys are written from the bound.
    #[test]
    fn norm_isqrt_bits_key_brackets_the_isqrt_bound() {
        let mut s = Sites::new();
        s.observe_norm_isqrt("rms_out_moe_latent", (1u128 << 60) - 1);
        assert_eq!(s.norm_isqrt_bits["rms_out_moe_latent"], 60);
        s.observe_norm_isqrt("rms_out_moe_latent", 1u128 << 60);
        assert_eq!(s.norm_isqrt_bits["rms_out_moe_latent"], 61, "2^60 must land past the contract");
        s.observe_norm_isqrt("rms_out_moe_latent", 5);
        assert_eq!(s.norm_isqrt_bits["rms_out_moe_latent"], 61, "the max is kept");
        assert_eq!(s.to_json()["norm_telemetry"]["isqrt_bits"]["rms_out_moe_latent"], 61);
    }

    /// D is counted per call, keyed by value; the JSON carries both maps.
    #[test]
    fn agg_spread_hist_counts_per_call_and_reaches_json() {
        let mut s = Sites::new();
        for d in [0u32, 18, 18, 24, 30] {
            s.observe_agg(d, &[1]);
        }
        let want: BTreeMap<u32, u64> = [(0, 1), (18, 2), (24, 1), (30, 1)].into_iter().collect();
        assert_eq!(s.agg_spread_hist, want);
        let j = s.to_json();
        assert_eq!(j["agg_telemetry"]["spread_hist"]["18"], 2);
        assert_eq!(j["agg_telemetry"]["acc_bits_hist"]["1"], 5);
    }
}
