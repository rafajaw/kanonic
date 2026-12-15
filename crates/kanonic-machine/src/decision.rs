//! The decision claim (spec §8.8): a bounded choice over **single-token options**, scored by the machine's own softmax.
//!
//! A decision asks one question with a fixed answer space — `Yes`/`No`, `Buy`/`Sell`, an ordered rubric — and the
//! operator publishes the **probability of each option** in Q0.16, in the request's option order; the **margin** (top
//! minus second, the confidence signal) is DERIVED from that vector and never carried. The arithmetic is the sampler's
//! (§7.2) restricted to the options:
//!
//! - `s_i = mulh_rne(l_i, temp_q12, 8)` — Q9.6 logits to Q5.10, one rounding (the sampler's own line);
//! - `ê_i = L_exp(sat(s_i − max))` through [`softmax_numerators_q510`] (the machine's exp table);
//! - `p_i = divRNE(ê_i · 2^16, Σ ê)` — Q0.16, one exact RNE division each;
//! - `margin = max(p) − second(p)`, ties broken by the option index.
//!
//! `temp_q12 == 0` (the request's greedy convention) is the one-hot limit: the option with the largest logit gets
//! 65536 and the margin is 65536; ties go to the lower option index, as the machine's argmax does.
//!
//! **Exactness.** Everything is integer; the only rounding is the two above. The vector is normalised **over the
//! options**, not over the vocabulary, and that is part of the definition: it is the probability of the chosen option
//! *among the options asked*, which is what a decision layer consumes. It is NOT a calibrated business probability —
//! the machine certifies the model's arithmetic, nothing about the world.

use crate::fx::{div_rne, mulh_rne};
use crate::lut::Luts;
use crate::ops::softmax_numerators_q510;
use crate::sampler::SamplerParams;
use crate::sites::Sites;

/// The most options a decision may carry (a small, typed answer space; the request's bound).
pub const MAX_OPTIONS: usize = 8;
/// The fixed-point scale of the published probabilities and the margin.
pub(crate) const SCORE_Q: u32 = 16;

/// A decision's score: Q0.16 probabilities in the request's option order, and the top-two margin (Q0.16).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecisionScore {
    pub probs_q16: Vec<u32>,
    pub margin_q16: u32,
}

/// Score one decision. Panics on a malformed request (fewer than two or more than [`MAX_OPTIONS`] options, a repeated
/// option, an option outside the vocabulary, or invalid sampler parameters) — those are the caller's admission checks,
/// and a broken call is a defect, not a value.
pub fn score(logits: &[i64], options: &[usize], params: SamplerParams, luts: &Luts, sites: &mut Sites) -> DecisionScore {
    assert!(
        (2..=MAX_OPTIONS).contains(&options.len()),
        "a decision has 2..={MAX_OPTIONS} options (got {})",
        options.len()
    );
    assert!(options.iter().all(|&o| o < logits.len()), "an option names a token outside the vocabulary");
    let mut sorted = options.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert!(sorted.len() == options.len(), "two options name the same token");
    params.validate().expect("sampler parameters were not validated by the caller");

    if params.temp_q12 == 0 {
        // Greedy: the one-hot at the largest logit, ties to the LOWER option index.
        let mut best = 0usize;
        for i in 1..options.len() {
            if logits[options[i]] > logits[options[best]] {
                best = i;
            }
        }
        let mut probs_q16 = vec![0u32; options.len()];
        probs_q16[best] = 65536;
        return DecisionScore { probs_q16, margin_q16: 65536 };
    }

    let s: Vec<i64> = options.iter().map(|&o| mulh_rne(logits[o], params.temp_q12 as i64, 8)).collect();
    let num = softmax_numerators_q510(&s, -10, luts, sites);
    let den: i128 = num.iter().map(|&e| e as i128).sum();
    assert!(den > 0, "the largest option's numerator is L_exp(0) = 65535");
    let probs_q16: Vec<u32> = num
        .iter()
        .map(|&e| u32::try_from(div_rne((e as i128) << SCORE_Q, den, 0)).expect("a Q0.16 probability"))
        .collect();
    let mut order: Vec<usize> = (0..probs_q16.len()).collect();
    order.sort_by(|&a, &b| probs_q16[b].cmp(&probs_q16[a]).then(a.cmp(&b)));
    let margin_q16 = probs_q16[order[0]] - probs_q16[order[1]];
    DecisionScore { probs_q16, margin_q16 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn luts() -> Luts {
        Luts::from_spec()
    }

    fn params(tau_q12: u64) -> SamplerParams {
        SamplerParams::from_request(tau_q12, 65536).expect("valid")
    }

    /// The greedy limit is the one-hot, and the tie goes to the LOWER option index.
    #[test]
    fn greedy_is_one_hot_and_ties_go_to_the_lower_option() {
        let l = luts();
        let logits = [0i64, 5 << 6, 5 << 6, 1 << 6];
        let d = score(&logits, &[1, 2], SamplerParams::GREEDY, &l, &mut Sites::new());
        assert_eq!(d.probs_q16, vec![65536, 0]);
        assert_eq!(d.margin_q16, 65536);
        let d = score(&logits, &[2, 1], SamplerParams::GREEDY, &l, &mut Sites::new());
        assert_eq!(d.probs_q16, vec![65536, 0], "the lower OPTION index wins the tie");
    }

    /// The probabilities are a distribution: positive for a non-greedy score, summing to 65536 ± the roundings, the
    /// larger logit ahead, the margin the top-two difference.
    #[test]
    fn the_score_is_a_distribution_and_the_margin_is_top_minus_second() {
        let l = luts();
        let logits = [0i64, 3 << 6, 1 << 6];
        let d = score(&logits, &[0, 1, 2], params(4096), &l, &mut Sites::new());
        assert_eq!(d.probs_q16.len(), 3);
        assert!(d.probs_q16.iter().all(|&p| p > 0), "every option keeps mass");
        let sum: u32 = d.probs_q16.iter().sum();
        assert!(sum.abs_diff(65536) <= 3, "the three roundings move the sum by at most 3 (got {sum})");
        assert!(d.probs_q16[1] > d.probs_q16[2] && d.probs_q16[2] > d.probs_q16[0], "3 > 1 > 0 in probability");
        let mut p = d.probs_q16.clone();
        p.sort_unstable_by(|a, b| b.cmp(a));
        assert_eq!(d.margin_q16, p[0] - p[1]);
    }

    /// Temperature matters in the right direction: a larger τ (smaller inverse) flattens the distribution.
    #[test]
    fn a_hotter_score_is_flatter() {
        let l = luts();
        let logits = [0i64, 4 << 6];
        let cold = score(&logits, &[0, 1], params(1000), &l, &mut Sites::new());
        let hot = score(&logits, &[0, 1], params(16000), &l, &mut Sites::new());
        assert!(hot.probs_q16[0] > cold.probs_q16[0], "the flatter score gives the lower logit more mass");
    }

    /// The option ORDER is the caller's and is preserved (the request binds it).
    #[test]
    fn the_option_order_is_preserved() {
        let l = luts();
        let logits = [0i64, 2 << 6, 1 << 6];
        let a = score(&logits, &[0, 1, 2], params(4096), &l, &mut Sites::new());
        let b = score(&logits, &[2, 0, 1], params(4096), &l, &mut Sites::new());
        assert_eq!(a.probs_q16[1], b.probs_q16[2]);
        assert_eq!(a.probs_q16[0], b.probs_q16[1]);
    }

    #[test]
    #[should_panic(expected = "two options name the same token")]
    fn a_repeated_option_is_refused() {
        let l = luts();
        let logits = [0i64, 1 << 6];
        let _ = score(&logits, &[0, 0], params(4096), &l, &mut Sites::new());
    }

    #[test]
    #[should_panic(expected = "2..=8 options")]
    fn one_option_is_refused() {
        let l = luts();
        let logits = [0i64, 1 << 6];
        let _ = score(&logits, &[0], params(4096), &l, &mut Sites::new());
    }

    /// `spec/decision_vectors.json`, made by an independent reference (`reference/decision_vectors.py`, its own
    /// arithmetic and the same L_exp blob, written from the rules' text): every case's Q0.16 vector and margin agree,
    /// the greedy limit and the ties included.
    #[test]
    fn decision_vectors_conform() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../spec/decision_vectors.json");
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).expect("spec/decision_vectors.json")).expect("json");
        let l = luts();
        let (mut checked, mut fails) = (0usize, Vec::new());
        for c in v["cases"].as_array().expect("cases") {
            let u = |e: &serde_json::Value| e.as_u64().expect("u64");
            let logits: Vec<i64> = c["logits"].as_array().expect("logits").iter().map(|x| x.as_i64().expect("i64")).collect();
            let options: Vec<usize> = c["options"].as_array().expect("options").iter().map(|x| u(x) as usize).collect();
            let temperature_q12 = u(&c["temperature_q12"]);
            let probs: Vec<u32> = c["probs"].as_array().expect("probs").iter().map(|x| u(x) as u32).collect();
            let margin = u(&c["margin"]) as u32;
            let params = SamplerParams::from_request(temperature_q12, 65_536).expect("the reference's sampler fields are valid");
            let d = score(&logits, &options, params, &l, &mut Sites::new());
            checked += 1;
            if d.probs_q16 != probs {
                fails.push(format!("case {}: {:?} vs the reference's {:?}", u(&c["case"]), d.probs_q16, probs));
            }
            if d.margin_q16 != margin {
                fails.push(format!("case {}: margin {} vs the reference's {}", u(&c["case"]), d.margin_q16, margin));
            }
        }
        assert!(fails.is_empty(), "{} of {checked} cases disagree: {fails:?}", fails.len());
        assert!(checked >= 21, "the premise: every case was read ({checked})");
    }
}
