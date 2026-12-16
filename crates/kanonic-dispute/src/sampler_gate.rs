//! The spec §7 sampler, checked on a model's real logits.
//!
//! `kanonic_machine::sampler` carries its own unit tests; these add the checks that need the engine's model: the RFC
//! 8439 anchor, the greedy arm's equality with `argmax` on the model, and the draw's invariants on real
//! logits.

#[cfg(test)]
mod tests {
    use crate::honest::load_model_rooted;
    use kanonic_machine::lut::Luts;
    use kanonic_machine::model::argmax;
    use kanonic_machine::sampler::{chacha20_block, sample, sorted_order, SamplerParams};
    use kanonic_machine::sites::Sites;

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// Pinned from OpenSSL 3.0.13, an implementation this workspace shares no code with, and equal to RFC 8439
    /// §2.3.2's own
    /// listing for counter 1:
    /// `head -c 64 /dev/zero | openssl enc -chacha20 -K 000102…1f -iv 01000000000000090000004a00000000`.
    #[test]
    fn the_block_function_is_rfc_8439_by_an_independent_implementation() {
        let key: [u8; 32] = core::array::from_fn(|i| i as u8);
        let nonce: [u8; 12] = [0, 0, 0, 9, 0, 0, 0, 0x4a, 0, 0, 0, 0];
        assert_eq!(
            hex(&chacha20_block(&key, &nonce, 1)),
            "10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4e\
             d2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e"
        );
        assert_eq!(
            hex(&chacha20_block(&key, &nonce, 0)),
            "8adc91fd9ff4f0f51b0fad50ff15d637e40efda206cc52c783a74200503c1582\
             cd9833367d0a54d57d3c9e998f490ee69ca34c1ff9e939a75584c52d690a35d4"
        );
    }

    /// The greedy arm equals `argmax`, and the draw's invariants hold on the fixture's real logits. Twelve
    /// teacher-forced positions; at each: greedy == `argmax`; at τ = 1,
    /// p = 0.9 the kept prefix is minimal, `r < D'`, and the token is inside
    /// the kept prefix of the pinned order. Prints how many draws left the
    /// argmax, measured here as well as in the demo.
    #[test]
    fn greedy_is_argmax_and_the_draw_holds_its_invariants_on_the_real_model() {
        let model = load_model_rooted();
        let luts = Luts::from_spec();
        let toks = crate::honest::tokens_rooted();
        let params = SamplerParams::from_f64(1.0, 0.9).unwrap();
        let sigma = [0x5au8; 32];
        let mut state = model.new_state();
        let mut sites = Sites::new();
        let mut non_greedy = 0;
        for (i, &tok) in toks[..12].iter().enumerate() {
            let logits = model.step(&mut state, tok, &mut sites);
            let g = sample(&logits, &SamplerParams::GREEDY, &sigma, i as u64, &luts, &mut sites).expect("greedy reads no counter");
            assert!(g.greedy);
            assert_eq!(g.token, argmax(&logits), "greedy must be the normative argmax at {i}");
            assert_ne!(g.runner_up, g.token);

            let d = sample(&logits, &params, &sigma, i as u64, &luts, &mut sites).expect("a gate pass is below 2^32");
            assert!(!d.greedy);
            assert!(d.kept >= 1 && d.kept <= logits.len());
            assert!(d.d_kept >= d.theta, "the kept sum reaches θ");
            assert!(d.r < d.d_kept, "r is below the kept sum");
            assert!(d.d_kept <= d.d);
            // Minimality and membership, recomputed from the same ê the
            // machine's own function produces.
            let scaled: Vec<i64> = logits.iter().map(|&l| kanonic_machine::fx::mulh_rne(l, 4096, 8)).collect();
            let ehat = kanonic_machine::ops::softmax_numerators_q510(&scaled, -10, &luts, &mut sites);
            let order = sorted_order(&ehat);
            let prefix_sum: u64 = order[..d.kept].iter().map(|&j| ehat[j] as u64).sum();
            assert_eq!(prefix_sum, d.d_kept);
            if d.kept > 1 {
                let shorter: u64 = order[..d.kept - 1].iter().map(|&j| ehat[j] as u64).sum();
                assert!(shorter < d.theta, "the kept prefix is minimal");
            }
            assert!(order[..d.kept].contains(&d.token), "the token is in the kept prefix");
            assert_eq!(d.argmax, argmax(&logits));
            if d.token != d.argmax {
                non_greedy += 1;
            }
            // Another counter, same logits: a different block, hence
            // (almost surely) a different u — the property s2 removes.
            let d2 = sample(&logits, &params, &sigma, i as u64 + 1000, &luts, &mut sites).expect("a gate pass is below 2^32");
            assert_ne!(d2.u, d.u, "the counter must change the draw");
        }
        println!("P5 (unit twin): {non_greedy}/12 draws at τ=1, p=0.9 left the argmax");
    }
}
