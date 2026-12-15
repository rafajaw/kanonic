//! Spec §1: the config values K3-Q fixes are refused when a config names another value
//! (`kanonic_machine::model::check_fixed_config`, called first by `Model::new`).
//!
//! The accepted side is anchored to two configs: the fixture's own, and K3.1 Pro's values as its published
//! `config.json` states them (revision `d9e99b0`; the opt-in test below reads the file itself). Each refusal is
//! checked by the field name in its message, so a refusal for the wrong reason does not pass.

use serde_json::{json, Value};
use kanonic_load::config::K3Config;
use kanonic_machine::model::check_fixed_config;

fn check(c: &Value) -> Result<(), String> {
    check_fixed_config(&K3Config::from_json(c).expect("the config parses"))
}

/// The fixture's config with one `text_config` field set (`Value::Null` removes it).
fn with(field: &str, v: Value) -> Value {
    let mut c = kanonic_fixture::config_with(true);
    let tc = c["text_config"].as_object_mut().expect("text_config");
    if v.is_null() {
        tc.remove(field);
    } else {
        tc.insert(field.to_string(), v);
    }
    c
}

#[test]
fn the_fixed_config_values_are_refused_by_name() {
    assert_eq!(check(&kanonic_fixture::config_with(true)), Ok(()), "the fixture's own config");
    assert_eq!(check(&kanonic_fixture::config_with(false)), Ok(()), "the fixture's no-DSA twin");
    // K3.1 Pro's values for these fields, as its config.json states them, all present.
    let mut k31 = kanonic_fixture::config_with(true);
    for (k, v) in [
        ("rms_norm_eps", json!(1e-05)),
        ("activation_situ_beta", json!(4.0)),
        ("activation_situ_linear_beta", json!(25.0)),
        ("hidden_act", json!("situ")),
        ("moe_router_activation_func", json!("sigmoid")),
        ("topk_method", json!("noaux_tc")),
        ("use_grouped_topk", json!(true)),
        ("num_expert_group", json!(1)),
        ("topk_group", json!(1)),
        ("routed_scaling_factor", json!(1.0)),
        ("tie_word_embeddings", json!(false)),
        ("mla_use_nope", json!(true)),
        ("mla_use_output_gate", json!(true)),
    ] {
        k31["text_config"][k] = v;
    }
    assert_eq!(check(&k31), Ok(()), "K3.1 Pro's values");
    // Ungrouped is the same selection.
    assert_eq!(check(&with("use_grouped_topk", json!(false))), Ok(()), "ungrouped");
    assert_eq!(
        check(&{
            let mut c = with("use_grouped_topk", json!(false));
            c["text_config"]["num_expert_group"] = json!(8);
            c
        }),
        Ok(()),
        "ungrouped ignores the group count"
    );

    // Each refusal names its field.
    let refused: [(&str, Value, &str); 19] = [
        ("rms_norm_eps", json!(1e-06), "rms_norm_eps"),
        ("activation_situ_beta", json!(1.0), "activation_situ_beta"),
        ("activation_situ_linear_beta", json!(4.0), "activation_situ_linear_beta"),
        ("hidden_act", Value::Null, "hidden_act"),
        ("hidden_act", json!("silu"), "hidden_act"),
        ("moe_router_activation_func", json!("softmax"), "moe_router_activation_func"),
        ("topk_method", json!("greedy"), "topk_method"),
        ("num_expert_group", json!(8), "num_expert_group"),
        ("topk_group", json!(2), "topk_group"),
        ("routed_scaling_factor", json!(2.5), "routed_scaling_factor"),
        ("routed_scaling_factor", json!(0.0), "routed_scaling_factor"),
        ("tie_word_embeddings", json!(true), "tie_word_embeddings"),
        ("rms_norm_eps", json!(1e-05 * 1.000_000_1), "rms_norm_eps"),
        // The MLA switches (absent means false in the model code) and any rotation parameter.
        ("mla_use_nope", json!(false), "mla_use_nope"),
        ("mla_use_nope", Value::Null, "mla_use_nope"),
        ("mla_use_output_gate", json!(false), "mla_use_output_gate"),
        ("mla_use_output_gate", Value::Null, "mla_use_output_gate"),
        ("rope_theta", json!(50000.0), "rope_theta"),
        ("rope_scaling", json!({"type": "yarn", "factor": 4.0}), "rope_scaling"),
    ];
    for (field, v, named) in refused {
        let r = check(&with(field, v.clone()));
        match r {
            Err(e) if e.contains(named) => {}
            other => panic!("{field} = {v}: expected a refusal naming `{named}`, got {other:?}"),
        }
    }
    // The KDA short convolution is four taps; another size was read and computed as four.
    for size in [3, 5, 1] {
        let mut c = kanonic_fixture::config_with(true);
        c["text_config"]["linear_attn_config"]["short_conv_kernel_size"] = json!(size);
        match check(&c) {
            Err(e) if e.contains("short_conv_kernel_size") => {}
            other => panic!("short_conv_kernel_size = {size}: expected a refusal naming it, got {other:?}"),
        }
    }
}

/// K3.1 Pro's own `config.json`, read from the path in `K3Q_K31_CONFIG` and checked against its pinned BLAKE3 (below),
/// passes the fixed-value check. Opt-in: the file is
/// Moonshot's and is not shipped.
#[test]
#[ignore = "needs K3.1 Pro's config.json (not shipped): set K3Q_K31_CONFIG to its path"]
fn k31_pro_config_passes_the_fixed_value_check() {
    let path = std::env::var("K3Q_K31_CONFIG").expect("K3Q_K31_CONFIG");
    let bytes = std::fs::read(&path).expect("read K3Q_K31_CONFIG");
    let sha = kanonic_machine::hash::blake3_hex(&bytes);
    assert_eq!(sha, "e4160f5e1ee7acb8365ecccbc05b7770304f9e5badd7d405162968a9c7c5a5e9", "not K3.1 Pro's pinned config");
    let c: Value = serde_json::from_slice(&bytes).expect("JSON");
    assert_eq!(check(&c), Ok(()), "K3.1 Pro's own config");
    // Spec §1's statement of K3.1 Pro's values, value by value.
    let k = K3Config::from_json(&c).expect("K3.1 Pro's config parses");
    let layers = k.num_hidden_layers;
    let mla: Vec<usize> = (0..layers).filter(|&l| k.layer_kind(l) == kanonic_load::config::LayerKind::Mla).collect();
    let d = k.dsa.as_ref().expect("K3.1 Pro has the DSA indexer");
    let got = [
        ("layers", layers), ("MLA layers", mla.len()), ("KDA layers", layers - mla.len()),
        ("MLA layers with DSA", mla.iter().filter(|&&l| k.is_dsa(l)).count()),
        ("hidden size", k.hidden_size), ("vocabulary", k.vocab_size),
        ("KDA heads", k.linear_attn.num_heads), ("KDA head dim", k.linear_attn.head_dim),
        ("MLA heads", k.num_attention_heads), ("q_lora", k.q_lora_rank), ("kv_lora", k.kv_lora_rank),
        ("qk_nope", k.qk_nope_head_dim), ("qk_rope", k.qk_rope_head_dim), ("v", k.v_head_dim),
        ("index heads", d.index_num_heads), ("index head dim", d.index_head_dim), ("top-k", d.index_topk),
        ("dense layers", (0..layers).filter(|&l| !k.is_moe(l)).count()), ("layer 0 is dense", usize::from(!k.is_moe(0))),
        ("dense FFN width", k.intermediate_size), ("routed experts", k.num_experts), ("active", k.num_experts_per_token),
        ("shared", k.num_shared_experts), ("latent width", k.routed_expert_hidden_size.unwrap_or(0)),
        ("expert width", k.moe_intermediate_size), ("AttnRes block", k.attn_res_block_size),
        ("stop token", k.eos_token_id.unwrap_or(0)),
    ];
    let want = [
        93, 24, 69, 24, 7168, 163840, 96, 128, 96, 1536, 512, 128, 64, 128, 32, 128, 2048, 1, 1, 33792, 896, 16, 2, 3584,
        3072, 12, 163586,
    ];
    let wrong: Vec<String> = got.iter().zip(want).filter(|((_, g), w)| g != w).map(|((n, g), w)| format!("{n}: {g}, the spec says {w}")).collect();
    assert!(wrong.is_empty(), "spec §1's K3.1 Pro values: {wrong:?}");
}
