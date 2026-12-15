//! `config.json` parsing for the K3 family (K3Q-SPEC §1).
//!
//! The container config may nest everything under `"text_config"` (the
//! vision-capable checkpoints do); the text config carries a nested
//! `"linear_attn_config"`. Layer lists in `linear_attn_config` are ONE-BASED
//! in the checkpoint (`full_attn_layers = [4, 8]` means 0-based layers 3 and 7
//! are MLA); this module converts to 0-based exactly once, here.

use serde_json::Value;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    Kda,
    Mla,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LinearAttnConfig {
    /// 0-based MLA layer indices (converted from the one-based checkpoint list).
    pub full_attn_layers_0based: Vec<usize>,
    /// 0-based KDA layer indices. If absent in the config, the complement of
    /// `full_attn_layers` over all layers.
    pub kda_layers_0based: Vec<usize>,
    pub head_dim: usize,
    pub num_heads: usize,
    pub short_conv_kernel_size: usize,
    /// `gate_lower_bound`: `Some(lb)` selects the lower-bound sigmoid gate
    /// (spec §6.4; K3.1: −5.0); `None` (absent) selects the softplus gate. There is NO default: an absent bound is a
    /// different formula, and filling in −5.0 would run another machine.
    pub gate_lower_bound: Option<f64>,
    pub use_full_rank_gate: bool,
}

/// Kimi K3.1's `dsa_config` — the DSA lightning indexer on MLA layers.
/// Parsed STRICTLY: the indexer K3-Q
/// implements has no RoPE part, a LayerNorm key norm and its own top-k on
/// every DSA layer, and a config asking for anything else is refused rather
/// than run as different numerics (as vLLM, SGLang and TokenSpeed refuse it).
#[derive(Clone, Debug, PartialEq)]
pub struct DsaConfig {
    /// 0-based DSA layers (the checkpoint's `dsa_layers` is ONE-BASED, like
    /// `full_attn_layers`). Every one is an MLA layer.
    pub layers_0based: Vec<usize>,
    pub index_num_heads: usize,
    /// A power of two: the integer LayerNorm centers on the grid `2^(e − log2 d)`.
    pub index_head_dim: usize,
    pub index_topk: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct K3Config {
    /// The model's stop token (`text_config.eos_token_id`; K3.1: 163586 `<|end_of_msg|>`). Model data, bound by the
    /// checkpoint commitment (`config.json` is one of its files); the claim's stop rule reads it.
    pub eos_token_id: Option<usize>,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    pub num_experts: usize,
    pub num_experts_per_token: usize,
    pub num_shared_experts: usize,
    pub first_k_dense_replace: usize,
    pub moe_layer_freq: usize,
    pub attn_res_block_size: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub num_attention_heads: usize,
    /// MoE latent width (`W_down`/`W_up` inner dim); absent on configs without
    /// the latent MoE path.
    pub routed_expert_hidden_size: Option<usize>,
    pub moe_intermediate_size: usize,
    pub intermediate_size: usize,
    /// Default false when absent.
    pub latent_moe_use_norm: bool,
    pub moe_renormalize: bool,
    /// SiTU-GLU beta (gate branch), `activation_situ_beta`.
    pub activation_situ_beta: f64,
    /// SiTU-GLU linear-branch beta, `activation_situ_linear_beta`.
    pub activation_situ_linear_beta: f64,
    /// `hidden_act`. Absent means `"silu"` in the model's own configuration code, so absent is not `"situ"`.
    pub hidden_act: Option<String>,
    /// The router's settings, read so the model can refuse values it does not implement (spec §1). Absent means the
    /// model code's default, which is what K3-Q implements: `"sigmoid"`, `"noaux_tc"`, grouped with one group of
    /// which one is kept, scaling 1.0.
    pub moe_router_activation_func: Option<String>,
    pub topk_method: Option<String>,
    pub use_grouped_topk: Option<bool>,
    pub num_expert_group: Option<u64>,
    pub topk_group: Option<u64>,
    pub routed_scaling_factor: Option<f64>,
    /// `tie_word_embeddings`: true would make `lm_head` the embedding, a different head.
    pub tie_word_embeddings: Option<bool>,
    /// The MLA numerics' switches. Absent means `false` in the model's own configuration code: a rotated
    /// model and no output gate, which is not what K3-Q computes (NoPE, gated).
    pub mla_use_nope: Option<bool>,
    pub mla_use_output_gate: Option<bool>,
    /// Whether `rope_theta` and `rope_scaling` are present (non-null): a rotation's parameters, which K3-Q has none of.
    pub rope_theta_present: bool,
    pub rope_scaling_present: bool,
    pub linear_attn: LinearAttnConfig,
    /// `Some` for Kimi K3.1 (`dsa_config` present), `None` for K3.
    pub dsa: Option<DsaConfig>,
}

fn get<'a>(obj: &'a Value, key: &str) -> crate::Result<&'a Value> {
    obj.get(key).ok_or_else(|| format!("config: missing field `{key}`"))
}

fn get_usize(obj: &Value, key: &str) -> crate::Result<usize> {
    get(obj, key)?
        .as_u64()
        .map(|v| v as usize)
        .ok_or_else(|| format!("config: `{key}` is not a nonnegative integer"))
}

fn get_f64(obj: &Value, key: &str) -> crate::Result<f64> {
    get(obj, key)?
        .as_f64()
        .ok_or_else(|| format!("config: `{key}` is not a number"))
}

/// An optional field of one JSON type: absent or null is `None`; present with another type is an error.
fn get_opt<T>(obj: &Value, key: &str, what: &str, f: impl Fn(&Value) -> Option<T>) -> crate::Result<Option<T>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => f(v).map(Some).ok_or_else(|| format!("config: `{key}` is not {what}")),
    }
}

fn get_bool_or(obj: &Value, key: &str, default: bool) -> crate::Result<bool> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_bool().ok_or_else(|| format!("config: `{key}` is not a bool")),
    }
}

/// Parse a ONE-BASED layer list into 0-based indices, validating range.
fn one_based_list(v: &Value, key: &str, num_layers: usize) -> crate::Result<Vec<usize>> {
    let arr = v.as_array().ok_or_else(|| format!("config: `{key}` is not a list"))?;
    let mut out = Vec::with_capacity(arr.len());
    for e in arr {
        let n = e
            .as_u64()
            .ok_or_else(|| format!("config: `{key}` entry is not an integer"))? as usize;
        if n == 0 || n > num_layers {
            return Err(format!(
                "config: `{key}` entry {n} out of one-based range 1..={num_layers}"
            ));
        }
        out.push(n - 1);
    }
    Ok(out)
}

impl K3Config {
    pub fn from_file(path: &Path) -> crate::Result<K3Config> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("config: cannot read {}: {e}", path.display()))?;
        let root: Value = serde_json::from_slice(&bytes)
            .map_err(|e| format!("config: invalid JSON in {}: {e}", path.display()))?;
        Self::from_json(&root)
    }

    /// The config from `config.json`'s bytes (a fetched copy, checked by the reader that fetched it): refused, not
    /// panicked, when the bytes are not JSON or not a config.
    pub fn parse_json_bytes(bytes: &[u8]) -> crate::Result<K3Config> {
        let root: Value = serde_json::from_slice(bytes).map_err(|e| format!("config: invalid JSON in config.json: {e}"))?;
        Self::from_json(&root)
    }

    pub fn from_json(root: &Value) -> crate::Result<K3Config> {
        // Everything may be nested under "text_config".
        let tc = match root.get("text_config") {
            Some(v @ Value::Object(_)) => v,
            _ => root,
        };

        let num_hidden_layers = get_usize(tc, "num_hidden_layers")?;

        let la = get(tc, "linear_attn_config")?;
        let full_attn_layers_0based =
            one_based_list(get(la, "full_attn_layers")?, "full_attn_layers", num_hidden_layers)?;
        let kda_layers_0based = match la.get("kda_layers") {
            Some(v) if !v.is_null() => one_based_list(v, "kda_layers", num_hidden_layers)?,
            _ => (0..num_hidden_layers)
                .filter(|l| !full_attn_layers_0based.contains(l))
                .collect(),
        };
        // Consistency: the two lists must partition the layer set.
        for l in 0..num_hidden_layers {
            let in_mla = full_attn_layers_0based.contains(&l);
            let in_kda = kda_layers_0based.contains(&l);
            if in_mla == in_kda {
                return Err(format!(
                    "config: layer {} (0-based) is {} both full_attn_layers and kda_layers",
                    l,
                    if in_mla { "in" } else { "in neither of" }
                ));
            }
        }

        let linear_attn = LinearAttnConfig {
            full_attn_layers_0based,
            kda_layers_0based,
            head_dim: get_usize(la, "head_dim")?,
            num_heads: get_usize(la, "num_heads")?,
            short_conv_kernel_size: get_usize(la, "short_conv_kernel_size")?,
            gate_lower_bound: match la.get("gate_lower_bound") {
                None | Some(Value::Null) => None,
                Some(v) => Some(
                    v.as_f64()
                        .ok_or_else(|| "config: `gate_lower_bound` is not a number".to_string())?,
                ),
            },
            use_full_rank_gate: get_bool_or(la, "use_full_rank_gate", false)?,
        };

        let dsa = match tc.get("dsa_config") {
            None | Some(Value::Null) => None,
            Some(d) => {
                let layers_0based = one_based_list(get(d, "dsa_layers")?, "dsa_layers", num_hidden_layers)?;
                for l in &layers_0based {
                    if !linear_attn.full_attn_layers_0based.contains(l) {
                        return Err(format!("config: DSA layer {l} (0-based) is not an MLA layer"));
                    }
                }
                // Every MLA layer is a DSA layer in K3.1, and the committed state
                // (§8.3′) carries ONE indexer-key width per MLA position on that
                // basis. A partial DSA config is refused, not half-served.
                for l in &linear_attn.full_attn_layers_0based {
                    if !layers_0based.contains(l) {
                        return Err(format!("config: MLA layer {l} (0-based) is not a DSA layer; K3-Q requires dsa_layers = full_attn_layers"));
                    }
                }
                let rope = get_usize(d, "index_rope_dim")?;
                if rope != 0 {
                    return Err(format!("config: dsa_config.index_rope_dim = {rope}; K3-Q implements 0 only"));
                }
                match get(d, "index_k_norm_type")?.as_str() {
                    Some("layernorm") => {}
                    other => {
                        return Err(format!(
                            "config: dsa_config.index_k_norm_type = {other:?}; K3-Q implements \"layernorm\" only"
                        ))
                    }
                }
                let freq = get_usize(d, "index_topk_freq")?;
                if freq != 1 {
                    return Err(format!(
                        "config: dsa_config.index_topk_freq = {freq}; K3-Q implements 1 only (every DSA layer selects its own top-k)"
                    ));
                }
                // Read and INERT at freq 1: it places shared layers only when
                // freq > 1.
                let _skip = get_usize(d, "index_skip_topk_offset")?;
                let index_head_dim = get_usize(d, "index_head_dim")?;
                if !index_head_dim.is_power_of_two() {
                    return Err(format!("config: dsa_config.index_head_dim = {index_head_dim} is not a power of two"));
                }
                let index_topk = get_usize(d, "index_topk")?;
                if index_topk == 0 {
                    return Err("config: dsa_config.index_topk = 0".to_string());
                }
                // The §11 key domain is |k|·H·d·2^30 < 2^63: H = 0 would make every key "in domain" and the score a
                // sum over no heads.
                let index_num_heads = get_usize(d, "index_num_heads")?;
                if index_num_heads == 0 {
                    return Err("config: dsa_config.index_num_heads = 0".to_string());
                }
                Some(DsaConfig {
                    layers_0based,
                    index_num_heads,
                    index_head_dim,
                    index_topk,
                })
            }
        };

        let c = K3Config {
            // A stop token that is present but not an integer is refused, never read as "no stop token".
            eos_token_id: get_opt(tc, "eos_token_id", "a nonnegative integer", Value::as_u64)?.map(|v| v as usize),
            hidden_size: get_usize(tc, "hidden_size")?,
            num_hidden_layers,
            vocab_size: get_usize(tc, "vocab_size")?,
            rms_norm_eps: get_f64(tc, "rms_norm_eps")?,
            num_experts: get_usize(tc, "num_experts")?,
            num_experts_per_token: get_usize(tc, "num_experts_per_token")?,
            num_shared_experts: get_usize(tc, "num_shared_experts")?,
            first_k_dense_replace: get_usize(tc, "first_k_dense_replace")?,
            moe_layer_freq: get_usize(tc, "moe_layer_freq")?,
            attn_res_block_size: get_usize(tc, "attn_res_block_size")?,
            q_lora_rank: get_usize(tc, "q_lora_rank")?,
            kv_lora_rank: get_usize(tc, "kv_lora_rank")?,
            qk_nope_head_dim: get_usize(tc, "qk_nope_head_dim")?,
            qk_rope_head_dim: get_usize(tc, "qk_rope_head_dim")?,
            v_head_dim: get_usize(tc, "v_head_dim")?,
            num_attention_heads: get_usize(tc, "num_attention_heads")?,
            routed_expert_hidden_size: match tc.get("routed_expert_hidden_size") {
                None | Some(Value::Null) => None,
                Some(v) => Some(
                    v.as_u64()
                        .ok_or_else(|| "config: `routed_expert_hidden_size` is not an integer".to_string())?
                        as usize,
                ),
            },
            moe_intermediate_size: get_usize(tc, "moe_intermediate_size")?,
            intermediate_size: get_usize(tc, "intermediate_size")?,
            latent_moe_use_norm: get_bool_or(tc, "latent_moe_use_norm", false)?,
            moe_renormalize: get_bool_or(tc, "moe_renormalize", true)?,
            activation_situ_beta: get_f64(tc, "activation_situ_beta")?,
            activation_situ_linear_beta: get_f64(tc, "activation_situ_linear_beta")?,
            hidden_act: get_opt(tc, "hidden_act", "a string", |v| v.as_str().map(str::to_string))?,
            moe_router_activation_func: get_opt(tc, "moe_router_activation_func", "a string", |v| {
                v.as_str().map(str::to_string)
            })?,
            topk_method: get_opt(tc, "topk_method", "a string", |v| v.as_str().map(str::to_string))?,
            use_grouped_topk: get_opt(tc, "use_grouped_topk", "a bool", Value::as_bool)?,
            num_expert_group: get_opt(tc, "num_expert_group", "a nonnegative integer", Value::as_u64)?,
            topk_group: get_opt(tc, "topk_group", "a nonnegative integer", Value::as_u64)?,
            routed_scaling_factor: get_opt(tc, "routed_scaling_factor", "a number", Value::as_f64)?,
            tie_word_embeddings: get_opt(tc, "tie_word_embeddings", "a bool", Value::as_bool)?,
            mla_use_nope: get_opt(tc, "mla_use_nope", "a bool", Value::as_bool)?,
            mla_use_output_gate: get_opt(tc, "mla_use_output_gate", "a bool", Value::as_bool)?,
            rope_theta_present: tc.get("rope_theta").is_some_and(|v| !v.is_null()),
            rope_scaling_present: tc.get("rope_scaling").is_some_and(|v| !v.is_null()),
            linear_attn,
            dsa,
        };
        // Divisors the machine takes a remainder by: zero is refused by name, not a panic at the first layer that asks.
        for (name, v) in [("moe_layer_freq", c.moe_layer_freq), ("attn_res_block_size", c.attn_res_block_size)] {
            if v == 0 {
                return Err(format!("config: {name} = 0"));
            }
        }
        Ok(c)
    }

    /// Is 0-based layer `l` a DSA layer (Kimi K3.1)?
    pub fn is_dsa(&self, l: usize) -> bool {
        self.dsa.as_ref().is_some_and(|d| d.layers_0based.contains(&l))
    }

    /// Layer kind by 0-based index.
    pub fn layer_kind(&self, layer_idx_0based: usize) -> LayerKind {
        if self.linear_attn.full_attn_layers_0based.contains(&layer_idx_0based) {
            LayerKind::Mla
        } else {
            LayerKind::Kda
        }
    }

    /// MoE predicate by 0-based index:
    /// `layer_idx >= first_k_dense_replace && layer_idx % moe_layer_freq == 0`.
    pub fn is_moe(&self, layer_idx_0based: usize) -> bool {
        layer_idx_0based >= self.first_k_dense_replace
            && layer_idx_0based % self.moe_layer_freq == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_based_conversion_and_defaults() {
        let j: Value = serde_json::from_str(
            r#"{
              "text_config": {
                "hidden_size": 1024, "num_hidden_layers": 8, "vocab_size": 163840,
                "rms_norm_eps": 1e-5, "num_experts": 8, "num_experts_per_token": 2,
                "num_shared_experts": 1, "first_k_dense_replace": 1, "moe_layer_freq": 1,
                "attn_res_block_size": 4, "q_lora_rank": 256, "kv_lora_rank": 128,
                "qk_nope_head_dim": 64, "qk_rope_head_dim": 32, "v_head_dim": 64,
                "num_attention_heads": 8, "moe_intermediate_size": 256,
                "intermediate_size": 2048, "moe_renormalize": true,
                "activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0,
                "linear_attn_config": {
                  "full_attn_layers": [4, 8], "head_dim": 32, "num_heads": 8,
                  "short_conv_kernel_size": 4, "use_full_rank_gate": true
                }
              }
            }"#,
        )
        .unwrap();
        let c = K3Config::from_json(&j).unwrap();
        // ONE-BASED [4, 8] -> 0-based {3, 7}.
        assert_eq!(c.layer_kind(3), LayerKind::Mla);
        assert_eq!(c.layer_kind(7), LayerKind::Mla);
        for l in [0usize, 1, 2, 4, 5, 6] {
            assert_eq!(c.layer_kind(l), LayerKind::Kda);
        }
        // kda_layers absent -> complement.
        assert_eq!(c.linear_attn.kda_layers_0based, vec![0, 1, 2, 4, 5, 6]);
        // gate_lower_bound absent -> None (no default; spec §6.4).
        assert_eq!(c.linear_attn.gate_lower_bound, None); // absent -> softplus branch (b)
        // latent_moe_use_norm default false; routed_expert_hidden_size None.
        assert!(!c.latent_moe_use_norm);
        assert_eq!(c.routed_expert_hidden_size, None);
        // is_moe.
        assert!(!c.is_moe(0));
        for l in 1..8 {
            assert!(c.is_moe(l));
        }
    }

    /// **A DSA config with no indexer heads is refused**: with H = 0 the §11 key domain
    /// `|k|·H·d·2^30 < 2^63` admits every key and the score is a sum over no heads. The same config with H = 32 loads,
    /// so the refusal is the head count's, not the block's.
    #[test]
    fn a_dsa_config_with_zero_indexer_heads_is_refused() {
        let with_heads = |h: u64| -> crate::Result<K3Config> {
            let j: Value = serde_json::from_str(&format!(
                r#"{{
                  "text_config": {{
                    "hidden_size": 1024, "num_hidden_layers": 2, "vocab_size": 163840,
                    "rms_norm_eps": 1e-5, "num_experts": 8, "num_experts_per_token": 2,
                    "num_shared_experts": 1, "first_k_dense_replace": 1, "moe_layer_freq": 1,
                    "attn_res_block_size": 4, "q_lora_rank": 256, "kv_lora_rank": 128,
                    "qk_nope_head_dim": 64, "qk_rope_head_dim": 32, "v_head_dim": 64,
                    "num_attention_heads": 8, "moe_intermediate_size": 256,
                    "intermediate_size": 2048, "moe_renormalize": true,
                    "activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0,
                    "linear_attn_config": {{
                      "full_attn_layers": [2], "head_dim": 32, "num_heads": 8,
                      "short_conv_kernel_size": 4, "use_full_rank_gate": true
                    }},
                    "dsa_config": {{
                      "dsa_layers": [2], "index_topk": 4, "index_head_dim": 128, "index_num_heads": {h},
                      "index_rope_dim": 0, "index_k_norm_type": "layernorm", "index_topk_freq": 1,
                      "index_skip_topk_offset": 1
                    }}
                  }}
                }}"#
            ))
            .unwrap();
            K3Config::from_json(&j)
        };
        let c = with_heads(32).expect("H = 32 loads");
        assert_eq!(c.dsa.as_ref().map(|d| d.index_num_heads), Some(32));
        let e = with_heads(0).expect_err("H = 0 is refused");
        assert!(e.contains("index_num_heads = 0"), "{e}");
    }

    /// The divisors the machine takes a remainder by are refused at zero, by name (`moe_layer_freq = 0` would divide
    /// by zero in `is_moe`, `attn_res_block_size = 0` in the AttnRes schedule); a stop token that is not an integer is
    /// refused (never read as "no stop token"); the fixture's own config loads.
    #[test]
    fn zero_divisors_and_a_mistyped_stop_token_are_refused_by_name() {
        let base = || -> Value {
            serde_json::from_str(
                r#"{"text_config": {
                  "hidden_size": 1024, "num_hidden_layers": 2, "vocab_size": 163840, "eos_token_id": 163586,
                  "rms_norm_eps": 1e-5, "num_experts": 8, "num_experts_per_token": 2,
                  "num_shared_experts": 1, "first_k_dense_replace": 1, "moe_layer_freq": 1,
                  "attn_res_block_size": 4, "q_lora_rank": 256, "kv_lora_rank": 128,
                  "qk_nope_head_dim": 64, "qk_rope_head_dim": 32, "v_head_dim": 64,
                  "num_attention_heads": 8, "moe_intermediate_size": 256,
                  "intermediate_size": 2048, "moe_renormalize": true,
                  "activation_situ_beta": 4.0, "activation_situ_linear_beta": 25.0,
                  "linear_attn_config": {"full_attn_layers": [2], "head_dim": 32, "num_heads": 8,
                                         "short_conv_kernel_size": 4, "use_full_rank_gate": true}
                }}"#,
            )
            .unwrap()
        };
        let c = K3Config::from_json(&base()).expect("the control loads");
        assert_eq!((c.moe_layer_freq, c.attn_res_block_size, c.eos_token_id), (1, 4, Some(163586)));
        let mut failures = Vec::new();
        for (field, v, named) in [
            ("moe_layer_freq", serde_json::json!(0), "moe_layer_freq = 0"),
            ("attn_res_block_size", serde_json::json!(0), "attn_res_block_size = 0"),
            ("eos_token_id", serde_json::json!("163586"), "eos_token_id"),
            ("eos_token_id", serde_json::json!(-1), "eos_token_id"),
        ] {
            let mut j = base();
            j["text_config"][field] = v.clone();
            match K3Config::from_json(&j) {
                Err(e) if e.contains(named) => {}
                Err(e) => failures.push(format!("{field} = {v}: refused for another reason: {e}")),
                Ok(_) => failures.push(format!("{field} = {v}: loaded")),
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }
}
