//! Operand and constant dumps for a second implementation to be checked
//! against.
//! Shared by `kanonic dump` (the whole fixture) and `kanonic layer` (one layer of a checkpoint):
//! the loader's `Int16Tensor` / `Mxfp4Tensor` fields verbatim, as raw
//! little-endian files plus an index — a second implementation never re-quantizes.

use crate::model::Model;
use kanonic_load::weights::{Int16Tensor, Mxfp4Tensor, Operand};
use std::io::Write;
use std::path::Path;

fn write_le<T: Copy>(path: &Path, vals: &[T], to_bytes: impl Fn(T) -> Vec<u8>) {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).expect("create dump file"));
    for &v in vals {
        f.write_all(&to_bytes(v)).expect("write dump");
    }
    f.flush().expect("flush");
}

pub(crate) fn write_int16(dir: &Path, name: &str, t: &Int16Tensor) -> serde_json::Value {
    assert_eq!(t.q.len(), t.rows * t.cols, "{name}: q length");
    assert_eq!(t.e_rows.len(), t.rows, "{name}: e_rows length");
    write_le(&dir.join(format!("{name}.q.i16")), &t.q, |v: i16| v.to_le_bytes().to_vec());
    write_le(&dir.join(format!("{name}.e.i32")), &t.e_rows, |v: i32| v.to_le_bytes().to_vec());
    serde_json::json!({
        "name": name, "kind": "int16", "rows": t.rows, "cols": t.cols,
        "shape": t.shape, "per_tensor": t.per_tensor,
        "q": format!("{name}.q.i16"), "e": format!("{name}.e.i32"),
    })
}

pub(crate) fn write_mxfp4(dir: &Path, name: &str, t: &Mxfp4Tensor) -> serde_json::Value {
    let doubled = t.doubled();
    assert_eq!(doubled.len(), t.rows * t.cols, "{name}: doubled length");
    assert_eq!(t.scale_exps.len(), t.rows * t.cols / 32, "{name}: scale_exps length");
    write_le(&dir.join(format!("{name}.d.i8")), &doubled, |v: i8| vec![v as u8]);
    write_le(&dir.join(format!("{name}.se.i16")), &t.scale_exps, |v: i16| v.to_le_bytes().to_vec());
    serde_json::json!({
        "name": name, "kind": "mxfp4", "rows": t.rows, "cols": t.cols,
        "shape": t.shape,
        "d": format!("{name}.d.i8"), "se": format!("{name}.se.i16"),
    })
}

/// Every EAGER operand of the store (a dense-stored checkpoint: everything; a partial load: the layer's BF16 side),
/// plus the named lazy experts.
pub fn write_operands(model: &Model, dir: &Path, experts: &[String]) -> Vec<serde_json::Value> {
    std::fs::create_dir_all(dir).expect("operands dir");
    let mut index = Vec::new();
    for (name, op) in &model.weights.tensors {
        index.push(match op {
            Operand::Int16(t) => write_int16(dir, name, t),
            Operand::Mxfp4(t) => write_mxfp4(dir, name, t),
        });
    }
    for name in experts {
        if model.weights.tensors.contains_key(name) {
            continue;
        }
        let t = model.weights.mxfp4(name).unwrap_or_else(|| panic!("no expert `{name}`"));
        index.push(write_mxfp4(dir, name, &t));
    }
    std::fs::write(dir.join("index.json"), serde_json::to_string_pretty(&index).unwrap()).expect("index");
    index
}

/// The config-derived constants and per-layer tables a second implementation reads.
pub fn constants(model: &Model) -> serde_json::Value {
    use kanonic_load::config::LayerKind;
    let cfg = &model.cfg;
    let exp_a: std::collections::BTreeMap<String, Vec<i16>> =
        model.exp_a_log.iter().map(|(l, v)| (l.to_string(), v.clone())).collect();
    let mut bias: std::collections::BTreeMap<String, Vec<i64>> = std::collections::BTreeMap::new();
    for l in 0..cfg.num_hidden_layers {
        if cfg.is_moe(l) && model.weights.tensors.contains_key(&kanonic_load::weights::ffn_marker(l)) {
            bias.insert(l.to_string(), model.moe_bias_q115(l).to_vec());
        }
    }
    let layer_kinds: Vec<&str> = (0..cfg.num_hidden_layers)
        .map(|l| match cfg.layer_kind(l) { LayerKind::Kda => "kda", LayerKind::Mla => "mla" })
        .collect();
    let is_moe: Vec<bool> = (0..cfg.num_hidden_layers).map(|l| cfg.is_moe(l)).collect();
    serde_json::json!({
        "q_scale_q15": crate::ops::inv_sqrt_q15(cfg.linear_attn.head_dim),
        "mla_scale_q15": model.mla_scale(),
        "exp_a_log_q411": exp_a,
        "bias_q115": bias,
        "layer_kinds": layer_kinds,
        "is_moe": is_moe,
        "num_hidden_layers": cfg.num_hidden_layers,
        "hidden_size": cfg.hidden_size,
        "vocab_size": cfg.vocab_size,
        "kda_heads": cfg.linear_attn.num_heads,
        "kda_head_dim": cfg.linear_attn.head_dim,
        "gate_lower_bound": cfg.linear_attn.gate_lower_bound,
        "mla_heads": cfg.num_attention_heads,
        "qk_nope_head_dim": cfg.qk_nope_head_dim,
        "qk_rope_head_dim": cfg.qk_rope_head_dim,
        "v_head_dim": cfg.v_head_dim,
        "kv_lora_rank": cfg.kv_lora_rank,
        "num_experts": cfg.num_experts,
        "num_experts_per_token": cfg.num_experts_per_token,
        "moe_renormalize": cfg.moe_renormalize,
        "latent_moe_use_norm": cfg.latent_moe_use_norm,
        "attn_res_block_size": cfg.attn_res_block_size,
        // §6.2′ (Kimi K3.1): `null` on K3. `topk` is the MODEL's, after any
        // runner override, so a second implementation runs the same selection.
        "dsa": cfg.dsa.as_ref().map(|d| serde_json::json!({
            "layers": d.layers_0based,
            "heads": d.index_num_heads,
            "head_dim": d.index_head_dim,
            "topk": d.index_topk,
        })),
    })
}
