//! K3.1's control tokens against the model's OFFICIAL files (opt-in: they are Moonshot's and are not shipped).
//!
//! `kanonic_dispute::request::K31_CONTROL_TOKENS` names 16 control tokens, their kinds, and the 256-slot range; the
//! request's media refusal reads `MEDIA_TOKENS`. This test reads K3.1 Pro's own `tokenizer_config.json` (from
//! `K3Q_K31_TOKENIZER_CONFIG`, pinned by our BLAKE3 at revision `d9e99b0`, unchanged at `80aff65`) and `config.json`
//! (from `K3Q_K31_CONFIG`, pinned as in `kanonic-fixture`'s config test), and checks:
//! - `added_tokens_decoder` names EXACTLY the table's 16 ids, each by the table's name, every one inside the range;
//! - the stop entry is `config.json`'s `eos_token_id`, `[BOS]` its `bos_token_id`, `[PAD]` its `pad_token_id`, and
//!   `<|media_pad|>` its `media_placeholder_token_id`;
//! - the tokenizer's own `eos_token` (`[EOS]`) is NOT the stop token (the model's config says 163586).
//!
//! Which tokens the chat template emits (`encoding_k3.py`) and the image prompt (`kimi_k3_vision_processing.py`) are the
//! table's `Stop`, `Markup` and `Media` kinds, read from those files; they are not shipped, so this test checks the
//! names and ids the template's tokens carry, not the template.

use kanonic_dispute::request::{ControlKind, K31_CONTROL_RANGE, K31_CONTROL_TOKENS, MEDIA_TOKENS};

const TOKENIZER_CONFIG_BLAKE3: &str = "1ffbbbb678337d3ba346194ba8ec9a069ea4dc918e77c56ce79ca68b9f157b55";
const CONFIG_BLAKE3: &str = "e4160f5e1ee7acb8365ecccbc05b7770304f9e5badd7d405162968a9c7c5a5e9";

fn read_pinned_json(var: &str, blake3: &str) -> serde_json::Value {
    let path = std::env::var(var).unwrap_or_else(|_| panic!("{var} is not set"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{var}={path}: {e}"));
    assert_eq!(kanonic_machine::hash::blake3_hex(&bytes), blake3, "{var} is not the pinned file");
    serde_json::from_slice(&bytes).expect("JSON")
}

#[test]
#[ignore = "needs K3.1 Pro's tokenizer_config.json and config.json (not shipped): set K3Q_K31_TOKENIZER_CONFIG and K3Q_K31_CONFIG"]
fn the_control_token_table_is_the_models_own() {
    let tok = read_pinned_json("K3Q_K31_TOKENIZER_CONFIG", TOKENIZER_CONFIG_BLAKE3);
    let cfg = read_pinned_json("K3Q_K31_CONFIG", CONFIG_BLAKE3);
    let decoder = tok["added_tokens_decoder"].as_object().expect("added_tokens_decoder");
    let mut named: Vec<(u64, String)> =
        decoder.iter().map(|(id, v)| (id.parse().expect("an id"), v["content"].as_str().expect("a name").to_string())).collect();
    named.sort();
    let table: Vec<(u64, String)> = K31_CONTROL_TOKENS.iter().map(|c| (c.id, c.name.to_string())).collect();
    assert_eq!(named, table, "the table is added_tokens_decoder, id by id and name by name");
    assert!(named.iter().all(|(id, _)| K31_CONTROL_RANGE.contains(id)), "every named token is in the 256-slot range");
    let tc = &cfg["text_config"];
    let id_of = |k: ControlKind| K31_CONTROL_TOKENS.iter().filter(|c| c.kind == k).map(|c| c.id).collect::<Vec<_>>();
    let name_id = |n: &str| K31_CONTROL_TOKENS.iter().find(|c| c.name == n).map(|c| c.id).expect("named");
    assert_eq!(Some(id_of(ControlKind::Stop)[0]), tc["eos_token_id"].as_u64(), "the stop entry is the model's eos_token_id");
    assert_eq!(Some(name_id("[BOS]")), tc["bos_token_id"].as_u64(), "bos_token_id");
    assert_eq!(Some(name_id("[PAD]")), tc["pad_token_id"].as_u64(), "pad_token_id");
    assert_eq!(Some(name_id("<|media_pad|>")), cfg["media_placeholder_token_id"].as_u64(), "media_placeholder_token_id");
    assert_eq!(id_of(ControlKind::Media), MEDIA_TOKENS.iter().map(|&m| m as u64).collect::<Vec<_>>(), "MEDIA_TOKENS are the media entries");
    assert_eq!(tok["eos_token"].as_str(), Some("[EOS]"), "the premise: the tokenizer's own eos_token");
    assert_ne!(name_id("[EOS]"), id_of(ControlKind::Stop)[0], "[EOS] is not the stop token");
}
