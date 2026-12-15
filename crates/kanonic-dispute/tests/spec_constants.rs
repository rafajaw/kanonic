//! Spec §12: the normative constants block of the COMPILED-IN spec text equals the code's constants.
//!
//! The spec is the independent side: its text is written by hand, enters the spec hash, and is what a second
//! implementation would be built from. The code side is each constant by its path, so a change on either side that
//! the other does not share fails here, naming the constant. Three failure kinds:
//! - an entry whose value differs from the code's;
//! - an entry the code side cannot resolve (a name not on the list below);
//! - a constant on the list that the block omits.
//!
//! What it does NOT check: that the prose of the spec uses these values, or that the code USES these constants
//! everywhere it should (a literal copy elsewhere escapes it; `RMS_EPS_DEN` exists so the ε has no copies).

use std::collections::BTreeMap;

/// Every constant §12 states, by the code's own path. Widened to i128 (every one fits).
fn code_constants() -> Vec<(&'static str, i128)> {
    use kanonic_dispute::{request, wire};
    use kanonic_machine::{lut, model, ops, sampler, state};
    vec![
        ("AF1_E_MIN", ops::AF1_E_MIN as i128),
        ("AF1_E_MAX", ops::AF1_E_MAX as i128),
        ("AF1_BASE_OFFSET", ops::AF1_BASE_OFFSET as i128),
        ("KF19_BASE", ops::KF19_BASE as i128),
        ("KF19_X_MAX", ops::KF19_X_MAX as i128),
        ("RMS_OUT_GRID", ops::RMS_OUT_GRID as i128),
        ("RMS_EPS_E_MIN", ops::RMS_EPS_E_MIN as i128),
        ("RMS_EPS_DEN", ops::RMS_EPS_DEN as i128),
        ("L2_EPS_DEN", ops::L2_EPS_DEN as i128),
        ("P_GRID", state::P_GRID as i128),
        ("KDA_STATE_GRID", state::KDA_STATE_GRID as i128),
        ("KDA_SK_GRID", ops::KDA_SK_GRID as i128),
        ("KDA_KN_GRID", ops::KDA_KN_GRID as i128),
        ("SK_RSHR", ops::SK_RSHR as i128),
        ("V_TO_SK_ALIGN", ops::V_TO_SK_ALIGN as i128),
        ("CONV_SILU_GRID", ops::CONV_SILU_GRID as i128),
        ("CONV_TAP_E_MIN", ops::CONV_TAP_E_MIN as i128),
        ("CONV_TAP_E_MAX", ops::CONV_TAP_E_MAX as i128),
        ("MLA_CACHE_GRID", state::MLA_CACHE_GRID as i128),
        ("MLA_KPASS_GRID", state::MLA_KPASS_GRID as i128),
        ("MLA_V_GRID", state::MLA_V_GRID as i128),
        ("MXFP8_BLOCK", ops::MXFP8_BLOCK as i128),
        ("E4M3_MAX_AHAT", ops::E4M3_MAX_AHAT as i128),
        ("MXFP4_DMAX", ops::MXFP4_DMAX as i128),
        ("AGG_ALIGN_DMAX", model::AGG_ALIGN_DMAX as i128),
        ("LUT_ENTRIES", lut::LUT_ENTRIES as i128),
        ("EXPG_MIN", lut::EXPG_MIN as i128),
        ("TEMP_SHIFT", sampler::TEMP_SHIFT as i128),
        ("TOP_P_ONE", sampler::TOP_P_ONE as i128),
        ("SITU_BETA", lut::SITU_BETA as i128),
        ("SITU_LINEAR_BETA", lut::SITU_LINEAR_BETA as i128),
        ("ZERO_ROW_EXP", kanonic_load::weights::ZERO_ROW_EXP as i128),
        ("ZERO_BLOCK_SCALE_EXP", kanonic_load::weights::ZERO_BLOCK_SCALE_EXP as i128),
        ("WEIGHT_EXP_MIN", kanonic_load::weights::WEIGHT_EXP_MIN as i128),
        ("WEIGHT_EXP_MAX", kanonic_load::weights::WEIGHT_EXP_MAX as i128),
        ("MXFP4_BLOCK", kanonic_load::weights::MXFP4_BLOCK as i128),
        ("BLAKE3_CHUNK", kanonic_commit::CHUNK as i128),
        ("MAX_STATE_COMMIT_INTERVAL", request::MAX_STATE_COMMIT_INTERVAL as i128),
        ("MAX_CLAIM_POSITIONS", wire::MAX_CLAIM_POSITIONS as i128),
    ]
}

/// The spec text as compiled into the spec hash (not re-read from disk: the compiled copy is what claims bind).
fn compiled_spec() -> &'static str {
    let (_, bytes) = kanonic_machine::spec::FILES
        .iter()
        .find(|(name, _)| *name == "K3Q-SPEC.md")
        .expect("K3Q-SPEC.md is one of the spec-hash files");
    std::str::from_utf8(bytes).expect("the spec is UTF-8")
}

/// The ONE ```constants block: `NAME = value` per line, value decimal (optionally negative) or `0x` hex.
fn parse_block(spec: &str) -> Result<BTreeMap<String, i128>, String> {
    let fence = "```constants\n";
    let starts: Vec<usize> = spec.match_indices(fence).map(|(i, _)| i).collect();
    if starts.len() != 1 {
        return Err(format!("the spec must hold exactly one ```constants block, found {}", starts.len()));
    }
    let body_at = starts[0] + fence.len();
    let end = spec[body_at..].find("\n```").ok_or("the ```constants block is not closed")?;
    let mut out = BTreeMap::new();
    for (i, line) in spec[body_at..body_at + end].lines().enumerate() {
        let (name, value) = line.split_once(" = ").ok_or(format!("block line {}: not `NAME = value`: {line:?}", i + 1))?;
        let value = value.trim();
        let parsed = match value.strip_prefix("0x") {
            Some(hex) => i128::from_str_radix(hex, 16),
            None => value.parse::<i128>(),
        }
        .map_err(|e| format!("block line {}: {name}: bad value {value:?}: {e}", i + 1))?;
        if out.insert(name.trim().to_string(), parsed).is_some() {
            return Err(format!("block line {}: {name} appears twice", i + 1));
        }
    }
    Ok(out)
}

#[test]
fn spec_constants_match_the_code() {
    let block = parse_block(compiled_spec()).unwrap_or_else(|e| panic!("S1: {e}"));
    let code: BTreeMap<&str, i128> = code_constants().into_iter().collect();
    let mut failures = Vec::new();
    for (name, &spec_value) in &block {
        match code.get(name.as_str()) {
            None => failures.push(format!("{name}: in the spec's block, but the test cannot resolve it in the code")),
            Some(&code_value) if code_value != spec_value => {
                failures.push(format!("{name}: the spec says {spec_value}, the code says {code_value}"))
            }
            Some(_) => {}
        }
    }
    for name in code.keys() {
        if !block.contains_key(*name) {
            failures.push(format!("{name}: a normative constant the spec's block omits"));
        }
    }
    println!("S1: {} constants compared, {} failures", block.len(), failures.len());
    // Printed, never pinned: the spec hash of the files this binary was built from.
    let hex: String = kanonic_machine::spec::spec_hash().iter().map(|b| format!("{b:02x}")).collect();
    println!("spec hash: {hex}");
    assert!(failures.is_empty(), "S1 FAILED:\n  {}", failures.join("\n  "));
}

/// The parser refuses what the constants test must not read past: a second block, a duplicate, an unparsable value.
#[test]
fn the_constants_parser_refuses_malformed_blocks() {
    let one = "x\n```constants\nA = 1\nB = 0x10\nC = -3\n```\n";
    let got = parse_block(one).expect("a well-formed block");
    assert_eq!(got.get("B"), Some(&16));
    assert_eq!(got.get("C"), Some(&-3));
    assert!(parse_block("no block here").is_err(), "no block");
    assert!(parse_block(&format!("{one}{one}")).is_err(), "two blocks");
    assert!(parse_block("```constants\nA = 1\nA = 1\n```\n").is_err(), "a duplicate");
    assert!(parse_block("```constants\nA = 1x\n```\n").is_err(), "a bad value");
    assert!(parse_block("```constants\nA 1\n```\n").is_err(), "no `=`");
    assert!(parse_block("```constants\nA = 1\n").is_err(), "unclosed");
}

/// The ONE ```tags block: `NAME = tag` per line, the tag as its ASCII text.
fn parse_tags(spec: &str) -> Result<BTreeMap<String, String>, String> {
    let fence = "```tags\n";
    let starts: Vec<usize> = spec.match_indices(fence).map(|(i, _)| i).collect();
    if starts.len() != 1 {
        return Err(format!("the spec must hold exactly one ```tags block, found {}", starts.len()));
    }
    let body_at = starts[0] + fence.len();
    let end = spec[body_at..].find("\n```").ok_or("the ```tags block is not closed")?;
    let mut out = BTreeMap::new();
    for (i, line) in spec[body_at..body_at + end].lines().enumerate() {
        let (name, value) = line.split_once(" = ").ok_or(format!("tags line {}: not `NAME = tag`: {line:?}", i + 1))?;
        if out.insert(name.trim().to_string(), value.trim().to_string()).is_some() {
            return Err(format!("tags line {}: {name} appears twice", i + 1));
        }
    }
    Ok(out)
}

/// Spec §12's ```tags block equals the registry (`kanonic_tags::ALL`), entry for entry: the spec's hand-written copy
/// is the second source for every domain tag, including the ones no conformance vector
/// reaches.
#[test]
fn spec_tags_match_the_registry() {
    let block = parse_tags(compiled_spec()).unwrap_or_else(|e| panic!("tags: {e}"));
    let reg: BTreeMap<&str, &[u8]> = kanonic_tags::ALL.iter().copied().collect();
    let mut failures = Vec::new();
    for (name, spec_value) in &block {
        match reg.get(name.as_str()) {
            None => failures.push(format!("{name}: in the spec's block, not in the registry")),
            Some(v) if *v != spec_value.as_bytes() => failures.push(format!(
                "{name}: the spec says {spec_value:?}, the registry says {:?}",
                String::from_utf8_lossy(v)
            )),
            Some(_) => {}
        }
    }
    for name in reg.keys() {
        if !block.contains_key(*name) {
            failures.push(format!("{name}: a registry tag the spec's block omits"));
        }
    }
    println!("tags: {} compared, {} failures", block.len(), failures.len());
    assert!(failures.is_empty(), "tags FAILED:\n  {}", failures.join("\n  "));
}

/// **§8.8's score block names the SAMPLER'S INVERSE** (`temp_q12 = RNE(2^24 / temperature_q12)`, §7.2) as the
/// multiplier; the raw request field is not what multiplies the logits. An implementer reading the block alone must
/// reproduce `reference/decision_vectors.py`, which uses the inverse.
#[test]
fn the_score_equation_names_the_samplers_inverse() {
    let spec = compiled_spec();
    let at = spec.find("**The score** is defined at the claim's last pass").expect("§8.8's score paragraph");
    let body_at = spec[at..].find("```text").expect("the score's block") + at;
    let end = spec[body_at..].find("\n```").expect("the score's block is closed") + body_at;
    let block = &spec[body_at..end];
    let mut failures = Vec::new();
    if !block.contains("temp_q12 = RNE(2^24 / temperature_q12)") {
        failures.push("the block does not define the sampler's inverse (`temp_q12 = RNE(2^24 / temperature_q12)`)");
    }
    if block.contains("mulh_rne(l[o_i], temperature_q12") {
        failures.push("the block multiplies by the request's `temperature_q12`, not the sampler's inverse (§7.2)");
    }
    assert!(failures.is_empty(), "§8.8's score block FAILED:\n  {}", failures.join("\n  "));
}

/// **The spec's vector inventory equals the compiled one**: §8.6's count (in words) and §13's table name every
/// conformance vector file `spec::FILES` carries, and no other.
#[test]
fn the_vector_inventory_matches_the_compiled_files() {
    let spec = compiled_spec();
    let vectors: Vec<&str> = kanonic_machine::spec::FILES
        .iter()
        .map(|(n, _)| *n)
        .filter(|n| n.contains("_vectors."))
        .collect();
    let words = [("ten", 10usize), ("eleven", 11), ("twelve", 12), ("thirteen", 13), ("fourteen", 14)];
    let sentence = spec
        .split("\n\n")
        .find(|p| p.contains("conformance vector files"))
        .map(|p| p.to_string())
        .unwrap_or_default();
    let mut failures = Vec::new();
    match words.iter().find(|(w, _)| sentence.contains(&format!("the {w} conformance vector files"))) {
        Some((_, n)) if *n == vectors.len() => {}
        Some((w, n)) => failures.push(format!("§8.6 says `{w}` ({n}), the compiled list holds {}", vectors.len())),
        None => failures.push("§8.6's sentence does not state the count in words".to_string()),
    }
    for name in &vectors {
        if !spec.contains(&format!("| `{name}` |")) {
            failures.push(format!("§13's table has no row for `{name}`"));
        }
    }
    assert!(failures.is_empty(), "the vector inventory FAILED:\n  {}", failures.join("\n  "));
}
