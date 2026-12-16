//! Dump the machine's OPERANDS and its typed TRACE BOUNDARIES for a second implementation to be checked against.
//!
//! Operands are the loader's `Int16Tensor` / `Mxfp4Tensor` fields verbatim —
//! a second implementation never re-quantizes a checkpoint (spec §3 is the
//! loader's job). Boundaries are `Model::bnd`'s `(label, vals, grid)`
//! per position, plus
//! the Q9.6 logits and the §8 state digest per position.
//!
//! ```text
//! kanonic-tools dump --model DIR --tokens JSON --out DIR
//!          [--positions N] [--operands 0|1] [--boundaries 0|1]
//!   exit 0  the outputs asked for are written (`--operands`, `--boundaries`: both by default)
//!   exit 2  refused: a flag is missing or refused, or a value does not parse: nothing is written
//!   A file it reads or writes that fails (the model, the token list, an output) stops it with a panic (exit 101): it
//!   runs on its operator's own files.
//! ```
//!
//! Layout of `--out`:
//!   operands/index.json      one entry per tensor: name, kind, rows, cols, files
//!   operands/<name>.q.i16    int16 LE, rows·cols            (kind int16)
//!   operands/<name>.e.i32    int32 LE, rows                  (kind int16)
//!   operands/<name>.d.i8     int8, rows·cols                 (kind mxfp4)
//!   operands/<name>.se.i16   int16 LE, rows·cols/32          (kind mxfp4)
//!   constants.json           config-derived constants, exp(A_log) tables, router biases
//!   boundaries/pos<i>.json   {token, logits, argmax, state_blake3, boundaries: [{label, grid, vals}]}

use kanonic_load::config::K3Config;
use kanonic_load::weights::load_weights;
use kanonic_machine::dump::{constants, write_operands};
use kanonic_machine::lut::Luts;
use kanonic_machine::model::{argmax, Model};
use kanonic_machine::sites::Sites;
use std::collections::BTreeMap;
use std::path::PathBuf;

fn parse_args() -> BTreeMap<String, String> {
    crate::parse_flags(1)
}

pub fn main() {
    let args = parse_args();
    kanonic_dispute::honest::refuse_flags_not_in(&args, &[&["boundaries", "model", "operands", "out", "positions", "tokens"][..], crate::RUN_FLAGS].concat(), "kanonic-tools dump");
    crate::apply_run_flags(&args, "kanonic-tools dump");
    let get = |k: &str| -> String {
        args.get(k).cloned().unwrap_or_else(|| {
            eprintln!("usage: kanonic-tools dump --model DIR --tokens JSON --out DIR [--positions N]");
            std::process::exit(2);
        })
    };
    let ckpt = PathBuf::from(get("model"));
    let tokens_path = PathBuf::from(get("tokens"));
    let out = PathBuf::from(get("out"));
    let positions: usize = crate::get_flag(&args, "kanonic-tools dump", "positions", "a count of positions").unwrap_or(8);
    let do_operands = args.get("operands").map(|s| s != "0").unwrap_or(true);
    let do_boundaries = args.get("boundaries").map(|s| s != "0").unwrap_or(true);

    let cfg = K3Config::from_file(&ckpt.join("config.json")).expect("config");
    let luts = Luts::from_spec();
    let weights = load_weights(&ckpt, &cfg).expect("weights");
    let model = Model::new(cfg, weights, luts).expect("model");
    let _cfg = &model.cfg;

    std::fs::create_dir_all(out.join("operands")).expect("out dir");
    std::fs::create_dir_all(out.join("boundaries")).expect("out dir");
    // The dump tag: the spec hash of the normative files this binary was built from.
    std::fs::write(out.join("spec_hash.txt"), format!("{}\n", kanonic_machine::spec::spec_hash_hex())).expect("spec_hash.txt");
    std::fs::copy(ckpt.join("config.json"), out.join("config.json")).expect("copy config");

    if do_operands {
        let index = write_operands(&model, &out.join("operands"), &[]);
        eprintln!("operands: {} tensors written", index.len());
        std::fs::write(out.join("constants.json"), serde_json::to_string_pretty(&constants(&model)).unwrap()).expect("constants");
    }

    if do_boundaries {
        let tokens: Vec<usize> = {
            let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&tokens_path).expect("tokens.json")).expect("tokens parse");
            v["ids"].as_array().expect("ids").iter().map(|x| x.as_u64().expect("id") as usize).collect()
        };
        assert!(positions <= tokens.len(), "--positions exceeds the token stream");
        let mut state = model.new_state();
        let mut sites = Sites::new();
        for (i, &tok) in tokens[..positions].iter().enumerate() {
            *model.bnd.borrow_mut() = Some(Vec::new());
            let logits = model.step(&mut state, tok, &mut sites);
            let bnd = model.bnd.borrow_mut().take().expect("boundary capture");
            let obj = serde_json::json!({
                "position": i,
                "token": tok,
                "logits_q96": logits,
                "argmax": argmax(&logits),
                "state_blake3": state.digest(),
                "state_pos": state.pos,
                "boundaries": bnd.iter().map(|b| serde_json::json!({"label": b.label, "grid": b.grid, "vals": b.vals})).collect::<Vec<_>>(),
            });
            std::fs::write(out.join(format!("boundaries/pos{i}.json")), serde_json::to_string(&obj).unwrap()).expect("write boundaries");
            eprintln!("pos {i}: token {tok} -> argmax {} ({} boundaries, state {})", argmax(&logits), bnd.len(), &state.digest()[..12]);
        }
        let forbidden = sites.forbidden_silent();
        eprintln!("forbidden sites silent: {forbidden}");
    }
}
