//! Nonlinearity LUTs (spec §5): loading of the seven normative 16-bit tables
//! and typed lookup with the normative input-domain clamps.
//!
//! Each blob is a little-endian 65536-entry array indexed by the u16 bit
//! pattern of the (clamped) i16 input. Out-of-domain indices in the blobs
//! already store the boundary entry (generator invariant), and the lookup
//! functions here additionally clamp before indexing — spec §5: "Inputs
//! outside the domain clamp to the boundary entry (normative)"; the two
//! conventions agree by construction. Input clamps are saturating-site 6 of
//! spec §10 (semantics — allowed to fire).


/// Number of entries in every table (full u16 index space).
pub const LUT_ENTRIES: usize = 65536;
/// Byte length of every blob.
pub(crate) const LUT_BYTES: usize = 2 * LUT_ENTRIES;

/// Lower input-domain bound of `L_expg`: −5.0 in Q3.12 (spec §5).
pub const EXPG_MIN: i16 = -20480;
/// The SiTU-GLU betas the tables embody: `L_tanh4` is `4·tanh(x/4)` (the gate branch, `activation_situ_beta`) and
/// `L_tanh25` is `25·tanh(x/25)` (the linear branch, `activation_situ_linear_beta`). A config naming other betas is
/// refused (`model::check_fixed_config`); spec §1, §12.
pub const SITU_BETA: u32 = 4;
pub const SITU_LINEAR_BETA: u32 = 25;

/// The eight normative tables of spec §5 (and §3.4's `L_alog`), decoded from the spec's compiled-in files
/// ([`Luts::from_spec`]).
pub struct Luts {
    sig: Box<[u16]>,
    silu: Box<[i16]>,
    exp: Box<[u16]>,
    tanh4: Box<[i16]>,
    tanh25: Box<[i16]>,
    expg: Box<[u16]>,
    sp: Box<[i16]>,
    alog: Box<[i16]>,
}

/// One table's bytes from the spec's compiled-in files: exactly the bytes the spec root hashes.
fn spec_blob(name: &str) -> &'static [u8] {
    let path = format!("luts/{name}");
    let (_, bytes) = crate::spec::FILES
        .iter()
        .find(|(n, _)| *n == path)
        .unwrap_or_else(|| panic!("the compiled spec holds no {path}"));
    assert_eq!(bytes.len(), LUT_BYTES, "{path}: a table is {LUT_BYTES} bytes");
    bytes
}

fn to_u16(bytes: &[u8]) -> Box<[u16]> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn to_i16(bytes: &[u8]) -> Box<[i16]> {
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

impl Luts {
    /// The eight tables decoded from the spec's compiled-in files (`crate::spec::FILES`): the bytes the spec root
    /// hashes, so a binary computes with exactly the tables its claims bind. Nothing is read from disk.
    pub fn from_spec() -> Luts {
        Luts {
            sig: to_u16(spec_blob("L_sig.bin")),
            silu: to_i16(spec_blob("L_silu.bin")),
            exp: to_u16(spec_blob("L_exp.bin")),
            tanh4: to_i16(spec_blob("L_tanh4.bin")),
            tanh25: to_i16(spec_blob("L_tanh25.bin")),
            expg: to_u16(spec_blob("L_expg.bin")),
            sp: to_i16(spec_blob("L_sp.bin")),
            alog: to_i16(spec_blob("L_alog.bin")),
        }
    }

    /// `L_sig`: σ(x). Input Q6.9 i16 (full domain, no clamp); output Q1.15
    /// u16 **saturated to 32767** (see gen_luts.py header — the declared
    /// Q1.15 grid cannot hold RNE(σ(x)·2^15) = 32768 for x ≳ 11.09).
    pub fn sig(&self, x: i16) -> u16 {
        self.sig[x as u16 as usize]
    }

    /// `L_silu`: x·σ(x). Input Q6.9 i16 (full domain); output Q6.9 i16.
    pub fn silu(&self, x: i16) -> i16 {
        self.silu[x as u16 as usize]
    }

    /// `L_exp`: e^x for x ≤ 0. Input Q5.10 i16 clamped to [−32768, 0]
    /// (spec §5); output Q0.16 u16 saturating (e^0 stores 65535).
    pub fn exp(&self, x: i16) -> u16 {
        let xc = x.min(0);
        self.exp[xc as u16 as usize]
    }

    /// `L_tanh4`: 4·tanh(x/4). Input Q6.9 i16 (full domain); output Q3.12 i16.
    pub fn tanh4(&self, x: i16) -> i16 {
        self.tanh4[x as u16 as usize]
    }

    /// `L_tanh25`: 25·tanh(x/25). Input Q6.9 i16 (full domain); output Q5.10 i16.
    pub fn tanh25(&self, x: i16) -> i16 {
        self.tanh25[x as u16 as usize]
    }

    /// `L_expg`: e^x for x ∈ [−5, 0] (KDA decay, spec §6.4). Input Q3.12 i16
    /// clamped to [−20480, 0]; output Q0.16 u16 saturating (e^0 stores 65535).
    pub fn expg(&self, x: i16) -> u16 {
        let xc = x.clamp(EXPG_MIN, 0);
        self.expg[xc as u16 as usize]
    }

    /// `L_sp`: softplus(x) = ln(1+e^x) (KDA decay gate branch (b), spec
    /// §6.4). Input Q6.9 i16 (full domain); output Q6.9 i16.
    pub fn sp(&self, x: i16) -> i16 {
        self.sp[x as u16 as usize]
    }

    /// `L_alog`: exp(A_log) as Q4.11 for one RAW bf16 word of a KDA layer's `A_log` (spec §3.4), or `None` for a
    /// non-finite word (exponent bits all ones), which the model refuses: its table entry is 0 and is never read.
    pub fn exp_a_log_q411(&self, word: u16) -> Option<i16> {
        ((word >> 7) & 0xFF != 0xFF).then(|| self.alog[word as usize])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn lut_dir() -> PathBuf {
        // crates/kanonic-machine -> ../../.. = repo root -> spec/luts
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../spec/luts")
    }

    fn load() -> Luts {
        Luts::from_spec()
    }

    /// Every table the machine computes with IS its named file of the spec root, byte for byte (re-encoded from the
    /// decoded table and compared with `spec::FILES`). Two tables decoded from each other's files fail here.
    #[test]
    fn the_tables_are_the_spec_roots_bytes() {
        let t = Luts::from_spec();
        let le16 = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let le16s = |v: &[i16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let tables: [(&str, Vec<u8>); 8] = [
            ("L_sig.bin", le16(&t.sig)),
            ("L_silu.bin", le16s(&t.silu)),
            ("L_exp.bin", le16(&t.exp)),
            ("L_tanh4.bin", le16s(&t.tanh4)),
            ("L_tanh25.bin", le16s(&t.tanh25)),
            ("L_expg.bin", le16(&t.expg)),
            ("L_sp.bin", le16s(&t.sp)),
            ("L_alog.bin", le16s(&t.alog)),
        ];
        for (name, bytes) in tables {
            let path = format!("luts/{name}");
            let file = crate::spec::FILES.iter().find(|(n, _)| *n == path).expect("a spec file").1;
            assert!(bytes == file, "{name}: the decoded table is not the spec root's file");
        }
    }

    /// Each blob's BLAKE3 equals the manifest's `blake3` (written by the independent Python BLAKE3).
    #[test]
    fn blobs_match_manifest_blake3() {
        let dir = lut_dir();
        let manifest: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("manifest.json")).expect("manifest.json"),
        )
        .expect("manifest parse");
        let tables = manifest["tables"].as_object().expect("tables object");
        assert_eq!(tables.len(), 8); // L_sp is the softplus gate's table, L_alog exp(A_log)'s
        for (name, meta) in tables {
            let file = meta["file"].as_str().unwrap();
            let want = meta["blake3"].as_str().unwrap_or_else(|| panic!("{name}: no `blake3`"));
            let bytes = std::fs::read(dir.join(file)).unwrap();
            assert_eq!(bytes.len(), LUT_BYTES, "{name}: blob size");
            assert_eq!(crate::hash::blake3_hex(&bytes), want, "{name}: blake3 mismatch");
        }
    }

    /// Deterministic LCG for spot-check index selection.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
    }

    /// ~50 spot inputs per table: boundary/structural values plus LCG draws.
    fn spot_inputs(seed: u64) -> Vec<i16> {
        let mut v: Vec<i16> = vec![
            0, 1, -1, 2, -2, 511, 512, -512, 1024, -1024, 4096, -4096, 5000,
            -5000, 16384, -16384, 20479, 20480, -20479, -20480, -20481, 32766,
            32767, -32767, -32768,
        ];
        let mut lcg = Lcg(seed);
        while v.len() < 50 {
            v.push(lcg.next() as i16);
        }
        v
    }

    /// Assert |got - RNE_f64(expected)| <= 1 on the output grid (f64 spot
    /// check; exact values come from mpmath).
    fn close(got: i64, expected: f64, ctx: &str) {
        let want = expected.round_ties_even();
        assert!(
            (got as f64 - want).abs() <= 1.0,
            "{ctx}: got {got}, f64 expects ~{want}"
        );
    }

    fn sigmoid_f64(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    #[test]
    fn spot_check_sig() {
        let l = load();
        for &i in &spot_inputs(11) {
            let x = i as f64 / 512.0;
            let expected = (sigmoid_f64(x) * 32768.0).min(32767.0);
            close(l.sig(i) as i64, expected, &format!("L_sig[{i}]"));
        }
        // Structural exact values.
        assert_eq!(l.sig(0), 16384); // σ(0)·2^15 exactly
        assert_eq!(l.sig(32767), 32767); // saturated store
        assert_eq!(l.sig(-32768), 0); // σ(−64)·2^15 ≈ 5e−24 → 0
    }

    #[test]
    fn spot_check_silu() {
        let l = load();
        for &i in &spot_inputs(22) {
            let x = i as f64 / 512.0;
            let expected = (x * sigmoid_f64(x) * 512.0).clamp(-32768.0, 32767.0);
            close(l.silu(i) as i64, expected, &format!("L_silu[{i}]"));
        }
        assert_eq!(l.silu(0), 0);
    }

    #[test]
    fn spot_check_exp() {
        let l = load();
        for &i in &spot_inputs(33) {
            let xc = i.min(0);
            let x = xc as f64 / 1024.0;
            let expected = (x.exp() * 65536.0).min(65535.0);
            close(l.exp(i) as i64, expected, &format!("L_exp[{i}]"));
        }
        assert_eq!(l.exp(0), 65535); // e^0 saturated (spec §5 out grid Q0.16)
        assert_eq!(l.exp(32767), 65535); // positive input clamps to x = 0
        // Clamp agreement: every positive-x entry replicates the x = 0 entry.
        for i in [1i16, 2, 100, 12345, 32767] {
            assert_eq!(l.exp(i), l.exp(0), "L_exp clamp at {i}");
        }
    }

    #[test]
    fn spot_check_tanh4() {
        let l = load();
        for &i in &spot_inputs(44) {
            let x = i as f64 / 512.0;
            let expected = 4.0 * (x / 4.0).tanh() * 4096.0;
            close(l.tanh4(i) as i64, expected, &format!("L_tanh4[{i}]"));
        }
        assert_eq!(l.tanh4(0), 0);
        assert_eq!(l.tanh4(-1), -l.tanh4(1)); // odd function
    }

    #[test]
    fn spot_check_tanh25() {
        let l = load();
        for &i in &spot_inputs(55) {
            let x = i as f64 / 512.0;
            let expected = 25.0 * (x / 25.0).tanh() * 1024.0;
            close(l.tanh25(i) as i64, expected, &format!("L_tanh25[{i}]"));
        }
        assert_eq!(l.tanh25(0), 0);
        assert_eq!(l.tanh25(-1), -l.tanh25(1));
    }

    #[test]
    fn spot_check_expg() {
        let l = load();
        for &i in &spot_inputs(66) {
            let xc = i.clamp(EXPG_MIN, 0);
            let x = xc as f64 / 4096.0;
            let expected = (x.exp() * 65536.0).min(65535.0);
            close(l.expg(i) as i64, expected, &format!("L_expg[{i}]"));
        }
        assert_eq!(l.expg(0), 65535); // e^0 saturated
        assert_eq!(l.expg(32767), 65535); // clamps to 0
        // Below-domain inputs clamp to the −5.0 boundary entry.
        assert_eq!(l.expg(-32768), l.expg(EXPG_MIN));
        assert_eq!(l.expg(-20481), l.expg(EXPG_MIN));
        // e^−5 · 2^16 ≈ 441.6
        close(l.expg(EXPG_MIN) as i64, (-5.0f64).exp() * 65536.0, "L_expg[-20480]");
    }
}
