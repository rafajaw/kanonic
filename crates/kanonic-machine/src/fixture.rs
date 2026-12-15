//! **The fixture, in one place.**
//!
//! Every test and binary that runs "the fixture" names it through this module, so changing the fixture is a change to
//! `fixture!()` and `fixture_commitment!()`, not a hunt through string literals. The paths are relative to the
//! repository root, where the binaries run.
//!
//! The fixture is the SYNTHETIC K3.1 fixture (`kanonic-fixture`: seeded, in K3.1's real storage format, derived from no
//! real weights), generated on first use under `out/` with its commitment beside it.

/// The fixture's checkpoint directory, repo-root-relative, as a literal (so
/// `concat!` can build the other forms at compile time; no second copy).
#[macro_export]
macro_rules! fixture {
    () => {
        "out/fixture-v4-1-packed"
    };
}

/// The fixture's tracked checkpoint commitment, repo-root-relative.
#[macro_export]
macro_rules! fixture_commitment {
    () => {
        "out/fixture-v4-1-packed/commit.json"
    };
}

pub const DIR: &str = fixture!();
pub const COMMITMENT: &str = fixture_commitment!();
/// The K3-shaped twin (no DSA indexer; every shared tensor bit-identical to the fixture's).
pub const NODSA_DIR: &str = "out/fixture-v4-1-packed-nodsa";
