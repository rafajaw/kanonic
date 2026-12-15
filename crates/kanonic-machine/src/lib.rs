//! kanonic-machine: bit-exact integer reference machine for K3-Q.
//!
//! Normative spec: `spec/K3Q-SPEC.md`. This crate implements the
//! deterministic numerics core: fixed-point primitives (spec §2) in [`fx`]
//! and the eight nonlinearity LUTs (spec §5) in [`lut`]. There is no float in
//! the normative path; floats appear only in tests as spot-check references.

pub mod dump;
pub mod fx;
pub mod decision;
pub mod lut;
pub mod model;
pub mod ops;
pub mod sampler;
pub mod hash;
pub mod sites;
pub mod spec;
pub mod state;
pub mod timing;
pub mod fixture;

/// One boundary of a pass's dataflow: a typed value at a named point of a layer.
///
/// `vals` and `grid` are kept SEPARATE and integral. A boundary reduced to a
/// dequantized float is invariant to power-of-two grid errors — `(2v, g-1)`
/// dequantizes identically to `(v, g)` — so a float view cannot tell a value on
/// the wrong grid from the right one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Boundary {
    pub label: String,
    pub vals: Vec<i64>,
    pub grid: i32,
}
