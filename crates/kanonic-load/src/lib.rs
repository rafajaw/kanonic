//! kanonic-load: K3-Q checkpoint loader (spec/K3Q-SPEC.md §1, §3).
//!
//! - [`config`]: `config.json` parsing (nested `text_config` supported),
//!   layer-kind / MoE predicates.
//! - [`safetensors_io`]: dependency-free safetensors reader (f32 / bf16 / f16).
//! - [`files`]: a checkpoint's files read by byte range (a local directory, or fetched bytes a referee checks), and
//!   [`files::Unavailable`], the referee's "could not rule".
//! - [`bf16`]: exact bf16 utilities as integer/bit operations (RNE f32->bf16,
//!   exact dyadic decomposition, ceil-log2, RNE division by powers of two).
//! - [`weights`]: the §3 mapping from checkpoint bytes to integer operands
//!   (§3.2 per-row int16 grid, §3.3 MXFP4 fake-quantization for routed
//!   experts, A_log normalization, AttnRes norm⊙proj precombination).

pub mod bf16;
pub mod config;
pub mod files;
pub mod par;
pub mod publisher;
pub mod mmap;
pub mod safetensors_io;
pub mod weights;

/// Loader-level error: a plain message string (this crate is a one-time,
/// offline conversion tool; rich error taxonomies buy nothing here).
pub type Error = String;
pub type Result<T> = std::result::Result<T, Error>;
