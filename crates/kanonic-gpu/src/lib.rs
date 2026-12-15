//! `kanonic-gpu`: the exact GPU engine, under construction.
//!
//! The exact arithmetic of three kernels in ONE C header, `c/k3q_exact.h`, compiling as
//! plain C, CUDA and HIP, checked against the Rust machine by `tests/exact.rs` (opt-in: it needs a C compiler).
//! Around the header: the kernels and a thin FFI to the GPU driver, loaded at run time. A card serves a caller only
//! after [`qualify`] ran the pinned vector sets through its loaded module.

pub mod backend;
pub mod cublas;
pub mod cuda;
pub mod qualify;
pub mod split;
pub mod vectors;
