//! Batched modular squaring and primality testing on CUDA GPUs and CPUs.
//!
//! # Generic vs. Special-Form Scope
//!
//! - **Generic odd moduli ([`ModBatch`], [`fermat`], [`strong_prp`]):** works for *any* odd modulus
//!   `N > 1` (including Tribonacci numbers and random integers) via 5-NTT Montgomery reduction over
//!   `GF(M31²) × GF(M61²)`, with optional zero-extra-NTT Strong Miller–Rabin and [`GerbiczLi`]
//!   fault checking and rollback.
//! - **Special-form 2-NTT LBSF (`#[cfg(feature = "lbsf")]`, module `lbsf`):** optional Half-Sample
//!   Lucas-Based Squaring & Folding (`DCT-IV -> Square -> DCT-II`) with dense mixed-radix grids
//!   and `3×31`/`4×31` Shoup rings. Cuts NTT work from 5 to 2 transforms/bit, **but only applies
//!   to 2nd-order Lucas sequences (`Fibonacci`, `Lucas`)**. Order `d >= 3` sequences such as
//!   Tribonacci cannot use LBSF and must stay on [`ModBatch`].

pub mod batch;
pub mod cpu;
pub mod field;
pub mod gmp;
pub mod gpu;
#[cfg(feature = "lbsf")]
pub mod lbsf;
pub mod multi;
pub mod score;
pub mod seq;
pub mod transform;

pub use batch::{GerbiczLi, ModBatch, Params, PrpResult, fermat, strong_prp};
pub use cpu::Cpu;
pub use gmp::Gmp;
pub use multi::Multi;
#[cfg(feature = "gpu")]
pub use gpu::{Gpu, GpuOptions};
pub use transform::{Backend, Limits, RadixGrid, Ring, Transform};
