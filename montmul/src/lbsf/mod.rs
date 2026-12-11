//! Opt-in 2-NTT Half-Sample LBSF (`DCT-IV -> Square -> DCT-II`) engine for 2nd-order
//! Lucas sequences (`F_p`, `L_p`).
//!
//! # Why This Module Is Feature-Gated (`--features lbsf`)
//!
//! Generic [`crate::ModBatch`] requires **5** transforms per bit (Montgomery squaring + two-step
//! reduction) so it works for *any* odd modulus, including order `d >= 3` recurrences such as
//! Tribonacci `T(n)`. By contrast, Half-Sample LBSF folds coefficients around the Fibonacci/Lucas
//! recurrence `L_{m+r} ± (-1)^r L_{m-r} ≡ 0 (mod N)` at **2** transforms per bit (~`3.3×` faster on
//! RTX 5090), **only** for sequences whose characteristic polynomial has constant term `±1`
//! (`alpha * beta = ±1`):
//!
//! - [`SequenceModulus::Fibonacci`] (`F_p`, folds mod `5 * F_p`)
//! - [`SequenceModulus::Lucas`] (`L_p`, folds mod `L_p`, zero factor of 5)
//!
//! # Guardrails & Invariants Enforced Automatically
//!
//! 1. **Odd index `p >= 5`**: LBSF relies on `gcd(p, 2) = 1` half-sample indexing.
//! 2. **Even half-radix `h` (`w = 2h = 4k`)**: odd `h` breaks half-sample fold parity.
//! 3. **Carry pass safety (`CPASS = 3` for `4×31` Shoup)**: at `w = 72..76`, `CPASS = 2` overflows
//!    whenever `max(s_A, w - s_A) >= 56`; [`select_params`] hardcodes `cpass = 3` for `Shoup4x31`
//!    and `cpass = 4` for `Shoup3x31`.
//! 4. **`Q/2` CRT headroom**: `Shoup4x31` uses `w = 76` only up to `K_fft <= 163,840` (`p <= 12.45M`)
//!    and drops to `w = 72` (`>200×` margin) above; `Shoup3x31` uses `w = 52` up to `K_fft <= 245,760`
//!    and drops to `w = 48` above.

use anyhow::{Result, bail, ensure};

pub mod cpu;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod math;

pub use cpu::{LbsfCpu, run_prp_batch_cpu, run_prp_cpu};
#[cfg(feature = "gpu")]
pub use gpu::{LbsfGpu, run_prp_batch_gpu, run_prp_gpu};

/// Supported 2nd-order Lucas sequence moduli for 2-NTT Half-Sample LBSF.
///
/// Order `d >= 3` sequences (such as Tribonacci `T(n)`) and arbitrary odd integers do **not**
/// possess a 2-term reflection fold and must use [`crate::ModBatch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequenceModulus {
    /// Fibonacci number `F_p` (OEIS A000045), odd `p >= 5`.
    Fibonacci(u32),
    /// Lucas number `L_p` (OEIS A000032), odd `p >= 5`.
    Lucas(u32),
}

impl SequenceModulus {
    pub fn index(self) -> u32 {
        match self {
            SequenceModulus::Fibonacci(p) | SequenceModulus::Lucas(p) => p,
        }
    }

    pub fn is_lucas(self) -> bool {
        matches!(self, SequenceModulus::Lucas(_))
    }

    pub fn modulus(self) -> rug::Integer {
        match self {
            SequenceModulus::Fibonacci(p) => crate::seq::fibonacci(p),
            SequenceModulus::Lucas(p) => crate::seq::lucas(p),
        }
    }
}

/// RNS transform ring for LBSF (`4×31` Shoup by default).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LbsfRing {
    #[default]
    Auto,
    /// `3 × 31`-bit Shoup norm-1 primes (`Q ≈ 2^91.3`, `w ∈ {48, 52}`).
    Shoup3x31,
    /// `4 × 31`-bit Shoup norm-1 primes (`Q ≈ 2^122.8`, `w ∈ {72, 76}`).
    Shoup4x31,
}

/// Resolved concrete LBSF ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedLbsfRing {
    Shoup3x31,
    Shoup4x31,
}

/// Options driving an LBSF probable-prime run.
#[derive(Clone, Copy, Debug)]
pub struct LbsfOptions {
    pub ring: LbsfRing,
    /// Post-NTT multiplier base (`2` or `3` supported; default `2`).
    pub base: u32,
    /// Perform zero-extra-NTT `v2(N - 1)` Strong Miller–Rabin tail checks (default `true`).
    pub strong_mr: bool,
    /// Optional Gerbicz–Li checking (recommended for multi-minute/hour GPU runs).
    pub gerbicz_li: Option<crate::GerbiczLi>,
}

impl Default for LbsfOptions {
    fn default() -> Self {
        LbsfOptions { ring: LbsfRing::Auto, base: 2, strong_mr: true, gerbicz_li: Some(crate::GerbiczLi::default()) }
    }
}

/// Selected Half-Sample LBSF transform and carry geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LbsfParams {
    pub ring: ResolvedLbsfRing,
    pub h: u32,
    pub w: u32,
    pub k_in: u32,
    pub k_fft: u32,
    pub r_rad: u32,
    pub cpass: u32,
}

/// Dense `{1, 3, 5, 7, 9, 15, 21} · 2^m` transform lengths up to `2,097,152`.
pub fn mixed_radix_ladder() -> Vec<u32> {
    let mut ks = Vec::new();
    for &r in &[1u32, 3, 5, 7, 9, 15, 21] {
        for sh in 3u32..=21 {
            let k = r.checked_mul(1u32 << sh).unwrap_or(u32::MAX);
            if (16..=2_097_152).contains(&k) {
                ks.push(k);
            }
        }
    }
    ks.sort_unstable();
    ks.dedup();
    ks
}

/// Selects verified Half-Sample LBSF parameters respecting `h` evenness, `Q/2` bounds,
/// Bailey factorization (`K1 <= 2048, K2 <= 1024`), and `CPASS >= 3` carry safety.
pub fn select_params(seq: SequenceModulus, ring: LbsfRing) -> Result<LbsfParams> {
    let p = seq.index();
    ensure!(p >= 5 && p % 2 == 1, "LBSF requires an odd index p >= 5, got {p}");

    let resolved = match ring {
        LbsfRing::Auto | LbsfRing::Shoup4x31 => ResolvedLbsfRing::Shoup4x31,
        LbsfRing::Shoup3x31 => ResolvedLbsfRing::Shoup3x31,
    };

    let ladder = mixed_radix_ladder();
    let pick_k = |k_in: u32| -> Result<(u32, u32, u32, u32, u32)> {
        for &k_fft in &ladder {
            if k_fft < k_in {
                continue;
            }
            if let Some(b) = math::try_factor_bailey_k(k_fft) {
                if math::has_shoup31_primes(b.r_rad, b.n2, if resolved == ResolvedLbsfRing::Shoup4x31 { 4 } else { 3 }) {
                    return Ok((k_fft, b.r_rad, b.k1, b.k2, b.n2));
                }
            }
        }
        bail!("index p={p} requires K_in={k_in} exceeding supported Bailey K <= 2,097,152")
    };

    match resolved {
        ResolvedLbsfRing::Shoup4x31 => {
            let k_in_76 = (p + 38) / 76 + 4;
            if k_in_76 <= 163_840 {
                let (k_fft, r_rad, _, _, _) = pick_k(k_in_76)?;
                if k_fft <= 163_840 {
                    return Ok(LbsfParams { ring: resolved, h: 38, w: 76, k_in: k_in_76, k_fft, r_rad, cpass: 3 });
                }
            }
            let k_in_72 = (p + 36) / 72 + 4;
            let (k_fft, r_rad, _, _, _) = pick_k(k_in_72)?;
            Ok(LbsfParams { ring: resolved, h: 36, w: 72, k_in: k_in_72, k_fft, r_rad, cpass: 3 })
        }
        ResolvedLbsfRing::Shoup3x31 => {
            let k_in_52 = (p + 26) / 52 + 4;
            if k_in_52 <= 245_760 {
                let (k_fft, r_rad, _, _, _) = pick_k(k_in_52)?;
                if k_fft <= 245_760 {
                    return Ok(LbsfParams { ring: resolved, h: 26, w: 52, k_in: k_in_52, k_fft, r_rad, cpass: 4 });
                }
            }
            let k_in_48 = (p + 24) / 48 + 4;
            let (k_fft, r_rad, _, _, _) = pick_k(k_in_48)?;
            Ok(LbsfParams { ring: resolved, h: 24, w: 48, k_in: k_in_48, k_fft, r_rad, cpass: 4 })
        }
    }
}

/// Outcome of an LBSF PRP test.
#[derive(Clone, Debug)]
pub struct LbsfReport {
    pub seq: SequenceModulus,
    pub params: LbsfParams,
    pub nbits: u32,
    pub v2: u32,
    pub is_prp: bool,
    pub gl_checks: u32,
    pub gl_retries: u32,
    pub elapsed_secs: f64,
}
