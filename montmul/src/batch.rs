//! Host API (spec section 8): parameter selection, Montgomery conversion and checking with GMP.

use crate::transform::{Backend, BatchSetup};
use anyhow::{Result, bail, ensure};
use rayon::prelude::*;
use rug::Integer;
use std::sync::OnceLock;

/// Limb width w.
pub const W: u32 = 32;

/// Shared parameters of a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    pub k: usize,
    pub len: usize,
}

impl Params {
    /// Smallest k with k · w ≥ b + 4 and the smallest supported L ≥ 2k (section 4).
    /// For bits in (8_388_604, 9_961_467] when L = 524_288 is supported, uses k = 262_144 with
    /// balanced w-bit limbs (w in 33..=38) so the [12M, 14M] Fibonacci range stays in L = 524_288.
    pub fn for_bits(bits: u32, lengths: &[usize]) -> Result<Params> {
        if bits as usize + 4 > (W as usize) * 262_144
            && bits as usize + 5 <= 38 * 262_144
            && lengths.contains(&524_288)
        {
            return Ok(Params { k: 262_144, len: 524_288 });
        }
        let k = (bits as usize + 4).div_ceil(W as usize);
        let Some(&len) = lengths.iter().find(|&&l| l >= 2 * k) else { bail!("no transform length for {bits} bits") };
        Ok(Params { k, len })
    }

    /// The exactness rule c · k · (2^w − 1)² < Q.
    pub fn check_exact(&self, c: u32, bound: u128) -> Result<()> {
        let lhs = c.max(1) as u128 * self.k as u128 * (((1u128 << W) - 1) * ((1u128 << W) - 1));
        ensure!(lhs < bound, "c · k · (2^w − 1)² = {lhs} exceeds the coefficient bound {bound}");
        Ok(())
    }
}

pub fn to_limbs(x: &Integer, k: usize) -> Vec<u32> {
    let mut v = x.to_digits::<u32>(rug::integer::Order::Lsf);
    assert!(v.len() <= k, "value does not fit {k} limbs");
    v.resize(k, 0);
    v
}

pub fn from_limbs(v: &[u32]) -> Integer {
    Integer::from_digits(v, rug::integer::Order::Lsf)
}

pub fn to_limbs_w(x: &Integer, k: usize, w: u32) -> Vec<u32> {
    if w <= 32 {
        return to_limbs(x, k);
    }
    assert!(x.significant_bits() as usize <= k * w as usize, "value does not fit {k} limbs of {w} bits");
    let words = x.to_digits::<u64>(rug::integer::Order::Lsf);
    let mask = (1u64 << w) - 1;
    let mut out = vec![0u32; 2 * k];
    for q in 0..k {
        let bit_pos = q * (w as usize);
        let idx = bit_pos >> 6;
        let off = (bit_pos & 63) as u32;
        let w0 = words.get(idx).copied().unwrap_or(0);
        let w1 = words.get(idx + 1).copied().unwrap_or(0);
        let limb = ((((w0 as u128) | ((w1 as u128) << 64)) >> off) as u64) & mask;
        out[2 * q] = limb as u32;
        out[2 * q + 1] = (limb >> 32) as u32;
    }
    out
}

pub fn from_limbs_w(v: &[u32], w: u32) -> Integer {
    if w <= 32 {
        return from_limbs(v);
    }
    let k = v.len() / 2;
    let mut words = vec![0u64; (k * w as usize).div_ceil(64) + 1];
    for q in 0..k {
        let limb = (v[2 * q] as u64) | ((v[2 * q + 1] as u64) << 32);
        let bit_pos = q * (w as usize);
        let idx = bit_pos >> 6;
        let off = (bit_pos & 63) as u32;
        let shifted = (limb as u128) << off;
        words[idx] |= shifted as u64;
        words[idx + 1] |= (shifted >> 64) as u64;
    }
    Integer::from_digits(&words, rug::integer::Order::Lsf)
}

/// Computes N′ = −N⁻¹ mod 2^(w·k) for odd N > 1 via Hensel (Newton) 2-adic lifting.
fn neg_inv_pow2(n: &Integer, k: usize, w: u32) -> Integer {
    let total_bits = (k as u32) * w;
    let digits = n.to_digits::<u64>(rug::integer::Order::Lsf);
    let n0 = digits.first().copied().unwrap_or(1);
    let mut inv = n0;
    for _ in 0..5 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(n0.wrapping_mul(inv)));
    }
    let np0 = inv.wrapping_neg();
    let mut x = Integer::from(np0);
    x.keep_bits_mut(total_bits.min(64));
    let mut b = 64u32;
    while b < total_bits {
        let next_b = (2 * b).min(total_bits);
        let n_lo = n.clone().keep_bits(next_b);
        let mut t = ((n_lo * &x + 1u32) >> b).keep_bits(next_b - b);
        t *= &x;
        t.keep_bits_mut(next_b - b);
        x += t << b;
        b = next_b;
    }
    x
}

struct Modulus {
    n: Integer,
    /// R mod N.
    r: Integer,
    /// R⁻¹ mod N, computed lazily on first canonical `read`.
    rinv: OnceLock<Integer>,
}

pub struct ModBatch<B: Backend> {
    backend: B,
    state: B::State,
    params: Params,
    w: u32,
    moduli: Vec<Modulus>,
}

impl<B: Backend> ModBatch<B> {
    /// Registers moduli; fails if any violates the rules in section 4 or they need different L.
    pub fn new(backend: B, moduli: &[Integer], base: u32) -> Result<Self> {
        ensure!(!moduli.is_empty(), "empty batch");
        ensure!((1..=4).contains(&base), "base {base} does not fit the lazy range (c ≤ 4)");
        let lengths = backend.supported_lengths().to_vec();
        let mut params: Option<Params> = None;
        let mut max_bits = 0u32;
        for n in moduli {
            ensure!(n.is_odd() && *n > 1, "modulus must be odd and > 1");
            let nb = n.significant_bits();
            max_bits = max_bits.max(nb);
            let p = Params::for_bits(nb, &lengths)?;
            params = Some(match params {
                None => p,
                Some(q) => {
                    ensure!(q.len == p.len, "moduli need different transform lengths ({} vs {})", q.len, p.len);
                    Params { k: q.k.max(p.k), len: q.len }
                }
            });
        }
        let mut params = params.unwrap();
        if backend.full_k() {
            params.k = params.len / 2;
        }
        params.check_exact(base, backend.coefficient_bound())?;
        let k = params.k;
        let w = if max_bits as usize + 4 > (W as usize) * k {
            (max_bits as usize + 5).div_ceil(k) as u32
        } else {
            W
        };
        let r = Integer::from(1) << (k as u32 * w);
        let per: Vec<_> = moduli
            .par_iter()
            .map(|n| {
                let nprime = neg_inv_pow2(n, k, w);
                let m = Modulus { n: n.clone(), r: r.clone() % n, rinv: OnceLock::new() };
                (to_limbs_w(n, k, w), to_limbs_w(&nprime, k, w), to_limbs_w(&(n.clone() * 2u32), k, w), m)
            })
            .collect();
        let (mut ms, mut nl, mut npl, mut tnl) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (a, b, c, m) in per {
            nl.push(a);
            npl.push(b);
            tnl.push(c);
            ms.push(m);
        }
        let setup = BatchSetup { k, len: params.len, w, base, n: &nl, nprime: &npl, two_n: &tnl };
        let state = backend.create(&setup)?;
        Ok(ModBatch { backend, state, params, w, moduli: ms })
    }

    pub fn params(&self) -> Params {
        self.params
    }
    pub fn slots(&self) -> usize {
        self.moduli.len()
    }
    pub fn modulus(&self, i: usize) -> &Integer {
        &self.moduli[i].n
    }
    pub fn backend(&self) -> &B {
        &self.backend
    }
    /// The backend with this batch's state, for backend-specific entry points such as `Gpu::run_bare`.
    pub fn backend_and_state(&mut self) -> (&B, &mut B::State) {
        (&self.backend, &mut self.state)
    }

    /// Uploads x (any integer) to slot `i` in Montgomery form.
    pub fn load(&mut self, i: usize, x: &Integer) {
        let m = &self.moduli[i];
        let xm = (x.clone() * &m.r).modulo(&m.n);
        let limbs = to_limbs_w(&xm, self.params.k, self.w);
        self.backend.load(&mut self.state, i, &limbs);
    }

    /// Writes a raw Montgomery-form value in [0, 2N), for tests of the lazy range.
    pub fn load_raw(&mut self, i: usize, xm: &Integer) {
        assert!(*xm >= 0 && *xm < self.moduli[i].n.clone() * 2u32, "raw value outside [0, 2N)");
        let limbs = to_limbs_w(xm, self.params.k, self.w);
        self.backend.load(&mut self.state, i, &limbs);
    }

    /// Uploads the exponent whose bits drive `run`, most significant bit first.
    pub fn set_exponent(&mut self, i: usize, e: &Integer) {
        self.set_exponent_bits(i, e, e.significant_bits() as usize);
    }

    /// Uploads an exponent with an explicit `nbits` width (preserving leading zero bits so
    /// fixed-length windows such as Gerbicz-Li checks execute exactly `nbits` squarings).
    pub fn set_exponent_bits(&mut self, i: usize, e: &Integer, nbits: usize) {
        assert!((e.significant_bits() as usize) <= nbits, "exponent has {} bits > nbits={nbits}", e.significant_bits());
        let mut words = vec![0u32; nbits.div_ceil(32)];
        for p in 0..nbits {
            if e.get_bit((nbits - 1 - p) as u32) {
                words[p / 32] |= 1 << (31 - p % 32);
            }
        }
        self.backend.set_exponent(&mut self.state, i, &words, nbits);
    }

    /// Runs up to `bits` exponent bits on every active slot.
    pub fn run(&mut self, bits: usize) {
        self.backend.run(&mut self.state, bits);
    }

    /// Exponent bits still to run on slot `i`.
    pub fn remaining(&self, i: usize) -> usize {
        self.backend.remaining(&self.state, i)
    }

    /// a · b mod N for slots a, b into slot `out` (same modulus); used by error checks.
    pub fn mul(&mut self, out: usize, a: usize, b: usize) {
        assert!(self.moduli[out].n == self.moduli[a].n && self.moduli[a].n == self.moduli[b].n);
        self.backend.mul(&mut self.state, out, a, b);
    }

    /// Montgomery-form value in [0, 2N) as stored on the device.
    pub fn read_raw(&self, i: usize) -> Integer {
        from_limbs_w(&self.backend.read(&self.state, i), self.w)
    }

    /// Canonical value in [0, N), out of Montgomery form.
    pub fn read(&self, i: usize) -> Integer {
        let m = &self.moduli[i];
        let rinv = m.rinv.get_or_init(|| m.r.clone().invert(&m.n).unwrap());
        (self.read_raw(i) * rinv).modulo(&m.n)
    }

    /// True if slot i holds 1 (compares against R mod N).
    pub fn is_one(&self, i: usize) -> bool {
        let m = &self.moduli[i];
        let v = self.read_raw(i);
        v == m.r || v == m.r.clone() + &m.n
    }
}

/// Gerbicz–Li error-checking configuration for [`strong_prp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GerbiczLi {
    /// Steps per inner block `L`.
    pub block_steps: usize,
    /// Blocks per verification segment `B`.
    pub blocks_per_check: usize,
    /// Maximum retries per failed segment before returning an error (prevents infinite rollback loops).
    pub max_retries: u32,
}

impl Default for GerbiczLi {
    fn default() -> Self {
        GerbiczLi { block_steps: 1000, blocks_per_check: 200, max_retries: 3 }
    }
}

/// Per-modulus outcome of [`strong_prp`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrpResult {
    pub is_prp: bool,
    /// 2-adic valuation `v_2(N - 1)`.
    pub v2: u32,
    pub gl_checks: u32,
    pub gl_retries: u32,
}

/// Fermat base-`base` PRP test of every modulus: loads 1, runs N − 1, checks for 1.
pub fn fermat<B: Backend>(backend: B, moduli: &[Integer], base: u32, chunk: usize) -> Result<Vec<bool>> {
    ensure!(chunk > 0, "chunk must be positive");
    let mut b = ModBatch::new(backend, moduli, base)?;
    for (i, n) in moduli.iter().enumerate() {
        b.load(i, &Integer::from(1));
        b.set_exponent(i, &(n.clone() - 1u32));
    }
    while (0..moduli.len()).any(|i| b.remaining(i) > 0) {
        b.run(chunk);
    }
    Ok((0..moduli.len()).map(|i| b.is_one(i)).collect())
}

/// Strong Miller–Rabin base-`base` PRP test for generic odd moduli `N > 1`, using zero extra NTTs
/// relative to `fermat()` (`N - 1 = d · 2^v2`, computing `base^d mod N` and squaring up to `v2 - 1`
/// times), optionally protected by [`GerbiczLi`] segment verification and rollback.
///
/// # Preconditions
///
/// Every modulus `N` must be odd with `N > 1` and `base >= 2`. When `check` is `Some(gl)`,
/// `gl.block_steps >= 1` and `gl.blocks_per_check >= 1` must hold; this allocates 4 slots per
/// candidate (`base^(...)` accumulator, auxiliary copy, `Q`, and scratch) inside the batch.
pub fn strong_prp<B: Backend>(
    backend: B,
    moduli: &[Integer],
    base: u32,
    chunk: usize,
    check: Option<GerbiczLi>,
) -> Result<Vec<PrpResult>> {
    strong_prp_with_fault_injection(backend, moduli, base, chunk, check, None)
}

/// Like [`strong_prp`], with an optional `(candidate_idx, global_block_idx)` bit-flip fault
/// injection hook for verifying Gerbicz–Li detection and rollback in tests.
#[doc(hidden)]
pub fn strong_prp_with_fault_injection<B: Backend>(
    backend: B,
    moduli: &[Integer],
    base: u32,
    chunk: usize,
    check: Option<GerbiczLi>,
    fault_inject: Option<(usize, usize)>,
) -> Result<Vec<PrpResult>> {
    ensure!(chunk > 0, "chunk must be positive");
    let n_mod = moduli.len();
    ensure!(n_mod > 0, "empty batch");

    let mut d_vec = Vec::with_capacity(n_mod);
    let mut v2_vec = Vec::with_capacity(n_mod);
    let mut dbits_vec = Vec::with_capacity(n_mod);
    for n in moduli {
        ensure!(n.is_odd() && *n > 1, "modulus must be odd and > 1");
        let nm1 = Integer::from(n - 1u32);
        let s = nm1.find_one(0).unwrap_or(0);
        let d = nm1 >> s;
        dbits_vec.push(d.significant_bits() as usize);
        d_vec.push(d);
        v2_vec.push(s);
    }

    if let Some(gl) = check {
        ensure!(gl.block_steps > 0, "Gerbicz-Li block_steps must be > 0");
        ensure!(gl.blocks_per_check >= 1, "Gerbicz-Li blocks_per_check must be >= 1");

        // 4 contiguous slots per modulus so `Multi` shards keep each candidate's check together when possible:
        // +0: running U, +1: checkpoint U_0, +2: Q / RHS accumulator, +3: LHS / tmp base^{q_hi}.
        let mut mod4 = Vec::with_capacity(4 * n_mod);
        for n in moduli {
            for _ in 0..4 {
                mod4.push(n.clone());
            }
        }
        let mut batch = ModBatch::new(backend, &mod4, base)?;
        let zero = Integer::from(0);
        let one = Integer::from(1);
        for i in 0..n_mod {
            batch.load(4 * i, &one);
            batch.load(4 * i + 1, &one);
            batch.load(4 * i + 2, &one);
            batch.load(4 * i + 3, &one);
            batch.set_exponent_bits(4 * i + 1, &zero, 0);
            batch.set_exponent_bits(4 * i + 2, &zero, 0);
            batch.set_exponent_bits(4 * i + 3, &zero, 0);
        }

        let l_gl = gl.block_steps;
        let b_gl = gl.blocks_per_check;
        let min_full_blks = dbits_vec.iter().map(|&db| db / l_gl).min().unwrap_or(0);
        let mut gl_checks = vec![0u32; n_mod];
        let mut gl_retries = vec![0u32; n_mod];
        let mut cur_blk = 0usize;
        let mut fault_done = false;
        let mask_l = (Integer::from(1) << (l_gl as u32)) - 1u32;

        while cur_blk < min_full_blks {
            let seg_blks = (min_full_blks - cur_blk).min(b_gl);
            let seg_start_step = cur_blk * l_gl;
            let ckpt_vals: Vec<Integer> = (0..n_mod).map(|i| batch.read(4 * i)).collect();

            let mut attempt = 0u32;
            loop {
                for i in 0..n_mod {
                    if attempt > 0 {
                        batch.load(4 * i, &ckpt_vals[i]);
                    }
                    let rem_bits = dbits_vec[i] - seg_start_step;
                    let seg_exp = (d_vec[i].clone() >> (dbits_vec[i] - seg_start_step - seg_blks * l_gl) as u32)
                        .keep_bits((seg_blks * l_gl) as u32);
                    let _ = rem_bits;
                    batch.set_exponent_bits(4 * i, &seg_exp, seg_blks * l_gl);
                    batch.set_exponent_bits(4 * i + 2, &zero, 0);
                }

                let mut w_sum = vec![Integer::from(0); n_mod];
                for blk in 1..=seg_blks {
                    batch.run(l_gl);
                    let bit_hi_after = seg_start_step + blk * l_gl;
                    for i in 0..n_mod {
                        let shift = (dbits_vec[i] - bit_hi_after) as u32;
                        let wk = (d_vec[i].clone() >> shift).keep_bits(l_gl as u32);
                        w_sum[i] += wk;
                    }
                    if let Some((fc, fblk)) = fault_inject {
                        if !fault_done && fc < n_mod && fblk == cur_blk + blk - 1 {
                            let bad = (batch.read(4 * fc) ^ Integer::from(1)).modulo(&moduli[fc]);
                            batch.load(4 * fc, &bad);
                            fault_done = true;
                        }
                    }
                    if blk == 1 && seg_blks > 1 {
                        for i in 0..n_mod {
                            let u1 = batch.read_raw(4 * i);
                            batch.load_raw(4 * i + 2, &u1);
                        }
                    } else if blk < seg_blks {
                        for i in 0..n_mod {
                            batch.mul(4 * i + 2, 4 * i + 2, 4 * i);
                        }
                    }
                }

                let lhs_vals: Vec<Integer> = if seg_blks > 1 {
                    for i in 0..n_mod {
                        batch.mul(4 * i + 3, 4 * i + 2, 4 * i);
                    }
                    (0..n_mod).map(|i| batch.read(4 * i + 3)).collect()
                } else {
                    (0..n_mod).map(|i| batch.read(4 * i)).collect()
                };

                for i in 0..n_mod {
                    batch.load(4 * i + 3, &ckpt_vals[i]);
                    if seg_blks > 1 {
                        batch.mul(4 * i + 2, 4 * i + 2, 4 * i + 3);
                    } else {
                        batch.load(4 * i + 2, &ckpt_vals[i]);
                    }
                    let q_hi = w_sum[i].clone() >> (l_gl as u32);
                    if q_hi > 0 {
                        let b_pow = Integer::from(base).pow_mod(&q_hi, &moduli[i]).unwrap();
                        batch.load(4 * i + 3, &b_pow);
                        batch.mul(4 * i + 2, 4 * i + 2, 4 * i + 3);
                    }
                    let r_lo = w_sum[i].clone() & &mask_l;
                    batch.set_exponent_bits(4 * i, &zero, 0);
                    batch.set_exponent_bits(4 * i + 2, &r_lo, l_gl);
                }
                batch.run(l_gl);

                let mut any_fail = false;
                for i in 0..n_mod {
                    gl_checks[i] += 1;
                    if batch.read(4 * i + 2) != lhs_vals[i] {
                        any_fail = true;
                        gl_retries[i] += 1;
                    }
                }
                if !any_fail {
                    break;
                }
                attempt += 1;
                ensure!(
                    attempt <= gl.max_retries,
                    "Gerbicz-Li verification failed after {} retries at block {}..{}",
                    gl.max_retries,
                    cur_blk,
                    cur_blk + seg_blks
                );
            }
            cur_blk += seg_blks;
        }

        // Run remaining tail bits (< L for uniform sizes) on each candidate slot 4*i.
        let done_steps = min_full_blks * l_gl;
        for i in 0..n_mod {
            batch.set_exponent_bits(4 * i + 2, &zero, 0);
            let rem = dbits_vec[i] - done_steps;
            let tail = d_vec[i].clone().keep_bits(rem as u32);
            batch.set_exponent_bits(4 * i, &tail, rem);
        }
        while (0..n_mod).any(|i| batch.remaining(4 * i) > 0) {
            batch.run(chunk);
        }

        let is_prp = finish_strong_mr(&mut batch, moduli, &v2_vec, 4);
        return Ok((0..n_mod)
            .map(|i| PrpResult { is_prp: is_prp[i], v2: v2_vec[i], gl_checks: gl_checks[i], gl_retries: gl_retries[i] })
            .collect());
    }

    // Unchecked Strong-MR using 1 slot per modulus.
    let mut b = ModBatch::new(backend, moduli, base)?;
    for i in 0..n_mod {
        b.load(i, &Integer::from(1));
        b.set_exponent(i, &d_vec[i]);
    }
    while (0..n_mod).any(|i| b.remaining(i) > 0) {
        b.run(chunk);
    }
    let is_prp = finish_strong_mr(&mut b, moduli, &v2_vec, 1);
    Ok((0..n_mod)
        .map(|i| PrpResult { is_prp: is_prp[i], v2: v2_vec[i], gl_checks: 0, gl_retries: 0 })
        .collect())
}

fn finish_strong_mr<B: Backend>(batch: &mut ModBatch<B>, moduli: &[Integer], v2_vec: &[u32], stride: usize) -> Vec<bool> {
    let n_mod = moduli.len();
    let mut is_prp = vec![false; n_mod];
    let mut decided = vec![false; n_mod];
    for i in 0..n_mod {
        let xd = batch.read(stride * i);
        if xd == 1 || xd == moduli[i].clone() - 1u32 {
            is_prp[i] = true;
            decided[i] = true;
        }
    }
    let max_v2 = v2_vec.iter().copied().max().unwrap_or(0);
    for r in 1..max_v2 {
        let mut any = false;
        for i in 0..n_mod {
            if !decided[i] && r < v2_vec[i] {
                any = true;
                let s = stride * i;
                batch.mul(s, s, s);
                let xr = batch.read(s);
                if xr == moduli[i].clone() - 1u32 {
                    is_prp[i] = true;
                    decided[i] = true;
                } else if xr == 1 {
                    decided[i] = true;
                }
            }
        }
        if !any {
            break;
        }
    }
    is_prp
}
