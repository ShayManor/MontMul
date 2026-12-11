//! Core host math, Recip64 division, Bailey factorization, Shoup-31 norm-1 prime tables,
//! Winograd small-DFT constants, fast blocked `init_c_seq_fast`, and divide-and-conquer `eval_lbsf_dc`.

use super::{LbsfParams, ResolvedLbsfRing, SequenceModulus};
use anyhow::{Result, bail};
use rug::{Complete, Integer};
use std::collections::HashMap;

pub const MAX_K_MEGA: u32 = 2_097_152;
pub const CARRY_TILE_C: u32 = 1024;
pub const CARRY_PASS_C: u32 = 3;
pub const CARRY_TILE_S: u32 = 1024;
pub const CARRY_PASS_S: u32 = 4;

#[repr(C, align(8))]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct C32 {
    pub re: u32,
    pub im: u32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Default, Debug)]
pub struct TwC32S {
    pub re: u32,
    pub im: u32,
    pub re_sh: u32,
    pub im_sh: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct RealC31S {
    pub v: u32,
    pub v_sh: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct WinogradConsts {
    pub c8: RealC31S,
    pub c3_im: RealC31S,
    pub w5_cdh: RealC31S,
    pub w5_s1: RealC31S,
    pub w5_s2ms1: RealC31S,
    pub w5_s1ps2: RealC31S,
    pub w7_c0: RealC31S,
    pub w7_ca: RealC31S,
    pub w7_cb: RealC31S,
    pub w7_cab: RealC31S,
    pub w7_s0: RealC31S,
    pub w7_sa: RealC31S,
    pub w7_sb: RealC31S,
    pub w7_sab: RealC31S,
    pub w9_c1: RealC31S,
    pub w9_c2: RealC31S,
    pub w9_s1: RealC31S,
    pub w9_s2: RealC31S,
    pub w9_s3: RealC31S,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Recip64 {
    pub d: u64,
    pub m_64: u64,
    pub s2_64: i32,
    pub m_64_ex: u64,
    pub s_64_ex: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct MegaFoldParams {
    pub p_idx: u32,
    pub h: u32,
    pub w: u32,
    pub k_in: u32,
    pub fh: u64,
    pub lw: u64,
    pub fold_sign: i32,
    pub m_fold: u32,
    pub floor_2p_w: u32,
    pub c_a: i64,
    pub c_b: i64,
    pub f_sa: u64,
    pub f_wsa: u64,
    pub f_sb: u64,
    pub f_wsb: u64,
    pub recip: Recip64,
}

#[derive(Clone, Copy, Debug)]
pub struct BaileyFactor {
    pub k: u32,
    pub m: u32,
    pub r_rad: u32,
    pub n2: u32,
    pub k1: u32,
    pub k2: u32,
    pub n2_k1: u32,
    pub k1_idct: u32,
    pub k2_idct: u32,
    pub n2_k2idct: u32,
}

pub fn try_factor_bailey_k(k: u32) -> Option<BaileyFactor> {
    if k == 0 || k > MAX_K_MEGA {
        return None;
    }
    let mut tmp = k;
    while (tmp & 1) == 0 {
        tmp >>= 1;
    }
    let r_rad = tmp;
    if !matches!(r_rad, 1 | 3 | 5 | 7 | 9 | 15 | 21) {
        return None;
    }
    let n2 = k / r_rad;
    let log_n2 = n2.trailing_zeros();
    if log_n2 < 3 {
        return None;
    }
    let mut b = log_n2 / 2;
    if b > 10 {
        b = 10;
    }
    while log_n2 - b < 2 {
        b -= 1;
    }
    let mut k2 = 1u32 << b;
    let mut n2_k1 = 1u32 << (log_n2 - b);
    let mut k1 = r_rad * n2_k1;
    let k1_cap = if k <= 1_048_576 { 1024 } else { 2048 };
    while k1 > k1_cap && b < 10 && (log_n2 - b) > 2 {
        b += 1;
        k2 = 1u32 << b;
        n2_k1 = 1u32 << (log_n2 - b);
        k1 = r_rad * n2_k1;
    }
    if !(k1 <= 2048 && k2 <= 1024 && (k1 & 1) == 0) {
        return None;
    }
    let k1_idct = 2 * k2;
    let k2_idct = k1 / 2;
    let n2_k2idct = n2_k1 / 2;
    if !(k1_idct <= 2048 && k2_idct <= 1024 && n2_k2idct >= 1) {
        return None;
    }
    Some(BaileyFactor { k, m: 2 * k, r_rad, n2, k1, k2, n2_k1, k1_idct, k2_idct, n2_k2idct })
}

fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for &q in &[2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if n == q {
            return true;
        }
        if n.is_multiple_of(q) {
            return false;
        }
    }
    let mut d = n - 1;
    let s = d.trailing_zeros();
    d >>= s;
    for &a in &[2u64, 325, 9375, 28178, 450775, 9780504, 1795265022] {
        if a.is_multiple_of(n) {
            continue;
        }
        let (mut x, mut b, mut e) = (1u64, a % n, d);
        while e > 0 {
            if (e & 1) != 0 {
                x = ((x as u128 * b as u128) % n as u128) as u64;
            }
            b = ((b as u128 * b as u128) % n as u128) as u64;
            e >>= 1;
        }
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut ok = false;
        for _ in 1..s {
            x = ((x as u128 * x as u128) % n as u128) as u64;
            if x == n - 1 {
                ok = true;
                break;
            }
        }
        if !ok {
            return false;
        }
    }
    true
}

pub fn select_shoup31_primes(r_rad: u32, n2: u32, count: usize) -> Vec<u32> {
    let v_req = (63 - (n2 as u64).leading_zeros() as u64) + 4;
    let step = (r_rad as u64) << v_req;
    let mut out = Vec::with_capacity(count);
    let mut k = (1u64 << 31) / step;
    while k >= 1 && out.len() < count {
        let cand = k * step - 1;
        if (1u64 << 29) <= cand && cand < (1u64 << 31) && is_prime_u64(cand) {
            out.push(cand as u32);
        }
        k -= 1;
    }
    out
}

pub fn has_shoup31_primes(r_rad: u32, n2: u32, count: usize) -> bool {
    let ps = select_shoup31_primes(r_rad, n2, count);
    ps.len() == count && ps.windows(2).all(|w| w[0] > w[1]) && (ps[0] as u64) < 2 * (ps[1] as u64)
}

#[inline(always)]
pub fn add31(a: u32, b: u32, p: u32) -> u32 {
    let s = a + b;
    if s >= p { s - p } else { s }
}
#[inline(always)]
pub fn sub31(a: u32, b: u32, p: u32) -> u32 {
    if a >= b { a - b } else { a + p - b }
}
#[inline(always)]
pub fn neg31(a: u32, p: u32) -> u32 {
    if a == 0 { 0 } else { p - a }
}
#[inline(always)]
pub fn half31(a: u32, p: u32) -> u32 {
    if (a & 1) != 0 { (a + p) >> 1 } else { a >> 1 }
}
#[inline(always)]
pub fn mul_sh31(a: u32, w: u32, ws: u32, p: u32) -> u32 {
    let q = (((a as u64) * (ws as u64)) >> 32) as u32;
    let r = a.wrapping_mul(w).wrapping_sub(q.wrapping_mul(p));
    if r >= p { r.wrapping_sub(p) } else { r }
}
#[inline(always)]
pub fn mul_bar31(a: u32, b: u32, p: u32, inv64: u64) -> u32 {
    let prod = (a as u64) * (b as u64);
    let q = (((prod as u128) * (inv64 as u128)) >> 64) as u64;
    let mut r = (prod as u32).wrapping_sub((q as u32).wrapping_mul(p));
    if r >= p {
        r -= p;
    }
    if r >= p {
        r -= p;
    }
    r
}
#[inline(always)]
pub fn mod_u64_m31(x: u64, p: u32, inv64: u64) -> u32 {
    let q = (((x as u128) * (inv64 as u128)) >> 64) as u64;
    let mut r = x.wrapping_sub(q.wrapping_mul(p as u64));
    if r >= p as u64 {
        r -= p as u64;
    }
    if r >= p as u64 {
        r -= p as u64;
    }
    r as u32
}
#[inline(always)]
pub fn mod_i64_m31(x: i64, p: u32, inv64: u64) -> u32 {
    if x >= 0 {
        mod_u64_m31(x as u64, p, inv64)
    } else {
        let ax = x.unsigned_abs();
        let r = if ax < p as u64 { ax as u32 } else { mod_u64_m31(ax, p, inv64) };
        if r == 0 { 0 } else { p - r }
    }
}

pub fn pow_std(a: u32, mut e: u64, p: u32) -> u32 {
    let (mut r, mut b) = (1u64, (a % p) as u64);
    while e > 0 {
        if (e & 1) != 0 {
            r = (r * b) % p as u64;
        }
        b = (b * b) % p as u64;
        e >>= 1;
    }
    r as u32
}

pub fn cmul_std(a: C32, b: C32, p: u32) -> C32 {
    let (p64, ar, ai, br, bi) = (p as u64, a.re as u64, a.im as u64, b.re as u64, b.im as u64);
    let rr = (ar * br) % p64;
    let ii = (ai * bi) % p64;
    let ri = (ar * bi) % p64;
    let ir = (ai * br) % p64;
    C32 {
        re: if rr >= ii { (rr - ii) as u32 } else { (rr + p64 - ii) as u32 },
        im: ((ri + ir) % p64) as u32,
    }
}

pub fn cpow_std(mut a: C32, mut e: u64, p: u32) -> C32 {
    let mut r = C32 { re: 1, im: 0 };
    a.re %= p;
    a.im %= p;
    while e > 0 {
        if (e & 1) != 0 {
            r = cmul_std(r, a, p);
        }
        a = cmul_std(a, a, p);
        e >>= 1;
    }
    r
}

pub fn find_norm1_root_exact(p: u32, ord_target: u64) -> C32 {
    assert_eq!((p as u64 + 1) % ord_target, 0);
    let mut pf = Vec::new();
    let mut tmp = ord_target;
    let mut d = 2u64;
    while d * d <= tmp {
        if tmp.is_multiple_of(d) {
            pf.push(d);
            while tmp.is_multiple_of(d) {
                tmp /= d;
            }
        }
        d += 1;
    }
    if tmp > 1 {
        pf.push(tmp);
    }
    let cof = (p as u64 + 1) / ord_target;
    for x in 1u32..5000 {
        let u = cpow_std(C32 { re: x, im: 1 }, p as u64 - 1, p);
        let mut w = cpow_std(u, cof, p);
        let half = cpow_std(w, ord_target / 2, p);
        if half.re != p - 1 || half.im != 0 {
            continue;
        }
        let mut ok = true;
        for &q in &pf {
            if q == 2 {
                continue;
            }
            let t = cpow_std(w, ord_target / q, p);
            if t.re == 1 && t.im == 0 {
                ok = false;
                break;
            }
        }
        if ok {
            let qrt = cpow_std(w, ord_target / 4, p);
            if qrt.re == 0 && qrt.im == p - 1 && w.im != 0 {
                w.im = p - w.im;
            }
            assert_eq!(cpow_std(w, ord_target / 4, p).im, 1);
            return w;
        }
    }
    panic!("no norm-1 root for p={p}, ord={ord_target}");
}

pub fn build_winograd_consts(p: u32, wk_std: C32, k: u32) -> WinogradConsts {
    let enc = |v_std: u32| -> RealC31S {
        let v = v_std % p;
        RealC31S { v, v_sh: (((v as u64) << 32) / p as u64) as u32 }
    };
    let mut wc = WinogradConsts::default();
    let w8 = cpow_std(wk_std, (k / 8) as u64, p);
    assert_eq!(w8.re, w8.im);
    wc.c8 = enc(w8.re);
    if k.is_multiple_of(3) {
        wc.c3_im = enc(cpow_std(wk_std, (k / 3) as u64, p).im);
    }
    if k.is_multiple_of(5) {
        let w5 = cpow_std(wk_std, (k / 5) as u64, p);
        let w5_2 = cmul_std(w5, w5, p);
        let cd = sub31(w5.re, w5_2.re, p);
        wc.w5_cdh = enc(half31(cd, p));
        wc.w5_s1 = enc(w5.im);
        wc.w5_s2ms1 = enc(sub31(w5_2.im, w5.im, p));
        wc.w5_s1ps2 = enc(add31(w5.im, w5_2.im, p));
    }
    if k.is_multiple_of(7) {
        let w7 = cpow_std(wk_std, (k / 7) as u64, p);
        let w7_2 = cmul_std(w7, w7, p);
        let w7_3 = cmul_std(w7_2, w7, p);
        let inv3 = pow_std(3, p as u64 - 2, p);
        let inv6 = pow_std(6, p as u64 - 2, p);
        let alpha = ((w7.re as u64 + inv6 as u64) % p as u64) as u32;
        let beta = ((w7_2.re as u64 + inv6 as u64) % p as u64) as u32;
        wc.w7_c0 = enc(neg31(inv6, p));
        wc.w7_ca = enc(alpha);
        wc.w7_cb = enc(beta);
        wc.w7_cab = enc(sub31(alpha, beta, p));
        let s12 = ((w7.im as u64 + w7_2.im as u64) % p as u64) as u32;
        let s0 = ((sub31(s12, w7_3.im, p) as u64 * inv3 as u64) % p as u64) as u32;
        let sa = sub31(w7.im, s0, p);
        let sb = sub31(w7_2.im, s0, p);
        wc.w7_s0 = enc(s0);
        wc.w7_sa = enc(sa);
        wc.w7_sb = enc(sb);
        wc.w7_sab = enc(sub31(sa, sb, p));
    }
    if k.is_multiple_of(9) {
        let w9 = cpow_std(wk_std, (k / 9) as u64, p);
        let w9_2 = cmul_std(w9, w9, p);
        let w9_3 = cmul_std(w9_2, w9, p);
        wc.w9_c1 = enc(w9.re);
        wc.w9_c2 = enc(w9_2.re);
        wc.w9_s1 = enc(w9.im);
        wc.w9_s2 = enc(w9_2.im);
        wc.w9_s3 = enc(w9_3.im);
    }
    wc
}

pub fn make_tw_s(w_std: C32, p: u32) -> TwC32S {
    TwC32S {
        re: w_std.re,
        im: w_std.im,
        re_sh: (((w_std.re as u64) << 32) / p as u64) as u32,
        im_sh: (((w_std.im as u64) << 32) / p as u64) as u32,
    }
}

/// Exact 192-bit signed two's-complement word triplet matching the CUDA kernel's `i192_t`.
#[derive(Clone, Copy, Default, Debug)]
pub struct I192 {
    pub w0: u64,
    pub w1: u64,
    pub w2: i64,
}

impl I192 {
    pub fn from_i128_u64(a: i128, b: u64) -> Self {
        let lo_a = a as u128;
        let hi_a: i64 = if a < 0 { -1 } else { 0 };
        let abs_a = if a < 0 { (!lo_a).wrapping_add(1) } else { lo_a };
        let a0 = abs_a as u64;
        let a1 = (abs_a >> 64) as u64;
        let p0 = (a0 as u128) * (b as u128);
        let p1 = (a1 as u128) * (b as u128) + (p0 >> 64);
        let (mag0, mag1, mag2) = (p0 as u64, p1 as u64, (p1 >> 64) as i64);
        let _ = hi_a;
        if a < 0 {
            let w0 = (!mag0).wrapping_add(1);
            let c0 = if w0 == 0 { 1u64 } else { 0 };
            let w1 = (!mag1).wrapping_add(c0);
            let c1 = if c0 != 0 && w1 == 0 { 1i64 } else { 0 };
            let w2 = (!mag2).wrapping_add(c1);
            I192 { w0, w1, w2 }
        } else {
            I192 { w0: mag0, w1: mag1, w2: mag2 }
        }
    }

    pub fn add_assign(&mut self, p: I192) {
        let s0 = self.w0.wrapping_add(p.w0);
        let c0 = if s0 < self.w0 { 1u64 } else { 0 };
        let s1 = self.w1.wrapping_add(p.w1).wrapping_add(c0);
        let c1 = if s1 < self.w1 || (c0 != 0 && s1 == self.w1) { 1i64 } else { 0 };
        self.w0 = s0;
        self.w1 = s1;
        self.w2 = self.w2.wrapping_add(p.w2).wrapping_add(c1);
    }

    pub fn sub_assign(&mut self, p: I192) {
        let d0 = self.w0.wrapping_sub(p.w0);
        let br0 = if self.w0 < p.w0 { 1u64 } else { 0 };
        let sub1 = p.w1.wrapping_add(br0);
        let ovf1 = if sub1 < p.w1 { 1u64 } else { 0 };
        let d1 = self.w1.wrapping_sub(sub1);
        let br1 = if self.w1 < sub1 { 1u64 } else { 0 };
        self.w0 = d0;
        self.w1 = d1;
        self.w2 = self.w2.wrapping_sub(p.w2).wrapping_sub((ovf1 + br1) as i64);
    }

    pub fn shl1(self) -> Self {
        I192 {
            w0: self.w0 << 1,
            w1: (self.w1 << 1) | (self.w0 >> 63),
            w2: (self.w2 << 1) | ((self.w1 >> 63) as i64),
        }
    }
}

pub fn make_recip64(d: u64) -> Recip64 {
    let k = 64 - d.leading_zeros() as i32;
    let s_64 = 63 + k;
    let s2_64 = s_64 - 64;
    let s_64_ex = 62 + k;
    let dz = Integer::from(d);
    let qz = (Integer::from(1) << (s_64 as u32)) + (&dz - 1u32).complete();
    let qz = qz / &dz;
    let qz_ex = (Integer::from(1) << (s_64_ex as u32)) + (&dz - 1u32).complete();
    let qz_ex = qz_ex / &dz;
    Recip64 {
        d,
        m_64: qz.to_u64().unwrap(),
        s2_64,
        m_64_ex: qz_ex.to_u64().unwrap(),
        s_64_ex,
    }
}

#[inline(always)]
fn round_div_approx_128x64(acc: i128, r: &Recip64) -> i128 {
    let lo = acc as u64;
    let hi = (acc >> 64) as i64;
    let p0_hi = (((lo as u128) * (r.m_64 as u128)) >> 64) as u64;
    let p1 = (hi as i128) * (r.m_64 as i128);
    let bias = 1i128 << (r.s2_64 as u32 - 1);
    let sum = p1.wrapping_add(p0_hi as i128).wrapping_add(bias);
    let sh = r.s2_64 as u32;
    sum >> sh
}

#[inline(always)]
pub fn round_div_rem_128x64(acc: i128, r: &Recip64) -> (i128, i64) {
    let q0 = round_div_approx_128x64(acc, r);
    let rem = (acc as u64).wrapping_sub((q0 as u64).wrapping_mul(r.d)) as i64;
    let prod = (rem as i128) * (r.m_64_ex as i128);
    let sh = r.s_64_ex as u32;
    let b2 = 1i128 << (sh - 1);
    let corr = (prod.wrapping_add(b2) >> sh) as i64;
    let r_out = rem - corr * (r.d as i64);
    (q0 + corr as i128, r_out)
}

#[inline(always)]
pub fn round_div_rem_192x64(acc: I192, r: &Recip64) -> (i128, i64) {
    let top = ((acc.w2 as i128) << 64) | (acc.w1 as u128 as i128);
    let q_top = round_div_approx_128x64(top, r);
    let r_top = (top as u64).wrapping_sub((q_top as u64).wrapping_mul(r.d)) as i64;
    let low = ((r_top as i128) << 64) | (acc.w0 as u128 as i128);
    let (q2, rem) = round_div_rem_128x64(low, r);
    (((q_top as i64 as i128) << 64).wrapping_add(q2), rem)
}

#[derive(Clone, Debug)]
pub struct SeqConstsHost {
    pub is_lucas: bool,
    pub h: u32,
    pub w: u32,
    pub fh: u64,
    pub lh: u64,
    pub fw: u64,
    pub lw: u64,
    pub f_small: Vec<u64>,
    pub recip: Recip64,
}

impl SeqConstsHost {
    pub fn new(seq: SequenceModulus, h: u32) -> Self {
        assert_eq!(h & 1, 0, "half-sample fold requires even h (w = 4*k)");
        let w = 2 * h;
        let fh = crate::seq::fibonacci(h).to_u64().unwrap();
        let lh = crate::seq::lucas(h).to_u64().unwrap();
        let fw = crate::seq::fibonacci(w).to_u64().unwrap();
        let lw = crate::seq::lucas(w).to_u64().unwrap();
        let recip = make_recip64(lw);
        let f_small: Vec<u64> = (0..=w).map(|s| crate::seq::fibonacci(s).to_u64().unwrap()).collect();
        SeqConstsHost { is_lucas: seq.is_lucas(), h, w, fh, lh, fw, lw, f_small, recip }
    }

    pub fn fold_params(&self, p_idx: u32, k_in: u32) -> MegaFoldParams {
        let c_a = ((2 * p_idx + self.h) / self.w) as i64;
        let s_a = ((2 * p_idx + self.h) % self.w) as usize;
        let c_b = ((2 * p_idx + self.h - 1) / self.w) as i64;
        let s_b = (c_b * (self.w as i64) - (2 * p_idx as i64) + (self.h as i64)) as usize;
        MegaFoldParams {
            p_idx,
            h: self.h,
            w: self.w,
            k_in,
            fh: self.fh,
            lw: self.lw,
            fold_sign: if self.is_lucas { 1 } else { -1 },
            m_fold: p_idx / self.w + 1,
            floor_2p_w: (2 * p_idx) / self.w,
            c_a,
            c_b,
            f_sa: self.f_small[s_a],
            f_wsa: self.f_small[self.w as usize - s_a],
            f_sb: self.f_small[s_b],
            f_wsb: self.f_small[self.w as usize - s_b],
            recip: self.recip,
        }
    }
}

/// Fast blocked initialization `init_c_seq_fast`: O(K_in log K_in) time, self-verifying `rem == 0`.
pub fn init_c_seq_fast(seq: SequenceModulus, h: u32, k_in: u32) -> (Vec<i64>, Integer, Integer, Integer) {
    let p_idx = seq.index();
    let w = 2 * h;
    let fp = crate::seq::fibonacci(p_idx);
    let lp = crate::seq::lucas(p_idx);
    let fw_out = crate::seq::fibonacci(w);
    let lw = crate::seq::lucas(w);
    let lh = crate::seq::lucas(h);
    let n_out = if seq.is_lucas() { lp.clone() } else { fp.clone() };
    let fold_mod = if seq.is_lucas() { lp } else { 5u32 * fp };
    let prod = Integer::from(&fw_out * &lh);
    let z_int = prod.invert(&fold_mod).expect("gcd(F_w * L_h, mod) != 1");

    const B: usize = 256;
    if k_in as usize <= B * 2 {
        let mut r_vec = vec![Integer::from(0); k_in as usize];
        r_vec[0] = Integer::from(1);
        if k_in > 1 {
            r_vec[1] = (&lw - 1u32).complete();
        }
        for j in 2..k_in as usize {
            r_vec[j] = (&lw * &r_vec[j - 1] - &r_vec[j - 2]).complete();
        }
        let mut c = vec![0i64; k_in as usize];
        let mut rem = z_int;
        for j in (0..k_in as usize).rev() {
            let rj = &r_vec[j];
            let half = Integer::from(rj >> 1);
            let q: Integer = if rem >= 0 {
                Integer::from(&rem + &half) / rj
            } else {
                -(Integer::from(-&rem) + &half) / rj
            };
            let qi = q.to_i64().expect("c[j] fits i64");
            c[j] = qi;
            rem -= q * rj;
        }
        assert_eq!(rem, 0);
        return (c, n_out, fold_mod, fw_out);
    }

    let mut u = vec![Integer::from(0); B + 2];
    u[1] = Integer::from(1);
    for i in 2..=B + 1 {
        u[i] = (&lw * &u[i - 1] - &u[i - 2]).complete();
    }
    let n_blocks = (k_in as usize).div_ceil(B);
    let mut r_m = vec![Integer::from(0); n_blocks];
    let mut r_m1 = vec![Integer::from(0); n_blocks];
    r_m[0] = Integer::from(1);
    r_m1[0] = Integer::from(1);
    for blk in 1..n_blocks {
        let b1 = (&u[B] * &r_m1[blk - 1]).complete();
        r_m[blk] = (&u[B + 1] * &r_m[blk - 1] - &b1).complete();
        let b2 = (&u[B - 1] * &r_m1[blk - 1]).complete();
        r_m1[blk] = (&u[B] * &r_m[blk - 1] - &b2).complete();
    }

    let mut c = vec![0i64; k_in as usize];
    let mut rem = z_int;
    let pad_bits = B * (w as usize + 4) + 512;

    for blk in (0..n_blocks).rev() {
        let m = blk * B;
        let len = (k_in as usize - m).min(B);
        let m1_bits = r_m1[blk].significant_bits() as usize;
        let s = m1_bits.saturating_sub(pad_bits) as u32;
        let a0 = (&r_m[blk] >> s).complete();
        let a1 = (&r_m1[blk] >> s).complete();
        let mut r_hi = if rem >= 0 { (&rem >> s).complete() } else { -(Integer::from(-&rem) >> s) };

        let r_loc: Vec<Integer> = (0..len)
            .map(|i| {
                let rhs = (&u[i] * &a1).complete();
                (&u[i + 1] * &a0 - &rhs).complete()
            })
            .collect();
        let (mut x_acc, mut y_acc) = (Integer::from(0), Integer::from(0));
        for i in (0..len).rev() {
            let ri = &r_loc[i];
            let half = Integer::from(ri >> 1);
            let q: Integer = if r_hi >= 0 {
                Integer::from(&r_hi + &half) / ri
            } else {
                -(Integer::from(-&r_hi) + &half) / ri
            };
            let qi = q.to_i64().expect("c[m+i] fits i64");
            c[m + i] = qi;
            r_hi -= &q * ri;
            x_acc += &q * &u[i + 1];
            y_acc += &q * &u[i];
        }
        rem = rem - x_acc * &r_m[blk] + y_acc * &r_m1[blk];
    }
    assert_eq!(rem, 0);
    (c, n_out, fold_mod, fw_out)
}

/// Fast $O(\log p)$ Pisano period calculation of `v_2(N - 1)` mod `2^64`.
pub fn v2_minus1_pisano_u64(seq: SequenceModulus) -> u32 {
    let p_idx = seq.index();
    let (mut a, mut b) = (0u64, 1u64);
    for bit in (0..32).rev() {
        let c = a.wrapping_mul(b.wrapping_mul(2).wrapping_sub(a));
        let d = a.wrapping_mul(a).wrapping_add(b.wrapping_mul(b));
        a = c;
        b = d;
        if ((p_idx >> bit) & 1) != 0 {
            let e = a.wrapping_add(b);
            a = b;
            b = e;
        }
    }
    let n_m64 = if seq.is_lucas() { b.wrapping_mul(2).wrapping_sub(a) } else { a };
    assert!(n_m64 != 1 && (n_m64 & 1) == 1);
    n_m64.wrapping_sub(1).trailing_zeros()
}

pub fn eval_lbsf_naive(c: &[i64], h: u32, mod_: &Integer) -> Integer {
    if c.is_empty() {
        return Integer::from(0);
    }
    let w = 2 * h;
    let lh = crate::seq::lucas(h);
    let lw = crate::seq::lucas(w).modulo(mod_);
    let mut l_prev = lh.modulo(mod_);
    let mut l_curr = l_prev.clone();
    let mut acc = (Integer::from(c[0]) * &l_curr).modulo(mod_);
    for &cj in &c[1..] {
        let l_next = (&lw * &l_curr - &l_prev).complete().modulo(mod_);
        l_prev = l_curr;
        l_curr = l_next;
        if cj != 0 {
            acc = (acc + Integer::from(cj) * &l_curr).modulo(mod_);
        }
    }
    acc
}

/// Divide-and-conquer evaluation `sum c_j L_{h + j*w} mod mod_` (~`34×` faster than linear at `12M`).
pub fn eval_lbsf_dc(c: &[i64], h: u32, mod_: &Integer) -> Integer {
    if c.is_empty() {
        return Integer::from(0);
    }
    if c.len() <= 64 {
        return eval_lbsf_naive(c, h, mod_);
    }
    let w = 2 * h;
    let lh = crate::seq::lucas(h);
    let lw = crate::seq::lucas(w);

    #[derive(Clone)]
    struct TriU {
        um1: Integer,
        u0: Integer,
        up1: Integer,
    }

    let mut u_cache: HashMap<usize, TriU> = HashMap::new();
    let get_u = |k: usize, cache: &mut HashMap<usize, TriU>| -> TriU {
        if let Some(v) = cache.get(&k) {
            return v.clone();
        }
        let tri = if k == 0 {
            TriU { um1: Integer::from(0), u0: Integer::from(0), up1: Integer::from(1) }
        } else if k == 1 {
            TriU { um1: Integer::from(0), u0: Integer::from(1), up1: lw.clone() }
        } else {
            let (mut r00, mut r01, mut r10, mut r11) =
                (Integer::from(1), Integer::from(0), Integer::from(0), Integer::from(1));
            let (mut a00, mut a01, mut a10, mut a11) = (lw.clone(), Integer::from(-1), Integer::from(1), Integer::from(0));
            let mut e = k;
            while e > 0 {
                if (e & 1) != 0 {
                    let t00 = &r00 * &a00 + (&r01 * &a10).complete();
                    let t01 = &r00 * &a01 + (&r01 * &a11).complete();
                    let t10 = &r10 * &a00 + (&r11 * &a10).complete();
                    let t11 = &r10 * &a01 + (&r11 * &a11).complete();
                    r00 = t00;
                    r01 = t01;
                    r10 = t10;
                    r11 = t11;
                }
                e >>= 1;
                if e > 0 {
                    let s00 = &a00 * &a00 + (&a01 * &a10).complete();
                    let s01 = &a00 * &a01 + (&a01 * &a11).complete();
                    let s10 = &a10 * &a00 + (&a11 * &a10).complete();
                    let s11 = &a10 * &a01 + (&a11 * &a11).complete();
                    a00 = s00;
                    a01 = s01;
                    a10 = s10;
                    a11 = s11;
                }
            }
            TriU { um1: -r11, u0: r10, up1: r00 }
        };
        cache.insert(k, tri.clone());
        tri
    };

    let mut u_leaf = vec![Integer::from(0); 66];
    u_leaf[1] = Integer::from(1);
    for i in 2..=65 {
        u_leaf[i] = (&lw * &u_leaf[i - 1] - &u_leaf[i - 2]).complete();
    }

    fn solve(
        c: &[i64],
        l: usize,
        r: usize,
        u_leaf: &[Integer],
        u_cache: &mut HashMap<usize, TriU>,
        get_u: &dyn Fn(usize, &mut HashMap<usize, TriU>) -> TriU,
    ) -> (Integer, Integer) {
        let len = r - l;
        if len <= 64 {
            let (mut a, mut b) = (Integer::from(0), Integer::from(0));
            for i in 0..len {
                let v = c[l + i];
                if v != 0 {
                    a += v * &u_leaf[i + 1];
                    b += v * &u_leaf[i];
                }
            }
            return (a, b);
        }
        let mid = l + (len >> 1);
        let (la, lb) = solve(c, l, mid, u_leaf, u_cache, get_u);
        let (ra, rb) = solve(c, mid, r, u_leaf, u_cache, get_u);
        let ut = get_u(mid - l, u_cache);
        let a = la + &ra * &ut.up1 - (&rb * &ut.u0).complete();
        let b = lb + &ra * &ut.u0 - (&rb * &ut.um1).complete();
        (a, b)
    }

    let (ra, rb) = solve(c, 0, c.len(), &u_leaf, &mut u_cache, &get_u);
    let d = Integer::from(ra - rb).modulo(mod_);
    (d * (lh.modulo(mod_))).modulo(mod_)
}

/// Host precomputed Bailey + Shoup31 tables (shared by both CPU and GPU backends).
#[derive(Clone, Debug)]
pub struct ShoupBaileyTables {
    pub bf: BaileyFactor,
    pub nch: usize,
    pub p: Vec<u32>,
    pub inv64: Vec<u64>,
    pub r2_mod_p: Vec<u32>,
    pub crt_inv: Vec<u32>,
    pub crt_inv_sh: Vec<u32>,
    pub p01: u64,
    pub p01_hi: u64,
    pub p012_lo: u64,
    pub p012_hi: u64,
    pub q_prod: u128,
    pub q_half: u128,
    pub eta_2tab: u32,
    pub wc: Vec<WinogradConsts>,
    pub eta_m: Vec<TwC32S>,
    pub sc_2inv_k: Vec<u32>,
    pub sc_2inv_k_sh: Vec<u32>,
    pub inv2: Vec<u32>,
    pub inv2_sh: Vec<u32>,
    pub w_lo: Vec<Vec<TwC32S>>,
    pub w_hi: Vec<Vec<TwC32S>>,
    pub w_full: Vec<Vec<TwC32S>>,
    pub e0: Vec<Vec<TwC32S>>,
    pub e1: Vec<Vec<TwC32S>>,
    pub e2: Vec<Vec<TwC32S>>,
    pub e0_conj: Vec<Vec<TwC32S>>,
    pub e1_conj: Vec<Vec<TwC32S>>,
    pub e2_conj: Vec<Vec<TwC32S>>,
}

impl ShoupBaileyTables {
    pub fn new(params: &LbsfParams) -> Result<Self> {
        let nch = match params.ring {
            ResolvedLbsfRing::Shoup3x31 => 3,
            ResolvedLbsfRing::Shoup4x31 => 4,
        };
        let bf = try_factor_bailey_k(params.k_fft).ok_or_else(|| anyhow::anyhow!("cannot factor K={}", params.k_fft))?;
        let p = select_shoup31_primes(bf.r_rad, bf.n2, nch);
        if p.len() != nch {
            bail!("insufficient Shoup31 primes for r={} N2={}", bf.r_rad, bf.n2);
        }
        let inv64: Vec<u64> = p.iter().map(|&pi| (((1u128) << 64) / pi as u128) as u64).collect();
        let r2_mod_p: Vec<u32> = p.iter().map(|&pi| (((1u128) << 64) % pi as u128) as u32).collect();
        let mut q_prod = 1u128;
        for &pi in &p {
            q_prod *= pi as u128;
        }
        let q_half = q_prod >> 1;

        let p01 = p[0] as u64 * p[1] as u64;
        let (p012_lo, p012_hi) = if nch == 4 {
            let p012 = (p01 as u128) * (p[2] as u128);
            (p012 as u64, (p012 >> 64) as u64)
        } else {
            (0, 0)
        };
        let mut crt_inv = vec![1u32; nch];
        if nch == 3 {
            crt_inv[1] = pow_std(p[0] % p[1], (p[1] - 2) as u64, p[1]);
            crt_inv[2] = pow_std((p01 % p[2] as u64) as u32, (p[2] - 2) as u64, p[2]);
        } else {
            crt_inv[1] = pow_std(p[0] % p[1], (p[1] - 2) as u64, p[1]);
            crt_inv[2] = pow_std((p01 % p[2] as u64) as u32, (p[2] - 2) as u64, p[2]);
            let p012 = (p01 as u128) * (p[2] as u128);
            crt_inv[3] = pow_std((p012 % p[3] as u128) as u32, (p[3] - 2) as u64, p[3]);
        }
        let crt_inv_sh: Vec<u32> = (0..nch).map(|ch| (((crt_inv[ch] as u64) << 32) / p[ch] as u64) as u32).collect();

        let eta_2tab = if 16 * (bf.k as u64) <= (1u64 << 22) { 1 } else { 0 };
        let e01_len = if eta_2tab != 0 { 2048 } else { 256 };
        let e2_len = if eta_2tab != 0 { 2 } else { ((16 * bf.k as u64) >> 16) as usize + 2 };
        let b_w = 1024usize;
        let q_w = (bf.k as usize).div_ceil(b_w) + 1;

        let (mut wc, mut eta_m) = (Vec::with_capacity(nch), Vec::with_capacity(nch));
        let (mut sc_2inv_k, mut sc_2inv_k_sh) = (Vec::with_capacity(nch), Vec::with_capacity(nch));
        let (mut inv2, mut inv2_sh) = (Vec::with_capacity(nch), Vec::with_capacity(nch));
        let (mut w_lo, mut w_hi, mut w_full) = (Vec::new(), Vec::new(), Vec::new());
        let (mut e0, mut e1, mut e2) = (Vec::new(), Vec::new(), Vec::new());
        let (mut e0_conj, mut e1_conj, mut e2_conj) = (Vec::new(), Vec::new(), Vec::new());

        for ch in 0..nch {
            let pch = p[ch];
            let eta = find_norm1_root_exact(pch, 16 * bf.k as u64);
            let om = cpow_std(eta, 16, pch);
            wc.push(build_winograd_consts(pch, om, bf.k));
            eta_m.push(make_tw_s(cpow_std(eta, bf.m as u64, pch), pch));
            let sc = ((2 * pow_std(bf.k % pch, (pch - 2) as u64, pch) as u64) % pch as u64) as u32;
            sc_2inv_k.push(sc);
            sc_2inv_k_sh.push((((sc as u64) << 32) / pch as u64) as u32);
            let i2 = (pch + 1) >> 1;
            inv2.push(i2);
            inv2_sh.push((((i2 as u64) << 32) / pch as u64) as u32);

            let mut wl = Vec::with_capacity(b_w);
            let mut cur = C32 { re: 1, im: 0 };
            for _ in 0..b_w {
                wl.push(make_tw_s(cur, pch));
                cur = cmul_std(cur, om, pch);
            }
            w_lo.push(wl);

            let oms = cpow_std(om, b_w as u64, pch);
            let mut wh = Vec::with_capacity(q_w);
            let mut cur_hi = C32 { re: 1, im: 0 };
            for _ in 0..q_w {
                wh.push(make_tw_s(cur_hi, pch));
                cur_hi = cmul_std(cur_hi, oms, pch);
            }
            w_hi.push(wh);

            let mut wf = Vec::with_capacity(bf.k as usize);
            let mut cur = C32 { re: 1, im: 0 };
            for _ in 0..bf.k {
                wf.push(make_tw_s(cur, pch));
                cur = cmul_std(cur, om, pch);
            }
            w_full.push(wf);

            let mk_conj = |a: C32| make_tw_s(C32 { re: a.re, im: if a.im != 0 { pch - a.im } else { 0 } }, pch);
            let s0 = eta;
            let s1 = cpow_std(eta, if eta_2tab != 0 { 2048 } else { 256 }, pch);
            let s2 = cpow_std(eta, 65536, pch);
            let (mut v0, mut v1, mut v2) = (Vec::with_capacity(e01_len), Vec::with_capacity(e01_len), Vec::with_capacity(e2_len));
            let (mut v0c, mut v1c, mut v2c) = (Vec::with_capacity(e01_len), Vec::with_capacity(e01_len), Vec::with_capacity(e2_len));
            let (mut a0, mut b0, mut d0) = (C32 { re: 1, im: 0 }, C32 { re: 1, im: 0 }, C32 { re: 1, im: 0 });
            for _ in 0..e01_len {
                v0.push(make_tw_s(a0, pch));
                v0c.push(mk_conj(a0));
                a0 = cmul_std(a0, s0, pch);
                v1.push(make_tw_s(b0, pch));
                v1c.push(mk_conj(b0));
                b0 = cmul_std(b0, s1, pch);
            }
            for _ in 0..e2_len {
                v2.push(make_tw_s(d0, pch));
                v2c.push(mk_conj(d0));
                d0 = cmul_std(d0, s2, pch);
            }
            e0.push(v0);
            e1.push(v1);
            e2.push(v2);
            e0_conj.push(v0c);
            e1_conj.push(v1c);
            e2_conj.push(v2c);
        }

        Ok(ShoupBaileyTables {
            bf,
            nch,
            p,
            inv64,
            r2_mod_p,
            crt_inv,
            crt_inv_sh,
            p01,
            p01_hi: 0,
            p012_lo,
            p012_hi,
            q_prod,
            q_half,
            eta_2tab,
            wc,
            eta_m,
            sc_2inv_k,
            sc_2inv_k_sh,
            inv2,
            inv2_sh,
            w_lo,
            w_hi,
            w_full,
            e0,
            e1,
            e2,
            e0_conj,
            e1_conj,
            e2_conj,
        })
    }

    pub fn garner_signed(&self, r: &[u32]) -> i128 {
        if self.nch == 3 {
            let r0_m1 = if r[0] >= self.p[1] { r[0] - self.p[1] } else { r[0] };
            let t1 = mul_sh31(sub31(r[1], r0_m1, self.p[1]), self.crt_inv[1], self.crt_inv_sh[1], self.p[1]);
            let x01 = r[0] as u64 + self.p[0] as u64 * t1 as u64;
            let x01_m2 = mod_u64_m31(x01, self.p[2], self.inv64[2]);
            let t2 = mul_sh31(sub31(r[2], x01_m2, self.p[2]), self.crt_inv[2], self.crt_inv_sh[2], self.p[2]);
            let val = x01 as u128 + (self.p01 as u128) * (t2 as u128);
            if val > self.q_half { (val - self.q_prod) as i128 } else { val as i128 }
        } else {
            let r0_m1 = if r[0] >= self.p[1] { r[0] - self.p[1] } else { r[0] };
            let t1 = mul_sh31(sub31(r[1], r0_m1, self.p[1]), self.crt_inv[1], self.crt_inv_sh[1], self.p[1]);
            let x01 = r[0] as u64 + self.p[0] as u64 * t1 as u64;
            let x01_m2 = mod_u64_m31(x01, self.p[2], self.inv64[2]);
            let t2 = mul_sh31(sub31(r[2], x01_m2, self.p[2]), self.crt_inv[2], self.crt_inv_sh[2], self.p[2]);
            let v012 = x01 as u128 + (self.p01 as u128) * (t2 as u128);
            let v012_lo = v012 as u64;
            let v012_hi = (v012 >> 64) as u64;
            let hi_m3 = mod_u64_m31(v012_hi, self.p[3], self.inv64[3]) as u64;
            let lo_m3 = mod_u64_m31(v012_lo, self.p[3], self.inv64[3]) as u64;
            let v012_m3 = mod_u64_m31(hi_m3 * self.r2_mod_p[3] as u64 + lo_m3, self.p[3], self.inv64[3]);
            let t3 = mul_sh31(sub31(r[3], v012_m3, self.p[3]), self.crt_inv[3], self.crt_inv_sh[3], self.p[3]);
            let p012 = ((self.p012_hi as u128) << 64) | (self.p012_lo as u128);
            let val = v012 + p012 * (t3 as u128);
            if val > self.q_half { (val - self.q_prod) as i128 } else { val as i128 }
        }
    }
}

pub fn fold_at_j(j: u32, m_len: u32, fp: &MegaFoldParams, post_mul: u32, s_buf: &[i128]) -> I192 {
    let mut acc = I192::default();
    let add_or_sub = |acc: &mut I192, term: I192| {
        if fp.fold_sign < 0 {
            acc.sub_assign(term);
        } else {
            acc.add_assign(term);
        }
    };
    if j < fp.m_fold {
        acc.add_assign(I192::from_i128_u64(s_buf[j as usize], fp.fh));
    }
    if j + 1 < fp.m_fold {
        acc.add_assign(I192::from_i128_u64(s_buf[j as usize + 1], fp.fh));
    }
    let m_a0 = fp.c_a - j as i64;
    if m_a0 >= fp.m_fold as i64 && m_a0 <= fp.floor_2p_w as i64 && m_a0 < m_len as i64 {
        let sm = s_buf[m_a0 as usize];
        add_or_sub(&mut acc, I192::from_i128_u64(sm, fp.f_sa));
        if j == 0 {
            add_or_sub(&mut acc, I192::from_i128_u64(sm, fp.f_wsa));
        }
    }
    let m_a1 = fp.c_a - (j + 1) as i64;
    if m_a1 >= fp.m_fold as i64 && m_a1 <= fp.floor_2p_w as i64 && m_a1 < m_len as i64 {
        add_or_sub(&mut acc, I192::from_i128_u64(s_buf[m_a1 as usize], fp.f_wsa));
    }
    let m_b0 = fp.c_b + j as i64;
    if m_b0 >= fp.m_fold as i64 && (m_b0 as u64) * (fp.w as u64) > 2 * (fp.p_idx as u64) && m_b0 < m_len as i64 {
        let sm = s_buf[m_b0 as usize];
        add_or_sub(&mut acc, I192::from_i128_u64(sm, fp.f_sb));
        if j == 0 {
            add_or_sub(&mut acc, I192::from_i128_u64(sm, fp.f_wsb));
        }
    }
    let m_b1 = fp.c_b + (j + 1) as i64;
    if m_b1 >= fp.m_fold as i64 && (m_b1 as u64) * (fp.w as u64) > 2 * (fp.p_idx as u64) && m_b1 < m_len as i64 {
        add_or_sub(&mut acc, I192::from_i128_u64(s_buf[m_b1 as usize], fp.f_wsb));
    }
    if post_mul == 1 {
        acc = acc.shl1();
    } else if post_mul == 2 {
        let doubled = acc.shl1();
        acc.add_assign(doubled);
    }
    acc
}
