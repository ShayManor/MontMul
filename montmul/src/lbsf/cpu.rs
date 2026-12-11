//! Pure-Rust CPU Half-Sample LBSF engine using the exact 4-phase Bailey `sqrt(K)`
//! `DCT-IV -> Square -> DCT-II` algorithm and `Shoup31` RNS arithmetic. Serves both as a fast
//! standalone CPU backend and as the bit-exact reference authority for [`super::gpu::LbsfGpu`].

use super::math::{
    C32, I192, MegaFoldParams, SeqConstsHost, ShoupBaileyTables, TwC32S, WinogradConsts, add31, eval_lbsf_dc,
    fold_at_j, half31, init_c_seq_fast, mod_i64_m31, mul_bar31, mul_sh31, neg31, round_div_rem_128x64,
    round_div_rem_192x64, sub31, v2_minus1_pisano_u64,
};
use super::{LbsfOptions, LbsfParams, LbsfReport, ResolvedLbsfRing, SequenceModulus, select_params};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use rug::{Complete, Integer};
use std::time::Instant;

#[derive(Clone, Copy)]
struct OpsS31 {
    p: u32,
    inv64: u64,
}

impl OpsS31 {
    #[inline(always)]
    fn add(self, a: C32, b: C32) -> C32 {
        C32 { re: add31(a.re, b.re, self.p), im: add31(a.im, b.im, self.p) }
    }
    #[inline(always)]
    fn sub(self, a: C32, b: C32) -> C32 {
        C32 { re: sub31(a.re, b.re, self.p), im: sub31(a.im, b.im, self.p) }
    }
    #[inline(always)]
    fn neg(self, a: C32) -> C32 {
        C32 { re: neg31(a.re, self.p), im: neg31(a.im, self.p) }
    }
    #[inline(always)]
    fn conj(self, a: C32) -> C32 {
        C32 { re: a.re, im: neg31(a.im, self.p) }
    }
    #[inline(always)]
    fn half(self, a: C32) -> C32 {
        C32 { re: half31(a.re, self.p), im: half31(a.im, self.p) }
    }
    #[inline(always)]
    fn mul_i(self, a: C32) -> C32 {
        C32 { re: neg31(a.im, self.p), im: a.re }
    }
    #[inline(always)]
    fn mul_neg_i(self, a: C32) -> C32 {
        C32 { re: a.im, im: neg31(a.re, self.p) }
    }
    #[inline(always)]
    fn mul_real(self, a: C32, c: super::math::RealC31S) -> C32 {
        C32 { re: mul_sh31(a.re, c.v, c.v_sh, self.p), im: mul_sh31(a.im, c.v, c.v_sh, self.p) }
    }
    #[inline(always)]
    fn mul_tw(self, a: C32, w: TwC32S) -> C32 {
        let r1 = mul_sh31(a.re, w.re, w.re_sh, self.p);
        let r2 = mul_sh31(a.im, w.im, w.im_sh, self.p);
        let i1 = mul_sh31(a.re, w.im, w.im_sh, self.p);
        let i2 = mul_sh31(a.im, w.re, w.re_sh, self.p);
        C32 { re: sub31(r1, r2, self.p), im: add31(i1, i2, self.p) }
    }
    #[inline(always)]
    fn mul_val(self, a: C32, b: C32) -> C32 {
        let ac = mul_bar31(a.re, b.re, self.p, self.inv64);
        let bd = mul_bar31(a.im, b.im, self.p, self.inv64);
        let abcd = mul_bar31(add31(a.re, a.im, self.p), add31(b.re, b.im, self.p), self.p, self.inv64);
        C32 { re: sub31(ac, bd, self.p), im: sub31(abcd, add31(ac, bd, self.p), self.p) }
    }
    #[inline(always)]
    fn sq_val(self, a: C32) -> C32 {
        let r2 = mul_bar31(a.re, a.re, self.p, self.inv64);
        let i2 = mul_bar31(a.im, a.im, self.p, self.inv64);
        let ri = mul_bar31(a.re, a.im, self.p, self.inv64);
        C32 { re: sub31(r2, i2, self.p), im: add31(ri, ri, self.p) }
    }
}

#[inline(always)]
fn omega_mul_cpu(tab: &ShoupBaileyTables, op: OpsS31, ch: usize, a: C32, exp_signed: i64) -> C32 {
    let k = tab.bf.k as i64;
    let mut e = if exp_signed < 0 { exp_signed + k } else { exp_signed };
    if e >= k {
        e -= k;
    }
    if e == 0 {
        return a;
    }
    op.mul_tw(a, tab.w_full[ch][e as usize])
}

#[inline(always)]
fn eta_pos_mul_cpu(tab: &ShoupBaileyTables, op: OpsS31, ch: usize, e: u64, mut cur: C32, conj_eta: bool) -> C32 {
    let t0 = if conj_eta { &tab.e0_conj[ch] } else { &tab.e0[ch] };
    let t1 = if conj_eta { &tab.e1_conj[ch] } else { &tab.e1[ch] };
    if tab.eta_2tab != 0 {
        let a0 = (e & 2047) as usize;
        let b0 = ((e >> 11) & 2047) as usize;
        if a0 != 0 {
            cur = op.mul_tw(cur, t0[a0]);
        }
        if b0 != 0 {
            cur = op.mul_tw(cur, t1[b0]);
        }
        return cur;
    }
    let t2 = if conj_eta { &tab.e2_conj[ch] } else { &tab.e2[ch] };
    let a0 = (e & 255) as usize;
    let b0 = ((e >> 8) & 255) as usize;
    let c0 = (e >> 16) as usize;
    if a0 != 0 {
        cur = op.mul_tw(cur, t0[a0]);
    }
    if b0 != 0 {
        cur = op.mul_tw(cur, t1[b0]);
    }
    if c0 != 0 {
        cur = op.mul_tw(cur, t2[c0]);
    }
    cur
}

fn bfly_r4(op: OpsS31, inv: bool, x0: C32, x1: C32, x2: C32, x3: C32) -> (C32, C32, C32, C32) {
    let (t0, t1, t2, t3) = (op.add(x0, x2), op.sub(x0, x2), op.add(x1, x3), op.sub(x1, x3));
    let it3 = if inv { op.mul_neg_i(t3) } else { op.mul_i(t3) };
    (op.add(t0, t2), op.add(t1, it3), op.sub(t0, t2), op.sub(t1, it3))
}

fn mul_w8_opt(op: OpsS31, inv: bool, a: C32, k_pow: usize, c8: super::math::RealC31S) -> C32 {
    let eff = if inv { 8 - k_pow } else { k_pow };
    let ap = op.add(C32 { re: a.re, im: 0 }, C32 { re: a.im, im: 0 }).re;
    let am = op.sub(C32 { re: a.re, im: 0 }, C32 { re: a.im, im: 0 }).re;
    match eff {
        1 => op.mul_real(C32 { re: am, im: ap }, c8),
        3 => op.mul_real(C32 { re: neg31(ap, op.p), im: am }, c8),
        5 => op.mul_real(C32 { re: sub31(a.im, a.re, op.p), im: neg31(ap, op.p) }, c8),
        _ => op.mul_real(C32 { re: ap, im: sub31(a.im, a.re, op.p) }, c8),
    }
}

fn bfly_r8(op: OpsS31, inv: bool, x: [C32; 8], c8: super::math::RealC31S) -> [C32; 8] {
    let (e0, e1, e2, e3) = bfly_r4(op, inv, x[0], x[2], x[4], x[6]);
    let (o0, o1, o2, o3) = bfly_r4(op, inv, x[1], x[3], x[5], x[7]);
    let tw1 = mul_w8_opt(op, inv, o1, 1, c8);
    let tw2 = if inv { op.mul_neg_i(o2) } else { op.mul_i(o2) };
    let tw3 = mul_w8_opt(op, inv, o3, 3, c8);
    [
        op.add(e0, o0),
        op.add(e1, tw1),
        op.add(e2, tw2),
        op.add(e3, tw3),
        op.sub(e0, o0),
        op.sub(e1, tw1),
        op.sub(e2, tw2),
        op.sub(e3, tw3),
    ]
}

fn dft3(op: OpsS31, wc: &WinogradConsts, x0: &mut C32, x1: &mut C32, x2: &mut C32, inv: bool) {
    let s12 = op.add(*x1, *x2);
    let d12 = op.sub(*x1, *x2);
    let y0 = op.add(*x0, s12);
    let t1 = op.sub(*x0, op.half(s12));
    let id12 = if inv { op.mul_neg_i(d12) } else { op.mul_i(d12) };
    let t2 = op.mul_real(id12, wc.c3_im);
    *x0 = y0;
    *x1 = op.add(t1, t2);
    *x2 = op.sub(t1, t2);
}

fn dft5(op: OpsS31, wc: &WinogradConsts, x: &mut [C32], inv: bool) {
    let (a1, b1) = (op.add(x[1], x[4]), op.sub(x[1], x[4]));
    let (a2, b2) = (op.add(x[2], x[3]), op.sub(x[2], x[3]));
    let (sa, da) = (op.add(a1, a2), op.sub(a1, a2));
    let x0 = op.add(x[0], sa);
    let t1 = op.sub(x[0], op.half(op.half(sa)));
    let m2 = op.mul_real(da, wc.w5_cdh);
    let (r1, r2) = (op.add(t1, m2), op.sub(t1, m2));
    let ib1 = if inv { op.mul_neg_i(b1) } else { op.mul_i(b1) };
    let ib2 = if inv { op.mul_neg_i(b2) } else { op.mul_i(b2) };
    let m3 = op.mul_real(op.add(ib1, ib2), wc.w5_s1);
    let m4 = op.mul_real(ib2, wc.w5_s2ms1);
    let m5 = op.mul_real(ib1, wc.w5_s1ps2);
    let (im1, im2) = (op.add(m3, m4), op.sub(m5, m3));
    x[0] = x0;
    x[1] = op.add(r1, im1);
    x[4] = op.sub(r1, im1);
    x[2] = op.add(r2, im2);
    x[3] = op.sub(r2, im2);
}

fn dft7(op: OpsS31, wc: &WinogradConsts, x: &mut [C32], inv: bool) {
    let (a1, b1) = (op.add(x[1], x[6]), op.sub(x[1], x[6]));
    let (a2, b2) = (op.add(x[2], x[5]), op.sub(x[2], x[5]));
    let (a3, b3) = (op.add(x[3], x[4]), op.sub(x[3], x[4]));
    let sa = op.add(a1, op.add(a2, a3));
    let x0 = op.add(x[0], sa);
    let p0 = op.add(x[0], op.mul_real(sa, wc.w7_c0));
    let (u, v) = (op.sub(a1, a3), op.sub(a2, a3));
    let (p1, p2, p3) = (op.mul_real(u, wc.w7_ca), op.mul_real(v, wc.w7_cb), op.mul_real(op.add(u, v), wc.w7_cab));
    let r1 = op.add(p0, op.add(p1, p2));
    let r2 = op.sub(op.add(p0, p1), op.add(p3, op.add(p2, p2)));
    let r3 = op.add(p0, op.sub(op.add(p3, p2), op.add(p1, p1)));
    let bb1 = if inv { op.mul_neg_i(b1) } else { op.mul_i(b1) };
    let bb2 = if inv { op.mul_neg_i(b2) } else { op.mul_i(b2) };
    let bb3 = op.neg(if inv { op.mul_neg_i(b3) } else { op.mul_i(b3) });
    let q0 = op.mul_real(op.add(bb1, op.add(bb2, bb3)), wc.w7_s0);
    let (bu, bv) = (op.sub(bb1, bb3), op.sub(bb2, bb3));
    let (q1, q2, q3) = (op.mul_real(bu, wc.w7_sa), op.mul_real(bv, wc.w7_sb), op.mul_real(op.add(bu, bv), wc.w7_sab));
    let i1 = op.add(q0, op.add(q1, q2));
    let i2 = op.sub(op.add(q0, q1), op.add(q3, op.add(q2, q2)));
    let i3 = op.neg(op.add(q0, op.sub(op.add(q3, q2), op.add(q1, q1))));
    x[0] = x0;
    x[1] = op.add(r1, i1);
    x[6] = op.sub(r1, i1);
    x[2] = op.add(r2, i2);
    x[5] = op.sub(r2, i2);
    x[3] = op.add(r3, i3);
    x[4] = op.sub(r3, i3);
}

fn dft9(op: OpsS31, wc: &WinogradConsts, x: &mut [C32], inv: bool) {
    let (a1, b1) = (op.add(x[1], x[8]), op.sub(x[1], x[8]));
    let (a2, b2) = (op.add(x[2], x[7]), op.sub(x[2], x[7]));
    let (a3, b3) = (op.add(x[3], x[6]), op.sub(x[3], x[6]));
    let (a4, b4) = (op.add(x[4], x[5]), op.sub(x[4], x[5]));
    let sa124 = op.add(a1, op.add(a2, a4));
    let x0 = op.add(x[0], op.add(sa124, a3));
    let x0_ha3 = op.sub(x[0], op.half(a3));
    let r1 = op.add(x0_ha3, op.add(op.mul_real(op.sub(a1, a4), wc.w9_c1), op.mul_real(op.sub(a2, a4), wc.w9_c2)));
    let r2 = op.add(x0_ha3, op.add(op.mul_real(op.sub(a1, a2), wc.w9_c2), op.mul_real(op.sub(a4, a2), wc.w9_c1)));
    let r4 = op.add(x0_ha3, op.add(op.mul_real(op.sub(a2, a1), wc.w9_c1), op.mul_real(op.sub(a4, a1), wc.w9_c2)));
    let r3 = op.sub(op.add(x[0], a3), op.half(sa124));
    let ib1 = if inv { op.mul_neg_i(b1) } else { op.mul_i(b1) };
    let ib2 = if inv { op.mul_neg_i(b2) } else { op.mul_i(b2) };
    let ib3 = if inv { op.mul_neg_i(b3) } else { op.mul_i(b3) };
    let ib4 = if inv { op.mul_neg_i(b4) } else { op.mul_i(b4) };
    let s3b3 = op.mul_real(ib3, wc.w9_s3);
    let im1 = op.add(s3b3, op.add(op.mul_real(op.sub(ib1, ib4), wc.w9_s1), op.mul_real(op.add(ib2, ib4), wc.w9_s2)));
    let im2 = op.sub(op.sub(op.mul_real(op.add(ib1, ib2), wc.w9_s2), op.mul_real(op.add(ib2, ib4), wc.w9_s1)), s3b3);
    let im4 = op.add(s3b3, op.sub(op.mul_real(op.sub(ib1, ib4), wc.w9_s2), op.mul_real(op.add(ib1, ib2), wc.w9_s1)));
    let im3 = op.mul_real(op.add(op.sub(ib1, ib2), ib4), wc.w9_s3);
    x[0] = x0;
    x[1] = op.add(r1, im1);
    x[8] = op.sub(r1, im1);
    x[2] = op.add(r2, im2);
    x[7] = op.sub(r2, im2);
    x[3] = op.add(r3, im3);
    x[6] = op.sub(r3, im3);
    x[4] = op.add(r4, im4);
    x[5] = op.sub(r4, im4);
}

fn dft_r_slice(op: OpsS31, wc: &WinogradConsts, s: &mut [C32], k2: usize, n2_sub: usize, r: usize, inv: bool) {
    let mut v = [C32::default(); 21];
    for n1 in 0..r {
        v[n1] = s[n1 * n2_sub + k2];
    }
    match r {
        3 => {
            let (mut x0, mut x1, mut x2) = (v[0], v[1], v[2]);
            dft3(op, wc, &mut x0, &mut x1, &mut x2, inv);
            v[0] = x0;
            v[1] = x1;
            v[2] = x2;
        }
        5 => dft5(op, wc, &mut v[..5], inv),
        7 => dft7(op, wc, &mut v[..7], inv),
        9 => dft9(op, wc, &mut v[..9], inv),
        15 => {
            let mut g = [[C32::default(); 5]; 3];
            for a in 0..3 {
                for b in 0..5 {
                    g[a][b] = v[(5 * a + 3 * b) % 15];
                }
                dft5(op, wc, &mut g[a], inv);
            }
            for b in 0..5 {
                let (mut g0, mut g1, mut g2) = (g[0][b], g[1][b], g[2][b]);
                dft3(op, wc, &mut g0, &mut g1, &mut g2, inv);
                g[0][b] = g0;
                g[1][b] = g1;
                g[2][b] = g2;
                for a in 0..3 {
                    v[(10 * a + 6 * b) % 15] = g[a][b];
                }
            }
        }
        21 => {
            let mut g = [[C32::default(); 7]; 3];
            for a in 0..3 {
                for b in 0..7 {
                    g[a][b] = v[(7 * a + 3 * b) % 21];
                }
                dft7(op, wc, &mut g[a], inv);
            }
            for b in 0..7 {
                let (mut g0, mut g1, mut g2) = (g[0][b], g[1][b], g[2][b]);
                dft3(op, wc, &mut g0, &mut g1, &mut g2, inv);
                g[0][b] = g0;
                g[1][b] = g1;
                g[2][b] = g2;
                for a in 0..3 {
                    v[(7 * a + 15 * b) % 21] = g[a][b];
                }
            }
        }
        _ => unreachable!(),
    }
    for k1 in 0..r {
        s[k1 * n2_sub + k2] = v[k1];
    }
}

fn ntt_pow2_r8_cpu(tab: &ShoupBaileyTables, op: OpsS31, ch: usize, s: &mut [C32], n2: usize, sign: i32) {
    let log_n = n2.trailing_zeros();
    for i in 0..n2 {
        let j = (i as u32).reverse_bits() >> (32 - log_n);
        if (i as u32) < j {
            s.swap(i, j as usize);
        }
    }
    const BR3: [usize; 8] = [0, 4, 2, 6, 1, 5, 3, 7];
    const BR2: [usize; 4] = [0, 2, 1, 3];
    let wc = &tab.wc[ch];
    let stride_k = (tab.bf.k as usize) >> log_n;
    let mut m = 1usize;
    let mut log_m = 0u32;
    while m * 8 <= n2 {
        let step = (n2 >> (log_m + 3)) * stride_k;
        for start in (0..n2).step_by(8 * m) {
            for j in 0..m {
                let mut x = [C32::default(); 8];
                x[0] = s[start + j];
                for t in 1..8 {
                    let raw = s[start + j + (BR3[t] << log_m)];
                    let ex = (j * t * step) as i64;
                    x[t] = if j == 0 { raw } else { omega_mul_cpu(tab, op, ch, raw, if sign > 0 { ex } else { -ex }) };
                }
                let y = bfly_r8(op, sign < 0, x, wc.c8);
                for t in 0..8 {
                    s[start + j + (t << log_m)] = y[t];
                }
            }
        }
        m <<= 3;
        log_m += 3;
    }
    if m * 4 == n2 {
        let step = stride_k;
        for start in (0..n2).step_by(4 * m) {
            for j in 0..m {
                let mut x = [C32::default(); 4];
                x[0] = s[start + j];
                for t in 1..4 {
                    let raw = s[start + j + (BR2[t] << log_m)];
                    let ex = (j * t * step) as i64;
                    x[t] = if j == 0 { raw } else { omega_mul_cpu(tab, op, ch, raw, if sign > 0 { ex } else { -ex }) };
                }
                let (y0, y1, y2, y3) = bfly_r4(op, sign < 0, x[0], x[1], x[2], x[3]);
                s[start + j] = y0;
                s[start + j + m] = y1;
                s[start + j + 2 * m] = y2;
                s[start + j + 3 * m] = y3;
            }
        }
    } else if m * 2 == n2 {
        let step = stride_k;
        for start in (0..n2).step_by(2 * m) {
            for j in 0..m {
                let u = s[start + j];
                let mut v = s[start + j + m];
                if j != 0 {
                    let ex = (j * step) as i64;
                    v = omega_mul_cpu(tab, op, ch, v, if sign > 0 { ex } else { -ex });
                }
                s[start + j] = op.add(u, v);
                s[start + j + m] = op.sub(u, v);
            }
        }
    }
}

fn ntt_mixed_cpu(tab: &ShoupBaileyTables, op: OpsS31, ch: usize, s: &mut [C32], r_rad: usize, n2_sub: usize, sign: i32) {
    if r_rad == 1 {
        ntt_pow2_r8_cpu(tab, op, ch, s, n2_sub, sign);
        return;
    }
    for n1 in 0..r_rad {
        ntt_pow2_r8_cpu(tab, op, ch, &mut s[n1 * n2_sub..(n1 + 1) * n2_sub], n2_sub, sign);
    }
    let step_l = (tab.bf.k as usize) / (r_rad * n2_sub);
    let wc = &tab.wc[ch];
    for k2 in 0..n2_sub {
        if k2 != 0 {
            for n1 in 1..r_rad {
                let idx = n1 * n2_sub + k2;
                let ex = (n1 * k2 * step_l) as i64;
                s[idx] = omega_mul_cpu(tab, op, ch, s[idx], if sign > 0 { ex } else { -ex });
            }
        }
        dft_r_slice(op, wc, s, k2, n2_sub, r_rad, sign < 0);
    }
}

/// Scratch buffers for zero-allocation stepping on one CPU candidate.
pub struct LbsfCpuSlot {
    pub seq: SequenceModulus,
    pub params: LbsfParams,
    pub fp: MegaFoldParams,
    pub c: Vec<i64>,
    pub s_buf: Vec<i128>,
    work_a: Vec<Vec<C32>>,
    work_b: Vec<Vec<C32>>,
    s_fold: Vec<I192>,
}

impl LbsfCpuSlot {
    pub fn new(seq: SequenceModulus, params: LbsfParams, tab: &ShoupBaileyTables) -> (Self, Integer, Integer, Integer, u32) {
        let sc = SeqConstsHost::new(seq, params.h);
        let (c, n_mod, fold_mod, fw) = init_c_seq_fast(seq, params.h, params.k_in);
        let v2 = v2_minus1_pisano_u64(seq);
        let fp = sc.fold_params(seq.index(), params.k_in);
        let k = tab.bf.k as usize;
        let m = tab.bf.m as usize;
        let slot = LbsfCpuSlot {
            seq,
            params,
            fp,
            c,
            s_buf: vec![0i128; m],
            work_a: vec![vec![C32::default(); k]; tab.nch],
            work_b: vec![vec![C32::default(); k]; tab.nch],
            s_fold: vec![I192::default(); params.k_in as usize],
        };
        (slot, n_mod, fold_mod, fw, v2)
    }

    fn forward_col_and_row(&mut self, c_src: &[i64], work: &mut [Vec<C32>], tab: &ShoupBaileyTables) {
        let bf = &tab.bf;
        let (k1, k2, m, r_rad, n2_k1) =
            (bf.k1 as usize, bf.k2 as usize, bf.m as usize, bf.r_rad as usize, bf.n2_k1 as usize);
        let k_in = self.params.k_in as usize;
        let mut s_tile = vec![C32::default(); k1];
        for ch in 0..tab.nch {
            let op = OpsS31 { p: tab.p[ch], inv64: tab.inv64[ch] };
            for n2 in 0..k2 {
                for p_idx in 0..k1 {
                    let n1_sub = p_idx / n2_k1;
                    let n2_sub = p_idx % n2_k1;
                    let idx = n2_sub * r_rad + n1_sub;
                    let n = idx * k2 + n2;
                    let ire = 2 * n;
                    let iim = m - 1 - 2 * n;
                    let re = mod_i64_m31(if ire < k_in { c_src[ire] } else { 0 }, op.p, op.inv64);
                    let im = mod_i64_m31(if iim < k_in { c_src[iim] } else { 0 }, op.p, op.inv64);
                    s_tile[p_idx] = eta_pos_mul_cpu(tab, op, ch, 4 * n as u64, C32 { re, im }, true);
                }
                ntt_mixed_cpu(tab, op, ch, &mut s_tile, r_rad, n2_k1, -1);
                for k1_i in 0..k1 {
                    work[ch][k1_i * k2 + n2] = omega_mul_cpu(tab, op, ch, s_tile[k1_i], -((n2 * k1_i) as i64));
                }
            }
        }
    }

    fn phase2_and_3(&mut self, work_b: Option<&[Vec<C32>]>, tab: &ShoupBaileyTables) {
        let bf = &tab.bf;
        let (k, m, k1, k2) = (bf.k as usize, bf.m as usize, bf.k1 as usize, bf.k2 as usize);
        let (k1_idct, k2_idct, r_rad, n2_k2i) =
            (bf.k1_idct as usize, bf.k2_idct as usize, bf.r_rad as usize, bf.n2_k2idct as usize);
        let log_k2 = k2.trailing_zeros();

        let mut e_buf = vec![C32::default(); k2];
        let mut o_buf = vec![C32::default(); k2];
        let mut full_buf = vec![C32::default(); k1_idct];
        for ch in 0..tab.nch {
            let op = OpsS31 { p: tab.p[ch], inv64: tab.inv64[ch] };
            for r in 0..k2_idct {
                for k2_i in 0..k2 {
                    e_buf[k2_i] = self.work_a[ch][2 * r * k2 + k2_i];
                    o_buf[k2_i] = self.work_a[ch][(2 * r + 1) * k2 + k2_i];
                }
                ntt_pow2_r8_cpu(tab, op, ch, &mut e_buf, k2, -1);
                ntt_pow2_r8_cpu(tab, op, ch, &mut o_buf, k2, -1);
                if let Some(wb) = work_b {
                    let mut e_b = vec![C32::default(); k2];
                    let mut o_b = vec![C32::default(); k2];
                    for k2_i in 0..k2 {
                        e_b[k2_i] = wb[ch][2 * r * k2 + k2_i];
                        o_b[k2_i] = wb[ch][(2 * r + 1) * k2 + k2_i];
                    }
                    ntt_pow2_r8_cpu(tab, op, ch, &mut e_b, k2, -1);
                    ntt_pow2_r8_cpu(tab, op, ch, &mut o_b, k2, -1);
                    for k2_i in 0..k2 {
                        let kev = k2_i * k1 + 2 * r;
                        let kod = kev + 1;
                        let zea = eta_pos_mul_cpu(tab, op, ch, 4 * kev as u64 + 1, e_buf[k2_i], true);
                        let zoa = eta_pos_mul_cpu(tab, op, ch, 4 * kod as u64 + 1, o_buf[k2_i], true);
                        let zeb = eta_pos_mul_cpu(tab, op, ch, 4 * kev as u64 + 1, e_b[k2_i], true);
                        let zob = eta_pos_mul_cpu(tab, op, ch, 4 * kod as u64 + 1, o_b[k2_i], true);
                        full_buf[k2_i] = C32 {
                            re: mul_bar31(zea.re, zeb.re, op.p, op.inv64),
                            im: mul_bar31(zoa.re, zob.re, op.p, op.inv64),
                        };
                        full_buf[k2 + k2_i] = C32 {
                            re: mul_bar31(zea.im, zeb.im, op.p, op.inv64),
                            im: mul_bar31(zoa.im, zob.im, op.p, op.inv64),
                        };
                    }
                } else {
                    for k2_i in 0..k2 {
                        let kev = k2_i * k1 + 2 * r;
                        let kod = kev + 1;
                        let ze = eta_pos_mul_cpu(tab, op, ch, 4 * kev as u64 + 1, e_buf[k2_i], true);
                        let zo = eta_pos_mul_cpu(tab, op, ch, 4 * kod as u64 + 1, o_buf[k2_i], true);
                        full_buf[k2_i] = C32 {
                            re: mul_bar31(ze.re, ze.re, op.p, op.inv64),
                            im: mul_bar31(zo.re, zo.re, op.p, op.inv64),
                        };
                        full_buf[k2 + k2_i] = C32 {
                            re: mul_bar31(ze.im, ze.im, op.p, op.inv64),
                            im: mul_bar31(zo.im, zo.im, op.p, op.inv64),
                        };
                    }
                }
                ntt_pow2_r8_cpu(tab, op, ch, &mut full_buf, k1_idct, 1);
                for q1 in 0..k1_idct {
                    let dst = ((2 * r + (q1 >> log_k2)) << log_k2) + (q1 & (k2 - 1));
                    self.work_a[ch][dst] = omega_mul_cpu(tab, op, ch, full_buf[q1], (r * q1) as i64);
                }
            }
        }

        let w_idx = |q1: usize, row: usize| ((2 * row + (q1 >> log_k2)) << log_k2) + (q1 & (k2 - 1));
        let mut pa = vec![vec![C32::default(); k2_idct]; tab.nch];
        let mut pb = vec![vec![C32::default(); k2_idct]; tab.nch];
        let lim_q2 = if (k2_idct & 1) != 0 { k2_idct / 2 + 1 } else { k2_idct / 2 };

        for q1 in 0..=k1_idct / 2 {
            let pq1 = if q1 == 0 { 0 } else { k1_idct - q1 };
            for ch in 0..tab.nch {
                let op = OpsS31 { p: tab.p[ch], inv64: tab.inv64[ch] };
                for p_idx in 0..k2_idct {
                    let n1_sub = p_idx / n2_k2i;
                    let n2_sub = p_idx % n2_k2i;
                    let row = n2_sub * r_rad + n1_sub;
                    pa[ch][p_idx] = self.work_a[ch][w_idx(q1, row)];
                    if pq1 != q1 {
                        pb[ch][p_idx] = self.work_a[ch][w_idx(pq1, row)];
                    }
                }
                ntt_mixed_cpu(tab, op, ch, &mut pa[ch], r_rad, n2_k2i, 1);
                if pq1 != q1 {
                    ntt_mixed_cpu(tab, op, ch, &mut pb[ch], r_rad, n2_k2i, 1);
                }
            }
            for q2 in 0..k2_idct {
                let mm = q2 * k1_idct + q1;
                if mm == 0 {
                    let mut v0 = [0u32; 4];
                    let mut vk = [0u32; 4];
                    for ch in 0..tab.nch {
                        let op = OpsS31 { p: tab.p[ch], inv64: tab.inv64[ch] };
                        let a0 = pa[ch][0];
                        v0[ch] = mul_sh31(add31(a0.re, a0.im, op.p), tab.sc_2inv_k[ch], tab.sc_2inv_k_sh[ch], op.p);
                        let vkt = op.mul_tw(C32 { re: sub31(a0.re, a0.im, op.p), im: 0 }, tab.eta_m[ch]);
                        vk[ch] = mul_sh31(vkt.re, tab.sc_2inv_k[ch], tab.sc_2inv_k_sh[ch], op.p);
                    }
                    self.s_buf[0] = tab.garner_signed(&v0[..tab.nch]);
                    self.s_buf[k] = tab.garner_signed(&vk[..tab.nch]);
                    continue;
                }
                if q1 == 0 && q2 > k2_idct / 2 {
                    continue;
                }
                if q1 == k1_idct / 2 && q2 >= lim_q2 {
                    continue;
                }
                let pm = k - mm;
                let pq2 = if q1 == 0 { k2_idct - q2 } else { k2_idct - 1 - q2 };
                let do_flip = mm != pm;
                let (mut re0, mut im0, mut re1, mut im1) = ([0u32; 4], [0u32; 4], [0u32; 4], [0u32; 4]);
                for ch in 0..tab.nch {
                    let op = OpsS31 { p: tab.p[ch], inv64: tab.inv64[ch] };
                    let a = pa[ch][q2];
                    let b = if pq1 == q1 { pa[ch][pq2] } else { pb[ch][pq2] };
                    let e2 = eta_pos_mul_cpu(tab, op, ch, 2 * mm as u64, C32 { re: 1, im: 0 }, false);
                    let e8 = op.sq_val(op.sq_val(e2));
                    {
                        let wyc = op.conj(b);
                        let e = C32 {
                            re: mul_sh31(add31(a.re, wyc.re, op.p), tab.inv2[ch], tab.inv2_sh[ch], op.p),
                            im: mul_sh31(add31(a.im, wyc.im, op.p), tab.inv2[ch], tab.inv2_sh[ch], op.p),
                        };
                        let d = C32 { re: sub31(a.re, wyc.re, op.p), im: sub31(a.im, wyc.im, op.p) };
                        let o = C32 {
                            re: mul_sh31(d.im, tab.inv2[ch], tab.inv2_sh[ch], op.p),
                            im: mul_sh31(neg31(d.re, op.p), tab.inv2[ch], tab.inv2_sh[ch], op.p),
                        };
                        let p_val = op.mul_val(op.add(e, op.mul_val(o, e8)), e2);
                        re0[ch] = mul_sh31(p_val.re, tab.sc_2inv_k[ch], tab.sc_2inv_k_sh[ch], op.p);
                        im0[ch] = mul_sh31(p_val.im, tab.sc_2inv_k[ch], tab.sc_2inv_k_sh[ch], op.p);
                    }
                    if do_flip {
                        let wyc = op.conj(a);
                        let e = C32 {
                            re: mul_sh31(add31(b.re, wyc.re, op.p), tab.inv2[ch], tab.inv2_sh[ch], op.p),
                            im: mul_sh31(add31(b.im, wyc.im, op.p), tab.inv2[ch], tab.inv2_sh[ch], op.p),
                        };
                        let d = C32 { re: sub31(b.re, wyc.re, op.p), im: sub31(b.im, wyc.im, op.p) };
                        let o = C32 {
                            re: mul_sh31(d.im, tab.inv2[ch], tab.inv2_sh[ch], op.p),
                            im: mul_sh31(neg31(d.re, op.p), tab.inv2[ch], tab.inv2_sh[ch], op.p),
                        };
                        let e8f = C32 { re: neg31(e8.re, op.p), im: e8.im };
                        let p_val = op.mul_tw(op.mul_val(op.add(e, op.mul_val(o, e8f)), op.conj(e2)), tab.eta_m[ch]);
                        re1[ch] = mul_sh31(p_val.re, tab.sc_2inv_k[ch], tab.sc_2inv_k_sh[ch], op.p);
                        im1[ch] = mul_sh31(p_val.im, tab.sc_2inv_k[ch], tab.sc_2inv_k_sh[ch], op.p);
                    }
                }
                self.s_buf[mm] = tab.garner_signed(&re0[..tab.nch]);
                self.s_buf[m - mm] = tab.garner_signed(&im0[..tab.nch]);
                if do_flip {
                    self.s_buf[pm] = tab.garner_signed(&re1[..tab.nch]);
                    self.s_buf[m - pm] = tab.garner_signed(&im1[..tab.nch]);
                }
            }
        }
    }

    fn fold_and_carry(&mut self, dst: &mut [i64], post_mul: u32, tab: &ShoupBaileyTables) {
        let k_in = self.params.k_in as usize;
        let m = tab.bf.m;
        for j in 0..k_in {
            self.s_fold[j] = fold_at_j(j as u32, m, &self.fp, post_mul, &self.s_buf);
        }
        let mut qs = vec![0i128; k_in];
        for pass in 0..self.params.cpass {
            for j in 0..k_in {
                let (q, rem) = if pass == 0 && self.params.ring == ResolvedLbsfRing::Shoup4x31 {
                    round_div_rem_192x64(self.s_fold[j], &self.fp.recip)
                } else {
                    let lo128 = ((self.s_fold[j].w1 as i128) << 64) | (self.s_fold[j].w0 as u128 as i128);
                    round_div_rem_128x64(lo128, &self.fp.recip)
                };
                qs[j] = q;
                let rem128 = rem as i128;
                self.s_fold[j] = I192 {
                    w0: rem128 as u64,
                    w1: (rem128 >> 64) as u64,
                    w2: if rem < 0 { -1 } else { 0 },
                };
            }
            for j in 0..k_in {
                let addv = if j == 0 {
                    qs[0].wrapping_add(if k_in > 1 { qs[1] } else { 0 })
                } else {
                    qs[j - 1].wrapping_add(if j + 1 < k_in { qs[j + 1] } else { 0 })
                };
                let cur128 = ((self.s_fold[j].w1 as i128) << 64) | (self.s_fold[j].w0 as u128 as i128);
                let sum = cur128.wrapping_add(addv);
                self.s_fold[j] = I192 {
                    w0: sum as u64,
                    w1: (sum >> 64) as u64,
                    w2: if sum < 0 { -1 } else { 0 },
                };
            }
        }
        for j in 0..k_in {
            dst[j] = self.s_fold[j].w0 as i64;
        }
    }

    pub fn step_square(&mut self, bit: u32, base: u32, tab: &ShoupBaileyTables) {
        let mut wa = std::mem::take(&mut self.work_a);
        let c_snap = self.c.clone();
        self.forward_col_and_row(&c_snap, &mut wa, tab);
        self.work_a = wa;
        self.phase2_and_3(None, tab);
        let post_mul = if bit == 0 {
            0
        } else if base == 2 {
            1
        } else {
            2
        };
        let mut out = std::mem::take(&mut self.c);
        self.fold_and_carry(&mut out, post_mul, tab);
        self.c = out;
    }

    pub fn mul_vec(&mut self, dst: &mut Vec<i64>, a: &[i64], b: &[i64], tab: &ShoupBaileyTables) {
        let mut wa = std::mem::take(&mut self.work_a);
        let mut wb = std::mem::take(&mut self.work_b);
        self.forward_col_and_row(a, &mut wa, tab);
        self.forward_col_and_row(b, &mut wb, tab);
        self.work_a = wa;
        self.work_b = wb;
        let wb_ref = std::mem::take(&mut self.work_b);
        self.phase2_and_3(Some(&wb_ref), tab);
        self.work_b = wb_ref;
        dst.resize(self.params.k_in as usize, 0);
        self.fold_and_carry(dst, 0, tab);
    }
}

/// CPU runner for [`SequenceModulus`].
pub struct LbsfCpu;

impl LbsfCpu {
    pub fn run_prp(seq: SequenceModulus, opts: &LbsfOptions) -> Result<LbsfReport> {
        Self::run_prp_with_fault_injection(seq, opts, None)
    }

    #[doc(hidden)]
    pub fn run_prp_with_fault_injection(
        seq: SequenceModulus,
        opts: &LbsfOptions,
        inject_fault_step: Option<usize>,
    ) -> Result<LbsfReport> {
        ensure!(opts.base == 2 || opts.base == 3, "LBSF supports base 2 or 3, got {}", opts.base);
        let params = select_params(seq, opts.ring)?;
        let tab = ShoupBaileyTables::new(&params)?;
        let t0 = Instant::now();

        let (mut slot, n_mod, fold_mod, fw, v2) = LbsfCpuSlot::new(seq, params, &tab);
        let c_one = slot.c.clone();
        let exp = Integer::from(&n_mod - 1u32);
        let nbits = exp.significant_bits();
        let total_steps = (nbits - v2) as usize;

        let mut gl_checks = 0u32;
        let mut gl_retries = 0u32;
        let mut cur_step = 0usize;
        let mut fault_done = false;

        if let Some(gl) = opts.gerbicz_li {
            ensure!(gl.block_steps > 0 && gl.blocks_per_check >= 2, "GL requires L > 0 and B >= 2");
            let seg_len = gl.block_steps * gl.blocks_per_check;
            let full_segs = total_steps / seg_len;
            let n_segs = if (total_steps - full_segs * seg_len) / gl.block_steps >= 2 {
                full_segs + 1
            } else {
                full_segs
            };
            let mask_l = (Integer::from(1) << (gl.block_steps as u32)) - 1u32;

            for sg in 0..n_segs {
                let n_blks = if sg < full_segs {
                    gl.blocks_per_check
                } else {
                    (total_steps - cur_step) / gl.block_steps
                };
                let seg_start = cur_step;
                let ckpt_c = slot.c.clone();
                let mut attempt = 0u32;

                loop {
                    slot.c.copy_from_slice(&ckpt_c);
                    cur_step = seg_start;
                    let mut w_sum = Integer::from(0);
                    let mut q_vec = Vec::new();
                    let mut tmp_vec = Vec::new();

                    for blk in 1..=n_blks {
                        let mut wk = Integer::from(0);
                        for _ in 0..gl.block_steps {
                            let bit = exp.get_bit(nbits - 1 - cur_step as u32) as u32;
                            wk <<= 1;
                            wk += bit;
                            slot.step_square(bit, opts.base, &tab);
                            cur_step += 1;
                            if !fault_done && inject_fault_step == Some(cur_step) {
                                slot.c[2] ^= 1;
                                fault_done = true;
                            }
                        }
                        w_sum += &wk;
                        if blk == 1 {
                            q_vec = slot.c.clone();
                        } else if blk < n_blks {
                            slot.mul_vec(&mut tmp_vec, &q_vec, &slot.c.clone(), &tab);
                            std::mem::swap(&mut q_vec, &mut tmp_vec);
                        }
                    }

                    // LHS = Q * U_B
                    let mut lhs = Vec::new();
                    slot.mul_vec(&mut lhs, &q_vec, &slot.c.clone(), &tab);
                    let lhs_val = eval_lbsf_dc(&lhs, params.h, &fold_mod).modulo(&n_mod);

                    // RHS = (Q * U_0 * base^{q_hi})^{2^L} * base^{r_lo}
                    let mut rhs_c = Vec::new();
                    slot.mul_vec(&mut rhs_c, &q_vec, &ckpt_c, &tab);
                    let q_hi = (w_sum.clone() >> (gl.block_steps as u32)).to_u32().unwrap();
                    let r_lo = w_sum & &mask_l;

                    if q_hi > 0 {
                        let mut c_2q = c_one.clone();
                        let top = 31 - q_hi.leading_zeros() as i32;
                        std::mem::swap(&mut slot.c, &mut c_2q);
                        for b in (0..=top).rev() {
                            slot.step_square((q_hi >> b) & 1, opts.base, &tab);
                        }
                        std::mem::swap(&mut slot.c, &mut c_2q);
                        let mut prod = Vec::new();
                        slot.mul_vec(&mut prod, &rhs_c, &c_2q, &tab);
                        rhs_c = prod;
                    }

                    let mut saved_c = slot.c.clone();
                    slot.c = rhs_c;
                    for b in (0..gl.block_steps).rev() {
                        let bit = r_lo.get_bit(b as u32) as u32;
                        slot.step_square(bit, opts.base, &tab);
                    }
                    let rhs_val = eval_lbsf_dc(&slot.c, params.h, &fold_mod).modulo(&n_mod);
                    std::mem::swap(&mut slot.c, &mut saved_c);

                    gl_checks += 1;
                    if lhs_val == rhs_val {
                        break;
                    }
                    gl_retries += 1;
                    attempt += 1;
                    ensure!(
                        attempt <= gl.max_retries,
                        "LBSF Gerbicz-Li verification failed after {} retries at step {seg_start}..{cur_step}",
                        gl.max_retries
                    );
                }
            }
        }

        while cur_step < total_steps {
            let bit = exp.get_bit(nbits - 1 - cur_step as u32) as u32;
            slot.step_square(bit, opts.base, &tab);
            cur_step += 1;
        }

        let eval_residue = |c: &[i64]| (eval_lbsf_dc(c, params.h, &fold_mod) * &fw).modulo(&n_mod);
        let xd = eval_residue(&slot.c);
        let mut is_prp = false;
        if opts.strong_mr {
            if xd == 1 || xd == (&n_mod - 1u32).complete() {
                is_prp = true;
            } else {
                let nm1 = (&n_mod - 1u32).complete();
                for _ in 1..v2 {
                    slot.step_square(0, opts.base, &tab);
                    let xr = eval_residue(&slot.c);
                    if xr == nm1 {
                        is_prp = true;
                        break;
                    }
                    if xr == 1 {
                        break;
                    }
                }
            }
        } else {
            let mut cur = xd;
            for _ in 0..v2 {
                cur = (&cur * &cur).complete().modulo(&n_mod);
            }
            is_prp = cur == 1;
        }

        Ok(LbsfReport {
            seq,
            params,
            nbits,
            v2,
            is_prp,
            gl_checks,
            gl_retries,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        })
    }
}

pub fn run_prp_cpu(seq: SequenceModulus, opts: &LbsfOptions) -> Result<LbsfReport> {
    LbsfCpu::run_prp(seq, opts)
}

pub fn run_prp_batch_cpu(seqs: &[SequenceModulus], opts: &LbsfOptions) -> Result<Vec<LbsfReport>> {
    seqs.par_iter().map(|&s| LbsfCpu::run_prp(s, opts)).collect()
}
