//! Pure `cuda-oxide` (`#[no_std]`) GPU kernels for the 4×31 Shoup Half-Sample LBSF engine.
//!
//! Direct port of the RTX 5090 (`sm_120`) `S4` 4-phase Bailey kernels (`DCT-IV -> Square/Mul ->
//! DCT-II -> Half-Sample Fold + CPASS=3 Signed-Digit Carry`) using `cuda_device` primitives and
//! `DynamicSharedArray` (no `nvcc` / `.cu` dependency).

use cuda_device::{DynamicSharedArray, kernel, launch_bounds, ptx_asm, thread};

pub const LBSF_MAX_K: u32 = 2_097_152;
pub const LBSF_MAX_SMEM_512: usize = 528;
pub const LBSF_MAX_SMEM_1K: usize = 1056;
pub const LBSF_MAX_SMEM_2K: usize = 2112;
pub const LBSF_CARRY_TILE: u32 = 1024;
pub const LBSF_CARRY_PASS: u32 = 3;

#[inline(always)]
unsafe fn umul32hi(a: u32, b: u32) -> u32 {
    let r: u32;
    unsafe {
        ptx_asm!("mul.hi.u32 %0, %1, %2;", out("=r") r, in("r") a, in("r") b);
    }
    r
}

#[inline(always)]
unsafe fn umul64hi(a: u64, b: u64) -> u64 {
    let r: u64;
    unsafe {
        ptx_asm!("mul.hi.u64 %0, %1, %2;", out("=l") r, in("l") a, in("l") b);
    }
    r
}

#[inline(always)]
unsafe fn brev32(x: u32) -> u32 {
    let r: u32;
    unsafe {
        ptx_asm!("brev.b32 %0, %1;", out("=r") r, in("r") x);
    }
    r
}

#[inline(always)]
unsafe fn ld_cg_i64(p: *const i64) -> i64 {
    let r: u64;
    unsafe {
        ptx_asm!("ld.global.cg.u64 %0, [%1];", out("=l") r, in("l") p, clobber("memory"));
    }
    r as i64
}

#[inline(always)]
unsafe fn ld_cg_c32(p: *const C32) -> C32 {
    let (re, im): (u32, u32);
    unsafe {
        ptx_asm!("ld.global.cg.v2.u32 {%0, %1}, [%2];", out("=r") re, out("=r") im, in("l") p, clobber("memory"));
    }
    C32 { re, im }
}

#[inline(always)]
unsafe fn ld_cg_i128(p: *const I128) -> I128 {
    let (lo, hi): (u64, u64);
    unsafe {
        ptx_asm!("ld.global.cg.v2.u64 {%0, %1}, [%2];", out("=l") lo, out("=l") hi, in("l") p, clobber("memory"));
    }
    I128 { lo, hi: hi as i64 }
}

// ============================================================================
// ABI Structs (byte-for-byte identical to host `src/lbsf/math.rs` & `gpu.rs`)
// ============================================================================

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct C32 {
    pub re: u32,
    pub im: u32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct TwC32S {
    pub re: u32,
    pub im: u32,
    pub re_sh: u32,
    pub im_sh: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RealC31S {
    pub v: u32,
    pub v_sh: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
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
#[derive(Clone, Copy)]
pub struct Recip64 {
    pub d: u64,
    pub m_64: u64,
    pub s2_64: i32,
    pub m_64_ex: u64,
    pub s_64_ex: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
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

#[repr(C)]
#[derive(Clone, Copy)]
pub struct I128 {
    pub lo: u64,
    pub hi: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct I192 {
    pub w0: u64,
    pub w1: u64,
    pub w2: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BaileyViewS4 {
    pub k: u32,
    pub m: u32,
    pub r_rad: u32,
    pub k1: u32,
    pub k2: u32,
    pub log_k2: u32,
    pub n2_k1: u32,
    pub log_n2_k1: u32,
    pub k1_idct: u32,
    pub k2_idct: u32,
    pub n2_k2_idct: u32,
    pub log_n2_k2_idct: u32,
    pub b_w: u32,
    pub q_w: u32,
    pub eta_2tab: u32,
    pub use_w_full: u32,
    pub p: [u32; 4],
    pub inv64: [u64; 4],
    pub r2_mod_p: [u32; 4],
    pub crt_inv: [u32; 4],
    pub crt_inv_sh: [u32; 4],
    pub p01: u64,
    pub p012_lo: u64,
    pub p012_hi: u64,
    pub q4_lo: u64,
    pub q4_hi: u64,
    pub q4_half_lo: u64,
    pub q4_half_hi: u64,
    pub wc: [WinogradConsts; 4],
    pub eta_m: [TwC32S; 4],
    pub sc_2inv_k: [u32; 4],
    pub sc_2inv_k_sh: [u32; 4],
    pub inv2: [u32; 4],
    pub inv2_sh: [u32; 4],
    pub w_lo: [*const TwC32S; 4],
    pub w_hi: [*const TwC32S; 4],
    pub w_full: [*const TwC32S; 4],
    pub e0: [*const TwC32S; 4],
    pub e1: [*const TwC32S; 4],
    pub e2: [*const TwC32S; 4],
    pub e0_conj: [*const TwC32S; 4],
    pub e1_conj: [*const TwC32S; 4],
    pub e2_conj: [*const TwC32S; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LbsfBatchSlot {
    pub c: *mut i64,
    pub w: [*mut C32; 4],
    pub s_buf: *mut I128,
    pub fp: MegaFoldParams,
    pub exp_words: *const u64,
    pub start_bit: u32,
    pub k_in: u32,
}

const _: () = assert!(core::mem::size_of::<C32>() == 8);
const _: () = assert!(core::mem::size_of::<TwC32S>() == 16);
const _: () = assert!(core::mem::size_of::<WinogradConsts>() == 152);
const _: () = assert!(core::mem::size_of::<Recip64>() == 40);
const _: () = assert!(core::mem::size_of::<MegaFoldParams>() == 136);
const _: () = assert!(core::mem::size_of::<I128>() == 16);
const _: () = assert!(core::mem::size_of::<I192>() == 24);
const _: () = assert!(core::mem::size_of::<BaileyViewS4>() == 1248);
const _: () = assert!(core::mem::size_of::<LbsfBatchSlot>() == 200);

// ============================================================================
// 128-bit & 192-bit Signed Arithmetic + Recip64 Signed Rounding Division
// ============================================================================

#[inline(always)]
fn i128_from_i64(x: i64) -> I128 {
    I128 { lo: x as u64, hi: if x < 0 { -1 } else { 0 } }
}

#[inline(always)]
fn i128_add(a: I128, b: I128) -> I128 {
    let lo = a.lo.wrapping_add(b.lo);
    let carry = if lo < a.lo { 1 } else { 0 };
    I128 { lo, hi: a.hi.wrapping_add(b.hi).wrapping_add(carry) }
}

#[inline(always)]
unsafe fn i128_mul_i64_u64(a: i64, b: u64) -> I128 {
    let neg = a < 0;
    let aa = if neg { (-(a.wrapping_add(1)) as u64).wrapping_add(1) } else { a as u64 };
    let lo = aa.wrapping_mul(b);
    let hi = unsafe { umul64hi(aa, b) };
    if neg {
        let nlo = 0u64.wrapping_sub(lo);
        let br = if lo != 0 { 1i64 } else { 0 };
        I128 { lo: nlo, hi: -(hi as i64) - br }
    } else {
        I128 { lo, hi: hi as i64 }
    }
}

#[inline(always)]
fn i192_zero() -> I192 {
    I192 { w0: 0, w1: 0, w2: 0 }
}

#[inline(always)]
fn i192_shl1(a: I192) -> I192 {
    I192 {
        w0: a.w0 << 1,
        w1: (a.w1 << 1) | (a.w0 >> 63),
        w2: (a.w2 << 1) | ((a.w1 >> 63) as i64),
    }
}

#[inline(always)]
unsafe fn i192_mul_i128_u64(a: I128, b: u64) -> I192 {
    let p0_lo = a.lo.wrapping_mul(b);
    let p0_hi = unsafe { umul64hi(a.lo, b) };
    let p1 = unsafe { i128_mul_i64_u64(a.hi, b) };
    let w1 = p0_hi.wrapping_add(p1.lo);
    let c = if w1 < p0_hi { 1i64 } else { 0 };
    I192 { w0: p0_lo, w1, w2: p1.hi.wrapping_add(c) }
}

#[inline(always)]
fn i192_add_inplace(acc: &mut I192, p: I192) {
    let s0 = acc.w0.wrapping_add(p.w0);
    let c0 = if s0 < acc.w0 { 1u64 } else { 0 };
    let s1 = acc.w1.wrapping_add(p.w1).wrapping_add(c0);
    let c1 = if s1 < acc.w1 || (c0 != 0 && s1 == acc.w1) { 1i64 } else { 0 };
    acc.w0 = s0;
    acc.w1 = s1;
    acc.w2 = acc.w2.wrapping_add(p.w2).wrapping_add(c1);
}

#[inline(always)]
fn i192_sub_inplace(acc: &mut I192, p: I192) {
    let d0 = acc.w0.wrapping_sub(p.w0);
    let br0 = if acc.w0 < p.w0 { 1u64 } else { 0 };
    let sub1 = p.w1.wrapping_add(br0);
    let ovf1 = if sub1 < p.w1 { 1u64 } else { 0 };
    let d1 = acc.w1.wrapping_sub(sub1);
    let br1 = if acc.w1 < sub1 { 1u64 } else { 0 };
    acc.w0 = d0;
    acc.w1 = d1;
    acc.w2 = acc.w2.wrapping_sub(p.w2).wrapping_sub((ovf1 + br1) as i64);
}

#[inline(always)]
unsafe fn round_div_approx_128x64(acc: I128, r: &Recip64) -> I128 {
    let p0_hi = unsafe { umul64hi(acc.lo, r.m_64) };
    let p1 = unsafe { i128_mul_i64_u64(acc.hi, r.m_64) };
    let bias = I128 { lo: 1u64 << (r.s2_64 - 1) as u32, hi: 0 };
    let sum = i128_add(i128_add(p1, I128 { lo: p0_hi, hi: 0 }), bias);
    let sh = r.s2_64 as u32;
    I128 {
        lo: (sum.lo >> sh) | ((sum.hi as u64) << (64 - sh)),
        hi: sum.hi >> sh,
    }
}

#[inline(always)]
unsafe fn round_div_rem_128x64(acc: I128, r: &Recip64) -> (I128, i64) {
    let q0 = unsafe { round_div_approx_128x64(acc, r) };
    let rem = acc.lo.wrapping_sub(q0.lo.wrapping_mul(r.d)) as i64;
    let prod = unsafe { i128_mul_i64_u64(rem, r.m_64_ex) };
    let sh = r.s_64_ex as u32;
    let b2 = if sh - 1 < 64 {
        I128 { lo: 1u64 << (sh - 1), hi: 0 }
    } else {
        I128 { lo: 0, hi: 1i64 << (sh - 65) }
    };
    let s = i128_add(prod, b2);
    let corr = if sh < 64 {
        ((s.lo >> sh) | ((s.hi as u64) << (64 - sh))) as i64
    } else {
        s.hi >> (sh - 64)
    };
    let r_out = rem.wrapping_sub(corr.wrapping_mul(r.d as i64));
    (i128_add(q0, i128_from_i64(corr)), r_out)
}

#[inline(always)]
unsafe fn round_div_rem_192x64(acc: I192, r: &Recip64) -> (I128, i64) {
    let top = I128 { lo: acc.w1, hi: acc.w2 };
    let q_top = unsafe { round_div_approx_128x64(top, r) };
    let r_top = top.lo.wrapping_sub(q_top.lo.wrapping_mul(r.d)) as i64;
    let (q2, r_out) = unsafe { round_div_rem_128x64(I128 { lo: acc.w0, hi: r_top }, r) };
    (i128_add(I128 { lo: 0, hi: q_top.lo as i64 }, q2), r_out)
}

// ============================================================================
// 31-bit Shoup / Barrett Arithmetic & GF(p^2) Operations
// ============================================================================

#[inline(always)]
fn add31(a: u32, b: u32, p: u32) -> u32 {
    let s = a + b;
    if s >= p { s - p } else { s }
}

#[inline(always)]
fn sub31(a: u32, b: u32, p: u32) -> u32 {
    if a >= b { a - b } else { a + p - b }
}

#[inline(always)]
fn neg31(a: u32, p: u32) -> u32 {
    if a != 0 { p - a } else { 0 }
}

#[inline(always)]
fn half31(a: u32, p: u32) -> u32 {
    if (a & 1) != 0 { (a + p) >> 1 } else { a >> 1 }
}

#[inline(always)]
unsafe fn mul_sh31(a: u32, w: u32, ws: u32, p: u32) -> u32 {
    let q = unsafe { umul32hi(a, ws) };
    let r = a.wrapping_mul(w).wrapping_sub(q.wrapping_mul(p));
    if r >= p { r - p } else { r }
}

#[inline(always)]
unsafe fn mul_bar31(a: u32, b: u32, p: u32, inv64: u64) -> u32 {
    let prod = (a as u64) * (b as u64);
    let q = unsafe { umul64hi(prod, inv64) };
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
unsafe fn mod_u64_m31(x: u64, p: u32, inv64: u64) -> u32 {
    let q = unsafe { umul64hi(x, inv64) };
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
unsafe fn mod_i64_m31(x: i64, p: u32, inv64: u64) -> u32 {
    if x >= 0 {
        let ax = x as u64;
        if ax < p as u64 {
            return ax as u32;
        }
        if ax < 2u64 * p as u64 {
            return (ax - p as u64) as u32;
        }
        return unsafe { mod_u64_m31(ax, p, inv64) };
    }
    let ax = (-(x.wrapping_add(1)) as u64).wrapping_add(1);
    let r = if ax < p as u64 { ax as u32 } else { unsafe { mod_u64_m31(ax, p, inv64) } };
    if r != 0 { p - r } else { 0 }
}

#[derive(Clone, Copy)]
struct Ops {
    p: u32,
    inv64: u64,
}

impl Ops {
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
    unsafe fn mul_real(self, a: C32, c: RealC31S) -> C32 {
        unsafe {
            C32 {
                re: mul_sh31(a.re, c.v, c.v_sh, self.p),
                im: mul_sh31(a.im, c.v, c.v_sh, self.p),
            }
        }
    }
    #[inline(always)]
    unsafe fn mul_tw(self, a: C32, w: TwC32S) -> C32 {
        unsafe {
            let r1 = mul_sh31(a.re, w.re, w.re_sh, self.p);
            let r2 = mul_sh31(a.im, w.im, w.im_sh, self.p);
            let i1 = mul_sh31(a.re, w.im, w.im_sh, self.p);
            let i2 = mul_sh31(a.im, w.re, w.re_sh, self.p);
            C32 { re: sub31(r1, r2, self.p), im: add31(i1, i2, self.p) }
        }
    }
    #[inline(always)]
    unsafe fn mul_cmplx(self, a: C32, b: C32) -> C32 {
        unsafe {
            let ac = mul_bar31(a.re, b.re, self.p, self.inv64);
            let bd = mul_bar31(a.im, b.im, self.p, self.inv64);
            let abcd = mul_bar31(add31(a.re, a.im, self.p), add31(b.re, b.im, self.p), self.p, self.inv64);
            C32 { re: sub31(ac, bd, self.p), im: sub31(abcd, add31(ac, bd, self.p), self.p) }
        }
    }
    #[inline(always)]
    unsafe fn sq_cmplx(self, a: C32) -> C32 {
        unsafe {
            let r2 = mul_bar31(a.re, a.re, self.p, self.inv64);
            let i2 = mul_bar31(a.im, a.im, self.p, self.inv64);
            let ri = mul_bar31(a.re, a.im, self.p, self.inv64);
            C32 { re: sub31(r2, i2, self.p), im: add31(ri, ri, self.p) }
        }
    }
}

// ============================================================================
// Twiddle Lookup & SMEM Swizzle Helpers
// ============================================================================

#[inline(always)]
fn smem_swz(idx: u32) -> usize {
    (idx + (idx >> 5)) as usize
}

#[inline(always)]
fn w_idx_fn(q1: u32, r: u32, k2: u32, log_k2: u32) -> usize {
    (((2 * r + (q1 >> log_k2)) << log_k2) + (q1 & (k2 - 1))) as usize
}

#[inline(always)]
unsafe fn omega_mul_cmplx(tab: &BaileyViewS4, op: Ops, ch: usize, a: C32, exp_signed: i64) -> C32 {
    let rem = if exp_signed < 0 { exp_signed + tab.k as i64 } else { exp_signed };
    let mut e = rem as u32;
    if e >= tab.k {
        e -= tab.k;
    }
    if e == 0 {
        return a;
    }
    unsafe {
        if tab.use_w_full != 0 {
            return op.mul_tw(a, *tab.w_full[ch].add(e as usize));
        }
        let q = (e >> 10) as usize;
        let r = (e & 1023) as usize;
        if q == 0 {
            op.mul_tw(a, *tab.w_lo[ch].add(r))
        } else if r == 0 {
            op.mul_tw(a, *tab.w_hi[ch].add(q))
        } else {
            let tmp = op.mul_tw(a, *tab.w_hi[ch].add(q));
            op.mul_tw(tmp, *tab.w_lo[ch].add(r))
        }
    }
}

#[inline(always)]
unsafe fn eta_pos_mul(tab: &BaileyViewS4, op: Ops, ch: usize, e: u64, a: C32, conj_eta: bool) -> C32 {
    let t0 = if conj_eta { tab.e0_conj[ch] } else { tab.e0[ch] };
    let t1 = if conj_eta { tab.e1_conj[ch] } else { tab.e1[ch] };
    let mut cur = a;
    unsafe {
        if tab.eta_2tab != 0 {
            let a0 = (e & 2047) as usize;
            let b0 = ((e >> 11) & 2047) as usize;
            if a0 != 0 {
                cur = op.mul_tw(cur, *t0.add(a0));
            }
            if b0 != 0 {
                cur = op.mul_tw(cur, *t1.add(b0));
            }
            return cur;
        }
        let t2 = if conj_eta { tab.e2_conj[ch] } else { tab.e2[ch] };
        let a0 = (e & 255) as usize;
        let b0 = ((e >> 8) & 255) as usize;
        let c0 = (e >> 16) as usize;
        if a0 != 0 {
            cur = op.mul_tw(cur, *t0.add(a0));
        }
        if b0 != 0 {
            cur = op.mul_tw(cur, *t1.add(b0));
        }
        if c0 != 0 {
            cur = op.mul_tw(cur, *t2.add(c0));
        }
        cur
    }
}

// ============================================================================
// Winograd & Mixed-Radix SMEM Butterflies
// ============================================================================

#[inline(always)]
fn bfly_r4<const INV: bool>(op: Ops, x0: C32, x1: C32, x2: C32, x3: C32) -> [C32; 4] {
    let t0 = op.add(x0, x2);
    let t1 = op.sub(x0, x2);
    let t2 = op.add(x1, x3);
    let t3 = op.sub(x1, x3);
    let it3 = if INV { op.mul_neg_i(t3) } else { op.mul_i(t3) };
    [op.add(t0, t2), op.add(t1, it3), op.sub(t0, t2), op.sub(t1, it3)]
}

#[inline(always)]
unsafe fn mul_w8_opt<const INV: bool>(op: Ops, a: C32, k_pow: i32, c8: RealC31S) -> C32 {
    let eff = if INV { 8 - k_pow } else { k_pow };
    let ap = add31(a.re, a.im, op.p);
    let am = sub31(a.re, a.im, op.p);
    let pair = match eff {
        1 => C32 { re: am, im: ap },
        3 => C32 { re: neg31(ap, op.p), im: am },
        5 => C32 { re: sub31(a.im, a.re, op.p), im: neg31(ap, op.p) },
        _ => C32 { re: ap, im: sub31(a.im, a.re, op.p) },
    };
    unsafe { op.mul_real(pair, c8) }
}

#[inline(always)]
unsafe fn bfly_r8<const INV: bool>(op: Ops, x: &[C32; 8], c8: RealC31S) -> [C32; 8] {
    let e = bfly_r4::<INV>(op, x[0], x[2], x[4], x[6]);
    let o = bfly_r4::<INV>(op, x[1], x[3], x[5], x[7]);
    let tw1 = unsafe { mul_w8_opt::<INV>(op, o[1], 1, c8) };
    let tw2 = if INV { op.mul_neg_i(o[2]) } else { op.mul_i(o[2]) };
    let tw3 = unsafe { mul_w8_opt::<INV>(op, o[3], 3, c8) };
    [
        op.add(e[0], o[0]),
        op.add(e[1], tw1),
        op.add(e[2], tw2),
        op.add(e[3], tw3),
        op.sub(e[0], o[0]),
        op.sub(e[1], tw1),
        op.sub(e[2], tw2),
        op.sub(e[3], tw3),
    ]
}

#[inline(always)]
unsafe fn dft3_kern(op: Ops, wc: &WinogradConsts, x0: &mut C32, x1: &mut C32, x2: &mut C32, inv: bool) {
    let s12 = op.add(*x1, *x2);
    let d12 = op.sub(*x1, *x2);
    let y0 = op.add(*x0, s12);
    let t1 = op.sub(*x0, op.half(s12));
    let id12 = if inv { op.mul_neg_i(d12) } else { op.mul_i(d12) };
    let t2 = unsafe { op.mul_real(id12, wc.c3_im) };
    *x0 = y0;
    *x1 = op.add(t1, t2);
    *x2 = op.sub(t1, t2);
}

#[inline(always)]
unsafe fn dft5_winograd(op: Ops, wc: &WinogradConsts, x: &mut [C32], inv: bool) {
    let a1 = op.add(x[1], x[4]);
    let b1 = op.sub(x[1], x[4]);
    let a2 = op.add(x[2], x[3]);
    let b2 = op.sub(x[2], x[3]);
    let sa = op.add(a1, a2);
    let da = op.sub(a1, a2);
    let x0 = op.add(x[0], sa);
    let t1 = op.sub(x[0], op.half(op.half(sa)));
    let m2 = unsafe { op.mul_real(da, wc.w5_cdh) };
    let r1 = op.add(t1, m2);
    let r2 = op.sub(t1, m2);
    let ib1 = if inv { op.mul_neg_i(b1) } else { op.mul_i(b1) };
    let ib2 = if inv { op.mul_neg_i(b2) } else { op.mul_i(b2) };
    let (m3, m4, m5) = unsafe {
        (
            op.mul_real(op.add(ib1, ib2), wc.w5_s1),
            op.mul_real(ib2, wc.w5_s2ms1),
            op.mul_real(ib1, wc.w5_s1ps2),
        )
    };
    let im1 = op.add(m3, m4);
    let im2 = op.sub(m5, m3);
    x[0] = x0;
    x[1] = op.add(r1, im1);
    x[4] = op.sub(r1, im1);
    x[2] = op.add(r2, im2);
    x[3] = op.sub(r2, im2);
}

#[inline(always)]
unsafe fn dft7_winograd(op: Ops, wc: &WinogradConsts, x: &mut [C32], inv: bool) {
    let a1 = op.add(x[1], x[6]);
    let b1 = op.sub(x[1], x[6]);
    let a2 = op.add(x[2], x[5]);
    let b2 = op.sub(x[2], x[5]);
    let a3 = op.add(x[3], x[4]);
    let b3 = op.sub(x[3], x[4]);
    let sa = op.add(a1, op.add(a2, a3));
    let x0 = op.add(x[0], sa);
    let u = op.sub(a1, a3);
    let v = op.sub(a2, a3);
    let (p0, p1, p2, p3) = unsafe {
        (
            op.add(x[0], op.mul_real(sa, wc.w7_c0)),
            op.mul_real(u, wc.w7_ca),
            op.mul_real(v, wc.w7_cb),
            op.mul_real(op.add(u, v), wc.w7_cab),
        )
    };
    let r1 = op.add(p0, op.add(p1, p2));
    let r2 = op.sub(op.add(p0, p1), op.add(p3, op.add(p2, p2)));
    let r3 = op.add(p0, op.sub(op.add(p3, p2), op.add(p1, p1)));
    let bb1 = if inv { op.mul_neg_i(b1) } else { op.mul_i(b1) };
    let bb2 = if inv { op.mul_neg_i(b2) } else { op.mul_i(b2) };
    let bb3 = op.neg(if inv { op.mul_neg_i(b3) } else { op.mul_i(b3) });
    let uu = op.sub(bb1, bb3);
    let vv = op.sub(bb2, bb3);
    let (q0, q1, q2, q3) = unsafe {
        (
            op.mul_real(op.add(bb1, op.add(bb2, bb3)), wc.w7_s0),
            op.mul_real(uu, wc.w7_sa),
            op.mul_real(vv, wc.w7_sb),
            op.mul_real(op.add(uu, vv), wc.w7_sab),
        )
    };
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

#[inline(always)]
unsafe fn dft9_kern(op: Ops, wc: &WinogradConsts, x: &mut [C32], inv: bool) {
    let a1 = op.add(x[1], x[8]);
    let b1 = op.sub(x[1], x[8]);
    let a2 = op.add(x[2], x[7]);
    let b2 = op.sub(x[2], x[7]);
    let a3 = op.add(x[3], x[6]);
    let b3 = op.sub(x[3], x[6]);
    let a4 = op.add(x[4], x[5]);
    let b4 = op.sub(x[4], x[5]);
    let sa124 = op.add(a1, op.add(a2, a4));
    let x0 = op.add(x[0], op.add(sa124, a3));
    let x0_ha3 = op.sub(x[0], op.half(a3));
    let r3 = op.sub(op.add(x[0], a3), op.half(sa124));
    let ib1 = if inv { op.mul_neg_i(b1) } else { op.mul_i(b1) };
    let ib2 = if inv { op.mul_neg_i(b2) } else { op.mul_i(b2) };
    let ib3 = if inv { op.mul_neg_i(b3) } else { op.mul_i(b3) };
    let ib4 = if inv { op.mul_neg_i(b4) } else { op.mul_i(b4) };
    let (r1, r2, r4, im1, im2, im4, im3) = unsafe {
        let r1 = op.add(x0_ha3, op.add(op.mul_real(op.sub(a1, a4), wc.w9_c1), op.mul_real(op.sub(a2, a4), wc.w9_c2)));
        let r2 = op.add(x0_ha3, op.add(op.mul_real(op.sub(a1, a2), wc.w9_c2), op.mul_real(op.sub(a4, a2), wc.w9_c1)));
        let r4 = op.add(x0_ha3, op.add(op.mul_real(op.sub(a2, a1), wc.w9_c1), op.mul_real(op.sub(a4, a1), wc.w9_c2)));
        let s3b3 = op.mul_real(ib3, wc.w9_s3);
        let im1 = op.add(s3b3, op.add(op.mul_real(op.sub(ib1, ib4), wc.w9_s1), op.mul_real(op.add(ib2, ib4), wc.w9_s2)));
        let im2 = op.sub(op.sub(op.mul_real(op.add(ib1, ib2), wc.w9_s2), op.mul_real(op.add(ib2, ib4), wc.w9_s1)), s3b3);
        let im4 = op.add(s3b3, op.sub(op.mul_real(op.sub(ib1, ib4), wc.w9_s2), op.mul_real(op.add(ib1, ib2), wc.w9_s1)));
        let im3 = op.mul_real(op.add(op.sub(ib1, ib2), ib4), wc.w9_s3);
        (r1, r2, r4, im1, im2, im4, im3)
    };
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

#[inline(always)]
unsafe fn dft15_winograd(op: Ops, wc: &WinogradConsts, v: &mut [C32], inv: bool) {
    let mut g = [C32 { re: 0, im: 0 }; 15];
    for a in 0..3usize {
        for b in 0..5usize {
            g[a * 5 + b] = v[(5 * a + 3 * b) % 15];
        }
        unsafe { dft5_winograd(op, wc, &mut g[a * 5..a * 5 + 5], inv) };
    }
    for b in 0..5usize {
        let (mut g0, mut g1, mut g2) = (g[b], g[5 + b], g[10 + b]);
        unsafe { dft3_kern(op, wc, &mut g0, &mut g1, &mut g2, inv) };
        v[b * 6 % 15] = g0;
        v[(10 + 6 * b) % 15] = g1;
        v[(20 + 6 * b) % 15] = g2;
    }
}

#[inline(always)]
unsafe fn dft21_winograd(op: Ops, wc: &WinogradConsts, v: &mut [C32], inv: bool) {
    let mut g = [C32 { re: 0, im: 0 }; 21];
    for a in 0..3usize {
        for b in 0..7usize {
            g[a * 7 + b] = v[(7 * a + 3 * b) % 21];
        }
        unsafe { dft7_winograd(op, wc, &mut g[a * 7..a * 7 + 7], inv) };
    }
    for b in 0..7usize {
        let (mut g0, mut g1, mut g2) = (g[b], g[7 + b], g[14 + b]);
        unsafe { dft3_kern(op, wc, &mut g0, &mut g1, &mut g2, inv) };
        v[(15 * b) % 21] = g0;
        v[(7 + 15 * b) % 21] = g1;
        v[(14 + 15 * b) % 21] = g2;
    }
}

#[inline(always)]
unsafe fn dft_r_dispatch(op: Ops, wc: &WinogradConsts, s: *mut C32, k2: u32, n2_sub: u32, r: u32, inv: bool) {
    let mut v = [C32 { re: 0, im: 0 }; 21];
    let mut n1 = 0u32;
    while n1 < r {
        v[n1 as usize] = unsafe { *s.add(smem_swz(n1 * n2_sub + k2)) };
        n1 += 1;
    }
    unsafe {
        match r {
            3 => {
                let (mut a, mut b, mut c) = (v[0], v[1], v[2]);
                dft3_kern(op, wc, &mut a, &mut b, &mut c, inv);
                v[0] = a;
                v[1] = b;
                v[2] = c;
            }
            5 => dft5_winograd(op, wc, &mut v[..5], inv),
            7 => dft7_winograd(op, wc, &mut v[..7], inv),
            9 => dft9_kern(op, wc, &mut v[..9], inv),
            15 => dft15_winograd(op, wc, &mut v[..15], inv),
            21 => dft21_winograd(op, wc, &mut v[..21], inv),
            _ => {}
        }
        let mut k1 = 0u32;
        while k1 < r {
            *s.add(smem_swz(k1 * n2_sub + k2)) = v[k1 as usize];
            k1 += 1;
        }
    }
}

#[inline(always)]
unsafe fn ntt_pow2_r8_smem_batched(
    tab: &BaileyViewS4,
    op: Ops,
    ch: usize,
    s: *mut C32,
    count: u32,
    log_stride: u32,
    raw_stride: u32,
    n2: u32,
    sign: i32,
    tid: u32,
    nthreads: u32,
    r_outer_div: u32,
) {
    let mut log_n = 0u32;
    let mut vv = n2;
    while vv > 1 {
        log_n += 1;
        vv >>= 1;
    }
    let swz_at = |c_id: u32, pos: u32| -> usize {
        if raw_stride == 0 {
            smem_swz(c_id * log_stride + pos)
        } else if r_outer_div <= 1 {
            (c_id * raw_stride) as usize + smem_swz(pos)
        } else {
            let oc = if c_id >= r_outer_div { 1 } else { 0 };
            let n1 = if oc != 0 { c_id - r_outer_div } else { c_id };
            (oc * raw_stride) as usize + smem_swz(n1 * log_stride + pos)
        }
    };
    let n_mask = n2 - 1;
    let total_elems = count * n2;
    let mut idx = tid;
    while idx < total_elems {
        let c_id = idx >> log_n;
        let i = idx & n_mask;
        let j = if log_n == 0 { 0 } else { unsafe { brev32(i) >> (32 - log_n) } };
        if i < j {
            let si = swz_at(c_id, i);
            let sj = swz_at(c_id, j);
            unsafe {
                let tmp = *s.add(si);
                *s.add(si) = *s.add(sj);
                *s.add(sj) = tmp;
            }
        }
        idx += nthreads;
    }
    thread::sync_threads();

    const BR3: [u32; 8] = [0, 4, 2, 6, 1, 5, 3, 7];
    const BR2: [u32; 4] = [0, 2, 1, 3];
    let stride_k = tab.k >> log_n;
    let mut m = 1u32;
    let mut log_m = 0u32;
    while m * 8 <= n2 {
        let step = (n2 >> (log_m + 3)) * stride_k;
        let bfly_per = n2 >> 3;
        let bfly_mask = bfly_per - 1;
        let log_bfly = log_n - 3;
        let total_bfly = count * bfly_per;
        let mut g = tid;
        while g < total_bfly {
            let c_id = g >> log_bfly;
            let gl = g & bfly_mask;
            let start = (gl >> log_m) << (log_m + 3);
            let j = gl & (m - 1);
            let mut x = [C32 { re: 0, im: 0 }; 8];
            x[0] = unsafe { *s.add(swz_at(c_id, start + j)) };
            let mut t = 1u32;
            while t < 8 {
                let raw = unsafe { *s.add(swz_at(c_id, start + j + (BR3[t as usize] << log_m))) };
                x[t as usize] = if j == 0 {
                    raw
                } else {
                    let e = (j * t * step) as i64;
                    unsafe { omega_mul_cmplx(tab, op, ch, raw, if sign > 0 { e } else { -e }) }
                };
                t += 1;
            }
            let y = if sign > 0 {
                unsafe { bfly_r8::<false>(op, &x, tab.wc[ch].c8) }
            } else {
                unsafe { bfly_r8::<true>(op, &x, tab.wc[ch].c8) }
            };
            let mut t = 0u32;
            while t < 8 {
                unsafe { *s.add(swz_at(c_id, start + j + (t << log_m))) = y[t as usize] };
                t += 1;
            }
            g += nthreads;
        }
        thread::sync_threads();
        m <<= 3;
        log_m += 3;
    }

    if m * 4 == n2 {
        let step = stride_k;
        let bfly_per = n2 >> 2;
        let bfly_mask = bfly_per - 1;
        let log_bfly = log_n - 2;
        let total_bfly = count * bfly_per;
        let mut g = tid;
        while g < total_bfly {
            let c_id = g >> log_bfly;
            let gl = g & bfly_mask;
            let start = (gl >> log_m) << (log_m + 2);
            let j = gl & (m - 1);
            let mut x = [C32 { re: 0, im: 0 }; 4];
            x[0] = unsafe { *s.add(swz_at(c_id, start + j)) };
            let mut t = 1u32;
            while t < 4 {
                let raw = unsafe { *s.add(swz_at(c_id, start + j + (BR2[t as usize] << log_m))) };
                x[t as usize] = if j == 0 {
                    raw
                } else {
                    let e = (j * t * step) as i64;
                    unsafe { omega_mul_cmplx(tab, op, ch, raw, if sign > 0 { e } else { -e }) }
                };
                t += 1;
            }
            let y = if sign > 0 {
                bfly_r4::<false>(op, x[0], x[1], x[2], x[3])
            } else {
                bfly_r4::<true>(op, x[0], x[1], x[2], x[3])
            };
            unsafe {
                *s.add(swz_at(c_id, start + j)) = y[0];
                *s.add(swz_at(c_id, start + j + m)) = y[1];
                *s.add(swz_at(c_id, start + j + (2 << log_m))) = y[2];
                *s.add(swz_at(c_id, start + j + (3 << log_m))) = y[3];
            }
            g += nthreads;
        }
        thread::sync_threads();
    } else if m * 2 == n2 {
        let step = stride_k;
        let bfly_per = n2 >> 1;
        let bfly_mask = bfly_per - 1;
        let log_bfly = log_n - 1;
        let total_bfly = count * bfly_per;
        let mut g = tid;
        while g < total_bfly {
            let c_id = g >> log_bfly;
            let gl = g & bfly_mask;
            let start = (gl >> log_m) << (log_m + 1);
            let j = gl & (m - 1);
            let i0 = swz_at(c_id, start + j);
            let i1 = swz_at(c_id, start + j + m);
            let u = unsafe { *s.add(i0) };
            let mut v = unsafe { *s.add(i1) };
            if j != 0 {
                let e = (j * step) as i64;
                v = unsafe { omega_mul_cmplx(tab, op, ch, v, if sign > 0 { e } else { -e }) };
            }
            unsafe {
                *s.add(i0) = op.add(u, v);
                *s.add(i1) = op.sub(u, v);
            }
            g += nthreads;
        }
        thread::sync_threads();
    }
}

#[inline(always)]
unsafe fn ntt_pow2_r8_smem(tab: &BaileyViewS4, op: Ops, ch: usize, s: *mut C32, n2: u32, sign: i32, tid: u32, nthreads: u32) {
    unsafe { ntt_pow2_r8_smem_batched(tab, op, ch, s, 1, n2, 0, n2, sign, tid, nthreads, 1) };
}

#[inline(always)]
unsafe fn ntt_mixed_smem(
    tab: &BaileyViewS4,
    op: Ops,
    ch: usize,
    s: *mut C32,
    r_rad: u32,
    n2_sub: u32,
    sign: i32,
    tid: u32,
    nthreads: u32,
    outer_count: u32,
    outer_raw_stride: u32,
) {
    if r_rad == 1 {
        unsafe {
            ntt_pow2_r8_smem_batched(tab, op, ch, s, outer_count, n2_sub, outer_raw_stride, n2_sub, sign, tid, nthreads, 1);
        }
        return;
    }
    let l_sub = r_rad * n2_sub;
    let step_l = tab.k / l_sub;
    unsafe {
        if outer_count <= 2 {
            ntt_pow2_r8_smem_batched(
                tab,
                op,
                ch,
                s,
                outer_count * r_rad,
                n2_sub,
                outer_raw_stride,
                n2_sub,
                sign,
                tid,
                nthreads,
                r_rad,
            );
        } else {
            let mut c = 0u32;
            while c < outer_count {
                ntt_pow2_r8_smem_batched(
                    tab,
                    op,
                    ch,
                    s.add((c * outer_raw_stride) as usize),
                    r_rad,
                    n2_sub,
                    0,
                    n2_sub,
                    sign,
                    tid,
                    nthreads,
                    1,
                );
                c += 1;
            }
        }
    }
    let total_k2 = outer_count * n2_sub;
    let mut log_n2s = 0u32;
    let mut vv = n2_sub;
    while vv > 1 {
        log_n2s += 1;
        vv >>= 1;
    }
    let n2s_mask = n2_sub - 1;
    let mut g = tid;
    while g < total_k2 {
        let c_id = g >> log_n2s;
        let k2 = g & n2s_mask;
        let sc = unsafe { s.add((c_id * outer_raw_stride) as usize) };
        if k2 != 0 {
            let mut n1 = 1u32;
            while n1 < r_rad {
                let idx = smem_swz((n1 << log_n2s) + k2);
                let e = (n1 * k2 * step_l) as i64;
                unsafe {
                    *sc.add(idx) = omega_mul_cmplx(tab, op, ch, *sc.add(idx), if sign > 0 { e } else { -e });
                }
                n1 += 1;
            }
        }
        unsafe { dft_r_dispatch(op, &tab.wc[ch], sc, k2, n2_sub, r_rad, sign < 0) };
        g += nthreads;
    }
    thread::sync_threads();
}

// ============================================================================
// 4x31 Garner Signed CRT & Half-Sample Fold Helpers
// ============================================================================

#[inline(always)]
unsafe fn garner_signed_s4(t: &BaileyViewS4, r0: u32, r1: u32, r2: u32, r3: u32) -> I128 {
    unsafe {
        let r0_m1 = if r0 >= t.p[1] { r0 - t.p[1] } else { r0 };
        let t1 = mul_sh31(sub31(r1, r0_m1, t.p[1]), t.crt_inv[1], t.crt_inv_sh[1], t.p[1]);
        let x01 = (r0 as u64) + (t.p[0] as u64) * (t1 as u64);
        let x01_m2 = mod_u64_m31(x01, t.p[2], t.inv64[2]);
        let t2 = mul_sh31(sub31(r2, x01_m2, t.p[2]), t.crt_inv[2], t.crt_inv_sh[2], t.p[2]);
        let m2_lo = t.p01.wrapping_mul(t2 as u64);
        let m2_hi = umul64hi(t.p01, t2 as u64);
        let v012_lo = x01.wrapping_add(m2_lo);
        let v012_hi = m2_hi.wrapping_add(if v012_lo < x01 { 1 } else { 0 });
        let hi_m3 = mod_u64_m31(v012_hi, t.p[3], t.inv64[3]) as u64;
        let lo_m3 = mod_u64_m31(v012_lo, t.p[3], t.inv64[3]) as u64;
        let v012_m3 = mod_u64_m31(hi_m3 * (t.r2_mod_p[3] as u64) + lo_m3, t.p[3], t.inv64[3]);
        let t3 = mul_sh31(sub31(r3, v012_m3, t.p[3]), t.crt_inv[3], t.crt_inv_sh[3], t.p[3]);
        let m3_lo = t.p012_lo.wrapping_mul(t3 as u64);
        let m3_hi = umul64hi(t.p012_lo, t3 as u64).wrapping_add(t.p012_hi.wrapping_mul(t3 as u64));
        let val_lo = v012_lo.wrapping_add(m3_lo);
        let val_hi = v012_hi.wrapping_add(m3_hi).wrapping_add(if val_lo < v012_lo { 1 } else { 0 });
        if val_hi > t.q4_half_hi || (val_hi == t.q4_half_hi && val_lo > t.q4_half_lo) {
            let slo = val_lo.wrapping_sub(t.q4_lo);
            let br = if val_lo < t.q4_lo { 1 } else { 0 };
            I128 { lo: slo, hi: val_hi.wrapping_sub(t.q4_hi).wrapping_sub(br) as i64 }
        } else {
            I128 { lo: val_lo, hi: val_hi as i64 }
        }
    }
}

#[inline(always)]
unsafe fn fold_at_j(j: u32, m_len: u32, fp: &MegaFoldParams, post_mul: i32, s_buf: *const I128) -> I192 {
    let mut acc = i192_zero();
    unsafe {
        if j < fp.m_fold {
            i192_add_inplace(&mut acc, i192_mul_i128_u64(ld_cg_i128(s_buf.add(j as usize)), fp.fh));
        }
        if j + 1 < fp.m_fold {
            i192_add_inplace(&mut acc, i192_mul_i128_u64(ld_cg_i128(s_buf.add((j + 1) as usize)), fp.fh));
        }
        let add_or_sub = |acc: &mut I192, term: I192| {
            if fp.fold_sign < 0 {
                i192_sub_inplace(acc, term);
            } else {
                i192_add_inplace(acc, term);
            }
        };
        let m_a0 = fp.c_a - j as i64;
        if m_a0 >= fp.m_fold as i64 && m_a0 <= fp.floor_2p_w as i64 && m_a0 < m_len as i64 {
            let sm = ld_cg_i128(s_buf.add(m_a0 as usize));
            add_or_sub(&mut acc, i192_mul_i128_u64(sm, fp.f_sa));
            if j == 0 {
                add_or_sub(&mut acc, i192_mul_i128_u64(sm, fp.f_wsa));
            }
        }
        let m_a1 = fp.c_a - (j + 1) as i64;
        if m_a1 >= fp.m_fold as i64 && m_a1 <= fp.floor_2p_w as i64 && m_a1 < m_len as i64 {
            add_or_sub(&mut acc, i192_mul_i128_u64(ld_cg_i128(s_buf.add(m_a1 as usize)), fp.f_wsa));
        }
        let m_b0 = fp.c_b + j as i64;
        if m_b0 >= fp.m_fold as i64 && (m_b0 as u64) * (fp.w as u64) > 2u64 * (fp.p_idx as u64) && m_b0 < m_len as i64 {
            let sm = ld_cg_i128(s_buf.add(m_b0 as usize));
            add_or_sub(&mut acc, i192_mul_i128_u64(sm, fp.f_sb));
            if j == 0 {
                add_or_sub(&mut acc, i192_mul_i128_u64(sm, fp.f_wsb));
            }
        }
        let m_b1 = fp.c_b + (j + 1) as i64;
        if m_b1 >= fp.m_fold as i64 && (m_b1 as u64) * (fp.w as u64) > 2u64 * (fp.p_idx as u64) && m_b1 < m_len as i64 {
            add_or_sub(&mut acc, i192_mul_i128_u64(ld_cg_i128(s_buf.add(m_b1 as usize)), fp.f_wsb));
        }
    }
    if post_mul == 1 {
        acc = i192_shl1(acc);
    } else if post_mul == 2 {
        let sh = i192_shl1(acc);
        i192_add_inplace(&mut acc, sh);
    }
    acc
}

// ============================================================================
// Tile Execution Helpers (Shared by Batched & Single-Candidate Kernels)
// ============================================================================

#[inline(always)]
fn valid_mega_scope(tab: &BaileyViewS4) -> bool {
    tab.k <= LBSF_MAX_K && tab.k1 <= 2048 && tab.k2 <= 1024 && tab.k1_idct <= 2048 && tab.k2_idct <= 1024
}

#[inline(always)]
unsafe fn exec_phase1_tile(
    c: *const i64,
    work_ch: *mut C32,
    s_tile: *mut C32,
    tab: &BaileyViewS4,
    k_in: u32,
    ch: usize,
    n2: u32,
    tid: u32,
    nthreads: u32,
) {
    let op = Ops { p: tab.p[ch], inv64: tab.inv64[ch] };
    let mask_n2_k1 = tab.n2_k1 - 1;
    let mut p_idx = tid;
    while p_idx < tab.k1 {
        let n1_sub = p_idx >> tab.log_n2_k1;
        let n2_sub = p_idx & mask_n2_k1;
        let idx = n2_sub * tab.r_rad + n1_sub;
        let n = idx * tab.k2 + n2;
        let ire = 2 * n;
        let iim = tab.m - 1 - 2 * n;
        unsafe {
            let re = mod_i64_m31(if ire < k_in { ld_cg_i64(c.add(ire as usize)) } else { 0 }, op.p, op.inv64);
            let im = mod_i64_m31(if iim < k_in { ld_cg_i64(c.add(iim as usize)) } else { 0 }, op.p, op.inv64);
            *s_tile.add(smem_swz(p_idx)) = eta_pos_mul(tab, op, ch, 4u64 * n as u64, C32 { re, im }, true);
        }
        p_idx += nthreads;
    }
    thread::sync_threads();
    unsafe { ntt_mixed_smem(tab, op, ch, s_tile, tab.r_rad, tab.n2_k1, -1, tid, nthreads, 1, 0) };
    let mut k1 = tid;
    while k1 < tab.k1 {
        unsafe {
            let val = omega_mul_cmplx(tab, op, ch, *s_tile.add(smem_swz(k1)), -(n2 as i64) * (k1 as i64));
            *work_ch.add((k1 as usize) * (tab.k2 as usize) + (n2 as usize)) = val;
        }
        k1 += nthreads;
    }
}

#[inline(always)]
unsafe fn exec_phase2_sq_tile(work_ch: *mut C32, sm: *mut C32, tab: &BaileyViewS4, ch: usize, r: u32, tid: u32, nthreads: u32) {
    let op = Ops { p: tab.p[ch], inv64: tab.inv64[ch] };
    let sm_e = sm;
    let sm_o = unsafe { sm.add(LBSF_MAX_SMEM_1K) };
    let mut k2 = tid;
    while k2 < tab.k2 {
        let sk = smem_swz(k2);
        unsafe {
            *sm_e.add(sk) = ld_cg_c32(work_ch.add((2 * r as usize) * (tab.k2 as usize) + (k2 as usize)));
            *sm_o.add(sk) = ld_cg_c32(work_ch.add(((2 * r as usize) + 1) * (tab.k2 as usize) + (k2 as usize)));
        }
        k2 += nthreads;
    }
    thread::sync_threads();
    unsafe {
        ntt_pow2_r8_smem_batched(tab, op, ch, sm, 2, 0, LBSF_MAX_SMEM_1K as u32, tab.k2, -1, tid, nthreads, 1);
    }
    let mut k2 = tid;
    while k2 < tab.k2 {
        let sk = smem_swz(k2);
        let kev = k2 * tab.k1 + 2 * r;
        let kod = kev + 1;
        unsafe {
            let ze = eta_pos_mul(tab, op, ch, 4u64 * kev as u64 + 1, *sm_e.add(sk), true);
            let zo = eta_pos_mul(tab, op, ch, 4u64 * kod as u64 + 1, *sm_o.add(sk), true);
            let ae = mul_bar31(ze.re, ze.re, op.p, op.inv64);
            let be = mul_bar31(ze.im, ze.im, op.p, op.inv64);
            let ao = mul_bar31(zo.re, zo.re, op.p, op.inv64);
            let bo = mul_bar31(zo.im, zo.im, op.p, op.inv64);
            *sm_e.add(sk) = C32 { re: ae, im: ao };
            *sm_o.add(sk) = C32 { re: be, im: bo };
        }
        k2 += nthreads;
    }
    thread::sync_threads();
    let mut k2 = tid;
    while k2 < tab.k2 {
        unsafe { *sm.add(smem_swz(tab.k2 + k2)) = *sm_o.add(smem_swz(k2)) };
        k2 += nthreads;
    }
    thread::sync_threads();
    unsafe { ntt_pow2_r8_smem(tab, op, ch, sm, tab.k1_idct, 1, tid, nthreads) };
    let k2_mask = tab.k2 - 1;
    let mut q1 = tid;
    while q1 < tab.k1_idct {
        let dst = (((2 * r + (q1 >> tab.log_k2)) as usize) << tab.log_k2) + ((q1 & k2_mask) as usize);
        unsafe {
            *work_ch.add(dst) = omega_mul_cmplx(tab, op, ch, *sm.add(smem_swz(q1)), (r as i64) * (q1 as i64));
        }
        q1 += nthreads;
    }
}

#[inline(always)]
unsafe fn exec_phase3_tile(
    w: [*const C32; 4],
    s_buf: *mut I128,
    pr_dyn: *mut C32,
    tab: &BaileyViewS4,
    q1: u32,
    tid: u32,
    nthreads: u32,
) {
    let stride = if tab.k2_idct <= 512 { LBSF_MAX_SMEM_512 } else { LBSF_MAX_SMEM_1K };
    let mask_n2k2i = tab.n2_k2_idct - 1;
    let pq1 = if q1 == 0 { 0 } else { tab.k1_idct - q1 };
    let pair_cnt = if pq1 != q1 { 2u32 } else { 1u32 };

    let mut ch = 0usize;
    while ch < 4 {
        let pa = unsafe { pr_dyn.add((2 * ch) * stride) };
        let pb = unsafe { pr_dyn.add((2 * ch + 1) * stride) };
        let mut p_idx = tid;
        while p_idx < tab.k2_idct {
            let n1_sub = p_idx >> tab.log_n2_k2_idct;
            let n2_sub = p_idx & mask_n2k2i;
            let row = n2_sub * tab.r_rad + n1_sub;
            let dst = smem_swz(p_idx);
            unsafe {
                *pa.add(dst) = ld_cg_c32(w[ch].add(w_idx_fn(q1, row, tab.k2, tab.log_k2)));
                if pq1 != q1 {
                    *pb.add(dst) = ld_cg_c32(w[ch].add(w_idx_fn(pq1, row, tab.k2, tab.log_k2)));
                }
            }
            p_idx += nthreads;
        }
        ch += 1;
    }
    thread::sync_threads();

    let mut ch = 0usize;
    while ch < 4 {
        let op = Ops { p: tab.p[ch], inv64: tab.inv64[ch] };
        let pa = unsafe { pr_dyn.add((2 * ch) * stride) };
        unsafe {
            ntt_mixed_smem(tab, op, ch, pa, tab.r_rad, tab.n2_k2_idct, 1, tid, nthreads, pair_cnt, stride as u32);
        }
        ch += 1;
    }

    let lim_q2 = if (tab.k2_idct & 1) != 0 { tab.k2_idct / 2 + 1 } else { tab.k2_idct / 2 };
    let mut q2 = tid;
    while q2 < tab.k2_idct {
        let m = q2 * tab.k1_idct + q1;
        if m == 0 {
            let mut v0 = [0u32; 4];
            let mut vk = [0u32; 4];
            let mut ch = 0usize;
            while ch < 4 {
                let op = Ops { p: tab.p[ch], inv64: tab.inv64[ch] };
                unsafe {
                    let a0 = *pr_dyn.add((2 * ch) * stride + smem_swz(0));
                    v0[ch] = mul_sh31(add31(a0.re, a0.im, op.p), tab.sc_2inv_k[ch], tab.sc_2inv_k_sh[ch], op.p);
                    let t = op.mul_tw(C32 { re: sub31(a0.re, a0.im, op.p), im: 0 }, tab.eta_m[ch]);
                    vk[ch] = mul_sh31(t.re, tab.sc_2inv_k[ch], tab.sc_2inv_k_sh[ch], op.p);
                }
                ch += 1;
            }
            unsafe {
                *s_buf = garner_signed_s4(tab, v0[0], v0[1], v0[2], v0[3]);
                *s_buf.add(tab.k as usize) = garner_signed_s4(tab, vk[0], vk[1], vk[2], vk[3]);
            }
            q2 += nthreads;
            continue;
        }
        if (q1 == 0 && q2 > tab.k2_idct / 2) || (q1 == tab.k1_idct / 2 && q2 >= lim_q2) {
            q2 += nthreads;
            continue;
        }
        let pm = tab.k - m;
        let pq2 = if q1 == 0 { tab.k2_idct - q2 } else { tab.k2_idct - 1 - q2 };
        let do_flip = m != pm;
        let mut re0 = [0u32; 4];
        let mut im0 = [0u32; 4];
        let mut re1 = [0u32; 4];
        let mut im1 = [0u32; 4];
        let mut ch = 0usize;
        while ch < 4 {
            let op = Ops { p: tab.p[ch], inv64: tab.inv64[ch] };
            unsafe {
                let pa = pr_dyn.add((2 * ch) * stride);
                let pb = if pq1 == q1 { pa } else { pr_dyn.add((2 * ch + 1) * stride) };
                let a = *pa.add(smem_swz(q2));
                let b = *pb.add(smem_swz(pq2));
                let e2 = eta_pos_mul(tab, op, ch, 2u64 * m as u64, C32 { re: 1, im: 0 }, false);
                let e4 = op.sq_cmplx(e2);
                let e8 = op.sq_cmplx(e4);
                {
                    let wyc = op.conj(b);
                    let e = C32 {
                        re: mul_sh31(add31(a.re, wyc.re, op.p), tab.inv2[ch], tab.inv2_sh[ch], op.p),
                        im: mul_sh31(add31(a.im, wyc.im, op.p), tab.inv2[ch], tab.inv2_sh[ch], op.p),
                    };
                    let d = op.sub(a, wyc);
                    let o = C32 {
                        re: mul_sh31(d.im, tab.inv2[ch], tab.inv2_sh[ch], op.p),
                        im: mul_sh31(neg31(d.re, op.p), tab.inv2[ch], tab.inv2_sh[ch], op.p),
                    };
                    let p_val = op.mul_cmplx(op.add(e, op.mul_cmplx(o, e8)), e2);
                    re0[ch] = mul_sh31(p_val.re, tab.sc_2inv_k[ch], tab.sc_2inv_k_sh[ch], op.p);
                    im0[ch] = mul_sh31(p_val.im, tab.sc_2inv_k[ch], tab.sc_2inv_k_sh[ch], op.p);
                }
                if do_flip {
                    let wyc = op.conj(a);
                    let e = C32 {
                        re: mul_sh31(add31(b.re, wyc.re, op.p), tab.inv2[ch], tab.inv2_sh[ch], op.p),
                        im: mul_sh31(add31(b.im, wyc.im, op.p), tab.inv2[ch], tab.inv2_sh[ch], op.p),
                    };
                    let d = op.sub(b, wyc);
                    let o = C32 {
                        re: mul_sh31(d.im, tab.inv2[ch], tab.inv2_sh[ch], op.p),
                        im: mul_sh31(neg31(d.re, op.p), tab.inv2[ch], tab.inv2_sh[ch], op.p),
                    };
                    let e8f = C32 { re: neg31(e8.re, op.p), im: e8.im };
                    let p_val = op.mul_tw(op.mul_cmplx(op.add(e, op.mul_cmplx(o, e8f)), op.conj(e2)), tab.eta_m[ch]);
                    re1[ch] = mul_sh31(p_val.re, tab.sc_2inv_k[ch], tab.sc_2inv_k_sh[ch], op.p);
                    im1[ch] = mul_sh31(p_val.im, tab.sc_2inv_k[ch], tab.sc_2inv_k_sh[ch], op.p);
                }
            }
            ch += 1;
        }
        unsafe {
            *s_buf.add(m as usize) = garner_signed_s4(tab, re0[0], re0[1], re0[2], re0[3]);
            *s_buf.add((tab.m - m) as usize) = garner_signed_s4(tab, im0[0], im0[1], im0[2], im0[3]);
            if do_flip {
                *s_buf.add(pm as usize) = garner_signed_s4(tab, re1[0], re1[1], re1[2], re1[3]);
                *s_buf.add((tab.m - pm) as usize) = garner_signed_s4(tab, im1[0], im1[1], im1[2], im1[3]);
            }
        }
        q2 += nthreads;
    }
}

#[inline(always)]
unsafe fn exec_phase4_fold_carry(
    s_buf: *const I128,
    c: *mut i64,
    m_len: u32,
    fp: &MegaFoldParams,
    post_mul: i32,
    s_a: *mut I192,
    s_q: *mut I128,
    tile_idx: u32,
    tid: u32,
    nthreads: u32,
) {
    let base = tile_idx * LBSF_CARRY_TILE;
    if base >= fp.k_in {
        return;
    }
    let end = if base + LBSF_CARRY_TILE < fp.k_in { base + LBSF_CARRY_TILE } else { fp.k_in };
    let lo = if base >= LBSF_CARRY_PASS { base - LBSF_CARRY_PASS } else { 0 };
    let hi = if end + LBSF_CARRY_PASS < fp.k_in { end + LBSF_CARRY_PASS } else { fp.k_in };
    let lc = hi - lo;

    let mut idx = tid;
    while idx < lc {
        unsafe { *s_a.add(idx as usize) = fold_at_j(lo + idx, m_len, fp, post_mul, s_buf) };
        idx += nthreads;
    }
    thread::sync_threads();

    let mut pass = 0u32;
    while pass < LBSF_CARRY_PASS {
        let mut idx = tid;
        while idx < lc {
            unsafe {
                let (q, rem) = if pass == 0 {
                    round_div_rem_192x64(*s_a.add(idx as usize), &fp.recip)
                } else {
                    let cur = *s_a.add(idx as usize);
                    round_div_rem_128x64(I128 { lo: cur.w0, hi: cur.w1 as i64 }, &fp.recip)
                };
                *s_q.add(idx as usize) = q;
                let rt = i128_from_i64(rem);
                *s_a.add(idx as usize) = I192 {
                    w0: rt.lo,
                    w1: rt.hi as u64,
                    w2: if rt.hi < 0 { -1 } else { 0 },
                };
            }
            idx += nthreads;
        }
        thread::sync_threads();
        let mut idx = tid;
        while idx < lc {
            unsafe {
                let mut addv = I128 { lo: 0, hi: 0 };
                if lo + idx == 0 {
                    addv = i128_add(addv, *s_q);
                    if lc > 1 {
                        addv = i128_add(addv, *s_q.add(1));
                    }
                } else {
                    if idx > 0 {
                        addv = i128_add(addv, *s_q.add((idx - 1) as usize));
                    }
                    if idx + 1 < lc {
                        addv = i128_add(addv, *s_q.add((idx + 1) as usize));
                    }
                }
                let cur = *s_a.add(idx as usize);
                let sum = i128_add(I128 { lo: cur.w0, hi: cur.w1 as i64 }, addv);
                *s_a.add(idx as usize) = I192 {
                    w0: sum.lo,
                    w1: sum.hi as u64,
                    w2: if sum.hi < 0 { -1 } else { 0 },
                };
            }
            idx += nthreads;
        }
        thread::sync_threads();
        pass += 1;
    }

    let mut j = base + tid;
    while j < end {
        unsafe { *c.add(j as usize) = (*s_a.add((j - lo) as usize)).w0 as i64 };
        j += nthreads;
    }
}

// ============================================================================
// Exported Kernels: Batched (for CUDA Graph 100-bit capture) & Single-Slot
// ============================================================================

#[kernel]
#[launch_bounds(256)]
pub fn lbsf_s4_p1_batch(slots: *const LbsfBatchSlot, tab: BaileyViewS4) {
    if !valid_mega_scope(&tab) {
        return;
    }
    let s_tile = DynamicSharedArray::<C32, 16>::get();
    let sl = (thread::blockIdx_y() >> 2) as usize;
    let ch = (thread::blockIdx_y() & 3) as usize;
    unsafe {
        let sr = *slots.add(sl);
        exec_phase1_tile(sr.c, sr.w[ch], s_tile, &tab, sr.k_in, ch, thread::blockIdx_x(), thread::threadIdx_x(), thread::blockDim_x());
    }
}

#[kernel]
#[launch_bounds(256)]
pub fn lbsf_s4_p2_batch(slots: *const LbsfBatchSlot, tab: BaileyViewS4) {
    if !valid_mega_scope(&tab) {
        return;
    }
    let sm = DynamicSharedArray::<C32, 16>::get();
    let sl = (thread::blockIdx_y() >> 2) as usize;
    let ch = (thread::blockIdx_y() & 3) as usize;
    unsafe {
        let sr = *slots.add(sl);
        exec_phase2_sq_tile(sr.w[ch], sm, &tab, ch, thread::blockIdx_x(), thread::threadIdx_x(), thread::blockDim_x());
    }
}

#[kernel]
#[launch_bounds(256)]
pub fn lbsf_s4_p3_batch(slots: *const LbsfBatchSlot, tab: BaileyViewS4) {
    if !valid_mega_scope(&tab) {
        return;
    }
    let pr_dyn = DynamicSharedArray::<C32, 16>::get();
    unsafe {
        let sr = *slots.add(thread::blockIdx_y() as usize);
        exec_phase3_tile(
            [sr.w[0] as *const C32, sr.w[1] as *const C32, sr.w[2] as *const C32, sr.w[3] as *const C32],
            sr.s_buf,
            pr_dyn,
            &tab,
            thread::blockIdx_x(),
            thread::threadIdx_x(),
            thread::blockDim_x(),
        );
    }
}

#[kernel]
#[launch_bounds(256)]
pub fn lbsf_s4_p4_batch(slots: *const LbsfBatchSlot, m_len: u32, d_step_base: *const u32, step_off: u32, post_mul_hi: i32) {
    let raw = DynamicSharedArray::<u8, 16>::get();
    let s_a = raw as *mut I192;
    let len = (LBSF_CARRY_TILE + 2 * LBSF_CARRY_PASS) as usize;
    let s_q = unsafe { s_a.add(len) } as *mut I128;
    unsafe {
        let sr = *slots.add(thread::blockIdx_y() as usize);
        let cur_step = (*d_step_base) + step_off;
        let bit_pos = sr.start_bit - cur_step;
        let bit = ((*sr.exp_words.add((bit_pos >> 6) as usize) >> (bit_pos & 63)) & 1) as i32;
        let post_mul = if bit != 0 { post_mul_hi } else { 0 };
        exec_phase4_fold_carry(
            sr.s_buf,
            sr.c,
            m_len,
            &sr.fp,
            post_mul,
            s_a,
            s_q,
            thread::blockIdx_x(),
            thread::threadIdx_x(),
            thread::blockDim_x(),
        );
    }
}

#[kernel]
#[launch_bounds(256)]
pub fn lbsf_s4_p1_single(c: *const i64, w0: *mut C32, w1: *mut C32, w2: *mut C32, w3: *mut C32, tab: BaileyViewS4, k_in: u32) {
    if !valid_mega_scope(&tab) {
        return;
    }
    let s_tile = DynamicSharedArray::<C32, 16>::get();
    let ch = thread::blockIdx_y() as usize;
    let w = [w0, w1, w2, w3][ch];
    unsafe { exec_phase1_tile(c, w, s_tile, &tab, k_in, ch, thread::blockIdx_x(), thread::threadIdx_x(), thread::blockDim_x()) };
}

#[kernel]
#[launch_bounds(256)]
pub fn lbsf_s4_p2_single(w0: *mut C32, w1: *mut C32, w2: *mut C32, w3: *mut C32, tab: BaileyViewS4) {
    if !valid_mega_scope(&tab) {
        return;
    }
    let sm = DynamicSharedArray::<C32, 16>::get();
    let ch = thread::blockIdx_y() as usize;
    let w = [w0, w1, w2, w3][ch];
    unsafe { exec_phase2_sq_tile(w, sm, &tab, ch, thread::blockIdx_x(), thread::threadIdx_x(), thread::blockDim_x()) };
}

#[kernel]
#[launch_bounds(128)]
pub fn lbsf_s4_mul_p2(
    wa0: *mut C32,
    wa1: *mut C32,
    wa2: *mut C32,
    wa3: *mut C32,
    wb0: *const C32,
    wb1: *const C32,
    wb2: *const C32,
    wb3: *const C32,
    tab: BaileyViewS4,
) {
    if !valid_mega_scope(&tab) {
        return;
    }
    let sm_a = DynamicSharedArray::<C32, 16>::get();
    let sm_b = unsafe { sm_a.add(LBSF_MAX_SMEM_2K) };
    let ch = thread::blockIdx_y() as usize;
    let r = thread::blockIdx_x();
    let tid = thread::threadIdx_x();
    let nthreads = thread::blockDim_x();
    let w_a = [wa0, wa1, wa2, wa3][ch];
    let w_b = [wb0, wb1, wb2, wb3][ch];
    let op = Ops { p: tab.p[ch], inv64: tab.inv64[ch] };
    let sm_ae = sm_a;
    let sm_ao = unsafe { sm_a.add(LBSF_MAX_SMEM_1K) };
    let sm_be = sm_b;
    let sm_bo = unsafe { sm_b.add(LBSF_MAX_SMEM_1K) };

    let mut k2 = tid;
    while k2 < tab.k2 {
        let sk = smem_swz(k2);
        unsafe {
            *sm_ae.add(sk) = ld_cg_c32(w_a.add((2 * r as usize) * (tab.k2 as usize) + (k2 as usize)));
            *sm_ao.add(sk) = ld_cg_c32(w_a.add(((2 * r as usize) + 1) * (tab.k2 as usize) + (k2 as usize)));
            *sm_be.add(sk) = ld_cg_c32(w_b.add((2 * r as usize) * (tab.k2 as usize) + (k2 as usize)));
            *sm_bo.add(sk) = ld_cg_c32(w_b.add(((2 * r as usize) + 1) * (tab.k2 as usize) + (k2 as usize)));
        }
        k2 += nthreads;
    }
    thread::sync_threads();
    unsafe {
        ntt_pow2_r8_smem_batched(&tab, op, ch, sm_a, 2, 0, LBSF_MAX_SMEM_1K as u32, tab.k2, -1, tid, nthreads, 1);
        ntt_pow2_r8_smem_batched(&tab, op, ch, sm_b, 2, 0, LBSF_MAX_SMEM_1K as u32, tab.k2, -1, tid, nthreads, 1);
    }
    let mut k2 = tid;
    while k2 < tab.k2 {
        let sk = smem_swz(k2);
        let kev = k2 * tab.k1 + 2 * r;
        let kod = kev + 1;
        unsafe {
            let ze_a = eta_pos_mul(&tab, op, ch, 4u64 * kev as u64 + 1, *sm_ae.add(sk), true);
            let zo_a = eta_pos_mul(&tab, op, ch, 4u64 * kod as u64 + 1, *sm_ao.add(sk), true);
            let ze_b = eta_pos_mul(&tab, op, ch, 4u64 * kev as u64 + 1, *sm_be.add(sk), true);
            let zo_b = eta_pos_mul(&tab, op, ch, 4u64 * kod as u64 + 1, *sm_bo.add(sk), true);
            let ae = mul_bar31(ze_a.re, ze_b.re, op.p, op.inv64);
            let be = mul_bar31(ze_a.im, ze_b.im, op.p, op.inv64);
            let ao = mul_bar31(zo_a.re, zo_b.re, op.p, op.inv64);
            let bo = mul_bar31(zo_a.im, zo_b.im, op.p, op.inv64);
            *sm_ae.add(sk) = C32 { re: ae, im: ao };
            *sm_ao.add(sk) = C32 { re: be, im: bo };
        }
        k2 += nthreads;
    }
    thread::sync_threads();
    let mut k2 = tid;
    while k2 < tab.k2 {
        unsafe { *sm_a.add(smem_swz(tab.k2 + k2)) = *sm_ao.add(smem_swz(k2)) };
        k2 += nthreads;
    }
    thread::sync_threads();
    unsafe { ntt_pow2_r8_smem(&tab, op, ch, sm_a, tab.k1_idct, 1, tid, nthreads) };
    let k2_mask = tab.k2 - 1;
    let mut q1 = tid;
    while q1 < tab.k1_idct {
        let dst = (((2 * r + (q1 >> tab.log_k2)) as usize) << tab.log_k2) + ((q1 & k2_mask) as usize);
        unsafe {
            *w_a.add(dst) = omega_mul_cmplx(&tab, op, ch, *sm_a.add(smem_swz(q1)), (r as i64) * (q1 as i64));
        }
        q1 += nthreads;
    }
}

#[kernel]
#[launch_bounds(256)]
pub fn lbsf_s4_p3_single(w0: *const C32, w1: *const C32, w2: *const C32, w3: *const C32, s_buf: *mut I128, tab: BaileyViewS4) {
    if !valid_mega_scope(&tab) {
        return;
    }
    let pr_dyn = DynamicSharedArray::<C32, 16>::get();
    unsafe { exec_phase3_tile([w0, w1, w2, w3], s_buf, pr_dyn, &tab, thread::blockIdx_x(), thread::threadIdx_x(), thread::blockDim_x()) };
}

#[kernel]
#[launch_bounds(256)]
pub fn lbsf_s4_p4_single(s_buf: *const I128, c: *mut i64, m_len: u32, fp: MegaFoldParams, post_mul: i32) {
    let raw = DynamicSharedArray::<u8, 16>::get();
    let s_a = raw as *mut I192;
    let len = (LBSF_CARRY_TILE + 2 * LBSF_CARRY_PASS) as usize;
    let s_q = unsafe { s_a.add(len) } as *mut I128;
    unsafe {
        exec_phase4_fold_carry(s_buf, c, m_len, &fp, post_mul, s_a, s_q, thread::blockIdx_x(), thread::threadIdx_x(), thread::blockDim_x());
    }
}

#[kernel]
pub fn lbsf_s4_inc_step(d_step_base: *mut u32, delta: u32) {
    if thread::threadIdx_x() == 0 && thread::blockIdx_x() == 0 {
        unsafe { *d_step_base += delta };
    }
}

#[kernel]
pub fn lbsf_s4_corrupt_limb(c: *mut i64, idx: u32) {
    if thread::threadIdx_x() == 0 && thread::blockIdx_x() == 0 {
        unsafe { *c.add(idx as usize) ^= 1 };
    }
}
