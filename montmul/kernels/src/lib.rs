//! CUDA kernels for the M31 × M61 right-angle transform, compiled to PTX by cuda-oxide and
//! loaded by the host crate's `gpu::device`.
//!
//! Results match `src/cpu.rs` and `src/field.rs` of the host crate bit for bit. One thread
//! block owns one vector. Vectors are raw pointers into shared or global memory, never
//! references, because a reference held across a barrier is undefined behaviour.

use cuda_device::{DynamicSharedArray, kernel, launch_bounds, ptx_asm, thread, warp};

pub const P1: u32 = 0x7fff_ffff;
pub const P2: u64 = 0x1fff_ffff_ffff_ffff;
/// Stride in u32 words per cooperative team in `Slots::sync` (matches `device::TEAM_SYNC_WORDS`).
const TEAM_SYNC_WORDS: usize = 1284;
/// Coefficients per thread in one carry chunk; at least 2, so that adding a neighbour's carry
/// (below 2^64) leaves a carry of 0 or 1 (see `block_carry`).
const CARRY_E: u32 = 2;
const _: () = assert!(CARRY_E >= 2);

/// An element of GF(M31²), laid out as the host's `field::F1`.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub struct F1 {
    pub re: u32,
    pub im: u32,
}

/// An element of GF(M61²), laid out as the host's `field::F2`.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct F2 {
    pub re: u64,
    pub im: u64,
}

/// Tables for one complex length n in device memory (see `field::FieldTables`; tw and itw are
/// followed by per-pass runs, see `gpu::device::radix4_twiddles`), passed by value. The host
/// mirrors this layout in `gpu::device::Tab`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Tab {
    pub tw1: *const F1,
    pub itw1: *const F1,
    pub w1: *const F1,
    pub iw1: *const F1,
    pub tw2: *const F2,
    pub itw2: *const F2,
    pub w2: *const F2,
    pub iw2: *const F2,
    pub n: u32,
    pub logn: u32,
    pub crt_inv: u32,
    /// Nonzero: spectra stay in swz order between `dif` and `dit` (see `at` and `swizzled`);
    /// `steps` sets it, the host passes 0 (`mul_slots` relies on that: its `pointwise_const`
    /// operand b is a natural-order spectrum).
    pub swz: u32,
}

/// Tables of the wraparound path (spec section 9) for transform length h = L/4: `tab` at length
/// h (its weights unused). `tab.n` = 0 when the path is off. The host mirrors this layout in
/// `gpu::device::HalfTab`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HalfTab {
    pub tab: Tab,
}

// ---- GF(M31) and GF(M61) ----

#[inline(always)]
fn add1(a: u32, b: u32) -> u32 {
    let s = a + b;
    if s >= P1 { s - P1 } else { s }
}
#[inline(always)]
fn sub1(a: u32, b: u32) -> u32 {
    if a >= b { a - b } else { a + P1 - b }
}
#[inline(always)]
fn mul1(a: u32, b: u32) -> u32 {
    let t = a as u64 * b as u64;
    let s = (t as u32 & P1) + (t >> 31) as u32;
    if s >= P1 { s - P1 } else { s }
}
/// t mod M31, canonical, for t < 2^63 (so t >> 31 < 2^32 and the folded sum is at most
/// 2 · M31 + 1, which two subtractions reduce).
#[inline(always)]
fn red1(t: u64) -> u32 {
    let hi = (t >> 31) as u32;
    let s = (t as u32 & P1) + (hi & P1) + (hi >> 31);
    let s = if s >= P1 { s - P1 } else { s };
    if s >= P1 { s - P1 } else { s }
}
#[inline(always)]
fn add2(a: u64, b: u64) -> u64 {
    let s = a + b;
    if s >= P2 { s - P2 } else { s }
}
#[inline(always)]
fn sub2(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { a + P2 - b }
}
#[inline(always)]
fn mul2(a: u64, b: u64) -> u64 {
    let lo = a.wrapping_mul(b);
    let hi = ((a as u128 * b as u128) >> 64) as u64; // one mul.hi.u64
    let s = (lo & P2) + ((hi << 3) | (lo >> 61));
    if s >= P2 { s - P2 } else { s }
}
// ---- GF(p²), i² = −1 ----

#[inline(always)]
fn cadd1(a: F1, b: F1) -> F1 {
    F1 { re: add1(a.re, b.re), im: add1(a.im, b.im) }
}
#[inline(always)]
fn csub1(a: F1, b: F1) -> F1 {
    F1 { re: sub1(a.re, b.re), im: sub1(a.im, b.im) }
}
#[inline(always)]
fn cmul1(a: F1, b: F1) -> F1 {
    // Each part is a sum of two products of canonical factors (P1 − b.im at most M31),
    // reduced once.
    let m = |x: u32, y: u32| x as u64 * y as u64;
    F1 { re: red1(m(a.re, b.re) + m(a.im, P1 - b.im)), im: red1(m(a.re, b.im) + m(a.im, b.re)) }
}
#[inline(always)]
fn csqr1(a: F1) -> F1 {
    let m = mul1(a.re, a.im);
    F1 { re: mul1(add1(a.re, a.im), sub1(a.re, a.im)), im: add1(m, m) }
}
#[inline(always)]
fn cscale1(a: F1, c: u32) -> F1 {
    let c = if c >= P1 { c - P1 } else { c };
    F1 { re: mul1(a.re, c), im: mul1(a.im, c) }
}

#[inline(always)]
fn cadd2(a: F2, b: F2) -> F2 {
    F2 { re: add2(a.re, b.re), im: add2(a.im, b.im) }
}
#[inline(always)]
fn csub2(a: F2, b: F2) -> F2 {
    F2 { re: sub2(a.re, b.re), im: sub2(a.im, b.im) }
}
#[inline(always)]
fn cmul2(a: F2, b: F2) -> F2 {
    // Karatsuba: three base multiplications.
    let ac = mul2(a.re, b.re);
    let bd = mul2(a.im, b.im);
    let m = mul2(add2(a.re, a.im), add2(b.re, b.im));
    F2 { re: sub2(ac, bd), im: sub2(m, add2(ac, bd)) }
}
#[inline(always)]
fn csqr2(a: F2) -> F2 {
    let m = mul2(a.re, a.im);
    F2 { re: mul2(add2(a.re, a.im), sub2(a.re, a.im)), im: add2(m, m) }
}
#[inline(always)]
fn cscale2(a: F2, c: u32) -> F2 {
    F2 { re: mul2(a.re, c as u64), im: mul2(a.im, c as u64) }
}

// ---- Block-level transform pieces (a1, a2 may point to shared or global memory) ----

#[inline(always)]
fn mod_p1_signed(d: i64) -> u32 {
    let a = d.unsigned_abs();
    let s = ((a & P1 as u64) + (a >> 31)) as u32;
    let r = if s >= P1 { s - P1 } else { s };
    if d >= 0 || r == 0 { r } else { P1 - r }
}

#[inline(always)]
fn mod_p2_signed(d: i64) -> u64 {
    if d >= 0 {
        d as u64
    } else {
        let a = d.unsigned_abs();
        if a == 0 { 0 } else { P2 - a }
    }
}

/// Element `i` of `load_limbs`: `lim[i]` (0 for `i ≥ cnt`) as real part, weighted by ζ^i.
#[inline(always)]
unsafe fn load_elem(lim: *const u32, cnt: u32, t: &Tab, i: usize) -> (F1, F2) {
    let w = limb_w(t);
    let (v1, v2) = if w <= 32 {
        let v = if (i as u32) < cnt { unsafe { ld_cg_u32(lim.add(i)) } } else { 0 };
        (v % P1, v as u64)
    } else {
        let d = if (i as u32) < cnt {
            let xq = unsafe { ld_limb(lim, i, w) };
            let bq = xq >> (w - 1);
            let b_prev = if i > 0 { unsafe { ld_limb(lim, i - 1, w) >> (w - 1) } } else { 0 };
            (xq as i64) - ((bq as i64) << w) + (b_prev as i64)
        } else {
            0
        };
        (mod_p1_signed(d), mod_p2_signed(d))
    };
    let (w1, w2) = unsafe { (*t.w1.add(i), *t.w2.add(i)) };
    (F1 { re: mul1(w1.re, v1), im: mul1(w1.im, v1) }, F2 { re: mul2(w2.re, v2), im: mul2(w2.im, v2) })
}

/// Coefficients `lim[0..cnt)` (cnt ≤ n) as real parts, weighted by ζ^j.
#[inline(always)]
unsafe fn load_limbs(lim: *const u32, cnt: u32, a1: *mut F1, a2: *mut F2, t: &Tab) {
    let mut j = thread::threadIdx_x();
    while j < t.n {
        let i = j as usize;
        unsafe {
            let (v1, v2) = load_elem(lim, cnt, t, i);
            *a1.add(i) = v1;
            *a2.add(i) = v2;
        }
        j += thread::blockDim_x();
    }
}

/// GF(p²) operations shared by the butterflies of both fields.
trait Gf: Copy {
    fn add(self, b: Self) -> Self;
    fn sub(self, b: Self) -> Self;
    fn mul(self, b: Self) -> Self;
    fn conj(self) -> Self;
    /// self + i · b.
    fn add_i(self, b: Self) -> Self;
    /// self − i · b.
    fn sub_i(self, b: Self) -> Self;
}

impl Gf for F1 {
    #[inline(always)]
    fn add(self, b: F1) -> F1 {
        cadd1(self, b)
    }
    #[inline(always)]
    fn sub(self, b: F1) -> F1 {
        csub1(self, b)
    }
    #[inline(always)]
    fn mul(self, b: F1) -> F1 {
        cmul1(self, b)
    }
    #[inline(always)]
    fn conj(self) -> F1 {
        F1 { re: self.re, im: sub1(0, self.im) }
    }
    #[inline(always)]
    fn add_i(self, b: F1) -> F1 {
        F1 { re: sub1(self.re, b.im), im: add1(self.im, b.re) }
    }
    #[inline(always)]
    fn sub_i(self, b: F1) -> F1 {
        F1 { re: add1(self.re, b.im), im: sub1(self.im, b.re) }
    }
}

impl Gf for F2 {
    #[inline(always)]
    fn add(self, b: F2) -> F2 {
        cadd2(self, b)
    }
    #[inline(always)]
    fn sub(self, b: F2) -> F2 {
        csub2(self, b)
    }
    #[inline(always)]
    fn mul(self, b: F2) -> F2 {
        cmul2(self, b)
    }
    #[inline(always)]
    fn conj(self) -> F2 {
        F2 { re: self.re, im: sub2(0, self.im) }
    }
    #[inline(always)]
    fn add_i(self, b: F2) -> F2 {
        F2 { re: sub2(self.re, b.im), im: add2(self.im, b.re) }
    }
    #[inline(always)]
    fn sub_i(self, b: F2) -> F2 {
        F2 { re: add2(self.re, b.im), im: sub2(self.im, b.re) }
    }
}

/// Two DIF stages on a[i0 + {0, q, 2q, 3q}] (spans 2q and q) as one radix-4 butterfly, with
/// twiddles w1 = W^j, w2 = W^2j and w3 = W^3j of the block's 4q-th root W. W^q = i in both
/// fields, so the result equals two radix-2 stages with three multiplications instead of four.
/// With `UNIT` (q = 1, so j = 0) every twiddle is 1 and w1, w2, w3 are unused. `SIN` and
/// `SOUT` read and write element i at swz(i) (see `at`).
#[inline(always)]
unsafe fn dif4<T: Gf, const UNIT: bool, const SIN: bool, const SOUT: bool>(a: *mut T, i0: usize, q: usize, w1: T, w2: T, w3: T) {
    let mul = |y: T, w: T| if UNIT { y } else { y.mul(w) };
    let (r, w) = (|k: usize| at::<SIN>(i0 + k * q), |k: usize| at::<SOUT>(i0 + k * q));
    unsafe {
        let (x0, x1, x2, x3) = (*a.add(r(0)), *a.add(r(1)), *a.add(r(2)), *a.add(r(3)));
        let (y0, y1, y2, y3) = (x0.add(x2), x1.add(x3), x0.sub(x2), x1.sub(x3));
        fence::<SIN, SOUT>();
        *a.add(w(0)) = y0.add(y1);
        *a.add(w(1)) = mul(y0.sub(y1), w2);
        *a.add(w(2)) = mul(y2.add_i(y3), w1);
        *a.add(w(3)) = mul(y2.sub_i(y3), w3);
    }
}

/// Two DIT stages on a[i0 + {0, q, 2q, 3q}] (spans q and 2q) as one radix-4 butterfly, with
/// twiddles w1 = V^j, w2 = V^2j and w3 = V^3j of the block's inverse root V, V^q = −i; `UNIT`,
/// `SIN` and `SOUT` as for `dif4`.
#[inline(always)]
unsafe fn dit4<T: Gf, const UNIT: bool, const SIN: bool, const SOUT: bool>(a: *mut T, i0: usize, q: usize, w1: T, w2: T, w3: T) {
    let mul = |y: T, w: T| if UNIT { y } else { y.mul(w) };
    let (r, w) = (|k: usize| at::<SIN>(i0 + k * q), |k: usize| at::<SOUT>(i0 + k * q));
    unsafe {
        let (x0, x1, x2, x3) = (*a.add(r(0)), mul(*a.add(r(1)), w2), mul(*a.add(r(2)), w1), mul(*a.add(r(3)), w3));
        let (y0, y1, y2, y3) = (x0.add(x1), x0.sub(x1), x2.add(x3), x2.sub(x3));
        fence::<SIN, SOUT>();
        *a.add(w(0)) = y0.add(y2);
        *a.add(w(2)) = y0.sub(y2);
        *a.add(w(1)) = y1.sub_i(y3);
        *a.add(w(3)) = y1.add_i(y3);
    }
}

/// swz(i) = i ^ (((i >> 3) ^ (i >> 4)) & 7) when `S`, else i. swz permutes each aligned block
/// of 8 elements and is its own inverse. In that order the span-1 radix-4 pass (each thread's
/// 4 elements contiguous) reads and writes shared memory without bank conflicts, and the span-4
/// pass with half as many. With an even number of stages these are the last DIF and the first
/// DIT passes, so when `swizzled` the spectrum stays in swz order between `dif` and `dit`.
#[inline(always)]
fn at<const S: bool>(i: usize) -> usize {
    if S { i ^ (((i >> 3) ^ (i >> 4)) & 7) } else { i }
}

/// Spectra of `t` in swz order: `Tab::swz` set and log₂ n at least 4 (every DIF and
/// DIT stage range that ends or starts at log₂ n then holds both passes).
#[inline(always)]
fn swizzled(t: &Tab) -> bool {
    (t.swz & 1) != 0 && t.logn >= 4
}

#[inline(always)]
fn limb_w(t: &Tab) -> u32 {
    32 + (t.swz >> 8)
}

/// Between a radix-4 group's reads and writes when their orders differ: the writes can land on
/// elements that the group's other lanes (span 4: four consecutive lanes share 16 elements)
/// have yet to read.
#[inline(always)]
fn fence<const SIN: bool, const SOUT: bool>() {
    if SIN != SOUT {
        warp::sync_mask(0xf << (thread::threadIdx_x() % 32 & !3));
    }
}

/// One radix-4 pass over the first `len` elements: DIF stages with second span q = 2^lq, or DIT
/// stages with first span q; `UNIT`, `SIN` and `SOUT` as for `dif4`.
#[inline(always)]
unsafe fn pass4<const DIF: bool, const UNIT: bool, const SIN: bool, const SOUT: bool>(a1: *mut F1, a2: *mut F2, t: &Tab, lq: u32, len: u32) {
    thread::sync_threads();
    let q = 1u32 << lq;
    let mut b = thread::threadIdx_x();
    while b < len >> 2 {
        let j = b & (q - 1);
        let i0 = (((b >> lq) << (lq + 2)) + j) as usize;
        let w1 = (2 * t.n - 6 * q + j) as usize;
        let (w2, w3) = (w1 + q as usize, w1 + 2 * q as usize);
        unsafe {
            if DIF {
                dif4::<_, UNIT, SIN, SOUT>(a1, i0, q as usize, *t.tw1.add(w1), *t.tw1.add(w2), *t.tw1.add(w3));
                dif4::<_, UNIT, SIN, SOUT>(a2, i0, q as usize, *t.tw2.add(w1), *t.tw2.add(w2), *t.tw2.add(w3));
            } else {
                dit4::<_, UNIT, SIN, SOUT>(a1, i0, q as usize, *t.itw1.add(w1), *t.itw1.add(w2), *t.itw1.add(w3));
                dit4::<_, UNIT, SIN, SOUT>(a2, i0, q as usize, *t.itw2.add(w1), *t.itw2.add(w2), *t.itw2.add(w3));
            }
        }
        b += thread::blockDim_x();
    }
}

/// Decimation in frequency, natural order in, bit-reversed order out (swz order when
/// `swizzled`, see `at`). With `TILED` (global mode) the stages that act within blocks of at
/// most 2^TILE_LOG elements run on tiles in shared memory (see `tiles`).
#[inline(always)]
unsafe fn dif<const TILED: bool>(a1: *mut F1, a2: *mut F2, t: &Tab) {
    unsafe {
        if TILED { tiles::<true>(a1, a2, t) } else { dif_stages(a1, a2, t, 0, t.logn, t.n) }
    }
}

/// DIF stages s_from..s_to on the first `len` elements, which hold whole blocks of the stages'
/// span. Radix 4 (stages s and s + 1 per barrier), with a leading radix-2 stage s_from when the
/// count is odd.
#[inline(always)]
unsafe fn dif_stages(a1: *mut F1, a2: *mut F2, t: &Tab, s_from: u32, s_to: u32, len: u32) {
    let mut s = s_from;
    if (s_to - s) & 1 != 0 {
        // Stage s: span h = 2^(log₂ n − 1 − s), twiddle index j << s.
        let lh = t.logn - 1 - s;
        let h = 1u32 << lh;
        thread::sync_threads();
        let mut b = thread::threadIdx_x();
        while b < len >> 1 {
            let j = b & (h - 1);
            let i0 = ((b >> lh) << (lh + 1)) + j;
            let (i0, i1, w) = (i0 as usize, (i0 + h) as usize, (j << s) as usize);
            unsafe {
                let (u1, v1) = (*a1.add(i0), *a1.add(i1));
                *a1.add(i0) = cadd1(u1, v1);
                *a1.add(i1) = cmul1(csub1(u1, v1), *t.tw1.add(w));
                let (u2, v2) = (*a2.add(i0), *a2.add(i1));
                *a2.add(i0) = cadd2(u2, v2);
                *a2.add(i1) = cmul2(csub2(u2, v2), *t.tw2.add(w));
            }
            b += thread::blockDim_x();
        }
        s += 1;
    }
    // When `swizzled` and the stages end at log₂ n, the last two passes (spans 4 and 1, the
    // latter with unit twiddles) leave swz order.
    let swz = s_to == t.logn && s_to - s >= 4 && swizzled(t);
    let unit = !swz && s_to == t.logn && s_to - s >= 2;
    let end = if swz { s_to - 4 } else if unit { s_to - 2 } else { s_to };
    while s + 2 <= end {
        unsafe { pass4::<true, false, false, false>(a1, a2, t, t.logn - 2 - s, len) };
        s += 2;
    }
    if swz {
        unsafe {
            pass4::<true, false, false, true>(a1, a2, t, 2, len);
            pass4::<true, true, true, true>(a1, a2, t, 0, len);
        }
    } else if unit {
        unsafe { pass4::<true, true, false, false>(a1, a2, t, 0, len) };
    }
    thread::sync_threads();
}

/// Decimation in time, bit-reversed order in (swz order when `swizzled`, see `at`), natural
/// order out, then unweighting by ζ^−j / n.
#[inline(always)]
unsafe fn dit<const TILED: bool>(a1: *mut F1, a2: *mut F2, t: &Tab) {
    unsafe { dit_raw::<TILED>(a1, a2, t) };
    let mut j = thread::threadIdx_x();
    while j < t.n {
        let i = j as usize;
        unsafe {
            *a1.add(i) = cmul1(*a1.add(i), *t.iw1.add(i));
            *a2.add(i) = cmul2(*a2.add(i), *t.iw2.add(i));
        }
        j += thread::blockDim_x();
    }
    thread::sync_threads();
}

/// Decimation in time without the unweighting; `TILED` as for `dif`.
#[inline(always)]
unsafe fn dit_raw<const TILED: bool>(a1: *mut F1, a2: *mut F2, t: &Tab) {
    unsafe {
        if TILED { tiles::<false>(a1, a2, t) } else { dit_stages(a1, a2, t, t.logn, 0, t.n) }
    }
}

/// DIT stages s_hi − 1 down to s_lo on the first `len` elements, which hold whole blocks of
/// the stages' span. Radix 4 (stages s − 1 and s − 2 per barrier), with a trailing radix-2
/// stage s_lo when the count is odd.
#[inline(always)]
unsafe fn dit_stages(a1: *mut F1, a2: *mut F2, t: &Tab, s_hi: u32, s_lo: u32, len: u32) {
    // When `swizzled` and the stages start at log₂ n, the first two passes take swz order (see
    // `dif_stages`).
    let mut s = s_hi;
    if s_hi == t.logn && s_hi - s_lo >= 4 && swizzled(t) {
        unsafe {
            pass4::<false, true, true, true>(a1, a2, t, 0, len);
            pass4::<false, false, true, false>(a1, a2, t, 2, len);
        }
        s -= 4;
    } else if s_hi == t.logn && s_hi - s_lo >= 2 {
        unsafe { pass4::<false, true, false, false>(a1, a2, t, 0, len) };
        s -= 2;
    }
    while s >= s_lo + 2 {
        unsafe { pass4::<false, false, false, false>(a1, a2, t, t.logn - s, len) };
        s -= 2;
    }
    if s == s_lo + 1 {
        // Stage s_lo: span h = 2^(log₂ n − 1 − s_lo), twiddle index j << s_lo.
        let lh = t.logn - 1 - s_lo;
        let h = 1u32 << lh;
        thread::sync_threads();
        let mut b = thread::threadIdx_x();
        while b < len >> 1 {
            let j = b & (h - 1);
            let i0 = ((b >> lh) << (lh + 1)) + j;
            let (i0, i1, w) = (i0 as usize, (i0 + h) as usize, (j << s_lo) as usize);
            unsafe {
                let (u1, v1) = (*a1.add(i0), cmul1(*a1.add(i1), *t.itw1.add(w)));
                *a1.add(i0) = cadd1(u1, v1);
                *a1.add(i1) = csub1(u1, v1);
                let (u2, v2) = (*a2.add(i0), cmul2(*a2.add(i1), *t.itw2.add(w)));
                *a2.add(i0) = cadd2(u2, v2);
                *a2.add(i1) = csub2(u2, v2);
            }
            b += thread::blockDim_x();
        }
    }
    thread::sync_threads();
}

/// log₂ of the largest global-mode tile, in elements of both fields (24 bytes each).
const TILE_LOG: u32 = 12;
/// log₂ of one half-transform partner tile when h > 2^TILE_LOG (two partner tiles share 2^TILE_LOG elements).
const HALF_TILE_LOG: u32 = TILE_LOG - 1;
/// Byte offset of the global-mode tiles in dynamic shared memory, after the carry scratch of
/// up to 1,024 threads (`block_carry`). The F2 tile comes first, then the F1 tile.
const TILE_OFFSET: usize = 528;

/// First stage of length 2^logn that runs in tiles: stages s ≥ s0 act within blocks of
/// 2^(logn − s0) ≤ 2^TILE_LOG elements.
#[inline(always)]
const fn tile_stage(logn: u32) -> u32 {
    logn.saturating_sub(TILE_LOG)
}

/// Outer DIF stages 0..s0 in a 2^tlog-element shared-memory column tile `b1, b2` for column
/// batch `c0` (where columns have stride `1 << col_log` in the length-n array).
#[inline(always)]
unsafe fn col_dif_stages(b1: *mut F1, b2: *mut F2, t: &Tab, s0: u32, col_log: u32, tlog: u32, c0: u32) {
    let log_c = tlog - s0;
    let c_mask = (1u32 << log_c) - 1;
    let mut s = 0;
    if s0 & 1 != 0 {
        thread::sync_threads();
        let mut b = thread::threadIdx_x();
        while b < 1u32 << (tlog - 1) {
            let w = (((b >> log_c) << col_log) + c0 + (b & c_mask)) as usize;
            let (i0, i1) = (b as usize, (b + (1u32 << (tlog - 1))) as usize);
            unsafe {
                let (u1, v1) = (*b1.add(i0), *b1.add(i1));
                *b1.add(i0) = cadd1(u1, v1);
                *b1.add(i1) = cmul1(csub1(u1, v1), *t.tw1.add(w));
                let (u2, v2) = (*b2.add(i0), *b2.add(i1));
                *b2.add(i0) = cadd2(u2, v2);
                *b2.add(i1) = cmul2(csub2(u2, v2), *t.tw2.add(w));
            }
            b += thread::blockDim_x();
        }
        s += 1;
    }
    while s + 2 <= s0 {
        let lq_local = tlog - 2 - s;
        let q_local = 1u32 << lq_local;
        let q_global = 1u32 << (t.logn - 2 - s);
        thread::sync_threads();
        let mut b = thread::threadIdx_x();
        while b < 1u32 << (tlog - 2) {
            let j_local = b & (q_local - 1);
            let i0 = (((b >> lq_local) << (lq_local + 2)) + j_local) as usize;
            let j_global = ((j_local >> log_c) << col_log) + c0 + (j_local & c_mask);
            let w1 = (2 * t.n - 6 * q_global + j_global) as usize;
            let (w2, w3) = (w1 + q_global as usize, w1 + 2 * q_global as usize);
            unsafe {
                dif4::<_, false, false, false>(b1, i0, q_local as usize, *t.tw1.add(w1), *t.tw1.add(w2), *t.tw1.add(w3));
                dif4::<_, false, false, false>(b2, i0, q_local as usize, *t.tw2.add(w1), *t.tw2.add(w2), *t.tw2.add(w3));
            }
            b += thread::blockDim_x();
        }
        s += 2;
    }
    thread::sync_threads();
}

/// Outer DIT stages s0 − 1 down to 0 in a 2^tlog-element shared-memory column tile `b1, b2`
/// for column batch `c0` (where columns have stride `1 << col_log` in the length-n array).
#[inline(always)]
unsafe fn col_dit_stages(b1: *mut F1, b2: *mut F2, t: &Tab, s0: u32, col_log: u32, tlog: u32, c0: u32) {
    let log_c = tlog - s0;
    let c_mask = (1u32 << log_c) - 1;
    let mut s = s0;
    while s >= 2 {
        let lq_local = tlog - s;
        let q_local = 1u32 << lq_local;
        let q_global = 1u32 << (t.logn - s);
        thread::sync_threads();
        let mut b = thread::threadIdx_x();
        while b < 1u32 << (tlog - 2) {
            let j_local = b & (q_local - 1);
            let i0 = (((b >> lq_local) << (lq_local + 2)) + j_local) as usize;
            let j_global = ((j_local >> log_c) << col_log) + c0 + (j_local & c_mask);
            let w1 = (2 * t.n - 6 * q_global + j_global) as usize;
            let (w2, w3) = (w1 + q_global as usize, w1 + 2 * q_global as usize);
            unsafe {
                dit4::<_, false, false, false>(b1, i0, q_local as usize, *t.itw1.add(w1), *t.itw1.add(w2), *t.itw1.add(w3));
                dit4::<_, false, false, false>(b2, i0, q_local as usize, *t.itw2.add(w1), *t.itw2.add(w2), *t.itw2.add(w3));
            }
            b += thread::blockDim_x();
        }
        s -= 2;
    }
    if s == 1 {
        thread::sync_threads();
        let mut b = thread::threadIdx_x();
        while b < 1u32 << (tlog - 1) {
            let w = (((b >> log_c) << col_log) + c0 + (b & c_mask)) as usize;
            let (i0, i1) = (b as usize, (b + (1u32 << (tlog - 1))) as usize);
            unsafe {
                let (u1, v1) = (*b1.add(i0), cmul1(*b1.add(i1), *t.itw1.add(w)));
                *b1.add(i0) = cadd1(u1, v1);
                *b1.add(i1) = csub1(u1, v1);
                let (u2, v2) = (*b2.add(i0), cmul2(*b2.add(i1), *t.itw2.add(w)));
                *b2.add(i0) = cadd2(u2, v2);
                *b2.add(i1) = csub2(u2, v2);
            }
            b += thread::blockDim_x();
        }
    }
    thread::sync_threads();
}

/// Runs outer DIF stages 0..s0 across all `1 << col_log` columns in shared-memory batches of
/// `2^(tlog - s0)` contiguous columns, loading input element `idx` via `load(idx)` and
/// writing `a1, a2` once. Distributed across `team_size` blocks (`bid = 0..team_size`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn col_dif(
    a1: *mut F1,
    a2: *mut F2,
    b1: *mut F1,
    b2: *mut F2,
    t: &Tab,
    s0: u32,
    col_log: u32,
    tlog: u32,
    bid: u32,
    team_size: u32,
    load: impl Fn(usize) -> (F1, F2),
) {
    let m = 1u32 << col_log;
    let log_c = tlog - s0;
    let cols = 1u32 << log_c;
    let c_mask = cols - 1;
    let tile_len = 1u32 << tlog;
    let mut c0 = bid * cols;
    unsafe {
        while c0 < m {
            let mut u = thread::threadIdx_x();
            while u < tile_len {
                let idx = (((u >> log_c) << col_log) + c0 + (u & c_mask)) as usize;
                let (v1, v2) = load(idx);
                *b1.add(u as usize) = v1;
                *b2.add(u as usize) = v2;
                u += thread::blockDim_x();
            }
            col_dif_stages(b1, b2, t, s0, col_log, tlog, c0);
            let mut u = thread::threadIdx_x();
            while u < tile_len {
                let idx = (((u >> log_c) << col_log) + c0 + (u & c_mask)) as usize;
                st_cg_f1(a1.add(idx), *b1.add(u as usize));
                st_cg_f2(a2.add(idx), *b2.add(u as usize));
                u += thread::blockDim_x();
            }
            thread::sync_threads();
            c0 += team_size * cols;
        }
    }
}

/// A whole transform in global memory (DIF, or DIT without the unweighting): the stages below
/// s0 = `tile_stage` in column tiles, the others on each block of 2^(logn − s0) elements copied
/// into a shared-memory tile and back.
#[inline(always)]
unsafe fn tiles<const DIF: bool>(a1: *mut F1, a2: *mut F2, t: &Tab) {
    let s0 = tile_stage(t.logn);
    let m = t.n >> s0;
    let tile_cap = (t.n as usize).min(1usize << TILE_LOG);
    let b2 = DynamicSharedArray::<F2, 16>::offset(TILE_OFFSET);
    let b1 = DynamicSharedArray::<F1, 16>::offset(TILE_OFFSET + 16 * tile_cap);
    unsafe {
        if DIF && s0 > 0 {
            col_dif(a1, a2, b1, b2, t, s0, TILE_LOG, TILE_LOG, 0, 1, |idx| (ld_cg_f1(a1.add(idx)), ld_cg_f2(a2.add(idx))));
        }
        let mut c = 0;
        while c < t.n {
            let (g1, g2) = (a1.add(c as usize), a2.add(c as usize));
            let mut j = thread::threadIdx_x();
            while j < m {
                *b1.add(j as usize) = ld_cg_f1(g1.add(j as usize));
                *b2.add(j as usize) = ld_cg_f2(g2.add(j as usize));
                j += thread::blockDim_x();
            }
            if DIF { dif_stages(b1, b2, t, s0, t.logn, m) } else { dit_stages(b1, b2, t, t.logn, s0, m) }
            let mut j = thread::threadIdx_x();
            while j < m {
                st_cg_f1(g1.add(j as usize), *b1.add(j as usize));
                st_cg_f2(g2.add(j as usize), *b2.add(j as usize));
                j += thread::blockDim_x();
            }
            thread::sync_threads();
            c += m;
        }
        thread::sync_threads();
        if !DIF && s0 > 0 {
            let log_c = TILE_LOG - s0;
            let cols = 1u32 << log_c;
            let c_mask = cols - 1;
            let tile_len = 1u32 << TILE_LOG;
            let mut c0 = 0;
            while c0 < m {
                let mut u = thread::threadIdx_x();
                while u < tile_len {
                    let idx = (((u >> log_c) << TILE_LOG) + c0 + (u & c_mask)) as usize;
                    *b1.add(u as usize) = ld_cg_f1(a1.add(idx));
                    *b2.add(u as usize) = ld_cg_f2(a2.add(idx));
                    u += thread::blockDim_x();
                }
                col_dit_stages(b1, b2, t, s0, TILE_LOG, TILE_LOG, c0);
                let mut u = thread::threadIdx_x();
                while u < tile_len {
                    let idx = (((u >> log_c) << TILE_LOG) + c0 + (u & c_mask)) as usize;
                    st_cg_f1(a1.add(idx), *b1.add(u as usize));
                    st_cg_f2(a2.add(idx), *b2.add(u as usize));
                    u += thread::blockDim_x();
                }
                thread::sync_threads();
                c0 += cols;
            }
        }
    }
}

// ---- Wraparound path (spec section 9; `Half` in the host's src/cpu.rs) ----

/// Packs limb pair `2 * idx` and `2 * idx + 1` as z_idx = c_{2*idx} + i c_{2*idx+1}, unweighted.
#[inline(always)]
unsafe fn load_packed_elem(lim: *const u32, idx: usize, h: u32, w: u32) -> (F1, F2) {
    unsafe {
        if w <= 32 {
            let (re, im) = (ld_cg_u32(lim.add(2 * idx)), ld_cg_u32(lim.add(2 * idx + 1)));
            (F1 { re: re % P1, im: im % P1 }, F2 { re: re as u64, im: im as u64 })
        } else {
            let x0 = ld_limb(lim, 2 * idx, w);
            let x1 = ld_limb(lim, 2 * idx + 1, w);
            let prev = if idx > 0 { 2 * idx - 1 } else { (2 * h - 1) as usize };
            let b_prev = ld_limb(lim, prev, w) >> (w - 1);
            let b0 = x0 >> (w - 1);
            let b1 = x1 >> (w - 1);
            let d0 = (x0 as i64) - ((b0 as i64) << w) + (b_prev as i64);
            let d1 = (x1 as i64) - ((b1 as i64) << w) + (b0 as i64);
            (F1 { re: mod_p1_signed(d0), im: mod_p1_signed(d1) }, F2 { re: mod_p2_signed(d0), im: mod_p2_signed(d1) })
        }
    }
}

/// Packs k = 2h limbs as z_j = c_2j + i c_2j+1, j < h, unweighted.
#[inline(always)]
unsafe fn load_packed(lim: *const u32, a1: *mut F1, a2: *mut F2, h: u32, w: u32) {
    let mut j = thread::threadIdx_x();
    while j < h {
        let i = j as usize;
        unsafe {
            let (v1, v2) = load_packed_elem(lim, i, h, w);
            *a1.add(i) = v1;
            *a2.add(i) = v2;
        }
        j += thread::blockDim_x();
    }
}

/// Position of spectral index (h − rev(p)) mod h, for bit-reversed positions p.
#[inline(always)]
fn partner(p: u32) -> u32 {
    if p == 0 { 0 } else { (3 << (31 - p.leading_zeros())) - 1 - p }
}

/// out ← repack(unpack(z) ⊙ unpack(N)) over h positions (`half_pointwise` on the host, out of
/// place, one output per position) as e · A + d · B with e = z_p + conj z_q, d = z_p − conj z_q
/// (q the partner of p), A at nh[p] and B at nh[h + p] (`half_factors` on the host).
#[inline(always)]
unsafe fn half_pointwise<T: Gf>(z: *const T, out: *mut T, nh: *const T, h: u32) {
    let mut p = thread::threadIdx_x();
    while p < h {
        let pi = p as usize;
        unsafe {
            let (zp, zq) = (*z.add(pi), (*z.add(partner(p) as usize)).conj());
            *out.add(pi) = zp.add(zq).mul(*nh.add(pi)).add(zp.sub(zq).mul(*nh.add(h as usize + pi)));
        }
        p += thread::blockDim_x();
    }
}

/// In-place `half_pointwise` on `b1[0..len], b2[0..len]` where `partner(p) < len` for all `p < len`.
#[inline(always)]
unsafe fn half_pointwise_self<const SWZ: bool>(b1: *mut F1, b2: *mut F2, nh1: *const F1, nh2: *const F2, h: u32, len: u32) {
    let hi = h as usize;
    let mut p = thread::threadIdx_x();
    while p < len {
        let q = partner(p);
        if p <= q {
            let (pi, qi) = (p as usize, q as usize);
            let (bi, bq) = (at::<SWZ>(pi), at::<SWZ>(qi));
            unsafe {
                let (zp1, zq1) = (*b1.add(bi), *b1.add(bq));
                let (zp1c, zq1c) = (zp1.conj(), zq1.conj());
                *b1.add(bi) = zp1.add(zq1c).mul(ld_cs_f1(nh1.add(pi))).add(zp1.sub(zq1c).mul(ld_cs_f1(nh1.add(hi + pi))));
                if p < q {
                    *b1.add(bq) = zq1.add(zp1c).mul(ld_cs_f1(nh1.add(qi))).add(zq1.sub(zp1c).mul(ld_cs_f1(nh1.add(hi + qi))));
                }
                let (zp2, zq2) = (*b2.add(bi), *b2.add(bq));
                let (zp2c, zq2c) = (zp2.conj(), zq2.conj());
                *b2.add(bi) = zp2.add(zq2c).mul(ld_cs_f2(nh2.add(pi))).add(zp2.sub(zq2c).mul(ld_cs_f2(nh2.add(hi + pi))));
                if p < q {
                    *b2.add(bq) = zq2.add(zp2c).mul(ld_cs_f2(nh2.add(qi))).add(zq2.sub(zp2c).mul(ld_cs_f2(nh2.add(hi + qi))));
                }
            }
        }
        p += thread::blockDim_x();
    }
}

/// In-place `half_pointwise` between partner tiles `c` (at `b[0..m_h]`) and `c_partner`
/// (at `b[m_h..2*m_h]`).
#[inline(always)]
unsafe fn half_pointwise_pair<const SWZ: bool>(b1: *mut F1, b2: *mut F2, nh1: *const F1, nh2: *const F2, h: u32, hlog: u32, c: u32, c_partner: u32) {
    let m_h = 1u32 << hlog;
    let tile_len = 2 * m_h;
    let hi = h as usize;
    let mut j = thread::threadIdx_x();
    while j < m_h {
        let (ui, vi) = (at::<SWZ>(j as usize), at::<SWZ>((tile_len - 1 - j) as usize));
        let (pi, qi) = ((c + j) as usize, (c_partner + m_h - 1 - j) as usize);
        unsafe {
            let (zp1, zq1) = (*b1.add(ui), *b1.add(vi));
            let (zp1c, zq1c) = (zp1.conj(), zq1.conj());
            *b1.add(ui) = zp1.add(zq1c).mul(ld_cs_f1(nh1.add(pi))).add(zp1.sub(zq1c).mul(ld_cs_f1(nh1.add(hi + pi))));
            *b1.add(vi) = zq1.add(zp1c).mul(ld_cs_f1(nh1.add(qi))).add(zq1.sub(zp1c).mul(ld_cs_f1(nh1.add(hi + qi))));
            let (zp2, zq2) = (*b2.add(ui), *b2.add(vi));
            let (zp2c, zq2c) = (zp2.conj(), zq2.conj());
            *b2.add(ui) = zp2.add(zq2c).mul(ld_cs_f2(nh2.add(pi))).add(zp2.sub(zq2c).mul(ld_cs_f2(nh2.add(hi + pi))));
            *b2.add(vi) = zq2.add(zp2c).mul(ld_cs_f2(nh2.add(qi))).add(zq2.sub(zp2c).mul(ld_cs_f2(nh2.add(hi + qi))));
        }
        j += thread::blockDim_x();
    }
}

// ---- Carry and the fused modular step ----

/// Block-wide OR of `p` that also acts as a barrier (CUDA `__syncthreads_or`).
#[inline(always)]
fn block_or(p: bool) -> bool {
    let r: u32;
    unsafe {
        ptx_asm!(
            "{ .reg .pred %%bp<2>; setp.ne.u32 %%bp0, %1, 0; bar.red.or.pred %%bp1, 0, %%bp0; selp.u32 %0, 1, 0, %%bp1; }",
            out("=r") r,
            in("r") p as u32,
            clobber("memory"),
        );
    }
    r != 0
}

/// Block-wide AND of `p` that also acts as a barrier (CUDA `__syncthreads_and`).
#[inline(always)]
fn block_and(p: bool) -> bool {
    let r: u32;
    unsafe {
        ptx_asm!(
            "{ .reg .pred %%bp<2>; setp.ne.u32 %%bp0, %1, 0; bar.red.and.pred %%bp1, 0, %%bp0; selp.u32 %0, 1, 0, %%bp1; }",
            out("=r") r,
            in("r") p as u32,
            clobber("memory"),
        );
    }
    r != 0
}

#[inline(always)]
unsafe fn ld_cv_u32(p: *const u32) -> u32 {
    let r: u32;
    unsafe {
        ptx_asm!("ld.volatile.global.u32 %0, [%1];", out("=r") r, in("l") p, clobber("memory"));
    }
    r
}

#[inline(always)]
unsafe fn st_wt_u32(p: *mut u32, v: u32) {
    unsafe {
        ptx_asm!("st.volatile.global.u32 [%0], %1;", in("l") p, in("r") v, clobber("memory"));
    }
}

#[inline(always)]
unsafe fn ld_cg_u32(p: *const u32) -> u32 {
    let r: u32;
    unsafe {
        ptx_asm!("ld.global.cg.u32 %0, [%1];", out("=r") r, in("l") p, clobber("memory"));
    }
    r
}

#[inline(always)]
unsafe fn st_cg_u32(p: *mut u32, v: u32) {
    unsafe {
        ptx_asm!("st.global.cg.u32 [%0], %1;", in("l") p, in("r") v, clobber("memory"));
    }
}

#[inline(always)]
unsafe fn ld_cg_u64(p: *const u64) -> u64 {
    let r: u64;
    unsafe {
        ptx_asm!("ld.global.cg.u64 %0, [%1];", out("=l") r, in("l") p, clobber("memory"));
    }
    r
}

#[inline(always)]
unsafe fn st_cg_u64(p: *mut u64, v: u64) {
    unsafe {
        ptx_asm!("st.global.cg.u64 [%0], %1;", in("l") p, in("l") v, clobber("memory"));
    }
}

#[inline(always)]
unsafe fn limb_ptr(p: *const u32, q: usize, w: u32) -> *const u32 {
    unsafe { p.add(if w > 32 { 2 * q } else { q }) }
}

#[inline(always)]
unsafe fn limb_ptr_mut(p: *mut u32, q: usize, w: u32) -> *mut u32 {
    unsafe { p.add(if w > 32 { 2 * q } else { q }) }
}

#[inline(always)]
unsafe fn ld_limb(p: *const u32, q: usize, w: u32) -> u64 {
    unsafe {
        if w <= 32 {
            ld_cg_u32(p.add(q)) as u64
        } else {
            ld_cg_u64((p as *const u64).add(q))
        }
    }
}

#[inline(always)]
unsafe fn st_limb(p: *mut u32, q: usize, v: u64, w: u32) {
    unsafe {
        if w <= 32 {
            st_cg_u32(p.add(q), v as u32);
        } else {
            st_cg_u64((p as *mut u64).add(q), v);
        }
    }
}

#[inline(always)]
unsafe fn ld_cg_f1(p: *const F1) -> F1 {
    let (re, im): (u32, u32);
    unsafe {
        ptx_asm!("ld.global.cg.v2.u32 {%0, %1}, [%2];", out("=r") re, out("=r") im, in("l") p, clobber("memory"));
    }
    F1 { re, im }
}

#[inline(always)]
unsafe fn st_cg_f1(p: *mut F1, v: F1) {
    unsafe {
        ptx_asm!("st.global.cg.v2.u32 [%0], {%1, %2};", in("l") p, in("r") v.re, in("r") v.im, clobber("memory"));
    }
}

#[inline(always)]
unsafe fn ld_cg_f2(p: *const F2) -> F2 {
    let (re, im): (u64, u64);
    unsafe {
        ptx_asm!("ld.global.cg.v2.u64 {%0, %1}, [%2];", out("=l") re, out("=l") im, in("l") p, clobber("memory"));
    }
    F2 { re, im }
}

#[inline(always)]
unsafe fn st_cg_f2(p: *mut F2, v: F2) {
    unsafe {
        ptx_asm!("st.global.cg.v2.u64 [%0], {%1, %2};", in("l") p, in("l") v.re, in("l") v.im, clobber("memory"));
    }
}

#[inline(always)]
unsafe fn ld_cs_f1(p: *const F1) -> F1 {
    let (re, im): (u32, u32);
    unsafe {
        ptx_asm!("ld.global.cs.v2.u32 {%0, %1}, [%2];", out("=r") re, out("=r") im, in("l") p, clobber("memory"));
    }
    F1 { re, im }
}

#[inline(always)]
unsafe fn ld_cs_f2(p: *const F2) -> F2 {
    let (re, im): (u64, u64);
    unsafe {
        ptx_asm!("ld.global.cs.v2.u64 {%0, %1}, [%2];", out("=l") re, out("=l") im, in("l") p, clobber("memory"));
    }
    F2 { re, im }
}

#[inline(always)]
unsafe fn atom_add_u32(p: *mut u32, v: u32) -> u32 {
    let r: u32;
    unsafe {
        ptx_asm!("atom.global.add.u32 %0, [%1], %2;", out("=r") r, in("l") p, in("r") v, clobber("memory"));
    }
    r
}

#[inline(always)]
fn membar_gl() {
    unsafe {
        ptx_asm!("membar.gl;", clobber("memory"));
    }
}

/// Sense-reversing barrier across `team_size` blocks using `sync_base[0..2]` in L2/global memory.
#[inline(always)]
unsafe fn team_sync(sync_base: *mut u32, team_size: u32) {
    if team_size <= 1 {
        thread::sync_threads();
        return;
    }
    membar_gl();
    thread::sync_threads();
    if thread::threadIdx_x() == 0 {
        unsafe {
            let count_ptr = sync_base;
            let gen_ptr = sync_base.add(1);
            let g = ld_cv_u32(gen_ptr);
            membar_gl();
            let old = atom_add_u32(count_ptr, 1);
            if old + 1 == team_size {
                st_wt_u32(count_ptr, 0);
                membar_gl();
                st_wt_u32(gen_ptr, g.wrapping_add(1));
            } else {
                while ld_cv_u32(gen_ptr) == g {}
            }
        }
    }
    thread::sync_threads();
    membar_gl();
}

/// The unique C < M31 · M61 with C ≡ c1 (mod M31) and C ≡ c2 (mod M61).
#[inline(always)]
fn crt(c1: u32, c2: u64, inv: u32) -> u128 {
    let c2m = (c2 as u32 & P1) + (c2 >> 31) as u32;
    let c2m = if c2m >= P1 { c2m - P1 } else { c2m };
    let h = mul1(sub1(c1, c2m), inv);
    c2 as u128 + P2 as u128 * h as u128
}

/// Signed CRT in (−Q/2, Q/2).
#[inline(always)]
fn crt_signed(c1: u32, c2: u64, inv: u32) -> i128 {
    let u = crt(c1, c2, inv);
    let q = P1 as u128 * P2 as u128;
    if u > (q >> 1) { u as i128 - q as i128 } else { u as i128 }
}

/// Carry into this thread from thread tid − 1: a warp shuffle within the warp, `carries` (one
/// u64 per warp, written by each warp's last lane before the preceding barrier) across warps.
#[inline(always)]
unsafe fn carry_in(c: u64, first: u64, carries: *const u64) -> u64 {
    let tid = thread::threadIdx_x();
    let up = warp::shuffle_up_u64(c, 1);
    if tid == 0 {
        first
    } else if tid % 32 == 0 {
        unsafe { *carries.add((tid / 32 - 1) as usize) }
    } else {
        up
    }
}

#[inline(always)]
fn shr128(v: u128, w: u32) -> u64 {
    ((v as u64) >> w) | (((v >> 64) as u64) << (64 - w))
}

#[inline(always)]
fn pack128(lo: u64, hi: u64, w: u32) -> u128 {
    ((lo | (hi << w)) as u128) | (((hi >> (64 - w)) as u128) << 64)
}

/// Adds `cin` to the thread's limbs `l` (those below `count`) and returns the carry out.
#[inline(always)]
fn add_into(l: &mut [u64; CARRY_E as usize], cin: u64, q0: u32, count: u32, w: u32) -> u64 {
    let mask = (1u64 << w) - 1;
    let mut r = cin;
    let mut e = 0;
    while e < CARRY_E {
        if q0 + e < count {
            let v = l[e as usize] as u128 + r as u128;
            l[e as usize] = (v as u64) & mask;
            r = shr128(v, w);
        }
        e += 1;
    }
    r
}

/// Carries into bit i of the sum of generate mask `g` and propagate-or-generate mask `y` with
/// carry `cin` into bit 0, and whether a carry leaves bit 31.
#[inline(always)]
fn lookahead(g: u32, y: u32, cin: u32) -> (u32, bool) {
    let s = g as u64 + y as u64 + cin as u64;
    ((s as u32) ^ g ^ y, s >> 32 != 0)
}

/// Writes the `w`-bit limbs of Σ coef(q) 2^(w·q) over q < count to `out` and returns the carry
/// out of coefficient count − 1.
#[inline(always)]
unsafe fn block_carry<C: Fn(u32) -> u128>(coef: C, count: u32, out: *mut u32, scratch: *mut u64, w: u32) -> u64 {
    let mask = (1u64 << w) - 1;
    let (tid, nt) = (thread::threadIdx_x(), thread::blockDim_x());
    let nw = (nt / 32) as usize;
    let (carries, flags, chunk) = unsafe { (scratch, scratch.add(nw), scratch.add(2 * nw)) };
    let mut chunk_in = 0u64;
    let mut base = 0;
    let mut parity = 0;
    while base < count {
        let q0 = base + tid * CARRY_E;
        // Thread owning coefficient count − 1 of this chunk; its carry is the chunk's carry out.
        let owner = ((count - 1 - base) / CARRY_E).min(nt - 1);
        let mut l = [0u64; CARRY_E as usize];
        let mut c = 0u64;
        let mut e = 0;
        while e < CARRY_E {
            if q0 + e < count {
                let v = coef(q0 + e) + c as u128;
                l[e as usize] = (v as u64) & mask;
                c = shr128(v, w);
            }
            e += 1;
        }
        unsafe {
            // Each region was last read before the previous chunk's second or third barrier.
            if tid % 32 == 31 {
                *carries.add((tid / 32) as usize) = c;
            }
            thread::sync_threads();
            let cin = carry_in(c, chunk_in, carries);
            // cin < 2^64 and the thread holds at least 64 bits, so r is 0 or 1.
            let r = add_into(&mut l, cin, q0, count, w);
            // Carry lookahead over threads below the owner (the owner's carry leaves the chunk).
            let live = tid < owner;
            let mut ones = true;
            let mut e = 0;
            while e < CARRY_E {
                ones &= l[e as usize] == mask;
                e += 1;
            }
            let (lane, wp) = (tid % 32, tid / 32);
            let g = warp::ballot(live && r != 0);
            let y = g | warp::ballot(live && ones);
            let (_, wg) = lookahead(g, y, 0);
            // Per-warp flag: bit 0, the warp generates a carry; bit 1, it only propagates one.
            if lane == 0 {
                *flags.add(wp as usize) = wg as u64 | ((y == u32::MAX && !wg) as u64) << 1;
            }
            thread::sync_threads();
            // Every warp scans the per-warp flags itself, which saves a barrier.
            let f = if lane < nt / 32 { *flags.add(lane as usize) } else { 0 };
            let gw = warp::ballot(f & 1 != 0);
            let (cw, _) = lookahead(gw, gw | warp::ballot(f & 2 != 0), 0);
            let (cl, _) = lookahead(g, y, (cw >> wp) & 1);
            let r2 = add_into(&mut l, ((cl >> lane) & 1) as u64, q0, count, w);
            let top = c + r + r2;
            let mut e = 0;
            while e < CARRY_E {
                if q0 + e < count {
                    st_limb(out, (q0 + e) as usize, l[e as usize], w);
                }
                e += 1;
            }
            if tid == owner {
                *chunk.add(parity) = top;
            }
            thread::sync_threads();
            chunk_in = *chunk.add(parity);
        }
        parity ^= 1;
        base += nt * CARRY_E;
    }
    chunk_in
}

/// Carry of a product in (a1, a2) in shared-memory mode: coefficient q is the real part of
/// element q for q < n and the imaginary part of element q − n otherwise.
#[inline(always)]
unsafe fn carry_product<const UNWEIGHT: bool>(a1: *const F1, a2: *const F2, count: u32, out: *mut u32, scratch: *mut u64, scale: u32, t: &Tab) -> u64 {
    let (n, inv, w) = (t.n, t.crt_inv, limb_w(t));
    let coef = move |q: u32| {
        let hi = q >= n;
        let j = (if hi { q - n } else { q }) as usize;
        let (e1, e2) = unsafe { (*a1.add(j), *a2.add(j)) };
        let (c1, c2) = if UNWEIGHT {
            let (w1, w2) = unsafe { (*t.iw1.add(j), *t.iw2.add(j)) };
            if hi {
                (add1(mul1(e1.re, w1.im), mul1(e1.im, w1.re)), add2(mul2(e2.re, w2.im), mul2(e2.im, w2.re)))
            } else {
                (sub1(mul1(e1.re, w1.re), mul1(e1.im, w1.im)), sub2(mul2(e2.re, w2.re), mul2(e2.im, w2.im)))
            }
        } else if hi {
            (e1.im, e2.im)
        } else {
            (e1.re, e2.re)
        };
        if w <= 32 {
            let v = crt(c1, c2, inv);
            if scale == 1 { v } else { v * (scale as u128) }
        } else {
            let vs = crt_signed(c1, c2, inv) * (scale as i128);
            let b0 = 1i128 << 93;
            let bias = if q == 0 { b0 } else { b0 - ((1u64 << (93 - w)) as i128) };
            (vs + bias) as u128
        }
    };
    let top = unsafe { block_carry(coef, count, out, scratch, w) };
    if w > 32 { top - (1u64 << (93 - w)) } else { top }
}

/// Pre-carries a pair of consecutive CRT values `(v0, v1)` at indices `(q0, q0 + 1)` (`q0` even),
/// storing the two `w`-bit limbs to `out[q0..q0+2]` and the single 64-bit carry out of the pair
/// to `*carry_slot`.
#[inline(always)]
unsafe fn store_precarry_pair(v0: u128, v1: u128, q0: u32, count: u32, out: *mut u32, carry_slot: *mut F1, w: u32) {
    unsafe {
        if q0 >= count {
            return;
        }
        let mask = (1u64 << w) - 1;
        let l0 = (v0 as u64) & mask;
        let c0 = shr128(v0, w);
        st_limb(out, q0 as usize, l0, w);
        if q0 + 1 < count {
            let s1 = v1 + c0 as u128;
            st_limb(out, q0 as usize + 1, (s1 as u64) & mask, w);
            let c1 = shr128(s1, w);
            st_cg_f1(carry_slot, F1 { re: c1 as u32, im: (c1 >> 32) as u32 });
        } else {
            st_cg_f1(carry_slot, F1 { re: c0 as u32, im: (c0 >> 32) as u32 });
        }
    }
}

/// Unweights the pair of adjacent elements `(u0, u0 + 1)` in `b1, b2` (at global indices
/// `(idx, idx + 1)`, `idx` even), applies CRT, and pre-carries the real pair (and imaginary pair
/// when `count > t.n`) into `out` and `a1[idx..idx+2]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn unweight_precarry_pair(b1: *const F1, b2: *const F2, u0: usize, idx: usize, count: u32, out: *mut u32, a1: *mut F1, scale: u32, t: &Tab) {
    let inv = t.crt_inv;
    let w = limb_w(t);
    unsafe {
        let (e10, e20) = (*b1.add(u0), *b2.add(u0));
        let (e11, e21) = (*b1.add(u0 + 1), *b2.add(u0 + 1));
        let (w10, w20) = (*t.iw1.add(idx), *t.iw2.add(idx));
        let (w11, w21) = (*t.iw1.add(idx + 1), *t.iw2.add(idx + 1));

        let (c10_re, c20_re) = (sub1(mul1(e10.re, w10.re), mul1(e10.im, w10.im)), sub2(mul2(e20.re, w20.re), mul2(e20.im, w20.im)));
        let (c11_re, c21_re) = (sub1(mul1(e11.re, w11.re), mul1(e11.im, w11.im)), sub2(mul2(e21.re, w21.re), mul2(e21.im, w21.im)));
        let (v_re0, v_re1) = if w <= 32 {
            let sc = scale as u128;
            let (mut r0, mut r1) = (crt(c10_re, c20_re, inv), crt(c11_re, c21_re, inv));
            if scale != 1 {
                r0 *= sc;
                r1 *= sc;
            }
            (r0, r1)
        } else {
            let sc = scale as i128;
            let (mut r0, mut r1) = (crt_signed(c10_re, c20_re, inv), crt_signed(c11_re, c21_re, inv));
            if scale != 1 {
                r0 *= sc;
                r1 *= sc;
            }
            let b1_bias = (1i128 << 93) - ((1u64 << (93 - w)) as i128);
            let b0 = if idx == 0 { 1i128 << 93 } else { b1_bias };
            ((r0 + b0) as u128, (r1 + b1_bias) as u128)
        };
        store_precarry_pair(v_re0, v_re1, idx as u32, count, out, a1.add(idx), w);

        if count > t.n {
            let (c10_im, c20_im) = (add1(mul1(e10.re, w10.im), mul1(e10.im, w10.re)), add2(mul2(e20.re, w20.im), mul2(e20.im, w20.re)));
            let (c11_im, c21_im) = (add1(mul1(e11.re, w11.im), mul1(e11.im, w11.re)), add2(mul2(e21.re, w21.im), mul2(e21.im, w21.re)));
            let (v_im0, v_im1) = if w <= 32 {
                let sc = scale as u128;
                let (mut r0, mut r1) = (crt(c10_im, c20_im, inv), crt(c11_im, c21_im, inv));
                if scale != 1 {
                    r0 *= sc;
                    r1 *= sc;
                }
                (r0, r1)
            } else {
                let sc = scale as i128;
                let (mut r0, mut r1) = (crt_signed(c10_im, c20_im, inv), crt_signed(c11_im, c21_im, inv));
                if scale != 1 {
                    r0 *= sc;
                    r1 *= sc;
                }
                let bias = (1i128 << 93) - ((1u64 << (93 - w)) as i128);
                ((r0 + bias) as u128, (r1 + bias) as u128)
            };
            store_precarry_pair(v_im0, v_im1, t.n + idx as u32, count, out, a1.add(idx + 1), w);
        }
    }
}

/// Runs `block_carry` over pre-carried pairs in `out` and `a1` produced by `unweight_precarry_pair`.
#[inline(always)]
unsafe fn coop_carry<F: Fn(u32) -> u128>(
    coef: F,
    count: u32,
    out: *mut u32,
    scratch: *mut u64,
    sync_base: *mut u32,
    bid: u32,
    team_size: u32,
    w: u32,
) -> u64 {
    if team_size <= 1 {
        return unsafe { block_carry(coef, count, out, scratch, w) };
    }
    let mask = (1u64 << w) - 1;
    let nt = thread::blockDim_x();
    let tid = thread::threadIdx_x();
    let chunk_size = nt * CARRY_E;
    let total_chunks = (count + chunk_size - 1) / chunk_size;
    if total_chunks <= 1 {
        let mut top = 0u64;
        if bid == 0 {
            top = unsafe { block_carry(coef, count, out, scratch, w) };
            if tid == 0 {
                unsafe {
                    st_wt_u32(sync_base.add(2), top as u32);
                    st_wt_u32(sync_base.add(3), (top >> 32) as u32);
                }
            }
        }
        unsafe { team_sync(sync_base, team_size) };
        if bid != 0 {
            top = unsafe { ld_cv_u32(sync_base.add(2)) as u64 | ((ld_cv_u32(sync_base.add(3)) as u64) << 32) };
        }
        unsafe { team_sync(sync_base, team_size) };
        return top;
    }

    let active_blocks = if team_size < total_chunks { team_size } else { total_chunks };
    let b_lo = (bid * total_chunks) / active_blocks;
    let b_hi = ((bid + 1) * total_chunks) / active_blocks;
    let q_lo = b_lo * chunk_size;
    let q_hi = if b_hi * chunk_size < count { b_hi * chunk_size } else { count };

    unsafe {
        let mut rest_ones = false;
        if bid < active_blocks && q_lo < q_hi {
            let sub_cnt = q_hi - q_lo;
            let sub_out = limb_ptr_mut(out, q_lo as usize, w);
            let chunk_in = block_carry(|i| coef(q_lo + i), sub_cnt, sub_out, scratch, w);
            let first_one = q_lo + 2 >= q_hi || ld_limb(out, q_lo as usize + 2, w) == mask;
            rest_ones = if !first_one {
                false
            } else {
                let mut my_ones = true;
                let mut q = q_lo + 2 + tid;
                while q < q_hi {
                    my_ones &= ld_limb(out, q as usize, w) == mask;
                    q += nt;
                }
                block_and(my_ones)
            };
            if tid == 0 {
                let idx = (2 + bid * 5) as usize;
                let l0 = ld_limb(out, q_lo as usize, w);
                let l1 = if q_lo + 1 < q_hi { ld_limb(out, q_lo as usize + 1, w) } else { 0 };
                let w4 = (rest_ones as u32) | (((l0 >> 32) as u32) << 1) | (((l1 >> 32) as u32) << 16);
                st_wt_u32(sync_base.add(idx), chunk_in as u32);
                st_wt_u32(sync_base.add(idx + 1), (chunk_in >> 32) as u32);
                st_wt_u32(sync_base.add(idx + 2), l0 as u32);
                st_wt_u32(sync_base.add(idx + 3), l1 as u32);
                st_wt_u32(sync_base.add(idx + 4), w4);
            }
        }
        team_sync(sync_base, team_size);

        let mut c_in_me = 0u64;
        let mut l0_new_me = 0u64;
        let mut l1_new_me = 0u64;
        let mut ovf_me = false;
        let mut c_cur = 0u64;
        let mut b = 0u32;
        while b < active_blocks {
            let idx = (2 + b * 5) as usize;
            let c_out = ld_cv_u32(sync_base.add(idx)) as u64 | ((ld_cv_u32(sync_base.add(idx + 1)) as u64) << 32);
            if b == 0 {
                c_cur = c_out;
            } else {
                let w4 = ld_cv_u32(sync_base.add(idx + 4));
                let l0 = (ld_cv_u32(sync_base.add(idx + 2)) as u64) | ((((w4 >> 1) & 0x7fff) as u64) << 32);
                let l1 = (ld_cv_u32(sync_base.add(idx + 3)) as u64) | (((w4 >> 16) as u64) << 32);
                let r_ones = (w4 & 1) != 0;
                let b_lo_b = (b * total_chunks) / active_blocks;
                let b_hi_b = ((b + 1) * total_chunks) / active_blocks;
                let q_lo_b = b_lo_b * chunk_size;
                let q_hi_b = if b_hi_b * chunk_size < count { b_hi_b * chunk_size } else { count };
                let rem_len = q_hi_b - q_lo_b;
                let w0 = pack128(l0, l1, w);
                let w0_new = w0 + (c_cur as u128);
                let ovf = (((w0_new >> 64) as u64) >> (2 * w - 64)) != 0;
                if b == bid {
                    c_in_me = c_cur;
                    l0_new_me = (w0_new as u64) & mask;
                    l1_new_me = shr128(w0_new, w) & mask;
                    ovf_me = ovf;
                }
                if rem_len == 1 {
                    let s = (l0 as u128) + (c_cur as u128);
                    c_cur = c_out + shr128(s, w);
                } else {
                    let prop = if ovf && (rem_len == 2 || r_ones) { 1u64 } else { 0u64 };
                    c_cur = c_out + prop;
                }
            }
            b += 1;
        }

        if bid > 0 && bid < active_blocks && c_in_me != 0 && q_lo < q_hi {
            let rem_len = q_hi - q_lo;
            if rem_len == 1 {
                if tid == 0 {
                    st_limb(out, q_lo as usize, l0_new_me, w);
                }
            } else {
                if tid == 0 {
                    st_limb(out, q_lo as usize, l0_new_me, w);
                    st_limb(out, q_lo as usize + 1, l1_new_me, w);
                }
                if ovf_me {
                    if rest_ones {
                        let mut q = q_lo + 2 + tid;
                        while q < q_hi {
                            st_limb(out, q as usize, 0, w);
                            q += nt;
                        }
                    } else if tid == 0 {
                        let mut p = q_lo + 2;
                        while p < q_hi {
                            let v = ld_limb(out, p as usize, w);
                            st_limb(out, p as usize, (v + 1) & mask, w);
                            if v != mask {
                                break;
                            }
                            p += 1;
                        }
                    }
                }
            }
        }
        team_sync(sync_base, team_size);
        c_cur
    }
}

#[inline(always)]
unsafe fn carry_precarried(
    a1: *const F1,
    count: u32,
    out: *mut u32,
    scratch: *mut u64,
    n: u32,
    sync_base: *mut u32,
    bid: u32,
    team_size: u32,
    w: u32,
) -> u64 {
    let coef = move |q: u32| unsafe {
        let lo = ld_limb(out, q as usize, w);
        if q & 1 == 1 {
            let a_idx = if q < n { (q - 1) as usize } else { (q - n) as usize };
            let f = ld_cg_f1(a1.add(a_idx));
            let hi = f.re as u64 | ((f.im as u64) << 32);
            pack128(lo, hi, w)
        } else if q + 1 == count {
            let a_idx = if q < n { q as usize } else { (q - n + 1) as usize };
            let f = ld_cg_f1(a1.add(a_idx));
            let hi = f.re as u64 | ((f.im as u64) << 32);
            pack128(lo, hi, w)
        } else {
            lo as u128
        }
    };
    let top = unsafe { coop_carry(coef, count, out, scratch, sync_base, bid, team_size, w) };
    if w > 32 { top - (1u64 << (93 - w)) } else { top }
}

/// a ← a ⊙ b elementwise, with a in swz order (`at`) when `swizzled` and b in natural order.
#[inline(always)]
unsafe fn pointwise_const(a1: *mut F1, a2: *mut F2, b1: *const F1, b2: *const F2, t: &Tab) {
    let swz = swizzled(t);
    let mut j = thread::threadIdx_x();
    while j < t.n {
        let i = j as usize;
        let ib = if swz { at::<true>(i) } else { i };
        unsafe {
            *a1.add(i) = cmul1(*a1.add(i), *b1.add(ib));
            *a2.add(i) = cmul2(*a2.add(i), *b2.add(ib));
        }
        j += thread::blockDim_x();
    }
}

/// Per-slot batch state in device memory (structure of arrays over slots), passed by value.
/// The host mirrors this layout in `gpu::device::Slots`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Slots {
    /// k limbs per slot.
    pub x: *mut u32,
    /// 2n limbs per slot each, for T and S.
    pub lim_t: *mut u32,
    pub lim_s: *mut u32,
    /// n elements per slot each: F(N), or the wraparound path's factors A | B
    /// (`cpu::half_factors_of`), and F(N′).
    pub nhat1: *const F1,
    pub nhat2: *const F2,
    pub nphat1: *const F1,
    pub nphat2: *const F2,
    /// n elements per slot; global mode only.
    pub work1: *mut F1,
    pub work2: *mut F2,
    /// ew words per slot, most significant bit first.
    pub exp: *const u32,
    pub nbits: *const u32,
    pub pos: *mut u32,
    /// Set to 1 when a carry that must vanish does not.
    pub err: *mut u32,
    /// Per-team global barrier and carry-resolution scratch (260 u32 words per team).
    pub sync: *mut u32,
    pub k: u32,
    pub ew: u32,
    pub base: u32,
    pub end_slot: u32,
    pub team_size: u32,
    pub _pad: u32,
}

/// Pointers of slot `slot`'s per-step buffers.
struct Slot {
    x: *mut u32,
    lim_t: *mut u32,
    lim_s: *mut u32,
    nhat1: *const F1,
    nhat2: *const F2,
    nphat1: *const F1,
    nphat2: *const F2,
    err: *mut u32,
}

impl Slots {
    fn slot(&self, slot: usize, n: usize, w: u32) -> Slot {
        let k = self.k as usize;
        unsafe {
            Slot {
                x: limb_ptr_mut(self.x, slot * k, w),
                lim_t: limb_ptr_mut(self.lim_t, slot * 2 * n, w),
                lim_s: limb_ptr_mut(self.lim_s, slot * 2 * n, w),
                nhat1: self.nhat1.add(slot * n),
                nhat2: self.nhat2.add(slot * n),
                nphat1: self.nphat1.add(slot * n),
                nphat2: self.nphat2.add(slot * n),
                err: self.err.add(slot),
            }
        }
    }
}

/// Loads `lim[0..cnt)`, forward-transforms, applies `f(i, &mut f1, &mut f2)`, inverse-transforms,
/// scales by `scale` post-CRT, and carries `count` limbs into `out`. With `TILED` (global mode):
/// - outer stages `0..s0` run in shared-memory column tiles (`col_dif`) with fused limb loading;
/// - inner stages `s0..logn`, `f` and `logn..s0` fuse into one shared-memory tile pass;
/// - outer inverse stages `s0..0` run in shared-memory column tiles, fusing `iw` unweighting,
///   CRT, post-CRT `scale`, and pairwise pre-carry into `out` and `a1`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn conv_carry<const TILED: bool>(
    lim: *const u32,
    cnt: u32,
    count: u32,
    out: *mut u32,
    a1: *mut F1,
    a2: *mut F2,
    scratch: *mut u64,
    scale: u32,
    t: &Tab,
    sync_base: *mut u32,
    bid: u32,
    team_size: u32,
    f: impl Fn(usize, &mut F1, &mut F2),
) -> u64 {
    unsafe {
        if !TILED {
            load_limbs(lim, cnt, a1, a2, t);
            dif_stages(a1, a2, t, 0, t.logn, t.n);
            let mut j = thread::threadIdx_x();
            while j < t.n {
                let i = j as usize;
                let (mut v1, mut v2) = (*a1.add(i), *a2.add(i));
                f(i, &mut v1, &mut v2);
                *a1.add(i) = v1;
                *a2.add(i) = v2;
                j += thread::blockDim_x();
            }
            dit::<false>(a1, a2, t);
            return carry_product::<false>(a1, a2, count, out, scratch, scale, t);
        }
        let s0 = tile_stage(t.logn);
        let m = t.n >> s0;
        let tile_cap = (t.n as usize).min(1usize << TILE_LOG);
        let b2 = DynamicSharedArray::<F2, 16>::offset(TILE_OFFSET);
        let b1 = DynamicSharedArray::<F1, 16>::offset(TILE_OFFSET + 16 * tile_cap);
        if s0 > 0 {
            col_dif(a1, a2, b1, b2, t, s0, TILE_LOG, TILE_LOG, bid, team_size, |idx| load_elem(lim, cnt, t, idx));
            team_sync(sync_base, team_size);
        }
        let mut c = bid * m;
        while c < t.n {
            let (g1, g2) = (a1.add(c as usize), a2.add(c as usize));
            let mut j = thread::threadIdx_x();
            while j < m {
                let (v1, v2) = if s0 == 0 {
                    load_elem(lim, cnt, t, c as usize + j as usize)
                } else {
                    (ld_cg_f1(g1.add(j as usize)), ld_cg_f2(g2.add(j as usize)))
                };
                *b1.add(j as usize) = v1;
                *b2.add(j as usize) = v2;
                j += thread::blockDim_x();
            }
            dif_stages(b1, b2, t, s0, t.logn, m);
            let mut j = thread::threadIdx_x();
            while j < m {
                let i = j as usize;
                let (mut v1, mut v2) = (*b1.add(i), *b2.add(i));
                f(c as usize + i, &mut v1, &mut v2);
                *b1.add(i) = v1;
                *b2.add(i) = v2;
                j += thread::blockDim_x();
            }
            dit_stages(b1, b2, t, t.logn, s0, m);
            if s0 == 0 {
                let mut v = thread::threadIdx_x();
                while v < m >> 1 {
                    let u0 = (2 * v) as usize;
                    unweight_precarry_pair(b1, b2, u0, u0, count, out, a1, scale, t);
                    v += thread::blockDim_x();
                }
            } else {
                let mut j = thread::threadIdx_x();
                while j < m {
                    st_cg_f1(g1.add(j as usize), *b1.add(j as usize));
                    st_cg_f2(g2.add(j as usize), *b2.add(j as usize));
                    j += thread::blockDim_x();
                }
            }
            thread::sync_threads();
            c += team_size * m;
        }
        team_sync(sync_base, team_size);
        if s0 > 0 {
            let log_c = TILE_LOG - s0;
            let cols = 1u32 << log_c;
            let c_mask = cols - 1;
            let tile_len = 1u32 << TILE_LOG;
            let mut c0 = bid * cols;
            while c0 < m {
                let mut u = thread::threadIdx_x();
                while u < tile_len {
                    let idx = (((u >> log_c) << TILE_LOG) + c0 + (u & c_mask)) as usize;
                    *b1.add(u as usize) = ld_cg_f1(a1.add(idx));
                    *b2.add(u as usize) = ld_cg_f2(a2.add(idx));
                    u += thread::blockDim_x();
                }
                col_dit_stages(b1, b2, t, s0, TILE_LOG, TILE_LOG, c0);
                let mut v = thread::threadIdx_x();
                while v < tile_len >> 1 {
                    let u0 = 2 * v;
                    let idx = (((u0 >> log_c) << TILE_LOG) + c0 + (u0 & c_mask)) as usize;
                    unweight_precarry_pair(b1, b2, u0 as usize, idx, count, out, a1, scale, t);
                    v += thread::blockDim_x();
                }
                thread::sync_threads();
                c0 += team_size * cols;
            }
            team_sync(sync_base, team_size);
        }
        carry_precarried(a1, count, out, scratch, t.n, sync_base, bid, team_size, limb_w(t))
    }
}

/// Fused wraparound Step 3 & 4 (`WRAP = true`) in global mode (`TILED = true`):
/// runs the length-h cyclic product `m · N mod (R − 1)` through column tiles and paired partner
/// tiles in shared memory, pre-carries `cyclic + T mod R` by pairs into `s.lim_s` and `a1`, and
/// folds the end-around carry into the final `T / R` carry pass.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn half_wrap_tiled(
    a1: *mut F1,
    a2: *mut F2,
    scratch: *mut u64,
    x: *mut u32,
    s: &Slot,
    k: u32,
    t: &Tab,
    ht: &HalfTab,
    sync_base: *mut u32,
    bid: u32,
    team_size: u32,
) {
    let h = ht.tab.n;
    let logh = ht.tab.logn;
    let inv = t.crt_inv;
    let w = limb_w(t);
    let mask = (1u64 << w) - 1;
    let lt = s.lim_t;
    let ls = s.lim_s;
    let tile_cap = (t.n as usize).min(1usize << TILE_LOG);
    let b2 = DynamicSharedArray::<F2, 16>::offset(TILE_OFFSET);
    let b1 = DynamicSharedArray::<F1, 16>::offset(TILE_OFFSET + 16 * tile_cap);
    unsafe {
        let wrap_precarry = |e1: F1, e2: F2, idx: usize| {
            let (t0, t1) = (ld_limb(lt, 2 * idx, w), ld_limb(lt, 2 * idx + 1, w));
            let (v0, v1) = if w <= 32 {
                (crt(e1.re, e2.re, inv) + t0 as u128, crt(e1.im, e2.im, inv) + t1 as u128)
            } else {
                let c0 = crt_signed(e1.re, e2.re, inv) + t0 as i128;
                let c1 = crt_signed(e1.im, e2.im, inv) + t1 as i128;
                let bias = (1i128 << 93) - ((1u64 << (93 - w)) as i128);
                ((c0 + bias) as u128, (c1 + bias) as u128)
            };
            store_precarry_pair(v0, v1, (2 * idx) as u32, k, ls, a1.add(idx), w);
        };
        if logh <= TILE_LOG {
            // Entire length-h transform fits in one shared-memory tile.
            if bid == 0 {
                let mut j = thread::threadIdx_x();
                while j < h {
                    let (v1, v2) = load_packed_elem(ls, j as usize, h, w);
                    *b1.add(j as usize) = v1;
                    *b2.add(j as usize) = v2;
                    j += thread::blockDim_x();
                }
                dif_stages(b1, b2, &ht.tab, 0, logh, h);
                half_pointwise_self::<false>(b1, b2, s.nhat1, s.nhat2, h, h);
                dit_stages(b1, b2, &ht.tab, logh, 0, h);
                let mut j = thread::threadIdx_x();
                while j < h {
                    let idx = j as usize;
                    wrap_precarry(*b1.add(idx), *b2.add(idx), idx);
                    j += thread::blockDim_x();
                }
            }
            team_sync(sync_base, team_size);
        } else {
            let htab = Tab { swz: (t.swz & !1) | 1, ..ht.tab };
            let hlog = if logh <= 21 { TILE_LOG - 2 } else { HALF_TILE_LOG };
            let tlog = hlog + 1;
            let s0 = logh - hlog;
            let m_h = 1u32 << hlog;
            let tile_len = 1u32 << tlog;
            col_dif(a1, a2, b1, b2, &htab, s0, hlog, tlog, bid, team_size, |idx| load_packed_elem(ls, idx, h, w));
            team_sync(sync_base, team_size);

            // Self-partnered tiles c = 0 and c = m_h together (0..tile_len) on work item 0.
            if bid == 0 {
                let mut j = thread::threadIdx_x();
                while j < tile_len {
                    let i = j as usize;
                    *b1.add(i) = ld_cg_f1(a1.add(i));
                    *b2.add(i) = ld_cg_f2(a2.add(i));
                    j += thread::blockDim_x();
                }
                dif_stages(b1, b2, &htab, s0, logh, tile_len);
                half_pointwise_self::<true>(b1, b2, s.nhat1, s.nhat2, h, tile_len);
                dit_stages(b1, b2, &htab, logh, s0, tile_len);
                let mut j = thread::threadIdx_x();
                while j < tile_len {
                    let i = j as usize;
                    st_cg_f1(a1.add(i), *b1.add(i));
                    st_cg_f2(a2.add(i), *b2.add(i));
                    j += thread::blockDim_x();
                }
                thread::sync_threads();
            }

            // Paired partner tiles (c, c_partner) for c >= 2 * m_h distributed across team_size blocks.
            let mut work_idx = 0u32;
            let mut c = 2 * m_h;
            while c < h {
                let c_partner = (3 << (31 - c.leading_zeros())) - m_h - c;
                if c < c_partner {
                    work_idx += 1;
                    if work_idx % team_size == bid {
                        let (g1_lo, g2_lo) = (a1.add(c as usize), a2.add(c as usize));
                        let (g1_hi, g2_hi) = (a1.add(c_partner as usize), a2.add(c_partner as usize));
                        let mut j = thread::threadIdx_x();
                        while j < m_h {
                            let i = j as usize;
                            *b1.add(i) = ld_cg_f1(g1_lo.add(i));
                            *b2.add(i) = ld_cg_f2(g2_lo.add(i));
                            *b1.add(m_h as usize + i) = ld_cg_f1(g1_hi.add(i));
                            *b2.add(m_h as usize + i) = ld_cg_f2(g2_hi.add(i));
                            j += thread::blockDim_x();
                        }
                        dif_stages(b1, b2, &htab, s0, logh, tile_len);
                        half_pointwise_pair::<true>(b1, b2, s.nhat1, s.nhat2, h, hlog, c, c_partner);
                        dit_stages(b1, b2, &htab, logh, s0, tile_len);
                        let mut j = thread::threadIdx_x();
                        while j < m_h {
                            let i = j as usize;
                            st_cg_f1(g1_lo.add(i), *b1.add(i));
                            st_cg_f2(g2_lo.add(i), *b2.add(i));
                            st_cg_f1(g1_hi.add(i), *b1.add(m_h as usize + i));
                            st_cg_f2(g2_hi.add(i), *b2.add(m_h as usize + i));
                            j += thread::blockDim_x();
                        }
                        thread::sync_threads();
                    }
                }
                c += m_h;
            }
            team_sync(sync_base, team_size);

            // Outer column DIT s0..0 with fused CRT + T_lo pre-carry into `ls` and `a1`.
            let log_c = tlog - s0;
            let cols = 1u32 << log_c;
            let c_mask = cols - 1;
            let mut c0 = bid * cols;
            while c0 < m_h {
                let mut u = thread::threadIdx_x();
                while u < tile_len {
                    let idx = (((u >> log_c) << hlog) + c0 + (u & c_mask)) as usize;
                    *b1.add(u as usize) = ld_cg_f1(a1.add(idx));
                    *b2.add(u as usize) = ld_cg_f2(a2.add(idx));
                    u += thread::blockDim_x();
                }
                col_dit_stages(b1, b2, &htab, s0, hlog, tlog, c0);
                let mut u = thread::threadIdx_x();
                while u < tile_len {
                    let idx = (((u >> log_c) << hlog) + c0 + (u & c_mask)) as usize;
                    wrap_precarry(*b1.add(u as usize), *b2.add(u as usize), idx);
                    u += thread::blockDim_x();
                }
                thread::sync_threads();
                c0 += team_size * cols;
            }
            team_sync(sync_base, team_size);
        }

        let coef = move |q: u32| {
            let lo = ld_limb(ls, q as usize, w);
            if q & 1 == 1 {
                let f = ld_cg_f1(a1.add((q >> 1) as usize));
                let hi = f.re as u64 | ((f.im as u64) << 32);
                pack128(lo, hi, w)
            } else {
                lo as u128
            }
        };
        let mut c = coop_carry(coef, k, x, scratch, sync_base, bid, team_size, w);
        if c != 0 && ld_limb(x, k as usize - 1, w) == mask {
            while c != 0 {
                let cin = c as u128;
                c = coop_carry(
                    move |q: u32| ld_limb(x, q as usize, w) as u128 + if q == 0 { cin } else { 0 },
                    k,
                    x,
                    scratch,
                    sync_base,
                    bid,
                    team_size,
                    w,
                );
            }
        }
        let cin = c as u128;
        let top = coop_carry(
            move |q: u32| ld_limb(x, q as usize, w) as u128 + ld_limb(lt, (k + q) as usize, w) as u128 + if q == 0 { cin } else { 0 },
            k,
            x,
            scratch,
            sync_base,
            bid,
            team_size,
            w,
        );
        if bid == 0 && thread::threadIdx_x() == 0 && top != 0 {
            *s.err = 1;
        }
    }
}

/// Steps 2 to 4 of spec section 3: from T in `lim_t`, writes T · R⁻¹ (lazy, in [0, 2N)) to
/// `x`. `x` may be any k-limb buffer; slot `s` provides N̂, N̂′, the limb scratch and `err`.
/// With `WRAP`, steps 3 and 4 are the wraparound path of spec section 9 (k = L/2, tables `ht`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn redc<const WRAP: bool, const TILED: bool>(
    a1: *mut F1,
    a2: *mut F2,
    scratch: *mut u64,
    x: *mut u32,
    s: &Slot,
    k: u32,
    t: &Tab,
    ht: &HalfTab,
    sync_base: *mut u32,
    bid: u32,
    team_size: u32,
) {
    unsafe {
        // m = (T mod R) · N′ mod R
        let swz = swizzled(t);
        let w = limb_w(t);
        let mask = (1u64 << w) - 1;
        conv_carry::<TILED>(s.lim_t, k, k, s.lim_s, a1, a2, scratch, 1, t, sync_base, bid, team_size, |i, v1, v2| {
            let ib = if swz { at::<true>(i) } else { i };
            *v1 = cmul1(*v1, ld_cs_f1(s.nphat1.add(ib)));
            *v2 = cmul2(*v2, ld_cs_f2(s.nphat2.add(ib)));
        });
        if WRAP {
            if TILED {
                half_wrap_tiled(a1, a2, scratch, x, s, k, t, ht, sync_base, bid, team_size);
                return;
            }
            // Shared-memory wraparound path: cyclic m · N mod (R − 1) through length-h transforms.
            let h = ht.tab.n;
            load_packed(s.lim_s, a1, a2, h, w);
            dif::<false>(a1, a2, &ht.tab);
            let (b1, b2) = (a1.add(h as usize), a2.add(h as usize));
            half_pointwise(a1, b1, s.nhat1, h);
            half_pointwise(a2, b2, s.nhat2, h);
            dit_raw::<false>(b1, b2, &ht.tab);
            let (lt, inv) = (s.lim_t, t.crt_inv);
            let coef = move |q: u32| {
                let (e1, e2) = (*b1.add(q as usize / 2), *b2.add(q as usize / 2));
                let (c1, c2) = if q % 2 == 0 { (e1.re, e2.re) } else { (e1.im, e2.im) };
                let tq = ld_limb(lt, q as usize, w);
                if w <= 32 {
                    crt(c1, c2, inv) + tq as u128
                } else {
                    let cs = crt_signed(c1, c2, inv) + tq as i128;
                    let bias = (1i128 << 93) - ((1u64 << (93 - w)) as i128);
                    (cs + bias) as u128
                }
            };
            let mut c = block_carry(coef, k, x, scratch, w);
            if c != 0 && ld_limb(x, k as usize - 1, w) == mask {
                while c != 0 {
                    let cin = c as u128;
                    c = block_carry(move |q: u32| ld_limb(x, q as usize, w) as u128 + if q == 0 { cin } else { 0 }, k, x, scratch, w);
                }
            }
            let cin = c as u128;
            let top = block_carry(
                move |q: u32| ld_limb(x, q as usize, w) as u128 + ld_limb(lt, (k + q) as usize, w) as u128 + if q == 0 { cin } else { 0 },
                k,
                x,
                scratch,
                w,
            );
            if thread::threadIdx_x() == 0 && top != 0 {
                *s.err = 1;
            }
            return;
        }
        let mut nz = false;
        let mut j = thread::threadIdx_x();
        while j < k {
            nz |= ld_limb(s.lim_t, j as usize, w) != 0;
            j += thread::blockDim_x();
        }
        let flag = block_or(nz) as u32;
        // S = m · N
        let top_s = conv_carry::<TILED>(s.lim_s, k, 2 * k, s.lim_s, a1, a2, scratch, 1, t, sync_base, bid, team_size, |i, v1, v2| {
            let ib = if swz { at::<true>(i) } else { i };
            *v1 = cmul1(*v1, ld_cs_f1(s.nhat1.add(ib)));
            *v2 = cmul2(*v2, ld_cs_f2(s.nhat2.add(ib)));
        });
        // t = ⌊T / R⌋ + ⌊S / R⌋ + [T mod R ≠ 0]
        let (lt, ls) = (s.lim_t, s.lim_s);
        let coef = move |q: u32| {
            let i = (k + q) as usize;
            ld_limb(lt, i, w) as u128 + ld_limb(ls, i, w) as u128 + (if q == 0 { flag as u128 } else { 0 })
        };
        let top = if TILED {
            coop_carry(coef, k, x, scratch, sync_base, bid, team_size, w)
        } else {
            block_carry(coef, k, x, scratch, w)
        };
        if bid == 0 && thread::threadIdx_x() == 0 && (top_s != 0 || top != 0) {
            *s.err = 1;
        }
    }
}

/// T = carry(c · F⁻¹(F(x) ⊙ F(x))) into `lim_t`; returns the carry out of 2k limbs.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn square<const TILED: bool>(
    a1: *mut F1,
    a2: *mut F2,
    scratch: *mut u64,
    s: &Slot,
    k: u32,
    c: u32,
    t: &Tab,
    sync_base: *mut u32,
    bid: u32,
    team_size: u32,
) -> u64 {
    unsafe {
        conv_carry::<TILED>(s.x, k, 2 * k, s.lim_t, a1, a2, scratch, c, t, sync_base, bid, team_size, |_, v1, v2| {
            *v1 = csqr1(*v1);
            *v2 = csqr2(*v2);
        })
    }
}

/// Up to `bits` steps x ← x² · c^bit · R⁻¹ on slots in `first..s.end_slot`; `BARE` runs step 1
/// (the squaring) alone and leaves x unchanged. With `SHARED` the vector lives in shared memory:
/// F2 at offset 0 (16n bytes), F1 at 16n, the carry scratch at 24n; otherwise in the slot's
/// global work buffers with the scratch at offset 0 and the transform tiles at `TILE_OFFSET`,
/// and `s.team_size` blocks per team cooperate persistently across slots.
#[inline(always)]
unsafe fn steps<const BARE: bool, const SHARED: bool, const WRAP: bool>(t: &Tab, ht: &HalfTab, s: &Slots, first: u32, bits: u32) {
    // Length-n spectra stay in swz order between `dif` and `dit` (the half path's do not).
    let t = &Tab { swz: t.swz | 1, ..*t };
    let n = t.n as usize;
    let w = limb_w(t);
    if SHARED {
        let slot = (first + thread::blockIdx_x()) as usize;
        let (a1, a2, scratch) = (
            DynamicSharedArray::<F1, 16>::offset(16 * n),
            DynamicSharedArray::<F2, 16>::get(),
            DynamicSharedArray::<u64, 16>::offset(24 * n),
        );
        let sl = s.slot(slot, n, w);
        unsafe {
            let ex = s.exp.add(slot * s.ew as usize);
            let nb = *s.nbits.add(slot);
            let mut pos = *s.pos.add(slot);
            let mut it = 0;
            while it < bits && pos < nb {
                let bit = (*ex.add((pos >> 5) as usize) >> (31 - (pos & 31))) & 1;
                let c = if bit != 0 { s.base } else { 1 };
                let top = square::<false>(a1, a2, scratch, &sl, s.k, c, t, core::ptr::null_mut(), 0, 1);
                if thread::threadIdx_x() == 0 && top != 0 {
                    *sl.err = 1;
                }
                if !BARE {
                    redc::<WRAP, false>(a1, a2, scratch, sl.x, &sl, s.k, t, ht, core::ptr::null_mut(), 0, 1);
                }
                it += 1;
                pos += 1;
            }
            if thread::threadIdx_x() == 0 {
                *s.pos.add(slot) = pos;
            }
        }
        return;
    }

    let team_size = s.team_size;
    let num_teams = thread::gridDim_x() / team_size;
    let team_id = thread::blockIdx_x() / team_size;
    let bid = thread::blockIdx_x() % team_size;
    let scratch = DynamicSharedArray::<u64, 16>::get();
    unsafe {
        let sync_base = s.sync.add(team_id as usize * TEAM_SYNC_WORDS);
        let mut slot = (first + team_id) as usize;
        let end = s.end_slot as usize;
        while slot < end {
            let (a1, a2) = (s.work1.add(slot * n), s.work2.add(slot * n));
            let sl = s.slot(slot, n, w);
            let ex = s.exp.add(slot * s.ew as usize);
            let nb = *s.nbits.add(slot);
            let mut pos = *s.pos.add(slot);
            let mut it = 0;
            while it < bits && pos < nb {
                let bit = (*ex.add((pos >> 5) as usize) >> (31 - (pos & 31))) & 1;
                let c = if bit != 0 { s.base } else { 1 };
                let top = square::<true>(a1, a2, scratch, &sl, s.k, c, t, sync_base, bid, team_size);
                if bid == 0 && thread::threadIdx_x() == 0 && top != 0 {
                    *sl.err = 1;
                }
                if !BARE {
                    redc::<WRAP, true>(a1, a2, scratch, sl.x, &sl, s.k, t, ht, sync_base, bid, team_size);
                }
                it += 1;
                pos += 1;
            }
            if bid == 0 && thread::threadIdx_x() == 0 {
                *s.pos.add(slot) = pos;
            }
            slot += num_teams as usize;
        }
    }
}

/// The modular step of spec section 3 in shared mode, one block per slot; the wraparound path
/// when `ht.tab.n` is nonzero. Global mode has its own kernel, `run_steps_global`: in one
/// kernel its register pressure slows the shared path.
#[kernel]
#[launch_bounds(1024)]
pub fn run_steps(t: Tab, ht: HalfTab, s: Slots, first: u32, bits: u32) {
    unsafe { steps::<false, true, true>(&t, &ht, &s, first, bits) }
}

/// `run_steps` without the wraparound path (`WRAP = false`).
#[kernel]
#[launch_bounds(1024)]
pub fn run_steps_nowrap(t: Tab, ht: HalfTab, s: Slots, first: u32, bits: u32) {
    unsafe { steps::<false, true, false>(&t, &ht, &s, first, bits) }
}

/// `run_steps` in global mode, at most 512 threads.
#[kernel]
#[launch_bounds(512)]
pub fn run_steps_global(t: Tab, ht: HalfTab, s: Slots, first: u32, bits: u32) {
    unsafe { steps::<false, false, true>(&t, &ht, &s, first, bits) }
}

/// `run_steps_global` without the wraparound path (`WRAP = false`), at most 512 threads.
#[kernel]
#[launch_bounds(512)]
pub fn run_steps_global_nowrap(t: Tab, ht: HalfTab, s: Slots, first: u32, bits: u32) {
    unsafe { steps::<false, false, false>(&t, &ht, &s, first, bits) }
}

/// Step 1 of spec section 3 alone, for the overhead measurement of spec section 11.1.
#[kernel]
#[launch_bounds(1024)]
pub fn run_bare(t: Tab, ht: HalfTab, s: Slots, first: u32, bits: u32) {
    unsafe { steps::<true, true, false>(&t, &ht, &s, first, bits) }
}

/// `run_bare` in global mode, at most 512 threads.
#[kernel]
#[launch_bounds(512)]
pub fn run_bare_global(t: Tab, ht: HalfTab, s: Slots, first: u32, bits: u32) {
    unsafe { steps::<true, false, false>(&t, &ht, &s, first, bits) }
}

/// x[out] ← x[a] · x[b] · R⁻¹ with slot `out`'s modulus, in one block. F(x[a]) and F(x[b])
/// go to (a1, a2) and (b1, b2), n elements each; the carry scratch is dynamic shared memory.
#[kernel]
#[launch_bounds(1024)]
pub fn mul_slots(t: Tab, ht: HalfTab, s: Slots, out: u32, ia: u32, ib: u32, a1: *mut F1, a2: *mut F2, b1: *mut F1, b2: *mut F2) {
    let scratch = DynamicSharedArray::<u64, 16>::get();
    let k = s.k as usize;
    let w = limb_w(&t);
    let sl = s.slot(out as usize, t.n as usize, w);
    unsafe {
        load_limbs(limb_ptr(s.x, ib as usize * k, w), s.k, b1, b2, &t);
        dif::<false>(b1, b2, &t);
        load_limbs(limb_ptr(s.x, ia as usize * k, w), s.k, a1, a2, &t);
        dif::<false>(a1, a2, &t);
        pointwise_const(a1, a2, b1, b2, &t);
        dit::<false>(a1, a2, &t);
        let top = carry_product::<false>(a1, a2, 2 * s.k, sl.lim_t, scratch, 1, &t);
        if thread::threadIdx_x() == 0 && top != 0 {
            *sl.err = 1;
        }
        if ht.tab.n != 0 {
            redc::<true, false>(a1, a2, scratch, sl.x, &sl, s.k, &t, &ht, core::ptr::null_mut(), 0, 1);
        } else {
            redc::<false, false>(a1, a2, scratch, sl.x, &sl, s.k, &t, &ht, core::ptr::null_mut(), 0, 1);
        }
    }
}

// ---- Unfused Transform-trait kernels, one block per vector, data in global memory ----
// Block b works on vector `first` + b, so the host can split a batch over several launches.

/// Raw coefficient layout in: element j of vector v holds (c_j, c_{j+n}); weights then DIF.
#[kernel]
pub fn t_forward(t: Tab, d1: *mut F1, d2: *mut F2, first: u32) {
    let off = (first + thread::blockIdx_x()) as usize * t.n as usize;
    unsafe {
        let (a1, a2) = (d1.add(off), d2.add(off));
        let mut j = thread::threadIdx_x();
        while j < t.n {
            let i = j as usize;
            *a1.add(i) = cmul1(*a1.add(i), *t.w1.add(i));
            *a2.add(i) = cmul2(*a2.add(i), *t.w2.add(i));
            j += thread::blockDim_x();
        }
        dif::<false>(a1, a2, &t);
    }
}

#[kernel]
pub fn t_inverse(t: Tab, d1: *mut F1, d2: *mut F2, first: u32) {
    let off = (first + thread::blockIdx_x()) as usize * t.n as usize;
    unsafe { dit::<false>(d1.add(off), d2.add(off), &t) }
}

/// o[v] = scale[v] · a[v] ⊙ b[v]; a null `scale` means 1.
#[kernel]
pub fn t_pointwise(t: Tab, o1: *mut F1, o2: *mut F2, a1: *const F1, a2: *const F2, b1: *const F1, b2: *const F2, scale: *const u32, first: u32) {
    let v = (first + thread::blockIdx_x()) as usize;
    let off = v * t.n as usize;
    let c = if scale.is_null() { 1 } else { unsafe { *scale.add(v) } };
    let mut j = thread::threadIdx_x();
    while j < t.n {
        let i = off + j as usize;
        unsafe {
            let mut v1 = cmul1(*a1.add(i), *b1.add(i));
            let mut v2 = cmul2(*a2.add(i), *b2.add(i));
            if c != 1 {
                v1 = cscale1(v1, c);
                v2 = cscale2(v2, c);
            }
            *o1.add(i) = v1;
            *o2.add(i) = v2;
        }
        j += thread::blockDim_x();
    }
}

pub mod lbsf;
pub use lbsf::*;

/// Forward transforms of per-vector limb strings (k limbs each, stride k) into d.
#[kernel]
pub fn t_load_forward(t: Tab, lim: *const u32, k: u32, d1: *mut F1, d2: *mut F2, first: u32) {
    let v = (first + thread::blockIdx_x()) as usize;
    let off = v * t.n as usize;
    let w = limb_w(&t);
    unsafe {
        let (a1, a2) = (d1.add(off), d2.add(off));
        load_limbs(limb_ptr(lim, v * k as usize, w), k, a1, a2, &t);
        dif::<false>(a1, a2, &t);
    }
}
