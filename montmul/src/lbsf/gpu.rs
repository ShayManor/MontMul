//! CUDA host driver for the pure `cuda-oxide` `4×31 Shoup` Half-Sample LBSF engine.
//!
//! Orchestrates the 10-kernel `lbsf_s4_*` suite from `kernels/src/lbsf.rs` with 100-step
//! `CudaGraph` capture, Gerbicz–Li checkpointing/rollback, and zero-extra-NTT Strong
//! Miller–Rabin tail checks.

use super::math::{
    C32, MegaFoldParams, Recip64, SeqConstsHost, ShoupBaileyTables, TwC32S, WinogradConsts, eval_lbsf_dc,
    init_c_seq_fast, v2_minus1_pisano_u64,
};
use super::{LbsfOptions, LbsfReport, LbsfRing, ResolvedLbsfRing, SequenceModulus, select_params};
use crate::Gpu;
use crate::gpu::DevBuf;
use crate::gpu::device::Device;
use anyhow::{Result, bail, ensure};
use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
use cudarc::driver::{CudaFunction, DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits};
use rug::{Complete, Integer};
use std::time::Instant;

const SMEM_P1_S4: u32 = 2112 * 8;
const SMEM_P2_S4: u32 = 2112 * 8;
const SMEM_MUL_P2_S4: u32 = 2 * 2112 * 8;
const SMEM_P4_S4: u32 = (1024 + 6) * (24 + 16);
const GRAPH_CHUNK: u32 = 100;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct I128 {
    pub lo: u64,
    pub hi: i64,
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
    pub w_lo: [u64; 4],
    pub w_hi: [u64; 4],
    pub w_full: [u64; 4],
    pub e0: [u64; 4],
    pub e1: [u64; 4],
    pub e2: [u64; 4],
    pub e0_conj: [u64; 4],
    pub e1_conj: [u64; 4],
    pub e2_conj: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LbsfBatchSlot {
    pub c: u64,
    pub w: [u64; 4],
    pub s_buf: u64,
    pub fp: MegaFoldParams,
    pub exp_words: u64,
    pub start_bit: u32,
    pub k_in: u32,
}

// Compile-time layout assertions matching `kernels/src/lbsf.rs` byte-for-byte.
const _: () = assert!(std::mem::size_of::<C32>() == 8 && std::mem::align_of::<C32>() == 8);
const _: () = assert!(std::mem::size_of::<TwC32S>() == 16 && std::mem::align_of::<TwC32S>() == 16);
const _: () = assert!(std::mem::size_of::<WinogradConsts>() == 152);
const _: () = assert!(std::mem::size_of::<Recip64>() == 40);
const _: () = assert!(std::mem::size_of::<MegaFoldParams>() == 136);
const _: () = assert!(std::mem::size_of::<I128>() == 16);
const _: () = assert!(std::mem::size_of::<BaileyViewS4>() == 1248);
const _: () = assert!(std::mem::size_of::<LbsfBatchSlot>() == 200);

unsafe impl DeviceRepr for C32 {}
unsafe impl ValidAsZeroBits for C32 {}
unsafe impl DeviceRepr for TwC32S {}
unsafe impl DeviceRepr for I128 {}
unsafe impl ValidAsZeroBits for I128 {}
unsafe impl DeviceRepr for MegaFoldParams {}
unsafe impl DeviceRepr for BaileyViewS4 {}
unsafe impl DeviceRepr for LbsfBatchSlot {}

struct LbsfKernels {
    p1_batch: CudaFunction,
    p2_batch: CudaFunction,
    p3_batch: CudaFunction,
    p4_batch: CudaFunction,
    p1_single: CudaFunction,
    p2_single: CudaFunction,
    mul_p2: CudaFunction,
    p3_single: CudaFunction,
    p4_single: CudaFunction,
    inc_step: CudaFunction,
    #[allow(dead_code)]
    corrupt_limb: CudaFunction,
}

impl LbsfKernels {
    fn load(dev: &Device) -> Result<Self> {
        Ok(LbsfKernels {
            p1_batch: dev.optional_function("lbsf_s4_p1_batch")?,
            p2_batch: dev.optional_function("lbsf_s4_p2_batch")?,
            p3_batch: dev.optional_function("lbsf_s4_p3_batch")?,
            p4_batch: dev.optional_function("lbsf_s4_p4_batch")?,
            p1_single: dev.optional_function("lbsf_s4_p1_single")?,
            p2_single: dev.optional_function("lbsf_s4_p2_single")?,
            mul_p2: dev.optional_function("lbsf_s4_mul_p2")?,
            p3_single: dev.optional_function("lbsf_s4_p3_single")?,
            p4_single: dev.optional_function("lbsf_s4_p4_single")?,
            inc_step: dev.optional_function("lbsf_s4_inc_step")?,
            corrupt_limb: dev.optional_function("lbsf_s4_corrupt_limb")?,
        })
    }
}

struct DeviceS4Tables {
    _bufs: Vec<DevBuf<TwC32S>>,
    view: BaileyViewS4,
    p3_smem_bytes: u32,
}

fn upload_s4_tables(dev: &Device, tab: &ShoupBaileyTables) -> DeviceS4Tables {
    assert_eq!(tab.nch, 4);
    let mut bufs = Vec::with_capacity(4 * 9);
    let mut w_lo = [0u64; 4];
    let mut w_hi = [0u64; 4];
    let mut w_full = [0u64; 4];
    let mut e0 = [0u64; 4];
    let mut e1 = [0u64; 4];
    let mut e2 = [0u64; 4];
    let mut e0c = [0u64; 4];
    let mut e1c = [0u64; 4];
    let mut e2c = [0u64; 4];

    for ch in 0..4 {
        let mut up = |slice: &[TwC32S]| -> u64 {
            let b = dev.upload(slice);
            let p = dev.ptr(&b);
            bufs.push(b);
            p
        };
        w_lo[ch] = up(&tab.w_lo[ch]);
        w_hi[ch] = up(&tab.w_hi[ch]);
        w_full[ch] = up(&tab.w_full[ch]);
        e0[ch] = up(&tab.e0[ch]);
        e1[ch] = up(&tab.e1[ch]);
        e2[ch] = up(&tab.e2[ch]);
        e0c[ch] = up(&tab.e0_conj[ch]);
        e1c[ch] = up(&tab.e1_conj[ch]);
        e2c[ch] = up(&tab.e2_conj[ch]);
    }

    let stride = if tab.bf.k2_idct <= 512 { 528 } else { 1056 };
    let p3_smem_bytes = 8 * stride * 8;
    let q4 = tab.q_prod;
    let q4h = tab.q_half;

    let view = BaileyViewS4 {
        k: tab.bf.k,
        m: tab.bf.m,
        r_rad: tab.bf.r_rad,
        k1: tab.bf.k1,
        k2: tab.bf.k2,
        log_k2: tab.bf.k2.trailing_zeros(),
        n2_k1: tab.bf.n2_k1,
        log_n2_k1: tab.bf.n2_k1.trailing_zeros(),
        k1_idct: tab.bf.k1_idct,
        k2_idct: tab.bf.k2_idct,
        n2_k2_idct: tab.bf.n2_k2idct,
        log_n2_k2_idct: tab.bf.n2_k2idct.trailing_zeros(),
        b_w: 1024,
        q_w: tab.w_hi[0].len() as u32,
        eta_2tab: tab.eta_2tab,
        use_w_full: 1,
        p: [tab.p[0], tab.p[1], tab.p[2], tab.p[3]],
        inv64: [tab.inv64[0], tab.inv64[1], tab.inv64[2], tab.inv64[3]],
        r2_mod_p: [tab.r2_mod_p[0], tab.r2_mod_p[1], tab.r2_mod_p[2], tab.r2_mod_p[3]],
        crt_inv: [tab.crt_inv[0], tab.crt_inv[1], tab.crt_inv[2], tab.crt_inv[3]],
        crt_inv_sh: [tab.crt_inv_sh[0], tab.crt_inv_sh[1], tab.crt_inv_sh[2], tab.crt_inv_sh[3]],
        p01: tab.p01,
        p012_lo: tab.p012_lo,
        p012_hi: tab.p012_hi,
        q4_lo: q4 as u64,
        q4_hi: (q4 >> 64) as u64,
        q4_half_lo: q4h as u64,
        q4_half_hi: (q4h >> 64) as u64,
        wc: [tab.wc[0], tab.wc[1], tab.wc[2], tab.wc[3]],
        eta_m: [tab.eta_m[0], tab.eta_m[1], tab.eta_m[2], tab.eta_m[3]],
        sc_2inv_k: [tab.sc_2inv_k[0], tab.sc_2inv_k[1], tab.sc_2inv_k[2], tab.sc_2inv_k[3]],
        sc_2inv_k_sh: [tab.sc_2inv_k_sh[0], tab.sc_2inv_k_sh[1], tab.sc_2inv_k_sh[2], tab.sc_2inv_k_sh[3]],
        inv2: [tab.inv2[0], tab.inv2[1], tab.inv2[2], tab.inv2[3]],
        inv2_sh: [tab.inv2_sh[0], tab.inv2_sh[1], tab.inv2_sh[2], tab.inv2_sh[3]],
        w_lo,
        w_hi,
        w_full,
        e0,
        e1,
        e2,
        e0_conj: e0c,
        e1_conj: e1c,
        e2_conj: e2c,
    };

    DeviceS4Tables { _bufs: bufs, view, p3_smem_bytes }
}

/// GPU driver for the `4×31 Shoup` Half-Sample LBSF engine.
pub struct LbsfGpu {
    gpu: Gpu,
    k: LbsfKernels,
}

impl LbsfGpu {
    pub fn new(gpu: Gpu) -> Result<Self> {
        let k = LbsfKernels::load(gpu.device())?;
        Ok(LbsfGpu { gpu, k })
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    fn step_single(
        &self,
        dt: &DeviceS4Tables,
        d_c: &DevBuf<i64>,
        d_w: &[DevBuf<C32>; 4],
        d_s: &DevBuf<I128>,
        fp: &MegaFoldParams,
        post_mul: i32,
    ) {
        let dev = self.gpu.device();
        let stream = dev.stream();
        let (c_ptr, s_ptr) = (dev.ptr(d_c), dev.ptr(d_s));
        let (w0, w1, w2, w3) = (dev.ptr(&d_w[0]), dev.ptr(&d_w[1]), dev.ptr(&d_w[2]), dev.ptr(&d_w[3]));
        let tv = dt.view;

        let mut a1 = stream.launch_builder(&self.k.p1_single);
        a1.arg(&c_ptr).arg(&w0).arg(&w1).arg(&w2).arg(&w3).arg(&tv).arg(&fp.k_in);
        unsafe { a1.launch(LaunchConfig { grid_dim: (tv.k2, 4, 1), block_dim: (256, 1, 1), shared_mem_bytes: SMEM_P1_S4 }) }
            .expect("lbsf_s4_p1_single");

        let mut a2 = stream.launch_builder(&self.k.p2_single);
        a2.arg(&w0).arg(&w1).arg(&w2).arg(&w3).arg(&tv);
        unsafe { a2.launch(LaunchConfig { grid_dim: (tv.k2_idct, 4, 1), block_dim: (256, 1, 1), shared_mem_bytes: SMEM_P2_S4 }) }
            .expect("lbsf_s4_p2_single");

        let mut a3 = stream.launch_builder(&self.k.p3_single);
        a3.arg(&w0).arg(&w1).arg(&w2).arg(&w3).arg(&s_ptr).arg(&tv);
        unsafe { a3.launch(LaunchConfig { grid_dim: (tv.k1_idct / 2 + 1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: dt.p3_smem_bytes }) }
            .expect("lbsf_s4_p3_single");

        let p4_blocks = fp.k_in.div_ceil(1024);
        let mut a4 = stream.launch_builder(&self.k.p4_single);
        a4.arg(&s_ptr).arg(&c_ptr).arg(&tv.m).arg(fp).arg(&post_mul);
        unsafe { a4.launch(LaunchConfig { grid_dim: (p4_blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: SMEM_P4_S4 }) }
            .expect("lbsf_s4_p4_single");
    }

    #[allow(clippy::too_many_arguments)]
    fn mul_single(
        &self,
        dt: &DeviceS4Tables,
        d_dst: &DevBuf<i64>,
        d_a: &DevBuf<i64>,
        d_b: &DevBuf<i64>,
        d_wa: &[DevBuf<C32>; 4],
        d_wb: &[DevBuf<C32>; 4],
        d_s: &DevBuf<I128>,
        fp: &MegaFoldParams,
    ) {
        let dev = self.gpu.device();
        let stream = dev.stream();
        let tv = dt.view;
        let (a_ptr, b_ptr, dst_ptr, s_ptr) = (dev.ptr(d_a), dev.ptr(d_b), dev.ptr(d_dst), dev.ptr(d_s));
        let (wa0, wa1, wa2, wa3) = (dev.ptr(&d_wa[0]), dev.ptr(&d_wa[1]), dev.ptr(&d_wa[2]), dev.ptr(&d_wa[3]));
        let (wb0, wb1, wb2, wb3) = (dev.ptr(&d_wb[0]), dev.ptr(&d_wb[1]), dev.ptr(&d_wb[2]), dev.ptr(&d_wb[3]));

        let mut a1 = stream.launch_builder(&self.k.p1_single);
        a1.arg(&a_ptr).arg(&wa0).arg(&wa1).arg(&wa2).arg(&wa3).arg(&tv).arg(&fp.k_in);
        unsafe { a1.launch(LaunchConfig { grid_dim: (tv.k2, 4, 1), block_dim: (256, 1, 1), shared_mem_bytes: SMEM_P1_S4 }) }
            .expect("lbsf_s4_p1_single A");

        let mut b1 = stream.launch_builder(&self.k.p1_single);
        b1.arg(&b_ptr).arg(&wb0).arg(&wb1).arg(&wb2).arg(&wb3).arg(&tv).arg(&fp.k_in);
        unsafe { b1.launch(LaunchConfig { grid_dim: (tv.k2, 4, 1), block_dim: (256, 1, 1), shared_mem_bytes: SMEM_P1_S4 }) }
            .expect("lbsf_s4_p1_single B");

        let mut m2 = stream.launch_builder(&self.k.mul_p2);
        m2.arg(&wa0).arg(&wa1).arg(&wa2).arg(&wa3).arg(&wb0).arg(&wb1).arg(&wb2).arg(&wb3).arg(&tv);
        unsafe { m2.launch(LaunchConfig { grid_dim: (tv.k2_idct, 4, 1), block_dim: (128, 1, 1), shared_mem_bytes: SMEM_MUL_P2_S4 }) }
            .expect("lbsf_s4_mul_p2");

        let mut a3 = stream.launch_builder(&self.k.p3_single);
        a3.arg(&wa0).arg(&wa1).arg(&wa2).arg(&wa3).arg(&s_ptr).arg(&tv);
        unsafe { a3.launch(LaunchConfig { grid_dim: (tv.k1_idct / 2 + 1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: dt.p3_smem_bytes }) }
            .expect("lbsf_s4_p3_single");

        let p4_blocks = fp.k_in.div_ceil(1024);
        let zero = 0i32;
        let mut a4 = stream.launch_builder(&self.k.p4_single);
        a4.arg(&s_ptr).arg(&dst_ptr).arg(&tv.m).arg(fp).arg(&zero);
        unsafe { a4.launch(LaunchConfig { grid_dim: (p4_blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: SMEM_P4_S4 }) }
            .expect("lbsf_s4_p4_single");
    }

    pub fn run_prp(&self, seq: SequenceModulus, opts: &LbsfOptions) -> Result<LbsfReport> {
        let mut res = self.run_prp_batch(&[seq], opts)?;
        Ok(res.pop().unwrap())
    }

    pub fn run_prp_batch(&self, seqs: &[SequenceModulus], opts: &LbsfOptions) -> Result<Vec<LbsfReport>> {
        ensure!(!seqs.is_empty(), "empty LBSF batch");
        ensure!(opts.base == 2 || opts.base == 3, "unsupported LBSF base {}", opts.base);
        ensure!(
            !matches!(opts.ring, LbsfRing::Shoup3x31),
            "LbsfGpu executes the `Shoup4x31` kernel suite (use `LbsfCpu` for `Shoup3x31`)"
        );

        let mut max_seq = seqs[0];
        for &s in seqs {
            select_params(s, LbsfRing::Shoup4x31)?;
            if s.index() > max_seq.index() {
                max_seq = s;
            }
        }
        let params = select_params(max_seq, LbsfRing::Shoup4x31)?;
        ensure!(params.ring == ResolvedLbsfRing::Shoup4x31 && params.cpass == 3);
        let tab = ShoupBaileyTables::new(&params)?;
        let dev = self.gpu.device();
        let dt = upload_s4_tables(dev, &tab);
        dev.set_func_smem(&self.k.p3_batch, dt.p3_smem_bytes)?;
        dev.set_func_smem(&self.k.p3_single, dt.p3_smem_bytes)?;

        let sc = SeqConstsHost::new(seqs[0], params.h);
        let n_sl = seqs.len();
        let mut exps = Vec::with_capacity(n_sl);
        let mut n_mods = Vec::with_capacity(n_sl);
        let mut fold_mods = Vec::with_capacity(n_sl);
        let mut fws = Vec::with_capacity(n_sl);
        let mut v2s = Vec::with_capacity(n_sl);
        let mut nbits = Vec::with_capacity(n_sl);
        let mut total_steps = Vec::with_capacity(n_sl);
        let mut c_ones = Vec::with_capacity(n_sl);
        let mut fps = Vec::with_capacity(n_sl);
        let mut max_nbits = 0u32;
        let mut max_kin = 0u32;
        let mut min_steps = u32::MAX;

        for &seq in seqs {
            let k_in = (seq.index() + params.h) / params.w + 4;
            ensure!(k_in <= params.k_fft, "p={} k_in={} exceeds k_fft={}", seq.index(), k_in, params.k_fft);
            let sc_i = SeqConstsHost::new(seq, params.h);
            let (c_one, n_mod, fold_mod, fw) = init_c_seq_fast(seq, params.h, k_in);
            let exp = (&n_mod - 1u32).complete();
            let v2 = v2_minus1_pisano_u64(seq);
            let nb = exp.significant_bits();
            let ts = nb - v2;
            max_nbits = max_nbits.max(nb);
            max_kin = max_kin.max(k_in);
            min_steps = min_steps.min(ts);
            exps.push(exp);
            n_mods.push(n_mod);
            fold_mods.push(fold_mod);
            fws.push(fw);
            v2s.push(v2);
            nbits.push(nb);
            total_steps.push(ts);
            c_ones.push(c_one);
            fps.push(sc_i.fold_params(seq.index(), k_in));
        }
        let _ = sc;

        let post_mul_hi = if opts.base == 3 { 2i32 } else { 1i32 };
        let words_per = (max_nbits as usize).div_ceil(64) + 2;
        let mut all_exp = vec![0u64; n_sl * words_per];
        for s in 0..n_sl {
            for b in 0..nbits[s] {
                if exps[s].get_bit(b) {
                    all_exp[s * words_per + (b as usize >> 6)] |= 1u64 << (b & 63);
                }
            }
        }
        let d_exp = dev.upload(&all_exp);
        let d_exp_base = dev.ptr(&d_exp);

        let l_gl: u32 = opts.gerbicz_li.map_or(0, |gl| gl.block_steps as u32);
        let chk_words_per = if l_gl > 0 { (l_gl as usize).div_ceil(64) + 2 } else { 2 };
        let mut d_chk_exp = dev.zeros::<u64>(n_sl * chk_words_per);
        let d_chk_exp_base = dev.ptr(&d_chk_exp);

        let mut d_step_base = dev.zeros::<u32>(1);
        let mut d_chk_step_base = dev.zeros::<u32>(1);

        struct SlotBufsGpu {
            c: DevBuf<i64>,
            c_one: DevBuf<i64>,
            c_ckpt: DevBuf<i64>,
            c_q: DevBuf<i64>,
            c_lhs: DevBuf<i64>,
            c_rhs: DevBuf<i64>,
            w: [DevBuf<C32>; 4],
            s_buf: DevBuf<I128>,
        }
        let mut sbufs = Vec::with_capacity(n_sl);
        let mut h_slots = Vec::with_capacity(n_sl);
        let mut h_chk_slots = Vec::with_capacity(n_sl);
        for s in 0..n_sl {
            let kin = fps[s].k_in as usize;
            let c_one = dev.upload(&c_ones[s]);
            let mut c = dev.zeros::<i64>(kin);
            dev.copy_dtod(&c_one, &mut c);
            let sb = SlotBufsGpu {
                c,
                c_one,
                c_ckpt: dev.zeros(kin),
                c_q: dev.zeros(kin),
                c_lhs: dev.zeros(kin),
                c_rhs: dev.zeros(kin),
                w: [
                    dev.zeros(params.k_fft as usize),
                    dev.zeros(params.k_fft as usize),
                    dev.zeros(params.k_fft as usize),
                    dev.zeros(params.k_fft as usize),
                ],
                s_buf: dev.zeros(2 * params.k_fft as usize),
            };
            let w_ptrs = [dev.ptr(&sb.w[0]), dev.ptr(&sb.w[1]), dev.ptr(&sb.w[2]), dev.ptr(&sb.w[3])];
            h_slots.push(LbsfBatchSlot {
                c: dev.ptr(&sb.c),
                w: w_ptrs,
                s_buf: dev.ptr(&sb.s_buf),
                fp: fps[s],
                exp_words: d_exp_base + (s * words_per * 8) as u64,
                start_bit: nbits[s] - 1,
                k_in: fps[s].k_in,
            });
            h_chk_slots.push(LbsfBatchSlot {
                c: dev.ptr(&sb.c_rhs),
                w: w_ptrs,
                s_buf: dev.ptr(&sb.s_buf),
                fp: fps[s],
                exp_words: d_chk_exp_base + (s * chk_words_per * 8) as u64,
                start_bit: l_gl.saturating_sub(1),
                k_in: fps[s].k_in,
            });
            sbufs.push(sb);
        }

        let d_slots = dev.upload(&h_slots);
        let d_chk_slots = dev.upload(&h_chk_slots);
        let d_tmp_w = [
            dev.zeros::<C32>(params.k_fft as usize),
            dev.zeros::<C32>(params.k_fft as usize),
            dev.zeros::<C32>(params.k_fft as usize),
            dev.zeros::<C32>(params.k_fft as usize),
        ];
        let mut d_c_2q = dev.zeros::<i64>(max_kin as usize);

        let t0 = Instant::now();
        let mut cur_step = 0u32;
        let mut gl_checks = vec![0u32; n_sl];
        let mut gl_retries = vec![0u32; n_sl];

        let can_graph = min_steps >= GRAPH_CHUNK;
        if can_graph {
            let p4_blocks = max_kin.div_ceil(1024);
            let tv = dt.view;
            let n_sl32 = n_sl as u32;
            let capture_graph_100 = |slots_buf: &DevBuf<LbsfBatchSlot>, step_buf: &DevBuf<u32>| -> Result<cudarc::driver::CudaGraph> {
                let stream = dev.stream();
                let slots_ptr = dev.ptr(slots_buf);
                let step_ptr = dev.ptr(step_buf);
                stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL)?;
                for g in 0..GRAPH_CHUNK {
                    let mut a1 = stream.launch_builder(&self.k.p1_batch);
                    a1.arg(&slots_ptr).arg(&tv);
                    unsafe {
                        a1.launch(LaunchConfig { grid_dim: (tv.k2, 4 * n_sl32, 1), block_dim: (256, 1, 1), shared_mem_bytes: SMEM_P1_S4 })
                    }?;
                    let mut a2 = stream.launch_builder(&self.k.p2_batch);
                    a2.arg(&slots_ptr).arg(&tv);
                    unsafe {
                        a2.launch(LaunchConfig {
                            grid_dim: (tv.k2_idct, 4 * n_sl32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: SMEM_P2_S4,
                        })
                    }?;
                    let mut a3 = stream.launch_builder(&self.k.p3_batch);
                    a3.arg(&slots_ptr).arg(&tv);
                    unsafe {
                        a3.launch(LaunchConfig {
                            grid_dim: (tv.k1_idct / 2 + 1, n_sl32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: dt.p3_smem_bytes,
                        })
                    }?;
                    let mut a4 = stream.launch_builder(&self.k.p4_batch);
                    a4.arg(&slots_ptr).arg(&tv.m).arg(&step_ptr).arg(&g).arg(&post_mul_hi);
                    unsafe {
                        a4.launch(LaunchConfig {
                            grid_dim: (p4_blocks, n_sl32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: SMEM_P4_S4,
                        })
                    }?;
                }
                let mut inc = stream.launch_builder(&self.k.inc_step);
                inc.arg(&step_ptr).arg(&GRAPH_CHUNK);
                unsafe { inc.launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1, 1, 1), shared_mem_bytes: 0 }) }?;
                let graph = stream.end_capture(CUgraphInstantiate_flags(0))?;
                Ok(graph.expect("captured non-empty CUDA graph"))
            };

            let g_main = capture_graph_100(&d_slots, &d_step_base)?;

            if let Some(gl) = opts.gerbicz_li {
                ensure!(
                    gl.block_steps.is_multiple_of(GRAPH_CHUNK as usize) && gl.block_steps > 0 && gl.blocks_per_check >= 2,
                    "GPU LBSF requires Gerbicz-Li block_steps > 0 divisible by {GRAPH_CHUNK} and blocks_per_check >= 2"
                );
                let l_u32 = gl.block_steps as u32;
                let g_per_blk = l_u32 / GRAPH_CHUNK;
                let n_blocks_gl = min_steps / l_u32;
                if n_blocks_gl >= 2 {
                    let g_chk = capture_graph_100(&d_chk_slots, &d_chk_step_base)?;
                    let seg_blocks = gl.blocks_per_check as u32;
                    let mask_l = (Integer::from(1) << l_u32) - 1u32;
                    let mut blk_done = 0u32;
                    while n_blocks_gl - blk_done >= 2 {
                        let todo = seg_blocks.min(n_blocks_gl - blk_done);
                        let seg_start = cur_step;
                        for sb in &mut sbufs {
                            dev.copy_dtod(&sb.c, &mut sb.c_ckpt);
                        }
                        let mut attempt = 0u32;
                        loop {
                            let mut w_sum = vec![Integer::from(0); n_sl];
                            cur_step = seg_start;
                            dev.write(&mut d_step_base, &[seg_start]);
                            for blk in 1..=todo {
                                for _ in 0..g_per_blk {
                                    g_main.launch()?;
                                }
                                for s in 0..n_sl {
                                    let mut wk = Integer::from(0);
                                    for t in 0..l_u32 {
                                        wk <<= 1;
                                        if exps[s].get_bit(nbits[s] - 1 - (cur_step + t)) {
                                            wk += 1u32;
                                        }
                                    }
                                    w_sum[s] += wk;
                                }
                                cur_step += l_u32;
                                if blk == 1 {
                                    for sb in &mut sbufs {
                                        dev.copy_dtod(&sb.c, &mut sb.c_q);
                                    }
                                } else if blk < todo {
                                    for (s, sb) in sbufs.iter_mut().enumerate() {
                                        self.mul_single(&dt, &sb.c_q, &sb.c_q, &sb.c, &sb.w, &d_tmp_w, &sb.s_buf, &fps[s]);
                                    }
                                }
                            }

                            let mut chk_host = vec![0u64; n_sl * chk_words_per];
                            for (s, sb) in sbufs.iter().enumerate() {
                                self.mul_single(&dt, &sb.c_lhs, &sb.c_q, &sb.c, &sb.w, &d_tmp_w, &sb.s_buf, &fps[s]);
                                self.mul_single(&dt, &sb.c_rhs, &sb.c_q, &sb.c_ckpt, &sb.w, &d_tmp_w, &sb.s_buf, &fps[s]);
                                let q_hi_z = Integer::from(&w_sum[s] >> l_u32);
                                let q_hi = q_hi_z.to_u32().unwrap();
                                let r_lo = (&w_sum[s] & &mask_l).complete();
                                for b in 0..l_u32 {
                                    if r_lo.get_bit(b) {
                                        chk_host[s * chk_words_per + (b as usize >> 6)] |= 1u64 << (b & 63);
                                    }
                                }
                                if q_hi > 0 {
                                    let kin = fps[s].k_in as usize;
                                    dev.stream().memcpy_dtod(&sb.c_one.0, &mut d_c_2q.0.slice_mut(..kin))?;
                                    let top = 31 - q_hi.leading_zeros() as i32;
                                    for b in (0..=top).rev() {
                                        let pm = if ((q_hi >> b as u32) & 1) != 0 { post_mul_hi } else { 0 };
                                        self.step_single(&dt, &d_c_2q, &sb.w, &sb.s_buf, &fps[s], pm);
                                    }
                                    self.mul_single(&dt, &sb.c_rhs, &sb.c_rhs, &d_c_2q, &sb.w, &d_tmp_w, &sb.s_buf, &fps[s]);
                                }
                            }
                            dev.write(&mut d_chk_exp, &chk_host);
                            dev.write(&mut d_chk_step_base, &[0]);
                            for _ in 0..g_per_blk {
                                g_chk.launch()?;
                            }
                            dev.sync();

                            let mut all_ok = true;
                            for (s, sb) in sbufs.iter().enumerate() {
                                let lhs = dev.download(&sb.c_lhs);
                                let rhs = dev.download(&sb.c_rhs);
                                let vl = eval_lbsf_dc(&lhs, params.h, &fold_mods[s]).modulo(&n_mods[s]);
                                let vr = eval_lbsf_dc(&rhs, params.h, &fold_mods[s]).modulo(&n_mods[s]);
                                gl_checks[s] += 1;
                                if vl != vr {
                                    all_ok = false;
                                }
                            }
                            if all_ok {
                                break;
                            }
                            if attempt >= gl.max_retries {
                                bail!("GPU LBSF Gerbicz-Li verification failed after {} retries", gl.max_retries);
                            }
                            attempt += 1;
                            for (s, sb) in sbufs.iter_mut().enumerate() {
                                gl_retries[s] += 1;
                                dev.copy_dtod(&sb.c_ckpt, &mut sb.c);
                            }
                        }
                        blk_done += todo;
                    }
                }
            }

            let rem_chunks = (min_steps - cur_step) / GRAPH_CHUNK;
            if rem_chunks > 0 {
                dev.write(&mut d_step_base, &[cur_step]);
                for _ in 0..rem_chunks {
                    g_main.launch()?;
                    cur_step += GRAPH_CHUNK;
                }
                dev.sync();
            }
        }

        let mut reports = Vec::with_capacity(n_sl);
        for s in 0..n_sl {
            let sb = &sbufs[s];
            for step in cur_step..total_steps[s] {
                let bit = exps[s].get_bit(nbits[s] - 1 - step);
                self.step_single(&dt, &sb.c, &sb.w, &sb.s_buf, &fps[s], if bit { post_mul_hi } else { 0 });
            }
            dev.sync();
            let eval_c = |c: &[i64]| (eval_lbsf_dc(c, params.h, &fold_mods[s]) * &fws[s]).modulo(&n_mods[s]);
            let c_host = dev.download(&sb.c);
            let xd = eval_c(&c_host);
            let nm1 = (&n_mods[s] - 1u32).complete();
            let mut is_prp = false;
            if opts.strong_mr {
                if xd == 1 || xd == nm1 {
                    is_prp = true;
                } else {
                    for _ in 1..v2s[s] {
                        self.step_single(&dt, &sb.c, &sb.w, &sb.s_buf, &fps[s], 0);
                        dev.sync();
                        let ch = dev.download(&sb.c);
                        let xr = eval_c(&ch);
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
                for _ in 0..v2s[s] {
                    cur = (&cur * &cur).complete().modulo(&n_mods[s]);
                }
                is_prp = cur == 1;
            }
            reports.push(LbsfReport {
                seq: seqs[s],
                params,
                nbits: nbits[s],
                v2: v2s[s],
                is_prp,
                gl_checks: gl_checks[s],
                gl_retries: gl_retries[s],
                elapsed_secs: t0.elapsed().as_secs_f64(),
            });
        }
        Ok(reports)
    }
}

pub fn run_prp_gpu(gpu: Gpu, seq: SequenceModulus, opts: &LbsfOptions) -> Result<LbsfReport> {
    LbsfGpu::new(gpu)?.run_prp(seq, opts)
}

pub fn run_prp_batch_gpu(gpu: Gpu, seqs: &[SequenceModulus], opts: &LbsfOptions) -> Result<Vec<LbsfReport>> {
    LbsfGpu::new(gpu)?.run_prp_batch(seqs, opts)
}
