#![cfg(feature = "lbsf")]

use montmul::GerbiczLi;
use montmul::lbsf::math::{eval_lbsf_dc, eval_lbsf_naive, init_c_seq_fast};
use montmul::lbsf::{LbsfCpu, LbsfOptions, LbsfRing, ResolvedLbsfRing, SequenceModulus, select_params};
use rug::Integer;
use rug::integer::IsPrime;

#[test]
fn select_params_enforces_guardrails() {
    // Reject even p and small p.
    assert!(select_params(SequenceModulus::Fibonacci(1000), LbsfRing::Shoup4x31).is_err());
    assert!(select_params(SequenceModulus::Lucas(3), LbsfRing::Shoup4x31).is_err());

    // Shoup4x31: w=76 up to 12.45M, then drops to w=72 with CPASS=3 (never 2).
    let p_12m = select_params(SequenceModulus::Fibonacci(12_000_017), LbsfRing::Shoup4x31).unwrap();
    assert_eq!(p_12m.ring, ResolvedLbsfRing::Shoup4x31);
    assert_eq!(p_12m.w, 76);
    assert_eq!(p_12m.h % 2, 0);
    assert_eq!(p_12m.cpass, 3);

    let p_13m = select_params(SequenceModulus::Fibonacci(13_000_003), LbsfRing::Shoup4x31).unwrap();
    assert_eq!(p_13m.w, 72);
    assert_eq!(p_13m.cpass, 3);

    let p_s3 = select_params(SequenceModulus::Lucas(569), LbsfRing::Shoup3x31).unwrap();
    assert_eq!(p_s3.ring, ResolvedLbsfRing::Shoup3x31);
    assert_eq!(p_s3.h % 2, 0);
    assert_eq!(p_s3.cpass, 4);
}

#[test]
fn init_c_seq_fast_and_dc_eval_small_and_blocked() {
    // Small direct path (k_in <= 512) and blocked O(K log K) path (k_in > 512 at p=50833).
    for (seq, h) in [
        (SequenceModulus::Fibonacci(569), 38),
        (SequenceModulus::Lucas(997), 26),
        (SequenceModulus::Fibonacci(50_833), 38),
    ] {
        let w = 2 * h;
        let k_in = (seq.index() + h) / w + 4;
        let (c, n_mod, fold_mod, fw) = init_c_seq_fast(seq, h, k_in);
        let naive = eval_lbsf_naive(&c, h, &fold_mod);
        let dc = eval_lbsf_dc(&c, h, &fold_mod);
        assert_eq!(naive, dc);
        assert_eq!((dc * &fw).modulo(&n_mod), Integer::from(1));
    }
}

#[test]
fn lbsf_cpu_matches_gmp_for_fibonacci_and_lucas() {
    let cases = [
        (SequenceModulus::Fibonacci(569), LbsfRing::Shoup4x31, 2),
        (SequenceModulus::Fibonacci(569), LbsfRing::Shoup3x31, 3),
        (SequenceModulus::Fibonacci(563), LbsfRing::Shoup4x31, 2),
        (SequenceModulus::Fibonacci(2971), LbsfRing::Shoup4x31, 2),
        (SequenceModulus::Fibonacci(2969), LbsfRing::Shoup3x31, 2),
        (SequenceModulus::Lucas(353), LbsfRing::Shoup4x31, 2),
        (SequenceModulus::Lucas(569), LbsfRing::Shoup4x31, 2),
        (SequenceModulus::Lucas(563), LbsfRing::Shoup4x31, 3),
        (SequenceModulus::Lucas(997), LbsfRing::Shoup3x31, 2),
    ];

    for (seq, ring, base) in cases {
        let opts = LbsfOptions {
            ring,
            base,
            strong_mr: true,
            gerbicz_li: Some(GerbiczLi { block_steps: 100, blocks_per_check: 2, max_retries: 2 }),
        };
        let rep = LbsfCpu::run_prp(seq, &opts).unwrap();
        let expected = seq.modulus().is_probably_prime(25) != IsPrime::No;
        assert_eq!(rep.is_prp, expected, "LBSF mismatch on {seq:?} with {ring:?} base={base}");
        assert_eq!(rep.gl_retries, 0);
    }
}

#[test]
fn lbsf_cpu_gerbicz_li_fault_rollback_recovers() {
    // F_2971 has >2000 bits, giving >20 blocks of L=100. Inject a fault in block 2 and recover.
    let seq = SequenceModulus::Fibonacci(2971);
    let gl = GerbiczLi { block_steps: 100, blocks_per_check: 4, max_retries: 2 };
    let opts = LbsfOptions { ring: LbsfRing::Shoup4x31, base: 2, strong_mr: true, gerbicz_li: Some(gl) };
    let rep = LbsfCpu::run_prp_with_fault_injection(seq, &opts, Some(2)).unwrap();
    assert!(rep.is_prp);
    assert_eq!(rep.gl_retries, 1);

    let fail_opts = LbsfOptions {
        gerbicz_li: Some(GerbiczLi { max_retries: 0, ..gl }),
        ..opts
    };
    assert!(LbsfCpu::run_prp_with_fault_injection(seq, &fail_opts, Some(2)).is_err());
}
