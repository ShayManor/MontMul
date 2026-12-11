use montmul::batch::strong_prp_with_fault_injection;
use montmul::gpu::GpuOptions;
use montmul::seq::{fibonacci, lucas, tribonacci};
use montmul::{Cpu, GerbiczLi, Gmp, RadixGrid, Ring, fermat, strong_prp};
use rug::Integer;
use rug::integer::IsPrime;

#[test]
fn seq_fibonacci_and_lucas_identities() {
    assert_eq!(fibonacci(0), 0);
    assert_eq!(fibonacci(1), 1);
    assert_eq!(fibonacci(19), 4181);
    assert_eq!(lucas(0), 2);
    assert_eq!(lucas(1), 1);
    assert_eq!(lucas(19), 9349);
    for n in [17u32, 89, 569] {
        assert_eq!(lucas(n), fibonacci(n - 1) + fibonacci(n + 1));
    }
}

#[test]
fn strong_prp_rejects_carmichael_and_matches_gmp() {
    // Carmichael numbers coprime to both base 2 and base 3: Fermat base-2 passes, Strong-MR rejects.
    let carmichaels = [Integer::from(1105u32), Integer::from(1729u32), Integer::from(2821u32)];
    let f2 = fermat(Cpu::default(), &carmichaels, 2, 64).unwrap();
    assert!(f2.iter().all(|&b| b), "Carmichael numbers must pass Fermat base 2");

    let mr2 = strong_prp(Cpu::default(), &carmichaels, 2, 64, None).unwrap();
    assert!(mr2.iter().all(|r| !r.is_prp), "Strong-MR must reject Carmichael numbers");

    // Mix of primes & composites within matching L-length batches on Cpu and Gmp.
    for moduli in [
        vec![fibonacci(569), fibonacci(563), lucas(569), lucas(563)],
        vec![tribonacci(802), tribonacci(803)],
    ] {
        let expected: Vec<bool> = moduli.iter().map(|n| n.is_probably_prime(25) != IsPrime::No).collect();
        let cpu_res = strong_prp(Cpu::default(), &moduli, 3, 256, None).unwrap();
        let gmp_res = strong_prp(Gmp::default(), &moduli, 3, 256, None).unwrap();
        for i in 0..moduli.len() {
            assert_eq!(cpu_res[i].is_prp, expected[i], "CPU mismatch at index {i}");
            assert_eq!(gmp_res[i].is_prp, expected[i], "GMP mismatch at index {i}");
            let want_v2 = (&moduli[i] - Integer::from(1)).find_one(0).unwrap();
            assert_eq!(cpu_res[i].v2, want_v2);
        }
    }
}

#[test]
fn gerbicz_li_nominal_and_fault_recovery() {
    // F(2971) is odd prime (~2062 bits), giving >20 blocks of L=100, B=4 -> multiple GL checks.
    let n = fibonacci(2971);
    let expected = n.is_probably_prime(25) != IsPrime::No;
    let gl = GerbiczLi { block_steps: 100, blocks_per_check: 4, max_retries: 2 };

    let ok_res = strong_prp(Cpu::default(), std::slice::from_ref(&n), 3, 256, Some(gl)).unwrap();
    assert_eq!(ok_res[0].is_prp, expected);
    assert!(ok_res[0].gl_checks >= 2, "expected multiple GL checks, got {}", ok_res[0].gl_checks);
    assert_eq!(ok_res[0].gl_retries, 0);

    // Inject a bit-flip fault into slot 0 at global block 2 and verify rollback recovers exact result.
    let rec_res =
        strong_prp_with_fault_injection(Cpu::default(), std::slice::from_ref(&n), 3, 256, Some(gl), Some((0, 2))).unwrap();
    assert_eq!(rec_res[0].is_prp, expected);
    assert_eq!(rec_res[0].gl_retries, 1);

    // With max_retries = 0, an injected fault must fail loudly instead of returning corrupt output.
    let zero_retry = GerbiczLi { block_steps: 100, blocks_per_check: 4, max_retries: 0 };
    assert!(strong_prp_with_fault_injection(Cpu::default(), &[n], 3, 256, Some(zero_retry), Some((0, 2))).is_err());
}

#[test]
fn gpu_options_default_guardrail_metadata() {
    let opts = GpuOptions::default();
    assert_eq!(opts.ring, Ring::Auto);
    assert_eq!(opts.radix_grid, RadixGrid::PowerOfTwo);
    assert_eq!(opts.l2_budget_bytes, None);
}
