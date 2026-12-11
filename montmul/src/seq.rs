//! Integer sequences used as test moduli.

use rug::Integer;

/// Tribonacci T(n) with T(0) = T(1) = 0, T(2) = 1 (OEIS A000073).
pub fn tribonacci(n: usize) -> Integer {
    let (mut a, mut b, mut c) = (Integer::from(0), Integer::from(0), Integer::from(1));
    for _ in 0..n {
        let d = Integer::from(&a + &b) + &c;
        a = b;
        b = c;
        c = d;
    }
    a
}

/// Fibonacci F(n) with F(0) = 0, F(1) = 1 (OEIS A000045), via fast doubling in GMP.
pub fn fibonacci(n: u32) -> Integer {
    Integer::from(Integer::fibonacci(n))
}

/// Lucas L(n) with L(0) = 2, L(1) = 1 (OEIS A000032), via `L(n) = F(n - 1) + F(n + 1)`.
pub fn lucas(n: u32) -> Integer {
    if n == 0 {
        return Integer::from(2);
    }
    if n == 1 {
        return Integer::from(1);
    }
    let f_prev = Integer::from(Integer::fibonacci(n - 1));
    let f_curr = Integer::from(Integer::fibonacci(n));
    f_curr + (f_prev << 1)
}
