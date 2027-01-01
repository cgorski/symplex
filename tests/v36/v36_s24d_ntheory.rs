//! Tests of block 24 (0.66.0), lane AUDIT-NT: number theory, combinatorics, diophantine equations, discrete transforms.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.65.0, release build.

use std::time::Duration;

use symplex::combinatorics::{stirling1, stirling2};
use symplex::diophantine::{frobenius_number, sum_of_four_squares};
use symplex::discrete::{convolution, convolution_cyclic, convolution_ex, convolution_subset};
use symplex::ntheory::*;

use crate::perf_assert::assert_fast;
use symplex::num::{Integer, Rational};

fn big(s: &str) -> Integer {
    s.parse().unwrap()
}

fn ints(v: &[i64]) -> Vec<Integer> {
    v.iter().copied().map(Integer::from).collect()
}

// ── State 1: values that were wrong, calls that did not end ───────────────

/// `is_probable_prime(n, 0)` was `true` for composites between `2⁶⁴` and
/// `3.3·10²⁴`, where the documentation promises the deterministic test.
/// Oracle: `590295961867981707253 = p·(2p − 1)` (SymPy 1.14 `isprime` is
/// `False`, `mr(n, [2])` is `True`).
#[test]
fn probable_prime_is_deterministic_below_its_bound() {
    let n = big("590295961867981707253");
    for rounds in 0..4 {
        assert!(!is_probable_prime(n.clone(), rounds), "{rounds} rounds");
    }
    assert!(!isprime(n));
    assert!(is_probable_prime(big("18446744073709551629"), 0)); // 2^64 + 13
}

/// `perfect_power(2^65537)` was `None`, and `perfect_power(2^131074)` was
/// `(2^65537, 2)`: the exponents came from a table of primes below `2¹⁶`.
/// Oracle: the powers are built here.
#[test]
fn perfect_power_with_an_exponent_above_the_prime_table() {
    let two = Integer::from(2);
    assert_eq!(perfect_power(two.pow(65_537)), Some((two.clone(), 65_537)));
    assert_eq!(perfect_power(two.pow(131_074)), Some((two, 131_074)));
    assert_eq!(
        perfect_power(Integer::from(-3).pow(65_537)),
        Some((Integer::from(-3), 65_537))
    );
    assert_eq!(perfect_power(Integer::from(6).pow(65_537) + 1u32), None);
}

/// `is_perfect_power` of 0, 1 and −1 was `false`, although `0 = 0²`,
/// `1 = 1²`, `−1 = (−1)³` (OEIS A001597 starts with 1).
#[test]
fn zero_and_the_units_are_perfect_powers() {
    for n in [0, 1, -1, 4, -8] {
        assert!(is_perfect_power(n), "{n}");
    }
    for n in [2, -2, -4, 12] {
        assert!(!is_perfect_power(n), "{n}");
    }
}

/// `continued_fraction_reduce([1, 2, 0])` was `None`; it is
/// `1 + 1/(2 + 1/0) = 1` (SymPy 1.14: `1`), and `[1; 0]` has no value.
#[test]
fn a_zero_inside_a_continued_fraction() {
    let q = |n: i64, d: i64| Rational::new(Integer::from(n), Integer::from(d)).unwrap();
    assert_eq!(
        continued_fraction_reduce(&ints(&[1, 2, 0])).unwrap(),
        q(1, 1)
    );
    assert_eq!(
        continued_fraction_reduce(&ints(&[1, 0, 2])).unwrap(),
        q(3, 1)
    );
    assert!(continued_fraction_reduce(&ints(&[1, 0])).is_none());
    assert!(continued_fraction_reduce(&ints(&[2, 1, -1])).is_none());
}

/// `is_carmichael` factored its argument first: no answer in 20 s for a
/// product of two 40-digit primes.  Oracle: `2^(n−1) mod n ≠ 1` (Python).
#[test]
fn carmichael_test_does_not_factor_what_fermat_settles() {
    let n = big("2000000000000000000000000000000000000117")
        * big("3000000000000000000000000000000000000077");
    assert!(!is_carmichael(n));
    for n in [561u64, 1105, 1729, 9_746_347_772_161, 1_436_697_831_295_441] {
        assert!(is_carmichael(n), "{n}");
    }
    assert!(!is_carmichael(341)); // passes base 2
}

/// `multiplicity(2, 2^(10⁶))` took more than 20 s: one division of the
/// whole number per factor.
#[test]
fn multiplicity_of_a_large_power() {
    let n = Integer::from(1) << 1_000_000;
    let k = assert_fast!(
        Duration::from_secs(20),
        multiplicity(2, n),
        "multiplicity(2, 2^(10^6))"
    );
    assert_eq!(k, 1_000_000);
    for (p, k) in [(3i64, 1u32), (3, 2), (3, 7), (6, 40), (10, 33), (-2, 65)] {
        let n = Integer::from(p).pow(k) * 35u32 * if p == 10 { 7u32 } else { 1 };
        let mut m = n.clone();
        let mut count = 0;
        while (&m % p) == 0 {
            m /= p;
            count += 1;
        }
        assert_eq!(multiplicity(p, n), count, "{p}^{k}");
    }
}

/// `sum_of_four_squares` of a 300-digit number factored 75-digit numbers
/// on the way.  Oracle: the squares add up.
#[test]
fn four_squares_of_a_long_number() {
    for n in [Integer::from(10).pow(300) + 7u32, Integer::from(7) << 501] {
        let (a, b, c, d) = sum_of_four_squares(n.clone()).unwrap();
        assert_eq!(&a * &a + &b * &b + &c * &c + &d * &d, n);
        assert!(a <= b && b <= c && c <= d);
    }
}

/// `stirling2(2⁴⁰, 2⁴⁰ − 2)` was refused (row B-C14-03); the closed forms
/// are `C(n, 3) + 3·C(n, 4)` and `2·C(n, 3) + 3·C(n, 4)` (Graham, Knuth,
/// Patashnik, table 264).  The others: the triangle, built here.
#[test]
fn stirling_numbers_near_the_diagonal() {
    let n = Integer::from(1u64 << 40);
    let c = |k: u32| -> Integer {
        let num: Integer = (0..k).map(|i| &n - i).product();
        num / (1..=k).map(Integer::from).product::<Integer>()
    };
    assert_eq!(stirling2(n.clone(), &n - 2u32).unwrap(), c(3) + c(4) * 3u32);
    assert_eq!(
        stirling1(n.clone(), &n - 2u32).unwrap(),
        c(3) * 2u32 + c(4) * 3u32
    );

    let (mut s2, mut s1) = (vec![Integer::from(1)], vec![Integer::from(1)]);
    for i in 1..=60usize {
        let at = |row: &[Integer], j: usize| row.get(j).cloned().unwrap_or_default();
        s2 = (0..=i)
            .map(|j| {
                at(&s2, j) * j
                    + if j > 0 {
                        at(&s2, j - 1)
                    } else {
                        Integer::from(0)
                    }
            })
            .collect();
        s1 = (0..=i)
            .map(|j| {
                -(at(&s1, j) * (i - 1))
                    + if j > 0 {
                        at(&s1, j - 1)
                    } else {
                        Integer::from(0)
                    }
            })
            .collect();
        for k in 0..=i {
            assert_eq!(stirling2(i, k).unwrap(), s2[k], "S({i}, {k})");
            assert_eq!(stirling1(i, k).unwrap(), s1[k], "s({i}, {k})");
        }
    }
}

/// `convolution_cyclic([], [1], 3)` was `[]`; the sum over `i ≡ k (mod 3)`
/// of nothing is 0 for each of the three `k`.  Oracle: the definition (SymPy
/// 1.14 raises `ValueError` for an empty list).
#[test]
fn a_cyclic_convolution_with_an_empty_list_has_its_length() {
    let one = Rational::from(1);
    let zeros = vec![Rational::from(0); 3];
    assert_eq!(convolution_cyclic(&[], &[one], 3), zeros);
}

// ── State 2 ───────────────────────────────────────────────────────────────

/// `frobenius_number(&[5, 2⁶⁴ − 2, 2⁶⁴ − 1])` added residues in 64 bits: a
/// wrong number or `None` in a release build, a panic in a debug build.
/// Oracle: every number has the form `5i + (2⁶⁴ − 2)j + (2⁶⁴ − 1)k`; modulo 5
/// the two large ones are 4 and 0, so the residue 1 needs four of the first,
/// and the largest gap is `4·(2⁶⁴ − 2) − 5` (Python: shortest paths modulo
/// the smallest element, `agentS24AUDITNT/hunt.py: o_frob`).
#[test]
fn frobenius_number_of_elements_near_two_to_the_64() {
    let m = u64::MAX;
    assert_eq!(
        frobenius_number(&[5, m - 1, m]),
        Some(4 * i128::from(m - 1) - 5)
    );
    assert_eq!(
        frobenius_number(&[2194, m - 68, m - 77, 774]),
        Some(18_446_744_073_710_397_657)
    );
    assert_eq!(frobenius_number(&[6, 9, 20]), Some(43));
}

/// Two lists of 65,536 entries were multiplied term by term (over an hour).
/// Oracle: the direct sum for the short lists; for the long one `(1 + x + …
/// + x^(n−1))²`, whose coefficients are 1, 2, …, n, …, 2, 1.
#[test]
fn long_convolutions_are_exact() {
    let q = |n: i64, d: i64| Rational::new(Integer::from(n), Integer::from(d)).unwrap();
    let mut state = 24i64;
    let mut next = |range: i64| {
        state = (state * 1_103_515_245 + 12_345) % (1 << 31);
        (state >> 8) % range
    };
    for (n, m, size, denominators) in [
        (32, 32, 2, 1),
        (33, 40, 129, 1),
        (64, 50, 1 << 20, 1),
        (40, 90, 50, 12),
        (100, 33, 3, 97),
    ] {
        let mut list = |len: usize| -> Vec<Rational> {
            (0..len)
                .map(|_| q(next(2 * size + 1) - size, 1 + next(denominators)))
                .collect()
        };
        let (a, b) = (list(n), list(m));
        let mut direct = vec![q(0, 1); n + m - 1];
        for (i, x) in a.iter().enumerate() {
            for (j, y) in b.iter().enumerate() {
                direct[i + j] += x * y;
            }
        }
        assert_eq!(
            convolution(&a, &b),
            direct,
            "{n} by {m} entries up to {size}"
        );
        let sums = convolution_cyclic(&a, &b, 7);
        for (k, sum) in sums.iter().enumerate() {
            assert_eq!(*sum, direct.iter().skip(k).step_by(7).sum::<Rational>());
        }
    }
    // Negative entries borrow from the next slot, down to the last one.
    let minus = vec![q(-1, 1); 40];
    let expected: Vec<_> = (0..79i64).map(|k| q((k + 1).min(79 - k), 1)).collect();
    assert_eq!(convolution(&minus, &minus), expected);
    assert_eq!(convolution(&vec![q(0, 1); 40], &minus), vec![q(0, 1); 79]);

    let n = 65_536i64;
    let ones = vec![q(1, 1); n as usize];
    let c = assert_fast!(
        Duration::from_secs(60),
        convolution(&ones, &ones),
        "convolution, 65,536 entries"
    );
    assert_eq!(c.len(), 2 * n as usize - 1);
    assert!((0..2 * n - 1).all(|k| c[k as usize] == q((k + 1).min(2 * n - 1 - k), 1)));
}

/// `convolution_subset` computes over integers when the denominators are
/// moderate.  Oracle: the definition, `Σ_{s ⊆ k} a[s]·b[k ∖ s]`.
#[test]
fn subset_convolution_of_fractions() {
    let q = |n: i64, d: i64| Rational::new(Integer::from(n), Integer::from(d)).unwrap();
    let a: Vec<_> = (0..13i64).map(|i| q(i * i - 20, 1 + i % 5)).collect();
    let b: Vec<_> = (0..16i64).map(|i| q(7 - 3 * i, 2 + i % 3)).collect();
    let c = convolution_subset(&a, &b);
    assert_eq!(c.len(), 16);
    for (k, value) in c.iter().enumerate() {
        let sum: Rational = (0..a.len())
            .filter(|s| s & k == *s)
            .map(|s| &a[s] * &b[k ^ s])
            .sum();
        assert_eq!(*value, sum, "entry {k}");
    }
}

/// `convolution_ex` of two lists of 400 symbols took 3.6 s: every sum was
/// built again for each of its terms.  Oracle: numbers put in for the
/// symbols, the numeric convolution.
#[test]
fn symbolic_convolution_of_long_lists() {
    use symplex::prelude::*;
    let ctx = Context::new();
    let (a, b) = (ctx.symbols_indexed("a", 60), ctx.symbols_indexed("b", 50));
    let c = assert_fast!(
        Duration::from_secs(20),
        convolution_ex(&a, &b),
        "60 by 50 symbols"
    );
    assert_eq!(c.len(), 109);
    let q = |n: i64| Rational::from(n);
    let numbers = convolution(
        &(0..60).map(|i| q(i * i - 7)).collect::<Vec<_>>(),
        &(0..50).map(|j| q(3 - 2 * j)).collect::<Vec<_>>(),
    );
    for k in [0, 1, 30, 59, 108] {
        let mut value = c[k].clone();
        for (i, s) in a.iter().enumerate() {
            value = value.subs(s, &ctx.int((i * i) as i64 - 7));
        }
        for (j, s) in b.iter().enumerate() {
            value = value.subs(s, &ctx.int(3 - 2 * j as i64));
        }
        assert_eq!(value.to_string(), numbers[k].to_string(), "entry {k}");
    }
    let x = ctx.symbol("x");
    let c = convolution_ex(&[x.clone(), ctx.one()], &[-&x, ctx.one()]);
    assert_eq!(c, vec![-x.powi(2), ctx.zero(), ctx.one()]);
}

/// `primerange(0, 10⁸)` tested number by number (17 s) because it is wider
/// than one segment.  Oracle: `π(2·10⁷) = 1270607` (OEIS A000720), and the
/// primes on both sides of the seam at `10⁷` (SymPy `primerange`).
#[test]
fn primerange_beyond_one_segment() {
    let p = assert_fast!(
        Duration::from_secs(60),
        primerange(0, 20_000_000),
        "primerange(0, 2·10^7)"
    );
    assert_eq!(p.len(), 1_270_607);
    let seam = primerange(9_999_970, 10_000_110);
    let expected = ints(&[
        9_999_971, 9_999_973, 9_999_991, 10_000_019, 10_000_079, 10_000_103,
    ]);
    assert_eq!(seam, expected);
    let i = p.iter().position(|x| *x == expected[0]).unwrap();
    assert_eq!(p[i..i + 6], expected[..]);
}

/// Work that grew with the square of the length: `kronecker_symbol(3,
/// 2^(10⁶))` 39 s, `lcm_many` of 10,000 values over a minute, the
/// convergents of 10,000 terms 18 s.  Oracles: `(3/2) = −1`; the lcm is
/// divisible by every value and `lcm(1, …, 20) = 232792560`; the last
/// convergent is the value, and neighbours differ by `±1/(kₙ·kₙ₋₁)`.
#[test]
fn long_arguments_of_symbols_lcm_and_convergents() {
    let two = Integer::from(1) << 1_000_001;
    let k = assert_fast!(
        Duration::from_secs(20),
        kronecker_symbol(3, two),
        "(3 / 2^1000001)"
    );
    assert_eq!(k, -1);
    assert_eq!(kronecker_symbol(3, Integer::from(1) << 1_000_000), 1);
    assert_eq!(kronecker_symbol(6, Integer::from(1) << 9), 0);
    assert_eq!(kronecker_symbol(-5, -8), 1); // (−5/−1) = −1, (−5/2) = −1

    let v: Vec<Integer> = (0..4_000u32)
        .map(|i| (Integer::from(1) << 64) + i * 7)
        .collect();
    let l = assert_fast!(Duration::from_secs(20), lcm_many(&v), "lcm of 4,000 values");
    assert!(v.iter().all(|x| (&l % x) == 0));
    assert_eq!(
        ilcm(&(1..=20).collect::<Vec<i64>>()),
        Integer::from(232_792_560)
    );
    assert_eq!(ilcm(&[-4, 6]), Integer::from(12));
    assert_eq!(ilcm(&[-4, 0]), Integer::from(0));

    let terms: Vec<Integer> = (0..3_000).map(|i| Integer::from(1 + i % 4)).collect();
    let c = assert_fast!(
        Duration::from_secs(20),
        continued_fraction_convergents(&terms),
        "3,000 convergents"
    );
    assert_eq!(c.last(), continued_fraction_reduce(&terms).as_ref());
    let step = &c[2_999] - &c[2_998];
    assert_eq!(step.numer() * step.numer(), Integer::from(1));
    // A negative denominator is written with the sign above.
    let q = |n: i64, d: i64| Rational::new(Integer::from(n), Integer::from(d)).unwrap();
    assert_eq!(
        continued_fraction_convergents(&ints(&[1, -2])),
        vec![q(1, 1), q(1, 2)]
    );
}

/// `is_quad_residue(3, n)` had no answer in a minute for a hard `n` of 117
/// digits: it was factored although `(3/n) = −1` settles it.  Oracle: the
/// Jacobi symbol by reciprocity in Python (`agentS24AUDITNT/hunt2.py: jac`).
#[test]
fn quadratic_residue_refuted_without_the_factors() {
    let n = big(concat!(
        "100000000000000000000000000000000000000000000000151",
        "000000000000000000000000000000000000000000000000000000000000000057",
    ));
    assert_eq!(jacobi_symbol(3, n.clone()).unwrap(), -1);
    assert!(!is_quad_residue(3, n.clone()));
    assert!(!is_quad_residue(3, n * 8u32));
}
