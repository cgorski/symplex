//! Tests of block 24 (0.66.0), lane AUDIT-NT: number theory, combinatorics, diophantine equations, discrete transforms.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.65.0, release build.

use std::time::Duration;

use symplex::combinatorics::{stirling1, stirling2};
use symplex::diophantine::sum_of_four_squares;
use symplex::discrete::convolution_cyclic;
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
