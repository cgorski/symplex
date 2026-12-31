//! Property tests of the number types of `symplex::num` against the types they
//! are to replace: `Integer` against `num_bigint::BigInt`, `Rational` against
//! `num_rational::Ratio<BigInt>`, `Complex64` against
//! `num_complex::Complex64`, and `Decimal` against exact fractions and the
//! standard library's decimal-to-`f64` conversion (block 19, lane N1).
//!
//! Every operator and method must give the value the old type gives, in the
//! same representation (lowest terms, positive denominator), the same
//! order, the same `Display`, the same parse results (the rejected inputs
//! included) and the same `f64`, bit for bit.  The old types are the
//! oracle; the `f64` conversion is checked against the definition of
//! "nearest, ties to even" as well, with exact arithmetic.
//!
//! Values travel between the two worlds as two's-complement bytes
//! (`to_signed_bytes_le`), so the comparison does not rest on the printing
//! or the parsing it tests.
//!
//! The number of cases per property is `SYMPLEX_NUMBER_CASES` (default 300,
//! so that the suite stays quick; a campaign runs tens of thousands).

// The macros below write one body for `Copy` scalars and for `Integer`.
#![allow(clippy::clone_on_copy)]

use std::collections::HashSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::str::FromStr;

use num_bigint::{BigInt, Sign};
use num_integer::Integer as _;
use num_rational::Ratio;
use num_traits::{Euclid, Num, One, Signed, ToPrimitive, Zero};
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;
use symplex::num::{Complex64, Decimal, DivRem, Integer, Rational};

type Q = Ratio<BigInt>;

fn config() -> ProptestConfig {
    let cases = std::env::var("SYMPLEX_NUMBER_CASES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(300);
    ProptestConfig {
        cases,
        // The oracle is deterministic and a failure prints its input: no
        // regression file is written next to the source.
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

// ── Between the two worlds ──────────────────────────────────────────────

fn int(b: &BigInt) -> Integer {
    Integer::from_signed_bytes_le(&b.to_signed_bytes_le())
}

fn old_int(n: &Integer) -> BigInt {
    BigInt::from_signed_bytes_le(&n.to_signed_bytes_le())
}

fn rat(q: &Q) -> Rational {
    Rational::new(int(q.numer()), int(q.denom())).expect("non-zero denominator")
}

fn same_int(new: &Integer, old: &BigInt) -> Result<(), TestCaseError> {
    prop_assert_eq!(&old_int(new), old);
    prop_assert_eq!(new.to_string(), old.to_string());
    Ok(())
}

/// The same value in the same representation, which must be the reduced
/// one with a positive denominator.
fn same_rat(new: &Rational, old: &Q) -> Result<(), TestCaseError> {
    let (n, d) = (old_int(new.numer()), old_int(new.denom()));
    prop_assert!(d.is_positive(), "denominator {} not positive", d);
    prop_assert!(n.gcd(&d).is_one(), "{}/{} not in lowest terms", n, d);
    prop_assert_eq!(&n, old.numer(), "numerator of {}", old);
    prop_assert_eq!(&d, old.denom(), "denominator of {}", old);
    Ok(())
}

fn hash_of<T: Hash>(x: &T) -> u64 {
    let mut h = DefaultHasher::new();
    x.hash(&mut h);
    h.finish()
}

// ── Strategies ──────────────────────────────────────────────────────────

fn pow2(k: u32) -> BigInt {
    BigInt::one() << k
}

/// The values at which machine paths begin and end.
fn edge_ints() -> Vec<BigInt> {
    let mut v = vec![BigInt::zero()];
    for k in [
        0u32, 1, 2, 31, 32, 52, 53, 54, 62, 63, 64, 65, 126, 127, 128, 129,
    ] {
        for delta in [-1i32, 0, 1] {
            let x = pow2(k) + delta;
            v.push(-x.clone());
            v.push(x);
        }
    }
    v.extend([3, 5, 6, 7, 10, 12, 100, 1000].map(BigInt::from));
    v
}

fn from_bytes(max_len: usize) -> impl Strategy<Value = BigInt> {
    (
        any::<bool>(),
        proptest::collection::vec(any::<u8>(), 0..=max_len),
    )
        .prop_map(|(neg, bytes)| {
            let sign = if neg { Sign::Minus } else { Sign::Plus };
            BigInt::from_bytes_le(sign, &bytes)
        })
}

/// Integers of every size up to 4,096 bits; most are small, as the numbers
/// of a computer-algebra system are.
///
/// (The strategies are boxed: nested by value, the value tree of a pair of
/// rationals overflows the stack of a test thread in a debug build.)
fn arb_bigint() -> BoxedStrategy<BigInt> {
    prop_oneof![
        4 => (-1000i64..=1000).prop_map(BigInt::from),
        3 => proptest::sample::select(edge_ints()),
        4 => any::<i64>().prop_map(BigInt::from),
        2 => any::<i128>().prop_map(BigInt::from),
        4 => from_bytes(40),
        2 => from_bytes(256),
        1 => from_bytes(512),
    ]
    .boxed()
}

fn arb_nonzero() -> BoxedStrategy<BigInt> {
    arb_bigint()
        .prop_map(|n| if n.is_zero() { BigInt::one() } else { n })
        .boxed()
}

fn arb_ratio() -> BoxedStrategy<Q> {
    prop_oneof![
        6 => (arb_bigint(), arb_nonzero()).prop_map(|(n, d)| Ratio::new(n, d)),
        3 => (-60i64..=60, 1i64..=60).prop_map(|(n, d)| Ratio::new(BigInt::from(n), BigInt::from(d))),
        2 => arb_bigint().prop_map(Ratio::from_integer),
        // Dyadic: the denominators of floats.
        1 => (arb_bigint(), 0u32..200).prop_map(|(n, k)| Ratio::new(n, pow2(k))),
    ]
    .boxed()
}

/// Two rationals, related in the ways the arithmetic distinguishes: any
/// two, the same denominator, denominators with a common factor, the same
/// value, opposite values, reciprocals, and values so close that their
/// leading bits agree (the comparison then needs the full products).
fn arb_ratio_pair() -> BoxedStrategy<(Q, Q)> {
    prop_oneof![
        6 => (arb_ratio(), arb_ratio()),
        2 => (arb_bigint(), arb_bigint(), arb_nonzero())
            .prop_map(|(a, b, d)| (Ratio::new(a, d.clone()), Ratio::new(b, d))),
        3 => (arb_bigint(), arb_bigint(), arb_nonzero(), arb_nonzero(), arb_nonzero())
            .prop_map(|(a, b, g, x, y)| (Ratio::new(a, &g * x), Ratio::new(b, g * y))),
        1 => arb_ratio().prop_map(|a| (a.clone(), a)),
        1 => arb_ratio().prop_map(|a| (a.clone(), -a)),
        1 => arb_ratio().prop_map(|a| {
            let b = if a.is_zero() { a.clone() } else { a.recip() };
            (a, b)
        }),
        // a and a + 1/h, a and a·(1 + 1/h): h is often long.
        2 => (arb_ratio(), arb_nonzero(), any::<bool>()).prop_map(|(a, h, relative)| {
            let step = Ratio::new(BigInt::one(), h);
            let b = if relative { &a + &a * &step } else { &a + &step };
            (a, b)
        }),
    ]
    .boxed()
}

/// Finite doubles with weight on the ends of the range: subnormals, the
/// smallest and largest exponents, powers of two and their predecessors.
fn arb_finite_f64() -> impl Strategy<Value = f64> {
    let fraction = 0u64..(1 << 52);
    prop_oneof![
        4 => any::<u64>().prop_map(f64::from_bits),
        2 => (any::<bool>(), fraction.clone())
            .prop_map(|(neg, m)| f64::from_bits(u64::from(neg) << 63 | m)),
        1 => (any::<bool>(), 0u64..16).prop_map(|(neg, m)| f64::from_bits(u64::from(neg) << 63 | m)),
        2 => (any::<bool>(), prop_oneof![1u64..4, 2043u64..2047], fraction.clone())
            .prop_map(|(neg, e, m)| f64::from_bits(u64::from(neg) << 63 | e << 52 | m)),
        2 => (any::<bool>(), 0u64..2047, prop_oneof![Just(0u64), Just(1u64), Just((1u64 << 52) - 1), Just((1u64 << 52) - 2)])
            .prop_map(|(neg, e, m)| f64::from_bits(u64::from(neg) << 63 | e << 52 | m)),
        1 => any::<i32>().prop_map(f64::from),
    ]
    .prop_filter("finite", |x| x.is_finite())
}

/// The exact value of a finite double, by the old type.
fn exact(x: f64) -> Q {
    Ratio::from_float(x).expect("finite")
}

/// `r` is the double nearest to `q`, ties to even; `±∞` only from the
/// rounding boundary `2¹⁰²⁴ − 2⁹⁷⁰` on; a zero has the sign of `q`.
fn assert_nearest(q: &Q, r: f64) -> Result<(), TestCaseError> {
    prop_assert!(!r.is_nan());
    if r.is_infinite() {
        let boundary = Ratio::from_integer(pow2(1024) - pow2(970));
        prop_assert!(q.abs() >= boundary, "{} is not beyond the range", q);
        prop_assert_eq!(r.is_sign_negative(), q.is_negative());
        return Ok(());
    }
    if r == 0.0 {
        prop_assert_eq!(
            r.is_sign_negative(),
            q.is_negative(),
            "sign of the zero for {}",
            q
        );
    }
    let err = (q - exact(r)).abs();
    for neighbour in [r.next_up(), r.next_down()] {
        let other = if neighbour.is_finite() {
            (q - exact(neighbour)).abs()
        } else {
            // Beyond the largest double the next step of the grid is 2¹⁰²⁴.
            (q.abs() - Ratio::from_integer(pow2(1024))).abs()
        };
        prop_assert!(err <= other, "{:e} is not nearest to {}", r, q);
        if err == other {
            prop_assert_eq!(r.to_bits() & 1, 0, "tie for {} not to even: {:e}", q, r);
        }
    }
    Ok(())
}

/// Old and new conversion agree bit for bit, and the result is the nearest
/// double.
fn check_to_f64(q: &Q) -> Result<(), TestCaseError> {
    let new = rat(q).to_f64();
    let old = q
        .to_f64()
        .expect("the old conversion answers for a non-zero denominator");
    prop_assert_eq!(
        new.to_bits(),
        old.to_bits(),
        "to_f64({}): new {:e}, old {:e}",
        q,
        new,
        old
    );
    assert_nearest(q, new)
}

fn eq_int(new: &Integer, old: &BigInt) -> Result<(), TestCaseError> {
    prop_assert_eq!(&old_int(new), old);
    Ok(())
}

/// A scalar as the old integer type.
trait Scalar: Clone {
    fn old(&self) -> BigInt;
}
macro_rules! scalar_primitives {
    ($($t:ty),+) => {$(
        impl Scalar for $t {
            fn old(&self) -> BigInt {
                BigInt::from(*self)
            }
        }
    )+};
}
scalar_primitives!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);
impl Scalar for Integer {
    fn old(&self) -> BigInt {
        old_int(self)
    }
}

/// The ten forms of one operator between a number `x` (`old_x` in the old
/// type) and a scalar `k` (`old_k`), on either side, by value and by
/// reference; a division by zero is left out.
macro_rules! check_scalar_op {
    ($same:ident, $x:expr, $old_x:expr, $k:expr, $old_k:expr, $op:tt, $assign:tt, divides: $divides:expr) => {{
        let (x, old_x, k, old_k) = ($x, $old_x, $k, $old_k);
        if !($divides && old_k.is_zero()) {
            let expect = old_x $op old_k;
            $same(&(x $op k), &expect)?;
            $same(&(x $op k.clone()), &expect)?;
            $same(&(x.clone() $op k), &expect)?;
            $same(&(x.clone() $op k.clone()), &expect)?;
            let mut y = x.clone();
            y $assign k;
            $same(&y, &expect)?;
            let mut y = x.clone();
            y $assign k.clone();
            $same(&y, &expect)?;
        }
        if !($divides && old_x.is_zero()) {
            let expect = old_k $op old_x;
            $same(&(k $op x), &expect)?;
            $same(&(k $op x.clone()), &expect)?;
            $same(&(k.clone() $op x), &expect)?;
            $same(&(k.clone() $op x.clone()), &expect)?;
        }
    }};
}

/// `raw as t` for the `which`-th primitive integer type `t`, bound to `$k`
/// in `$body`.
macro_rules! with_primitive {
    ($which:expr, $raw:expr, |$k:ident| $body:expr) => {{
        let raw: u128 = $raw;
        match $which % 12 {
            0 => {
                let $k = &(raw as i8);
                $body
            }
            1 => {
                let $k = &(raw as i16);
                $body
            }
            2 => {
                let $k = &(raw as i32);
                $body
            }
            3 => {
                let $k = &(raw as i64);
                $body
            }
            4 => {
                let $k = &(raw as i128);
                $body
            }
            5 => {
                let $k = &(raw as isize);
                $body
            }
            6 => {
                let $k = &(raw as u8);
                $body
            }
            7 => {
                let $k = &(raw as u16);
                $body
            }
            8 => {
                let $k = &(raw as u32);
                $body
            }
            9 => {
                let $k = &(raw as u64);
                $body
            }
            10 => {
                let $k = &raw;
                $body
            }
            _ => {
                let $k = &(raw as usize);
                $body
            }
        }
    }};
}

/// Bits that become a value of any primitive type: small ones, all ones (`-1`
/// or the maximum), the sign bits (the minimum), and any.
fn arb_raw() -> BoxedStrategy<u128> {
    prop_oneof![
        3 => 0u128..=12,
        1 => (0u128..=12).prop_map(|k| k.wrapping_neg()),
        1 => proptest::sample::select(vec![7u32, 15, 31, 63, 127]).prop_map(|b| 1u128 << b),
        1 => proptest::sample::select(vec![7u32, 15, 31, 63, 127]).prop_map(|b| (1u128 << b) - 1),
        3 => any::<u128>(),
    ]
    .boxed()
}

/// Every form of one binary operator of `Rational` against the old type's.
macro_rules! check_rational_op {
    ($qa:expr, $qb:expr, $op:tt, $assign:tt) => {{
        let (qa, qb): (&Q, &Q) = ($qa, $qb);
        let (ra, rb) = (rat(qa), rat(qb));
        let expect: Q = qa $op qb;
        same_rat(&(&ra $op &rb), &expect)?;
        same_rat(&(&ra $op rb.clone()), &expect)?;
        same_rat(&(ra.clone() $op &rb), &expect)?;
        same_rat(&(ra.clone() $op rb.clone()), &expect)?;
        let mut x = ra.clone();
        x $assign &rb;
        same_rat(&x, &expect)?;
        let mut x = ra.clone();
        x $assign rb.clone();
        same_rat(&x, &expect)?;
        // The operands are untouched and still in their normal form.
        same_rat(&ra, qa)?;
        same_rat(&rb, qb)?;
    }};
}

/// Every form of one binary operator of `Integer` against the old type's.
macro_rules! check_integer_op {
    ($a:expr, $b:expr, $op:tt, $assign:tt) => {{
        let (a, b): (&BigInt, &BigInt) = ($a, $b);
        let (ia, ib) = (int(a), int(b));
        let expect: BigInt = a $op b;
        same_int(&(&ia $op &ib), &expect)?;
        same_int(&(&ia $op ib.clone()), &expect)?;
        same_int(&(ia.clone() $op &ib), &expect)?;
        same_int(&(ia.clone() $op ib.clone()), &expect)?;
        let mut x = ia.clone();
        x $assign &ib;
        same_int(&x, &expect)?;
        let mut x = ia.clone();
        x $assign ib.clone();
        same_int(&x, &expect)?;
    }};
}

// ═══════════════════════════════════════════════════════════════════════════
// Integer against BigInt
// ═══════════════════════════════════════════════════════════════════════════

proptest! {
    #![proptest_config(config())]

    /// Bytes round-trip, and every integer format prints what `BigInt`
    /// prints: `Display`, `Debug`, hex, octal, binary, with flags and
    /// padding, and every radix.
    #[test]
    fn integer_prints_as_bigint(a in arb_bigint(), radix in 2u32..=36) {
        let i = int(&a);
        prop_assert_eq!(&old_int(&i), &a);
        prop_assert_eq!(format!("{i}"), format!("{a}"));
        prop_assert_eq!(format!("{i:?}"), format!("{a:?}"));
        prop_assert_eq!(format!("{i:x}"), format!("{a:x}"));
        prop_assert_eq!(format!("{i:X}"), format!("{a:X}"));
        prop_assert_eq!(format!("{i:o}"), format!("{a:o}"));
        prop_assert_eq!(format!("{i:b}"), format!("{a:b}"));
        prop_assert_eq!(format!("{i:#x}"), format!("{a:#x}"));
        prop_assert_eq!(format!("{i:#b}"), format!("{a:#b}"));
        prop_assert_eq!(format!("{i:>44}"), format!("{a:>44}"));
        prop_assert_eq!(format!("{i:<44}|"), format!("{a:<44}|"));
        prop_assert_eq!(format!("{i:^44}|"), format!("{a:^44}|"));
        prop_assert_eq!(format!("{i:+}"), format!("{a:+}"));
        prop_assert_eq!(format!("{i:044}"), format!("{a:044}"));
        prop_assert_eq!(format!("{i:+#044x}"), format!("{a:+#044x}"));
        prop_assert_eq!(i.to_string_radix(radix), a.to_str_radix(radix));
    }

    /// `+ − ·` in the four ownership combinations and the assign forms.
    #[test]
    fn integer_add_sub_mul(a in arb_bigint(), b in arb_bigint()) {
        check_integer_op!(&a, &b, +, +=);
        check_integer_op!(&a, &b, -, -=);
        check_integer_op!(&a, &b, *, *=);
    }

    /// `/` and `%` (toward zero), `div_floor` and `mod_floor` (toward −∞),
    /// `is_multiple_of`.
    #[test]
    fn integer_division(a in arb_bigint(), b in arb_nonzero()) {
        check_integer_op!(&a, &b, /, /=);
        check_integer_op!(&a, &b, %, %=);
        let (ia, ib) = (int(&a), int(&b));
        same_int(&ia.div_floor(&ib), &a.div_floor(&b))?;
        same_int(&ia.mod_floor(&ib), &a.mod_floor(&b))?;
        prop_assert_eq!(ia.is_multiple_of(&ib), a.is_multiple_of(&b));
        prop_assert_eq!(ia.is_multiple_of(&Integer::zero()), a.is_zero());
        // A multiple by construction.
        prop_assert!((&ia * &ib).is_multiple_of(&ib));
    }

    /// Every primitive integer type on either side of every operator, by
    /// value and by reference, and in the assigning forms.
    #[test]
    fn integer_with_a_primitive(a in arb_bigint(), raw in arb_raw(), which in 0usize..12) {
        let i = &int(&a);
        with_primitive!(which, raw, |k| {
            let old_k = &k.old();
            check_scalar_op!(eq_int, i, &a, k, old_k, +, +=, divides: false);
            check_scalar_op!(eq_int, i, &a, k, old_k, -, -=, divides: false);
            check_scalar_op!(eq_int, i, &a, k, old_k, *, *=, divides: false);
            check_scalar_op!(eq_int, i, &a, k, old_k, /, /=, divides: true);
            check_scalar_op!(eq_int, i, &a, k, old_k, %, %=, divides: true);
        })
    }

    /// `<<`, `>>` and their assigning forms by a distance of each primitive
    /// type (`>>` of a negative number rounds toward `-∞`, as `BigInt`'s).
    #[test]
    fn integer_shifts(a in arb_bigint(), raw in 0u128..=127, which in 0usize..12) {
        let i = &int(&a);
        with_primitive!(which, raw, |k| {
            let (left, right) = (&a << *k, &a >> *k);
            same_int(&(i << *k), &left)?;
            same_int(&(i.clone() << *k), &left)?;
            same_int(&(i >> *k), &right)?;
            same_int(&(i.clone() >> *k), &right)?;
            let mut y = i.clone();
            y <<= *k;
            same_int(&y, &left)?;
            let mut y = i.clone();
            y >>= *k;
            same_int(&y, &right)?;
        })
    }

    /// Roots, trailing zeros and powers of two against `BigInt`; `None`
    /// where `BigInt` panics (no real root).
    #[test]
    fn integer_roots_and_powers_of_two(a in arb_bigint(), n in 0u32..=9, k in 0u32..300) {
        let i = int(&a);
        prop_assert_eq!(i.sqrt().map(|r| old_int(&r)), (!a.is_negative()).then(|| a.sqrt()));
        let real = n != 0 && (n % 2 == 1 || !a.is_negative());
        prop_assert_eq!(i.nth_root(n).map(|r| old_int(&r)), real.then(|| a.nth_root(n)));
        prop_assert_eq!(i.trailing_zeros(), a.trailing_zeros());
        let is_power = a.is_positive() && a == pow2(u32::try_from(a.bits() - 1).unwrap());
        prop_assert_eq!(i.is_power_of_two(), is_power);
        prop_assert!(int(&pow2(k)).is_power_of_two());
        prop_assert!(!int(&-pow2(k)).is_power_of_two());
    }

    /// `==` and the order with a primitive, with an `Integer` and with a
    /// `Rational`, on either side, are those of the values in the old type.
    #[test]
    fn comparison_across_types(
        a in arb_bigint(), q in arb_ratio(), raw in arb_raw(), which in 0usize..12, near in -1i8..=1,
    ) {
        with_primitive!(which, raw, |k| {
            let old_k = k.old();
            // The scalar itself and its neighbours, or equality is never seen.
            for n in [a.clone(), &old_k + near] {
                let (i, order) = (int(&n), n.cmp(&old_k));
                prop_assert_eq!(i == *k, order.is_eq());
                prop_assert_eq!(*k == i, order.is_eq());
                prop_assert_eq!(i.partial_cmp(k), Some(order));
                prop_assert_eq!(k.partial_cmp(&i), Some(order.reverse()));
            }
            for r in [q.clone(), Ratio::from_integer(&old_k + near), &q + &old_k] {
                let (x, order) = (rat(&r), r.cmp(&Ratio::from_integer(old_k.clone())));
                prop_assert_eq!(x == *k, order.is_eq());
                prop_assert_eq!(*k == x, order.is_eq());
                prop_assert_eq!(x.partial_cmp(k), Some(order));
                prop_assert_eq!(k.partial_cmp(&x), Some(order.reverse()));
            }
        });
        for r in [q.clone(), Ratio::from_integer(a.clone()), Ratio::from_integer(&a + near)] {
            let (x, i, order) = (rat(&r), int(&a), r.cmp(&Ratio::from_integer(a.clone())));
            prop_assert_eq!(x == i, order.is_eq());
            prop_assert_eq!(i == x, order.is_eq());
            prop_assert_eq!(x.partial_cmp(&i), Some(order));
            prop_assert_eq!(i.partial_cmp(&x), Some(order.reverse()));
        }
    }

    /// The three divisions with remainder, one by one and together, against
    /// `BigInt`'s; each satisfies `a = q·b + r`.  `None` for a zero divisor.
    #[test]
    fn integer_checked_and_euclidean_division(a in arb_bigint(), b in arb_nonzero()) {
        let (ia, ib) = (int(&a), int(&b));
        let same = |d: DivRem<Integer>, q: &BigInt, r: &BigInt| {
            eq_int(&d.quotient, q)?;
            eq_int(&d.remainder, r)?;
            eq_int(&(d.quotient * &ib + d.remainder), &a)
        };
        let (q, r) = a.div_rem(&b);
        same(ia.checked_div_rem(&ib).unwrap(), &q, &r)?;
        eq_int(&ia.checked_div(&ib).unwrap(), &q)?;
        eq_int(&ia.checked_rem(&ib).unwrap(), &r)?;
        let (q, r) = a.div_mod_floor(&b);
        same(ia.checked_div_mod_floor(&ib).unwrap(), &q, &r)?;
        let (q, r) = (Euclid::div_euclid(&a, &b), Euclid::rem_euclid(&a, &b));
        prop_assert!(!r.is_negative() && r < b.abs());
        same(ia.checked_div_rem_euclid(&ib).unwrap(), &q, &r)?;
        eq_int(&ia.div_euclid(&ib), &q)?;
        eq_int(&ia.rem_euclid(&ib), &r)?;
        let zero = Integer::zero();
        prop_assert_eq!(ia.checked_div(&zero), None);
        prop_assert_eq!(ia.checked_rem(&zero), None);
        prop_assert_eq!(ia.checked_div_rem(&zero), None);
        prop_assert_eq!(ia.checked_div_mod_floor(&zero), None);
        prop_assert_eq!(ia.checked_div_rem_euclid(&zero), None);
    }

    /// Within its range `i128` gives the same results: the oracle is the
    /// primitive type itself.
    #[test]
    fn integer_agrees_with_i128(a in any::<i64>(), b in any::<i64>(), small in -9i64..=9, e in 0u32..=2) {
        for b in [b, small] {
            let (x, y) = (Integer::from(a), Integer::from(b));
            let (p, q) = (i128::from(a), i128::from(b));
            let is = |n: Integer, k: i128| n.to_i128() == Some(k) && n == k;
            prop_assert!(is(&x + &y, p + q) && is(&x - &y, p - q) && is(&x * &y, p * q));
            prop_assert!(is(x.abs(), p.abs()) && is(x.signum(), p.signum()) && is(x.pow(e), p.pow(e)));
            prop_assert_eq!(x.cmp(&y), p.cmp(&q));
            if b != 0 {
                prop_assert!(is(&x / &y, p / q) && is(&x % &y, p % q));
                prop_assert!(is(x.div_euclid(&y), p.div_euclid(q)) && is(x.rem_euclid(&y), p.rem_euclid(q)));
            }
        }
    }

    /// The serde form is the decimal string, and it reads back.
    #[test]
    fn integer_serde_is_the_string(a in arb_bigint()) {
        let i = int(&a);
        let json = serde_json::to_string(&i).unwrap();
        prop_assert_eq!(&json, &format!("\"{a}\""));
        prop_assert_eq!(serde_json::from_str::<Integer>(&json).unwrap(), i);
    }

    /// The order and equality are `BigInt`'s, and the hash is `BigInt`'s
    /// hash value (a hash map keyed by integers iterates as before).
    #[test]
    fn integer_order_and_hash(a in arb_bigint(), b in arb_bigint()) {
        let (ia, ib) = (int(&a), int(&b));
        prop_assert_eq!(ia.cmp(&ib), a.cmp(&b));
        prop_assert_eq!(ia.partial_cmp(&ib), a.partial_cmp(&b));
        prop_assert_eq!(ia == ib, a == b);
        prop_assert_eq!(ia < ib, a < b);
        prop_assert_eq!(ia >= ib, a >= b);
        prop_assert_eq!(hash_of(&ia), hash_of(&a));
        prop_assert_eq!(hash_of(&ib), hash_of(&b));
        same_int(&ia.clone().max(ib.clone()), &a.clone().max(b.clone()))?;
        prop_assert_eq!(Integer::default(), Integer::zero());
    }

    /// Negation, absolute value, sign, size, parity, gcd, lcm, the extended
    /// gcd, powers.
    #[test]
    fn integer_methods(a in arb_bigint(), b in arb_bigint(), e in 0u32..=6) {
        let (ia, ib) = (int(&a), int(&b));
        same_int(&-&ia, &-&a)?;
        same_int(&-ia.clone(), &-&a)?;
        same_int(&ia.abs(), &a.abs())?;
        same_int(&ia.signum(), &a.signum())?;
        prop_assert_eq!(ia.bits(), a.bits());
        prop_assert_eq!(ia.is_zero(), a.is_zero());
        prop_assert_eq!(ia.is_one(), a.is_one());
        prop_assert_eq!(ia.is_positive(), a.is_positive());
        prop_assert_eq!(ia.is_negative(), a.is_negative());
        prop_assert_eq!(ia.is_even(), a.is_even());
        prop_assert_eq!(ia.is_odd(), a.is_odd());
        same_int(&ia.gcd(&ib), &a.gcd(&b))?;
        same_int(&ia.lcm(&ib), &a.lcm(&b))?;
        let (new, old) = (ia.extended_gcd(&ib), a.extended_gcd(&b));
        same_int(&new.gcd, &old.gcd)?;
        same_int(&new.x, &old.x)?;
        same_int(&new.y, &old.y)?;
        same_int(&(&new.x * &ia + &new.y * &ib), &old.gcd)?;
        same_int(&ia.pow(e), &num_traits::Pow::pow(&a, e))?;
    }

    /// Conversions to the primitive types and to `f64`: the same answers,
    /// and a refusal exactly where the value does not fit.
    #[test]
    fn integer_to_primitives(a in arb_bigint()) {
        let i = int(&a);
        prop_assert_eq!(i.to_i64(), a.to_i64());
        prop_assert_eq!(i.to_u64(), a.to_u64());
        prop_assert_eq!(i.to_i128(), a.to_i128());
        prop_assert_eq!(i.to_usize(), a.to_usize());
        prop_assert_eq!(i8::try_from(&i).ok(), a.to_i8());
        prop_assert_eq!(i16::try_from(&i).ok(), a.to_i16());
        prop_assert_eq!(isize::try_from(&i).ok(), a.to_isize());
        prop_assert_eq!(u8::try_from(&i).ok(), a.to_u8());
        prop_assert_eq!(u16::try_from(&i).ok(), a.to_u16());
        prop_assert_eq!(i32::try_from(&i).ok(), a.to_i32());
        prop_assert_eq!(i64::try_from(&i).ok(), a.to_i64());
        prop_assert_eq!(i128::try_from(&i).ok(), a.to_i128());
        prop_assert_eq!(u32::try_from(&i).ok(), a.to_u32());
        prop_assert_eq!(u64::try_from(&i).ok(), a.to_u64());
        prop_assert_eq!(u128::try_from(&i).ok(), a.to_u128());
        prop_assert_eq!(usize::try_from(&i).ok(), a.to_usize());
        prop_assert_eq!(i64::try_from(i.clone()).ok(), a.to_i64());
        prop_assert_eq!(u128::try_from(i.clone()).ok(), a.to_u128());
        let old = a.to_f64().expect("BigInt::to_f64 always answers");
        prop_assert_eq!(i.to_f64().to_bits(), old.to_bits());
        assert_nearest(&Ratio::from_integer(a.clone()), i.to_f64())?;
    }

    /// `From` for every primitive integer type.
    #[test]
    fn integer_from_primitives(
        a in any::<i64>(), b in any::<u64>(), c in any::<i128>(), d in any::<u128>(),
        e in any::<i32>(), f in any::<u32>(), g in any::<i8>(), h in any::<u16>(),
    ) {
        same_int(&Integer::from(a), &BigInt::from(a))?;
        same_int(&Integer::from(b), &BigInt::from(b))?;
        same_int(&Integer::from(c), &BigInt::from(c))?;
        same_int(&Integer::from(d), &BigInt::from(d))?;
        same_int(&Integer::from(e), &BigInt::from(e))?;
        same_int(&Integer::from(f), &BigInt::from(f))?;
        same_int(&Integer::from(g), &BigInt::from(g))?;
        same_int(&Integer::from(h), &BigInt::from(h))?;
        same_int(&Integer::from(a as isize), &BigInt::from(a as isize))?;
        same_int(&Integer::from(b as usize), &BigInt::from(b as usize))?;
        same_int(&Integer::from(g as i16), &BigInt::from(g as i16))?;
        same_int(&Integer::from(h as u8), &BigInt::from(h as u8))?;
    }

    /// Parsing accepts and rejects what `BigInt` does, in base ten and in
    /// every radix; printed numbers parse back.
    #[test]
    fn integer_parses_as_bigint(
        s in "[-+]{0,2}[0-9a-zA-Z_ ]{0,12}",
        digits in "[-+]?[0-9_]{1,30}",
        a in arb_bigint(),
        radix in 2u32..=36,
    ) {
        for s in [s.as_str(), digits.as_str()] {
            let (new, old) = (Integer::from_str(s), BigInt::from_str(s));
            prop_assert_eq!(new.is_ok(), old.is_ok(), "decimal {:?}", s);
            if let (Ok(new), Ok(old)) = (&new, &old) {
                same_int(new, old)?;
            }
            let (new, old) = (Integer::from_str_radix(s, radix), BigInt::from_str_radix(s, radix));
            prop_assert_eq!(new.is_ok(), old.is_ok(), "radix {} {:?}", radix, s);
            if let (Ok(new), Ok(old)) = (&new, &old) {
                same_int(new, old)?;
            }
        }
        same_int(&a.to_string().parse::<Integer>().unwrap(), &a)?;
        same_int(&Integer::from_str_radix(&a.to_str_radix(radix), radix).unwrap(), &a)?;
        // The old type panics on these radices; the new one refuses.
        for bad in [0u32, 1, 37, 255] {
            prop_assert!(Integer::from_str_radix(&digits, bad).is_err());
        }
    }

    /// `Sum` and `Product` over owned and borrowed items.
    #[test]
    fn integer_sum_and_product(xs in proptest::collection::vec(arb_bigint(), 0..6)) {
        let new: Vec<Integer> = xs.iter().map(int).collect();
        same_int(&new.iter().sum::<Integer>(), &xs.iter().sum::<BigInt>())?;
        same_int(&new.iter().cloned().sum::<Integer>(), &xs.iter().sum::<BigInt>())?;
        same_int(&new.iter().product::<Integer>(), &xs.iter().product::<BigInt>())?;
        same_int(&new.into_iter().product::<Integer>(), &xs.iter().product::<BigInt>())?;
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Rational against Ratio<BigInt>
// ═══════════════════════════════════════════════════════════════════════════

proptest! {
    #![proptest_config(config())]

    /// `Rational::new` gives the representation of `Ratio::new` — lowest
    /// terms, the sign in the numerator, `0/1` for zero — and refuses a
    /// zero denominator, where `Ratio::new` panics.
    #[test]
    fn rational_new_normalises_as_ratio_new(n in arb_bigint(), d in arb_nonzero(), k in arb_nonzero()) {
        let old = Ratio::new(n.clone(), d.clone());
        same_rat(&Rational::new(int(&n), int(&d)).unwrap(), &old)?;
        // A common factor changes nothing.
        same_rat(&Rational::new(int(&(&n * &k)), int(&(&d * &k))).unwrap(), &old)?;
        prop_assert!(Rational::new(int(&n), Integer::zero()).is_err());
        same_rat(&Rational::from(int(&n)), &Ratio::from_integer(n.clone()))?;
        if let (Some(n), Some(d)) = (n.to_i64(), d.to_i64()) {
            same_rat(&Rational::new(n, d).unwrap(), &old)?;
        }
    }

    /// `a + b` in every form.
    #[test]
    fn rational_add((a, b) in arb_ratio_pair()) {
        check_rational_op!(&a, &b, +, +=);
    }

    /// `a − b` in every form.
    #[test]
    fn rational_sub((a, b) in arb_ratio_pair()) {
        check_rational_op!(&a, &b, -, -=);
    }

    /// `a · b` in every form.
    #[test]
    fn rational_mul((a, b) in arb_ratio_pair()) {
        check_rational_op!(&a, &b, *, *=);
    }

    /// `a / b` in every form, for `b ≠ 0`.
    #[test]
    fn rational_div((a, b) in arb_ratio_pair()) {
        prop_assume!(!b.is_zero());
        check_rational_op!(&a, &b, /, /=);
    }

    /// Every primitive integer type, and `Integer`, on either side of every
    /// operator, by value and by reference, and in the assigning forms.
    #[test]
    fn rational_with_an_integer(a in arb_ratio(), raw in arb_raw(), n in arb_bigint(), which in 0usize..13) {
        let r = &rat(&a);
        macro_rules! check {
            ($k:expr) => {{
                let k = $k;
                let old_k = &Ratio::from_integer(k.old());
                check_scalar_op!(same_rat, r, &a, k, old_k, +, +=, divides: false);
                check_scalar_op!(same_rat, r, &a, k, old_k, -, -=, divides: false);
                check_scalar_op!(same_rat, r, &a, k, old_k, *, *=, divides: false);
                check_scalar_op!(same_rat, r, &a, k, old_k, /, /=, divides: true);
            }};
        }
        if which == 12 {
            check!(&int(&n));
        } else {
            with_primitive!(which, raw, |k| check!(k))
        }
    }

    /// `checked_div` is `/`, and `None` for a zero divisor; `into_parts` gives
    /// the two parts.
    #[test]
    fn rational_checked_div_and_parts((a, b) in arb_ratio_pair()) {
        let (ra, rb) = (rat(&a), rat(&b));
        match ra.checked_div(&rb) {
            Some(q) => same_rat(&q, &(&a / &b))?,
            None => prop_assert!(b.is_zero()),
        }
        let parts = ra.into_parts();
        same_int(&parts.numer, a.numer())?;
        same_int(&parts.denom, a.denom())?;
    }

    /// The closest fraction with a bounded denominator is the one the old
    /// function finds, and for a small bound the one a search through all
    /// denominators finds.
    #[test]
    fn rational_best_approximation(
        a in prop_oneof![arb_ratio(), arb_finite_f64().prop_map(exact)],
        max in prop_oneof![1u64..40, 1u64..1_000_000, any::<u64>().prop_map(|m| m.max(1))],
        x in any::<f64>(),
    ) {
        let r = rat(&a);
        let best = r.best_approximation(&Integer::from(max));
        prop_assert_eq!(&best, &symplex::numeric::best_rational_approx(&rat(&a), &Integer::from(max)));
        if max < 40 {
            let error = |q: &Q| (q - &a).abs();
            let found = (1..=max)
                .flat_map(|d| {
                    let n = (&a * BigInt::from(d)).floor().to_integer();
                    [Ratio::new(n.clone(), d.into()), Ratio::new(n + 1, d.into())]
                })
                .map(|q| error(&q))
                .min()
                .expect("max >= 1");
            let old_best = Ratio::new(old_int(best.numer()), old_int(best.denom()));
            prop_assert_eq!(error(&old_best), found);
        }
        // A bound below 1 is read as 1.
        for low in [0, -1] {
            prop_assert_eq!(r.best_approximation(&Integer::from(low)), r.best_approximation(&Integer::one()));
        }
        match (Rational::from_f64_approx(x, max), symplex::numeric::f64_to_ratio_approx(x, max)) {
            (Some(new), Some(old)) => prop_assert_eq!(new, old),
            (new, old) => prop_assert!(new.is_none() && old.is_none()),
        }
    }

    /// The serde form is the printed string, and it reads back.
    #[test]
    fn rational_serde_is_the_string(a in arb_ratio()) {
        let r = rat(&a);
        let json = serde_json::to_string(&r).unwrap();
        prop_assert_eq!(&json, &format!("\"{a}\""));
        prop_assert_eq!(serde_json::from_str::<Rational>(&json).unwrap(), r);
    }

    /// Negation, absolute value, sign and the predicates.
    #[test]
    fn rational_sign_and_predicates(a in arb_ratio()) {
        let r = rat(&a);
        same_rat(&-&r, &-&a)?;
        same_rat(&-r.clone(), &-&a)?;
        same_rat(&r.abs(), &a.abs())?;
        same_rat(&r.signum(), &a.signum())?;
        prop_assert_eq!(r.is_zero(), a.is_zero());
        prop_assert_eq!(r.is_one(), a.is_one());
        prop_assert_eq!(r.is_integer(), a.is_integer());
        prop_assert_eq!(r.is_positive(), a.is_positive());
        prop_assert_eq!(r.is_negative(), a.is_negative());
        same_int(r.numer(), a.numer())?;
        same_int(r.denom(), a.denom())?;
    }

    /// The order is the order of the old type: the same total order.
    #[test]
    fn rational_order((a, b) in arb_ratio_pair(), c in arb_ratio()) {
        let (ra, rb, rc) = (rat(&a), rat(&b), rat(&c));
        prop_assert_eq!(ra.cmp(&rb), a.cmp(&b), "{} against {}", a, b);
        prop_assert_eq!(rb.cmp(&ra), b.cmp(&a));
        prop_assert_eq!(ra.cmp(&rc), a.cmp(&c));
        prop_assert_eq!(ra.partial_cmp(&rb), a.partial_cmp(&b));
        prop_assert_eq!(ra == rb, a == b);
        prop_assert_eq!(ra != rc, a != c);
        prop_assert_eq!(ra < rb, a < b);
        prop_assert_eq!(ra <= rc, a <= c);
        prop_assert_eq!(ra > rb, a > b);
        prop_assert_eq!(ra >= rc, a >= c);
        same_rat(&ra.clone().min(rb.clone()), &a.clone().min(b.clone()))?;
        same_rat(&ra.clone().max(rc.clone()), &a.clone().max(c.clone()))?;
        // Sorting gives the same sequence.
        let (mut new, mut old) = ([ra, rb, rc], [a, b, c]);
        new.sort();
        old.sort();
        for (n, o) in new.iter().zip(&old) {
            same_rat(n, o)?;
        }
    }

    /// Equal values are equal and hash alike however they were written;
    /// a hash set holds as many distinct values as with the old type.
    #[test]
    fn rational_hash_agrees_with_equality(
        xs in proptest::collection::vec((arb_ratio(), arb_nonzero()), 1..12),
        dup in any::<proptest::sample::Index>(),
    ) {
        let mut old: HashSet<Q> = HashSet::new();
        let mut new: HashSet<Rational> = HashSet::new();
        for (q, k) in &xs {
            let r = rat(q);
            // The same value from an unreduced pair.
            let again = Rational::new(int(&(q.numer() * k)), int(&(q.denom() * k))).unwrap();
            prop_assert_eq!(&r, &again);
            prop_assert_eq!(hash_of(&r), hash_of(&again));
            old.insert(q.clone());
            new.insert(r);
            new.insert(again);
        }
        let again = rat(&xs[dup.index(xs.len())].0);
        prop_assert!(new.contains(&again));
        prop_assert_eq!(new.len(), old.len());
        prop_assert_eq!(Rational::default(), Rational::zero());
    }

    /// `Display` prints what `Ratio` prints, with every flag; `Debug` is
    /// `Display` (the old type's derived `Debug` named its fields).
    #[test]
    fn rational_prints_as_ratio(a in arb_ratio()) {
        let r = rat(&a);
        prop_assert_eq!(format!("{r}"), format!("{a}"));
        prop_assert_eq!(r.to_string(), a.to_string());
        prop_assert_eq!(format!("{r:#}"), format!("{a:#}"));
        prop_assert_eq!(format!("{r:>30}"), format!("{a:>30}"));
        prop_assert_eq!(format!("{r:<30}|"), format!("{a:<30}|"));
        prop_assert_eq!(format!("{r:^30}|"), format!("{a:^30}|"));
        prop_assert_eq!(format!("{r:*^9}"), format!("{a:*^9}"));
        prop_assert_eq!(format!("{r:+}"), format!("{a:+}"));
        prop_assert_eq!(format!("{r:030}"), format!("{a:030}"));
        prop_assert_eq!(format!("{r:+012}"), format!("{a:+012}"));
        prop_assert_eq!(format!("{r:.3}"), format!("{a:.3}"));
        prop_assert_eq!(format!("{r:?}"), format!("{r}"));
    }

    /// Parsing accepts and rejects what `Ratio<BigInt>` does and gives the
    /// same reduced value; printed values parse back.
    #[test]
    fn rational_parses_as_ratio(
        s in "[-+]{0,2}[0-9_ ]{0,6}(/[-+]{0,2}[0-9_ ]{0,6}){0,2}",
        junk in "[-+0-9/ a._]{0,10}",
        n in arb_bigint(), d in arb_bigint(), a in arb_ratio(),
    ) {
        let unreduced = format!("{n}/{d}");
        for s in [s.as_str(), junk.as_str(), unreduced.as_str()] {
            let (new, old) = (Rational::from_str(s), Q::from_str(s));
            prop_assert_eq!(new.is_ok(), old.is_ok(), "{:?}", s);
            if let (Ok(new), Ok(old)) = (&new, &old) {
                same_rat(new, old)?;
            }
        }
        same_rat(&a.to_string().parse::<Rational>().unwrap(), &a)?;
        same_rat(&rat(&a).to_string().parse::<Rational>().unwrap(), &a)?;
    }

    /// `floor`, `ceil`, `round` (ties away from zero), `trunc`, `fract`;
    /// `to_integer` answers only for an integer.
    #[test]
    fn rational_rounding(a in arb_ratio(), n in arb_bigint(), half in any::<bool>()) {
        // Half-integers are the ties of `round`.
        let a = if half { Ratio::new(&n * 2 + 1, BigInt::from(2)) } else { a };
        let r = rat(&a);
        same_int(&r.floor(), &a.floor().to_integer())?;
        same_int(&r.ceil(), &a.ceil().to_integer())?;
        same_int(&r.round(), &a.round().to_integer())?;
        same_int(&r.trunc(), &a.trunc().to_integer())?;
        same_int(&r.trunc(), &a.to_integer())?;
        same_rat(&r.fract(), &a.fract())?;
        same_rat(&(Rational::from(r.trunc()) + r.fract()), &a)?;
        match r.to_integer() {
            Some(i) => {
                prop_assert!(a.is_integer());
                same_int(&i, a.numer())?;
            }
            None => prop_assert!(!a.is_integer()),
        }
    }

    /// `recip` and `pow`: the old values; `None` where the old type panics
    /// (the reciprocal and the negative powers of zero).
    #[test]
    fn rational_recip_and_pow(a in arb_ratio(), e in -6i32..=6) {
        let r = rat(&a);
        if a.is_zero() {
            prop_assert!(r.recip().is_none());
            prop_assert_eq!(r.checked_pow(e).is_none(), e < 0);
        } else {
            same_rat(&r.recip().unwrap(), &a.recip())?;
        }
        if !a.is_zero() || e >= 0 {
            same_rat(&r.checked_pow(e).unwrap(), &a.pow(e))?;
            same_rat(&r.pow(e.unsigned_abs()), &a.pow(e.abs()))?;
        }
    }

    /// `to_f64` of any rational: the old result bit for bit, and nearest.
    #[test]
    fn rational_to_f64(a in arb_ratio(), shift in -1200i32..=1200) {
        check_to_f64(&a)?;
        // The same digits anywhere in the range of the doubles and beyond.
        let scale = Ratio::from_integer(pow2(shift.unsigned_abs()));
        let scaled = if shift < 0 { &a / &scale } else { &a * &scale };
        check_to_f64(&scaled)?;
    }

    /// `to_f64` around the doubles themselves: a double converts to itself;
    /// the midpoint to the next double is a tie; a hair on either side of
    /// the double or of the midpoint is not.
    #[test]
    fn rational_to_f64_at_ties(x in arb_finite_f64(), hair in 60u32..2200) {
        let q = exact(x);
        let back = rat(&q).to_f64();
        prop_assert_eq!(back.to_bits(), if x == 0.0 { 0 } else { x.to_bits() }, "{:e}", x);
        check_to_f64(&q)?;
        // The next double away from zero (2¹⁰²⁴ after the largest).
        let away = if x.is_sign_negative() { x.next_down() } else { x.next_up() };
        let next = if away.is_finite() {
            exact(away)
        } else {
            Ratio::from_integer(pow2(1024)) * q.signum()
        };
        let mid = (&q + &next) / Ratio::from_integer(BigInt::from(2));
        check_to_f64(&mid)?;
        let eps = Ratio::new(BigInt::one(), pow2(hair));
        for v in [&q + &eps, &q - &eps, &mid + &eps, &mid - &eps] {
            check_to_f64(&v)?;
        }
    }

    /// `from_f64_exact`: the exact value, as `Ratio::from_float` gives it;
    /// `None` for NaN and the infinities.
    #[test]
    fn rational_from_f64_exact(bits in any::<u64>(), x in arb_finite_f64()) {
        for x in [f64::from_bits(bits), x] {
            match (Rational::from_f64_exact(x), Ratio::from_float(x)) {
                (Some(new), Some(old)) => {
                    same_rat(&new, &old)?;
                    prop_assert_eq!(new.to_f64().to_bits(), if x == 0.0 { 0 } else { x.to_bits() });
                }
                (None, None) => prop_assert!(!x.is_finite()),
                (new, old) => prop_assert!(false, "{:e}: new {:?}, old {:?}", x, new, old),
            }
        }
    }

    /// `Sum` and `Product` over owned and borrowed items.
    #[test]
    fn rational_sum_and_product(xs in proptest::collection::vec(arb_ratio(), 0..6)) {
        let new: Vec<Rational> = xs.iter().map(rat).collect();
        same_rat(&new.iter().sum::<Rational>(), &xs.iter().sum::<Q>())?;
        same_rat(&new.iter().cloned().sum::<Rational>(), &xs.iter().sum::<Q>())?;
        same_rat(&new.iter().product::<Rational>(), &xs.iter().product::<Q>())?;
        same_rat(&new.into_iter().product::<Rational>(), &xs.iter().product::<Q>())?;
    }

    /// `From` for the primitive integers and for `Integer`.
    #[test]
    fn rational_from_integers(a in any::<i64>(), b in any::<u64>(), c in any::<i128>(), d in any::<u128>(), e in any::<i32>()) {
        same_rat(&Rational::from(a), &Ratio::from_integer(BigInt::from(a)))?;
        same_rat(&Rational::from(b), &Ratio::from_integer(BigInt::from(b)))?;
        same_rat(&Rational::from(c), &Ratio::from_integer(BigInt::from(c)))?;
        same_rat(&Rational::from(d), &Ratio::from_integer(BigInt::from(d)))?;
        same_rat(&Rational::from(e), &Ratio::from_integer(BigInt::from(e)))?;
        same_rat(&Rational::from(Integer::from(c)), &Ratio::from_integer(BigInt::from(c)))?;
    }

    /// A chain of operations — the way a computation uses the type — stays
    /// equal to the old type's at every step.
    #[test]
    fn rational_chains_stay_in_step(
        start in arb_ratio(),
        steps in proptest::collection::vec((0u8..4, arb_ratio()), 1..10),
    ) {
        let (mut old, mut new) = (start.clone(), rat(&start));
        for (op, x) in &steps {
            let rx = rat(x);
            match op {
                0 => { old += x; new += &rx; }
                1 => { old -= x; new -= &rx; }
                2 => { old *= x; new *= &rx; }
                _ if !x.is_zero() => { old /= x; new /= &rx; }
                _ => {}
            }
            same_rat(&new, &old)?;
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Fixed cases: the edges, by value
// ═══════════════════════════════════════════════════════════════════════════

/// Division by zero panics in the old type (inside num-rational) and in
/// the new one (the backend's integer division); `Rational::new`, `recip`
/// and `pow` refuse instead.
#[test]
fn a_zero_divisor_panics_as_before_and_the_constructors_refuse() {
    let panics = |f: &(dyn Fn() + std::panic::RefUnwindSafe)| std::panic::catch_unwind(f).is_err();
    let old_div = panics(&|| drop(Q::one() / Q::zero()));
    let new_div = panics(&|| drop(Rational::one() / Rational::zero()));
    let new_div_ref = panics(&|| drop(&Rational::from(7) / &Rational::zero()));
    let new_zero_by_zero = panics(&|| drop(Rational::zero() / Rational::zero()));
    let new_assign = panics(&|| {
        let mut x = Rational::one();
        x /= Rational::zero();
    });
    let new_scalar = panics(&|| drop(Rational::one() / 0));
    let old_new = panics(&|| drop(Ratio::new(BigInt::one(), BigInt::zero())));
    let old_recip = panics(&|| drop(Q::zero().recip()));
    let int_div = panics(&|| drop(Integer::one() / Integer::zero()));
    let int_rem = panics(&|| drop(Integer::one() % 0));
    assert!(old_div && new_div && new_div_ref && new_zero_by_zero && new_assign && new_scalar);
    assert!(old_new && old_recip && int_div && int_rem);
    assert!(Rational::new(1, 0).is_err());
    assert!(Rational::zero().recip().is_none());
    assert!(Rational::zero().checked_pow(-3).is_none());
    assert_eq!(Rational::zero().checked_pow(0), Some(Rational::one()));
    assert_eq!(Q::zero().pow(0), Q::one());
}

/// The rounding boundaries of `to_f64`, by value.
#[test]
fn to_f64_at_the_ends_of_the_range() {
    let two = |k: u32| Ratio::from_integer(pow2(k));
    let inv = |k: u32| Ratio::new(BigInt::one(), pow2(k));
    let tiny = inv(3000);
    let f = |q: &Q| {
        let new = rat(q).to_f64();
        assert_eq!(new.to_bits(), q.to_f64().unwrap().to_bits(), "{q}");
        new
    };
    // 2¹⁰²⁴ − 2⁹⁷⁰ is halfway between the largest double and 2¹⁰²⁴: a tie,
    // and the largest double is odd.
    let boundary = two(1024) - two(970);
    assert_eq!(f(&boundary), f64::INFINITY);
    assert_eq!(f(&(&boundary - &tiny)), f64::MAX);
    assert_eq!(f(&-&boundary), f64::NEG_INFINITY);
    assert_eq!(f(&-(&boundary - &tiny)), f64::MIN);
    assert_eq!(f(&two(1023)), 2f64.powi(1023));
    assert_eq!(f(&two(5000)), f64::INFINITY);
    // 2⁻¹⁰⁷⁵ is halfway between 0 and the smallest subnormal: to even, 0.
    assert_eq!(f(&inv(1075)).to_bits(), 0);
    assert_eq!(f(&(inv(1075) + &tiny)).to_bits(), 1);
    assert_eq!(f(&-inv(1075)).to_bits(), 1 << 63);
    assert_eq!(f(&-(inv(1075) + &tiny)).to_bits(), 1 << 63 | 1);
    assert_eq!(f(&inv(1074)).to_bits(), 1);
    // 3·2⁻¹⁰⁷⁵ is halfway between one and two units: to even, two.
    assert_eq!(
        f(&(inv(1075) * Ratio::from_integer(BigInt::from(3)))).to_bits(),
        2
    );
    assert_eq!(f(&inv(5000)).to_bits(), 0);
    assert_eq!(f(&-inv(5000)).to_bits(), 1 << 63);
    // The largest subnormal, the smallest normal number, and the tie
    // between them (to even: the normal one).
    assert_eq!(f(&(inv(1022) - inv(1074))).to_bits(), (1 << 52) - 1);
    assert_eq!(f(&inv(1022)), f64::MIN_POSITIVE);
    assert_eq!(f(&(inv(1022) - inv(1075))), f64::MIN_POSITIVE);
    // 2⁵³ + 1 is the first integer that is not a double: a tie, to even.
    let odd = two(53) + Q::one();
    assert_eq!(f(&odd), 9007199254740992.0);
    assert_eq!(f(&(odd + Q::one() + Q::one())), 9007199254740996.0);
    assert_eq!(f(&Q::zero()).to_bits(), 0);
    assert_eq!(f(&Ratio::new(BigInt::from(1), BigInt::from(3))), 1.0 / 3.0);
}

/// What the parsers accept is what the old types' parsers accept: a sign,
/// digits, underscores between digits; nothing else, and no whitespace.
#[test]
fn parsing_accepts_what_the_old_types_accept() {
    for s in [
        "0", "-0", "+7", "-7", "007", "1_000", "1__0", "_1", "1_", "+-1", "-+1", "--1", "++1", "",
        "+", "-", " 1", "1 ", "1.0", "1e3", "0x10", "٣", "1/2", "3/-4", "-3/+4", "+3/4", "6/4",
        "0/5", "5/0", "0/0", "1/", "/1", "/", "1//2", "1/2/3", " 1/2", "1 /2", "1/ 2", "1/2 ",
        "1_0/2_0", "_1/2", "a/b", "1/-0",
    ] {
        let (new_i, old_i) = (Integer::from_str(s), BigInt::from_str(s));
        assert_eq!(new_i.is_ok(), old_i.is_ok(), "integer {s:?}");
        if let (Ok(n), Ok(o)) = (&new_i, &old_i) {
            assert_eq!(n.to_string(), o.to_string(), "integer {s:?}");
        }
        let (new_q, old_q) = (Rational::from_str(s), Q::from_str(s));
        assert_eq!(new_q.is_ok(), old_q.is_ok(), "rational {s:?}");
        if let (Ok(n), Ok(o)) = (&new_q, &old_q) {
            assert_eq!(n.to_string(), o.to_string(), "rational {s:?}");
        }
    }
    assert_eq!("6/-4".parse::<Rational>().unwrap().to_string(), "-3/2");
    assert_eq!(
        Integer::from_str_radix("-zz", 36).unwrap().to_string(),
        "-1295"
    );
}

/// The one printed form that differs: `Debug` of a rational is the number,
/// where the old type's derived `Debug` named its fields.
#[test]
fn debug_of_a_rational_is_the_number() {
    let old = Ratio::new(BigInt::from(3), BigInt::from(-6));
    assert_eq!(format!("{old:?}"), "Ratio { numer: -1, denom: 2 }");
    assert_eq!(format!("{:?}", rat(&old)), "-1/2");
    assert_eq!(
        format!("{:?}", vec![rat(&old), Rational::from(4)]),
        "[-1/2, 4]"
    );
    assert_eq!(
        format!("{:?}", Integer::from(-12)),
        format!("{:?}", BigInt::from(-12))
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Decimal against exact fractions
// ═══════════════════════════════════════════════════════════════════════════

fn ten_to(e: i64) -> Q {
    let p = Ratio::from_integer(num_traits::Pow::pow(BigInt::from(10), e.unsigned_abs()));
    if e >= 0 { p } else { p.recip() }
}

/// A decimal literal and its exact value, computed by the old types.
fn arb_literal() -> BoxedStrategy<(String, Q)> {
    let digits = "0{0,3}[0-9]{0,40}0{0,8}";
    (
        prop_oneof![Just(""), Just("+"), Just("-")],
        digits,
        proptest::option::of(digits),
        proptest::option::of((
            prop_oneof![-9i64..=9, -400i64..=400],
            prop_oneof![Just("e"), Just("E")],
        )),
    )
        .prop_filter("digits on one side of the point", |(_, w, f, _)| {
            !w.is_empty() || f.as_ref().is_some_and(|f| !f.is_empty())
        })
        .prop_map(|(sign, whole, fraction, exponent)| {
            let mut text = format!("{sign}{whole}");
            if let Some(f) = &fraction {
                text.push('.');
                text.push_str(f);
            }
            let fraction = fraction.unwrap_or_default();
            let mut e = 0;
            if let Some((k, letter)) = exponent {
                text.push_str(&format!("{letter}{k}"));
                e = k;
            }
            let n: BigInt = format!("0{whole}{fraction}").parse().expect("digits");
            let n = if sign == "-" { -n } else { n };
            let value = Ratio::from_integer(n) * ten_to(e - fraction.len() as i64);
            (text, value)
        })
        .boxed()
}

proptest! {
    #![proptest_config(config())]

    /// A literal is read exactly; the parts are normalised; what is printed
    /// reads back; the serde form is what is printed.
    #[test]
    fn decimal_reads_the_exact_value((text, value) in arb_literal()) {
        let d: Decimal = text.parse().unwrap();
        same_rat(&d.to_rational().unwrap(), &value)?;
        prop_assert_eq!(d.is_zero(), value.is_zero());
        prop_assert_eq!(d.is_negative(), value.is_negative());
        let c = old_int(d.coefficient());
        prop_assert!(!c.is_negative());
        if value.is_zero() {
            prop_assert_eq!((c, d.exponent(), d.magnitude()), (BigInt::zero(), 0, None));
            prop_assert_eq!(&d, &Decimal::default());
        } else {
            prop_assert!(!(&c % 10i32).is_zero(), "trailing zero in {}", c);
            prop_assert_eq!(Ratio::from_integer(c) * ten_to(d.exponent()), value.abs());
            let m = d.magnitude().unwrap();
            prop_assert!(ten_to(m) <= value.abs() && value.abs() < ten_to(m + 1));
        }
        let printed = d.to_string();
        prop_assert_eq!(&printed.parse::<Decimal>().unwrap(), &d);
        prop_assert_eq!(format!("{d:?}"), printed.clone());
        prop_assert_eq!(format!("{d:>60}"), format!("{printed:>60}"));
        let json = serde_json::to_string(&d).unwrap();
        prop_assert_eq!(&json, &format!("\"{printed}\""));
        prop_assert_eq!(serde_json::from_str::<Decimal>(&json).unwrap(), d);
    }

    /// The grammar is that of the standard library's `f64` (the alphabet
    /// leaves out `inf` and `nan`), and so is the nearest double, bit for
    /// bit; a zero has no sign.
    #[test]
    fn decimal_grammar_and_to_f64_are_those_of_std(
        junk in "[-+]{0,2}[0-9.]{0,6}[eE]{0,2}[-+]{0,2}[0-9.]{0,3}",
        (text, _) in arb_literal(),
        x in arb_finite_f64(),
    ) {
        for s in [junk, text, format!("{x:e}"), format!("{x}")] {
            match (s.parse::<Decimal>(), s.parse::<f64>()) {
                (Ok(d), Ok(f)) if d.is_zero() => {
                    prop_assert_eq!(f, 0.0);
                    prop_assert_eq!(d.to_f64().to_bits(), 0);
                }
                (Ok(d), Ok(f)) => prop_assert_eq!(d.to_f64().to_bits(), f.to_bits(), "{}", s),
                (d, f) => prop_assert!(d.is_err() && f.is_err(), "{:?}: {:?}, {:?}", s, d, f),
            }
        }
    }

    /// The order, equality and hash are those of the values.
    #[test]
    fn decimal_order(
        (s, a) in arb_literal(), (t, b) in arb_literal(), up in -3i64..=3, step in -45i64..=3,
    ) {
        let (x, y): (Decimal, Decimal) = (s.parse().unwrap(), t.parse().unwrap());
        prop_assert_eq!(x.cmp(&y), a.cmp(&b));
        prop_assert_eq!(x == y, a == b);
        // A close neighbour: a·(1 + up·10^step).
        let near = &a + &a * Ratio::from_integer(up.into()) * ten_to(step);
        let y = Decimal::from_rational(&rat(&near), 1000).unwrap();
        prop_assert_eq!(x.cmp(&y), a.cmp(&near));
        prop_assert_eq!(y.partial_cmp(&x), near.partial_cmp(&a));
        prop_assert_eq!(x == y, a == near);
        if x == y {
            prop_assert_eq!(hash_of(&x), hash_of(&y));
        }
    }

    /// `from_rational` keeps at most `digits` digits and is off by at most
    /// half a unit of the last one; a tie goes to the even digit.  An exact
    /// decimal of no more digits comes back unchanged.
    #[test]
    fn decimal_from_rational_rounds_once(
        q in arb_ratio(), digits in 1u32..60, (text, value) in arb_literal(), n in arb_bigint(), z in 0u32..50,
    ) {
        // Ties by construction: a number whose last digit is a 5, one place
        // too long.
        let d: Decimal = text.parse().unwrap();
        let length = |d: &Decimal| d.coefficient().to_string().len() as u32;
        let tie = (length(&d) > 1).then(|| (value.clone(), length(&d) - 1));
        for (q, digits) in [Some((q, digits)), tie].into_iter().flatten() {
            let r = Decimal::from_rational(&rat(&q), digits).unwrap();
            if q.is_zero() {
                prop_assert!(r.is_zero());
                continue;
            }
            prop_assert!(length(&r) <= digits);
            // The first digit of |q| stands at 10^m.
            let size = q.abs();
            let guess = size.numer().to_string().len() as i64 - size.denom().to_string().len() as i64;
            let m = if ten_to(guess) <= size { guess } else { guess - 1 };
            prop_assert!(ten_to(m) <= size && size < ten_to(m + 1));
            let unit = ten_to(m + 1 - i64::from(digits));
            let got = Ratio::from_integer(old_int(r.coefficient())) * ten_to(r.exponent());
            let twice = (&got - &size).abs() * BigInt::from(2);
            prop_assert!(twice <= unit, "{} to {} digits: {}", q, digits, r);
            prop_assert!((&got / &unit).is_integer());
            if twice == unit {
                prop_assert!((&got / &unit).to_integer().is_even(), "tie of {} to {}", q, r);
            }
            prop_assert_eq!(r.is_negative(), q.is_negative());
        }
        prop_assert_eq!(Decimal::from_rational(&rat(&value), 1000).unwrap(), d);
        // An integer, with zeros at its end.
        let n = n * num_traits::Pow::pow(BigInt::from(10), z);
        let d = Decimal::from(int(&n));
        same_rat(&d.to_rational().unwrap(), &Ratio::from_integer(n.clone()))?;
        prop_assert_eq!(d, n.to_string().parse().unwrap());
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Complex64 against num_complex::Complex64
// ═══════════════════════════════════════════════════════════════════════════

type C = num_complex::Complex64;

fn same_f64(new: f64, old: f64) -> bool {
    new.to_bits() == old.to_bits() || (new.is_nan() && old.is_nan())
}

/// The same parts, bit for bit (any NaN is a NaN).
fn same_complex(new: Complex64, old: C) -> Result<(), TestCaseError> {
    prop_assert!(
        same_f64(new.re, old.re) && same_f64(new.im, old.im),
        "{:?} against {:?}",
        new,
        old
    );
    Ok(())
}

/// The same parts, `0` and `-0` being the same.
fn equal_complex(new: Complex64, old: C) -> Result<(), TestCaseError> {
    let same = |a: f64, b: f64| a == b || (a.is_nan() && b.is_nan());
    prop_assert!(
        same(new.re, old.re) && same(new.im, old.im),
        "{:?} against {:?}",
        new,
        old
    );
    Ok(())
}

fn arb_f64() -> BoxedStrategy<f64> {
    prop_oneof![
        4 => -100.0f64..100.0,
        2 => (-20i32..=20).prop_map(f64::from),
        3 => arb_finite_f64(),
        1 => proptest::sample::select(vec![0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN]),
    ]
    .boxed()
}

/// Is the larger part of `z` a normal number between `2^-500` and `2^500`?
fn is_moderate(z: C) -> bool {
    let size = z.re.abs().max(z.im.abs());
    (2f64.powi(-500)..2f64.powi(500)).contains(&size) && z.re.is_finite() && z.im.is_finite()
}

macro_rules! check_complex_op {
    ($check:ident, $new_a:expr, $new_b:expr, $old:expr, $op:tt) => {{
        let (a, b, old) = ($new_a, $new_b, $old);
        $check(a $op b, old)?;
        $check(&a $op b, old)?;
        $check(a $op &b, old)?;
        $check(&a $op &b, old)?;
    }};
}

macro_rules! check_complex_assign {
    ($check:ident, $a:expr, $b:expr, $old:expr, $assign:tt) => {{
        let mut z = $a;
        z $assign $b;
        $check(z, $old)?;
        let mut z = $a;
        z $assign &$b;
        $check(z, $old)?;
    }};
}

proptest! {
    #![proptest_config(config())]

    /// `+ − ·` between complex and real operands on either side, in every
    /// form, and `/` where nothing overflows on the way: the parts are the
    /// old type's.
    #[test]
    fn complex_operators(a in arb_f64(), b in arb_f64(), c in arb_f64(), d in arb_f64()) {
        let (z, w) = (Complex64::new(a, b), Complex64::new(c, d));
        let (oz, ow) = (C::new(a, b), C::new(c, d));
        check_complex_op!(same_complex, z, w, oz + ow, +);
        check_complex_op!(same_complex, z, w, oz - ow, -);
        check_complex_op!(same_complex, z, w, oz * ow, *);
        check_complex_op!(same_complex, z, c, oz + c, +);
        check_complex_op!(same_complex, z, c, oz - c, -);
        check_complex_op!(same_complex, z, c, oz * c, *);
        check_complex_op!(same_complex, z, c, oz / c, /);
        check_complex_op!(same_complex, a, w, a + ow, +);
        check_complex_op!(same_complex, a, w, a - ow, -);
        check_complex_op!(same_complex, a, w, a * ow, *);
        check_complex_assign!(same_complex, z, w, oz + ow, +=);
        check_complex_assign!(same_complex, z, w, oz - ow, -=);
        check_complex_assign!(same_complex, z, w, oz * ow, *=);
        check_complex_assign!(same_complex, z, c, oz + c, +=);
        check_complex_assign!(same_complex, z, c, oz - c, -=);
        check_complex_assign!(same_complex, z, c, oz * c, *=);
        check_complex_assign!(same_complex, z, c, oz / c, /=);
        if is_moderate(oz) && is_moderate(ow) {
            check_complex_op!(same_complex, z, w, oz / ow, /);
            check_complex_assign!(same_complex, z, w, oz / ow, /=);
        }
        if is_moderate(C::from(a)) && is_moderate(ow) {
            check_complex_op!(equal_complex, a, w, a / ow, /);
        }
        same_complex(-z, -oz)?;
        same_complex(-&z, -oz)?;
        same_complex([z, w, z].iter().sum(), [oz, ow, oz].iter().sum())?;
        same_complex([z, w, z].into_iter().sum(), [oz, ow, oz].iter().sum())?;
        same_complex([z, w, z].iter().product(), [oz, ow, oz].iter().product())?;
        same_complex([z, w, z].into_iter().product(), [oz, ow, oz].iter().product())?;
    }

    /// The quotient of finite values anywhere in the range of `f64` is within
    /// `2⁻⁵⁰` of the exact one, relative to its absolute value, or within a
    /// few units of the smallest subnormal; the oracle is exact rational
    /// arithmetic.  (The textbook formula gives 0 or NaN where `|w|²` leaves
    /// the range.)
    #[test]
    fn complex_quotients_do_not_overflow_on_the_way(
        a in arb_finite_f64(), b in arb_finite_f64(), c in arb_finite_f64(), d in arb_finite_f64(),
    ) {
        prop_assume!(c != 0.0 || d != 0.0);
        let got = Complex64::new(a, b) / Complex64::new(c, d);
        let (a, b, c, d) = (exact(a), exact(b), exact(c), exact(d));
        let n = &c * &c + &d * &d;
        let (re, im) = ((&a * &c + &b * &d) / &n, (&b * &c - &a * &d) / &n);
        let size = re.abs().max(im.abs());
        let largest = Ratio::from_integer(pow2(1023));
        if size < largest {
            prop_assert!(got.is_finite());
            let tiny = Ratio::new(BigInt::from(4), pow2(1074));
            let bound = size / pow2(50) + tiny;
            prop_assert!((exact(got.re) - re).abs() <= bound, "{}", got);
            prop_assert!((exact(got.im) - im).abs() <= bound, "{}", got);
        }
    }

    /// `norm`, `norm_sqr`, `arg`, `conj`, the predicates, `==`, the
    /// conversions, the printed form and the serde form.
    #[test]
    fn complex_methods_and_text(a in arb_f64(), b in arb_f64()) {
        let (z, old) = (Complex64::new(a, b), C::new(a, b));
        prop_assert!(same_f64(z.norm(), old.norm()));
        prop_assert!(same_f64(z.norm_sqr(), old.norm_sqr()));
        prop_assert!(same_f64(z.arg(), old.arg()));
        same_complex(z.conj(), old.conj())?;
        prop_assert_eq!(z.is_nan(), old.is_nan());
        prop_assert_eq!(z.is_finite(), old.is_finite());
        prop_assert_eq!(z == Complex64::new(b, a), old == C::new(b, a));
        same_complex(Complex64::from(a), C::from(a))?;
        same_complex(Complex64::from((a, b)), old)?;
        let (re, im) = z.into();
        prop_assert!(same_f64(re, a) && same_f64(im, b));
        prop_assert_eq!(format!("{z}"), format!("{old}"));
        prop_assert_eq!(format!("{z:.3}"), format!("{old:.3}"));
        prop_assert_eq!(format!("{z:+}"), format!("{old:+}"));
        prop_assert_eq!(format!("{z:40.2}"), format!("{old:40.2}"));
        if z.is_finite() {
            // The parts are written and read as `serde_json` writes and reads
            // an `f64` (it reads one an ulp off now and then).
            let part = |x: f64| serde_json::to_string(&x).unwrap();
            let json = serde_json::to_string(&z).unwrap();
            prop_assert_eq!(&json, &format!("{{\"re\":{},\"im\":{}}}", part(a), part(b)));
            let read = |x: f64| serde_json::from_str::<f64>(&part(x)).unwrap();
            same_complex(serde_json::from_str(&json).unwrap(), C::new(read(a), read(b)))?;
        }
    }
    /// The elementary functions against those of `num-complex`, whose
    /// formulas they are: the same parts, bit for bit.
    #[test]
    fn complex_functions(
        a in arb_f64(), b in arb_f64(), c in -8.0f64..8.0, d in arb_f64(), n in -20i32..=20,
    ) {
        for (re, im) in [(a, b), (a, 0.0), (a, -0.0), (0.0, b), (c, d), (d, c)] {
            let (z, old) = (Complex64::new(re, im), C::new(re, im));
            same_complex(z.exp(), old.exp())?;
            same_complex(z.ln(), old.ln())?;
            same_complex(z.sqrt(), old.sqrt())?;
            same_complex(z.sin(), old.sin())?;
            same_complex(z.cos(), old.cos())?;
            same_complex(z.tan(), old.tan())?;
            same_complex(z.sinh(), old.sinh())?;
            same_complex(z.cosh(), old.cosh())?;
            same_complex(z.tanh(), old.tanh())?;
            equal_complex(z.asin(), old.asin())?;
            equal_complex(z.acos(), old.acos())?;
            equal_complex(z.atan(), old.atan())?;
            equal_complex(z.asinh(), old.asinh())?;
            // `(z ± 1)/2` overflows on the way in the old quotient beyond this.
            if re.abs().max(im.abs()) < 2f64.powi(500) {
                equal_complex(z.acosh(), old.acosh())?;
            }
            equal_complex(z.atanh(), old.atanh())?;
            same_complex(z.powf(c), old.powf(c))?;
            equal_complex(z.powi(n), old.powi(n))?;
            equal_complex(z.powc(Complex64::new(c, a)), old.powc(C::new(c, a)))?;
            same_complex(Complex64::from_polar(re, im), C::from_polar(re, im))?;
        }
    }
}
