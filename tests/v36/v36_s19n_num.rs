//! Tests of session 19, block 19 (0.61.0), lane N1: the number types of `symplex::num`.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is the base of the block (the library code of 0.60.1), release build: the types did
//! not exist, and the library's integers and fractions were `num_bigint::BigInt` and
//! `num_rational::Ratio<BigInt>`.  Where a test says "the old type", it means those.  The property
//! tests against the old types are in `tests/proptests/proptest_number_types.rs`.

use std::fmt::{Binary, Debug, Display, LowerHex, Octal, UpperHex};
use std::hash::Hash;
use std::iter::{Product, Sum};
use std::ops::{
    Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Rem, RemAssign, Sub, SubAssign,
};
use std::panic::catch_unwind;
use std::str::FromStr;
use std::time::Duration;

use serde::{Serialize, de::DeserializeOwned};
use static_assertions::{assert_impl_all, assert_not_impl_any};
use symplex::errors::SymplexError;
use symplex::num::{Complex64, Decimal, DivRem, ExtendedGcd, Integer, Rational, RationalParts};
use symplex::prelude::Context;

use crate::perf_assert::CpuTimer;

fn int(s: &str) -> Integer {
    s.parse().unwrap()
}

fn rat(s: &str) -> Rational {
    s.parse().unwrap()
}

fn dec(s: &str) -> Decimal {
    s.parse().unwrap()
}

// ── The implementation matrix ───────────────────────────────────────────────

// The oracle is the compiler: a missing implementation does not build.  Before, the matrix was that of
// three foreign crates (`Ratio` has `Ratio + BigInt` but not `BigInt + Ratio`).
assert_impl_all!(Integer: Send, Sync, Unpin, Clone, Eq, Ord, Hash, Default, Display, Debug);
assert_impl_all!(Integer: LowerHex, UpperHex, Octal, Binary, FromStr, Serialize, DeserializeOwned);
assert_impl_all!(Rational: Send, Sync, Unpin, Clone, Eq, Ord, Hash, Default, Display, Debug);
assert_impl_all!(Rational: FromStr, Serialize, DeserializeOwned, From<Integer>);
assert_impl_all!(Decimal: Send, Sync, Unpin, Clone, Eq, Ord, Hash, Default, Display, Debug);
assert_impl_all!(Decimal: FromStr, Serialize, DeserializeOwned, From<Integer>);
assert_impl_all!(Complex64: Send, Sync, Unpin, Copy, PartialEq, Default, Display, Debug);
assert_impl_all!(Complex64: Serialize, DeserializeOwned, From<f64>, From<(f64, f64)>, Into<(f64, f64)>);
assert_impl_all!(ExtendedGcd<Integer>: Send, Sync, Clone, Eq, Debug);
assert_impl_all!(DivRem<Integer>: Send, Sync, Clone, Eq, Debug);
assert_impl_all!(RationalParts: Send, Sync, Clone, Eq, Debug);

// Comparison with a literal and between the two exact types is by value (0.66), as `Ord` is.
assert_impl_all!(Integer: PartialEq<i64>, PartialOrd<i64>, PartialEq<u128>, PartialEq<Rational>);
assert_impl_all!(Rational: PartialEq<i64>, PartialOrd<i64>, PartialEq<u128>, PartialEq<Integer>);
assert_impl_all!(i64: PartialEq<Integer>, PartialOrd<Integer>, PartialEq<Rational>, PartialOrd<Rational>);

// Absent on purpose: no foreign type in a conversion, no silent `f64` to exact, no comparison of an exact
// number with an `f64`, no total order or hash of `f64` parts.
assert_not_impl_any!(Integer: Copy, From<num_bigint::BigInt>, From<f64>, PartialEq<f64>);
assert_not_impl_any!(Rational: Copy, From<num_rational::Ratio<num_bigint::BigInt>>, From<f64>);
assert_not_impl_any!(Rational: PartialEq<f64>, PartialOrd<f64>);
assert_not_impl_any!(Decimal: Copy, From<f64>, PartialEq<i64>, Add<Decimal>);
assert_not_impl_any!(Complex64: Eq, Hash, PartialOrd, PartialEq<f64>);

/// `T ⊕ S` by value and by reference, and `T ⊕= S`.
fn on_the_right<T, S>()
where
    T: Add<S, Output = T> + Sub<S, Output = T> + Mul<S, Output = T> + Div<S, Output = T>,
    T: AddAssign<S> + SubAssign<S> + MulAssign<S> + DivAssign<S>,
    for<'a> T: Add<&'a S, Output = T> + Sub<&'a S, Output = T>,
    for<'a> T: Mul<&'a S, Output = T> + Div<&'a S, Output = T>,
    for<'a> T: AddAssign<&'a S> + SubAssign<&'a S> + MulAssign<&'a S> + DivAssign<&'a S>,
    for<'a> &'a T: Add<S, Output = T> + Sub<S, Output = T> + Mul<S, Output = T>,
    for<'a> &'a T: Div<S, Output = T> + Add<&'a S, Output = T> + Sub<&'a S, Output = T>,
    for<'a> &'a T: Mul<&'a S, Output = T> + Div<&'a S, Output = T>,
{
}

/// `S ⊕ T` by value and by reference.
fn on_the_left<T, S>()
where
    S: Add<T, Output = T> + Sub<T, Output = T> + Mul<T, Output = T> + Div<T, Output = T>,
    for<'a> S: Add<&'a T, Output = T> + Sub<&'a T, Output = T>,
    for<'a> S: Mul<&'a T, Output = T> + Div<&'a T, Output = T>,
    for<'a> &'a S: Add<T, Output = T> + Sub<T, Output = T> + Mul<T, Output = T>,
    for<'a> &'a S: Div<T, Output = T> + Add<&'a T, Output = T> + Sub<&'a T, Output = T>,
    for<'a> &'a S: Mul<&'a T, Output = T> + Div<&'a T, Output = T>,
{
}

/// `%` in all of the forms above.
fn remainder<T, S>()
where
    T: Rem<S, Output = T> + RemAssign<S>,
    S: Rem<T, Output = T>,
    for<'a> T: Rem<&'a S, Output = T> + RemAssign<&'a S>,
    for<'a> &'a T: Rem<S, Output = T> + Rem<&'a S, Output = T>,
    for<'a> S: Rem<&'a T, Output = T>,
    for<'a> &'a S: Rem<T, Output = T> + Rem<&'a T, Output = T>,
{
}

/// Negation, and sums and products of owned and borrowed items.
fn negated_and_folded<T>()
where
    T: Neg<Output = T> + Sum<T> + Product<T>,
    for<'a> T: Sum<&'a T> + Product<&'a T>,
    for<'a> &'a T: Neg<Output = T>,
{
}

/// The conversions between the exact types and one primitive integer type.
fn converts<P>()
where
    Integer: From<P>,
    Rational: From<P>,
    Decimal: From<P>,
    P: TryFrom<Integer, Error = SymplexError>,
    for<'a> P: TryFrom<&'a Integer, Error = SymplexError>,
{
}

/// Every operator exists for every primitive integer type on both sides, by value and by reference.
///
/// Oracle: the compiler (the function's bounds are the matrix).
#[test]
fn the_operator_matrix_is_complete() {
    macro_rules! every_primitive {
        ($($p:ty),+) => {$(
            on_the_right::<Integer, $p>();
            on_the_left::<Integer, $p>();
            remainder::<Integer, $p>();
            on_the_right::<Rational, $p>();
            on_the_left::<Rational, $p>();
            converts::<$p>();
        )+};
    }
    every_primitive!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
    on_the_right::<Integer, Integer>();
    remainder::<Integer, Integer>();
    on_the_right::<Rational, Rational>();
    on_the_right::<Rational, Integer>();
    on_the_left::<Rational, Integer>();
    on_the_right::<Complex64, Complex64>();
    on_the_right::<Complex64, f64>();
    on_the_left::<Complex64, f64>();
    negated_and_folded::<Integer>();
    negated_and_folded::<Rational>();
    negated_and_folded::<Complex64>();
}

// ── Integer ─────────────────────────────────────────────────────────────────

/// Quotients round toward zero with `/`, down with `div_floor`, and leave a remainder `≥ 0` with
/// `div_euclid`, for the four sign combinations.
///
/// Oracle: `i64`'s `/`, `%`, `div_euclid`, `rem_euclid`; Python `divmod(-7, 2) = (-4, 1)`,
/// `divmod(7, -2) = (-4, -1)`, `divmod(-7, -2) = (3, -1)`, `divmod(7, 2) = (3, 1)` for the floor.
#[test]
fn the_three_roundings_of_a_quotient() {
    for (a, b, floor) in [
        (7_i64, 2_i64, (3, 1)),
        (-7, 2, (-4, 1)),
        (7, -2, (-4, -1)),
        (-7, -2, (3, -1)),
        (6, -3, (-2, 0)),
        (i64::MIN, -1, (1 << 63, 0)),
    ] {
        let (x, y) = (Integer::from(a), Integer::from(b));
        let is = |d: DivRem<Integer>, q: i128, r: i128| {
            assert_eq!(d.quotient, Integer::from(q), "{a} / {b}");
            assert_eq!(d.remainder, Integer::from(r), "{a} % {b}");
        };
        let (p, q) = (i128::from(a), i128::from(b));
        is(x.checked_div_rem(&y).unwrap(), p / q, p % q);
        is(x.checked_div_mod_floor(&y).unwrap(), floor.0, floor.1);
        is(
            x.checked_div_rem_euclid(&y).unwrap(),
            p.div_euclid(q),
            p.rem_euclid(q),
        );
        assert_eq!(
            (x.div_floor(&y), x.mod_floor(&y)),
            (floor.0.into(), floor.1.into())
        );
        assert_eq!(x.div_euclid(&y), p.div_euclid(q));
        assert_eq!(x.rem_euclid(&y), p.rem_euclid(q));
    }
}

/// A zero divisor panics in the operators and the plain methods, as for `i64`, and is `None` in the
/// `checked_` ones; `Rational::new` returns an error (the old type panicked in `Ratio::new(1, 0)`).
///
/// Oracle: `catch_unwind(|| 1_i64 / zero)` is `Err`; `1_i64.checked_div(0)` is `None`.
#[test]
fn a_zero_divisor_panics_exactly_where_it_is_documented() {
    fn panics<T>(f: impl FnOnce() -> T + std::panic::UnwindSafe) -> bool {
        catch_unwind(|| {
            f();
        })
        .is_err()
    }
    let zero_i64 = std::hint::black_box(0_i64);
    assert!(panics(move || 1_i64 / zero_i64));
    let (n, zero) = (|| Integer::from(5), Integer::zero);
    assert!(panics(|| n() / zero()));
    assert!(panics(|| n() % zero()));
    assert!(panics(|| n() / 0));
    assert!(panics(|| 5_u8 % zero()));
    assert!(panics(|| {
        let mut x = n();
        x /= 0_u64;
        x
    }));
    assert!(panics(|| n().div_floor(&zero())));
    assert!(panics(|| n().mod_floor(&zero())));
    assert!(panics(|| n().div_euclid(&zero())));
    assert!(panics(|| n().rem_euclid(&zero())));
    assert_eq!(n().checked_div(&zero()), None);
    assert_eq!(n().checked_rem(&zero()), None);
    assert_eq!(n().checked_div_rem(&zero()), None);
    assert_eq!(n().checked_div_mod_floor(&zero()), None);
    assert_eq!(n().checked_div_rem_euclid(&zero()), None);

    let half = || rat("1/2");
    assert!(panics(|| half() / Rational::zero()));
    assert!(panics(|| Rational::zero() / Rational::zero()));
    assert!(panics(|| half() / 0));
    assert!(panics(|| 1 / Rational::zero()));
    assert!(panics(|| half() / Integer::zero()));
    assert_eq!(half().checked_div(&Rational::zero()), None);
    assert_eq!(Rational::zero().recip(), None);
    assert_eq!(Rational::zero().checked_pow(-1), None);
    assert!(Rational::new(1, 0).is_err());
    // Two doubles: no panic, as for `f64`.
    assert!(!(Complex64::I / 0.0).is_finite());
    assert!((Complex64::default() / Complex64::default()).is_nan());
}

/// Values on both sides of every primitive type's range convert, or are refused with an error; no
/// conversion wraps.
///
/// Oracle: the constants `MIN` and `MAX` of the types.
#[test]
fn conversions_hold_at_the_ends_of_every_primitive_type() {
    macro_rules! ends {
        ($($t:ty),+) => {$(
            let (lo, hi) = (Integer::from(<$t>::MIN), Integer::from(<$t>::MAX));
            assert_eq!(<$t>::try_from(&lo).unwrap(), <$t>::MIN);
            assert_eq!(<$t>::try_from(hi.clone()).unwrap(), <$t>::MAX);
            assert_eq!(hi.to_string(), <$t>::MAX.to_string());
            let error = <$t>::try_from(&hi + Integer::one()).unwrap_err().to_string();
            assert!(error.contains(stringify!($t)), "{error}");
            assert!(<$t>::try_from(lo - Integer::one()).is_err());
        )+};
    }
    ends!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );
}

/// Gcd, lcm, cofactors, powers and radix text at chosen values.
///
/// Oracle: Python `math.gcd(240, 46) = 2`, `math.lcm(240, 46) = 5520`, `2**200`, `hex(2**70)`;
/// Bézout's identity for the cofactors.
#[test]
fn integer_values() {
    let (a, b) = (Integer::from(-240), Integer::from(46));
    let ExtendedGcd { gcd, x, y } = a.extended_gcd(&b);
    assert_eq!(gcd, Integer::from(2));
    assert_eq!(x * &a + y * &b, gcd);
    assert_eq!(a.lcm(&b), Integer::from(5520));
    let zero = Integer::zero();
    assert_eq!(zero.extended_gcd(&zero).gcd, zero);
    assert_eq!(
        Integer::from(2).pow(200),
        int("1606938044258990275541962092341162602522202993782792835301376")
    );
    assert_eq!(
        format!("{:#x}", Integer::from(2).pow(70)),
        "0x400000000000000000"
    );
    assert_eq!(int("-1_000"), Integer::from(-1000));
    for bad in ["", "-", "+-1", " 1", "1 ", "_1", "1.0", "1e3", "0x10"] {
        assert!(Integer::from_str(bad).is_err(), "{bad:?}");
    }
}

// ── Rational ────────────────────────────────────────────────────────────────

/// `Default` is `0/1`: a derived one would be the fraction `0/0`, which no operation expects.
///
/// Oracle: `0 + 1/2 = 1/2`.
#[test]
fn the_default_rational_is_zero_over_one() {
    assert_eq!(*Rational::default().denom(), Integer::one());
    assert_eq!(Rational::default() + rat("1/2"), rat("1/2"));
    assert_eq!(
        Vec::<Rational>::new().iter().sum::<Rational>(),
        Rational::default()
    );
}

/// Fractions with a bounded denominator.  Up to 0.60.1 `numeric::best_rational_approx` divides by
/// zero (a panic in a release build) for a bound of 0.
///
/// Oracle: Python `Fraction(math.pi).limit_denominator(1000) = 355/113`,
/// `Fraction(-math.e).limit_denominator(100) = -193/71`, `Fraction(311, 100).limit_denominator(7) =
/// 22/7`, `Fraction(1, 2).limit_denominator(1) = 0`, `Fraction(5, 4).limit_denominator(2) = 1`.
#[test]
fn best_approximations() {
    use std::f64::consts::{E, PI};
    let approx = |x: f64, max| Rational::from_f64_approx(x, max).unwrap();
    assert_eq!(approx(PI, 1000), rat("355/113"));
    assert_eq!(approx(-E, 100), rat("-193/71"));
    let best = |s: &str, max: i64| rat(s).best_approximation(&max.into());
    assert_eq!(best("311/100", 7), rat("22/7"));
    // Ties: the smaller denominator, and the integer nearer to zero.
    assert_eq!(best("5/4", 2), rat("1"));
    assert_eq!(best("1/2", 1), rat("0"));
    assert_eq!((best("3/2", 1), best("-3/2", 1)), (rat("1"), rat("-1")));
    assert_eq!(best("311/100", 0), rat("3"));
    assert_eq!(best("311/100", -5), rat("3"));
}

/// A long continued fraction is walked on integers: the ratio of two consecutive Fibonacci numbers of
/// 70,000 bits has 100,000 partial quotients, and the best approximation with a bounded denominator is
/// the ratio of two smaller ones.
///
/// Oracle: the theory of continued fractions (the convergents of `F(n+1)/F(n)` are `F(k+1)/F(k)`).
#[test]
fn a_long_continued_fraction_is_quick() {
    let (mut a, mut b) = (Integer::zero(), Integer::one());
    let mut at_1000 = Rational::zero();
    for k in 0..100_000 {
        if k == 1000 {
            at_1000 = Rational::new(b.clone(), a.clone()).unwrap();
        }
        let next = &a + &b;
        a = std::mem::replace(&mut b, next);
    }
    let golden = Rational::new(b, a).unwrap();
    let timer = CpuTimer::start();
    let best = golden.best_approximation(at_1000.denom());
    timer.assert_within(Duration::from_secs(10), "best_approximation");
    assert_eq!(best, at_1000);
}

// ── Decimal ─────────────────────────────────────────────────────────────────

/// `from_rational` rounds to significant digits, ties to even.
///
/// Oracle: Python `decimal`, `Context(prec=n, rounding=ROUND_HALF_EVEN).divide(p, q)`; the values below
/// are its output.
#[test]
fn decimal_from_rational_values() {
    for (q, digits, want) in [
        ("1/3", 5, "0.33333"),
        ("2/3", 5, "0.66667"),
        ("-22/7", 8, "-3.1428571"),
        ("5/2", 1, "2"),
        ("7/2", 1, "4"),
        ("49998/5", 4, "1E+4"),
        ("1/1180591620717411303424", 12, "8.47032947254E-22"),
        ("10000000000000000000000005", 25, "1E+25"),
        (
            "10000000000000000000000015",
            25,
            "1.000000000000000000000002E+25",
        ),
        ("123456789", 3, "1.23E+8"),
        ("1/10000000000000000000000000000000000000000", 3, "1E-40"),
        ("-1/6", 20, "-0.16666666666666666667"),
    ] {
        assert_eq!(
            Decimal::from_rational(&rat(q), digits).unwrap(),
            dec(want),
            "{q}"
        );
    }
    assert!(Decimal::from_rational(&rat("1/3"), 0).is_err());
    assert!(Decimal::from_rational(&rat("1/3"), u32::MAX).is_err());
    assert!(
        Decimal::from_rational(&Rational::zero(), 5)
            .unwrap()
            .is_zero()
    );
}

/// `Decimal` prints a number as `eval_decimal` prints it: the layout rule of the library's decimals
/// (plain up to six zeros after the digits and from `0.0001`, `d.ddde±x` outside).
///
/// Oracle: `Context::decimal_str(s)?.eval_decimal(n)` with `n` the number of significant digits.
#[test]
fn decimals_print_as_eval_decimal_does() {
    let ctx = Context::new();
    for digits in [
        "1",
        "7",
        "12",
        "105",
        "123456789",
        "98765432109876543210987",
    ] {
        for exponent in (-40..=20).chain([-400, -101, 99, 300]) {
            for sign in ["", "-"] {
                let s = format!("{sign}{digits}e{exponent}");
                let printed = ctx
                    .decimal_str(&s)
                    .unwrap()
                    .eval_decimal(digits.len() as u32);
                assert_eq!(dec(&s).to_string(), printed.unwrap(), "{s}");
            }
        }
    }
    assert_eq!(dec("0e7").to_string(), "0");
    assert_eq!(
        format!("{:+} {:>8} {:08}", dec("1.5"), dec("-1.5"), dec("-1.5")),
        "+1.5     -1.5 -00001.5"
    );
}

/// A decimal with a huge exponent is an ordinary object: it is read, printed, compared and converted to
/// `f64` without its power of ten, and the exact fraction is refused with an error.  (Up to 0.57
/// `Context::decimal_str("1e999999999")` formed `10^999999999`.)
///
/// Oracle: the order and the magnitudes are read off the literals.
#[test]
fn huge_decimal_exponents_are_not_multiplied_out() {
    let timer = CpuTimer::start();
    let huge = dec("-1.25e9000000000000000000");
    assert_eq!(huge.magnitude(), Some(9_000_000_000_000_000_000));
    assert_eq!(huge.to_string(), "-1.25e9000000000000000000");
    assert_eq!(dec(&huge.to_string()), huge);
    assert!(huge < dec("-1.2499e9000000000000000000"));
    assert!(huge < dec("-9e8999999999999999999"));
    assert!(dec("1e-9000000000000000000") > Decimal::default());
    assert_eq!(huge.to_f64(), f64::NEG_INFINITY);
    assert_eq!(
        dec("-1e-9000000000000000000").to_f64().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert!(huge.to_rational().is_err());
    assert!(dec("1e-9000000000000000000").to_rational().is_err());
    // Exponents that do not fit are refused, in the literal and in the value.
    for bad in [
        "1e9223372036854775808",
        "12e9223372036854775807",
        "0.1e-9223372036854775808",
    ] {
        assert!(Decimal::from_str(bad).is_err(), "{bad}");
    }
    timer.assert_within(Duration::from_secs(1), "decimals with huge exponents");
}

/// The zeros at the end of a long integer are found with few divisions, and the exact fraction at a
/// large exponent is formed promptly.
///
/// Oracle: the literal `1e200000`.
#[test]
fn many_trailing_zeros_are_quick() {
    let power = Integer::from(10).pow(200_000);
    let timer = CpuTimer::start();
    let d = Decimal::from(power.clone());
    assert_eq!((d.coefficient(), d.exponent()), (&Integer::one(), 200_000));
    assert_eq!(d, dec("1e200000"));
    assert_eq!(d.to_rational().unwrap(), Rational::from(power));
    timer.assert_within(Duration::from_secs(10), "10^200000 as a Decimal and back");
}

/// Text that is not a decimal number is refused, with the text in the message.
///
/// Oracle: `f64::from_str` refuses the same strings.
#[test]
fn decimal_refuses_other_text() {
    for bad in [
        "", ".", "-", "+.", "e5", "1e", "1e+", "1.2.3", "--1", "1e5.5", "1/2", " 1", "1 ", "1_000",
        "0x1p3",
    ] {
        let error = Decimal::from_str(bad).unwrap_err().to_string();
        assert!(error.contains(&format!("{bad:?}")), "{error}");
        assert!(bad.parse::<f64>().is_err(), "{bad:?}");
    }
    for good in [".5", "5.", "+5", "5E0", "05.0e-0"] {
        assert_eq!(dec(good).to_f64(), good.parse::<f64>().unwrap());
    }
}

// ── Complex64 ───────────────────────────────────────────────────────────────

/// A quotient whose divisor has a square beyond the range of `f64` is right.  The type it replaces,
/// `num_complex::Complex64`, returns `0` for the first and `NaN` for the second.
///
/// Oracle: `1/(1+i) = (1−i)/2`, scaled by a power of ten; SciPy/NumPy
/// `1/(1e200+1e200j) = 5e-201-5e-201j`.
#[test]
fn complex_quotients_beyond_the_square_root_of_the_range() {
    let near = |z: Complex64, re: f64, im: f64| {
        assert!(
            (z.re / re - 1.0).abs() < 1e-15 && (z.im / im - 1.0).abs() < 1e-15,
            "{z:?}"
        );
    };
    near(1.0 / Complex64::new(1e200, 1e200), 5e-201, -5e-201);
    near(
        Complex64::new(1e-200, 0.0) / Complex64::new(1e-200, 1e-200),
        0.5,
        -0.5,
    );
    near(
        Complex64::new(1e300, 1e300) / Complex64::new(1e300, -2e300),
        -0.2,
        0.6,
    );
}

// ── Text and serde ──────────────────────────────────────────────────────────

/// The serde form of the exact types is a string (a JSON number would lose digits), and that of
/// `Complex64` a record; a JSON number is refused for an exact type.
///
/// Oracle: the JSON text written out.
#[test]
fn serde_forms() {
    fn round_trip<T: Serialize + DeserializeOwned + PartialEq + Debug>(value: T, json: &str) {
        assert_eq!(serde_json::to_string(&value).unwrap(), json);
        assert_eq!(serde_json::from_str::<T>(json).unwrap(), value);
        // From an owned value too, where the text is not borrowed from the input.
        let tree = serde_json::to_value(&value).unwrap();
        assert_eq!(serde_json::from_value::<T>(tree).unwrap(), value);
    }
    round_trip(
        int("-123456789012345678901234567890"),
        "\"-123456789012345678901234567890\"",
    );
    round_trip(rat("-3/2"), "\"-3/2\"");
    round_trip(dec("-0.0025"), "\"-0.0025\"");
    round_trip(Complex64::new(3.0, -0.5), "{\"re\":3.0,\"im\":-0.5}");
    let error = serde_json::from_str::<Integer>("12")
        .unwrap_err()
        .to_string();
    assert!(error.contains("an integer as a decimal string"), "{error}");
    assert!(serde_json::from_str::<Rational>("0.5").is_err());
    assert!(serde_json::from_str::<Rational>("\"1/0\"").is_err());
    assert!(serde_json::from_str::<Decimal>("\"1,5\"").is_err());
}
