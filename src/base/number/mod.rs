//! The library's own number types: [`Integer`], an arbitrary-precision
//! integer; [`Rational`], a fraction of two of them in lowest terms;
//! [`Decimal`], an exact decimal number; [`Complex64`], a pair of `f64`.
//!
//! They are the numbers of the whole crate, so that no type of another crate
//! has to stand in a signature.  Until 0.65 those were `num_bigint::BigInt`
//! and `num_rational::Ratio<BigInt>`, of crates still at version 0.4.
//! [`Integer`] wraps the same big-integer backend privately and forwards to
//! it.  [`Rational`] is code of this crate: two `Integer`s and the
//! gcd-saving sums and products of the hot paths (`base/numeric.rs`), behind the operators.  [`Decimal`] is the public form of
//! `evalf`'s internal decimal.  Everything is property-tested against the
//! types it replaces (`tests/proptests/proptest_number_types.rs`).
//!
//! # What is the same as the old types, and what is not
//!
//! | | `BigInt` / `Ratio<BigInt>` | [`Integer`] / [`Rational`] |
//! |---|---|---|
//! | values, `==`, order, `Display`, parsing, `to_f64` rounding | | identical (property-tested) |
//! | representation of a rational | lowest terms, positive denominator, unless built with `new_raw` | always: no unchecked public constructor |
//! | `Hash` of a rational | the partial quotients of the continued fraction (equal for unreduced forms) | the two parts; equal values still hash alike, the hash *values* differ |
//! | zero denominator | `Ratio::new(1, 0)` panics | [`Rational::new`] returns `Err` |
//! | reciprocal, negative power of zero | panic | [`Rational::recip`], [`Rational::checked_pow`] return `None`; [`Rational::pow`] takes a `u32` |
//! | roots | `sqrt`, `nth_root` panic where there is none | [`Integer::sqrt`], [`Integer::nth_root`] return `None` |
//! | `==`, `<` with a primitive integer, or between the two | not there | by value: `n == 3`, `0 < q`, `q == n` |
//! | division by zero with `/` | panics inside the foreign crate | panics in the backend's integer division |
//! | `floor`, `ceil`, `round`, `trunc` | a `Ratio` with denominator 1 | an [`Integer`] |
//! | `to_integer` | truncates | `Some` only for an integer; [`Rational::trunc`] truncates |
//! | `to_f64` | `Option<f64>`, never `None` | `f64` |
//! | `Debug` of a rational | `Ratio { numer: 3, denom: 2 }` | `3/2` |
//! | a bad radix in `from_str_radix` | panics | `Err` |
//! | `Default` of a rational | `0/1` | `0/1`, written by hand: a derived one would be `0/0` |
//!
//! # Small numbers
//!
//! Most numbers of a computer-algebra system fit a machine word.  The
//! backend keeps a value below `2⁶⁴` inline, so neither type allocates for
//! such values, and [`Rational`]'s `+ − · /` and comparison of operands
//! whose four parts fit an `i64` run in `i128` arithmetic with word gcds
//! and never enter the backend.

mod compare;
mod complex64;
mod complex_functions;
mod decimal;
mod gcd;
mod integer;
mod ops;
mod rational;

pub use complex64::Complex64;
pub use decimal::Decimal;
pub use integer::Integer;
pub use rational::Rational;

/// The result of an extended gcd of `a` and `b`: `gcd = x·a + y·b`.
///
/// # Examples
///
/// ```
/// use symplex::num::{ExtendedGcd, Integer};
///
/// let (a, b) = (Integer::from(240), Integer::from(46));
/// let ExtendedGcd { gcd, x, y } = a.extended_gcd(&b);
/// assert_eq!(gcd, Integer::from(2));
/// assert_eq!(x * a + y * b, gcd);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtendedGcd<T> {
    /// The greatest common divisor.
    pub gcd: T,
    /// The cofactor of the first operand.
    pub x: T,
    /// The cofactor of the second operand.
    pub y: T,
}

/// The result of a division with remainder of `a` by `b`:
/// `a = quotient·b + remainder`.
///
/// # Examples
///
/// ```
/// use symplex::num::{DivRem, Integer};
///
/// let (a, b) = (Integer::from(17), Integer::from(5));
/// let DivRem { quotient, remainder } = a.checked_div_rem(&b).unwrap();
/// assert_eq!(quotient, Integer::from(3));
/// assert_eq!(quotient * b + remainder, a);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DivRem<T> {
    /// The quotient, rounded as the method that returned it says.
    pub quotient: T,
    /// What the quotient leaves over.
    pub remainder: T,
}

/// The two parts of a [`Rational`], owned: see [`Rational::into_parts`].
///
/// # Examples
///
/// ```
/// use symplex::num::{Integer, Rational, RationalParts};
///
/// let q = Rational::new(6, -4).unwrap();
/// let RationalParts { numer, denom } = q.into_parts();
/// assert_eq!((numer, denom), (Integer::from(-3), Integer::from(2)));
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RationalParts {
    /// The numerator, which carries the sign.
    pub numer: Integer,
    /// The denominator, positive and coprime to the numerator.
    pub denom: Integer,
}
