//! [`Integer`]: the crate's arbitrary-precision integer.

use std::cmp::Ordering;
use std::fmt;
use std::ops::{
    Add, AddAssign, Div, DivAssign, Mul, MulAssign, Rem, RemAssign, Shl, ShlAssign, Shr, ShrAssign,
    Sub, SubAssign,
};
use std::str::FromStr;

use num_bigint::{BigInt, BigUint, Sign};
use num_integer::Integer as _;
use num_traits::{FromPrimitive as _, Num, One, Pow, Signed, ToPrimitive, Zero};

use super::gcd::gcd_backend;
use super::ops::{number_ops, serde_as_text};
use super::{DivRem, ExtendedGcd};
use crate::base::errors::SymplexError;

/// `to_i8`, …: the conversions that differ in nothing but the type.
macro_rules! integer_to_primitive {
    ($($(#[$doc:meta])* $to:ident -> $t:ident;)+) => {$(
        $(#[$doc])*
        #[inline]
        #[must_use]
        pub fn $to(&self) -> Option<$t> {
            self.0.$to()
        }
    )+};
}

/// An arbitrary-precision integer.
///
/// It has the operators of Rust's primitive integers, `+ - * / %` and their
/// assigning forms, between two `Integer`s and between an `Integer` and any
/// primitive integer on either side, by value and by reference, and the shifts
/// `<<`, `>>` by any primitive integer (`>>` rounds toward `-∞`; **a negative
/// distance panics**).  Nothing overflows.  A value below `2⁶⁴` in magnitude takes no heap allocation.
///
/// `/` and `%` round toward zero and **panic on a zero divisor**, as Rust's
/// primitive integers do.  [`checked_div`](Self::checked_div) and the other
/// `checked_` methods return `None` instead.
///
/// `==` and `<` compare with every primitive integer, too: `n == 3`, `0 < n`.
///
/// Because a literal may have any of the twelve primitive types, a method
/// called directly on such a result needs the literal's type: `(&n +
/// 1_i64).to_string()`.
///
/// The three ways to round a quotient, for `-7` and `2`:
///
/// | quotient, remainder | rounds | `-7`, `2` | both at once, `None` for a zero divisor |
/// |---|---|---|---|
/// | `/`, `%` | toward zero | `-3`, `-1` | [`checked_div_rem`](Self::checked_div_rem) |
/// | [`div_floor`](Self::div_floor), [`mod_floor`](Self::mod_floor) | toward `-∞` | `-4`, `1` | [`checked_div_mod_floor`](Self::checked_div_mod_floor) |
/// | [`div_euclid`](Self::div_euclid), [`rem_euclid`](Self::rem_euclid) | so that the remainder is `≥ 0` | `-4`, `1` | [`checked_div_rem_euclid`](Self::checked_div_rem_euclid) |
///
/// # Text
///
/// `Display` and `Debug` print the decimal digits; `{:x}`, `{:X}`, `{:o}`
/// and `{:b}` print the digits of `|self|` after a sign (there is no width
/// at which a two's complement would end).  `FromStr` reads an optional
/// sign and decimal digits, with `_` allowed after the first digit as in a
/// Rust literal, and no whitespace.  The serde form is the decimal string.
///
/// # Other big-integer types
///
/// [`to_signed_bytes_le`](Self::to_signed_bytes_le) and
/// [`from_signed_bytes_le`](Self::from_signed_bytes_le) exchange values with
/// any other big-integer library.  With `num-bigint`, whose methods have the
/// same names, a number comes in as
/// `Integer::from_signed_bytes_le(&b.to_signed_bytes_le())` and goes out as
/// `BigInt::from_signed_bytes_le(&n.to_signed_bytes_le())`; its decimal text
/// does as well.
///
/// # Examples
///
/// ```
/// use symplex::num::Integer;
///
/// let n: Integer = "123456789012345678901234567890".parse().unwrap();
/// assert_eq!((&n * &n).to_string(), "15241578753238836750495351562536198787501905199875019052100");
/// assert_eq!(2 * &n - &n, n);
/// assert_eq!((&n + 1_i64).to_string(), "123456789012345678901234567891");
/// assert_eq!(Integer::from(-7) / 2, Integer::from(-3));
/// assert_eq!(i64::try_from(&Integer::from(42)).unwrap(), 42);
/// assert!(i64::try_from(&n).is_err());
/// assert_eq!(format!("{:#x}", Integer::from(-255)), "-0xff");
/// ```
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Integer(pub(super) BigInt);

impl Integer {
    /// `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::zero(), Integer::from(0));
    /// ```
    #[inline]
    #[must_use]
    pub fn zero() -> Integer {
        Integer(BigInt::zero())
    }

    /// `1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::one(), Integer::from(1));
    /// ```
    #[inline]
    #[must_use]
    pub fn one() -> Integer {
        Integer(BigInt::one())
    }

    /// Whether the value is `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert!(Integer::from(0).is_zero());
    /// assert!(!Integer::from(-1).is_zero());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    /// Whether the value is `1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert!(Integer::from(1).is_one());
    /// assert!(!Integer::from(-1).is_one());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_one(&self) -> bool {
        self.0.is_one()
    }

    /// Whether the value is `> 0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert!(Integer::from(3).is_positive());
    /// assert!(!Integer::from(0).is_positive());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_positive(&self) -> bool {
        self.0.is_positive()
    }

    /// Whether the value is `< 0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert!(Integer::from(-3).is_negative());
    /// assert!(!Integer::from(0).is_negative());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_negative(&self) -> bool {
        self.0.is_negative()
    }

    /// Whether the value is even.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert!(Integer::from(-4).is_even());
    /// assert!(Integer::from(0).is_even());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_even(&self) -> bool {
        self.0.is_even()
    }

    /// Whether the value is odd.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert!(Integer::from(-3).is_odd());
    /// assert!(!Integer::from(0).is_odd());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_odd(&self) -> bool {
        self.0.is_odd()
    }

    /// The sign: `-1`, `0` or `1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(-12).signum(), Integer::from(-1));
    /// assert_eq!(Integer::from(0).signum(), Integer::from(0));
    /// ```
    #[inline]
    #[must_use]
    pub fn signum(&self) -> Integer {
        Integer(self.0.signum())
    }

    /// The absolute value.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(i64::MIN).abs().to_string(), "9223372036854775808");
    /// ```
    #[inline]
    #[must_use]
    pub fn abs(&self) -> Integer {
        Integer(self.0.abs())
    }

    /// The number of binary digits of `|self|`; `0` for the value `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(255).bits(), 8);
    /// assert_eq!(Integer::from(-256).bits(), 9);
    /// assert_eq!(Integer::from(0).bits(), 0);
    /// ```
    #[inline]
    #[must_use]
    pub fn bits(&self) -> u64 {
        self.0.bits()
    }

    /// `self` to the power `exp`; `0⁰ = 1`.
    ///
    /// The result has about `bits() · exp` binary digits and is computed whatever
    /// its size: bound `exp` first when it comes from outside.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(2).pow(100).to_string(), "1267650600228229401496703205376");
    /// assert_eq!(Integer::from(0).pow(0), Integer::from(1));
    /// ```
    #[inline]
    #[must_use]
    pub fn pow(&self, exp: u32) -> Integer {
        Integer(BigInt::pow(&self.0, exp))
    }

    /// The square root, rounded down; `None` for a negative number.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(99).sqrt(), Some(Integer::from(9)));
    /// assert_eq!(Integer::from(-1).sqrt(), None);
    /// ```
    #[inline]
    #[must_use]
    pub fn sqrt(&self) -> Option<Integer> {
        (!self.is_negative()).then(|| self.floor_sqrt())
    }

    /// The `n`-th root, rounded toward zero; `None` where there is no real
    /// one: `n = 0`, or an even `n` and a negative number.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(1000).nth_root(3), Some(Integer::from(10)));
    /// assert_eq!(Integer::from(-30).nth_root(3), Some(Integer::from(-3)));
    /// assert_eq!(Integer::from(-16).nth_root(4), None);
    /// assert_eq!(Integer::from(16).nth_root(0), None);
    /// ```
    #[inline]
    #[must_use]
    pub fn nth_root(&self, n: u32) -> Option<Integer> {
        let real = n != 0 && (n % 2 == 1 || !self.is_negative());
        real.then(|| self.trunc_root(n))
    }

    /// Is this `2ᵏ` with `k ≥ 0`?
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert!(Integer::from(1).is_power_of_two());
    /// assert!(Integer::from(2).pow(200).is_power_of_two());
    /// assert!(!Integer::from(0).is_power_of_two());
    /// assert!(!Integer::from(-4).is_power_of_two());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_power_of_two(&self) -> bool {
        self.is_positive() && self.0.trailing_zeros() == Some(self.bits() - 1)
    }

    /// How often `2` divides this number; `None` for `0`, which every power
    /// of two divides.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(-40).trailing_zeros(), Some(3));
    /// assert_eq!(Integer::from(0).trailing_zeros(), None);
    /// ```
    #[inline]
    #[must_use]
    pub fn trailing_zeros(&self) -> Option<u64> {
        self.0.trailing_zeros()
    }

    /// The greatest common divisor, never negative; `gcd(0, 0) = 0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(-12).gcd(&Integer::from(18)), Integer::from(6));
    /// assert_eq!(Integer::from(0).gcd(&Integer::from(-5)), Integer::from(5));
    /// ```
    #[inline]
    #[must_use]
    pub fn gcd(&self, other: &Integer) -> Integer {
        Integer(gcd_backend(&self.0, &other.0))
    }

    /// The least common multiple, never negative; `0` when either value is `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(-4).lcm(&Integer::from(6)), Integer::from(12));
    /// assert_eq!(Integer::from(0).lcm(&Integer::from(6)), Integer::from(0));
    /// ```
    #[inline]
    #[must_use]
    pub fn lcm(&self, other: &Integer) -> Integer {
        if self.is_zero() || other.is_zero() {
            return Integer::zero();
        }
        let g = gcd_backend(&self.0, &other.0);
        Integer((&self.0 / g * &other.0).abs())
    }

    /// The greatest common divisor `gcd ≥ 0` with cofactors `x` and `y`:
    /// `gcd = x·self + y·other`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// let (a, b) = (Integer::from(240), Integer::from(46));
    /// let e = a.extended_gcd(&b);
    /// assert_eq!(e.gcd, Integer::from(2));
    /// assert_eq!(&e.x * &a + &e.y * &b, e.gcd);
    /// ```
    #[inline]
    #[must_use]
    pub fn extended_gcd(&self, other: &Integer) -> ExtendedGcd<Integer> {
        let e = self.0.extended_gcd(&other.0);
        ExtendedGcd {
            gcd: Integer(e.gcd),
            x: Integer(e.x),
            y: Integer(e.y),
        }
    }

    /// `self / divisor`, rounded toward zero; `None` for a zero divisor.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// let n = Integer::from(-7);
    /// assert_eq!(n.checked_div(&Integer::from(2)), Some(Integer::from(-3)));
    /// assert_eq!(n.checked_div(&Integer::from(0)), None);
    /// ```
    #[must_use]
    pub fn checked_div(&self, divisor: &Integer) -> Option<Integer> {
        (!divisor.is_zero()).then(|| self / divisor)
    }

    /// `self % divisor`, with the sign of `self`; `None` for a zero divisor.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// let n = Integer::from(-7);
    /// assert_eq!(n.checked_rem(&Integer::from(2)), Some(Integer::from(-1)));
    /// assert_eq!(n.checked_rem(&Integer::from(0)), None);
    /// ```
    #[must_use]
    pub fn checked_rem(&self, divisor: &Integer) -> Option<Integer> {
        (!divisor.is_zero()).then(|| self % divisor)
    }

    /// Quotient and remainder of `/` and `%` in one division; `None` for a zero
    /// divisor.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// let d = Integer::from(-7).checked_div_rem(&Integer::from(2)).unwrap();
    /// assert_eq!((d.quotient, d.remainder), (Integer::from(-3), Integer::from(-1)));
    /// assert!(Integer::from(-7).checked_div_rem(&Integer::from(0)).is_none());
    /// ```
    #[must_use]
    pub fn checked_div_rem(&self, divisor: &Integer) -> Option<DivRem<Integer>> {
        (!divisor.is_zero()).then(|| DivRem::wrap(self.0.div_rem(&divisor.0)))
    }

    /// The quotient rounded toward `-∞`.
    ///
    /// # Panics
    ///
    /// Panics on a zero divisor, as `/` does; [`checked_div_mod_floor`](Self::checked_div_mod_floor) does not.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(-7).div_floor(&Integer::from(2)), Integer::from(-4));
    /// assert_eq!(Integer::from(7).div_floor(&Integer::from(-2)), Integer::from(-4));
    /// ```
    #[inline]
    #[must_use]
    pub fn div_floor(&self, divisor: &Integer) -> Integer {
        Integer(self.0.div_floor(&divisor.0))
    }

    /// The remainder of [`div_floor`](Self::div_floor): `0`, or of the divisor's
    /// sign.
    ///
    /// # Panics
    ///
    /// Panics on a zero divisor, as `%` does; [`checked_div_mod_floor`](Self::checked_div_mod_floor) does not.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(-7).mod_floor(&Integer::from(2)), Integer::from(1));
    /// assert_eq!(Integer::from(7).mod_floor(&Integer::from(-2)), Integer::from(-1));
    /// ```
    #[inline]
    #[must_use]
    pub fn mod_floor(&self, divisor: &Integer) -> Integer {
        Integer(self.0.mod_floor(&divisor.0))
    }

    /// [`div_floor`](Self::div_floor) and [`mod_floor`](Self::mod_floor) in one
    /// division; `None` for a zero divisor.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// let d = Integer::from(7).checked_div_mod_floor(&Integer::from(-2)).unwrap();
    /// assert_eq!((d.quotient, d.remainder), (Integer::from(-4), Integer::from(-1)));
    /// assert!(Integer::from(7).checked_div_mod_floor(&Integer::from(0)).is_none());
    /// ```
    #[must_use]
    pub fn checked_div_mod_floor(&self, divisor: &Integer) -> Option<DivRem<Integer>> {
        (!divisor.is_zero()).then(|| DivRem::wrap(self.0.div_mod_floor(&divisor.0)))
    }

    /// The quotient of Euclidean division, whose remainder is never negative, as
    /// `i64::div_euclid`.
    ///
    /// # Panics
    ///
    /// Panics on a zero divisor, as `/` does; [`checked_div_rem_euclid`](Self::checked_div_rem_euclid) does not.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(-7).div_euclid(&Integer::from(2)), Integer::from(-4));
    /// assert_eq!(Integer::from(7).div_euclid(&Integer::from(-2)), Integer::from(-3));
    /// ```
    #[must_use]
    pub fn div_euclid(&self, divisor: &Integer) -> Integer {
        self.euclid(divisor).quotient
    }

    /// The remainder of Euclidean division, in `0 .. |divisor|`, as
    /// `i64::rem_euclid`.
    ///
    /// # Panics
    ///
    /// Panics on a zero divisor, as `%` does; [`checked_div_rem_euclid`](Self::checked_div_rem_euclid) does not.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(-7).rem_euclid(&Integer::from(2)), Integer::from(1));
    /// assert_eq!(Integer::from(7).rem_euclid(&Integer::from(-2)), Integer::from(1));
    /// ```
    #[must_use]
    pub fn rem_euclid(&self, divisor: &Integer) -> Integer {
        self.euclid(divisor).remainder
    }

    /// [`div_euclid`](Self::div_euclid) and [`rem_euclid`](Self::rem_euclid) in
    /// one division; `None` for a zero divisor.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// let d = Integer::from(7).checked_div_rem_euclid(&Integer::from(-2)).unwrap();
    /// assert_eq!((d.quotient, d.remainder), (Integer::from(-3), Integer::from(1)));
    /// assert!(Integer::from(7).checked_div_rem_euclid(&Integer::from(0)).is_none());
    /// ```
    #[must_use]
    pub fn checked_div_rem_euclid(&self, divisor: &Integer) -> Option<DivRem<Integer>> {
        (!divisor.is_zero()).then(|| self.euclid(divisor))
    }

    /// Whether `self` is a multiple of `other`; of `0`, only `0` is.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert!(Integer::from(-12).is_multiple_of(&Integer::from(4)));
    /// assert!(!Integer::from(5).is_multiple_of(&Integer::from(0)));
    /// assert!(Integer::from(0).is_multiple_of(&Integer::from(0)));
    /// ```
    #[must_use]
    pub fn is_multiple_of(&self, other: &Integer) -> bool {
        self.0.is_multiple_of(&other.0)
    }

    /// The value as an `i64`, if it fits.  (Every primitive integer type has
    /// `TryFrom<&Integer>` too, with an error that says so.)
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(42).to_i64(), Some(42));
    /// assert_eq!(Integer::from(u64::MAX).to_i64(), None);
    /// ```
    #[inline]
    #[must_use]
    pub fn to_i64(&self) -> Option<i64> {
        self.0.to_i64()
    }

    /// The value as a `u64`, if it fits.  (Every primitive integer type has
    /// `TryFrom<&Integer>` too, with an error that says so.)
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(42).to_u64(), Some(42));
    /// assert_eq!(Integer::from(-1).to_u64(), None);
    /// ```
    #[inline]
    #[must_use]
    pub fn to_u64(&self) -> Option<u64> {
        self.0.to_u64()
    }

    /// The value as an `i128`, if it fits.  (Every primitive integer type has
    /// `TryFrom<&Integer>` too, with an error that says so.)
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(42).to_i128(), Some(42));
    /// assert_eq!(Integer::from(u128::MAX).to_i128(), None);
    /// ```
    #[inline]
    #[must_use]
    pub fn to_i128(&self) -> Option<i128> {
        self.0.to_i128()
    }

    /// The value as a `usize`, if it fits.  (Every primitive integer type has
    /// `TryFrom<&Integer>` too, with an error that says so.)
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(42).to_usize(), Some(42));
    /// assert_eq!(Integer::from(-1).to_usize(), None);
    /// ```
    #[inline]
    #[must_use]
    pub fn to_usize(&self) -> Option<usize> {
        self.0.to_usize()
    }

    integer_to_primitive! {
        /// The value as `i8`, if it fits.  (Every primitive integer type has
        /// `TryFrom<&Integer>` too, with an error that says so.)
        ///
        /// # Examples
        ///
        /// ```
        /// use symplex::num::Integer;
        ///
        /// assert_eq!(Integer::from(127_i8).to_i8(), Some(127));
        /// assert_eq!(Integer::from(128).to_i8(), None);
        /// ```
        to_i8 -> i8;
        /// The value as `i16`, if it fits.  (Every primitive integer type has
        /// `TryFrom<&Integer>` too, with an error that says so.)
        ///
        /// # Examples
        ///
        /// ```
        /// use symplex::num::Integer;
        ///
        /// assert_eq!(Integer::from(32767_i16).to_i16(), Some(32767));
        /// assert_eq!(Integer::from(32768).to_i16(), None);
        /// ```
        to_i16 -> i16;
        /// The value as `i32`, if it fits.  (Every primitive integer type has
        /// `TryFrom<&Integer>` too, with an error that says so.)
        ///
        /// # Examples
        ///
        /// ```
        /// use symplex::num::Integer;
        ///
        /// assert_eq!(Integer::from(2147483647_i32).to_i32(), Some(2147483647));
        /// assert_eq!(Integer::from(2147483648_i64).to_i32(), None);
        /// ```
        to_i32 -> i32;
        /// The value as `isize`, if it fits.  (Every primitive integer type has
        /// `TryFrom<&Integer>` too, with an error that says so.)
        ///
        /// # Examples
        ///
        /// ```
        /// use symplex::num::Integer;
        ///
        /// assert_eq!(Integer::from(-1_isize).to_isize(), Some(-1));
        /// assert_eq!(Integer::from(170141183460469231731687303715884105727_i128).to_isize(), None);
        /// ```
        to_isize -> isize;
        /// The value as `u8`, if it fits.  (Every primitive integer type has
        /// `TryFrom<&Integer>` too, with an error that says so.)
        ///
        /// # Examples
        ///
        /// ```
        /// use symplex::num::Integer;
        ///
        /// assert_eq!(Integer::from(255_u8).to_u8(), Some(255));
        /// assert_eq!(Integer::from(-1).to_u8(), None);
        /// ```
        to_u8 -> u8;
        /// The value as `u16`, if it fits.  (Every primitive integer type has
        /// `TryFrom<&Integer>` too, with an error that says so.)
        ///
        /// # Examples
        ///
        /// ```
        /// use symplex::num::Integer;
        ///
        /// assert_eq!(Integer::from(65535_u16).to_u16(), Some(65535));
        /// assert_eq!(Integer::from(-1).to_u16(), None);
        /// ```
        to_u16 -> u16;
        /// The value as `u32`, if it fits.  (Every primitive integer type has
        /// `TryFrom<&Integer>` too, with an error that says so.)
        ///
        /// # Examples
        ///
        /// ```
        /// use symplex::num::Integer;
        ///
        /// assert_eq!(Integer::from(4294967295_u32).to_u32(), Some(4294967295));
        /// assert_eq!(Integer::from(-1).to_u32(), None);
        /// ```
        to_u32 -> u32;
        /// The value as `u128`, if it fits.  (Every primitive integer type has
        /// `TryFrom<&Integer>` too, with an error that says so.)
        ///
        /// # Examples
        ///
        /// ```
        /// use symplex::num::Integer;
        ///
        /// assert_eq!(Integer::from(340282366920938463463374607431768211455_u128).to_u128(), Some(340282366920938463463374607431768211455));
        /// assert_eq!(Integer::from(-1).to_u128(), None);
        /// ```
        to_u128 -> u128;
    }

    /// The nearest `f64`, ties to even; `±∞` beyond the range.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(3).to_f64(), 3.0);
    /// // 2⁵³ + 1 lies between two doubles:
    /// assert_eq!(Integer::from(9007199254740993_i64).to_f64(), 9007199254740992.0);
    /// assert_eq!(Integer::from(-10).pow(309).to_f64(), f64::NEG_INFINITY);
    /// ```
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        // The backend's conversion always answers; were that to change, NaN
        // says so where a made-up finite value would not.
        self.0.to_f64().unwrap_or(f64::NAN)
    }

    /// Reads digits in base `radix` (`2..=36`, letters of either case) with an
    /// optional sign and `_` allowed after the first digit.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] for a radix outside `2..=36`, no digits,
    /// or a character that is not a digit of the base.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from_str_radix("-FF", 16).unwrap(), Integer::from(-255));
    /// assert!(Integer::from_str_radix("12", 2).is_err());
    /// assert!(Integer::from_str_radix("12", 37).is_err());
    /// ```
    pub fn from_str_radix(s: &str, radix: u32) -> Result<Integer, SymplexError> {
        let bad =
            |reason: String| SymplexError::invalid_argument("Integer::from_str_radix", reason);
        if !(2..=36).contains(&radix) {
            return Err(bad(format!("the radix {radix} is outside 2..=36")));
        }
        BigInt::from_str_radix(s, radix)
            .map(Integer)
            .map_err(|e| bad(e.to_string()))
    }

    /// The digits in base `radix`, lower case, after a `-` for a negative value.
    ///
    /// # Panics
    ///
    /// Panics for a radix outside `2..=36`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(-255).to_string_radix(16), "-ff");
    /// assert_eq!(Integer::from(35).to_string_radix(36), "z");
    /// ```
    #[must_use]
    pub fn to_string_radix(&self, radix: u32) -> String {
        self.0.to_str_radix(radix)
    }

    /// The two's-complement bytes, least significant first, as few as hold the
    /// value and its sign (one byte for `0`).
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from(-2).to_signed_bytes_le(), [0xfe]);
    /// assert_eq!(Integer::from(128).to_signed_bytes_le(), [0x80, 0x00]);
    /// ```
    #[must_use]
    pub fn to_signed_bytes_le(&self) -> Vec<u8> {
        self.0.to_signed_bytes_le()
    }

    /// The integer with the two's-complement bytes `bytes`, least significant
    /// first; `0` for no bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Integer;
    ///
    /// assert_eq!(Integer::from_signed_bytes_le(&[0xfe]), Integer::from(-2));
    /// assert_eq!(Integer::from_signed_bytes_le(&1000_i64.to_le_bytes()), Integer::from(1000));
    /// ```
    #[must_use]
    pub fn from_signed_bytes_le(bytes: &[u8]) -> Integer {
        Integer(BigInt::from_signed_bytes_le(bytes))
    }

    /// Euclidean division; a zero divisor panics in the backend's division.
    fn euclid(&self, divisor: &Integer) -> DivRem<Integer> {
        let (q, r) = self.0.div_rem(&divisor.0);
        DivRem::wrap(if !r.is_negative() {
            (q, r)
        } else if divisor.is_positive() {
            (q - 1, r + &divisor.0)
        } else {
            (q + 1, r - &divisor.0)
        })
    }

    // For `number_ops!`.

    #[inline]
    fn neg_owned(a: Integer) -> Integer {
        Integer(-a.0)
    }
}

/// What the crate needs beyond the public list: the conversions to and from
/// the backend's type (no `From` impl: a trait impl is public and would name
/// the foreign type) and the modular power behind `ntheory`.
#[allow(
    dead_code,
    reason = "for the crate's own use of the number types (package N2)"
)]
impl Integer {
    /// The wrapped backend integer.
    #[inline]
    pub(crate) fn from_backend(n: BigInt) -> Integer {
        Integer(n)
    }

    /// The backend integer.
    #[inline]
    pub(crate) fn into_backend(self) -> BigInt {
        self.0
    }

    /// The backend integer, borrowed.
    #[inline]
    pub(crate) fn as_backend(&self) -> &BigInt {
        &self.0
    }

    /// `self^exp mod modulus`, with the modulus's sign, for `exp ≥ 0` and a
    /// non-zero modulus (the backend panics otherwise: callers check).
    pub(crate) fn modpow(&self, exp: &Integer, modulus: &Integer) -> Integer {
        Integer(self.0.modpow(&exp.0, &modulus.0))
    }

    /// The order against `0`: the sign, without building a zero.
    #[inline]
    pub(crate) fn cmp_zero(&self) -> Ordering {
        self.0.sign().cmp(&Sign::NoSign)
    }

    /// `|self|` as the backend's unsigned integer, borrowed.
    #[inline]
    pub(crate) fn magnitude(&self) -> &BigUint {
        self.0.magnitude()
    }

    /// `|self|` in 32-bit digits, the least significant first.
    #[inline]
    pub(crate) fn to_u32_digits(&self) -> Vec<u32> {
        self.0.magnitude().to_u32_digits()
    }

    /// The natural number with this magnitude.
    #[inline]
    pub(crate) fn from_biguint(magnitude: BigUint) -> Integer {
        Integer(BigInt::from(magnitude))
    }

    /// Quotient and remainder of `/` and `%` for a divisor the caller knows
    /// not to be zero (a zero divisor panics, as `/` does).
    #[inline]
    pub(crate) fn div_rem(&self, divisor: &Integer) -> (Integer, Integer) {
        let (q, r) = self.0.div_rem(&divisor.0);
        (Integer(q), Integer(r))
    }

    /// [`div_floor`](Self::div_floor) and [`mod_floor`](Self::mod_floor) at
    /// once, for a divisor the caller knows not to be zero.
    #[inline]
    pub(crate) fn div_mod_floor(&self, divisor: &Integer) -> (Integer, Integer) {
        let (q, r) = self.0.div_mod_floor(&divisor.0);
        (Integer(q), Integer(r))
    }

    /// `self^exp` for an exponent that is a `u64` or a length.
    #[inline]
    pub(crate) fn pow_u64(&self, exp: u64) -> Integer {
        Integer(Pow::pow(&self.0, exp))
    }

    /// `⌈self / divisor⌉` for a divisor the caller knows not to be zero.
    #[inline]
    pub(crate) fn div_ceil(&self, divisor: &Integer) -> Integer {
        Integer(num_integer::Integer::div_ceil(&self.0, &divisor.0))
    }

    /// The 64-bit digits of `|self|`, the least significant first.
    #[inline]
    pub(crate) fn iter_u64_digits(&self) -> num_bigint::U64Digits<'_> {
        self.0.iter_u64_digits()
    }

    /// The integer with this little-endian magnitude, negated if `negative`.
    #[inline]
    pub(crate) fn from_bytes_le(negative: bool, bytes: &[u8]) -> Integer {
        let sign = if negative { Sign::Minus } else { Sign::Plus };
        Integer(BigInt::from_bytes_le(sign, bytes))
    }

    /// The natural number with these digits in base `radix`, the most
    /// significant first; `None` for a digit outside the base.
    #[inline]
    pub(crate) fn from_radix_be(digits: &[u8], radix: u32) -> Option<Integer> {
        BigInt::from_radix_be(Sign::Plus, digits, radix).map(Integer)
    }

    /// `x` rounded toward zero; `None` for NaN and `±∞`.
    #[inline]
    pub(crate) fn from_f64_trunc(x: f64) -> Option<Integer> {
        BigInt::from_f64(x).map(Integer)
    }

    /// Bit `i` of the two's complement.
    #[inline]
    pub(crate) fn bit(&self, i: u64) -> bool {
        self.0.bit(i)
    }

    /// `⌊√self⌋` for `self ≥ 0` (the backend panics for a negative value:
    /// callers check).
    #[inline]
    pub(crate) fn floor_sqrt(&self) -> Integer {
        Integer(self.0.sqrt())
    }

    /// The `n`-th root, rounded toward zero, for `n ≥ 1` and, when `n` is
    /// even, `self ≥ 0` (the backend panics otherwise: callers check).
    #[inline]
    pub(crate) fn trunc_root(&self, n: u32) -> Integer {
        Integer(self.0.nth_root(n))
    }
}

impl DivRem<Integer> {
    #[inline]
    fn wrap((quotient, remainder): (BigInt, BigInt)) -> DivRem<Integer> {
        DivRem {
            quotient: Integer(quotient),
            remainder: Integer(remainder),
        }
    }
}

number_ops!(Integer, neg: Integer::neg_owned, scalars: [], {});

/// The operators between two `Integer`s in all of their forms, each the
/// backend's own operator of that form: an owned operand gives its storage
/// to the result.
macro_rules! integer_ops {
    ($($Op:ident :: $op:ident, $Assign:ident :: $assign:ident, $sign:tt, $assign_sign:tt;)+) => {$(
        impl $Op<Integer> for Integer {
            type Output = Integer;
            #[inline]
            fn $op(self, rhs: Integer) -> Integer {
                Integer(self.0 $sign rhs.0)
            }
        }
        impl $Op<&Integer> for Integer {
            type Output = Integer;
            #[inline]
            fn $op(self, rhs: &Integer) -> Integer {
                Integer(self.0 $sign &rhs.0)
            }
        }
        impl $Op<Integer> for &Integer {
            type Output = Integer;
            #[inline]
            fn $op(self, rhs: Integer) -> Integer {
                Integer(&self.0 $sign rhs.0)
            }
        }
        impl $Op<&Integer> for &Integer {
            type Output = Integer;
            #[inline]
            fn $op(self, rhs: &Integer) -> Integer {
                Integer(&self.0 $sign &rhs.0)
            }
        }
        impl $Assign<Integer> for Integer {
            #[inline]
            fn $assign(&mut self, rhs: Integer) {
                self.0 $assign_sign rhs.0;
            }
        }
        impl $Assign<&Integer> for Integer {
            #[inline]
            fn $assign(&mut self, rhs: &Integer) {
                self.0 $assign_sign &rhs.0;
            }
        }
    )+};
}
integer_ops! {
    Add::add, AddAssign::add_assign, +, +=;
    Sub::sub, SubAssign::sub_assign, -, -=;
    Mul::mul, MulAssign::mul_assign, *, *=;
    Div::div, DivAssign::div_assign, /, /=;
    Rem::rem, RemAssign::rem_assign, %, %=;
}

/// The operators between an `Integer` and a primitive integer, on either
/// side.  They go to the backend's own operators, which divide by one digit
/// without making a big integer of it: the Hermite normal form of a 10 × 10
/// matrix, which halves its modulus for every entry, took 145 µs through
/// `Integer::from(2)` and takes 115 µs so.
macro_rules! integer_scalar_ops {
    (@op $Op:ident :: $op:ident, $Assign:ident :: $assign:ident, $sign:tt, $assign_sign:tt, $($S:ty),+) => {$(
        impl $Op<$S> for Integer {
            type Output = Integer;
            #[inline]
            fn $op(self, rhs: $S) -> Integer {
                Integer(self.0 $sign rhs)
            }
        }
        impl $Op<&$S> for Integer {
            type Output = Integer;
            #[inline]
            fn $op(self, rhs: &$S) -> Integer {
                Integer(self.0 $sign *rhs)
            }
        }
        impl $Op<$S> for &Integer {
            type Output = Integer;
            #[inline]
            fn $op(self, rhs: $S) -> Integer {
                Integer(&self.0 $sign rhs)
            }
        }
        impl $Op<&$S> for &Integer {
            type Output = Integer;
            #[inline]
            fn $op(self, rhs: &$S) -> Integer {
                Integer(&self.0 $sign *rhs)
            }
        }
        impl $Op<Integer> for $S {
            type Output = Integer;
            #[inline]
            fn $op(self, rhs: Integer) -> Integer {
                Integer(self $sign rhs.0)
            }
        }
        impl $Op<&Integer> for $S {
            type Output = Integer;
            #[inline]
            fn $op(self, rhs: &Integer) -> Integer {
                Integer(self $sign &rhs.0)
            }
        }
        impl $Op<Integer> for &$S {
            type Output = Integer;
            #[inline]
            fn $op(self, rhs: Integer) -> Integer {
                Integer(*self $sign rhs.0)
            }
        }
        impl $Op<&Integer> for &$S {
            type Output = Integer;
            #[inline]
            fn $op(self, rhs: &Integer) -> Integer {
                Integer(*self $sign &rhs.0)
            }
        }
        impl $Assign<$S> for Integer {
            #[inline]
            fn $assign(&mut self, rhs: $S) {
                self.0 $assign_sign rhs;
            }
        }
        impl $Assign<&$S> for Integer {
            #[inline]
            fn $assign(&mut self, rhs: &$S) {
                self.0 $assign_sign *rhs;
            }
        }
    )+};
    ($($S:ty),+) => {
        integer_scalar_ops!(@op Add::add, AddAssign::add_assign, +, +=, $($S),+);
        integer_scalar_ops!(@op Sub::sub, SubAssign::sub_assign, -, -=, $($S),+);
        integer_scalar_ops!(@op Mul::mul, MulAssign::mul_assign, *, *=, $($S),+);
        integer_scalar_ops!(@op Div::div, DivAssign::div_assign, /, /=, $($S),+);
        integer_scalar_ops!(@op Rem::rem, RemAssign::rem_assign, %, %=, $($S),+);
    };
}
integer_scalar_ops!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

/// `<<` and `>>` by a primitive integer, which `number_ops!` cannot write:
/// the right operand is a distance, not a number of the type.
macro_rules! integer_shifts {
    ($($t:ty),+) => {$(
        impl Shl<$t> for Integer {
            type Output = Integer;
            #[inline]
            fn shl(self, distance: $t) -> Integer {
                Integer(self.0 << distance)
            }
        }
        impl Shl<$t> for &Integer {
            type Output = Integer;
            #[inline]
            fn shl(self, distance: $t) -> Integer {
                Integer(&self.0 << distance)
            }
        }
        impl ShlAssign<$t> for Integer {
            #[inline]
            fn shl_assign(&mut self, distance: $t) {
                self.0 <<= distance;
            }
        }
        impl Shr<$t> for Integer {
            type Output = Integer;
            #[inline]
            fn shr(self, distance: $t) -> Integer {
                Integer(self.0 >> distance)
            }
        }
        impl Shr<$t> for &Integer {
            type Output = Integer;
            #[inline]
            fn shr(self, distance: $t) -> Integer {
                Integer(&self.0 >> distance)
            }
        }
        impl ShrAssign<$t> for Integer {
            #[inline]
            fn shr_assign(&mut self, distance: $t) {
                self.0 >>= distance;
            }
        }
    )+};
}
integer_shifts!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

// ── Conversions ─────────────────────────────────────────────────────────

macro_rules! integer_from_primitive {
    ($($t:ty),+) => {$(
        impl From<$t> for Integer {
            #[inline]
            fn from(n: $t) -> Integer {
                Integer(BigInt::from(n))
            }
        }
    )+};
}
integer_from_primitive!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

fn does_not_fit(n: &Integer, ty: &'static str) -> SymplexError {
    SymplexError::invalid_argument(
        "Integer conversion",
        format!("an integer of {} bits does not fit in {ty}", n.bits()),
    )
}

macro_rules! primitive_try_from_integer {
    ($($t:ty => $to:ident),+) => {$(
        impl TryFrom<&Integer> for $t {
            type Error = SymplexError;
            #[inline]
            fn try_from(n: &Integer) -> Result<$t, SymplexError> {
                n.0.$to().ok_or_else(|| does_not_fit(n, stringify!($t)))
            }
        }
        impl TryFrom<Integer> for $t {
            type Error = SymplexError;
            #[inline]
            fn try_from(n: Integer) -> Result<$t, SymplexError> {
                <$t>::try_from(&n)
            }
        }
    )+};
}
primitive_try_from_integer!(
    i8 => to_i8, i16 => to_i16, i32 => to_i32, i64 => to_i64, i128 => to_i128, isize => to_isize,
    u8 => to_u8, u16 => to_u16, u32 => to_u32, u64 => to_u64, u128 => to_u128, usize => to_usize
);

impl FromStr for Integer {
    type Err = SymplexError;

    /// Decimal digits with an optional sign, `_` allowed after the first
    /// digit.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] for anything else.
    fn from_str(s: &str) -> Result<Integer, SymplexError> {
        s.parse::<BigInt>()
            .map(Integer)
            .map_err(|e| SymplexError::invalid_argument("Integer::from_str", e.to_string()))
    }
}

serde_as_text!(Integer, "an integer as a decimal string");

// ── Formatting: the number itself, in every integer format ──────────────

macro_rules! integer_fmt {
    ($($Trait:ident),+) => {$(
        impl fmt::$Trait for Integer {
            #[inline]
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::$Trait::fmt(&self.0, f)
            }
        }
    )+};
}
integer_fmt!(Display, LowerHex, UpperHex, Octal, Binary);

impl fmt::Debug for Integer {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn division_rounds_toward_zero_and_floor_division_down() {
        let (a, b) = (Integer::from(-7), Integer::from(2));
        assert_eq!(&a / &b, Integer::from(-3));
        assert_eq!(&a % &b, Integer::from(-1));
        assert_eq!(a.div_floor(&b), Integer::from(-4));
        assert_eq!(a.mod_floor(&b), Integer::from(1));
    }

    #[test]
    fn a_literal_stands_on_either_side() {
        let n = Integer::from(21);
        assert_eq!(&n * 2, Integer::from(42));
        assert_eq!(2 * &n, Integer::from(42));
        assert_eq!(50 / &n, Integer::from(2));
        assert_eq!(&n - 1_u8, 20_u128 + Integer::zero());
        assert_eq!(n.clone() - 1, Integer::from(20));
        let mut m = n;
        m += 1;
        m *= 2;
        assert_eq!(m, Integer::from(44));
    }

    #[test]
    fn a_radix_outside_the_range_is_an_error_not_a_panic() {
        assert!(Integer::from_str_radix("10", 1).is_err());
        assert!(Integer::from_str_radix("10", 37).is_err());
        assert_eq!(
            Integer::from_str_radix("-ff", 16).unwrap(),
            Integer::from(-255)
        );
        assert_eq!(Integer::from(-255).to_string_radix(16), "-ff");
    }

    #[test]
    fn conversions_to_primitives_refuse_what_does_not_fit() {
        let big = Integer::from(u64::MAX);
        assert!(i64::try_from(&big).is_err());
        assert_eq!(u64::try_from(&big).unwrap(), u64::MAX);
        assert_eq!(big.to_i64(), None);
        assert!(u32::try_from(Integer::from(-1)).is_err());
    }

    #[test]
    fn the_crate_private_conversions_are_the_identity() {
        let n = BigInt::from(-7) << 100_u32;
        let i = Integer::from_backend(n.clone());
        assert_eq!(*i.as_backend(), n);
        assert_eq!(i.into_backend(), n);
        let [b, e, m] = [3, 200, 13].map(Integer::from);
        assert_eq!(b.modpow(&e, &m), Integer::from(9));
    }

    #[test]
    fn bytes_round_trip() {
        for n in [0i64, 1, -1, 127, -128, 255, i64::MIN, i64::MAX] {
            let n = Integer::from(n);
            assert_eq!(Integer::from_signed_bytes_le(&n.to_signed_bytes_le()), n);
        }
    }

    #[test]
    fn sums_and_products() {
        let xs: Vec<Integer> = (1..=5).map(Integer::from).collect();
        assert_eq!(xs.iter().sum::<Integer>(), Integer::from(15));
        assert_eq!(xs.into_iter().product::<Integer>(), Integer::from(120));
    }

    #[test]
    fn extended_gcd_is_a_bezout_identity() {
        let (a, b) = (Integer::from(240), Integer::from(46));
        let e = a.extended_gcd(&b);
        assert_eq!(e.gcd, Integer::from(2));
        assert_eq!(&e.x * &a + &e.y * &b, e.gcd);
        assert_eq!(a.lcm(&b), Integer::from(5520));
    }
}
