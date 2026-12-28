//! [`Decimal`]: an exact decimal number, kept unscaled.

use std::cmp::Ordering;
use std::fmt;
use std::str::FromStr;

use num_bigint::BigInt;
use num_integer::Integer as _;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::ops::serde_as_text;
use super::rational::nearest_f64;
use super::{Integer, Rational};
use crate::base::errors::SymplexError;

/// The most binary digits of a power of ten that a conversion forms: `2²⁶`,
/// the crate's limit for the size of one value.
const MAX_POWER_OF_TEN_BITS: u64 = 1 << 26;

/// `⌊log₁₀(2)·2⁶⁴⌋`.
const LOG10_2: u128 = 5_553_023_288_523_357_132;

/// The largest `e` for which `10ᵉ` has at most [`MAX_POWER_OF_TEN_BITS`]
/// binary digits: 20,201,781.
const MAX_TEN_EXPONENT: u64 = ((MAX_POWER_OF_TEN_BITS as u128 * LOG10_2) >> 64) as u64;

/// An exact decimal number `±coefficient · 10^exponent`.
///
/// The value is kept as these three parts and never multiplied out, so
/// `1e-400000000` is as small an object as `1.5`.  The representation is
/// unique: the coefficient has no trailing zeros, and zero is `0·10⁰`.
/// `==`, `Hash` and the order are those of the values.
///
/// A `Decimal` is for reading, printing, comparing and converting numbers;
/// it has no arithmetic.  Compute with [`Rational`] (exact) and round the
/// result with [`from_rational`](Self::from_rational).
///
/// # Text
///
/// `FromStr` reads `[+|-]digits[.digits][e[+|-]digits]`, with digits on at
/// least one side of the point and no whitespace.  `Display` and `Debug`
/// print all digits of the coefficient, positionally from `0.0001` up to six
/// zeros after the last digit, and as `d.ddde±x` outside; what they print
/// reads back as the same value.  The serde form is that string.
///
/// # Examples
///
/// ```
/// use symplex::num::{Decimal, Integer};
///
/// let d: Decimal = "-0.00250".parse().unwrap();
/// assert_eq!(d.to_string(), "-0.0025");
/// assert_eq!((d.coefficient(), d.exponent()), (&Integer::from(25), -4));
/// assert_eq!(d.to_rational().unwrap().to_string(), "-1/400");
/// assert_eq!("2.50".parse::<Decimal>().unwrap(), "25e-1".parse().unwrap());
/// assert!("1e-400000000".parse::<Decimal>().unwrap() < "1e-300000000".parse().unwrap());
/// ```
#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct Decimal {
    /// Only for a value `< 0`.
    negative: bool,
    /// `≥ 0`, not divisible by ten unless it is `0`.
    coefficient: Integer,
    /// `0` for the value `0`; `exponent` plus the number of digits fits.
    exponent: i64,
}

/// `10ᵉ`.
fn pow10(e: u64) -> BigInt {
    num_traits::Pow::pow(BigInt::from(10), e)
}

/// `⌊log₁₀ n⌋` for `n > 0`.
fn ilog10(n: &BigInt) -> u64 {
    // 2^(bits−1) ≤ n < 2^bits.  `low` is at most the answer, `high` at least,
    // and they differ by at most one; the power is formed only when they do.
    let bits = u128::from(n.bits());
    let low = ((bits.saturating_sub(1) * LOG10_2) >> 64) as u64;
    let high = ((bits * (LOG10_2 + 1)) >> 64) as u64;
    if low < high && *n >= pow10(high) {
        high
    } else {
        low
    }
}

/// `n = m·baseᶻ` with `m` not divisible by `base`, or `z = most`, for `n ≠ 0`.
fn strip_powers(n: BigInt, base: u32, most: u64) -> (BigInt, u64) {
    // The remainder by the largest power of the base in one word decides
    // unless it is 0: a number with few factors costs one short division.
    let word_exponent = u64::MAX.ilog(u64::from(base));
    let word = u64::from(base).pow(word_exponent);
    let mut r = (&n % word).magnitude().to_u64().unwrap_or(0);
    if r != 0 {
        let mut found = 0;
        while found < most && r.is_multiple_of(u64::from(base)) {
            r /= u64::from(base);
            found += 1;
        }
        // `found` is below `word_exponent`: the power fits.
        let divisor = u64::from(base).pow(found as u32);
        return (if found == 0 { n } else { n / divisor }, found);
    }
    strip_by_squares(n, base, most)
}

/// [`strip_powers`] for a number with many factors.
fn strip_by_squares(mut n: BigInt, base: u32, mut most: u64) -> (BigInt, u64) {
    let mut powers = Vec::new();
    let (mut step, mut power) = (1_u64, BigInt::from(base));
    while step <= most && power.bits() <= n.bits() {
        let next = &power * &power;
        powers.push((step, power));
        (step, power) = (2 * step, next);
    }
    // Fewer than `step` factors are left before each `step/2`: one division
    // per power finds them all.
    let mut found = 0;
    for (step, power) in powers.iter().rev() {
        if *step > most {
            continue;
        }
        let (q, r) = n.div_rem(power);
        if r.is_zero() {
            n = q;
            found += step;
            most -= step;
        }
    }
    (n, found)
}

/// `n = m·10ᶻ` with `m` not divisible by ten, for `n ≠ 0`.
fn strip_tens(n: BigInt) -> (BigInt, u64) {
    // z is at most the number of trailing zero bits.
    let most = n.trailing_zeros().unwrap_or(0);
    strip_powers(n, 10, most)
}

/// `n/d` to the nearest integer, ties to even, for `n ≥ 0`, `d > 0`.
fn div_ties_to_even(n: &BigInt, d: &BigInt) -> BigInt {
    let (q, r) = n.div_rem(d);
    let up = match (r << 1_u32).cmp(d) {
        Ordering::Less => false,
        Ordering::Equal => q.is_odd(),
        Ordering::Greater => true,
    };
    if up { q + 1 } else { q }
}

impl Decimal {
    /// `±n·10^exponent` for `n ≥ 0`; `None` when the exponent of the
    /// normalised value, or its magnitude, does not fit an `i64`.
    fn normalised(negative: bool, n: BigInt, exponent: i64) -> Option<Decimal> {
        if n.is_zero() {
            return Some(Decimal::default());
        }
        let (n, zeros) = strip_tens(n);
        let exponent = exponent.checked_add(i64::try_from(zeros).ok()?)?;
        exponent.checked_add(i64::try_from(ilog10(&n)).ok()?)?;
        Some(Decimal {
            negative,
            coefficient: Integer(n),
            exponent,
        })
    }

    /// Whether the value is `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Decimal;
    ///
    /// assert!("-0.00".parse::<Decimal>().unwrap().is_zero());
    /// assert!(!"1e-999999".parse::<Decimal>().unwrap().is_zero());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.coefficient.is_zero()
    }

    /// Whether the value is `< 0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Decimal;
    ///
    /// assert!("-1.5".parse::<Decimal>().unwrap().is_negative());
    /// assert!(!"-0".parse::<Decimal>().unwrap().is_negative());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_negative(&self) -> bool {
        self.negative
    }

    /// The significant digits as an integer: never negative, without
    /// trailing zeros, `0` for the value `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::{Decimal, Integer};
    ///
    /// let d: Decimal = "-12.50".parse().unwrap();
    /// assert_eq!(*d.coefficient(), Integer::from(125));
    /// ```
    #[inline]
    #[must_use]
    pub fn coefficient(&self) -> &Integer {
        &self.coefficient
    }

    /// The power of ten that belongs to [`coefficient`](Self::coefficient):
    /// the value is `±coefficient · 10^exponent`.  `0` for the value `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Decimal;
    ///
    /// assert_eq!("12.5".parse::<Decimal>().unwrap().exponent(), -1);
    /// assert_eq!(Decimal::from(1200).exponent(), 2);
    /// ```
    #[inline]
    #[must_use]
    pub fn exponent(&self) -> i64 {
        self.exponent
    }

    /// The position of the first significant digit, `⌊log₁₀ |self|⌋`;
    /// `None` for the value `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Decimal;
    ///
    /// assert_eq!(Decimal::from(-1200).magnitude(), Some(3));
    /// assert_eq!("0.05".parse::<Decimal>().unwrap().magnitude(), Some(-2));
    /// assert_eq!(Decimal::from(0).magnitude(), None);
    /// ```
    #[must_use]
    pub fn magnitude(&self) -> Option<i64> {
        if self.is_zero() {
            return None;
        }
        let digits = i64::try_from(ilog10(&self.coefficient.0)).unwrap_or(i64::MAX);
        Some(self.exponent.saturating_add(digits))
    }

    /// The exact value as a fraction.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] when `|exponent|` is above
    /// 20,201,781: the power of ten would have more than `2²⁶` binary digits.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::{Decimal, Rational};
    ///
    /// let d: Decimal = "0.125".parse().unwrap();
    /// assert_eq!(d.to_rational().unwrap(), Rational::new(1, 8).unwrap());
    /// assert!("1e999999999".parse::<Decimal>().unwrap().to_rational().is_err());
    /// ```
    pub fn to_rational(&self) -> Result<Rational, SymplexError> {
        let e = self.exponent.unsigned_abs();
        if e > MAX_TEN_EXPONENT {
            return Err(SymplexError::InvalidArgument {
                operation: "Decimal::to_rational",
                reason: format!(
                    "the decimal exponent {} is outside ±{MAX_TEN_EXPONENT}",
                    self.exponent
                ),
            });
        }
        let n = self.coefficient.0.clone();
        let (n, d) = if self.exponent >= 0 {
            (n * pow10(e), BigInt::one())
        } else {
            // The coefficient is not divisible by ten, so it shares with 10ᵉ
            // only twos or only fives: no gcd of long numbers.
            let twos = n.trailing_zeros().unwrap_or(0).min(e);
            if twos > 0 {
                (n >> twos, pow10(e) >> twos)
            } else {
                let (n, fives) = strip_powers(n, 5, e);
                let five = num_traits::Pow::pow(BigInt::from(5), e - fives);
                (n, five << e)
            }
        };
        let n = if self.negative { -n } else { n };
        Ok(Rational::new_raw_reduced(Integer(n), Integer(d)))
    }

    /// The nearest `f64`, ties to even; `±∞` beyond the range, and a zero
    /// with the value's sign below it.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Decimal;
    ///
    /// assert_eq!("0.1".parse::<Decimal>().unwrap().to_f64(), 0.1);
    /// assert_eq!("-1e400".parse::<Decimal>().unwrap().to_f64(), f64::NEG_INFINITY);
    /// assert_eq!("1e-400".parse::<Decimal>().unwrap().to_f64(), 0.0);
    /// ```
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        let sign = if self.negative { -1.0 } else { 1.0 };
        let Some(magnitude) = self.magnitude() else {
            return 0.0;
        };
        // The largest double is below 10³⁰⁹; half the smallest subnormal is
        // 2.47·10⁻³²⁴.  In between the power of ten is about as long as the
        // coefficient.
        if magnitude >= 309 {
            return sign * f64::INFINITY;
        }
        if magnitude < -324 {
            return sign * 0.0;
        }
        let power = pow10(self.exponent.unsigned_abs());
        let n = &self.coefficient.0;
        sign * if self.exponent >= 0 {
            nearest_f64(&(n * power), &BigInt::one())
        } else {
            nearest_f64(n, &power)
        }
    }

    /// `q` rounded to `digits` significant decimal digits, ties to even.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] when `digits` is `0` or above
    /// 20,201,781, or when `q` and the digits asked for need a power of ten
    /// beyond that size.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::{Decimal, Rational};
    ///
    /// let q = Rational::new(-22, 7).unwrap();
    /// assert_eq!(Decimal::from_rational(&q, 8).unwrap().to_string(), "-3.1428571");
    /// // A tie goes to the even digit, and trailing zeros are not kept:
    /// assert_eq!(Decimal::from_rational(&Rational::new(5, 2).unwrap(), 1).unwrap(), Decimal::from(2));
    /// assert_eq!(Decimal::from_rational(&Rational::new(1, 4).unwrap(), 9).unwrap().to_string(), "0.25");
    /// assert!(Decimal::from_rational(&q, 0).is_err());
    /// ```
    pub fn from_rational(q: &Rational, digits: u32) -> Result<Decimal, SymplexError> {
        let bad = |reason: String| SymplexError::InvalidArgument {
            operation: "Decimal::from_rational",
            reason,
        };
        if digits == 0 || u64::from(digits) > MAX_TEN_EXPONENT {
            return Err(bad(format!(
                "the number of digits {digits} is outside 1..={MAX_TEN_EXPONENT}"
            )));
        }
        if q.is_zero() {
            return Ok(Decimal::default());
        }
        let (n, d) = (q.numer().0.abs(), &q.denom().0);
        // 10^(a−b−1) < n/d < 10^(a−b+1): the first digit stands at a − b or
        // one place below.
        let (a, b) = (ilog10(&n), ilog10(d));
        let reaches = if a >= b {
            n >= d * pow10(a - b)
        } else {
            &n * pow10(b - a) >= *d
        };
        let first = i128::from(a) - i128::from(b) - i128::from(!reaches);
        // The unit of the last digit kept is 10^last.
        let last = first - i128::from(digits) + 1;
        let too_long = || {
            bad(format!(
                "{digits} digits of a number of magnitude 10^{first} need a power of ten beyond \
                 10^{MAX_TEN_EXPONENT}"
            ))
        };
        let (last, shift) = match (i64::try_from(last), u64::try_from(last.unsigned_abs())) {
            (Ok(last), Ok(shift)) if shift <= MAX_TEN_EXPONENT => (last, shift),
            _ => return Err(too_long()),
        };
        let rounded = if last >= 0 {
            div_ties_to_even(&n, &(d * pow10(shift)))
        } else {
            div_ties_to_even(&(n * pow10(shift)), d)
        };
        Decimal::normalised(q.is_negative(), rounded, last).ok_or_else(too_long)
    }
}

impl From<Integer> for Decimal {
    fn from(n: Integer) -> Decimal {
        if n.is_zero() {
            return Decimal::default();
        }
        let (coefficient, zeros) = strip_tens(n.0.abs());
        Decimal {
            negative: n.is_negative(),
            coefficient: Integer(coefficient),
            // An integer in memory has fewer than 2⁶³ digits.
            exponent: i64::try_from(zeros).unwrap_or(i64::MAX),
        }
    }
}

macro_rules! decimal_from_primitive {
    ($($t:ty),+) => {$(
        impl From<$t> for Decimal {
            #[inline]
            fn from(n: $t) -> Decimal {
                Decimal::from(Integer::from(n))
            }
        }
    )+};
}
decimal_from_primitive!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

impl Ord for Decimal {
    fn cmp(&self, other: &Decimal) -> Ordering {
        let sign = |d: &Decimal| match (d.is_zero(), d.negative) {
            (true, _) => 0,
            (false, true) => -1,
            (false, false) => 1,
        };
        let by_sign = sign(self).cmp(&sign(other));
        if by_sign.is_ne() || self.is_zero() {
            return by_sign;
        }
        // The same sign: the first digits decide by their positions, or the
        // numbers are aligned.  At equal magnitudes the exponents differ by
        // the difference of the digit counts, so the power is no longer than
        // the longer coefficient.
        let sizes = self.magnitude().cmp(&other.magnitude()).then_with(|| {
            let (a, b) = (&self.coefficient.0, &other.coefficient.0);
            let shift = self.exponent.abs_diff(other.exponent);
            match self.exponent.cmp(&other.exponent) {
                Ordering::Equal => a.cmp(b),
                Ordering::Greater => (a * pow10(shift)).cmp(b),
                Ordering::Less => a.cmp(&(b * pow10(shift))),
            }
        });
        if self.negative {
            sizes.reverse()
        } else {
            sizes
        }
    }
}

impl PartialOrd for Decimal {
    #[inline]
    fn partial_cmp(&self, other: &Decimal) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl FromStr for Decimal {
    type Err = SymplexError;

    /// `[+|-]digits[.digits][e[+|-]digits]`, with digits on at least one
    /// side of the point; `E` is read as `e`.  No whitespace.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] for anything else, and for an
    /// exponent that does not fit an `i64`.
    fn from_str(s: &str) -> Result<Decimal, SymplexError> {
        let bad = |reason: &str| SymplexError::InvalidArgument {
            operation: "Decimal::from_str",
            reason: format!("{s:?} {reason}"),
        };
        let not_a_decimal = || bad("is not a decimal number ([+-]digits[.digits][e[+-]digits])");
        let too_large = || bad("has a decimal exponent beyond the range of an i64");

        let (negative, unsigned) = match s.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, s.strip_prefix('+').unwrap_or(s)),
        };
        let (mantissa, written) = match unsigned.split_once(['e', 'E']) {
            Some((mantissa, e)) => (mantissa, Some(e)),
            None => (unsigned, None),
        };
        let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        let all_digits = |t: &str| t.bytes().all(|b| b.is_ascii_digit());
        if !(all_digits(whole) && all_digits(fraction)) || whole.len() + fraction.len() == 0 {
            return Err(not_a_decimal());
        }
        let written = match written {
            None => 0,
            Some(e) => {
                let digits = e.strip_prefix(['+', '-']).unwrap_or(e);
                if digits.is_empty() || !all_digits(digits) {
                    return Err(not_a_decimal());
                }
                e.parse::<i64>().map_err(|_| too_large())?
            }
        };
        // Leading and trailing zeros are dropped as text: a long run of them
        // costs nothing.
        let digits = format!("{whole}{fraction}");
        let significant = digits.trim_end_matches('0');
        let zeros = digits.len() - significant.len();
        let significant = significant.trim_start_matches('0');
        if significant.is_empty() {
            return Ok(Decimal::default());
        }
        let n: BigInt = significant.parse().map_err(|_| not_a_decimal())?;
        let exponent = i64::try_from(i128::from(written) - fraction.len() as i128 + zeros as i128)
            .map_err(|_| too_large())?;
        Decimal::normalised(negative, n, exponent).ok_or_else(too_large)
    }
}

serde_as_text!(Decimal, "a decimal number as a string");

impl fmt::Display for Decimal {
    /// The number with all its digits; see the type's documentation.  Width,
    /// fill, alignment, `0` and `+` apply as for an integer; a precision is
    /// ignored.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let digits = self.coefficient.0.to_string();
        let len = i64::try_from(digits.len()).unwrap_or(i64::MAX);
        // The position of the first digit: d.ddd·10^first.
        let first = self.exponent.saturating_add(len - 1);
        let text = if (0..len).contains(&first) {
            // The point falls within the digits, or right after them.
            let (whole, fraction) = digits.split_at(first as usize + 1);
            if fraction.is_empty() {
                digits
            } else {
                format!("{whole}.{fraction}")
            }
        } else if (len..len + 6).contains(&first) {
            digits + &"0".repeat(self.exponent as usize)
        } else if (-4..0).contains(&first) {
            format!("0.{}{digits}", "0".repeat((-first - 1) as usize))
        } else {
            match digits.split_at(1) {
                (d, "") => format!("{d}e{first}"),
                (d, rest) => format!("{d}.{rest}e{first}"),
            }
        };
        f.pad_integral(!self.negative, "", &text)
    }
}

impl fmt::Debug for Decimal {
    /// The number itself, as `Display` prints it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_integer_logarithm_is_exact_at_the_powers_of_ten() {
        for e in 1..700 {
            let p = pow10(e);
            assert_eq!(ilog10(&p), e, "10^{e}");
            assert_eq!(ilog10(&(&p - 1)), e - 1, "10^{e} - 1");
            assert_eq!(ilog10(&(&p + 1)), e, "10^{e} + 1");
        }
        assert_eq!(ilog10(&BigInt::one()), 0);
        assert_eq!(MAX_TEN_EXPONENT, 20_201_781);
    }

    #[test]
    fn all_powers_of_ten_are_stripped() {
        for m in [1, 2, 5, 7, 16, 25, 1024, 999] {
            for z in (0..70).chain([127, 128, 129, 1000]) {
                let n = BigInt::from(m) * pow10(z);
                assert_eq!(strip_tens(n), (BigInt::from(m), z), "{m}·10^{z}");
                // No more than asked for.
                let n = BigInt::from(5).pow(z as u32) * 3;
                let some = z / 3;
                let rest = BigInt::from(5).pow((z - some) as u32) * 3;
                assert_eq!(strip_powers(n, 5, some), (rest, some), "5^{z}");
            }
        }
    }
}
