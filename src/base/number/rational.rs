//! [`Rational`]: the crate's exact rational number.

use std::cmp::Ordering;
use std::fmt;
use std::str::FromStr;

use num_bigint::{BigInt, BigUint, Sign};
use num_integer::Integer as _;
use num_traits::{One, Signed, ToPrimitive, Zero};

use super::gcd::gcd_backend;
use super::ops::{number_ops, serde_as_text};
use super::{Integer, RationalParts};
use crate::base::errors::SymplexError;
use crate::base::numeric::gcd_u64;

/// An exact rational number, always in lowest terms with a positive
/// denominator (zero is `0/1`).
///
/// The operators `+ - * /` and their assigning forms work between two
/// `Rational`s and between a `Rational` and an [`Integer`] or any primitive
/// integer on either side, by value and by reference.  Because the
/// representation of a value is unique, `==` and `Hash` compare and hash the
/// two parts; the order is the order of the values.  A value whose parts are
/// below `2⁶⁴` in magnitude takes no heap allocation.
///
/// `/` **panics on a zero divisor**, as integer division does;
/// [`checked_div`](Self::checked_div), [`recip`](Self::recip) and
/// [`checked_pow`](Self::checked_pow) return `None` instead, and
/// [`new`](Self::new) returns an error for a zero denominator.  For a fraction
/// of two literals there is [`q`](crate::num::q): `q(1, 3)`.
///
/// `==` and `<` compare with an [`Integer`] and with every primitive integer
/// as well: `x == 2`, `0 < x`.
///
/// # Text
///
/// `Display` and `Debug` print `-3/2`, and `5` for an integer.  `FromStr`
/// reads `p` or `p/q` with two [`Integer`]s, reduced or not, without
/// whitespace.  The serde form is that string.
///
/// # Floating point
///
/// There is no `From<f64>`: [`from_f64_exact`](Self::from_f64_exact) takes
/// the binary value as it is, [`from_f64_approx`](Self::from_f64_approx) the
/// closest fraction with a small denominator.
///
/// # Examples
///
/// ```
/// use symplex::num::{Integer, Rational};
///
/// let half = Rational::new(2, 4).unwrap();
/// assert_eq!(half.to_string(), "1/2");
/// assert_eq!((&half + &half).to_string(), "1");
/// assert_eq!(1 - &half * 3, -half.clone());
/// assert_eq!(Rational::new(3, -6).unwrap(), -half.clone());
/// assert_eq!(*half.denom(), Integer::from(2));
/// assert_eq!("-14/4".parse::<Rational>().unwrap().floor(), Integer::from(-4));
/// assert!(Rational::new(1, 0).is_err());
/// ```
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Rational {
    numer: Integer,
    denom: Integer,
}

/// `v` as a backend integer; a value of one word stays off the heap.
#[inline]
fn big(v: i128) -> BigInt {
    match i64::try_from(v) {
        Ok(small) => BigInt::from(small),
        Err(_) => BigInt::from(v),
    }
}

/// `x / g` for a divisor `g` of `x` (no division when `g = 1`).
#[inline]
fn div_exact(x: &BigInt, g: &BigInt) -> BigInt {
    if g.is_one() { x.clone() } else { x / g }
}

/// `gcd(a, b)` of machine words, without the loop when one of them is 1
/// (an integer operand, the most common case).
#[inline]
fn gcd_word(a: u64, b: u64) -> u64 {
    if a == 1 || b == 1 { 1 } else { gcd_u64(a, b) }
}

/// `x / g`, widened, for a divisor `g > 0` of the machine word `x`: no
/// division when `g = 1`, and a double-word division (a library call)
/// only for `g = 2⁶³`.
#[inline]
fn div_word(x: i64, g: u64) -> i128 {
    if g == 1 {
        i128::from(x)
    } else if let Ok(g) = i64::try_from(g) {
        i128::from(x / g)
    } else {
        i128::from(x) / i128::from(g)
    }
}

/// The leading 62 bits `m` of `n > 0` and the shift `s`:
/// `m·2ˢ ≤ n < (m + 1)·2ˢ` with `2⁶¹ ≤ m < 2⁶²` (`s` is negative for a
/// number of fewer bits, which is then `m·2ˢ` exactly).
#[inline]
fn leading_bits(n: &BigUint) -> (u128, i64) {
    let mut digits = n.iter_u64_digits().rev();
    let (top, top_bits) = match (digits.next(), digits.next()) {
        (Some(hi), Some(lo)) => (
            u128::from(hi) << 64 | u128::from(lo),
            128 - i64::from(hi.leading_zeros()),
        ),
        (Some(hi), None) => (u128::from(hi), 64 - i64::from(hi.leading_zeros())),
        _ => (0, 0),
    };
    let shift = top_bits - 62;
    let m = if shift >= 0 {
        top >> shift
    } else {
        top << -shift
    };
    (m, n.bits() as i64 - 62)
}

/// `x₁·x₂` against `y₁·y₂` for positive integers, decided on their leading
/// bits when those differ; `None` when the products agree to about 60
/// bits (the caller multiplies).
fn cmp_products_by_leading_bits(
    x1: &BigUint,
    x2: &BigUint,
    y1: &BigUint,
    y2: &BigUint,
) -> Option<Ordering> {
    let ((a, sa), (b, sb)) = (leading_bits(x1), leading_bits(x2));
    let ((c, sc), (d, sd)) = (leading_bits(y1), leading_bits(y2));
    // x₁·x₂ ∈ [a·b, (a + 1)(b + 1))·2^(sa + sb), and likewise y₁·y₂; every
    // product here is at most 2¹²⁴.
    let (mut lo_x, mut hi_x) = (a * b, (a + 1) * (b + 1));
    let (mut lo_y, mut hi_y) = (c * d, (c + 1) * (d + 1));
    // The same power of two on both sides: at most two bits apart when
    // the lengths of the products are within one, as the caller knows.
    match (sa + sb) - (sc + sd) {
        0 => {}
        k @ 1..=2 => {
            lo_x <<= k;
            hi_x <<= k;
        }
        k @ -2..=-1 => {
            lo_y <<= -k;
            hi_y <<= -k;
        }
        _ => return None,
    }
    if lo_x >= hi_y {
        Some(Ordering::Greater)
    } else if hi_x <= lo_y {
        Some(Ordering::Less)
    } else {
        None
    }
}

/// The `f64` nearest to `numer/denom` (ties to even), for `denom > 0`; the
/// parts need not be coprime.  Beyond the range `±∞`; below it a zero with
/// the value's sign.
pub(super) fn nearest_f64(numer: &BigInt, denom: &BigInt) -> f64 {
    // Both parts exactly representable: one correctly rounded division.
    const EXACT: i64 = 1 << f64::MANTISSA_DIGITS;
    if let (Some(n), Some(d)) = (numer.to_i64(), denom.to_i64())
        && (-EXACT..=EXACT).contains(&n)
        && d <= EXACT
    {
        return n as f64 / d as f64;
    }
    let sign_bit = u64::from(numer.is_negative()) << 63;
    let (a, b) = (numer.magnitude(), denom.magnitude());
    // 2^(e−1) < a/b < 2^(e+1).
    let e = a.bits() as i64 - b.bits() as i64;
    if e >= 1025 {
        return f64::from_bits(sign_bit | f64::INFINITY.to_bits());
    }
    if e <= -1076 {
        // Below 2⁻¹⁰⁷⁵, half the smallest subnormal.
        return f64::from_bits(sign_bit);
    }
    // q = ⌊a·2ᵏ/b⌋ with 55 or 56 bits — two or three more than the
    // mantissa — unless the unit 2⁻ᵏ would fall more than two bits
    // below the smallest subnormal's (then q is shorter).
    let k = (55 - e).min(1076);
    let (q, r) = if k >= 0 {
        (a << (k as usize)).div_rem(b)
    } else {
        a.div_rem(&(b << ((-k) as usize)))
    };
    let Some(q) = q.to_u64() else {
        // Not reached: q < 2⁵⁶.
        return f64::NAN;
    };
    // Round once, to nearest even, at the bit the result keeps: 53
    // bits of q, or the multiples of 2⁻¹⁰⁷⁴ for a subnormal result.
    let q_bits = i64::from(u64::BITS - q.leading_zeros());
    let drop = (q_bits - i64::from(f64::MANTISSA_DIGITS)).max(k - 1074) as u32;
    let (mut m, low) = (q >> drop, q & ((1u64 << drop) - 1));
    let half = 1u64 << (drop - 1);
    if low > half || (low == half && (!r.is_zero() || m & 1 == 1)) {
        m += 1;
    }
    // The value is m·2^exp2 with m ≤ 2⁵³.
    let mut exp2 = i64::from(drop) - k;
    if exp2 == -1074 {
        // Subnormal, or the smallest normal numbers: the bit pattern
        // counts multiples of 2⁻¹⁰⁷⁴.
        return f64::from_bits(sign_bit | m);
    }
    if m == 1 << f64::MANTISSA_DIGITS {
        m >>= 1;
        exp2 += 1;
    }
    let biased = exp2 + 1075;
    if biased >= 2047 {
        return f64::from_bits(sign_bit | f64::INFINITY.to_bits());
    }
    f64::from_bits(sign_bit | ((biased as u64) << 52) | (m & ((1 << 52) - 1)))
}

impl Rational {
    /// `numer/denom` in lowest terms.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] for a zero denominator.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// assert_eq!(Rational::new(6, -4).unwrap().to_string(), "-3/2");
    /// assert!(Rational::new(1, 0).is_err());
    /// ```
    pub fn new(
        numer: impl Into<Integer>,
        denom: impl Into<Integer>,
    ) -> Result<Rational, SymplexError> {
        let (numer, denom) = (numer.into(), denom.into());
        if denom.is_zero() {
            return Err(SymplexError::invalid_argument(
                "Rational::new",
                "the denominator is zero",
            ));
        }
        Ok(Self::reduced(numer.0, denom.0))
    }

    /// `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// assert_eq!(Rational::zero(), Rational::from(0));
    /// ```
    #[inline]
    #[must_use]
    pub fn zero() -> Rational {
        Rational {
            numer: Integer::zero(),
            denom: Integer::one(),
        }
    }

    /// `1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// assert_eq!(Rational::one(), Rational::new(7, 7).unwrap());
    /// ```
    #[inline]
    #[must_use]
    pub fn one() -> Rational {
        Rational {
            numer: Integer::one(),
            denom: Integer::one(),
        }
    }

    /// The numerator (it carries the sign).
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::{Integer, Rational};
    ///
    /// assert_eq!(*Rational::new(6, -4).unwrap().numer(), Integer::from(-3));
    /// ```
    #[inline]
    #[must_use]
    pub fn numer(&self) -> &Integer {
        &self.numer
    }

    /// The denominator, always positive.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::{Integer, Rational};
    ///
    /// assert_eq!(*Rational::new(6, -4).unwrap().denom(), Integer::from(2));
    /// assert_eq!(*Rational::zero().denom(), Integer::from(1));
    /// ```
    #[inline]
    #[must_use]
    pub fn denom(&self) -> &Integer {
        &self.denom
    }

    /// The numerator and the denominator, without copying them.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::{Integer, Rational};
    ///
    /// let parts = Rational::new(6, -4).unwrap().into_parts();
    /// assert_eq!((parts.numer, parts.denom), (Integer::from(-3), Integer::from(2)));
    /// ```
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> RationalParts {
        RationalParts {
            numer: self.numer,
            denom: self.denom,
        }
    }

    /// Whether the value is `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// assert!(Rational::new(0, 5).unwrap().is_zero());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.numer.is_zero()
    }

    /// Whether the value is `1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// assert!(Rational::new(5, 5).unwrap().is_one());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_one(&self) -> bool {
        self.numer.is_one() && self.denom.is_one()
    }

    /// Whether the value is an integer (the denominator is `1`).
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// assert!(Rational::new(6, 3).unwrap().is_integer());
    /// assert!(!Rational::new(1, 2).unwrap().is_integer());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_integer(&self) -> bool {
        self.denom.is_one()
    }

    /// Whether the value is `> 0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// assert!(Rational::new(-1, -2).unwrap().is_positive());
    /// assert!(!Rational::zero().is_positive());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_positive(&self) -> bool {
        self.numer.is_positive()
    }

    /// Whether the value is `< 0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// assert!(Rational::new(1, -2).unwrap().is_negative());
    /// assert!(!Rational::zero().is_negative());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_negative(&self) -> bool {
        self.numer.is_negative()
    }

    /// `-1`, `0` or `1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// assert_eq!(Rational::new(-3, 2).unwrap().signum(), Rational::from(-1));
    /// assert_eq!(Rational::zero().signum(), Rational::zero());
    /// ```
    #[must_use]
    pub fn signum(&self) -> Rational {
        Rational::from(self.numer.signum())
    }

    /// The absolute value.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// assert_eq!(Rational::new(-3, 2).unwrap().abs(), Rational::new(3, 2).unwrap());
    /// ```
    #[must_use]
    pub fn abs(&self) -> Rational {
        Rational {
            numer: self.numer.abs(),
            denom: self.denom.clone(),
        }
    }

    /// `self / divisor`; `None` for a zero divisor.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// let q = Rational::new(3, 2).unwrap();
    /// assert_eq!(q.checked_div(&Rational::from(6)), Some(Rational::new(1, 4).unwrap()));
    /// assert_eq!(q.checked_div(&Rational::zero()), None);
    /// ```
    #[must_use]
    pub fn checked_div(&self, divisor: &Rational) -> Option<Rational> {
        (!divisor.is_zero()).then(|| self / divisor)
    }

    /// `1/self`; `None` for `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// assert_eq!(Rational::new(-3, 2).unwrap().recip(), Some(Rational::new(-2, 3).unwrap()));
    /// assert_eq!(Rational::zero().recip(), None);
    /// ```
    #[must_use]
    pub fn recip(&self) -> Option<Rational> {
        match self.numer.0.sign() {
            Sign::NoSign => None,
            Sign::Plus => Some(Rational {
                numer: self.denom.clone(),
                denom: self.numer.clone(),
            }),
            Sign::Minus => Some(Rational {
                numer: Integer(-&self.denom.0),
                denom: Integer(-&self.numer.0),
            }),
        }
    }

    /// `self^exp`; `0^0 = 1`.  The parts have about `bits · exp` bits: the
    /// bound is the caller's.  For a negative exponent see
    /// [`checked_pow`](Self::checked_pow).
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// let q = Rational::new(-3, 2).unwrap();
    /// assert_eq!(q.pow(3).to_string(), "-27/8");
    /// assert_eq!(Rational::zero().pow(0), Rational::one());
    /// ```
    #[must_use]
    pub fn pow(&self, exp: u32) -> Rational {
        // Powers of coprime integers are coprime: no gcd.
        Rational {
            numer: self.numer.pow(exp),
            denom: self.denom.pow(exp),
        }
    }

    /// `self^exp` for an exponent of either sign; `None` for a negative
    /// power of `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// let q = Rational::new(-3, 2).unwrap();
    /// assert_eq!(q.checked_pow(-2).unwrap().to_string(), "4/9");
    /// assert_eq!(Rational::zero().checked_pow(-1), None);
    /// ```
    #[must_use]
    pub fn checked_pow(&self, exp: i32) -> Option<Rational> {
        let p = self.pow(exp.unsigned_abs());
        if exp < 0 { p.recip() } else { Some(p) }
    }

    /// The largest integer `≤ self`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::{Integer, Rational};
    ///
    /// assert_eq!(Rational::new(-7, 2).unwrap().floor(), Integer::from(-4));
    /// ```
    #[must_use]
    pub fn floor(&self) -> Integer {
        if self.is_integer() {
            return self.numer.clone();
        }
        self.numer.div_floor(&self.denom)
    }

    /// The smallest integer `≥ self`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::{Integer, Rational};
    ///
    /// assert_eq!(Rational::new(-7, 2).unwrap().ceil(), Integer::from(-3));
    /// ```
    #[must_use]
    pub fn ceil(&self) -> Integer {
        if self.is_integer() {
            return self.numer.clone();
        }
        // Not an integer: the ceiling is the floor plus one.
        Integer(self.numer.0.div_floor(&self.denom.0) + 1)
    }

    /// The nearest integer; a tie goes away from zero, as `f64::round`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::{Integer, Rational};
    ///
    /// assert_eq!(Rational::new(5, 3).unwrap().round(), Integer::from(2));
    /// assert_eq!(Rational::new(-7, 2).unwrap().round(), Integer::from(-4));
    /// ```
    #[must_use]
    pub fn round(&self) -> Integer {
        if self.is_integer() {
            return self.numer.clone();
        }
        let (q, r) = self.numer.0.div_rem(&self.denom.0);
        // |r|/denom ≥ 1/2  ⇔  2·|r| ≥ denom.
        if (r.abs() << 1usize) >= self.denom.0 {
            if self.is_negative() {
                Integer(q - 1)
            } else {
                Integer(q + 1)
            }
        } else {
            Integer(q)
        }
    }

    /// The integer part, rounded toward zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::{Integer, Rational};
    ///
    /// assert_eq!(Rational::new(-7, 2).unwrap().trunc(), Integer::from(-3));
    /// ```
    #[must_use]
    pub fn trunc(&self) -> Integer {
        if self.is_integer() {
            return self.numer.clone();
        }
        Integer(&self.numer.0 / &self.denom.0)
    }

    /// The fractional part `self − trunc()`; it has the sign of `self`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// assert_eq!(Rational::new(-7, 2).unwrap().fract(), Rational::new(-1, 2).unwrap());
    /// ```
    #[must_use]
    pub fn fract(&self) -> Rational {
        if self.is_integer() {
            return Rational::zero();
        }
        // gcd(numer mod denom, denom) = gcd(numer, denom) = 1.
        Rational {
            numer: Integer(&self.numer.0 % &self.denom.0),
            denom: self.denom.clone(),
        }
    }

    /// The integer, when [`is_integer`](Self::is_integer); `None`
    /// otherwise ([`trunc`](Self::trunc) rounds).
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::{Integer, Rational};
    ///
    /// assert_eq!(Rational::new(6, 3).unwrap().to_integer(), Some(Integer::from(2)));
    /// assert_eq!(Rational::new(7, 3).unwrap().to_integer(), None);
    /// ```
    #[must_use]
    pub fn to_integer(&self) -> Option<Integer> {
        self.is_integer().then(|| self.numer.clone())
    }

    /// The exact value of a finite `f64`; `None` for NaN and `±∞`.  Both
    /// zeros give `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// assert_eq!(Rational::from_f64_exact(-2.5).unwrap().to_string(), "-5/2");
    /// // 0.1 is not 1/10 in binary floating point:
    /// assert_eq!(Rational::from_f64_exact(0.1).unwrap().to_string(), "3602879701896397/36028797018963968");
    /// assert!(Rational::from_f64_exact(f64::NAN).is_none());
    /// ```
    #[must_use]
    pub fn from_f64_exact(x: f64) -> Option<Rational> {
        if !x.is_finite() {
            return None;
        }
        let bits = x.to_bits();
        let negative = bits >> 63 != 0;
        let exponent = ((bits >> 52) & 0x7ff) as i64;
        let fraction = bits & 0x000f_ffff_ffff_ffff;
        // A subnormal is `fraction · 2⁻¹⁰⁷⁴`; a normal number
        // `(2⁵² + fraction) · 2^(exponent − 1075)`.
        let (mantissa, exp2) = if exponent == 0 {
            (fraction, -1074_i64)
        } else {
            (fraction | (1_u64 << 52), exponent - 1075)
        };
        if mantissa == 0 {
            return Some(Rational::zero());
        }
        // In lowest terms once the powers of two shared with the
        // denominator are gone: no gcd.
        let shared = i64::from(mantissa.trailing_zeros()).min((-exp2).max(0));
        let m = BigInt::from(mantissa >> shared);
        let m = if negative { -m } else { m };
        let exp2 = exp2 + shared;
        Some(if exp2 >= 0 {
            Rational::from(Integer(m << (exp2 as usize)))
        } else {
            Rational {
                numer: Integer(m),
                denom: Integer(BigInt::one() << ((-exp2) as usize)),
            }
        })
    }

    /// The fraction closest to a finite `f64` among those with a denominator
    /// of at most `max_denominator`: what turns `0.1` into `1/10`.  `None`
    /// for NaN, `±∞` and a `max_denominator` of `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// let approx = |x, max| Rational::from_f64_approx(x, max).unwrap().to_string();
    /// assert_eq!(approx(0.1, 1_000_000), "1/10");
    /// assert_eq!(approx(-1.0 / 3.0, 1_000_000), "-1/3");
    /// assert_eq!(approx(std::f64::consts::PI, 1000), "355/113");
    /// assert_eq!(Rational::from_f64_approx(f64::NAN, 10), None);
    /// assert_eq!(Rational::from_f64_approx(0.1, 0), None);
    /// ```
    #[must_use]
    pub fn from_f64_approx(x: f64, max_denominator: u64) -> Option<Rational> {
        if max_denominator == 0 {
            return None;
        }
        Some(Self::from_f64_exact(x)?.best_approximation(&Integer::from(max_denominator)))
    }

    /// The fraction closest to `self` among those with a denominator of at
    /// most `max_denominator`; of two equally close ones, the one with the
    /// smaller denominator, and of two integers the one nearer to zero.  A
    /// `max_denominator` below `1` is read as `1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::{Integer, Rational};
    ///
    /// let q = Rational::new(314_159, 100_000).unwrap();
    /// let best = |max| q.best_approximation(&Integer::from(max)).to_string();
    /// assert_eq!(best(1), "3");
    /// assert_eq!(best(10), "22/7");
    /// assert_eq!(best(1000), "355/113");
    /// assert_eq!(best(1_000_000), "314159/100000");
    /// ```
    #[must_use]
    pub fn best_approximation(&self, max_denominator: &Integer) -> Rational {
        let one = BigInt::one();
        let max = (&max_denominator.0).max(&one);
        if self.denom.0 <= *max {
            return self.clone();
        }
        // The convergents h/k of the continued fraction of |self|, by
        // Euclid's algorithm on its parts.
        let target = self.numer.0.abs();
        let (mut n, mut d) = (target.clone(), self.denom.0.clone());
        let (mut h_before, mut h) = (BigInt::zero(), BigInt::one());
        let (mut k_before, mut k) = (BigInt::one(), BigInt::zero());
        // The last convergent is |self|, whose denominator is above `max`:
        // the loop ends inside, before the remainder is 0.
        while !d.is_zero() {
            let (a, r) = n.div_rem(&d);
            let k_next = &a * &k + &k_before;
            if k_next > *max {
                break;
            }
            let h_next = a * &h + &h_before;
            h_before = std::mem::replace(&mut h, h_next);
            k_before = std::mem::replace(&mut k, k_next);
            n = std::mem::replace(&mut d, r);
        }
        // The closest fraction is the last convergent h/k (k ≥ 1: the first
        // one is an integer), or the intermediate fraction with the largest
        // admissible denominator, on the other side of |self|.
        let m = (max - &k_before) / &k;
        let (h_mid, k_mid) = (h_before + &m * &h, k_before + m * &k);
        let distance = |h: &BigInt, k: &BigInt| (h * &self.denom.0 - k * &target).abs();
        let closer = distance(&h_mid, &k_mid) * &k < distance(&h, &k) * &k_mid;
        let (h, k) = if closer { (h_mid, k_mid) } else { (h, k) };
        // Neighbours in a continued fraction: h·k' − h'·k = ±1, so both
        // candidates are in lowest terms.
        let h = if self.is_negative() { -h } else { h };
        Rational {
            numer: Integer(h),
            denom: Integer(k),
        }
    }

    /// The nearest `f64` (ties to even).  Beyond the range the result is
    /// `±∞`; a value closer to zero than half the smallest subnormal gives
    /// a zero with the value's sign.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Rational;
    ///
    /// assert_eq!(Rational::new(1, 3).unwrap().to_f64(), 1.0 / 3.0);
    /// assert_eq!(Rational::new(-5, 2).unwrap().to_f64(), -2.5);
    /// ```
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        nearest_f64(&self.numer.0, &self.denom.0)
    }

    /// The nearest `f64` to `numer/denom`, `denom > 0`, which need not be in
    /// lowest terms.
    pub(crate) fn quotient_to_f64(numer: &Integer, denom: &Integer) -> f64 {
        nearest_f64(&numer.0, &denom.0)
    }

    /// `n/d` in lowest terms, for `d ≠ 0`.
    fn reduced(n: BigInt, d: BigInt) -> Rational {
        debug_assert!(!d.is_zero());
        if let (Some(n), Some(d)) = (n.to_i64(), d.to_i64()) {
            return Self::reduced_small(n, d);
        }
        if n.is_zero() {
            return Rational::zero();
        }
        let g = gcd_backend(&n, &d);
        let (mut n, mut d) = if g.is_one() { (n, d) } else { (n / &g, d / &g) };
        if d.is_negative() {
            n = -n;
            d = -d;
        }
        Rational {
            numer: Integer(n),
            denom: Integer(d),
        }
    }

    /// `n/d` in lowest terms, for machine words and `d ≠ 0`.
    fn reduced_small(n: i64, d: i64) -> Rational {
        if n == 0 {
            return Rational::zero();
        }
        let g = gcd_word(n.unsigned_abs(), d.unsigned_abs());
        let (n, d) = (div_word(n, g), div_word(d, g));
        let (n, d) = if d < 0 { (-n, -d) } else { (n, d) };
        Rational {
            numer: Integer(big(n)),
            denom: Integer(big(d)),
        }
    }

    /// Both parts as machine words, when they fit.
    #[inline]
    fn small(&self) -> Option<(i64, i64)> {
        Some((self.numer.0.to_i64()?, self.denom.0.to_i64()?))
    }

    /// `a + b`, or `a − b` when `negate`.
    fn add_sub(a: &Rational, b: &Rational, negate: bool) -> Rational {
        if let Some((an, ad)) = a.small()
            && let Some((bn, bd)) = b.small()
        {
            // Machine arithmetic (Henrici's sum, as below): every product
            // is under 2¹²⁶ in magnitude and every sum under 2¹²⁷.
            let d1 = gcd_word(ad.unsigned_abs(), bd.unsigned_abs());
            let an = i128::from(an);
            let bn = if negate {
                -i128::from(bn)
            } else {
                i128::from(bn)
            };
            if d1 == 1 {
                // In lowest terms as it stands (two integers included).
                let (ad, bd) = (i128::from(ad), i128::from(bd));
                return Rational {
                    numer: Integer(big(an * bd + bn * ad)),
                    denom: Integer(big(ad * bd)),
                };
            }
            let ad1 = div_word(ad, d1);
            let t = an * div_word(bd, d1) + bn * ad1;
            if t == 0 {
                return Rational::zero();
            }
            // gcd(t, d1), from the remainder (below d1 < 2⁶³); the divisions
            // stay in one word whenever t does.
            let remainder = match u64::try_from(t.unsigned_abs()) {
                Ok(t) => t % d1,
                Err(_) => (t.unsigned_abs() % u128::from(d1)) as u64,
            };
            let d2 = gcd_word(remainder, d1);
            let numer = match i64::try_from(t) {
                Ok(t) => div_word(t, d2),
                Err(_) if d2 == 1 => t,
                Err(_) => t / i128::from(d2),
            };
            return Rational {
                numer: Integer(big(numer)),
                denom: Integer(big(ad1 * div_word(bd, d2))),
            };
        }
        let combine = |x: BigInt, y: BigInt| if negate { x - y } else { x + y };
        if b.is_zero() {
            return a.clone();
        }
        if a.is_zero() {
            return if negate { -b.clone() } else { b.clone() };
        }
        let (u, u1, v, v1) = (&a.numer.0, &a.denom.0, &b.numer.0, &b.denom.0);
        match (u1.is_one(), v1.is_one()) {
            (true, true) => Rational {
                numer: Integer(if negate { u - v } else { u + v }),
                denom: Integer::one(),
            },
            // p/q ± k = (p ± k·q)/q is in lowest terms: gcd(p ± k·q, q) = gcd(p, q).
            (false, true) => Rational {
                numer: Integer(if negate { u - v * u1 } else { u + v * u1 }),
                denom: a.denom.clone(),
            },
            (true, false) => Rational {
                numer: Integer(if negate { u * v1 - v } else { u * v1 + v }),
                denom: b.denom.clone(),
            },
            (false, false) => {
                // Henrici's sum.
                let d1 = gcd_backend(u1, v1);
                if d1.is_one() {
                    return Rational {
                        numer: Integer(combine(u * v1, v * u1)),
                        denom: Integer(u1 * v1),
                    };
                }
                let t = combine(u * div_exact(v1, &d1), v * div_exact(u1, &d1));
                if t.is_zero() {
                    return Rational::zero();
                }
                let d2 = gcd_backend(&t, &d1);
                Rational {
                    numer: Integer(div_exact(&t, &d2)),
                    denom: Integer(div_exact(u1, &d1) * div_exact(v1, &d2)),
                }
            }
        }
    }

    #[inline]
    fn add_ref(a: &Rational, b: &Rational) -> Rational {
        Self::add_sub(a, b, false)
    }

    #[inline]
    fn sub_ref(a: &Rational, b: &Rational) -> Rational {
        Self::add_sub(a, b, true)
    }

    fn mul_ref(a: &Rational, b: &Rational) -> Rational {
        if let Some((an, ad)) = a.small()
            && let Some((bn, bd)) = b.small()
        {
            if an == 0 || bn == 0 {
                return Rational::zero();
            }
            // Cross-cancellation leaves the product in lowest terms.
            let g1 = gcd_word(an.unsigned_abs(), bd.unsigned_abs());
            let g2 = gcd_word(bn.unsigned_abs(), ad.unsigned_abs());
            return Rational {
                numer: Integer(big(div_word(an, g1) * div_word(bn, g2))),
                denom: Integer(big(div_word(ad, g2) * div_word(bd, g1))),
            };
        }
        if a.is_zero() || b.is_zero() {
            return Rational::zero();
        }
        if a.is_one() {
            return b.clone();
        }
        if b.is_one() {
            return a.clone();
        }
        if a.is_integer() && b.is_integer() {
            return Rational {
                numer: Integer(&a.numer.0 * &b.numer.0),
                denom: Integer::one(),
            };
        }
        let g1 = gcd_backend(&a.numer.0, &b.denom.0);
        let g2 = gcd_backend(&b.numer.0, &a.denom.0);
        Rational {
            numer: Integer(div_exact(&a.numer.0, &g1) * div_exact(&b.numer.0, &g2)),
            denom: Integer(div_exact(&a.denom.0, &g2) * div_exact(&b.denom.0, &g1)),
        }
    }

    /// `a / b`.  A zero divisor is the caller's error and is reported the
    /// way the integer `/` reports it: by the backend's panic (the
    /// operator cannot return an error; `recip` and `pow` do).
    fn div_ref(a: &Rational, b: &Rational) -> Rational {
        if b.is_zero() {
            return Rational::from(&a.numer / &b.numer);
        }
        if let Some((an, ad)) = a.small()
            && let Some((bn, bd)) = b.small()
        {
            if an == 0 {
                return Rational::zero();
            }
            // (an/ad)/(bn/bd) = (an·bd)/(ad·bn), cancelled crosswise.
            let g1 = gcd_word(an.unsigned_abs(), bn.unsigned_abs());
            let g2 = gcd_word(ad.unsigned_abs(), bd.unsigned_abs());
            let n = div_word(an, g1) * div_word(bd, g2);
            let d = div_word(ad, g2) * div_word(bn, g1);
            let (n, d) = if d < 0 { (-n, -d) } else { (n, d) };
            return Rational {
                numer: Integer(big(n)),
                denom: Integer(big(d)),
            };
        }
        if a.is_zero() {
            return Rational::zero();
        }
        let g1 = gcd_backend(&a.numer.0, &b.numer.0);
        let g2 = gcd_backend(&a.denom.0, &b.denom.0);
        let n = div_exact(&a.numer.0, &g1) * div_exact(&b.denom.0, &g2);
        let d = div_exact(&a.denom.0, &g2) * div_exact(&b.numer.0, &g1);
        let (n, d) = if d.is_negative() { (-n, -d) } else { (n, d) };
        Rational {
            numer: Integer(n),
            denom: Integer(d),
        }
    }

    #[inline]
    fn add_in_place(a: &mut Rational, b: &Rational) {
        *a = Self::add_sub(a, b, false);
    }
    #[inline]
    fn sub_in_place(a: &mut Rational, b: &Rational) {
        *a = Self::add_sub(a, b, true);
    }
    #[inline]
    fn mul_in_place(a: &mut Rational, b: &Rational) {
        *a = Self::mul_ref(a, b);
    }
    #[inline]
    fn div_in_place(a: &mut Rational, b: &Rational) {
        *a = Self::div_ref(a, b);
    }
    #[inline]
    fn neg_owned(a: Rational) -> Rational {
        Rational {
            numer: Integer(-a.numer.0),
            denom: a.denom,
        }
    }
}

impl Rational {
    /// `numer/denom` in lowest terms for a denominator the caller knows not
    /// to be zero: the contract of `Ratio::new`, for the crate's own code.  A
    /// zero denominator panics in the backend's integer division, as `/`
    /// does; [`Rational::new`] returns an error.
    #[allow(
        dead_code,
        reason = "for the crate's own use of the number types (package N2)"
    )]
    pub(crate) fn from_parts(numer: Integer, denom: Integer) -> Rational {
        if denom.is_zero() {
            return Rational::from(numer / denom);
        }
        Self::reduced(numer.0, denom.0)
    }

    /// `1/self` for a value the caller knows not to be zero: the contract of
    /// `Ratio::recip`.  Zero panics in the backend's integer division, as `/`
    /// does; [`Rational::recip`] returns `None`.
    pub(crate) fn inverse(&self) -> Rational {
        self.recip()
            .unwrap_or_else(|| Rational::from(&self.denom / &self.numer))
    }

    /// `self^exp`, the contract of `Ratio::pow`: a negative power of zero
    /// panics as [`inverse`](Self::inverse) does; [`Rational::pow`] returns
    /// `None`.
    pub(crate) fn powi(&self, exp: i32) -> Rational {
        self.checked_pow(exp).unwrap_or_else(|| self.inverse())
    }

    /// `self^exp` for a length.
    pub(crate) fn pow_u64(&self, exp: u64) -> Rational {
        // Powers of coprime integers are coprime: no gcd.
        Rational {
            numer: self.numer.pow_u64(exp),
            denom: self.denom.pow_u64(exp),
        }
    }

    /// `numer/denom` for parts known to be coprime with `denom > 0`: no gcd
    /// is taken (the replacement of `Ratio::new_raw` for results that are
    /// reduced by construction).
    #[inline]
    pub(crate) fn new_raw_reduced(numer: Integer, denom: Integer) -> Rational {
        debug_assert!(denom.is_positive(), "denominator must be positive");
        debug_assert!(
            numer.gcd(&denom).is_one(),
            "numerator and denominator must be coprime"
        );
        Rational { numer, denom }
    }
}

number_ops!(Rational, neg: Rational::neg_owned,
    scalars: [Integer, i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize], {
    Add::add / AddAssign::add_assign => Rational::add_ref, Rational::add_in_place;
    Sub::sub / SubAssign::sub_assign => Rational::sub_ref, Rational::sub_in_place;
    Mul::mul / MulAssign::mul_assign => Rational::mul_ref, Rational::mul_in_place;
    Div::div / DivAssign::div_assign => Rational::div_ref, Rational::div_in_place;
});

impl Default for Rational {
    /// `0` (a derived `Default` would be `0/0`).
    fn default() -> Rational {
        Rational::zero()
    }
}

impl Ord for Rational {
    fn cmp(&self, other: &Rational) -> Ordering {
        // Equal denominators — two integers among them.
        if self.denom == other.denom {
            return self.numer.cmp(&other.numer);
        }
        // a/b ⋚ c/d  ⇔  a·d ⋚ c·b, the denominators being positive.
        if let Some((an, ad)) = self.small()
            && let Some((bn, bd)) = other.small()
        {
            return (i128::from(an) * i128::from(bd)).cmp(&(i128::from(bn) * i128::from(ad)));
        }
        let (sa, sb) = (self.numer.0.sign(), other.numer.0.sign());
        if sa != sb {
            return sa.cmp(&sb);
        }
        // The same sign, and not zero (two zeros have equal denominators):
        // compare the magnitudes |a|·d and |c|·b.  A product of numbers of
        // x and y bits lies in [2^(x+y−2), 2^(x+y)), so lengths two apart
        // decide without multiplying; then the leading bits do, unless the
        // values agree to about 60 bits; only then the products are formed.
        let (a, b) = (self.numer.0.magnitude(), self.denom.0.magnitude());
        let (c, d) = (other.numer.0.magnitude(), other.denom.0.magnitude());
        let left = a.bits() + d.bits();
        let right = c.bits() + b.bits();
        let magnitudes = if left + 1 < right {
            Ordering::Less
        } else if right + 1 < left {
            Ordering::Greater
        } else if let Some(decided) = cmp_products_by_leading_bits(a, d, c, b) {
            decided
        } else {
            (a * d).cmp(&(c * b))
        };
        if sa == Sign::Minus {
            magnitudes.reverse()
        } else {
            magnitudes
        }
    }
}

impl PartialOrd for Rational {
    #[inline]
    fn partial_cmp(&self, other: &Rational) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

// ── Conversions ─────────────────────────────────────────────────────────

impl From<Integer> for Rational {
    #[inline]
    fn from(n: Integer) -> Rational {
        Rational {
            numer: n,
            denom: Integer::one(),
        }
    }
}

macro_rules! rational_from_primitive {
    ($($t:ty),+) => {$(
        impl From<$t> for Rational {
            #[inline]
            fn from(n: $t) -> Rational {
                Rational::from(Integer::from(n))
            }
        }
    )+};
}
rational_from_primitive!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

impl FromStr for Rational {
    type Err = SymplexError;

    /// `"p"` or `"p/q"`, each part an integer as [`Integer`] parses it;
    /// reduced.  No whitespace.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] for a part that is not an integer
    /// or a zero denominator.
    fn from_str(s: &str) -> Result<Rational, SymplexError> {
        let bad = |reason: String| SymplexError::invalid_argument("Rational::from_str", reason);
        let (numer, denom) = match s.split_once('/') {
            Some((n, d)) => (n, Some(d)),
            None => (s, None),
        };
        let numer: BigInt = numer
            .parse()
            .map_err(|e| bad(format!("invalid numerator {numer:?}: {e}")))?;
        let Some(denom) = denom else {
            return Ok(Rational::from(Integer(numer)));
        };
        let denom: BigInt = denom
            .parse()
            .map_err(|e| bad(format!("invalid denominator {denom:?}: {e}")))?;
        if denom.is_zero() {
            return Err(bad("the denominator is zero".to_string()));
        }
        Ok(Rational::reduced(numer, denom))
    }
}

serde_as_text!(Rational, "a rational number as a string, \"p\" or \"p/q\"");

impl fmt::Display for Rational {
    /// `"3/2"`, and `"5"` for an integer.  Width, fill, alignment and `+`
    /// apply to the whole number, as for an integer.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if f.width().is_none() && !f.sign_plus() {
            return if self.is_integer() {
                write!(f, "{}", self.numer)
            } else {
                write!(f, "{}/{}", self.numer, self.denom)
            };
        }
        let digits = if self.is_integer() {
            self.numer.0.magnitude().to_string()
        } else {
            format!("{}/{}", self.numer.0.magnitude(), self.denom)
        };
        f.pad_integral(!self.is_negative(), "", &digits)
    }
}

impl fmt::Debug for Rational {
    /// The number itself, as `Display` prints it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(n: i64, d: i64) -> Rational {
        Rational::new(n, d).unwrap()
    }

    #[test]
    fn construction_normalises() {
        assert_eq!(r(2, 4), r(1, 2));
        assert_eq!(r(3, -6).to_string(), "-1/2");
        assert_eq!(r(0, -5), Rational::zero());
        assert_eq!(*r(0, -5).denom(), Integer::one());
        assert_eq!(r(i64::MIN, i64::MIN), Rational::one());
        assert_eq!(r(i64::MIN, 1).to_string(), i64::MIN.to_string());
        assert_eq!(r(1, i64::MIN).to_string(), "-1/9223372036854775808");
        assert!(Rational::new(1, 0).is_err());
        assert_eq!(Rational::default(), Rational::zero());
        assert!(Rational::default().denom().is_one());
    }

    /// The crate-private constructor has the contract of `Ratio::new`: it
    /// reduces, normalises the sign, and panics on a zero denominator.
    #[test]
    fn from_parts_is_ratio_new() {
        let wide = i128::from(i64::MAX) * 6;
        for (n, d) in [
            (6, -4),
            (0, -5),
            (-7, 1),
            (wide, 9),
            (5, -wide),
            (wide, wide),
        ] {
            let new = Rational::from_parts(Integer::from(n), Integer::from(d));
            let old = num_rational::Ratio::new(BigInt::from(n), BigInt::from(d));
            assert_eq!((&new.numer.0, &new.denom.0), (old.numer(), old.denom()));
        }
        for n in [0, 1] {
            let zero = std::panic::catch_unwind(|| {
                Rational::from_parts(Integer::from(n), Integer::zero())
            });
            assert!(zero.is_err());
        }
    }

    #[test]
    fn arithmetic_small() {
        assert_eq!(r(1, 2) + r(1, 3), r(5, 6));
        assert_eq!(r(1, 6) + r(1, 3), r(1, 2));
        assert_eq!(r(1, 2) - r(1, 2), Rational::zero());
        assert_eq!(r(2, 3) * r(3, 4), r(1, 2));
        assert_eq!(r(2, 3) / r(-4, 9), r(-3, 2));
        assert_eq!(&r(1, 2) * 4, Rational::from(2));
        assert_eq!(-r(1, 2), r(-1, 2));
        let mut x = r(1, 2);
        x += r(1, 2);
        x -= 3;
        x *= &r(1, 4);
        x /= r(1, 8);
        assert_eq!(x, Rational::from(-4));
    }

    #[test]
    fn arithmetic_at_the_word_boundary() {
        // Results that leave the machine range inside the small path.
        let big = r(i64::MAX, 1);
        assert_eq!((&big + &big).to_string(), "18446744073709551614");
        assert_eq!(
            (&big * &big).to_string(),
            "85070591730234615847396907784232501249"
        );
        let tiny = r(1, i64::MAX);
        assert_eq!(
            (&tiny * &tiny).to_string(),
            "1/85070591730234615847396907784232501249"
        );
        let min = r(i64::MIN, 1);
        assert_eq!((&min - &big).to_string(), "-18446744073709551615");
        assert_eq!(
            (&min * &min).to_string(),
            "85070591730234615865843651857942052864"
        );
        assert_eq!((&min / &min), Rational::one());
        // A sum that leaves the word before its gcd is taken.
        let third = r(i64::MIN, 3);
        assert_eq!((&third + &third).to_string(), "-18446744073709551616/3");
        assert_eq!(
            (r(i64::MAX, 6) + r(i64::MAX, 3)).to_string(),
            "9223372036854775807/2"
        );
        assert_eq!(r(i64::MAX, 6) - r(i64::MAX, 6), Rational::zero());
        // One operand whose denominator is 2⁶³: the long path.
        assert_eq!(
            r(i64::MIN, i64::MAX) * r(i64::MAX, i64::MIN),
            Rational::one()
        );
        assert_eq!((r(6, 35) * r(49, 9)).to_string(), "14/15");
        assert_eq!((r(6, 35) / r(9, 49)).to_string(), "14/15");
        assert_eq!(
            (&tiny / &min).to_string(),
            "-1/85070591730234615856620279821087277056"
        );
    }

    #[test]
    fn rounding() {
        for (n, d, floor, ceil, round, trunc) in [
            (7, 2, 3, 4, 4, 3),
            (-7, 2, -4, -3, -4, -3),
            (5, 3, 1, 2, 2, 1),
            (-5, 3, -2, -1, -2, -1),
            (1, 3, 0, 1, 0, 0),
            (-1, 3, -1, 0, 0, 0),
            (6, 3, 2, 2, 2, 2),
        ] {
            let x = r(n, d);
            assert_eq!(x.floor(), Integer::from(floor), "floor {x}");
            assert_eq!(x.ceil(), Integer::from(ceil), "ceil {x}");
            assert_eq!(x.round(), Integer::from(round), "round {x}");
            assert_eq!(x.trunc(), Integer::from(trunc), "trunc {x}");
            assert_eq!(Rational::from(x.trunc()) + x.fract(), x);
        }
        assert_eq!(r(6, 3).to_integer(), Some(Integer::from(2)));
        assert_eq!(r(7, 2).to_integer(), None);
    }

    #[test]
    fn zero_has_no_reciprocal_and_no_negative_power() {
        assert_eq!(Rational::zero().recip(), None);
        assert_eq!(Rational::zero().checked_pow(-1), None);
        assert_eq!(Rational::zero().checked_pow(0), Some(Rational::one()));
        assert_eq!(r(-2, 3).recip(), Some(r(-3, 2)));
        assert_eq!(r(-2, 3).checked_pow(-3), Some(r(-27, 8)));
        assert_eq!(r(2, 3).checked_pow(2), Some(r(4, 9)));
    }

    #[test]
    #[should_panic(expected = "divide by zero")]
    fn division_by_zero_panics_like_integer_division() {
        let _ = r(1, 2) / Rational::zero();
    }

    #[test]
    fn order_is_the_order_of_the_values() {
        let mut xs = [
            r(1, 2),
            r(-1, 3),
            r(2, 3),
            Rational::zero(),
            r(-5, 1),
            r(1, 3),
        ];
        xs.sort();
        let shown: Vec<String> = xs.iter().map(ToString::to_string).collect();
        assert_eq!(shown, ["-5", "-1/3", "0", "1/3", "1/2", "2/3"]);
    }

    #[test]
    fn long_values_are_ordered_by_leading_bits_or_by_their_products() {
        let n = Integer::from(10).pow(300);
        // 1 + 1/N and 1 + 1/(N + 1) agree in a thousand leading bits.
        let a = Rational::new(n.clone() + 1, n.clone()).unwrap();
        let b = Rational::new(n.clone() + 2, n.clone() + 1).unwrap();
        assert!(b < a && a > b);
        assert!(-&a < -&b);
        assert_eq!(a.cmp(&a.clone()), Ordering::Equal);
        // Different leading bits: no product is formed.
        let c = Rational::new(n.clone() * 3, n.clone() - 7).unwrap();
        assert!(a < c && b < c && -&c < -&a);
        let d = Rational::new(n.clone() * 3 + 1, n.clone() - 7).unwrap();
        assert!(c < d);
        // A long value against a short one.
        assert!(3 < d && d < 4);
        assert!(n.clone() > a);
    }

    #[test]
    fn display_pads_like_an_integer() {
        assert_eq!(format!("{:>6}", r(-3, 2)), "  -3/2");
        assert_eq!(format!("{:<6}|", r(3, 2)), "3/2   |");
        assert_eq!(format!("{:+}", r(3, 2)), "+3/2");
        assert_eq!(format!("{:06}", r(-3, 2)), "-003/2");
        assert_eq!(format!("{:?}", r(-3, 2)), "-3/2");
    }

    #[test]
    fn parsing() {
        assert_eq!("6/-4".parse::<Rational>().unwrap(), r(-3, 2));
        assert_eq!("42".parse::<Rational>().unwrap(), Rational::from(42));
        assert!("1/0".parse::<Rational>().is_err());
        assert!(" 1/2".parse::<Rational>().is_err());
        assert!("1/2/3".parse::<Rational>().is_err());
        assert!("".parse::<Rational>().is_err());
    }

    #[test]
    fn f64_conversions() {
        assert_eq!(r(1, 3).to_f64(), 1.0 / 3.0);
        assert_eq!(r(-5, 2).to_f64(), -2.5);
        assert_eq!(Rational::zero().to_f64().to_bits(), 0);
        let huge = Rational::from(Integer::from(10).pow(400));
        assert_eq!(huge.to_f64(), f64::INFINITY);
        assert_eq!((-huge.clone()).to_f64(), f64::NEG_INFINITY);
        let tiny = huge.recip().unwrap();
        assert_eq!(tiny.to_f64().to_bits(), 0);
        assert_eq!((-tiny).to_f64().to_bits(), 1 << 63);
        for x in [
            0.1,
            -0.1,
            1e300,
            5e-324,
            f64::MAX,
            f64::MIN_POSITIVE,
            2.5,
            -0.0,
        ] {
            let q = Rational::from_f64_exact(x).unwrap();
            assert_eq!(q.to_f64(), x, "{x:e}");
        }
        assert!(Rational::from_f64_exact(f64::INFINITY).is_none());
        assert_eq!(Rational::from_f64_exact(0.75).unwrap(), r(3, 4));
    }

    #[test]
    fn the_unchecked_constructor_keeps_the_parts() {
        let x = Rational::new_raw_reduced(Integer::from(-3), Integer::from(2));
        assert_eq!(x, r(-3, 2));
    }
}
