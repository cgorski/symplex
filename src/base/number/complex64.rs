//! [`Complex64`]: a complex number of two `f64`.

use std::fmt;
use std::iter::{Product, Sum};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// A complex number of two `f64`: a machine-precision value.
///
/// The operators `+ - * /` and their assigning forms take a `Complex64` or
/// an `f64` on either side, by value or by reference.  They round as the
/// `f64` operations they are made of do; there is no error bound.  A zero
/// divisor does not panic: as for `f64`, the parts of the result are `NaN`
/// or infinite.  `==` compares the parts, so a value with a `NaN` part is not
/// equal to itself.
///
/// The elementary functions ([`exp`](Self::exp), [`ln`](Self::ln),
/// [`sqrt`](Self::sqrt), [`powc`](Self::powc), the circular and hyperbolic
/// functions and their inverses) give principal values, in the same machine
/// arithmetic.
///
/// `Display` prints `3+4i`; a precision (`{:.2}`) applies to both parts and a
/// width to the whole.  The serde form is `{"re": 3.0, "im": 4.0}` (JSON has
/// no `NaN` and no infinity: such a part does not come back).
///
/// # Examples
///
/// ```
/// use symplex::num::Complex64;
///
/// let z = Complex64::new(3.0, 4.0);
/// assert_eq!(z.norm(), 5.0);
/// assert_eq!(z * z.conj(), Complex64::from(25.0));
/// assert_eq!(2.0 * z - 1.0, Complex64::new(5.0, 8.0));
/// assert_eq!(z / Complex64::I, Complex64::new(4.0, -3.0));
/// assert_eq!(z.to_string(), "3+4i");
/// assert_eq!(format!("{:.1}", z.conj()), "3.0-4.0i");
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Complex64 {
    /// The real part.
    pub re: f64,
    /// The imaginary part.
    pub im: f64,
}

/// The binary exponents between which [`Complex64::quotient`] uses the
/// textbook formula: with the larger part of each operand in
/// `[2⁻⁵⁰⁰, 2⁵⁰⁰]`, every product is below `2¹⁰⁰⁰` and the squared norm of the
/// divisor above `2⁻¹⁰⁰⁰`, so nothing overflows, and a part that underflows is
/// below `2⁻⁷⁴` of the result.
const PLAIN_EXPONENTS: std::ops::RangeInclusive<i32> = -500..=500;

/// `2ᵏ` for `−1022 ≤ k ≤ 1023`.
fn pow2(k: i32) -> f64 {
    f64::from_bits(((1023 + k) as u64) << 52)
}

/// `⌊log₂ x⌋` of a finite `x > 0`; `−1077` for `0`, which no scaling changes.
fn exponent(x: f64) -> i32 {
    let biased = |x: f64| ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    if x < f64::MIN_POSITIVE {
        // Subnormal: 2⁵⁴·x is normal, exactly.
        biased(x * pow2(54)) - 54
    } else {
        biased(x)
    }
}

/// `x·2ᵏ` for `|k| ≤ 2200`, in steps that stay within the exponent range of a
/// power of two.
fn scale(mut x: f64, mut k: i32) -> f64 {
    while k != 0 {
        let step = k.clamp(-1000, 1000);
        x *= pow2(step);
        k -= step;
    }
    x
}

impl Complex64 {
    /// The imaginary unit.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// assert_eq!(Complex64::I * Complex64::I, Complex64::from(-1.0));
    /// ```
    pub const I: Complex64 = Complex64::new(0.0, 1.0);

    /// `re + im·i`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// const Z: Complex64 = Complex64::new(1.5, -2.0);
    /// assert_eq!((Z.re, Z.im), (1.5, -2.0));
    /// ```
    #[inline]
    #[must_use]
    pub const fn new(re: f64, im: f64) -> Complex64 {
        Complex64 { re, im }
    }

    /// The absolute value `√(re² + im²)`, without overflow or underflow on
    /// the way.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// assert_eq!(Complex64::new(3.0, -4.0).norm(), 5.0);
    /// assert!(Complex64::new(1e200, 1e200).norm() < 1.5e200);
    /// ```
    #[inline]
    #[must_use]
    pub fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// The square of the absolute value, `re² + im²`; `∞` when that is
    /// beyond the range of `f64`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// assert_eq!(Complex64::new(3.0, -4.0).norm_sqr(), 25.0);
    /// ```
    #[inline]
    #[must_use]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// The argument in `[-π, π]`, as `im.atan2(re)`: the sign of a zero
    /// imaginary part chooses the side of the cut along the negative axis.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::f64::consts::{FRAC_PI_2, PI};
    /// use symplex::num::Complex64;
    ///
    /// assert_eq!(Complex64::I.arg(), FRAC_PI_2);
    /// assert_eq!(Complex64::new(-1.0, 0.0).arg(), PI);
    /// assert_eq!(Complex64::new(-1.0, -0.0).arg(), -PI);
    /// ```
    #[inline]
    #[must_use]
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    /// The complex conjugate `re − im·i`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// assert_eq!(Complex64::new(3.0, 4.0).conj(), Complex64::new(3.0, -4.0));
    /// ```
    #[inline]
    #[must_use]
    pub fn conj(self) -> Complex64 {
        Complex64::new(self.re, -self.im)
    }

    /// Whether either part is `NaN`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// assert!(Complex64::new(0.0, f64::NAN).is_nan());
    /// assert!(!Complex64::new(0.0, f64::INFINITY).is_nan());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_nan(self) -> bool {
        self.re.is_nan() || self.im.is_nan()
    }

    /// Whether both parts are finite: neither `NaN` nor infinite.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// assert!(Complex64::new(1.0, -2.0).is_finite());
    /// assert!(!Complex64::new(1.0, f64::INFINITY).is_finite());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    fn sum(self, b: Complex64) -> Complex64 {
        Complex64::new(self.re + b.re, self.im + b.im)
    }

    fn difference(self, b: Complex64) -> Complex64 {
        Complex64::new(self.re - b.re, self.im - b.im)
    }

    fn product(self, b: Complex64) -> Complex64 {
        Complex64::new(
            self.re * b.re - self.im * b.im,
            self.re * b.im + self.im * b.re,
        )
    }

    /// `self·conj(b)/|b|²`; operands with parts outside
    /// [`PLAIN_EXPONENTS`] are scaled by powers of two first, so that the
    /// quotient is right whenever it is in range (`1/(10²⁰⁰ + 10²⁰⁰i)` is
    /// `0` by the formula alone, because `|b|²` overflows).
    fn quotient(self, b: Complex64) -> Complex64 {
        let plain = |a: Complex64, b: Complex64| {
            let n = b.norm_sqr();
            Complex64::new(
                (a.re * b.re + a.im * b.im) / n,
                (a.im * b.re - a.re * b.im) / n,
            )
        };
        let size = |z: Complex64| z.re.abs().max(z.im.abs());
        let (size_a, size_b) = (size(self), size(b));
        if !self.is_finite() || !b.is_finite() {
            return plain(self, b);
        }
        let (ka, kb) = (exponent(size_a), exponent(size_b));
        if PLAIN_EXPONENTS.contains(&ka) && PLAIN_EXPONENTS.contains(&kb) {
            return plain(self, b);
        }
        let by = |z: Complex64, k: i32| Complex64::new(scale(z.re, k), scale(z.im, k));
        by(plain(by(self, -ka), by(b, -kb)), ka - kb)
    }
}

/// One operator between `Complex64` and `Complex64`, `Complex64` and `f64`,
/// `f64` and `Complex64`, for operands by value and by reference, and its
/// assigning form.
macro_rules! complex_op {
    ($Op:ident :: $op:ident / $Assign:ident :: $assign:ident,
     |$a:ident, $b:ident| $both:expr, |$z:ident, $x:ident| $right:expr, |$y:ident, $w:ident| $left:expr) => {
        complex_op!(@forms $Op::$op, Complex64, Complex64, |$a, $b| $both);
        complex_op!(@forms $Op::$op, Complex64, f64, |$z, $x| $right);
        complex_op!(@forms $Op::$op, f64, Complex64, |$y, $w| $left);
        complex_op!(@assign $Op::$op, $Assign::$assign, Complex64);
        complex_op!(@assign $Op::$op, $Assign::$assign, f64);
    };
    (@forms $Op:ident :: $op:ident, $L:ty, $R:ty, |$a:ident, $b:ident| $value:expr) => {
        impl $Op<$R> for $L {
            type Output = Complex64;
            #[inline]
            fn $op(self, $b: $R) -> Complex64 {
                let $a = self;
                $value
            }
        }
        impl $Op<&$R> for $L {
            type Output = Complex64;
            #[inline]
            fn $op(self, rhs: &$R) -> Complex64 {
                $Op::$op(self, *rhs)
            }
        }
        impl $Op<$R> for &$L {
            type Output = Complex64;
            #[inline]
            fn $op(self, rhs: $R) -> Complex64 {
                $Op::$op(*self, rhs)
            }
        }
        impl $Op<&$R> for &$L {
            type Output = Complex64;
            #[inline]
            fn $op(self, rhs: &$R) -> Complex64 {
                $Op::$op(*self, *rhs)
            }
        }
    };
    (@assign $Op:ident :: $op:ident, $Assign:ident :: $assign:ident, $R:ty) => {
        impl $Assign<$R> for Complex64 {
            #[inline]
            fn $assign(&mut self, rhs: $R) {
                *self = $Op::$op(*self, rhs);
            }
        }
        impl $Assign<&$R> for Complex64 {
            #[inline]
            fn $assign(&mut self, rhs: &$R) {
                *self = $Op::$op(*self, *rhs);
            }
        }
    };
}

// A real operand acts on the parts it has: `z + x` leaves `im` as it is.
complex_op!(
    Add::add / AddAssign::add_assign,
    |a, b| a.sum(b),
    |z, x| Complex64::new(z.re + x, z.im),
    |x, z| Complex64::new(x + z.re, z.im)
);
complex_op!(
    Sub::sub / SubAssign::sub_assign,
    |a, b| a.difference(b),
    |z, x| Complex64::new(z.re - x, z.im),
    |x, z| Complex64::new(x - z.re, 0.0 - z.im)
);
complex_op!(
    Mul::mul / MulAssign::mul_assign,
    |a, b| a.product(b),
    |z, x| Complex64::new(z.re * x, z.im * x),
    |x, z| Complex64::new(x * z.re, x * z.im)
);
complex_op!(
    Div::div / DivAssign::div_assign,
    |a, b| a.quotient(b),
    |z, x| Complex64::new(z.re / x, z.im / x),
    |x, z| Complex64::from(x).quotient(z)
);

impl Neg for Complex64 {
    type Output = Complex64;
    #[inline]
    fn neg(self) -> Complex64 {
        Complex64::new(-self.re, -self.im)
    }
}

impl Neg for &Complex64 {
    type Output = Complex64;
    #[inline]
    fn neg(self) -> Complex64 {
        -*self
    }
}

impl Sum for Complex64 {
    fn sum<I: Iterator<Item = Complex64>>(iter: I) -> Complex64 {
        iter.fold(Complex64::default(), |acc, z| acc + z)
    }
}

impl<'a> Sum<&'a Complex64> for Complex64 {
    fn sum<I: Iterator<Item = &'a Complex64>>(iter: I) -> Complex64 {
        iter.copied().sum()
    }
}

impl Product for Complex64 {
    fn product<I: Iterator<Item = Complex64>>(iter: I) -> Complex64 {
        iter.fold(Complex64::from(1.0), |acc, z| acc * z)
    }
}

impl<'a> Product<&'a Complex64> for Complex64 {
    fn product<I: Iterator<Item = &'a Complex64>>(iter: I) -> Complex64 {
        iter.copied().product()
    }
}

impl From<f64> for Complex64 {
    /// The real number `re`, with imaginary part `0`.
    #[inline]
    fn from(re: f64) -> Complex64 {
        Complex64::new(re, 0.0)
    }
}

impl From<(f64, f64)> for Complex64 {
    /// `(re, im)`.
    #[inline]
    fn from((re, im): (f64, f64)) -> Complex64 {
        Complex64::new(re, im)
    }
}

impl From<Complex64> for (f64, f64) {
    /// `(re, im)`.
    #[inline]
    fn from(z: Complex64) -> (f64, f64) {
        (z.re, z.im)
    }
}

impl fmt::Display for Complex64 {
    /// `re+imi` or `re-imi`, both parts always.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The sign of a part is printed by hand; a zero keeps its own.
        let magnitude = |x: f64| if x < 0.0 { -x } else { x };
        let sign = if self.re < 0.0 {
            "-"
        } else if f.sign_plus() {
            "+"
        } else {
            ""
        };
        let joint = if self.im < 0.0 { '-' } else { '+' };
        let (re, im) = (magnitude(self.re), magnitude(self.im));
        let text = match f.precision() {
            Some(p) => format!("{sign}{re:.p$}{joint}{im:.p$}i"),
            None => format!("{sign}{re}{joint}{im}i"),
        };
        match f.width() {
            None => f.write_str(&text),
            // Numbers are aligned to the right unless the format says otherwise.
            Some(w) => match f.align() {
                Some(fmt::Alignment::Left) => write!(f, "{text:<w$}"),
                Some(fmt::Alignment::Center) => write!(f, "{text:^w$}"),
                _ => write!(f, "{text:>w$}"),
            },
        }
    }
}
