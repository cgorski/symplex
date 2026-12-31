//! The elementary functions of [`Complex64`], in machine arithmetic.
//!
//! The formulas are those of `num-complex` 0.4 (MIT OR Apache-2.0), operation
//! for operation, so that the values are the ones it gives, bit for bit
//! (`proptest_number_types::complex_functions`; only `acosh` beyond `2⁵⁰⁰`
//! differs, where the old quotient overflowed on the way): the principal
//! branch everywhere, no bound on the error.  For guaranteed digits evaluate
//! an expression ([`Ex::eval_decimal`](crate::api::expr::Ex::eval_decimal)).

use super::Complex64;

const ONE: Complex64 = Complex64::new(1.0, 0.0);
const TWO: Complex64 = Complex64::new(2.0, 0.0);

impl Complex64 {
    #[inline]
    pub(crate) fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }

    fn unscale(self, t: f64) -> Complex64 {
        Complex64::new(self.re / t, self.im / t)
    }

    /// `r·e^(iθ)`: the number with absolute value `r` and argument `theta`, the
    /// inverse of [`norm`](Self::norm) and [`arg`](Self::arg).
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = Complex64::from_polar(2.0, std::f64::consts::FRAC_PI_2);
    /// assert!((z - 2.0 * Complex64::I).norm() < 1e-15);
    /// ```
    #[must_use]
    pub fn from_polar(r: f64, theta: f64) -> Complex64 {
        Complex64::new(r * theta.cos(), r * theta.sin())
    }

    /// `self^exp` by repeated squaring; a negative power through `1/self`.  The
    /// parts of a negative power of `0` are `NaN`, as those of `1/0` are.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = Complex64::new(1.0, 1.0);
    /// assert_eq!(z.powi(4), Complex64::from(-4.0));
    /// assert_eq!(z.powi(-2), Complex64::new(0.0, -0.5));
    /// assert_eq!(z.powi(0), Complex64::from(1.0));
    /// ```
    #[must_use]
    pub fn powi(self, exp: i32) -> Complex64 {
        let mut base = self;
        if exp < 0 {
            let n = self.norm_sqr();
            base = Complex64::new(self.re / n, -self.im / n);
        }
        let mut exp = exp.unsigned_abs();
        if exp == 0 {
            return ONE;
        }
        while exp & 1 == 0 {
            base = base * base;
            exp >>= 1;
        }
        let mut acc = base;
        while exp > 1 {
            exp >>= 1;
            base = base * base;
            if exp & 1 == 1 {
                acc *= base;
            }
        }
        acc
    }

    /// The principal value of `self^exp` for a real exponent:
    /// `|z|^exp · e^(i·exp·arg z)`; `1` for the exponent `0`.  An integer power is
    /// more accurate with [`powi`](Self::powi).
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = Complex64::from(-8.0).powf(1.0 / 3.0);   // not the real root -2
    /// assert!((z - Complex64::new(1.0, 3.0_f64.sqrt())).norm() < 1e-14);
    /// ```
    #[must_use]
    pub fn powf(self, exp: f64) -> Complex64 {
        if Complex64::from(exp).is_zero() {
            return ONE;
        }
        Complex64::from_polar(self.norm().powf(exp), self.arg() * exp)
    }

    /// The principal value `e^(exp·ln z)` of `self^exp`; `1` for the exponent `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = Complex64::I.powc(Complex64::I);
    /// assert!((z - (-std::f64::consts::FRAC_PI_2).exp()).norm() < 1e-15);
    /// ```
    #[must_use]
    pub fn powc(self, exp: Complex64) -> Complex64 {
        if exp.is_zero() {
            return ONE;
        }
        (exp * self.ln()).exp()
    }

    /// The exponential `e^z`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = (Complex64::I * std::f64::consts::PI).exp();
    /// assert!((z + 1.0).norm() < 1e-15);
    /// ```
    #[must_use]
    pub fn exp(self) -> Complex64 {
        let Complex64 { re, mut im } = self;
        if re.is_infinite() {
            if re < 0.0 {
                if !im.is_finite() {
                    return Complex64::new(0.0, 0.0);
                }
            } else if im == 0.0 || !im.is_finite() {
                if im.is_infinite() {
                    im = f64::NAN;
                }
                return Complex64::new(re, im);
            }
        } else if re.is_nan() && im == 0.0 {
            return self;
        }
        Complex64::from_polar(re.exp(), im)
    }

    /// The principal logarithm `ln|z| + i·arg z`, with imaginary part in
    /// `[-π, π]`: the cut is the negative real axis, on which the sign of a zero
    /// imaginary part says from which side it is reached.  `ln 0` has the real part
    /// `-∞`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = Complex64::from(-1.0).ln();
    /// assert_eq!(z, Complex64::new(0.0, std::f64::consts::PI));
    /// ```
    #[must_use]
    pub fn ln(self) -> Complex64 {
        Complex64::new(self.norm().ln(), self.arg())
    }

    /// The principal square root: real part `≥ 0`, the cut on the negative real
    /// axis.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// assert_eq!(Complex64::from(-4.0).sqrt(), Complex64::new(0.0, 2.0));
    /// assert_eq!(Complex64::new(-4.0, -0.0).sqrt(), Complex64::new(0.0, -2.0));
    /// ```
    #[must_use]
    pub fn sqrt(self) -> Complex64 {
        if self.im == 0.0 {
            if self.re.is_sign_positive() {
                return Complex64::new(self.re.sqrt(), self.im);
            }
            let im = (-self.re).sqrt();
            return Complex64::new(0.0, if self.im.is_sign_positive() { im } else { -im });
        }
        if self.re == 0.0 {
            let x = (self.im.abs() / 2.0).sqrt();
            return Complex64::new(x, if self.im.is_sign_positive() { x } else { -x });
        }
        Complex64::from_polar(self.norm().sqrt(), self.arg() / 2.0)
    }

    /// The sine.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = Complex64::I.sin();
    /// assert_eq!(z, Complex64::new(0.0, 1.0_f64.sinh()));
    /// ```
    #[must_use]
    pub fn sin(self) -> Complex64 {
        Complex64::new(
            self.re.sin() * self.im.cosh(),
            self.re.cos() * self.im.sinh(),
        )
    }

    /// The cosine.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = Complex64::I.cos();
    /// assert_eq!((z.re, z.im), (1.0_f64.cosh(), 0.0));
    /// ```
    #[must_use]
    pub fn cos(self) -> Complex64 {
        Complex64::new(
            self.re.cos() * self.im.cosh(),
            -self.re.sin() * self.im.sinh(),
        )
    }

    /// The tangent.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = Complex64::I.tan();
    /// assert!((z - Complex64::I * 1.0_f64.tanh()).norm() < 1e-15);
    /// ```
    #[must_use]
    pub fn tan(self) -> Complex64 {
        let (re, im) = (self.re + self.re, self.im + self.im);
        Complex64::new(re.sin(), im.sinh()).unscale(re.cos() + im.cosh())
    }

    /// The principal arcsine: the cuts are the real axis outside `[-1, 1]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = Complex64::from(2.0).asin();
    /// assert!((z.sin() - 2.0).norm() < 1e-14);
    /// ```
    #[must_use]
    pub fn asin(self) -> Complex64 {
        let i = Complex64::I;
        -i * ((ONE - self * self).sqrt() + i * self).ln()
    }

    /// The principal arccosine: the cuts are the real axis outside `[-1, 1]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = Complex64::from(2.0).acos();
    /// assert!((z.cos() - 2.0).norm() < 1e-14);
    /// ```
    #[must_use]
    pub fn acos(self) -> Complex64 {
        let i = Complex64::I;
        -i * (i * (ONE - self * self).sqrt() + self).ln()
    }

    /// The principal arctangent: the cuts are the imaginary axis outside
    /// `[-i, i]`; `±i·∞` at `±i`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = Complex64::from(1.0).atan();
    /// assert!((z - std::f64::consts::FRAC_PI_4).norm() < 1e-15);
    /// ```
    #[must_use]
    pub fn atan(self) -> Complex64 {
        let i = Complex64::I;
        if self == i {
            return Complex64::new(0.0, f64::INFINITY);
        } else if self == -i {
            return Complex64::new(0.0, f64::NEG_INFINITY);
        }
        ((ONE + i * self).ln() - (ONE - i * self).ln()) / (TWO * i)
    }

    /// The hyperbolic sine.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = Complex64::I.sinh();
    /// assert_eq!(z, Complex64::new(0.0, 1.0_f64.sin()));
    /// ```
    #[must_use]
    pub fn sinh(self) -> Complex64 {
        Complex64::new(
            self.re.sinh() * self.im.cos(),
            self.re.cosh() * self.im.sin(),
        )
    }

    /// The hyperbolic cosine.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = Complex64::I.cosh();
    /// assert_eq!((z.re, z.im), (1.0_f64.cos(), 0.0));
    /// ```
    #[must_use]
    pub fn cosh(self) -> Complex64 {
        Complex64::new(
            self.re.cosh() * self.im.cos(),
            self.re.sinh() * self.im.sin(),
        )
    }

    /// The hyperbolic tangent.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = Complex64::I.tanh();
    /// assert!((z - Complex64::I * 1.0_f64.tan()).norm() < 1e-15);
    /// ```
    #[must_use]
    pub fn tanh(self) -> Complex64 {
        let (re, im) = (self.re + self.re, self.im + self.im);
        Complex64::new(re.sinh(), im.sin()).unscale(re.cosh() + im.cos())
    }

    /// The principal inverse hyperbolic sine: the cuts are the imaginary axis
    /// outside `[-i, i]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = Complex64::from(1.0).asinh();
    /// assert!((z - 1.0_f64.asinh()).norm() < 1e-15);
    /// ```
    #[must_use]
    pub fn asinh(self) -> Complex64 {
        (self + (ONE + self * self).sqrt()).ln()
    }

    /// The principal inverse hyperbolic cosine: the cut is the real axis below
    /// `1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = Complex64::from(-1.0).acosh();
    /// assert!((z - Complex64::I * std::f64::consts::PI).norm() < 1e-15);
    /// ```
    #[must_use]
    pub fn acosh(self) -> Complex64 {
        TWO * (((self + ONE) / TWO).sqrt() + ((self - ONE) / TWO).sqrt()).ln()
    }

    /// The principal inverse hyperbolic tangent: the cuts are the real axis
    /// outside `[-1, 1]`; `±∞` at `±1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::num::Complex64;
    ///
    /// let z = Complex64::from(0.5).atanh();
    /// assert!((z - 0.5_f64.atanh()).norm() < 1e-15);
    /// ```
    #[must_use]
    pub fn atanh(self) -> Complex64 {
        if self == ONE {
            return Complex64::new(f64::INFINITY, 0.0);
        } else if self == -ONE {
            return Complex64::new(f64::NEG_INFINITY, 0.0);
        }
        ((ONE + self).ln() - (ONE - self).ln()) / TWO
    }
}
