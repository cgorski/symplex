//! How the number of a quantity is kept.

use super::text;
use super::units::Unit;
use crate::api::expr::Ex;
use crate::base::node::ExprNode;

/// How the number of a quantity is kept: [`Ex`] exact and symbolic, `f64`
/// fast.  Every rule is written once, for both.
///
/// Only the library implements it.
pub trait Storage: Arithmetic {}
impl Storage for Ex {}
impl Storage for f64 {}

/// What a storage can do.  A trait of its own, outside of `quantities::*`,
/// so that the import does not add methods to every `f64`.
pub trait Arithmetic: Clone + Sized + 'static {
    fn add(&self, o: &Self) -> Self;
    fn sub(&self, o: &Self) -> Self;
    fn mul(&self, o: &Self) -> Self;
    fn div(&self, o: &Self) -> Self;
    fn neg(&self) -> Self;
    fn powi(&self, n: i8) -> Self;
    fn sqrt(&self) -> Self;
    fn abs(&self) -> Self;
    fn sin(&self) -> Self;
    fn cos(&self) -> Self;
    fn tan(&self) -> Self;
    fn asin(&self) -> Self;
    fn acos(&self) -> Self;
    fn atan(&self) -> Self;
    fn sinh(&self) -> Self;
    fn cosh(&self) -> Self;
    fn tanh(&self) -> Self;
    fn asinh(&self) -> Self;
    fn acosh(&self) -> Self;
    fn atanh(&self) -> Self;
    fn exp(&self) -> Self;
    fn ln(&self) -> Self;
    /// `self` to any power.
    fn powf(&self, exponent: &Self) -> Self;
    fn atan2(&self, x: &Self) -> Self;
    /// `2π · self`.
    fn times_tau(&self) -> Self;
    /// `self / 2π`.
    fn over_tau(&self) -> Self;
    /// The value in SI units of `self` units.
    fn to_si<K>(&self, unit: &Unit<K>) -> Self;
    /// `self`, in SI units, counted in `unit`.
    fn count_in<K>(&self, unit: &Unit<K>) -> Self;
    fn latex(&self) -> String;
    /// Can the two be combined?  Formulas from different contexts cannot, and
    /// the operators panic; a function that returns a `Result` asks first.
    fn goes_with(&self, o: &Self) -> bool;
    /// Is the number written as a sum, which needs parentheses before a unit?
    fn is_sum(&self) -> bool;
    /// The components of a vector, and `None`; or, if their products could
    /// leave the range of the storage, the components times a power of two,
    /// and the factor that leads back.
    fn balanced(v: [&Self; 3]) -> ([Self; 3], Option<Self>);
    /// [`atan2`](Self::atan2), and no number for the point `(0, 0)`.
    fn angle_of(y: &Self, x: &Self) -> Self;
}

/// `2^n`, for `n` from −1022 to 1023.
const fn power_of_two(n: i32) -> f64 {
    f64::from_bits(((1023 + n) as u64) << 52)
}

impl Arithmetic for f64 {
    #[inline]
    fn add(&self, o: &Self) -> Self {
        self + o
    }
    #[inline]
    fn sub(&self, o: &Self) -> Self {
        self - o
    }
    #[inline]
    fn mul(&self, o: &Self) -> Self {
        self * o
    }
    #[inline]
    fn div(&self, o: &Self) -> Self {
        self / o
    }
    #[inline]
    fn neg(&self) -> Self {
        -self
    }
    #[inline]
    fn powi(&self, n: i8) -> Self {
        f64::powi(*self, n.into())
    }
    #[inline]
    fn sqrt(&self) -> Self {
        f64::sqrt(*self)
    }
    #[inline]
    fn abs(&self) -> Self {
        f64::abs(*self)
    }
    #[inline]
    fn sin(&self) -> Self {
        f64::sin(*self)
    }
    #[inline]
    fn cos(&self) -> Self {
        f64::cos(*self)
    }
    #[inline]
    fn tan(&self) -> Self {
        f64::tan(*self)
    }
    #[inline]
    fn asin(&self) -> Self {
        f64::asin(*self)
    }
    #[inline]
    fn acos(&self) -> Self {
        f64::acos(*self)
    }
    #[inline]
    fn atan(&self) -> Self {
        f64::atan(*self)
    }
    #[inline]
    fn sinh(&self) -> Self {
        f64::sinh(*self)
    }
    #[inline]
    fn cosh(&self) -> Self {
        f64::cosh(*self)
    }
    #[inline]
    fn tanh(&self) -> Self {
        f64::tanh(*self)
    }
    #[inline]
    fn asinh(&self) -> Self {
        f64::asinh(*self)
    }
    #[inline]
    fn acosh(&self) -> Self {
        f64::acosh(*self)
    }
    #[inline]
    fn atanh(&self) -> Self {
        f64::atanh(*self)
    }
    #[inline]
    fn exp(&self) -> Self {
        f64::exp(*self)
    }
    #[inline]
    fn ln(&self) -> Self {
        f64::ln(*self)
    }
    #[inline]
    fn powf(&self, exponent: &Self) -> Self {
        f64::powf(*self, *exponent)
    }
    #[inline]
    fn atan2(&self, x: &Self) -> Self {
        f64::atan2(*self, *x)
    }
    #[inline]
    fn times_tau(&self) -> Self {
        self * std::f64::consts::TAU
    }
    #[inline]
    fn over_tau(&self) -> Self {
        self / std::f64::consts::TAU
    }
    #[inline]
    fn to_si<K>(&self, unit: &Unit<K>) -> Self {
        let f = unit.fast();
        let value = self * f.up / f.down;
        match f.offset {
            Some(zero) => value + zero,
            None => value,
        }
    }
    #[inline]
    fn count_in<K>(&self, unit: &Unit<K>) -> Self {
        let f = unit.fast();
        let value = match f.offset {
            Some(zero) => self - zero,
            None => *self,
        };
        value * f.down / f.up
    }
    fn latex(&self) -> String {
        text::latex_number(*self)
    }
    fn goes_with(&self, _: &Self) -> bool {
        true
    }
    fn is_sum(&self) -> bool {
        false
    }
    /// Between 2^−250 and 2^250 (10^±75) a product of four components is in
    /// the range of `f64`, 2^−1022 to 2^1023, with room for what is small beside
    /// the largest of them.  2^±600 brings every other finite number other than 0
    /// (2^−1074 to 2^1024) between 2^−474 and 2^424, where a product of two is.
    #[inline]
    fn balanced(v: [&Self; 3]) -> ([Self; 3], Option<Self>) {
        const LEAST: f64 = power_of_two(-250);
        const MOST: f64 = power_of_two(250);
        const UP: f64 = power_of_two(600);
        const DOWN: f64 = power_of_two(-600);
        let v = v.map(|c| *c);
        let largest = v[0].abs().max(v[1].abs()).max(v[2].abs());
        if (LEAST..=MOST).contains(&largest) {
            return (v, None);
        }
        let (there, back) = if largest > MOST {
            (DOWN, UP)
        } else {
            (UP, DOWN)
        };
        (v.map(|c| c * there), Some(back))
    }
    #[inline]
    fn angle_of(y: &Self, x: &Self) -> Self {
        if f64::abs(*y).max(f64::abs(*x)) > 0.0 {
            f64::atan2(*y, *x)
        } else {
            f64::NAN
        }
    }
}

impl Arithmetic for Ex {
    fn add(&self, o: &Self) -> Self {
        self + o
    }
    fn sub(&self, o: &Self) -> Self {
        self - o
    }
    fn mul(&self, o: &Self) -> Self {
        self * o
    }
    fn div(&self, o: &Self) -> Self {
        self / o
    }
    fn neg(&self) -> Self {
        -self
    }
    fn powi(&self, n: i8) -> Self {
        Ex::powi(self, n.into())
    }
    fn sqrt(&self) -> Self {
        Ex::sqrt(self)
    }
    fn abs(&self) -> Self {
        Ex::abs(self)
    }
    fn sin(&self) -> Self {
        Ex::sin(self)
    }
    fn cos(&self) -> Self {
        Ex::cos(self)
    }
    fn tan(&self) -> Self {
        Ex::tan(self)
    }
    fn asin(&self) -> Self {
        Ex::asin(self)
    }
    fn acos(&self) -> Self {
        Ex::acos(self)
    }
    fn atan(&self) -> Self {
        Ex::atan(self)
    }
    fn sinh(&self) -> Self {
        Ex::sinh(self)
    }
    fn cosh(&self) -> Self {
        Ex::cosh(self)
    }
    fn tanh(&self) -> Self {
        Ex::tanh(self)
    }
    fn asinh(&self) -> Self {
        Ex::asinh(self)
    }
    fn acosh(&self) -> Self {
        Ex::acosh(self)
    }
    fn atanh(&self) -> Self {
        Ex::atanh(self)
    }
    fn exp(&self) -> Self {
        Ex::exp(self)
    }
    fn ln(&self) -> Self {
        Ex::ln(self)
    }
    fn powf(&self, exponent: &Self) -> Self {
        Ex::pow(self, exponent)
    }
    fn atan2(&self, x: &Self) -> Self {
        Ex::atan2(self, x)
    }
    fn times_tau(&self) -> Self {
        self * &(self.context().pi() * 2)
    }
    fn over_tau(&self) -> Self {
        self / &(self.context().pi() * 2)
    }
    fn to_si<K>(&self, unit: &Unit<K>) -> Self {
        let exact = unit.exact(&self.context());
        (self * &exact.factor + &exact.offset).eval()
    }
    fn count_in<K>(&self, unit: &Unit<K>) -> Self {
        let exact = unit.exact(&self.context());
        ((self - &exact.offset) / &exact.factor).eval()
    }
    fn latex(&self) -> String {
        self.to_latex()
    }
    fn goes_with(&self, o: &Self) -> bool {
        self.ctx_id == o.ctx_id
    }
    fn balanced(v: [&Self; 3]) -> ([Self; 3], Option<Self>) {
        (v.map(Self::clone), None)
    }
    fn angle_of(y: &Self, x: &Self) -> Self {
        y.atan2(x)
    }
    fn is_sum(&self) -> bool {
        matches!(
            self.inner.read().arena.node(self.raw_id()),
            ExprNode::Add(..)
        )
    }
}
