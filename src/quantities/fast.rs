//! What people expect of a number, for the fast storage.

use std::cmp::Ordering;
use std::iter;
use std::ops;
use std::time::Duration;

use serde::de::Error as _;
use serde::ser::SerializeStruct as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::Time;
use super::kinds::{AddKind, Compatible, Factor, QuantityKind, SubKind};
use super::quantity::{Quantity, unit_of};
use super::storage::Storage;
use super::text::Style;
use crate::base::errors::SymplexError;

/// The fast storage: what an `f64` can do and a formula cannot.
impl<K> Quantity<K, f64> {
    /// Nothing of this kind; on an absolute scale its zero.
    pub const ZERO: Self = Self::raw(0.0);

    /// The smaller of the two; a NaN loses, as for `f64`.
    #[inline]
    pub fn min(self, other: Self) -> Self {
        Self::raw(self.value.min(other.value))
    }

    /// The larger of the two; a NaN loses, as for `f64`.
    #[inline]
    pub fn max(self, other: Self) -> Self {
        Self::raw(self.value.max(other.value))
    }

    /// Between `low` and `high`; NaN stays NaN, as for `f64::clamp`.
    /// Unlike that it does not panic: with `low > high` the result is `low`,
    /// and a bound that is NaN is none.
    #[inline]
    pub fn clamp(self, low: Self, high: Self) -> Self {
        // `min` and `max` drop a NaN: it would come out as `high`.
        if self.value.is_nan() {
            return self;
        }
        self.min(high).max(low)
    }

    /// The total order of `f64`, for sorting:
    /// `list.sort_by(Quantity::total_cmp)`.
    #[inline]
    pub fn total_cmp(&self, other: &Self) -> Ordering {
        self.value.total_cmp(&other.value)
    }

    /// Neither infinite nor NaN.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.value.is_finite()
    }

    /// Do the two agree within a **relative** tolerance: is `|a − b|` at
    /// most `relative` times the larger of `|a|` and `|b|`?  For tests:
    ///
    /// ```
    /// use symplex::quantities::unit::*;
    ///
    /// let weight = 1.0 * KILOGRAM * (9.81 * (METER / SECOND / SECOND));
    /// assert!(weight.is_close(9.81 * NEWTON, 1e-12), "{weight}");
    /// ```
    ///
    /// For an absolute tolerance compare with a quantity:
    /// `(a - b).abs() < 1.0 * MILLIMETER`.
    pub fn is_close<B>(self, other: Quantity<B, f64>, relative: f64) -> bool
    where
        K: Compatible<B>,
    {
        let (a, b) = (self.value, other.value);
        // Equal infinities are close, and their difference is NaN.
        a == b || (a - b).abs() <= relative * a.abs().max(b.abs()) && (a - b).is_finite()
    }
}

impl<K: Factor> Quantity<K, f64> {
    /// The length of the hypotenuse, `√(self² + other²)`, without overflow
    /// on the way.
    ///
    /// ```
    /// use symplex::quantities::unit::*;
    ///
    /// assert_eq!((3.0 * METER).hypot(4.0 * METER), 5.0 * METER);
    /// ```
    #[inline]
    pub fn hypot<B>(self, other: Quantity<B, f64>) -> Self
    where
        B: Compatible<K>,
    {
        Self::raw(self.value.hypot(other.value))
    }
}

impl<K> Default for Quantity<K, f64> {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl<A, B, V: Storage> ops::AddAssign<Quantity<B, V>> for Quantity<A, V>
where
    A: AddKind<B, Out = A>,
{
    #[inline]
    fn add_assign(&mut self, r: Quantity<B, V>) {
        self.value = self.value.add(&r.value);
    }
}

impl<A, B, V: Storage> ops::SubAssign<Quantity<B, V>> for Quantity<A, V>
where
    A: SubKind<B, Out = A>,
{
    #[inline]
    fn sub_assign(&mut self, r: Quantity<B, V>) {
        self.value = self.value.sub(&r.value);
    }
}

impl<K: Factor> ops::MulAssign<f64> for Quantity<K, f64> {
    #[inline]
    fn mul_assign(&mut self, r: f64) {
        self.value *= r;
    }
}

impl<K: Factor> ops::DivAssign<f64> for Quantity<K, f64> {
    #[inline]
    fn div_assign(&mut self, r: f64) {
        self.value /= r;
    }
}

impl<K: AddKind<K, Out = K>> iter::Sum for Quantity<K, f64> {
    fn sum<I: Iterator<Item = Self>>(items: I) -> Self {
        items.fold(Self::ZERO, |sum, q| Self::raw(sum.value + q.value))
    }
}

impl<'a, K: AddKind<K, Out = K>> iter::Sum<&'a Self> for Quantity<K, f64> {
    fn sum<I: Iterator<Item = &'a Self>>(items: I) -> Self {
        items.copied().sum()
    }
}

/// Of one kind, or one side an unnamed product of the dimension.
impl<A: Compatible<B>, B> PartialEq<Quantity<B, f64>> for Quantity<A, f64> {
    #[inline]
    fn eq(&self, other: &Quantity<B, f64>) -> bool {
        self.value == other.value
    }
}

/// Of one kind, or one side an unnamed product of the dimension.
impl<A: Compatible<B>, B> PartialOrd<Quantity<B, f64>> for Quantity<A, f64> {
    #[inline]
    fn partial_cmp(&self, other: &Quantity<B, f64>) -> Option<Ordering> {
        self.value.partial_cmp(&other.value)
    }
}

/// ```
/// use std::time::Duration;
/// use symplex::quantities::Time;
///
/// assert_eq!(Time::from(Duration::from_millis(1500)).to_string(), "1.5 s");
/// ```
impl From<Duration> for Time<f64> {
    fn from(d: Duration) -> Self {
        Self::raw(d.as_secs_f64())
    }
}

/// A negative time, NaN and a time beyond the range of [`Duration`] are
/// errors.
impl TryFrom<Time<f64>> for Duration {
    type Error = SymplexError;
    fn try_from(t: Time<f64>) -> Result<Self, Self::Error> {
        Duration::try_from_secs_f64(t.value)
            .map_err(|e| SymplexError::invalid_argument("Duration::try_from", e.to_string()))
    }
}

/// `{"value": 5000.0, "unit": "m"}`: the value in SI units and the name of
/// that unit in ASCII.  NaN and the infinities have no JSON: `serde_json`
/// writes `null`, as for an `f64`, and does not read it back.
///
/// ```
/// use symplex::quantities::{unit::*, Length, Mass};
///
/// let text = serde_json::to_string(&(5.0 * KILOMETER))?;
/// assert_eq!(text, r#"{"value":5000.0,"unit":"m"}"#);
/// assert_eq!(serde_json::from_str::<Length<f64>>(&text)?, 5.0 * KILOMETER);
/// let wrong = serde_json::from_str::<Mass<f64>>(&text).unwrap_err();
/// assert!(wrong.to_string().starts_with("expected a value in kg, found m"));
/// # Ok::<(), serde_json::Error>(())
/// ```
impl<K: QuantityKind> Serialize for Quantity<K, f64> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let mut out = s.serialize_struct("Quantity", 2)?;
        out.serialize_field("value", &self.value)?;
        out.serialize_field("unit", &unit_of::<K>(Style::Ascii))?;
        out.end()
    }
}

#[derive(Deserialize)]
struct ValueAndUnit {
    value: f64,
    unit: String,
}

/// Only the unit that was written is read; another one is an error, also
/// one of the same dimension.  The kind is not in the text: two kinds with
/// one unit, a temperature and a difference of temperatures, read each
/// other's.
impl<'de, K: QuantityKind> Deserialize<'de> for Quantity<K, f64> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let ValueAndUnit { value, unit } = ValueAndUnit::deserialize(d)?;
        let wanted = unit_of::<K>(Style::Ascii);
        if unit == wanted {
            Ok(Self::raw(value))
        } else {
            let name = |u: &str| if u.is_empty() { "no unit" } else { u }.to_owned();
            Err(D::Error::custom(format!(
                "expected a value in {}, found {}",
                name(&wanted),
                name(&unit)
            )))
        }
    }
}
