//! What people expect of a number, for the fast storage.

use std::cmp::Ordering;
use std::fmt;
use std::iter;
use std::ops;
use std::time::Duration;

use serde::ser::SerializeStruct as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de, ser};

use super::Time;
use super::any::{AnyQuantity, AnyUnit, Label};
use super::kinds::{AddKind, Compatible, Factor, QuantityKind, SubKind};
use super::quantity::{Quantity, unit_of};
use super::storage::Storage;
use super::tables::{KINDS, kind};
use super::text::{self, Style};
use crate::base::dimension::write_dim;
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

// ═══════════════════════════════════════════════════════════════════════════
// Files
// ═══════════════════════════════════════════════════════════════════════════

/// `{"value": 5000.0, "unit": "m"}`: the value in SI units and the name of
/// that unit in ASCII.  To write a text, `"5000 m"`, see
/// [`as_text`](super::as_text).
///
/// NaN and the infinities are an error in a text format: JSON has no word for
/// them.
///
/// ```
/// use symplex::quantities::{unit::*, Length, Mass};
///
/// let text = serde_json::to_string(&(5.0 * KILOMETER))?;
/// assert_eq!(text, r#"{"value":5000.0,"unit":"m"}"#);
/// assert_eq!(serde_json::from_str::<Length<f64>>(&text)?, 5.0 * KILOMETER);
/// let wrong = serde_json::from_str::<Mass<f64>>(&text).unwrap_err();
/// assert!(wrong.to_string().contains("expected a unit of a Mass (kg)"));
///
/// let wrong = serde_json::to_string(&(f64::NAN * METER)).unwrap_err();
/// assert!(wrong.to_string().starts_with("NaN is no value for a file"));
/// # Ok::<(), serde_json::Error>(())
/// ```
impl<K: QuantityKind> Serialize for Quantity<K, f64> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        write_pair(self.value, &unit_of::<K>(Style::Ascii), s)
    }
}

/// As a [`Quantity`]: the value in SI units and the name of that unit.  The
/// name is all that is written of the kind: a temperature and a difference
/// are both read back as kelvin, which become either.
impl Serialize for AnyQuantity<f64> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        write_pair(self.value, &self.label.unit_text(self.dim, Style::Ascii), s)
    }
}

fn write_pair<S: Serializer>(value: f64, unit: &str, s: S) -> Result<S::Ok, S::Error> {
    check_finite(value, &s)?;
    let mut out = s.serialize_struct("Quantity", 2)?;
    out.serialize_field("value", &value)?;
    out.serialize_field("unit", unit)?;
    out.end()
}

/// `serde_json` would write `null`, which no reader takes for a number.
fn check_finite<S: Serializer>(value: f64, s: &S) -> Result<(), S::Error> {
    if value.is_finite() || !s.is_human_readable() {
        return Ok(());
    }
    Err(ser::Error::custom(format!(
        "{value} is no value for a file: a quantity has a finite number there"
    )))
}

/// What stands in a file for a quantity.
enum Written {
    /// `"5 min"`
    Text(String),
    /// `{"value": 5, "unit": "min"}`
    Pair(ValueAndUnit),
    /// `5`
    Number(f64),
}

#[derive(Deserialize)]
struct ValueAndUnit {
    #[serde(deserialize_with = "finite_number")]
    value: f64,
    unit: String,
}

/// The number of a map.  TOML has the words `nan` and `inf`, and `serde_json`
/// writes `null` for them.
fn finite_number<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
    // A binary format writes NaN, and gets it back.
    let is_text = d.is_human_readable();
    match Option::<f64>::deserialize(d)? {
        Some(value) if value.is_finite() || !is_text => Ok(value),
        Some(value) => Err(de::Error::custom(format!(
            "the value is {value}, and a quantity has a finite number there"
        ))),
        None => Err(de::Error::custom(
            "the value is `null`, which some programs write for NaN and the infinities; \
             a quantity has a finite number there",
        )),
    }
}

impl<'de> Deserialize<'de> for Written {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        if d.is_human_readable() {
            d.deserialize_any(WrittenVisitor)
        } else {
            // A binary format does not say what comes: it is what
            // `Serialize` writes.
            d.deserialize_struct("Quantity", &["value", "unit"], WrittenVisitor)
        }
    }
}

struct WrittenVisitor;

impl<'de> de::Visitor<'de> for WrittenVisitor {
    type Value = Written;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(r#"a quantity, as "5 min" or {"value": 5, "unit": "min"}"#)
    }

    fn visit_str<E: de::Error>(self, text: &str) -> Result<Written, E> {
        Ok(Written::Text(text.to_owned()))
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Written, E> {
        if value.is_finite() {
            Ok(Written::Number(value))
        } else {
            Err(E::invalid_value(de::Unexpected::Float(value), &self))
        }
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Written, E> {
        Ok(Written::Number(value as f64))
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Written, E> {
        Ok(Written::Number(value as f64))
    }

    fn visit_map<A: de::MapAccess<'de>>(self, map: A) -> Result<Written, A::Error> {
        ValueAndUnit::deserialize(de::value::MapAccessDeserializer::new(map)).map(Written::Pair)
    }

    fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Written, A::Error> {
        let missing = |n| de::Error::invalid_length(n, &self);
        let value = seq.next_element()?.ok_or_else(|| missing(0))?;
        let unit = seq.next_element()?.ok_or_else(|| missing(1))?;
        Ok(Written::Pair(ValueAndUnit { value, unit }))
    }
}

/// A text, `"90 km/h"`, as [`str::parse`] reads it, or a map
/// `{"value": 90, "unit": "km/h"}` with any unit of this kind.
///
/// ```
/// use serde::Deserialize;
/// use symplex::quantities::{unit::*, *};
///
/// #[derive(Deserialize)]
/// struct Settings {
///     timeout: Time<f64>,
///     speed: Velocity<f64>,
///     inside: Temperature<f64>,
/// }
///
/// let read = serde_json::from_str::<Settings>;
/// let settings = read(
///     r#"{"timeout": "5 min", "speed": {"value": 90, "unit": "km/h"}, "inside": "20 °C"}"#,
/// )?;
/// assert_eq!(settings.timeout, 300.0 * SECOND);
/// assert_eq!(settings.speed.to_string(), "25 m/s");
/// assert_eq!(settings.inside, 20.0 * CELSIUS);
///
/// // Five what?
/// let e = serde_json::from_str::<Time<f64>>("5").unwrap_err();
/// assert!(e.to_string().contains(r#"write it with its unit, as in "5 s""#));
/// # Ok::<(), serde_json::Error>(())
/// ```
///
/// A number alone is read for a kind without a unit, a [`Ratio`](super::Ratio).
///
/// The kind is not in the file, only the unit.  In a map a unit that another
/// kind is written in is an error, although the dimension agrees: `N*m` is a
/// torque and no energy, `J/m^3` no pressure.  Where two kinds have one
/// unit, a temperature and a difference of temperatures, each reads what the
/// other wrote.
impl<'de, K: QuantityKind> Deserialize<'de> for Quantity<K, f64> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let written = Written::deserialize(d)?;
        let own = unit_of::<K>(Style::Ascii);
        match written {
            Written::Text(text) => text.parse().map_err(refused),
            // The unit that is written needs no parser: it may be that of a
            // kind of one's own.
            Written::Pair(ValueAndUnit { value, unit }) if unit == own => Ok(Self::raw(value)),
            Written::Pair(ValueAndUnit { value, unit }) => {
                let read = AnyUnit::parse(&unit)
                    .and_then(|u| u.try_into_unit::<K>())
                    .map_err(refused)?;
                if let Some(other) = written_by_another::<K>(&unit) {
                    return Err(de::Error::custom(format!(
                        "`{unit}` is the unit of the kind {other}, expected the kind {} ({own})",
                        K::NAME
                    )));
                }
                let q = value * read;
                in_range(value, q.value).map(|()| q)
            }
            Written::Number(value) if own.is_empty() => Ok(Self::raw(value)),
            Written::Number(value) => {
                // Who writes 20 for a room does not mean kelvin.
                let unit = if Label::of::<K>().is::<kind::Temperature>() {
                    "°C"
                } else {
                    &own
                };
                Err(de::Error::custom(format!(
                    "{value} is a number without a unit: write it with its unit, as in \"{value} {unit}\""
                )))
            }
        }
    }
}

/// The message of an error, without the name of the function that was called:
/// the reader of a file has not called one.
pub(super) fn reason(e: SymplexError) -> String {
    match e {
        SymplexError::InvalidArgument { reason, .. } => reason,
        other => other.to_string(),
    }
}

fn refused<E: de::Error>(e: SymplexError) -> E {
    E::custom(reason(e))
}

/// The quantity of a finite number is finite: `si`, its value in SI units.
fn in_range<E: de::Error>(number: f64, si: f64) -> Result<(), E> {
    if si.is_finite() || !number.is_finite() {
        Ok(())
    } else {
        Err(E::custom(
            "the value is out of the range of `f64` in SI units",
        ))
    }
}

/// The name of another kind of the library that has the dimension of `K` and
/// is written in `unit`, if `K` has a name.
fn written_by_another<K: QuantityKind>(unit: &str) -> Option<&'static str> {
    KINDS
        .iter()
        .filter(|k| !K::NAME.is_empty() && k.dim == K::DIM && k.name != K::NAME)
        .find(|k| {
            let written = if k.unit.is_empty() {
                write_dim(k.dim, Style::Ascii)
            } else {
                text::write(Style::Ascii, k.unit.iter().copied())
            };
            written == unit
        })
        .map(|k| k.name)
}

/// As a [`Quantity`]; a number alone is a pure number.
///
/// ```
/// use symplex::quantities::{AnyQuantity, AnyUnit};
///
/// let list: Vec<AnyQuantity<f64>> =
///     serde_json::from_str(r#"["9.81 m/s^2", {"value": 80, "unit": "kg"}, 0.5]"#)?;
/// assert_eq!(list[1].kind_name(), Some("Mass"));
/// let unit: AnyUnit = serde_json::from_str(r#""km/h""#)?;
/// assert_eq!(serde_json::to_string(&unit)?, r#""km/h""#);
/// # Ok::<(), serde_json::Error>(())
/// ```
impl<'de> Deserialize<'de> for AnyQuantity<f64> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        match Written::deserialize(d)? {
            Written::Text(text) => text.parse().map_err(refused),
            Written::Pair(ValueAndUnit { value, unit }) if unit.is_empty() => {
                Ok(AnyQuantity::new(value, &AnyUnit::one()))
            }
            Written::Pair(ValueAndUnit { value, unit }) => {
                let unit = AnyUnit::parse(&unit).map_err(refused)?;
                let q = AnyQuantity::new(value, &unit);
                in_range(value, q.value).map(|()| q)
            }
            Written::Number(value) => Ok(AnyQuantity::new(value, &AnyUnit::one())),
        }
    }
}

/// Its symbol in ASCII, `"m/s^2"`.
impl Serialize for AnyUnit {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(&format_args!("{self:#}"))
    }
}

/// A text, as [`AnyUnit::parse`] reads it.
impl<'de> Deserialize<'de> for AnyUnit {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        AnyUnit::parse(&String::deserialize(d)?).map_err(refused)
    }
}

/// Writes a quantity into a file as a text, `"25 m/s"`, for a field with
/// `#[serde(with = "symplex::quantities::as_text")]`.
///
/// The unit is the SI unit, because a quantity does not remember the one it
/// was read in.  The number has as many digits as it needs to be read back
/// unchanged.  Reading takes what it takes without the attribute.
///
/// ```
/// use serde::{Deserialize, Serialize};
/// use symplex::quantities::*;
///
/// #[derive(Serialize, Deserialize)]
/// struct Settings {
///     #[serde(with = "symplex::quantities::as_text")]
///     speed: Velocity<f64>,
/// }
///
/// let settings: Settings = serde_json::from_str(r#"{"speed": "90 km/h"}"#)?;
/// assert_eq!(serde_json::to_string(&settings)?, r#"{"speed":"25 m/s"}"#);
/// # Ok::<(), serde_json::Error>(())
/// ```
pub mod as_text {
    use super::{AnyQuantity, Deserialize, Deserializer, Serializer, check_finite};

    /// Writes a [`Quantity`](super::Quantity) or an [`AnyQuantity`].
    ///
    /// # Errors
    ///
    /// For NaN and the infinities, in a text format.
    pub fn serialize<Q, S>(quantity: &Q, s: S) -> Result<S::Ok, S::Error>
    where
        Q: Clone + Into<AnyQuantity<f64>>,
        S: Serializer,
    {
        let quantity: AnyQuantity<f64> = quantity.clone().into();
        check_finite(quantity.value, &s)?;
        s.collect_str(&format_args!("{quantity:#}"))
    }

    /// Reads what [`Deserialize`] of the type reads.
    ///
    /// # Errors
    ///
    /// As there.
    pub fn deserialize<'de, Q, D>(d: D) -> Result<Q, D::Error>
    where
        Q: Deserialize<'de>,
        D: Deserializer<'de>,
    {
        Q::deserialize(d)
    }
}
