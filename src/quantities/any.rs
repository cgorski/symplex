//! Units and quantities whose kind is known only when the program runs.
//!
//! The rules are those of the types, asked at run time: what does not
//! compile there is an error here.  Text is read in [`super::parse`].

use std::any::TypeId;
use std::cmp::Ordering;
use std::fmt;

use super::kinds::{MeasuredIn, QuantityKind, class};
use super::quantity::{Quantity, unique_kind};
use super::storage::{Arithmetic, Storage};
use super::tables::{kind, unit};
use super::text::{self, Style};
use super::units::{Part, Unit};
use crate::api::context::Context;
use crate::api::expr::Ex;
use crate::base::dimension::{DimValue, write_dim};
use crate::base::errors::SymplexError;

// ═══════════════════════════════════════════════════════════════════════════
// What is known besides the dimension
// ═══════════════════════════════════════════════════════════════════════════

/// The classes of the named kinds, as values.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Plain,
    Twin,
    Absolute,
}

/// A named kind, as a value.
#[derive(Clone, Copy)]
pub(super) struct Tag {
    id: TypeId,
    name: &'static str,
    unit: &'static [(&'static str, i8)],
    class: Class,
}

/// What is known of a unit or a quantity besides its dimension.
#[derive(Clone, Copy)]
pub(super) enum Label {
    /// Nothing: a product, or a unit that is one.
    Bare,
    /// A number of a unit that is a product, as it stands in a text.  As
    /// `Bare`, but no program has said what is meant: `1450 1/min` is the speed
    /// of a motor, in turns, and no angular velocity in radians.
    Read,
    /// A kelvin that was read alone, `300 K`: a place on the scale or a
    /// distance.  In a product the two are one.
    Kelvin,
    /// Its kind.
    Kind(Tag),
}

impl PartialEq for Label {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Label::Bare | Label::Read, Label::Bare | Label::Read) => true,
            (Label::Kelvin, Label::Kelvin) => true,
            (Label::Kind(a), Label::Kind(b)) => a.id == b.id,
            _ => false,
        }
    }
}

impl Tag {
    fn is<K: 'static>(&self) -> bool {
        self.id == TypeId::of::<K>()
    }

    /// The two scales of the library, whose kind above zero is known here.
    fn is_known_scale(&self) -> bool {
        self.is::<kind::Temperature>() || self.is::<kind::AbsolutePressure>()
    }

    /// Is `self` what [`absolute`](Quantity::absolute) gives for the scale
    /// `place`?  For a scale of the user's own the types know it and the
    /// value does not: then any plain kind of the dimension passes.
    fn is_above_zero_of(&self, place: &Tag) -> bool {
        if place.is::<kind::Temperature>() {
            self.is::<kind::ThermodynamicTemperature>()
        } else if place.is::<kind::AbsolutePressure>() {
            self.is::<kind::Pressure>()
        } else {
            self.class == Class::Plain
        }
    }

    /// Is `self` a distance on the scale `place`?
    fn is_distance_on(&self, place: &Tag) -> bool {
        if place.is::<kind::Temperature>() {
            self.is::<kind::TemperatureDifference>()
        } else {
            self.is_above_zero_of(place)
        }
    }
}

impl Label {
    pub(super) fn of<K: QuantityKind>() -> Self {
        let id = TypeId::of::<K::Class>();
        let class = if id == TypeId::of::<class::Bare>() {
            return Label::Bare;
        } else if id == TypeId::of::<class::Twin>() {
            Class::Twin
        } else if id == TypeId::of::<class::Absolute>() {
            Class::Absolute
        } else {
            Class::Plain
        };
        Label::Kind(Tag {
            id: TypeId::of::<K>(),
            name: K::NAME,
            unit: K::UNIT,
            class,
        })
    }

    fn tag(&self) -> Option<&Tag> {
        match self {
            Label::Kind(tag) => Some(tag),
            Label::Bare | Label::Read | Label::Kelvin => None,
        }
    }

    pub(super) fn is<K: 'static>(&self) -> bool {
        self.tag().is_some_and(Tag::is::<K>)
    }

    fn is_class(&self, class: Class) -> bool {
        self.tag().is_some_and(|t| t.class == class)
    }

    /// A kind of the library, or of the program, or `None` if several kinds
    /// share the dimension.
    fn name(&self, dim: DimValue) -> Option<&'static str> {
        match self {
            Label::Kind(tag) => Some(tag.name),
            Label::Bare | Label::Read => unique_kind(dim).map(|k| k.name),
            Label::Kelvin => None,
        }
    }

    /// The coherent SI unit; empty for a pure number.
    pub(super) fn unit_text(&self, dim: DimValue, style: Style) -> String {
        let named = match self {
            Label::Kind(tag) => tag.unit,
            Label::Bare | Label::Read => unique_kind(dim).map_or(&[][..], |k| k.unit),
            Label::Kelvin => &[],
        };
        if named.is_empty() {
            write_dim(dim, style)
        } else {
            text::write(style, named.iter().copied())
        }
    }

    /// `a Velocity (m/s)`, `an Acceleration (m/s²)`, `a quantity in
    /// kg·m²/s²`, for a message.
    pub(super) fn describe(&self, dim: DimValue) -> String {
        let unit = self.unit_text(dim, Style::Unicode);
        let known = match self {
            Label::Kelvin => return "a temperature or a difference of two (K)".into(),
            _ => self.name(dim),
        };
        match known {
            Some(name) => {
                let article = match name.as_bytes().first() {
                    Some(b'A' | b'E' | b'I' | b'O') => "an",
                    _ => "a",
                };
                if unit.is_empty() {
                    format!("{article} {name}")
                } else {
                    format!("{article} {name} ({unit})")
                }
            }
            None if unit.is_empty() => "a pure number".into(),
            None => format!("a quantity in {unit}"),
        }
    }

    /// What `a + b` is.
    fn sum(&self, other: &Self) -> Option<Self> {
        match (self, other) {
            (Label::Kind(a), Label::Kind(b)) => match (a.class, b.class) {
                (Class::Absolute, _) if b.is_distance_on(a) => Some(*self),
                (_, Class::Absolute) if a.is_distance_on(b) => Some(*other),
                (Class::Plain, Class::Plain) | (Class::Twin, Class::Twin) if a.id == b.id => {
                    Some(*self)
                }
                _ => None,
            },
            (Label::Kind(a), _) if a.class != Class::Twin => Some(*self),
            (_, Label::Kind(b)) if b.class != Class::Twin => Some(*other),
            (Label::Kind(_), _) | (_, Label::Kind(_)) => None,
            _ => Some(Label::Bare),
        }
    }

    /// What `a - b` is.
    fn difference(&self, other: &Self) -> Option<Self> {
        let (from, off) = (
            self.is_class(Class::Absolute),
            other.is_class(Class::Absolute),
        );
        match (from, off) {
            (true, true) if self == other => Some(self.distance()),
            // 300 K − 20 °C: only two places have a difference here.
            (false, true) if *self == Label::Kelvin => Some(other.distance()),
            (_, true) => None,
            // 20 °C − 300 K: a place, or how far two places are apart?
            (true, false) if *other == Label::Kelvin => None,
            _ => self.sum(other),
        }
    }

    /// The difference of two places.
    fn distance(&self) -> Self {
        if self.is::<kind::Temperature>() {
            Label::of::<kind::TemperatureDifference>()
        } else if self.is::<kind::AbsolutePressure>() {
            Label::of::<kind::Pressure>()
        } else {
            Label::Bare
        }
    }

    /// Have the two an order?
    fn compares(&self, other: &Self) -> bool {
        match (self, other) {
            (Label::Kind(a), Label::Kind(b)) => a.id == b.id,
            (Label::Kind(a), Label::Bare | Label::Read)
            | (Label::Bare | Label::Read, Label::Kind(a)) => a.class == Class::Plain,
            (Label::Kind(a), Label::Kelvin) | (Label::Kelvin, Label::Kind(a)) => {
                a.class != Class::Twin
            }
            _ => true,
        }
    }

    /// Does a value with this label become a `target`?  What
    /// [`of`](Quantity::of), [`choose`](Quantity::choose),
    /// [`unnamed`](Quantity::unnamed), [`absolute`](Quantity::absolute) and
    /// [`above_zero`](Quantity::above_zero) do for a type, in one: the target
    /// is named, and that is the word they ask for.
    fn becomes(&self, target: &Self) -> bool {
        match (self, target) {
            (Label::Kind(a), Label::Kind(b)) => {
                a.id == b.id
                    || a.class == Class::Absolute && b.is_above_zero_of(a) && a.is_known_scale()
                    || b.class == Class::Absolute && a.is_above_zero_of(b)
            }
            (Label::Kind(a), _) => a.class != Class::Absolute,
            // Turns per second are a frequency, decays an activity; for the
            // other twins the text does not say enough.
            (Label::Read, Label::Kind(b)) => {
                b.class != Class::Twin || b.is::<kind::Frequency>() || b.is::<kind::Activity>()
            }
            _ => true,
        }
    }
}

/// Why `label` does not become `target` although the dimensions agree, and
/// what to do.
fn advice(label: &Label, target: &Label) -> &'static str {
    let turns = |a: &Label, b: &Label| {
        a.is::<kind::Frequency>() && b.is::<kind::AngularVelocity>()
            || a.is::<kind::AngularVelocity>() && b.is::<kind::Frequency>()
    };
    let one_name = match (label, target) {
        (Label::Kind(a), Label::Kind(b)) => a.name == b.name,
        _ => false,
    };
    if one_name {
        "these are two kinds of one name, one of them declared with `quantity!`"
    } else if turns(label, target) {
        "the two differ by 2π, and `to_frequency` and `to_angular_velocity` convert"
    } else if label.is::<kind::Temperature>() || target.is::<kind::Temperature>() {
        "a temperature is a place on the scale and no difference; only a text is read as either, \
         `\"20 °C\".parse::<TemperatureDifference<f64>>()`"
    } else if label.is_class(Class::Absolute) || target.is_class(Class::Absolute) {
        "a place on a scale and a difference are kept apart"
    } else if target.is::<kind::AngularAcceleration>() {
        "it does not say what is counted: write `rad/s^2`, or `rev/s^2` for turns"
    } else if target.is::<kind::AngularVelocity>() {
        "it does not say what is counted: write `rpm` or `rev/min` for turns, `rad/s` for radians"
    } else if matches!(label, Label::Read) && target.is_class(Class::Twin) {
        "it does not say what is meant: write the unit with its own name, as `Gy` or `Sv`"
    } else if label.is_class(Class::Twin) && *target == Label::Bare {
        "it is read in a unit that says what is counted, as rad/s and Hz do"
    } else {
        "the two have one dimension and are kept apart"
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Dimensions as values
// ═══════════════════════════════════════════════════════════════════════════

/// `a + sign·b` in every power; `None` beyond ±63.
fn combine(a: DimValue, b: DimValue, sign: i8) -> Option<DimValue> {
    let mut out = a;
    for (x, y) in out.0.iter_mut().zip(b.0) {
        *x = y
            .checked_mul(sign)
            .and_then(|y| x.checked_add(y))
            .filter(|&h| h > i8::MIN)?;
    }
    Some(out)
}

fn power(a: DimValue, n: i8) -> Option<DimValue> {
    let mut out = a;
    for x in &mut out.0 {
        *x = x.checked_mul(n).filter(|&h| h > i8::MIN)?;
    }
    Some(out)
}

/// `None` if a power counts in half steps already.
fn half(a: DimValue) -> Option<DimValue> {
    let mut out = a;
    for x in &mut out.0 {
        if *x % 2 != 0 {
            return None;
        }
        *x /= 2;
    }
    Some(out)
}

const TOO_LARGE: &str = "the factor of the result is out of the range of `f64`";
const TOO_HIGH: &str = "a power in the dimension of the result is beyond ±63";
const NO_ROOT: &str = "this root does not exist: the powers of a dimension count in half steps";

/// A time to the power `n`.
const fn time_to(n: i8) -> DimValue {
    DimValue([0, 0, 2 * n, 0, 0, 0, 0])
}

// ═══════════════════════════════════════════════════════════════════════════
// AnyUnit
// ═══════════════════════════════════════════════════════════════════════════

/// A unit whose kind is known only when the program runs: read from a text,
/// chosen in a menu, kept in one list with others.
///
/// ```
/// use symplex::quantities::{kind, unit::*, AnyUnit, Unit};
///
/// let unit: AnyUnit = "km/h".parse()?;
/// assert_eq!(unit.symbol(), "km/h");
/// assert_eq!(unit.kind_name(), Some("Velocity"));
/// assert_eq!(unit, AnyUnit::from(KILOMETER / HOUR));
///
/// // Into the typed layer; a unit of something else is an error.
/// let typed: Unit<kind::Velocity> = unit.try_into_unit()?;
/// assert_eq!((25.0 * (METER / SECOND)).in_unit(typed), 90.0);
/// let e = unit.try_into_unit::<kind::Length>().unwrap_err();
/// assert!(e.to_string().ends_with("`km/h` is a unit of a Velocity (m/s), expected a unit of a Length (m)"));
/// # Ok::<(), symplex::prelude::SymplexError>(())
/// ```
///
/// Two units are equal if they are the same product of the same named units:
/// `N·m` and `m·N` are, `kn` and `nmi/h` are not, although they are as large.
#[derive(Clone)]
pub struct AnyUnit {
    pub(super) unit: Unit<()>,
    pub(super) dim: DimValue,
    pub(super) label: Label,
}

impl AnyUnit {
    /// Reads a unit: `m/s^2`, `kg/(m·s)`, `kWh`, `km/h`.  The grammar and the
    /// names are on the [module page](super#units-that-arrive-as-text); names
    /// of one's own are added with [`UnitNames`](super::UnitNames).
    ///
    /// ```
    /// use symplex::quantities::AnyUnit;
    ///
    /// let unit = AnyUnit::parse("J kg^-1 K^-1")?;
    /// assert_eq!(unit, AnyUnit::parse("J/(kg·K)")?);
    /// // A name with several meanings is refused, and the choices are listed.
    /// let e = AnyUnit::parse("ton/m^3").unwrap_err();
    /// assert!(e.to_string().contains("short_ton"));
    /// # Ok::<(), symplex::prelude::SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Of kind [`Syntax`](crate::errors::ErrorKind::Syntax), with the place in
    /// the text, for a text that is no unit, more than eight different units
    /// in a product, a power beyond 63, or a factor out of the range of `f64`.
    pub fn parse(text: &str) -> Result<Self, SymplexError> {
        super::UnitNames::standard().unit(text)
    }

    /// The number 1 as a unit.
    pub(super) fn one() -> Self {
        AnyUnit {
            unit: Unit::<()>::ONE,
            dim: DimValue::default(),
            label: Label::Bare,
        }
    }

    /// The result of an operation, if it is within the limits.
    fn made(
        operation: &'static str,
        unit: Unit<()>,
        dim: Option<DimValue>,
        label: Label,
    ) -> Result<Self, SymplexError> {
        let refuse = |why| Err(SymplexError::invalid_argument(operation, why));
        match dim {
            None => refuse(TOO_HIGH),
            // A typed unit can have such a factor; then it is NaN.
            Some(_) if unit.factor_f64().is_nan() => refuse(TOO_LARGE),
            Some(dim) => Ok(AnyUnit { unit, dim, label }),
        }
    }

    /// What a number without a unit is counted in.
    pub(super) fn number() -> Self {
        AnyUnit {
            label: Label::of::<kind::Ratio>(),
            ..Self::one()
        }
    }

    /// The dimension of what this unit measures.
    pub fn dimension(&self) -> DimValue {
        self.dim
    }

    /// The name of the kind that is measured in this unit, `"Force"` for
    /// kg·m/s².  `None` if the library has several with this dimension: N·m
    /// is a unit of energy and of torque, and K one of a temperature and of a
    /// difference.
    pub fn kind_name(&self) -> Option<&'static str> {
        self.label.name(self.dim)
    }

    /// The symbol, `km/h`; the same text as `to_string()`.
    pub fn symbol(&self) -> String {
        self.unit.symbol()
    }

    /// The symbol in LaTeX, `\mathrm{km}/\mathrm{h}`.
    pub fn to_latex(&self) -> String {
        self.unit.to_latex()
    }

    /// How many coherent SI units this unit is, as an `f64`:
    /// [`Unit::factor_f64`].  A zero of its own (°C) is not in it.
    pub fn factor_f64(&self) -> f64 {
        self.unit.factor_f64()
    }

    /// How many coherent SI units this unit is, exactly.
    pub fn factor(&self, ctx: &Context) -> Ex {
        self.unit.factor(ctx)
    }

    /// Is the factor a definition?  `false` if a measured constant is among
    /// the parts: [`Unit::is_exact`].
    pub fn is_exact(&self) -> bool {
        self.unit.is_exact()
    }

    fn is_one(&self) -> bool {
        self.unit.is_one()
    }

    /// What the product with a unit of the dimension `rest` measures, if a
    /// product says it: an angle per time is an angular velocity, and not the
    /// frequency that its dimension allows as well.
    fn turning(&self, rest: DimValue) -> Label {
        let by = |n| rest == time_to(n);
        if self.label.is::<kind::Angle>() && by(-1) {
            Label::of::<kind::AngularVelocity>()
        } else if self.label.is::<kind::Angle>() && by(-2)
            || self.label.is::<kind::AngularVelocity>() && by(-1)
        {
            Label::of::<kind::AngularAcceleration>()
        } else {
            Label::Bare
        }
    }

    /// The product of two units.  In a product a degree is a distance: °C
    /// loses its zero.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] for more than eight different units
    /// in the product, a power beyond 63, or a factor out of the range of
    /// `f64`.
    pub fn try_mul(&self, other: &Self) -> Result<Self, SymplexError> {
        const OP: &str = "AnyUnit::try_mul";
        if other.is_one() {
            return Ok(self.clone());
        }
        if self.is_one() {
            return Ok(other.clone());
        }
        let label = match (self.label, other.label) {
            (_, Label::Bare) => self.turning(other.dim),
            (Label::Bare, _) => other.turning(self.dim),
            _ => Label::Bare,
        };
        let dim = combine(self.dim, other.dim, 1);
        Self::made(OP, self.unit.run_time_product(other.unit, OP)?, dim, label)
    }

    /// The quotient of two units, as [`try_mul`](Self::try_mul).
    ///
    /// # Errors
    ///
    /// Those of [`try_mul`](Self::try_mul).
    pub fn try_div(&self, other: &Self) -> Result<Self, SymplexError> {
        const OP: &str = "AnyUnit::try_div";
        if other.is_one() {
            return Ok(self.clone());
        }
        let below =
            power(other.dim, -1).ok_or_else(|| SymplexError::invalid_argument(OP, TOO_HIGH))?;
        let dim = combine(self.dim, below, 1);
        let unit = self.unit.run_time_quotient(other.unit, OP)?;
        Self::made(OP, unit, dim, self.turning(below))
    }

    /// A power of the unit.
    ///
    /// ```
    /// use symplex::quantities::{unit::*, AnyUnit};
    ///
    /// let area = AnyUnit::from(CENTIMETER).try_pow(2)?;
    /// assert_eq!((area.symbol(), area.kind_name()), ("cm²".into(), Some("Area")));
    /// # Ok::<(), symplex::prelude::SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if a power is beyond 63, or the factor
    /// out of the range of `f64`.
    pub fn try_pow(&self, exponent: i8) -> Result<Self, SymplexError> {
        const OP: &str = "AnyUnit::try_pow";
        if exponent == 1 {
            return Ok(self.clone());
        }
        if exponent == 0 {
            return Ok(Self::one());
        }
        let dim = power(self.dim, exponent);
        let unit = self.unit.run_time_power(exponent, OP)?;
        Self::made(OP, unit, dim, Label::Bare)
    }

    /// The square root of the unit: √m, as in MPa·√m.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if a part is a square root already.
    pub fn try_sqrt(&self) -> Result<Self, SymplexError> {
        const OP: &str = "AnyUnit::try_sqrt";
        Ok(AnyUnit {
            unit: self.unit.run_time_sqrt(OP)?,
            dim: half(self.dim).ok_or_else(|| SymplexError::invalid_argument(OP, NO_ROOT))?,
            label: Label::Bare,
        })
    }

    /// The degree as a distance, for a target that is a
    /// [`TemperatureDifference`](super::TemperatureDifference).
    pub(super) fn as_distance(&self) -> Self {
        AnyUnit {
            unit: self.unit.without_zero(),
            dim: self.dim,
            label: Label::of::<kind::TemperatureDifference>(),
        }
    }

    /// The unit for the typed layer.
    ///
    /// A unit of a named kind stays one: Hz is no unit of an
    /// [`AngularVelocity`](super::AngularVelocity), and J none of a
    /// [`Torque`](super::Torque).  The target decides what a degree is: °C
    /// becomes a unit of a [`Temperature`](super::Temperature), with its zero,
    /// or of a [`TemperatureDifference`](super::TemperatureDifference).
    ///
    /// ```
    /// use symplex::quantities::{kind, unit::*, AnyUnit};
    ///
    /// let degree = AnyUnit::parse("°C")?;
    /// let place = 20.0 * degree.try_into_unit::<kind::Temperature>()?;
    /// let distance = 20.0 * degree.try_into_unit::<kind::TemperatureDifference>()?;
    /// assert_eq!((place.to_string(), distance.to_string()), ("293.15 K".into(), "20 K".into()));
    /// # Ok::<(), symplex::prelude::SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if this is no unit of a `K`.
    pub fn try_into_unit<K: QuantityKind>(&self) -> Result<Unit<K>, SymplexError> {
        const OP: &str = "AnyUnit::try_into_unit";
        let target = Label::of::<K>();
        let unit = if target.is::<kind::TemperatureDifference>() && self.unit.has_zero() {
            self.as_distance()
        } else {
            self.clone()
        };
        let label = if unit.label == Label::Bare {
            Label::Read
        } else {
            unit.label
        };
        let above_zero = target.is::<kind::ThermodynamicTemperature>();
        let hint = if self.dim != K::DIM {
            String::new()
        } else if above_zero && self.unit.has_zero() {
            ": kelvin above zero are not counted in it".into()
        } else if !label.becomes(&target) {
            format!(": {}", advice(&label, &target))
        } else {
            return Ok(unit.unit.retyped());
        };
        Err(SymplexError::invalid_argument(
            OP,
            format!(
                "`{}` is a unit of {}, expected a unit of {}{hint}",
                self.shown(),
                self.label.describe(self.dim),
                target.describe(K::DIM),
            ),
        ))
    }

    /// The symbol for a message: `1` for a pure number.
    pub(super) fn shown(&self) -> String {
        Some(self.symbol())
            .filter(|symbol| !symbol.is_empty())
            .unwrap_or_else(|| "1".into())
    }

    /// The one named unit this is, if it is no product.
    pub(super) fn single(&self) -> Option<Part> {
        self.unit.single()
    }
}

impl<K: QuantityKind> From<Unit<K>> for AnyUnit {
    fn from(unit: Unit<K>) -> Self {
        let mut unit = AnyUnit {
            unit: unit.retyped(),
            dim: K::DIM,
            label: Label::of::<K>(),
        };
        // `REVOLUTION / MINUTE`, which the types call an unnamed 1/s.
        let angles = [
            unit::RADIAN,
            unit::DEGREE,
            unit::ARCMINUTE,
            unit::ARCSECOND,
            unit::REVOLUTION,
        ];
        let is_angle = |p: &Part| angles.iter().any(|a| a.retyped().single() == Some(*p));
        if unit.label == Label::Bare
            && [time_to(-1), time_to(-2)].contains(&unit.dim)
            && unit.unit.parts().filter(is_angle).count() == 1
        {
            let angle = AnyUnit {
                label: Label::of::<kind::Angle>(),
                ..Self::one()
            };
            unit.label = angle.turning(unit.dim);
        }
        unit
    }
}

/// [`AnyUnit::try_into_unit`]: `let km: Unit<kind::Length> = unit.try_into()?;`
impl<K: QuantityKind> TryFrom<AnyUnit> for Unit<K> {
    type Error = SymplexError;
    fn try_from(unit: AnyUnit) -> Result<Self, SymplexError> {
        unit.try_into_unit()
    }
}

/// [`AnyUnit::try_into_unit`]
impl<K: QuantityKind> TryFrom<&AnyUnit> for Unit<K> {
    type Error = SymplexError;
    fn try_from(unit: &AnyUnit) -> Result<Self, SymplexError> {
        unit.try_into_unit()
    }
}

/// What names a unit where one is wanted at run time: a text, which is read by
/// [`AnyUnit::parse`], or a unit of either layer.
#[diagnostic::on_unimplemented(
    message = "a unit is wanted here: a text, `\"km/h\"`, a unit of the types, `KILOMETER / HOUR`, or an `AnyUnit`",
    label = "no unit"
)]
pub trait NamesUnit {
    fn named_unit(self) -> Result<AnyUnit, SymplexError>;
}

macro_rules! text_names_unit {
    ($($T:ty),*) => { $(
        #[diagnostic::do_not_recommend]
        impl NamesUnit for $T {
            fn named_unit(self) -> Result<AnyUnit, SymplexError> {
                AnyUnit::parse(self)
            }
        }
    )* };
}
text_names_unit!(&str, &&str, &String);

#[diagnostic::do_not_recommend]
impl NamesUnit for AnyUnit {
    fn named_unit(self) -> Result<AnyUnit, SymplexError> {
        Ok(self)
    }
}

#[diagnostic::do_not_recommend]
impl NamesUnit for &AnyUnit {
    fn named_unit(self) -> Result<AnyUnit, SymplexError> {
        Ok(self.clone())
    }
}

#[diagnostic::do_not_recommend]
impl<K: QuantityKind> NamesUnit for Unit<K> {
    fn named_unit(self) -> Result<AnyUnit, SymplexError> {
        Ok(self.into())
    }
}

impl PartialEq for AnyUnit {
    fn eq(&self, other: &Self) -> bool {
        self.dim == other.dim && self.unit.is_same(&other.unit)
    }
}

/// `km/h`; `{:#}` writes ASCII, `m^2`.  Both are read back by
/// [`parse`](AnyUnit::parse).
impl fmt::Display for AnyUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.unit, f)
    }
}

impl fmt::Debug for AnyUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AnyUnit({})", self.symbol())
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// AnyQuantity
// ═══════════════════════════════════════════════════════════════════════════

/// A number and what it measures, known only when the program runs:
/// quantities of different kinds in one list, a value from a file, an entry
/// in a form.
///
/// `AnyQuantity` is the fast one, with an `f64`; `AnyQuantity<Ex>` is exact and
/// is read in a context, with [`parse_in`](Self::parse_in).  (For the types it
/// is the other way round: `Force` is exact, `Force<f64>` fast.  What arrives
/// while a program runs is nearly always a number.)  What the compiler checks
/// for a [`Quantity`] is checked when the program runs, and is an error instead
/// of a program that does not compile.
///
/// ```
/// use symplex::quantities::{unit::*, *};
///
/// let list: Vec<AnyQuantity> = vec![
///     "9.81 m/s^2".parse()?,
///     "80 kg".parse()?,
///     (5.0 * KILOMETER).into(),
/// ];
/// let force: Force<f64> = list[0].try_mul(&list[1])?.try_into()?;
/// assert_eq!(format!("{force:.1}"), "784.8 N");
/// assert_eq!(list[2].in_unit("mi")?.round(), 3.0);
///
/// let e = list[0].try_add(&list[1]).unwrap_err();
/// assert!(e.to_string().contains("an Acceleration (m/s²) and a Mass (kg)"));
/// # Ok::<(), symplex::prelude::SymplexError>(())
/// ```
///
/// The number is kept in coherent SI units, and the unit it was read in is
/// forgotten.  What is kept besides the dimension is the kind, where the unit
/// or the type tells it: `50 Hz` is a frequency and does not become an angular
/// velocity.
///
/// There are no operators, because each of them can fail: `a.try_mul(&b)?`
/// stands for `a * b`, and a plain number goes in with
/// `a.try_scaled(&1.5)?`.
#[derive(Clone)]
pub struct AnyQuantity<V = f64> {
    pub(super) value: V,
    pub(super) dim: DimValue,
    pub(super) label: Label,
}

/// The two storages have one set of rules.
impl<V: Storage> AnyQuantity<V> {
    /// `number` of the `unit`s.
    ///
    /// ```
    /// use symplex::quantities::{AnyQuantity, AnyUnit};
    ///
    /// let unit = AnyUnit::parse("km/h")?;
    /// assert_eq!(AnyQuantity::new(90.0, &unit).to_string(), "25 m/s");
    /// # Ok::<(), symplex::prelude::SymplexError>(())
    /// ```
    pub fn new(number: V, unit: &AnyUnit) -> Self {
        AnyQuantity {
            value: Arithmetic::to_si(&number, &unit.unit),
            dim: unit.dim,
            label: match unit.label {
                Label::Bare => Label::Read,
                label => label,
            },
        }
    }

    /// A number that counts coherent SI units of a dimension: what a formula
    /// gives whose dimension was worked out by the program.
    ///
    /// ```
    /// use symplex::quantities::{AnyQuantity, Power};
    ///
    /// let p = AnyQuantity::from_si(1500.0, Power::dimension());
    /// assert_eq!(p.to_string(), "1500 W");
    /// ```
    pub fn from_si(value: V, dimension: DimValue) -> Self {
        AnyQuantity {
            value,
            dim: dimension,
            label: Label::Bare,
        }
    }

    /// The dimension.
    pub fn dimension(&self) -> DimValue {
        self.dim
    }

    /// The name of the kind, `"Force"`: the one it was made with, or else the
    /// kind of the library with this dimension, if there is exactly one.
    pub fn kind_name(&self) -> Option<&'static str> {
        self.label.name(self.dim)
    }

    /// The number in coherent SI units.
    pub fn si(&self) -> &V {
        &self.value
    }

    /// The number of `unit`s: 25 m/s are 90 km/h.  The unit is a text, a unit
    /// of the types or an [`AnyUnit`].
    ///
    /// ```
    /// use symplex::quantities::{unit::*, AnyQuantity, UnitNames};
    ///
    /// let q: AnyQuantity = "25 m/s".parse()?;
    /// assert_eq!(q.in_unit("km/h")?, 90.0);
    /// assert_eq!(q.in_unit(KILOMETER / HOUR)?, 90.0);
    /// // Names of one's own are read by those who know them.
    /// let names = UnitNames::standard().with("kph", KILOMETER / HOUR);
    /// assert_eq!(q.in_unit(names.unit("kph")?)?, 90.0);
    /// # Ok::<(), symplex::prelude::SymplexError>(())
    /// ```
    ///
    /// A temperature is read in °C as a place, a
    /// [`TemperatureDifference`](super::TemperatureDifference) as a distance.
    /// `300 K`, read from a text, is a place here: 26.85 °C.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if this is no unit of what the
    /// quantity measures: another dimension, or another kind (a torque in J, a
    /// frequency in rpm).  An unnamed product is not read in Hz, rad/s, Gy, Sv
    /// or °C: say what it is, with
    /// [`try_into_kind`](Self::try_into_kind).  For a text also the errors of
    /// [`AnyUnit::parse`].
    pub fn in_unit(&self, unit: impl NamesUnit) -> Result<V, SymplexError> {
        self.counted_in(&unit.named_unit()?)
    }

    fn counted_in(&self, unit: &AnyUnit) -> Result<V, SymplexError> {
        let hint = if self.dim != unit.dim {
            if combine(self.dim, unit.dim, 1) == Some(DimValue::default()) {
                ": one is the reciprocal of the other, divide 1 by the quantity first".to_owned()
            } else {
                String::new()
            }
        } else {
            match self.ruler(unit) {
                Ok(ruler) => return Ok(self.value.count_in(&ruler)),
                Err(hint) => format!(": {hint}"),
            }
        };
        Err(SymplexError::invalid_argument(
            "AnyQuantity::in_unit",
            format!(
                "{} is not measured in `{}`, a unit of {}{hint}",
                self.label.describe(self.dim),
                unit.shown(),
                unit.label.describe(unit.dim),
            ),
        ))
    }

    /// The unit to count with, dimensions being equal; or why there is none.
    fn ruler(&self, unit: &AnyUnit) -> Result<Unit<()>, &'static str> {
        const NAME_IT: &str = "say what is meant with `try_into_kind` first";
        let (q, u) = (&self.label, &unit.label);
        let as_it_is = Ok(unit.unit);
        match (q, u) {
            // Kelvin on the typed scale has no zero of its own.
            (Label::Bare | Label::Read, Label::Kind(t)) if t.class == Class::Absolute => {
                if unit.unit.has_zero() {
                    Err(NAME_IT)
                } else {
                    as_it_is
                }
            }
            (Label::Bare | Label::Read, Label::Kind(t)) if t.class == Class::Twin => Err(NAME_IT),
            (Label::Bare | Label::Read | Label::Kelvin, _) => as_it_is,
            (Label::Kind(a), _) if a.is::<kind::TemperatureDifference>() => {
                Ok(unit.unit.without_zero())
            }
            (Label::Kind(a), Label::Kind(b)) if a.id == b.id => as_it_is,
            (Label::Kind(a), Label::Kelvin) if a.class != Class::Twin => as_it_is,
            (Label::Kind(a), Label::Bare) if a.class != Class::Twin => as_it_is,
            // Turns per second, as they are read from `50 1/s`.
            (Label::Kind(a), Label::Bare)
                if a.is::<kind::Frequency>() || a.is::<kind::Activity>() =>
            {
                as_it_is
            }
            // An absolute pressure in bar; for a temperature it would be
            // unclear whether 20 °C or 293.15 is meant.
            (Label::Kind(a), Label::Kind(b))
                if a.class == Class::Absolute
                    && b.is_distance_on(a)
                    && !a.is::<kind::Temperature>() =>
            {
                as_it_is
            }
            // Kelvin above zero are read in K, and in nothing with a degree.
            (Label::Kind(a), Label::Kind(_))
                if a.is::<kind::ThermodynamicTemperature>()
                    && unit.single().is_some_and(|p| p.sym == "K") =>
            {
                as_it_is
            }
            _ => Err(advice(q, u)),
        }
    }

    fn with(&self, value: V, dim: DimValue, label: Label) -> Self {
        AnyQuantity { value, dim, label }
    }

    /// The error of an operation on two quantities that do not go together.
    fn refuse(
        &self,
        other: &Self,
        operation: &'static str,
        verb: &str,
        hint: &str,
    ) -> SymplexError {
        SymplexError::invalid_argument(
            operation,
            format!(
                "{} and {} {verb}{hint}",
                self.label.describe(self.dim),
                other.label.describe(other.dim),
            ),
        )
    }

    /// The sum.  Both are of one kind, or one of them is an unnamed product
    /// of the dimension; a temperature and a difference are a temperature.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if the two cannot be added: another
    /// dimension, an energy and a torque, two places on a scale (`20 °C` and
    /// `10 °C`), exact quantities from two contexts.
    pub fn try_add(&self, other: &Self) -> Result<Self, SymplexError> {
        const OP: &str = "AnyQuantity::try_add";
        let label = (self.dim == other.dim)
            .then(|| self.label.sum(&other.label))
            .flatten();
        match label {
            Some(label) => {
                self.in_one_context(&other.value, OP)?;
                Ok(self.with(self.value.add(&other.value), self.dim, label))
            }
            None => {
                let places = self.label.is_class(Class::Absolute) && self.label == other.label;
                let hint = if places {
                    ": two places on a scale have a difference and no sum"
                } else if self.dim == other.dim
                    && self.label.describe(self.dim) == other.label.describe(other.dim)
                {
                    ": these are two kinds of one name, one of them declared with `quantity!`"
                } else {
                    ""
                };
                Err(self.refuse(other, OP, "cannot be added", hint))
            }
        }
    }

    /// The difference.  Two temperatures have a
    /// [`TemperatureDifference`](super::TemperatureDifference).
    ///
    /// # Errors
    ///
    /// Those of [`try_add`](Self::try_add).  From `20 °C` a `300 K` that was
    /// read from a text is not subtracted: as a temperature it gives a
    /// difference, as a difference a temperature.  Say which it is, with
    /// [`try_into_kind`](Self::try_into_kind).
    pub fn try_sub(&self, other: &Self) -> Result<Self, SymplexError> {
        const OP: &str = "AnyQuantity::try_sub";
        let label = (self.dim == other.dim)
            .then(|| self.label.difference(&other.label))
            .flatten();
        match label {
            Some(label) => {
                self.in_one_context(&other.value, OP)?;
                Ok(self.with(self.value.sub(&other.value), self.dim, label))
            }
            None => {
                let open = self.dim == other.dim && other.label == Label::Kelvin;
                let hint = if open {
                    ": is the second a temperature or a difference? Say it with `try_into_kind`"
                } else {
                    ""
                };
                Err(self.refuse(other, OP, "cannot be subtracted", hint))
            }
        }
    }

    /// No place enters a product.
    fn factor_of(&self, operation: &'static str) -> Result<(), SymplexError> {
        if self.label.is_class(Class::Absolute) {
            return Err(SymplexError::invalid_argument(
                operation,
                format!(
                    "{} is a place on a scale and enters no product, power or root: \
                     make it what is above zero (`ThermodynamicTemperature`, `Pressure`) or a \
                     difference first",
                    self.label.describe(self.dim)
                ),
            ));
        }
        Ok(())
    }

    /// Two formulas from different contexts do not go together.
    fn in_one_context(&self, other: &V, operation: &'static str) -> Result<(), SymplexError> {
        if self.value.goes_with(other) {
            return Ok(());
        }
        Err(SymplexError::invalid_argument(
            operation,
            "the two quantities belong to different contexts",
        ))
    }

    fn combined(
        &self,
        other: &Self,
        compute: fn(&V, &V) -> V,
        sign: i8,
        operation: &'static str,
    ) -> Result<Self, SymplexError> {
        self.factor_of(operation)?;
        other.factor_of(operation)?;
        self.in_one_context(&other.value, operation)?;
        let dim = combine(self.dim, other.dim, sign)
            .ok_or_else(|| SymplexError::invalid_argument(operation, TOO_HIGH))?;
        Ok(self.with(compute(&self.value, &other.value), dim, Label::Bare))
    }

    /// The product.  It has no name, as the product of two [`Quantity`]s.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] for a place on a scale (`20 °C` would
    /// be 293.15 K without a word), for a power beyond ±63 in the dimension,
    /// and for exact quantities from two contexts.
    pub fn try_mul(&self, other: &Self) -> Result<Self, SymplexError> {
        self.combined(other, V::mul, 1, "AnyQuantity::try_mul")
    }

    /// The quotient.  It has no name, as the quotient of two [`Quantity`]s.
    ///
    /// # Errors
    ///
    /// Those of [`try_mul`](Self::try_mul).
    pub fn try_div(&self, other: &Self) -> Result<Self, SymplexError> {
        self.combined(other, V::div, -1, "AnyQuantity::try_div")
    }

    /// An integer power.
    ///
    /// # Errors
    ///
    /// Those of [`try_mul`](Self::try_mul).
    pub fn try_pow(&self, exponent: i8) -> Result<Self, SymplexError> {
        const OP: &str = "AnyQuantity::try_pow";
        self.factor_of(OP)?;
        let dim = power(self.dim, exponent)
            .ok_or_else(|| SymplexError::invalid_argument(OP, TOO_HIGH))?;
        Ok(self.with(self.value.powi(exponent), dim, Label::Bare))
    }

    /// Times a plain number: a recipe for six instead of four is
    /// `q.try_scaled(&1.5)?`.  The kind stays.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] for a place on a scale: twice 20 °C
    /// is 313.15 °C, or 40 °C?
    pub fn try_scaled(&self, by: &V) -> Result<Self, SymplexError> {
        const OP: &str = "AnyQuantity::try_scaled";
        self.factor_of(OP)?;
        self.in_one_context(by, OP)?;
        Ok(self.with(self.value.mul(by), self.dim, self.label))
    }

    /// The square root; the powers of a dimension count in half steps.
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] for a place on a scale, and for the
    /// root of a root of a unit.
    pub fn try_sqrt(&self) -> Result<Self, SymplexError> {
        const OP: &str = "AnyQuantity::try_sqrt";
        self.factor_of(OP)?;
        let dim = half(self.dim).ok_or_else(|| SymplexError::invalid_argument(OP, NO_ROOT))?;
        Ok(self.with(self.value.sqrt(), dim, Label::Bare))
    }

    /// The quantity for the typed layer: checked once, and from there on by
    /// the compiler.
    ///
    /// An unnamed product that the program has computed becomes every kind of
    /// its dimension, as if by [`of`](Quantity::of),
    /// [`radians`](Quantity::radians) or [`above_zero`](Quantity::above_zero):
    /// naming the kind is the word that they ask for.  A text has said no such
    /// word: `1450 1/min` becomes a [`Frequency`](super::Frequency), and no
    /// [`AngularVelocity`](super::AngularVelocity), which would be too small by
    /// 2π.  What has a kind keeps it.  `20 °C` becomes a
    /// [`Temperature`](super::Temperature) and, 293.15 K above zero, a
    /// [`ThermodynamicTemperature`](super::ThermodynamicTemperature), but no
    /// difference; `300 K` becomes all three.
    ///
    /// ```
    /// use symplex::quantities::{kind, AnyQuantity, Frequency, Velocity};
    ///
    /// let q: AnyQuantity = "3000 rpm".parse()?;
    /// assert!(q.try_into_kind::<kind::Frequency>().is_err()); // it would be 2π too large
    /// let f: Frequency<f64> = q.try_into_kind::<kind::AngularVelocity>()?.to_frequency();
    /// assert_eq!(format!("{f:.6}"), "50.000000 Hz");
    /// # Ok::<(), symplex::prelude::SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if this is no `K`.
    pub fn try_into_kind<K: QuantityKind>(&self) -> Result<Quantity<K, V>, SymplexError> {
        self.named_or(
            || ("the quantity".into(), String::new()),
            "AnyQuantity::try_into_kind",
        )
    }

    /// [`try_into_kind`](Self::try_into_kind); `what` is the subject of the
    /// message, and what it says at the end about another dimension.
    pub(super) fn named_or<K: QuantityKind>(
        &self,
        what: impl FnOnce() -> (String, String),
        operation: &'static str,
    ) -> Result<Quantity<K, V>, SymplexError> {
        let target = Label::of::<K>();
        let same = self.dim == K::DIM;
        if same && self.label.becomes(&target) {
            return Ok(Quantity::raw(self.value.clone()));
        }
        let (what, mut hint) = what();
        if same {
            hint = format!(": {}", advice(&self.label, &target));
        }
        Err(SymplexError::invalid_argument(
            operation,
            format!(
                "{what} is {}, expected {}{hint}",
                self.label.describe(self.dim),
                target.describe(K::DIM),
            ),
        ))
    }
}

impl<K: QuantityKind, V> From<Quantity<K, V>> for AnyQuantity<V> {
    fn from(q: Quantity<K, V>) -> Self {
        AnyQuantity {
            value: q.value,
            dim: K::DIM,
            label: Label::of::<K>(),
        }
    }
}

/// [`AnyQuantity::try_into_kind`]: `let f: Force<f64> = q.try_into()?;`
impl<K: QuantityKind, V: Storage> TryFrom<AnyQuantity<V>> for Quantity<K, V> {
    type Error = SymplexError;
    fn try_from(q: AnyQuantity<V>) -> Result<Self, SymplexError> {
        q.try_into_kind()
    }
}

/// [`AnyQuantity::try_into_kind`]
impl<K: QuantityKind, V: Storage> TryFrom<&AnyQuantity<V>> for Quantity<K, V> {
    type Error = SymplexError;
    fn try_from(q: &AnyQuantity<V>) -> Result<Self, SymplexError> {
        q.try_into_kind()
    }
}

/// The same number of the same kind, or of none.  An unnamed 5 kg·m²/s² is not equal to
/// 5 J, although [`try_cmp`](AnyQuantity::try_cmp) finds none of them larger.
impl PartialEq for AnyQuantity<f64> {
    fn eq(&self, other: &Self) -> bool {
        let kinds = (self.label.tag(), other.label.tag());
        let same = match kinds {
            (Some(a), Some(b)) => a.id == b.id,
            (a, b) => a.is_none() && b.is_none(),
        };
        self.value == other.value && self.dim == other.dim && same
    }
}

impl AnyQuantity<f64> {
    /// The value in a unit, rounded to `digits` significant digits, with the
    /// symbol of the unit.  Zeros at the end are not written.
    ///
    /// ```
    /// use symplex::quantities::AnyQuantity;
    ///
    /// let q: AnyQuantity = "100 km/h".parse()?;
    /// assert_eq!(q.show("mi/h", 4)?, "62.14 mi/h");
    /// # Ok::<(), symplex::prelude::SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`in_unit`](Self::in_unit), and
    /// [`SymplexError::InvalidArgument`] for no digits.
    pub fn show(&self, unit: impl NamesUnit, digits: u32) -> Result<String, SymplexError> {
        let unit = unit.named_unit()?;
        let number = text::significant(self.counted_in(&unit)?, digits, "AnyQuantity::show")?;
        Ok(text::with_unit(number, &unit.symbol()))
    }

    /// Which of the two is larger?
    ///
    /// ```
    /// use std::cmp::Ordering;
    /// use symplex::quantities::AnyQuantity;
    ///
    /// let (a, b): (AnyQuantity, AnyQuantity) = ("90 km/h".parse()?, "24 m/s".parse()?);
    /// assert_eq!(a.try_cmp(&b)?, Ordering::Greater);
    /// # Ok::<(), symplex::prelude::SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] if the two are of different kinds, or
    /// one of them is NaN.
    pub fn try_cmp(&self, other: &Self) -> Result<Ordering, SymplexError> {
        const OP: &str = "AnyQuantity::try_cmp";
        if self.dim != other.dim || !self.label.compares(&other.label) {
            return Err(self.refuse(other, OP, "cannot be compared", ""));
        }
        self.value
            .partial_cmp(&other.value)
            .ok_or_else(|| SymplexError::invalid_argument(OP, "NaN has no order"))
    }
}

impl AnyQuantity<Ex> {
    /// The value in a unit, rounded to `digits` significant digits, with the
    /// symbol of the unit: [`Quantity::show`].
    ///
    /// # Errors
    ///
    /// Those of [`in_unit`](Self::in_unit) and of
    /// [`Ex::eval_decimal`]: the formula has a symbol without a value.
    pub fn show(&self, unit: impl NamesUnit, digits: u32) -> Result<String, SymplexError> {
        let unit = unit.named_unit()?;
        let number = self.counted_in(&unit)?.eval_decimal(digits)?;
        Ok(text::with_unit(number, &unit.symbol()))
    }
}

impl<K: QuantityKind> Quantity<K, f64> {
    /// The value in a unit, rounded to `digits` significant digits, with the
    /// symbol of the unit.  Zeros at the end are not written.
    ///
    /// ```
    /// use symplex::quantities::unit::*;
    ///
    /// assert_eq!((5.0 * KILOMETER).show(MILE, 3)?, "3.11 mi");
    /// # Ok::<(), symplex::prelude::SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] for no digits.
    pub fn show<U>(&self, unit: Unit<U>, digits: u32) -> Result<String, SymplexError>
    where
        K: MeasuredIn<U>,
    {
        let number = text::significant(self.in_unit(unit), digits, "Quantity::show")?;
        Ok(text::with_unit(number, &unit.symbol()))
    }
}

/// `25 m/s`, in SI units, as a [`Quantity`] of the same kind.
impl fmt::Display for AnyQuantity<f64> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut out = text::number(self.value, f.precision());
        let unit = self.label.unit_text(self.dim, Style::of(f));
        if !unit.is_empty() {
            out.push(' ');
            out.push_str(&unit);
        }
        text::pad(f, &out)
    }
}

/// The formula, and the unit apart from it: `981/100 [m/s²]`.
impl fmt::Display for AnyQuantity<Ex> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut out = self.value.to_string();
        let unit = self.label.unit_text(self.dim, Style::of(f));
        if !unit.is_empty() {
            out.push_str(" [");
            out.push_str(&unit);
            out.push(']');
        }
        text::pad(f, &out)
    }
}

/// As `{}`.
impl<V> fmt::Debug for AnyQuantity<V>
where
    Self: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}
