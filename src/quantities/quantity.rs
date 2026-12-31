//! The one type, what both storages share, and the operators.

use std::fmt;
use std::marker::PhantomData;
use std::ops;

use super::dim::{Dim, DimDiv, DimMul, DimPow, DimRoot};
use super::exponent::{Exp, N1, N2, Z0};
use super::kinds::{
    AddKind, AnyPower, Choice, Compatible, DimOf, Factor, IsQuantity, MeasuredIn, Opposite,
    PlusNumber, Point, PureNumber, QuantityKind, SineOrTangent, SubKind,
};
use super::storage::Storage;
use super::tables::{KINDS, KindInfo, kind};
use super::text::{self, Style};
use super::units::Unit;
use super::{Activity, AngularAcceleration, AngularVelocity, Frequency};
use crate::api::expr::Ex;
use crate::api::symbol::Symbol;
use crate::base::dimension::{DimValue, write_dim};

/// A physical quantity: a number together with what it measures.
///
/// `K` is the *kind* ([`kind`]), a label for the compiler;
/// `V` is how the number is kept: [`Ex`] exact and symbolic (the default), or
/// `f64` fast.  [`Force`](super::Force) is `Quantity<kind::Force, Ex>` and
/// `Force<f64>` is `Quantity<kind::Force, f64>`, eight bytes, computed as
/// fast as a bare `f64`.
///
/// The number is kept in coherent SI units.  See the
/// [module documentation](super) for an introduction.
#[repr(transparent)]
pub struct Quantity<K, V = Ex> {
    pub(super) value: V,
    kind: PhantomData<fn() -> K>,
}

impl<K, V> Quantity<K, V> {
    #[inline]
    pub(super) const fn raw(value: V) -> Self {
        Quantity {
            value,
            kind: PhantomData,
        }
    }
}

impl<K, V: Clone> Clone for Quantity<K, V> {
    #[inline]
    fn clone(&self) -> Self {
        Self::raw(self.value.clone())
    }
}

impl<K> Copy for Quantity<K, f64> {}

impl<K: QuantityKind, V> IsQuantity for Quantity<K, V> {
    type Kind = K;
    type Storage = V;
}

type StorageOf<Q> = <Q as IsQuantity>::Storage;

/// The type of `a * b`, to write in a signature:
///
/// ```
/// use symplex::quantities::{unit::*, Mass, Momentum, Times, Velocity};
///
/// fn impulse(m: Mass<f64>, v: Velocity<f64>) -> Times<Mass<f64>, Velocity<f64>> {
///     m * v
/// }
/// let p = Momentum::of(impulse(2.0 * KILOGRAM, 3.0 * SPEED_OF_LIGHT));
/// assert_eq!(p.to_string(), "1798754748 kg·m/s");
/// ```
pub type Times<A, B> = Quantity<<DimOf<A> as DimMul<DimOf<B>>>::Out, StorageOf<A>>;

/// The type of `a / b`, to write in a signature: `Per<Force, Length>`.
pub type Per<A, B> = Quantity<<DimOf<A> as DimDiv<DimOf<B>>>::Out, StorageOf<A>>;

/// The type of `a.pow::<N>()`, to write in a signature: `Pow<Length, 4>`.
pub type Pow<A, const N: i8> = Quantity<<DimOf<A> as DimPow<Exp<N>>>::Out, StorageOf<A>>;

/// The type of `a.sqrt()`, to write in a signature: `Sqrt<Length>`.
pub type Sqrt<A> = Quantity<<DimOf<A> as DimRoot>::Out, StorageOf<A>>;

/// An unnamed 1/s: rad/s, Hz or Bq.
type PerSecond = Dim<Z0, Z0, N1, Z0, Z0, Z0, Z0>;
/// An unnamed 1/s².
type PerSecondSquared = Dim<Z0, Z0, N2, Z0, Z0, Z0, Z0>;
/// The integral of a `K` over an `X`.
pub(super) type Integral<K, X> =
    Quantity<<<K as QuantityKind>::Dim as DimMul<<X as QuantityKind>::Dim>>::Out>;

// ═══════════════════════════════════════════════════════════════════════════
// Both storages
// ═══════════════════════════════════════════════════════════════════════════

impl<K: QuantityKind, V: Storage> Quantity<K, V> {
    /// Names an unnamed product; the compiler checks the dimension.
    ///
    /// ```
    /// use symplex::quantities::{unit::*, Force};
    ///
    /// let f = Force::of(2.0 * KILOGRAM * (3.0 * STANDARD_GRAVITY));
    /// assert_eq!(f.to_string(), "58.8399 N");
    /// ```
    ///
    /// Another dimension does not compile, and neither does another name:
    ///
    /// ```compile_fail,E0277
    /// use symplex::quantities::{unit::*, Energy, Torque};
    ///
    /// let t = Torque::of(2.0 * NEWTON * (3.0 * METER));
    /// let e = Energy::of(t); // a torque is no energy
    /// ```
    #[inline]
    pub fn of<A: Compatible<K>>(q: Quantity<A, V>) -> Self {
        Self::raw(q.value)
    }

    /// **Taken on trust**: a number that counts coherent SI units, as a
    /// quantity of this kind; nothing is checked.  The inverse of
    /// [`si`](Self::si), for what was computed outside of the types.
    ///
    /// ```
    /// use symplex::quantities::{unit::*, Force, Ratio};
    ///
    /// let f = Force::from_si(9.81); // whoever writes this knows that it is newtons
    /// assert_eq!(f, 9.81 * NEWTON);
    /// assert_eq!(Ratio::from_si(0.5).to_string(), "0.5");
    /// ```
    ///
    /// Two ways are checked, and to be preferred where they are open.  A
    /// number with its unit is `9.81 * NEWTON`.  An expression whose symbols
    /// have dimensions, such as the result of a solver, goes through
    /// [`try_from_ex`](Quantity::try_from_ex).
    #[inline]
    pub const fn from_si(value: V) -> Self {
        Self::raw(value)
    }

    /// Drops the name and keeps the dimension.  The way from one named kind
    /// to another of the same dimension:
    /// `Energy::of(torque.unnamed())`.
    #[inline]
    pub fn unnamed(self) -> Quantity<K::Dim, V> {
        Quantity::raw(self.value)
    }

    /// The number in coherent SI units.  [`from_si`](Self::from_si) is the
    /// way back.
    #[inline]
    pub fn si(&self) -> &V {
        &self.value
    }

    /// The number of `unit`s: 25 m/s are 90 km/h.
    ///
    /// ```
    /// use symplex::quantities::unit::*;
    ///
    /// assert_eq!((25.0 * METER / (1.0 * SECOND)).in_unit(KILOMETER / HOUR), 90.0);
    /// ```
    #[inline]
    pub fn in_unit<U>(&self, unit: Unit<U>) -> V
    where
        K: MeasuredIn<U>,
    {
        self.value.count_in(&unit)
    }

    /// The absolute value.  Not for a place on a scale, which has no minus
    /// either: −20 °C would become 20 °C on one scale and stay on another.
    /// The height above absolute zero is [`absolute`](Self::absolute).
    ///
    /// ```compile_fail,E0277
    /// use symplex::quantities::unit::*;
    ///
    /// let _ = (-20.0 * CELSIUS).abs();
    /// ```
    #[inline]
    pub fn abs(&self) -> Self
    where
        K: Opposite,
    {
        Self::raw(self.value.abs())
    }

    /// The square root; its dimension counts in half steps, so a root of a
    /// length exists, and the root of that does not compile.  The name comes
    /// with `of`, as for a product: `Length::of(area.sqrt())`.
    // `O` is a parameter and not a projection: this gives the message of
    // `DimRoot` and not "the method exists but …".
    #[inline]
    pub fn sqrt<O: QuantityKind>(&self) -> Quantity<O, V>
    where
        K: Factor,
        K::Dim: DimRoot<Out = O>,
    {
        Quantity::raw(self.value.sqrt())
    }

    /// An integer power, `length.pow::<3>()`, from −12 to 12.
    #[inline]
    pub fn pow<const N: i8>(&self) -> Quantity<<K::Dim as DimPow<Exp<N>>>::Out, V>
    where
        K: Factor,
        K::Dim: DimPow<Exp<N>>,
    {
        Quantity::raw(self.value.powi(N))
    }

    /// The sine of an angle or a pure number.
    #[inline]
    pub fn sin(&self) -> Quantity<kind::Ratio, V>
    where
        K: PureNumber,
    {
        Quantity::raw(self.value.sin())
    }

    /// The cosine of an angle or a pure number.
    #[inline]
    pub fn cos(&self) -> Quantity<kind::Ratio, V>
    where
        K: PureNumber,
    {
        Quantity::raw(self.value.cos())
    }

    /// The tangent of an angle or a pure number: the slope of a road.
    ///
    /// ```
    /// use symplex::quantities::unit::*;
    ///
    /// let rise = 100.0 * METER * (3.0 * DEGREE).tan();
    /// assert_eq!(format!("{rise:.3}"), "5.241 m");
    /// ```
    #[inline]
    pub fn tan(&self) -> Quantity<kind::Ratio, V>
    where
        K: PureNumber,
    {
        Quantity::raw(self.value.tan())
    }

    /// The angle with this sine, from −π/2 to π/2; NaN for an `f64` beyond
    /// ±1.
    ///
    /// ```
    /// use symplex::quantities::unit::*;
    ///
    /// // Snell's law: from air into water.
    /// let inside = ((45.0 * DEGREE).sin() / 1.333).asin();
    /// assert_eq!(format!("{:.2}", inside.in_unit(DEGREE)), "32.04");
    /// ```
    #[inline]
    pub fn asin(&self) -> Quantity<kind::Angle, V>
    where
        K: SineOrTangent,
    {
        Quantity::raw(self.value.asin())
    }

    /// The angle with this cosine, from 0 to π; NaN for an `f64` beyond ±1.
    #[inline]
    pub fn acos(&self) -> Quantity<kind::Angle, V>
    where
        K: SineOrTangent,
    {
        Quantity::raw(self.value.acos())
    }

    /// The angle with this tangent, from −π/2 to π/2.  For the angle of a
    /// point take [`atan2`](Self::atan2), which knows the quadrant.
    #[inline]
    pub fn atan(&self) -> Quantity<kind::Angle, V>
    where
        K: SineOrTangent,
    {
        Quantity::raw(self.value.atan())
    }

    /// The hyperbolic sine of a pure number.
    ///
    /// ```
    /// use symplex::quantities::{unit::*, Length};
    ///
    /// // A cable between two poles 100 m apart, with a = 200 m: the sag.
    /// let (a, half) = (200.0 * METER, 50.0 * METER);
    /// let sag = Length::of(a * ((half / a).cosh() - 1.0));
    /// assert_eq!(format!("{sag:.3}"), "6.283 m");
    /// ```
    #[inline]
    pub fn sinh(&self) -> Quantity<kind::Ratio, V>
    where
        K: PureNumber,
    {
        Quantity::raw(self.value.sinh())
    }

    /// The hyperbolic cosine of a pure number.
    #[inline]
    pub fn cosh(&self) -> Quantity<kind::Ratio, V>
    where
        K: PureNumber,
    {
        Quantity::raw(self.value.cosh())
    }

    /// The hyperbolic tangent of a pure number.
    #[inline]
    pub fn tanh(&self) -> Quantity<kind::Ratio, V>
    where
        K: PureNumber,
    {
        Quantity::raw(self.value.tanh())
    }

    /// The inverse of [`sinh`](Self::sinh).  Its value is a number and no
    /// angle.
    #[inline]
    pub fn asinh(&self) -> Quantity<kind::Ratio, V>
    where
        K: SineOrTangent,
    {
        Quantity::raw(self.value.asinh())
    }

    /// The inverse of [`cosh`](Self::cosh), at least 0; NaN for an `f64`
    /// below 1.
    #[inline]
    pub fn acosh(&self) -> Quantity<kind::Ratio, V>
    where
        K: SineOrTangent,
    {
        Quantity::raw(self.value.acosh())
    }

    /// The inverse of [`tanh`](Self::tanh); NaN for an `f64` beyond ±1.
    ///
    /// ```
    /// use symplex::quantities::unit::*;
    ///
    /// // Two speeds of 0.6 c, one on top of the other: the rapidities add.
    /// let rapidity = (0.6 * SPEED_OF_LIGHT / (1.0 * SPEED_OF_LIGHT)).atanh();
    /// assert_eq!(format!("{:.4}", (2.0 * rapidity).tanh()), "0.8824");
    /// ```
    #[inline]
    pub fn atanh(&self) -> Quantity<kind::Ratio, V>
    where
        K: SineOrTangent,
    {
        Quantity::raw(self.value.atanh())
    }

    /// The exponential of a pure number.
    #[inline]
    pub fn exp(&self) -> Quantity<kind::Ratio, V>
    where
        K: PureNumber,
    {
        Quantity::raw(self.value.exp())
    }

    /// The natural logarithm of a pure number.
    #[inline]
    pub fn ln(&self) -> Quantity<kind::Ratio, V>
    where
        K: PureNumber,
    {
        Quantity::raw(self.value.ln())
    }

    /// A pure number to any power, `Re^0.8`; NaN for an `f64` below 0 and an
    /// exponent that is no integer.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::quantities::Ratio;
    ///
    /// // Dittus and Boelter: the heat transfer in a pipe.
    /// let (re, pr) = (Ratio::from_si(5e4), Ratio::from_si(7.0));
    /// let nu = 0.023 * (re.powf(&0.8) * pr.powf(&0.4));
    /// assert_eq!(format!("{nu:.1}"), "287.7");
    ///
    /// // The same as a formula.
    /// let ctx = Context::new();
    /// let re = Ratio::symbol(&ctx, "Re")?;
    /// assert_eq!(re.powf(&ctx.rational(4, 5)).to_string(), "Re^(4/5)");
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// The exponent is a plain number; that of an `n` which is a quantity is
    /// `&n.number()`.  A quantity with a unit has only the powers that the
    /// compiler can count: [`pow`](Self::pow) and [`sqrt`](Self::sqrt), and
    /// `h.sqrt().pow::<3>()` for h^(3/2).
    #[inline]
    pub fn powf(&self, exponent: &V) -> Quantity<kind::Ratio, V>
    where
        K: AnyPower,
    {
        Quantity::raw(self.value.powf(exponent))
    }

    /// The angle of the point `(x, self)`, from −π to π.
    ///
    /// ```
    /// use symplex::quantities::unit::*;
    ///
    /// let slope = (1.0 * METER).atan2(&(100.0 * CENTIMETER));
    /// assert_eq!(slope.in_unit(DEGREE), 45.0);
    /// ```
    #[inline]
    pub fn atan2<B>(&self, x: &Quantity<B, V>) -> Quantity<kind::Angle, V>
    where
        K: Factor + Compatible<B>,
    {
        Quantity::raw(self.value.atan2(&x.value))
    }

    /// The plain number of an angle (in radians), a ratio, or a product
    /// whose units cancel.  Other quantities have none: say the unit, with
    /// [`in_unit`](Self::in_unit).
    #[inline]
    pub fn number(&self) -> V
    where
        K: PureNumber,
    {
        self.value.clone()
    }

    /// Times a plain number.  Keeps the name in generic code too, where
    /// `2.0 * q` is not available, and takes an exact number that is no
    /// integer: `q.scaled(&(2 * ctx.pi()))`.
    #[inline]
    pub fn scaled(&self, by: &V) -> Self
    where
        K: Factor,
    {
        Self::raw(self.value.mul(by))
    }

    /// The place at the distance `q` above the zero of an absolute scale:
    /// `AbsolutePressure::above_zero(p)`, and `Temperature::above_zero(q)` for
    /// a temperature that comes out of a product.
    ///
    /// ```
    /// use symplex::quantities::{unit::*, *};
    ///
    /// let (n, r) = (1.0 * MOLE, 1.0 * MOLAR_GAS_CONSTANT);
    /// let t = Temperature::above_zero(1.0 * ATMOSPHERE * (25.0 * LITER) / (n * r));
    /// assert_eq!(format!("{:.1}", t.in_unit(CELSIUS)), "31.5");
    /// ```
    #[inline]
    pub fn above_zero<A>(q: Quantity<A, V>) -> Self
    where
        K: Point,
        A: Compatible<K::AboveZero>,
    {
        Self::raw(q.value)
    }

    /// How far a place is above the zero of its scale, an ordinary quantity
    /// for products and powers: for a temperature the kelvin above absolute
    /// zero, a [`ThermodynamicTemperature`](super::ThermodynamicTemperature),
    /// for an absolute pressure the [`Pressure`](super::Pressure) above the
    /// vacuum.  [`above_zero`](Self::above_zero) is the way back.
    ///
    /// ```
    /// use symplex::quantities::{unit::*, *};
    ///
    /// // The volume of a mole of gas at 0 °C and 1 atm.
    /// let (n, p) = (1.0 * MOLE, 1.0 * ATMOSPHERE);
    /// let t = 0.0 * CELSIUS;
    /// let v = Volume::of(n * (1.0 * MOLAR_GAS_CONSTANT) * t.absolute() / p);
    /// assert_eq!(format!("{:.3}", v.in_unit(LITER)), "22.414");
    ///
    /// // Carnot: the best efficiency between 500 °C and 20 °C.
    /// let (hot, cold) = (500.0 * CELSIUS, 20.0 * CELSIUS);
    /// let best = 1.0 - cold.absolute() / hot.absolute();
    /// assert_eq!(format!("{:.1}", best.in_unit(PERCENT)), "62.1");
    /// ```
    ///
    /// The temperature itself enters no product:
    ///
    /// ```compile_fail,E0277
    /// use symplex::quantities::{unit::*, *};
    ///
    /// let c = 4186.0 * (JOULE / (KILOGRAM * CELSIUS));
    /// let heat = 1.0 * KILOGRAM * c * (20.0 * CELSIUS);
    /// // error: a temperature on a scale: use `.absolute()` for kelvin above
    /// // zero, or `CELSIUS_DEGREES` for a difference
    /// ```
    ///
    /// The kelvin above zero are 293.15 for 20 °C, and are not read in a unit
    /// with °C in its name, neither in `CELSIUS` nor in `CELSIUS_DEGREES`:
    ///
    /// ```compile_fail,E0277
    /// use symplex::quantities::unit::*;
    ///
    /// let _ = (20.0 * CELSIUS).absolute().in_unit(CELSIUS_DEGREES);
    /// ```
    // `D` is a parameter for the sake of the message, as in `sqrt`.
    #[inline]
    pub fn absolute<D: QuantityKind>(&self) -> Quantity<D, V>
    where
        K: Point<AboveZero = D>,
    {
        Quantity::raw(self.value.clone())
    }

    /// Names an unnamed product where its dimension leaves a choice:
    /// `AbsorbedDose::choose(energy / mass)`, which could be an equivalent
    /// dose as well.  For 1/s say
    /// [`AngularVelocity::radians`](Quantity::radians) or
    /// [`Frequency::cycles`](Quantity::cycles).
    #[inline]
    pub fn choose(q: Quantity<K::Dim, V>) -> Self
    where
        K: Choice,
    {
        Self::raw(q.value)
    }

    /// The name of the kind, `"Force"`.  For an unnamed product the name of
    /// the kind of the library with this dimension, if there is exactly
    /// one.
    pub fn kind_name(&self) -> Option<&'static str> {
        if K::NAME.is_empty() {
            unique_kind(K::DIM).map(|k| k.name)
        } else {
            Some(K::NAME)
        }
    }

    /// Value and unit in LaTeX, in SI units: `5\,\mathrm{kg}/\mathrm{m}^{2}`.
    pub fn to_latex(&self) -> String {
        latex(&self.value, &unit_of::<K>(Style::Latex))
    }

    /// Value and unit in LaTeX, in a unit of one's choice.
    ///
    /// ```
    /// use symplex::quantities::unit::*;
    ///
    /// let v = 25.0 * METER / (1.0 * SECOND);
    /// assert_eq!(v.to_latex_in(KILOMETER / HOUR), r"90\,\mathrm{km}/\mathrm{h}");
    /// ```
    pub fn to_latex_in<U>(&self, unit: Unit<U>) -> String
    where
        K: MeasuredIn<U>,
    {
        latex(&self.value.count_in(&unit), &unit.to_latex())
    }
}

impl<V: Storage> AngularVelocity<V> {
    /// An unnamed 1/s that counts radians: `v / r`.
    #[inline]
    pub fn radians(q: Quantity<PerSecond, V>) -> Self {
        Quantity::raw(q.value)
    }

    /// The same motion in turns per second: divided by 2π.
    #[inline]
    pub fn to_frequency(&self) -> Frequency<V> {
        Quantity::raw(self.value.over_tau())
    }
}

impl<V: Storage> Frequency<V> {
    /// An unnamed 1/s that counts turns: 50 cycles per second.
    ///
    /// ```
    /// use symplex::quantities::{unit::*, Frequency};
    ///
    /// let f = Frequency::cycles(3000.0 / (1.0 * MINUTE));
    /// assert_eq!(f.to_string(), "50 Hz");
    /// assert_eq!(f.to_angular_velocity().in_unit(RPM), 3000.0);
    /// ```
    ///
    /// **Not for a product with [`REVOLUTION`](super::unit::REVOLUTION),
    /// [`DEGREE`](super::unit::DEGREE) or [`RADIAN`](super::unit::RADIAN)**:
    /// a revolution is the angle 2π, so that product counts radians, and as a
    /// frequency it is too large by 2π.  The compiler cannot see it.  Say
    /// what it is and convert:
    ///
    /// ```
    /// use symplex::quantities::{unit::*, AngularVelocity, Frequency};
    ///
    /// let turning = 3000.0 * (REVOLUTION / MINUTE);
    /// let wrong = Frequency::cycles(turning);
    /// assert_eq!(format!("{wrong:.1}"), "314.2 Hz");
    /// let right = AngularVelocity::radians(turning).to_frequency();
    /// assert_eq!(format!("{right:.1}"), "50.0 Hz");
    /// ```
    #[inline]
    pub fn cycles(q: Quantity<PerSecond, V>) -> Self {
        Quantity::raw(q.value)
    }

    /// The same motion in radians per second: times 2π.
    #[inline]
    pub fn to_angular_velocity(&self) -> AngularVelocity<V> {
        Quantity::raw(self.value.times_tau())
    }
}

impl<V: Storage> Activity<V> {
    /// An unnamed 1/s that counts decays.
    #[inline]
    pub fn decays(q: Quantity<PerSecond, V>) -> Self {
        Quantity::raw(q.value)
    }
}

impl<V: Storage> AngularAcceleration<V> {
    /// An unnamed 1/s² that counts radians: `angular_velocity / time`.
    #[inline]
    pub fn radians(q: Quantity<PerSecondSquared, V>) -> Self {
        Quantity::raw(q.value)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Text
// ═══════════════════════════════════════════════════════════════════════════

/// The kind of the library with this dimension, if there is exactly one and
/// the dimension leaves no choice (1/s² is not rad/s² by itself).
pub(super) fn unique_kind(dim: DimValue) -> Option<&'static KindInfo> {
    let mut found = KINDS.iter().filter(|k| k.dim == dim);
    match (found.next(), found.next()) {
        (Some(k), None) if !k.is_choice => Some(k),
        _ => None,
    }
}

/// The text of the coherent SI unit of a kind; empty for a pure number.
pub(super) fn unit_of<K: QuantityKind>(style: Style) -> String {
    let named = if K::NAME.is_empty() {
        unique_kind(K::DIM).map_or(K::UNIT, |k| k.unit)
    } else {
        K::UNIT
    };
    if named.is_empty() {
        write_dim(K::DIM, style)
    } else {
        text::write(style, named.iter().copied())
    }
}

/// A sum stands in parentheses: `x + 1\,\mathrm{m}` would be x plus a metre.
fn latex<V: Storage>(value: &V, unit: &str) -> String {
    let number = value.latex();
    if unit.is_empty() {
        number
    } else if value.is_sum() {
        format!(r"\left({number}\right)\,{unit}")
    } else {
        format!(r"{number}\,{unit}")
    }
}

/// `5000 m`, in SI units.  `{:.2}` rounds, `{:#}` writes the unit in ASCII,
/// `{:>12}` pads.  Below 10⁻⁵ and from 10¹⁶ on in powers of ten.  The plus
/// sign of `{:+}` and the leading zeros of `{:08}` are ignored.
///
/// An unnamed product is written in base units, `22.86 kg/m²`, or in the
/// special unit if exactly one kind of the library has its dimension: a
/// voltage times a current is `6 W`, a force times a length (an energy or a
/// torque) is `6 kg·m²/s²`.
impl<K: QuantityKind> fmt::Display for Quantity<K, f64> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut out = text::number(self.value, f.precision());
        let unit = unit_of::<K>(Style::of(f));
        if !unit.is_empty() {
            out.push(' ');
            out.push_str(&unit);
        }
        text::pad(f, &out)
    }
}

/// The formula, and the unit apart from it: `a*m [N]`.  `{:#}` writes the
/// unit in ASCII.  For decimals see [`show`](Quantity::show).
impl<K: QuantityKind> fmt::Display for Quantity<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let unit = unit_of::<K>(Style::of(f));
        let mut out = self.value.to_string();
        if !unit.is_empty() {
            out.push_str(" [");
            out.push_str(&unit);
            out.push(']');
        }
        text::pad(f, &out)
    }
}

/// As `{}`.
impl<K: QuantityKind, V> fmt::Debug for Quantity<K, V>
where
    Self: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Operators
// ═══════════════════════════════════════════════════════════════════════════

/// `Quantity ⊕ Quantity`, by value and by reference on each side.
macro_rules! quantity_op {
    ($Tr:ident $f:ident [$($bound:tt)*] $Out:ty) => {
        quantity_op!(@one $Tr $f [$($bound)*] [Quantity<A, V>] [Quantity<B, V>] $Out);
        quantity_op!(@one $Tr $f [$($bound)*] [Quantity<A, V>] [&Quantity<B, V>] $Out);
        quantity_op!(@one $Tr $f [$($bound)*] [&Quantity<A, V>] [Quantity<B, V>] $Out);
        quantity_op!(@one $Tr $f [$($bound)*] [&Quantity<A, V>] [&Quantity<B, V>] $Out);
    };
    (@one $Tr:ident $f:ident [$($bound:tt)*] [$L:ty] [$R:ty] $Out:ty) => {
        impl<A: QuantityKind, B: QuantityKind, V: Storage> ops::$Tr<$R> for $L
        where
            $($bound)*
        {
            type Output = $Out;
            #[inline]
            fn $f(self, r: $R) -> Self::Output {
                Quantity::raw(self.value.$f(&r.value))
            }
        }
    };
}
quantity_op!(Add add [A: AddKind<B>] Quantity<<A as AddKind<B>>::Out, V>);
quantity_op!(Sub sub [A: SubKind<B>] Quantity<<A as SubKind<B>>::Out, V>);
quantity_op!(Mul mul [A: Factor, B: Factor, A::Dim: DimMul<B::Dim>] Quantity<<A::Dim as DimMul<B::Dim>>::Out, V>);
quantity_op!(Div div [A: Factor, B: Factor, A::Dim: DimDiv<B::Dim>] Quantity<<A::Dim as DimDiv<B::Dim>>::Out, V>);

/// A quantity and a plain number: an integer for the exact storage, an
/// `f64` for the fast one.
macro_rules! number_op {
    ($Number:ty, $V:ty) => {
        number_op!(@right $Number, $V, [Quantity<K, $V>]);
        number_op!(@right $Number, $V, [&Quantity<K, $V>]);
        number_op!(@left $Number, $V, [Quantity<K, $V>]);
        number_op!(@left $Number, $V, [&Quantity<K, $V>]);
    };
    (@right $Number:ty, $V:ty, [$Q:ty]) => {
        impl<K: QuantityKind + Factor> ops::Mul<$Number> for $Q {
            type Output = Quantity<K, $V>;
            #[inline]
            fn mul(self, r: $Number) -> Self::Output {
                Quantity::raw(&self.value * r)
            }
        }
        impl<K: QuantityKind + Factor> ops::Div<$Number> for $Q {
            type Output = Quantity<K, $V>;
            #[inline]
            fn div(self, r: $Number) -> Self::Output {
                Quantity::raw(&self.value / r)
            }
        }
    };
    (@left $Number:ty, $V:ty, [$Q:ty]) => {
        impl<K: QuantityKind + Factor> ops::Mul<$Q> for $Number {
            type Output = Quantity<K, $V>;
            #[inline]
            fn mul(self, r: $Q) -> Self::Output {
                Quantity::raw(self * &r.value)
            }
        }
        impl<K: QuantityKind + Factor> ops::Div<$Q> for $Number
        where
            <kind::Ratio as QuantityKind>::Dim: DimDiv<K::Dim>,
        {
            type Output =
                Quantity<<<kind::Ratio as QuantityKind>::Dim as DimDiv<K::Dim>>::Out, $V>;
            #[inline]
            fn div(self, r: $Q) -> Self::Output {
                Quantity::raw(self / &r.value)
            }
        }
    };
}
number_op!(i64, Ex);
number_op!(f64, f64);

/// A pure number and a number without a unit, `1.0 - x`: the number counts as
/// a [`Ratio`](super::Ratio), and so does the result.
macro_rules! number_sum {
    ($($Number:ty, $V:ty, |$n:ident| $value:expr;)*) => { $(
        number_sum!(@each Add add $Number, $V, |$n| $value);
        number_sum!(@each Sub sub $Number, $V, |$n| $value);
    )* };
    (@each $Tr:ident $f:ident $Number:ty, $V:ty, |$n:ident| $value:expr) => {
        number_sum!(@one $Tr $f $Number, $V, [Quantity<K, $V>], |$n| $value);
        number_sum!(@one $Tr $f $Number, $V, [&Quantity<K, $V>], |$n| $value);
    };
    (@one $Tr:ident $f:ident $Number:ty, $V:ty, [$Q:ty], |$n:ident| $value:expr) => {
        impl<K: PlusNumber> ops::$Tr<$Number> for $Q {
            type Output = Quantity<kind::Ratio, $V>;
            #[inline]
            fn $f(self, $n: $Number) -> Self::Output {
                Quantity::raw(ops::$Tr::$f(&self.value, $value))
            }
        }
        impl<K: PlusNumber> ops::$Tr<$Q> for $Number {
            type Output = Quantity<kind::Ratio, $V>;
            #[inline]
            fn $f(self, r: $Q) -> Self::Output {
                let $n = self;
                Quantity::raw(ops::$Tr::$f($value, &r.value))
            }
        }
    };
}
number_sum! {
    f64, f64, |n| n;
    i64, Ex, |n| n;
    Ex, Ex, |n| n;
    &Ex, Ex, |n| n;
    Symbol, Ex, |n| n.as_ex();
    &Symbol, Ex, |n| n.as_ex();
}

/// Not for a place on an absolute scale: minus 20 °C is `-20.0 * CELSIUS`.
impl<K: Opposite, V: Storage> ops::Neg for Quantity<K, V> {
    type Output = Quantity<K, V>;
    #[inline]
    fn neg(self) -> Self::Output {
        Quantity::raw(self.value.neg())
    }
}

impl<K: Opposite, V: Storage> ops::Neg for &Quantity<K, V> {
    type Output = Quantity<K, V>;
    #[inline]
    fn neg(self) -> Self::Output {
        Quantity::raw(self.value.neg())
    }
}

// A number times a unit makes a quantity.  There is no such impl for `f32`:
// with two float types `5.0 * METER` would no longer say which one it is,
// and `(5.0 * METER).in_unit(FOOT)` would not compile.

/// `5.0 * METER`.
impl<K> ops::Mul<Unit<K>> for f64 {
    type Output = Quantity<K, f64>;
    #[inline]
    fn mul(self, unit: Unit<K>) -> Self::Output {
        Quantity::raw(super::storage::Arithmetic::to_si(&self, &unit))
    }
}

/// `ctx.int(5) * METER`.
impl<K> ops::Mul<Unit<K>> for Ex {
    type Output = Quantity<K>;
    fn mul(self, unit: Unit<K>) -> Self::Output {
        &self * unit
    }
}

/// `&x * METER`: `x` stands for a pure number.
impl<K> ops::Mul<Unit<K>> for &Ex {
    type Output = Quantity<K>;
    fn mul(self, unit: Unit<K>) -> Self::Output {
        Quantity::raw(super::storage::Arithmetic::to_si(self, &unit))
    }
}

/// `x * METER`: `x` stands for a pure number.
impl<K> ops::Mul<Unit<K>> for Symbol {
    type Output = Quantity<K>;
    fn mul(self, unit: Unit<K>) -> Self::Output {
        self.as_ex() * unit
    }
}

/// `&x * METER`: `x` stands for a pure number.
impl<K> ops::Mul<Unit<K>> for &Symbol {
    type Output = Quantity<K>;
    fn mul(self, unit: Unit<K>) -> Self::Output {
        self.as_ex() * unit
    }
}
