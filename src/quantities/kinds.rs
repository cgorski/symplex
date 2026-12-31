//! What a quantity is, and the rules that follow from it.

use super::dim::{Dim, Dimension};
use super::exponent::Z0;
use super::{Angle, Ratio};
use crate::base::dimension::DimValue;

/// What a quantity is: a named kind ([`Force`](super::Force) is a
/// `Quantity<kind::Force>`), or a bare dimension, for a product that nobody
/// has named yet.
///
/// Implemented by [`quantity!`](crate::quantity), not by hand.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a kind",
    label = "a kind is wanted: `kind::Length` for the type `Length`",
    note = "the kinds are in `symplex::quantities::kind`; one of your own is declared with `quantity!`"
)]
pub trait QuantityKind: 'static {
    /// The dimension.
    type Dim: Dimension;
    /// Which rules it follows: one of the types of [`class`].
    type Class;
    /// The name; empty for a bare dimension.
    const NAME: &'static str;
    /// The coherent SI unit under its special name, as symbols with their
    /// powers in half steps: `[("J", 2), ("K", -2)]`.  Empty: the unit is
    /// written from the dimension.
    const UNIT: &'static [(&'static str, i8)];
    /// The dimension, as a value.
    const DIM: DimValue = <Self::Dim as Dimension>::VALUE;
}

/// The classes of kinds: which rules a kind follows.
///
/// A generic function that adds, or multiplies by a number, has to say that
/// it means ordinary kinds, and no temperatures:
///
/// ```
/// use symplex::quantities::{class, unit::*, Quantity, QuantityKind, Storage};
///
/// fn mean<K, V>(a: &Quantity<K, V>, b: &Quantity<K, V>, half: &V) -> Quantity<K, V>
/// where
///     K: QuantityKind<Class = class::Plain>,
///     V: Storage,
/// {
///     (a + b).scaled(half)
/// }
/// assert_eq!(mean(&(1.0 * METER), &(2.0 * METER), &0.5), 1.5 * METER);
/// ```
pub mod class {
    /// A dimension without a name.
    pub struct Bare;
    /// The usual kind: it adds to itself and to an unnamed product of its
    /// dimension.
    pub struct Plain;
    /// Another kind of this dimension is easily taken for it (rad/s and Hz
    /// differ by 2π): an unnamed product becomes one of them only by a word,
    /// `AngularVelocity::radians(v / r)`.
    pub struct Twin;
    /// A scale with a zero of its own (temperature, absolute pressure):
    /// place − place = distance, two places have no sum, and a place enters
    /// no product.
    pub struct Absolute;
}

/// An absolute scale, and the kind of the distances on it.
///
/// A kind of one's own with a zero of its own is declared by hand:
///
/// ```
/// use symplex::quantities::{class, kind, unit::*, Point, Quantity, QuantityKind};
///
/// /// A height above the sea.
/// struct AltitudeKind;
/// impl QuantityKind for AltitudeKind {
///     type Dim = <kind::Length as QuantityKind>::Dim;
///     type Class = class::Absolute;
///     const NAME: &'static str = "Altitude";
///     const UNIT: &'static [(&'static str, i8)] = &[("m", 2)];
/// }
/// impl Point for AltitudeKind {
///     type Difference = kind::Length;
///     type AboveZero = kind::Length;
/// }
/// type Altitude = Quantity<AltitudeKind, f64>;
///
/// let (hut, peak) = (Altitude::above_zero(2.1 * KILOMETER), Altitude::above_zero(2.9 * KILOMETER));
/// assert_eq!((peak - hut).to_string(), "800 m"); // a `Length`
/// assert_eq!((hut + 300.0 * METER).to_string(), "2400 m"); // an `Altitude`
/// assert_eq!(peak.absolute() / 2.0, 1450.0 * METER); // `peak / 2.0` does not compile
/// ```
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a place on a scale",
    label = "`absolute` and `above_zero` are for a `Temperature`, an `AbsolutePressure` and the like",
    note = "a difference or an ordinary quantity goes into a product as it is"
)]
pub trait Point: QuantityKind<Class = class::Absolute> {
    /// What the difference of two places is.
    type Difference: QuantityKind;
    /// What [`absolute`](super::Quantity::absolute) gives: an ordinary kind
    /// that counts from the zero of the scale.  The same as `Difference`,
    /// unless a unit of the scale has another zero, as °C has: 293.15 K above
    /// zero must not be read as "293.15 °C".
    type AboveZero: QuantityKind;
}

/// A kind that an unnamed product becomes only by a word, because its
/// dimension leaves a choice.
#[diagnostic::on_unimplemented(
    message = "there is nothing to choose: `{Self}` is an ordinary kind",
    label = "name the product with `of`",
    note = "`choose`, `radians` and `cycles` are for the kinds that share a dimension and are easily confused, such as Hz and rad/s"
)]
pub trait Choice: QuantityKind {}
#[diagnostic::do_not_recommend]
impl<K: QuantityKind<Class = class::Twin>> Choice for K {}

/// The relation behind [`of`](super::Quantity::of), comparisons and
/// [`Unit::named`](super::Unit::named): the same kind, or one side is
/// unnamed and there is no choice to make.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a `{B}`",
    label = "another dimension, or a choice the compiler must not make",
    note = "`Dim<…>` lists the powers of m, kg, s, A, K, mol, cd (`P2` = 2, `N1` = −1, `P1_2` = 1/2)",
    note = "if the dimensions agree: two named kinds are kept apart (energy and torque: go through `unnamed()`), 1/s is rad/s or Hz: say `radians(…)` or `cycles(…)`, and a place on an absolute scale is made by `above_zero(…)`"
)]
pub trait Compatible<B> {}

/// The relation behind [`in_unit`](super::Quantity::in_unit): the same kind,
/// or one side is unnamed; and an absolute pressure in a unit of pressure.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be measured in a unit of `{U}`",
    label = "a unit of another kind",
    note = "`Dim<…>` lists the powers of m, kg, s, A, K, mol, cd (`P2` = 2, `N1` = −1, `P1_2` = 1/2)",
    note = "two kinds of one dimension have units of their own: a torque is read in `NEWTON * METER` or `FOOT * POUND_FORCE`, an energy in `JOULE` or `FOOT_POUND`, and a `ThermodynamicTemperature` only as a `Temperature`, made by `above_zero(…)`"
)]
pub trait MeasuredIn<U> {}

/// `Self`, a scale with a zero of its own, in a unit of which `A`, a
/// difference, is read: never.
#[diagnostic::on_unimplemented(
    message = "`{A}` cannot be measured in a unit of `{Self}`",
    label = "a scale with a zero of its own",
    note = "a `TemperatureDifference` is read in `KELVINS` or `CELSIUS_DEGREES`; a `ThermodynamicTemperature` becomes a `Temperature` again with `Temperature::above_zero(…)`"
)]
pub trait ScaleUnit<A> {}

/// `Self`, a kind that is chosen by a word, in a unit of which `A`, an
/// unnamed product, is read: never.
#[diagnostic::on_unimplemented(
    message = "`{A}` cannot be measured in a unit of `{Self}`",
    label = "the quantity has no name yet, and its dimension leaves a choice",
    note = "say what is counted: `Frequency::cycles(q)` or `AngularVelocity::radians(q)`; for the other kinds of this sort `choose(q)`"
)]
pub trait ChosenUnit<A> {}

/// `Self`, a distance on the scale of the place `A`, in a unit of which `A`
/// is read: a pressure has no other units, and they have no zero of their
/// own.  For a temperature it would be unclear whether 20 °C or 293.15 is
/// meant.
#[diagnostic::on_unimplemented(
    message = "`{A}` cannot be measured in a unit of `{Self}`",
    label = "the quantity is a place on a scale",
    note = "a temperature is read in `CELSIUS`, `FAHRENHEIT` or `KELVIN`; what is above the zero of a scale is `.absolute()`"
)]
pub trait PlaceUnit<A> {}
impl PlaceUnit<super::tables::kind::AbsolutePressure> for super::tables::kind::Pressure {}
impl PlaceUnit<super::tables::kind::AbsolutePressure>
    for <super::tables::kind::Pressure as QuantityKind>::Dim
{
}

/// The kinds that enter a product, a quotient, a power or a root: all but the
/// places on a scale.  20 °C there would be 293.15 K without a word, and who
/// heats *by* 20 °C means 20 K.
pub trait Factor {}
impl<K: QuantityKind> Factor for K where K::Class: rule::FactorOf<K> {}

/// `Self`, the distances on the scale of `P`, let `P` enter a product: never.
/// The words for every scale but that of temperature.
#[diagnostic::on_unimplemented(
    message = "a place on a scale: use `.absolute()` for the `{Self}` above its zero, or a `{Self}` for a difference",
    label = "`{P}` enters no product, quotient, power or root"
)]
pub trait StepOf<P> {}
impl<P> StepOf<P> for super::tables::kind::TemperatureDifference where
    class::Absolute: TemperatureInProduct<P>
{
}

/// Never: only the words for a temperature.
#[diagnostic::on_unimplemented(
    message = "a temperature on a scale: use `.absolute()` for kelvin above zero, or `CELSIUS_DEGREES` for a difference",
    label = "`{P}` enters no product, quotient, power or root",
    note = "the gas law is `n * r * t.absolute()`; heating by 20 °C is `m * c * (20.0 * CELSIUS_DEGREES)`"
)]
pub trait TemperatureInProduct<P> {}

/// The kind of `a + b`.
#[diagnostic::on_unimplemented(
    message = "`{Self}` and `{B}` cannot be added",
    label = "different quantities",
    note = "both sides must be the same kind, or a product of the same dimension; two absolute temperatures have no sum"
)]
pub trait AddKind<B> {
    /// What the sum is.
    type Out: QuantityKind;
}

/// The kind of `a - b`.
#[diagnostic::on_unimplemented(
    message = "`{B}` cannot be subtracted from `{Self}`",
    label = "different quantities",
    note = "both sides must be the same kind, or a product of the same dimension"
)]
pub trait SubKind<B> {
    /// What the difference is.
    type Out: QuantityKind;
}

/// The kinds with an opposite, `-a`, and an absolute value: all but the places
/// on an absolute scale.  `-(20 °C)` would be −566.3 °C.  A missing operator is
/// reported in the compiler's own words, with the name of the rule in a note.
#[diagnostic::on_unimplemented(
    message = "a place on a scale, `{Self}`, has no minus and no absolute value",
    label = "a difference has them: `(a - b).abs()`",
    note = "the height above absolute zero is `t.absolute()`"
)]
pub trait Opposite {}
#[diagnostic::do_not_recommend]
impl<K: QuantityKind> Opposite for K where K::Class: rule::HasOpposite {}

/// The kinds that are zero at one place in every unit: all but the places on a
/// scale.  0 °C and 0 K are two temperatures, so "the value at zero" says
/// nothing over a temperature.
#[diagnostic::on_unimplemented(
    message = "a line over a `{Self}` has no intercept: each scale has its zero at another place",
    label = "say where: `fit.at(0.0 * CELSIUS)`",
    note = "`error_at(…)` gives the standard error there"
)]
pub trait OneZero {}
#[diagnostic::do_not_recommend]
impl<K: QuantityKind> OneZero for K where K::Class: rule::HasOpposite {}

/// The rules, by the classes of the two sides.
pub mod rule {
    use super::class::{Absolute, Bare, Plain, Twin};
    use super::{ChosenUnit, PlaceUnit, Point, QuantityKind, ScaleUnit, StepOf};

    /// The classes whose kinds have an opposite, `-a`.
    pub trait HasOpposite {}
    impl HasOpposite for Bare {}
    impl HasOpposite for Plain {}
    impl HasOpposite for Twin {}

    /// The classes whose kinds enter a product.
    pub trait FactorOf<K> {}
    impl<K> FactorOf<K> for Bare {}
    impl<K> FactorOf<K> for Plain {}
    impl<K> FactorOf<K> for Twin {}
    impl<P: Point> FactorOf<P> for Absolute where P::Difference: StepOf<P> {}

    /// `A` and `B` may stand for each other.
    pub trait Same<A, B> {}

    // The compiler reports a missing `Out` here and not at `AddKind`: the
    // same words.
    /// `a + b`.
    #[diagnostic::on_unimplemented(
        message = "`{A}` and `{B}` cannot be added",
        label = "different quantities",
        note = "both sides must be the same kind, or a product of the same dimension; two absolute temperatures have no sum"
    )]
    pub trait Add<A, B> {
        type Out: QuantityKind;
    }

    /// `a - b`.
    #[diagnostic::on_unimplemented(
        message = "`{B}` cannot be subtracted from `{A}`",
        label = "different quantities",
        note = "both sides must be the same kind, or a product of the same dimension"
    )]
    pub trait Sub<A, B> {
        type Out: QuantityKind;
    }

    /// Equality of types as a bound: its failure is reported in the words of
    /// `Compatible`, `AddKind`, ….
    pub trait Is<D> {}
    impl<D> Is<D> for D {}

    /// `Self` can be read in a unit of `U`; `CA` and `CU` are their classes.
    ///
    /// The compiler reports a missing bound in the words of `MeasuredIn` if
    /// `Self` is the same, and in those of the inner bound if it is not.
    /// That is why the bounds below stand on `U`.
    pub trait Read<U, CA, CU> {}
    impl<A, U: ScaleUnit<A>> Read<U, Plain, Absolute> for A {}
    impl<A, U: ScaleUnit<A>> Read<U, Bare, Absolute> for A {}
    impl<A, U: ChosenUnit<A>> Read<U, Bare, Twin> for A {}
    impl<A, U: PlaceUnit<A>> Read<U, Absolute, Plain> for A {}
    impl<A, U: PlaceUnit<A>> Read<U, Absolute, Bare> for A {}

    macro_rules! same {
        ($([$($g:tt)*] $A:ident $CA:ident, $B:ident $CB:ident, [$($w:tt)*];)*) => { $(
            #[diagnostic::do_not_recommend]
            impl<$($g)*> Same<$A, $B> for ($CA, $CB) where $($w)* {}
            #[diagnostic::do_not_recommend]
            impl<$($g)*> Read<$B, $CA, $CB> for $A where $($w)* {}
        )* };
    }
    same! {
        [D] D Bare, D Bare, [];
        [K] K Plain, K Plain, [];
        [K] K Twin, K Twin, [];
        [K] K Absolute, K Absolute, [];
        [K: QuantityKind, D] K Plain, D Bare, [K::Dim: Is<D>];
        [K: QuantityKind, D] D Bare, K Plain, [K::Dim: Is<D>];
    }

    macro_rules! sum {
        ($($Tr:ident [$($g:tt)*] $A:ident $CA:ident, $B:ident $CB:ident = $Out:ty, [$($w:tt)*];)*) => { $(
            #[diagnostic::do_not_recommend]
            impl<$($g)*> $Tr<$A, $B> for ($CA, $CB) where $($w)* {
                type Out = $Out;
            }
        )* };
    }
    sum! {
        Add [D: QuantityKind] D Bare, D Bare = D, [];
        Add [K: QuantityKind] K Plain, K Plain = K, [];
        Add [K: QuantityKind] K Twin, K Twin = K, [];
        Add [K: QuantityKind, D] K Plain, D Bare = K, [K::Dim: Is<D>];
        Add [K: QuantityKind, D] D Bare, K Plain = K, [K::Dim: Is<D>];
        Add [P: Point, D] P Absolute, D Plain = P, [P::Difference: Is<D>];
        Add [P: Point, D] P Absolute, D Bare = P, [P::Dim: Is<D>];
        Add [P: Point, D] D Plain, P Absolute = P, [P::Difference: Is<D>];
        Add [P: Point, D] D Bare, P Absolute = P, [P::Dim: Is<D>];
        Sub [D: QuantityKind] D Bare, D Bare = D, [];
        Sub [K: QuantityKind] K Plain, K Plain = K, [];
        Sub [K: QuantityKind] K Twin, K Twin = K, [];
        Sub [K: QuantityKind, D] K Plain, D Bare = K, [K::Dim: Is<D>];
        Sub [K: QuantityKind, D] D Bare, K Plain = K, [K::Dim: Is<D>];
        Sub [P: Point, D] P Absolute, D Plain = P, [P::Difference: Is<D>];
        Sub [P: Point, D] P Absolute, D Bare = P, [P::Dim: Is<D>];
        Sub [P: Point] P Absolute, P Absolute = P::Difference, [];
    }
}

#[diagnostic::do_not_recommend]
impl<A: QuantityKind, B: QuantityKind> Compatible<B> for A where
    (A::Class, B::Class): rule::Same<A, B>
{
}

impl<A: QuantityKind, B: QuantityKind> MeasuredIn<B> for A where A: rule::Read<B, A::Class, B::Class>
{}

#[diagnostic::do_not_recommend]
impl<A: QuantityKind, B: QuantityKind> AddKind<B> for A
where
    (A::Class, B::Class): rule::Add<A, B>,
{
    type Out = <(A::Class, B::Class) as rule::Add<A, B>>::Out;
}

#[diagnostic::do_not_recommend]
impl<A: QuantityKind, B: QuantityKind> SubKind<B> for A
where
    (A::Class, B::Class): rule::Sub<A, B>,
{
    type Out = <(A::Class, B::Class) as rule::Sub<A, B>>::Out;
}

/// What `sin`, `cosh`, `exp` and `ln` take: an angle, a ratio, or a product whose
/// units cancel.
#[diagnostic::on_unimplemented(
    message = "`sin`, `cosh`, `exp`, `ln` and `number` need an angle or a pure number, not `{Self}`",
    label = "has a physical dimension",
    note = "divide by a quantity of the same kind first, as in `(x / x0).exp()`; `in_unit(…)` gives the number of units"
)]
pub trait PureNumber {}
impl PureNumber for Dim<Z0, Z0, Z0, Z0, Z0, Z0, Z0> {}
impl PureNumber for super::tables::kind::Angle {}
impl PureNumber for super::tables::kind::Ratio {}

/// What has a power with an exponent that the compiler does not know,
/// `Re^0.8`: a pure number.  The dimension of a length to such a power would
/// be known only when the program runs.
#[diagnostic::on_unimplemented(
    message = "`powf` needs a pure number, not `{Self}`",
    label = "has a physical dimension, and the compiler cannot count its powers here",
    note = "a power in the source is `h.pow::<3>()`, and h^(3/2) is `h.sqrt().pow::<3>()`",
    note = "for any other divide by a quantity of the same kind first, as in `(h / h0).powf(…)`"
)]
pub trait AnyPower {}
#[diagnostic::do_not_recommend]
impl<K: PureNumber> AnyPower for K {}

/// What a number without a unit adds to, `1.0 - x`: a ratio, or a product
/// whose units cancel.  An angle has a unit.
#[diagnostic::on_unimplemented(
    message = "a number without a unit has no sum or difference with `{Self}`",
    label = "`{Self}` has a unit, the number has none",
    note = "give the number a unit: `1.0 * METER`, `0.5 * RADIAN`"
)]
pub trait PlusNumber: QuantityKind {}
#[diagnostic::do_not_recommend]
impl PlusNumber for Dim<Z0, Z0, Z0, Z0, Z0, Z0, Z0> {}
#[diagnostic::do_not_recommend]
impl PlusNumber for super::tables::kind::Ratio {}

/// What `asin`, `atan`, `atanh` and the other inverse functions take: a
/// ratio, or a product whose units cancel.
#[diagnostic::on_unimplemented(
    message = "`asin`, `atan`, `atanh` and the like need a pure number, not `{Self}`",
    label = "not a pure number",
    note = "divide by a quantity of the same kind first, as in `(height / length).asin()`"
)]
pub trait SineOrTangent {}
#[diagnostic::do_not_recommend]
impl SineOrTangent for Dim<Z0, Z0, Z0, Z0, Z0, Z0, Z0> {}
#[diagnostic::do_not_recommend]
impl SineOrTangent for super::tables::kind::Ratio {}

/// A quantity, seen as a type: what [`Times`](super::Times),
/// [`Per`](super::Per), [`Pow`](super::Pow) and [`Sqrt`](super::Sqrt)
/// take apart.
pub trait IsQuantity {
    /// The kind.
    type Kind: QuantityKind;
    /// The storage.
    type Storage;
}

/// The dimension of a quantity type: `DimOf<Force>`.
pub type DimOf<Q> = <<Q as IsQuantity>::Kind as QuantityKind>::Dim;

const _: fn() = || {
    fn pure<Q: IsQuantity<Kind: PureNumber>>() {}
    pure::<Angle>();
    pure::<Ratio>();
};
