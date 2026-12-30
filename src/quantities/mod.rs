//! Physical quantities: numbers and formulas that know what they measure.
//!
//! A length plus a time, the sine of a mass, a torque passed where an energy
//! belongs: with the types of this module such lines do not compile.  What
//! does compile prints its unit, converts between units exactly, and costs
//! nothing at run time.
//!
//! ```
//! use symplex::quantities::{unit::*, *};
//!
//! fn braking_distance(v: Velocity<f64>, a: Acceleration<f64>) -> Length<f64> {
//!     Length::of(v.pow::<2>() / (2.0 * a))
//! }
//!
//! let v = Velocity::of(90.0 * (KILOMETER / HOUR));
//! let a = Acceleration::of(6.25 * (METER / SECOND.pow::<2>()));
//! let d = braking_distance(v, a);
//! assert_eq!(d.to_string(), "50 m");
//! assert_eq!(format!("{:.1}", d.in_unit(FOOT)), "164.0");
//! ```
//!
//! It takes two imports: `quantities::*` for the types ([`Length`],
//! [`Force`], …), and [`quantities::unit::*`](mod@unit) for the units
//! ([`METER`](unit::METER), [`HOUR`](unit::HOUR), …).  Neither is in the
//! prelude.
//!
//! This module replaces [`symplex::units`](crate::units), which goes away in
//! a later release.  The two do not mix: `units::Length` and
//! `quantities::Length` are different types.
//!
//! # Labels: what a quantity is
//!
//! A quantity is a number with a label.  The label, its *kind*, exists only
//! for the compiler: `Force<f64>` is eight bytes.
//!
//! Products and quotients work out their dimension by themselves, and have no
//! name yet.  [`of`](Quantity::of) gives them one, and the compiler checks
//! that the dimension is right:
//!
//! ```
//! use symplex::quantities::{unit::*, *};
//!
//! let work = 20.0 * NEWTON * (3.0 * METER); // not named: kg·m²/s²
//! assert_eq!(work.to_string(), "60 kg·m²/s²");
//! assert_eq!(Energy::of(work).to_string(), "60 J");
//! assert_eq!(Torque::of(work).to_string(), "60 N·m");
//! ```
//!
//! Quantities of one kind add, and an unnamed product adds to a named
//! quantity of its dimension.  Two *different* names do not, even if their
//! dimensions agree: an energy and a torque are both `kg·m²/s²`, and their
//! sum is a mistake.
//!
//! ```compile_fail,E0277
//! use symplex::quantities::{unit::*, *};
//!
//! let sum = 60.0 * JOULE + Torque::of(60.0 * NEWTON * (1.0 * METER));
//! // error: `Energy` and `Torque` cannot be added
//! ```
//!
//! [`unnamed`](Quantity::unnamed) takes the name off where that is meant.
//! In a signature an unnamed product is written with [`Times`], [`Per`],
//! [`Pow`] and [`Sqrt`]: `Per<Force, Length>`.
//!
//! In the messages of the compiler an unnamed product is a [`Dim`] with the
//! powers of m, kg, s, A, K, mol and cd: `Dim<P1, P1, N2, Z0, Z0, Z0, Z0>` is
//! m·kg/s² (`P1` is 1, `N2` is −2, `P1_2` is 1/2, `Z0` is 0).
//!
//! # Rulers: units
//!
//! A unit is a ruler: it is used to make a quantity and to read one, and the
//! quantity does not remember it.  Inside there are always SI units.
//!
//! ```
//! use symplex::quantities::{unit::*, *};
//!
//! let v = 90.0 * (KILOMETER / HOUR); // make
//! assert_eq!(v.to_string(), "25 m/s");
//! assert_eq!(v.in_unit(MILE / HOUR).round(), 56.0); // read
//!
//! // Units of one's own, checked when the program is compiled.
//! const KMH: Unit<kind::Velocity> = KILOMETER.per(HOUR).named();
//! const FURLONG: Unit<kind::Length> = FOOT.multiple("fur", 660, 1);
//! assert_eq!(v.in_unit(KMH), 90.0);
//! assert_eq!((5.0 * FURLONG).in_unit(METER), 1005.84);
//! ```
//!
//! Factors are exact fractions, times a power of π where one belongs, and
//! nothing overflows.  The constants of nature are units too, with the values
//! of CODATA 2022: a mass of `0.511 * MEGAELECTRONVOLT / c²` is a mass.
//! Those that are measured and not defined (Newton's constant, the mass of
//! the electron) say so in their documentation and in
//! [`Unit::is_exact`].
//!
//! ```
//! use symplex::quantities::{unit::*, *};
//!
//! const MEV_PER_C2: Unit<kind::Mass> =
//!     MEGAELECTRONVOLT.per(SPEED_OF_LIGHT.pow::<2>()).named();
//! let electron = 0.51099895069 * MEV_PER_C2;
//! assert!(electron.is_close(1.0 * ELECTRON_MASS, 1e-9));
//! assert_eq!(MEV_PER_C2.to_string(), "MeV/c²");
//! ```
//!
//! # Places and distances: temperature
//!
//! 20 °C is a place on a scale, and 10 °C warmer is a distance.  The sum of
//! two places means nothing, so [`Temperature`] and [`TemperatureDifference`]
//! are two kinds: place − place = distance, place + distance = place, and
//! place + place does not compile.  [`AbsolutePressure`] and [`Pressure`] are
//! the same pair for pressures.
//!
//! ```
//! use symplex::quantities::{unit::*, *};
//!
//! let (cold, hot) = (20.0 * CELSIUS, 212.0 * FAHRENHEIT);
//! let rise: TemperatureDifference<f64> = hot - cold;
//! assert_eq!(format!("{rise:.6}"), "80.000000 K");
//! let warmer = cold + 10.0 * KELVINS; // a distance: KELVINS, not KELVIN
//! assert_eq!(format!("{:.6}", warmer.in_unit(CELSIUS)), "30.000000");
//! ```
//!
//! In a product of *units* a degree is a distance: `WATT / (SQUARE_METER *
//! CELSIUS)` is a W/(m²·K).  A *quantity* in a product counts from absolute
//! zero, as the gas law `n * R * T` needs it: **20 °C is 293.15 K there.**
//! What is heated *by* 20 °C takes a distance:
//!
//! ```
//! use symplex::quantities::{unit::*, *};
//!
//! let c = 4186.0 * (JOULE / (KILOGRAM * CELSIUS)); // water
//! let heat = Energy::of(1.0 * KILOGRAM * c * (20.0 * CELSIUS_DEGREES));
//! assert_eq!(format!("{:.2}", heat.in_unit(KILOJOULE)), "83.72");
//! // With `20.0 * CELSIUS` it would be 1227.13: from absolute zero to 20 °C.
//! ```
//!
//! # Twins: hertz and radians per second
//!
//! 1/s can be a [`Frequency`] in Hz, an [`AngularVelocity`] in rad/s, which
//! differs by 2π, or the [`Activity`] of a source.  No rule can tell which,
//! so an unnamed 1/s becomes one of them only by a word:
//!
//! ```
//! use symplex::quantities::{unit::*, *};
//!
//! let (v, r) = (10.0 * METER / (1.0 * SECOND), 2.0 * METER);
//! let w = AngularVelocity::radians(v / r); // `AngularVelocity::of` does not compile
//! assert_eq!(w.to_string(), "5 rad/s");
//! let f = Frequency::cycles(50.0 / (1.0 * SECOND));
//! assert_eq!(f.to_angular_velocity().in_unit(RPM), 3000.0);
//! ```
//!
//! A [`REVOLUTION`](unit::REVOLUTION) is an angle, 2π: `3000.0 * (REVOLUTION /
//! MINUTE)` counts radians and is no argument for `cycles`.
//!
//! [`AbsorbedDose`] and [`DoseEquivalent`] are twins as well:
//! [`choose`](Quantity::choose) is the word for every such kind.
//!
//! # Exact or fast
//!
//! The second parameter says how the number is kept.  `Force<f64>` is fast,
//! and has what is expected of a number: `+=`, `<`, `sum()`, `min`, `Default`,
//! serde, [`Duration`](std::time::Duration).  `Force`, short for
//! `Force<Ex>`, is a formula: exact numbers, symbols, derivatives, integrals,
//! equations.  The rules are the same.
//!
//! ```
//! use symplex::prelude::*;
//! use symplex::quantities::{unit::*, *};
//!
//! let ctx = Context::new();
//! quantities!(ctx; m: Mass, v: Velocity, h: Length, g: Acceleration);
//!
//! // How fast is it after falling from the height h?
//! let kinetic = Energy::of(&m * &v.pow::<2>() / 2);
//! let potential = Energy::of(&m * &g * &h);
//! let speeds = kinetic.solve_eq(&potential, &v)?;
//! assert_eq!(speeds.len(), 2);
//!
//! // The same formula, compiled to a function of fast quantities.
//! let fall = Velocity::of((2 * (&g * &h)).sqrt()).compile((&g, &h))?;
//! let speed = fall.call((1.0 * STANDARD_GRAVITY, 20.0 * METER));
//! assert_eq!(format!("{speed:.3}"), "19.806 m/s");
//! # Ok::<(), SymplexError>(())
//! ```
//!
//! An exact number comes from the context, `ctx.int(5) * KILOMETER`; an exact
//! quantity is multiplied by integers, `2 * &q`, and by other exact numbers
//! with [`scaled`](Quantity::scaled), `q.scaled(&(2 * ctx.pi()))`.
//! Comparisons of exact quantities have an answer that can be "unknown": [`lt`](Quantity::lt) is a condition, and
//! [`is_less_than`](Quantity::is_less_than) a [`Truth`](crate::Truth).
//!
//! # Text
//!
//! | | |
//! |---|---|
//! | `{}` | `22.857142857142858 kg/m²`; a formula `a*m [N]` |
//! | `{:.2}` | `22.86 kg/m²` |
//! | `{:#}` | `kg/m^2`, ASCII only |
//! | [`to_latex`](Quantity::to_latex) | `5\,\mathrm{kg}/\mathrm{m}^{2}` |
//! | [`show(unit, digits)`](Quantity::show) | an exact quantity in decimals, in the unit wanted |
//!
//! # What the compiler says first
//!
//! * `expected Quantity<Velocity, f64>, found Quantity<_, f64>`: a product has
//!   no name yet, and a parameter or a field wants one.  Write
//!   `Velocity::of(…)`.
//! * `40.0 * NEWTON * METER`: units are multiplied in parentheses, `40.0 *
//!   (NEWTON * METER)`; a constant as a factor is `1.0 * STANDARD_GRAVITY`.
//! * `5 * METER`: a fast quantity is made from a float, `5.0 * METER`, an exact
//!   one from the context, `ctx.int(5) * METER`.
//! * `length > 0.0` and `a / b > 0.5`: compare with a quantity, `length >
//!   Length::ZERO`, or with the number, `(a / b).number() > 0.5`.  The same
//!   in `1.0 - (-t / tau).exp()`: `1.0 - (-t / tau).exp().number()`.
//!
//! # Kinds of one's own
//!
//! [`quantity!`](crate::quantity) declares a kind in any crate, with the same
//! rights as the ones here:
//!
//! ```
//! use symplex::quantities::{unit::*, *};
//!
//! quantity!(/** Paint on a wall. */ pub Coverage(CoverageKind) = Area / Volume);
//! let c = Coverage::of(12.0 * SQUARE_METER / (1.0 * LITER));
//! assert!((c * (5.0 * LITER)).is_close(60.0 * SQUARE_METER, 1e-12));
//! ```
//!
//! # What it does not do
//!
//! * **Radians count as a pure number.**  `h * w` with an angular velocity
//!   passes as an energy although it is wrong by 2π: the right formula is
//!   `ħ * w` or `h * f`.  Hertz and radians per second are kept apart in sums,
//!   in `of` and in `in_unit`, not in products.  With a frequency `f`,
//!   `(f * t).sin()`, `Power::of(f * torque)` and `Velocity::of(f * radius)`
//!   compile and are wrong by 2π: write `f.to_angular_velocity()` there.
//! * **The context remembers the dimension of a symbol, not its kind.**  A
//!   `T` declared as a time cannot become a temperature: that is an error.
//!   But an energy `E` and a torque `E`, or an `f` in hertz and an `f` in
//!   radians per second, are one symbol and cancel in a quotient.  Use two
//!   names ([`Quantity::symbol`]).
//! * **A logarithm takes a ratio**: write `(m0 / m1).ln()`; the difference of
//!   two logarithms of masses does not compile, although it is the same.
//! * **A bare expression is not checked.**  `x * METER` takes any [`Ex`](crate::prelude::Ex) `x`
//!   for a number; a quantity times a bare expression or times another
//!   storage does not compile.
//! * **Logarithmic units** (dB, pH), **uncertainties** (10 ± 0.1 mm),
//!   Gaussian and natural **unit systems**, and base dimensions of one's own
//!   (money, bits) are not here.  Money or bits can be kinds with the
//!   dimension of a number: their sums are checked, their products are not.
//! * **Units that are only known at run time**, such as `"9.81 m/s^2"` in a
//!   file, and vectors and matrices of quantities, are not here yet.
//! * There is no `f32` storage: with two float types `5.0 * METER` would no
//!   longer say which one it is.

mod compiled;
mod declare;
mod dim;
mod exact;
mod fast;
mod kinds;
// Public, because the compiler shortens only names that a user can reach:
// `Dim<P1, P1, N2, …>` in its messages would be seven paths otherwise.
#[doc(hidden)]
pub mod num;
mod quantity;
mod refused;
mod storage;
mod tables;
mod text;
mod units;

pub use self::compiled::CompiledQuantity;
pub use self::dim::Dim;
pub use self::kinds::{Point, QuantityKind, class};
pub use self::quantity::{Per, Pow, Quantity, Sqrt, Times};
pub use self::storage::Storage;
pub use self::tables::names::*;
pub use self::tables::{kind, unit};
pub use self::units::Unit;
pub use crate::base::dimension::DimValue;
#[doc(inline)]
pub use crate::{quantities, quantity};

/// What the macros and the tests of the library name.  Not public: it
/// changes without notice.
#[doc(hidden)]
pub mod __private {
    pub use super::dim::Dimension;
    pub use super::kinds::DimOf;
    pub use super::tables::{KINDS, KindInfo, UNITS, UnitInfo};
    pub use super::units::{MAX_PARTS, Part, untyped};
    /// The storage of a quantity that names none.
    pub type Exact = crate::api::expr::Ex;
}
