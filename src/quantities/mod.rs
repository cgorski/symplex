//! Physical quantities: numbers and formulas that know what they measure.
//!
//! A length plus a time, the sine of a mass, a torque passed where an energy
//! belongs: with the types of this module such lines do not compile.  What
//! does compile prints its unit and is read in any unit that fits.  The check
//! is done by the compiler and costs nothing at run time.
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
//! That is for what is known when the program is written.  What arrives while it
//! runs is checked then, by the same rules, and the second half of this page is
//! about that: [a quantity in a text](#units-that-arrive-as-text), as in
//! `"90 km/h".parse()`; [settings files and tables](#files-and-tables), with
//! [lines and plots](#lines-and-plots) of what they hold; and whether [a
//! formula is right](#checking-formulas).
//!
//! Five ideas carry the types, and the page takes them in order:
//!
//! 1. A quantity is a number with a **label** that says what it is: a length,
//!    a force.
//! 2. A unit is a **ruler**.  It makes a quantity from a number and reads the
//!    number back; the quantity does not remember it.
//! 3. A temperature is a **place** on a scale, and the difference of two is a
//!    **distance**.
//! 4. Hertz and radians per second are **twins**: both are 1/s, and you say
//!    which one is meant.
//! 5. A quantity is **fast**, with an `f64` inside, or **exact**, a formula
//!    with symbols.
//!
//! Up to 0.64 there was an older module, `symplex::units`.  The page [From
//! `units` to `quantities`] of the book moves a program, most of it by a
//! script.
//!
//! [From `units` to `quantities`]: https://github.com/cgorski/symplex/blob/main/book/src/guide/units.md
//!
//! # Labels: what a quantity is
//!
//! A quantity is a number with a label.  The label, its *kind*, exists only
//! for the compiler: `Force<f64>` is eight bytes.
//!
//! Products and quotients work out their dimension by themselves, but not
//! their name: kg·m²/s² can be an energy or a torque, and only you know
//! which.  [`of`](Quantity::of) gives the name, and the compiler checks that
//! the dimension is right:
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
//! [`unnamed`](Quantity::unnamed) takes the name off where such a sum is
//! meant.  The type of an unnamed product, in the signature of a function, is
//! written with [`Times`], [`Per`], [`Pow`] and [`Sqrt`]:
//! `Per<Force, Length>`.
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
//! Units multiply and divide among themselves, and the result belongs in
//! parentheses: `90.0 * (KILOMETER / HOUR)`.  Without them `90.0 * KILOMETER`
//! comes first and is a quantity already, and a quantity takes no further
//! unit.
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
//! of CODATA 2022: `1.0 * SPEED_OF_LIGHT` is a velocity, and a particle has
//! its mass in MeV/c².  Those that are measured and not defined (Newton's
//! constant, the mass of the electron) say so in their documentation and in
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
//! place + place does not compile.  Each has its own units:
//!
//! | | a place, [`Temperature`] | a distance, [`TemperatureDifference`] |
//! |---|---|---|
//! | kelvin | [`KELVIN`](unit::KELVIN) | [`KELVINS`](unit::KELVINS) |
//! | Celsius | [`CELSIUS`](unit::CELSIUS) | [`CELSIUS_DEGREES`](unit::CELSIUS_DEGREES) |
//! | Fahrenheit | [`FAHRENHEIT`](unit::FAHRENHEIT) | [`FAHRENHEIT_DEGREES`](unit::FAHRENHEIT_DEGREES) |
//! | Rankine | [`RANKINE`](unit::RANKINE) | [`FAHRENHEIT_DEGREES`](unit::FAHRENHEIT_DEGREES), as large |
//!
//! [`AbsolutePressure`] and [`Pressure`] are the same pair for pressures.
//!
//! ```
//! use symplex::quantities::{unit::*, *};
//!
//! let (cold, hot) = (20.0 * CELSIUS, 212.0 * FAHRENHEIT);
//! let rise: TemperatureDifference<f64> = hot - cold;
//! assert_eq!(format!("{rise:.6}"), "80.000000 K");
//! let warmer = cold + 10.0 * KELVINS; // place + distance = place
//! assert_eq!(format!("{:.6}", warmer.in_unit(CELSIUS)), "30.000000");
//! ```
//!
//! **A place enters no product, no power and no root, and has no minus.**
//! A formula with a temperature in it means one of two things, and only its
//! author knows which:
//!
//! * A distance: water is heated *by* 20 °C.  Write `20.0 * CELSIUS_DEGREES`,
//!   or subtract two temperatures.
//! * The height above absolute zero, as in the gas law, Boltzmann's factor
//!   and radiation.  Write [`t.absolute()`](Quantity::absolute), the kelvin
//!   above zero.  For an [`AbsolutePressure`] it is the pressure above the
//!   vacuum.
//!
//! ```
//! use symplex::quantities::{unit::*, *};
//!
//! // m·c·ΔT: water heated by 20 °C, and from one temperature to another.
//! let (m, c) = (1.0 * KILOGRAM, 4186.0 * (JOULE / (KILOGRAM * CELSIUS)));
//! let heat = Energy::of(m * c * (20.0 * CELSIUS_DEGREES));
//! assert_eq!(format!("{:.2}", heat.in_unit(KILOJOULE)), "83.72");
//! let (cold, hot) = (20.0 * CELSIUS, 100.0 * CELSIUS);
//! let heat = Energy::of(m * c * (hot - cold));
//! assert_eq!(format!("{:.2}", heat.in_unit(KILOJOULE)), "334.88");
//!
//! // n·R·T: the pressure of a mole in 24 litres at 20 °C.
//! let (n, v) = (1.0 * MOLE, 24.0 * LITER);
//! let p = Pressure::of(n * (1.0 * MOLAR_GAS_CONSTANT) * cold.absolute() / v);
//! assert_eq!(format!("{:.4}", p.in_unit(BAR)), "1.0156");
//!
//! // k·T: the thermal energy at 20 °C.
//! let kt = Energy::of(1.0 * BOLTZMANN * cold.absolute());
//! assert_eq!(format!("{:.3}", kt.in_unit(ELECTRONVOLT)), "0.025");
//!
//! // Carnot: 1 − T_c/T_h.
//! let best = 1.0 - cold.absolute() / hot.absolute();
//! assert_eq!(format!("{:.1}", best.in_unit(PERCENT)), "21.4");
//!
//! // Stefan and Boltzmann: σ·T⁴.
//! let sigma = 5.670374419e-8 * (WATT / (SQUARE_METER * KELVIN.pow::<4>()));
//! let glow = HeatFlux::of(sigma * hot.absolute().pow::<4>());
//! assert_eq!(format!("{glow:.0}"), "1099 W/m²");
//!
//! // The mean of temperatures, which have no sum: the first of them, plus
//! // the mean distance from it.
//! let day = [12.0 * CELSIUS, 18.0 * CELSIUS, 15.0 * CELSIUS];
//! let above: TemperatureDifference<f64> = day.iter().map(|&t| t - day[0]).sum();
//! let mean = day[0] + above / 3.0;
//! assert_eq!(format!("{:.1}", mean.in_unit(CELSIUS)), "15.0");
//! ```
//!
//! With `20.0 * CELSIUS` the first line would have been 1227 kJ, from
//! absolute zero to 20 °C.  It does not compile:
//!
//! ```compile_fail,E0277
//! use symplex::quantities::{unit::*, *};
//!
//! let c = 4186.0 * (JOULE / (KILOGRAM * CELSIUS));
//! let heat = 1.0 * KILOGRAM * c * (20.0 * CELSIUS);
//! // error: a temperature on a scale: use `.absolute()` for kelvin above
//! // zero, or `CELSIUS_DEGREES` for a difference
//! ```
//!
//! In a product of *units* a degree is always a distance: `WATT /
//! (SQUARE_METER * CELSIUS)` is a W/(m²·K).
//!
//! `absolute` gives a [`ThermodynamicTemperature`], an ordinary kind that
//! multiplies and divides.  It cannot be read in °C, where 20 °C would come
//! out as 293.15.  [`Temperature::above_zero`](Quantity::above_zero) is the
//! way back to the scale, also for the result of a formula:
//!
//! ```
//! use symplex::quantities::{unit::*, *};
//!
//! let (p, v) = (1.0 * ATMOSPHERE, 25.0 * LITER);
//! let t = Temperature::above_zero(p * v / (1.0 * MOLE * (1.0 * MOLAR_GAS_CONSTANT)));
//! assert_eq!(format!("{:.1}", t.in_unit(CELSIUS)), "31.5");
//!
//! // A pressure has one zero in every unit: an absolute one is read in bar.
//! let tyre = AbsolutePressure::above_zero(1.0 * ATMOSPHERE) + 2.2 * BAR;
//! assert_eq!(format!("{:.2}", tyre.in_unit(BAR)), "3.21");
//! ```
//!
//! In a formula the `T` of a gas law is a symbol of that kind:
//!
//! ```
//! use symplex::prelude::*;
//! use symplex::quantities::{unit::*, *};
//!
//! let ctx = Context::new();
//! quantities!(ctx; p: Pressure, v: Volume, n: Amount, t: ThermodynamicTemperature);
//! let gas = &n * &(ctx.int(1) * MOLAR_GAS_CONSTANT) * &t / &v;
//! let found = t.solve(&p.equation(&gas))?[0]
//!     .subs(&p, &(ctx.int(1) * ATMOSPHERE))
//!     .subs(&v, &(ctx.int(25) * LITER))
//!     .subs(&n, &(ctx.int(1) * MOLE));
//! assert_eq!(Temperature::above_zero(found).show(CELSIUS, 3)?, "31.5 °C");
//! # Ok::<(), SymplexError>(())
//! ```
//!
//! [`Point`] makes scales of one's own: heights above the sea, dates.
//!
//! # Twins: hertz and radians per second
//!
//! One turn per second is 1 Hz and 2π rad/s, and both are 1/s.  So an
//! unnamed 1/s can be a [`Frequency`], an [`AngularVelocity`], or the
//! [`Activity`] of a radioactive source.  The compiler cannot tell which, and
//! `of` does not compile here.  You say what was counted, with
//! [`cycles`](Quantity::cycles), [`radians`](Quantity::radians) or
//! [`decays`](Quantity::decays):
//!
//! ```
//! use symplex::quantities::{unit::*, *};
//!
//! let (v, r) = (10.0 * METER / (1.0 * SECOND), 2.0 * METER);
//! let w = AngularVelocity::radians(v / r);
//! assert_eq!(w.to_string(), "5 rad/s");
//! let f = Frequency::cycles(50.0 / (1.0 * SECOND));
//! assert_eq!(f.to_angular_velocity().in_unit(RPM), 3000.0);
//! ```
//!
//! **The compiler cannot see everything here.**  An angle is a number, and a
//! product forgets whether turns or radians were counted.  These lines
//! compile and are wrong by 2π:
//!
//! | wrong | | right | |
//! |---|---|---|---|
//! | `Frequency::cycles(3000.0 * (REVOLUTION / MINUTE))` | 314 Hz | `(3000.0 * RPM).to_frequency()` | 50 Hz |
//! | `(f * t).sin()` | 0.247 | `(f.to_angular_velocity() * t).sin()` | 1 |
//! | `Power::of(f * torque)` | 50 W | `Power::of(f.to_angular_velocity() * torque)` | 314 W |
//! | `Velocity::of(f * radius)` | 50 m/s | `Velocity::of(f.to_angular_velocity() * radius)` | 314 m/s |
//!
//! with `f = 50.0 * HERTZ`, `t = 5.0 * MILLISECOND`, a torque of 1 N·m and a
//! radius of 1 m.  A [`REVOLUTION`](unit::REVOLUTION) is the angle 2π, not the
//! number 1.  A frequency in a product is not refused, because `λ * f` is
//! right.
//!
//! [`AbsorbedDose`] and [`DoseEquivalent`], gray and sievert, are twins as
//! well.  [`choose`](Quantity::choose) names an unnamed product as either,
//! `AbsorbedDose::choose(energy / mass)`, and works for every kind.
//!
//! # Exact or fast
//!
//! The second parameter says how the number is kept.  `Force<f64>` is fast,
//! and has what is expected of a number: `+=`, `<`, `sum()`, `min`, `Default`,
//! serde, [`Duration`](std::time::Duration).  `Force`, short for
//! `Force<Ex>`, is a formula: exact numbers, symbols, derivatives, integrals,
//! equations.  The rules are the same.
//!
//! [`quantities!`](crate::quantities!) declares symbols, each with its kind.
//! It returns with an error if a name already stands for another dimension,
//! so it is used in a function that returns a `Result`.  A formula is not
//! `Copy`: `&m * &v` leaves `m` and `v` for the next line.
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
//! let speeds = v.solve(&kinetic.equation(&potential))?;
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
//! with [`scaled`](Quantity::scaled).  Every formula with a π needs it:
//!
//! ```
//! use symplex::prelude::*;
//! use symplex::quantities::*;
//!
//! let ctx = Context::new();
//! quantities!(ctx; l: Length, g: Acceleration);
//! // 2π·√(l/g), the period of a pendulum
//! let period = Time::of((&l / &g).sqrt().scaled(&(2 * ctx.pi())));
//! assert_eq!(period.kind_name(), Some("Time"));
//! # Ok::<(), SymplexError>(())
//! ```
//!
//! What [`Ex`](crate::prelude::Ex) can do with a formula, a quantity can do
//! under the same name, and the result has the right dimension:
//! [`diff`](Quantity::diff), [`integrate`](Quantity::integrate),
//! [`try_integrate_definite`](Quantity::try_integrate_definite),
//! [`try_limit`](Quantity::try_limit), [`try_series`](Quantity::try_series),
//! [`subs`](Quantity::subs), [`simplify`](Quantity::simplify).  Every other way
//! to write a formula goes through one method, [`rewrite`](Quantity::rewrite),
//! and [`eval_f64`](Quantity::eval_f64) makes a fast quantity of the finished
//! one:
//!
//! ```
//! use symplex::prelude::*;
//! use symplex::quantities::{unit::*, *};
//!
//! let ctx = Context::new();
//! quantities!(ctx; a: Acceleration, t: Time, v0: Velocity);
//! let v = Velocity::of(&v0 + &a * &t);
//! let way = Length::of(v.integrate(&t)).rewrite(|e| e.expand());
//! assert!(Velocity::of(way.diff(&t)).equals(&v).is_true());
//! let way = way
//!     .subs(&a, &(ctx.int(2) * (METER / SECOND.pow::<2>())))
//!     .subs(&v0, &Velocity::zero(&ctx))
//!     .subs(&t, &(ctx.int(3) * SECOND));
//! assert_eq!(way.eval_f64()?, 9.0 * METER);
//! # Ok::<(), SymplexError>(())
//! ```
//!
//! A constant of nature is a number, `ctx.int(1) * SPEED_OF_LIGHT`, or a name
//! with that value, [`SPEED_OF_LIGHT.constant(&ctx)`](Unit::constant): `m*c^2
//! [J]` and not `89875517873681764*m [J]`.
//!
//! Whether one formula is less than another can be unknown, so `<` is for
//! fast quantities.  For exact ones [`lt`](Quantity::lt) gives the condition
//! as a formula, and [`is_less_than`](Quantity::is_less_than) a
//! [`Truth`](crate::Truth): true, false or unknown.
//!
//! # Formulas as in a book
//!
//! [`dim!`](crate::dim!) writes the ordinary operators in the notation of
//! mathematics:
//!
//! ```
//! use symplex::prelude::*;
//! use symplex::quantities::{unit::*, *};
//!
//! let ctx = Context::new();
//! quantities!(ctx; m: Mass, v: Velocity, g: Acceleration, h: Length);
//! let e = dim!(ctx, Energy: 1/2 * m * v^2 + 9.81/10 * m * g * h);
//! let pi = Ratio::from_si(ctx.pi()); // no name is reserved
//! let period = dim!(ctx, Time: 2 * pi * sqrt(h / g));
//!
//! let (m, v) = (2.0 * KILOGRAM, 3.0 * (METER / SECOND));
//! assert_eq!(dim!(Energy: 1/2 * m * v^2), 9.0 * JOULE); // without a context: `f64`
//! # Ok::<(), SymplexError>(())
//! ```
//!
//! It is worth most for exact formulas: `1/2` is a half there.  In Rust `1 /
//! 2` is 0, and `1 / 2 * &m` compiles.  A name is one word, and a unit or a
//! constant of nature is bound first: `let c = ctx.int(1) * SPEED_OF_LIGHT;`.
//!
//! # Several at once: functions, equations, motion
//!
//! [`compile`] turns formulas into one fast function that takes and returns
//! quantities.  An equation is written with [`equation`](Quantity::equation);
//! both sides must be of one kind.  The unknown solves it:
//!
//! | | |
//! |---|---|
//! | [`v.solve(&eq)?`](Quantity::solve) | formulas, a `Vec<Velocity>` |
//! | [`u.root_near(&eq, 0.7 * VOLT)?`](Quantity::root_near) | a number near a guess |
//! | [`solve_system(&[eq1, eq2], (&a, &rope))?.unique()?`](solve_system) | an `Acceleration` and a `Force` |
//! | [`x.solve_ode(&eq, &t, &[Initial::value(&t0, &x0)])?`](Quantity::solve_ode) | a motion, for `x = Length::function(&ctx, "x", &t)?` |
//!
//! Say `[Positive]` for masses and stiffnesses: without it a spring moves in
//! `exp(±t*sqrt(-k/m))`, which is right and has no cosine.  The constants `C1`,
//! `C2` of a general solution have no declared dimension.
//!
//! # Vectors and matrices
//!
//! [`Vector3`] has three components of one kind, in both storages:
//!
//! ```
//! use symplex::quantities::{unit::*, *};
//!
//! let (arm, load) = ([3.0, 4.0, 0.0] * METER, [0.0, -2.0, 0.0] * KILONEWTON);
//! let torque = Vector3::<Torque<f64>>::of(arm.cross(&load));
//! assert_eq!(torque.to_string(), "(0, 0, -6000) N·m");
//! assert_eq!(Energy::of(load.dot(&arm)), -8.0 * KILOJOULE);
//! ```
//!
//! `a * b` does not compile for two vectors: they have two products,
//! [`dot`](Vector3::dot) and [`cross`](Vector3::cross).  There are no vectors
//! of other lengths, and a vector does not know its frame.
//!
//! A [`QuantityMatrix`] has a dimension for each row and each column, so that a
//! stiffness matrix can have N/m, N and N·m in it, and a Jacobian metres beside
//! pure numbers.  It is made of exact quantities and checked when the program
//! runs; an entry with a wrong unit is an error that names its place.  A vector
//! goes in with `entries` and comes out with `try_into`: `let l:
//! Vector3<AngularMomentum> = inertia.try_apply(&w.entries())?.try_into()?`.
//!
//! # Functions for other programs
//!
//! A formula can be written as a function in C or Rust; the kinds say what
//! crosses its border:
//!
//! ```
//! use symplex::codegen::{CodegenOptions, UnitAnnotation};
//! use symplex::prelude::*;
//! use symplex::quantities::{unit::*, *};
//!
//! let ctx = Context::new();
//! quantities!(ctx; m: Mass, a: Acceleration);
//! let force = Force::of(&m * &a);
//!
//! let c = force.to_c_fn("force", (&m, &a))?;
//! assert!(c.contains("double force(double m /* kg */, double a /* m/s^2 */) /* N */ {"));
//!
//! let chip = CodegenOptions::embedded_f32().with_units(UnitAnnotation::Uom);
//! let rust = force.to_rust_fn_with_options("force", (&m, &a), &chip)?;
//! assert!(rust.contains("m: ::uom::si::f32::Mass"));
//! # Ok::<(), SymplexError>(())
//! ```
//!
//! | [`UnitAnnotation`](crate::codegen::UnitAnnotation) | an argument | for |
//! |---|---|---|
//! | `Comments` | `double m /* kg */`, `m: f64 /* kg */` | C, and Rust without a dependency |
//! | `Symplex` | `m: ::symplex::quantities::Mass<f64>` | programs that have symplex when they run |
//! | `Uom` | `m: ::uom::si::f32::Mass` | firmware: `f32`, `no_std`, the crates `uom` and `libm` |
//!
//! The numbers that cross are in coherent SI units.  Several formulas in one
//! function, and km/h or °C instead of SI units: [`QuantityFn`] and
//! [`QuantityFn::with_unit`].  In a build script: `CodeGen::add_quantity_fn` of
//! `symplex-build`.
//!
//! In `f32` the constants of a formula are multiplied beforehand, in `f64`, and
//! one that an `f32` cannot hold (`h²/8` = 5.5e-68) is an error that names it.
//! An intermediate result that depends on the arguments is not checked, and may
//! still become ∞ or 0 when the program runs.
//!
//! # Text
//!
//! | written as | gives |
//! |---|---|
//! | `{}` | `22.857142857142858 kg/m²`; a formula `a*m [N]` |
//! | `{:.2}` | `22.86 kg/m²` |
//! | `{:#}` | `kg/m^2`, ASCII only |
//! | [`to_latex`](Quantity::to_latex) | `5\,\mathrm{kg}/\mathrm{m}^{2}` |
//! | [`show(unit, digits)`](Quantity::show) | in the unit wanted, with so many digits: `3.11 mi` |
//!
//! # Units that arrive as text
//!
//! `parse` reads a quantity from a text.  The kind that is asked for is
//! checked, and an error says what was found and what was expected:
//!
//! ```
//! use symplex::quantities::{unit::*, *};
//!
//! let speed: Velocity<f64> = "90 km/h".parse()?;
//! assert_eq!(speed.in_unit(METER / SECOND), 25.0);
//! let height: Length<f64> = "5 ft 6 in".parse()?;
//! assert_eq!(height.to_string(), "1.6764 m");
//!
//! let e = "9.81 m/s^2".parse::<Velocity<f64>>().unwrap_err();
//! assert!(e.to_string().ends_with("is an Acceleration (m/s²), expected a Velocity (m/s)"));
//!
//! // A unit that the user chooses, for a quantity of the types.
//! let chosen: Unit<kind::Length> = "cm".parse()?;
//! assert_eq!(height.show(chosen, 4)?, "167.6 cm");
//! # Ok::<(), symplex::prelude::SymplexError>(())
//! ```
//!
//! If the kind is not known either, the text becomes an [`AnyQuantity`], and a
//! unit alone an [`AnyUnit`]: values of different kinds in one list, an entry in
//! a form.  They follow the rules of the types, and break them with an error at
//! run time.  That is why they have no operators: `a.try_mul(&b)?` is the
//! product, and `a.try_scaled(&1.5)?` the multiple.  Where they want a unit, a
//! text will do.
//!
//! ```
//! use symplex::quantities::*;
//!
//! let (mass, g): (AnyQuantity, AnyQuantity) = ("80 kg".parse()?, "9.81 m/s^2".parse()?);
//! let weight = mass.try_mul(&g)?;
//! assert_eq!(weight.kind_name(), Some("Force"));
//! assert_eq!(weight.show("lbf", 4)?, "176.4 lbf");
//! assert!(mass.try_add(&g).is_err());
//!
//! // From there into the types, checked once.
//! let weight: Force<f64> = weight.try_into()?;
//! assert_eq!(format!("{weight:.1}"), "784.8 N");
//!
//! // A menu of units for what is shown.
//! let speed: AnyQuantity = "90 km/h".parse()?;
//! let names = UnitNames::standard();
//! let menu: Vec<String> = names.of_dimension(speed.dimension()).map(|u| u.to_string()).collect();
//! assert_eq!(menu, ["m/s", "kn", "c"]);
//! # Ok::<(), symplex::prelude::SymplexError>(())
//! ```
//!
//! **Exact** quantities are read in a context, with `parse_in`: `"9.81 m/s^2"` is
//! then 981/100, and nothing is rounded.  Mind the short names: `AnyQuantity` is
//! the fast one, because what arrives at run time is nearly always a number, but
//! `Velocity` is the exact one, so `parse` needs `Velocity<f64>`.
//!
//! ```
//! use symplex::prelude::*;
//! use symplex::quantities::*;
//!
//! let ctx = Context::new();
//! let g = Acceleration::parse_in(&ctx, "9.81 m/s^2")?;
//! assert_eq!(*g.si(), ctx.rational(981, 100));
//! let any: AnyQuantity<Ex> = AnyQuantity::parse_in(&ctx, "1/3 h")?;
//! assert_eq!(any.in_unit("min")?, ctx.int(20));
//! # Ok::<(), SymplexError>(())
//! ```
//!
//! This section and the next two, the layer for run time, are **experimental**,
//! also after version 1.0: names are added, and a text that is read today may be
//! refused later because it turned out to have two meanings.
//!
//! ## What is read
//!
//! Whatever this module writes, as `{}` and as `{:#}`, is read back as the
//! same unit.  The symbol of a kind of one's own is known where that kind is
//! asked for; for an [`AnyQuantity`] it is a name to add with [`UnitNames`].
//! Beyond that:
//!
//! | | |
//! |---|---|
//! | a number | `9.81`, `.5`, `1e-3`, `6.02·10^23`, `6.02 x 10²³`, `10^-9`, `1/2`; a minus is `-` or `−` |
//! | a product | `N·m`, `N*m`, `N m`, `N.m` |
//! | a power | `s^2`, `s²`, `s**2`, `s^-1`, `s⁻¹`; `m^(1/2)`, `m^0.5`, `√m`; also `m2`, `m3`, `s-1` |
//! | a quotient | `m/s`, `1/s`, `m per s`, `kg/(m·s)`; **`a/b/c` is `a/(b·c)`** |
//! | refused | **`a/b c` and `a/b·c`**: write `a/(b·c)` or `a·c/b` |
//! | SI prefixes | on the units that take them: `hPa`, `mAh`, `kpc`, `µs` or `us`; no `kmin`, no `mft` |
//! | long names | `metre`, `meters`, `kilowatt hours`, `nautical miles`, `light-years` |
//! | several numbers | `5 ft 6 in`, `1 h 30 min`, `2 lb 3 oz`, `12° 30' 15"`: named units of one kind in falling size; a minus in front belongs to the whole |
//! | without a unit | a pure number, and never a quantity that has a unit |
//!
//! **A comma is refused**, with both readings in the message: `1,234` is 1.234 in
//! Berlin and 1234 in Boston.  So are a number in groups (`1 234 m`), infinity,
//! NaN, and a value beyond the range of `f64`.
//!
//! ## Names with two meanings
//!
//! Capital and small letters count: `mHz` is not `MHz`.  A name that people use
//! for different units is refused, and the message lists the choices with their
//! sizes: `ton`, `mil`, `cal`, `kcal`, `gal`, `gr`, `fl oz`, `pint`, `cup`,
//! `degrees`, `'` and `"`, `G`, `M` (mol/L), `kt`, `mb`, and bits and bytes.  The
//! program can say once what they are, with [`UnitNames`]:
//!
//! ```
//! use symplex::quantities::{unit::*, *};
//!
//! assert!("3 ton".parse::<Mass<f64>>().is_err());
//! let names = UnitNames::standard().with("ton", SHORT_TON).with("'", FOOT).with("\"", INCH);
//! assert_eq!(names.quantity("3 ton")?.to_string(), "2721.55422 kg");
//! assert_eq!(names.quantity("5'6\"")?.to_string(), "1.6764 m");
//! # Ok::<(), symplex::prelude::SymplexError>(())
//! ```
//!
//! A symbol with one meaning in the SI, or that this module writes itself, has
//! that meaning:
//!
//! | | is | and not |
//! |---|---|---|
//! | `C`, `F` | coulomb, farad | °C, °F |
//! | `mK` | millikelvin, also in `W/mK` | m·K |
//! | `nm` | nanometre | the nautical mile, `nmi` |
//! | `lb`, `pound`, `oz` | masses | the force, `lbf`; the volume, `floz_US` |
//! | `hp` | 745.7 W | the metric horsepower, `PS` |
//! | `a`, `year` | 365.25 days | an are; a calendar year |
//! | `b` | barn | bit |
//! | `e`, `c`, `R`, `u` | the constants | |
//! | `Gs`, `hbar`, `PS` | gauss, ħ, a horsepower | gigasecond, hectobar, petasiemens |
//!
//! ## Degrees, and turns per minute
//!
//! **The kind that is asked for decides what a degree is**: `"20 °C"` is
//! 293.15 K as a [`Temperature`] and 20 K as a [`TemperatureDifference`].  As an
//! [`AnyQuantity`] it is a place on the scale, which has no sum with another
//! one and enters no product; `"300 K"` can still become either.  In a compound
//! unit, `W/(m²·°C)`, a degree is a distance.  `CELSIUS_DEGREES` alone is
//! written `°C` too: read back without a kind, it is the scale.
//!
//! **1450 min⁻¹ on the name plate of a motor counts turns.**  Read as a
//! [`Frequency`] it is 24.2 Hz; as an [`AngularVelocity`] it is refused, because
//! radians would be meant and the result too small by 2π.  `1450 rpm`, `1450
//! rev/min` and `152 rad/s` say what they count.
//!
//! # Files and tables
//!
//! With serde a fast quantity is read from a settings file as a person writes
//! it, or as a map with a value and any unit of its kind:
//!
//! ```
//! use serde::Deserialize;
//! use symplex::quantities::{unit::*, *};
//!
//! #[derive(Deserialize)]
//! struct Settings {
//!     timeout: Time<f64>,
//!     speed: Velocity<f64>,
//!     inside: Temperature<f64>,
//!     limits: Vec<AnyQuantity>,
//! }
//!
//! let file = r#"{
//!     "timeout": "5 min",
//!     "speed": {"value": 90, "unit": "km/h"},
//!     "inside": "20 °C",
//!     "limits": ["16 A", "230 V"]
//! }"#;
//! let settings: Settings = serde_json::from_str(file)?;
//! assert_eq!(settings.timeout, 300.0 * SECOND);
//! assert_eq!(settings.speed.to_string(), "25 m/s");
//! assert_eq!(settings.inside, 20.0 * CELSIUS);
//! assert_eq!(settings.limits[1].kind_name(), Some("Voltage"));
//! # Ok::<(), serde_json::Error>(())
//! ```
//!
//! In TOML the first lines are `timeout = "5 min"` and `speed = { value = 90,
//! unit = "km/h" }`.  A number alone, `"timeout": 5`, is an error: five what?
//! Only a kind without a unit, a [`Ratio`], is read from a number.
//!
//! A quantity is written in SI units, `{"value":300.0,"unit":"s"}`, or as the
//! text `"300 s"` with `#[serde(with = "symplex::quantities::as_text")]`
//! ([`as_text`](mod@as_text)).  **NaN and the infinities are not written** into a
//! text format, that is an error: JSON has no word for them.  Where a value can
//! be missing, use an `Option<Length<f64>>`.  The file has the unit and not the
//! kind: an [`AnyQuantity`] that was a temperature comes back as kelvin.
//!
//! A [`Column`] holds numbers in the unit in which they were measured, and
//! takes that unit from its header: `distance [km]`, `distance (km)` or
//! `distance / km`.  A [`Table`] is made of rows of text, from the CSV reader
//! of your choice, and gives such columns by title:
//!
//! ```
//! use symplex::quantities::{unit::*, *};
//!
//! let file = "runner,distance [km],time [min]\nAda,10,42.5\nBen,5,20\n";
//! let table = Table::from_rows(file.lines().map(|line| line.split(',')))?;
//! let distance = table.column::<kind::Length>("distance")?;
//! let time = table.column::<kind::Time>("time")?;
//! assert_eq!(distance.iter().sum::<Length<f64>>(), 15.0 * KILOMETER);
//!
//! // Each row is a pair of typed quantities; the result becomes a column.
//! const KMH: Unit<kind::Velocity> = KILOMETER.per(HOUR).named();
//! let speeds = distance.iter().zip(time.iter()).map(|(s, t)| Velocity::of(s / t));
//! let speed = Column::from_quantities("speed", KMH, speeds);
//! assert_eq!(speed.header(), "speed [km/h]");
//! assert_eq!(format!("{:.1?}", speed.values()), "[14.1, 15.0]");
//!
//! // A column whose kind only the header tells.
//! assert_eq!(table.quantities("time")?[1].show("h", 3)?, "0.333 h");
//! # Ok::<(), symplex::prelude::SymplexError>(())
//! ```
//!
//! A cell that is empty or no number is an error with its row, not 0.  What a
//! "ton" is in this file, [`with_names`](Table::with_names) says.
//!
//! # Lines and plots
//!
//! [`fit_line`] puts a straight line through two columns, and its slope has the
//! unit that it must have: a length over a time is a velocity.
//! [`sample`](Quantity::sample) makes two columns of a formula, and [`plot_svg`]
//! draws columns with the units on the axes, measured and computed ones
//! together:
//!
//! ```
//! use symplex::quantities::{unit::*, *};
//!
//! let x = Column::<kind::Length>::parse("extension [mm]", ["0", "10", "20", "30"])?;
//! let f = Column::<kind::Force>::parse("force [N]", ["0.1", "2.1", "3.9", "6.1"])?;
//! let fit = fit_line(&x, &f)?;
//! let k = Stiffness::of(fit.slope());
//! assert_eq!(format!("{:.0} ± {:.0}", k, Stiffness::of(fit.slope_error())), "198 N/m ± 5 N/m");
//!
//! let svg = plot_svg(&x, &[&f, &fit.fitted(&x)])?; // `extension [mm]`, `force [N]`
//! # assert!(svg.contains("extension [mm]"));
//! # Ok::<(), symplex::prelude::SymplexError>(())
//! ```
//!
//! Temperatures may stand on both axes.  Over a temperature a line has no
//! [`intercept`](LineFit::intercept), because each scale has its zero at another
//! place: ask for `fit.at(0.0 * CELSIUS)`.  [`plot_text`] draws in a terminal,
//! [`plot_tikz`] for LaTeX.
//!
//! # Checking formulas
//!
//! A formula that comes as text, from a paper or a file, is checked by the
//! dimensions its symbols were declared with.  [`check_formulas`] takes a whole
//! list and answers for each:
//!
//! ```
//! use symplex::prelude::*;
//! use symplex::quantities::*;
//!
//! let ctx = Context::new();
//! quantities!(ctx; m: Mass, v: Velocity, g: Acceleration, h: Length, E: Energy);
//! let formulas = ["E = m*g*h + ½·m·v²", "E = m*g*h + v^2/2", "v = sqrt(2*g*h)"];
//! let answers = check_formulas(&ctx, &formulas);
//! assert!(answers[0].is_ok() && answers[2].is_ok());
//! let e = answers[1].as_ref().unwrap_err().to_string();
//! assert!(e.contains(
//!     "the term 1/2*v^2 is a quantity in m²/s², the term g*h*m is an energy (J)"
//! ));
//! # Ok::<(), SymplexError>(())
//! ```
//!
//! | | |
//! |---|---|
//! | [`dimension_of`] | the dimension of an expression, or the two terms that do not fit |
//! | [`check_equation`], [`check_formulas`] | have both sides one dimension? |
//! | [`Quantity::try_from_ex`] | an expression as a quantity, if it is one |
//! | [`find_exponents`] | `F = m*v^a*r^b`: a is 2, b is −1 |
//! | [`dimensionless_groups`] | what a pendulum depends on: `g*T^2/l` |
//! | [`Context::declare_dimension`](crate::prelude::Context::declare_dimension) | the dimension of a name that is known only at run time, or of a function `x(t)` |
//!
//! A symbol without a dimension is an error, never a pure number: that is
//! declared too, as a [`Ratio`].  A name with a dimension is that symbol in a
//! text, for [`check_formulas`] and [`ctx.parse`](crate::prelude::Context::parse)
//! alike: the `E` above is the energy.  Undeclared, `E` and `e` are Euler's
//! number, `I` and `i` the imaginary unit; so declare first and read then.
//!
//! **From a formula to a number**, when names, values and units are all data:
//!
//! ```
//! use symplex::prelude::*;
//! use symplex::quantities::*;
//!
//! let given = [("R", "10 Ω"), ("i", "2 A")];
//! let ctx = Context::new();
//! let mut values = Vec::new();
//! for (name, text) in given {
//!     let q: AnyQuantity = text.parse()?;
//!     let symbol = ctx.declare_dimension(name, q.dimension())?;
//!     values.push((symbol, ctx.from_f64(*q.si())?));
//! }
//! let mut power = ctx.parse("R*i^2")?;
//! let dimension = dimension_of(&power)?;
//! for (symbol, value) in &values {
//!     power = power.subs(symbol, value);
//! }
//! let power = AnyQuantity::from_si(power.eval_f64()?, dimension);
//! assert_eq!(power.show("mW", 3)?, "40000 mW");
//! # Ok::<(), SymplexError>(())
//! ```
//!
//! **Three doors lead from an expression to a quantity.**  `x * METER` is for an
//! `x` that is a number: it counts metres, and nothing is checked.
//! `Length::try_from_ex(&x)` is for an `x` that is a length already, because
//! its symbols are: a parsed formula, the result of a solver, anything that
//! went through [`si`](Quantity::si).  [`Length::from_si(x)`](Quantity::from_si)
//! is for an `x` that is a length already and whose symbols do not say so: it
//! is taken on trust.  Prefer `try_from_ex`, which checks.
//!
//! ```
//! use symplex::prelude::*;
//! use symplex::quantities::{unit::*, *};
//!
//! let ctx = Context::new();
//! quantities!(ctx; v: Velocity, g: Acceleration);
//! let height = Length::try_from_ex(&ctx.parse("v^2/(2*g)")?)?;
//! let height = height.subs(&v, &(ctx.int(10) * (METER / SECOND)));
//! assert_eq!(height.subs(&g, &(ctx.int(1) * STANDARD_GRAVITY)).show(METER, 3)?, "5.1 m");
//! assert!(Length::try_from_ex(&ctx.parse("v/(2*g)")?).is_err());
//! # Ok::<(), SymplexError>(())
//! ```
//!
//! What agrees in its dimension can still be wrong: a factor 2, a sign, an
//! energy for a torque, radians for turns.  And terms that cancel when an
//! expression is built are gone before the check: in `x + t - t` there is no
//! `t` any more.
//!
//! **Known limits.**  [`check_formulas`] reads formulas as they are printed,
//! `A = πr²` or `ω = 2πf`, and `ctx.parse` does not: to compute one, write
//! `pi*r^2`.  A cube root is `V^(1/3)`; `³√V` is not read.
//!
//! # What the compiler says first
//!
//! * `expected Quantity<Velocity, f64>, found Quantity<_, f64>`: a product has
//!   no name yet, and a parameter or a field wants one.  Write
//!   `Velocity::of(…)`.
//! * `write the units in parentheses`: not `40.0 * NEWTON * METER` but `40.0 *
//!   (NEWTON * METER)`, not `90.0 * KILOMETER / HOUR` but `90.0 * (KILOMETER /
//!   HOUR)`; a constant as a factor is `1.0 * STANDARD_GRAVITY`.
//! * ``expected `&Quantity<Frequency>`, found `&Quantity<_>` `` at
//!   `f.equation(&(1 / &t))`: a 1/s has no name yet, and the compiler must
//!   not choose one.  Write `Frequency::cycles(1 / &t)`, or
//!   `AngularVelocity::radians(phi.diff(&t))`.
//! * `5 * METER`: a fast quantity is made from a float, `5.0 * METER`, an exact
//!   one from the context, `ctx.int(5) * METER`.
//! * `length > 0.0` and `a / b > 0.5`, `expected Quantity<_, f64>, found
//!   floating-point number`: compare with a quantity, `length >
//!   Length::ZERO`, or with the number, `(a / b).number() > 0.5`.
//!
//! A pure number and a number without a unit do add, `1.0 - (-t /
//! tau).exp()`, and the sum is a [`Ratio`].  An angle is no pure number there:
//! `0.5 * RADIAN`.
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
//! * **Radians count as a pure number.**  Planck's constant times an angular
//!   velocity, `h * w`, passes as an energy and is too large by 2π: right are
//!   `ħ * w` and `h * f`.  Hertz and radians per second are kept apart in
//!   sums, in `of` and in `in_unit`, not in products: see the table under
//!   "Twins".
//! * **In one context a name is one quantity.**  A `T` declared as a time
//!   cannot become a temperature, nor an energy `E` a torque: that is an
//!   error.  Use two names ([`Quantity::symbol`]).  A dimension alone
//!   ([`Context::declare_dimension`](crate::prelude::Context::declare_dimension))
//!   says nothing about the kind and goes with each of them.
//! * **A logarithm takes a ratio**: write `(m0 / m1).ln()`; the difference of
//!   two logarithms of masses does not compile, although it is the same.
//!   ([`dimension_of`] does accept `ln(m0) - ln(m1)`.)
//! * **A bare expression is not checked by `*`**, only by
//!   [`Quantity::try_from_ex`].  A quantity times a bare expression or times
//!   another storage does not compile.
//! * **Powers of a dimension count in half steps.**  Manning's coefficient, in
//!   s/m^(1/3), has no kind and cannot be declared.
//! * **Exact quantities, columns and tables have no serde.**  The formula of an
//!   exact quantity is saved with `q.si().to_json()`, which keeps the
//!   dimensions of its symbols.
//! * **Logarithmic units** (dB, pH), **uncertainties** (10 ± 0.1 mm),
//!   Gaussian and natural **unit systems**, and base dimensions of one's own
//!   (money, bits) are not here.  Money or bits can be declared as kinds with
//!   the dimension of a number: their sums are checked, their products are
//!   not.
//! * There is no `f32` storage: with two float types `5.0 * METER` would no
//!   longer say which one it is.

mod any;
mod check;
mod code;
mod columns;
mod compiled;
mod declare;
mod dim;
mod equations;
mod exact;
mod fast;
mod fit;
mod formula;
mod kinds;
// Public, because the compiler shortens only names that a user can reach:
// `Dim<P1, P1, N2, …>` in its messages would be seven paths otherwise.  Not
// named `num`: `use symplex::quantities::*` would hide the crate `num`.
#[doc(hidden)]
pub mod exponent;
mod matrix;
mod parse;
mod plot;
mod quantity;
mod refused;
mod storage;
mod tables;
mod text;
mod tuple;
mod units;
mod vector;

pub use self::any::{AnyQuantity, AnyUnit};
pub use self::code::QuantityFn;
pub use self::columns::{Column, Table};
pub use self::compiled::{Compiled, compile};
pub use self::dim::Dim;
pub use self::equations::{Initial, Solution, solve_system};
pub use self::fast::as_text;
pub use self::fit::{LineFit, fit_line};
pub use self::kinds::{Point, QuantityKind, class};
pub use self::matrix::QuantityMatrix;
pub use self::parse::UnitNames;
pub use self::plot::{plot_svg, plot_text, plot_tikz};
pub use self::quantity::{Per, Pow, Quantity, Sqrt, Times};
pub use self::storage::Storage;
pub use self::tables::names::*;
pub use self::tables::{kind, unit};
pub use self::tuple::Quantities;
pub use self::units::Unit;
pub use self::vector::Vector3;
pub use crate::base::dimension::DimValue;
#[doc(inline)]
pub use crate::{quantities, quantity};

// Checking formulas.
pub use self::check::{
    Exponents, check_equation, check_formulas, dimension_of, dimensionless_groups, find_exponents,
};

/// What the macros and the tests of the library name.  Not public: it
/// changes without notice.
#[doc(hidden)]
pub mod __private {
    pub use super::dim::Dimension;
    pub use super::kinds::DimOf;
    pub use super::tables::{KINDS, KindInfo, UNITS, UnitInfo};
    pub use super::units::{MAX_PARTS, Part, untyped};
    /// What `dim!` expands to.
    pub mod formula {
        pub use super::super::formula::*;
    }
    /// The storage of a quantity that names none.
    pub type Exact = crate::api::expr::Ex;
}
