//! Tests of session 20, 0.62.0, lane U0: the silent holes of the units module.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.61.0, release build, and the module `symplex::units`; moved
//! to `symplex::quantities` in 0.65.  What must *not* compile is in
//! `tests/ui_quantities`: `dim_*.rs`, `exact_times_bare_expression.rs`,
//! `product_with_wrong_name.rs`.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-12 * want.abs(),
        "{what}: {got} instead of {want}"
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Item 1: dim! never loses the dimension
// ═══════════════════════════════════════════════════════════════════════════

/// `sqrt` gave a `Dimensionless` whatever its argument: `dim!(ctx, Length:
/// sqrt(area))` did not compile and `dim!(ctx, Dimensionless: sqrt(area))`
/// did.  Oracle: pint 0.26.2, `(4*ureg.m**2)**0.5` = `2.0 meter`, and by hand.
#[test]
fn square_root_halves_the_dimension() {
    let ctx = Context::new();
    let area = ctx.int(4) * SQUARE_METER;
    let side = dim!(ctx, Length: sqrt(area));
    assert_eq!(side.rewrite(|e| e.eval()).to_string(), "2 [m]");
    let side = dim!(ctx, Length: area ^ (1 / 2));
    assert_eq!(side.rewrite(|e| e.eval()).to_string(), "2 [m]");
    let per_side = dim!(ctx, Ratio: area ^ (-1 / 2) * sqrt(area));
    assert_eq!(per_side.rewrite(|e| e.eval()).to_string(), "1");
    // Negative exponents: √(1/s²) is 1/s.
    let k = Stiffness::from_si(ctx.int(18));
    let m = ctx.int(2) * KILOGRAM;
    let omega = AngularVelocity::radians(dim!(ctx, Per<Ratio, Time>: sqrt(k / m)));
    assert_eq!(omega.rewrite(|e| e.eval()).to_string(), "3 [rad/s]");
}

/// A pendulum's period could not be written at all: `sqrt(l/g)` was a pure
/// number.  Oracle: pint, `2*math.pi*(1*ureg.m/(9.81*ureg.m/ureg.s**2))**0.5`
/// = 2.0060666807106475 s.
#[test]
fn pendulum_period_is_a_time() {
    let ctx = Context::new();
    let l = ctx.int(1) * METER;
    let g = Acceleration::from_si(ctx.rational(981, 100));
    let pi = Ratio::from_si(ctx.pi());
    let period = dim!(ctx, Time: 2 * pi * sqrt(l / g));
    close(
        period.si().eval_f64().unwrap(),
        2.0060666807106475,
        "period",
    );
}

/// `x^(p/2)` with p > 1 was a pure number too.  Oracle: exact arithmetic,
/// (4 m²)^(3/2) = 8 m³.  A dimension counts in half steps since 0.65: a third
/// root is refused (`tests/ui_quantities/dim_third_root_of_a_volume.rs`); the
/// dimension of the formula has it, (27 m³)^(1/3).
#[test]
fn other_literal_fractions_are_tracked() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let a = ctx.int(4) * SQUARE_METER;
    let volume = dim!(ctx, Volume: a ^ (3 / 2));
    assert_eq!(volume.rewrite(|e| e.eval()).to_string(), "8 [m³]");
    // A fraction that is an integer.
    let same = dim!(ctx, Area: a ^ (4 / 4));
    assert_eq!(same.rewrite(|e| e.eval()).to_string(), "4 [m²]");
    quantities!(ctx; v: Volume);
    let edge = Length::try_from_ex(&v.si().pow(&ctx.rational(1, 3)))?;
    let edge = edge.subs(&v, &(ctx.int(27) * CUBIC_METER));
    assert_eq!(edge.rewrite(|e| e.eval()).to_string(), "3 [m]");
    Ok(())
}

/// Beyond the exponent 8 the dimension was dropped: `length^9` compiled as a
/// pure number and `length^9 / length^7` not as an `Area`.  Oracle: exact
/// arithmetic.  The types go to the twelfth power since 0.65
/// (`tests/ui_quantities/power_too_high.rs`), the dimension of a formula to
/// the 63rd.
#[test]
fn integer_powers_are_tracked_at_every_size_and_sign() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let l = ctx.int(3) * METER;
    let r = ctx.int(3) * METER;
    let eval = |q: String, want: &str| assert_eq!(q, want);
    let area = dim!(ctx, Area: l ^ 9 / r ^ 7);
    eval(area.rewrite(|e| e.eval()).to_string(), "9 [m²]");
    let one = dim!(ctx, Ratio: l ^ 12 * r ^ (-12));
    eval(one.rewrite(|e| e.eval()).to_string(), "1");
    let x = Length::symbol(&ctx, "x")?;
    eval(dim!(ctx, Length: x ^ -11 * x ^ 12).to_string(), "x [m]");
    assert_eq!(dimension_of(&x.si().powi(63))?.to_string(), "m⁶³");
    // The root of the third power of an area is a volume.
    let a = ctx.int(4) * SQUARE_METER;
    let volume = dim!(ctx, Volume: (a ^ 3) ^ (1 / 2));
    eval(volume.rewrite(|e| e.eval()).to_string(), "8 [m³]");
    // Small powers are what they were.
    let t = Time::symbol(&ctx, "t")?;
    eval(
        dim!(ctx, Acceleration: x / t ^ 2).to_string(),
        &((x.si() / &t.si().powi(2)).to_string() + " [m/s²]"),
    );
    eval(dim!(ctx, Ratio: x ^ 0).to_string(), "1");
    let zero = Length::zero(&ctx);
    eval(dim!(ctx, Ratio: zero ^ 0).to_string(), "1");
    Ok(())
}

/// `abs(length)` was a pure number.  Oracle: |−3 m| = 3 m.
#[test]
fn abs_keeps_the_dimension() {
    let ctx = Context::new();
    let l = ctx.int(-3) * METER;
    assert_eq!(
        dim!(ctx, Length: abs(l)).rewrite(|e| e.eval()).to_string(),
        "3 [m]"
    );
}

/// The functions of a pure number keep their values; `asinh`, `acosh` and
/// `atanh` were not accepted at all.  Oracle: Python's `math`, at 1/2 (and 2
/// for `acosh`).
#[test]
fn functions_of_a_ratio_have_their_values() {
    let ctx = Context::new();
    let a = ctx.int(1) * METER;
    let b = ctx.int(2) * METER;
    let v = |d: Ratio| d.si().eval_f64().unwrap();
    macro_rules! check {
        ($($f:ident, $want:expr;)*) => { $(
            close(v(Ratio::of(dim!(ctx, Ratio: a / b).$f().unnamed())), $want, stringify!($f));
        )* };
    }
    check! {
        sin, 0.479425538604203;
        cos, 0.8775825618903728;
        tan, 0.5463024898437905;
        asin, std::f64::consts::FRAC_PI_6;
        acos, std::f64::consts::FRAC_PI_3;
        atan, 0.4636476090008061;
        sinh, 0.5210953054937474;
        cosh, 1.1276259652063807;
        tanh, 0.46211715726000973;
        asinh, 0.48121182505960347;
        atanh, 0.5493061443340549;
        exp, 1.6487212707001282;
        ln, -std::f64::consts::LN_2;
    }
    close(
        v(dim!(ctx, Ratio: acosh(b / a))),
        1.3169578969248166,
        "acosh",
    );
    // An angle is a pure number.
    let theta = Angle::from_si(ctx.pi());
    assert_eq!(v(dim!(ctx, Ratio: cos(theta))), -1.0);
}

/// An exponent that is not a literal: pure numbers on both sides, as before.
/// (`2^length` and `length^n` compiled too:
/// `tests/ui_quantities/dim_length_as_an_exponent.rs`,
/// `dim_symbolic_power_of_a_length.rs`.)
#[test]
fn symbolic_power_of_pure_numbers() {
    let ctx = Context::new();
    let t = ctx.int(6) * SECOND;
    let half_life = ctx.int(2) * SECOND;
    let left = dim!(ctx, Ratio: (1 / 2) ^ (t / half_life));
    assert_eq!(left.rewrite(|e| e.eval()).to_string(), "1/8");
}

/// A quantity without a name could not be a variable of `dim!`, so `k_B`
/// could not: the thermal energy k_B·T at 300 K.  Oracle: 1.380649e-23 · 300
/// = 4.141947e-21 J, by hand.  A temperature enters a product by the word
/// `absolute` since 0.65.
#[test]
fn a_quantity_without_a_name_is_a_variable() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let k = BOLTZMANN.constant(&ctx).unnamed();
    let warm = (ctx.int(300) * KELVIN).absolute();
    let e = dim!(ctx, Energy: k * warm);
    close(*e.eval_f64()?.si(), 4.141947e-21, "k_B T");
    Ok(())
}

// ═══════════════════════════════════════════════════════════════════════════
// Item 2: no reserved names
// ═══════════════════════════════════════════════════════════════════════════

/// `pi`, `Pi`, `PI` and `E` were constants whatever the caller had bound to
/// them: a voltage `E` over a resistance was e/R, and did not compile as a
/// `Current`; a pure number named `E` of value 17/7 counted as 2.718….
#[test]
#[allow(non_snake_case)]
fn an_identifier_is_the_variable() {
    let ctx = Context::new();
    let E = ctx.int(12) * VOLT;
    let r = ctx.int(4) * OHM;
    assert_eq!(
        dim!(ctx, Current: E / r).rewrite(|e| e.eval()).to_string(),
        "3 [A]"
    );
    let E = Ratio::from_si(ctx.rational(17, 7));
    assert_eq!(dim!(ctx, Ratio: E).to_string(), "17/7");
    // The Greek letter for a parallax, a product or a pressure.
    let (pi, Pi, PI) = (
        ctx.int(2) * RADIAN,
        ctx.int(3) * PASCAL,
        ctx.int(5) * SQUARE_METER,
    );
    assert_eq!(
        dim!(ctx, Force: pi * Pi * PI)
            .rewrite(|e| e.eval())
            .to_string(),
        "30 [N]"
    );
    // The constant is a pure number with a name of the caller's choice.
    let pi = Ratio::from_si(ctx.pi());
    let r = ctx.int(5) * METER;
    assert_eq!(
        dim!(ctx, Area: pi * r ^ 2)
            .rewrite(|e| e.eval())
            .to_string(),
        "25*pi [m²]"
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Item 3: every named type is an output
// ═══════════════════════════════════════════════════════════════════════════

/// `Torque`, `Frequency` and `Angle` could not be the output of `dim!`
/// ("expression does not produce `Torque`").  A 1/s is no frequency until a
/// word says so, since 0.65 (`tests/ui_quantities/dim_one_over_a_time.rs`).
#[test]
fn torque_frequency_and_angle_are_outputs() {
    let ctx = Context::new();
    let f = ctx.int(10) * NEWTON;
    let r = ctx.int(3) * METER;
    let t = ctx.int(4) * SECOND;
    assert_eq!(
        dim!(ctx, Torque: f * r).rewrite(|e| e.eval()).to_string(),
        "30 [N·m]"
    );
    let rate = Frequency::cycles(1 / &t);
    assert_eq!(rate.rewrite(|e| e.eval()).to_string(), "1/4 [Hz]");
    let arc = ctx.int(6) * METER;
    assert_eq!(
        dim!(ctx, Angle: arc / r).rewrite(|e| e.eval()).to_string(),
        "2 [rad]"
    );
}

/// The factor 2π between the two readings of 1/s: a
/// period of 4 s is 1/4 Hz and π/2 rad/s, by `2π/t` and by conversion.
#[test]
fn angular_velocity_from_a_period() {
    let ctx = Context::new();
    let t = ctx.int(4) * SECOND;
    let pi = Ratio::from_si(ctx.pi());
    let w = AngularVelocity::radians(2 * &pi / &t);
    let converted = Frequency::cycles(1 / &t).to_angular_velocity();
    assert_eq!(w.si().equals(converted.si()), Some(true));
    close(
        w.si().eval_f64().unwrap(),
        std::f64::consts::FRAC_PI_2,
        "2π/t",
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Item 4: the table of typed derivatives and integrals
// ═══════════════════════════════════════════════════════════════════════════

/// d(Momentum)/d(Length) was typed `Stiffness` (kg/s²); it is a `Damping`
/// (kg/s).  `symplex::units` had a table of 24 derivatives and 17 integrals;
/// now every pair has one, and its type follows from the two.  Here the pairs
/// of the old tables: the name of the result is accepted by the compiler, and
/// the dimension of the formula is that of the name.  Oracle for the one wrong
/// entry: pint, `(ureg.kg*ureg.m/ureg.s/ureg.m).dimensionality` =
/// `[mass]/[time]`.
#[test]
fn every_entry_of_the_calculus_table_has_its_dimension() -> Result<(), SymplexError> {
    let mut entries = 0;
    macro_rules! derivatives {
        ($($q:ident, $v:ident => $out:ident :: $word:ident;)*) => { $({
            let ctx = Context::new();
            let v = $v::symbol(&ctx, "v")?;
            let slope = $out::symbol(&ctx, "slope")?;
            let q = $q::try_from_ex(&(slope.si() * v.si()))?;
            let d: $out = $out::$word(q.diff(&v));
            assert_eq!(d.si(), slope.si(), concat!(stringify!($q), " by ", stringify!($v)));
            entries += 1;
        })* };
    }
    macro_rules! integrals {
        ($($q:ident, $v:ident => $out:ident :: $word:ident;)*) => { $({
            let ctx = Context::new();
            let v = $v::symbol(&ctx, "v")?;
            let q = $q::symbol(&ctx, "q")?;
            let i: $out = $out::$word(q.integrate(&v));
            assert_eq!(i.si(), &(q.si() * v.si()));
            assert_eq!(dimension_of(i.si())?, $out::dimension(), concat!(stringify!($q), " by ", stringify!($v)));
            entries += 1;
        })* };
    }
    derivatives! {
        Length, Time => Velocity::of;
        Velocity, Time => Acceleration::of;
        Angle, Time => AngularVelocity::radians;
        AngularVelocity, Time => AngularAcceleration::radians;
        Energy, Time => Power::of;
        Momentum, Time => Force::of;
        AngularMomentum, Time => Torque::of;
        Charge, Time => Current::of;
        MagneticFlux, Time => Voltage::of;
        Energy, Length => Force::of;
        Energy, Angle => Torque::of;
        Momentum, Length => Damping::of;
        Force, Length => Stiffness::of;
        Energy, Velocity => Momentum::of;
        Energy, AngularVelocity => AngularMomentum::of;
        Power, Current => Voltage::of;
        Power, Voltage => Current::of;
        Length, Angle => Length::of;
        Velocity, Angle => Velocity::of;
        Acceleration, Angle => Acceleration::of;
        Force, Angle => Force::of;
        Torque, Angle => Torque::of;
        AngularMomentum, Angle => AngularMomentum::of;
        MomentOfInertia, Angle => MomentOfInertia::of;
    }
    integrals! {
        Velocity, Time => Length::of;
        Acceleration, Time => Velocity::of;
        AngularVelocity, Time => Angle::of;
        AngularAcceleration, Time => AngularVelocity::radians;
        Power, Time => Energy::of;
        Force, Time => Momentum::of;
        Torque, Time => AngularMomentum::of;
        Current, Time => Charge::of;
        Voltage, Time => MagneticFlux::of;
        Force, Length => Energy::of;
        Stiffness, Length => Force::of;
        Momentum, Velocity => Energy::of;
        AngularMomentum, AngularVelocity => Energy::of;
        Torque, Angle => Energy::of;
        Length, Angle => Length::of;
        Force, Angle => Force::of;
        AngularMomentum, Angle => AngularMomentum::of;
    }
    assert_eq!(entries, 24 + 17);

    let ctx = Context::new();
    let l = Length::symbol(&ctx, "x")?;
    let p = Momentum::from_si(3 * l.si());
    let c: Damping = Damping::of(p.diff(&l));
    assert_eq!(c.to_string(), "3 [kg/s]");
    Ok(())
}

/// `diff_wrt` and `integrate_wrt` passed a converted variable on as it was,
/// so a derivative by a time of τ minutes stayed `Derivative(τ^2, 60*τ)`.  Oracle: x = τ² m with
/// t = 60τ s, dx/dt = 2τ/60; ∫ τ d(60τ) = 30τ².
#[test]
fn typed_calculus_accepts_a_converted_variable() {
    let ctx = Context::new();
    let tau = ctx.symbol("tau");
    let t = &tau * MINUTE;
    let x = Length::from_si(tau.powi(2));
    let v: Velocity = Velocity::of(x.diff(&t));
    assert_eq!(v.si().equals(&(&tau / 30)), Some(true), "{v}");
    let v = Velocity::from_si(tau.clone());
    let x: Length = Length::of(v.integrate(&t));
    assert_eq!(x.si().equals(&(30 * &tau.powi(2))), Some(true), "{x}");
}

// ═══════════════════════════════════════════════════════════════════════════
// Item 5: an unknown constant is refused
// ═══════════════════════════════════════════════════════════════════════════

/// `m·c²` with only `m` declared was a `Mass`: a constant without an entry
/// counted as a pure number, and `Mass::checked_from_ex` took the energy.  The
/// constants of nature carry their dimension since 0.64; one of the caller's
/// own has none until it is declared.
#[test]
fn a_constant_without_a_dimension_is_refused() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let m = ctx.declare_dimension("m", Mass::dimension())?;
    let c = SPEED_OF_LIGHT.constant(&ctx);
    let e = &m * &c.si().powi(2);
    assert!(Mass::try_from_ex(&e).is_err());
    assert_eq!(dimension_of(&e)?, Energy::dimension());
    assert!(Energy::try_from_ex(&e).is_ok());

    // A constant of the caller's own that is a pure number says so.
    let alpha = ctx.physical_constant("alpha", ctx.rational(1, 137));
    let e = &m * &alpha;
    let err = dimension_of(&e).unwrap_err().to_string();
    assert!(err.contains("`alpha`"), "{err}");
    ctx.declare_dimension("alpha", Ratio::dimension())?;
    assert_eq!(dimension_of(&e)?, Mass::dimension());
    Ok(())
}

/// The mathematical constants are pure numbers and need no entry.
#[test]
fn mathematical_constants_are_pure_numbers() {
    let ctx = Context::new();
    for text in [
        "pi",
        "E",
        "I",
        "EulerGamma",
        "Catalan",
        "GoldenRatio",
        "oo",
        "2*pi*E",
    ] {
        let e = ctx.parse(text).unwrap();
        assert!(e.free_symbols().is_empty(), "{text} is a constant");
        assert_eq!(dimension_of(&e).unwrap(), Ratio::dimension(), "{text}");
    }
}

/// The eight constants that `physical_constants_dimmap` had: the dimension
/// found from the name is that of the unit it was made with.
#[test]
fn the_dimension_of_a_constant_is_that_of_its_unit() -> Result<(), SymplexError> {
    let ctx = Context::new();
    macro_rules! check {
        ($($unit:ident)*) => { $(
            let q = $unit.constant(&ctx);
            assert_eq!(dimension_of(q.si())?, $unit.dimension(), "{q}");
        )* };
    }
    check!(
        SPEED_OF_LIGHT STANDARD_GRAVITY ELEMENTARY_CHARGE PLANCK REDUCED_PLANCK BOLTZMANN AVOGADRO
        GRAVITATIONAL_CONSTANT
    );
    Ok(())
}

// ═══════════════════════════════════════════════════════════════════════════
// Item 6: a factor is a pure number by its type
// ═══════════════════════════════════════════════════════════════════════════

/// `10 N` times the raw expression of `3 m` was `30 N`
/// (`tests/ui_quantities/exact_times_bare_expression.rs`).  With the types it is
/// 30 J, and a factor that is a pure number says so.
#[test]
fn a_product_has_the_dimension_of_both_factors() {
    let ctx = Context::new();
    let f = ctx.int(10) * NEWTON;
    let d = ctx.int(3) * METER;
    assert_eq!(
        dim!(ctx, Energy: f * d).rewrite(|e| e.eval()).to_string(),
        "30 [J]"
    );
    let k = Ratio::from_si(ctx.rational(1, 4));
    assert_eq!(
        dim!(ctx, Force: k * f).rewrite(|e| e.eval()).to_string(),
        "5/2 [N]"
    );
    let q = k.clone().unnamed() * f.clone().unnamed();
    assert_eq!(Force::of(q).rewrite(|e| e.eval()).to_string(), "5/2 [N]");
}
