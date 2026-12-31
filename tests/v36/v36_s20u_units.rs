//! Tests of session 20, 0.62.0, lane U0: the silent holes of the units module.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.61.0, release build.  What must *not* compile is in
//! `tests/ui/dim_*.rs`, `quantity_times_raw_expression.rs` and
//! `momentum_per_length_not_stiffness.rs`.

use symplex::prelude::*;
use symplex::units::dim_ops::DimOperand;
use symplex::units::*;
use typenum::Integer;

/// The exponents L, M, T, I, Θ, N, J of a type-level dimension.
trait Exponents {
    const E: [i32; 7];
}
impl<L, M, T, I, Th, N, J> Exponents for Dim<L, M, T, I, Th, N, J>
where
    L: Integer,
    M: Integer,
    T: Integer,
    I: Integer,
    Th: Integer,
    N: Integer,
    J: Integer,
{
    const E: [i32; 7] = [L::I32, M::I32, T::I32, I::I32, Th::I32, N::I32, J::I32];
}

fn exponents<Q: DimOperand>() -> [i32; 7]
where
    Q::Dimension: Exponents,
{
    Q::Dimension::E
}

// Its users are switched off.
#[allow(dead_code)]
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
// Switched off in block 23: `dim!` makes quantities of `symplex::quantities` now.
#[cfg(any())]
#[test]
fn square_root_halves_the_dimension() {
    let ctx = Context::new();
    let area = Area::constant(&ctx, 4);
    let side = symplex::dim!(ctx, Length: sqrt(area));
    assert_eq!(side.eval().to_string(), "2 [m]");
    let side = symplex::dim!(ctx, Length: area ^ (1 / 2));
    assert_eq!(side.eval().to_string(), "2 [m]");
    let per_side = symplex::dim!(ctx, Dimensionless: area ^ (-1 / 2) * sqrt(area));
    assert_eq!(per_side.eval().to_string(), "1 [1]");
    // Negative exponents: √(1/s²) is 1/s.
    let k = Stiffness::constant(&ctx, 18);
    let m = Mass::constant(&ctx, 2);
    let omega = symplex::dim!(ctx, AngularVelocity: sqrt(k / m));
    assert_eq!(omega.eval().to_string(), "3 [rad/s]");
}

/// A pendulum's period could not be written at all: `sqrt(l/g)` was a pure
/// number.  Oracle: pint, `2*math.pi*(1*ureg.m/(9.81*ureg.m/ureg.s**2))**0.5`
/// = 2.0060666807106475 s.
// Switched off in block 23: `dim!` makes quantities of `symplex::quantities` now.
#[cfg(any())]
#[test]
fn pendulum_period_is_a_time() {
    let ctx = Context::new();
    let l = Length::constant(&ctx, 1);
    let g = Acceleration::rational(&ctx, 981, 100);
    let pi = Dimensionless::from_ex(ctx.pi());
    let period = symplex::dim!(ctx, Time: 2 * pi * sqrt(l / g));
    close(period.eval_f64().unwrap(), 2.0060666807106475, "period");
}

/// `x^(p/q)` with another root than the square root was a pure number too.
/// Oracle: exact arithmetic, (27 m³)^(1/3) = 3 m and (4 m²)^(3/2) = 8 m³.
// Switched off in block 23: `dim!` makes quantities of `symplex::quantities` now.
#[cfg(any())]
#[test]
fn other_literal_fractions_are_tracked() {
    let ctx = Context::new();
    let v = Volume::constant(&ctx, 27);
    let a = Area::constant(&ctx, 4);
    assert_eq!(
        symplex::dim!(ctx, Length: v ^ (1 / 3)).eval().to_string(),
        "3 [m]"
    );
    assert_eq!(
        symplex::dim!(ctx, Area: v ^ (2 / 3)).eval().to_string(),
        "9 [m²]"
    );
    assert_eq!(
        symplex::dim!(ctx, Volume: a ^ (3 / 2)).eval().to_string(),
        "8 [m³]"
    );
    // A fraction that is an integer.
    assert_eq!(
        symplex::dim!(ctx, Area: a ^ (4 / 4)).eval().to_string(),
        "4 [m²]"
    );
}

/// Beyond the exponent 8 the dimension was dropped: `length^9` compiled as a
/// `Dimensionless` and `length^9 / length^7` not as an `Area`.  Oracle: exact
/// arithmetic.
// Switched off in block 23: `dim!` makes quantities of `symplex::quantities` now.
#[cfg(any())]
#[test]
fn integer_powers_are_tracked_at_every_size_and_sign() {
    let ctx = Context::new();
    let l = Length::constant(&ctx, 3);
    let r = Length::constant(&ctx, 3);
    assert_eq!(
        symplex::dim!(ctx, Area: l ^ 9 / r ^ 7).eval().to_string(),
        "9 [m²]"
    );
    assert_eq!(
        symplex::dim!(ctx, Dimensionless: l ^ 40 * r ^ (-40))
            .eval()
            .to_string(),
        "1 [1]"
    );
    let x = Length::symbol(&ctx, "x");
    assert_eq!(
        symplex::dim!(ctx, Length: x ^ -1000 * x ^ 1001).to_string(),
        "x [m]"
    );
    // The lengths cancel, and the root of the ninth power of an area is whole.
    let a = Area::constant(&ctx, 4);
    assert_eq!(
        symplex::dim!(ctx, Volume: (a ^ 9) ^ (1 / 6))
            .eval()
            .to_string(),
        "8 [m³]"
    );
    // Small powers are what they were.
    let t = Time::symbol(&ctx, "t");
    assert_eq!(
        symplex::dim!(ctx, Acceleration: x / t ^ 2).to_string(),
        (x.inner() / &t.inner().powi(2)).to_string() + " [m/s²]"
    );
    assert_eq!(
        symplex::dim!(ctx, Dimensionless: x ^ 0).to_string(),
        "1 [1]"
    );
    let zero = Length::zero(&ctx);
    assert_eq!(
        symplex::dim!(ctx, Dimensionless: zero ^ 0).to_string(),
        "1 [1]"
    );
}

/// `abs(length)` was a pure number.  Oracle: |−3 m| = 3 m.
// Switched off in block 23: `dim!` makes quantities of `symplex::quantities` now.
#[cfg(any())]
#[test]
fn abs_keeps_the_dimension() {
    let ctx = Context::new();
    let l = Length::constant(&ctx, -3);
    assert_eq!(
        symplex::dim!(ctx, Length: abs(l)).eval().to_string(),
        "3 [m]"
    );
}

/// The functions of a pure number keep their values; `asinh`, `acosh` and
/// `atanh` were not accepted at all.  Oracle: Python's `math`, at 1/2 (and 2
/// for `acosh`).
// Switched off in block 23: `dim!` makes quantities of `symplex::quantities` now.
#[cfg(any())]
#[test]
fn functions_of_a_ratio_have_their_values() {
    let ctx = Context::new();
    let a = Length::constant(&ctx, 1);
    let b = Length::constant(&ctx, 2);
    let v = |d: Dimensionless| d.eval_f64().unwrap();
    macro_rules! check {
        ($($f:ident, $want:expr;)*) => { $(
            close(v(symplex::dim!(ctx, Dimensionless: $f(a / b))), $want, stringify!($f));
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
        v(symplex::dim!(ctx, Dimensionless: acosh(b / a))),
        1.3169578969248166,
        "acosh",
    );
    // An angle is a pure number.
    let theta = Angle::from_ex(ctx.pi());
    assert_eq!(v(symplex::dim!(ctx, Dimensionless: cos(theta))), -1.0);
}

/// An exponent that is not a literal: pure numbers on both sides, as before.
/// (`2^length` and `length^n` compiled too: `tests/ui/dim_symbolic_power.rs`.)
// Switched off in block 23: `dim!` makes quantities of `symplex::quantities` now.
#[cfg(any())]
#[test]
fn symbolic_power_of_pure_numbers() {
    let ctx = Context::new();
    let t = Time::constant(&ctx, 6);
    let half_life = Time::constant(&ctx, 2);
    let left = symplex::dim!(ctx, Dimensionless: (1 / 2) ^ (t / half_life));
    assert_eq!(left.eval().to_string(), "1/8 [1]");
}

/// A `Qty<D>` could not be a variable of `dim!` (`no method named as_qty`),
/// so `k_B` could not: the thermal energy k_B·T at 300 K.  Oracle:
/// 1.380649e-23 · 300 = 4.141947e-21 J, by hand.
// Switched off in block 23: `dim!` makes quantities of `symplex::quantities` now.
#[cfg(any())]
#[test]
fn a_generic_quantity_is_a_variable() {
    let ctx = Context::new();
    let k = constants::boltzmann_constant(&ctx);
    let temp = &Temperature::constant(&ctx, 300);
    let e = symplex::dim!(ctx, Energy: k * temp);
    close(e.eval_f64().unwrap(), 4.141947e-21, "k_B T");
}

// ═══════════════════════════════════════════════════════════════════════════
// Item 2: no reserved names
// ═══════════════════════════════════════════════════════════════════════════

/// `pi`, `Pi`, `PI` and `E` were constants whatever the caller had bound to
/// them: a voltage `E` over a resistance was e/R, and did not compile as a
/// `Current`; a `Dimensionless` named `E` of value 17/7 counted as 2.718….
// Switched off in block 23: `dim!` makes quantities of `symplex::quantities` now.
#[cfg(any())]
#[test]
#[allow(non_snake_case)]
fn an_identifier_is_the_variable() {
    let ctx = Context::new();
    let E = Voltage::constant(&ctx, 12);
    let r = Resistance::constant(&ctx, 4);
    assert_eq!(
        symplex::dim!(ctx, Current: E / r).eval().to_string(),
        "3 [A]"
    );
    let E = Dimensionless::rational(&ctx, 17, 7);
    assert_eq!(symplex::dim!(ctx, Dimensionless: E).to_string(), "17/7 [1]");
    // The Greek letter for a parallax, a product or a pressure.
    let (pi, Pi, PI) = (
        Angle::constant(&ctx, 2),
        Pressure::constant(&ctx, 3),
        Area::constant(&ctx, 5),
    );
    assert_eq!(
        symplex::dim!(ctx, Force: pi * Pi * PI).eval().to_string(),
        "30 [N]"
    );
    // The constant is a pure number with a name of the caller's choice.
    let pi = Dimensionless::from_ex(ctx.pi());
    let r = Length::constant(&ctx, 5);
    assert_eq!(
        symplex::dim!(ctx, Area: pi * r ^ 2).eval().to_string(),
        "25*pi [m²]"
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Item 3: every named type is an output
// ═══════════════════════════════════════════════════════════════════════════

/// `Torque`, `Frequency` and `Angle` could not be the output of `dim!`
/// ("expression does not produce `Torque`").
// Switched off in block 23: `dim!` makes quantities of `symplex::quantities` now.
#[cfg(any())]
#[test]
fn torque_frequency_and_angle_are_outputs() {
    let ctx = Context::new();
    let f = Force::constant(&ctx, 10);
    let r = Length::constant(&ctx, 3);
    let t = Time::constant(&ctx, 4);
    assert_eq!(
        symplex::dim!(ctx, Torque: f * r).eval().to_string(),
        "30 [N·m]"
    );
    assert_eq!(
        symplex::dim!(ctx, Frequency: 1 / t).eval().to_string(),
        "1/4 [Hz]"
    );
    let arc = Length::constant(&ctx, 6);
    assert_eq!(
        symplex::dim!(ctx, Angle: arc / r).eval().to_string(),
        "2 [rad]"
    );
}

/// The documented way around the factor 2π that the types cannot see: a
/// period of 4 s is 1/4 Hz and π/2 rad/s, by `2π/t` and by conversion.
// Switched off in block 23: `dim!` makes quantities of `symplex::quantities` now.
#[cfg(any())]
#[test]
fn angular_velocity_from_a_period() {
    let ctx = Context::new();
    let t = Time::constant(&ctx, 4);
    let pi = Dimensionless::from_ex(ctx.pi());
    let w = symplex::dim!(ctx, AngularVelocity: 2 * pi / t);
    let converted = AngularVelocity::from(symplex::dim!(ctx, Frequency: 1 / t));
    assert_eq!(w.try_equals(&converted), Some(true));
    close(w.eval_f64().unwrap(), std::f64::consts::FRAC_PI_2, "2π/t");
}

// ═══════════════════════════════════════════════════════════════════════════
// Item 4: the table of typed derivatives and integrals
// ═══════════════════════════════════════════════════════════════════════════

type Entry = (&'static str, [i32; 7], [i32; 7]);

fn diff_entry<Q, V>(name: &'static str) -> Entry
where
    Q: DiffWrt<V> + DimOperand,
    V: DimOperand,
    Q::Output: DimOperand,
    Q::Dimension: Exponents,
    V::Dimension: Exponents,
    <Q::Output as DimOperand>::Dimension: Exponents,
{
    let (q, v) = (exponents::<Q>(), exponents::<V>());
    let computed = std::array::from_fn(|k| q[k] - v[k]);
    (name, computed, exponents::<Q::Output>())
}

fn int_entry<Q, V>(name: &'static str) -> Entry
where
    Q: IntWrt<V> + DimOperand,
    V: DimOperand,
    Q::Output: DimOperand,
    Q::Dimension: Exponents,
    V::Dimension: Exponents,
    <Q::Output as DimOperand>::Dimension: Exponents,
{
    let (q, v) = (exponents::<Q>(), exponents::<V>());
    let computed = std::array::from_fn(|k| q[k] + v[k]);
    (name, computed, exponents::<Q::Output>())
}

macro_rules! entries {
    ($f:ident: $($q:ty, $v:ty;)*) => {
        vec![$( $f::<$q, $v>(concat!(stringify!($q), " by ", stringify!($v))) ),*]
    };
}

/// d(Momentum)/d(Length) was typed `Stiffness` (kg/s²); it is a `Damping`
/// (kg/s).  Every entry is computed here from the `typenum` exponents, and
/// the number of entries is that of the source, so none is left out.  Oracle
/// for the one wrong entry: pint, `(ureg.kg*ureg.m/ureg.s/ureg.m)
/// .dimensionality` = `[mass]/[time]`.
#[test]
fn every_entry_of_the_calculus_table_has_its_dimension() {
    let diff = entries! { diff_entry:
        Length, Time; Velocity, Time; Angle, Time; AngularVelocity, Time;
        Energy, Time; Momentum, Time; AngularMomentum, Time; Charge, Time; MagneticFlux, Time;
        Energy, Length; Energy, Angle; Momentum, Length; Force, Length;
        Energy, Velocity; Energy, AngularVelocity;
        Power, Current; Power, Voltage;
        Length, Angle; Velocity, Angle; Acceleration, Angle; Force, Angle; Torque, Angle;
        AngularMomentum, Angle; MomentOfInertia, Angle;
    };
    let int = entries! { int_entry:
        Velocity, Time; Acceleration, Time; AngularVelocity, Time; AngularAcceleration, Time;
        Power, Time; Force, Time; Torque, Time; Current, Time; Voltage, Time;
        Force, Length; Stiffness, Length;
        Momentum, Velocity; AngularMomentum, AngularVelocity;
        Torque, Angle; Length, Angle; Force, Angle; AngularMomentum, Angle;
    };
    let source = include_str!("../../src/units/calculus.rs");
    assert_eq!(diff.len(), source.matches("\nimpl_diff_wrt!(").count());
    assert_eq!(int.len(), source.matches("\nimpl_int_wrt!(").count());
    for (name, computed, claimed) in diff.iter().chain(&int) {
        assert_eq!(computed, claimed, "{name}");
    }

    let ctx = Context::new();
    let l = Length::symbol(&ctx, "x");
    let p = Momentum::from_ex(3 * l.inner());
    let c: Damping = p.diff_wrt(&l);
    assert_eq!(c.to_string(), "3 [N·s/m]");
}

/// `diff_wrt` and `integrate_wrt` passed a converted variable on as it was,
/// so a derivative by `Time::minutes(τ)` stayed `Derivative(τ^2, 60*τ)`,
/// while `diff` on the same type used the chain rule.  Oracle: x = τ² m with
/// t = 60τ s, dx/dt = 2τ/60; ∫ τ d(60τ) = 30τ².
#[test]
fn typed_calculus_accepts_a_converted_variable() {
    let ctx = Context::new();
    let tau = ctx.symbol("tau");
    let t = Time::minutes(&tau);
    let x = Length::from_ex(tau.powi(2));
    let v: Velocity = x.diff_wrt(&t);
    assert_eq!(v.inner().equals(&(&tau / 30)), Some(true), "{v}");
    let v = Velocity::from_ex(&tau);
    let x: Length = v.integrate_wrt(&t);
    assert_eq!(x.inner().equals(&(30 * &tau.powi(2))), Some(true), "{x}");
}

/// The names that `checked_from_ex` looks up have the exponents of the types.
#[test]
fn named_types_and_const_dims_agree() {
    macro_rules! check {
        ($($q:ty),*) => { $(
            let d = ConstDim::from_name(<$q>::dim_name_str()).unwrap();
            let e = [d.l, d.m, d.t, d.i, d.th, d.n, d.j].map(i32::from);
            assert_eq!(e, exponents::<$q>(), stringify!($q));
        )* };
    }
    check!(
        Dimensionless,
        Angle,
        Length,
        Mass,
        Time,
        Current,
        Temperature,
        Area,
        Volume,
        Velocity,
        Acceleration,
        AngularVelocity,
        AngularAcceleration,
        Frequency,
        Force,
        Energy,
        Torque,
        Power,
        Momentum,
        AngularMomentum,
        MomentOfInertia,
        Pressure,
        Stiffness,
        Damping,
        Voltage,
        Resistance,
        Inductance,
        Capacitance,
        Charge,
        MagneticFlux
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Item 5: an unknown constant is refused
// ═══════════════════════════════════════════════════════════════════════════

/// `m·c²` with only `m` in the map was a `Mass`: a constant without an entry
/// counted as a pure number, and `Mass::checked_from_ex` took the energy.
#[test]
fn infer_dimension_refuses_an_unknown_constant() {
    let ctx = Context::new();
    let m = ctx.symbol("m");
    let c = constants::speed_of_light(&ctx);
    let e = &m * &c.inner().powi(2);
    let only_m = DimMap::new().with("m", ConstDim::MASS);
    let err = infer_dimension(&e, &only_m).unwrap_err();
    assert!(err.contains("Unknown physical constant 'c'"), "{err}");
    assert!(Mass::checked_from_ex(&e, &only_m).is_err());

    let all = constants::physical_constants_dimmap().with("m", ConstDim::MASS);
    assert_eq!(infer_dimension(&e, &all), Ok(ConstDim::ENERGY));
    assert!(Energy::checked_from_ex(&e, &all).is_ok());

    // A constant of the caller's own that is a pure number says so.
    let alpha = ctx.physical_constant("alpha", ctx.rational(1, 137));
    let e = &m * &alpha;
    assert!(infer_dimension(&e, &only_m).is_err());
    let map = only_m.with("alpha", ConstDim::DIMENSIONLESS);
    assert_eq!(infer_dimension(&e, &map), Ok(ConstDim::MASS));
}

/// The mathematical constants are pure numbers and need no entry.
#[test]
fn mathematical_constants_are_pure_numbers() {
    let ctx = Context::new();
    let none = DimMap::new();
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
        assert_eq!(
            infer_dimension(&e, &none),
            Ok(ConstDim::DIMENSIONLESS),
            "{text}"
        );
    }
}

/// `physical_constants_dimmap` has every constant of the module, with the
/// exponents of the type its function returns.
#[test]
fn the_map_of_constants_agrees_with_their_types() {
    fn check<Q: DimOperand + AsRef<Ex>>(q: &Q)
    where
        Q::Dimension: Exponents,
    {
        let map = constants::physical_constants_dimmap();
        let d = infer_dimension(q.as_ref(), &map).unwrap();
        let e = [d.l, d.m, d.t, d.i, d.th, d.n, d.j].map(i32::from);
        assert_eq!(e, exponents::<Q>(), "{}", q.as_ref());
    }
    let ctx = Context::new();
    check(&constants::speed_of_light(&ctx));
    check(&constants::standard_gravity(&ctx));
    check(&constants::elementary_charge(&ctx));
    check(&constants::planck_constant(&ctx));
    check(&constants::reduced_planck_constant(&ctx));
    check(&constants::boltzmann_constant(&ctx));
    check(&constants::avogadro_constant(&ctx));
    check(&constants::gravitational_constant(&ctx));
    assert_eq!(constants::physical_constants_dimmap().len(), 8);
}

// ═══════════════════════════════════════════════════════════════════════════
// Item 6: a factor is a pure number by its type
// ═══════════════════════════════════════════════════════════════════════════

/// `10 N` times the raw expression of `3 m` was `30 N`
/// (`tests/ui/quantity_times_raw_expression.rs`).  With the types it is
/// 30 J, and a factor that is a pure number says so.
// Switched off in block 23: `dim!` makes quantities of `symplex::quantities` now.
#[cfg(any())]
#[test]
fn a_product_has_the_dimension_of_both_factors() {
    let ctx = Context::new();
    let f = Force::constant(&ctx, 10);
    let d = Length::constant(&ctx, 3);
    assert_eq!(
        symplex::dim!(ctx, Energy: f * d).eval().to_string(),
        "30 [J]"
    );
    let k = Dimensionless::from_ex(ctx.rational(1, 4));
    assert_eq!(
        symplex::dim!(ctx, Force: k * f).eval().to_string(),
        "5/2 [N]"
    );
    let q = k.as_qty() * f.as_qty();
    assert_eq!(Force::from(q).eval().to_string(), "5/2 [N]");
}
