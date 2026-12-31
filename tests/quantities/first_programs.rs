//! Programs that a reader of the documentation wrote first, before he knew the
//! rules, in the form that the compiler's messages lead to.  Each doc comment
//! names the line as it was written and what the compiler says to it now.
//!
//! Oracle: the formula in bare numbers, SI units, beside each; pint 0.26.2
//! gives the same.

use std::f64::consts::PI;

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

#[track_caller]
fn near(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-12 * want.abs(),
        "{got}, wanted {want}"
    );
}

/// `inside / lift`: "use `.absolute()` for kelvin above zero".
/// `lift.in_unit(CELSIUS)`: "use `KELVINS` or `CELSIUS_DEGREES`".
#[test]
fn heat_pump() {
    let (inside, outside) = (20.0 * CELSIUS, -5.0 * CELSIUS);
    let lift = inside - outside;
    let ideal = inside.absolute() / lift;
    near(ideal.number(), 293.15 / 25.0);
    near(lift.in_unit(CELSIUS_DEGREES), 25.0);
}

/// `1.0 - (-t / tau).exp()` compiles as it was written.
/// `f.in_unit(HERTZ)`: "say what is counted: `Frequency::cycles(q)`".
#[test]
fn charging_a_capacitor() {
    let tau = Time::of(4.7 * KILOOHM * (100.0 * MICROFARAD));
    let t = 1.0 * SECOND;
    let v = 5.0 * VOLT * (1.0 - (-t / tau).exp());
    near(v.in_unit(VOLT), 5.0 * (1.0 - (-1.0_f64 / 0.47).exp()));
    let f = Frequency::cycles(1.0 / (2.0 * PI * tau));
    near(f.in_unit(HERTZ), 1.0 / (2.0 * PI * 0.47));
}

/// `isp * STANDARD_GRAVITY`: "a unit used as a constant is a quantity: `1.0 *
/// STANDARD_GRAVITY`".
#[test]
fn rocket() {
    let exhaust = Velocity::of(311.0 * SECOND * (1.0 * STANDARD_GRAVITY));
    let dv = exhaust * (549_054.0 * KILOGRAM / (125_000.0 * KILOGRAM)).ln();
    near(*dv.si(), 311.0 * 9.80665 * (549_054.0_f64 / 125_000.0).ln());
}

/// `40.0 * NEWTON * METER`: "write the units in parentheses".
#[test]
fn gear() {
    let torque = 40.0 * (NEWTON * METER);
    let power = Power::of(torque * (1500.0 * RPM));
    near(power.in_unit(KILOWATT), 0.04 * 1500.0 * PI / 30.0);
}

/// `(100.0 * METER / (9.58 * SECOND)).into()`: "an unnamed product gets its
/// name with `of`, not with `into`".
#[test]
fn sprinter() {
    let v: Velocity<f64> = Velocity::of(100.0 * METER / (9.58 * SECOND));
    near(v.in_unit(MILE / HOUR), 100.0 / 9.58 * 3600.0 / 1609.344);
}

/// `skin.pow::<4>()`: "use `.absolute()` for kelvin above zero".
#[test]
fn heat_of_a_body() {
    let (skin, air) = (33.0 * CELSIUS, 20.0 * CELSIUS);
    let area = 1.8 * SQUARE_METER;
    let h = 5.0 * (WATT / (SQUARE_METER * CELSIUS));
    near(Power::of(h * area * (skin - air)).in_unit(WATT), 117.0);
    let sigma = 5.670_374_419e-8 * (WATT / (SQUARE_METER * KELVIN.pow::<4>()));
    let fourth = skin.absolute().pow::<4>() - air.absolute().pow::<4>();
    let glow = Power::of(0.97 * sigma * area * fourth);
    let want = 0.97 * 5.670_374_419e-8 * 1.8 * (306.15_f64.powi(4) - 293.15_f64.powi(4));
    near(glow.in_unit(WATT), want);
}

/// `n * r * t`: "use `.absolute()` for kelvin above zero".
#[test]
fn a_mole_of_gas() {
    let (n, r) = (1.0 * MOLE, 1.0 * MOLAR_GAS_CONSTANT);
    let t = 0.0 * CELSIUS;
    let p = Pressure::of(n * r * t.absolute() / (22.414 * LITER));
    let want = 8.314_462_618_153_24 * 273.15 / 0.022_414 / 101_325.0;
    near(p.in_unit(ATMOSPHERE), want);
}

/// `cold * (t2 / t1)`: "use `.absolute()` for the `Pressure` above its zero",
/// and for the temperatures "for kelvin above zero".
#[test]
fn a_warm_tyre() {
    let atmosphere = AbsolutePressure::above_zero(1.0 * ATMOSPHERE);
    let cold = atmosphere + 32.0 * PSI;
    let (t1, t2) = (10.0 * CELSIUS, 45.0 * CELSIUS);
    let hot = cold.absolute() * (t2.absolute() / t1.absolute());
    let gauge = AbsolutePressure::above_zero(hot) - atmosphere;
    let psi = 4.448_221_615_260_5 / 0.0254_f64.powi(2);
    let want = ((101_325.0 + 32.0 * psi) * 318.15 / 283.15 - 101_325.0) / psi;
    near(gauge.in_unit(PSI), want);
}

/// `rho * STANDARD_GRAVITY`: as in [`rocket`].
#[test]
fn pump() {
    let flow = 12.0 * (CUBIC_METER / HOUR);
    let rho = 998.0 * (KILOGRAM / CUBIC_METER);
    let head = 30.0 * METER;
    let p = Power::of(rho * (1.0 * STANDARD_GRAVITY) * flow * head) / 0.65;
    near(
        p.in_unit(WATT),
        998.0 * 9.80665 * 12.0 / 3600.0 * 30.0 / 0.65,
    );
}

/// `2 * ctx.pi() * (&l / &g).sqrt()`: "a quantity is multiplied by an
/// expression with `scaled`: `q.scaled(&(2 * ctx.pi()))`".
#[test]
fn seconds_pendulum() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; l: Length [Positive], g: Acceleration [Positive], t: Time [Positive]);
    let period = Time::of((&l / &g).sqrt().scaled(&(2 * ctx.pi())));
    let length = &l.solve(&t.equation(&period))?[0];
    let here = length
        .subs(&t, &(ctx.int(2) * SECOND))
        .subs(&g, &(ctx.int(1) * STANDARD_GRAVITY));
    // 9.80665/π²
    assert_eq!(here.show(METER, 5)?, "0.99362 m");
    Ok(())
}
