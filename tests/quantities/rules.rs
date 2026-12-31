//! The rules by class, as values: what adds, compares and stands for what.
//! What must not compile is `tests/ui_quantities/`.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

/// The type of the result is part of the rule: each line names it.
#[test]
fn sums_of_named_and_unnamed() {
    let (named, unnamed) = (1.0 * METER, 1.0 * SQUARE_METER / (1.0 * METER));
    let _: Length<f64> = named + named;
    let _: Length<f64> = named + unnamed;
    let _: Length<f64> = unnamed + named;
    let _: Per<Area<f64>, Length<f64>> = unnamed + unnamed;
    let _: Length<f64> = named - unnamed;
    let _: Length<f64> = unnamed - named;
    assert_eq!(unnamed - named, Length::ZERO);
}

#[test]
fn twins_add_to_themselves() {
    let f: Frequency<f64> = 1.0 * KILOHERTZ + 1.0 * HERTZ;
    assert_eq!(f, 1001.0 * HERTZ);
    let rate: Per<Ratio<f64>, Time<f64>> = 1.0 / (1.0 * SECOND) + 1.0 / (1.0 * SECOND);
    assert_eq!(Activity::decays(rate), 2.0 * BECQUEREL);
}

#[test]
fn places_and_distances() {
    let (t, d) = (300.0 * KELVIN, 10.0 * KELVINS);
    let _: Temperature<f64> = t + d;
    let _: Temperature<f64> = d + t;
    let _: Temperature<f64> = t - d;
    let _: TemperatureDifference<f64> = t - t;
    // An unnamed product of the dimension is a distance.
    let rise = 20.0 * WATT / (2.0 * (WATT / KELVINS));
    let (sum, other_order): (Temperature<f64>, Temperature<f64>) = (t + rise, rise + t);
    assert_eq!(sum, 310.0 * KELVIN);
    assert_eq!(sum, other_order);
    let mut now = t;
    now += d;
    now -= rise;
    assert_eq!(now, t);
}

/// Both storages follow the same rules.
#[test]
fn exact_twin_of_every_operator() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let q = |n: i64| ctx.int(n) * METER;
    let (a, b) = (q(6), q(3));
    assert_eq!((&a + &b).si(), &ctx.int(9));
    assert_eq!((a.clone() - &b).si(), &ctx.int(3));
    assert_eq!((&a * b.clone()).si(), &ctx.int(18));
    assert_eq!((&a / &b).si(), &ctx.int(2));
    assert_eq!((2 * &a).si(), (&a * 2).si());
    assert_eq!((12 / &a).si(), &ctx.int(2));
    assert_eq!((-&a).si(), &ctx.int(-6));
    let mut sum = a.clone();
    sum += b.clone();
    sum -= q(1);
    assert_eq!(sum.si(), &ctx.int(8));
    assert_eq!(Ratio::of(&a / &b).ln().si(), &ctx.int(2).ln());
    assert_eq!((&a / &b).exp().number(), ctx.int(2).exp());
    let angle = ctx.int(30) * DEGREE;
    assert_eq!(angle.sin().number(), ctx.rational(1, 2));
    assert_eq!(
        (angle.sin() / angle.cos()).number().simplify(),
        ctx.int(3).sqrt() / 3
    );
    assert_eq!(a.atan2(&a).in_unit(DEGREE), ctx.int(45));
    Ok(())
}

#[test]
fn powers_and_roots() {
    let a = 9.0 * SQUARE_METER;
    let side: Length<f64> = Length::of(a.sqrt());
    assert_eq!(side, 3.0 * METER);
    assert_eq!(side.pow::<-2>().to_string(), format!("{} 1/m²", 1.0 / 9.0));
    assert_eq!(Ratio::of(side.pow::<0>()).number(), 1.0);
    // Root mean square.
    let rms = ((3.0 * VOLT).pow::<2>() + (4.0 * VOLT).pow::<2>()).sqrt();
    assert_eq!(Voltage::of(rms), 5.0 * VOLT);
}

/// Conditions and answers: `lt` is a formula, `is_less_than` a `Truth`.
#[test]
fn comparisons_of_exact_values() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let (one, two) = (ctx.int(1) * METER, ctx.int(2) * METER);
    let x = Length::symbol(&ctx, "x")?;
    assert_eq!(one.le(&two).eval(), ctx.bool_true());
    assert_eq!(one.ge(&two).eval(), ctx.bool_false());
    assert_eq!(one.is_less_than(&two), Truth::True);
    assert_eq!(one.is_greater_than(&two), Truth::False);
    assert_eq!(one.is_less_than(&x), Truth::Unknown);
    assert_eq!(x.equals(&x), Truth::True);
    assert_eq!(x.equals(&one), Truth::Unknown);
    assert_eq!(one.equals(&(ctx.int(100) * CENTIMETER)), Truth::True);
    // A named and an unnamed one.
    assert_eq!((&two * &two / &two).equals(&two), Truth::True);
    Ok(())
}

#[test]
fn an_integral_that_diverges_is_an_error() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let r = Length::symbol_with(&ctx, "r", &[Assumption::Positive])?;
    let q = (1 / &r).try_integrate_definite(&r, &(ctx.int(1) * METER), &Length::infinity(&ctx));
    assert!(matches!(q, Err(SymplexError::Divergent { .. })), "{q:?}");
    Ok(())
}

/// The dimension as a value: half steps, in the order of the type.
#[test]
fn dimensions_as_values() {
    assert_eq!(Energy::dimension(), DimValue([4, 2, -4, 0, 0, 0, 0]));
    assert_eq!(
        FractureToughness::dimension(),
        DimValue([-1, 2, -4, 0, 0, 0, 0])
    );
    assert_eq!(Energy::dimension(), (NEWTON * METER).dimension());
    assert_eq!(Ratio::dimension(), DimValue::default());
    assert_eq!(FractureToughness::dimension().to_string(), "kg/(√m·s²)");
}

#[test]
fn quantities_and_units_travel_between_threads() {
    fn travels<T: Send + Sync + 'static>() {}
    travels::<Force>();
    travels::<Force<f64>>();
    travels::<Unit<kind::Force>>();
    travels::<Compiled<(Mass<f64>,), Force<f64>>>();
}

/// Minus a place has no meaning (`-(5 °C)` was −551.3 °C); minus a
/// difference, and a negative number of degrees, have.
/// `tests/ui_quantities/minus_a_temperature.rs` is the program that must not
/// compile.
#[test]
fn a_difference_has_an_opposite() {
    let (cold, hot) = (-5.0 * CELSIUS, 20.0 * CELSIUS);
    assert_eq!((cold - hot).to_string(), (-(hot - cold)).to_string());
    assert_eq!(format!("{:.6}", cold.in_unit(CELSIUS)), "-5.000000");
    assert_eq!((-(3.0 * HERTZ)).to_string(), "-3 Hz");
    assert_eq!((-(3.0 * METER / (1.0 * SECOND))).to_string(), "-3 m/s");
}

/// A temperature went into a product as kelvin above zero without a word, and
/// water heated by "20 °C" took 1227 kJ (pint refuses the line).  Now a
/// temperature enters no product, and each formula says what it means: a
/// difference, or `absolute()`.  What must not compile is
/// `tests/ui_quantities/temperature_*.rs`.
#[test]
fn a_temperature_enters_a_product_by_a_word() {
    let (cold, hot) = (20.0 * CELSIUS, 100.0 * CELSIUS);
    // m·c·ΔT: 4186 · 20 and 4186 · 80.
    let (m, c) = (1.0 * KILOGRAM, 4186.0 * (JOULE / (KILOGRAM * CELSIUS)));
    let by = Energy::of(m * c * (20.0 * CELSIUS_DEGREES));
    assert!(by.is_close(83.72 * KILOJOULE, 1e-12), "{by}");
    let between = Energy::of(m * c * (hot - cold));
    assert!(between.is_close(334.88 * KILOJOULE, 1e-12), "{between}");
    // n·R·T/V: 8.31446261815324 · 293.15 / 0.024.
    let gas = 1.0 * MOLE * (1.0 * MOLAR_GAS_CONSTANT) * cold.absolute();
    let p = Pressure::of(gas / (24.0 * LITER));
    assert!(p.is_close(101_557.696_521_317_6 * PASCAL, 1e-12), "{p}");
    // k·T: 1.380649e-23 · 293.15.
    let kt = Energy::of(1.0 * BOLTZMANN * cold.absolute());
    assert!(kt.is_close(4.047_372_543_5e-21 * JOULE, 1e-12), "{kt}");
    // Carnot: 1 − 293.15/373.15 = 80/373.15.
    let best = 1.0 - cold.absolute() / hot.absolute();
    assert!((best.number() - 80.0 / 373.15).abs() < 1e-15, "{best}");
    // Stefan and Boltzmann: 5.670374419e-8 · 373.15⁴.
    let sigma = 5.670_374_419e-8 * (WATT / (SQUARE_METER * KELVIN.pow::<4>()));
    let glow = HeatFlux::of(sigma * hot.absolute().pow::<4>());
    let want = 5.670_374_419e-8 * 373.15_f64.powi(4);
    assert!(glow.is_close(want * (WATT / SQUARE_METER), 1e-12), "{glow}");
    assert_eq!(format!("{glow:.0}"), "1099 W/m²");
}

/// The same with formulas: the symbol is a temperature, and the number that
/// is put in its place may be in °C.
#[test]
fn a_temperature_enters_a_formula_by_a_word() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; n: Amount, v: Volume, t: Temperature, hot: Temperature);
    let r = ctx.int(1) * MOLAR_GAS_CONSTANT;
    let p = Pressure::of(&n * &r * t.absolute() / &v);
    let p = p.subs(&n, &(ctx.int(1) * MOLE));
    let p = p.subs(&v, &(ctx.int(24) * LITER));
    let p = p.subs(&t, &(ctx.int(20) * CELSIUS));
    assert_eq!(p.show(PASCAL, 9)?, "101557.697 Pa");
    let best = 1 - t.absolute() / hot.absolute();
    let best = best.subs(&t, &(ctx.int(20) * CELSIUS));
    let best = best.subs(&hot, &(ctx.int(100) * CELSIUS));
    assert_eq!(best.number(), ctx.rational(8_000, 37_315));
    let power: Pow<ThermodynamicTemperature, 4> = t.absolute().pow::<4>();
    assert_eq!(power.to_string(), "t^4 [K⁴]");
    // A temperature may stand under a derivative and as a bound: dT is a
    // difference.
    quantities!(ctx; k: HeatCapacity);
    let heat = k.try_integrate_definite(&t, &(ctx.int(10) * CELSIUS), &(ctx.int(30) * CELSIUS))?;
    assert_eq!(Energy::of(heat).to_string(), "20*k [J]");
    Ok(())
}

/// `absolute` and `above_zero` are inverse, in both storages and for both
/// scales.  That 293.15 K is not read as "293.15 °C" is
/// `tests/ui_quantities/absolute_temperature_in_celsius*.rs`.
#[test]
fn absolute_is_the_distance_from_zero() {
    let t = 20.0 * CELSIUS;
    let above: ThermodynamicTemperature<f64> = t.absolute();
    assert_eq!(above.to_string(), "293.15 K");
    assert_eq!(above.unnamed(), t - Temperature::ZERO);
    assert_eq!(Temperature::above_zero(above), t);
    // Of one kind: the `T⁴ − T₀⁴` of radiation, and `T₁ + T₂` in a mean.
    let sum: ThermodynamicTemperature<f64> = above + t.absolute();
    assert_eq!(Temperature::above_zero(sum / 2.0), t);
    let ctx = Context::new();
    let p = AbsolutePressure::above_zero(ctx.int(3) * BAR);
    let above: Pressure = p.absolute();
    assert_eq!(above.to_string(), "300000 [Pa]");
    // V₂ = V₁·p₁/p₂ takes a word as well.
    let air = AbsolutePressure::above_zero(1.0 * BAR);
    let pressed = Volume::of(6.0 * LITER * air.absolute() / (air + 2.0 * BAR).absolute());
    assert!(pressed.is_close(2.0 * LITER, 1e-15), "{pressed}");
}

/// The mean of temperatures, whose sum does not compile.
#[test]
fn a_mean_of_temperatures() {
    let day = [12.0 * CELSIUS, 18.0 * CELSIUS, 15.0 * CELSIUS];
    let above: TemperatureDifference<f64> = day.iter().map(|&t| t - day[0]).sum();
    let mean = day[0] + above / 3.0;
    assert_eq!(format!("{:.9}", mean.in_unit(CELSIUS)), "15.000000000");
}

/// `p.in_unit(BAR)` of an absolute pressure did not compile, and the library
/// had no unit for one at all.
#[test]
fn an_absolute_pressure_is_read_in_units_of_pressure() -> Result<(), SymplexError> {
    let tyre = AbsolutePressure::above_zero(3.0 * BAR);
    assert_eq!(tyre.in_unit(BAR), 3.0);
    assert_eq!(tyre.in_unit(KILOPASCAL), 300.0);
    assert_eq!(tyre.in_unit(NEWTON / SQUARE_METER), 300_000.0);
    assert_eq!(tyre.to_latex_in(BAR), r"3\,\mathrm{bar}");
    let ctx = Context::new();
    let air = AbsolutePressure::above_zero(ctx.int(1) * ATMOSPHERE);
    assert_eq!(air.in_unit(BAR), ctx.rational(101_325, 100_000));
    assert_eq!(air.show(PSI, 6)?, "14.6959 psi");
    Ok(())
}

/// `1.0 - x` did not compile.  The type of the result is part of the rule: a
/// number in a sum is a ratio.
#[test]
fn a_number_and_a_pure_number_add() -> Result<(), SymplexError> {
    let (part, unnamed) = (25.0 * PERCENT, 1.0 * METER / (4.0 * METER));
    let all: [Ratio<f64>; 8] = [
        1.0 - part,
        1.0 - &unnamed,
        -(part - 1.0),
        -(&unnamed - 1.0),
        1.0 + part - 0.5,
        &unnamed + 0.5,
        0.5 + &part,
        unnamed + 0.5,
    ];
    assert!(all.iter().all(|x| x.number() == 0.75), "{all:?}");

    let ctx = Context::new();
    let part = Ratio::symbol(&ctx, "x")?;
    let unnamed = (ctx.int(1) * METER) / Length::symbol(&ctx, "l")?;
    let sum: Ratio = 1 - &part;
    assert_eq!(sum.to_string(), (1 - part.si()).to_string());
    let sum: Ratio = part.clone() - 1;
    assert_eq!(sum.si(), &(part.si() - 1));
    let sum: Ratio = 2 + unnamed.clone();
    assert_eq!(sum.si(), &(unnamed.si() + 2));
    // Exact numbers that are no integers, and symbols for numbers.
    let pi = ctx.pi();
    let sums: [Ratio; 4] = [
        &pi - &part,
        &part - &pi,
        pi.clone() + &part,
        &part + pi.clone(),
    ];
    assert_eq!(sums[0].si(), &(&pi - part.si()));
    assert_eq!(sums[1].si(), &(part.si() - &pi));
    assert_eq!(sums[2].si(), sums[3].si());
    let y = ctx.symbol_typed("y");
    let sums: [Ratio; 2] = [&y + &part, &part - y.clone()];
    assert_eq!(sums[0].si(), &(&y + part.si()));
    assert_eq!(sums[1].si(), &(part.si() - &y));
    Ok(())
}

/// `tan`, `asin`, `acos` and `atan` were missing.  Oracle: the values of the
/// angles of 30° and 45°.
#[test]
fn tangent_and_the_inverse_functions() -> Result<(), SymplexError> {
    let slope: Ratio<f64> = (45.0 * DEGREE).tan();
    assert!((slope.number() - 1.0).abs() < 1e-15);
    let half = 1.0 * METER / (2.0 * METER);
    let angles: [(Angle<f64>, f64); 4] = [
        (half.asin(), 30.0),
        (half.acos(), 60.0),
        (slope.atan(), 45.0),
        ((100.0 * PERCENT).atan(), 45.0),
    ];
    for (angle, degrees) in angles {
        assert!((angle.in_unit(DEGREE) - degrees).abs() < 1e-13, "{angle}");
    }
    assert!((1.0 + half).asin().si().is_nan());

    let ctx = Context::new();
    let half = (ctx.int(1) * METER) / (ctx.int(2) * METER);
    let exact: [(Angle, i64); 3] = [
        (half.asin(), 30),
        (half.acos(), 60),
        ((2 * &half).atan(), 45),
    ];
    for (angle, degrees) in exact {
        let want = ctx.int(degrees) * DEGREE;
        assert!(angle.equals(&want).is_true(), "{angle}, wanted {degrees}°");
    }
    let tangent: Ratio = (ctx.int(60) * DEGREE).tan();
    assert!(tangent.si().equals(&ctx.int(3).sqrt()).unwrap_or(false));
    Ok(())
}

#[test]
fn the_hypotenuse() {
    assert_eq!((3.0 * METER).hypot(4.0 * METER), 5.0 * METER);
    let unnamed = 4.0 * SQUARE_METER / (1.0 * METER);
    assert_eq!((3.0 * METER).hypot(unnamed), 5.0 * METER);
    // The squares are beyond the range of `f64`.
    let long = (3e200 * METER).hypot(4e200 * METER);
    assert!(long.is_close(5e200 * METER, 1e-15), "{long}");
}

/// The lines of the page that compile and are wrong by 2π, with the right one
/// beside each.  They hold what the page says.
#[test]
fn turns_and_radians_in_products() {
    let (f, t) = (50.0 * HERTZ, 5.0 * MILLISECOND);
    let w = f.to_angular_velocity();
    let (torque, radius) = (Torque::of(1.0 * NEWTON * (1.0 * METER)), 1.0 * METER);
    let hz = |x: Frequency<f64>| x.in_unit(HERTZ);
    let watt = |x: Power<f64>| x.in_unit(WATT);
    let speed = |x: Velocity<f64>| *x.si();
    let rows = [
        (
            hz(Frequency::cycles(3000.0 * (REVOLUTION / MINUTE))),
            314.159_265_358_979_3,
            hz((3000.0 * RPM).to_frequency()),
            50.0,
        ),
        (
            (f * t).sin().number(),
            0.247_403_959_254_522_93,
            (w * t).sin().number(),
            1.0,
        ),
        (
            watt(Power::of(f * torque)),
            50.0,
            watt(Power::of(w * torque)),
            314.159_265_358_979_3,
        ),
        (
            speed(Velocity::of(f * radius)),
            50.0,
            speed(Velocity::of(w * radius)),
            314.159_265_358_979_3,
        ),
    ];
    for (wrong, says, right, want) in rows {
        assert!((wrong - says).abs() < 1e-12 * says, "{wrong}, page: {says}");
        assert!((right - want).abs() < 1e-12 * want, "{right}, page: {want}");
    }
}
