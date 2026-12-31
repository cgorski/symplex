//! What most users want to do, one short program per story.  The numbers are
//! those of the list of stories the module was designed from.
//!
//! Not here, because the types do not cover them: 4 and 7 (must not compile:
//! `tests/ui_quantities/`), 20 and 30 (the table of symbols has to know
//! dimensions), 26 (vectors), 27 (the ODE solver refuses `x(t)`), 40 (reading
//! `"5 min"` needs a parser of units).
//!
//! Oracles: pint 0.26.2 for conversions (`Quantity(90, "km/h").to("ft/h")`),
//! mpmath for the rest, unless a comment says otherwise.

use std::time::Duration;

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

type R = Result<(), SymplexError>;

const KMH: Unit<kind::Velocity> = KILOMETER.per(HOUR).named();
const M_PER_S2: Unit<kind::Acceleration> = METER.per(SECOND.pow::<2>()).named();

#[track_caller]
fn near<A, B>(got: Quantity<A, f64>, want: Quantity<B, f64>, relative: f64)
where
    A: QuantityKind,
    B: QuantityKind,
    Quantity<A, f64>: std::fmt::Display,
    Quantity<B, f64>: std::fmt::Display,
{
    let (g, w) = (*got.si(), *want.si());
    assert!((g - w).abs() <= relative * w.abs(), "{got}, wanted {want}");
}

#[track_caller]
fn near_number(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 1e-12 * want.abs(),
        "{got}, wanted {want}"
    );
}

#[test]
fn s01_write_5_km_and_90_km_per_h() {
    let ctx = Context::new();
    assert_eq!((ctx.int(5) * KILOMETER).to_string(), "5000 [m]");
    assert_eq!((ctx.int(90) * (KILOMETER / HOUR)).to_string(), "25 [m/s]");
    assert_eq!((5.0 * KILOMETER).to_string(), "5000 m");
    assert_eq!((90.0 * (KILOMETER / HOUR)).to_string(), "25 m/s");
}

#[test]
fn s02_read_in_feet_per_hour_and_celsius() {
    let ctx = Context::new();
    let v = ctx.int(90) * (KILOMETER / HOUR);
    // 90000 / 0.3048
    assert_eq!(v.in_unit(FOOT / HOUR), ctx.rational(37_500_000, 127));
    near_number((90.0 * KMH).in_unit(FOOT / HOUR), 295_275.590_551_181_1);
    assert_eq!((ctx.int(68) * FAHRENHEIT).in_unit(CELSIUS), ctx.int(20));
}

#[test]
fn s03_force_is_mass_times_acceleration() -> R {
    let ctx = Context::new();
    let (m, a) = (Mass::symbol(&ctx, "m")?, Acceleration::symbol(&ctx, "a")?);
    let f: Force = Force::of(&m * &a);
    assert_eq!(f.to_string(), "a*m [N]");
    assert_eq!(f.si(), &(m.si() * a.si()));
    Ok(())
}

#[test]
fn s05_functions_that_take_a_force() {
    fn weight_text(f: &Force) -> String {
        format!("{f}")
    }
    // Of an ordinary kind: half a temperature has no meaning.
    fn half<K: QuantityKind<Class = class::Plain>>(q: &Quantity<K>) -> Quantity<K> {
        q / 2
    }
    let ctx = Context::new();
    assert_eq!(weight_text(&(ctx.int(3) * NEWTON)), "3 [N]");
    assert_eq!(half(&(ctx.int(3) * NEWTON)).to_string(), "3/2 [N]");
}

#[test]
fn s06_period_of_a_pendulum() -> R {
    let ctx = Context::new();
    quantities!(ctx; l: Length [Positive], g: Acceleration [Positive]);
    let period = |q: Quantity<_>| Time::of(q.scaled(&(ctx.pi() * 2)));
    let of_quotient = period((&l / &g).sqrt());
    // √l / √g: a root of a length alone exists as well.
    let of_roots = period(l.sqrt() / g.sqrt());
    assert!(of_quotient.equals(&of_roots).is_true());
    // 2π·√(1 / 9.80665)
    let t = of_quotient
        .subs(&l, &(ctx.int(1) * METER))
        .subs(&g, &(ctx.int(1) * STANDARD_GRAVITY));
    near(si(&t) * SECOND, 2.006_409_292_589_040_7 * SECOND, 1e-15);
    Ok(())
}

#[test]
fn s08_the_root_of_the_square_of_a_positive_length() -> R {
    let ctx = Context::new();
    let l = Length::symbol_with(&ctx, "l", &[Assumption::Positive])?;
    assert_eq!(Length::of(l.pow::<2>().sqrt()).si(), l.si());
    // Without the assumption it is the absolute value.
    let x = Length::symbol(&ctx, "x")?;
    assert_ne!(Length::of(x.pow::<2>().sqrt()).si(), x.si());
    Ok(())
}

#[test]
fn s09_put_numbers_in() -> R {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let f = Force::of(&m * &a).subs(&m, &(ctx.int(10) * KILOGRAM));
    assert_eq!(f.to_string(), "10*a [N]");
    Ok(())
}

#[test]
fn s10_a_decimal_in_the_unit_wanted() -> R {
    let ctx = Context::new();
    let p = ctx.int(2) * HORSEPOWER;
    assert_eq!(p.show(KILOWATT, 10)?, "1.491399743 kW");
    near_number(p.in_unit(KILOWATT).eval_f64()?, 1.491_399_743_164_540_3);
    Ok(())
}

#[test]
fn s11_position_velocity_acceleration() -> R {
    let ctx = Context::new();
    quantities!(ctx; t: Time, x0: Length, v0: Velocity, a: Acceleration);
    // Named and unnamed terms, in any order.
    let x = &v0 * &t + &x0 + &a * &t.pow::<2>() / 2;
    let v = Velocity::of(x.diff(&t));
    assert!(v.equals(&(&v0 + &a * &t)).is_true(), "{v}");
    assert!(Acceleration::of(v.diff(&t)).equals(&a).is_true());
    // The derivative of a momentum by a length is a damping (kg/s): the old
    // `units` called it a stiffness (N/m).
    let p = Momentum::symbol(&ctx, "p")?;
    let c = Damping::of(p.diff(&x0));
    assert_eq!(c.to_string(), "0 [kg/s]");
    Ok(())
}

#[test]
fn s12_a_force_over_a_distance() -> R {
    let ctx = Context::new();
    quantities!(ctx; k: Stiffness, s: Length);
    let pull = Force::of(&k * &s);
    let work = pull.try_integrate_definite(&s, &Length::zero(&ctx), &(ctx.int(1) * METER))?;
    assert_eq!(Energy::of(work).to_string(), "1/2*k [J]");
    Ok(())
}

#[test]
#[allow(non_snake_case)] // F is the symbol
fn s13_solve_for_the_acceleration() -> R {
    let ctx = Context::new();
    quantities!(ctx; F: Force, m: Mass, a: Acceleration);
    let found: Vec<Acceleration> = a.solve(&F.equation(&(&m * &a)))?;
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].to_string(), "F/m [m/s²]");
    // An equation without a solution is an error with its reason.
    let one = ctx.int(1) * NEWTON;
    assert!(a.solve(&one.equation(&(ctx.int(2) * NEWTON))).is_err());
    Ok(())
}

#[test]
fn s14_constants_of_nature() {
    // The rest energy of a gram; pint: 24965421.631578267 kWh.
    let e = Energy::of(1.0 * GRAM * (1.0 * SPEED_OF_LIGHT).pow::<2>());
    near_number(e.in_unit(KILOWATT_HOUR), 24_965_421.631_578_267);
    // Gravity on the ground: G·M/r² for 5.9722e24 kg and 6371 km.
    let r = 6371.0 * KILOMETER;
    let g = Acceleration::of(1.0 * GRAVITATIONAL_CONSTANT * (5.9722e24 * KILOGRAM) / r.pow::<2>());
    near_number(*g.si(), 9.820_302_293_385_643);
    // k_B·T at 300 K.
    let heat = Energy::of(1.0 * BOLTZMANN * (300.0 * KELVIN).absolute());
    near_number(heat.in_unit(ELECTRONVOLT), 0.025_851_999_786_435_535);
    // h·c/λ at 500 nm: 1239.841984332.../500.
    let photon = Energy::of(1.0 * PLANCK * (1.0 * SPEED_OF_LIGHT) / (500.0 * NANOMETER));
    near_number(photon.in_unit(ELECTRONVOLT), 2.479_683_968_664_005_4);
    // The defined ones are exact, the measured ones say that they are not.
    assert!(PLANCK.is_exact() && SPEED_OF_LIGHT.is_exact() && ELECTRONVOLT.is_exact());
    assert!(!GRAVITATIONAL_CONSTANT.is_exact() && !UNIFIED_MASS_UNIT.is_exact());
}

#[test]
fn s15_celsius_and_fahrenheit() {
    let ctx = Context::new();
    let (hot, cold) = (ctx.int(212) * FAHRENHEIT, ctx.int(20) * CELSIUS);
    assert_eq!(hot.in_unit(CELSIUS), ctx.int(100));
    let rise: TemperatureDifference = &hot - &cold;
    assert_eq!(rise.to_string(), "80 [K]");
    let back: Temperature = &cold + &rise;
    assert!(back.equals(&hot).is_true());
    // The old `units`: 20 °C + 10 °C = 576.3 K.
    let warmer = cold + ctx.int(10) * KELVINS;
    assert_eq!(warmer.in_unit(CELSIUS), ctx.int(30));
    assert_eq!(
        (ctx.int(9) * FAHRENHEIT_DEGREES).in_unit(KELVINS),
        ctx.int(5)
    );
}

#[test]
fn s16_rpm_hertz_and_radians_per_second() {
    let ctx = Context::new();
    let motor = ctx.int(3000) * RPM;
    assert_eq!(motor.si(), &(ctx.pi() * 100));
    let f: Frequency = motor.to_frequency();
    assert_eq!(f.eval_text(), "50 [Hz]");
    let mains = Frequency::cycles(50 / (ctx.int(1) * SECOND));
    assert!(mains.to_angular_velocity().equals(&motor).is_true());
    // v/r counts radians.
    let w = AngularVelocity::radians(10.0 * METER / (1.0 * SECOND) / (2.0 * METER));
    assert_eq!(w.to_string(), "5 rad/s");
}

/// The number in SI units, as an `f64`.
fn si<K: QuantityKind>(q: &Quantity<K>) -> f64 {
    q.si().eval_f64().unwrap()
}

/// The value folded: `100π/(2π)` is 50.
trait EvalText {
    fn eval_text(&self) -> String;
}
impl<K: QuantityKind> EvalText for Quantity<K> {
    fn eval_text(&self) -> String {
        self.simplify().to_string()
    }
}

#[test]
fn s17_density_tesla_and_a_furlong() -> R {
    const FURLONG: Unit<kind::Length> = FOOT.multiple("fur", 660, 1);
    let ctx = Context::new();
    let rho = Density::symbol(&ctx, "rho")?;
    let l = Length::symbol(&ctx, "l")?;
    assert_eq!(Mass::of(&rho * &l.pow::<3>()).to_string(), "rho*l^3 [kg]");
    assert_eq!(
        (ctx.int(5) * FURLONG).in_unit(METER),
        ctx.rational(25_146, 25)
    );
    // The force on a wire: B·I·l.
    let f = Force::of(1.5 * TESLA * (2.0 * AMPERE) * (3.0 * METER));
    assert_eq!(f.to_string(), "9 N");
    assert_eq!((1.0 * TESLA).in_unit(GAUSS), 1e4);
    Ok(())
}

#[test]
fn s18_fast_and_typed() {
    let f: Force<f64> = Force::of(2.0 * KILOGRAM * (1.0 * STANDARD_GRAVITY));
    assert_eq!(*f.si(), 2.0 * 9.80665);
    assert_eq!(size_of::<Force<f64>>(), 8);
}

#[test]
fn s19_a_formula_as_a_fast_typed_function() -> R {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration, x: Length);
    let f = Force::of(&m * &a).compile((&m, &a))?;
    let force: Force<f64> = f.call((2.0 * KILOGRAM, 1.0 * STANDARD_GRAVITY));
    assert_eq!(force, 19.6133 * NEWTON);
    // A symbol that is not listed, something that is no symbol, one twice.
    let free = Force::of(&m * &a).compile((&m,)).err();
    assert!(matches!(free, Some(SymplexError::FreeSymbol { .. })));
    let double = &x * 2;
    let no_symbol = x.compile((&double,)).err();
    assert!(matches!(
        no_symbol,
        Some(SymplexError::InvalidArgument { .. })
    ));
    let twice = x.compile((&x, &x)).err();
    assert!(matches!(twice, Some(SymplexError::InvalidArgument { .. })));
    Ok(())
}

#[test]
fn s21_print_a_resistor_and_a_speed() -> R {
    let ctx = Context::new();
    let r = ctx.rational(47, 10) * KILOOHM;
    assert_eq!(r.show(KILOOHM, 2)?, "4.7 kΩ");
    let v = ctx.int(25) * (METER / SECOND);
    assert_eq!(v.show(KMH, 2)?, "90 km/h");
    Ok(())
}

#[test]
fn s22_is_the_stress_over_the_limit() -> R {
    let ctx = Context::new();
    let limit = ctx.int(250) * MEGAPASCAL;
    let force = ctx.int(60) * KILONEWTON;
    let stress = Pressure::of(&force / &(ctx.int(200) * MILLIMETER.pow::<2>()));
    // 60 kN / 200 mm² = 300 MPa.
    assert!(stress.is_greater_than(&limit).is_true());
    assert!(stress.is_less_than(&limit).is_false());
    // With a symbol the answer is not known, and the condition is a formula.
    let p = Pressure::symbol(&ctx, "p")?;
    assert!(p.is_greater_than(&limit).is_unknown());
    assert_eq!(p.gt(&limit).to_string(), "p > 250000000");
    // Fast values compare and sort.
    let mut list = [3.0 * METER, 5.0 * FOOT, 90.0 * INCH];
    list.sort_by(Quantity::total_cmp);
    assert_eq!(list, [5.0 * FOOT, 90.0 * INCH, 3.0 * METER]);
    assert!(1.0 * METER > 2.0 * FOOT);
    Ok(())
}

#[test]
fn s23_add_up_scale_and_take_85_percent() {
    let ctx = Context::new();
    let loads = [ctx.int(2) * KILOGRAM, ctx.int(3) * KILOGRAM];
    let total = Mass::total(&ctx, &loads);
    assert_eq!(total.to_string(), "5 [kg]");
    assert_eq!(total.scaled(&ctx.rational(3, 2)).to_string(), "15/2 [kg]");
    let part = Force::of(ctx.int(85) * PERCENT * (ctx.int(200) * NEWTON));
    assert_eq!(part.to_string(), "170 [N]");
    let fast: Mass<f64> = [2.0 * KILOGRAM, 3.0 * KILOGRAM].iter().sum();
    assert_eq!(1.5 * fast, 7.5 * KILOGRAM);
}

#[test]
fn s24_5_square_millimeters() -> R {
    const MM2: Unit<kind::Area> = MILLIMETER.pow::<2>().named();
    let ctx = Context::new();
    let a = ctx.int(5) * MM2;
    // Not 5/1000: the factor is squared with the unit.
    assert_eq!(a.si(), &ctx.rational(5, 1_000_000));
    assert_eq!(a.show(MM2, 1)?, "5 mm²");
    Ok(())
}

#[test]
fn s25_several_values_one_after_the_other() -> R {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let f = Force::of(&m * &a)
        .subs(&m, &(ctx.int(10) * KILOGRAM))
        .subs(&a, &(ctx.rational(981, 100) * M_PER_S2));
    assert_eq!(f.show(NEWTON, 3)?, "98.1 N");
    Ok(())
}

#[test]
#[allow(non_snake_case)] // B is the symbol
fn s28_brake_only_above_90_km_per_h() -> R {
    let ctx = Context::new();
    quantities!(ctx; v: Velocity, B: Force);
    let limit = ctx.int(90) * KMH;
    let brake = Force::piecewise(&[(&B, &v.gt(&limit)), (&Force::zero(&ctx), &ctx.bool_true())])?;
    let at = |speed: i64| brake.subs(&v, &(ctx.int(speed) * KMH)).simplify();
    assert_eq!(at(100).si(), B.si());
    assert_eq!(at(80).si(), &ctx.zero());
    assert!(Force::piecewise(&[]).is_err());
    Ok(())
}

#[test]
fn s29_name_the_type_of_a_product() {
    fn impulse(m: &Mass, v: &Velocity) -> Times<Mass, Velocity> {
        m * v
    }
    struct Beam {
        length: Length,
        load: Per<Force, Length>,
    }
    let ctx = Context::new();
    let v = Velocity::of(ctx.int(3) * (METER / SECOND));
    let p = impulse(&(ctx.int(2) * KILOGRAM), &v);
    assert_eq!(p.to_string(), "6 [kg·m/s]");
    let beam = Beam {
        length: ctx.int(2) * METER,
        load: ctx.int(100) * (NEWTON / METER),
    };
    assert_eq!(Force::of(&beam.load * &beam.length).to_string(), "200 [N]");
    let (_, _): (Pow<Length, 4>, Sqrt<Area>) = (
        (ctx.int(1) * METER).pow::<4>(),
        (ctx.int(4) * SQUARE_METER).sqrt(),
    );
}

/// pint: `(Quantity(2, "cup") + Quantity(3, "tablespoon")).to("mL")`.
#[test]
fn s31_convert_a_recipe() {
    const CUP: Unit<kind::Volume> = US_FLUID_OUNCE.multiple("cup", 8, 1);
    const TABLESPOON: Unit<kind::Volume> = US_FLUID_OUNCE.multiple("tbsp", 1, 2);
    let milk = 2.0 * CUP + 3.0 * TABLESPOON;
    near_number(milk.in_unit(MILLILITER), 517.536_767_343_749_8);
    let oven = 350.0 * FAHRENHEIT;
    assert_eq!(format!("{:.1}", oven.in_unit(CELSIUS)), "176.7");
}

/// Consumption is the reciprocal of range per volume: `1 / x` first.
#[test]
fn s32_compare_6_l_per_100_km_with_40_mpg() {
    const L_PER_100KM: Unit<Dim2> = LITER.per(KILOMETER.multiple("(100 km)", 100, 1)).named();
    type Dim2 = <kind::Area as QuantityKind>::Dim;
    let car = 6.0 * L_PER_100KM;
    let american = 40.0 * (MILE / US_GALLON);
    near_number((1.0 / american).in_unit(L_PER_100KM), 5.880_364_583_333_331);
    assert!(car > 1.0 / american);
}

/// Money has no dimension of its own: a sum with another number is refused
/// by the name, a product is not checked.
#[test]
fn s33_an_electricity_bill() {
    quantity!(pub Money(MoneyKind): "EUR" = Ratio);
    const EUR: Unit<MoneyKind> = Unit::new("EUR", 1, 1);
    let price: Per<Money<f64>, Energy<f64>> = 0.30 * EUR / (1.0 * KILOWATT_HOUR);
    let bill = Money::of(price * (350.0 * KILOWATT_HOUR)) + 12.5 * EUR;
    assert_eq!(format!("{bill:.2}"), "117.50 EUR");
}

#[test]
fn s34_the_clock_of_the_standard_library() -> R {
    let t = Time::from(Duration::from_millis(2500));
    assert_eq!(t, 2.5 * SECOND);
    assert_eq!(Duration::try_from(1.5 * MINUTE)?, Duration::from_secs(90));
    for bad in [-1.0, f64::NAN, 1e300] {
        let e = Duration::try_from(bad * SECOND);
        assert!(matches!(e, Err(SymplexError::InvalidArgument { .. })));
    }
    Ok(())
}

#[test]
fn s35_density_flow_and_heat_capacity_are_there() {
    // Water in a pipe: Re = ρ·v·d/η.
    let rho = Density::of(1000.0 * (KILOGRAM / CUBIC_METER));
    let eta = DynamicViscosity::of(1e-3 * (PASCAL * SECOND));
    let v: Velocity<f64> = Velocity::of(2.0 * (METER / SECOND));
    let re = Ratio::of(rho * v * (5.0 * CENTIMETER) / eta);
    near_number(re.number(), 100_000.0);
    // The power to heat 0.1 kg/s of water by 10 K.
    let c = SpecificHeatCapacity::of(4184.0 * (JOULE / (KILOGRAM * KELVINS)));
    let flow = MassFlow::of(0.1 * (KILOGRAM / SECOND));
    let p = Power::of(flow * c * (10.0 * KELVINS));
    assert_eq!(p, 4184.0 * WATT);
}

#[test]
fn s36_a_result_that_nobody_named() {
    let bmi = 70.0 * KILOGRAM / (1.75 * METER).pow::<2>();
    assert_eq!(format!("{bmi:.2}"), "22.86 kg/m²");
}

#[test]
fn s37_three_digits_for_a_report() -> R {
    let ctx = Context::new();
    let area = Area::of((ctx.int(7) * METER).pow::<2>()).scaled(&ctx.pi());
    assert_eq!(area.show(SQUARE_METER, 3)?, "154 m²");
    assert_eq!(format!("{:.3}", si(&area) * SQUARE_METER), "153.938 m²");
    // A formula has no decimal: an error, not the formula.
    assert!(Length::symbol(&ctx, "l")?.show(METER, 3).is_err());
    Ok(())
}

#[test]
fn s38_equal_within_1e_9() {
    let f = Force::of(1.0 * KILOGRAM * (9.81 * M_PER_S2));
    assert!(f.is_close(9.81 * NEWTON, 1e-9), "{f}");
    assert!(!f.is_close(9.82 * NEWTON, 1e-9));
    let inf = f64::INFINITY * NEWTON;
    assert!(inf.is_close(inf, 1e-9) && !inf.is_close(f, 1e-9));
    assert!(!(f64::NAN * NEWTON).is_close(f, 1e-9));
}

#[test]
fn s39_derive_in_a_struct() -> Result<(), serde_json::Error> {
    #[derive(
        Debug, Default, Clone, Copy, PartialEq, PartialOrd, serde::Serialize, serde::Deserialize,
    )]
    struct Beam {
        length: Length<f64>,
        load: Force<f64>,
    }
    let none = Beam::default();
    assert_eq!(format!("{none:?}"), "Beam { length: 0 m, load: 0 N }");
    let beam = Beam {
        length: 5.0 * METER,
        load: 2.0 * KILONEWTON,
    };
    let text = serde_json::to_string(&beam)?;
    assert_eq!(
        text,
        r#"{"length":{"value":5.0,"unit":"m"},"load":{"value":2000.0,"unit":"N"}}"#
    );
    assert_eq!(serde_json::from_str::<Beam>(&text)?, beam);
    Ok(())
}
