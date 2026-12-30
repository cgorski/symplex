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
    let q = (1 / &r).integrate_over(&r, &(ctx.int(1) * METER), &Length::infinity(&ctx));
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
    travels::<CompiledQuantity<(Mass<f64>,), kind::Force>>();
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

/// In a product a place counts from absolute zero, which the gas law needs,
/// and heating *by* 20 °C takes the difference.  This holds what the module
/// page says; with `CELSIUS` the first value is 1227 kJ (pint refuses it).
#[test]
fn a_temperature_in_a_product_counts_from_absolute_zero() {
    let c = 4186.0 * (JOULE / (KILOGRAM * CELSIUS));
    let by = Energy::of(1.0 * KILOGRAM * c * (20.0 * CELSIUS_DEGREES));
    assert!(by.is_close(83.72 * KILOJOULE, 1e-12), "{by}");
    let to = Energy::of(1.0 * KILOGRAM * c * (20.0 * CELSIUS));
    assert!(to.is_close(4186.0 * 293.15 * JOULE, 1e-12), "{to}");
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

