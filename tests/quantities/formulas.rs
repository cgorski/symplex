//! Block 23 (0.65.0): `dim!` on the new types.
//! Every test names its oracle.
//!
//! `dim!` is another way of writing the ordinary operators, so the oracle of
//! most tests is the same formula written with them.  A thousand random
//! formulas were compared like that, in both storages; here is one of every
//! shape.  What must not compile is `tests/ui_quantities/dim_*.rs`.
//!
//! The old `dim!` made quantities of `symplex::units`.

use symplex::dim;
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

/// One type and one value.
#[track_caller]
fn same<K: QuantityKind>(dim: Quantity<K>, operators: Quantity<K>) {
    assert_eq!(dim.si(), operators.si());
}

/// One type and the same bits.
#[track_caller]
fn same_bits<K: QuantityKind>(dim: Quantity<K, f64>, operators: Quantity<K, f64>) {
    assert_eq!(dim.si().to_bits(), operators.si().to_bits());
}

/// The example of the page of `dim!`.  Oracle: by hand, ½·2·3² = 9.
#[test]
fn the_example_of_the_page() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, v: Velocity, g: Acceleration, h: Length);
    let e = dim!(ctx, Energy: 1/2 * m * v^2 + m * g * h);
    assert_eq!(e.to_string(), "g*h*m + 1/2*m*v^2 [J]");

    let (m, v) = (2.0 * KILOGRAM, 3.0 * (METER / SECOND));
    assert_eq!(dim!(Energy: 1/2 * m * v^2), 9.0 * JOULE);
    Ok(())
}

/// Oracle: the operators.
#[test]
fn exact_formulas_are_the_operators() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, v: Velocity, l: Length, g: Acceleration, t: Time, k: Stiffness, b: Damping, th: Angle, n: Ratio, w: AngularVelocity);
    same(
        dim!(ctx, Force: -b * v - k * l),
        Force::of(-&b * &v - &k * &l),
    );
    same(
        dim!(ctx, Energy: m * v^2 / 2 + m * g * l),
        Energy::of(&m * v.pow::<2>() / 2 + &m * &g * &l),
    );
    same(
        dim!(ctx, Force: m * (g - 3 * l / t^2)),
        Force::of(&m * (&g - 3 * &l / t.pow::<2>())),
    );
    same(
        dim!(ctx, FractureToughness: m * g / l^2 * sqrt(l)),
        FractureToughness::of(&m * &g / l.pow::<2>() * l.sqrt()),
    );
    same(
        dim!(ctx, Torque: m * g * l * sin(th)),
        Torque::of(&m * &g * &l * th.sin()),
    );
    same(dim!(ctx, Ratio: 1 - n), 1 - &n);
    same(dim!(ctx, Ratio: n + 1/2), &n + ctx.rational(1, 2));
    same(
        dim!(ctx, Time: 3 / (2 * w)),
        Time::of(Ratio::from_si(ctx.int(3)) / (2 * &w)),
    );
    same(dim!(ctx, Angle: atan2(l, v * t)), l.atan2(&(&v * &t)));
    same(dim!(ctx, Ratio: exp(-w * t)), (-&w * &t).exp());
    same(dim!(ctx, Length: abs(l)), l.abs());
    Ok(())
}

/// Oracle: the operators, with the order of the operations that the formula
/// shows.
#[test]
fn fast_formulas_are_the_operators() {
    let (m, v, l) = (1.7 * KILOGRAM, 3.3 * (METER / SECOND), 0.7 * METER);
    let (g, t) = (1.0 * STANDARD_GRAVITY, 0.3 * SECOND);
    same_bits(
        dim!(Energy: m * v^2 / 2 + m * g * l),
        Energy::of(m * v.pow::<2>() / 2.0 + m * g * l),
    );
    same_bits(
        dim!(Power: 0.85 * m * v^3 / (1.5 * l)),
        Power::of(0.85 * m * v.pow::<3>() / (1.5 * l)),
    );
    same_bits(dim!(Length: l - v * t / 3), l - v * t / 3.0);
    same_bits(dim!(Time: sqrt(l / g)), Time::of((l / g).sqrt()));
    same_bits(dim!(Ratio: 1 - exp(-v * t / l)), 1.0 - (-v * t / l).exp());
    same_bits(dim!(Angle: atan2(l, v * t)), l.atan2(&(v * t)));
}

/// Why `dim!` is there: in Rust `1 / 2` is 0, and the operators take that 0
/// without a word; only `clippy` warns.  Oracle: by hand.
#[test]
#[allow(clippy::erasing_op)]
fn a_half_is_no_zero() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, v: Velocity);
    let operators = Energy::of(1 / 2 * &m * v.pow::<2>());
    assert_eq!(operators.to_string(), "0 [J]");
    let formula = dim!(ctx, Energy: 1/2 * m * v^2);
    assert_eq!(formula.to_string(), "1/2*m*v^2 [J]");
    Ok(())
}

/// `1/2` is a half, and a decimal is the fraction that it writes.  Oracle:
/// `fractions.Fraction("9.81")` = 981/100, `Fraction("59222.2415926796126")` =
/// 296111207963398063/5000000000000, and so on.
#[test]
fn exact_numbers() {
    let ctx = Context::new();
    let value = |q: Ratio| q.si().to_string();
    assert_eq!(value(dim!(ctx, Ratio: 1/2)), "1/2");
    assert_eq!(value(dim!(ctx, Ratio: 9.81)), "981/100");
    assert_eq!(value(dim!(ctx, Ratio: -0.5)), "-1/2");
    assert_eq!(value(dim!(ctx, Ratio: 2.)), "2");
    assert_eq!(value(dim!(ctx, Ratio: 1_000.000_1)), "10000001/10000");
    assert_eq!(value(dim!(ctx, Ratio: 1.5/0.3)), "5");
    assert_eq!(value(dim!(ctx, Ratio: 3 / -4)), "-3/4");
    assert_eq!(value(dim!(ctx, Ratio: 2 + 3 * 4)), "14");
    assert_eq!(value(dim!(ctx, Ratio: 2^10 - 2^20)), "-1047552");
    assert_eq!(value(dim!(ctx, Ratio: -2^2)), "-4");
    assert_eq!(
        value(dim!(ctx, Ratio: 59222.2415926796126)),
        "296111207963398063/5000000000000"
    );
    assert_eq!(
        value(dim!(ctx, Ratio: 0.000000000000000001 * 999999999999999999)),
        "999999999999999999/1000000000000000000"
    );
}

/// An `f64` in a formula is the one that the compiler reads in the same text.
/// `59222.2415926796126` as a quotient of two `f64` is the next number,
/// 59222.24159267962.  Oracle: Python, `float("59222.2415926796126")` =
/// 59222.24159267961, and the literals of Rust.
#[test]
fn fast_numbers_are_the_nearest() {
    let value = |q: Ratio<f64>| q.number();
    assert_eq!(value(dim!(Ratio: 59222.2415926796126)), 59222.24159267961);
    assert_eq!(
        value(dim!(Ratio: 64504259094901383.6)),
        6.4504259094901384e16
    );
    assert_eq!(value(dim!(Ratio: 0.1)), 0.1);
    assert_eq!(value(dim!(Ratio: 1/3)), 1.0 / 3.0);
    assert_eq!(value(dim!(Ratio: -2/7)), -2.0 / 7.0);
    assert_eq!(value(dim!(Ratio: 9007199254740993)), 9007199254740992.0);
    assert_eq!(value(dim!(Ratio: 0.000000000000000001)), 1e-18);
    assert_eq!(value(dim!(Ratio: 0)), 0.0);
}

/// A number beside a quantity keeps its name, as `2 * &w` does: a product with
/// a `Ratio` would be an unnamed 1/s, and no angular velocity without a word.
#[test]
fn a_number_keeps_the_name() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; w: AngularVelocity, f: Frequency);
    same(dim!(ctx, AngularVelocity: 2 * w - w / 3), 2 * &w - &w / 3);
    same(
        dim!(ctx, Frequency: 1.5 * f * 1/2),
        f.scaled(&ctx.rational(3, 4)),
    );
    let w = 3.0 * RADIAN_PER_SECOND;
    assert_eq!(dim!(AngularVelocity: w / 2 + 0.5 * w), w);
    Ok(())
}

/// Oracle: by hand, √−4³ = (2i)³ = −8i, where √((−4)³) would be 8i; and the
/// exact values of the other roots and powers.
#[test]
fn powers() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let x = Ratio::from_si(ctx.int(-4));
    let turned = dim!(ctx, Ratio: x^(3/2)).si().eval();
    assert_eq!(turned, (ctx.int(-8) * ctx.i_unit()).eval());

    let a = ctx.int(4) * SQUARE_METER;
    assert_eq!(dim!(ctx, Length: a^(1/2)).simplify().to_string(), "2 [m]");
    assert_eq!(dim!(ctx, Volume: a^1.5).simplify().to_string(), "8 [m³]");
    assert_eq!(
        dim!(ctx, Length: a^(-1/2) * a).simplify().to_string(),
        "2 [m]"
    );
    assert_eq!(dim!(ctx, Ratio: a^0).to_string(), "1");

    // A pure number may have any power.
    quantities!(ctx; t: Time, t0: Time, n: Ratio);
    same(
        dim!(ctx, Ratio: (1/2)^(t / t0)),
        Ratio::from_si(ctx.rational(1, 2).pow((&t / &t0).si())),
    );
    same(
        dim!(ctx, Ratio: (t / t0)^n * n^20 * n^(-1/3)),
        Ratio::from_si(
            (&t / &t0).si().pow(n.si()) * n.si().powi(20) * n.si().pow(&ctx.rational(-1, 3)),
        ),
    );
    // Oracle: Python, `2300**0.8` = 489.0826636630202.
    let re = 2300.0;
    let got = dim!(Ratio: re^0.8).number();
    assert!((got - 489.0826636630202).abs() < 1e-12 * got, "{got}");
    Ok(())
}

/// Oracle: the functions of the storage, which have tests of their own.
#[test]
fn every_function() {
    let ctx = Context::new();
    let x = Ratio::from_si(ctx.rational(5, 7));
    let y = 0.7;
    macro_rules! check {
        ($($f:ident)*) => { $(
            assert_eq!(dim!(ctx, Quantity<<kind::Ratio as QuantityKind>::Dim>: 1 * $f(x) * 1^0).si(), &x.si().$f());
            assert_eq!(dim!(Quantity<<kind::Ratio as QuantityKind>::Dim>: 1 * $f(y) * 1^0).number(), f64::$f(y));
        )* };
    }
    check!(sin cos tan exp ln sqrt abs asin acos atan sinh cosh tanh asinh atanh);
    assert_eq!(dim!(Ratio: acosh(2 * y)).number(), f64::acosh(1.4));
    assert_eq!(
        dim!(ctx, Ratio: acosh(2 * x)).si(),
        &ctx.rational(10, 7).acosh()
    );
}

/// A name is the variable of that name, whatever it is called, and it is
/// borrowed: a reference will do, and the variable is still there afterwards.
#[test]
fn names_are_the_variables_and_stay() -> Result<(), SymplexError> {
    fn area(ctx: &Context, r: &Length) -> Area {
        let pi = Ratio::from_si(ctx.pi());
        dim!(ctx, Area: pi * r^2)
    }
    let ctx = Context::new();
    #[allow(non_snake_case)]
    let (E, I) = (ctx.int(12) * VOLT, ctx.int(3) * AMPERE);
    assert_eq!(dim!(ctx, Resistance: E / I).to_string(), "4 [Ω]");
    assert_eq!(E.to_string(), "12 [V]");
    assert_eq!(area(&ctx, &(ctx.int(2) * METER)).to_string(), "4*pi [m²]");
    // A plain `f64` is a pure number, as beside the operators.
    let (eta, p) = (0.8, 5.0 * WATT);
    assert_eq!(dim!(Power: eta * p), eta * p);
    Ok(())
}

quantity!(pub Wear(WearKind) = Volume / Energy);
type FastWear = Quantity<WearKind, f64>;

/// The type before the colon: any kind, one of one's own, a type without a
/// parameter, an unnamed one, one with its storage.
#[test]
fn the_type_of_the_result() -> Result<(), SymplexError> {
    let (v, e) = (6.0 * CUBIC_METER, 2.0 * JOULE);
    let _: Wear<f64> = dim!(Wear: v / e);
    let _: Wear<f64> = dim!(FastWear: v / e);
    let _: Wear<f64> = dim!(Wear<f64>: v / e);
    let _: Wear<f64> = dim!(symplex::quantities::Quantity<WearKind>: v / e);
    let _: Times<Volume<f64>, Energy<f64>> = dim!(Times<Volume, Energy>: v * e);

    let ctx = Context::new();
    quantities!(ctx; t: Temperature, rise: TemperatureDifference);
    let _: Temperature = dim!(ctx, Temperature: t + rise / 2);
    let _: TemperatureDifference = dim!(ctx, TemperatureDifference: t - t);
    Ok(())
}

/// A formula in `dim!` causes no warning in the program of a user: the
/// parentheses of the generated code are not the user's.  Before, the first
/// form of the macro made "unnecessary parentheses around function argument".
#[deny(warnings, clippy::all)]
#[test]
fn no_warning() {
    let (l, w) = (2.0 * METER, 3.0 * METER);
    let a = dim!(Length: (l + w) / 2);
    let b = dim!(Length: l + w);
    let c = dim!(Length: -(l + w));
    assert_eq!(a, 2.5 * METER);
    assert_eq!(b + c, Length::ZERO);
}

/// `2m` in a formula was the number 2, without a word, also in `expr!`: the
/// compiler reads it as one token with a suffix.  Now it is refused
/// (`tests/ui_quantities/dim_number_with_a_suffix.rs`); with a `*` it is a
/// product.
#[test]
fn a_product_has_its_star() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass);
    same(dim!(ctx, Mass: 2*m), 2 * &m);
    Ok(())
}
