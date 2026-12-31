//! Block 23 (0.65.0): lines through measurements, plots with units.
//! Every test names its oracle.

use std::time::Duration;

use symplex::errors::Degeneracy;
use symplex::num::Rational;
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};
use symplex::stats::data::from_f64;
use symplex::stats::regression::simple_linear_regression;

#[path = "../perf_assert/mod.rs"]
mod perf_assert;

const KMH: Unit<kind::Velocity> = KILOMETER.per(HOUR).named();

/// Pseudo-random numbers that are the same on every machine.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// From 0 to 1.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.unit()
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn is_near(a: f64, b: f64, relative: f64) -> bool {
    (a - b).abs() <= relative * a.abs().max(b.abs())
}

// ═══════════════════════════════════════════════════════════════════════════
// A line through measurements
// ═══════════════════════════════════════════════════════════════════════════

/// `scipy.stats.linregress` 1.18.1 on 200 tables, written with units by
/// `scripts/gen_linregress.py`: slope, value at zero, their errors, `rvalue`,
/// and the scatter of the residuals.  Times in ms to h, lengths in inches,
/// temperatures in K, °C and °F on either axis.
///
/// Slope and `rvalue` agree to 6e-16.  The two standard errors differ by up to
/// 1.6e-10, and that is SciPy's rounding: it computes `1 - r²`, and exact
/// fractions give the numbers of this library.
#[test]
fn every_line_is_that_of_scipy() {
    /// The numbers of one row, in the order of the file.
    macro_rules! fitted {
        ($X:ident, $Y:ident, $cells:expr) => {{
            let [_, xs, ys, unit_x, unit_y, ..] = $cells[..] else {
                panic!("{:?}", $cells)
            };
            let x = Column::<kind::$X>::parse(&format!("x [{unit_x}]"), xs.split(' ')).unwrap();
            let y = Column::<kind::$Y>::parse(&format!("y [{unit_y}]"), ys.split(' ')).unwrap();
            let fit = fit_line(&x, &y).unwrap();
            let zero = 0.0 * x.unit();
            let r = fit.r_squared().sqrt() * fit.slope().si().signum();
            [
                *fit.slope().si(),
                *fit.slope_error().si(),
                *fit.at(zero).si(),
                *fit.error_at(zero).si(),
                r,
                *fit.residual_error().si(),
            ]
        }};
    }
    let mut rows = 0;
    for line in include_str!("linregress.tsv")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let cells: Vec<&str> = line.split('\t').collect();
        let found = match cells[0] {
            "Time Length" => fitted!(Time, Length, cells),
            "Time Temperature" => fitted!(Time, Temperature, cells),
            "Temperature Resistance" => fitted!(Temperature, Resistance, cells),
            "Length Force" => fitted!(Length, Force, cells),
            "Volume Pressure" => fitted!(Volume, Pressure, cells),
            other => panic!("{other}"),
        };
        let wanted: Vec<f64> = cells[5..].iter().map(|c| c.parse().unwrap()).collect();
        // The largest number that the value at zero is a difference of.
        let size = found[2].abs().max(found[3]);
        for (i, (found, wanted)) in found.iter().zip(&wanted).enumerate() {
            let near =
                is_near(*found, *wanted, 1e-9) || (i == 2 && (found - wanted).abs() < 1e-9 * size);
            assert!(near, "number {i} of {line}: {found}, SciPy {wanted}");
        }
        rows += 1;
    }
    assert_eq!(rows, 200);
}

/// Oracle: the exact regression of the library, `simple_linear_regression`,
/// whose rational results are rounded once.  In units of factor 1 they are
/// the same numbers to the last bit, for numbers of every size.
#[test]
fn every_line_is_that_of_the_exact_regression() {
    let exact = |q: &Rational| {
        let (up, down) = (q.numer().to_string(), q.denom().to_string());
        let ratio: symplex::num::Rational = format!("{up}/{down}").parse().unwrap();
        ratio.to_f64()
    };
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    for case in 0..300 {
        let rows = 3 + random.below(12);
        let sizes = [1e-150, 1e-19, 1e-3, 1.0, 1e5, 1e9, 1e140];
        let (of_x, of_y) = (sizes[random.below(7)], sizes[random.below(7)]);
        // Far from zero in every third case, as times since 1970 are.
        let away = if case % 3 == 0 { 1e6 } else { 0.0 };
        let x: Vec<f64> = (0..rows)
            .map(|_| (away + random.between(-9.0, 9.0)) * of_x)
            .collect();
        let y: Vec<f64> = (0..rows)
            .map(|_| random.between(-9.0, 9.0) * of_y)
            .collect();
        let wanted = simple_linear_regression(&from_f64(&x).unwrap(), &from_f64(&y).unwrap());
        let wanted = wanted.unwrap();
        let fit = fit_line(&Column::new("x", METER, x), &Column::new("y", NEWTON, y)).unwrap();
        assert_eq!(
            *fit.intercept().si(),
            exact(&wanted.coefficients[0]),
            "{case}"
        );
        assert_eq!(*fit.slope().si(), exact(&wanted.coefficients[1]), "{case}");
        assert_eq!(fit.r_squared(), exact(&wanted.r_squared), "{case}");
        let ctx = Context::new();
        let errors = wanted.standard_errors(&ctx);
        let decimal = |e: &Ex| e.eval_f64().unwrap();
        assert!(
            is_near(*fit.intercept_error().si(), decimal(&errors[0]), 1e-14),
            "{case}"
        );
        assert!(
            is_near(*fit.slope_error().si(), decimal(&errors[1]), 1e-15),
            "{case}"
        );
        let scatter = decimal(&wanted.residual_standard_error(&ctx));
        assert!(
            is_near(*fit.residual_error().si(), scatter, 1e-15),
            "{case}"
        );
    }
}

/// A slope is made of differences.  The same measurements in °C, K and °F: one
/// line.  By hand: 12 K in 2 min, from 20 °C on.
#[test]
fn temperatures_have_one_slope_in_every_unit() {
    let t = Column::<kind::Time>::parse("t [min]", ["0", "1", "2"]).unwrap();
    let headers = ["T [°C]", "T [K]", "T [°F]"];
    let cells = [
        ["20", "26", "32"],
        ["293.15", "299.15", "305.15"],
        ["68", "78.8", "89.6"],
    ];
    for (header, cells) in headers.iter().zip(cells) {
        let y = Column::<kind::Temperature>::parse(header, cells).unwrap();
        let fit = fit_line(&t, &y).unwrap();
        let slope = fit.slope().in_unit(KELVINS / MINUTE);
        assert!(is_near(slope, 6.0, 1e-13), "{header}: {slope}");
        // A `Temperature`, on the scale of one's choice.
        assert!(
            is_near(fit.intercept().in_unit(CELSIUS), 20.0, 1e-13),
            "{header}"
        );
        assert!(
            is_near(fit.at(90.0 * SECOND).in_unit(FAHRENHEIT), 84.2, 1e-13),
            "{header}"
        );
        // Its error is a difference: 0 K, not 0 °C.
        let error: TemperatureDifference<f64> = fit.intercept_error();
        assert!(error.in_unit(KELVINS) < 1e-12, "{header}: {error}");
        assert!(is_near(fit.r_squared(), 1.0, 1e-15), "{header}");
    }
    // Over a temperature.  0 °C is the place that is asked for, in any unit.
    let ohm = Column::<kind::Resistance>::parse("R [ohm]", ["100", "119.4", "138.5"]).unwrap();
    let rows = [
        ["0", "50", "100"],
        ["273.15", "323.15", "373.15"],
        ["32", "122", "212"],
    ];
    for (header, cells) in headers.iter().zip(rows) {
        let x = Column::<kind::Temperature>::parse(header, cells).unwrap();
        let fit = fit_line(&x, &ohm).unwrap();
        let r0 = fit.at(0.0 * CELSIUS);
        assert!(is_near(*r0.si(), 100.05, 1e-13), "{header}: {r0}");
        let per_kelvin = fit.slope().in_unit(OHM / CELSIUS_DEGREES);
        assert!(is_near(per_kelvin, 0.385, 1e-13), "{header}: {per_kelvin}");
        // By hand, s·sqrt(1/n + x̄²/Sxx): the residuals are -0.05, 0.1, -0.05.
        let error = (0.015 * (1.0 / 3.0 + 2500.0 / 5000.0_f64)).sqrt();
        assert!(
            is_near(*fit.error_at(0.0 * CELSIUS).si(), error, 1e-9),
            "{header}"
        );
    }
}

/// Times since 1970 and a slope of 0.1 mm/s.  The sums in `f64` give
/// 0.10000000000000081 in the design trial and nothing useful here; exact
/// arithmetic by hand.
#[test]
fn numbers_far_from_zero_lose_nothing() {
    let start = 1_767_200_000.0;
    let x: Vec<f64> = (0..50).map(|i| start + f64::from(i)).collect();
    let y: Vec<f64> = (0..50).map(|i| 5000.0 + f64::from(i) * 0.125).collect();
    let fit = fit_line(
        &Column::new("t", SECOND, x),
        &Column::new("h", MILLIMETER, y),
    )
    .unwrap();
    assert_eq!(fit.slope().in_unit(MILLIMETER / SECOND), 0.125);
    assert_eq!(fit.r_squared(), 1.0);
    assert_eq!(*fit.residual_error().si(), 0.0);
    let later = fit.at((start + 100.0) * SECOND);
    assert!(is_near(later.in_unit(MILLIMETER), 5012.5, 1e-15), "{later}");
}

/// The refusals, each with what to do.
#[test]
fn a_line_that_is_none_is_refused() {
    let t = |values: &[f64]| Column::new("t", SECOND, values.to_vec());
    let s = |values: &[f64]| Column::new("s", KILOMETER, values.to_vec());
    let refusal = |x: &[f64], y: &[f64]| fit_line(&t(x), &s(y)).unwrap_err();

    let e = refusal(&[1.0, 2.0, 3.0], &[1.0, 2.0]).to_string();
    assert!(e.contains("`t [s]` has 3 rows, and `s [km]` has 2"), "{e}");
    let e = refusal(&[1.0, 2.0], &[1.0, 2.0]).to_string();
    assert!(e.contains("three rows or more, not 2"), "{e}");
    let e = refusal(&[1.0, 2.0, 3.0], &[1.0, f64::NAN, 2.0]).to_string();
    assert!(
        e.contains("row 2 below the header `s [km]`: NaN is no measurement"),
        "{e}"
    );
    let e = refusal(&[1.0, 2.0, f64::INFINITY], &[1.0, 2.0, 4.0]).to_string();
    assert!(e.contains("row 3 below the header `t [s]`"), "{e}");

    let e = refusal(&[0.1, 0.1, 0.1], &[1.0, 2.0, 3.0]);
    assert_eq!(e.degeneracy(), Some(Degeneracy::Collinear));
    assert!(
        e.to_string()
            .contains("every row of `t [s]` has the same number"),
        "{e}"
    );
    // Nearly constant is not constant.
    assert!(fit_line(&t(&[1.0, 1.0, 1.0 + f64::EPSILON]), &s(&[1.0, 2.0, 3.0])).is_ok());

    // A slope of 10³⁰⁰ per 10⁻³⁰⁰.
    let (x, y) = ([1e-300, 2e-300, 3e-300], [1e300, 2e300, 4e300]);
    let e = refusal(&x, &y);
    assert!(matches!(e, SymplexError::ComputationFailed { .. }), "{e}");
}

/// A sensor that always reads the same.  It was refused ("R² is a share of its
/// spread, and it has none"), and a program that fits one channel after another
/// stopped there.  By hand: slope and errors 0.  SciPy 1.18.1 has slope 0 and
/// `rvalue` NaN for `[2, 2, 2]`, and 0 with an error of 1.7e-17 for 0.1.
#[test]
fn a_calm_channel_has_a_line() {
    let t = Column::new("t", SECOND, vec![1.0, 2.0, 4.0]);
    for value in [2.0, 0.1, 0.0, -1e-9, 1e200] {
        let fit = fit_line(&t, &Column::new("R", OHM, vec![value; 3])).unwrap();
        assert_eq!((*fit.slope().si(), *fit.slope_error().si()), (0.0, 0.0));
        assert_eq!(*fit.intercept().si(), value);
        assert_eq!(*fit.at(1.0 * HOUR).si(), value);
        assert_eq!(*fit.error_at(1.0 * HOUR).si(), 0.0);
        assert_eq!(*fit.residual_error().si(), 0.0);
        assert!(fit.r_squared().is_nan());
    }
    let warm = Column::new("T", CELSIUS, vec![20.0; 3]);
    let fit = fit_line(&t, &warm).unwrap();
    assert!(is_near(fit.intercept().in_unit(CELSIUS), 20.0, 1e-13));
    // The channel and its line differ by the rounding from km/h to m/s and back:
    // no axis from 0.1 to 0.10000000000000002.
    let v = Column::new("v", KMH, vec![0.1; 3]);
    let line = fit_line(&t, &v).unwrap().fitted(&t);
    let picture = Picture::read(&plot_svg(&t, &[&v, &line]).unwrap());
    assert_eq!(
        labels(&picture.y_ticks),
        ["0.090", "0.095", "0.100", "0.105", "0.110"]
    );
}

/// The kinds of the results are types that a program can name, and a line can
/// be kept in a field.
#[test]
fn a_line_knows_its_kinds() {
    struct Spring {
        line: LineFit<kind::Length, kind::Force>,
    }
    let x = Column::<kind::Length>::parse("x [cm]", ["0", "1", "2", "3"]).unwrap();
    let f = Column::<kind::Force>::parse("F [N]", ["0.1", "2.1", "3.9", "6.1"]).unwrap();
    let spring = Spring {
        line: fit_line(&x, &f).unwrap(),
    };
    let k = Stiffness::of(spring.line.slope());
    // By hand: 1.98 N/cm.
    assert!(is_near(k.in_unit(NEWTON / CENTIMETER), 1.98, 1e-14), "{k}");
    let preload: Force<f64> = spring.line.intercept();
    assert!(is_near(*preload.si(), 0.08, 1e-13), "{preload}");
    let line: Column<kind::Force> = spring.line.fitted(&x);
    assert_eq!((line.header().as_str(), line.len()), ("line [N]", 4));
    assert!(is_near(line.values()[3], 6.02, 1e-14));
    let copy = spring.line;
    let text = format!("{copy:?}");
    assert!(
        text.starts_with("LineFit { rows: 4, slope: 19") && text.contains("kg/s²"),
        "{text}"
    );
}

/// 100,000 rows: 6.4 s through `simple_linear_regression` (release), which
/// keeps every residual as a fraction.
#[test]
fn a_hundred_thousand_rows() {
    let mut random = Random(77);
    let x: Vec<f64> = (0..100_000).map(|i| f64::from(i) / 10.0).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|x| 2.5 * x + 3.0 + random.between(-1.0, 1.0))
        .collect();
    let (x, y) = (Column::new("t", SECOND, x), Column::new("s", METER, y));
    // 24 ms in a release build.
    let timer = perf_assert::CpuTimer::start();
    let fit = fit_line(&x, &y).unwrap();
    timer.assert_within(Duration::from_secs(10), "a line through 100,000 rows");
    // The noise has the deviation 1/sqrt(3).
    assert!((fit.slope().si() - 2.5).abs() < 5.0 * fit.slope_error().si());
    assert!(is_near(
        *fit.residual_error().si(),
        1.0 / 3_f64.sqrt(),
        0.01
    ));
}

// ═══════════════════════════════════════════════════════════════════════════
// A formula as two columns
// ═══════════════════════════════════════════════════════════════════════════

/// Oracle: the formula with the place put in, `subs`, `eval_f64`, `in_unit`,
/// for formulas with a square, a sine, a root, a logarithm, an angle and
/// temperatures.
#[test]
fn a_sample_has_the_values_of_the_formula() -> Result<(), SymplexError> {
    macro_rules! check {
        ($f:expr, $var:expr, ($from:expr, $to:expr), $units:expr, $points:expr) => {{
            let (f, units, points, from, to): (_, _, usize, f64, f64) =
                ($f, $units, $points, $from, $to);
            let (x, y) = f
                .sample($var, from * units.0..=to * units.0, units, points)
                .unwrap();
            assert_eq!((x.len(), y.len()), (points, points));
            assert_eq!((x.values()[0], x.values()[points - 1]), (from, to), "{x:?}");
            for (row, (x, y)) in x.values().iter().zip(y.values()).enumerate() {
                let even = from + (to - from) * row as f64 / (points - 1) as f64;
                assert!((x - even).abs() <= 1e-14 * to, "{x} {even}");
                let place = $var.context_number(*(*x * units.0).si());
                let mut value = f.clone();
                value = value.rewrite(|e| e.subs($var.si(), &place));
                let wanted = value.eval_f64().unwrap().in_unit(units.1);
                let near = is_near(*y, wanted, 1e-12) || (y - wanted).abs() < 1e-12;
                assert!(near, "{f} at {x}: {y}, not {wanted}");
            }
        }};
    }
    /// A number as an expression in the context of a symbol.
    trait InContext {
        fn context_number(&self, value: f64) -> Ex;
    }
    impl<K: QuantityKind> InContext for Quantity<K> {
        fn context_number(&self, value: f64) -> Ex {
            self.si().context().from_f64(value).unwrap()
        }
    }

    let ctx = Context::new();
    quantities!(ctx; t: Time, v: Velocity, x: Length, phi: Angle);
    let g = ctx.rational(981, 100) * (METER / SECOND.pow::<2>());
    check!(
        &Length::of(&g * t.pow::<2>() / 2),
        &t,
        (0.0, 2.0),
        (SECOND, CENTIMETER),
        21
    );
    let way = Length::of(&v * (ctx.int(1) * SECOND) + v.pow::<2>() / (2 * &g));
    check!(&way, &v, (0.0, 100.0), (KMH, METER), 11);
    check!(&way, &v, (0.0, 60.0), (MILE / HOUR, FOOT), 13);
    check!(&phi.sin(), &phi, (0.0, 360.0), (DEGREE, PERCENT), 37);
    let period = Time::of((&x / &g).sqrt()).scaled(&(ctx.pi() * 2));
    check!(&period, &x, (0.0, 3.0), (FOOT, MILLISECOND), 10);
    let decades = (&x / (ctx.int(1) * MILLIMETER)).ln();
    check!(&decades, &x, (1.0, 9.0), (CENTIMETER, PERCENT), 9);

    // Cooling coffee, in °C over minutes and in °F.
    let (room, hot) = (ctx.int(20) * CELSIUS, ctx.int(70) * CELSIUS_DEGREES);
    let cup = &room + hot.scaled(&(-(&t / (ctx.int(20) * MINUTE)).number()).exp());
    check!(&cup, &t, (0.0, 60.0), (MINUTE, CELSIUS), 7);
    check!(&cup, &t, (0.0, 60.0), (MINUTE, FAHRENHEIT), 7);
    let (_, y) = cup
        .sample(&t, 0.0 * SECOND..=1.0 * HOUR, (MINUTE, CELSIUS), 4)
        .unwrap();
    // 20 + 70·exp(-1), by hand.
    assert!(
        is_near(y.values()[1], 45.751_560_882_000_96, 1e-14),
        "{y:?}"
    );
    assert_eq!(y.header(), "temperature [degC]");
    Ok(())
}

/// A range that ends where the formula ends, at p/q.  The end was rounded to 15
/// digits, also in metres, where nothing is converted: 0.666666666666667 for
/// 2/3, beyond the end, and the last row was NaN in 678 of these 1,711 ranges.
/// Oracle: the numbers that are written here.
#[test]
fn a_sample_ends_where_it_was_told() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; d: Length, b: Length);
    let root = Length::of(Area::of((&b - &d) * (ctx.int(1) * METER)).sqrt());
    let mut without_value = 0;
    for q in 1..60_i64 {
        for p in 1..q {
            let end = p as f64 / q as f64;
            let ratio = ctx.rational(p, q);
            let f = root.subs(&b, &(&ratio * METER));
            let (x, y) = f.sample(&d, 0.0 * METER..=end * METER, (METER, METER), 3)?;
            assert_eq!((x.values()[0], x.values()[2]), (0.0, end), "{p}/{q}");
            without_value += usize::from(y.values()[2].is_nan());
            // As a first number, and through a factor: the same quantity.
            let (x, _) = d.sample(&d, end * METER..=1.0 * METER, (METER, METER), 2)?;
            assert_eq!(x.values(), [end, 1.0]);
            for unit in [MILLIMETER, INCH, KILOMETER] {
                let b_there = &ratio * unit;
                let f = root.subs(&b, &b_there);
                let (x, y) = f.sample(&d, 0.0 * unit..=end * unit, (unit, METER), 3)?;
                let written = end * unit;
                assert_eq!((x.values()[2] * unit).si(), written.si(), "{p}/{q} {unit}");
                // 0.9 mm: 0.9 · 0.001 is more than 0.0009, and the root was NaN.
                if written.si() <= b_there.eval_f64()?.si() {
                    without_value += usize::from(y.values()[2].is_nan());
                }
            }
        }
    }
    assert_eq!(without_value, 0);
    Ok(())
}

/// The ends of the range are the numbers that were written, although 100 km/h
/// go through 27.7̄ m/s; the names; a value that is missing.
#[test]
fn what_a_sample_looks_like() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; v: Velocity, m: Mass, t: Time);
    let e = Energy::of(ctx.int(1200) * KILOGRAM * v.pow::<2>() / 2);
    for top in 1..=300 {
        let range = 0.0 * KMH..=f64::from(top) * KMH;
        let (x, _) = e.sample(&v, range, (KMH, KILOJOULE), 2).unwrap();
        assert_eq!(x.values(), [0.0, f64::from(top)]);
    }
    // 0.1 °C go through 273.25 K, and come back as 0.10000000000002274.
    let heat = TemperatureDifference::symbol(&ctx, "d")?;
    let place = Temperature::symbol(&ctx, "T")?;
    let double = heat.scaled(&ctx.int(2));
    for tenth in -500..=1500 {
        let from = f64::from(tenth) / 10.0;
        let (range, to) = (from * CELSIUS..=(from + 1.0) * CELSIUS, from + 1.0);
        let (x, _) = place.sample(&place, range, (CELSIUS, KELVIN), 2)?;
        assert!(
            x.values()[0] == from && is_near(x.values()[1], to, 1e-15),
            "{x:?}"
        );
        let (x, _) = place.sample(
            &place,
            from * FAHRENHEIT..=200.0 * FAHRENHEIT,
            (FAHRENHEIT, CELSIUS),
            2,
        )?;
        assert_eq!(x.values(), [from, 200.0]);
    }
    let (x, y) = double.sample(&heat, 0.1 * KELVINS..=0.7 * KELVINS, (KELVINS, KELVINS), 2)?;
    assert_eq!((x.values(), y.values()), (&[0.1, 0.7][..], &[0.2, 1.4][..]));

    let range = 0.0 * KMH..=50.0 * KMH;
    let (x, y) = e.sample(&v, range.clone(), (KMH, KILOJOULE), 3).unwrap();
    assert_eq!(
        (x.header().as_str(), y.header().as_str()),
        ("v [km/h]", "energy [kJ]")
    );
    // Without a name, and a kind of two words.
    let (_, y) = e
        .clone()
        .unnamed()
        .sample(&v, range.clone(), (KMH, JOULE), 3)
        .unwrap();
    assert_eq!(y.header(), "[J]");
    let rate = AngularVelocity::radians(&v / (ctx.int(1) * METER));
    let (_, y) = rate.sample(&v, range.clone(), (KMH, RPM), 3).unwrap();
    assert_eq!(y.title(), "angular velocity");
    // An unnamed range, and a constant.
    let (_, y) = (ctx.int(5) * METER)
        .sample(
            &v,
            1.0 * (METER / SECOND)..=2.0 * (METER / SECOND),
            (KMH, METER),
            2,
        )
        .unwrap();
    assert_eq!(y.values(), [5.0, 5.0]);

    // 1/v has no value at 0, and sqrt(v - 25 km/h) none below.
    let slow = Time::of(ctx.int(1) * KILOMETER / &v);
    let (_, y) = slow.sample(&v, range.clone(), (KMH, SECOND), 3).unwrap();
    assert!(!y.values()[0].is_finite() && y.values()[1..].iter().all(|y| y.is_finite()));

    let refusal = |r: Result<(Column<kind::Velocity>, Column<kind::Energy>), SymplexError>| {
        r.unwrap_err().to_string()
    };
    let e2 = Energy::of(&m * v.pow::<2>() / 2);
    assert!(matches!(
        e2.sample(&v, range.clone(), (KMH, JOULE), 3),
        Err(SymplexError::FreeSymbol { .. })
    ));
    let text = refusal(e.sample(&v, 50.0 * KMH..=0.0 * KMH, (KMH, JOULE), 3));
    assert!(
        text.contains("the range from 50 km/h to 0 km/h is empty"),
        "{text}"
    );
    let text = refusal(e.sample(&v, f64::NAN * KMH..=1.0 * KMH, (KMH, JOULE), 3));
    assert!(text.contains("the range from NaN km/h"), "{text}");
    for points in [0, 1, 1_000_001, usize::MAX] {
        let text = refusal(e.sample(&v, range.clone(), (KMH, JOULE), points));
        assert!(text.contains("from 2 to 1000000 points"), "{text}");
    }
    let twice = Velocity::of(&v * 2);
    let text = refusal(e.sample(&twice, range.clone(), (KMH, JOULE), 3));
    assert!(text.contains("`2*v` is not a symbol"), "{text}");
    let other = Context::new();
    let foreign = Velocity::symbol(&other, "v").unwrap();
    let text = refusal(e.sample(&foreign, range.clone(), (KMH, JOULE), 3));
    assert!(text.contains("different contexts"), "{text}");
    let root = (&v - ctx.int(100) * KMH) / (ctx.int(1) * KMH);
    let text = root.number().sqrt();
    let root = Ratio::from_si(text);
    let text = root
        .sample(&v, range, (KMH, PERCENT), 3)
        .unwrap_err()
        .to_string();
    assert!(
        text.contains("no real value between v = 0 and 50 km/h"),
        "{text}"
    );
    // A symbol that is not in the formula: the other one has no value.
    let e = e.sample(&t, 0.0 * SECOND..=1.0 * SECOND, (SECOND, JOULE), 2);
    assert!(matches!(e, Err(SymplexError::FreeSymbol { .. })));
    Ok(())
}

// ═══════════════════════════════════════════════════════════════════════════
// Plots
// ═══════════════════════════════════════════════════════════════════════════

/// What is on an SVG plot.
#[derive(Debug, Default)]
struct Picture {
    /// Each curve, piece by piece, in pixels.
    pieces: Vec<Vec<(f64, f64)>>,
    dots: Vec<(f64, f64)>,
    /// The labels of the ticks with their places.
    x_ticks: Vec<(f64, String)>,
    y_ticks: Vec<(f64, String)>,
    texts: Vec<String>,
}

fn attribute<'a>(line: &'a str, name: &str) -> &'a str {
    let start = line.find(&format!(" {name}=\"")).unwrap() + name.len() + 3;
    line[start..].split('"').next().unwrap()
}

fn number(line: &str, name: &str) -> f64 {
    attribute(line, name).parse().unwrap()
}

impl Picture {
    fn read(svg: &str) -> Self {
        let mut picture = Picture::default();
        for line in svg.lines().map(str::trim) {
            if line.starts_with("<polyline") {
                let point = |p: &str| {
                    let (x, y) = p.split_once(',').unwrap();
                    (x.parse().unwrap(), y.parse().unwrap())
                };
                let piece = attribute(line, "points").split(' ').map(point).collect();
                picture.pieces.push(piece);
            } else if line.starts_with("<circle") {
                picture.dots.push((number(line, "cx"), number(line, "cy")));
            } else if line.starts_with("<text") {
                let text = line
                    .split_once('>')
                    .unwrap()
                    .1
                    .strip_suffix("</text>")
                    .unwrap();
                let (x, y) = (number(line, "x"), number(line, "y"));
                match (attribute(line, "font-size"), line.contains("\"end\"")) {
                    ("10", true) => picture.y_ticks.push((y - 3.5, text.to_owned())),
                    ("10", false) => picture.x_ticks.push((x, text.to_owned())),
                    _ => picture.texts.push(text.to_owned()),
                }
            }
        }
        picture
    }

    /// From pixels back to the numbers of the axis, by its first and last tick.
    fn scale(ticks: &[(f64, String)]) -> impl Fn(f64) -> f64 {
        let value = |(at, label): &(f64, String)| (*at, label.parse::<f64>().unwrap());
        let ((a, low), (b, high)) = (value(&ticks[0]), value(&ticks[ticks.len() - 1]));
        move |at| low + (at - a) / (b - a) * (high - low)
    }
}

fn labels(ticks: &[(f64, String)]) -> Vec<&str> {
    ticks.iter().map(|(_, label)| label.as_str()).collect()
}

/// Random columns of all sizes, from charges of 10⁻¹⁹ C to 10¹² Pa: the
/// numbers read back from the picture against `in_unit`, to a pixel; two
/// labels are never the same, and they rise evenly.
#[test]
fn a_plot_says_its_numbers() {
    let mut random = Random(2311);
    for case in 0..400 {
        let rows = 2 + random.below(80);
        let size = 10_f64.powi(random.below(32) as i32 - 19);
        let away = [0.0, 0.0, 1.0, 40.0][random.below(4)] * size;
        let x: Vec<f64> = (0..rows).map(|i| i as f64 * 0.25).collect();
        let y: Vec<f64> = (0..rows)
            .map(|_| away + random.between(-1.0, 1.0) * size)
            .collect();
        let second: Vec<f64> = y.iter().map(|y| y / 1000.0 * 0.9).collect();
        let x = Column::new("t", MINUTE, x);
        let y = Column::new("p", PASCAL, y);
        // The second curve was measured in kPa and is drawn in Pa.
        let second = Column::new("q", KILOPASCAL, second);
        let svg = plot_svg(&x, &[&y, &second]).unwrap();
        assert!(!svg.contains("NaN") && !svg.contains("inf"), "{svg}");
        let picture = Picture::read(&svg);
        assert_eq!(picture.pieces.len(), 2);
        let (to_x, to_y) = (
            Picture::scale(&picture.x_ticks),
            Picture::scale(&picture.y_ticks),
        );
        let height = (to_y(60.0) - to_y(340.0)).abs();
        for (piece, wanted) in picture
            .pieces
            .iter()
            .zip([y.in_unit(PASCAL), second.in_unit(PASCAL)])
        {
            assert_eq!(piece.len(), rows);
            for ((at, up), (t, p)) in piece.iter().zip(x.values().iter().zip(wanted)) {
                let width = to_x(540.0) - to_x(60.0);
                assert!(
                    (to_x(*at) - t).abs() < width / 400.0,
                    "{case}: {} {t}",
                    to_x(*at)
                );
                assert!(
                    (to_y(*up) - p).abs() < height / 250.0,
                    "{case}: {} {p}",
                    to_y(*up)
                );
            }
        }
        assert_eq!(picture.dots.len(), if rows <= 60 { 2 * rows } else { 0 });
        for ticks in [&picture.x_ticks, &picture.y_ticks] {
            let values: Vec<f64> = ticks.iter().map(|(_, l)| l.parse().unwrap()).collect();
            let step = values[1] - values[0];
            assert!(step > 0.0 && ticks.len() >= 2, "{case}: {ticks:?}");
            for pair in values.windows(2) {
                assert!(is_near(pair[1] - pair[0], step, 1e-6), "{case}: {ticks:?}");
            }
        }
    }
}

/// 0 to 100 km/h has ticks at 0, 20, …, 100, not at 27.78 m/s, and the same
/// when the numbers come from m/s with a rounding; before, the ticks of
/// `to_svg` gave 100.00000000000001 an axis up to 120.
#[test]
fn the_ticks_are_round_in_the_unit_of_the_column() {
    let speeds = (0..=10).map(|i| Velocity::of(f64::from(i) / 0.36 * METER / (1.0 * SECOND)));
    let v = Column::from_quantities("v", KMH, speeds.map(|v| v * (1.0 + 1e-15)));
    let ways = v
        .iter()
        .map(|v| Length::of(v.pow::<2>() / (16.0 * (METER / SECOND.pow::<2>()))));
    let s = Column::from_quantities("s", METER, ways.collect::<Vec<_>>());
    let picture = Picture::read(&plot_svg(&v, &[&s]).unwrap());
    assert_eq!(
        labels(&picture.x_ticks),
        [
            "0", "10", "20", "30", "40", "50", "60", "70", "80", "90", "100"
        ]
    );
    assert_eq!(
        labels(&picture.y_ticks),
        ["0", "10", "20", "30", "40", "50"]
    );
    assert_eq!(picture.texts, ["v [km/h]", "s [m]"]);

    let axis = |values: &[f64]| {
        let x = Column::new("t", SECOND, (0..values.len()).map(|i| i as f64).collect());
        let y = Column::new("p", PASCAL, values.to_vec());
        let picture = Picture::read(&plot_svg(&x, &[&y]).unwrap());
        labels(&picture.y_ticks).join(" ")
    };
    // `to_svg` writes 1.0e5 at each of these.
    assert_eq!(
        axis(&[101_000.0, 101_325.0]),
        "101000 101050 101100 101150 101200 101250 101300 101350"
    );
    // And 5.6e-17 for the zero here.
    assert_eq!(axis(&[-0.5, 0.5]), "-0.6 -0.4 -0.2 0 0.2 0.4 0.6");
    assert_eq!(axis(&[0.0, 1.6e-19]), "0 5e-20 1.0e-19 1.5e-19 2.0e-19");
    assert_eq!(axis(&[0.0, 5e6]), "0 1e6 2e6 3e6 4e6 5e6");
    assert_eq!(
        axis(&[0.0012, 0.0015]),
        "0.00120 0.00125 0.00130 0.00135 0.00140 0.00145 0.00150"
    );
    assert_eq!(axis(&[20.0, 20.0]), "18 19 20 21 22");
    assert_eq!(axis(&[0.0, 0.0]), "-1.0 -0.5 0 0.5 1.0");
    // The labels were "-1 0 1" here, and "1 1 1 1" there.
    assert_eq!(
        axis(&[1e-300, 2e-300]),
        "1.0e-300 1.2e-300 1.4e-300 1.6e-300 1.8e-300 2.0e-300"
    );
    assert_eq!(axis(&[1.0, 1.0 + 1e-15]), "0.90 0.95 1.00 1.05 1.10");
    assert_eq!(axis(&[0.0, 5e-324]), "-1.0 -0.5 0 0.5 1.0");
}

/// Columns of every size that an `f64` has, wide, narrow and constant: labels
/// that differ and rise, and every point inside the frame.
#[test]
fn an_axis_for_every_size() {
    let mut columns = vec![
        vec![-1.7e308, 1.7e308],
        vec![0.0, 1.7e308],
        vec![1.75e308, 1.75e308],
        vec![-1.75e308, -1.75e308],
        // Nanoseconds since 1970, over a millisecond.
        vec![1.7672e18, 1.7672e18 + 1e6],
    ];
    for power in -323..=307 {
        let size: f64 = format!("1e{power}").parse().unwrap();
        for shape in [
            [1.0, 1.7],
            [1.0, 1.0],
            [0.0, 1.0],
            [-1.0, 1.0],
            [-1.3, -1.0],
        ] {
            columns.push(shape.map(|part| part * size).to_vec());
        }
        for apart in 1..=16 {
            columns.push(vec![size, size * (1.0 + 10_f64.powi(-apart))]);
        }
    }
    let x = Column::new("t", SECOND, vec![0.0, 1.0]);
    for values in columns {
        let y = Column::new("p", PASCAL, values);
        let svg = plot_svg(&x, &[&y]).unwrap();
        let picture = Picture::read(&svg);
        let numbers: Vec<f64> = labels(&picture.y_ticks)
            .iter()
            .map(|label| label.parse().unwrap())
            .collect();
        assert!(
            numbers.len() >= 2 && numbers.windows(2).all(|pair| pair[0] < pair[1]),
            "{y:?}: {numbers:?}"
        );
        for &(_, at) in &picture.dots {
            assert!((55.0..=345.0).contains(&at), "{y:?}: a dot at {at}");
        }
        assert_eq!(picture.dots.len(), 2, "{y:?}");
        // In characters, and on the other axis.
        let text = plot_text(&y, &Column::new("s", METER, vec![0.0, 1.0])).unwrap();
        assert!(!text.contains("NaN") && !text.contains("inf"), "{text}");
    }
}

/// A row without a number is a gap, on either axis, and a number between two
/// gaps has a dot.
#[test]
fn a_missing_value_is_a_gap() {
    let nan = f64::NAN;
    let x = Column::new("t", SECOND, (0..80).map(f64::from).collect());
    let mut y = vec![1.0; 80];
    (y[10], y[12], y[40]) = (nan, f64::INFINITY, nan);
    y[11] = 3.0;
    let y = Column::new("y", METER, y);
    let picture = Picture::read(&plot_svg(&x, &[&y]).unwrap());
    let lengths: Vec<usize> = picture.pieces.iter().map(Vec::len).collect();
    assert_eq!(lengths, [10, 1, 27, 39]);
    assert_eq!(picture.dots.len(), 1);
    assert_eq!(picture.pieces[1], picture.dots);

    let refusal = |x: &Column<kind::Time>, ys: &[&Column<kind::Length>]| {
        plot_svg(x, ys).unwrap_err().to_string()
    };
    assert!(refusal(&x, &[]).contains("there is no column to draw"));
    let short = Column::new("short", METER, vec![1.0]);
    let text = refusal(&x, &[&y, &short]);
    assert!(
        text.contains("`t [s]` has 80 rows, and `short [m]` has 1"),
        "{text}"
    );
    let t = Column::new("t", SECOND, vec![0.0, nan]);
    let text = refusal(&t, &[&Column::new("y", METER, vec![nan, 1.0])]);
    assert!(
        text.contains("no row has a number in both columns"),
        "{text}"
    );
    assert!(plot_svg(&t, &[&Column::new("y", METER, vec![2.0, 1.0])]).is_ok());
}

/// Measurements that are not in the order of `x` are dots, and the line through
/// them is a line.  Joined row by row they crossed the picture 29 times.
#[test]
fn what_is_joined() {
    let x: Vec<f64> = (0..70).map(|i| f64::from(i * 37 % 100)).collect();
    let y = x.iter().map(|x| 3.0 * x + (x * 7.0) % 5.0).collect();
    let (x, y) = (Column::new("I", AMPERE, x), Column::new("U", VOLT, y));
    let line = fit_line(&x, &y).unwrap().fitted(&x);
    let picture = Picture::read(&plot_svg(&x, &[&y, &line]).unwrap());
    // One more dot stands in the legend.
    assert_eq!((picture.pieces.len(), picture.dots.len()), (1, 71));
    let tikz = plot_tikz(&x, &[&y, &line]).unwrap();
    assert!(tikz.contains("[blue, thick, only marks, mark=*"), "{tikz}");
    assert!(tikz.contains("[red, thick, no markers]"), "{tikz}");

    // Falling is an order too; few rows have dots and a line.
    let x = Column::new("t", SECOND, vec![3.0, 2.0, f64::NAN, 1.0]);
    let y = Column::new("s", METER, vec![1.0, 5.0, 2.0, 1.0]);
    let picture = Picture::read(&plot_svg(&x, &[&y]).unwrap());
    assert_eq!((picture.pieces.len(), picture.dots.len()), (2, 3));
}

/// Units and titles are written with their own characters, and what XML and
/// LaTeX read as their own is escaped.  (That the file is well formed was
/// checked with Python's `xml.etree`.)
#[test]
fn labels_in_every_language() {
    let x = Column::<kind::Time>::parse("a<b & \"c\" --\u{1} d / us", ["1", "2"]).unwrap();
    let y = Column::<kind::Acceleration>::parse("50%_$x$ (m/s^2)", ["1", "2"]).unwrap();
    let svg = plot_svg(&x, &[&y]).unwrap();
    let picture = Picture::read(&svg);
    let wanted = ["a&lt;b &amp; &quot;c&quot; --  d / µs", "50%_$x$ (m/s²)"];
    assert_eq!(picture.texts, wanted);
    for comment in svg.split("<!--").skip(1) {
        let (inside, _) = comment.split_once("-->").unwrap();
        assert!(!inside.contains("--"), "{inside}");
    }
    let tikz = plot_tikz(&x, &[&y]).unwrap();
    assert!(
        tikz.contains(r"ylabel={50\%\_\$x\$ ($\mathrm{m}/\mathrm{s}^{2}$)}"),
        "{tikz}"
    );

    // Several curves: the kind at the axis, the titles in the legend.
    let z = y
        .clone()
        .with_title("a much longer title than the box had room for");
    let svg = plot_svg(&x, &[&y, &z]).unwrap();
    let texts = Picture::read(&svg).texts;
    assert_eq!(texts[0], "50%_$x$");
    assert_eq!(texts[1], z.title());
    assert_eq!(texts[3], "acceleration (m/s²)");
    let tikz = plot_tikz(&x, &[&y, &z]).unwrap();
    assert!(tikz.contains(r"\addlegendentry{50\%\_\$x\$}"), "{tikz}");

    // °C however it was written; a pure number has no brackets.
    let warm = Column::<kind::Temperature>::parse("oven [degC]", ["20", "180"]).unwrap();
    let share = Column::new("share", ONE, vec![0.5, 1.0]);
    assert_eq!(
        Picture::read(&plot_svg(&share, &[&warm]).unwrap()).texts,
        ["share", "oven [°C]"]
    );
    let tikz = plot_tikz(&share, &[&warm]).unwrap();
    assert!(
        tikz.contains("xlabel={share}") && !tikz.contains("addlegendentry"),
        "{tikz}"
    );
}

/// The plot in characters, looked at.
#[test]
fn a_plot_in_characters() {
    let t = Column::new("t", MINUTE, (0..=30).map(f64::from).collect());
    let p = t.values().iter().map(|t| 101_000.0 + 10.0 * t).collect();
    let text = plot_text(&t, &Column::new("p", PASCAL, p)).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0].trim(), "p [Pa] over t [min]");
    assert!(lines[2].starts_with("    101300 |"), "{text}");
    assert!(lines[12].starts_with("    101150 |"), "{text}");
    assert!(lines[22].starts_with("    101000 |"), "{text}");
    let below: Vec<&str> = lines[24].split_whitespace().collect();
    assert_eq!(below, ["0", "15", "30"], "{text}");
    // The middle between two ticks has the digit that it needs.
    let middle = |low: f64, high: f64| {
        let ends = Column::new("p", PASCAL, vec![low, high]);
        let text = plot_text(&Column::new("t", SECOND, vec![0.0, 1.0]), &ends).unwrap();
        let line = text.lines().nth(12).unwrap();
        line.split('|').next().unwrap().trim().to_owned()
    };
    assert_eq!(middle(0.0, 5e6), "2.5e6");
    assert_eq!(middle(1e6, 1.25e6), "1125000");
    assert_eq!(middle(0.0, 5.0), "2.5");
    assert_eq!(middle(0.0, 4.0), "2");
    assert_eq!(middle(-0.3, 0.0), "-0.15");
    // A small charge was a flat line: a range below 1e-15 counted as none.
    let q = Column::new("q", COULOMB, vec![1.6e-19, 3.2e-19, 4.8e-19]);
    let t = Column::new("t", SECOND, vec![0.0, 1.0, 2.0]);
    let text = plot_text(&t, &q).unwrap();
    let rows: Vec<usize> = (0..text.lines().count())
        .filter(|&i| {
            text.lines()
                .nth(i)
                .is_some_and(|l| l.contains("| ") && l.contains(['.', '/']) && i > 1)
        })
        .collect();
    assert!(rows.len() >= 3, "{text}");
}
