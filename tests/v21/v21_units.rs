//! 0.22 — every unit pinned to its defining factor, plus the methods of named
//! and unnamed exact quantities.  Written for the constructors of
//! `symplex::units` (`Length::miles(&e)`), moved in 0.65 to the units that
//! replaced them (`&e * MILE`); the labels are the old names.
//!
//! Each entry pins (a) the exact rational that one unit is in SI, (b) that
//! value against the *standard* definition as an `f64` at 1e-12, and (c)
//! linearity in a numeric and a symbolic argument.
//!
//! Factor sources (cited per table row; nothing below was computed by hand —
//! the rationals were reduced with sympy 1.14 `Rational` in
//! `symplex/.venv/bin/python`):
//!
//! * IYPA — International Yard and Pound Agreement (1959), reproduced in
//!   NIST SP 811 (2008) §B.6: 1 yd = 0.9144 m, 1 lb = 0.453 592 37 kg, exact.
//! * SP 811 — NIST Special Publication 811 (2008), Appendix B.8/B.9
//!   (conversion factors, "(exact)" marks).
//! * SI-9 — SI Brochure, 9th edition (BIPM 2019), Table 8 (min, h, d, °, ha,
//!   L, t, au, bar? — the non-SI units accepted for use with the SI).
//! * CGPM-3 (1901) g_n = 9.806 65 m/s²; CGPM-10 (1954) 1 atm = 101 325 Pa;
//!   Monaco 1929 hydrographic conference: 1 nautical mile = 1852 m.
//! * ISO 80000-5:2019 Annex: cal_th = 4.184 J; BTU_IT = 1055.055 852 62 J.
//! * UK Weights and Measures Act 1985, Sch. 1: 1 gallon = 4.546 09 L.

use std::f64::consts::{PI, TAU};

use symplex::num_bigint::BigInt;
use symplex::num_rational::BigRational;
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

// ═══════════════════════════════════════════════════════════════════════════
// Helpers
// ═══════════════════════════════════════════════════════════════════════════

/// `q` folded to a literal must be exactly `num/den` (any representative).
fn exact<K: QuantityKind>(q: &Quantity<K>, num: i64, den: i64, label: &str) {
    let ex = q.si().eval();
    let got = ex
        .as_rational()
        .unwrap_or_else(|| panic!("{label}: `{ex}` is not a rational literal"));
    let want = BigRational::new(BigInt::from(num), BigInt::from(den));
    assert_eq!(got, want, "{label}: got {got}, want {num}/{den}");
}

/// Relative closeness at 1e-12 (the "against the standard definition" check).
fn close(actual: f64, expected: f64, label: &str) {
    let scale = expected.abs().max(f64::MIN_POSITIVE);
    assert!(
        (actual - expected).abs() <= 1e-12 * scale,
        "{label}: got {actual:e}, expected {expected:e} (relative error {:e})",
        (actual - expected).abs() / scale
    );
}

/// One linear constructor: `name`, the constructor, the exact SI factor
/// `num/den` the crate must produce for one unit, and the standard
/// definition as an `f64`.
type Row<K> = (&'static str, fn(&Ex) -> Quantity<K>, (i64, i64), f64);

/// (a) exact factor, (b) f64 against the definition, (c) linearity in a
/// numeric (7) and a symbolic (`x`) argument.
fn check_linear<K: QuantityKind>(ctx: &Context, rows: &[Row<K>]) {
    let one = ctx.int(1);
    let seven = ctx.int(7);
    let x = ctx.symbol("x");
    for &(name, ctor, (num, den), def) in rows {
        exact(&ctor(&one), num, den, name);
        close(
            ctor(&one).si().eval_f64().expect(name),
            def,
            &format!("{name} vs definition"),
        );
        exact(&ctor(&seven), 7 * num, den, &format!("7 {name}"));
        let want = &x * &ctx.rational(num, den);
        assert_eq!(
            ctor(&x).si().equals(&want),
            Some(true),
            "{name}: symbolic argument should scale to `{want}`, got `{}`",
            ctor(&x).si()
        );
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// The factors against their definitions
// ═══════════════════════════════════════════════════════════════════════════

/// The exact factors that the others are made of (SP 811 §B.6/B.8, CGPM,
/// ISO 80000-5).
#[test]
fn base_factors_match_their_definitions() {
    let ctx = Context::new();
    let one = ctx.int(1);
    exact(&(&one * INCH), 127, 5000, "IYPA: 1 in = 0.0254 m");
    exact(&(&one * POUND), 45_359_237, 100_000_000, "IYPA");
    exact(&(&one * STANDARD_GRAVITY), 980_665, 100_000, "CGPM-3 1901");
    exact(&(&one * CALORIE), 4184, 1000, "ISO 80000-5");
    exact(&(&one * ATMOSPHERE), 101_325, 1, "CGPM-10 1954");
    exact(&(&one * NAUTICAL_MILE), 1852, 1, "Monaco 1929");
    exact(
        &(&one * ASTRONOMICAL_UNIT),
        149_597_870_700,
        1,
        "IAU 2012 B2",
    );
    exact(&(&one * BTU), 52_752_792_631, 50_000_000, "1055.05585262 J");
    exact(&(&one * IMPERIAL_GALLON), 454_609, 100_000_000, "4.54609 L");
}

/// Every derived factor recomputed from the base ones in `BigRational`
/// (sympy: e.g. `33000*12*Rational(254,10000)*lb*g_n/60` =
/// 37284993579113511/50000000000000).
#[test]
fn derived_factors_recompute_from_the_base_ones() {
    let ctx = Context::new();
    let n = BigInt::from;
    let r = |num: i64, den: i64| BigRational::new(n(num), n(den));
    let inch = r(254, 10_000);
    let lb = r(45_359_237, 100_000_000);
    let g_n = r(980_665, 100_000);
    let ft = &inch * n(12);
    let yd = &ft * n(3);
    let mi = &ft * n(5280);
    let lbf = &lb * &g_n;
    let gal = &inch * &inch * &inch * n(231);
    let cases: [(BigRational, AnyUnit); 25] = [
        (ft.clone(), FOOT.into()),
        (yd.clone(), YARD.into()),
        (mi.clone(), MILE.into()),
        (&yd * n(2), FATHOM.into()),
        (lbf.clone(), POUND_FORCE.into()),
        (g_n.clone(), KILOGRAM_FORCE.into()),
        (&ft * &lbf * n(33_000) / n(60), HORSEPOWER.into()),
        (&g_n * n(75), METRIC_HORSEPOWER.into()),
        (&lbf / (&inch * &inch), PSI.into()),
        (r(101_325, 760), TORR.into()),
        (&ft * &lbf, FOOT_POUND.into()),
        (gal.clone(), US_GALLON.into()),
        (&gal / n(4), US_QUART.into()),
        (&gal / n(8), US_PINT.into()),
        (&gal / n(128), US_FLUID_OUNCE.into()),
        (&gal / n(256), US_TABLESPOON.into()),
        (&lb / n(16), OUNCE.into()),
        (&lb * n(2000), SHORT_TON.into()),
        (&lb * n(2240), LONG_TON.into()),
        (&lb / n(7000), GRAIN.into()),
        (&lbf / &ft, SLUG.into()),
        (r(1852, 3600), KNOT.into()),
        (&mi / n(3600), (MILE / HOUR).into()),
        (r(1, 100_000), DYNE.into()),
        (r(1, 10_000_000), ERG.into()),
    ];
    for (computed, unit) in cases {
        let stored = unit.factor(&ctx);
        assert_eq!(stored.as_rational(), Some(computed), "{unit}");
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Length [m]
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn length_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Length>(
        &ctx,
        &[
            ("meters", |x: &Ex| x * METER, (1, 1), 1.0),
            ("kilometers", |x: &Ex| x * KILOMETER, (1000, 1), 1e3),
            ("centimeters", |x: &Ex| x * CENTIMETER, (1, 100), 1e-2),
            ("millimeters", |x: &Ex| x * MILLIMETER, (1, 1000), 1e-3),
            ("micrometers", |x: &Ex| x * MICROMETER, (1, 1_000_000), 1e-6),
            // IYPA / SP 811 B.8: 1 in = 2.54 cm (exact)
            ("inches", |x: &Ex| x * INCH, (127, 5000), 0.0254),
            // SP 811 B.8: 1 ft = 0.3048 m (exact)
            ("feet", |x: &Ex| x * FOOT, (381, 1250), 0.3048),
            // IYPA: 1 yd = 0.9144 m (exact)
            ("yards", |x: &Ex| x * YARD, (1143, 1250), 0.9144),
            // SP 811 B.8: 1 mi (international) = 1609.344 m (exact)
            ("miles", |x: &Ex| x * MILE, (201_168, 125), 1609.344),
            // Monaco 1929 / SP 811 B.8: 1 nmi = 1852 m (exact)
            (
                "nautical_miles",
                |x: &Ex| x * NAUTICAL_MILE,
                (1852, 1),
                1852.0,
            ),
            // 1 fathom = 2 yd = 1.8288 m on the international yard; SP 811 B.8
            // lists the *US survey* fathom 1.828 804 m (differs by 2 ppm) —
            // the crate documents the international definition.
            ("fathoms", |x: &Ex| x * FATHOM, (1143, 625), 1.8288),
            // SP 811 B.8: 1 mil = 0.001 in = 2.54e-5 m (exact)
            ("mils", |x: &Ex| x * THOU, (127, 5_000_000), 2.54e-5),
        ],
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Mass [kg]
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn mass_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Mass>(
        &ctx,
        &[
            ("kilograms", |x: &Ex| x * KILOGRAM, (1, 1), 1.0),
            ("grams", |x: &Ex| x * GRAM, (1, 1000), 1e-3),
            ("milligrams", |x: &Ex| x * MILLIGRAM, (1, 1_000_000), 1e-6),
            // SI-9 Table 8: 1 t = 10³ kg
            ("tonnes", |x: &Ex| x * TONNE, (1000, 1), 1e3),
            // IYPA: 1 lb = 0.453 592 37 kg (exact)
            (
                "pounds",
                |x: &Ex| x * POUND,
                (45_359_237, 100_000_000),
                0.45359237,
            ),
            // SP 811 B.8: 1 oz (avdp) = lb/16 = 2.834 952 3125e-2 kg (exact)
            (
                "ounces",
                |x: &Ex| x * OUNCE,
                (45_359_237, 1_600_000_000),
                0.028349523125,
            ),
            // SP 811 B.8: 1 short ton = 2000 lb = 907.184 74 kg (exact)
            (
                "short_tons",
                |x: &Ex| x * SHORT_TON,
                (45_359_237, 50_000),
                907.18474,
            ),
            // SP 811 B.8: 1 long ton = 2240 lb = 1016.046 9088 kg (exact)
            (
                "long_tons",
                |x: &Ex| x * LONG_TON,
                (317_514_659, 312_500),
                1016.0469088,
            ),
            // SP 811 B.8: 1 grain = lb/7000 = 6.479 891e-5 kg (exact)
            (
                "grains",
                |x: &Ex| x * GRAIN,
                (6_479_891, 100_000_000_000),
                6.479891e-5,
            ),
            // SP 811 B.8: 1 slug = 1 lbf·s²/ft = 14.593 902 937 206 36 kg
            (
                "slugs",
                |x: &Ex| x * SLUG,
                (8_896_443_230_521, 609_600_000_000),
                14.593902937206364,
            ),
        ],
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Time [s]
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn time_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Time>(
        &ctx,
        &[
            ("seconds", |x: &Ex| x * SECOND, (1, 1), 1.0),
            ("milliseconds", |x: &Ex| x * MILLISECOND, (1, 1000), 1e-3),
            (
                "microseconds",
                |x: &Ex| x * MICROSECOND,
                (1, 1_000_000),
                1e-6,
            ),
            (
                "nanoseconds",
                |x: &Ex| x * NANOSECOND,
                (1, 1_000_000_000),
                1e-9,
            ),
            // SI-9 Table 8: min = 60 s, h = 3600 s, d = 86 400 s
            ("minutes", |x: &Ex| x * MINUTE, (60, 1), 60.0),
            ("hours", |x: &Ex| x * HOUR, (3600, 1), 3600.0),
            ("days", |x: &Ex| x * DAY, (86_400, 1), 86_400.0),
        ],
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Angle [rad] — π-valued factors are checked symbolically
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn angle_radians_is_identity() {
    let ctx = Context::new();
    check_linear::<kind::Angle>(&ctx, &[("radians", |x: &Ex| x * RADIAN, (1, 1), 1.0)]);
}

/// SI-9 Table 8: 1° = (π/180) rad.
#[test]
fn angle_degrees_is_pi_over_180() {
    let ctx = Context::new();
    let one = ctx.int(1);
    let want = &ctx.pi() / 180;
    assert_eq!((&one * DEGREE).si().equals(&want), Some(true));
    close((&one * DEGREE).si().eval_f64().unwrap(), PI / 180.0, "1°");
    // 180° = π rad exactly.
    assert_eq!((ctx.int(180) * DEGREE).si().equals(&ctx.pi()), Some(true));
}

/// 1 revolution = 2π rad.
#[test]
fn angle_revolutions_is_two_pi() {
    let ctx = Context::new();
    let one = ctx.int(1);
    let want = 2 * &ctx.pi();
    assert_eq!((&one * REVOLUTION).si().equals(&want), Some(true));
    close((&one * REVOLUTION).si().eval_f64().unwrap(), TAU, "1 rev");
    // Half a revolution is π.
    let half = ctx.rational(1, 2);
    assert_eq!((&half * REVOLUTION).si().equals(&ctx.pi()), Some(true));
}

// ═══════════════════════════════════════════════════════════════════════════
// Velocity [m/s]
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn velocity_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Velocity>(
        &ctx,
        &[
            (
                "meters_per_second",
                |x: &Ex| Velocity::of(x * (METER / SECOND)),
                (1, 1),
                1.0,
            ),
            // 1 km/h = 1000/3600 m/s = 5/18 m/s (SP 811 B.8: 2.777 778e-1)
            (
                "kilometers_per_hour",
                |x: &Ex| Velocity::of(x * (KILOMETER / HOUR)),
                (5, 18),
                5.0 / 18.0,
            ),
            // SP 811 B.8: 1 mi/h = 0.447 04 m/s (exact)
            (
                "miles_per_hour",
                |x: &Ex| Velocity::of(x * (MILE / HOUR)),
                (1397, 3125),
                0.44704,
            ),
            // SP 811 B.8: 1 knot = 1852/3600 m/s = 0.514 444 … m/s
            ("knots", |x: &Ex| x * KNOT, (463, 900), 463.0 / 900.0),
            // SP 811 B.8: 1 ft/s = 0.3048 m/s (exact)
            (
                "feet_per_second",
                |x: &Ex| Velocity::of(x * (FOOT / SECOND)),
                (381, 1250),
                0.3048,
            ),
        ],
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Force [N]
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn force_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Force>(
        &ctx,
        &[
            ("newtons", |x: &Ex| x * NEWTON, (1, 1), 1.0),
            ("kilonewtons", |x: &Ex| x * KILONEWTON, (1000, 1), 1e3),
            // SP 811 B.8: 1 lbf = 4.448 221 615 260 5 N (exact: lb × g_n)
            (
                "pound_force",
                |x: &Ex| x * POUND_FORCE,
                (8_896_443_230_521, 2_000_000_000_000),
                4.4482216152605,
            ),
            // SP 811 B.8: 1 kgf = 9.806 65 N (exact)
            (
                "kilogram_force",
                |x: &Ex| x * KILOGRAM_FORCE,
                (196_133, 20_000),
                9.80665,
            ),
            // SP 811 B.8: 1 dyn = 1e-5 N (exact)
            ("dynes", |x: &Ex| x * DYNE, (1, 100_000), 1e-5),
        ],
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Energy [J]
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn energy_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Energy>(
        &ctx,
        &[
            ("joules", |x: &Ex| x * JOULE, (1, 1), 1.0),
            ("kilojoules", |x: &Ex| x * KILOJOULE, (1000, 1), 1e3),
            // SP 811 B.8: 1 kW·h = 3.6e6 J (exact)
            (
                "kilowatt_hours",
                |x: &Ex| x * KILOWATT_HOUR,
                (3_600_000, 1),
                3.6e6,
            ),
            // ISO 80000-5 / SP 811 B.8: 1 cal_th = 4.184 J (exact)
            ("calories", |x: &Ex| x * CALORIE, (523, 125), 4.184),
            ("kilocalories", |x: &Ex| x * KILOCALORIE, (4184, 1), 4184.0),
            // SP 811 B.8: 1 Btu_IT = 1.055 055 852 62e3 J (exact)
            (
                "btu",
                |x: &Ex| x * BTU,
                (52_752_792_631, 50_000_000),
                1055.05585262,
            ),
            // SP 811 B.8: 1 erg = 1e-7 J (exact)
            ("ergs", |x: &Ex| x * ERG, (1, 10_000_000), 1e-7),
            // SP 811 B.8: 1 ft·lbf = 1.355 817 948 331 400 4 J (ft × lbf, exact)
            (
                "foot_pounds",
                |x: &Ex| x * FOOT_POUND,
                (3_389_544_870_828_501, 2_500_000_000_000_000),
                1.3558179483314003,
            ),
        ],
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Power [W]
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn power_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Power>(
        &ctx,
        &[
            ("watts", |x: &Ex| x * WATT, (1, 1), 1.0),
            ("kilowatts", |x: &Ex| x * KILOWATT, (1000, 1), 1e3),
            ("megawatts", |x: &Ex| x * MEGAWATT, (1_000_000, 1), 1e6),
            // SP 811 B.8: 1 hp (550 ft·lbf/s) = 745.699 871 582 270 22 W
            (
                "horsepower",
                |x: &Ex| x * HORSEPOWER,
                (37_284_993_579_113_511, 50_000_000_000_000),
                745.6998715822702,
            ),
            // SP 811 B.8: 1 hp (metric) = 75 kgf·m/s = 735.498 75 W (exact)
            (
                "metric_horsepower",
                |x: &Ex| x * METRIC_HORSEPOWER,
                (588_399, 800),
                735.49875,
            ),
        ],
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Electrical: Voltage [V], Current [A], Resistance [Ω]
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn voltage_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Voltage>(
        &ctx,
        &[
            ("volts", |x: &Ex| x * VOLT, (1, 1), 1.0),
            ("millivolts", |x: &Ex| x * MILLIVOLT, (1, 1000), 1e-3),
            ("kilovolts", |x: &Ex| x * KILOVOLT, (1000, 1), 1e3),
        ],
    );
}

#[test]
fn current_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Current>(
        &ctx,
        &[
            ("amperes", |x: &Ex| x * AMPERE, (1, 1), 1.0),
            ("milliamperes", |x: &Ex| x * MILLIAMPERE, (1, 1000), 1e-3),
            (
                "microamperes",
                |x: &Ex| x * MICROAMPERE,
                (1, 1_000_000),
                1e-6,
            ),
        ],
    );
}

#[test]
fn resistance_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Resistance>(
        &ctx,
        &[
            ("ohms", |x: &Ex| x * OHM, (1, 1), 1.0),
            ("milliohms", |x: &Ex| x * MILLIOHM, (1, 1000), 1e-3),
            ("kilohms", |x: &Ex| x * KILOOHM, (1000, 1), 1e3),
            ("megohms", |x: &Ex| x * MEGOHM, (1_000_000, 1), 1e6),
        ],
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Pressure [Pa]
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn pressure_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Pressure>(
        &ctx,
        &[
            ("pascals", |x: &Ex| x * PASCAL, (1, 1), 1.0),
            ("kilopascals", |x: &Ex| x * KILOPASCAL, (1000, 1), 1e3),
            ("megapascals", |x: &Ex| x * MEGAPASCAL, (1_000_000, 1), 1e6),
            // SI-9 Table 8: 1 bar = 10⁵ Pa
            ("bars", |x: &Ex| x * BAR, (100_000, 1), 1e5),
            // CGPM-10 1954: 1 atm = 101 325 Pa (exact)
            (
                "atmospheres",
                |x: &Ex| x * ATMOSPHERE,
                (101_325, 1),
                101_325.0,
            ),
            // SP 811 B.8: 1 psi = lbf/in² = 6894.757 293 168 362 Pa
            (
                "psi",
                |x: &Ex| x * PSI,
                (8_896_443_230_521, 1_290_320_000),
                6894.757293168362,
            ),
            // SP 811 B.8: 1 torr = 101 325/760 Pa = 133.322 368 421 05 Pa
            // (NB: the conventional mmHg, 133.322 387 415 Pa, is a different
            // unit; the crate exposes torr only.)
            ("torr", |x: &Ex| x * TORR, (20_265, 152), 133.32236842105263),
        ],
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Frequency [Hz]
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn frequency_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Frequency>(
        &ctx,
        &[
            ("hertz", |x: &Ex| x * HERTZ, (1, 1), 1.0),
            ("kilohertz", |x: &Ex| x * KILOHERTZ, (1000, 1), 1e3),
            ("megahertz", |x: &Ex| x * MEGAHERTZ, (1_000_000, 1), 1e6),
            ("gigahertz", |x: &Ex| x * GIGAHERTZ, (1_000_000_000, 1), 1e9),
            // 1 r/min = 1/60 Hz (SP 811 B.8: 1.666 667e-2 Hz)
            (
                "rpm",
                |x: &Ex| (x * RPM).to_frequency(),
                (1, 60),
                1.0 / 60.0,
            ),
            ("bpm", |x: &Ex| x * BPM, (1, 60), 1.0 / 60.0),
        ],
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Temperature [K] — affine scales
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn temperature_kelvins_is_identity_and_rankine_is_five_ninths() {
    let ctx = Context::new();
    check_linear::<kind::Temperature>(
        &ctx,
        &[
            ("kelvins", |x: &Ex| x * KELVIN, (1, 1), 1.0),
            // SP 811 B.8: T/K = T/°R × 5/9
            ("from_rankine", |x: &Ex| x * RANKINE, (5, 9), 5.0 / 9.0),
        ],
    );
}

/// SI-9 §2.3.1 footnote / SP 811 B.8: T/K = t/°C + 273.15.
#[test]
fn temperature_from_celsius_offsets_by_273_15() {
    let ctx = Context::new();
    exact(&(ctx.int(0) * CELSIUS), 5463, 20, "0 °C");
    exact(&(ctx.int(100) * CELSIUS), 7463, 20, "100 °C");
    exact(&(ctx.rational(-27_315, 100) * CELSIUS), 0, 1, "−273.15 °C");
}

/// SP 811 B.8: T/K = (t/°F + 459.67) / 1.8.
#[test]
fn temperature_from_fahrenheit_is_affine_five_ninths() {
    let ctx = Context::new();
    exact(&(ctx.int(32) * FAHRENHEIT), 5463, 20, "32 °F");
    exact(&(ctx.int(212) * FAHRENHEIT), 7463, 20, "212 °F");
    exact(&(ctx.int(0) * FAHRENHEIT), 45_967, 180, "0 °F");
    close(
        (ctx.int(0) * FAHRENHEIT).si().eval_f64().unwrap(),
        255.37222222222223,
        "0 °F",
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Torque, Momentum, MagneticFlux, Damping — SI-only identity constructors
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn torque_newton_meters_is_identity() {
    let ctx = Context::new();
    check_linear::<kind::Torque>(
        &ctx,
        &[(
            "newton_meters",
            |x: &Ex| Torque::of(x * (NEWTON * METER)),
            (1, 1),
            1.0,
        )],
    );
}

#[test]
fn momentum_kilogram_meters_per_second_is_identity() {
    let ctx = Context::new();
    check_linear::<kind::Momentum>(
        &ctx,
        &[(
            "kilogram_meters_per_second",
            |x: &Ex| Momentum::of(x * (KILOGRAM * METER / SECOND)),
            (1, 1),
            1.0,
        )],
    );
}

#[test]
fn magnetic_flux_webers_is_identity() {
    let ctx = Context::new();
    check_linear::<kind::MagneticFlux>(&ctx, &[("webers", |x: &Ex| x * WEBER, (1, 1), 1.0)]);
}

#[test]
fn damping_newton_seconds_per_meter_is_identity() {
    let ctx = Context::new();
    check_linear::<kind::Damping>(
        &ctx,
        &[(
            "newton_seconds_per_meter",
            |x: &Ex| Damping::of(x * (NEWTON * SECOND / METER)),
            (1, 1),
            1.0,
        )],
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Acceleration [m/s²]
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn acceleration_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Acceleration>(
        &ctx,
        &[
            (
                "meters_per_second_squared",
                |x: &Ex| Acceleration::of(x * (METER / SECOND.pow::<2>())),
                (1, 1),
                1.0,
            ),
            // CGPM-3 1901: g_n = 9.806 65 m/s² (exact)
            (
                "standard_gravity",
                |x: &Ex| x * STANDARD_GRAVITY,
                (196_133, 20_000),
                9.80665,
            ),
            // SP 811 B.8: 1 ft/s² = 0.3048 m/s² (exact)
            (
                "feet_per_second_squared",
                |x: &Ex| Acceleration::of(x * (FOOT / SECOND.pow::<2>())),
                (381, 1250),
                0.3048,
            ),
        ],
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Area [m²]
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn area_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Area>(
        &ctx,
        &[
            ("square_meters", |x: &Ex| x * SQUARE_METER, (1, 1), 1.0),
            (
                "square_kilometers",
                |x: &Ex| Area::of(x * (KILOMETER.pow::<2>())),
                (1_000_000, 1),
                1e6,
            ),
            (
                "square_centimeters",
                |x: &Ex| Area::of(x * (CENTIMETER.pow::<2>())),
                (1, 10_000),
                1e-4,
            ),
            // SI-9 Table 8: 1 ha = 10⁴ m²
            ("hectares", |x: &Ex| x * HECTARE, (10_000, 1), 1e4),
        ],
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Volume [m³]
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn volume_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Volume>(
        &ctx,
        &[
            ("cubic_meters", |x: &Ex| x * CUBIC_METER, (1, 1), 1.0),
            // SI-9 Table 8: 1 L = 10⁻³ m³
            ("liters", |x: &Ex| x * LITER, (1, 1000), 1e-3),
            ("milliliters", |x: &Ex| x * MILLILITER, (1, 1_000_000), 1e-6),
            // SP 811 B.8: 1 gal (US) = 231 in³ = 3.785 411 784e-3 m³ (exact)
            (
                "us_gallons",
                |x: &Ex| x * US_GALLON,
                (473_176_473, 125_000_000_000),
                3.785411784e-3,
            ),
            // SP 811 B.8: 1 qt (US liquid) = gal/4 = 9.463 529 46e-4 m³ (exact)
            (
                "us_quarts",
                |x: &Ex| x * US_QUART,
                (473_176_473, 500_000_000_000),
                9.46352946e-4,
            ),
            // SP 811 B.8: 1 pt (US liquid) = gal/8 = 4.731 764 73e-4 m³ (exact)
            (
                "us_pints",
                |x: &Ex| x * US_PINT,
                (473_176_473, 1_000_000_000_000),
                4.73176473e-4,
            ),
            // SP 811 B.8: 1 fl oz (US) = gal/128 = 2.957 352 956 25e-5 m³ (exact)
            (
                "us_fluid_ounces",
                |x: &Ex| x * US_FLUID_OUNCE,
                (473_176_473, 16_000_000_000_000),
                2.95735295625e-5,
            ),
            // UK W&M Act 1985: 1 gal (UK) = 4.546 09 L (exact)
            (
                "imperial_gallons",
                |x: &Ex| x * IMPERIAL_GALLON,
                (454_609, 100_000_000),
                4.54609e-3,
            ),
            // SP 811 B.8: 1 tablespoon = fl oz/2 = 1.478 676 478 125e-5 m³ (exact)
            (
                "us_tablespoons",
                |x: &Ex| x * US_TABLESPOON,
                (473_176_473, 32_000_000_000_000),
                1.478676478125e-5,
            ),
        ],
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// AngularVelocity [rad/s]
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn angular_velocity_radians_per_second_is_identity() {
    let ctx = Context::new();
    check_linear::<kind::AngularVelocity>(
        &ctx,
        &[(
            "radians_per_second",
            |x: &Ex| x * RADIAN_PER_SECOND,
            (1, 1),
            1.0,
        )],
    );
}

/// 1 r/min = 2π/60 rad/s = π/30 rad/s.
#[test]
fn angular_velocity_rpm_is_pi_over_30() {
    let ctx = Context::new();
    let one = ctx.int(1);
    let want = &ctx.pi() / 30;
    assert_eq!((&one * RPM).si().equals(&want), Some(true));
    close((&one * RPM).si().eval_f64().unwrap(), PI / 30.0, "1 rpm");
    // 60 rpm = 2π rad/s.
    assert_eq!(
        (ctx.int(60) * RPM).si().equals(&(2 * &ctx.pi())),
        Some(true)
    );
}

/// 1 °/s = π/180 rad/s.
#[test]
fn angular_velocity_degrees_per_second_is_pi_over_180() {
    let ctx = Context::new();
    let one = ctx.int(1);
    let want = &ctx.pi() / 180;
    assert_eq!(
        AngularVelocity::radians(&one * (DEGREE / SECOND))
            .si()
            .equals(&want),
        Some(true)
    );
    close(
        AngularVelocity::radians(&one * (DEGREE / SECOND))
            .si()
            .eval_f64()
            .unwrap(),
        PI / 180.0,
        "1 °/s",
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Charge [C], Capacitance [F], Inductance [H]
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn charge_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Charge>(
        &ctx,
        &[
            ("coulombs", |x: &Ex| x * COULOMB, (1, 1), 1.0),
            // 1 mA·h = 1e-3 A × 3600 s = 3.6 C (exact)
            (
                "milliampere_hours",
                |x: &Ex| x * MILLIAMPERE_HOUR,
                (18, 5),
                3.6,
            ),
            // SP 811 B.8: 1 A·h = 3600 C (exact)
            ("ampere_hours", |x: &Ex| x * AMPERE_HOUR, (3600, 1), 3600.0),
        ],
    );
}

#[test]
fn capacitance_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Capacitance>(
        &ctx,
        &[
            ("farads", |x: &Ex| x * FARAD, (1, 1), 1.0),
            ("microfarads", |x: &Ex| x * MICROFARAD, (1, 1_000_000), 1e-6),
            (
                "nanofarads",
                |x: &Ex| x * NANOFARAD,
                (1, 1_000_000_000),
                1e-9,
            ),
            (
                "picofarads",
                |x: &Ex| x * PICOFARAD,
                (1, 1_000_000_000_000),
                1e-12,
            ),
        ],
    );
}

#[test]
fn inductance_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Inductance>(
        &ctx,
        &[
            ("henrys", |x: &Ex| x * HENRY, (1, 1), 1.0),
            ("millihenrys", |x: &Ex| x * MILLIHENRY, (1, 1000), 1e-3),
            ("microhenrys", |x: &Ex| x * MICROHENRY, (1, 1_000_000), 1e-6),
        ],
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Stiffness [N/m], Dimensionless
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn stiffness_constructors_pin_their_factors() {
    let ctx = Context::new();
    check_linear::<kind::Stiffness>(
        &ctx,
        &[
            (
                "newtons_per_meter",
                |x: &Ex| Stiffness::of(x * (NEWTON / METER)),
                (1, 1),
                1.0,
            ),
            (
                "kilonewtons_per_meter",
                |x: &Ex| Stiffness::of(x * (KILONEWTON / METER)),
                (1000, 1),
                1e3,
            ),
        ],
    );
}

#[test]
fn dimensionless_percent_and_per_mille() {
    let ctx = Context::new();
    check_linear::<kind::Ratio>(
        &ctx,
        &[
            ("percent", |x: &Ex| x * PERCENT, (1, 100), 1e-2),
            ("per_mille", |x: &Ex| x * PER_MILLE, (1, 1000), 1e-3),
        ],
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Cross-unit identities — the factors must compose
// ═══════════════════════════════════════════════════════════════════════════

/// 1 psi × 1 in² = 1 lbf; 1 ft·lbf = 1 ft × 1 lbf; 1 hp = 550 ft·lbf/s;
/// 1 slug × 1 ft/s² = 1 lbf — all exact in the crate's rationals.
#[test]
fn imperial_factors_compose_exactly() {
    let ctx = Context::new();
    let one = ctx.int(1);
    let inch = (&one * INCH).si().clone();
    let psi = (&one * PSI).si().clone();
    let lbf = (&one * POUND_FORCE).si().clone();
    let ft = (&one * FOOT).si().clone();
    let ftlbf = (&one * FOOT_POUND).si().clone();
    let hp = (&one * HORSEPOWER).si().clone();
    let slug = (&one * SLUG).si().clone();
    let ft_s2 = Acceleration::of(&one * (FOOT / SECOND.pow::<2>()))
        .si()
        .clone();
    assert_eq!((&psi * &inch * &inch).eval().equals(&lbf), Some(true));
    assert_eq!((&ft * &lbf).eval().equals(&ftlbf), Some(true));
    assert_eq!((&ftlbf * 550).eval().equals(&hp), Some(true));
    assert_eq!((&slug * &ft_s2).eval().equals(&lbf), Some(true));
}

/// 1 US gallon = 4 qt = 8 pt = 128 fl oz = 256 tbsp = 231 in³, exact.
#[test]
fn us_customary_volumes_compose_exactly() {
    let ctx = Context::new();
    let one = ctx.int(1);
    let gal = (&one * US_GALLON).si().clone();
    let inch = (&one * INCH).si().clone();
    for (n, ex) in [
        (4, &one * US_QUART),
        (8, &one * US_PINT),
        (128, &one * US_FLUID_OUNCE),
        (256, &one * US_TABLESPOON),
    ] {
        assert_eq!(
            (ex.si() * n).eval().equals(&gal),
            Some(true),
            "{n} × {ex:?} = 1 gal"
        );
    }
    assert_eq!(
        (inch.powi(3) * 231).eval().equals(&gal),
        Some(true),
        "231 in³ = 1 gal"
    );
    // 1 imperial gallon = 4.54609 L = 1.200 949 925 504 855 US gallons
    // (sympy: float(Rational(454609, 10**8) / (231 * Rational(254, 10**4)**3))).
    close(
        (&one * IMPERIAL_GALLON).si().eval_f64().unwrap() / gal.eval_f64().unwrap(),
        1.200949925504855,
        "UK gal / US gal",
    );
}

/// 1 kcal = 1000 cal_th, 1 Btu_IT = 1055.05585262/4.184 cal_th, 1 kW·h =
/// 3.6 MJ, 1 hp·h = 2 684 519.537 696 172 79 J (SP 811 B.8: 2.684 520e6).
#[test]
fn energy_factors_compose_exactly() {
    let ctx = Context::new();
    let one = ctx.int(1);
    let cal = (&one * CALORIE).si().clone();
    let kcal = (&one * KILOCALORIE).si().clone();
    assert_eq!((&cal * 1000).eval().equals(&kcal), Some(true));
    let kwh = (&one * KILOWATT_HOUR).si().clone();
    let kw_times_h = (&one * KILOWATT).si().clone() * (&one * HOUR).si().clone();
    assert_eq!(kw_times_h.eval().equals(&kwh), Some(true));
    // sympy: Rational(37284993579113511, 50000000000000) * 3600
    let hp_h: Energy = Energy::of((&one * HORSEPOWER) * (&one * HOUR));
    exact(
        &hp_h,
        335_564_942_212_021_599,
        125_000_000_000,
        "1 hp·h in J",
    );
    close(
        hp_h.si().eval_f64().unwrap(),
        2_684_519.537696173,
        "1 hp·h in J",
    );
}

/// 1 knot = 1 nmi/h and 1 mph = 1 mi/h exactly.
#[test]
fn speed_factors_compose_exactly() {
    let ctx = Context::new();
    let one = ctx.int(1);
    let hour = (&one * HOUR).si().clone();
    let knot = (&one * KNOT).si().clone();
    let mph = Velocity::of(&one * (MILE / HOUR)).si().clone();
    assert_eq!(
        (&knot * &hour).eval().equals((&one * NAUTICAL_MILE).si()),
        Some(true)
    );
    assert_eq!((&mph * &hour).eval().equals((&one * MILE).si()), Some(true));
    // 1 kn ≈ 1.150 779 mph (SP 811 B.8 gives kn → 1.852 km/h).
    close(
        knot.eval_f64().unwrap() / mph.eval_f64().unwrap(),
        1852.0 / 1609.344,
        "kn / mph",
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Named-type forwarding methods generated by `define_quantity!`
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn named_type_simplify_full_and_rational_collapse_a_ratio() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    // (x² − 1)/(x − 1) → x + 1
    let e = Length::from_si(((x.powi(2) - 1) / &(&x - 1)).clone());
    let want = &x + 1;
    assert_eq!(e.rewrite(|e| e.simplify()).si().equals(&want), Some(true));
    assert_eq!(
        e.rewrite(|e| e.simplify_rational()).si().equals(&want),
        Some(true)
    );
    assert_eq!(e.rewrite(|e| e.cancel(&x)).si().equals(&want), Some(true));
}

#[test]
fn named_type_simplify_trig_uses_pythagoras() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let e = Ratio::from_si(x.sin().powi(2) + x.cos().powi(2));
    assert_eq!(
        e.rewrite(|e| e.simplify_trig()).si().equals(&ctx.int(1)),
        Some(true)
    );
}

#[test]
fn named_type_simplify_powers_merges_exponents() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let e = Area::from_si(x.powi(2) * x.powi(3));
    assert_eq!(
        e.rewrite(|e| e.simplify_powers()).si().equals(&x.powi(5)),
        Some(true)
    );
}

#[test]
fn named_type_expand_trig_and_trig_combine_round_trip() {
    let ctx = Context::new();
    let (a, b) = (ctx.symbol("a"), ctx.symbol("b"));
    let e = Ratio::from_si((&a + &b).sin());
    let expanded = e.rewrite(|e| e.expand_trig());
    let want = &a.sin() * &b.cos() + &a.cos() * &b.sin();
    assert_eq!(expanded.si().equals(&want), Some(true));
    // sin(a)cos(b) → ½[sin(a+b) + sin(a−b)]
    let prod = Ratio::from_si((a.sin() * &b.cos()).clone());
    let combined = prod.rewrite(|e| e.trig_combine());
    let want_c = &(&(&a + &b).sin() + &(&a - &b).sin()) / 2;
    assert_eq!(combined.si().equals(&want_c), Some(true));
}

#[test]
fn named_type_expand_log_and_log_combine_round_trip() {
    let ctx = Context::new();
    let (a, b) = (
        ctx.symbol_with("a", &[Assumption::Positive]).unwrap(),
        ctx.symbol_with("b", &[Assumption::Positive]).unwrap(),
    );
    let e = Ratio::from_si((&a * &b).ln());
    let want = &a.ln() + &b.ln();
    assert_eq!(e.rewrite(|e| e.expand_log()).si().equals(&want), Some(true));
    let back = Ratio::from_si(want).rewrite(|e| e.log_combine());
    assert_eq!(back.si().equals(&(&a * &b).ln()), Some(true));
}

#[test]
fn named_type_factor_collect_together_partial_fractions() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    // factor: x² − 1 = (x − 1)(x + 1)
    let f = Energy::from_si(x.powi(2) - 1).rewrite(|e| e.factor(&x));
    assert_eq!(f.si().equals(&(&(&x - 1) * &(&x + 1))), Some(true));
    // collect: x·a + x·b → x·(a + b) — checked by structure: one term.
    let (a, b) = (ctx.symbol("a"), ctx.symbol("b"));
    let c = Force::from_si(((&x * &a) + &(&x * &b)).clone()).rewrite(|e| e.collect(&x));
    assert_eq!(c.si().term_count(), 1);
    assert_eq!(c.si().equals(&(&x * &(&a + &b))), Some(true));
    // together: 1/x + 1/(x+1) = (2x + 1)/(x(x+1))
    let t = Time::from_si(((1 / &x) + &(1 / &(&x + 1))).clone()).rewrite(|e| e.together());
    let want_t = &(2 * &x + 1) / &(&x * &(&x + 1));
    assert_eq!(t.si().equals(&want_t), Some(true));
    // partial_fractions inverts together.
    let pf = Time::from_si(want_t).rewrite(|e| e.partial_fractions(&x));
    assert_eq!(pf.si().term_count(), 2);
    assert_eq!(pf.si().equals(&(&(1 / &x) + &(1 / &(&x + 1)))), Some(true));
}

#[test]
fn named_type_rationalize_denom_clears_sqrt2() {
    let ctx = Context::new();
    let e = Length::from_si(1 / &ctx.int(2).sqrt()).rewrite(|e| e.rationalize_denom());
    // 1/√2 = √2/2
    let want = &ctx.int(2).sqrt() / 2;
    assert_eq!(e.si().equals(&want), Some(true));
    // The denominator is now rational: numerator/denominator split has
    // denominator 2.
    assert!(!format!("{}", e.si()).contains("/sqrt"), "{}", e.si());
}

#[test]
fn named_type_free_symbols_term_count_count_ops_is_zero_equals() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    let e = Velocity::from_si((x.sin() + &(&y * 2)).clone());
    let mut fs: Vec<String> = e
        .si()
        .free_symbols()
        .iter()
        .map(|s| s.to_string())
        .collect();
    fs.sort();
    assert_eq!(fs, ["x", "y"]);
    assert_eq!(e.si().term_count(), 2);
    // sin + Mul + Add
    assert_eq!(e.si().count_ops(), 3);
    assert_ne!(e.si().is_zero(), Some(true));
    assert_eq!(Velocity::from_si(&x - &x).si().is_zero(), Some(true));
    assert!(e.equals(&Velocity::from_si((&y * 2) + &x.sin())).is_true());
    assert!(!e.equals(&Velocity::from_si(x.sin())).is_true());
}

#[test]
fn named_type_eval_f64_with_and_eval_decimal() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    let e = Power::from_si(((&x * &x) + &y).clone());
    assert_eq!(e.si().eval_f64_with(&[(&x, 3), (&y, 4)]).unwrap(), 13.0);
    // 1/8 exactly.
    assert_eq!(
        (ctx.rational(1, 8) * WATT).si().eval_decimal(10).unwrap(),
        "0.125"
    );
    // √2 to 20 digits: 1.4142135623730950488 (mpmath.sqrt(2) at 20 dp).
    assert_eq!(
        Power::from_si(ctx.int(2).sqrt())
            .si()
            .eval_decimal(20)
            .unwrap(),
        "1.4142135623730950488"
    );
}

/// The dimensions stand with the symbols since 0.64; `checked_from_ex` wanted
/// a map of names.
#[test]
fn named_type_try_from_ex_rejects_wrong_dimension() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let product = m.si() * a.si();
    let ok = Force::try_from_ex(&product)?;
    assert_eq!(ok.to_string(), "a*m [N]");
    let err = Energy::try_from_ex(&product).unwrap_err().to_string();
    assert!(err.contains("energy") && err.contains("force"), "{err}");
    Ok(())
}

#[test]
fn named_type_add_sub_neg_scalar_ownership_variants() {
    let ctx = Context::new();
    let a = ctx.int(3) * METER;
    let b = ctx.int(4) * METER;
    let x = ctx.symbol("x");
    exact(&(&a + &b), 7, 1, "&a + &b");
    exact(&(&a + b.clone()), 7, 1, "&a + b");
    exact(&(a.clone() + &b), 7, 1, "a + &b");
    exact(&(a.clone() + b.clone()), 7, 1, "a + b");
    exact(&(&a - &b), -1, 1, "&a - &b");
    exact(&(a.clone() - b.clone()), -1, 1, "a - b");
    exact(&(-a.clone()), -3, 1, "-a");
    exact(&(-&a), -3, 1, "-&a");
    exact(&(a.clone() * 5), 15, 1, "a * 5");
    exact(&(&a * 5), 15, 1, "&a * 5");
    exact(&(5 * a.clone()), 15, 1, "5 * a");
    exact(&(5 * &a), 15, 1, "5 * &a");
    exact(&(a.clone() / 2), 3, 2, "a / 2");
    // Scaling by a symbolic pure number: named as one, since 0.62 (`&a * &x`
    // with a raw expression `x` kept the type of `a` whatever `x` was).
    let k = Ratio::from_si(x.clone());
    let scaled = dim!(ctx, Length: a * k);
    assert_eq!(scaled.si().equals(&(3 * &x)), Some(true));
    let scaled = dim!(ctx, Length: k * a);
    assert_eq!(scaled.si().equals(&(3 * &x)), Some(true));
}

#[test]
fn named_type_display_debug_dim_strings_and_zero() {
    let ctx = Context::new();
    let f = ctx.rational(3, 2) * NEWTON;
    assert_eq!(format!("{f}"), "3/2 [N]");
    assert_eq!(format!("{f:?}"), "3/2 [N]");
    assert_eq!(f.kind_name(), Some("Force"));
    assert_eq!(Force::zero(&ctx).si().is_zero(), Some(true));
    assert_eq!(
        format!("{}", Torque::symbol(&ctx, "tau").unwrap()),
        "tau [N·m]"
    );
}

#[test]
fn named_type_cross_dimension_from_impls() {
    let ctx = Context::new();
    let f = ctx.int(50) * HERTZ;
    // ω = 2πf in both directions (0.60.1; both impls kept the value before): 50 Hz is
    // 100π rad/s, and back.
    let w: AngularVelocity = f.to_angular_velocity();
    assert_eq!(
        w.si().eval(),
        (ctx.int(100) * ctx.pi()).eval(),
        "Frequency → AngularVelocity"
    );
    let f2: Frequency = w.to_frequency();
    exact(&f2, 50, 1, "AngularVelocity → Frequency");
    // f = ω/(2π) (0.60.1; the value was re-tagged before): 420 rpm = 14π rad/s is 7 Hz.
    let f3 = (ctx.int(420) * RPM).to_frequency();
    exact(&f3, 7, 1, "from_angular_velocity");
    let e = ctx.int(9) * JOULE;
    let t: Torque = Torque::of(e.clone().unnamed());
    exact(&t, 9, 1, "Energy → Torque");
    let e2: Energy = Energy::of(t.unnamed());
    exact(&e2, 9, 1, "Torque → Energy");
    exact(&Torque::of(e.unnamed()), 9, 1, "from_energy");
    exact(
        &Angle::of((ctx.int(50) * PERCENT).unnamed()),
        1,
        2,
        "from_dimensionless",
    );
}

// ═══════════════════════════════════════════════════════════════════════════
// Quantities without a name: the same methods (`Qty<D>` had copies of them)
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn unnamed_map_applies_the_closure_and_keeps_the_dimension() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let q = Length::from_si((&x + 1).powi(2)).unnamed();
    let m = q.rewrite(|e| e.expand());
    let want = &(&x.powi(2) + &(2 * &x)) + 1;
    assert_eq!(m.si().equals(&want), Some(true));
    // The one kind of this dimension.
    assert_eq!(m.kind_name(), Some("Length"));
    assert_eq!(m.to_string(), "x^2 + 2*x + 1 [m]");
}

#[test]
fn unnamed_simplify_expand_eval_forward_to_ex() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let q = Mass::from_si(&(&x + 1) * &(&x - 1)).unnamed();
    let want = &x.powi(2) - 1;
    assert_eq!(q.rewrite(|e| e.expand()).si().equals(&want), Some(true));
    assert_eq!(q.rewrite(|e| e.simplify()).si().equals(&want), Some(true));
    // eval folds sin(π) → 0.
    let s = Mass::from_si(&ctx.pi().sin() + &ctx.int(2)).unnamed();
    exact(&s.rewrite(|e| e.eval()), 2, 1, "sin(π) + 2");
    exact(&s.rewrite(|e| e.subs(&ctx.pi(), &ctx.int(0))), 2, 1, "π→0");
}

#[test]
fn unnamed_simplify_trig_powers_rational_forward_to_ex() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let t = Ratio::from_si(x.sin().powi(2) + x.cos().powi(2)).unnamed();
    exact(&t.rewrite(|e| e.simplify_trig()), 1, 1, "sin² + cos²");
    let p = Volume::from_si(x.powi(2) * x.powi(3)).unnamed();
    assert_eq!(
        p.rewrite(|e| e.simplify_powers()).si().equals(&x.powi(5)),
        Some(true)
    );
    let r = Length::from_si(&(x.powi(2) - 1) / &(&x - 1)).unnamed();
    assert_eq!(
        r.rewrite(|e| e.simplify_rational()).si().equals(&(&x + 1)),
        Some(true)
    );
    assert_eq!(
        r.rewrite(|e| e.cancel(&x)).si().equals(&(&x + 1)),
        Some(true)
    );
}

#[test]
fn unnamed_expand_trig_log_and_combine_forward_to_ex() {
    let ctx = Context::new();
    let (a, b) = (
        ctx.symbol_with("a", &[Assumption::Positive]).unwrap(),
        ctx.symbol_with("b", &[Assumption::Positive]).unwrap(),
    );
    let s = Ratio::from_si((&a + &b).cos()).unnamed();
    let want = &(&a.cos() * &b.cos()) - &(&a.sin() * &b.sin());
    assert_eq!(
        s.rewrite(|e| e.expand_trig()).si().equals(&want),
        Some(true)
    );
    let l = Ratio::from_si((&a / &b).ln()).unnamed();
    assert_eq!(
        l.rewrite(|e| e.expand_log())
            .si()
            .equals(&(&a.ln() - &b.ln())),
        Some(true)
    );
    let lc = Ratio::from_si(&a.ln() + &b.ln()).unnamed();
    assert_eq!(
        lc.rewrite(|e| e.log_combine()).si().equals(&(&a * &b).ln()),
        Some(true)
    );
    // cos(a)cos(b) → ½[cos(a−b) + cos(a+b)]
    let tc = Ratio::from_si(&a.cos() * &b.cos()).unnamed();
    let want_tc = &(&(&a - &b).cos() + &(&a + &b).cos()) / 2;
    assert_eq!(
        tc.rewrite(|e| e.trig_combine()).si().equals(&want_tc),
        Some(true)
    );
}

#[test]
fn unnamed_factor_collect_together_partial_fractions_rationalize() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let f = Energy::from_si(&x.powi(2) + &(2 * &x) + 1).unnamed();
    assert_eq!(
        f.rewrite(|e| e.factor(&x)).si().equals(&(&x + 1).powi(2)),
        Some(true)
    );
    let (a, b) = (ctx.symbol("a"), ctx.symbol("b"));
    let c = Force::from_si(&(&x * &a) + &(&x * &b)).unnamed();
    assert_eq!(c.rewrite(|e| e.collect(&x)).si().term_count(), 1);
    let t = Time::from_si(&(1 / &x) + &(1 / &(&x + 1))).unnamed();
    let want_t = &(2 * &x + 1) / &(&x * &(&x + 1));
    assert_eq!(t.rewrite(|e| e.together()).si().equals(&want_t), Some(true));
    let pf = Time::from_si(want_t).unnamed();
    assert_eq!(pf.rewrite(|e| e.partial_fractions(&x)).si().term_count(), 2);
    let r = Length::from_si(1 / &ctx.int(3).sqrt()).unnamed();
    assert_eq!(
        r.rewrite(|e| e.rationalize_denom())
            .si()
            .equals(&(&ctx.int(3).sqrt() / 3)),
        Some(true)
    );
}

/// `Qty::diff` gave a bare expression, and the caller wrote the dimension of
/// the result.
#[test]
fn unnamed_diff_and_integrate_have_their_dimension() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; t: Time);
    // x(t) = 3t² → v = 6t → a = 6.
    let x = Length::from_si(3 * &t.si().powi(2)).unnamed();
    let v: Velocity = Velocity::of(x.diff(&t));
    assert_eq!(v.to_string(), "6*t [m/s]");
    exact(&Acceleration::of(v.unnamed().diff(&t)), 6, 1, "a");
    // ∫ 6t dt = 3t² (no constant).
    let back = Velocity::from_si(6 * t.si()).unnamed();
    let there: Length = Length::of(back.integrate(&t));
    assert_eq!(there.to_string(), "3*t^2 [m]");
    Ok(())
}

#[test]
fn unnamed_to_latex_and_the_questions_of_the_expression() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    let q = Voltage::from_si(&(&x / &y) + &x.sin()).unnamed();
    let latex = q.to_latex();
    assert!(latex.contains("\\frac{x}{y}"), "{latex}");
    assert!(latex.contains("\\sin"), "{latex}");
    let q = q.si();
    let mut fs: Vec<String> = q.free_symbols().iter().map(|s| s.to_string()).collect();
    fs.sort();
    assert_eq!(fs, ["x", "y"]);
    assert!(q.contains(&x));
    assert!(!q.contains(&ctx.symbol("z")));
    assert_eq!(q.term_count(), 2);
    // Add, Mul(x, y^-1), Pow, Sin — the exact count of non-atom nodes.
    assert_eq!(q.count_ops(), 4);
    // x/y + sin(x) is not provably zero or nonzero; a literal 3 is nonzero.
    assert_ne!(q.is_zero(), Some(true));
    assert_eq!((ctx.int(3) * VOLT).si().is_zero(), Some(false));
    assert_eq!(Voltage::from_si(&x - &x).si().is_zero(), Some(true));
}

#[test]
fn unnamed_eval_f64_and_eval_decimal() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    let q = Power::from_si(&(&x * &y) - 1).unnamed();
    assert_eq!(q.si().eval_f64_with(&[(&x, 5), (&y, 7)])?, 34.0);
    // y is left free, so the value is not a number.
    assert!(q.si().eval_f64_with(&[(&x, 5)]).is_err());
    let r = Power::from_si(ctx.rational(1, 3)).unnamed();
    // 1/3 to 12 digits.
    assert_eq!(r.si().eval_decimal(12)?, "0.333333333333");
    assert!((r.eval_f64()?.si() - 1.0 / 3.0).abs() < 1e-16);
    Ok(())
}

/// Name, unit and dimension of every kind that `symplex::units` had, as its
/// tables had them: `dim_name`, `dim_symbol`, the exponents of `ConstDim` in
/// the order L, M, T, I, Θ, N, J.  Changed on purpose: a pure number has no
/// unit (it was `[1]`), `J·s` for `kg·m²/s`, `kg/s` for `N·s/m`; `Angle`,
/// `Torque` and `AngularVelocity` keep their own names.
#[test]
fn every_kind_has_its_name_its_unit_and_its_dimension() {
    let ctx = Context::new();
    macro_rules! check {
        ($($kind:ident, $unit:literal, $exponents:expr;)*) => {$(
            let q = $kind::from_si(ctx.int(1));
            assert_eq!(q.kind_name(), Some(stringify!($kind)));
            let unit = if $unit.is_empty() { "1".to_owned() } else { format!("1 [{}]", $unit) };
            assert_eq!(q.to_string(), unit, stringify!($kind));
            // `DimValue` counts in half steps.
            let exponents: [i8; 7] = $exponents;
            assert_eq!($kind::dimension(), DimValue(exponents.map(|e| 2 * e)), stringify!($kind));
        )*};
    }
    check! {
        Ratio, "", [0; 7];
        Angle, "rad", [0; 7];
        Length, "m", [1, 0, 0, 0, 0, 0, 0];
        Mass, "kg", [0, 1, 0, 0, 0, 0, 0];
        Time, "s", [0, 0, 1, 0, 0, 0, 0];
        Current, "A", [0, 0, 0, 1, 0, 0, 0];
        Temperature, "K", [0, 0, 0, 0, 1, 0, 0];
        Area, "m²", [2, 0, 0, 0, 0, 0, 0];
        Volume, "m³", [3, 0, 0, 0, 0, 0, 0];
        Velocity, "m/s", [1, 0, -1, 0, 0, 0, 0];
        Acceleration, "m/s²", [1, 0, -2, 0, 0, 0, 0];
        AngularVelocity, "rad/s", [0, 0, -1, 0, 0, 0, 0];
        AngularAcceleration, "rad/s²", [0, 0, -2, 0, 0, 0, 0];
        Frequency, "Hz", [0, 0, -1, 0, 0, 0, 0];
        Force, "N", [1, 1, -2, 0, 0, 0, 0];
        Energy, "J", [2, 1, -2, 0, 0, 0, 0];
        Torque, "N·m", [2, 1, -2, 0, 0, 0, 0];
        Power, "W", [2, 1, -3, 0, 0, 0, 0];
        Momentum, "kg·m/s", [1, 1, -1, 0, 0, 0, 0];
        AngularMomentum, "J·s", [2, 1, -1, 0, 0, 0, 0];
        MomentOfInertia, "kg·m²", [2, 1, 0, 0, 0, 0, 0];
        Pressure, "Pa", [-1, 1, -2, 0, 0, 0, 0];
        Stiffness, "N/m", [0, 1, -2, 0, 0, 0, 0];
        Damping, "kg/s", [0, 1, -1, 0, 0, 0, 0];
        Voltage, "V", [2, 1, -3, -1, 0, 0, 0];
        Resistance, "Ω", [2, 1, -3, -2, 0, 0, 0];
        Inductance, "H", [2, 1, -2, -2, 0, 0, 0];
        Capacitance, "F", [-2, -1, 4, 2, 0, 0, 0];
        Charge, "C", [0, 0, 1, 1, 0, 0, 0];
        MagneticFlux, "Wb", [2, 1, -2, -1, 0, 0, 0];
    }
}

#[test]
fn unnamed_add_sub_neg_ownership_variants() {
    let ctx = Context::new();
    let a = Length::from_si(ctx.int(3)).unnamed();
    let b = Length::from_si(ctx.int(4)).unnamed();
    exact(&(a.clone() + b.clone()), 7, 1, "a + b");
    exact(&(a.clone() + &b), 7, 1, "a + &b");
    exact(&(&a + b.clone()), 7, 1, "&a + b");
    exact(&(&a + &b), 7, 1, "&a + &b");
    exact(&(a.clone() - b.clone()), -1, 1, "a - b");
    exact(&(a.clone() - &b), -1, 1, "a - &b");
    exact(&(&a - b.clone()), -1, 1, "&a - b");
    exact(&(&a - &b), -1, 1, "&a - &b");
    exact(&(-a.clone()), -3, 1, "-a");
    exact(&(-&a), -3, 1, "-&a");
}

#[test]
fn unnamed_mul_div_ownership_variants_compose_dimensions() {
    let ctx = Context::new();
    let f = Force::from_si(ctx.int(6)).unnamed();
    let d = Length::from_si(ctx.int(2)).unnamed();
    // Force × Length = Energy (dimension checked at compile time by the
    // annotation), value 12.
    let e1: Times<Force, Length> = f.clone() * d.clone();
    let e2: Times<Force, Length> = f.clone() * &d;
    let e3: Times<Force, Length> = &f * d.clone();
    let e4: Times<Force, Length> = &f * &d;
    for (i, e) in [e1, e2, e3, e4].iter().enumerate() {
        exact(e, 12, 1, &format!("F·d variant {i}"));
        assert_eq!(Energy::of(e.clone()).to_string(), "12 [J]");
    }
    // Force / Length = Stiffness, value 3.
    let k1: Per<Force, Length> = f.clone() / d.clone();
    let k2: Per<Force, Length> = f.clone() / &d;
    let k3: Per<Force, Length> = &f / d.clone();
    let k4: Per<Force, Length> = &f / &d;
    for (i, k) in [k1, k2, k3, k4].iter().enumerate() {
        exact(k, 3, 1, &format!("F/d variant {i}"));
        assert_eq!(Stiffness::of(k.clone()).to_string(), "3 [N/m]");
    }
}

#[test]
fn unnamed_scalar_i64_and_pure_number_ownership_variants() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let q = Time::from_si(ctx.int(3)).unnamed();
    exact(&(q.clone() * 5), 15, 1, "q * 5");
    exact(&(&q * 5), 15, 1, "&q * 5");
    exact(&(5 * q.clone()), 15, 1, "5 * q");
    exact(&(5 * &q), 15, 1, "5 * &q");
    exact(&(q.clone() / 2), 3, 2, "q / 2");
    exact(&(&q / 2), 3, 2, "&q / 2");
    // A symbolic factor is a pure number by its type since 0.62.
    let k = Ratio::from_si(x.clone()).unnamed();
    let want = 3 * &x;
    let same: [Times<Time, Ratio>; 4] = [q.clone() * &k, &q * &k, &k * q.clone(), &k * &q];
    for s in &same {
        assert_eq!(s.si().equals(&want), Some(true));
    }
    let want_d = 3 / &x;
    let same: [Per<Time, Ratio>; 2] = [q.clone() / &k, &q / &k];
    for s in &same {
        assert_eq!(s.si().equals(&want_d), Some(true));
    }
}

/// A dimension without a name of its own is written in base units (it was
/// "Unknown", `L^2 M^1 T^-2 I^0 Θ^-1 N^0 J^0`).
#[test]
fn a_dimension_without_a_name_is_written_in_base_units() {
    // Boltzmann constant: J/K = L² M T⁻² Θ⁻¹
    let k_b = Energy::dimension()
        .checked_div(Temperature::dimension())
        .unwrap();
    assert_eq!(k_b, DimValue([4, 2, -4, 0, -2, 0, 0]));
    assert_eq!(k_b.to_string(), "kg·m²/(s²·K)");
    // A power scales every exponent.
    let cube = Length::dimension().checked_pow(3);
    assert_eq!(cube, Some(Volume::dimension()));
    let slowness = Velocity::dimension().checked_pow(-1);
    assert_eq!(slowness, Some(DimValue([-2, 0, 2, 0, 0, 0, 0])));
}

// ═══════════════════════════════════════════════════════════════════════════
// The dimension of a formula
// ═══════════════════════════════════════════════════════════════════════════

#[test]
fn dimension_of_accepts_consistent_and_rejects_mixed_sums() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let m = ctx.declare_dimension("m", Mass::dimension())?;
    let a = ctx.declare_dimension("a", Acceleration::dimension())?;
    let x = ctx.declare_dimension("x", Length::dimension())?;
    assert_eq!(dimension_of(&(&m * &a))?, Force::dimension());
    assert_eq!(dimension_of(&(&(&m * &a) * &x))?, Energy::dimension());
    let err = dimension_of(&(&(&m * &a) + &x)).unwrap_err().to_string();
    assert!(err.contains("a*m is a force (N)"), "{err}");
    assert!(err.contains("x is a length (m)"), "{err}");
    let unknown = dimension_of(&ctx.symbol("q")).unwrap_err().to_string();
    assert!(
        unknown.contains("no dimension is declared for `q`"),
        "{unknown}"
    );
    Ok(())
}

/// Changed since `symplex::units`: a square root is a dimension (half steps),
/// and the argument of a function that nobody has defined may have one:
/// `x(t)` is a position at a time.
#[test]
fn dimension_of_constants_negative_powers_and_transcendentals() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let m = ctx.declare_dimension("m", Mass::dimension())?;
    let x = ctx.declare_dimension("x", Length::dimension())?;
    let t = ctx.declare_dimension("t", Time::dimension())?;
    // A physical constant carries its dimension: E = m c².
    let c = SPEED_OF_LIGHT.constant(&ctx);
    assert_eq!(dimension_of(&(&m * &c.si().powi(2)))?, Energy::dimension());
    // π is a pure number; −x keeps the length; x³ is a volume.
    assert_eq!(dimension_of(&ctx.pi())?, Ratio::dimension());
    assert_eq!(dimension_of(&(-&x))?, Length::dimension());
    assert_eq!(dimension_of(&x.powi(3))?, Volume::dimension());
    let inverse_square = DimValue([-4, 0, 0, 0, 0, 0, 0]);
    assert_eq!(dimension_of(&x.powi(-2))?, inverse_square);
    assert_eq!(dimension_of(&x.sqrt())?.to_string(), "√m");
    let message = |e: &Ex| dimension_of(e).unwrap_err().to_string();
    let third = message(&x.pow(&ctx.rational(1, 3)));
    assert!(third.contains("whole and half powers"), "{third}");
    let exponent = message(&ctx.int(2).pow(&x));
    assert!(
        exponent.contains("the exponent x is a length (m)"),
        "{exponent}"
    );
    // sin of a ratio is fine; sin of a length is not.
    assert_eq!(dimension_of(&(&x / &x).sin())?, Ratio::dimension());
    let sine = message(&x.sin());
    assert!(sine.contains("must be a pure number"), "{sine}");
    // A formal derivative divides by the dimension of the variable, a formal
    // integral multiplies with it.
    let s = ctx.declare_dimension("s", Ratio::dimension())?;
    ctx.declare_dimension("f", Ratio::dimension())?;
    let f = ctx.apply("f", &[&s])?;
    assert_eq!(dimension_of(&f)?, Ratio::dimension());
    let xf = &x * &f;
    let d = xf.diff(&s);
    assert_eq!(d.expr_type(), ExprType::Mul, "{d}");
    assert!(d.to_string().contains("Derivative(f(s), s)"), "{d}");
    assert_eq!(dimension_of(&d)?, Length::dimension());
    let i = xf.integrate(&s);
    assert!(i.to_string().contains("Integral"), "{i}");
    assert_eq!(dimension_of(&i)?, Length::dimension());
    // x(t) = ½ g t² is a length and no time.
    let g = STANDARD_GRAVITY.constant(&ctx);
    let fall = &(&ctx.rational(1, 2) * g.si()) * &t.powi(2);
    assert_eq!(Length::try_from_ex(&fall)?.si(), &fall);
    let e = Time::try_from_ex(&fall).unwrap_err().to_string();
    assert!(e.contains("length") && e.contains("time"), "{e}");
    Ok(())
}

/// ħ = h/(2π) displays as `hbar` and carries the action dimension.
#[test]
fn reduced_planck_constant_displays_as_hbar_with_action_dimension() {
    let ctx = Context::new();
    let hbar = REDUCED_PLANCK.constant(&ctx);
    assert_eq!(format!("{}", hbar.si()), "hbar");
    let action = dimension_of(hbar.si()).unwrap();
    assert_eq!(action, AngularMomentum::dimension());
    // h/(2π) built by hand does evaluate (mpmath at 30 dp, 17 digits:
    // 1.0545718176461564e-34 J·s, CODATA 2018 / exact since 2019 SI).
    let h = PLANCK.constant(&ctx);
    let by_hand = h.si() / &(2 * &ctx.pi());
    close(
        by_hand.eval_f64().unwrap(),
        1.0545718176461564e-34,
        "h/(2π)",
    );
}

/// `Context::physical_constant` documents that the constant "evaluates
/// numerically to `value`", and `reduced_planck_constant` that "both h and
/// π resolve to exact values".  Until 0.22 a constant whose value is a
/// composite expression (here `h/(2π)`; even `3/π`) failed in evalf with
/// `Unevaluable { reason: "sub-expression … not in cache" }` because the
/// constant is an atom to every tree walk; fixed in 0.22.1.
#[test]
fn reduced_planck_constant_evaluates_to_h_over_two_pi() {
    let ctx = Context::new();
    let hbar = REDUCED_PLANCK.constant(&ctx);
    close(hbar.si().eval_f64().unwrap(), 1.0545718176461564e-34, "ħ");
    let three_over_pi = ctx.physical_constant("q", &ctx.int(3) / &ctx.pi());
    close(
        three_over_pi.eval_f64().unwrap(),
        3.0 / PI,
        "3/π as a physical constant",
    );
}
