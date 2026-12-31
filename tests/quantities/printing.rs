//! The text of quantities and units: the rule for unnamed products, ASCII,
//! LaTeX, width and precision.

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

#[test]
fn an_unnamed_product_is_written_in_base_units() {
    let cases = [
        // An energy or a torque.
        ((2.0 * NEWTON * (3.0 * METER)).to_string(), "6 kg·m²/s²"),
        // A pressure, an absolute pressure or an energy density.
        (
            (6.0 * NEWTON / (2.0 * SQUARE_METER)).to_string(),
            "3 kg/(m·s²)",
        ),
        // rad/s, Hz or Bq.
        ((1.0 / (2.0 * SECOND)).to_string(), "0.5 1/s"),
        // A pure number has no unit.
        ((1.0 * KILOMETER / (4.0 * METER)).to_string(), "250"),
        ((4.0 * METER).sqrt().to_string(), "2 √m"),
        ((4.0 * METER).pow::<3>().sqrt().to_string(), "8 m^(3/2)"),
        ((2.0 * METER).pow::<10>().to_string(), "1024 m¹⁰"),
    ];
    for (got, want) in cases {
        assert_eq!(got, want);
    }
}

#[test]
fn the_special_unit_if_one_kind_has_the_dimension() {
    let p = 2.0 * VOLT * (3.0 * AMPERE);
    assert_eq!(
        (p.to_string().as_str(), p.kind_name()),
        ("6 W", Some("Power"))
    );
    let f = 2.0 * KILOGRAM * (3.0 * STANDARD_GRAVITY);
    assert_eq!(f.kind_name(), Some("Force"));
    assert_eq!((2.0 * NEWTON * (3.0 * METER)).kind_name(), None);
    assert_eq!((6.0 * JOULE).kind_name(), Some("Energy"));
}

/// Angular acceleration is the only kind with 1/s², but g/l is no rad/s² by
/// itself: a kind that has to be chosen by a word is not guessed in print.
#[test]
fn a_choice_is_not_made_by_the_printer() {
    let q = 1.0 * STANDARD_GRAVITY / (2.0 * METER);
    assert_eq!(q.to_string(), "4.903325 1/s²");
    assert_eq!(q.kind_name(), None);
}

#[test]
fn precision_width_and_ascii() {
    let bmi = 70.0 * KILOGRAM / (1.75 * METER).pow::<2>();
    assert_eq!(format!("{bmi:.2}"), "22.86 kg/m²");
    assert_eq!(format!("{bmi:#.2}"), "22.86 kg/m^2");
    assert_eq!(format!("{:>10.1}|", 5.0 * METER), "     5.0 m|");
    assert_eq!(format!("{:<10}|", 5.0 * METER), "5 m       |");
    assert_eq!(format!("{:*^9}", 5.0 * METER), "***5 m***");
    assert_eq!(format!("{:#}", 4.7 * KILOOHM), "4700 ohm");
    assert_eq!(
        format!("{:#} {:#} {:#}", MICROMETER, DEGREE, VACUUM_PERMEABILITY),
        "um deg mu_0"
    );
}

/// `{}` of an `f64` writes 1e-30 with thirty zeros.
#[test]
fn small_and_large_numbers_in_powers_of_ten() {
    assert_eq!((1.0 * ELECTRONVOLT).to_string(), "1.602176634e-19 J");
    assert_eq!((3e20 * METER).to_string(), "3e20 m");
    assert_eq!((1e-5 * METER).to_string(), "0.00001 m");
    assert_eq!((0.0 * METER).to_string(), "0 m");
    assert_eq!((f64::NAN * METER).to_string(), "NaN m");
    assert_eq!((f64::NEG_INFINITY * METER).to_string(), "-inf m");
}

#[test]
fn exact_quantities_set_the_unit_apart() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let f = &m * &a;
    assert_eq!(f.to_string(), "a*m [N]");
    assert_eq!(format!("{f:?}"), "a*m [N]");
    assert_eq!(format!("{:#}", Resistance::zero(&ctx)), "0 [ohm]");
    assert_eq!((&m / &m).to_string(), "1");
    Ok(())
}

#[test]
fn latex() -> Result<(), SymplexError> {
    const NV_PER_ROOT_HZ: Unit<kind::VoltageNoise> = NANOVOLT.per(HERTZ.sqrt()).named();
    let ctx = Context::new();
    quantities!(ctx; m: Mass, a: Acceleration);
    let density = ctx.int(20) * KILOGRAM / (ctx.int(2) * METER).pow::<2>();
    let cases = [
        (
            density.to_latex(),
            r"5\,\mathrm{kg}/\mathrm{m}^{2}".to_owned(),
        ),
        (
            (1.0 * WATT / (1.0 * METER) / (1.0 * KELVINS)).to_latex(),
            r"1\,\mathrm{W}/(\mathrm{m}\,\mathrm{K})".to_owned(),
        ),
        (
            (1.0 * ELECTRONVOLT).to_latex(),
            r"1.602176634 \times 10^{-19}\,\mathrm{J}".to_owned(),
        ),
        (
            (4.0 * NV_PER_ROOT_HZ).to_latex_in(NV_PER_ROOT_HZ),
            r"4\,\mathrm{nV}/\sqrt{\mathrm{Hz}}".to_owned(),
        ),
        (
            (&m * &a).to_latex(),
            format!(r"{}\,\mathrm{{N}}", (m.si() * a.si()).to_latex()),
        ),
        (4.7.mul_unit(KILOOHM), r"4.7\,\mathrm{k\Omega}".to_owned()),
        (CELSIUS.to_latex(), r"\mathrm{{}^{\circ}C}".to_owned()),
    ];
    for (got, want) in cases {
        assert_eq!(got, want);
    }
    Ok(())
}

/// `x * unit`, in that unit, in LaTeX.
trait MulUnit {
    fn mul_unit<K: QuantityKind>(self, unit: Unit<K>) -> String
    where
        f64: std::ops::Mul<Unit<K>, Output = Quantity<K, f64>>;
}
impl MulUnit for f64 {
    fn mul_unit<K: QuantityKind>(self, unit: Unit<K>) -> String {
        format!(r"{self}\,{}", unit.to_latex())
    }
}

#[test]
fn every_symbol_in_ascii_and_in_latex() {
    for u in symplex::quantities::__private::UNITS {
        let unit = symplex::quantities::__private::untyped(u.part);
        let ascii = format!("{unit:#}");
        assert!(ascii.is_ascii() && !ascii.is_empty(), "{}: {ascii}", u.name);
        let latex = unit.to_latex();
        // `‰` has no LaTeX of its own without a package.
        let rest = latex.replace('‰', "");
        assert!(rest.is_ascii(), "{}: {latex}", u.name);
    }
    assert_eq!(format!("{:#}", MEGAPASCAL * METER.sqrt()), "MPa*m^(1/2)");
}

#[test]
fn symbols_of_units() {
    let cases = [
        ((KILOMETER / HOUR).to_string(), "km/h"),
        (
            (MEGAELECTRONVOLT / SPEED_OF_LIGHT.pow::<2>()).to_string(),
            "MeV/c²",
        ),
        ((MEGAPASCAL * METER.sqrt()).to_string(), "MPa·√m"),
        ((METER * METER / SECOND / SECOND).to_string(), "m²/s²"),
        ((METER / METER).to_string(), ""),
        // An hour times Planck's constant is not h²: symbol and factor agree
        // in equal parts only.
        ((HOUR * PLANCK).to_string(), "h·ℎ"),
        ((KELVIN * KELVINS).to_string(), "K²"),
    ];
    for (got, want) in cases {
        assert_eq!(got, want);
    }
    assert_eq!(format!("{:?}", KILOMETER / HOUR), "Unit(km/h)");
}

/// What the documentation of `Unit` says about its size.
#[test]
fn sizes() {
    assert!(size_of::<Unit<kind::Length>>() < 450);
    assert_eq!(size_of::<Length<f64>>(), 8);
    assert_eq!(size_of::<Length>(), size_of::<Ex>());
}

/// An unnamed cd/m² was printed as `lx` and mol/s as `kat`, because the
/// library has one kind of each dimension.  A luminance is no illuminance
/// (lx = lm/m²), a molar flow no catalytic activity: SI brochure, table 4.
#[test]
fn an_unnamed_product_is_not_taken_for_a_rare_kind() {
    let screen = 250.0 * CANDELA / (1.0 * SQUARE_METER);
    assert_eq!(screen.to_string(), "250 cd/m²");
    assert_eq!(screen.kind_name(), None);
    let flow = 5.0 * MOLE / (1.0 * SECOND);
    assert_eq!(flow.to_string(), "5 mol/s");
    assert_eq!(flow.kind_name(), None);
    // With the name they have their unit.
    assert_eq!(Illuminance::of(screen).to_string(), "250 lx");
    assert_eq!(CatalyticActivity::of(flow).to_string(), "5 kat");
    assert_eq!(Luminance::of(screen).to_string(), "250 cd/m²");
    assert_eq!(MolarFlow::of(flow).to_string(), "5 mol/s");
}

/// 800 W/m² was printed as `800 kg/s³`, which nobody reads as sunshine.
#[test]
fn sunshine() {
    let sun = 800.0 * WATT / (1.0 * SQUARE_METER);
    assert_eq!(sun.to_string(), "800 W/m²");
    assert_eq!(HeatFlux::of(sun).to_string(), "800 W/m²");
}

/// The unit stood behind the last term of a sum: `x + 1\,\mathrm{m}`, which
/// reads "x plus one metre".  SI brochure, 5.4.7: `(x + 1) m`.
#[test]
fn a_sum_stands_in_parentheses_before_its_unit() {
    let ctx = Context::new();
    let l = (ctx.symbol("x") + 1) * METER;
    let sum = l.si().to_latex();
    assert_eq!(l.to_latex(), format!(r"\left({sum}\right)\,\mathrm{{m}}"));
    let km = ((ctx.symbol("x") + 1) * KILOMETER).to_latex_in(KILOMETER);
    assert_eq!(km, format!(r"\left({sum}\right)\,\mathrm{{km}}"));
    // Nothing to separate: a product, and a sum without a unit.
    assert_eq!((ctx.symbol("x") * METER).to_latex(), r"x\,\mathrm{m}");
    let ratio = &l / &(ctx.int(1) * METER);
    assert_eq!(ratio.to_latex(), sum);
}

/// A symbol of a user's own with `&`, `$` or `#`: LaTeX stops at a bare one.
#[test]
fn latex_escapes_the_symbols_of_own_units() {
    const ODD: Unit<kind::Length> = METER.multiple("a_b%&$#", 1, 1);
    assert_eq!(ODD.to_latex(), r"\mathrm{a\_b\%\&\$\#}");
}
