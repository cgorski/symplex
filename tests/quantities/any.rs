//! Block 22 (0.64.0): quantities and units whose kind is known when the program runs, and their text.
//! Every test names its oracle.

use std::cmp::Ordering;

use symplex::errors::ErrorKind;
use symplex::num::{Integer, Rational};
use symplex::prelude::*;
use symplex::quantities::__private::{KINDS, UNITS};
use symplex::quantities::{unit::*, *};

type Any = AnyQuantity<f64>;

fn read(text: &str) -> Any {
    text.parse().unwrap_or_else(|e| panic!("{text}: {e}"))
}

fn unit(text: &str) -> AnyUnit {
    AnyUnit::parse(text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

fn refusal(text: &str) -> String {
    match text.parse::<Any>() {
        Ok(q) => panic!("{text} was read as {q}"),
        Err(e) => e.to_string(),
    }
}

/// A generator of its own: the tests are the same everywhere.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        // SplitMix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Reading
// ═══════════════════════════════════════════════════════════════════════════

/// Oracle: the same quantity, written with the units of the typed layer.
#[test]
fn everyday_quantities() {
    let cases: &[(&str, Any)] = &[
        ("9.81 m/s^2", (9.81 * (METER / SECOND.pow::<2>())).into()),
        ("90 km/h", (90.0 * (KILOMETER / HOUR)).into()),
        ("5kWh", (5.0 * KILOWATT_HOUR).into()),
        (
            "4186 J/(kg K)",
            (4186.0 * (JOULE / (KILOGRAM * KELVIN))).into(),
        ),
        (
            "4186 J kg^-1 K^-1",
            (4186.0 * (JOULE / (KILOGRAM * KELVIN))).into(),
        ),
        (
            "4186 J·kg⁻¹·K⁻¹",
            (4186.0 * (JOULE / (KILOGRAM * KELVIN))).into(),
        ),
        (
            "4186 J/kg/K",
            (4186.0 * (JOULE / (KILOGRAM * KELVIN))).into(),
        ),
        ("25 %", (25.0 * PERCENT).into()),
        ("30 MPa·√m", (30.0 * (MEGAPASCAL * METER.sqrt())).into()),
        (
            "30 MPa m^(1/2)",
            (30.0 * (MEGAPASCAL * METER.sqrt())).into(),
        ),
        ("30 MPa√m", (30.0 * (MEGAPASCAL * METER.sqrt())).into()),
        (
            "30 MPa sqrt(m)",
            (30.0 * (MEGAPASCAL * METER.sqrt())).into(),
        ),
        ("30 MPa*m**0.5", (30.0 * (MEGAPASCAL * METER.sqrt())).into()),
        ("3 metres per second", (3.0 * (METER / SECOND)).into()),
        (
            "2 kg m-2 s-1",
            (2.0 * (KILOGRAM / (METER.pow::<2>() * SECOND))).into(),
        ),
        ("7 kg/m3", (7.0 * (KILOGRAM / METER.pow::<3>())).into()),
        ("6.02·10^23 1/mol", (6.02e23 / (1.0 * MOLE)).into()),
        ("6.02 x 10^23/mol", (6.02e23 / (1.0 * MOLE)).into()),
        ("5 per minute", (5.0 / (1.0 * MINUTE)).into()),
        ("−5 °C", (-5.0 * CELSIUS).into()),
        ("20 degC", (20.0 * CELSIUS).into()),
        ("20 ° C", (20.0 * CELSIUS).into()),
        ("3 nautical miles", (3.0 * NAUTICAL_MILE).into()),
        ("30 [N]", (30.0 * NEWTON).into()),
    ];
    for (text, expected) in cases {
        let q = read(text);
        assert_eq!(
            (q.si(), q.dimension()),
            (expected.si(), expected.dimension()),
            "{text}"
        );
    }
}

/// Oracle: by hand; 1 in = 0.0254 m, 1 lb = 16 oz = 0.45359237 kg.
#[test]
fn compound_readings() {
    for (text, expected) in [
        ("5 ft 6 in", "1.6764 m"),
        ("5ft6in", "1.6764 m"),
        ("-5 ft 6 in", "-1.6764 m"),
        ("1 h 30 min", "5400 s"),
        ("1h30min", "5400 s"),
        ("1 d 2 h 3 min 4 s", "93784 s"),
        ("2 lb 3 oz", "0.992233309375 kg"),
        ("1 m 80 cm", "1.8 m"),
    ] {
        assert_eq!(read(text).to_string(), expected, "{text}");
    }
    // 12.504166…° = 45015″
    for text in ["12° 30' 15\"", "12°30′15″", "12 deg 30 arcmin 15 arcsec"] {
        assert_eq!(read(text), Any::from(45015.0 * ARCSECOND), "{text}");
    }
    for text in [
        "5 ft 6 s",
        "5 m 30 s",
        "6 in 5 ft",
        "5 ft 5 ft",
        "5 ft -6 in",
        "5 ft 6",
        "5 m/s 3 cm/s",
        "20 °C 5 °C",
        "1h30",
        "12° 30' 15\" N",
        "1 rad 3 °",
    ] {
        refusal(text);
    }
    assert!(refusal("5 m 30 s").contains("a minute is `min`"));
}

/// Oracle: `BigInt` arithmetic on the digits.
#[test]
fn exact_numbers() {
    let ctx = Context::new();
    for (text, num, den) in [
        ("9.81 m/s^2", "981", "100"),
        ("1e-3 m", "1", "1000"),
        ("1.2e3 m", "1200", "1"),
        ("6.02·10^23", "602000000000000000000000", "1"),
        ("6.02×10⁻³", "602", "100000"),
        ("1/3 m", "1", "3"),
        (".5 m", "1", "2"),
        ("5. m", "5", "1"),
        ("-0.1 m", "-1", "10"),
        (
            "0.1000000000000000055511151231257827 m",
            "1000000000000000055511151231257827",
            "10000000000000000000000000000000000",
        ),
        ("5 ft 6 in", "4191", "2500"),
        ("20 °C", "5863", "20"),
    ] {
        let q = AnyQuantity::parse_in(&ctx, text).unwrap();
        let (n, d): (Integer, Integer) = (num.parse().unwrap(), den.parse().unwrap());
        assert_eq!(
            *q.si(),
            ctx.from_rational(Rational::new(n, d).unwrap()),
            "{text}"
        );
    }
    let digits = "7".repeat(1000);
    let long = AnyQuantity::parse_in(&ctx, &format!("{digits} m")).unwrap();
    assert_eq!(
        *long.si(),
        ctx.from_integer(digits.parse::<symplex::num::Integer>().unwrap())
    );
    let g = Acceleration::parse_in(&ctx, "9.81 m/s^2").unwrap();
    assert_eq!(g.show(METER / SECOND.pow::<2>(), 4).unwrap(), "9.81 m/s²");
    assert_eq!(
        AnyQuantity::from(g).show(unit("ft/s^2"), 5).unwrap(),
        "32.185 ft/s²"
    );
}

/// A number that is not read says why, and what to write.
#[test]
fn numbers_that_are_refused() {
    for (text, part) in [
        ("9,81 m/s^2", "write `9.81` or `981`"),
        ("1,234.5 m", "write `1.2345` or `1234.5`"),
        ("1,234,567 m", "write `1234567`"),
        ("1 234 m", "without spaces, `1234`"),
        ("5 1/2 in", "`11/2` or `5.5`"),
        ("1/0 m", "denominator is 0"),
        ("5e m", "needs its digits"),
        ("5*10 m", "a factor 10 needs its power"),
        ("inf m", "infinity is not read"),
        ("NaN", "NaN is not read"),
        ("m", "expected a number"),
        ("–5 m", "a minus is `-` or `−`"),
        ("10 ± 0.1 mm", "a tolerance is not read"),
        ("12:30", "`1 h 30 min`"),
        ("", "expected a number"),
        ("1e400 m", "out of the range"),
        ("1e-400 m", "out of the range"),
        ("1e300 Mpc", "out of the range"),
        ("1e999999999999999999999 m", "out of the range"),
    ] {
        let message = refusal(text);
        assert!(message.contains(part), "{text}: {message}");
    }
    let ctx = Context::new();
    assert!(AnyQuantity::parse_in(&ctx, "1e10000 m").is_ok());
    assert!(AnyQuantity::parse_in(&ctx, "1e10001 m").is_err());
    assert_eq!(read("0e99999999999999999999 m").to_string(), "0 m");
}

/// Units with two readings are refused, and the choices are listed.
#[test]
fn doubtful_names() {
    for (name, choice) in [
        ("ton", "`short_ton` (US, 907.18474 kg)"),
        ("mil", "`thou`"),
        ("cal", "`cal_th`"),
        ("Cal", "`kcal_th`"),
        ("kcal", "`kcal_th`"),
        ("gal", "`gal_US` (3.785411784 L)"),
        ("fl oz", "`floz_US`"),
        ("pt", "473.176473 mL"),
        ("qt", "946.352946 mL"),
        ("cup", "236.5882365 mL"),
        ("degrees", "`°C`"),
        ("'", "`ft`"),
        ("\"", "`in`"),
        ("G", "`Gs`"),
        ("mM", "`mmol/L`"),
        ("MB", "bits and bytes"),
        ("mb", "`mbar`"),
        ("kt", "`kn`"),
        ("gr", "`grain` (64.79891 mg)"),
        ("oz t", "31.1034768 g"),
    ] {
        let message = refusal(&format!("3 {name}"));
        assert!(message.contains(choice), "{name}: {message}");
        assert!(message.contains("several meanings"), "{name}: {message}");
    }
    // One meaning in the SI, or the one that the library writes.
    for (name, kind) in [
        ("C", "Charge"),
        ("F", "Capacitance"),
        ("nm", "Length"),
        ("lb", "Mass"),
        ("pound", "Mass"),
        ("oz", "Mass"),
        ("lbf", "Force"),
        ("hp", "Power"),
        ("b", "Area"),
    ] {
        assert_eq!(unit(name).kind_name(), Some(kind), "{name}");
    }
}

/// The wrong case, a forgotten sign, a wrong letter: the message has the
/// right name.
#[test]
fn near_misses() {
    for (name, near) in [
        ("Kg", "`kg`"),
        ("KM", "`km`"),
        ("mhz", "`MHz`, `mHz`"),
        ("kWs", "`kW·s`"),
        ("KOhm", "`kohm`"),
        ("metrs", "`metres`"),
        ("kmin", "`min` does not take this prefix"),
        ("mft", "`ft` does not take this prefix"),
        ("month", "no fixed length"),
        ("L/100km", "`0.078 L/km`"),
        ("ppb", "1e-9"),
        ("MPH", "`mph`"),
        ("lightyears", "`light_years`"),
        // (N·m)² in the second draft, and N·m² in every book.
        ("Nm²/kg²", "`N·m^2` or `(N·m)^2`"),
        ("Nm^2", "`N·m^2` or `(N·m)^2`"),
        ("kNm2", "`kN·m^2`"),
        ("Nm³/h", "`N·m^3` or `(N·m)^3`"),
        ("metres per second squared", "`s^2`"),
        ("inHg", "3386.389 Pa"),
        ("mmH2O", "9.80665 Pa"),
        ("in.", "no full stop"),
        ("kgs", "no plural, write `kg`, or `kg·s`"),
        ("W/m2K", "Write `W/(m^2·K)`"),
        ("psig", "`Pressure`"),
        ("°N", "the unit `°N` is unknown"),
        ("dB", "logarithmic"),
    ] {
        let message = refusal(&format!("3 {name}"));
        assert!(message.contains(near), "{name}: {message}");
    }
}

/// Signs on nameplates and data sheets that are no symbols of the SI and
/// have one meaning.  Oracle: the products they stand for.
#[test]
fn signs_of_a_nameplate() {
    for (sign, product) in [
        ("Nm", "N·m"),
        ("kVA", "kV·A"),
        ("cP", "mPa·s"),
        ("cSt", "mm²/s"),
        ("mph", "mi/h"),
        ("mph²", "mi²/h²"),
        ("milliamps", "mA"),
        ("ksi", "kpsi"),
        ("MWh", "MW·h"),
        ("mAh", "mA·h"),
        ("kDa", "ku"),
        ("s−¹", "1/s"),
    ] {
        let (a, b) = (read(&format!("3 {sign}")), read(&format!("3 {product}")));
        assert_eq!(a.dimension(), b.dimension(), "{sign}");
        assert!((a.si() / b.si() - 1.0).abs() < 1e-15, "{sign}: {a} {b}");
    }
    assert_eq!(read("120 mmHg").si(), &(120.0 * 133.322387415));
}

/// `1 e3 m` was (elementary charge)³ times 1 m in the first draft.
#[test]
fn a_blank_in_a_number() {
    for text in ["1 e3 m", "1 e-3 m", "1 e3", "2.5 e2 kg"] {
        assert!(refusal(text).contains("without a blank"), "{text}");
    }
    assert_eq!(
        unit("e^3"),
        AnyUnit::from(ELEMENTARY_CHARGE).try_pow(3).unwrap()
    );
}

/// What a stroke covers.  Oracle: ISO 80000-1, 7.3.3: no product behind a
/// stroke without parentheses.
#[test]
fn strokes_and_products() {
    let same = [
        "kg/(m·s)",
        "kg/m/s",
        "kg m^-1 s^-1",
        "kg*m^-1*s^-1",
        "kg/(m s)",
        "(kg/m)/s",
        "kg (m s)^-1",
        "kg.m-1.s-1",
        "kg.m^-1.s^-1",
    ];
    for text in same {
        assert_eq!(unit(text), unit("kg/(m·s)"), "{text}");
    }
    for text in ["kg/m s", "kg/m·s", "kg/m*s", "kg/m/s K", "(kg/m s)"] {
        let e = AnyUnit::parse(text).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::Syntax, "{text}");
        assert!(e.to_string().contains("needs parentheses"), "{text}: {e}");
    }
    let e = AnyUnit::parse("J/kg K").unwrap_err();
    assert_eq!(e.position(), Some(5));
    assert!(
        e.to_string().contains("write `J/(kg·K)` or `J·K/kg`"),
        "{e}"
    );
    let e = AnyUnit::parse("W/m²K").unwrap_err().to_string();
    assert!(e.contains("write `W/(m²·K)`"), "{e}");
    for text in [
        "√m²", "m^", "m^1/2", "m^2^3", "m^(1/3)", "m²s", "ft-lb", "m^64", "m4", "(m", "m)", "()",
        "m/", "/", "m//s", "m+s", "5", "m·", "√", "kg^x", "m^1.7",
    ] {
        assert!(AnyUnit::parse(text).is_err(), "{text}");
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// What is written is read back
// ═══════════════════════════════════════════════════════════════════════════

/// Every unit and every kind, in Unicode and in ASCII.  Oracle: the unit
/// that was written.
#[test]
fn every_unit_is_read_back() {
    let ctx = Context::new();
    for row in UNITS {
        let u = (row.any)();
        for text in [format!("{u}"), format!("{u:#}")] {
            let back = unit(&text);
            assert_eq!(
                (back.to_string(), back.dimension()),
                (u.to_string(), u.dimension()),
                "{text}"
            );
            assert_eq!(back.factor_f64(), u.factor_f64(), "{text}");
            assert_eq!(back.factor(&ctx), u.factor(&ctx), "{text}");
        }
    }
    for k in KINDS {
        for style in [false, true] {
            let parts: Vec<String> = k.unit.iter().map(|(s, h)| format!("{s}^({h}/2)")).collect();
            if parts.is_empty() {
                continue;
            }
            let u = unit(&parts.join("·"));
            let text = if style {
                format!("{u:#}")
            } else {
                format!("{u}")
            };
            assert_eq!(
                (unit(&text), unit(&text).dimension()),
                (u, k.dim),
                "{}: {text}",
                k.name
            );
        }
    }
}

/// 5,000 random products of one to eight units of the table, prefixed ones
/// among them, with powers from −3 to 3 and roots.
#[test]
fn random_products_are_read_back() {
    let mut random = Random(22);
    let ctx = Context::new();
    let (middle, mut ties) = (ctx.int(10).powi(23).eval(), 0);
    let prefixed = [
        "hPa", "mW", "daN", "µGs", "Tm", "kpc", "nF", "mAh", "ku", "Mt", "mK", "qg",
    ];
    for _ in 0..5000 {
        let mut product = unit("1");
        for _ in 0..=random.below(7) {
            let part = if random.below(4) == 0 {
                unit(prefixed[random.below(prefixed.len())])
            } else {
                (UNITS[random.below(UNITS.len())].any)()
            };
            let part = if random.below(8) == 0 {
                part.try_sqrt().unwrap()
            } else {
                part
            };
            let power = [-3, -2, -1, 1, 2, 3][random.below(6)];
            // A factor beyond `f64` is refused.
            if let Ok(next) = part.try_pow(power).and_then(|part| product.try_mul(&part)) {
                product = next;
            }
        }
        for text in [format!("{product}"), format!("{product:#}")] {
            let back = unit(&text);
            assert_eq!(back.to_string(), product.to_string(), "{text}");
            assert_eq!(back.dimension(), product.dimension(), "{text}");
            let (a, b) = (back.factor_f64(), product.factor_f64());
            // 10²³ is exactly in the middle between two `f64`: the order of
            // the product decides in the 32nd digit which one it is.
            let is_tie = a != b && back.factor(&ctx) == middle;
            ties += usize::from(is_tie);
            assert!(a == b || is_tie, "{text}: {a} {b}");
        }
    }
    assert!(ties <= 2, "{ties}");
}

/// A fast quantity of every kind: its text is read back as that kind.
/// Before 0.64.0 there was no way back from text.
#[test]
fn quantities_are_read_back() {
    fn made<K: QuantityKind>(x: f64) -> Quantity<K, f64> {
        let base = AnyUnit::parse(&K::DIM.to_string()).unwrap();
        // A product, so that the kind is the word of the program.
        let q = AnyQuantity::new(x, &base).try_mul(&read("1")).unwrap();
        q.try_into_kind().unwrap()
    }
    macro_rules! back {
        ($($Q:ident)*) => { $(
            for value in [0.0, 1.0, -2.5, 1.5e-7, 6.02214076e23] {
                let q: $Q<f64> = made(value);
                for text in [format!("{q}"), format!("{q:#}")] {
                    assert_eq!(text.parse::<$Q<f64>>().unwrap(), q, "{text}");
                }
            }
        )* };
    }
    back! {
        Ratio Length Mass Time Current TemperatureDifference Temperature ThermodynamicTemperature Amount
        LuminousIntensity Area Volume Wavenumber Velocity Acceleration Jerk AngularVelocity Frequency Activity
        AngularAcceleration Force Energy Torque Power Pressure AbsolutePressure EnergyDensity Stiffness
        SurfaceTension Damping MassFlow VolumeFlow Momentum AngularMomentum Action MomentOfInertia Density
        SpecificVolume DynamicViscosity KinematicViscosity Diffusivity Charge Voltage Resistance Conductance
        Capacitance Inductance MagneticFlux MagneticFluxDensity ElectricField Resistivity Permittivity
        Permeability HeatCapacity Entropy SpecificHeatCapacity ThermalConductivity HeatTransferCoefficient
        HeatFlux MolarMass Concentration CatalyticActivity MolarFlow Illuminance Luminance SpecificEnergy
        AbsorbedDose DoseEquivalent FractureToughness VoltageNoise
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// The rules
// ═══════════════════════════════════════════════════════════════════════════

/// A place and a distance, as in the typed layer.
#[test]
fn temperatures() {
    let (t, k) = (read("20 °C"), read("300 K"));
    assert_eq!(t.kind_name(), Some("Temperature"));
    assert_eq!(k.kind_name(), None);
    // The target decides what a degree is.
    assert_eq!("20 °C".parse::<Temperature<f64>>().unwrap(), 20.0 * CELSIUS);
    let difference: TemperatureDifference<f64> = "20 °C".parse().unwrap();
    assert_eq!(difference, 20.0 * KELVINS);
    assert_eq!(
        "9 °F".parse::<TemperatureDifference<f64>>().unwrap(),
        5.0 * KELVINS
    );
    assert_eq!(
        "20 °C"
            .parse::<ThermodynamicTemperature<f64>>()
            .unwrap()
            .si(),
        &293.15
    );
    // Without one, 20 °C is a place, and 300 K goes into all three.
    let e = t
        .try_into_kind::<kind::TemperatureDifference>()
        .unwrap_err();
    assert!(
        e.to_string()
            .contains("parse::<TemperatureDifference<f64>>()"),
        "{e}"
    );
    assert_eq!(
        k.try_into_kind::<kind::Temperature>().unwrap(),
        300.0 * KELVIN
    );
    assert_eq!(
        k.try_into_kind::<kind::TemperatureDifference>().unwrap(),
        300.0 * KELVINS
    );
    assert!(k.try_into_kind::<kind::ThermodynamicTemperature>().is_ok());

    assert!(t.try_add(&read("10 °C")).is_err());
    let warmer = t.try_add(&(10.0 * KELVINS).into()).unwrap();
    assert_eq!(warmer.in_unit(unit("°C")).unwrap(), 30.0);
    let rise = read("30 °C").try_sub(&t).unwrap();
    assert_eq!(
        (rise.to_string(), rise.kind_name()),
        ("10 K".into(), Some("TemperatureDifference"))
    );
    assert_eq!(rise.in_unit(unit("°C")).unwrap(), 10.0);
    assert_eq!(
        k.try_sub(&t).unwrap().kind_name(),
        Some("TemperatureDifference")
    );
    assert!(t.try_sub(&k).is_err());
    assert!(t.try_mul(&read("2 kg")).is_err() && t.try_pow(4).is_err() && t.try_sqrt().is_err());
    assert_eq!(read("293.15 K").in_unit(unit("°C")).unwrap(), 20.0);
    // Kelvin above zero are not read in degrees, 20 °C would be 293.15.
    let above = Any::from((20.0 * CELSIUS).absolute());
    assert_eq!(above.in_unit(unit("K")).unwrap(), 293.15);
    assert_eq!(above.in_unit(KELVINS).unwrap(), 293.15);
    assert!(above.in_unit(unit("°C")).is_err() && above.in_unit(CELSIUS_DEGREES).is_err());
    // In a product a degree is a distance.
    assert_eq!(read("5 W/(m²·°C)").si(), &5.0);
    let kelvin = read("6 J").try_div(&read("2 J/K")).unwrap();
    assert!(kelvin.in_unit(unit("°C")).is_err());
    assert_eq!(kelvin.in_unit(unit("K")).unwrap(), 3.0);
}

/// Hertz and radians per second differ by 2π, also where a text says it.
#[test]
fn twins() {
    for text in [
        "50 Hz",
        "3000 rpm",
        "3000 rev/min",
        "5 rad/s",
        "5 rad s^-1",
        "5 °/s",
    ] {
        let hertz = text.contains("Hz");
        let q = read(text);
        assert_eq!(
            q.try_into_kind::<kind::Frequency>().is_ok(),
            hertz,
            "{text}"
        );
        assert_eq!(
            q.try_into_kind::<kind::AngularVelocity>().is_ok(),
            !hertz,
            "{text}"
        );
        assert!(q.try_into_kind::<kind::Activity>().is_err(), "{text}");
    }
    // An unnamed 1/s is what the target says.
    assert_eq!("50 1/s".parse::<Frequency<f64>>().unwrap(), 50.0 * HERTZ);
    // But 1450 min⁻¹ on a motor are turns, and 151.8 rad/s (24.2 in the first
    // draft); a program that has computed v/r says itself what it is.
    for text in ["1450 min^-1", "1450 1/min", "1450/min"] {
        let e = text
            .parse::<AngularVelocity<f64>>()
            .unwrap_err()
            .to_string();
        assert!(e.contains("write `rpm` or `rev/min` for turns"), "{e}");
        assert!(read(text).try_into_kind::<kind::AngularVelocity>().is_err());
        assert_eq!(
            text.parse::<Frequency<f64>>().unwrap(),
            1450.0 / 60.0 * HERTZ
        );
    }
    assert!(
        unit("1/min")
            .try_into_unit::<kind::AngularVelocity>()
            .is_err()
    );
    assert_eq!(
        "1450 r/min".parse::<AngularVelocity<f64>>().unwrap(),
        1450.0 * RPM
    );
    let w = read("10 m/s").try_div(&read("2 m")).unwrap();
    assert_eq!(
        w.try_into_kind::<kind::AngularVelocity>().unwrap().si(),
        &5.0
    );
    assert!("5 J/kg".parse::<DoseEquivalent<f64>>().is_err());
    assert!("5 J/kg".parse::<SpecificEnergy<f64>>().is_ok());
    assert_eq!(
        AnyUnit::from(REVOLUTION / MINUTE).kind_name(),
        Some("AngularVelocity")
    );
    assert!(read("50 Hz").in_unit(unit("rpm")).is_err());
    assert_eq!(read("50 Hz").in_unit(unit("1/min")).unwrap(), 3000.0);
    assert!(read("5 rad/s").in_unit(unit("1/s")).is_err());
    assert!(read("50 1/s").in_unit(unit("Hz")).is_err());
    assert!(read("50 Hz").try_add(&read("5 1/s")).is_err());
    assert_eq!(unit("rad/s^2").kind_name(), Some("AngularAcceleration"));
    assert_eq!(unit("1/s").kind_name(), None);
    let e = "50 Hz".parse::<AngularVelocity<f64>>().unwrap_err();
    assert!(e.to_string().contains("differ by 2π"), "{e}");
}

/// Sums, products and comparisons follow the rules of the types.
#[test]
fn arithmetic() {
    let (m, a) = (read("80 kg"), read("9.81 m/s^2"));
    let f = m.try_mul(&a).unwrap();
    assert_eq!(
        (f.to_string(), f.kind_name()),
        ("784.8000000000001 N".into(), Some("Force"))
    );
    let f: Force<f64> = f.try_into().unwrap();
    assert_eq!(f, 80.0 * KILOGRAM * (9.81 * (METER / SECOND.pow::<2>())));
    let e = m.try_add(&a).unwrap_err().to_string();
    assert!(
        e.ends_with("a Mass (kg) and an Acceleration (m/s²) cannot be added"),
        "{e}"
    );

    let (energy, torque) = (
        read("5 J"),
        Any::from(Torque::of(5.0 * NEWTON * (1.0 * METER))),
    );
    let product = read("5 N·m");
    assert!(energy.try_add(&torque).is_err() && energy.try_cmp(&torque).is_err());
    assert_eq!(
        energy.try_add(&product).unwrap().kind_name(),
        Some("Energy")
    );
    assert_eq!(
        torque.try_sub(&product).unwrap().kind_name(),
        Some("Torque")
    );
    assert_eq!(energy.try_cmp(&product).unwrap(), Ordering::Equal);
    assert!("5 J".parse::<Torque<f64>>().is_err());
    assert!("5 N m".parse::<Torque<f64>>().is_ok() && "5 N m".parse::<Energy<f64>>().is_ok());

    let v = AnyQuantity::from_si(25.0, Velocity::dimension());
    assert_eq!(
        v.try_into_kind::<kind::Velocity>().unwrap(),
        25.0 * (METER / SECOND)
    );
    assert_eq!(read("16 m²").try_sqrt().unwrap().to_string(), "4 m");
    assert_eq!(read("4 m").try_pow(-2).unwrap().to_string(), "0.0625 1/m²");
    assert!(read("4 m").try_sqrt().unwrap().try_sqrt().is_err());
    assert!(read("4 m^40").try_pow(2).is_err());
    assert_eq!(
        read("90 km/h").try_cmp(&read("24 m/s")).unwrap(),
        Ordering::Greater
    );
    assert!(
        read("1 m")
            .try_cmp(&AnyQuantity::new(f64::NAN, &unit("m")))
            .is_err()
    );

    // The operators of formulas from two contexts panic; this is an error.
    let (one, two) = (Context::new(), Context::new());
    let x = AnyQuantity::parse_in(&one, "5 m").unwrap();
    let y = AnyQuantity::parse_in(&two, "3 m").unwrap();
    assert!(x.try_add(&y).is_err() && x.try_sub(&y).is_err());
    assert!(x.try_mul(&y).is_err() && x.try_div(&y).is_err() && x.try_scaled(&two.int(2)).is_err());

    // 6 L/100 km and miles per gallon are reciprocals.
    let e = read("0.06 L/km")
        .in_unit(unit("mi/gal_US"))
        .unwrap_err()
        .to_string();
    assert!(e.contains("one is the reciprocal of the other"), "{e}");
    let ratio = read("1").try_div(&read("0.06 L/km")).unwrap();
    assert_eq!(ratio.in_unit(unit("mi/gal_US")).unwrap().round(), 39.0);

    assert_eq!(read("200 g").try_scaled(&2.0).unwrap(), read("400 g"));
    assert!(read("20 °C").try_scaled(&2.0).is_err());
    assert_eq!(read("5 km").show(unit("mi"), 3).unwrap(), "3.11 mi");
    assert_eq!(read("20 °C").show(unit("°F"), 5).unwrap(), "68 °F");
    assert!(read("5 km").show(unit("mi"), 0).is_err());
    assert_eq!((5.0 * KILOMETER).show(MILE, 3).unwrap(), "3.11 mi");
    assert_eq!(
        (0.5 * METER / (1.0 * METER)).show(PERCENT, 2).unwrap(),
        "50 %"
    );
    assert_eq!((1.0 * METER).show(LIGHT_YEAR, 4).unwrap(), "1.057e-16 ly");
    let e = read("5 km").in_unit(unit("1")).unwrap_err().to_string();
    assert!(e.contains("not measured in `1`"), "{e}");

    // A pressure is read as an absolute one if that is asked for.
    let p: AbsolutePressure<f64> = "2 bar".parse().unwrap();
    assert_eq!(Any::from(p).in_unit(unit("bar")).unwrap(), 2.0);
}

/// The message names both sides, with their units.
#[test]
fn another_kind_than_expected() {
    let e = "9.81 m/s^2".parse::<Velocity<f64>>().unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidArgument);
    assert_eq!(
        e.to_string(),
        "reading a quantity: invalid argument: \"9.81 m/s^2\" is an Acceleration (m/s²), expected a Velocity (m/s)"
    );
    let e = "9.81".parse::<Velocity<f64>>().unwrap_err().to_string();
    assert!(
        e.contains("\"9.81\" has no unit, expected a Velocity (m/s)"),
        "{e}"
    );
    assert!("0.5".parse::<Angle<f64>>().is_err());
    assert_eq!("0.5".parse::<Ratio<f64>>().unwrap().number(), 0.5);
}

quantity!(pub Glow(GlowKind): "nt" = LuminousIntensity / Area);
quantity!(pub Ohmic(OhmicKind): "Ω₀" = Voltage / Current);
mod elsewhere {
    use symplex::quantities::*;
    quantity!(pub Work(WorkKind): "J" = Force * Length);
    pub mod inner {
        use symplex::quantities::*;
        quantity!(pub Energy(EnergyKind): "J" = Force * Length);
    }
}

/// The symbol of a kind of one's own: `250 nt` was written and not read.
#[test]
fn own_kinds_are_read_back() {
    let glow = Glow::of(250.0 * CANDELA / (1.0 * SQUARE_METER));
    assert_eq!(glow.to_string(), "250 nt");
    assert_eq!("250 nt".parse::<Glow<f64>>().unwrap(), glow);
    assert_eq!("250 cd/m²".parse::<Glow<f64>>().unwrap(), glow);
    let ohmic = Ohmic::of(3.0 * VOLT / (1.0 * AMPERE));
    for text in [format!("{ohmic}"), format!("{ohmic:#}")] {
        assert_eq!(text.parse::<Ohmic<f64>>().unwrap(), ohmic, "{text}");
    }
    let ctx = Context::new();
    assert_eq!(
        Glow::parse_in(&ctx, "1/2 nt").unwrap().to_string(),
        "1/2 [nt]"
    );
    // Nobody knows it for an `AnyQuantity`, unless the program says it.
    assert!("250 nt".parse::<Any>().is_err());
    let names = UnitNames::standard().with("nt", Unit::<GlowKind>::new("nt", 1, 1));
    assert_eq!(names.quantity("250 nt").unwrap(), glow.into());
    assert_eq!(
        "5 J".parse::<elsewhere::Work<f64>>().unwrap().to_string(),
        "5 J"
    );
    let e = read("5 J")
        .try_into_kind::<elsewhere::inner::EnergyKind>()
        .unwrap_err()
        .to_string();
    assert!(e.contains("two kinds of one name"), "{e}");
}

/// Names of one's own, and a menu.
#[test]
fn own_names() {
    const BUSHEL: Unit<kind::Volume> = Unit::new("bu", 220_244_188_543, 6_250_000_000_000);
    let names = UnitNames::standard()
        .with("ton", SHORT_TON)
        .with("bu", BUSHEL)
        .with("'", FOOT)
        .with("\"", INCH)
        .with("m/s", KNOT)
        .with("fl oz", US_FLUID_OUNCE);
    assert_eq!(
        names.quantity("2 ton").unwrap().to_string(),
        "1814.36948 kg"
    );
    assert_eq!(names.quantity("5' 6\"").unwrap().to_string(), "1.6764 m");
    assert_eq!(names.quantity("5'6\"").unwrap().to_string(), "1.6764 m");
    assert_eq!(
        names.quantity("3 bu/h").unwrap().kind_name(),
        Some("VolumeFlow")
    );
    assert_eq!(names.quantity("9 m/s").unwrap().si(), (9.0 * KNOT).si());
    assert_eq!(names.unit("fl oz").unwrap(), US_FLUID_OUNCE.into());
    // After a degree the quotes stay minutes and seconds.
    assert_eq!(
        names.quantity("1° 30'").unwrap(),
        Any::from(90.0 * ARCMINUTE)
    );
    assert!(names.unit("bus").is_err());

    let menu = |d| {
        names
            .of_dimension(d)
            .map(|u| u.to_string())
            .collect::<Vec<_>>()
    };
    assert_eq!(menu(Velocity::dimension()), ["m/s", "kn", "c", "kn"]);
    assert_eq!(menu(Temperature::dimension()), ["°C", "°F", "K", "°R"]);
    assert_eq!(menu(AngularAcceleration::dimension()), ["1/s²", "rad/s²"]);
    let rates = menu(Frequency::dimension());
    assert_eq!(rates[..3], ["1/s", "rad/s", "Hz"]);
    assert!(menu(Volume::dimension()).starts_with(&["m³".into(), "L".into(), "mL".into()]));
}

/// `AnyUnit` keeps what the typed unit knows.
#[test]
fn units_of_both_layers() {
    fn travels<T: Send + Sync + Clone + std::fmt::Debug + 'static>() {}
    travels::<AnyUnit>();
    travels::<Any>();
    travels::<AnyQuantity>();
    travels::<UnitNames>();
    let ctx = Context::new();
    let kmh: AnyUnit = (KILOMETER / HOUR).into();
    assert_eq!(
        (kmh.to_string(), kmh.to_latex()),
        ("km/h".into(), r"\mathrm{km}/\mathrm{h}".into())
    );
    assert_eq!(
        (kmh.factor_f64(), kmh.factor(&ctx)),
        (1.0 / 3.6, ctx.rational(5, 18))
    );
    assert!(kmh.is_exact() && !unit("kg·G_N").is_exact());
    assert_eq!(unit("m·N"), unit("N·m"));
    assert_ne!(unit("kn"), unit("nmi/h"));
    assert_eq!(unit("m²"), SQUARE_METER.into());
    assert!(
        unit("°C")
            .try_into_unit::<kind::ThermodynamicTemperature>()
            .is_err()
    );
    assert!(unit("Hz").try_into_unit::<kind::AngularVelocity>().is_err());
    assert!(unit("J").try_into_unit::<kind::Torque>().is_err());
    assert!(unit("N·m").try_into_unit::<kind::Torque>().is_ok());
    assert!(unit("m").try_pow(64).is_err());
    // 10⁴⁰⁵ is no `f64`: the first draft made NaN of it.
    assert!(AnyUnit::parse("MHz^63/µg^3").is_err() && unit("Qm").try_pow(12).is_err());
}

// ═══════════════════════════════════════════════════════════════════════════
// No text does harm
// ═══════════════════════════════════════════════════════════════════════════

/// 5,000 random and changed texts: each is read or refused, without a panic.
#[test]
fn random_texts() {
    const PIECES: &[&str] = &[
        "9.81",
        "1e",
        "e",
        "-",
        "−",
        "+",
        " ",
        "  ",
        "/",
        "*",
        "·",
        "^",
        "**",
        "(",
        ")",
        "[",
        "]",
        "√",
        "²",
        "⁻¹",
        "⁻",
        "10",
        "x",
        "×",
        ",",
        ".",
        "m",
        "km",
        "kg",
        "s",
        "°",
        "°C",
        "C",
        "'",
        "\"",
        "′",
        "µ",
        "μ",
        "Ω",
        "per",
        "ton",
        "fl",
        "oz",
        "ft",
        "in",
        "1/2",
        "0",
        "999999999999999999999",
        "_",
        "é",
        "漢",
        "\u{0}",
        "\u{301}",
        "%",
        "k",
        "da",
        "½",
        "℃",
        "metre",
        "light",
        "year",
        "e5",
        "E-3",
        "h30",
        "127",
        "128",
        "-128",
        "\n",
        "🦀",
    ];
    let mut random = Random(64);
    let ctx = Context::new();
    let names = UnitNames::standard()
        .with("🦀", METER)
        .with("e", FOOT)
        .with(" ", INCH)
        .with("", SECOND);
    for i in 0..5000 {
        let mut text = String::new();
        for _ in 0..random.below(12) {
            text.push_str(PIECES[random.below(PIECES.len())]);
        }
        if let Ok(q) = text.parse::<Any>() {
            assert!(q.si().is_finite(), "{text:?}");
        }
        let _ = (
            AnyUnit::parse(&text),
            names.quantity(&text),
            text.parse::<Temperature<f64>>(),
        );
        if i % 10 == 0 {
            let _ = AnyQuantity::parse_in(&ctx, &text);
        }
    }
    for text in [
        "(".repeat(4000),
        "m·".repeat(2000),
        "9".repeat(4096),
        "9".repeat(5000),
        "m^".repeat(2000),
        "√".repeat(1300),
    ] {
        assert!(text.parse::<Any>().is_err());
        assert!(AnyUnit::parse(&text).is_err());
    }
}

/// Every prefix before every unit that takes it: no text has two readings,
/// except those that are another unit's symbol, listed here.  Oracle: the
/// table of symbols.
#[test]
fn no_two_readings() {
    const PREFIXES: &[&str] = &[
        "Q", "R", "Y", "Z", "E", "P", "T", "G", "M", "k", "h", "da", "d", "c", "m", "µ", "n", "p",
        "f", "a", "z", "y", "r", "q",
    ];
    let symbols: Vec<&str> = UNITS.iter().map(|u| u.part.sym).collect();
    let mut other = Vec::new();
    for prefix in PREFIXES {
        for symbol in &symbols {
            let text = format!("{prefix}{symbol}");
            let (Ok(whole), Ok(base)) = (AnyUnit::parse(&text), AnyUnit::parse(symbol)) else {
                continue;
            };
            if whole.to_string() != text || whole.dimension() != base.dimension() {
                other.push(text);
            }
        }
    }
    other.sort();
    other.dedup();
    // Each is a symbol of the table; `hbar` is the ASCII form of ħ.
    assert_eq!(
        other,
        [
            "Gs", "PS", "Pa", "au", "cd", "ft", "ha", "hbar", "min", "pc", "yd"
        ]
    );
}
