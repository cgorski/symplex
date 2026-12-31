//! Block 23 (0.65.0): what the old units module could and the new one could not.
//! Every test names its oracle.

use std::f64::consts::LN_2;

use symplex::prelude::*;
use symplex::quantities::{unit::*, *};

// ═══════════════════════════════════════════════════════════════════════════
// From a number or an expression into the types, and back
// ═══════════════════════════════════════════════════════════════════════════

/// Before 0.65 a value that counts SI units had no way into the types but
/// `Force::of(x * (KILOGRAM * METER / SECOND.pow::<2>()))`.
/// Oracle: `si`, the inverse, and the same quantity made with its unit.
#[test]
fn from_si_is_the_inverse_of_si() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let f = Force::from_si(9.81);
    assert_eq!((f, *f.si()), (9.81 * NEWTON, 9.81));
    let exact = Force::from_si(ctx.rational(981, 100));
    assert_eq!(exact.to_string(), "981/100 [N]");
    // A place on a scale counts kelvin, and a pure number itself.
    assert_eq!(Temperature::from_si(293.15), 20.0 * CELSIUS);
    assert_eq!(
        Ratio::from_si(ctx.rational(1, 2)).number(),
        ctx.rational(1, 2)
    );
    // It trusts: whoever writes a length here has a length.
    let l = Length::symbol(&ctx, "l")?;
    assert_eq!(Force::from_si(l.si().clone()).to_string(), "l [N]");
    assert!(Force::try_from_ex(l.si()).is_err());
    const ONE_BAR: Pressure<f64> = Pressure::from_si(1e5);
    assert_eq!(ONE_BAR, 1.0 * BAR);
    Ok(())
}

/// Sixteen methods of the old types (`expand`, `factor`, `collect`, …) are one.
/// Oracle: the method of `Ex` on the raw expression.
#[test]
fn rewrite_reaches_every_form() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; a: Length, b: Length);
    let square = Area::of((&a + &b).pow::<2>());
    let forms: [fn(&Ex) -> Ex; 4] = [
        |e| e.expand(),
        |e| e.simplify(),
        |e| e.together(),
        |e| e.eval(),
    ];
    for form in forms {
        let q = square.rewrite(form);
        assert_eq!(*q.si(), form(square.si()));
        assert_eq!(dimension_of(q.si())?, Area::dimension());
    }
    let back = square.rewrite(|e| e.expand().factor(a.si()));
    assert_eq!(back.to_string(), "(a + b)^2 [m²]");
    Ok(())
}

/// Oracle: `Ex::eval_f64` of the raw expression; mpmath, `mp.dps = 30`:
/// `sqrt(2*mpf(980665)/100000*20)` = 19.8057062484527423125…
#[test]
fn eval_f64_keeps_the_kind() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; h: Length);
    let v = Velocity::of((2 * (&h * &(ctx.int(1) * STANDARD_GRAVITY))).sqrt());
    let at = v.subs(&h, &(ctx.int(20) * METER));
    let fast: Velocity<f64> = at.eval_f64()?;
    assert_eq!(*fast.si(), at.si().eval_f64()?);
    assert_eq!(*fast.si(), 19.805_706_248_452_742);
    // A symbol without a value has no number.
    assert!(v.eval_f64().is_err());
    // −1 has no real root: an error, not NaN.
    let i = Length::of((ctx.int(-1) * SQUARE_METER).sqrt());
    assert!(i.eval_f64().is_err());
    Ok(())
}

// ═══════════════════════════════════════════════════════════════════════════
// Integrals
// ═══════════════════════════════════════════════════════════════════════════

/// Oracle: `Ex::integrate` of the raw expression, and `dimension_of`.
#[test]
fn an_integral_has_the_dimension_of_the_product() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; k: Stiffness, s: Length, t: Time, w: AngularVelocity [Positive], v: Velocity);
    let work = Energy::of(Force::of(&k * &s).integrate(&s));
    assert_eq!(work.to_string(), "1/2*k*s^2 [J]");
    assert_eq!(*work.si(), (k.si() * s.si()).integrate(s.si()));
    let way = Length::of((&v * &(&w * &t).cos()).try_integrate(&t)?);
    assert_eq!(dimension_of(way.si())?, Length::dimension());
    assert!(
        Velocity::of(way.diff(&t))
            .equals(&Velocity::of(&v * &(&w * &t).cos()))
            .is_true()
    );
    // The kelvin over a difference of temperatures: a heat.
    quantities!(ctx; c: HeatCapacity, temp: Temperature);
    assert_eq!(Energy::of(c.integrate(&temp)).to_string(), "c*temp [J]");
    Ok(())
}

/// Without an antiderivative `integrate` gives the formal integral, which has
/// a dimension too, and `try_integrate` an error.
#[test]
fn an_integral_that_is_not_found() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; v: Velocity, t: Time, s: Time);
    let x = &t / &s;
    let odd = &v * &(x.sin().exp() * x.cos().cos()).sin();
    let formal = Length::of(odd.integrate(&t));
    assert!(formal.si().has_unevaluated());
    assert_eq!(dimension_of(formal.si())?, Length::dimension());
    assert!(odd.try_integrate(&t).is_err());
    Ok(())
}

// ═══════════════════════════════════════════════════════════════════════════
// Units as constants of a formula
// ═══════════════════════════════════════════════════════════════════════════

/// `ctx.int(1) * SPEED_OF_LIGHT` is 299792458, and `m*c^2` was printed as
/// `89875517873681764*m`.  Oracle: that product, exactly.
#[test]
fn a_constant_prints_its_name_and_has_its_value() -> Result<(), SymplexError> {
    let ctx = Context::new();
    quantities!(ctx; m: Mass, f: Frequency, r: Length);
    let c = SPEED_OF_LIGHT.constant(&ctx);
    let rest = Energy::of(&m * &c.pow::<2>());
    assert_eq!(rest.to_string(), "m*c^2 [J]");
    let numbers = Energy::of(&m * &(ctx.int(1) * SPEED_OF_LIGHT).pow::<2>());
    assert_eq!(numbers.to_string(), "89875517873681764*m [J]");
    let gram = |e: &Energy| e.subs(&m, &(ctx.int(1) * GRAM)).eval_f64();
    assert_eq!(gram(&rest)?, gram(&numbers)?);

    let photon = Energy::of(PLANCK.constant(&ctx) * &f);
    assert_eq!(photon.to_string(), "f*h_P [J]");
    let pull = Force::of(GRAVITATIONAL_CONSTANT.constant(&ctx) * m.pow::<2>() / r.pow::<2>());
    assert_eq!(dimension_of(pull.si())?, Force::dimension());
    Ok(())
}

/// Every unit of the library that may stand in a product: the value is that of
/// the unit, exactly, and `dimension_of` knows the name.
/// Oracle: `Unit::factor`, which is compared with pint.
#[test]
fn every_unit_as_a_constant() -> Result<(), SymplexError> {
    let ctx = Context::new();
    macro_rules! check {
        ($($unit:ident)*) => { $(
            let q = $unit.constant(&ctx);
            let factor = $unit.factor(&ctx).eval_decimal(40)?;
            assert_eq!(q.si().eval_decimal(40)?, factor, stringify!($unit));
            let one = dimension_of(q.si())? == DimValue::default();
            assert!(
                dimension_of(q.si())? == AnyUnit::from($unit).dimension()
                    || one && *q.si() == ctx.one(),
                "{}: {q}", stringify!($unit)
            );
        )* };
    }
    check! {
        METER KILOMETER ANGSTROM INCH PARSEC GRAM POUND ELECTRON_MASS HOUR DEGREE ARCSECOND
        REVOLUTION PERCENT PER_MILLE KNOT SPEED_OF_LIGHT STANDARD_GRAVITY POUND_FORCE CALORIE
        ELECTRONVOLT HORSEPOWER TORR FAHRENHEIT_DEGREES MICROAMPERE MEGOHM ELEMENTARY_CHARGE
        MICROFARAD RPM CURIE HECTARE US_GALLON PLANCK REDUCED_PLANCK BOLTZMANN
        GRAVITATIONAL_CONSTANT AVOGADRO MOLAR_GAS_CONSTANT VACUUM_PERMITTIVITY
        VACUUM_PERMEABILITY SQUARE_METER RADIAN_PER_SECOND
    }
    // A product of units: each part has its name.
    let mass = (MEGAELECTRONVOLT / SPEED_OF_LIGHT.pow::<2>()).constant(&ctx);
    assert_eq!(mass.si().to_string(), "c^(-2)*MeV");
    assert_eq!((KILOMETER / HOUR).constant(&ctx).si().to_string(), "km/h");
    assert_eq!(dimension_of(mass.si())?, Mass::dimension());
    let odd = (KILOMETER.sqrt() / HOUR).constant(&ctx);
    assert_eq!(dimension_of(odd.si())?, odd_dimension());
    // With a prefix, from a text; and a name with another value.
    let pressure = "hPa".parse::<Unit<kind::Pressure>>()?.constant(&ctx);
    assert_eq!(dimension_of(pressure.si())?, Pressure::dimension());
    assert!(dimension_of(&ctx.physical_constant("hPa", ctx.int(5))).is_err());
    // An hour and Planck's constant under the letter of the books.
    let h = (
        HOUR.constant(&ctx),
        ctx.physical_constant("h", PLANCK.factor(&ctx)),
    );
    assert_eq!(dimension_of(h.0.si())?, Time::dimension());
    assert_eq!(dimension_of(&h.1)?, Action::dimension());
    // A symbol of the same name is something else.
    let c = Velocity::symbol(&ctx, "c")?;
    let ratio = Ratio::of(&c / &SPEED_OF_LIGHT.constant(&ctx));
    assert!(ratio.equals(&Ratio::from_si(ctx.one())).is_unknown());
    // The elementary charge is not Euler's number.
    let e = ELEMENTARY_CHARGE.constant(&ctx);
    assert_eq!(e.si().to_string(), "e_0");
    let latex = |q: &Ex| q.to_latex();
    assert_eq!(latex(REDUCED_PLANCK.constant(&ctx).si()), r"\hbar");
    assert_eq!(
        latex(VACUUM_PERMITTIVITY.constant(&ctx).si()),
        r"\epsilon_{0}"
    );
    Ok(())
}

/// √m/s
fn odd_dimension() -> DimValue {
    let root = Length::dimension().checked_sqrt();
    root.and_then(|d| d.checked_div(Time::dimension())).unwrap()
}

/// A unit of one's own is a constant as well; its dimension is told to
/// `dimension_of` by its name.
#[test]
fn a_constant_of_ones_own() -> Result<(), SymplexError> {
    const SMOOT: Unit<kind::Length> = Unit::new("smoot", 8509, 5000);
    let ctx = Context::new();
    let bridge = Length::of(SMOOT.constant(&ctx) * 364);
    assert_eq!(bridge.to_string(), "364*smoot [m]");
    assert_eq!(bridge.show(METER, 6)?, "619.455 m");
    assert!(dimension_of(bridge.si()).is_err());
    ctx.declare_dimension("smoot", Length::dimension())?;
    assert_eq!(dimension_of(bridge.si())?, Length::dimension());
    Ok(())
}

// ═══════════════════════════════════════════════════════════════════════════
// The nine units
// ═══════════════════════════════════════════════════════════════════════════

/// The units that only the old module had.  Their factors are compared with
/// pint in `unit_factors.rs`; here are the names that a text has for them.
/// Oracle: pint 0.26.2, `Quantity(540, "degree_Rankine").to("kelvin")` is 300,
/// `Quantity(72, "beats_per_minute").to("hertz")` 1.2.
#[test]
fn units_of_the_old_module() -> Result<(), SymplexError> {
    assert_eq!(*(540.0 * RANKINE).si(), 300.0);
    let ctx = Context::new();
    assert_eq!(
        (ctx.int(0) * FAHRENHEIT).in_unit(RANKINE),
        ctx.rational(45_967, 100)
    );
    assert_eq!((72.0 * BPM).to_string(), "1.2 Hz");
    for (text, unit) in [
        ("nF", AnyUnit::from(NANOFARAD)),
        ("mΩ", MILLIOHM.into()),
        ("mohm", MILLIOHM.into()),
        ("µH", MICROHENRY.into()),
        ("mAh", MILLIAMPERE_HOUR.into()),
        ("milliampere hours", MILLIAMPERE_HOUR.into()),
        ("°R", RANKINE.into()),
        ("degR", RANKINE.into()),
        ("rankine", RANKINE.into()),
        ("bpm", BPM.into()),
        ("pt_US", US_PINT.into()),
        ("us pints", US_PINT.into()),
        ("qt_US", US_QUART.into()),
        ("tbsp_US", US_TABLESPOON.into()),
        // `{:#}` writes the first, and wrote the second up to 0.64.
        ("epsilon_0", VACUUM_PERMITTIVITY.into()),
        ("eps_0", VACUUM_PERMITTIVITY.into()),
    ] {
        assert_eq!(text.parse::<AnyUnit>()?, unit, "{text}");
    }
    // As a kelvin, a degree of Rankine alone is a place or a distance.
    let read: AnyQuantity = "9 °R".parse()?;
    assert_eq!(Temperature::try_from(read.clone())?, 9.0 * RANKINE);
    assert_eq!(TemperatureDifference::try_from(read)?, 5.0 * KELVINS);
    // The names without a country stay refused, and the message has the new ones.
    for (name, choice) in [
        ("pt", "`pt_US`"),
        ("quart", "`qt_US`"),
        ("tbsp", "`tbsp_US`"),
    ] {
        let e = name.parse::<AnyUnit>().unwrap_err().to_string();
        assert!(e.contains("several meanings") && e.contains(choice), "{e}");
    }
    Ok(())
}

// ═══════════════════════════════════════════════════════════════════════════
// Functions of a pure number
// ═══════════════════════════════════════════════════════════════════════════

/// Oracle: mpmath at 25 and 40 digits, of the exact numbers 3/5 and 3/2;
/// artanh(3/5) is ln 2.
#[test]
fn hyperbolic_functions_and_powers_of_a_number() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let near = |x: f64, y: f64| (x - y).abs() <= 2.0 * f64::EPSILON * y.abs();
    let (x, z) = (0.6 * METER / (1.0 * METER), Ratio::from_si(1.5));
    let (ex, ez) = (
        Ratio::from_si(ctx.rational(3, 5)),
        Ratio::from_si(ctx.rational(3, 2)),
    );
    for (name, fast, exact, value) in [
        ("sinh", x.sinh(), ex.sinh(), 0.636_653_582_148_241_3),
        ("cosh", x.cosh(), ex.cosh(), 1.185_465_218_242_267_8),
        ("tanh", x.tanh(), ex.tanh(), 0.537_049_566_998_035_3),
        ("asinh", x.asinh(), ex.asinh(), 0.568_824_898_732_247_5),
        ("acosh", z.acosh(), ez.acosh(), 0.962_423_650_119_206_9),
        ("atanh", x.atanh(), ex.atanh(), LN_2),
        (
            "powf",
            x.powf(&2.5),
            ex.powf(&ctx.rational(5, 2)),
            0.278_854_800_926_934_04,
        ),
    ] {
        assert!(near(*fast.si(), value), "{name}: {fast} {value}");
        assert_eq!(*exact.eval_f64()?.si(), value, "{name}");
    }
    // The sinh of an angle is allowed, as its exp is.
    assert_eq!((0.6 * RADIAN).sinh(), x.sinh());
    // An exponent that is a symbol; one that is a quantity.
    quantities!(ctx; re: Ratio, n: Ratio);
    assert_eq!(re.powf(&n.number()).to_string(), "re^n");
    assert!(Ratio::from_si(-2.0).powf(&0.5).si().is_nan());
    assert_eq!(Ratio::from_si(-2.0).powf(&3.0), Ratio::from_si(-8.0));
    Ok(())
}

// ═══════════════════════════════════════════════════════════════════════════
// Dimensions as values
// ═══════════════════════════════════════════════════════════════════════════

/// Oracle: the types, whose arithmetic is done by the compiler, and `i32`.
#[test]
fn arithmetic_of_dimensions() {
    let (l, t) = (Length::dimension(), Time::dimension());
    assert_eq!(l.checked_div(t), Some(Velocity::dimension()));
    assert_eq!(l.checked_pow(2), Some(Area::dimension()));
    assert_eq!(l.checked_pow(0), Some(DimValue::default()));
    let toughness = Pressure::dimension().checked_mul(l.checked_sqrt().unwrap());
    assert_eq!(toughness, Some(FractureToughness::dimension()));
    assert_eq!(l.checked_sqrt().and_then(DimValue::checked_sqrt), None);

    // Every pair of half steps of one power, the bound included.
    let of = |halves: i8| DimValue([halves, 0, 0, 0, 0, 0, 0]);
    let fits = |h: i32| i8::try_from(h).ok().filter(|&h| h > i8::MIN).map(of);
    for a in i8::MIN..=i8::MAX {
        for b in i8::MIN..=i8::MAX {
            let (x, y) = (i32::from(a), i32::from(b));
            assert_eq!(of(a).checked_mul(of(b)), fits(x + y), "{a} + {b}");
            // −128 itself has no opposite, and no result.
            let quotient = if b == i8::MIN { None } else { fits(x - y) };
            assert_eq!(of(a).checked_div(of(b)), quotient, "{a} - {b}");
            assert_eq!(of(a).checked_pow(b), fits(x * y), "{a} * {b}");
        }
        let root = (a % 2 == 0).then(|| of(a / 2));
        assert_eq!(of(a).checked_sqrt(), root, "{a}");
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Formulas of physics books: the typed call and the raw one
// ═══════════════════════════════════════════════════════════════════════════

/// A formula of `pint_formulas.tsv` that is right: its right side.
struct Formula {
    ctx: Context,
    text: &'static str,
    value: Ex,
    symbols: Vec<(Ex, DimValue)>,
}

fn formulas() -> Vec<Formula> {
    let rows = include_str!("pint_formulas.tsv").lines();
    rows.filter(|row| row.ends_with("\tok"))
        .map(|row| {
            let [symbols, text, _] = row.split('\t').collect::<Vec<_>>()[..] else {
                panic!("three columns: {row}");
            };
            let ctx = Context::new();
            let symbols = symbols.split(',').map(|symbol| {
                let (name, halves) = symbol.split_once('=').unwrap();
                let halves: Vec<i8> = halves.split(' ').map(|h| h.parse().unwrap()).collect();
                let dim = DimValue(halves.try_into().unwrap());
                (ctx.declare_dimension(name, dim).unwrap(), dim)
            });
            let symbols = symbols.collect();
            let value = ctx.parse(text.split_once('=').unwrap().1).unwrap();
            Formula {
                ctx,
                text,
                value,
                symbols,
            }
        })
        .collect()
}

/// A result of the types: the expression, and the dimension of its type.
type Typed = Result<(Ex, DimValue), SymplexError>;

fn typed<K: QuantityKind>(q: Quantity<K>) -> (Ex, DimValue) {
    (q.si().clone(), Quantity::<K>::dimension())
}

/// `$body` with `$K` as the first kind of the list that has the dimension.
macro_rules! with_kind {
    ($dim:expr, $K:ident in [$($Name:ident)*] $body:expr) => { $(
        if $dim == <kind::$Name as QuantityKind>::DIM {
            type $K = kind::$Name;
            Some($body)
        } else )* { None }
    };
}

/// Every operation of the types on `f`, a formula of dimension `of`, with
/// respect to `x`, a symbol of dimension `by`, at the place `at`.
fn by_the_types(f: &Ex, of: DimValue, x: &Ex, by: DimValue, at: &Ex) -> Option<[Typed; 6]> {
    with_kind!(of, K in [
        Ratio Length Mass Time TemperatureDifference Velocity AngularVelocity Force Energy Power
        Pressure Voltage Resistance MagneticFluxDensity Stiffness HeatFlux
    ] {
        let q = Quantity::<K>::from_si(f.clone());
        with_kind!(by, X in [
            Ratio Length Mass Time TemperatureDifference Area Velocity Acceleration
            AngularVelocity Force Energy Pressure Charge Current AngularMomentum
        ] {
            let x = Quantity::<X>::from_si(x.clone());
            let at = Quantity::<X>::from_si(at.clone());
            [
                Ok(typed(q.integrate(&x))),
                q.try_integrate(&x).map(typed),
                q.try_limit(&x, &at).map(typed),
                q.try_series(&x, &at, 3).map(typed),
                Ok(typed(q.rewrite(|e| e.expand()))),
                Ok(typed(q.diff(&x))),
            ]
        })
    })
    .flatten()
}

/// 500 random draws of a formula, one of its symbols and a place (a symbol of
/// that kind, zero, or infinity).  Each operation gives what the same call on
/// the raw expression gives, a refusal included, and the dimension of its type
/// is the one that `dimension_of` finds in the result.
///
/// Oracles: `Ex`, and the formulas that pint has judged.
#[test]
fn typed_and_raw_calls_agree_on_500_random_draws() -> Result<(), SymplexError> {
    const NAMES: [&str; 6] = [
        "integrate",
        "try_integrate",
        "try_limit",
        "try_series",
        "rewrite",
        "diff",
    ];
    let formulas = formulas();
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut below = |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        usize::try_from(state % u64::try_from(n).unwrap()).unwrap()
    };
    let (mut draws, mut refused, mut unread, mut wrong) = (0, [0; 6], [0; 6], Vec::new());
    while draws < 500 {
        let f = &formulas[below(formulas.len())];
        let (x, by) = &f.symbols[below(f.symbols.len())];
        let at = match below(3) {
            0 => f.ctx.declare_dimension(&format!("place{draws}"), *by)?,
            1 => f.ctx.zero(),
            _ => f.ctx.infinity(),
        };
        let of = dimension_of(&f.value)?;
        let Some(found) = by_the_types(&f.value, of, x, *by, &at) else {
            continue; // a kind that is not in the lists
        };
        draws += 1;
        let raw = [
            Ok(f.value.integrate(x)),
            f.value.try_integrate(x),
            f.value.try_limit(x, &at),
            f.value.try_series(x, &at, 3),
            Ok(f.value.expand()),
            Ok(f.value.diff(x)),
        ];
        let dims = [
            of.checked_mul(*by),
            of.checked_mul(*by),
            Some(of),
            Some(of),
            Some(of),
            of.checked_div(*by),
        ];
        for (i, ((typed, raw), dim)) in found.into_iter().zip(raw).zip(dims).enumerate() {
            let what = || format!("{} of {} by {x} at {at}", NAMES[i], f.text);
            match (typed, raw) {
                (Ok((value, of_type)), Ok(raw)) => {
                    if value != raw || Some(of_type) != dim {
                        wrong.push(format!("{}: {value} [{of_type}], raw {raw}", what()));
                    }
                    match dimension_of(&value) {
                        Ok(d) if d == of_type || value.is_zero() == Some(true) => {}
                        // An infinity fits every dimension.
                        Ok(_) if value.to_string().contains("oo") => {}
                        Ok(d) => wrong.push(format!("{}: {value} is in {d}", what())),
                        // `ln(r)` of a length `r`, from ∫ dr/r.
                        Err(_) if i < 2 && value.to_string().contains("ln(") => unread[i] += 1,
                        Err(e) => wrong.push(format!("{}: {value}: {e}", what())),
                    }
                }
                (Err(_), Err(_)) => refused[i] += 1,
                (typed, raw) => wrong.push(format!("{}: {typed:?}, raw {raw:?}", what())),
            }
        }
    }
    println!("{draws} draws; refused {refused:?}; dimension not read {unread:?}");
    assert!(
        wrong.is_empty(),
        "{} of them:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
    Ok(())
}
