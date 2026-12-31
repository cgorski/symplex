//! Tests of block 23 (0.65.0), lane S1: a symbol keeps the kind it was declared with; functions at the edge of their domain.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.64.0, release build.

use symplex::certificates::{BoxBound, BoxCertificate, prove_nonnegative_on_box};
use symplex::errors::ErrorKind;
use symplex::prelude::*;
use symplex::quantities::__private::KINDS;
use symplex::quantities::*;
use symplex::tree::{Declarations, ExprTree};

// ═══════════════════════════════════════════════════════════════════════════
// 1. A symbol is of one kind (B-C19-13)
// ═══════════════════════════════════════════════════════════════════════════

type Declare = fn(&Context, &str) -> Result<Ex, SymplexError>;

/// The kinds by name, each with its `symbol`.
macro_rules! kinds {
    ($($Kind:ident)*) => {
        [$((stringify!($Kind), (|ctx, name| Ok($Kind::symbol(ctx, name)?.si().clone())) as Declare)),*]
    };
}

const DECLARE: [(&str, Declare); 73] = kinds! {
    Ratio Angle SolidAngle Length Mass Time Current TemperatureDifference Temperature ThermodynamicTemperature Amount
    LuminousIntensity LuminousFlux Area Volume Wavenumber Velocity Acceleration Jerk AngularVelocity Frequency Activity
    AngularAcceleration Force Energy Torque Power Pressure AbsolutePressure EnergyDensity Stiffness SurfaceTension Damping
    MassFlow VolumeFlow Momentum AngularMomentum Action MomentOfInertia Density SpecificVolume DynamicViscosity
    KinematicViscosity Diffusivity Charge Voltage Resistance Conductance Capacitance Inductance MagneticFlux
    MagneticFluxDensity ElectricField Resistivity Permittivity Permeability HeatCapacity Entropy SpecificHeatCapacity
    ThermalConductivity HeatTransferCoefficient HeatFlux MolarMass Concentration CatalyticActivity MolarFlow Illuminance
    Luminance SpecificEnergy AbsorbedDose DoseEquivalent FractureToughness VoltageNoise
};

/// What a refused declaration says after "is already declared as".
fn refusal<T: std::fmt::Debug>(declared: Result<T, SymplexError>) -> String {
    let e = declared.unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidArgument, "{e}");
    let text = e.to_string();
    let (_, said) = text
        .split_once("` is already declared as ")
        .unwrap_or_else(|| panic!("{text}"));
    said.to_owned()
}

/// An energy `E` and a torque `E` were one symbol without a word: `E/E` was 1.  So were `f` in hertz and `f` in radians
/// per second (their quotient is 2π for one motion), and a temperature `T` and a difference `T`.
///
/// Oracle: the rule for two dimensions, which are refused in the same words since 0.63.
#[test]
fn an_energy_cannot_become_a_torque() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let e = Energy::symbol(&ctx, "E")?;
    assert_eq!(
        Torque::symbol(&ctx, "E").unwrap_err().to_string(),
        "symbol declaration: invalid argument: `E` is already declared as an Energy in this context; use another name"
    );
    assert_eq!(
        refusal(Torque::symbol_with(&ctx, "E", &[Assumption::Positive])),
        "an Energy in this context; use another name"
    );
    // Nothing of the refused declaration stays.
    assert_eq!(e.si().is_positive(), None);
    assert_eq!(e.to_string(), "E [J]");
    assert_eq!(Energy::symbol(&ctx, "E")?.si(), e.si());

    Frequency::symbol(&ctx, "f")?;
    assert_eq!(
        refusal(AngularVelocity::symbol(&ctx, "f")),
        "a Frequency in this context; use another name"
    );
    // Another context is another table.
    assert!(Torque::symbol(&Context::new(), "E").is_ok());
    Ok(())
}

/// A place on a scale and its distance from the zero are often written with one letter.  The message says how one is made
/// from the other.
///
/// Oracle: `Point::AboveZero` of the two kinds that have one, through `absolute` and `above_zero`.
#[test]
fn the_refusal_names_the_way_from_a_temperature_to_the_absolute_one() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let t = Temperature::symbol(&ctx, "T")?;
    assert_eq!(
        refusal(ThermodynamicTemperature::symbol(&ctx, "T")),
        "a Temperature in this context; use another name, or its `.absolute()`"
    );
    assert_eq!(
        refusal(TemperatureDifference::symbol(&ctx, "T")),
        "a Temperature in this context; use another name"
    );
    let absolute: ThermodynamicTemperature = t.absolute();
    assert_eq!(absolute.si(), t.si());

    let p = Pressure::symbol(&ctx, "p")?;
    assert_eq!(
        refusal(AbsolutePressure::symbol(&ctx, "p")),
        "a Pressure in this context; use another name, or `AbsolutePressure::above_zero` of it"
    );
    assert_eq!(AbsolutePressure::above_zero(p.clone()).si(), p.si());
    Ok(())
}

/// Every pair of kinds in both orders: 73 × 73.
///
/// Oracle: the rule, from the table of kinds alone.  The same kind is the same symbol; another dimension is refused with
/// the dimension, another kind of the same dimension with its name.
#[test]
fn every_pair_of_kinds_in_both_orders() {
    let names: Vec<&str> = KINDS.iter().map(|k| k.name).collect();
    assert_eq!(DECLARE.map(|(name, _)| name).as_slice(), names);
    let (mut same_dimension, mut other_dimension) = (0, 0);
    for (first, (name, declare)) in KINDS.iter().zip(DECLARE) {
        for (second, (again, declare_again)) in KINDS.iter().zip(DECLARE) {
            let ctx = Context::new();
            let q = declare(&ctx, "q").unwrap();
            let got = declare_again(&ctx, "q");
            if name == again {
                assert_eq!(got.unwrap(), q, "{name}");
                continue;
            }
            let said = refusal(got);
            assert!(
                said.contains(" in this context; use another name"),
                "{said}"
            );
            let article = if name.starts_with(['A', 'E', 'I']) {
                "an"
            } else {
                "a"
            };
            let by_kind = said.starts_with(&format!("{article} {name} in this"));
            assert_eq!(by_kind, first.dim == second.dim, "{name}, {again}: {said}");
            if by_kind {
                same_dimension += 1;
            } else {
                other_dimension += 1;
            }
            // The first is what it was.
            assert_eq!(declare(&ctx, "q").unwrap(), q);
        }
    }
    assert_eq!(same_dimension + other_dimension, 73 * 72);
    assert_eq!(same_dimension, 48);
}

/// What says nothing about a kind is not refused, and takes none away: a dimension alone, a product without a name, a
/// plain symbol.  A kind can be added to them later.
///
/// Oracle: the rule for facts, "a second declaration only adds".
#[test]
fn a_dimension_without_a_kind_goes_with_every_kind() -> Result<(), SymplexError> {
    type Bare = Times<Force, Length>;
    let ctx = Context::new();
    let e = ctx.declare_dimension("E", Energy::dimension())?;
    assert_eq!(&e, Bare::symbol(&ctx, "E")?.si());
    assert_eq!(&e, Torque::symbol(&ctx, "E")?.si());
    // Now it is a torque, whatever else is said without a kind.
    ctx.declare_dimension("E", Energy::dimension())?;
    Bare::symbol(&ctx, "E")?;
    ctx.symbol_with("E", &[Assumption::Real])?;
    assert_eq!(
        refusal(Energy::symbol(&ctx, "E")),
        "a Torque in this context; use another name"
    );
    assert_eq!(&e, Torque::symbol(&ctx, "E")?.si());
    Ok(())
}

/// Kinds of a program's own are told apart by their names.
#[test]
fn kinds_of_ones_own() -> Result<(), SymplexError> {
    quantity!(Width(WidthKind) = Length);
    quantity!(Height(HeightKind) = Length);
    let ctx = Context::new();
    let w = Width::symbol(&ctx, "w")?;
    assert_eq!(Width::symbol(&ctx, "w")?.si(), w.si());
    for said in [
        refusal(Height::symbol(&ctx, "w")),
        refusal(Length::symbol(&ctx, "w")),
    ] {
        assert_eq!(said, "a Width in this context; use another name");
    }
    Length::symbol(&ctx, "l")?;
    assert_eq!(
        refusal(Width::symbol(&ctx, "l")),
        "a Length in this context; use another name"
    );
    Ok(())
}

/// Every copy of a formula knows the kinds: `compact`, JSON, `to_tree` with `declarations`, also for the function in
/// `x(t)`.  A context where the symbol is another kind refuses the copy and declares nothing.
///
/// Oracle: the declarations of the context that wrote it.
#[test]
fn copies_keep_the_kind() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let e = Energy::symbol(&ctx, "E")?;
    let f = Frequency::symbol_with(&ctx, "f", &[Assumption::Positive])?;
    Torque::symbol(&ctx, "M")?;
    let formula = e.si() / f.si() * ctx.function("M")?.apply(&[f.si()]);

    let (compacted, moved) = ctx.compact(std::slice::from_ref(&formula));
    let read = Context::new();
    let back = read.from_json(&formula.to_json()?).unwrap();
    let declared = Context::new();
    let text = serde_json::to_string(&(formula.to_tree(), formula.declarations())).unwrap();
    let (tree, declarations): (ExprTree, Declarations) = serde_json::from_str(&text).unwrap();
    assert_eq!(declarations, formula.declarations());
    declared.declare(&declarations)?;
    let built = declared.from_tree(&tree);

    for (copy, text) in [
        (&compacted, moved[0].to_string()),
        (&read, back.to_string()),
        (&declared, built.to_string()),
    ] {
        assert_eq!(text, formula.to_string());
        assert!(refusal(Torque::symbol(copy, "E")).starts_with("an Energy in"));
        assert!(refusal(AngularVelocity::symbol(copy, "f")).starts_with("a Frequency in"));
        assert!(refusal(Energy::symbol(copy, "M")).starts_with("a Torque in"));
        assert_eq!(Frequency::symbol(copy, "f")?.si().is_positive(), Some(true));
    }

    let other = Context::new();
    let f = AngularVelocity::symbol(&other, "f")?;
    let said = other
        .from_json(&formula.to_json()?)
        .unwrap_err()
        .to_string();
    assert!(
        said.contains("`f` is already declared as an AngularVelocity"),
        "{said}"
    );
    assert!(refusal(other.declare(&declarations)).starts_with("an AngularVelocity"));
    assert_eq!(f.si().is_positive(), None);
    assert!(Torque::symbol(&other, "E").is_ok());
    Ok(())
}

/// The written form: the kinds stand in a field of their own in the root.  In the entries of `declarations` 0.63 and 0.64
/// would refuse them ("unknown field `kind`"); a field of the root they skip.
///
/// Oracle: written by hand from the documentation of `to_json`; both versions read it (the notes of the lane have the run).
#[test]
fn the_written_form_of_a_kind_is_pinned() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let e = Energy::symbol_with(&ctx, "E", &[Assumption::Positive])?;
    let json = e.si().to_json()?;
    assert_eq!(
        json,
        r#"{"type":"Symbol","name":"E","declarations":[{"name":"E","facts":["real","positive"],"dimension":{"length":2,"mass":1,"time":-2}}],"kinds":[{"name":"E","kind":"Energy"}]}"#
    );
    assert_eq!(Context::new().from_json(&json).unwrap().to_json()?, json);
    assert_eq!(
        serde_json::to_string(&e.si().declarations()).unwrap(),
        r#"[{"name":"E","facts":["real","positive"],"dimension":{"length":2,"mass":1,"time":-2},"kind":"Energy"}]"#
    );
    // Without a kind the text is that of 0.64.
    let plain = Context::new();
    let l = plain.declare_dimension("l", Length::dimension())?;
    assert_eq!(
        l.to_json()?,
        r#"{"type":"Symbol","name":"l","declarations":[{"name":"l","dimension":{"length":1}}]}"#
    );
    Ok(())
}

/// A document of 0.63 or 0.64 has no kinds.  It is read where the symbol has one, which it keeps, and where it has none.
///
/// Oracle: the text is what 0.64.0 writes for `Torque::symbol_with(&ctx, "E", &[Positive])`.
#[test]
fn a_document_without_kinds_reads_as_before() -> Result<(), SymplexError> {
    let old = r#"{"type":"Symbol","name":"E","declarations":[{"name":"E","facts":["real","positive"],"dimension":{"length":2,"mass":1,"time":-2}}]}"#;
    let ctx = Context::new();
    let e = Energy::symbol(&ctx, "E")?;
    assert_eq!(&ctx.from_json(old).unwrap(), e.si());
    assert_eq!(e.si().is_positive(), Some(true));
    assert!(refusal(Torque::symbol(&ctx, "E")).starts_with("an Energy"));

    let ctx = Context::new();
    let e = ctx.from_json(old).unwrap();
    assert_eq!(Torque::symbol(&ctx, "E")?.si(), &e);
    Ok(())
}

/// A kind that belongs to nothing, or a second one, is an error and not skipped.
#[test]
fn malformed_kinds_are_errors() {
    let document = |declarations: &str, kinds: &str| {
        format!(r#"{{"type":"Symbol","name":"E","declarations":{declarations},"kinds":{kinds}}}"#)
    };
    let e = r#"[{"name":"E","dimension":{"time":1}}]"#;
    let good = r#"[{"name":"E","kind":"Time"}]"#;
    assert!(Context::new().from_json(&document(e, good)).is_ok());
    for (declarations, kinds, why) in [
        ("[]", good, "needs one declaration of 'E'"),
        (
            r#"[{"name":"E","facts":["real"]}]"#,
            good,
            "with a dimension",
        ),
        (
            e,
            r#"[{"name":"E","kind":"Time"},{"name":"E","kind":"Time"}]"#,
            "no other kind",
        ),
        (e, r#"[{"name":"E","kind":""}]"#, "an empty kind"),
        (e, r#"[{"name":"E","kind":"Time","since":1}]"#, "since"),
        (e, r#"{"E":"Time"}"#, "invalid type"),
        (
            r#"[{"name":"E","kind":"Time"}]"#,
            "[]",
            "a kind without a dimension in the declaration of 'E'",
        ),
    ] {
        let ctx = Context::new();
        let said = ctx
            .from_json(&document(declarations, kinds))
            .unwrap_err()
            .to_string();
        assert!(said.contains(why), "{said}");
        assert!(Energy::symbol(&ctx, "E").is_ok());
    }
    let alone = r#"{"type":"Pi","kinds":[{"name":"E","kind":"Time"}]}"#;
    assert!(Context::new().from_json(alone).is_err());
}

/// A certificate keeps the kinds of its variables, as it keeps their facts.
///
/// Oracle: the certificate that was written.
#[test]
fn a_certificate_keeps_the_kind() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let e = Energy::symbol(&ctx, "E")?;
    let x = e.si();
    let side = BoxBound {
        var: x.clone(),
        lo: ctx.int(0),
        hi: ctx.int(1),
    };
    let proof = prove_nonnegative_on_box(&(x * (1 - x)), &[side], 2)?
        .into_certificate()
        .unwrap();
    let json = proof.to_json()?;
    assert!(
        json.contains(r#""kinds":[{"name":"E","kind":"Energy"}]"#),
        "{json}"
    );

    let read = Context::new();
    assert!(BoxCertificate::from_json(&read, &json)?.verify());
    assert!(refusal(Torque::symbol(&read, "E")).starts_with("an Energy"));
    let other = Context::new();
    Torque::symbol(&other, "E")?;
    assert!(refusal(BoxCertificate::from_json(&other, &json)).starts_with("a Torque"));
    Ok(())
}

// ═══════════════════════════════════════════════════════════════════════════
// 2. Functions at the edge of the domain of their order (B-C01-13)
// ═══════════════════════════════════════════════════════════════════════════

fn eval(ctx: &Context, src: &str) -> String {
    ctx.parse(src).unwrap().eval().to_string()
}

/// `uppergamma(y, 0)` was `Gamma(y)` for every `y`, and `uppergamma(-sqrt(2), 0)` the finite `Gamma(-sqrt(2))`: the
/// integral of `t^(y-1) e^(-t)` from 0 diverges for `re y <= 0`.
///
/// Oracle: DLMF 8.2.2, and quadrature from `t = 1e-12, 1e-20, 1e-40`: 1999996.5, 2.0e10, 2.0e20 for `y = -1/2`;
/// 14.446312, 17.470085, 19.270085 towards `Gamma(1/20) = 19.470085` for `y = 1/20`.  (SymPy and mpmath continue the
/// function analytically and are no oracle here.)
#[test]
fn uppergamma_at_zero_is_gamma_only_for_a_positive_real_part() {
    let ctx = Context::new();
    for s in [
        "y", "y + 1", "y^2", "-sqrt(2)", "-4 + pi", "I", "-1 + I", "0", "-1/2",
    ] {
        let src = format!("uppergamma({s}, 0)");
        assert_eq!(eval(&ctx, &src), src);
    }
    for (src, value) in [
        ("uppergamma(4, 0)", "6"),
        ("uppergamma(1/2, 0)", "sqrt(pi)"),
        ("uppergamma(sqrt(2), 0)", "Gamma(sqrt(2))"),
        ("uppergamma(1 + I, 0)", "Gamma(1 + I)"),
        ("uppergamma(pi - 3, 0)", "Gamma(-3 + pi)"),
        ("uppergamma(abs(y) + 1, 0)", "Gamma(abs(y) + 1)"),
        // At the other end every order is right.
        ("uppergamma(y, oo)", "0"),
    ] {
        assert_eq!(eval(&ctx, src), value, "{src}");
    }
}

/// `polylog(s, 1)` was `zeta(s)` for every `s`: `polylog(0, 1)` was `-1/2`, `polylog(1/2, 1)` `zeta(1/2)`, `polylog(-1,
/// 1)` `-1/12`.  The series `sum k^(-s)` diverges for `re s <= 1`.
///
/// Oracle: DLMF 25.12.10, and the partial sums to 10^3, 10^4, 10^5: 61.8, 198.5, 631.0 for `s = 1/2`; with the
/// integral of the tail 2.6123753486854883 for `s = 3/2`.
#[test]
fn polylog_at_one_is_zeta_only_beyond_one() {
    let ctx = Context::new();
    for s in [
        "0",
        "1/2",
        "-1",
        "1",
        "-2",
        "sqrt(2)/2",
        "1/2 + I",
        "-abs(y)",
    ] {
        assert_eq!(eval(&ctx, &format!("polylog({s}, 1)")), "zoo", "{s}");
    }
    // Not known, or on the edge itself, where the partial sums turn on a circle.
    for s in ["y", "y + 1", "1 + I"] {
        let src = format!("polylog({s}, 1)");
        assert_eq!(eval(&ctx, &src), src);
    }
    for (src, value) in [
        ("polylog(2, 1)", "1/6*pi^2"),
        ("polylog(3/2, 1)", "zeta(3/2)"),
        ("polylog(sqrt(2), 1)", "zeta(sqrt(2))"),
        ("polylog(2 + I, 1)", "zeta(2 + I)"),
        ("polylog(oo, 1)", "1"),
        // The continuation to the point -1 holds for every order.
        ("polylog(y, -1)", "-dirichlet_eta(y)"),
    ] {
        assert_eq!(eval(&ctx, src), value, "{src}");
    }
    assert_eq!(
        ctx.parse("polylog(3/2, 1)")
            .unwrap()
            .eval_decimal(16)
            .unwrap(),
        "2.612375348685488"
    );
}

/// `betainc(y, 2, 0, 1)` was `B(y, 2)` and `betainc_regularized(y, 2, 0, 1)` was 1 for every `y`; the integral of
/// `t^(a-1) (1-t)^(b-1)` diverges for `re a <= 0` and for `re b <= 0`.
///
/// Oracle: the documentation of `Ex::betainc`, and quadrature from `t = 1e-12, 1e-20, 1e-40` for `a = b = -1/2` and 1/2:
/// 2.0e6, 2.0e10, 2.0e20 for `a = -1/2`, `b = 1/2`; pi for `a = b = 1/2`.
#[test]
fn the_whole_beta_integral_needs_both_shapes_positive() {
    let ctx = Context::new();
    for args in ["y, 2", "2, y", "-sqrt(2), 2", "2, I", "-1/2, 1/2"] {
        for f in ["betainc", "betainc_regularized"] {
            let src = format!("{f}({args}, 0, 1)");
            assert_eq!(eval(&ctx, &src), src);
        }
    }
    for (src, value) in [
        ("betainc(2, 3, 0, 1)", "1/12"),
        ("betainc(1/2, 1/2, 0, 1)", "pi"),
        ("betainc(sqrt(2), 2, 0, 1)", "B(sqrt(2), 2)"),
        ("betainc_regularized(sqrt(2), 2, 0, 1)", "1"),
        ("betainc_regularized(1 + I, 1/3, 0, 1)", "1"),
    ] {
        assert_eq!(eval(&ctx, src), value, "{src}");
    }
}

/// What is declared about the order decides: the plain value where it converges, `zoo` for a series known to diverge.
#[test]
fn a_declared_order_keeps_its_value() -> Result<(), SymplexError> {
    let ctx = Context::new();
    ctx.symbol_with("p", &[Assumption::Positive])?;
    ctx.symbol_with("q", &[Assumption::Positive])?;
    ctx.symbol_with("n", &[Assumption::Negative])?;
    for (src, value) in [
        ("uppergamma(p, 0)", "Gamma(p)"),
        ("uppergamma(p, 0)/Gamma(p)", "1"),
        ("uppergamma(n, 0)", "uppergamma(n, 0)"),
        ("polylog(p + 1, 1)", "zeta(p + 1)"),
        ("polylog(p, 1)", "polylog(p, 1)"),
        ("polylog(n, 1)", "zoo"),
        ("polylog(1 - p, 1)", "zoo"),
        ("betainc(p, q, 0, 1)", "B(p, q)"),
        ("betainc_regularized(p, q, 0, 1)", "1"),
        (
            "betainc_regularized(p, n, 0, 1)",
            "betainc_regularized(p, n, 0, 1)",
        ),
    ] {
        assert_eq!(eval(&ctx, src), value, "{src}");
    }
    Ok(())
}

/// A number put in for the order later finds the right value, or none; before, the order was gone.
///
/// Oracle: as above; `Gamma(5/2) = 1.3293403881791370`.
#[test]
fn an_order_put_in_later() {
    let ctx = Context::new();
    let y = ctx.symbol("y");
    let at = |src: &str, v: Ex| ctx.parse(src).unwrap().eval().subs(&y, &v).eval();
    assert_eq!(
        at("uppergamma(y, 0)", ctx.rational(5, 2)).to_string(),
        "3/4*sqrt(pi)"
    );
    assert!(
        at("uppergamma(y, 0)", ctx.rational(-1, 2))
            .eval_f64()
            .is_err()
    );
    assert_eq!(at("polylog(y, 1)", ctx.int(2)).to_string(), "1/6*pi^2");
    assert_eq!(at("polylog(y, 1)", ctx.int(0)), ctx.complex_infinity());
    assert_eq!(at("betainc(y, 2, 0, 1)", ctx.int(1)), ctx.rational(1, 2));
    assert!(at("betainc(y, 2, 0, 1)", ctx.int(-1)).eval_f64().is_err());
}

/// `0*polylog(1/2, 1)` and `0*E1(0)` were 0, and so was the difference of two equal ones: zero times an infinite value and
/// a difference of two infinite values have none.
///
/// Oracle: the crate's own `0*zeta(1)` and `0*besselk(1/2, 0)`, which were `nan` already.
#[test]
fn zero_times_a_divergent_value_is_undefined() {
    let ctx = Context::new();
    for f in [
        "polylog(1/2, 1)",
        "polylog(-1, 1)",
        "uppergamma(-1, 0)",
        "uppergamma(-1/2, 0)",
        "lowergamma(-1/2, 0)",
        "expint(1, 0)",
        "expint(1/2, 0)",
        "betainc(-1, 2, 0, 1)",
        "betainc_regularized(2, -1/2, 0, 1)",
        "betainc(-1, 2, 0, 1/2)",
        "zeta(1)",
        "besselk(1/2, 0)",
    ] {
        for shape in ["0*F", "F - F", "2*F - 2*F + 1", "x*F - x*F", "F/Gamma(-1)"] {
            let src = shape.replace('F', f);
            assert_eq!(ctx.parse(&src).unwrap(), ctx.nan(), "{src}");
        }
    }
    for f in [
        "uppergamma(y, 0)",
        "polylog(y, 1)",
        "expint(3, 0)",
        "expint(1, 2)",
        "betainc(-1, 2, 1/4, 1/2)",
        "betainc(1/2, -1, 0, 1/2)",
    ] {
        assert_eq!(eval(&ctx, &format!("0*{f}")), "0", "{f}");
        assert_eq!(eval(&ctx, &format!("{f} - {f}")), "0", "{f}");
    }
}
