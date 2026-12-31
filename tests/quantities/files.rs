//! Block 22 (0.64.0): quantities in settings files and tables, and saved formulas.
//! Every test names its oracle.

use std::collections::BTreeMap;

use serde::Deserialize as _;
use symplex::certificates::{
    BoxBound, BoxCertificate, Certificate, HalfLineCertificate, ParamBound, PolyhedronCertificate,
    PolyhedronOpts, Ray, RealLineCertificate, SosCertificate, SosOpts, prove_nonnegative_on_box,
    prove_nonnegative_on_halfline, prove_nonnegative_on_polyhedron, prove_nonnegative_on_reals,
    prove_sos,
};
use symplex::prelude::*;
use symplex::quantities::{unit::*, *};
use symplex::tree::{Declarations, ExprTree};

// ═══════════════════════════════════════════════════════════════════════════
// Saved formulas and certificates keep what is declared about their symbols
// ═══════════════════════════════════════════════════════════════════════════

/// Written by 0.63.0 (`7fddc97`): for each name the text that `to_json`
/// gave.  `…_plain`: the symbols `x`, `y`, `j` have no facts; `…_pos`: they
/// are positive.
fn saved_by_0_63() -> BTreeMap<String, String> {
    serde_json::from_str(include_str!("saved_0_63.json")).unwrap()
}

/// The certificates of `saved_0_63.json`, from symbols that carry `facts`.
struct Proofs {
    on_box: BoxCertificate,
    half: HalfLineCertificate,
    real: RealLineCertificate,
    poly: PolyhedronCertificate,
    sos: SosCertificate,
}

fn proofs(ctx: &Context, facts: &[Assumption]) -> Result<Proofs, SymplexError> {
    let x: Ex = ctx.symbol_with("x", facts)?;
    let y: Ex = ctx.symbol_with("y", facts)?;
    let j: Ex = ctx.symbol_with("j", facts)?;
    let (zero, one) = (ctx.int(0), ctx.int(1));
    let side = |v: &Ex| BoxBound {
        var: v.clone(),
        lo: zero.clone(),
        hi: one.clone(),
    };
    let quadratic = x.powi(2) - &x + 1;
    let hyps = [&y - &x, &y + &j * &x - &j - 1];
    let param = ParamBound {
        var: j,
        lower: zero.clone(),
    };
    let square = x.powi(2) - 2 * &x * &y + 2 * y.powi(2);
    Ok(Proofs {
        on_box: prove_nonnegative_on_box(&(&x * (1 - &x) + &y), &[side(&x), side(&y)], 2)?
            .into_certificate()
            .unwrap(),
        half: prove_nonnegative_on_halfline(&quadratic, &x, &zero, Ray::AtLeast, 4)?
            .into_certificate()
            .unwrap(),
        real: prove_nonnegative_on_reals(&quadratic, &x, &zero, 10)?.unwrap(),
        poly: prove_nonnegative_on_polyhedron(
            &(&y - 1),
            &hyps,
            Some(&param),
            &PolyhedronOpts::default(),
        )?
        .into_certificate()
        .unwrap(),
        sos: prove_sos(&square, &[x, y], &SosOpts::default())?
            .into_certificate()
            .unwrap(),
    })
}

/// `to_tree` has only the names, and up to 0.63 nothing gave the rest: read
/// back by `from_tree` in a new context, `sqrt(x^2)` of a positive `x` was no
/// longer `x`.  `declarations` and `declare` are the other half.
/// Oracle: the definition, `√(x²) = x` for `x > 0`.
#[test]
fn declarations_go_beside_a_tree() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let x = ctx.symbol_with("x", &[Assumption::Positive])?;
    let n = ctx.symbol_with("n", &[Assumption::Integer, Assumption::NotZero])?;
    let formula = x.powi(3).sqrt() + &n * ctx.symbol("z");
    let text =
        serde_json::to_string(&(formula.to_tree().unwrap(), formula.declarations())).unwrap();

    let (tree, declared): (ExprTree, Declarations) = serde_json::from_str(&text).unwrap();
    assert_eq!(declared, formula.declarations());
    assert_eq!(declared.names().collect::<Vec<_>>(), ["n", "x"]);
    let other = Context::new();
    other.declare(&declared)?;
    assert_eq!(other.from_tree(&tree).to_string(), formula.to_string());
    assert_eq!(other.symbol("x").powi(2).sqrt().to_string(), "x");
    assert_eq!(other.symbol("n").is_zero(), Some(false));
    assert_eq!(other.symbol("z").is_real(), None);

    // The same text as the field of `to_json`.
    let json: serde_json::Value = serde_json::from_str(&formula.to_json()?).unwrap();
    assert_eq!(
        json["declarations"],
        serde_json::to_value(&declared).unwrap()
    );
    Ok(())
}

/// All or none, and what is known stays.  Oracle: the rule of `symbol_with`.
#[test]
fn declare_refuses_a_contradiction_and_declares_nothing() -> Result<(), SymplexError> {
    let read = |s: &str| serde_json::from_str::<Declarations>(s);
    let two = r#"[{"name":"a","facts":["positive"]},{"name":"b","facts":["positive"]}]"#;
    let ctx = Context::new();
    ctx.symbol_with("b", &[Assumption::Negative])?;
    let refused = ctx.declare(&read(two).unwrap());
    assert!(
        matches!(refused, Err(SymplexError::ContradictoryAssumptions { .. })),
        "{refused:?}"
    );
    assert_eq!(ctx.symbol("a").is_positive(), None);
    assert_eq!(ctx.symbol("b").is_negative(), Some(true));

    for (wrong, why) in [
        (r#"[{"name":"a","facts":["pozitive"]}]"#, "unknown fact"),
        (r#"[{"name":"a"},{"name":"a"}]"#, "two declarations of 'a'"),
        (
            r#"[{"name":"a","dimension":{"time":0.3}}]"#,
            "malformed dimension",
        ),
        // Up to 0.63: "malformed dimension …: lenght to the power 1".
        (
            r#"[{"name":"a","dimension":{"lenght":1}}]"#,
            "unknown base quantity `lenght` in the declaration of 'a'; there are length, mass",
        ),
        // Up to 0.63 read as length² without a word.
        (
            r#"[{"name":"a","dimension":{"length":1,"length":2}}]"#,
            "two exponents of `length`",
        ),
    ] {
        let e = read(wrong).unwrap_err().to_string();
        assert!(e.contains(why), "{e}");
        let document = format!(r#"{{"type":"Symbol","name":"a","declarations":{wrong}}}"#);
        let e = ctx.from_json(&document).unwrap_err().to_string();
        assert!(e.contains(why), "{e}");
    }
    Ok(())
}

/// Up to 0.63 a certificate about a positive `x` was read back about a plain
/// `x`: `is_positive()` was `None` after `from_json` in a new context.
/// Oracle: the certificate that was written.
#[test]
fn certificates_keep_the_declarations() -> Result<(), SymplexError> {
    fn round_trip<C: Certificate>(c: &C, names: &[&str]) -> Result<(), SymplexError> {
        let other = Context::new();
        let back = C::from_json(&other, &c.to_json()?)?;
        assert!(back.verify());
        assert_eq!(back.to_string(), c.to_string());
        for name in ["x", "y", "j"] {
            let known = names.contains(&name).then_some(true);
            assert_eq!(other.symbol(name).is_positive(), known, "{name} in {c}");
        }
        // Once more from what was read: the text does not change.
        assert_eq!(back.to_json()?, c.to_json()?);
        Ok(())
    }
    let ctx = Context::new();
    let p = proofs(&ctx, &[Assumption::Positive])?;
    round_trip(&p.on_box, &["x", "y"])?;
    round_trip(&p.half, &["x"])?;
    round_trip(&p.real, &["x"])?;
    round_trip(&p.poly, &["x", "y", "j"])?;
    round_trip(&p.sos, &["x", "y"])?;

    // The same through the data and a format of one's own.
    let other = Context::new();
    other.declare(&p.poly.declarations())?;
    let back = PolyhedronCertificate::from_data(&other, &p.poly.to_data())?;
    assert_eq!(back.goal().gens()[0].is_positive(), Some(true));
    Ok(())
}

/// Files of 0.63.0 read as before, and without declarations the text is what
/// it was, byte for byte.  Oracle: the files, written by 0.63.0.
#[test]
fn files_of_0_63_read_as_before() -> Result<(), SymplexError> {
    fn read<C: Certificate>(text: &str) -> Result<(), SymplexError> {
        let ctx = Context::new();
        let c = C::from_json(&ctx, text)?;
        assert!(c.verify());
        assert_eq!(ctx.symbol("x").is_positive(), None);
        assert_eq!(c.to_json()?, text);
        Ok(())
    }
    let saved = saved_by_0_63();
    for facts in ["plain", "pos"] {
        read::<BoxCertificate>(&saved[&format!("box_{facts}")])?;
        read::<HalfLineCertificate>(&saved[&format!("half_{facts}")])?;
        read::<RealLineCertificate>(&saved[&format!("real_{facts}")])?;
        read::<PolyhedronCertificate>(&saved[&format!("poly_{facts}")])?;
        read::<SosCertificate>(&saved[&format!("sos_{facts}")])?;
        let ctx = Context::new();
        let formula = ctx.from_json(&saved[&format!("expr_{facts}")]).unwrap();
        assert_eq!(formula.to_string(), "y + sqrt(x)");
        assert_eq!(formula.to_json()?, saved[&format!("expr_{facts}")]);
        let positive = (facts == "pos").then_some(true);
        assert_eq!(ctx.symbol("x").is_positive(), positive);
    }
    let ctx = Context::new();
    let p = proofs(&ctx, &[])?;
    assert_eq!(p.on_box.to_json()?, saved["box_plain"]);
    assert_eq!(p.half.to_json()?, saved["half_plain"]);
    assert_eq!(p.real.to_json()?, saved["real_plain"]);
    assert_eq!(p.poly.to_json()?, saved["poly_plain"]);
    assert_eq!(p.sos.to_json()?, saved["sos_plain"]);
    Ok(())
}

/// A certificate is about real variables.  With the declarations of its
/// symbols changed to a number that is not real it does not verify, and what
/// was refused has declared nothing.  Oracle: `z² = −1` for `z = i`.
#[test]
fn a_certificate_with_other_declarations_does_not_verify() -> Result<(), SymplexError> {
    fn refused<C: Certificate>(c: &C) -> Result<(), SymplexError> {
        let json = c.to_json()?;
        // The long form is that of `to_string_pretty`.
        let compact: serde_json::Value = serde_json::from_str(&json).unwrap();
        for not_real in ["imaginary", "not_real"] {
            let mut changed = compact.clone();
            for d in changed["declarations"].as_array_mut().unwrap() {
                d["facts"] = serde_json::json!([not_real]);
            }
            let ctx = Context::new();
            let read = C::from_json(&ctx, &changed.to_string());
            assert!(read.is_err(), "{not_real}: {c}");
            assert_eq!(ctx.symbol("x").is_real(), None, "declared by {c}");
        }
        // In a context that knows better the declarations contradict it.
        let ctx = Context::new();
        ctx.symbol_with("x", &[Assumption::Imaginary])?;
        assert!(C::from_json(&ctx, &json).is_err());
        Ok(())
    }
    let ctx = Context::new();
    let p = proofs(&ctx, &[Assumption::Positive])?;
    refused(&p.on_box)?;
    refused(&p.half)?;
    refused(&p.real)?;
    refused(&p.poly)?;
    refused(&p.sos)?;
    Ok(())
}

/// A goal that is a polynomial only by what is declared: `√(x²)` is `x` for a
/// positive `x`, `−x` for a negative one, and neither for a plain one.  The
/// certificate `√(x²) = 1·(x − 0)` on `0 ≤ x ≤ 1` verifies with the first
/// declaration only.  Oracle: the definition of the root.
#[test]
fn a_proof_that_uses_a_declaration_needs_it() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let side = BoxBound {
        var: x.clone(),
        lo: ctx.int(0),
        hi: ctx.int(1),
    };
    let proof = prove_nonnegative_on_box(&x, &[side], 1)?
        .into_certificate()
        .unwrap();
    let mut json: serde_json::Value = serde_json::from_str(&proof.to_json()?).unwrap();
    json["goal"] = serde_json::to_value(x.powi(2).sqrt().to_tree().unwrap()).unwrap();
    let mut read = |facts: &[&str]| {
        json["declarations"] = serde_json::json!([{ "name": "x", "facts": facts }]);
        BoxCertificate::from_json(&Context::new(), &json.to_string())
    };
    assert_eq!(read(&["positive"])?.goal().to_ex().to_string(), "x");
    assert!(read(&["negative"]).is_err());
    assert!(read(&["real"]).is_err());
    assert!(read(&[]).is_err());
    Ok(())
}

/// Up to 0.63 `z² ≥ 0` was "proved" for a `z` declared imaginary, by every
/// method.  Oracle: `i² = −1`.
#[test]
fn a_variable_that_is_not_real_is_refused() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let z: Ex = ctx.symbol_with("z", &[Assumption::Imaginary])?;
    let (zero, square) = (ctx.int(0), z.powi(2));
    let side = BoxBound {
        var: z.clone(),
        lo: zero.clone(),
        hi: ctx.int(1),
    };
    let errors = [
        prove_sos(&square, std::slice::from_ref(&z), &SosOpts::default()).err(),
        prove_nonnegative_on_reals(&square, &z, &zero, 4).err(),
        prove_nonnegative_on_halfline(&square, &z, &zero, Ray::AtLeast, 4).err(),
        prove_nonnegative_on_box(&square, &[side], 2).err(),
        prove_nonnegative_on_polyhedron(
            &square,
            std::slice::from_ref(&z),
            None,
            &PolyhedronOpts::default(),
        )
        .err(),
    ];
    for e in errors {
        let e = e.expect("refused").to_string();
        assert!(e.contains("`z` is not real"), "{e}");
    }

    // Declared after the proof: the certificate no longer verifies.
    let ctx = Context::new();
    let p = proofs(&ctx, &[])?;
    let all = |p: &Proofs| {
        [
            p.on_box.verify(),
            p.half.verify(),
            p.real.verify(),
            p.poly.verify(),
            p.sos.verify(),
        ]
    };
    assert_eq!(all(&p), [true; 5]);
    ctx.symbol_with("x", &[Assumption::Imaginary])?;
    assert_eq!(all(&p), [false; 5]);
    Ok(())
}

/// Up to 0.63 a certificate on the reals verified with two halves on one
/// side, or with halves of two goals.  Oracle: `x + 1 = −1` at `x = −2`.
#[test]
fn the_halves_of_a_certificate_on_the_reals_belong_together() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let whole = proofs(&ctx, &[])?.real.to_data();
    let x: Ex = ctx.symbol("x");
    let half = prove_nonnegative_on_halfline(&(&x + 1), &x, &ctx.int(0), Ray::AtLeast, 4)?
        .into_certificate()
        .unwrap()
        .to_data();

    let mut one_side = whole.clone();
    one_side.lower = one_side.upper.clone();
    assert!(RealLineCertificate::from_data(&ctx, &one_side).is_err());
    let mut line = whole.clone();
    (line.upper, line.lower) = (half.clone(), half.clone());
    assert!(RealLineCertificate::from_data(&ctx, &line).is_err());
    let mut two_goals = whole.clone();
    two_goals.upper = half;
    assert!(RealLineCertificate::from_data(&ctx, &two_goals).is_err());
    assert!(RealLineCertificate::from_data(&ctx, &whole).is_ok());
    Ok(())
}

/// Declarations are read in the root only, and a malformed number is refused
/// as `Context::from_json` refuses it.  Oracle: the format, as documented at
/// `Expr::to_json`.
#[test]
fn a_malformed_certificate_is_refused() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let json = proofs(&ctx, &[Assumption::Positive])?.on_box.to_json()?;
    let whole: serde_json::Value = serde_json::from_str(&json).unwrap();
    let read = |v: &serde_json::Value| {
        BoxCertificate::from_json(&Context::new(), &v.to_string())
            .map(|_| ())
            .map_err(|e| e.to_string())
    };
    assert_eq!(read(&whole), Ok(()));
    let mut inside = whole.clone();
    inside["goal"]["declarations"] = whole["declarations"].clone();
    assert!(read(&inside).unwrap_err().contains("below the root"));
    let number = json.replacen(r#""numer":"1""#, r#""numer":"one""#, 1);
    assert_ne!(number, json);
    let e = BoxCertificate::from_json(&Context::new(), &number).unwrap_err();
    assert!(e.to_string().contains("malformed number"), "{e}");
    Ok(())
}

// ═══════════════════════════════════════════════════════════════════════════
// Quantities in settings files
// ═══════════════════════════════════════════════════════════════════════════

fn read<Q: serde::de::DeserializeOwned>(json: &str) -> Result<Q, String> {
    serde_json::from_str(json).map_err(|e| e.to_string())
}

/// Story 40, `timeout = "5 min"`: up to 0.63 only `{"value":300.0,"unit":"s"}`
/// was read, the SI unit and no other.
/// Oracle: pint 0.26, `ureg.Quantity(5, "min").to_base_units()` and so on.
#[test]
fn a_settings_file_names_its_units() -> Result<(), String> {
    #[derive(serde::Deserialize)]
    struct Settings {
        timeout: Time<f64>,
        speed: Velocity<f64>,
        reach: Length<f64>,
        inside: Temperature<f64>,
        warmer: TemperatureDifference<f64>,
        tyre: Pressure<f64>,
        share: Ratio<f64>,
        #[serde(default)]
        pause: Option<Time<f64>>,
    }
    let s: Settings = read(
        r#"{
            "timeout": "5 min",
            "speed": "90 km/h",
            "reach": {"value": 5, "unit": "km"},
            "inside": "20 °C",
            "warmer": {"value": 20, "unit": "°C"},
            "tyre": {"unit": "bar", "value": 2.2},
            "share": 0.25,
            "pause": "250 ms"
        }"#,
    )?;
    assert_eq!(*s.timeout.si(), 300.0);
    assert_eq!(*s.speed.si(), 25.0);
    assert_eq!(*s.reach.si(), 5000.0);
    assert_eq!(*s.inside.si(), 293.15);
    assert_eq!(*s.warmer.si(), 20.0);
    assert!(s.tyre.is_close(220_000.0 * PASCAL, 1e-15), "{}", s.tyre);
    assert_eq!(s.share.number(), 0.25);
    assert_eq!(s.pause, Some(0.25 * SECOND));
    Ok(())
}

/// What is no quantity of the kind is an error that says what to write.
/// Oracle: the rules of the typed layer (`of`, `in_unit`).
#[test]
fn a_settings_file_with_a_mistake_is_refused() {
    let time = |s: &str| read::<Time<f64>>(s).unwrap_err();
    assert!(time("5").contains(r#"write it with its unit, as in "5 s""#));
    assert!(time("5.5").contains(r#"write it with its unit, as in "5.5 s""#));
    assert!(
        time(r#""5 km""#).contains("Length"),
        "{}",
        time(r#""5 km""#)
    );
    assert!(time(r#"{"value":5,"unit":"km"}"#).contains("Length"));
    assert!(time(r#"{"value":null,"unit":"s"}"#).contains("NaN"));
    assert!(time(r#"{"unit":"s"}"#).contains("missing field `value`"));
    assert!(time(r#"{"value":5}"#).contains("missing field `unit`"));
    assert!(time("null").contains("5 min"), "{}", time("null"));
    // Not "20 K": that is a cold room.
    let e = read::<Temperature<f64>>("20").unwrap_err();
    assert!(e.contains(r#"as in "20 °C""#), "{e}");
    assert!(
        read::<TemperatureDifference<f64>>("20")
            .unwrap_err()
            .contains(r#""20 K""#)
    );
    assert!(time("true").contains("5 min"));
    for wrong in [
        r#""""#,
        r#""min""#,
        r#""5""#,
        r#""NaN s""#,
        r#""inf s""#,
        r#""9,81 s""#,
    ] {
        assert!(read::<Time<f64>>(wrong).is_err(), "{wrong}");
    }
    // 1e308 km is more than an f64 holds in metres.
    for far in [r#""1e308 km""#, r#"{"value":1e308,"unit":"km"}"#] {
        let e = read::<Length<f64>>(far).unwrap_err();
        assert!(e.contains("out of the range"), "{e}");
        let e = read::<AnyQuantity<f64>>(far).unwrap_err();
        assert!(e.contains("out of the range"), "{e}");
    }
    // 1450 min⁻¹ counts turns, in a file as in a text.
    assert!(read::<AngularVelocity<f64>>(r#"{"value":1450,"unit":"1/min"}"#).is_err());
    assert!(read::<AngularVelocity<f64>>(r#""1450 1/min""#).is_err());
    // An angle is no pure number here: degrees or radians?
    assert!(read::<Angle<f64>>("0.5").is_err());
    assert_eq!(
        *read::<Angle<f64>>(r#""180°""#).unwrap().si(),
        std::f64::consts::PI
    );
}

/// In a map the SI unit of another kind stays an error, as up to 0.63: that is
/// how the other kind is written.  Oracle: the files that 0.63.0 refused.
#[test]
fn the_unit_of_another_kind_stays_an_error() -> Result<(), String> {
    fn swapped<A, B>(a: Quantity<A, f64>) -> String
    where
        A: QuantityKind,
        B: QuantityKind,
    {
        let text = serde_json::to_string(&a).unwrap();
        assert_eq!(*read::<Quantity<A, f64>>(&text).unwrap().si(), *a.si());
        read::<Quantity<B, f64>>(&text).unwrap_err()
    }
    let torque = Torque::of(5.0 * NEWTON * (1.0 * METER));
    let e = swapped::<_, kind::Energy>(torque);
    assert!(e.contains("Torque"), "{e}");
    swapped::<_, kind::Torque>(5.0 * JOULE);
    swapped::<_, kind::Pressure>(EnergyDensity::of(5.0 * JOULE / (1.0 * CUBIC_METER)));
    swapped::<_, kind::Illuminance>(Luminance::of(5.0 * CANDELA / (1.0 * SQUARE_METER)));
    swapped::<_, kind::AngularVelocity>(5.0 * HERTZ);
    swapped::<_, kind::Frequency>(AngularVelocity::radians(5.0 * (RADIAN / SECOND)));
    // Other units of the kind are read, and the names of its own.
    assert_eq!(
        read::<Energy<f64>>(r#"{"value":1,"unit":"kWh"}"#)?,
        1.0 * KILOWATT_HOUR
    );
    assert_eq!(
        read::<Pressure<f64>>(r#"{"value":2.5,"unit":"kPa"}"#)?,
        2500.0 * PASCAL
    );
    Ok(())
}

/// A field of a map, for a format that has a word for NaN.
#[derive(Clone, Copy)]
enum Field {
    Number(f64),
    Text(&'static str),
}

impl<'de> serde::de::IntoDeserializer<'de, serde::de::value::Error> for Field {
    type Deserializer = Self;
    fn into_deserializer(self) -> Self {
        self
    }
}

impl<'de> serde::Deserializer<'de> for Field {
    type Error = serde::de::value::Error;
    fn deserialize_any<V: serde::de::Visitor<'de>>(self, v: V) -> Result<V::Value, Self::Error> {
        match self {
            Field::Number(x) => v.visit_f64(x),
            Field::Text(t) => v.visit_str(t),
        }
    }
    fn deserialize_option<V: serde::de::Visitor<'de>>(self, v: V) -> Result<V::Value, Self::Error> {
        v.visit_some(self)
    }
    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf
        unit unit_struct newtype_struct seq tuple tuple_struct map struct enum identifier
        ignored_any
    }
}

/// NaN and the infinities were written as `null` up to 0.63, and the file could
/// not be read back.  Oracle: RFC 8259, section 6: "Infinity and NaN are not
/// permitted".
#[test]
fn what_is_no_number_is_not_written() {
    for wrong in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let e = serde_json::to_string(&(wrong * METER)).unwrap_err();
        assert!(e.to_string().contains("is no value for a file"), "{e}");
        let any = AnyQuantity::from(wrong * METER);
        assert!(serde_json::to_string(&any).is_err());

        // TOML has words for them; read through serde's own map.
        use serde::de::value::{Error, MapDeserializer};
        let map = |v: f64| [("value", Field::Number(v)), ("unit", Field::Text("m"))].into_iter();
        let read = |v| Length::<f64>::deserialize(MapDeserializer::<_, Error>::new(map(v)));
        assert_eq!(read(2.0).unwrap(), 2.0 * METER);
        let e = read(wrong).unwrap_err();
        assert!(e.to_string().contains("a finite number there"), "{e}");
    }
}

/// `as_text` writes the text form.  Oracle: what was written.
#[test]
fn a_quantity_is_written_as_text() -> Result<(), String> {
    #[derive(serde::Serialize, serde::Deserialize, PartialEq, Debug)]
    struct Settings {
        #[serde(with = "symplex::quantities::as_text")]
        timeout: Time<f64>,
        #[serde(with = "symplex::quantities::as_text")]
        torque: Torque<f64>,
        #[serde(with = "symplex::quantities::as_text")]
        share: Ratio<f64>,
        #[serde(with = "symplex::quantities::as_text")]
        any: AnyQuantity<f64>,
    }
    let settings = Settings {
        timeout: 5.0 * MINUTE,
        torque: Torque::of(1e-9 * NEWTON * (1.0 * METER)),
        share: Ratio::from_si(0.1),
        any: (9.81 * (METER / SECOND.pow::<2>())).into(),
    };
    let text = serde_json::to_string(&settings).unwrap();
    assert_eq!(
        text,
        r#"{"timeout":"300 s","torque":"1e-9 N*m","share":"0.1","any":"9.81 m/s^2"}"#
    );
    assert_eq!(read::<Settings>(&text)?, settings);
    let mut wrong = settings;
    wrong.timeout = f64::NAN * SECOND;
    assert!(serde_json::to_string(&wrong).is_err());
    Ok(())
}

/// A step of the generator of Lehmer, for repeatable random numbers.
fn next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(0x5851_F42D_4C95_7F2D)
        .wrapping_add(0x1405_7B7E_F767_814F);
    *state >> 11
}

/// Every unit of the library, with random numbers of all sizes: what is written
/// is read back, as a text bit for bit.  In a map the number is read by
/// `serde_json`, which without its feature `float_roundtrip` may miss the last
/// bits.  Oracle: what was written.
#[test]
fn what_is_written_is_read_back() -> Result<(), String> {
    #[derive(serde::Serialize, serde::Deserialize)]
    struct Text(#[serde(with = "symplex::quantities::as_text")] AnyQuantity<f64>);

    let mut state = 22;
    let mut done = 0;
    while done < 2000 {
        for info in symplex::quantities::__private::UNITS {
            let unit = (info.any)();
            // 53 random bits, between 2^-100 and 2^100.
            let mantissa = 1.0 + next(&mut state) as f64 / 2_f64.powi(53);
            let exponent = (next(&mut state) % 200) as i32 - 100;
            let q = AnyQuantity::new(mantissa * 2_f64.powi(exponent), &unit);
            let map = serde_json::to_string(&q).unwrap();
            let back: AnyQuantity<f64> = read(&map)?;
            assert!((back.si() - q.si()).abs() <= 1e-15 * q.si().abs(), "{map}");
            assert_eq!(back.dimension(), q.dimension(), "{map}");
            let text = serde_json::to_string(&Text(q.clone())).unwrap();
            let back = read::<Text>(&text)?.0;
            assert_eq!(back.si(), q.si(), "{text}");
            assert_eq!(back.dimension(), q.dimension(), "{text}");
            let name = serde_json::to_string(&unit).unwrap();
            // `°C` is written alike for a place and for a distance.
            let back: AnyUnit = read(&name)?;
            assert_eq!(back.to_string(), unit.to_string());
            assert_eq!(back.factor_f64(), unit.factor_f64(), "{name}");
            assert_eq!(back.dimension(), unit.dimension(), "{name}");
            done += 1;
        }
    }
    Ok(())
}

// ═══════════════════════════════════════════════════════════════════════════
// Columns and tables
// ═══════════════════════════════════════════════════════════════════════════

/// Stories 46 and U29.  Oracle: ISO 80000-1, 7.1.4 for `l / km`; the values by
/// hand.
#[test]
fn a_header_gives_title_and_unit() -> Result<(), SymplexError> {
    let of = |header: &str| -> Result<(String, String, String), SymplexError> {
        let c = Column::<kind::Velocity>::parse(header, ["36"])?;
        assert_eq!(c.get(0).map(|v| *v.si()), Some(10.0), "{header}");
        Ok((c.title().into(), c.unit().to_string(), c.header()))
    };
    for (header, title, back) in [
        ("speed [km/h]", "speed", "speed [km/h]"),
        ("speed[km/h]", "speed", "speed [km/h]"),
        ("  speed (km/h) ", "speed", "speed (km/h)"),
        ("speed (wind) (km/h)", "speed (wind)", "speed (wind) (km/h)"),
        ("speed (km/(h))", "speed", "speed (km/h)"),
        ("v / (km/h)", "v", "v / (km/h)"),
        ("v/(km/h)", "v", "v / (km/h)"),
        ("v / km/h", "v", "v / (km/h)"),
        (
            "up/down speed / km/h",
            "up/down speed",
            "up/down speed / (km/h)",
        ),
        ("Tempo (Bö) [km/h]", "Tempo (Bö)", "Tempo (Bö) [km/h]"),
        ("speed [km/h] (mean)", "speed (mean)", "speed (mean) [km/h]"),
        ("speed (h) [km/h]", "speed (h)", "speed (h) [km/h]"),
        ("[km/h]", "", "[km/h]"),
    ] {
        let (t, unit, h) = of(header)?;
        assert_eq!(
            (t.as_str(), unit.as_str(), h.as_str()),
            (title, "km/h", back)
        );
        // What is written is read again.
        assert_eq!(of(&h)?.0, title, "{h}");
    }
    let c = Column::<kind::ThermalConductivity>::with_header("k / W/(m·K)", vec![0.6])?;
    assert_eq!((c.title(), c.header().as_str()), ("k", "k / (W/(m·K))"));
    let c = Column::<kind::Acceleration>::with_header("a [m/s²]", vec![9.81])?;
    assert_eq!(c.header(), "a [m/s²]");
    let c = Column::new("a", c.unit(), vec![9.81]);
    assert_eq!(c.header(), "a [m/s^2]");
    Ok(())
}

/// A header that names no unit, or that of something else, is an error; a pure
/// number needs none.
#[test]
fn a_header_without_its_unit_is_an_error() -> Result<(), SymplexError> {
    let length = |h: &str| {
        Column::<kind::Length>::with_header(h, vec![])
            .unwrap_err()
            .to_string()
    };
    assert!(length("distance").contains("as in `distance [m]`"));
    assert!(length("distance [kg]").contains("Mass"));
    assert!(length("distance [furlongs per moon]").contains("the header"));
    assert!(length("distance [-]").contains("a pure number"));
    // Two units that contradict each other.
    for two in ["d (m) [km]", "d (m) / km", "d [km] (m)", "d (m) (km)"] {
        assert!(length(two).contains("two units, `m` and `km`"), "{two}");
    }
    // The stroke is that of the unit.
    let e = Column::<kind::Velocity>::with_header("speed in km/h", vec![]).unwrap_err();
    assert!(
        e.to_string().contains("in brackets, as in `speed [km/h]`"),
        "{e}"
    );
    // The bracket is part of the title.
    assert!(length("distance (one way)").contains("as in `distance (one way) [m]`"));
    for header in ["count", "count [1]", "count [-]", "count (1)", "count / 1"] {
        let c = Column::<kind::Ratio>::parse(header, ["3"])?;
        assert_eq!((c.title(), c.values()), ("count", &[3.0][..]), "{header}");
        assert_eq!(c.header(), "count");
    }
    // `total` could be a misspelt unit: 45 % would become 45.
    let e = Column::<kind::Ratio>::parse("count (total)", ["3"]).unwrap_err();
    assert!(e.to_string().contains("as in `count (total) [1]`"), "{e}");
    let c = Column::<kind::Ratio>::parse("humidity [%]", ["45"])?;
    assert_eq!(c.get(0).map(|q| q.number()), Some(0.45));
    Ok(())
}

/// A cell that is no number is an error with its place, not 0.
#[test]
fn a_cell_that_is_no_number_is_an_error() -> Result<(), SymplexError> {
    let second =
        |cell: &str| Column::<kind::Time>::parse("t [s]", ["1", cell]).map(|c| c.values()[1]);
    for (cell, value) in [
        (" 2.5 ", 2.5),
        ("1e-3", 1e-3),
        ("−4", -4.0),
        ("+7", 7.0),
        (".5", 0.5),
    ] {
        assert_eq!(second(cell)?, value, "{cell}");
    }
    for (cell, why) in [
        ("", "the cell is empty"),
        ("  ", "the cell is empty"),
        ("n/a", "`n/a` is not a number"),
        ("NaN", "`NaN` is not a number"),
        ("inf", "`inf` is not a number"),
        ("5 min", "`5 min` is not a number"),
        ("9,81", "has a comma"),
        ("1,234.5", "has a comma"),
        ("1e999", "beyond the range"),
        ("1e-999", "beyond the range"),
        ("1-2", "is not a number"),
        ("1e", "is not a number"),
        ("1/2", "is not a number"),
        ("45%", "is not a number"),
    ] {
        let e = second(cell).unwrap_err().to_string();
        assert!(
            e.contains("row 2 below the header `t [s]`") && e.contains(why),
            "{cell}: {e}"
        );
    }
    Ok(())
}

/// The numbers stay as they were measured, and the quantities are typed.
/// Oracle: `statistics.fmean` and pint, `Q_([12, 18, 15], "degC").mean()`.
#[test]
fn a_column_gives_typed_quantities() -> Result<(), SymplexError> {
    let run = Column::new("run", KILOMETER, vec![0.1, 0.2, 0.7]);
    assert_eq!(run.values(), [0.1, 0.2, 0.7]);
    assert_eq!((run.len(), run.is_empty()), (3, false));
    assert_eq!(run.get(2), Some(700.0 * METER));
    assert_eq!(run.get(3), None);
    let total: Length<f64> = run.iter().sum();
    assert!(total.is_close(1.0 * KILOMETER, 1e-15));
    assert_eq!(run.iter().next_back(), run.get(2));
    let feet = run.in_unit(FOOT);
    assert!((feet[0] - 328.083_989_501_312_3).abs() < 1e-12, "{feet:?}");

    let day = Column::<kind::Temperature>::parse("t [°C]", ["12", "18", "15"])?;
    let mean = day.mean().unwrap();
    assert!(mean.is_close(288.15 * KELVIN, 1e-15), "{mean}");
    assert!(Column::new("none", METER, vec![]).mean().is_none());

    let back = Column::from_quantities("run", METER, run.iter());
    assert_eq!(back.header(), "run [m]");
    assert_eq!(back.values()[2], 700.0);
    Ok(())
}

/// A table with columns of several kinds, and of text.
#[test]
fn a_table_is_read_by_title() -> Result<(), SymplexError> {
    let rows = [
        ["place", "date (UTC)", "t [°C]", "p / hPa", "p [bar]"],
        ["Wien", "2026-12-31", "-3.5", "1021", "1.021"],
        ["Graz", "2026-12-31", "", "1019", "1.019"],
    ];
    let table = Table::from_rows(rows)?;
    assert_eq!((table.len(), table.is_empty()), (2, false));
    assert_eq!(table.headers().next(), Some("place"));
    assert_eq!(table.cells("place")?, ["Wien", "Graz"]);
    assert_eq!(table.cells("date (UTC)")?, table.cells("date")?);
    let p = table.column::<kind::Pressure>("p / hPa")?;
    assert_eq!(p.get(0), Some(102_100.0 * PASCAL));
    let message = |e: SymplexError| e.to_string();
    let e = message(table.column::<kind::Pressure>("p").unwrap_err());
    assert!(e.contains("several columns are called `p`"), "{e}");
    let e = message(table.column::<kind::Temperature>("t").unwrap_err());
    assert!(
        e.contains("row 2 below the header `t [°C]`: the cell is empty"),
        "{e}"
    );
    let e = message(table.column::<kind::Mass>("m").unwrap_err());
    assert!(
        e.contains("no column `m`, but `place`, `date (UTC)`"),
        "{e}"
    );
    let e = message(Table::from_rows([vec!["a", "b"], vec!["1"]]).unwrap_err());
    assert!(
        e.contains("row 1 has 1 cells, and there are 2 headers"),
        "{e}"
    );
    assert!(Table::from_rows(Vec::<Vec<String>>::new()).is_err());

    // Excel begins a "CSV UTF-8" file with U+FEFF.
    let file = "\u{feff}time [s],n\n1.5,2\n";
    let table = Table::from_rows(file.lines().map(|line| line.split(',')))?;
    assert_eq!(table.headers().next(), Some("time [s]"));
    assert_eq!(table.column::<kind::Time>("time")?.values(), [1.5]);
    Ok(())
}

/// A unit of one's own, and what a doubtful name means in this file.
#[test]
fn a_table_with_names_of_its_own() -> Result<(), SymplexError> {
    const SMOOT: Unit<kind::Length> = INCH.multiple("smoot", 67, 1);
    let table = Table::from_rows([["bridge [smoot]", "load [ton]"], ["364.4", "2"]])?;
    assert!(table.column::<kind::Length>("bridge").is_err());
    assert!(table.column::<kind::Mass>("load").is_err());
    let names = UnitNames::standard()
        .with("smoot", SMOOT)
        .with("ton", TONNE);
    let table = table.with_names(names);
    let bridge = table.column::<kind::Length>("bridge")?;
    assert_eq!(bridge.header(), "bridge [smoot]");
    // 364.4 · 67 · 0.0254 m
    assert!(bridge.get(0).unwrap().is_close(620.135_92 * METER, 1e-15));
    let load = table.column::<kind::Mass>("load")?;
    assert_eq!(load.get(0), Some(2000.0 * KILOGRAM));
    Ok(())
}
