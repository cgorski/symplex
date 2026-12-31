//! Tests of session 21, 0.62.0, lane U1c: the symbol table remembers the dimension a symbol was declared with, and the
//! JSON of an expression carries what is declared about its symbols.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.61.1.  Declaring a dimension has no public function of its own yet; a JSON document can do it, and that
//! is the door these tests use.  The rule itself is tested beside the code (`src/api/context.rs`).

use std::time::Duration;

use symplex::prelude::*;
use symplex::tree::ExprTree;

use crate::perf_assert::CpuTimer;

/// The document of the symbol `name` with a dimension, as `to_json` writes it.
fn with_dimension(name: &str, dimension: &str) -> String {
    format!(
        r#"{{"type":"Symbol","name":"{name}","declarations":[{{"name":"{name}","dimension":{dimension}}}]}}"#
    )
}

/// The JSON of a formula lost that `x` is positive and `n` an integer: read in a new context, `sqrt(x^2)` stayed as it
/// is and `is_integer` of `n` was unknown.
///
/// Oracle: the same questions in the context that wrote the formula.
#[test]
fn json_keeps_what_is_declared_about_the_symbols() {
    let ctx = Context::new();
    let x = ctx.symbol_with("x", &[Assumption::Positive]).unwrap();
    let n = ctx
        .symbol_with("n", &[Assumption::Integer, Assumption::NotZero])
        .unwrap();
    let e = &x * &n + ctx.symbol("free");
    for json in [e.to_json().unwrap(), e.to_json_pretty().unwrap()] {
        let read = Context::new();
        let back = read.from_json(&json).unwrap();
        assert_eq!(back.to_string(), e.to_string());
        let (x2, n2, free) = (read.symbol("x"), read.symbol("n"), read.symbol("free"));
        assert_eq!(x2.powi(2).sqrt(), x2);
        assert_eq!((n2.is_integer(), n2.is_zero()), (Some(true), Some(false)));
        assert_eq!((free.is_real(), free.is_zero()), (None, None));
        // The declarations are those of the first context, no more and no less.
        assert_eq!(back.to_json().unwrap(), e.to_json().unwrap());
    }
}

/// The form of the document, which other programs read: one field in the root, the symbols by name, few facts.
///
/// Oracle: written by hand from the documentation of `to_json`.
#[test]
fn the_written_form_is_pinned() {
    let ctx = Context::new();
    ctx.symbol_with("b", &[Assumption::Positive]).unwrap();
    ctx.symbol_with("a", &[Assumption::Even]).unwrap();
    // Built in the other order than that of the names.
    let e = ctx.parse("sin(b + a)").unwrap();
    assert!(
        e.to_json().unwrap().ends_with(
            r#","declarations":[{"name":"a","facts":["even"]},{"name":"b","facts":["real","positive"]}]}"#
        ),
        "{}",
        e.to_json().unwrap()
    );
}

/// A document without declarations is written as before, byte for byte: the text of the tree.
///
/// Oracle: `serde_json` on the tree, which is what `to_json` was.
#[test]
fn json_without_declarations_is_the_text_of_the_tree() {
    let ctx = Context::new();
    for source in [
        "x",
        "pi",
        "3/7",
        "x^2 + y*sin(x)/2 - 1",
        "exp(-x^2)*log(y)",
        "sqrt(2)*x",
    ] {
        let e = ctx.parse(source).unwrap();
        let tree = e.to_tree().unwrap();
        assert_eq!(
            e.to_json().unwrap(),
            serde_json::to_string(&tree).unwrap(),
            "{source}"
        );
        assert_eq!(
            e.to_json_pretty().unwrap(),
            serde_json::to_string_pretty(&tree).unwrap(),
            "{source}"
        );
    }
    let set = ctx.interval(&ctx.int(0), &ctx.symbol("b"), IntervalKind::LeftOpen);
    let json = set.to_json().unwrap();
    assert_eq!(
        json,
        serde_json::to_string(&set.to_tree().unwrap()).unwrap()
    );
}

/// A program that reads the tree itself (as 0.61 does) skips the new field, whatever the root is.
///
/// Oracle: the tree the expression has.
#[test]
fn a_reader_of_the_tree_skips_the_declarations() {
    let ctx = Context::new();
    let x = ctx.symbol_with("x", &[Assumption::Positive]).unwrap();
    for e in [
        x.clone(),
        x.sin(),
        x.powi(2) + 1,
        ctx.apply("f", &[&x]).unwrap(),
    ] {
        let json = e.to_json().unwrap();
        assert!(json.contains("declarations"), "{json}");
        let tree: ExprTree = serde_json::from_str(&json).unwrap();
        assert_eq!(tree, e.to_tree().unwrap());
    }
    // A root without fields of its own.
    let json = r#"{"type":"Pi","declarations":[{"name":"x","facts":["real"]}]}"#;
    assert_eq!(
        serde_json::from_str::<ExprTree>(json).unwrap(),
        ExprTree::Pi
    );
    assert_eq!(ctx.from_json(json).unwrap(), ctx.pi());
}

/// Reading declares under the rule of `symbol_with`: facts are added to a symbol of the context, a contradiction is an
/// error, and then nothing of the document is declared, not even what stands before the contradiction.
///
/// Oracle: the rule in the documentation of `Context::symbol_with`.
#[test]
fn reading_adds_facts_or_changes_nothing() {
    let writer = Context::new();
    let a = writer.symbol_with("a", &[Assumption::Integer]).unwrap();
    let z = writer.symbol_with("z", &[Assumption::Positive]).unwrap();
    let json = (&a + &z).to_json().unwrap();

    let ctx = Context::new();
    let a = ctx.symbol_with("a", &[Assumption::Positive]).unwrap();
    ctx.from_json(&json).unwrap();
    assert_eq!((a.is_positive(), a.is_integer()), (Some(true), Some(true)));

    let ctx = Context::new();
    let a = ctx.symbol("a");
    let z = ctx.symbol_with("z", &[Assumption::Negative]).unwrap();
    let err = ctx.from_json(&json).unwrap_err().to_string();
    assert!(err.contains("contradictory assumptions for 'z'"), "{err}");
    assert!(matches!(
        ctx.from_json_any(&json),
        Err(SymplexError::ContradictoryAssumptions { .. })
    ));
    assert_eq!((a.is_integer(), z.is_negative()), (None, Some(true)));
}

/// `T` read as a time and then as a temperature was one symbol without a word.
///
/// Oracle: the dimension is part of the document, so the text shows what the context knows.
#[test]
fn a_name_keeps_its_dimension_in_a_context() {
    let (time, temperature) = (
        with_dimension("T", r#"{"time":1}"#),
        with_dimension("T", r#"{"temperature":1}"#),
    );
    let ctx = Context::new();
    let t = ctx.from_json(&time).unwrap();
    assert_eq!(t.to_json().unwrap(), time);
    let want = "`T` is already declared as a time (s) in this context; use another name";
    let err = ctx.from_json(&temperature).unwrap_err().to_string();
    assert!(err.contains(want), "{err}");
    let err = ctx.from_json_any(&temperature).unwrap_err();
    assert!(matches!(&err, SymplexError::InvalidArgument { reason, .. } if reason == want));
    // A declaration without a dimension leaves it alone, and so does a refused one.
    ctx.symbol_with("T", &[Assumption::Real]).unwrap();
    assert_eq!(ctx.from_json(&time).unwrap(), t);
    // Another context is another table.
    let other = Context::new();
    let t = other.from_json(&temperature).unwrap();
    assert_eq!(t.to_json().unwrap(), temperature);
}

/// The dimension of a symbol and of the function in `x(t)` survive `compact` and a chain of round trips, in half steps
/// and with negative and zero exponents.
///
/// Oracle: the text of the document, which is the same after each copy.
#[test]
fn a_dimension_survives_compact_and_json() {
    for dimension in [
        r#"{"length":1}"#,
        r#"{"length":0.5}"#,
        r#"{"length":1,"mass":1,"time":-2}"#,
        r#"{"amount":-1.5,"current":2,"luminous_intensity":1,"temperature":-4}"#,
        r#"{"time":63.5}"#,
        r#"{"time":-64}"#,
        "{}",
    ] {
        let json = with_dimension("q", dimension);
        let e = Context::new().from_json(&json).unwrap();
        let (_, moved) = e.context().compact(std::slice::from_ref(&e));
        assert_eq!(moved[0].to_json().unwrap(), json);
    }

    let ctx = Context::new();
    ctx.from_json(&with_dimension("x", r#"{"length":1}"#))
        .unwrap();
    let t = ctx
        .from_json(&with_dimension("t", r#"{"time":1}"#))
        .unwrap();
    let e = ctx.apply("x", &[&t]).unwrap();
    let json = e.to_json().unwrap();
    assert!(
        json.ends_with(
            r#""declarations":[{"name":"t","dimension":{"time":1}},{"name":"x","dimension":{"length":1}}]}"#
        ),
        "{json}"
    );
    let (_, moved) = ctx.compact(&[e]);
    assert_eq!(moved[0].to_json().unwrap(), json);
    assert_eq!(
        Context::new().from_json(&json).unwrap().to_json().unwrap(),
        json
    );
}

/// A document that says something this version does not understand, or says it twice, is an error and not half read.
///
/// Oracle: the form in the documentation of `to_json`.
#[test]
fn malformed_declarations_are_errors() {
    let ctx = Context::new();
    let document = |declarations: &str| {
        format!(r#"{{"type":"Symbol","name":"x","declarations":{declarations}}}"#)
    };
    for bad in [
        r#"{"x":["real"]}"#,
        "3",
        r#"[{"facts":["real"]}]"#,
        r#"[{"name":"x","facts":["purple"]}]"#,
        r#"[{"name":"x","facts":["Real"]}]"#,
        r#"[{"name":"x","facts":["real"],"unit":"m"}]"#,
        r#"[{"name":"x","facts":["positive","negative"]}]"#,
        r#"[{"name":"x","facts":["real"]},{"name":"x","facts":["integer"]}]"#,
        r#"[{"name":"x","dimension":{"money":1}}]"#,
        r#"[{"name":"x","dimension":{"time":0.25}}]"#,
        r#"[{"name":"x","dimension":{"time":64}}]"#,
        r#"[{"name":"x","dimension":{"time":1e300}}]"#,
        r#"[{"name":"x","dimension":{"time":"1"}}]"#,
        r#"[{"name":"x","dimension":[1,0,0,0,0,0,0]}]"#,
    ] {
        assert!(ctx.from_json(&document(bad)).is_err(), "{bad}");
        assert!(ctx.from_json_any(&document(bad)).is_err(), "{bad}");
        assert_eq!(ctx.symbol("x").is_real(), None, "{bad}");
    }
    for good in [
        "[]",
        r#"[{"name":"x"}]"#,
        r#"[{"name":"other","facts":["real"]}]"#,
    ] {
        assert_eq!(ctx.from_json(&document(good)).unwrap(), ctx.symbol("x"));
    }
    // One document pasted into another: its declarations would be lost.
    let inner = document(r#"[{"name":"x","facts":["real"]}]"#);
    let err = ctx.from_json(&format!(r#"{{"type":"Sin","arg":{inner}}}"#));
    assert!(err.unwrap_err().to_string().contains("below the root"));
}

/// Round trips keep every set of facts: 2,000 random declarations of one to four assumptions, those that contradict each
/// other left out.  Before, all of them were lost.
///
/// Oracle: the answers to every property question in the context that wrote the document.
#[test]
fn every_declared_set_survives_the_round_trip() {
    let positive = [
        Assumption::Complex,
        Assumption::Real,
        Assumption::Rational,
        Assumption::Integer,
        Assumption::Algebraic,
        Assumption::Transcendental,
        Assumption::Irrational,
        Assumption::Imaginary,
        Assumption::Positive,
        Assumption::Negative,
        Assumption::NonNegative,
        Assumption::NonPositive,
        Assumption::Zero,
        Assumption::NonZero,
        Assumption::Even,
        Assumption::Odd,
        Assumption::Prime,
        Assumption::Composite,
        Assumption::Finite,
        Assumption::Infinite,
        Assumption::ExtendedReal,
    ];
    let mut rng = symplex::SplitMix64::new(2026);
    let mut declared = 0;
    for _ in 0..2_000 {
        let facts: Vec<Assumption> = (0..1 + rng.below(4))
            .map(|_| {
                let a = positive[rng.below(positive.len())];
                if rng.below(3) == 0 { a.negate() } else { a }
            })
            .collect();
        let ctx = Context::new();
        let Ok(x) = ctx.symbol_with("x", &facts) else {
            continue;
        };
        declared += 1;
        let back = Context::new().from_json(&x.to_json().unwrap()).unwrap();
        for a in positive {
            let (property, _) = a.to_prop_value();
            assert_eq!(back.query(property), x.query(property), "{facts:?} {a:?}");
        }
    }
    assert!(declared > 500, "{declared}");
}

/// Reading takes time linear in the number of declarations.  Declared one at a time, by `symbol_with`, 50,000 symbols
/// take 9 s in a release build, because each declaration refills the cache with all before it.
///
/// Oracle: the facts of the first and the last symbol.
#[test]
fn a_document_with_many_declarations_is_read_promptly() {
    let n = 50_000;
    let declarations: Vec<String> = (0..n)
        .map(|i| format!(r#"{{"name":"v{i}","facts":["positive"],"dimension":{{"length":1}}}}"#))
        .collect();
    let json = format!(
        r#"{{"type":"Symbol","name":"v0","declarations":[{}]}}"#,
        declarations.join(",")
    );
    let ctx = Context::new();
    let timer = CpuTimer::start();
    let first = ctx.from_json(&json).unwrap();
    timer.assert_within(Duration::from_secs(20), "50,000 declarations");
    let last = ctx.symbol(&format!("v{}", n - 1));
    assert_eq!(
        (first.is_positive(), last.is_positive()),
        (Some(true), Some(true))
    );
}
