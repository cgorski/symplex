//! What is expected of a number, for the fast storage.

use std::cmp::Ordering;

use symplex::quantities::{unit::*, *};

#[test]
fn min_max_clamp() {
    let (a, b) = (1.0 * METER, 2.0 * METER);
    assert_eq!((a.min(b), a.max(b)), (a, b));
    assert_eq!((9.0 * METER).clamp(a, b), b);
    // `f64::clamp` panics with low > high.
    assert_eq!((9.0 * METER).clamp(b, a), b);
    assert_eq!((f64::NAN * METER).max(a), a);
}

#[test]
fn order_and_equality() {
    let (a, nan) = (1.0 * METER, f64::NAN * METER);
    assert_eq!(a.partial_cmp(&(2.0 * METER)), Some(Ordering::Less));
    assert_eq!(a.partial_cmp(&nan), None);
    assert_eq!(a.total_cmp(&nan), Ordering::Less);
    assert_ne!(nan, nan);
    assert!(a.is_finite() && !nan.is_finite());
    // Named against unnamed.
    assert!(3.0 * KILOGRAM * (1.0 * STANDARD_GRAVITY) > 20.0 * NEWTON);
    assert!(20.0 * NEWTON < 3.0 * KILOGRAM * (1.0 * STANDARD_GRAVITY));
}

#[test]
fn sums() {
    let list = [3.0 * NEWTON, 1.0 * NEWTON, 2.0 * NEWTON];
    assert_eq!(list.iter().sum::<Force<f64>>(), 6.0 * NEWTON);
    assert_eq!(list.into_iter().sum::<Force<f64>>(), 6.0 * NEWTON);
    assert_eq!([].iter().sum::<Force<f64>>(), Force::ZERO);
    let top = list.iter().copied().fold(Force::ZERO, Force::max);
    assert_eq!(top, 3.0 * NEWTON);
}

#[test]
fn a_pure_number_from_an_f64() {
    let r = Ratio::from_number(0.5);
    assert_eq!(r, 50.0 * PERCENT);
    assert_eq!(r.number(), 0.5);
}

/// The unit is written and compared; pressure and energy density have one
/// dimension and two unit names.
#[test]
fn serde_checks_the_unit() {
    let read = |s: &str| serde_json::from_str::<Pressure<f64>>(s);
    assert_eq!(read(r#"{"value":2.5,"unit":"Pa"}"#).unwrap(), 2.5 * PASCAL);
    for wrong in [
        r#"{"value":2.5,"unit":"J/m^3"}"#,
        r#"{"value":2.5,"unit":"kPa"}"#,
        r#"{"value":2.5,"unit":""}"#,
        r#"{"value":2.5}"#,
        "2.5",
    ] {
        assert!(read(wrong).is_err(), "{wrong}");
    }
    let e = read(r#"{"value":2.5,"unit":"kPa"}"#)
        .unwrap_err()
        .to_string();
    assert!(e.starts_with("expected a value in Pa, found kPa"), "{e}");
    let text = serde_json::to_string(&(1.0 * OHM)).unwrap();
    assert_eq!(text, r#"{"value":1.0,"unit":"ohm"}"#);
}

/// 90 km/h is 25 m/s exactly: the factor is kept as 1000/3600.
#[test]
fn round_values_stay_round() {
    assert_eq!(*(90.0 * (KILOMETER / HOUR)).si(), 25.0);
    assert_eq!(*(36.0 * (KILOMETER / HOUR)).si(), 10.0);
    assert_eq!(*(20.0 * CELSIUS).si(), 293.15);
    assert_eq!(
        (25.0 * METER / (1.0 * SECOND)).in_unit(KILOMETER / HOUR),
        90.0
    );
}

/// A comparison that is stopped says "unknown" or the truth, never the
/// opposite: a budget that has run out is no answer.
#[test]
fn a_spent_budget_decides_nothing() -> Result<(), symplex::errors::SymplexError> {
    use symplex::Budget;
    use symplex::prelude::*;
    let ctx = Context::new();
    let one = ctx.int(1) * METER;
    let root =
        Length::of(ctx.int(3) * SQUARE_METER / (ctx.int(1) * METER)).scaled(&ctx.pi().sqrt());
    for work in [0, 1, 10, 100, 1_000] {
        let answers = Budget::unlimited()
            .with_work(work)
            .run(|| {
                [
                    one.is_less_than(&root),
                    root.is_greater_than(&one),
                    one.is_greater_than(&root),
                    root.is_less_than(&one),
                    one.equals(&root),
                ]
            })
            .into_value();
        assert!(
            !answers[0].is_false() && !answers[1].is_false(),
            "{work}: {answers:?}"
        );
        assert!(
            answers[2..].iter().all(|a| !a.is_true()),
            "{work}: {answers:?}"
        );
    }
    assert!(one.is_less_than(&root).is_true());
    assert!(root.is_less_than(&one).is_false());
    Ok(())
}

/// `clamp` was `min` and then `max`, which both drop a NaN: a broken value
/// came out as the upper bound, `2 m`.  Oracle: `f64::clamp`.
#[test]
fn clamp_keeps_nan() {
    let (low, high) = (1.0 * METER, 2.0 * METER);
    assert!((f64::NAN * METER).clamp(low, high).si().is_nan());
    for x in [f64::NEG_INFINITY, -1.0, 1.0, 1.5, 2.0, 3.0, f64::INFINITY] {
        assert_eq!(*(x * METER).clamp(low, high).si(), x.clamp(1.0, 2.0));
    }
}

/// The ways out that the module page names under "What the compiler says
/// first".
#[test]
fn what_the_page_advises_compiles() {
    let torque = Torque::of(40.0 * (NEWTON * METER));
    assert_eq!(torque.to_string(), "40 N·m");
    let (t, tau) = (0.47 * SECOND, 0.47 * SECOND);
    let charged = 5.0 * VOLT * (1.0 - (-t / tau).exp().number());
    // 5(1 - 1/e), mpmath.
    assert!(
        charged.is_close(3.160_602_794_142_788_4 * VOLT, 1e-15),
        "{charged}"
    );
    assert!(t > Time::ZERO && (t / tau).number() > 0.5);
}
