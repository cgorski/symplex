//! Tests of session 20, 0.62.0, lane T1: the public three-valued answer `Truth`, lists that say whether they are complete.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.61.0, release build.

use std::cmp::Ordering;

use symplex::errors::SymplexError;
use symplex::prelude::*;
use symplex::{Found, Missing};

// ── `Truth` ─────────────────────────────────────────────────────────────────

/// Before: `Truth` was reachable only as `symplex::base::truth::Truth`, printed
/// `true` / `false` / `unknown`, had no default and called `known` `to_option`,
/// `if_unknown` `or_else`.  The `match` has no wildcard: the enum is closed.
///
/// Oracle: the interface of 1.0 (§2.1) and Kleene's strong three-valued tables.
#[test]
fn truth_is_public_with_its_final_names() {
    let from_root: symplex::Truth = Truth::True; // the prelude's name is the same type
    let word = |t: Truth| match t {
        Truth::True => "True",
        Truth::False => "False",
        Truth::Unknown => "Unknown",
    };
    assert_eq!(from_root, Truth::True);
    for (t, known) in [
        (Truth::True, Some(true)),
        (Truth::False, Some(false)),
        (Truth::Unknown, None),
    ] {
        assert_eq!(t.to_string(), word(t));
        assert_eq!(t.known(), known);
        assert_eq!(Truth::from(known), t);
        assert_eq!(Option::<bool>::from(t), known);
        assert_eq!(t.is_unknown(), known.is_none());
        assert_eq!(t.is_known(), known.is_some());
        assert_eq!(t.is_true(), known == Some(true));
        assert_eq!(t.is_false(), known == Some(false));
        assert_eq!(!t, Truth::from(known.map(|b| !b)));
        assert_eq!(t & Truth::False, Truth::False);
        assert_eq!(t & Truth::True, t);
        assert_eq!(t | Truth::True, Truth::True);
        assert_eq!(t | Truth::False, t);
    }
    assert_eq!(Truth::default(), Truth::Unknown);
    assert_eq!(Truth::from(true), Truth::True);
}

/// The second decider is asked only when the first said `Unknown`, and a decided
/// `False` is final (`if_unknown` is not `or`).
///
/// Oracle: the definition.
#[test]
fn if_unknown_asks_the_second_decider_only_when_needed() {
    assert_eq!(Truth::Unknown.if_unknown(|| Truth::True), Truth::True);
    assert_eq!(Truth::False.if_unknown(|| Truth::True), Truth::False);
    let mut asked = false;
    let t = Truth::True.if_unknown(|| {
        asked = true;
        Truth::False
    });
    assert_eq!((t, asked), (Truth::True, false));
}

/// A query of today is read through `Truth::from`.
///
/// Oracle: `pi > 0`; `x` has no declared sign.
#[test]
fn queries_convert_to_truth() {
    let ctx = Context::new();
    assert_eq!(Truth::from(ctx.pi().is_positive()), Truth::True);
    assert_eq!(Truth::from(ctx.symbol("x").is_positive()), Truth::Unknown);
}

// ── `Found` ─────────────────────────────────────────────────────────────────

/// New type.  A complete list gives its items; an empty one is a proof that
/// there is none.
///
/// Oracle: the interface of 1.0 (§2.2).
#[test]
fn a_complete_list_gives_every_item() {
    let f = Found::complete(vec![2, 3]);
    assert!(f.is_complete() && !f.is_proved_empty());
    assert_eq!(f.missing(), None);
    assert_eq!(f.found(), [2, 3]);
    assert_eq!(f.to_string(), "[2, 3]");
    assert_eq!(f.clone().into_found(), [2, 3]);
    assert_eq!(f.all().unwrap(), [2, 3]);

    let none = Found::<i32>::complete(vec![]);
    assert!(none.is_proved_empty());
    assert_eq!(none.to_string(), "[]");
    assert_eq!(none.all().unwrap(), Vec::<i32>::new());
}

/// New type.  A partial list never passes for a complete one: `all` is an error
/// that names what was found and says what is missing.
///
/// Oracle: the texts of the interface of 1.0 (§2.2).
#[test]
fn a_partial_list_says_what_is_missing() {
    for (items, missing, text) in [
        (
            vec![1],
            Missing::Count(5),
            "[1] (5 more exist and were not found)",
        ),
        (
            vec![1],
            Missing::Count(1),
            "[1] (1 more exists and was not found)",
        ),
        (vec![0], Missing::Unknown, "[0] (others may exist)"),
        (
            vec![4, 5],
            Missing::Infinite,
            "[4, 5] (and infinitely many more)",
        ),
        (vec![], Missing::Unknown, "[] (others may exist)"),
    ] {
        let f = Found::partial(items.clone(), missing);
        assert!(!f.is_complete() && !f.is_proved_empty());
        assert_eq!(f.missing(), Some(missing));
        assert_eq!(f.found(), items);
        assert_eq!(f.to_string(), text);
        let e = f.all().unwrap_err();
        assert!(matches!(e, SymplexError::ComputationFailed { .. }), "{e:?}");
        assert!(e.to_string().contains(text), "{e}");
    }
}

/// "Exactly 0 more exist" is the claim that the list is complete; and the error
/// of a long list names a few items, not thousands.
///
/// Oracle: the meaning of `Missing::Count`.
#[test]
fn a_list_with_nothing_missing_is_complete_and_a_long_error_is_short() {
    let f = Found::partial(vec![7], Missing::Count(0));
    assert_eq!(f, Found::complete(vec![7]));
    assert_eq!(f.all().unwrap(), [7]);

    let long = Found::partial((0..10_000).collect::<Vec<i32>>(), Missing::Unknown);
    let e = long.all().unwrap_err().to_string();
    assert!(
        e.contains("[0, 1, 2, 3, 4, 5, 6, 7, and 9992 more] (others may exist)"),
        "{e}"
    );
}

/// `map` keeps the claim.  Expressions are items like any other.
///
/// Oracle: the interface of 1.0 (§2.2).
#[test]
fn map_keeps_the_claim() {
    let ctx = Context::new();
    let f = Found::partial(vec![1, 2], Missing::Infinite).map(|k| ctx.int(k) * ctx.pi());
    assert_eq!(f.missing(), Some(Missing::Infinite));
    assert_eq!(f.to_string(), "[pi, 2*pi] (and infinitely many more)");
    assert!(Found::complete(vec![1]).map(|k| k + 1).is_complete());
}

// ── An order relation with a side that is not real (B-C01-34) ───────────────

/// Every reader of the order relations between `l` and `r`: is the relation
/// false both ways, whoever is asked?
fn false_both_ways(l: &Ex, r: &Ex) {
    let ctx = l.context();
    let (yes, no) = (ctx.bool_true(), ctx.bool_false());
    let shown = format!("{l} against {r}");
    assert_eq!(l.is_less_than(r), Some(false), "is_less_than, {shown}");
    assert_eq!(
        l.is_greater_than(r),
        Some(false),
        "is_greater_than, {shown}"
    );
    for rel in [l.lt(r), l.le(r), l.gt(r), l.ge(r)] {
        assert_eq!(rel.eval(), no, "eval {rel}");
        assert_eq!(rel.simplify(), no, "simplify {rel}");
        assert_eq!(rel.is_tautology(), Some(false), "is_tautology {rel}");
        assert_eq!(rel.is_contradiction(), Some(true), "is_contradiction {rel}");
        assert_eq!(rel.satisfiable(), Some(false), "satisfiable {rel}");
        // The negation of a false relation is true; it is not the opposite
        // order, which is false as well.
        assert_eq!(rel.not().eval(), yes, "eval of not {rel}");
        assert_eq!(rel.not().simplify(), yes, "simplify of not {rel}");
        assert_eq!(rel.not().to_nnf(), yes, "to_nnf of not {rel}");
    }
}

/// Before: `I.is_less_than(1)` was `None` and `I < 1` stayed `1 > I`, for every
/// reader; `not (I < 1)` became `I >= 1`.
///
/// Oracle: the comparison rule (decision 27: an order relation with a side proved
/// not real is false).  mpmath 1.3, 50 digits, for the imaginary parts: `acos(2)` =
/// `1.3169…i`, `log(-1)` = `3.1415…i`, `exp(1j)` = `0.5403… + 0.8414…i`,
/// `(-1)**(1/3)` = `0.5 + 0.8660…i`.
#[test]
fn an_order_with_a_constant_that_is_not_real_is_false() {
    let ctx = Context::new();
    for (l, r) in [
        ("I", "1"),
        ("1 + I", "2"),
        ("sqrt(-2)", "0"),
        ("log(-1)", "4"),
        ("acos(2)", "pi"),
        ("exp(I)", "1/2"),
        ("(-1)^(1/3)", "I"),
        ("1 + I/10^40", "0"),
        ("I*pi", "log(-1) + I"),
        ("I", "oo"),
        ("I", "-oo"),
        ("I*oo", "1"),
        ("zoo", "1"),
    ] {
        let (l, r) = (ctx.parse(l).unwrap(), ctx.parse(r).unwrap());
        false_both_ways(&l, &r);
        false_both_ways(&r, &l);
    }
}

/// Before: `(1 + I).is_greater_than(I)` was `Some(true)` and `compare_numeric`
/// `Greater`, read off the difference 1; so for `acos(2) + 1` against `acos(2)`.
///
/// Oracle: the comparison rule; two values that are not real have no order.
#[test]
fn a_real_difference_of_two_non_real_values_is_no_order() {
    let ctx = Context::new();
    for z in ["I", "acos(2)", "exp(I)", "log(I)", "zeta(1/2 + I)"] {
        let z = ctx.parse(z).unwrap();
        let above = &z + 1;
        false_both_ways(&above, &z);
        assert_eq!(above.compare_numeric(&z), None, "{z}");
        assert_eq!(z.compare_numeric(&above), None, "{z}");
        assert_eq!(z.compare_numeric(&z), Some(Ordering::Equal), "{z}");
    }
}

/// Values built from parts that are not real, and real themselves, keep their
/// order: only a proof about the side as a whole makes a relation false.
///
/// Oracle: mpmath 1.3, 50 digits: `acos(2)*1j` = `-1.3169…`, `1j**1j` = `0.2078…`,
/// `exp(1j) + exp(-1j)` = `1.0806…`, `(-1)**(1/3) + (-1)**(-1/3)` = `1.0`.
#[test]
fn a_real_value_of_non_real_parts_keeps_its_order() {
    let ctx = Context::new();
    for (e, below_one) in [
        ("I - I", true),
        ("I^2", true),
        ("I^I", true),
        ("(1 + I)*(1 - I)", false),
        ("exp(I) + exp(-I)", false),
        ("abs(1 + I)", false),
    ] {
        let e = ctx.parse(e).unwrap();
        assert_eq!(e.is_less_than(&ctx.int(1)), Some(below_one), "{e}");
    }
    // Not proved real, and never "not real": the wrong answer is `Some(false)`.
    let e = ctx.parse("acos(2)*I").unwrap();
    assert_ne!(e.is_less_than(&ctx.int(0)), Some(false));
    assert_ne!(e.lt(&ctx.int(0)).eval(), ctx.bool_false());
}

/// `±∞` have a place in the order, `nan` has none: a relation with `nan` stays,
/// also against a value that is not real.
///
/// Oracle: the extended real line; SymPy 1.14 `S.NaN < 1` raises.
#[test]
fn infinities_are_ordered_and_nan_is_undecided() {
    let ctx = Context::new();
    let (oo, moo, nan) = (ctx.infinity(), ctx.neg_infinity(), ctx.nan());
    assert_eq!(ctx.int(1).is_less_than(&oo), Some(true));
    assert_eq!(moo.lt(&oo).eval(), ctx.bool_true());
    assert_eq!(oo.is_less_than(&oo), Some(false));
    assert_eq!(oo.is_greater_than(&moo), Some(true));
    for other in [ctx.int(1), ctx.i_unit(), oo, nan.clone()] {
        for rel in [nan.lt(&other), nan.ge(&other), other.lt(&nan)] {
            assert_eq!(rel.eval(), rel, "{rel}");
            assert_eq!(rel.is_tautology(), None, "{rel}");
        }
    }
    assert_eq!(nan.is_less_than(&ctx.i_unit()), None);
    // Before: `Some(false)`, and `compare_numeric` said `Equal`.
    assert_eq!(nan.is_less_than(&nan), None);
    assert_eq!(nan.compare_numeric(&nan), None);
}

/// Declared symbols.  Before: `w < 1` for an imaginary `w` was undecided.  `x*I` for
/// a real `x` is real at `x = 0`, `n + conjugate(n)` and `n*I` may be real, `y` has no
/// declaration: they stay undecided.
///
/// Oracle: values of the declared domains (`w = 2i`; `x = 0` gives `0 >= 0`; `n = i`
/// gives `n·i = −1 < 1`).
#[test]
fn a_declared_symbol_decides_only_what_it_proves() {
    let ctx = Context::new();
    let with = |name: &str, a: Assumption| ctx.symbol_with(name, &[a]).unwrap();
    let (x, p) = (with("x", Assumption::Real), with("p", Assumption::Positive));
    let (w, n) = (
        with("w", Assumption::Imaginary),
        with("n", Assumption::NotReal),
    );
    let (i, y, one) = (ctx.i_unit(), ctx.symbol("y"), ctx.int(1));
    for side in [
        &w,
        &n,
        &(&p * &i),
        &(&x + &i),
        &(&w + &x),
        &(&n + 1),
        &(&n * 2),
        &(&p * &w),
    ] {
        false_both_ways(side, &one);
        false_both_ways(&x, side);
    }
    for open in [
        &x * &i,
        &n * &i,
        &n + &n.conjugate(),
        &w + &n,
        y.clone(),
        &y + &i,
    ] {
        assert_eq!(open.is_less_than(&one), None, "{open}");
        let rel = open.ge(&ctx.int(0));
        assert_ne!(rel.eval(), ctx.bool_false(), "{rel}");
    }
}

/// A function of real symbols with an imaginary part that is proved not 0.  Before:
/// `sqrt(-p) + 1 > sqrt(-p)` evaluated to `True` for a positive `p`.
///
/// Oracle: `sqrt(-p)` = `i·sqrt(p)`, `log(-p)` = `log(p) + i·pi`; `sqrt(x)` for a real
/// `x` may be real.
#[test]
fn an_imaginary_part_of_real_symbols_decides() {
    let ctx = Context::new();
    let p = ctx.symbol_with("p", &[Assumption::Positive]).unwrap();
    let x = ctx.symbol_with("x", &[Assumption::Real]).unwrap();
    for side in [(-&p).sqrt(), (-&p).ln()] {
        false_both_ways(&(&side + 1), &side);
        false_both_ways(&side, &ctx.infinity());
        false_both_ways(&p, &side);
    }
    assert_eq!(x.sqrt().is_less_than(&ctx.int(1)), None);
}

/// Before: `Piecewise((1, I < 1), (2, True))` kept its branch, and `eval_f64` refused it.
/// `=` and `≠` are not order relations and answer as before.
///
/// Oracle: the comparison rule; SymPy 1.14 `Eq(I, 1)` is `False`.
#[test]
fn branches_and_equations_with_a_non_real_side() {
    let ctx = Context::new();
    let (i, one, two) = (ctx.i_unit(), ctx.int(1), ctx.int(2));
    let pw = Ex::piecewise(&[(&one, &i.lt(&one)), (&two, &ctx.bool_true())]);
    assert_eq!(pw.eval(), two);
    assert_eq!(pw.eval_f64().unwrap(), 2.0);
    let pw = Ex::piecewise(&[(&one, &i.lt(&one).not()), (&two, &ctx.bool_true())]);
    assert_eq!(pw.eval(), one);
    assert_eq!(pw.eval_f64().unwrap(), 1.0);
    assert_eq!(i.eq_expr(&one).eval(), ctx.bool_false());
    assert_eq!(i.ne_expr(&one).eval(), ctx.bool_true());
    assert_eq!(i.eq_expr(&i).eval(), ctx.bool_true());
}

/// A side that may be not real, without a proof either way.  Before:
/// `exp(w) > -oo` simplified to `True` and `(1/w + 1).is_greater_than(1/w)` was
/// `Some(true)` for an imaginary `w`.  An order that fails for real sides fails for
/// all; its opposite is then undecided, and the negation of an undecided order is
/// not read off the opposite order.
///
/// Oracle: at `w = i`, `exp(w)` = `0.5403… + 0.8414…i` (mpmath) and `1/w` = `-i`, no
/// real numbers; at `w = i·pi`, `exp(w)` = −1 > −∞.
#[test]
fn a_side_that_may_be_not_real_is_not_ordered_by_a_difference() {
    let ctx = Context::new();
    let w = ctx.symbol_with("w", &[Assumption::Imaginary]).unwrap();
    let (yes, no) = (ctx.bool_true(), ctx.bool_false());
    let (e, moo) = (w.exp(), ctx.neg_infinity());
    assert_eq!(e.lt(&moo).simplify(), no);
    assert_eq!(e.lt(&moo).not().simplify(), yes);
    for open in [e.gt(&moo), e.gt(&moo).not()] {
        let r = open.simplify();
        assert!(r != yes && r != no, "{open}: {r}");
        assert_eq!(open.is_tautology(), None, "{open}");
    }
    // Real by conjugation or by its imaginary part: ordered as before.
    let n = ctx.symbol_with("n", &[Assumption::NotReal]).unwrap();
    for real in [w.powi(2), &n + &n.conjugate(), w.cos()] {
        assert_eq!(real.gt(&moo).simplify(), yes, "{real}");
        assert_eq!((&real + 1).is_greater_than(&real), Some(true), "{real}");
    }
    let (above, v) = (1 / &w + 1, 1 / &w);
    assert_eq!(above.compare_numeric(&v), None);
    assert_eq!(above.is_greater_than(&v), None);
    assert_eq!(above.is_less_than(&v), Some(false));
}
