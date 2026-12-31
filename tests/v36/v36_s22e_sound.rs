//! Tests of block 22 (0.64.0), lane SOUND: order relations, sums and fractions that were wrong for some values of a parameter.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.63.0, release build.

use symplex::prelude::*;

/// `Σ_{k=lo}^{hi} body` in a fresh context with `decl` declared.
fn sum_in(ctx: &Context, body: &str, lo: &str, hi: &str) -> Ex {
    let p = |s: &str| ctx.parse(s).unwrap();
    p(body).summation(&ctx.symbol("k"), &p(lo), &p(hi))
}

/// The terms of `Σ_{k=lo}^{hi} body` at the parameters `at`, added one by one.
fn added(ctx: &Context, body: &str, at: &[(&str, &str)], lo: i64, hi: i64) -> Ex {
    let k = ctx.symbol("k");
    let mut f = ctx.parse(body).unwrap();
    for (name, value) in at {
        f = f.subs(&ctx.symbol(name), &ctx.parse(value).unwrap());
    }
    let mut total = ctx.int(0);
    for j in lo..=hi {
        total = (&total + &f.subs_i64(&k, j)).eval();
    }
    total
}

/// `s` at the parameters `at`.
fn put(ctx: &Context, s: &Ex, at: &[(&str, &str)]) -> Ex {
    let mut v = s.clone();
    for (name, value) in at {
        v = v.subs(&ctx.symbol(name), &ctx.parse(value).unwrap());
    }
    v.eval()
}

/// B-C08-10.  `Σ_{k=1}^{2049} 0^(k − 1)` and `Σ_{k=1}^{∞} 0^(k − 1)` were
/// `nan` (the geometric rule read `0^k·0^(−1)`); `Σ_{k=1}^{5}`, added term by
/// term, was 1.  Oracle: only the first term is not 0, and `0⁰ = 1`, exact.
#[test]
fn a_long_sum_of_powers_of_zero_is_its_one_term() {
    let ctx = Context::new();
    for hi in ["5", "2049", "100000000000000000000", "oo"] {
        assert_eq!(
            sum_in(&ctx, "0^(k - 1)", "1", hi).to_string(),
            "1",
            "to {hi}"
        );
    }
    for (body, lo, hi, want) in [
        ("0^(k - 3)*2^k", "3", "2049", "8"),
        ("0^(k - 1)/k", "1", "oo", "1"),
        ("a*0^(k - 2)*k", "2", "oo", "2*a"),
        ("0^(k - 1) + 1/2^k", "1", "oo", "2"),
        ("0^(k - 1) + k", "1", "2049", "2100226"),
        ("0^((k - 2)^2)*k", "0", "oo", "2"),
        ("0^(k^2 - 1)", "1", "oo", "1"),
        ("0^(k - 1/2)", "1", "oo", "0"),
        ("0^abs(k - 4)", "-3", "oo", "1"),
        ("KroneckerDelta(k, 3)*k^2", "0", "oo", "9"),
        ("KroneckerDelta(k, 3)*k^2", "-oo", "oo", "9"),
    ] {
        assert_eq!(
            sum_in(&ctx, body, lo, hi).to_string(),
            want,
            "{body}, {lo}..{hi}"
        );
    }
}

/// The same rule where a term is undefined (`0^(−1)`): a range of numbers has
/// no value, and an infinite one stays (it was `zoo`), as `Σ 1/(3 − k)` does.
/// With a symbolic limit the form holds at every limit where the sum is
/// defined; before, `Σ_{k=n}^{∞} 0^(k − 1)` was `nan` or `zoo` at every `n`.
/// Oracle: the terms added one by one.
#[test]
fn powers_of_zero_with_a_symbolic_limit() {
    let ctx = Context::new();
    assert_eq!(
        sum_in(&ctx, "0^(k - 3)*2^k", "0", "2049").to_string(),
        "zoo"
    );
    assert!(
        sum_in(&ctx, "0^(k - 3)*2^k", "0", "oo")
            .to_string()
            .starts_with("Sum(")
    );
    assert_eq!(sum_in(&ctx, "0^k", "0", "n").to_string(), "-0^(n + 1) + 1");
    for (body, lo, first) in [
        ("0^(k - 1)", 1, 0),
        ("0^(k - 1)*(k + 4)", 1, 0),
        ("0^((k - 2)^2)*k", 0, -1),
        ("KroneckerDelta(k, 3)*k^2", 0, -1),
    ] {
        let s = sum_in(&ctx, body, &lo.to_string(), "n");
        assert!(!s.to_string().starts_with("Sum("), "refused: {s}");
        for n in first..=6 {
            let at = [("n", n.to_string())];
            let at = [(at[0].0, at[0].1.as_str())];
            assert_eq!(
                put(&ctx, &s, &at),
                added(&ctx, body, &[], lo, n),
                "{body}, n = {n}: {s}"
            );
        }
    }
    let s = sum_in(&ctx, "0^(k - 1)*k", "n", "oo");
    assert_eq!(put(&ctx, &s, &[("n", "1")]).to_string(), "1", "{s}");
    assert_eq!(put(&ctx, &s, &[("n", "4")]).to_string(), "0", "{s}");
}

/// B-C08-08.  `Σ_{k=0}^{n} 1/(k + a) = H(n + a) − H(a − 1)` was returned
/// without a condition: `nan` at `a = −5, n = 3`, where the sum is −77/60.
/// Oracle: the terms added in exact arithmetic (−1/5 − 1/4 − 1/3 − 1/2).
#[test]
fn a_parameter_in_the_poles_of_a_sum() {
    let ctx = Context::new();
    let s = sum_in(&ctx, "1/(k + a)", "0", "n");
    assert_eq!(
        put(&ctx, &s, &[("a", "-5"), ("n", "3")]).to_string(),
        "-77/60",
        "{s}"
    );
    for (body, lo) in [
        ("1/(k + a)", "0"),
        ("1/(k + a)", "1"),
        ("1/(k - a)", "0"),
        ("1/(a - k)", "1"),
        ("1/(2*k + a)", "0"),
        ("1/(3*k - 2*a)", "1"),
        ("1/(k + a)^2", "0"),
        ("1/(k + a)^3", "-2"),
        ("a/(k + a) + k", "0"),
    ] {
        let s = sum_in(&ctx, body, lo, "n");
        assert!(s.to_string().starts_with("Piecewise("), "{body}: {s}");
        let first: i64 = lo.parse().unwrap();
        for a in ["-9", "-5", "-2", "-1", "0", "1", "4", "9"] {
            for n in first - 1..=4 {
                let want = added(&ctx, body, &[("a", a)], first, n);
                if want.as_rational().is_none() {
                    continue;
                }
                let n = n.to_string();
                let at = [("a", a), ("n", n.as_str())];
                // (`H(1/2) − H(−1/2) = 2` stays a difference: compare values.)
                let got = put(&ctx, &s, &at);
                let gap = (&got - &want).eval_f64().unwrap();
                assert!(
                    gap.abs() < 1e-13,
                    "{body} from {lo}, a = {a}, n = {n}: {got} in {s}"
                );
            }
        }
    }
}

/// The same for products: `Π_{k=0}^{n} (k + a) = Γ(n + a + 1)/Γ(a)` was `nan`
/// at `a = −5, n = 3`, where it is 120.  Oracle: (−5)(−4)(−3)(−2).
#[test]
fn a_parameter_in_the_zeros_of_a_product() {
    let ctx = Context::new();
    let k = ctx.symbol("k");
    let p = ctx.parse("k + a").unwrap();
    let p = p.product_over(&k, &ctx.int(0), &ctx.symbol("n"));
    for (a, n, want) in [
        ("-5", "3", "120"),
        ("-5", "5", "0"),
        ("2", "3", "120"),
        ("-3", "-1", "1"),
    ] {
        assert_eq!(
            put(&ctx, &p, &[("a", a), ("n", n)]).to_string(),
            want,
            "{p}"
        );
    }
}

/// A product of a fixed number of factors is a polynomial, right for every
/// value of the parameter: no condition.
#[test]
fn a_product_of_three_factors_needs_no_condition() {
    let ctx = Context::new();
    let k = ctx.symbol("k");
    let (m, a) = (ctx.symbol("m"), ctx.symbol("a"));
    let p = (&k + &a).product_over(&k, &m, &(&m + 2));
    assert!(!p.to_string().contains("Piecewise"), "{p}");
    for (mv, av, want) in [(1, -5, "-24"), (0, -1, "0"), (2, 1, "60")] {
        let v = p.subs_i64(&m, mv).subs_i64(&a, av).eval();
        assert_eq!(v.to_string(), want, "{p}");
    }
}

/// What the declared signs decide carries no condition: `a > 0` is all that
/// `Σ_{k=0}^{n} 1/(k + a)` needs, and constants that are no integers need
/// nothing.  A parameter declared negative is excluded at the integers only.
#[test]
fn a_positive_parameter_adds_no_condition() {
    let ctx = Context::new();
    ctx.symbol_with("p", &[Assumption::Positive]).unwrap();
    ctx.symbol_with("q", &[Assumption::NonNegative]).unwrap();
    ctx.symbol_with("m", &[Assumption::Negative]).unwrap();
    for (body, lo, want) in [
        ("1/(k + p)", "0", "-harmonic(p - 1) + harmonic(n + p)"),
        ("1/(k + q)", "1", "-harmonic(q) + harmonic(n + q)"),
        (
            "1/(k + sqrt(2))",
            "0",
            "-harmonic(sqrt(2) - 1) + harmonic(n + sqrt(2))",
        ),
        (
            "1/(k - sqrt(2))",
            "0",
            "-harmonic(-sqrt(2) - 1) + harmonic(n - sqrt(2))",
        ),
        ("1/(k + I)", "0", "-harmonic(-1 + I) + harmonic(n + I)"),
    ] {
        assert_eq!(sum_in(&ctx, body, lo, "n").to_string(), want, "{body}");
    }
    let s = sum_in(&ctx, "1/(k + m)", "0", "n").to_string();
    assert!(s.contains("if floor(m) != m"), "{s}");
    let s = sum_in(&ctx, "1/(2*k + a)", "0", "n").to_string();
    assert!(s.contains("if a > 0"), "{s}");
}

/// B-C01-39.  `z + 1 > z` for a `z` declared complex and `√x + 1 > √x` for a
/// real `x` were `True`; an order relation holds between real numbers only, so
/// the first fails at every `z` that is not real and the second at `x = −1`.
/// Oracle: the comparison at `z = i` and at `z = 2`, `x = −1` and `x = 4`.
#[test]
fn an_order_with_a_side_that_may_be_not_real_stays() {
    let ctx = Context::new();
    ctx.symbol_with("z", &[Assumption::Complex]).unwrap();
    ctx.symbol_with("x", &[Assumption::Real]).unwrap();
    for (a, var, holds, fails) in [
        ("z", "z", "2", "I"),
        ("z^2", "z", "2", "1 + I"),
        ("sqrt(x)", "x", "4", "-1"),
        ("log(x)", "x", "4", "-1"),
        ("x^(1/3)", "x", "8", "-8"),
        ("asin(x)", "x", "1/2", "2"),
        ("sqrt(u)", "u", "4", "-1"),
    ] {
        let small = ctx.parse(a).unwrap();
        let large = &small + 1;
        let rel = large.gt(&small);
        let var = ctx.parse(var).unwrap();
        for r in [rel.eval(), rel.simplify()] {
            assert_ne!(r, ctx.bool_true(), "{a}");
            assert_ne!(r, ctx.bool_false(), "{a}");
        }
        assert_eq!(large.is_greater_than(&small), None, "{a}");
        assert_eq!(large.compare_numeric(&small), None, "{a}");
        assert_ne!(rel.is_tautology(), Some(true), "{a}");
        assert_ne!(rel.is_contradiction(), Some(true), "{a}");
        // The order that fails for real sides fails for all.
        assert_eq!(large.is_less_than(&small), Some(false), "{a}");
        assert_eq!(large.lt(&small).simplify(), ctx.bool_false(), "{a}");
        assert_eq!(large.lt(&small).not().simplify(), ctx.bool_true(), "{a}");
        let at = |v: &str| rel.subs(&var, &ctx.parse(v).unwrap()).eval();
        assert_eq!(at(holds), ctx.bool_true(), "{a} at {holds}");
        assert_eq!(at(fails), ctx.bool_false(), "{a} at {fails}");
    }
}

/// What a user compares every day is decided as before: real symbols, symbols
/// without a declaration (taken for real, as the page of `compare_numeric`
/// shows), poles, and functions that are real for real arguments.
#[test]
fn ordinary_comparisons_are_decided_as_before() {
    let ctx = Context::new();
    ctx.symbol_with("x", &[Assumption::Real]).unwrap();
    ctx.symbol_with("p", &[Assumption::NonNegative]).unwrap();
    ctx.symbol_with("z", &[Assumption::Complex]).unwrap();
    let decided = |small: &Ex| {
        let large = small + 1;
        assert_eq!(large.gt(small).simplify(), ctx.bool_true(), "{small}");
        assert_eq!(large.is_greater_than(small), Some(true), "{small}");
        assert_eq!(small.gt(&large).simplify(), ctx.bool_false(), "{small}");
        assert_eq!(small.gt(&large).not().is_tautology(), Some(true), "{small}");
    };
    for a in [
        "x",
        "u",
        "a*u + b",
        "x^2",
        "u^2",
        "1/x",
        "1/u",
        "sin(u)",
        "tan(x)",
        "gamma(x)",
        "exp(-u^2)",
        "abs(u)",
        "floor(u)",
        "sqrt(u^2)",
        "sqrt(x^2 + 1)",
        "log(u^2 + 1)",
        "sqrt(p)",
        "log(p + 1)",
        "erf(u)",
        "atan(u)",
        "2^u",
        "harmonic(u)",
        "abs(z)",
        "re(z)",
        "besselj(1, x)",
        "max(u, 1)",
    ] {
        decided(&ctx.parse(a).unwrap());
    }
    let (u, zero) = (ctx.symbol("u"), ctx.int(0));
    decided(&Ex::piecewise(&[
        (&u, &u.gt(&zero)),
        (&zero, &ctx.bool_true()),
    ]));
}

/// B-C01-40.  `¬(exp(w) > 1)` for an imaginary `w` became `1 ≥ exp(w)`: at `w =
/// i` the first is true (`exp(i)` is not real) and the second false.  For real
/// sides, and symbols without a declaration, the turned relation stays.
/// Oracle: the values at `w = i`, `z = i`, `x = −1`.
#[test]
fn the_negation_of_an_undecided_order_is_not_turned_round() {
    let ctx = Context::new();
    ctx.symbol_with("w", &[Assumption::Imaginary]).unwrap();
    ctx.symbol_with("z", &[Assumption::Complex]).unwrap();
    ctx.symbol_with("x", &[Assumption::Real]).unwrap();
    for (a, var, at) in [
        ("exp(w)", "w", "I"),
        ("z", "z", "I"),
        ("sqrt(x)", "x", "-1"),
    ] {
        let e = ctx.parse(a).unwrap();
        let var = ctx.parse(var).unwrap();
        let value = ctx.parse(at).unwrap();
        for rel in [e.gt(&ctx.int(1)), e.ge(&ctx.int(1)), e.lt(&ctx.int(1))] {
            for n in [rel.not().simplify(), rel.not().to_nnf()] {
                assert_eq!(
                    n.subs(&var, &value).eval(),
                    ctx.bool_true(),
                    "not ({rel}): {n}"
                );
            }
            assert_eq!(rel.not().not().simplify(), rel.simplify(), "{rel}");
            // Both, or neither, at every value.
            assert_eq!(rel.or(&rel.not()).simplify(), ctx.bool_true(), "{rel}");
            assert_eq!(rel.and(&rel.not()).simplify(), ctx.bool_false(), "{rel}");
        }
        // `a > 1 ∨ a ≤ 1` is no tautology: it fails where `a` is not real.
        let either = e.gt(&ctx.int(1)).or(&e.le(&ctx.int(1)));
        assert_ne!(either.simplify(), ctx.bool_true(), "{either}");
        assert_ne!(either.is_tautology(), Some(true), "{either}");
    }
    for a in ["x", "u"] {
        let e = ctx.parse(a).unwrap();
        let one = ctx.int(1);
        assert_eq!(e.gt(&one).not().simplify(), e.le(&one), "{a}");
        assert_eq!(
            e.gt(&one).or(&e.le(&one)).simplify(),
            ctx.bool_true(),
            "{a}"
        );
    }
}

/// The negation of an order is true where a side is not real: `¬(√x > 1) ∧ x <
/// 0` was a contradiction (`√x ≤ 1` on `[0, 1]`).  The solution set keeps the
/// domain of the sides, as before.  Oracle: `√(−4) = 2i` is not greater than 1.
#[test]
fn a_negated_inequality_holds_where_a_side_is_not_real() {
    let ctx = Context::new();
    let x = ctx.symbol_with("x", &[Assumption::Real]).unwrap();
    let not = x.sqrt().gt(&ctx.int(1)).not();
    assert_eq!(not.subs(&x, &ctx.int(-4)).eval(), ctx.bool_true());
    assert_eq!(not.is_contradiction(), Some(false));
    let both = not.and(&x.lt(&ctx.int(0)));
    assert_eq!(both.satisfiable(), Some(true));
    assert_eq!(not.solve_for(&x).unwrap().to_string(), "[0, 1]");
    // `√x > 1 ∨ √x ≤ 1` fails at `x = −1`, where `√x ≠ 1` holds.
    let neither = ctx.parse("sqrt(x)").unwrap();
    let one = ctx.int(1);
    let f = neither.gt(&one).or(&neither.le(&one)).not();
    assert_eq!(f.satisfiable(), Some(true), "{f}");
    // `√(sin x) ≤ 2` fails where `sin x < 0`: its negation is no contradiction.
    let g = ctx.parse("sqrt(sin(x))").unwrap().le(&ctx.int(2)).not();
    assert_ne!(g.satisfiable(), Some(false), "{g}");
    assert_ne!(g.not().is_tautology(), Some(true), "{g}");
    assert_eq!(f.and(&neither.ne_expr(&one)).satisfiable(), Some(true));
}

/// Found by this lane's hunt, on real symbols: `(u ≥ −1 ∧ p = u ∨ u > p) ∧ (u ≥
/// −1 ∨ p > u) ∧ p ≥ u` simplified to `p ≥ u ∧ u ≥ −1` (true at `p = 1, u = −1`, where
/// the formula is false): a clause reduced to `u ≥ −1 ∧ p = u` was read as the
/// clause `u ≥ −1 ∨ p = u`.  Oracle: the formula itself at nine points.
#[test]
fn a_clause_reduced_to_a_conjunction_is_one_literal() {
    let ctx = Context::new();
    let (p, u) = (ctx.symbol("p"), ctx.symbol("u"));
    let low = u.ge(&ctx.int(-1));
    let f = low
        .and(&p.eq_expr(&u))
        .or(&u.gt(&p))
        .and(&low.or(&p.gt(&u)))
        .and(&p.ge(&u));
    // The dual: `∨` and `∧` changed places.
    let g = low
        .or(&p.eq_expr(&u))
        .and(&u.gt(&p))
        .or(&low.and(&p.gt(&u)))
        .or(&p.ge(&u));
    for h in [f, g] {
        for s in [h.simplify(), h.to_cnf(), h.to_dnf()] {
            for a in [-3, -1, 1] {
                for b in [-3, -1, 1] {
                    let at = |e: &BoolEx| e.subs_i64(&p, a).subs_i64(&u, b).eval();
                    assert_eq!(at(&s), at(&h), "p = {a}, u = {b}: {h} became {s}");
                }
            }
        }
    }
}

/// A formula in one symbol declared complex: a real value that satisfies it (or
/// not) answers; "for every value" needs the values off the line too.
#[test]
fn formulas_of_a_complex_symbol() {
    let ctx = Context::new();
    let z = ctx.symbol_with("z", &[Assumption::Complex]).unwrap();
    let n = |k: i64| ctx.int(k);
    assert_eq!(z.gt(&n(1)).satisfiable(), Some(true));
    assert_eq!(z.gt(&n(1)).is_tautology(), Some(false));
    assert_eq!(z.gt(&n(1)).and(&z.lt(&n(0))).satisfiable(), Some(false));
    assert_eq!(
        z.gt(&n(1)).not().or(&z.gt(&n(0))).is_tautology(),
        Some(true)
    );
    assert_eq!(z.lt(&n(1)).or(&z.gt(&n(0))).is_tautology(), Some(false));
    assert_eq!(z.abs().lt(&ctx.rational(5, 4)).satisfiable(), Some(true));
    assert_eq!(z.abs().lt(&ctx.rational(-5, 4)).satisfiable(), Some(false));
    assert_eq!(z.abs().ge(&ctx.rational(-5, 4)).is_tautology(), Some(true));
}

/// B-C01-37.  `together` wrote `1/(0^y + 1) + x` as one fraction over `0^y + 1`,
/// which is infinite for `re y < 0`: no value there, where the sum is `x`.
/// Oracle: at `y = −1`, `0^y` is infinite and its reciprocal 0, so the sum is
/// `x`; at `y = 2` it is `x + 1`.
#[test]
fn together_keeps_a_denominator_that_is_infinite_on_a_region_apart() {
    let ctx = Context::new();
    let y = ctx.symbol("y");
    let t = |s: &str| ctx.parse(s).unwrap().together();
    let one = t("1/(0^y + 1) + x");
    assert_eq!(one.to_string(), "x + 1/(0^y + 1)");
    assert_eq!(one.subs(&y, &ctx.int(-1)).eval().to_string(), "x");
    assert_eq!(one.subs(&y, &ctx.int(2)).eval().to_string(), "x + 1");
    for s in [
        "1/(0^y + 1) + x + 1/x",
        "(1/(0^y + 1) + x)/w",
        "1/(1/(0^y + 1) + 1/x)",
        "1/(0^y + 1) + 1/(0^y + 2) + x",
    ] {
        let whole = t(s).subs(&y, &ctx.int(-1)).eval();
        let first = ctx.parse(s).unwrap().subs(&y, &ctx.int(-1)).eval();
        assert!(
            (&whole - &first).simplify().is_zero_structural(),
            "{s}: {whole} for {first}"
        );
    }
    // `ratsimp` did the same, and multiplied `(x + 1)·0^y` out.
    let r = ctx
        .parse("(x^2 - 1)/((x - 1)*(0^y + 1)) + x")
        .unwrap()
        .ratsimp();
    assert_eq!(r.to_string(), "x + (x + 1)/(0^y + 1)");
    let r = ctx.parse("(x + 1)*0^y").unwrap().ratsimp();
    assert_eq!(r.to_string(), "0^y*(x + 1)");
    // One denominator, and denominators that are finite, combine as before.
    assert_eq!(
        t("x/(0^y + 1) + 1/(0^y + 1)").to_string(),
        "(x + 1)/(0^y + 1)"
    );
    assert_eq!(t("1/x + 1/y").to_string(), "(x + y)/(x*y)");
}
