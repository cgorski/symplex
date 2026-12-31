//! Tests of block 22 (0.64.0), lane INTEG: antiderivatives with nested powers hold on both sides of 0.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.63.0, release build.

use std::time::Duration;

use crate::perf_assert::assert_fast;
use symplex::num::Complex64;
use symplex::prelude::*;

fn at(ctx: &Context, e: &Ex, p: (i64, i64)) -> Complex64 {
    e.subs(&ctx.symbol("x"), &ctx.rational(p.0, p.1))
        .eval_complex64()
        .unwrap_or_else(|err| panic!("{e} at {p:?}: {err}"))
}

fn close(a: Complex64, b: Complex64) -> bool {
    (a - b).norm() <= 1e-9 * b.norm().max(1.0)
}

/// Points of both signs, away from 0, 1 and −1.
const POINTS: [(i64, i64); 8] = [
    (-7, 3),
    (-3, 2),
    (-1, 2),
    (-1, 9),
    (1, 9),
    (1, 2),
    (3, 2),
    (7, 3),
];

/// `∫ f dx` evaluated, with `F′ = f` at every one of [`POINTS`].
fn integrated(ctx: &Context, src: &str) -> Ex {
    let x = ctx.symbol("x");
    let f = ctx.parse(src).unwrap();
    let big_f = f.integrate(&x);
    assert!(!big_f.has_unevaluated(), "{src}: {big_f}");
    let d = big_f.diff(&x);
    for p in POINTS {
        let (want, got) = (at(ctx, &f, p), at(ctx, &d, p));
        assert!(
            close(got, want),
            "{src} at {p:?}: F' = {got}, f = {want}, F = {big_f}"
        );
    }
    big_f
}

/// `∫ √(x³) dx` was `2/5*x^(5/2)`, whose derivative at x = −2 is −2.828i for
/// an integrand of +2.828i; `∫ (x³)^(1/3) dx` was `x²/2` (derivative −2 at −2,
/// integrand 1 + 1.732i).  Oracle: mpmath 1.3, principal powers, 40 digits:
/// `sqrt(mpf(-8)) = 2.82842712474619j`, `mpf(-8)**(mpf(1)/3) = 1 + 1.73205080756888j`.
#[test]
fn a_root_of_a_power_keeps_its_phase() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    for (src, form, want) in [
        (
            "sqrt(x^3)",
            "2/5*x*sqrt(x^3)",
            Complex64::new(0.0, 2.828_427_124_746_19),
        ),
        (
            "(x^3)^(1/3)",
            "1/2*x*cbrt(x^3)",
            Complex64::new(1.0, 1.732_050_807_568_877),
        ),
    ] {
        let big_f = integrated(&ctx, src);
        assert_eq!(big_f.to_string(), form);
        let d = at(&ctx, &big_f.diff(&x), (-2, 1));
        assert!(close(d, want), "{src}: {d}");
    }
}

/// `(x/2·√(x²) + x²)/√x` gave `3/5*x^(5/2)`, at x = −2 three times too large
/// (the substitution `s = √x` took `(s⁴)^{1/2}` for `s²`).  Oracle: mpmath, the
/// integrand at −2 is `(−2 + 4)/(1.41421356i) = −1.4142135623731i`.
#[test]
fn a_split_power_under_a_substitution() {
    let ctx = Context::new();
    let big_f = integrated(&ctx, "(x/2*sqrt(x^2) + x^2)/sqrt(x)");
    let d = at(&ctx, &big_f.diff(&ctx.symbol("x")), (-2, 1));
    assert!(
        close(d, Complex64::new(0.0, -std::f64::consts::SQRT_2)),
        "{d}"
    );
}

/// Wrong for x < 0 before (`1/√(x³)`: `-2/sqrt(x)`; `(x²)^(1/3)·ln x`:
/// `3/5*x^(5/3)*ln(x) − …`; `1/(1 + √(x³))`; `√(x√x)`) or not answered
/// (`√(x⁵)`, `√((x − 1)³)`, `√(x³)·e^(−x)`).  Oracle: `F′ = f` in principal
/// powers at eight points (the same set in mpmath at 60 digits, lane notes).
#[test]
fn the_class_holds_for_both_signs() {
    let ctx = Context::new();
    for src in [
        "1/sqrt(x^3)",
        "x*sqrt(x^3)",
        "sqrt(x^5)",
        "(x^5)^(1/3)",
        "(x^2)^(1/3)*ln(x)",
        "x^(1/3)*(x^2)^(1/3)",
        "sqrt(x)*sqrt(1/x)",
        "sqrt((x-1)^3)",
        "x*sqrt((3*x+1)^3)",
        "sqrt(x^3)*exp(-x)",
        "sqrt(x^3)/(1+x^2)",
        "1/(1+sqrt(x^3))",
        "(1+sqrt(x^3))^2",
        "sqrt(x*sqrt(x))",
        "sqrt(x^3)+sqrt(x)+1/x",
    ] {
        integrated(&ctx, src);
    }
}

/// With a parameter: `√(c·x³)` was not answered, `√(c²·x³)` (c > 0) was
/// `2/5*c*x^(5/2)`, wrong for x < 0.  Oracle: `F′ = f` at c = ±7/3 and eight x.
#[test]
fn a_parameter_under_the_root() {
    for (assumption, values) in [
        (Assumption::Positive, &[(7, 3)][..]),
        (Assumption::Real, &[(7, 3), (-7, 3)][..]),
    ] {
        let ctx = Context::new();
        let x = ctx.symbol("x");
        let c = ctx.symbol_with("c", &[assumption]).unwrap();
        for src in ["sqrt(c*x^3)", "sqrt(c^2*x^3)", "x/sqrt(c*x^5)"] {
            let f = ctx.parse(src).unwrap();
            let big_f = f.integrate(&x);
            assert!(!big_f.has_unevaluated(), "{src}: {big_f}");
            let d = big_f.diff(&x);
            for &(p, q) in values {
                let v = ctx.rational(p, q);
                for pt in POINTS {
                    let (want, got) =
                        (at(&ctx, &f.subs(&c, &v), pt), at(&ctx, &d.subs(&c, &v), pt));
                    assert!(
                        close(got, want),
                        "{src}, c = {p}/{q}, x = {pt:?}: {got}, {want}"
                    );
                }
            }
        }
    }
}

/// `∫ √(x⁴ + x²) dx` was `(x⁴ + x²)^(3/2)/(3x³)`, which steps by 2/3 at x = 0
/// where the integrand `|x|·√(x² + 1)` is continuous: `F(1) − F(−1)` = 1.8856
/// for 1.2190.  Oracle (exact): `2·∫₀¹ x·√(x² + 1) dx = 2/3·(2√2 − 1)`.
#[test]
fn continuous_through_the_zero_of_the_radicand() {
    let ctx = Context::new();
    for src in ["sqrt(x^4+x^2)", "sqrt(x^2*(1+x^2))"] {
        let big_f = integrated(&ctx, src);
        let step = at(&ctx, &big_f, (1, 1)) - at(&ctx, &big_f, (-1, 1));
        let want = 2.0 / 3.0 * (2.0 * 2f64.sqrt() - 1.0);
        assert!(close(step, Complex64::new(want, 0.0)), "{src}: {step}");
    }
}

/// `∫ asin(√x)/x² dx` had a `sign(√x)` and `∫ √(ln(3x³)) dx` the constant
/// `3^(−1/3)` of x > 0: at x = −7/3 the derivatives were 0.0768 + 0.1454i for
/// 0.2222i, and 3.2236 + 0.9619i for 2.0554 + 0.7642i (mpmath, 60 digits).
#[test]
fn substitutions_that_are_not_real_for_negative_x() {
    let ctx = Context::new();
    for src in [
        "asin(sqrt(x))/x^2",
        "asinh(sqrt(x))/x^3",
        "sqrt(ln(3*x^3))",
        "erf(ln(2*x^(3/2)))",
    ] {
        integrated(&ctx, src);
    }
}

/// Definite integrals over negative x were refused since 0.63 (before: the
/// conjugate) or wrong.  Oracle (exact): `∫₋₁⁰ √(x³) dx = 2i/5`, `∫₋₁¹ = 2/5 +
/// 2i/5`, `∫₋₁¹ (x³)^(1/3) dx = 3/4 + (√3/4)·i`.
#[test]
fn definite_integrals_over_negative_x() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    for (src, lo, hi, re, im) in [
        ("sqrt(x^3)", -1, 0, 0.0, 0.4),
        ("sqrt(x^3)", -1, 1, 0.4, 0.4),
        ("(x^3)^(1/3)", -1, 1, 0.75, 0.433_012_701_892_219_3),
    ] {
        let v = ctx
            .parse(src)
            .unwrap()
            .try_integrate_definite(&x, &ctx.int(lo), &ctx.int(hi))
            .unwrap_or_else(|e| panic!("{src}: {e}"))
            .eval_complex64()
            .unwrap();
        assert!(
            close(v, Complex64::new(re, im)),
            "{src} on [{lo}, {hi}]: {v}"
        );
    }
}

/// `y′ = (y/x + x·√(x²))/2 + x²` was solved by `√x·(C1 + 3/5·x^(5/2))`, with a
/// residual of 2.25 at x = −3/2.  Oracle: the solution put back at x = −3/2,
/// 3/2 (every power principal).
#[test]
fn the_linear_ode_for_negative_x() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let y = ctx.symbol("y");
    let rhs = ctx.parse("(y/x + x*sqrt(x^2))/2 + x^2").unwrap();
    let sol = (&y.formal_diff(&x) - &rhs).solve_ode(&y, &x);
    let c1 = ctx.symbol("C1");
    let y_of_x = sol.subs(&c1, &ctx.rational(2, 7));
    let residual = &y_of_x.diff(&x) - &rhs.subs(&y, &y_of_x);
    for p in [(-3, 2), (3, 2)] {
        let r = at(&ctx, &residual, p);
        assert!(r.norm() < 1e-9, "residual {r} at {p:?}, y = {y_of_x}");
    }
}

/// An answer with a parameter must not step at the zero `x = −c` of the
/// radicand, where the integrand is 0 and continuous (found by the
/// independent tester on a state of this repair; 0.63.0 gave no answer).
/// Oracle: `F(−c + ε) − F(−c − ε)` is of the order of `ε`.
#[test]
fn no_step_at_a_zero_that_depends_on_a_parameter() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let c = ctx.symbol_with("c", &[Assumption::Positive]).unwrap();
    for src in [
        "ln(x)*sqrt((x+c)^2)",
        "sqrt((x+c)^5)/sqrt(x)",
        "ln(x^2)*(8*(x+c)^3)^(1/3)",
        "sqrt((x+c)^3)",
    ] {
        let big_f = ctx.parse(src).unwrap().integrate(&x);
        if big_f.has_unevaluated() {
            continue;
        }
        let big_f = big_f.subs(&c, &ctx.rational(3, 4));
        let left = at(&ctx, &big_f, (-7_500_001, 10_000_000));
        let right = at(&ctx, &big_f, (-7_499_999, 10_000_000));
        assert!((left - right).norm() < 1e-4, "{src}: {left}, {right}");
    }
}

/// `sqrt((c*x+1)^2)/x` with an undeclared `c` was `sqrt((c*x+1)^2)*(ln(c*x)/(c*x+1)
/// + 1)` for a day (0.63 refused it), with a step of `2*pi*I` at `x = -1/c`,
/// where the integrand is real and continuous: the `ln(-1)` was not subtracted.
/// Oracle: `F` on both sides of the zero of the radicand, and `F′ = f` at 1/2 and
/// -7/2 (the integrand itself), for `c` = 5/4 and -3/7.
#[test]
fn no_step_from_the_logarithm_of_an_undeclared_parameter() {
    let ctx = Context::new();
    let (x, c) = (ctx.symbol("x"), ctx.symbol("c"));
    let near = ctx.rational(1, 10_000_000);
    for (src, k) in [
        ("sqrt((c*x+1)^2)/x", 1),
        ("sqrt((c*x+1)^2)/x^2", 1),
        ("sqrt((c*x+1)^2)*ln(x)", 1),
        ("sqrt((c*x+1)^2)*(x+1)/x", 1),
        ("sqrt((c*x+1)^2)/(x*(x+3))", 1),
        ("sqrt((c*x+2)^2)/x", 2),
        ("((c*x+1)^2)^(3/2)/x", 1),
        ("((c*x+1)^3)^(1/3)/x", 1),
        ("((c*x+1)^3)^(1/3)*ln(x)", 1),
        ("((c*x+1)^4)^(1/4)/x", 1),
        ("((c*x+1)^5)^(1/5)/x", 1),
        ("sqrt((c*x-1)^2)/x", -1),
    ] {
        let f = ctx.parse(src).unwrap();
        let big_f = f.integrate(&x);
        assert!(!big_f.has_unevaluated(), "{src}: {big_f}");
        for c_value in [ctx.rational(5, 4), ctx.rational(-3, 7)] {
            let (f, big_f) = (f.subs(&c, &c_value), big_f.subs(&c, &c_value));
            let zero = -ctx.int(k) / &c_value;
            let value = |x_value: Ex| big_f.subs(&x, &x_value).eval_complex64().unwrap();
            let (left, right) = (value(&zero - &near), value(&zero + &near));
            assert!((left - right).norm() < 1e-4, "{src}: {left}, {right}");
            let d = big_f.diff(&x);
            for p in [(1, 2), (-7, 2)] {
                let (got, want) = (at(&ctx, &d, p), at(&ctx, &f, p));
                assert!(close(got, want), "{src} at {p:?}: {got}, {want}");
            }
        }
    }
}

/// B-C07-34: `((a + b + g + h)³·x + (a + b)⁴)^(−16)` took 20 s (the
/// denominator was multiplied out).  Oracle (exact): the power rule,
/// `−(p·x + q)^(−15)/(15·p)`, by `F′ = f` at a = 1/2, b = 1/3, g = 1/5, h = 1/7.
#[test]
fn power_rule_with_compound_coefficients() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let values = [("a", 2), ("b", 3), ("g", 5), ("h", 7)].map(|(name, q)| {
        let s = ctx.symbol_with(name, &[Assumption::Positive]).unwrap();
        (s, ctx.rational(1, q))
    });
    let f = ctx
        .parse("((a + b + g + h)^3*x + (a + b)^4)^(-16)")
        .unwrap();
    let big_f = assert_fast!(Duration::from_secs(10), f.integrate(&x));
    let with_values = |e: &Ex| values.iter().fold(e.clone(), |e, (s, v)| e.subs(s, v));
    let (d, f) = (with_values(&big_f.diff(&x)), with_values(&f));
    for p in [(1, 2), (3, 2)] {
        let (want, got) = (at(&ctx, &f, p), at(&ctx, &d, p));
        assert!((got - want).norm() <= 1e-9 * want.norm(), "{got}, {want}");
    }
}

/// `∫ dx/√(x² − 9)` was `ln|x + √(x² − 9)|`, whose derivative at x = 1/2 is 0 for
/// an integrand of −0.338i; `∫ dx/(x·ln x)` was `ln|ln x|` (at −1/2: −0.133 for
/// −0.133 − 0.602i).  `ln|u|` is left where `u` is real for every real `x` under
/// the declarations.  Oracle: `F′ = f` at points of both signs (mpmath 1.3:
/// `1/sqrt(mpf(1)/4 - 9) = -0.338061701891407j`).
#[test]
fn the_logarithm_of_a_modulus_only_for_a_real_argument() {
    let ctx = Context::new();
    for (src, form) in [
        ("1/sqrt(x^2-9)", "ln(x + sqrt(x^2 - 9))"),
        ("1/(x*ln(x))", "ln(ln(x))"),
        ("1/x", "ln(abs(x))"),
        ("1/(x-2)", "ln(abs(x - 2))"),
        ("tan(x)", "-ln(abs(cos(x)))"),
        ("1/(x^2-1)", "-1/2*ln(abs(x + 1)) + 1/2*ln(abs(x - 1))"),
    ] {
        assert_eq!(integrated(&ctx, src).to_string(), form);
    }
    integrated(&ctx, "sqrt(x^2-49)");
    // `ln|1/√x|` is `−½·ln|x|`; `ln(1/√x)` would step by iπ/3 at 0.
    let big_f = integrated(&ctx, "sqrt(x)*acoth(sqrt(x))");
    let (left, right) = (
        at(&ctx, &big_f, (-1, 1_000_000_000_000)),
        at(&ctx, &big_f, (1, 1_000_000_000_000)),
    );
    assert!((left - right).norm() < 1e-4, "{left}, {right}");
}

/// Where the integrand is real, a definite integral keeps its value and has no
/// imaginary part; where it is not (`[0, 1]`), it was refused.  Oracle: mpmath
/// 1.3, `quad(lambda x: 1/sqrt(x*x-9), [4, 5]) = 0.303246827444204`, `acosh(2)`.
#[test]
fn definite_integrals_with_a_logarithm_of_a_root() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    for (src, lo, hi, re, im) in [
        ("1/sqrt(x^2-9)", "4", "5", 0.303_246_827_444_204_2, 0.0),
        ("1/sqrt(x^2-9)", "-5", "-4", 0.303_246_827_444_204_2, 0.0),
        ("1/sqrt(x^2-1)", "1", "2", 1.316_957_896_924_816_6, 0.0),
        ("1/(x*ln(x))", "1/4", "1/2", -core::f64::consts::LN_2, 0.0),
        ("1/sqrt(x^2-9)", "0", "1", 0.0, -0.339_836_909_454_121_9),
    ] {
        let (lo, hi) = (ctx.parse(lo).unwrap(), ctx.parse(hi).unwrap());
        let v = ctx
            .parse(src)
            .unwrap()
            .try_integrate_definite(&x, &lo, &hi)
            .unwrap_or_else(|e| panic!("{src} over [{lo}, {hi}]: {e}"));
        let z = v.eval_complex64().unwrap();
        assert!(
            close(z, Complex64::new(re, im)),
            "{src} over [{lo}, {hi}]: {v} = {z}"
        );
        assert!(im != 0.0 || z.im == 0.0, "{src} over [{lo}, {hi}]: {v}");
    }
}

/// Unchanged: a positive variable, and what an ordinary user writes.
#[test]
fn ordinary_answers_keep_their_form() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    for (src, form) in [
        ("sqrt(x)", "2/3*x^(3/2)"),
        ("1/x", "ln(abs(x))"),
        ("sqrt(x^2)", "1/2*x^2*sign(x)"),
        ("sqrt(x^4)", "1/3*x^3"),
        ("1/sqrt(x^2+9)", "asinh(1/3*x)"),
        ("x*sqrt(x)", "2/5*x^(5/2)"),
    ] {
        assert_eq!(ctx.parse(src).unwrap().integrate(&x).to_string(), form);
    }
    let ctx = Context::new();
    let x = ctx.symbol_with("x", &[Assumption::Positive]).unwrap();
    let f = ctx.parse("sqrt(x^3)").unwrap();
    assert_eq!(f.integrate(&x).to_string(), "2/5*x^(5/2)");
}
