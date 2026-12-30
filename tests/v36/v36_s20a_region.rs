//! Tests of session 20, 0.62.0, lane A2: special values and the region rule.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.61.0, release build.
//!
//! The region rule: a folded value may ignore exceptional points of the
//! parameters, never a whole region of them.  The oracle of the values at
//! points is exact arithmetic on the extended complex numbers, as mpmath 1.3
//! and SymPy 1.14 compute it: `0^(13/10) = 0` (`mpmath.power(0, 1.3)` →
//! `0.0`), `0^(-13/10) = zoo` (`mpmath.power(0, -1.3)` → `+inf`), `0^0 = 1`,
//! `0^i = nan` (`mpmath.power(0, 1j)` → `nan`), `0·zoo = nan`, `zoo − zoo =
//! nan` (`mpmath.inf - mpmath.inf` → `nan`), `0/0 = nan`.

use symplex::prelude::*;

/// `src` built.
fn p(ctx: &Context, src: &str) -> Ex {
    ctx.parse(src).unwrap_or_else(|e| panic!("{src}: {e}"))
}

/// `e` with `y` replaced by `at` and evaluated.
fn at_y(ctx: &Context, e: &Ex, at: &str) -> String {
    e.subs(&ctx.symbol("y"), &p(ctx, at)).eval().to_string()
}

/// `src` has the form `built`, and its value at each of the `points` of `y`
/// is the one given, whether `y` is replaced in the built form or in the text.
fn check(ctx: &Context, src: &str, built: &str, points: &[(&str, &str)]) {
    let e = p(ctx, src);
    assert_eq!(e.to_string(), built, "{src}");
    for (at, value) in points {
        assert_eq!(at_y(ctx, &e, at), *value, "{src} at y = {at}");
        let first = p(ctx, &src.replace('y', &format!("({at})")));
        assert_eq!(
            first.eval().to_string(),
            *value,
            "{src} with y = {at} first"
        );
    }
}

/// `0·0^y`, `0^y − 0^y` and `x/0^y − x/0^y` were `0` for every `y`, although
/// `0^y` is infinite for `re y < 0`: at `y = −13/10` the first is `0·zoo` and
/// the second `zoo − zoo`, both `nan`.  Oracle: `mpmath.power(0, -1.3)` →
/// `+inf`, `0*mpmath.inf` → `nan`, `mpmath.inf - mpmath.inf` → `nan`; SymPy
/// `S.Zero*S.Zero**Rational(-13, 10)` → `nan`.
#[test]
fn a_power_of_zero_under_a_zero_coefficient() {
    let ctx = Context::new();
    let finite = "Piecewise(0 if re(y) > 0 | y == 0, nan if True)";
    let points = [("13/10", "0"), ("-13/10", "nan"), ("0", "0"), ("I", "nan")];
    for src in [
        "0*0^y",
        "0^y - 0^y",
        "0*x*0^(2*y)",
        "3*0^y - 2*0^y - 0^y",
        "0*(0^y + 1)",
        "0*(0*0^y)",
        "2*(0*0^y)",
        "x*(0*0^y)",
        "0*0^y - 0*0^y",
        "0*0^y + 0^y - 0^y",
    ] {
        check(&ctx, src, finite, &points);
    }
    let infinite = "Piecewise(0 if 0 > re(y) | y == 0, nan if True)";
    let points = [("13/10", "nan"), ("-13/10", "0"), ("0", "0"), ("I", "nan")];
    for src in ["x/0^y - x/0^y", "0/0^y", "0/0^(3*y)"] {
        check(&ctx, src, infinite, &points);
    }
    // A finite value of the parameter first: the product keeps its reading
    // (`(0^y·0^z)` at `z = 13/10` was 0).
    let e = p(&ctx, "0^y*0^z").subs(&ctx.symbol("z"), &p(&ctx, "13/10"));
    assert_eq!(e.to_string(), finite);
}

/// Where the assumptions prove `0^e` finite its product with 0 is 0, as
/// before: `0^n` for a natural `n` is 0 or 1 (a power series at 0 has it as
/// its first term).  Oracle: `[0*0**n for n in range(5)]` is `[0]*5`.
#[test]
fn a_finite_power_of_zero_keeps_the_zero() {
    let ctx = Context::new();
    let n = ctx
        .symbol_with("n", &[Assumption::Integer, Assumption::NonNegative])
        .unwrap();
    let q = ctx.symbol_with("q", &[Assumption::Positive]).unwrap();
    for e in [&n, &q] {
        let power = ctx.zero().pow(e);
        assert_eq!((ctx.zero() * &power).to_string(), "0");
        assert_eq!((&power - &power).to_string(), "0");
    }
    // The zero polynomial stays 0 at every argument.
    assert_eq!(p(&ctx, "gegenbauer(3, 0, 0^y)").eval().to_string(), "0");
}

/// `zoo + 0^y` was `zoo` for every `y`; for `re y < 0` it is `zoo + zoo =
/// nan` (SymPy: `zoo + zoo` → `nan`).
#[test]
fn complex_infinity_plus_a_power_of_zero() {
    let ctx = Context::new();
    check(
        &ctx,
        "zoo + 0^y",
        "Piecewise(zoo if re(y) > 0 | y == 0, nan if True)",
        &[
            ("13/10", "zoo"),
            ("-13/10", "nan"),
            ("0", "zoo"),
            ("I", "nan"),
        ],
    );
}

/// `0^z` follows the real part of `z` everywhere: `0^(1 + i) = 0`,
/// `0^(−1 + i) = zoo`, `0^i = nan`.  Before, a non-real exponent gave `nan`
/// when the power was built, while the conditions of a quotient read its real
/// part: `0/0^(−1 + i)` was `nan` and `(0/0^y)` at `y = −1 + i` was 0.  Oracle:
/// `|0^z| = lim_{r→0+} r^(re z)·|r^(i im z)|` with `|r^(i im z)| = 1` (Mathematica:
/// `0^(1+I)` → `0`, `0^(-1+I)` → `ComplexInfinity`; SymPy and mpmath give
/// `nan` for every non-real exponent).
#[test]
fn a_non_real_exponent_of_zero_has_one_reading() {
    let ctx = Context::new();
    assert_eq!(p(&ctx, "0^(1 + I)").to_string(), "0");
    assert_eq!(p(&ctx, "0^(-1 + I)").to_string(), "zoo");
    assert_eq!(p(&ctx, "0^I").to_string(), "nan");
    for (src, at, value) in [
        ("0/0^y", "-1 + I", "0"),
        ("0/0^y", "1 + I", "nan"),
        ("0*0^y", "1 + I", "0"),
        ("0*0^y", "-1 + I", "nan"),
    ] {
        assert_eq!(at_y(&ctx, &p(&ctx, src), at), value, "{src} at {at}");
        let first = p(&ctx, &src.replace('y', &format!("({at})")));
        assert_eq!(first.eval().to_string(), value, "{src} with {at} first");
    }
}

/// A product with a power `0^y` is not multiplied out: `expand((x + 1)/0^y)`
/// was `x·0^(−y) + 0^(−y)`, at `y = 13/10` `zoo·x + zoo = nan` where the
/// product is `zoo·(x + 1) = zoo` (SymPy: `zoo*(x + 1)` → `zoo*(x + 1)`,
/// `zoo + zoo` → `nan`).
#[test]
fn a_power_of_zero_is_not_multiplied_out() {
    let ctx = Context::new();
    let two = p(&ctx, "2");
    for (src, at, value) in [
        ("(x + 1)/0^y", "13/10", "zoo"),
        ("(x + 1)/0^y", "-13/10", "0"),
        ("(x + 1)*0^y", "-13/10", "zoo"),
        ("(0^y + 1)^2", "-13/10", "zoo"),
        ("(0^y + 1)^2", "13/10", "1"),
    ] {
        let e = p(&ctx, src).expand().subs(&ctx.symbol("x"), &two);
        assert_eq!(
            at_y(&ctx, &e, at),
            value,
            "expand({src}) at x = 2, y = {at}"
        );
    }
    // (without such a power as before)
    assert_eq!(p(&ctx, "(x + 1)/y").expand().to_string(), "x/y + 1/y");
}

/// One sum with `0^y` in it is still multiplied out (`x·(0^y + 1)` has one
/// infinite term before and after), and multiplying out leaves no condition
/// that says nothing: a state of this lane gave `x*(0^y + 1)` and
/// `sinh(floor(y))^(-2) + Piecewise(1 if abs(sinh(floor(y))) > 0, nan if True)`, and
/// `simplify(coth(floor(y))^2)` stayed `cosh²/sinh²`; 0.61.0 had the values below.
/// A condition that says something stays: `(1/H(y) + 1)·H(y)` is `zoo·0 = nan`
/// for `y < 0` (0.61.0: `H(y) + 1`).  Oracle: `mpmath.coth(3)**2 - 1 -
/// mpmath.sinh(3)**-2` → `0` (7.5e-32 at 30 digits); `mpmath.inf*0` → `nan`.
#[test]
fn expand_keeps_no_idle_condition() {
    let ctx = Context::new();
    for (src, expanded) in [
        ("x*(0^y + 1)", "x*0^y + x"),
        ("(x + 1)*(0^y + 2)", "(x + 1)*(0^y + 2)"),
        (
            "(sinh(floor(y))^2 + 1)/sinh(floor(y))^2",
            "sinh(floor(y))^(-2) + 1",
        ),
        (
            "(1/Heaviside(y) + 1)*Heaviside(y)",
            "H(y) + Piecewise(1 if y >= 0, nan if True)",
        ),
    ] {
        assert_eq!(p(&ctx, src).expand().to_string(), expanded, "{src}");
    }
    assert_eq!(
        p(&ctx, "coth(floor(y))^2").simplify().to_string(),
        "sinh(floor(y))^(-2) + 1"
    );
}

/// The derivative of a value that holds on a region only has no value
/// elsewhere either: the derivative of `nan` was 0, so `diff(x·0/0^y, x)` and
/// `diff(0/0^x, x)` were 0 everywhere.  At `x = 13/10` the function `0/0^x =
/// 0/0` has no value, hence no derivative.
#[test]
fn a_derivative_keeps_the_region_of_its_function() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let d = p(&ctx, "0/0^x").diff(&x);
    let value = |at: &str| d.subs(&x, &p(&ctx, at)).eval().to_string();
    assert_eq!(value("13/10"), "nan");
    assert_eq!(value("-13/10"), "0");
}

/// An antiderivative of `H(x)^y` (`0^y` for `x < 0`, 1 for `x > 0`) needs no
/// condition on `y` for `x > 0`: the constant that joins its two pieces is
/// `0·0^y` at `x = 0`, which is 0 wherever the left piece has a value.
/// Oracle: the derivatives of `x·0^y` and `x`.
#[test]
fn a_constant_of_integration_carries_no_condition() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    assert_eq!(
        p(&ctx, "Heaviside(x)^y").integrate(&x).to_string(),
        "Piecewise(x*0^y if 0 > x, x if True)"
    );
}

/// `∫ ln⌊x⌋ dx` is `x·ln⌊x⌋`: the derivative of the step is 0, and the
/// condition `⌊x⌋ ≠ 0` of the quotient `0/⌊x⌋` met on the way is that of the
/// integrand itself.  0.59 to 0.61 returned it with two more terms
/// (`−x·Piecewise((0, |⌊x⌋| > 0), (nan, True)) + …`).  Oracle: the derivative at
/// `x = 5/2` is `ln 2`.
#[test]
fn an_antiderivative_of_a_function_of_a_step() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let f = p(&ctx, "ln(floor(x))").integrate(&x);
    assert_eq!(f.to_string(), "x*ln(floor(x))");
    let at = f.diff(&x).subs(&x, &p(&ctx, "5/2")).eval().to_string();
    assert_eq!(at, "ln(2)");
}

/// `y·0^x` tends to 0 for `x → ∞` at every `y`, also at `y = 0`, where the
/// product is `0·0^x` (0 for every `x > 0`).
#[test]
fn a_limit_along_the_real_line_decides_the_real_part() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let e = p(&ctx, "y*0^x");
    assert_eq!(e.limit(&x, &ctx.infinity()).to_string(), "0");
}

/// A step function divided by itself was 1: `H(y)/H(y)` for every `y`, and
/// `⌊y⌋²/⌊y⌋` was `⌊y⌋`, `max(y, 0)·x/max(y, 0)` was `x`.  At `y = −13/10` (for
/// `⌊y⌋` at `y = 1/2`) the step is 0 and the quotient `0/0 = nan` (SymPy:
/// `Heaviside(S(-13)/10)` → `0`, `floor(S(1)/2)` → `0`, `S.Zero/S.Zero` → `nan`).
#[test]
fn a_step_divided_by_itself() {
    let ctx = Context::new();
    check(
        &ctx,
        "Heaviside(y)/Heaviside(y)",
        "Piecewise(1 if y >= 0, nan if True)",
        &[("13/10", "1"), ("-13/10", "nan"), ("0", "1")],
    );
    check(
        &ctx,
        "floor(y)^2/floor(y)",
        "floor(y)*Piecewise(1 if abs(floor(y)) > 0, nan if True)",
        &[("13/10", "1"), ("1/2", "nan"), ("-13/10", "-2")],
    );
    check(
        &ctx,
        "KroneckerDelta(y, 1)/KroneckerDelta(y, 1)",
        "Piecewise(1 if y == 1, nan if True)",
        &[("13/10", "nan"), ("1", "1")],
    );
    let e = p(&ctx, "Max(y, 0)*x/Max(y, 0)");
    assert_eq!(at_y(&ctx, &e, "13/10"), "x");
    assert_eq!(at_y(&ctx, &e, "-13/10"), "nan");
    // Two such factors are one, and a function without a zero cancels.
    let two = p(
        &ctx,
        "(Heaviside(y)/Heaviside(y))*(Heaviside(y)/Heaviside(y))",
    );
    assert_eq!(two.to_string(), "Piecewise(1 if y >= 0, nan if True)");
    for (src, built) in [
        ("exp(floor(y))/exp(floor(y))", "1"),
        ("(Heaviside(y) + 1)/(Heaviside(y) + 1)", "1"),
        ("(x + Heaviside(y))/(x + Heaviside(y))", "1"),
        ("abs(y)/abs(y)", "1"),
        ("Max(y, 1)/Max(y, 1)", "1"),
        (
            "sin(x + KroneckerDelta(y, 1))/sin(x + KroneckerDelta(y, 1))",
            "1",
        ),
    ] {
        assert_eq!(p(&ctx, src).to_string(), built, "{src}");
    }
}

/// Equal terms over a step cancelled to 0: `1/H(y) − 1/H(y)` is `zoo − zoo =
/// nan` for `y < 0` (SymPy: `zoo - zoo` → `nan`).
#[test]
fn equal_terms_over_a_step() {
    let ctx = Context::new();
    check(
        &ctx,
        "1/Heaviside(y) - 1/Heaviside(y)",
        "Piecewise(0 if y >= 0, nan if True)",
        &[("13/10", "0"), ("-13/10", "nan"), ("0", "0")],
    );
    let e = p(&ctx, "x/floor(y) + 2 - x/floor(y)");
    assert_eq!(at_y(&ctx, &e, "13/10"), "2");
    assert_eq!(at_y(&ctx, &e, "1/2"), "nan");
    // (a step that is no denominator is finite)
    assert_eq!(p(&ctx, "x*floor(y) - x*floor(y)").to_string(), "0");
}

/// A sum of steps that is 0 on a region was taken for a nonzero
/// denominator: `0/(H(y) − 1)` was 0, although `H(y) − 1 = 0` for every `y >
/// 0`; so were `0/(⌊y⌋ + 1)` (0/0 on `[−1, 0)`) and `0/H(y)^x`, and `zoo·(⌊y⌋ + 1)`
/// was `zoo`.  Oracle: the value of the step at the point, then `0/0 = nan`.
#[test]
fn a_sum_of_steps_that_cancels() {
    let ctx = Context::new();
    check(
        &ctx,
        "0/(Heaviside(y) - 1)",
        "Piecewise(0 if abs(H(y) - 1) > 0, nan if True)",
        &[("13/10", "nan"), ("-13/10", "0"), ("0", "0")],
    );
    check(
        &ctx,
        "0/(floor(y) + 1)",
        "Piecewise(0 if abs(floor(y) + 1) > 0, nan if True)",
        &[("-1/2", "nan"), ("13/10", "0"), ("-13/10", "0")],
    );
    check(
        &ctx,
        "zoo*(floor(y) + 1)",
        "Piecewise(zoo if abs(floor(y) + 1) > 0, nan if True)",
        &[("-1/2", "nan"), ("13/10", "zoo")],
    );
    check(
        &ctx,
        "0/(floor(y) - 7)",
        "Piecewise(0 if abs(floor(y) - 7) > 0, nan if True)",
        &[("15/2", "nan"), ("13/10", "0")],
    );
    for (src, at) in [
        ("0/(floor(y)^2 - 9)", "7/2"),
        ("0/(2^floor(y) - 8)", "7/2"),
        ("0/(pi*floor(y) + 5*pi)", "-9/2"),
    ] {
        let e = p(&ctx, src);
        assert_eq!(at_y(&ctx, &e, at), "nan", "{src} at y = {at}");
        assert_eq!(at_y(&ctx, &e, "13/10"), "0", "{src}");
    }
    let power = p(&ctx, "0/Heaviside(y)^x").subs(&ctx.symbol("x"), &p(&ctx, "2"));
    assert_eq!(at_y(&ctx, &power, "-13/10"), "nan");
    assert_eq!(at_y(&ctx, &power, "13/10"), "0");
    let r = ctx.symbol_with("r", &[Assumption::Real]).unwrap();
    let real = ctx.zero() / (r.abs() - &r);
    assert_eq!(real.subs(&r, &p(&ctx, "2")).eval().to_string(), "nan");
    assert_eq!(real.subs(&r, &p(&ctx, "-2")).eval().to_string(), "0");
    // Sums that are 0 at exceptional points only keep the generic 0.
    for src in [
        "0/(Heaviside(y) + 1)",
        "0/(Heaviside(y) + x)",
        "0/(floor(y) + 1/2)",
        "0/(floor(y) + y)",
        "0/(abs(y) + 1)",
        "0/(y - 1)",
    ] {
        assert_eq!(p(&ctx, src).to_string(), "0", "{src}");
    }
}

/// The derivatives, antiderivatives and limits of plain `min`, `max`, `H`,
/// `|·|` and `⌊·⌋` carry no condition: where the step is 0 the function has the
/// value the formula gives.  (An earlier try of the rule put case
/// distinctions into 280 such results.)  Values as in 0.61.
#[test]
fn calculus_with_steps_stays_readable() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let zero = ctx.zero();
    for (src, derivative) in [
        (
            "coth(Heaviside(x))",
            "-sinh(H(x))^(-2)*cosh(H(x))^2*DiracDelta(x) + DiracDelta(x)",
        ),
        ("Si(floor(x)/x)", "-sin(floor(x)/x)/x"),
        ("Ci(2*x/floor(x))", "cos(2*x/floor(x))/x"),
        ("abs(x)", "sign(x)"),
    ] {
        assert_eq!(p(&ctx, src).diff(&x).to_string(), derivative, "diff({src})");
    }
    assert!(!p(&ctx, "Max(x, 0)^2").diff(&x).to_string().contains("nan"));
    let limit = p(&ctx, "x/sinh(floor(y))").limit(&x, &ctx.infinity());
    assert_eq!(
        limit.to_string(),
        "Piecewise(sign(1/sinh(floor(y)))*oo if sinh(floor(y)) != 0)"
    );
    assert_eq!(
        p(&ctx, "sin(Max(y, 0)*x)/x").limit(&x, &zero).to_string(),
        "max(y, 0)"
    );
    let f = p(&ctx, "x*asinh(KroneckerDelta(x + 1, 0))").integrate(&x);
    assert_eq!(f.to_string(), "1/2*x^2*asinh(KroneckerDelta(0, x + 1))");
}

/// `ln((x + 3)/⌈y⌉)` has no value where `⌈y⌉ = 0`; its derivative was `1/(x + 3)`
/// there too.  At `y = −1/2`: `ln(zoo) = zoo`.
#[test]
fn a_derivative_claims_nothing_where_its_function_has_no_value() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let d = p(&ctx, "ln((x + 3)/ceiling(y))").diff(&x);
    assert_eq!(at_y(&ctx, &d, "-1/2"), "nan");
    assert_eq!(at_y(&ctx, &d, "13/10"), "1/(x + 3)");
}

/// `limit(1/(x + |r| − r), x, 0)` for a real `r` was `1/(|r| − r)`, which claims
/// nothing for `r ≥ 0` only because it is `1/0`, and `limit(sin(x)/(x + |r| − r),
/// x, 0)` was 0 for every `r ≠ 0`: at `r = 2` it is `sin(x)/x → 1` (SymPy:
/// `limit(sin(x)/(x + Abs(2) - 2), x, 0)` → `1`).
#[test]
fn a_limit_reads_a_modulus_as_a_step() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let r = ctx.symbol_with("r", &[Assumption::Real]).unwrap();
    let d = &x + r.abs() - &r;
    if let Ok(limit) = (x.sin() / &d).try_limit(&x, &ctx.zero()) {
        let at = limit.subs(&r, &p(&ctx, "2")).eval().to_string();
        assert_ne!(at, "0", "{limit}");
    }
    let limit = (ctx.one() / &d).limit(&x, &ctx.zero());
    assert_eq!(
        limit.to_string(),
        "Piecewise(1/(-r + abs(r)) if -r + abs(r) != 0)"
    );
}

/// Limits and derivatives at the edge of the rule.  `limit(y*im(y)^(pi*x), x, 0)`
/// was `y` also for `y = 0`, where `0·0^(πx)` is `0·zoo` for every `x < 0`; the
/// value is excluded there, as `limit(y^x, x, 0)` always was `Piecewise(1 if y !=
/// 0)`.  `limit(I_(x,x)(3/2, 1)/floor(x) - x, x, 0)` was `0`, but the function is
/// `0/0` for `0 < x < 1`: refused.  The derivative of a regularized
/// beta function with `b = 0` in `H(x)` was `nan` for `x < 0`; it is constant
/// there.  Oracle: `mpmath.betainc(1.5, 1, .3, .3, regularized=True)` → `0.0`,
/// `mpmath.floor(.3)` → `0.0`; `mpmath.betainc(.5, 0, mpmath.phi, 0,
/// regularized=True)` → `0.0`.
#[test]
fn limits_and_derivatives_at_the_edge_of_the_rule() {
    let ctx = Context::new();
    let (x, zero) = (ctx.symbol("x"), ctx.zero());
    let limit = |src: &str| p(&ctx, src).try_limit(&x, &zero).map(|l| l.to_string());
    assert_eq!(limit("y^x").unwrap(), "Piecewise(1 if y != 0)");
    assert_eq!(limit("y*im(y)^(pi*x)").unwrap(), "Piecewise(y if y != 0)");
    assert!(limit("betainc_regularized(3/2, 1, x, x)/floor(x) - x").is_err());
    // (the step is 1 or 5 on both sides of 0)
    for src in [
        "betainc_regularized(3/2, 1, x, x)/floor(x + 3/2) - x",
        "x/(floor(x) + 5)",
    ] {
        assert_eq!(limit(src).unwrap(), "0", "{src}");
    }
    let beta = p(
        &ctx,
        "betainc_regularized(1/2, 0, GoldenRatio, Heaviside(x))",
    );
    assert_eq!(beta.diff(&x).to_string(), "0");
}
