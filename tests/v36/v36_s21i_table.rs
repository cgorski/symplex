//! Tests of the repaired table of definite integrals: every factor of the
//! integrand counts, and a power of a power or of a product comes apart only
//! where that is true.  Oracle of the decimal values: mpmath 1.3.0,
//! double-exponential sums at 190 and 230 digits, split at the zeros and kinks.

use symplex::prelude::*;

/// `∫_lo^hi f dx` in closed form: its value.
fn integral(f: &str, lo: &str, hi: &str) -> f64 {
    let ctx = Context::new();
    let p = |s: &str| ctx.parse(s).unwrap();
    let v = p(f)
        .try_integrate_definite(&ctx.symbol("x"), &p(lo), &p(hi))
        .unwrap_or_else(|e| panic!("{f} on [{lo}, {hi}]: {e}"));
    v.eval_f64()
        .unwrap_or_else(|e| panic!("{f} on [{lo}, {hi}] = {v}: {e}"))
}

fn assert_integrals(rows: &[(&str, &str, &str, f64)]) {
    for &(f, lo, hi, want) in rows {
        let got = integral(f, lo, hi);
        assert!(
            (got - want).abs() <= 1e-9 * want.abs().max(1.0),
            "{f} on [{lo}, {hi}] = {got}, want {want}"
        );
    }
}

/// Is the integral refused (or right)?  For integrands without a closed form.
fn assert_never_wrong(rows: &[(&str, &str, &str, f64)]) {
    let ctx = Context::new();
    let p = |s: &str| ctx.parse(s).unwrap();
    for &(f, lo, hi, want) in rows {
        let x = ctx.symbol("x");
        if let Ok(v) = p(f).try_integrate_definite(&x, &p(lo), &p(hi)) {
            let z = v.eval_complex64().unwrap();
            assert!(
                (z.re - want).abs() <= 1e-9 * want.abs().max(1.0) && z.im.abs() <= 1e-12,
                "{f} on [{lo}, {hi}] = {v}, want {want}"
            );
        }
    }
}

/// Up to 0.62 the table kept one power of `x` of several: 10, 1,
/// 1.198140235, 4/3, π/2, 3π/8 and 128/231.
#[test]
fn powers_of_x_add_up() {
    assert_integrals(&[
        (
            "2*x*(x^2)^(1/3)*(1-x^2)^(-9/10)",
            "0",
            "1",
            9.588_998_452_884_012, // B(4/3, 1/10)
        ),
        (
            "x*sqrt(x^2)/sqrt(1-x^2)",
            "0",
            "1",
            std::f64::consts::FRAC_PI_4,
        ),
        (
            "sqrt(x)*cbrt(x^2)/sqrt(1-x^2)",
            "0",
            "1",
            0.952_353_687_414_17,
        ),
        ("x/sqrt(x*(1-x))", "0", "1", std::f64::consts::FRAC_PI_2),
        ("sqrt(x)/sqrt(x*(1-x))", "0", "1", 2.0),
        ("x^(3/2)/sqrt(x*(1-x))", "0", "1", 4.0 / 3.0),
        ("x^2*(x^2*(1-x))^(-1/4)", "0", "1", 0.639_008_125_192_315_8),
    ]);
}

/// The numeric integral falls back to the closed form where the quadrature
/// refuses; it was 10 too.
#[test]
fn the_numeric_integral_has_no_wrong_closed_form_to_fall_back_to() {
    let ctx = Context::new();
    let f = ctx.parse("2*x*(x^2)^(1/3)*(1-x^2)^(-9/10)").unwrap();
    let v = f
        .integrate_numeric(&ctx.symbol("x"), &ctx.int(0), &ctx.int(1))
        .unwrap();
    assert!((v - 9.588_998_452_884_012).abs() < 1e-8, "{v}");
}

/// Up to 0.62 the second hyperbolic reciprocal took the place of the first:
/// π²/4, π/2 and π²/4.
#[test]
fn a_second_hyperbolic_reciprocal_counts() {
    let pi = std::f64::consts::PI;
    assert_integrals(&[
        ("x/(sinh(x)*cosh(x))", "0", "oo", pi * pi / 8.0),
        ("x/(sinh(3*x)*cosh(3*x))", "0", "oo", pi * pi / 72.0),
        ("x/sinh(2*x)", "0", "oo", pi * pi / 16.0),
        ("1/cosh(3*x)", "0", "oo", pi / 6.0),
    ]);
    assert_never_wrong(&[
        ("1/(cosh(x)*cosh(2*x))", "0", "oo", 0.650_645_142_284_286_5),
        ("x/(cosh(3*x)*sinh(x))", "0", "oo", 0.502_618_742_648_069_2),
    ]);
}

/// Up to 0.62 `(x²)^(1/2)` was read as `x` on the whole line: 0,
/// 1.137937897, 0, 0 and 0.
#[test]
fn the_root_of_a_square_is_a_modulus_on_the_line() {
    let r = std::f64::consts::SQRT_2;
    assert_integrals(&[
        ("sqrt(x^2)*exp(-x^2)", "-oo", "oo", 1.0),
        (
            "(x^2)^(1/2)*exp(-x^2+x)",
            "-oo",
            "oo",
            1.592_296_536_469_326_6,
        ),
        (
            "sqrt(x^2)*cos(x)/(x^2+1)^2",
            "-oo",
            "oo",
            0.353_238_877_220_869_9,
        ),
        ("sqrt(2*x^2)*exp(-x^2)", "-oo", "oo", r),
        ("sqrt(x^2)*x*exp(-x^2)", "-oo", "oo", 0.0),
    ]);
}

/// The mean of `√(X²)` was 0 for a standard normal law (√(2/π)) and −2 for
/// the mean −2 (mpmath: 2.016981405).
#[test]
fn the_expectation_of_a_root_of_a_square() {
    use symplex::stats::Distribution;
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let g = ctx.parse("sqrt(x^2)").unwrap();
    for (mean, want) in [(0, 0.797_884_560_802_865_4), (-2, 2.016_981_405_233_659_3)] {
        let e = Distribution::normal(ctx.int(mean), ctx.int(1)).expectation(&g, &x);
        let v = e.eval_f64().unwrap();
        assert!((v - want).abs() < 1e-12, "{e}");
    }
}

/// `√(sin² x) = |sin x|`: over a period 4, not 0.  Up to 0.62 most of these
/// were refused (the quadrature contradicted the table), and with a
/// parameter in front the wrong value came back.
#[test]
fn moduli_of_sine_and_cosine_over_a_period() {
    let pi = std::f64::consts::PI;
    assert_integrals(&[
        ("sqrt(sin(x)^2)", "0", "2*pi", 4.0),
        ("sqrt(cos(x)^2)", "0", "pi", 2.0),
        ("sqrt(sin(x)^2)*sin(x)", "0", "2*pi", 0.0),
        ("sqrt(sin(x)^2)*sqrt(cos(x)^2)", "-pi", "pi", 2.0),
        ("sqrt(sin(x)^2)*cos(x)^2", "0", "2*pi", 4.0 / 3.0),
        ("(sin(3*x)^4)^(1/2)", "0", "pi", pi / 2.0),
    ]);
}

/// An odd power of `cos` is odd about π/2 whatever the power of `sin`: up to
/// 0.62 the first was 20 and the third `4c/3`.
#[test]
fn an_odd_power_of_cosine_over_half_a_period_is_zero() {
    assert_integrals(&[
        ("cos(x)*sin(x)^(-9/10)", "0", "pi", 0.0),
        ("cos(x)^3*sin(x)^(-3/4)", "0", "pi", 0.0),
        ("cos(x)*sqrt(sin(x))", "0", "pi", 0.0),
    ]);
    let ctx = Context::new();
    let p = |s: &str| ctx.parse(s).unwrap();
    let v = p("c*cos(x)*sqrt(sin(x))").integrate_definite(&p("x"), &p("0"), &p("pi"));
    assert_eq!(v, ctx.int(0));
}

/// `√(c·d·…)` of undeclared `c`, `d` is not `√c·√d·…`: at `c = d = −1` the
/// value was `−π/8`.
#[test]
fn a_root_of_a_product_of_parameters_stays_one_root() {
    let ctx = Context::new();
    let p = |s: &str| ctx.parse(s).unwrap();
    let v = p("sqrt(c*d*x*(1-x))").integrate_definite(&p("x"), &p("0"), &p("1"));
    let at = v
        .subs(&p("c"), &ctx.int(-1))
        .subs(&p("d"), &ctx.int(-1))
        .eval_f64()
        .unwrap();
    assert!((at - std::f64::consts::PI / 8.0).abs() < 1e-12, "{v}");
}

/// Up to 0.62 `Σ ((−1/2)^(2k))^(1/2)` was read as `Σ (−1/2)^k`: 2/3, 3/5,
/// −1/3, 3/4 and `1/(1 − c/2)`.
#[test]
fn a_sum_of_roots_of_even_powers() {
    let ctx = Context::new();
    let p = |s: &str| ctx.parse(s).unwrap();
    let c = ctx.symbol_with("c", &[Assumption::Real]).unwrap();
    for (f, want) in [
        ("((-1/2)^(2*k))^(1/2)", 2.0),
        ("((-2)^(2*k))^(1/2)/3^k", 3.0),
        ("sqrt((-1/2)^(2*k+2))", 1.0),
        ("((-3)^(2*k))^(-1/2)", 1.5),
        ("((-1)^(2*k))^(1/2)/2^k", 2.0),
        ("((-2)^(4*k+2))^(1/2)/8^k", 4.0),
    ] {
        let v = p(f).summation(&p("k"), &p("0"), &p("oo"));
        let got = v.eval_f64().unwrap_or(f64::NAN);
        assert!((got - want).abs() < 1e-12, "{f}: {v}");
    }
    // Refused, or right for a negative `c` as well (2/(2 − |c|)).
    let v = p("sqrt(c^(2*k))/2^k").summation(&p("k"), &p("0"), &p("oo"));
    if let Ok(v) = v.subs(&c, &p("-1/2")).eval_f64() {
        assert!((v - 4.0 / 3.0).abs() < 1e-12, "{v}");
    }
}

/// The Mellin transform flattened every nested power by force: this one was
/// the transform of `(1 − x²)/(1 + x²)²`, 0.4250544 at `s = 3/4`
/// (mpmath `quad` split at 1: 1.1227420).
#[test]
fn a_mellin_transform_keeps_the_modulus() {
    let ctx = Context::new();
    let p = |s: &str| ctx.parse(s).unwrap();
    let (x, s) = (ctx.symbol("x"), ctx.symbol("s"));
    if let Ok((t, _)) = p("sqrt((1-x^2)^2)/(1+x^2)^2").mellin_transform(&x, &s) {
        let v = t.subs(&s, &p("3/4")).eval_f64();
        assert!(v.is_err() || (v.unwrap() - 1.122_742).abs() < 1e-6, "{t}");
    }
    // On x > 0 these are powers of x: `∫₀^∞ x^(s−1)·(x²)^(1/2)·e^(−x²) dx`.
    let (t, _) = p("sqrt(x^2)*exp(-x^2)").mellin_transform(&x, &s).unwrap();
    let v = t.subs(&s, &p("1")).eval_f64().unwrap();
    assert!((v - 0.5).abs() < 1e-12, "{t}");
}

/// Right before the repair and to be kept.
#[test]
fn what_the_table_knew_it_still_knows() {
    let pi = std::f64::consts::PI;
    let r = pi.sqrt();
    assert_integrals(&[
        ("sqrt(x^2)/(x^2+1)^2", "-oo", "oo", 1.0),
        ("x*sqrt(x^2)*exp(-x^2)", "0", "oo", r / 4.0),
        ("x*cbrt(x)*sqrt(1-x)", "0", "1", 0.215_951_040_820_176_9),
        ("cbrt(sin(x)^2)*sin(x)", "0", "pi", 1.682_618_526_390_545),
        ("1/sqrt(x*(1-x))", "0", "1", pi),
        ("(x^2*(1-x))^(1/2)", "0", "1", 4.0 / 15.0),
        ("(x^4)^(1/2)*exp(-x^2)", "-oo", "oo", r / 2.0),
        ("(x^4)^(1/2)*exp(-x^2)", "0", "oo", r / 4.0),
    ]);
    let ctx = Context::new();
    let p = |s: &str| ctx.parse(s).unwrap();
    let l = p("(t^2)^(1/4)").laplace(&p("t"), &p("s"));
    assert_eq!(l, p("sqrt(pi)/(2*s^(3/2))"));
}

/// An antiderivative made for real integrands is none where the integrand is
/// complex; `ln|u|` is one of `u′/u` only for a real `u`: up to 0.62
/// `∫₀² √(x² − 1) dx` was 1.0735719 (it is that + πi/4), `∫₋₁¹` of it 0
/// (πi/2), `∫₀¹ √(x² − 4) dx` was 0.8660254i (1.9132230i), also with a
/// constant in front.  Now refused, or right.
#[test]
fn an_antiderivative_is_used_only_where_it_is_one() {
    let ctx = Context::new();
    let p = |s: &str| ctx.parse(s).unwrap();
    let c = ctx.symbol_with("c", &[Assumption::Positive]).unwrap();
    for (f, lo, hi, im) in [
        ("sqrt(x^2-1)", "0", "2", std::f64::consts::FRAC_PI_4),
        ("sqrt(x^2-1)", "-1", "1", std::f64::consts::FRAC_PI_2),
        ("c*sqrt(x^2-1)", "0", "2", std::f64::consts::FRAC_PI_4),
        ("sqrt(x^2-4)", "0", "1", 1.913_222_954_981_036),
        ("sin(x)*sqrt(cos(2*x))", "0", "pi", 1.110_720_734_539_591_6),
        // (x³)^(1/2) and (x³)^(1/3) are not x^(3/2) and x for x < 0: −2/5, 0.
        ("sqrt(x^3)", "-1", "0", 0.4),
        ("c*sqrt(x^3)", "-1", "0", 0.4),
        ("cbrt(x^3)", "-1", "1", 0.433_012_701_892_219_3),
    ] {
        if let Ok(v) = p(f).try_integrate_definite(&p("x"), &p(lo), &p(hi)) {
            let z = v.subs(&c, &ctx.int(1)).eval_complex64().unwrap();
            assert!((z.im - im).abs() < 1e-9, "{f} on [{lo}, {hi}] = {v}");
        }
    }
    // Real again through a constant: the value was 0.
    if let Ok(v) = p("I*sqrt(x^2-1)").try_integrate_definite(&p("x"), &p("0"), &p("1")) {
        let z = v.eval_complex64().unwrap();
        assert!((z.re + std::f64::consts::FRAC_PI_4).abs() < 1e-9, "{v}");
    }
    // A parameter of either sign (the antiderivative has a branch for d = 0).
    let d = ctx.symbol_with("d", &[Assumption::Real]).unwrap();
    let v = p("sqrt(d*x)").integrate_definite(&p("x"), &p("-1"), &p("1"));
    let z = v.subs(&d, &ctx.int(2)).eval_complex64().unwrap();
    let want = 2.0 * std::f64::consts::SQRT_2 / 3.0;
    assert!(
        (z.re - want).abs() < 1e-12 && (z.im - want).abs() < 1e-12,
        "{v}"
    );
    // Where the root is real the value stays.
    let v = p("sqrt(x^2-1)").integrate_definite(&p("x"), &p("1"), &p("2"));
    let want = 1.073_571_859_106_469; // √3 − ln(2 + √3)/2
    assert!((v.eval_f64().unwrap() - want).abs() < 1e-12, "{v}");
}
