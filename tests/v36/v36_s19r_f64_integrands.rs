//! Tests of session 19, block 19 (0.61.0), lane Q1-B: a numeric integral whose integrand double
//! precision does not hold (terms absorbed or cancelled, a condition or a breakpoint decided by
//! rounding) is decided by the arbitrary-precision quadrature, or refused.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is the library code of 0.60.1 unless a test says "a state of 0.61.0", release build.

use symplex::definite::{QuadOpts, QuadRule};
use symplex::prelude::*;
use symplex::stats::Distribution;

fn bound(ctx: &Context, s: &str) -> Ex {
    match s {
        "-oo" => ctx.neg_infinity(),
        "oo" => ctx.infinity(),
        s => ctx.parse(s).unwrap(),
    }
}

/// `∫ f dx` over `[lo, hi]` is `want` to a relative `10⁻⁹` by every call whose first stage is an
/// `f64` quadrature: `integrate_numeric`, `integrate_numeric_with` (to its stated error),
/// 12 digits by both rules, and `eval_f64` of the integral.
fn integral_is(f: &str, lo: &str, hi: &str, want: f64) {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let g = ctx.parse(f).unwrap();
    let (lo, hi) = (bound(&ctx, lo), bound(&ctx, hi));
    let near = |v: f64| (v - want).abs() <= 1e-9 * want.abs();
    let v = g.integrate_numeric(&x, &lo, &hi).unwrap();
    assert!(near(v), "integrate_numeric of {f}: {v:e}, not {want:e}");
    let r = g
        .integrate_numeric_with(&x, &lo, &hi, &QuadOpts::default())
        .unwrap();
    assert!(
        (r.value - want).abs() <= r.error + 1e-15 * want.abs() && r.error <= 1e-9 * want.abs(),
        "integrate_numeric_with of {f}: {r:?}, not {want:e}"
    );
    for rule in [QuadRule::TanhSinh, QuadRule::GaussLegendre] {
        let s = g
            .integrate_numeric_decimal(&x, &[&lo, &hi], 12, rule)
            .unwrap();
        let v: f64 = s.parse().unwrap();
        assert!(near(v), "12 digits of {f} by {rule:?}: {s}, not {want:e}");
    }
    let v = g.definite_integral_node(&x, &lo, &hi).eval_f64().unwrap();
    assert!(
        (v - want).abs() <= 1e-7 * want.abs(),
        "eval_f64 of {f}: {v:e}"
    );
}

/// `(x + 10²⁰)³ − 3·10²⁰·x² − 3·10⁴⁰·x − 10⁶⁰`, which is `x³`, over `[0, 1]`.  Before:
/// `−1.5·10⁴⁰` by `integrate_numeric` and with 12 digits; the `f64` sum absorbs `x` and leaves
/// the rounding of `10⁶⁰`.
///
/// Oracle: by hand, `∫₀¹ x³ dx = 1/4` (the binomial expansion is exact).
#[test]
fn an_expanded_cube_that_cancels_to_x_cubed() {
    integral_is(
        "(x + 10^20)^3 - 3*10^20*x^2 - 3*10^40*x - 10^60",
        "0",
        "1",
        0.25,
    );
}

/// `10²⁰·(ln(x + 10²⁰) − ln(10²⁰))` over `[0, 1]`.  Before: `524288`.  And `10¹²·(ln(x + 10¹²) −
/// ln(10¹²))/(1 + x²)`: `0.3476`.
///
/// Oracle: by hand, `A·ln(1 + x/A) = x − x²/(2A) + …`: `1/2` to `10⁻²⁰`, and `∫₀¹ x/(1 + x²) dx −
/// ∫₀¹ x²/(1 + x²) dx/(2·10¹²) = ln(2)/2 − (1 − π/4)/(2·10¹²)` to `10⁻²⁴`.
#[test]
fn a_difference_of_logarithms_at_a_large_offset() {
    integral_is("10^20*(ln(x + 10^20) - ln(10^20))", "0", "1", 0.5);
    integral_is(
        "10^12*(ln(x + 10^12) - ln(10^12))/(1 + x^2)",
        "0",
        "1",
        std::f64::consts::LN_2 / 2.0 - 5e-13 * (1.0 - std::f64::consts::FRAC_PI_4),
    );
}

/// `Heaviside(√(x + 10³⁰) − √(10³⁰ + 1/3))` over `[0, 1]`.  Before: `0.5`: both roots are one
/// double, the step was decided in rounding noise.
///
/// Oracle: by hand, the square root increases: the step is at `x = 1/3`, the integral `2/3`.
#[test]
fn a_step_decided_by_rounding_noise() {
    integral_is(
        "Heaviside(sqrt(x + 10^30) - sqrt(10^30 + 1/3))",
        "0",
        "1",
        2.0 / 3.0,
    );
}

/// `sign(1/(10⁸ + 1/3) − 1/(x + 10⁸))` over `[0, 1]`.  In a state of 0.61.0 `0.33333328`: the
/// breakpoint found in `f64` was `10⁻⁸` from the step (0.60.1 was right by bisection).
///
/// Oracle: by hand, the sign changes at `x = 1/3`: `2/3 − 1/3 = 1/3`.
#[test]
fn a_breakpoint_moved_by_rounding_is_not_the_place_of_the_step() {
    integral_is("sign(1/(10^8 + 1/3) - 1/(x + 10^8))", "0", "1", 1.0 / 3.0);
}

/// `(π·10¹⁷)²·(1 − cos(x/(π·10¹⁷))) + 1000·exp(−10⁶·(x − 1/2)²)` on `[1/2, 2]`.  In a state of
/// 0.61.0 `0.886`, the narrow part alone: the first term is 0 at every `f64` node.
/// `2√A·(√(x + A) − √A)`, `A = π·10¹⁷`, beside the same peak: `0.886` too.
///
/// Oracle: by hand, `A²(1 − cos(x/A)) = x²/2` and `2√A(√(x + A) − √A) = x` to `10⁻¹⁷`; the peak
/// gives `√π/2`: `21/16 + √π/2` and `15/8 + √π/2`.
#[test]
fn a_term_that_is_silently_zero_beside_a_narrow_peak() {
    // (One call each: the precise route takes seconds beside the peak in a debug build.)
    let peak = std::f64::consts::PI.sqrt() / 2.0;
    for (f, smooth) in [
        ("(pi*10^17)^2*(1 - cos(x/(pi*10^17)))", 21.0 / 16.0),
        (
            "2*sqrt(pi*10^17)*(sqrt(x + pi*10^17) - sqrt(pi*10^17))",
            15.0 / 8.0,
        ),
    ] {
        let ctx = Context::new();
        let x = ctx.symbol("x");
        let g = ctx
            .parse(&format!("{f} + 1000*exp(-10^6*(x - 1/2)^2)"))
            .unwrap();
        let v = g
            .integrate_numeric(&x, &ctx.rational(1, 2), &ctx.int(2))
            .unwrap();
        assert!((v - smooth - peak).abs() < 1e-8, "{f}: {v:e}");
    }
}

/// The density of `Triangular(A, A + 1, A + 1/3)`, `A = 10¹⁶` and `10²⁰`, standardized: `s·f(m +
/// s·z)`, `m = A + 4/9` its mean and `s = √(7/162)` its deviation (`(a² + b² + c² − ab − ac −
/// bc)/18` with `a = 0, b = 1, c = 1/3`), over its support.  Before: total mass 3 (the tester's
/// table), the two ends and the mode are one double.
///
/// Oracle: the definition (a density has total mass 1); a refusal is accepted, another number is
/// not.
#[test]
fn a_triangular_law_whose_ends_and_mode_are_one_double() {
    for exponent in [16, 20] {
        let ctx = Context::new();
        let x = ctx.symbol("x");
        let a = ctx.int(10).powi(exponent);
        let third = ctx.rational(1, 3);
        let d = Distribution::triangular(a.clone(), &a + 1, &a + &third);
        let s = ctx.rational(7, 162).sqrt();
        let mean = &a + &ctx.rational(4, 9);
        let f = &s * &d.density(&(&mean + &(&s * &x)));
        let (lo, hi) = (&ctx.rational(-4, 9) / &s, &ctx.rational(5, 9) / &s);
        if let Ok(v) = f.integrate_numeric(&x, &lo, &hi) {
            assert!((v - 1.0).abs() < 1e-7, "A = 10^{exponent}: {v:e}");
        }
        if let Ok(s) = f.integrate_numeric_decimal(&x, &[&lo, &hi], 12, QuadRule::default()) {
            let v: f64 = s.parse().unwrap();
            assert!((v - 1.0).abs() < 1e-7, "A = 10^{exponent}, 12 digits: {s}");
        }
    }
}

/// Ordinary integrands with a cancellation at an end, a factor that overflows or saturates in the
/// tail, or a kink at a place that is no double keep their values (they were right before: the bound of the
/// rounding must not lose them).
///
/// Oracle: closed forms by hand: `∫₀^∞ sech x dx = π/2`, `∫₀^∞ x/(eˣ − 1) dx = π²/6`, Frullani's
/// `∫₀^∞ e^{−x}(1 − e^{−x})/x dx = ln 2`, `∫₀^∞ (1 − tanh x) dx = ln 2`, the Fransén–Robinson
/// constant `∫₀^∞ dx/Γ(x)` = 2.8077702420285193652… (OEIS A058655), `∫₀¹ |x − 1/3| dx = 5/18`, `∫₀¹ x^(−1/2) dx = 2`.
#[test]
fn ordinary_integrands_keep_their_values() {
    let pi = std::f64::consts::PI;
    integral_is("1/cosh(x)", "0", "oo", pi / 2.0);
    integral_is("x/(exp(x) - 1)", "0", "oo", pi * pi / 6.0);
    integral_is("exp(-x)*(1 - exp(-x))/x", "0", "oo", std::f64::consts::LN_2);
    integral_is("1 - tanh(x)", "0", "oo", std::f64::consts::LN_2);
    integral_is("1/gamma(x)", "0", "oo", 2.807_770_242_028_519_4);
    integral_is("abs(x - 1/3)", "0", "1", 5.0 / 18.0);
    // (By `integrate_numeric` and tanh-sinh: Gauss–Legendre refuses an endpoint singularity, as
    // before.)
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let f = ctx.parse("x^(-1/2)").unwrap();
    let (lo, hi) = (ctx.int(0), ctx.int(1));
    let v = f.integrate_numeric(&x, &lo, &hi).unwrap();
    assert!((v - 2.0).abs() < 2e-10, "{v:e}");
    let s = f.integrate_numeric_decimal(&x, &[&lo, &hi], 12, QuadRule::TanhSinh);
    assert_eq!(s.unwrap(), "2");
}

/// `Piecewise(√(x − 1/3) if e^{x/10⁹} > e^{1/(3·10⁹)}, x)` on `[−1, 2]`.  In a state of 0.61.0
/// `0.98999388`: the breakpoint was moved to where the root has no value.  And `sin(10²⁰ + x)`,
/// whose argument absorbs `x`, over `[0, 1]`.  Before: `−0.6452…`, one value of the sine.
///
/// Oracle: by hand, `∫₋₁^{1/3} x dx + ∫_{1/3}² √(x − 1/3) dx = −4/9 + (2/3)(5/3)^{3/2}`;
/// `cos(10²⁰) − cos(10²⁰ + 1)`, evaluated by the library's `evalf` at 17 digits (exact argument
/// reduction).
#[test]
fn a_branch_without_a_value_and_an_argument_that_absorbs() {
    integral_is(
        "Piecewise(sqrt(x - 1/3) if exp(x/10^9) - exp(1/(3*10^9)) > 0, x if True)",
        "-1",
        "2",
        -4.0 / 9.0 + 2.0 / 3.0 * (5.0f64 / 3.0).powf(1.5),
    );
    let ctx = Context::new();
    let want = ctx
        .parse("cos(10^20) - cos(10^20 + 1)")
        .unwrap()
        .eval_f64()
        .unwrap();
    integral_is("sin(10^20 + x)", "0", "1", want);
}

/// `max(10¹⁶·(ln(x + 10¹⁶) − ln(10¹⁶ + 1/3)), 0) + x` over `[0, 2]`.  Before: `130`.  The
/// arbitrary-precision route refuses it today; that refusal stands, and the `f64` estimate is not
/// served.
///
/// Oracle: by hand, `∫₀² max(x − 1/3, 0) + x dx = 25/18 + 2` to `10⁻¹⁶`; a refusal is accepted.
#[test]
fn a_refusal_of_the_precise_route_stands() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let f = ctx
        .parse("Max(10^16*(ln(x + 10^16) - ln(10^16 + 1/3)), 0) + x")
        .unwrap();
    if let Ok(v) = f.integrate_numeric(&x, &ctx.int(0), &ctx.int(2)) {
        assert!((v - 61.0 / 18.0).abs() < 1e-8, "{v:e}");
    }
}
