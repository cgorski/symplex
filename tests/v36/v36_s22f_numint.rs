//! Tests of block 22 (0.64.0), lane NUM: numeric integrals of Bessel functions and over infinite ranges.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.63.0, release build.

use symplex::definite::QuadRule;
use symplex::prelude::*;

use crate::perf_assert::assert_fast;
use std::time::Duration;

/// A bound of a range: `oo`, `-oo` or a number.
fn bound(ctx: &Context, s: &str) -> Ex {
    match s {
        "oo" => ctx.infinity(),
        "-oo" => ctx.neg_infinity(),
        _ => ctx.parse(s).unwrap(),
    }
}

/// The integral of `f` over `[lo, hi]` with 12 digits by `rule`.
fn decimal(f: &str, lo: &str, hi: &str, rule: QuadRule) -> Result<String, SymplexError> {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let e = ctx.parse(f).unwrap();
    e.integrate_numeric_decimal(&x, &[&bound(&ctx, lo), &bound(&ctx, hi)], 12, rule)
}

/// The integral of `f` over `[lo, hi]` by `integrate_numeric`.
fn numeric(f: &str, lo: &str, hi: &str) -> Result<f64, SymplexError> {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let e = ctx.parse(f).unwrap();
    e.integrate_numeric(&x, &bound(&ctx, lo), &bound(&ctx, hi))
}

/// B-C07-40: an integrand that cancels below the working precision.  Before: `0` for each with
/// Gauss–Legendre, whose nodes were evaluated once, at 144 bits; the default rule had the values.
/// Oracle: the closed antiderivatives, mpmath 1.3 at 1,100 and 1,300 digits (`4.5e-100`, `4.5e-200`,
/// `9.375e-51`, `1.55096364853693e-25`, `1.5e-300`).
#[test]
fn gauss_legendre_has_the_value_of_a_very_small_integral() {
    for (f, lo, hi, want) in [
        ("10^100*(atan(x+10^100)-atan(10^100))", "0", "3", "4.5e-100"),
        ("atan(x+10^100)-atan(10^100)", "0", "3", "4.5e-200"),
        ("sqrt(x+10^100)-sqrt(10^100)", "1/2", "2", "9.375e-51"),
        (
            "2^83*(atan(x+2^83)-atan(2^83))",
            "-1",
            "2",
            "1.55096364854e-25",
        ),
        ("(1+10^(-300)*x)^3-1", "0", "1", "1.5e-300"),
    ] {
        for rule in [QuadRule::GaussLegendre, QuadRule::TanhSinh] {
            assert_eq!(decimal(f, lo, hi, rule).unwrap(), want, "{f} by {rule:?}");
        }
    }
}

/// The same times a wave, whose pieces the default rule gives to Gauss–Legendre.  Before: `0` by
/// every call.
/// Oracle: the first two terms of the expansion of `atan` about `10^100` integrated in closed form,
/// mpmath 1.3 at 1,100 and 1,300 digits: `-5.96785281104997570e-103`.
#[test]
fn a_very_small_wave_is_not_zero() {
    let f = "10^100*(atan(x+10^100)-atan(10^100))*cos(500*x)";
    for rule in [QuadRule::GaussLegendre, QuadRule::TanhSinh] {
        assert_eq!(decimal(f, "0", "3", rule).unwrap(), "-5.96785281105e-103");
    }
    let v = numeric(f, "0", "3").unwrap();
    let want = -5.967_852_811_049_976e-103;
    assert!((v - want).abs() <= 1e-12 * want.abs(), "{v:e}");
}

/// Two values that a draft of the repair lost with Gauss–Legendre: a far tail that is read as 0 was held
/// to digits of its own (a minute for a second), and a wave of 480 periods.  Before: the same values.
/// Oracle: `4√π` (the odd part of `erf` integrates to 0), and `Ci(3000) − Ci(1)`, mpmath 1.3.
#[test]
fn gauss_legendre_with_a_far_tail_and_a_long_wave() {
    for (f, lo, hi, want) in [
        ("(1+erf(x/10))*exp(-(x/4)^2)", "-oo", "oo", "7.08981540362"),
        ("cos(x)/x", "1", "3000", "-0.337330751183"),
    ] {
        let d = assert_fast!(
            Duration::from_secs(60),
            decimal(f, lo, hi, QuadRule::GaussLegendre),
            "{f} over [{lo}, {hi}]"
        );
        assert_eq!(d.unwrap(), want, "{f}");
    }
}

/// A cancellation of 1,660 bits.  Before: refused with Gauss–Legendre (a draft of the repair said `0`).
/// Oracle: the first term of the expansion, `(2² − 1/4)/(4·10^500)`; the next is `10^-1000` of it.
#[test]
fn gauss_legendre_with_a_cancellation_of_500_digits() {
    let f = "sqrt(x+10^1000)-sqrt(10^1000)";
    let d = decimal(f, "1/2", "2", QuadRule::GaussLegendre);
    assert_eq!(d.unwrap(), "9.375e-501");
}

/// An integral that is 0 stays 0 with Gauss–Legendre: its nodes are 0 at every precision.
#[test]
fn gauss_legendre_keeps_a_true_zero() {
    for (f, lo, hi) in [
        ("sin(x)", "-1", "1"),
        ("sin(pi*x)", "0", "2"),
        ("(x+1)^2-x^2-2*x-1", "0", "2"),
        ("sin(x)^2+cos(x)^2-1", "0", "1"),
    ] {
        assert_eq!(
            decimal(f, lo, hi, QuadRule::GaussLegendre).unwrap(),
            "0",
            "{f}"
        );
    }
}

/// B-C07-43: a Bessel function whose envelope `x^(-1/2)` has no integral.  Before: refused after 25
/// to 44 s each (`besselj(0, x)^2`, which diverges: 3 to 5 s), at nodes near `x = 2^1600`.
/// (The integral of the product is 1/2 and that of `Y₀` is 0: values would be right, none is
/// returned.)
#[test]
fn a_bessel_function_that_fades_slowly_is_refused_at_once() {
    for f in [
        "bessely(0,x)",
        "besselj(0,x)^2",
        "besselj(0,x)*besselj(1,x)",
        "besselj(0,x)*cos(x/2)",
    ] {
        let (d, v) = assert_fast!(
            Duration::from_secs(10),
            (
                decimal(f, "0", "oo", QuadRule::default()),
                numeric(f, "0", "oo")
            ),
            "{f} over [0, oo)"
        );
        assert!(d.is_err(), "{f}: {d:?}");
        assert!(v.is_err(), "{f}: {v:?}");
    }
}

/// The integral of a Bessel function times a power over `[0, oo)`.  Before: refused, `J₀` and `J₁`
/// after 25 to 44 s.
/// Oracle: DLMF 10.22.43, and mpmath 1.3: the integrals between the zeros of `J_ν` summed by Levin's
/// transformation at 25 digits.
#[test]
fn a_bessel_function_over_the_half_line() {
    for (f, want) in [
        ("besselj(0,x)", "1"),
        ("besselj(1,x)", "1"),
        ("besselj(0,3*x)", "0.333333333333"),
        ("besselj(5/2,x)", "1"),
        ("besselj(1,x)/x", "1"),
        ("besselj(2,x)/x", "0.5"),
        ("besselj(0,x)/sqrt(x)", "2.09209924011"),
        ("x^(1/3)*besselj(3,x)", "1.44969274116"),
    ] {
        let d = assert_fast!(
            Duration::from_secs(20),
            decimal(f, "0", "oo", QuadRule::default()),
            "{f} over [0, oo)"
        );
        assert_eq!(d.unwrap(), want, "{f}");
    }
    for f in ["besselj(0,x)", "besselj(1,x)"] {
        let v = numeric(f, "0", "oo");
        assert!(
            v.as_ref().is_ok_and(|v| (v - 1.0).abs() < 1e-15),
            "{f}: {v:?}"
        );
    }
}

/// The same with a power for which the integral does not converge: at 0, and towards infinity.
#[test]
fn a_bessel_function_times_a_power_that_diverges() {
    for f in ["besselj(0,x)/x", "sqrt(x)*besselj(0,x)", "x*besselj(1,x)"] {
        let d = decimal(f, "0", "oo", QuadRule::default());
        assert!(d.is_err(), "{f}: {d:?}");
    }
}

/// A narrow factor far out on the wave: the size of the integral is read off the wave's values
/// there, not off its envelope.  Before: the same value (a draft of the envelope refused it with
/// Gauss–Legendre).
/// Oracle: mpmath 1.3, `quad` over `[990, 1010]` at 30 and 45 digits: `0.0342168837253510`.
#[test]
fn a_bessel_function_at_a_far_narrow_factor() {
    let f = "besselj(0,x)*exp(-(x-1000)^2)";
    for rule in [QuadRule::GaussLegendre, QuadRule::TanhSinh] {
        assert_eq!(decimal(f, "0", "oo", rule).unwrap(), "0.0342168837254");
    }
}

/// Two terms whose waves cancel towards infinity.  Before: refused after 11 to 12 s.
/// Oracle: mpmath 1.3, `quad` over `[0, 60]` cut at every unit, at 30 and 45 digits.
#[test]
fn two_bessel_terms_that_cancel_far_out() {
    for f in [
        "besselj(0,x)*(1-tanh(x))",
        "besselj(0,x)-besselj(0,x)*tanh(x)",
    ] {
        let d = decimal(f, "0", "oo", QuadRule::default());
        assert_eq!(d.unwrap(), "0.599262331209", "{f}");
    }
}

/// B-C07-38: terms that cancel towards infinity.  Before: refused ("the integrand does not decay",
/// "no error bound at a node"); the last two had their values.
/// Oracle: mpmath 1.3, `quad` of `-expm1(-exp(-(x-50)^2))` over `[35, 65]`, of `expm1(exp(-x^2))` over
/// `[-12, 12]` and of `log1p(exp(-x/15))` over `[0, 3000]` at 30 digits; `30·π²/24`, `π²/24`, and
/// `50` times the first by symmetry.
#[test]
fn terms_that_cancel_towards_infinity() {
    let pi = std::f64::consts::PI;
    let shifted = 1.285_144_520_957_895_7;
    let soft = 30.0 * pi * pi / 24.0;
    for (f, lo, hi, want) in [
        ("1-exp(-exp(-(x-50)^2))", "-oo", "oo", shifted),
        ("x*(1-exp(-exp(-(x-50)^2)))", "-oo", "oo", 50.0 * shifted),
        ("exp(exp(-x^2))-1", "-oo", "oo", 2.614_352_300_790_352),
        ("ln(cosh(x/30))-x/30+ln(2)", "0", "oo", soft),
        ("ln(cosh(x/30))+x/30+ln(2)", "-oo", "0", soft),
        ("ln(cosh(x))-x+ln(2)", "0", "oo", pi * pi / 24.0),
        ("1-exp(-exp(-x))", "0", "oo", 0.796_599_599_297_053_1),
    ] {
        let near = |v: f64| (v - want).abs() <= 1e-10 * want;
        let v = numeric(f, lo, hi);
        assert!(v.as_ref().is_ok_and(|v| near(*v)), "{f}: {v:?}, not {want}");
        let d = decimal(f, lo, hi, QuadRule::default());
        let read = d.as_ref().ok().and_then(|d| d.parse().ok());
        assert!(
            read.is_some_and(near),
            "{f} with 12 digits: {d:?}, not {want}"
        );
    }
}

/// The same with a rest that does not cancel: they diverge, before and now.
#[test]
fn terms_that_nearly_cancel_towards_infinity_have_no_value() {
    for (f, lo) in [
        ("1+10^(-30)-exp(-exp(-(x-50)^2))", "-oo"),
        ("ln(1+10^(-30)+exp(-x))", "0"),
        ("ln(cosh(x/30))-x/30+ln(2)+10^(-25)", "0"),
    ] {
        let v = numeric(f, lo, "oo");
        let d = decimal(f, lo, "oo", QuadRule::default());
        assert!(v.is_err(), "{f}: {v:?}");
        assert!(d.is_err(), "{f}: {d:?}");
    }
}

/// Bessel functions times a factor that ends: right before and now, by the envelope in the map.
/// Oracle: `1/√2` and `e^(-1/2)` (DLMF 10.22.49, 10.22.51), `2^(-3/2)`, and mpmath 1.3 at 30 digits
/// (`0.78515055033388367`).
#[test]
fn a_bessel_function_times_a_falling_factor_keeps_its_value() {
    for (f, want) in [
        ("besselj(0,x)*exp(-x)", std::f64::consts::FRAC_1_SQRT_2),
        ("x*besselj(0,x)*exp(-x^2/2)", 0.606_530_659_712_633_4),
        ("x*besselj(1,x)*exp(-x)", 0.353_553_390_593_273_8),
        ("besselj(0,x)*exp(-x^2)", 0.785_150_550_333_883_7),
    ] {
        let near = |v: f64| (v - want).abs() <= 1e-10 * want;
        let v = numeric(f, "0", "oo");
        assert!(v.as_ref().is_ok_and(|v| near(*v)), "{f}: {v:?}");
        let d = decimal(f, "0", "oo", QuadRule::default());
        let read = d.as_ref().ok().and_then(|d| d.parse().ok());
        assert!(read.is_some_and(near), "{f} with 12 digits: {d:?}");
    }
}
