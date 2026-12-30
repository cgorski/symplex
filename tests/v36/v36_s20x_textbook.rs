//! Tests of session 20, 0.62.0, lane TEXTBOOK: textbook integrals that 0.61.0 refused.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.61.0, release build.

use symplex::definite::QuadRule;
use symplex::prelude::*;

use crate::perf_assert::assert_fast;
use std::time::Duration;

/// The integral of `f` over `[lo, hi]` is `want`, by `integrate_numeric` and with 12 digits.
fn integral_is(f: &str, lo: i64, hi: i64, want: f64) {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let e = ctx.parse(f).unwrap();
    let (lo, hi) = (ctx.int(lo), ctx.int(hi));
    let near = |v: f64| (v - want).abs() <= 1e-10 * want.abs();
    let v = e.integrate_numeric(&x, &lo, &hi);
    assert!(v.as_ref().is_ok_and(|v| near(*v)), "{f}: {v:?}, not {want}");
    let d = e.integrate_numeric_decimal(&x, &[&lo, &hi], 12, QuadRule::default());
    let read = d.as_ref().ok().and_then(|d| d.to_string().parse().ok());
    assert!(
        read.is_some_and(near),
        "{f} with 12 digits: {d:?}, not {want}"
    );
}

/// The integral of `f` over `[lo, hi]` diverges: no call gives it a value.
fn has_no_value(f: &str, lo: i64, hi: i64) {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let e = ctx.parse(f).unwrap();
    let (lo, hi) = (ctx.int(lo), ctx.int(hi));
    let v = e.integrate_numeric(&x, &lo, &hi);
    assert!(v.is_err(), "{f}: {v:?}");
    let d = e.integrate_numeric_decimal(&x, &[&lo, &hi], 12, QuadRule::default());
    assert!(d.is_err(), "{f} with 12 digits: {d:?}");
}

/// A logarithm or a square root inside a function at an end of the range.  Before: all refused
/// ("precision exhausted", "missed a place where a term of the integrand has mass"), the first two
/// right in 0.60.1.
/// Oracle: `π²/8`; `∫₀¹ K(m) dm = 2` (DLMF 19.2.8 integrated); the others mpmath 1.3, `quad` from
/// each end at 22 and 32 digits.
#[test]
fn a_logarithm_inside_a_function_at_an_end_of_the_range() {
    let pi = std::f64::consts::PI;
    integral_is("atanh(x)/x", 0, 1, pi * pi / 8.0);
    integral_is("elliptic_k(x)", 0, 1, 2.0);
    integral_is("atanh(x)^2", 0, 1, 0.822_467_033_424_113_2);
    integral_is("elliptic_k(x)*ln(x)", 0, 1, -1.716_814_692_820_413_5);
    integral_is("elliptic_k(1-x)", 0, 1, 2.0);
    integral_is("acosh(1+x)/x", 0, 1, 2.758_672_371_882_97);
    integral_is("acos(1-x)/x", 0, 1, 2.920_724_233_506_239);
}

/// Terms that cancel inside a function at 0, where the integrand is finite.  Before: all refused,
/// right in 0.60.1.
/// Oracle: mpmath 1.3, `quad` at 22 and 32 digits, the integrand at 250 and 400.
#[test]
fn terms_that_cancel_inside_a_function_at_zero() {
    integral_is("x^2/(1-cos(x))", 0, 1, 2.057_270_784_429_146_5);
    integral_is("(1-x/tan(x))/x^2", 0, 1, 0.341_196_846_047_714_6);
    integral_is("sqrt((tan(x)-x)/x^3)", 0, 1, 0.625_253_725_981_724_1);
    integral_is("ln(tan(x)/x)/x^2", 0, 1, 0.364_931_660_358_893_4);
    integral_is("ln(sin(x)/x)/x^2", 0, 1, -0.168_593_099_778_622_94);
    integral_is("(tan(x)-x)^2/x^6", 0, 1, 0.158_338_549_350_576_7);
    integral_is(
        "1/(x-sin(x))-6/x^3-3/(10*x)",
        0,
        1,
        0.003_962_543_660_984_077,
    );
}

/// Their divergent neighbours: a power more, or a rest of `10⁻²⁰` that does not cancel.
/// Before: refused as well.
/// Oracle: the leading term at the end named is `c/x` or larger: `atanh x ~ x`,
/// `1 − cos x ~ x²/2`, `1 − x/tan x ~ x²/3`, `ln(sin(x)/x) ~ −x²/6`, `tan x − x ~ x³/3` at 0;
/// `K(x)/(1 − x)` and `atanh(x)/(1 − x)` exceed `1/(1 − x)` next to 1.
#[test]
fn divergent_neighbours_have_no_value() {
    for f in [
        "atanh(x)/x^2",
        "atanh(x)/(1-x)",
        "elliptic_k(x)/(1-x)",
        "1/(1-cos(x))",
        "x/(1-cos(x))",
        "(1-x/tan(x))/x^3",
        "ln(sin(x)/x)/x^3",
        "(tan(x)-x)^2/x^7",
        "(tan(x)-x*(1+10^-20))/x^2",
    ] {
        has_no_value(f, 0, 1);
    }
}

/// An integrand with a sum that has no expansion in powers at 0 (`√x`): one attempt at it, not the
/// retries of `series`.  Before, while this was written: the same value in 0.76 s for 0.004 s.
/// Oracle: the value of 0.61.0, which asks for no expansion.
#[test]
fn a_sum_without_an_expansion_is_tried_once() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let f = "3*sin(7/2*x)*(1-tanh(3*x))*sqrt(1+5*x^2)\
             -3*exp(-2*sqrt(x))/(1+exp(7/2*(x-1/5)))*exp(-1/x^2)-3*ln(1+7/2*x)";
    let e = ctx.parse(f).unwrap();
    let v = assert_fast!(
        Duration::from_secs(2),
        e.integrate_numeric_decimal(&x, &[&ctx.int(0), &ctx.int(5)], 12, QuadRule::default()),
        "{f} with 12 digits"
    );
    assert_eq!(v.unwrap().to_string(), "-30.8652046182");
}
