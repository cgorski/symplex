//! Tests of session 20, 0.61.1, lane SLOW: numeric integrals that are refused are refused fast.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.61.0, release build.

use crate::perf_assert::CpuTimer;
use std::time::Duration;
use symplex::definite::QuadRule;
use symplex::prelude::*;
use symplex::stats::Distribution;

/// No digit is known: the refusal says so, at the 8 digits an `f64` asks of an integral.
fn no_digit<T: std::fmt::Debug>(what: &str, r: Result<T, SymplexError>) {
    assert!(
        matches!(r, Err(SymplexError::PrecisionExhausted { achieved: 0, .. })),
        "{what}: {r:?}"
    );
}

/// The characteristic function of an F law with `d2 < 1/2`: a tail `x^(−1−d2/2)` against `cos(t·x)`,
/// most of whose mass lies where no node resolves the wave.  Before, each call was refused after the
/// infinite piece had been split eight times: 6.6 s for `F(1/7, 1/7)` at `t = 1` (0.60.1: 0.2 s; now
/// 0.1 s).  The nightly fuzz input `59310ae35fd2` asks for it at `t = −1/8`.
/// Oracle of the reason: beyond `x = 2⁶/|t|` the laws keep 0.374, 0.323 and 0.540 of their mass
/// (mpmath, `betainc(d2/2, d1/2, 0, d2/(d2 + d1·x), regularized=True)`).
#[test]
fn the_characteristic_function_of_a_heavy_f_law_is_refused_at_once() {
    let ctx = Context::new();
    let p = |s: &str| ctx.parse(s).unwrap();
    for (a, b, t) in [
        ("1/7", "1/7", "1"),
        ("1/7", "1/7", "-1/8"),
        ("5", "1/5", "1"),
    ] {
        let cf = Distribution::f_distribution(p(a), p(b)).characteristic_function(&p(t));
        let what = format!("cf of F({a}, {b}) at {t}");
        // (Each apart: before, the real part alone took 3 s in a release build, 15 in a debug one.)
        let timer = CpuTimer::start();
        no_digit(&what, cf.eval_complex64());
        timer.assert_within(Duration::from_secs(8), &what);
    }
}

/// The same tail written as an integral, with 12 digits.
/// Before: 3.2 s (now 0.03 s).
/// Oracle of the reason: `∫ x^(−21/20) dx` over `[2⁶, ∞)` is `2^(−6/20) = 0.81` of that over `[1, ∞)`.
#[test]
fn a_wave_under_a_power_tail_is_refused_at_once() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let f = ctx.parse("cos(x)*x^(-21/20)").unwrap();
    let timer = CpuTimer::start();
    let r =
        f.integrate_numeric_decimal(&x, &[&ctx.int(1), &ctx.infinity()], 12, QuadRule::default());
    no_digit("cos(x)*x^(-21/20) over [1, oo)", r);
    timer.assert_within(Duration::from_secs(8), "one refusal");
}

/// Neighbours of that class whose mass ends within the nodes' reach keep their values.
/// Oracle: `∫₀^∞ e^{−ax} cos x dx = a/(a² + 1)`, `∫₀^∞ e^{−ax} sin x dx = 1/(a² + 1)`, exactly.
#[test]
fn a_wave_under_a_long_exponential_keeps_its_value() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let (zero, inf) = (ctx.int(0), ctx.infinity());
    for (f, want) in [
        ("cos(x)*exp(-x/10)", 0.1 / 1.01),
        ("sin(x)*exp(-x/10)", 1.0 / 1.01),
    ] {
        let v = ctx
            .parse(f)
            .unwrap()
            .integrate_numeric(&x, &zero, &inf)
            .unwrap();
        assert!((v - want).abs() <= 1e-9 * want, "{f}: {v:e}, not {want:e}");
    }
}
