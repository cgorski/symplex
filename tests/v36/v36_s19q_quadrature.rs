//! Tests of session 19, block 19 (0.61.0), lane Q1: a numeric integral is right or refused.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is the base of the block (the library code of 0.60.1), release build; 0.60.0 returns
//! the same values.

use std::time::Duration;

use crate::perf_assert::CpuTimer;
use symplex::definite::QuadRule;
use symplex::prelude::*;
use symplex::stats::Distribution;

/// `∫ f dx` over ℝ is 1 for the density `f` of a law, by both numeric integrals; a refusal is
/// accepted, another number is not.
fn total_mass_is_one_or_refused(what: &str, d: &Distribution, ctx: &Context) {
    let x = ctx.symbol("x");
    let f = d.density(&x);
    let (lo, hi) = (ctx.neg_infinity(), ctx.infinity());
    if let Ok(v) = f.integrate_numeric(&x, &lo, &hi) {
        assert!((v - 1.0).abs() < 1e-7, "{what}: integrate_numeric = {v:e}");
    }
    if let Ok(s) = f.integrate_numeric_decimal(&x, &[&lo, &hi], 12, QuadRule::default()) {
        let v: f64 = s.parse().unwrap();
        assert!((v - 1.0).abs() < 1e-7, "{what}: 12 digits = {s}");
    }
}

/// `1/2·Normal(−64, 1) + 1/2·Normal(0, 1)` over ℝ.  Before: `0.5` by
/// `integrate_numeric`, and `0.5` with 12 certified digits; the component at −64 was seen by no
/// node.
///
/// Oracle: the definition (a density has total mass 1).
#[test]
fn two_normal_components_64_apart_are_both_seen() {
    let ctx = Context::new();
    let half = ctx.rational(1, 2);
    let d = Distribution::mixture(&[
        (half.clone(), Distribution::normal(ctx.int(-64), ctx.int(1))),
        (half, Distribution::normal(ctx.int(0), ctx.int(1))),
    ])
    .unwrap();
    total_mass_is_one_or_refused("two normals 64 apart", &d, &ctx);
}

/// The density of `Normal(−2805, ln 2)` over ℝ.  Before: `0` by both.
///
/// Oracle: the definition (a density has total mass 1).
#[test]
fn one_normal_law_far_from_the_origin_is_seen() {
    let ctx = Context::new();
    let d = Distribution::normal(ctx.int(-2805), ctx.int(2).ln());
    total_mass_is_one_or_refused("Normal(-2805, ln 2)", &d, &ctx);
}

/// `∫ f dx` over `[lo, hi]` by `integrate_numeric` and at 12 and 30 digits: the value `want` to
/// a relative `10⁻⁹`, no refusal.
fn integral_is(f: &str, lo: &str, hi: &str, want: f64) {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let g = ctx.parse(f).unwrap();
    let bound = |s: &str| match s {
        "-oo" => ctx.neg_infinity(),
        "oo" => ctx.infinity(),
        s => ctx.parse(s).unwrap(),
    };
    let (lo, hi) = (bound(lo), bound(hi));
    let near = |v: f64| (v - want).abs() <= 1e-9 * want.abs();
    let v = g.integrate_numeric(&x, &lo, &hi).unwrap();
    assert!(near(v), "{f}: integrate_numeric = {v:e}, right {want:e}");
    for digits in [12, 30] {
        let s = g
            .integrate_numeric_decimal(&x, &[&lo, &hi], digits, QuadRule::default())
            .unwrap();
        let v: f64 = s.parse().unwrap();
        assert!(near(v), "{f}: {digits} digits = {s}, right {want:e}");
    }
}

/// The same integral may be refused, but is no other number.
fn integral_is_or_refused(f: &str, lo: &str, hi: &str, want: f64) {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let g = ctx.parse(f).unwrap();
    let bound = |s: &str| match s {
        "-oo" => ctx.neg_infinity(),
        "oo" => ctx.infinity(),
        s => ctx.parse(s).unwrap(),
    };
    let (lo, hi) = (bound(lo), bound(hi));
    let near = |v: f64| (v - want).abs() <= 1e-7 * want.abs();
    if let Ok(v) = g.integrate_numeric(&x, &lo, &hi) {
        assert!(near(v), "{f}: integrate_numeric = {v:e}, right {want:e}");
    }
    if let Ok(s) = g.integrate_numeric_decimal(&x, &[&lo, &hi], 12, QuadRule::default()) {
        let v: f64 = s.parse().unwrap();
        assert!(near(v), "{f}: 12 digits = {s}, right {want:e}");
    }
}

/// The other everyday laws of the class, each with the value it had before by both integrals:
/// `1/2·Exponential(160432) + 1/2·Gamma(1, 1)` `0.5`, `LogNormal(−300, 1)` `0`.
///
/// Oracle: the definition (a density has total mass 1).
#[test]
fn a_narrow_exponential_and_a_far_log_normal_are_seen() {
    let ctx = Context::new();
    let half = ctx.rational(1, 2);
    let d = Distribution::mixture(&[
        (half.clone(), Distribution::exponential(ctx.int(160_432))),
        (half, Distribution::gamma(ctx.int(1), ctx.int(1))),
    ])
    .unwrap();
    let x = ctx.symbol("x");
    let (zero, oo) = (ctx.zero(), ctx.infinity());
    let v = d.density(&x).integrate_numeric(&x, &zero, &oo).unwrap();
    assert!((v - 1.0).abs() < 1e-9, "{v:e}");
    let d = Distribution::log_normal(ctx.int(-300), ctx.int(1));
    let v = d.density(&x).integrate_numeric(&x, &zero, &oo).unwrap();
    assert!((v - 1.0).abs() < 1e-9, "{v:e}");
}

/// A narrow part next to a finite end, by an exponential and by a high power.  Before: `1` by
/// `integrate_numeric`, the wide term alone.
///
/// Oracle: exact, `∫₀¹ a·e^{−ax} dx = 1 − e^{−a}` and `∫₀¹ (n + 1)xⁿ dx = 1`, each plus 1.
#[test]
fn a_layer_at_a_finite_end_is_seen() {
    integral_is("10^4*exp(-10^4*x) + 1", "0", "1", 2.0);
    integral_is("(10^4+1)*x^(10^4) + 1", "0", "1", 2.0);
}

/// Two bumps 50 apart inside a square and a product of sums.  Before: `1.2533` and `3.10`.
///
/// Oracle: exact, `2·√(π/2)` (the cross term is `e^{−1250}`), and
/// `√π·(2 + e^{−1/4}(1 + cos 50))` = `6.257324106373793`.
#[test]
fn bumps_inside_a_power_or_a_product_of_sums_are_seen() {
    integral_is(
        "(exp(-(x-50)^2) + exp(-x^2))^2",
        "-oo",
        "oo",
        2.506_628_274_631_000_5,
    );
    integral_is(
        "(exp(-(x-50)^2) + exp(-x^2))*(1 + cos(x))",
        "-oo",
        "oo",
        6.257_324_106_373_793,
    );
}

/// The peaks of an exponential of `sin` or `cos`, and of an inner function that is no
/// polynomial.  Before: one of two equal peaks (`0.0188`), the von Mises part lost (`0.998`),
/// the part at `x = 90000` lost (`1`).
///
/// Oracle: mpmath, `quad` with the peaks as given points at 40 and 80 digits
/// (`0.0376008784853747`, `3.50476114522800`), and the substitution `u = √x`: `1 +
/// √π·(1 + erf(3·10⁵))` = `4.544907701811032`.
#[test]
fn peaks_of_inner_functions_are_seen() {
    integral_is(
        "exp(-10^4*(sin(x)+1/3)^2)",
        "-pi",
        "pi",
        0.037_600_878_485_374_7,
    );
    integral_is(
        "1000*exp(10^6*(cos(x-1/3)-1)) + exp(-x)",
        "0",
        "2*pi",
        3.504_761_145_228_003,
    );
    integral_is(
        "1000*exp(-10^6*(sqrt(x)-300)^2)/sqrt(x) + exp(-x)",
        "0",
        "oo",
        4.544_907_701_811_032,
    );
}

/// Pulses that `tanh`, `erf` and `erfc` make: the map was not asked, for want of an `exp`.
/// Before: `50`, the wide term `x` alone.
///
/// Oracle: exact, `∫ sech²(u) du = 2`, `∫ (erf(u + 1) − erf(u − 1)) du = 4` over ℝ, each plus 50.
#[test]
fn pulses_of_sigmoids_are_seen() {
    integral_is("10^6*(1-tanh(10^6*(x-1/3))^2) + x", "0", "10", 52.0);
    integral_is(
        "10^6*(erf(10^6*(x-1/3)+1)-erf(10^6*(x-1/3)-1)) + x",
        "0",
        "10",
        54.0,
    );
}

/// Two peaks closer than the grid of the search, at 4 and 4.0401.  Before: `713.526`, one.
///
/// Oracle: mpmath in the peaks' own variable at 40 and 70 digits, `1422.507988430488`.
#[test]
fn two_close_peaks_are_two() {
    integral_is_or_refused(
        "10^10*exp(-10^20*(x-401/100*sqrt(x)+402/100)^2) + exp(-x)",
        "0",
        "100",
        1_422.507_988_430_488,
    );
}

/// A layer of `10⁻³⁰` beside a term that `sin` makes as small.  Before, by the 12 digits: `10⁻³⁰`,
/// the wide part.
///
/// Oracle: exact, `∫₀^∞ sin(sx)e^{−x} dx = s/(1 + s²)`, `s = 10⁻³⁰`, and as much for the layer.
#[test]
fn a_layer_is_not_dropped_for_the_size_of_the_others() {
    integral_is_or_refused(
        "sin(x/10^30)*exp(-x) + 10^6/10^30*exp(-10^12*(x-50-1/7)^2)/sqrt(pi)",
        "0",
        "oo",
        2.0e-30,
    );
}

/// A wave far from 0: a draft of the mass map did not end (a next turn is the same `f64` beyond
/// `2⁵³`), and the value before, by `integrate_numeric` and at 12 digits, was `9.05420929714`: the
/// argument has no fraction in `f64`.
///
/// Oracle: mpmath, `quad` over 10 pieces at 50 digits, `11.085678122927764539`.
#[test]
fn a_wave_far_from_the_origin_ends_and_is_right() {
    integral_is("exp(sin(x+10^17))", "0", "10", 11.085_678_122_927_765);
}

/// The place of a cubic's root is known to `f64` only, and a layer of width `10⁻⁴⁰` there was
/// missed: `0.99995460007`, the wide part.
///
/// Oracle: exact in the layer's own variable, `1 − e^{−10} + √π/(3·2^(2/3))` and
/// `1 − e^{−10} + π/(3·2^(2/3))`.
#[test]
fn a_layer_at_the_root_of_a_cubic_is_right_or_refused() {
    integral_is_or_refused(
        "10^40*exp(-10^80*(x^3-2)^2) + exp(-x)",
        "0",
        "10",
        1.372_146_586_190_752,
    );
    integral_is_or_refused(
        "10^40/(1+10^80*(x^3-2)^2) + exp(-x)",
        "0",
        "10",
        1.659_647_719_145_716,
    );
}

/// The narrow windows of a condition on `sin(x²)`.  Before: `1.562`, a part of them.
///
/// Oracle: the windows summed exactly in mpmath, `2.458932712850066`.
#[test]
fn narrow_windows_of_a_condition_are_right_or_refused() {
    integral_is_or_refused(
        "Piecewise(100 if sin(x^2) > 99999/100000, 0 if True) + exp(-x)",
        "0",
        "10",
        2.458_932_712_850_066,
    );
}

/// Gauss–Legendre as the caller's rule has no node in the step of a sigmoid at a cut, and its
/// degrees agreed without it: `0.8862276186` to 12 digits.
///
/// Oracle: mpmath, `quad` split at `7 ± 10⁻⁵` at 40 digits, `0.886226925452758` (the odd part of
/// the step integrates to 0: `√π/2`).
#[test]
fn gauss_legendre_prints_only_digits_the_default_rule_confirms() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let (lo, hi) = (ctx.neg_infinity(), ctx.infinity());
    let want = std::f64::consts::PI.sqrt() / 2.0;
    let step = ctx.parse("exp(-(x-7)^2)/(1+exp(-10^6*(x-7)))").unwrap();
    if let Ok(s) = step.integrate_numeric_decimal(&x, &[&lo, &hi], 12, QuadRule::GaussLegendre) {
        let v: f64 = s.parse().unwrap();
        assert!((v - want).abs() < 1e-11, "{s}");
    }
    let smooth = ctx.parse("exp(-x^2)*cos(3*x)").unwrap();
    let s = smooth
        .integrate_numeric_decimal(&x, &[&lo, &hi], 20, QuadRule::GaussLegendre)
        .unwrap();
    assert!(s.starts_with("0.1868152614571316940"), "{s}");
}

/// The stated error of `integrate_numeric_with` covers the rounding of the nodes' places next to a
/// narrow peak.  Before: `1.9054722557786` with an error of `5.9·10⁻¹¹`, `2·10⁻⁹` off.
///
/// Oracle: mpmath, `quad` with the pole as a given point at 40 digits, `1.90547225783139`.
#[test]
fn the_stated_error_covers_the_rounding_of_the_nodes() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let f = ctx.parse("exp(-x^2/2)*10^(-8)/((x+1)^2+10^(-16))").unwrap();
    let (lo, hi) = (ctx.neg_infinity(), ctx.infinity());
    let opts = symplex::definite::QuadOpts::default();
    if let Ok(r) = f.integrate_numeric_with(&x, &lo, &hi, &opts) {
        let off = (r.value - 1.905_472_257_831_39).abs();
        assert!(
            off <= r.error + 1e-13,
            "{} off by {off:e}, stated {:e}",
            r.value,
            r.error
        );
    }
}

/// `ln cosh x − x + ln 2` is rounding noise in logarithms beyond `x = 18`: no layer.  A value
/// before; a draft of the mass map refused it.
///
/// Oracle: exact, `π²/24`.
#[test]
fn a_sum_that_cancels_is_no_layer() {
    integral_is(
        "ln(cosh(x)) - x + ln(2)",
        "0",
        "oo",
        std::f64::consts::PI.powi(2) / 24.0,
    );
}

/// Two hundred narrow peaks are more than the map places: refused.  Before: a part of them, as
/// a value.
///
/// Oracle: mpmath, `2*pi*exp(-10^4)*besseli(0, 10^4)` = `0.025066596`.
#[test]
fn more_narrow_peaks_than_can_be_placed_are_refused() {
    integral_is_or_refused("exp(10^4*(cos(200*x)-1))", "0", "2*pi", 0.025_066_596_1);
}

/// A bump `10⁻⁷⁰⁰` wide next to an ordinary one.  Before: `1.7724538509`, half.
///
/// Oracle: exact, `2√π`.
#[test]
fn a_bump_far_below_the_f64_range_is_seen_or_refused() {
    integral_is_or_refused(
        "10^700*exp(-(10^700*(x-1))^2) + exp(-x^2)",
        "-oo",
        "oo",
        3.544_907_701_811_032,
    );
}

/// `1 + x/10²⁰` is 1 in `f64`, and its power `−5·10¹⁹` was 1 too: the density of
/// `FDistribution(2, 10²⁰)` integrated to `5551.1`.  That of `1/2·Normal(0, 1) +
/// 1/2·FDistribution(10⁻²⁰, 1)` over `[0, ∞)`, half of whose mass lies below every node, was
/// `0.25`.
///
/// Oracle: the definition (total mass 1; `1/4 + 1/2`).
#[test]
fn f_laws_of_extreme_degrees_are_right_or_refused() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let (zero, oo) = (ctx.zero(), ctx.infinity());
    let big = ctx.parse("10^20").unwrap();
    let f = Distribution::f_distribution(ctx.int(2), big.clone()).density(&x);
    if let Ok(v) = f.integrate_numeric(&x, &zero, &oo) {
        assert!((v - 1.0).abs() < 1e-7, "{v:e}");
    }
    let half = ctx.rational(1, 2);
    let d = Distribution::mixture(&[
        (half.clone(), Distribution::normal(ctx.int(0), ctx.int(1))),
        (
            half,
            Distribution::f_distribution(ctx.one() / big, ctx.int(1)),
        ),
    ])
    .unwrap();
    if let Ok(v) = d.density(&x).integrate_numeric(&x, &zero, &oo) {
        assert!((v - 0.75).abs() < 1e-7, "{v:e}");
    }
}

/// The mean and the second moment of a logistic law, whose density `e^{−z}/(1 + e^{−z})²` has
/// two overflowing parts far below 0: values before, and still (a draft of the mass map refused
/// them).
///
/// Oracle: exact, `0` and `π²/3`.
#[test]
fn the_moments_of_a_logistic_law_are_values() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let (lo, hi) = (ctx.neg_infinity(), ctx.infinity());
    let mean = ctx.parse("x*exp(-x)/(1+exp(-x))^2").unwrap();
    let v = mean.integrate_numeric(&x, &lo, &hi).unwrap();
    assert!(v.abs() < 1e-9, "{v:e}");
    integral_is(
        "x^2*exp(-x)/(1+exp(-x))^2",
        "-oo",
        "oo",
        std::f64::consts::PI.powi(2) / 3.0,
    );
}

/// `max(x, 0)` times a log-normal density: a value before; a draft of the mass map refused it.
///
/// Oracle: the mean of `LogNormal(0, 1/2)`, `e^{1/8}`.
#[test]
fn a_positive_part_times_a_density_is_a_value() {
    integral_is(
        "Max(x,0)*2*exp(-2*ln(x)^2)/(x*sqrt(2*pi))",
        "0",
        "oo",
        0.125f64.exp(),
    );
}

/// A step narrower than the nodes' distance holds little mass, and rules without a node in it
/// agree on a wrong place of it: `2.105789065` in a draft, `10⁻⁶` off.
///
/// Oracle: exact, `∫₀⁵ erf(k(x − 7/3)) dx = 8/3 − 7/3` up to `e^{−10¹¹}`, and `√π` for the bump.
#[test]
fn a_narrow_step_is_resolved() {
    integral_is(
        "erf(3*10^5*(x-7/3)) + 1000*exp(-10^6*(x-4/3)^2)",
        "0",
        "5",
        1.0 / 3.0 + std::f64::consts::PI.sqrt(),
    );
}

/// What must stay: cancelling divergent terms, an integral equal to 0, a slow power tail, and a
/// proof of divergence.
///
/// Oracle: exact, `ln 2`, `0`, `10`; `∫₀^∞ e^{−x}·e^{x²/10¹⁴⁰⁰} dx` diverges.
#[test]
fn integrals_that_only_look_singular_keep_their_values() {
    integral_is("(exp(-x) - exp(-2*x))/x", "0", "oo", std::f64::consts::LN_2);
    integral_is("x^(-9/10)", "0", "1", 10.0);
    // Two terms that tend to 1 and −1, whose sum decays (a draft of the mass map refused it).
    integral_is("exp(-1/x^2) - 1", "0", "oo", -std::f64::consts::PI.sqrt());
    // The density of the first of two draws from `ChiSquared(61)`: total mass 1.  (1.1 s before,
    // 12 s in a draft, 0.02 s now: the tail is known to fall by its formula.)
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let first = ctx
        .parse("2*x^(59/2)*exp(-x/2)/(2^(61/2)*gamma(61/2))*uppergamma(61/2, x/2)/gamma(61/2)")
        .unwrap();
    let v = first
        .integrate_numeric(&x, &ctx.zero(), &ctx.infinity())
        .unwrap();
    assert!((v - 1.0).abs() < 1e-9, "{v:e}");
    let odd = ctx.parse("x*exp(-x^2/2)").unwrap();
    let (lo, hi) = (ctx.neg_infinity(), ctx.infinity());
    assert!(odd.integrate_numeric(&x, &lo, &hi).unwrap().abs() < 1e-12);
    let grows = ctx.parse("exp(-x)*exp(x^2/10^1400)").unwrap();
    assert!(matches!(
        grows.integrate_numeric(&x, &ctx.zero(), &hi),
        Err(SymplexError::Divergent { .. })
    ));
}

/// The value of a numeric integral is an estimate: it decides no zero test and no comparison.
/// Before: with `I` the integral of the density of `Normal(−2805, ln 2)` over ℝ, which is 1 and
/// was estimated as 0, `(I − 1).is_zero()` was `Some(false)` and `I.equals(1)` `Some(false)`;
/// for `I = ∫ exp(−10⁶ sin²(x − 1/3)) dx` over `[0, 2π]` and its closed form
/// `2π·e^{−5·10⁵}·I₀(5·10⁵)` likewise (half of the integral was lost).
///
/// Oracle: the definition (total mass 1); the integral representation of `I₀` (DLMF 10.32.1).
#[test]
fn an_estimated_integral_decides_no_zero_test() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let f = Distribution::normal(ctx.int(-2805), ctx.int(2).ln()).density(&x);
    let i = f.definite_integral_node(&x, &ctx.neg_infinity(), &ctx.infinity());
    let one = ctx.int(1);
    assert_ne!((&i - &one).is_zero(), Some(false));
    assert_ne!((&i - &one).is_nonzero(), Some(true));
    assert_ne!(i.equals(&one), Some(false));
    let g = ctx.parse("exp(-10^6*sin(x-1/3)^2)").unwrap();
    let i = g.definite_integral_node(&x, &ctx.zero(), &ctx.parse("2*pi").unwrap());
    let c = ctx.parse("2*pi*exp(-500000)*besseli(0, 500000)").unwrap();
    assert_ne!((&i - &c).is_zero(), Some(false));
    assert_ne!(i.equals(&c), Some(false));
    // Nor where the statement is true: `I − 3/4` is 1/4 for the first law of this file.
    let half = ctx.rational(1, 2);
    let d = Distribution::mixture(&[
        (half.clone(), Distribution::normal(ctx.int(-64), ctx.int(1))),
        (half, Distribution::normal(ctx.int(0), ctx.int(1))),
    ])
    .unwrap();
    let i = d
        .density(&x)
        .definite_integral_node(&x, &ctx.neg_infinity(), &ctx.infinity());
    let e = &i - &ctx.rational(3, 4);
    assert_eq!((e.is_zero(), e.is_positive()), (None, None));
    assert!((e.eval_f64().unwrap() - 0.25).abs() < 1e-8);
}

/// `∫ |z|ⁿ·s·f(m + s·z) dz` over ℝ for the density `f` of `d`, `m` its mean and `s` its standard
/// deviation (without the bars for `signed`), to 12 digits: what `check_moments` of the statistics
/// module asks.
fn standardized_moment(ctx: &Context, d: &Distribution, n: i64, signed: bool) -> f64 {
    let (x, z) = (ctx.symbol("x"), ctx.symbol("z"));
    let (m, s) = (d.mean(), d.variance().sqrt());
    let g = d.density(&x).subs(&x, &(&m + &(&s * &z))) * &s;
    let power = if signed { z.powi(n) } else { z.abs().powi(n) };
    let (lo, hi) = (ctx.neg_infinity(), ctx.infinity());
    (power * g)
        .integrate_numeric_decimal(&z, &[&lo, &hi], 12, QuadRule::default())
        .unwrap()
        .parse()
        .unwrap()
}

/// Moments of a law on the half-line beside a normal one.  Before (state 11 of this block): "the
/// integrand has no error bound at a node (x ≈ −0.793…)", the end of the support, which was a cut
/// twice, as the breakpoint and as the root of `s·z + m`, `2^−190` apart by rounding; 0.60.1 had
/// the values.
///
/// Oracle: the definition (the first standardized moment is 0); `E|z|` = 0.8283340408587895017…
/// for `1/2·ChiSquared(8e/3) + 1/2·Normal(0, 1)` by mpmath 1.3 `quad` of each part in its own
/// scale at 40 and 80 digits (the tester's `mo.txt`, row `mx001`).
#[test]
fn moments_of_a_half_line_law_beside_a_normal_one_are_values() {
    let ctx = Context::new();
    let half = ctx.rational(1, 2);
    let k = ctx.parse("8*exp(1)/3").unwrap();
    let d = Distribution::mixture(&[
        (half.clone(), Distribution::try_chi_squared(k).unwrap()),
        (half, Distribution::normal(ctx.int(0), ctx.int(1))),
    ])
    .unwrap();
    assert!(standardized_moment(&ctx, &d, 1, true).abs() < 1e-11);
    let e = standardized_moment(&ctx, &d, 1, false);
    assert!((e - 0.828_334_040_858_789_5).abs() < 1e-11, "{e:e}");
}

/// A moment of a law whose mean and variance are integrals themselves, the largest of four draws
/// from `Logistic(1, 3)`.  Before (state 11 of this block): "expression contains free symbol
/// `_x`" after 22 s (a bound of the map held an integral, and its variable has no value);
/// 0.60.1 had the value in 2.4 s.
///
/// Oracle: mpmath 1.3 `quad` at 40 and 80 digits, 0.7693188328711748135… (the tester's `mo.txt`,
/// row `or809`).
#[test]
fn a_moment_over_a_mean_that_is_an_integral_is_a_value() {
    let ctx = Context::new();
    let law = Distribution::try_logistic(ctx.int(1), ctx.int(3)).unwrap();
    let largest = symplex::stats::order::order_statistic(&law, 4, 4).unwrap();
    let e = standardized_moment(&ctx, &largest, 1, false);
    assert!((e - 0.769_318_832_871_174_8).abs() < 1e-11, "{e:e}");
}

/// The same for `sinh X`, `X ~ Normal(0, 1/2)`: its density is a function of `asinh(s·z + m)` with
/// integrals `m` and `s`.  Before (state 11 of this block): no end within 60 s (the two integrals
/// were computed at every place of the map, some at 1088 bits); 0.60.1 had the value in 9.5 s.
///
/// Oracle: the definition (the first standardized moment is 0).
#[test]
fn the_first_moment_of_sinh_of_a_normal_variable_is_zero() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let d = Distribution::normal(ctx.int(0), ctx.rational(1, 2))
        .transformed(&x, &ctx.parse("sinh(x)").unwrap())
        .unwrap();
    assert!(standardized_moment(&ctx, &d, 1, true).abs() < 1e-11);
}

/// `∫ f dx` over `[lo, hi]` by `integrate_numeric` and at 12 digits: the value `want` to a
/// relative `10⁻⁹`, no refusal.
fn both_integrals_are(f: &str, lo: &str, hi: &str, want: f64) {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let g = ctx.parse(f).unwrap();
    let bound = |s: &str| match s {
        "oo" => ctx.infinity(),
        s => ctx.parse(s).unwrap(),
    };
    let (lo, hi) = (bound(lo), bound(hi));
    let v = g.integrate_numeric(&x, &lo, &hi).unwrap();
    assert!((v - want).abs() < 1e-9 * want.abs(), "{f}: {v:e}");
    let s = g
        .integrate_numeric_decimal(&x, &[&lo, &hi], 12, QuadRule::default())
        .unwrap();
    let v: f64 = s.parse().unwrap();
    assert!((v - want).abs() < 1e-9 * want.abs(), "{f}: {s}");
}

/// Functions whose heads at 0 cancel.  Before (the release candidate of 0.61.0): refused ("the
/// nodes of the f64 quadrature missed a place where a term of the integrand has mass by its
/// formula", "precision exhausted, achieved 0"); the map read `tan(e^−800)` as 0, and `x⁻³·tan x`
/// had a peak there.  0.60.1 had the values.
///
/// Oracle: mpmath 1.3 `quad(lambda x: (tan(x)-x)/x**3, [0, 1])` and the like, with 160 and 240
/// digits for the integrand, results at 40 and 60 digits agree.
#[test]
fn integrals_of_functions_with_cancelling_heads_are_values() {
    for (f, want) in [
        ("(tan(x)-x)/x^3", 0.393_180_468_290_067_1),
        ("(tan(x)-x)/x^2", 0.213_075_905_465_405_4),
        ("(tan(x)^2-x^2)/x^4", 0.854_332_801_660_481_9),
        ("(cot(x)-1/x)/x", -0.341_196_846_047_714_6),
        ("(csc(x)-1/x)/x", 0.173_590_784_998_840_56),
        ("(tanh(x)-x)/x^3", -0.297_299_557_594_285_3),
        ("(coth(x)-1/x)/x", 0.326_321_166_086_792_9),
        ("(lambertw(x)-x)/x^2", -0.630_164_465_693_809_5),
        ("(erfi(x)-2*x/sqrt(pi))/x^3", 0.419_965_753_730_541_8),
        ("(besseli(1,x)-x/2)/x^3", 0.063_379_003_762_203_8),
    ] {
        both_integrals_are(f, "0", "1", want);
    }
}

/// Growing functions times a falling exponential over `[0, ∞)`.  Before (the release candidate of
/// 0.61.0): refused ("integrand is not finite near x = 0.9999999999995", "precision exhausted"):
/// the growing factor overflows where the product is nothing.  0.60.1 had the values.
///
/// Oracle: `∫₀^∞ I_ν(ax)·e^{−px} dx = a^ν/(√(p² − a²)·(p + √(p² − a²))^ν)` (Gradshteyn and Ryzhik
/// 6.611.4); `∫ x·e^{−(x² + 4)/2}·I₀(2x) dx = 1` (the Rice density); the others by mpmath 1.3
/// `quad` at 40 and 60 digits.
#[test]
fn integrals_of_a_growing_function_against_a_fall_are_values() {
    let bessel = |n: i32, a: f64, p: f64| {
        let r = (p * p - a * a).sqrt();
        (a / (p + r)).powi(n) / r
    };
    for (f, want) in [
        ("besseli(0,x)*exp(-2*x)", bessel(0, 1.0, 2.0)),
        ("besseli(1,x)*exp(-3*x)", bessel(1, 1.0, 3.0)),
        ("besseli(5,2*x)*exp(-21/10*x)", bessel(5, 2.0, 2.1)),
        ("x*exp(-(x^2+4)/2)*besseli(0,2*x)", 1.0),
        ("erfi(x)*exp(-2*x^2)", 0.351_617_188_691_166_7),
        ("Gamma(x+1)*exp(-x^2)", 0.859_143_963_105_495_3),
        ("cosh(x)*exp(-2*x)", 2.0 / 3.0),
    ] {
        both_integrals_are(f, "0", "oo", want);
    }
}

/// A term that is not integrable by itself and that nothing cancels: the integral diverges.
/// Before (0.60.1 and the release candidate of 0.61.0): `−0.0812827268085` with 12 digits for the
/// first, no `f64` node coming near `10⁻²⁰`; a growing function that its exponential does not
/// hold is refused as well.
///
/// Oracle: the integrand is `−10⁻²⁰/x + O(x)` (`∫ dx/x` diverges at 0); `I₀(x)·e^{−x} ~
/// (2πx)^{−1/2}` (DLMF 10.40.1).
#[test]
fn integrals_that_diverge_where_terms_do_not_cancel_are_refused() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    for (f, hi) in [
        ("(sin(x)-x*(1+1/10^20))/x^2", ctx.int(1)),
        ("(tan(x)-x*(1+1/10^20))/x^2", ctx.int(1)),
        ("(tan(x)-x)/x^4", ctx.int(1)),
        ("besseli(0,x)*exp(-x)", ctx.infinity()),
        ("besseli(0,3*x)*exp(-2*x)", ctx.infinity()),
    ] {
        let g = ctx.parse(f).unwrap();
        let lo = ctx.int(0);
        let v = g.integrate_numeric(&x, &lo, &hi);
        assert!(v.is_err(), "{f}: {v:?}");
        let s = g.integrate_numeric_decimal(&x, &[&lo, &hi], 12, QuadRule::default());
        assert!(s.is_err(), "{f}: {s:?}");
    }
}

/// Differences of two poles that leave a bounded function.  Before: `1/ln(1 + x) − 1/x` over
/// `[0, 1]` was right after 31 s in the release candidate of 0.61.0 (0.60.1: 0.00 s): the map read
/// `ln(1 + x)` as 0 below `x = e^−745` and the range was cut into 15 pieces next to that place.
///
/// Oracle: mpmath 1.3 `quad` at 40 and 60 digits, the integrand at 160 and 240; the one over
/// `[1, 2]` is the first with `x + 1` for `x`.
#[test]
fn integrals_of_differences_of_poles_are_values_at_once() {
    let timer = CpuTimer::start();
    for (f, lo, hi, want) in [
        ("1/ln(1+x)-1/x", "0", "1", 0.467_948_115_215_96),
        ("1/ln(x)-1/(x-1)", "1", "2", 0.467_948_115_215_96),
        ("1/(exp(x)-1)-1/x", "0", "1", -0.458_675_145_387_08),
        ("1/sin(x)-1/x", "0", "1", 0.088_564_734_618_35),
        ("1/tan(x)-1/x", "0", "1", -0.172_603_746_269_09),
        ("1/asinh(x)-1/x", "0", "1", 0.074_326_724_940_06),
        ("1/x^2-1/sin(x)^2", "0", "1", -0.357_907_384_065_67),
        ("x^2/ln(1+x^2)", "0", "1", 1.154_069_463_707_67),
    ] {
        both_integrals_are(f, lo, hi, want);
    }
    // (0.1 s in a release build.)
    timer.assert_within(Duration::from_secs(20), "eight differences of poles");
}
