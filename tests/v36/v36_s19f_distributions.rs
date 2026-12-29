//! Tests of session 19, block 19 (0.61.0), lane A6: extreme quantiles of order statistics, truncated point masses, laws at huge parameters.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is the base of the block (the library code of 0.60.1), release build.

use std::time::Duration;

use symplex::prelude::*;
use symplex::stats::order::{maximum_of, minimum_of, order_statistic};
use symplex::stats::{Distribution, Kind, Piece, RandomVariable, Support};

use crate::perf_assert::CpuTimer;

/// `|a/b − 1|`.
fn rel(a: f64, b: f64) -> f64 {
    (a / b - 1.0).abs()
}

// ── Quantiles of order statistics (B-C15-67) ───────────────────────────────

/// The input of the red nightly runs of 2026-11-26 and 2026-12-13 (fuzz input
/// `babe25006e7c`): the quantiles at the level `10⁻³⁰⁰` of the first of two draws
/// from `χ²(61)`.  Before, the search had no starting estimate and made about forty certified
/// probes, some at points like `10¹⁵⁴`: 0.4 s and 0.6 s for the two upper quantiles in a
/// release build.  It starts now from the quantile of the parent law at the level `√q`
/// (or its lower counterpart).
///
/// Oracle: mpmath at 60 digits, bisection of `P(2 − P) = 10⁻³⁰⁰` and `Q² = 10⁻³⁰⁰` with
/// `P, Q = gammainc(61/2, …, regularized=True)` (the level is the double nearest
/// `10⁻³⁰⁰`): `3.487839943379781524198e-9` and `905.8294922094829247278`; for the larger
/// of the two draws `0.0002954344977947451782522` and `1632.689285028376580581`.
#[test]
fn far_quantiles_of_the_first_of_two_chi_squared_draws() {
    let ctx = Context::new();
    let d = Distribution::chi_squared(ctx.int(61));
    let (first, last) = (minimum_of(&d, 2).unwrap(), maximum_of(&d, 2).unwrap());
    let timer = CpuTimer::start();
    let got = [
        first.quantile_f64(1e-300).unwrap(),
        first.isf_f64(1e-300).unwrap(),
        last.quantile_f64(1e-300).unwrap(),
        last.isf_f64(1e-300).unwrap(),
    ];
    timer.assert_within(Duration::from_secs(5), "four quantiles at the level 1e-300");
    let want = [
        3.487_839_943_379_781_5e-9,
        905.829_492_209_482_9,
        2.954_344_977_947_451_8e-4,
        1_632.689_285_028_376_6,
    ];
    for (g, w) in got.iter().zip(want) {
        assert!(rel(*g, w) < 1e-15, "{g:e} for {w:e}");
    }
}

/// Far levels of other ranks and laws.  Before, right as well, but a call took up to 2.8 s,
/// and 121 of the 4,480 calls of the lane's benchmark that answer now were refused ("no
/// bracket found", a tail that is not a number at a far probe).
///
/// Oracle: mpmath at 120 and 400 digits, bisection of the definition
/// `Σ_{j≥k} C(n, j) F^j S^{n−j}` (upper tail: the sum over `j < k`), the parent's tails from
/// `ncdf` and `betainc`: `26.143949817475695694`, `−6.4451711277977924522`,
/// `0.000085326819059756924645`, `0.0005128159747443919963`, `3.8060128615752053696e33`.
#[test]
fn far_quantiles_of_order_statistics_of_other_laws() {
    let ctx = Context::new();
    let i = |n: i64| ctx.int(n);
    let normal = Distribution::normal(i(0), i(1));
    let beta = Distribution::beta(i(2), i(3));
    let weibull = Distribution::weibull(i(1), i(2));
    let t3 = Distribution::student_t(i(3));
    let of = |d: &Distribution, n: usize, k: usize| order_statistic(d, n, k).unwrap();
    for (got, want) in [
        (of(&normal, 3, 2).isf_f64(1e-300), 26.143_949_817_475_696),
        (
            of(&normal, 3, 2).quantile_f64(1e-20),
            -6.445_171_127_797_792,
        ),
        (
            of(&beta, 10, 3).quantile_f64(1e-20),
            8.532_681_905_975_692e-5,
        ),
        (
            of(&weibull, 100, 50).quantile_f64(1e-300),
            5.128_159_747_443_92e-4,
        ),
        (of(&t3, 5, 5).isf_f64(1e-100), 3.806_012_861_575_205_4e33),
    ] {
        let got = got.unwrap();
        assert!(rel(got, want) < 1e-15, "{got:e} for {want:e}");
    }
}

/// The least of a million exponential draws is exponential with a million times the rate,
/// and the median of the middle draw of a symmetric law is its centre.
///
/// Oracle: exact, `−ln(q)/10⁶` and `−ln(1 − p)/10⁶` (`ln 10³⁰⁰ = 690.7755278982137`); the
/// symmetry.
#[test]
fn quantiles_of_order_statistics_with_an_exact_answer() {
    let ctx = Context::new();
    let e = minimum_of(&Distribution::exponential(ctx.int(1)), 1_000_000).unwrap();
    assert!(rel(e.isf_f64(1e-300).unwrap(), 690.775_527_898_213_7e-6) < 1e-14);
    assert!(rel(e.quantile_f64(1e-20).unwrap(), 1e-26) < 1e-14);
    assert!(rel(e.quantile_f64(1e-300).unwrap(), 1e-306) < 1e-14);
    let t = order_statistic(&Distribution::student_t(ctx.int(3)), 5, 3).unwrap();
    assert_eq!(t.quantile_f64(0.5).unwrap(), 0.0);
    assert_eq!(t.isf_f64(0.5).unwrap(), 0.0);
}

// ── Point masses (B-C15-68) ────────────────────────────────────────────────

/// Every discrete law at the parameter value where it is the constant `m`, plain and
/// truncated so that `m` stays.  Before, `Geometric(1)` truncated to `[1, 2049]` or to
/// `[1, ∞)` had `nan` for its moments and its mgf, its order statistics too, and the
/// entropy of `Bernoulli(1)`, `Bernoulli(0)`, `Binomial(7, 0)`, … was `nan`: a sum over the
/// lattice met `0^(k−1)` in closed form.
///
/// Oracle: exact, the law is the point mass at `m`: mean `m`, variance and entropy 0,
/// `E[X³] = m³`, `E[e^(tX)] = e^(tm)`, the mass 1 at `m` and 0 beside it, every quantile `m`.
#[test]
fn laws_that_are_point_masses_plain_and_truncated() {
    let ctx = Context::new();
    let i = |n: i64| ctx.int(n);
    let third = ctx.rational(1, 3);
    let laws = [
        (Distribution::geometric(i(1)), 1_i64),
        (Distribution::bernoulli(i(0)), 0),
        (Distribution::bernoulli(i(1)), 1),
        (Distribution::binomial(i(7), i(0)), 0),
        (Distribution::binomial(i(7), i(1)), 7),
        (Distribution::binomial(i(0), third), 0),
        (Distribution::negative_binomial(i(3), i(1)), 0),
        (Distribution::hypergeometric(i(9), i(9), i(4)), 4),
        (Distribution::hypergeometric(i(9), i(0), i(4)), 0),
        (Distribution::discrete_uniform(i(4), i(4)), 4),
        (Distribution::die(i(1)), 1),
    ];
    let t = ctx.rational(-1, 8);
    for (d, m) in laws {
        let cut = |lo: i64, hi: i64| d.truncated(&Support::interval(i(lo), i(hi))).unwrap();
        let on = d.truncated(&Support::half_line(i(m))).unwrap();
        for e in [
            d.clone(),
            cut(m, m + 2048),
            cut(m, m),
            cut(m - 3, m + 1),
            on,
        ] {
            assert_eq!(e.mean().eval(), i(m), "mean of {e}");
            assert_eq!(e.variance().eval(), i(0), "variance of {e}");
            assert_eq!(e.moment(3).eval(), i(m.pow(3)), "third moment of {e}");
            // `DiscreteUniform(4, 4)` answers a quotient of exponentials.
            let gap = e.mgf(&t) - (&t * i(m)).exp();
            assert_eq!(gap.is_zero(), Some(true), "mgf of {e}");
            assert_eq!(e.entropy().eval(), i(0), "entropy of {e}");
            for (k, mass, below) in [(m - 1, 0, 0), (m, 1, 1), (m + 1, 0, 1)] {
                assert_eq!(e.density(&i(k)).eval(), i(mass), "mass of {e} at {k}");
                assert_eq!(e.cdf(&i(k)).eval(), i(below), "cdf of {e} at {k}");
                assert_eq!(e.sf(&i(k)).eval(), i(1 - below), "sf of {e} at {k}");
            }
            for level in [1e-300, 0.3, 0.9] {
                assert_eq!(e.quantile_f64(level).unwrap(), m as f64, "quantile of {e}");
                assert_eq!(e.isf_f64(level).unwrap(), m as f64, "isf of {e}");
            }
        }
        assert!(
            d.truncated(&Support::interval(i(m + 1), i(m + 9))).is_err(),
            "{d} has no mass above {m}"
        );
    }
}

/// The reflected law `3 − X` of `X = Geometric(1)`: its upper quantiles were refused as
/// `nan` (`2·0·atanh(1)` in the lower tail of `X` at 0).  And a table that lists a value of
/// mass 0: its entropy was `nan`.
///
/// Oracle: exact, the constant 2; `−1·ln 1 = 0`, and `ln 2` for two values of mass ½.
#[test]
fn a_reflected_point_mass_and_a_table_with_a_mass_of_zero() {
    let ctx = Context::new();
    let i = |n: i64| ctx.int(n);
    let r = Distribution::geometric(i(1)).affine(i(-1), i(3)).unwrap();
    for level in [1e-300, 0.3, 0.9] {
        assert_eq!(r.isf_f64(level).unwrap(), 2.0);
        assert_eq!(r.quantile_f64(level).unwrap(), 2.0);
    }
    let one = Distribution::try_finite(&ctx, vec![(i(3), i(1)), (i(8), i(0))]).unwrap();
    assert_eq!(one.entropy().eval(), i(0));
    let half = ctx.rational(1, 2);
    let two =
        Distribution::try_finite(&ctx, vec![(i(3), half.clone()), (i(5), i(0)), (i(8), half)])
            .unwrap();
    assert!(rel(two.entropy().eval_f64().unwrap(), std::f64::consts::LN_2) < 1e-15);
}

// ── Huge shapes (B-C15-01, B-C15-02) ───────────────────────────────────────

/// The reports: an F law with a first parameter of 251 digits had the distribution function
/// `0.0`, `Beta(80, 10²⁴⁵)` had `1.0`, and the upper tail of `Beta(3/13, 8.65·10²⁴⁵)` was
/// `4.87·10⁻⁶` for about 0.94.  On the base of this block these values are right; this
/// test holds them.
///
/// Oracle: two methods in mpmath at 400 digits, which agree to 20 digits (its `betainc` is
/// not used, being unreliable there): the finite sum for an integer shape,
/// `I_z(a, 7) = z^a Σ_{j<7} (a)_j/j!·(1−z)^j`, and the gamma limit `Q(7, 7/x)`:
/// `3.2519490036148300174e-260`; `1 − (1−x)^b Σ_{j<80} (b)_j/j!·x^j` and `P(80, 100)`:
/// `0.98254867748372457001`; the power series of `P(3/13, 10⁻⁶)` and `gammainc`:
/// `0.95470325897368433091`.
#[test]
fn distribution_functions_at_shapes_near_the_largest_double() {
    let ctx = Context::new();
    let d1 = ctx.int(437) * ctx.int(10).powi(248) + ctx.int(12_345_678_901_234_567);
    let f = Distribution::f_distribution(d1, ctx.int(14));
    let x = ctx.rational(11_118_282_824, 1_000_000_000_000);
    let got = f.cdf(&x).eval_f64().unwrap();
    assert!(rel(got, 3.251_949_003_614_83e-260) < 1e-14, "{got:e}");

    let b = ctx.int(10).powi(245);
    let got = Distribution::beta(ctx.int(80), b.clone())
        .cdf(&(ctx.int(100) / &b))
        .eval_f64()
        .unwrap();
    assert!(rel(got, 0.982_548_677_483_724_6) < 1e-15, "{got:e}");

    let b = ctx.int(865) * ctx.int(10).powi(243);
    let got = Distribution::beta(ctx.rational(3, 13), b.clone())
        .sf(&(ctx.rational(1, 1_000_000) / &b))
        .eval_f64()
        .unwrap();
    assert!(rel(got, 0.954_703_258_973_684_3) < 1e-15, "{got:e}");
}

/// Shapes whose sum is no double are refused.  Before, the evaluation went on with an
/// infinite estimate of its guard bits: at the mean of `Beta(4.37·10³⁰⁸, 14)` the distribution
/// function was `1.0` and the survival function `0.5355…`, and
/// `FDistribution(4.37·10⁴⁰⁰, 1).cdf(1/2)` was `0.13193440…`.
///
/// Oracle: exact, the two tails sum to 1; and the gamma limit of the F law,
/// `Q(1/2, 1) = erfc(1) = 0.1572992…` (mpmath) for `P(1/χ²₁ ≤ 1/2)`, so neither value stood.
#[test]
fn shapes_beyond_the_doubles_are_refused() {
    let ctx = Context::new();
    let a = ctx.int(437) * ctx.int(10).powi(306);
    let d = Distribution::beta(a.clone(), ctx.int(14));
    let mean = ctx.one() - ctx.int(14) / &a;
    assert!(d.cdf(&mean).eval_f64().is_err());
    assert!(d.sf(&mean).eval_f64().is_err());
    let f = Distribution::f_distribution(ctx.int(437) * ctx.int(10).powi(398), ctx.int(1));
    let half = ctx.rational(1, 2);
    assert!(f.cdf(&half).eval_f64().is_err());
    assert!(f.cdf(&half).eval_decimal(20).is_err());
}

// ── Quantiles among the smallest doubles (B-C15-44) ────────────────────────

/// The search stopped at an absolute tolerance of the least normal double, `2.2·10⁻³⁰⁸`, as
/// wide as the range the root lies in: the cube of `Beta(1/100, 500)` at the level 1/10 was
/// `1.925e-308`, and of `99.9 % Gamma(1/1000, 10⁵⁰) + 0.1 % N(0, 1)` the lower quartile was
/// `1.26e-308`, where the distribution function is 0.439.
///
/// Oracle: mpmath at 120 digits.  The cube: bisection of `betainc(1/100, 500, 0, y^(1/3))`,
/// `1.4554572727296061e-309`.  The mixture: at the least positive double, `5e-324`, the
/// distribution function is already 0.42 (`gammainc(1/1000, 0, x/10⁵⁰, regularized=True)`), so
/// that is the least double at which it reaches 1/4.
#[test]
fn quantiles_among_the_smallest_doubles_meet_their_level() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let cube = Distribution::beta(ctx.rational(1, 100), ctx.int(500))
        .transformed(&x, &x.powi(3))
        .unwrap();
    for got in [cube.quantile_f64(0.1), cube.isf_f64(0.9)] {
        // A subnormal of 48 bits.
        let got = got.unwrap();
        assert!(rel(got, 1.455_457_272_729_606e-309) < 1e-12, "{got:e}");
    }
    let gamma = Distribution::gamma(ctx.rational(1, 1000), ctx.int(10).powi(50));
    let normal = Distribution::normal(ctx.int(0), ctx.int(1));
    let mix = Distribution::mixture(&[
        (ctx.rational(999, 1000), gamma),
        (ctx.rational(1, 1000), normal),
    ])
    .unwrap();
    assert_eq!(mix.quantile_f64(0.25).unwrap(), f64::from_bits(1));
}

// ── Densities outside the support (B-C15-03) ───────────────────────────────

/// A density is 0 outside the support.  Before, the formula of the support was returned at
/// every number: `Uniform(0, 1)` under `exp((x − 1/10)³)`, whose values are at least
/// `e^(−1/1000)`, had the density `0.851` at `1/2`; `Exponential(2)` had `2·e²` at `−1`,
/// `DiscreteUniform(1, 6)` the mass `1/6` at 7 and at `5/2`.
///
/// Oracle: exact, the supports; inside, the change of variables: the density of `e^U` at 2 is
/// `1/2`, of `U²` at 1/4 it is 1.
#[test]
fn a_density_is_zero_outside_the_support() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let q = |a: i64, b: i64| ctx.rational(a, b);
    let zero = ctx.zero();
    let u = Distribution::uniform(ctx.int(0), ctx.int(1));
    let g = u.transformed(&x, &(&x - q(1, 10)).powi(3).exp()).unwrap();
    for v in [q(1, 2), q(-1, 1), q(0, 1), q(3, 1), ctx.pi()] {
        assert_eq!(g.density(&v), zero, "at {v}");
    }
    let e = u.transformed(&x, &x.exp()).unwrap();
    assert_eq!(e.density(&q(1, 2)), zero);
    assert_eq!(e.density(&ctx.int(3)), zero);
    assert_eq!(e.density(&ctx.int(2)).eval(), q(1, 2));
    let s = u.transformed(&x, &x.powi(2)).unwrap();
    assert_eq!(s.density(&q(-1, 4)), zero);
    assert_eq!(s.density(&q(1, 4)).eval(), ctx.one());

    assert_eq!(
        Distribution::exponential(ctx.int(2)).density(&ctx.int(-1)),
        zero
    );
    let die = Distribution::discrete_uniform(ctx.int(1), ctx.int(6));
    assert_eq!(die.density(&ctx.int(7)), zero);
    assert_eq!(die.density(&q(5, 2)), zero);
    assert_eq!(die.density(&ctx.int(6)).eval(), q(1, 6));
    let cut = Distribution::normal(ctx.int(0), ctx.int(1))
        .truncated(&Support::interval(ctx.int(1), ctx.int(3)))
        .unwrap();
    assert_eq!(cut.density(&ctx.int(0)), zero);
    assert_eq!(
        order_statistic(&u, 3, 2).unwrap().density(&ctx.int(2)),
        zero
    );
    // An excluded end is outside: `tanh X < 1` (the formula has a pole there).
    let tanh = Distribution::exponential(ctx.int(1))
        .transformed(&x, &x.tanh())
        .unwrap();
    assert_eq!(tanh.density(&ctx.one()), zero);
}

// ── A reflected lattice law (found merging the block) ─────────────────────

/// `−X` and `−X − 3` for a lattice law `X` on `0, 1, …` whose mean is below 1/2.  The search for a
/// quantile starts at the mean, which is the upper end of the image; there the tail of `X` was read
/// at `−1`, outside its support.  For a Poisson law every quantile was that upper end (`0` for
/// the level `10⁻⁵` below), wrong in 0.60.0 and 0.60.1; a negative binomial law was refused
/// ("betainc_regularized: the integral diverges at 0").  Fuzz input `crash-c7c4707e354e`, check
/// `quantile`: `−X − 3`, `X ~ Poisson(√5/6)`, had `−3` at the level `2⁻¹⁶`.
///
/// Oracle: scipy 1.18.1, the largest `k` with `poisson(0.49).sf(k − 1) ≥ p` (`nbinom(3, 0.99)`,
/// `nbinom(5/2, 0.99)`), and the smallest `k` with `cdf(k) > 0.999`.
#[test]
fn quantiles_of_a_reflected_lattice_law_with_a_small_mean() {
    let ctx = Context::new();
    let q = |a: i64, b: i64| ctx.rational(a, b);
    let (minus, zero) = (ctx.int(-1), ctx.zero());
    let laws = [
        (
            Distribution::poisson(q(49, 100)),
            [-1.0, -6.0, -146.0],
            -4.0,
        ),
        (Distribution::poisson(q(3, 8)), [-1.0, -5.0, -139.0], -3.0),
        (
            Distribution::negative_binomial(ctx.int(3), q(99, 100)),
            [0.0, -2.0, -152.0],
            -1.0,
        ),
        (
            Distribution::negative_binomial(q(5, 2), q(99, 100)),
            [0.0, -2.0, -151.0],
            -1.0,
        ),
    ];
    for (law, quantiles, upper) in &laws {
        let y = law.affine(minus.clone(), zero.clone()).unwrap();
        for (level, want) in [0.2, 1e-5, 1e-300].into_iter().zip(quantiles) {
            assert_eq!(y.quantile_f64(level).unwrap(), *want, "{y} at {level:e}");
        }
        assert_eq!(y.isf_f64(0.999).unwrap(), *upper, "{y}, upper level 0.999");
    }
    let y = Distribution::poisson(q(1, 6) * ctx.int(5).sqrt())
        .affine(minus, ctx.int(-3))
        .unwrap();
    assert_eq!(y.quantile_f64(1.0 / 65536.0).unwrap(), -8.0);
}

/// The masses of a table at its values do not each form the list of the values: `transformed` and the
/// order statistics ask for one per value.  In a draft of 0.61.0 the new question "is the number
/// outside the support?" did so, and `X²` of a table of 3,000 values took 0.56 s in a release build
/// (0.60.1: 0.14 s; now 0.01 s); `transformed` of `Die(100000)` was 1.5 times slower than in 0.60.1
/// (fuzz input `slow-unit-ebefca73e6e7`).
///
/// Oracle: exact masses `2k/(m(m + 1))` at `3k/2`; the time.
#[test]
fn the_masses_of_a_table_are_read_without_listing_its_values() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let m = 3000;
    let table = (1..=m)
        .map(|k| (ctx.rational(3 * k, 2), ctx.rational(2 * k, m * (m + 1))))
        .collect();
    let d = Distribution::try_finite(&ctx, table).unwrap();
    let timer = CpuTimer::start();
    let square = d.transformed(&x, &x.powi(2)).unwrap();
    timer.assert_within(Duration::from_secs(4), "the square of a table");
    assert_eq!(
        square.density(&ctx.int(9)).eval(),
        ctx.rational(4, m * (m + 1))
    );
    assert_eq!(d.density(&ctx.int(4)).eval(), ctx.zero());
    let y = d.affine(ctx.int(-1), ctx.int(2)).unwrap();
    assert_eq!(y.density(&ctx.int(-1)).eval(), ctx.rational(4, m * (m + 1)));
    assert_eq!(y.density(&ctx.int(0)).eval(), ctx.zero());
}

/// What stays: the formula of the support for a symbol, the formula where the parameters
/// leave the support open, and the one-sided limit at a finite end of a density.
///
/// Oracle: the documented contract of `Distribution::density`; `scipy.stats.f(1, 5).pdf(0) =
/// inf`, `scipy.stats.expon.pdf(0) = 1`.
#[test]
fn a_density_with_a_symbol_is_the_formula_of_the_support() {
    let ctx = Context::new();
    let (x, a) = (ctx.symbol("x"), ctx.symbol("a"));
    let u = Distribution::uniform(ctx.int(0), ctx.int(2));
    assert_eq!(u.density(&x), ctx.rational(1, 2));
    let open = Distribution::uniform(ctx.int(0), a.clone());
    assert_eq!(open.density(&ctx.int(3)).eval(), (ctx.one() / &a).eval());
    assert_eq!(open.density(&ctx.int(-3)), ctx.zero());
    let zero = ctx.zero();
    assert_eq!(
        Distribution::exponential(ctx.int(1)).density(&zero).eval(),
        ctx.one()
    );
    let f = Distribution::f_distribution(ctx.int(1), ctx.int(5));
    assert_eq!(f.density(&zero), ctx.infinity());
}

// ── Tables beside a lattice, equal values, values of probability 0 ─────────

/// ½ DiscreteUniform(1, 3) + ½ {5/2: ½, 8: ½}.
fn die_and_table(ctx: &Context) -> Distribution {
    let table = vec![
        (ctx.rational(5, 2), ctx.rational(1, 2)),
        (ctx.int(8), ctx.rational(1, 2)),
    ];
    let half = ctx.rational(1, 2);
    Distribution::mixture(&[
        (
            half.clone(),
            Distribution::discrete_uniform(ctx.int(1), ctx.int(3)),
        ),
        (half, Distribution::try_finite(ctx, table).unwrap()),
    ])
    .unwrap()
}

/// `[lo, hi]`, an infinite end left out.
fn closed(ctx: &Context, lo: Option<Ex>, hi: Option<Ex>) -> Piece {
    let kind = match (&lo, &hi) {
        (Some(_), Some(_)) => IntervalKind::Closed,
        (Some(_), None) => IntervalKind::RightOpen,
        (None, Some(_)) => IntervalKind::LeftOpen,
        (None, None) => IntervalKind::Open,
    };
    Piece::Interval(Interval {
        lower: lo.unwrap_or_else(|| ctx.neg_infinity()),
        upper: hi.unwrap_or_else(|| ctx.infinity()),
        kind,
    })
}

/// The fuzz input `b268ec472555` (check `mgf`): a die beside a table whose value `7 +
/// √2/1000` has probability 0.  Before, the indicator of the die was the interval `[1, 13]`,
/// and `7 + √2/1000` had the mass `1/26` of an integer: `E[X²]` was
/// `7/13000·√2 + 1220500001/13000000 ≈ 93.885`, the variance 12.885 and the entropy 1.962.
///
/// Oracle: exact sums, `63/2 + 121/2 = 92`, `637/2 + 1331/2 = 984`, `92 − 81 = 11`; the
/// second derivative of the moment generating function at 0; the entropy
/// `(12/26)·ln 26 + (7/13)·ln(13/7)`.
#[test]
fn a_value_of_probability_zero_beside_a_die() {
    let ctx = Context::new();
    let odd = ctx.int(2).sqrt() / 1000 + 7;
    let zero = ctx.zero();
    let table = vec![
        (ctx.int(11), ctx.one()),
        (ctx.int(10), zero.clone()),
        (ctx.int(9), zero.clone()),
        (ctx.int(8), zero.clone()),
        (odd.clone(), zero.clone()),
    ];
    let half = ctx.rational(1, 2);
    let d = Distribution::mixture(&[
        (
            half.clone(),
            Distribution::discrete_uniform(ctx.int(1), ctx.int(13)),
        ),
        (half, Distribution::try_finite(&ctx, table).unwrap()),
    ])
    .unwrap();
    assert_eq!(d.moment(2), ctx.int(92));
    assert_eq!(d.moment(3), ctx.int(984));
    assert_eq!(d.variance(), ctx.int(11));
    assert_eq!(d.central_moment(2), ctx.int(11));
    assert_eq!(d.density(&odd).eval(), zero);
    assert_eq!(d.density(&ctx.int(7)).eval(), ctx.rational(1, 26));
    let t = ctx.symbol("t");
    let second = d.mgf(&t).diff(&t).diff(&t).limit(&t, &zero);
    assert_eq!(second, ctx.int(92));
    let entropy = 12.0 / 26.0 * 26f64.ln() + 7.0 / 13.0 * (13f64 / 7.0).ln();
    assert!(rel(d.entropy().eval_f64().unwrap(), entropy) < 1e-14);
}

/// The same with a value of positive probability between the integers, which needs neither
/// an irrational value nor a probability 0.  Before: `E[X²] = 335/16` for `955/48`, the mass
/// at 5/2 in the formula for a symbol `5/12` for `1/4`; conditioned on `X ≥ 2` the mean
/// 93/20 for 83/20 and no value of the distribution function; `P(−3 ≤ −X ≤ −1)` was 11/12 for 3/4; the mean of the smaller of two
/// draws `3835/1152` for `667/288`, of the larger `4181/1152` for `1421/288`; `X²` was
/// refused.
///
/// Oracle: exact enumeration of the five values, and of the 25 pairs, in rationals.
#[test]
fn every_operation_on_a_table_beside_a_die() {
    let ctx = Context::new();
    let q = |a: i64, b: i64| ctx.rational(a, b);
    let x = ctx.symbol("x");
    let d = die_and_table(&ctx);
    assert_eq!(d.mean(), q(29, 8));
    assert_eq!(d.moment(2), q(955, 48));
    assert_eq!(d.moment(3), q(4413, 32));
    assert_eq!(d.density(&x).subs(&x, &q(5, 2)).eval(), q(1, 4));
    assert_eq!(d.density(&x).subs(&x, &ctx.int(3)).eval(), q(1, 6));
    assert_eq!(d.quantile_f64(0.5).unwrap(), 2.5);

    let from = |lo: i64| {
        Support::from_pieces(
            Kind::Continuous,
            vec![closed(&ctx, Some(ctx.int(lo)), None)],
        )
    };
    let two = d.truncated(&from(2)).unwrap();
    assert_eq!(two.mean(), q(83, 20));
    assert_eq!(two.moment(2), q(947, 40));
    assert_eq!(two.cdf(&q(5, 2)).eval(), q(1, 2));
    assert_eq!(two.cdf(&ctx.int(3)).eval(), q(7, 10));
    assert_eq!(two.quantile_f64(0.5).unwrap(), 2.5);
    let three = d.truncated(&from(3)).unwrap();
    assert_eq!(three.cdf(&ctx.int(3)).eval(), q(2, 5));

    let minus = d.affine(ctx.int(-1), ctx.zero()).unwrap();
    assert_eq!(minus.moment(2), q(955, 48));
    assert_eq!(minus.moment(3), q(-4413, 32));
    let region = Support::from_pieces(
        Kind::Continuous,
        vec![closed(&ctx, Some(ctx.int(-3)), Some(ctx.int(-1)))],
    );
    assert_eq!(minus.probability_of(&region).unwrap(), q(3, 4));

    assert_eq!(d.transformed(&x, &x.powi(2)).unwrap().mean(), q(955, 48));
    let (first, last) = (minimum_of(&d, 2).unwrap(), maximum_of(&d, 2).unwrap());
    assert_eq!(first.mean(), q(667, 288));
    assert_eq!(last.mean(), q(1421, 288));
    assert_eq!(first.density(&ctx.int(3)).eval(), q(1, 9));
    assert_eq!(last.density(&q(5, 2)).eval(), q(11, 48));

    let (a, b) = (
        RandomVariable::new(&ctx, "A", d.clone()),
        RandomVariable::new(&ctx, "B", d),
    );
    let sum = a.symbol() + b.symbol();
    assert_eq!(
        symplex::stats::variance(&[&a, &b], &sum).unwrap(),
        q(1297, 96)
    );
}

/// A table beside an infinite lattice, ½ Poisson(2) + ½ {5/2: ½, 8: ½}: the masses of the
/// larger of two draws.  Before, `F(x)² − F(x − 1)²`: `0.305` at 5/2 and `0.346` at 3.
///
/// Oracle: mpmath at 30 and 50 digits, `F(x)² − F(x⁻)²`: `0.2316691040457658648674993687`
/// and `0.1143041746585333561853790231`.
#[test]
fn the_larger_of_two_draws_from_a_table_beside_a_poisson_law() {
    let ctx = Context::new();
    let half = ctx.rational(1, 2);
    let table = vec![
        (ctx.rational(5, 2), half.clone()),
        (ctx.int(8), half.clone()),
    ];
    let d = Distribution::mixture(&[
        (half.clone(), Distribution::poisson(ctx.int(2))),
        (half, Distribution::try_finite(&ctx, table).unwrap()),
    ])
    .unwrap();
    let last = maximum_of(&d, 2).unwrap();
    let at = |v: Ex| last.density(&v).eval_f64().unwrap();
    assert!(rel(at(ctx.rational(5, 2)), 0.231_669_104_045_765_86) < 1e-14);
    assert!(rel(at(ctx.int(3)), 0.114_304_174_658_533_36) < 1e-14);
}

/// One value written in two ways, in two tables and beside a die.  Before, each form was a
/// value with the mass of both: `E[e^(X/10)]` was `2.2024` for `1.5176` and the entropy `ln 4`
/// for `(3/2)·ln 2`; with `(1 + √2)² − 2√2 = 3` beside a die, `E[X²] = 73/3` for `247/12`.
///
/// Oracle: exact sums: `½e^(s/10) + ¼e^(1/10) + ¼e^(8/10)` with `s = √2 + √3`; `¼·2·ln 4 +
/// ½·ln 2`; `½·14/3 + ½·(9 + 64)/2 = 247/12`.
#[test]
fn equal_values_written_differently_are_one_value() {
    let ctx = Context::new();
    let half = ctx.rational(1, 2);
    let x = ctx.symbol("x");
    let two = |v: Ex, w: i64| {
        let table = vec![(v, half.clone()), (ctx.int(w), half.clone())];
        Distribution::try_finite(&ctx, table).unwrap()
    };
    let nested = (ctx.int(5) + 2 * ctx.int(6).sqrt()).sqrt();
    let sum = ctx.int(2).sqrt() + ctx.int(3).sqrt();
    let d = Distribution::mixture(&[(half.clone(), two(nested, 1)), (half.clone(), two(sum, 8))])
        .unwrap();
    let s = 2f64.sqrt() + 3f64.sqrt();
    let want = 0.5 * (s / 10.0).exp() + 0.25 * 0.1f64.exp() + 0.25 * 0.8f64.exp();
    let got = d.expectation(&(&x / 10).exp(), &x).eval_f64().unwrap();
    assert!(rel(got, want) < 1e-14, "{got}");
    assert!(rel(d.entropy().eval_f64().unwrap(), 1.5 * 2f64.ln()) < 1e-14);

    let root = ctx.int(2).sqrt();
    let three = (&root + 1).powi(2) - 2 * &root;
    let die = Distribution::discrete_uniform(ctx.int(1), ctx.int(3));
    let d = Distribution::mixture(&[(half.clone(), die), (half.clone(), two(three, 8))]).unwrap();
    assert_eq!(d.moment(2), ctx.rational(247, 12));
    assert_eq!(d.density(&ctx.int(3)).eval(), ctx.rational(5, 12));
}

/// A listed value of probability 0 adds nothing to an expectation, whatever the function is
/// there.  Before, `E[1/X]` of {0: 0, 1: 1} was `nan`.
///
/// Oracle: the definition, `Σ g(v)·P(X = v)` over the values the variable takes.
#[test]
fn an_expectation_leaves_out_the_values_of_probability_zero() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let table = vec![(ctx.zero(), ctx.zero()), (ctx.one(), ctx.one())];
    let d = Distribution::try_finite(&ctx, table).unwrap();
    assert_eq!(d.expectation(&x.powi(-1), &x), ctx.one());
}

/// A law conditioned on two intervals.  Before, its distribution function was the integral
/// of the inner density from `−∞` on: `P(X ≤ 5/2)` was `2.7396` for a normal law on `[0, 1] ∪
/// [2, 3]`, `P(X > 5/2) = −1.7396`, and the median 0; that of a binomial law was refused.
///
/// Oracle: mpmath at 30 and 50 digits, `ncdf` differences: `0.5278156055581575418410520`,
/// `0.9410047413545775040759095`, `0.9866027993155252891785487` at 1/2, 3/2, 5/2; for
/// `Binomial(5, 1/2)` the masses 1, 5, 10, 10 of 26.
#[test]
fn the_distribution_function_on_two_intervals() {
    let ctx = Context::new();
    let region = Support::from_pieces(
        Kind::Continuous,
        vec![
            closed(&ctx, Some(ctx.int(0)), Some(ctx.int(1))),
            closed(&ctx, Some(ctx.int(2)), Some(ctx.int(3))),
        ],
    );
    let z = Distribution::normal(ctx.int(0), ctx.int(1))
        .truncated(&region)
        .unwrap();
    let x = ctx.symbol("x");
    for (at, want) in [
        (1, 0.527_815_605_558_157_5),
        (3, 0.941_004_741_354_577_5),
        (5, 0.986_602_799_315_525_3),
    ] {
        let at = ctx.rational(at, 2);
        assert!(rel(z.cdf(&at).eval_f64().unwrap(), want) < 1e-14);
        assert!(rel(z.cdf(&x).subs(&x, &at).eval_f64().unwrap(), want) < 1e-14);
        let above = z.sf(&at).eval_f64().unwrap();
        assert!((above - (1.0 - want)).abs() < 1e-14, "{above}");
    }
    let median = z.quantile_f64(0.5).unwrap();
    assert!((z.cdf(&ctx.from_f64(median).unwrap()).eval_f64().unwrap() - 0.5).abs() < 1e-14);
    let b = Distribution::binomial(ctx.int(5), ctx.rational(1, 2))
        .truncated(&region)
        .unwrap();
    assert_eq!(b.cdf(&ctx.rational(3, 2)).eval(), ctx.rational(6, 26));
    assert_eq!(b.cdf(&ctx.int(2)).eval(), ctx.rational(16, 26));
}

// ── Truncated log-normal laws ──────────────────────────────────────────────

/// Moments of orders 1 to 4 of truncated log-normal laws.  Before, a small `σ` with `μ = ln q`
/// lost the factor `qⁿ`: the mean of `LogNormal(ln 3, 1/100)` on `[8·10⁻⁴⁵, ∞)` was `1.00005`.
/// The cause was the substitution `w = ln(x/3)` in `∫ e^(−5000·ln(x/3)²) dx`, whose
/// self-check compares to an absolute `10⁻²⁰`.
///
/// Oracle: mpmath `quad` in `u = ln x` with split points every `2σ` at 30 digits and every
/// `3σ` at 50 digits (`target/scratch/b/test_oracle.py`), the values below.
#[test]
fn moments_of_truncated_log_normal_laws() {
    let ctx = Context::new();
    let q = |a: i64, b: i64| ctx.rational(a, b);
    let ln = |a: i64, b: i64| ctx.rational(a, b).ln();
    let tiny = ctx.int(8) * ctx.int(10).powi(-45);
    let cases = [
        (
            (ln(3, 1), q(1, 100), Some(tiny), None),
            [
                3.000_150_003_750_062_5,
                9.001_800_180_012,
                27.012_152_734_160_11,
                81.064_825_926_913_38,
            ],
        ),
        (
            (ln(3, 1), q(1, 100), None, Some(ctx.int(3))),
            [
                2.976_212_669_025_458,
                8.858_161_808_306,
                26.365_672_319_057_554,
                78.478_300_764_091_92,
            ],
        ),
        (
            (-ln(3, 1), q(1, 40), Some(q(1, 3)), None),
            [
                0.340_087_939_673_846_65,
                0.115_686_474_603_814_73,
                0.039_361_856_655_352_76,
                0.013_395_894_705_478_16,
            ],
        ),
        (
            (ln(3, 2), q(1, 100), Some(ctx.int(1)), Some(ctx.int(2))),
            [
                1.500_075_001_875_031_3,
                2.250_450_045_003,
                3.376_519_091_770_013_6,
                5.066_551_620_432_086,
            ],
        ),
        (
            (q(2, 3), q(1, 2), Some(ctx.int(1)), None),
            [
                2.347_528_394_627_999,
                6.814_904_784_311_915,
                24.986_524_361_741_402,
                116.965_625_326_450_55,
            ],
        ),
        (
            (ln(3, 1), q(1, 2), Some(ctx.int(1)), Some(ctx.int(5))),
            [
                2.840_126_099_918_099,
                9.053_315_814_338_612,
                31.576_312_017_705_646,
                117.856_870_916_914_2,
            ],
        ),
    ];
    for ((mu, sigma, lo, hi), want) in cases {
        let lo = lo.unwrap_or_else(|| ctx.zero());
        let region = Support::from_pieces(Kind::Continuous, vec![closed(&ctx, Some(lo), hi)]);
        let d = Distribution::log_normal(mu, sigma)
            .truncated(&region)
            .unwrap();
        for (n, want) in (1..).zip(want) {
            let got = d.moment(n).eval_f64().unwrap();
            assert!(rel(got, want) < 1e-13, "{d}, order {n}: {got} for {want}");
        }
    }
}

/// The antiderivative behind it, at a symbol: before, `∫ e^(−5000·ln(x/3)²) dx` was a third of
/// the integral.
///
/// Oracle: its derivative at 3 is the integrand's value there, 1.
#[test]
fn the_logarithmic_substitution_keeps_its_scale() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    for (a, c) in [(5000, 3), (500, 3), (20_000, 7)] {
        let f = (-ctx.int(a) * (&x / c).ln().powi(2)).exp();
        let slope = f.integrate(&x).diff(&x).subs(&x, &ctx.int(c));
        assert!((slope.eval_f64().unwrap() - 1.0).abs() < 1e-14, "{a}, {c}");
    }
}

/// The mass of a lattice law at an irrational number.  Before, `2√2` was not decided to be no
/// integer, and the formula was read there: `1/4` for a die of four sides, `0.00985` for
/// `Geometric(4/5)` at `2 + √3`.
///
/// Oracle: the definition: no mass between the integers.
#[test]
fn a_lattice_law_has_no_mass_at_an_irrational_number() {
    let ctx = Context::new();
    let at = 2 * ctx.int(2).sqrt();
    let zero = ctx.zero();
    assert_eq!(Distribution::die(ctx.int(4)).density(&at).eval(), zero);
    let geometric = Distribution::geometric(ctx.rational(4, 5));
    let at = ctx.int(3).sqrt() + 2;
    assert_eq!(geometric.density(&at).eval(), zero);
}

/// A region given by overlapping pieces, and the one a conditioned table makes itself.
/// Before, the overlap was counted once per piece: `P(Z ∈ [0, 2] ∪ [1, 3])` was `0.6346`,
/// and ½ DiscreteUniform(1, 3) + ½ {5/2: ½, 8: ½} on `X ≥ 3/2` had the mean 93/20.
///
/// Oracle: mpmath, `ncdf(3) − ncdf(0) = 0.4986501019683699054734`; exact enumeration, `(2/6 +
/// 3/6 + 5/8 + 2)/(5/6) = 83/20`.
#[test]
fn the_overlap_of_two_pieces_counts_once() {
    let ctx = Context::new();
    let piece = |a: i64, b: i64| closed(&ctx, Some(ctx.int(a)), Some(ctx.int(b)));
    let region = Support::from_pieces(Kind::Continuous, vec![piece(0, 2), piece(1, 3)]);
    let z = Distribution::normal(ctx.int(0), ctx.int(1));
    let p = z.probability_of(&region).unwrap().eval_f64().unwrap();
    assert!(rel(p, 0.498_650_101_968_369_9) < 1e-14, "{p}");
    let half_line = closed(&ctx, Some(ctx.rational(3, 2)), None);
    let d = die_and_table(&ctx)
        .truncated(&Support::from_pieces(Kind::Continuous, vec![half_line]))
        .unwrap();
    assert_eq!(d.mean(), ctx.rational(83, 20));
    assert_eq!(d.cdf(&ctx.int(3)).eval(), ctx.rational(7, 10));
}
