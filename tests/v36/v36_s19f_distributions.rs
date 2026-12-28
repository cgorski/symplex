//! Tests of session 19, block 19 (0.61.0), lane A6: extreme quantiles of order statistics, truncated point masses, laws at huge parameters.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is the base of the block (the library code of 0.60.1), release build.

use std::time::Duration;

use symplex::prelude::*;
use symplex::stats::order::{maximum_of, minimum_of, order_statistic};
use symplex::stats::{Distribution, Support};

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
