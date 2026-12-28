//! Tests of session 19, block 19 (0.61.0), lane A3: limits and series through poles that a step function, a parameter or a constant hides.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is the base of the block (the library code of 0.60.1), release build.

use std::time::Duration;

use symplex::prelude::*;

use crate::perf_assert::{CpuTimer, assert_fast};

/// A context whose `k` is an integer, `m` a positive integer, `p` positive.
fn context() -> Context {
    let ctx = Context::new();
    let _ = ctx.symbol_with("k", &[Assumption::Integer]);
    let _ = ctx.symbol_with("m", &[Assumption::Integer, Assumption::Positive]);
    let _ = ctx.symbol_with("p", &[Assumption::Positive]);
    ctx
}

/// `limit(e, x, point, dir)`, `None` when it is refused.
fn limit(e: &str, point: &str, dir: Direction) -> Option<String> {
    let ctx = context();
    let (e, a) = (ctx.parse(e).unwrap(), ctx.parse(point).unwrap());
    e.try_limit_dir(&ctx.symbol("x"), &a, dir)
        .ok()
        .map(|v| v.to_string())
}

/// `series(e, x, point, order)`, `None` when it is refused.
fn series(e: &str, point: &str, order: u32) -> Option<String> {
    let ctx = context();
    let (e, a) = (ctx.parse(e).unwrap(), ctx.parse(point).unwrap());
    e.try_series(&ctx.symbol("x"), &a, order)
        .ok()
        .map(|v| v.to_string())
}

/// Each `(expression, limit at 0 from both sides)`.
fn check_at_zero(cases: &[(&str, &str)]) {
    for (e, want) in cases {
        assert_eq!(
            limit(e, "0", Direction::Both).as_deref(),
            Some(*want),
            "limit({e}, x, 0)"
        );
    }
}

// ── B-C06-01: a step function or an integer parameter puts a function at a pole ─

/// `Γ(⌊y⌋ − 3)` is a pole for every `y < 4`, and was the limit of `Γ(⌊y⌋ − 3 + x)`; `x·Γ(⌊y⌋ − 3)`
/// has no value there, and its limit was 0.  The answer now has its condition, for every step
/// function (`max(y, −2)` is −2 on a half-line; `H`, `Piecewise`) and every function with poles
/// at the integers `≤ 0`.
///
/// Oracle: mpmath 1.3 `gamma(-1 + 1e-9)` = −1.0e9 (`y = 2.5`: no finite limit), `gamma(2)` = 1
/// (`y = 5.5`).
#[test]
fn a_step_in_the_argument_of_gamma_gives_the_limit_with_its_condition() {
    check_at_zero(&[
        (
            "gamma(floor(y) - 3 + x)",
            "Piecewise(Gamma(floor(y) - 3) if floor(y) - 3 > 0)",
        ),
        ("x*gamma(floor(y) - 3)", "Piecewise(0 if floor(y) - 3 > 0)"),
        (
            "gamma(max(y, -2) + x)",
            "Piecewise(Gamma(max(y, -2)) if max(y, -2) + 2 != 0)",
        ),
        (
            "beta(floor(y) - 3 + x, 1/2)",
            "Piecewise(B(floor(y) - 3, 1/2) if floor(y) - 3 > 0)",
        ),
        (
            "x*polygamma(1, floor(y)) + 3",
            "Piecewise(3 if floor(y) > 0)",
        ),
        ("x*factorial(floor(y))", "Piecewise(0 if floor(y) + 1 > 0)"),
        (
            "gamma(floor(y)/2 + x)",
            "Piecewise(Gamma(1/2*floor(y)) if 1/2*floor(y) > 0)",
        ),
        (
            "x*gamma(k)*gamma(floor(y))",
            "Piecewise(0 if k > 0 & floor(y) > 0)",
        ),
    ]);
    // `sign(y) − 1` is 0 or −2 (−1 at 0): a pole for every `y`.
    assert_eq!(limit("gamma(sign(y) - 1 + x)", "0", Direction::Both), None);

    let ctx = context();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    let l = ctx
        .parse("gamma(floor(y) - 3 + x)")
        .unwrap()
        .limit(&x, &ctx.int(0));
    assert_eq!(l.subs(&y, &ctx.rational(11, 2)).eval(), ctx.int(1));
    let below = l.subs(&y, &ctx.rational(5, 2)).eval();
    assert!(below.eval_f64().is_err(), "a value at a pole: {below}");
}

/// Constants with a condition taken off the outside of an expression whose limit is not found by
/// substitution.  Before, both were refused.
///
/// Oracle: `sin(x)/x → 1`, `1/(x + 1) → 0`, and mpmath `gamma(3)` = 2: finite and nonzero for
/// `⌊y⌋ ≥ 1`.
#[test]
fn a_constant_factor_with_a_condition_keeps_the_limit_of_the_rest() {
    assert_eq!(
        limit("sin(x)/x*gamma(floor(y))", "0", Direction::Both).as_deref(),
        Some("Piecewise(Gamma(floor(y)) if floor(y) > 0)")
    );
    assert_eq!(
        limit("gamma(floor(y))/(x + 1)", "oo", Direction::Both).as_deref(),
        Some("Piecewise(0 if floor(y) > 0)")
    );
}

/// For a symbol declared an integer half of the values are poles: `limit(Γ(k + x), x, 0)` was
/// `Γ(k)`, and `limit(x·Γ(k + x), x, 0)` was `Piecewise((1, k = 0), (0, True))`.
///
/// Oracle: mpmath `1e-10*gamma(-1 + 1e-10)` = −1.00000000004 (the limit at `k = −1` is −1, not
/// 0); `harmonic(-1 + 1e-10)` = −1.0e10.
#[test]
fn an_integer_parameter_is_no_generic_point_of_gamma() {
    check_at_zero(&[
        ("gamma(k + x)", "Piecewise(Gamma(k) if k > 0)"),
        ("x*gamma(k + x)", "Piecewise(1 if k == 0, 0 if k > 0)"),
        ("harmonic(k + x)", "Piecewise(harmonic(k) if k + 1 > 0)"),
    ]);
}

/// Arguments that are never at a pole keep their plain limit: positive ones (`⌊p⌋ + 1`, `m`, `⌊y⌋²
/// + 1`), fractions (`⌊y⌋ + 1/2`, `⌊y⌋/2 + 1/4`), a generic symbol.  (Unchanged.)
///
/// Oracle: `Γ` is continuous off the integers `≤ 0` (DLMF 5.2(i)).
#[test]
fn arguments_off_the_poles_keep_their_plain_limit() {
    check_at_zero(&[
        ("gamma(floor(p) + 1 + x)", "Gamma(floor(p) + 1)"),
        ("gamma(m + x)", "Gamma(m)"),
        ("x*factorial(m)", "0"),
        ("gamma(floor(y)^2 + 1 + x)", "Gamma(floor(y)^2 + 1)"),
        ("gamma(floor(y) + 1/2 + x)", "Gamma(floor(y) + 1/2)"),
        ("gamma(floor(y)/2 + 1/4 + x)", "Gamma(1/2*floor(y) + 1/4)"),
        ("gamma(y + x)", "Gamma(y)"),
    ]);
    assert_eq!(
        limit("E1(floor(y) + 1/2 + 1/x)", "oo", Direction::Both).as_deref(),
        Some("expint(1, floor(y) + 1/2)")
    );
}

/// A divisor that a step cancels on a region: `limit(1/(x + ⌊y⌋ − 3), x, 0)` was `1/(⌊y⌋ − 3)`,
/// infinite for `3 ≤ y < 4`; the same for `sign`, and for a generic factor (`z⌊y⌋ − 3z`).  A
/// combination of integers that is never 0 is a divisor as before.
///
/// Oracle: exact arithmetic: `1/(x + 3 − 3) = 1/x` has no limit at 0; `2n − 3` is odd, `n − π`
/// irrational, `n² + 1 > 0` for every integer `n`.
#[test]
fn a_divisor_that_a_step_cancels_gives_a_condition() {
    check_at_zero(&[
        (
            "1/(x + floor(y) - 3)",
            "Piecewise(1/(floor(y) - 3) if floor(y) - 3 != 0)",
        ),
        (
            "1/(x + sign(y) - 1)",
            "Piecewise(1/(sign(y) - 1) if sign(y) - 1 != 0)",
        ),
        (
            "1/(x + z*floor(y) - 3*z)",
            "Piecewise(1/(-3*z + z*floor(y)) if -3*z + z*floor(y) != 0)",
        ),
        ("1/(x + 2*floor(y) - 3)", "1/(2*floor(y) - 3)"),
        ("1/(x + floor(y) - pi)", "1/(-pi + floor(y))"),
        ("1/(x + floor(y)^2 + 1)", "1/(floor(y)^2 + 1)"),
        ("1/(x + floor(y) + z)", "1/(z + floor(y))"),
    ]);
}

/// The expansion of a function at such a point has another form where it is a pole: `series(Γ(k +
/// x), x, 0, 2)` was `Γ(k) + x·Γ(k)·ψ(k)`, without the term in `1/x` for `k ≤ 0`, and
/// `series(Γ(⌊y⌋ − 3 + x), …)` likewise.  A constant of the input is carried along (`x·Γ(⌊y⌋)` is
/// its own expansion wherever it has a value), and a positive integer is no pole.
///
/// Oracle: DLMF 5.7.1 (`Γ(x) = 1/x − γ + …`: a term in `1/x` at `k = 0`).
#[test]
fn a_series_at_a_possible_pole_is_refused() {
    assert_eq!(series("gamma(k + x)", "0", 2), None);
    assert_eq!(series("gamma(floor(y) - 3 + x)", "0", 3), None);
    assert_eq!(series("1/(x + floor(y) - 3)", "0", 3), None);
    assert_eq!(
        series("gamma(m + x)", "0", 2).as_deref(),
        Some("x*Gamma(m)*Digamma(m) + Gamma(m)")
    );
    assert_eq!(
        series("x*gamma(floor(y))", "0", 3).as_deref(),
        Some("x*Gamma(floor(y))")
    );
    // A constant term that is 0 on a region is no obstacle.
    assert_eq!(
        series("x + sign(y) + 1", "0", 3).as_deref(),
        Some("x + sign(y) + 1")
    );
}

// ── B-C06-31: a constant at a pole is no coefficient of a series ─────────────

/// `series(x²·E₁(0), x, 0, 4)` was `x²·expint(1, 0)`; `limit` refuses such a constant since 0.60.
/// Also one-sided and at infinity.
///
/// Oracle: mpmath `e1(0)` = +inf; DLMF 8.7.3 (`γ(s, z) ~ z^s/s`: infinite at 0 for `s = −1/2`).
#[test]
fn a_constant_without_a_value_is_no_coefficient_of_a_series() {
    for e in [
        "x^2*E1(0)",
        "x^2*E1(0) + sin(x)",
        "x*lowergamma(-1/2, 0)",
        "x*betainc(-1, 1/2, 0, 1/3)",
    ] {
        assert_eq!(series(e, "0", 4), None, "{e} at 0");
        assert_eq!(series(e, "oo", 4), None, "{e} at oo");
        let ctx = context();
        let (x, zero) = (ctx.symbol("x"), ctx.int(0));
        let e = ctx.parse(e).unwrap();
        for dir in [Direction::Left, Direction::Right] {
            assert!(e.try_series_dir(&x, &zero, 4, dir).is_err(), "{e} {dir:?}");
        }
    }
    // A constant with a value is one: mpmath `e1(1)` = 0.2193839….
    assert_eq!(
        series("x^2*E1(1)", "0", 4).as_deref(),
        Some("x^2*expint(1, 1)")
    );
}

// ── B-C06-30: the incomplete beta function of two limits ─────────────────────

/// `∫ t^{a−1}(1 − t)^{b−1} dt` diverges with a limit at 0 unless `re a > 0`, at 1 unless `re b > 0`.
/// `limit(betainc(−1, −1/2, y, KroneckerDelta(3/2, x)), x, ∞)` was `betainc(−1, −1/2, y, 0)`,
/// `limit(betainc(−1, 1/2, x, 1/3), x, 0, '+')` was `betainc(−1, 1/2, 0, 1/3)`, and
/// `limit(betainc(y, 2, 0, x), x, 0)` was 0 for every `y`.
///
/// Oracle: mpmath `quad(lambda t: t**-2*(1-t)**-1.5, [e, 1/3])` = 1.0e4 at `e = 1e-4`, 1.0e8 at
/// `1e-8`.
#[test]
fn a_divergent_incomplete_beta_function_is_no_limit() {
    assert_eq!(
        limit(
            "betainc(-1, -1/2, y, KroneckerDelta(3/2, x))",
            "oo",
            Direction::Both
        ),
        None
    );
    for (e, dir) in [
        ("betainc(-1, 1/2, x, 1/3)", Direction::Right),
        ("betainc(2, -1, 1/3, 1 + x)", Direction::Left),
        ("x*betainc(-1, 1/2, 0, 1/3)", Direction::Both),
        ("x*betainc(1/2, -1/2, 1/3, 1)", Direction::Both),
    ] {
        assert_eq!(limit(e, "0", dir), None, "{e}");
    }
    let l = limit("betainc(y, 2, 0, x)", "0", Direction::Both).unwrap();
    assert!(l.starts_with("Piecewise(0 if y > 0"), "{l}");
}

/// Where the integral converges the limit is its value, as before.
///
/// Oracle: `∫₀^{1/2} 12·t(1 − t)² dt = 11/16` (exact); the integrand is continuous on the closed
/// interval of the others (`a = 1/2 > 0` at the limit 0).
#[test]
fn a_convergent_incomplete_beta_function_keeps_its_limit() {
    check_at_zero(&[
        ("betainc_regularized(2, 3, 0, 1/2 + x)", "11/16"),
        ("betainc(p, 2, 0, x)", "0"),
        ("betainc(1/2, 2, x, 1/3)", "betainc(1/2, 2, 0, 1/3)"),
        (
            "betainc(-1, 1/2, 1/4 + x, 1/2)",
            "betainc(-1, 1/2, 1/4, 1/2)",
        ),
        // (0 between equal limits: `mpmath.betainc(-1, 2, 1e-9, 1e-9)` = 0)
        ("betainc(-1, 2, x, x)", "0"),
    ]);
    assert_eq!(
        series("x - betainc(-1/2, 1/2, x, x)", "0", 4).as_deref(),
        Some("x")
    );
}

/// `Li_{1/2}(z) → ∞` as `z → 1`, although the constructors give `Li_{1/2}(1)` the continued value
/// `ζ(1/2)`: `limit(Li_{1/2}(1 − x), x, 0, '+')` was `ζ(1/2) = −1.46`.
///
/// `series(Li_{−1}(x + 1), x, 0, 4)` was a power series beginning with `ζ(−1) = −1/12`.
///
/// Oracle: DLMF 25.12.12, leading term `Γ(1/2)·(−ln z)^{−1/2}`; mpmath `polylog(0.5, 1 - 1e-8)` =
/// 1.77e4; `Li_{−1}(z) = z/(1 − z)²`, `(1 + x)/x²` at `z = 1 + x`.
#[test]
fn a_polylogarithm_at_one_is_not_its_continued_zeta_value() {
    for e in ["polylog(1/2, 1 - x)", "polylog(1/2, 1 + x)"] {
        assert_ne!(
            limit(e, "0", Direction::Right).as_deref(),
            Some("zeta(1/2)"),
            "{e}"
        );
    }
    assert_eq!(
        limit("polylog(2, 1 - x)", "0", Direction::Right).as_deref(),
        Some("1/6*pi^2")
    );
    assert_eq!(
        series("polylog(-1, x + 1)", "0", 4).as_deref(),
        Some("1/x + x^(-2)")
    );
}

// ── B-C06-29: the finite part next to an infinity in a direction with a parameter ─

/// `limit((y − 1)·Γ(0, x) + x, x, 0, '−')` was `sign(y − 1)·∞`, without the `−iπ·(y − 1)` that the
/// product alone has since 0.59; the same for every sum and product below.
///
/// Oracle: mpmath at `x = −1e-12`: `(y-1)*e1(x) + x` = −20.29 + 2.35619i at `y = 1/4` and 54.11 −
/// 6.28319i at `y = 3` (`−π(y − 1)` = 2.35619, −6.28319); `(y-1)*log(x) + x` at `y = 3`: −46.05 +
/// 6.28319i.
#[test]
fn an_infinite_limit_with_a_parameter_has_its_finite_part() {
    let ctx = context();
    let (x, y, zero) = (ctx.symbol("x"), ctx.symbol("y"), ctx.int(0));
    // (expression, the finite part at `y = 1/4` and at `y = 3` over `iπ`)
    let cases = [
        ("(y - 1)*uppergamma(0, x) + x", (3, 4), (-2, 1)),
        ("(y - 1)*uppergamma(0, x)", (3, 4), (-2, 1)),
        ("(y - 1)*uppergamma(0, x) + y + x", (3, 4), (-2, 1)),
        ("(y - 1)*ln(x) + x", (-3, 4), (2, 1)),
        ("exp(x)*(y - 1)*ln(x)", (-3, 4), (2, 1)),
        ("(y - 1)*ln(x) + (y - 1)*x", (-3, 4), (2, 1)),
        ("(y - 1)*ln(x) + ln(x)", (1, 4), (3, 1)),
    ];
    let oo = ctx.infinity();
    let i_pi = &ctx.i_unit() * &ctx.pi();
    for (e, at_quarter, at_three) in cases {
        let l = ctx
            .parse(e)
            .unwrap()
            .try_limit_left(&x, &zero)
            .unwrap_or_else(|r| panic!("{e}: {r}"));
        for (value, (n, d)) in [(ctx.rational(1, 4), at_quarter), (ctx.int(3), at_three)] {
            let got = l.subs(&y, &value).expand().eval();
            let part = &i_pi * &ctx.rational(n, d);
            let up = (&oo + &part).eval();
            let down = (&-&oo + &part).eval();
            assert!(got == up || got == down, "{e} at y = {value}: {got}");
        }
    }
    // The constant term `i` is a finite part too: `(y − 1)/x + i` was `sign(y − 1)·∞`.
    for (e, point) in [("(y - 1)/x + I", "0"), ("(y - 1)*x + I", "oo")] {
        assert_eq!(
            limit(e, point, Direction::Right).as_deref(),
            Some("sign(y - 1)*oo + I"),
            "{e}"
        );
    }
}

/// From the right everything is real and there is no finite part; the two sides differ, so there
/// is no two-sided limit.  Real parameters next to it are absorbed (`a·x + b/x + c` at ∞).
/// (Unchanged.)
///
/// Oracle: mpmath `e1(1e-12)` = 27.05 (real).
#[test]
fn a_real_infinite_limit_with_a_parameter_stays_plain() {
    let e = "(y - 1)*uppergamma(0, x) + x";
    assert_eq!(
        limit(e, "0", Direction::Right).as_deref(),
        Some("sign(y - 1)*oo")
    );
    assert_eq!(limit(e, "0", Direction::Both), None);
    assert_eq!(
        limit("a*x + b/x + c", "oo", Direction::Both).as_deref(),
        Some("sign(a)*oo")
    );
}

/// On a branch cut or not, for the sign of a parameter: `limit(x + Γ(0, r/x), x, ∞)` for a real `r`
/// was `∞ − iπ` (for every `r ≠ 0`), right for `r < 0` only.  With the sign declared it has its
/// value.
///
/// Oracle: mpmath `gammainc(0, 1e-12)` = 27.05 (real), `gammainc(0, -1e-12)` = 27.05 − 3.14159i.
#[test]
fn a_finite_part_that_depends_on_the_sign_of_a_parameter_is_not_claimed() {
    let ctx = Context::new();
    let _ = ctx.symbol_with("r", &[Assumption::Real]);
    let _ = ctx.symbol_with("p", &[Assumption::Positive]);
    let (x, oo) = (ctx.symbol("x"), ctx.infinity());
    let lim = |e: &str| ctx.parse(e).unwrap().try_limit(&x, &oo);
    for e in [
        "x + uppergamma(0, r/x)",
        "x + ln(r/x)",
        "(y - 1)*x + E1(y/x)",
    ] {
        assert!(lim(e).is_err(), "{e}: {}", lim(e).unwrap());
    }
    assert_eq!(lim("x + uppergamma(0, p/x)").unwrap(), oo);
    assert_eq!(
        lim("x + uppergamma(0, -p/x)").unwrap().to_string(),
        "-pi*I + oo"
    );
}

/// An incomplete beta function at an end point where its integral diverges has no expansion the
/// engine could find, and the pole retries, which cannot succeed, are not made.  In 0.60.1 the first
/// call was refused in 7 ms and the second had the divergent integral
/// `betainc(1/2, 0, …, 1)` in its constant term; refused through all pole retries (a draft of
/// 0.61.0) they took 1.4 s and 2.7 s in a release build, and 58 calls of the golden corpus with this
/// function were slower than before; now 0.07 s and 0.2 s.
///
/// Oracle: DLMF 8.17.1 (the integral diverges at 0 for `a ≤ 0`, at 1 for `b ≤ 0`); the time.
#[test]
fn a_series_through_a_divergent_incomplete_beta_function_is_refused_at_once() {
    let t = CpuTimer::start();
    for e in [
        "asinh(betainc_regularized(0, -1, tanh(x), 2/7))",
        "y^(-2) + betainc(1/2, 0, airyaiprime(x), 1)",
        "x*betainc_regularized(-1, -1, airybi(x), 0)",
    ] {
        assert_eq!(series(e, "0", 4), None, "{e}");
    }
    // (a debug build: 7 s, and more than a minute through the retries)
    t.assert_within(Duration::from_secs(30), "three refusals");
    // (regular at the point, and with both limits at the pole: they keep their expansions)
    assert_eq!(
        series("betainc(2, 3, 0, x)", "0", 4).as_deref(),
        Some("-2/3*x^3 + 1/2*x^2")
    );
    assert_eq!(
        series("x + betainc_regularized(0, -1/2, x, x)", "0", 4).as_deref(),
        Some("x")
    );
    // (a constant with a step next to a function: the sum of the two at 0 is undecided)
    assert_eq!(
        series("exp(x) + 1/(floor(y) - 3)", "0", 3).as_deref(),
        Some("1/2*x^2 + x + 1/(floor(y) - 3) + 1")
    );
}

/// A coefficient that is 0 on a region of its parameter gives a direction off the region only:
/// `limit(x·⌊y⌋, x, ∞)` was `sign(⌊y⌋)·∞` for every `y`, and `limit(x·δ₅ᵧ, x, ∞)` was `sign(δ₅ᵧ)·∞`
/// (0 but at `y = 5`: refused).
///
/// Oracle: exact: at `y = 1/2`, `⌊y⌋ = 0` and the function of `x` is 0, and so is its limit; at `y =
/// 2`, `δ₅ᵧ = 0`.  mpmath `floor(0.5)*e1(-1e-12)` = 0.
#[test]
fn a_coefficient_that_vanishes_on_a_region_gives_a_direction_off_it() {
    for (e, want) in [
        (
            "x*floor(y)",
            "Piecewise(sign(floor(y))*oo if floor(y) != 0)",
        ),
        (
            "x*floor(y) + I",
            "Piecewise(sign(floor(y))*oo + I if floor(y) != 0)",
        ),
        (
            "x^2*Heaviside(y + 2)",
            "Piecewise(sign(H(y + 2))*oo if H(y + 2) != 0)",
        ),
        ("x*(y - 5)", "sign(y - 5)*oo"),
        // (`im(y)` is no such coefficient for a complex `y`)
        ("x*im(y)", "sign(im(y))*oo"),
    ] {
        assert_eq!(
            limit(e, "oo", Direction::Both).as_deref(),
            Some(want),
            "{e}"
        );
    }
    assert_eq!(
        limit("floor(y)*E1(x)", "0", Direction::Left).as_deref(),
        Some("Piecewise(-floor(y)*pi*I + sign(floor(y))*oo if floor(y) != 0)")
    );
    // An imaginary factor turns the finite part with it: `i·(−iπ) = π`.
    let ctx = context();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    let l = ctx
        .parse("I*floor(y)*E1(x)")
        .unwrap()
        .try_limit_left(&x, &ctx.int(0))
        .unwrap();
    let at = l.subs(&y, &ctx.rational(5, 2)).eval();
    let want = &(&ctx.i_unit() * &ctx.infinity()) + &(&ctx.pi() * 2);
    assert_eq!(at, want.eval());
    assert_eq!(limit("x*KroneckerDelta(5, y)", "oo", Direction::Both), None);
}

/// A direction whose real and imaginary parts are not known is no licence to drop the finite part:
/// `limit(ln(x + 2)·J_{−1/2}(k − 2 + 1/x) + y − 1, x, ∞)` was `sign(J_{−1/2}(k − 2))·∞` and
/// `limit(ln Γ(−1 + 1/x)·E₁(y/2 − 1/x), x, ∞)` was `sign(E₁(y/2))·∞` (refused now).  A constant next
/// to such a direction is kept as it is; a real factor times a function on its cut, or a root of a
/// real quantity, has no finite part (`x²·K₁(k + 1/x)`, `√(x·y + 3)`, unchanged).
///
/// Oracle: mpmath at `x = 1e24`: the first at `k = −3`, `y = −2.3` has the part −3.3 (`y − 1`)
/// perpendicular to the imaginary `J_{−1/2}(−5)`; the second at `y = 0.4` has the imaginary part
/// −3.841 = `−π·E₁(0.2)`.
#[test]
fn a_direction_of_unknown_parts_does_not_drop_the_finite_part() {
    assert_eq!(
        limit(
            "LogGamma(-1 + 1/x)*expint(1, y/2 - 1/x)",
            "oo",
            Direction::Both
        ),
        None
    );
    for (e, want) in [
        (
            "ln(x + 2)*besselj(-1/2, k - 2 + 1/x) + y - 1",
            "y + sign(besselj(-1/2, k - 2))*oo - 1",
        ),
        ("x*besselj(1/3, y) + I", "sign(besselj(1/3, y))*oo + I"),
        ("x^2*besselk(1, k + 1/x)", "sign(besselk(1, k))*oo"),
        ("(x + 1)^2*Ci(k)", "sign(Ci(k))*oo"),
        ("x*(Ci(k + 1/x) + z)", "sign(z + Ci(k))*oo"),
        ("sqrt(x*y + 3)", "sign(sqrt(y))*oo"),
    ] {
        assert_eq!(
            limit(e, "oo", Direction::Both).as_deref(),
            Some(want),
            "{e}"
        );
    }
}

/// `B(a, b) = Γ(a)Γ(b)/Γ(a + b)` is 0 where `a + b` is an integer `≤ 0`, and no zero test saw it:
/// `limit(1/(x + B(⌊y⌋ + 1/2, 1/2)), x, 0)` was `1/B(⌊y⌋ + 1/2, 1/2)`, a quotient by 0 for every `y <
/// 0`, and `limit(1/(x + B(−5/2, 1/2)), x, 0)` was `1/B(−5/2, 1/2)`.  Likewise `1/Γ` at a pole:
/// `series(1/(x + 1/Γ(⌊y⌋)), x, 0, 3)` began with `Γ(⌊y⌋)`.
///
/// Oracle: DLMF 5.12.1; mpmath `beta(-2.5, 0.5)` = 0, `rgamma(-1)` = 0; `beta(1.5, 0.5)` = π/2.
#[test]
fn the_zeros_of_beta_and_of_one_over_gamma_are_no_divisors() {
    check_at_zero(&[
        (
            "1/(x + beta(floor(y) + 1/2, 1/2))",
            "Piecewise(1/B(floor(y) + 1/2, 1/2) if floor(y) + 1 > 0)",
        ),
        (
            "1/(x + beta(k + 1/2, 1/2))",
            "Piecewise(1/B(k + 1/2, 1/2) if k + 1 > 0)",
        ),
        // Off the zeros, as before.
        (
            "1/(x + beta(floor(p) + 1/2, 1/2))",
            "1/B(floor(p) + 1/2, 1/2)",
        ),
        ("1/(x + beta(y + 1/2, 1/2))", "1/B(y + 1/2, 1/2)"),
    ]);
    assert_eq!(limit("1/(x + beta(-5/2, 1/2))", "0", Direction::Both), None);
    assert_eq!(
        limit("1/(x + beta(-5/2, 1/2))", "0", Direction::Right).as_deref(),
        Some("oo")
    );
    // `1/B(−5/2, 1/2)` has no value: `x` times it was 0.
    assert_eq!(limit("x/beta(-5/2, 1/2)", "0", Direction::Both), None);
    assert_eq!(series("1/(x + 1/gamma(floor(y)))", "0", 3), None);
}

/// The search for the finite part next to a direction with parameters ends: `series(acsc(asec(y^x)),
/// x, 0, 4)` (golden case 110744, refused in 0.02 s by 0.60.1) searched it again in every quotient of
/// a derivative and did not end in 20 s while this was built; a `betainc` at a divergent end point
/// (golden case 44081) went through every retry of the series for 6 s.  The expansions stay
/// refused.
///
/// Oracle: for the first, `asec(y^0) = asec 1 = 0` and `acsc` is infinite at 0; for the second DLMF
/// 8.17.1 (`a = 0` with a limit at 0).
#[test]
fn a_series_with_a_direction_of_unknown_parts_ends() {
    use std::time::Duration;
    let ctx = context();
    let (x, zero) = (ctx.symbol("x"), ctx.int(0));
    for e in [
        "acsc(asec(y^x))",
        "x*jacobi(-1/2, -1, y, -3) - betainc_regularized(0, 3, 5*x, acos(x))",
    ] {
        let e = ctx.parse(e).unwrap();
        let s = assert_fast!(Duration::from_secs(10), e.try_series(&x, &zero, 4));
        assert!(s.is_err(), "{e}: {}", s.unwrap());
    }
}
