//! Session 21, triage of the rows of the defect list marked UNCLEAR.
//!
//! A row that was confirmed has a switched-off test that asserts the right answer (its `#[ignore]`
//! names the row and goes away with the fix); a row that is right by now has a test that holds it.
//! "Before" is 0.62.0 (and 0.61.0, which gives the same) unless a comment says otherwise.
//! A test of a wrong value also accepts a refusal: only a value that is wrong fails it.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::Command;
use std::time::Duration;

use symplex::polysys::solve_system_ex;
use symplex::prelude::*;
use symplex::rsolve::rsolve_first_order;
use symplex::stats::Distribution;
use symplex::stats::order::order_statistic;

use crate::perf_assert::assert_fast;
use symplex::num::{Complex64, Integer, Rational};

fn exp(z: Complex64) -> Complex64 {
    z.exp()
}

fn near(z: Complex64, re: f64, im: f64) -> bool {
    (z - Complex64::new(re, im)).norm() <= 1e-9 * (1.0 + re.hypot(im))
}

fn matrix(ctx: &Context, rows: [[&str; 2]; 2]) -> Matrix {
    let row = |r: [&str; 2]| r.iter().map(|s| ctx.parse(s).unwrap()).collect();
    Matrix::new(rows.into_iter().map(row).collect()).unwrap()
}

/// Runs the test `name` of this file again in a process of its own, where `CHILD` is set, under
/// `limit` (a shell command such as `ulimit -v …`), and says whether it survived.  A stack
/// overflow and a failed allocation end the process and cannot be caught.
fn survives_in_a_child(name: &str, limit: &str) -> bool {
    let exe = std::env::current_exe().unwrap();
    // Windows has no `sh` and no `ulimit`: there the test runs without the limit.
    let mut child = if cfg!(windows) {
        Command::new(exe)
    } else {
        let mut sh = Command::new("sh");
        sh.arg("-c")
            .arg(format!("{limit} exec \"$0\" \"$@\""))
            .arg(exe);
        sh
    };
    let out = child
        .args([&format!("v36_s21t_triage::{name}"), "--exact"])
        .args(["--include-ignored", "--test-threads=1"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    out.status.success()
}

const CHILD: &str = "SYMPLEX_TRIAGE_CHILD";

fn in_the_child() -> bool {
    std::env::var_os(CHILD).is_some()
}

// ── Confirmed: a wrong value ───────────────────────────────────────────────────────────────────

/// B-C01-30.  A parameter that has the name of a helper symbol is taken for the helper.
/// Before: `a(n+1) = 2·a(n) + p`, `a(0) = 1` with `p` named `__k_rsolve` was `2·2ⁿ − n − 1`, free
/// of `p`; `e^(2x) + p·eˣ = 1` with `p` named `__t_subst` had the roots of `2t² = 1`; `(1 + x)^p`
/// with `p` named `__series_u` was `1 + x + x² + x³/2`.
/// Oracle: exact arithmetic, `a(3) = 8 + 7p`; mpmath 1.3 `log((-0.7 + sqrt(4.49))/2)` =
/// -0.34322155508594396213; the binomial theorem, `1 + 5/10 + 10/100 + 10/1000` = 161/100.
#[test]
fn a_parameter_named_like_a_helper_stays_a_parameter() {
    let ctx = Context::new();
    let (n, x) = (ctx.symbol("n"), ctx.symbol("x"));
    let p = ctx.symbol("__k_rsolve");
    let a = rsolve_first_order(&ctx.int(2), &p, &n, Some(&ctx.int(1))).unwrap();
    assert_eq!(a.subs_i64(&n, 3).subs_i64(&p, 5).eval(), ctx.int(43), "{a}");

    let p = ctx.symbol("__t_subst");
    let e = ctx.parse("exp(2*x) + __t_subst*exp(x) - 1").unwrap();
    let roots = e.solve(&x).unwrap();
    let real_root = roots.iter().any(|r| {
        let r = r.subs(&p, &ctx.rational(7, 10)).eval().eval_complex64();
        r.is_ok_and(|z| near(z, -0.343_221_555_085_944, 0.0))
    });
    assert!(real_root, "{roots:?}");

    let p = ctx.symbol("__series_u");
    let s = (&x + 1).pow(&p).series(&x, &ctx.int(0), 4);
    let v = s.subs_i64(&p, 5).subs(&x, &ctx.rational(1, 10)).eval();
    assert_eq!(v, ctx.rational(161, 100), "{s}");

    // Every other helper of `solve` that had a wrong value or none: the roots are those of the
    // same equation with a parameter `a`.
    for (name, equation) in [
        ("__t_exp", "exp(2*x) + @*exp(x) - 1"),
        ("__t_half", "sin(x) + @*cos(x) - 1"),
    ] {
        let roots = |name: &str| {
            let e = ctx.parse(&equation.replace('@', name)).unwrap();
            let roots = e.solve(&x).unwrap();
            let at = |r: &Ex| r.subs(&ctx.symbol(name), &ctx.rational(7, 10)).eval();
            roots.iter().map(at).collect::<Vec<_>>()
        };
        assert_eq!(roots(name), roots("a"), "{name}");
    }
}

/// B-C05-02.  Every root that `solve` returns solves the equation.
/// Before: `i·√(x + y) = (x + y)^(−1/3)` with a positive `y` had a second root with `x + y = −1`,
/// where the sides are `−1` and `1/2 − (√3/2)i`.
/// Oracle: mpmath 1.3, `1j*sqrt(mpf(-1)) - mpf(-1)**(-mpf(1)/3)` = -1.5 + 0.866025403784438647j
/// at 30 and 60 digits; the only root is `x + y = e^(−3πi/5)`.
#[test]
fn a_root_of_two_fractional_powers_solves_the_equation() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let y = ctx.symbol_with("y", &[Assumption::Positive]).unwrap();
    let e = ctx.parse("I*sqrt(x + y) - (x + y)^(-1/3)").unwrap();
    for r in e.solve(&x).unwrap_or_default() {
        let w = (&r + &y).subs_i64(&y, 2).eval().eval_complex64().unwrap();
        let gap = Complex64::I * w.sqrt() - w.powf(-1.0 / 3.0);
        assert!(gap.norm() < 1e-9, "x + y = {w}: residual {gap}");
    }
}

/// B-C05-02, its neighbours: the wrong ones are refused, the right ones keep their roots.
/// Oracle: mpmath 1.3, principal powers; `u^(3/2)·i = u^(−1/3)` and so on by substitution.
#[test]
fn the_roots_of_two_fractional_powers_of_a_sum() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let y = ctx.symbol_with("y", &[Assumption::Positive]).unwrap();
    for (a, b, c, answered) in [
        ("3/2", "-1/3", "I", false),
        ("3/2", "-1/5", "I", false),
        ("1/2", "-1/3", "1", true),
        ("5/3", "0", "-I", true),
        ("7/3", "0", "-1", true),
    ] {
        let e = ctx.parse(&format!("({c})*(x + y)^({a}) - (x + y)^({b})"));
        let roots = e.unwrap().solve(&x);
        assert!(roots.is_ok() || !answered, "{a}, {b}, {c}: {roots:?}");
        let power = |w: Complex64, e: &str| {
            let e = ctx.parse(e).unwrap().eval().eval_complex64().unwrap();
            w.powc(e)
        };
        let factor = ctx.parse(c).unwrap().eval_complex64().unwrap();
        for r in roots.unwrap_or_default() {
            let w = (&r + &y).subs_i64(&y, 2).eval().eval_complex64().unwrap();
            let gap = factor * power(w, a) - power(w, b);
            assert!(
                gap.norm() < 1e-9,
                "{a}, {b}, {c}: x + y = {w}: residual {gap}"
            );
        }
    }
}

/// B-C05-14.  A family of empty sets is empty.
/// Before: `{(n, n) : n ∈ ℤ}`, read from JSON (no constructor builds it), was "not empty".
/// Oracle: the open interval `(n, n)` has no point.
#[test]
fn a_family_of_empty_intervals_is_not_said_to_have_a_member() {
    let ctx = Context::new();
    let n = ctx.symbol("n");
    let json =
        |e: &Ex| -> serde_json::Value { serde_json::from_str(&e.to_json().unwrap()).unwrap() };
    let is_empty = |start: &str, end: &str, kind: IntervalKind| {
        let unit = ctx.interval(&n, &(&n + 1), kind).to_json().unwrap();
        let mut body: serde_json::Value = serde_json::from_str(&unit).unwrap();
        body["start"] = json(&ctx.parse(start).unwrap());
        body["end"] = json(&ctx.parse(end).unwrap());
        let family = serde_json::json!({"type": "ImageSet", "var": json(&n), "body": body});
        let Ok(AnyExpr::Set(s)) = ctx.from_json_any(&family.to_string()) else {
            panic!("not a set: {family}");
        };
        s.is_empty()
    };
    use IntervalKind::{Closed, Open};
    assert_eq!(is_empty("n", "n", Open), Some(true));
    assert_eq!(is_empty("n + 1", "n", Closed), Some(true));
    assert_eq!(is_empty("0", "0", Open), Some(true));
    // One point each, a point for `n = 5`, and an interval for every `n`.
    assert_eq!(is_empty("n", "n", Closed), Some(false));
    assert_eq!(is_empty("3", "n - 1", Open), Some(false));
    assert_eq!(is_empty("2*n*pi", "2*n*pi + 1", Open), Some(false));
}

/// B-C05-25.  A list of solutions is complete, or the call is refused.
/// Before: `y² = 2, x²⁵⁷ + y·x + 1 = 0` had no solutions, `Ok([])`; with `x⁴⁰` all 80 are found.
/// Oracle: SymPy 1.14, the eliminant `(x²⁵⁷ + 1)² − 2x²` has degree 514 and `gcd(e, e′) = 1`, so
/// there are 514 solutions.
#[test]
fn a_system_with_514_solutions_is_not_said_to_have_fewer() {
    let ctx = Context::new();
    let eqs = ["y^2 - 2", "x^257 + y*x + 1"].map(|s| ctx.parse(s).unwrap());
    let xy = [ctx.symbol("x"), ctx.symbol("y")];
    if let Ok(v) = solve_system_ex(&eqs, &xy) {
        assert_eq!(v.len(), 514);
    }
    // One solution of multiplicity 1,040 is still found, and known to be all.
    let eqs = ["(x - 1)^26", "(y - 2)^40"].map(|s| ctx.parse(s).unwrap());
    let one = solve_system_ex(&eqs, &xy).unwrap();
    assert_eq!(one, vec![vec![ctx.int(1), ctx.int(2)]]);
}

/// B-C06-32.  A limit that was not found for one value of a parameter is not "undefined" there.
/// Before: `lim y/⌊x⌋` at `∞` was the one-case `Piecewise((0, y ≠ 0))`, `nan` at `y = 0`; so was
/// `lim y/(⌊x⌋ + 1)`, which 0.61.0 gave as 0.
/// Oracle: `0/⌊x⌋ = 0` for `x ≥ 1`; SymPy 1.14 `limit(y/floor(x), x, oo)` = 0.
#[test]
fn a_limit_covers_the_value_of_the_parameter_where_it_was_not_found() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    for f in ["y/(floor(x) + 1)", "y/floor(x)"] {
        if let Ok(l) = ctx.parse(f).unwrap().try_limit(&x, &ctx.infinity()) {
            assert_eq!(l.subs_i64(&y, 0).eval(), ctx.int(0), "{f}: {l}");
        }
    }
}

/// B-C06-32, the class: a condition on the variable that holds near the point is no condition of the
/// limit.  Before: each limit was given for the generic `y` only (`nan` at the special one); 0.61.0
/// had the first seven right.
/// Oracle: exact arithmetic at `x = 10⁶ + 1/7` and beyond; next to a finite point the step is constant
/// (`⌊x⌋ + 3 = 2` for `−1 ≤ x < 0`).
#[test]
fn a_condition_on_the_variable_is_decided_near_the_point() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    let limit = |f: &str, at: &str, dir| {
        let at = ctx.parse(at).unwrap();
        ctx.parse(f).unwrap().try_limit_dir(&x, &at, dir)
    };
    for f in [
        "y/(floor(x) + 1)",
        "y/(floor(x) + 2)",
        "y/(floor(x) - 1)",
        "y/(ceiling(x) + 1)",
        "y^2/(floor(x) + 1)",
        "y/(floor(x^2) + 1)",
        "(y + 1)/(floor(x) + 1)",
        "y/floor(x)",
        "y/ceiling(x)",
        "y/(x*floor(x))",
        "(y + 1)/floor(x)",
    ] {
        assert_eq!(limit(f, "oo", Direction::Both).unwrap(), ctx.int(0), "{f}");
    }
    for (f, at, dir, want) in [
        ("y/floor(1/x)", "0", Direction::Right, "0"),
        ("y/(floor(x) + 3)", "0", Direction::Left, "y/2"),
        ("y/(x*floor(x) + 1)", "0", Direction::Left, "y"),
        ("y/floor(x)", "0", Direction::Left, "-y"),
        ("y/floor(x)", "5/2", Direction::Both, "y/2"),
        ("0/floor(x)", "-oo", Direction::Both, "0"),
    ] {
        assert_eq!(
            limit(f, at, dir).unwrap(),
            ctx.parse(want).unwrap(),
            "{f} at {at}"
        );
    }
    // `⌊x⌋ = 0` for `0 < x < 1`: a division by 0 all the way.
    for f in ["0/floor(x)", "0/(x*floor(x))", "floor(x)/floor(x)"] {
        assert!(limit(f, "0", Direction::Right).is_err(), "{f}");
    }
    assert!(limit("0/floor(x)", "0", Direction::Both).is_err());
    // A condition on the parameter stays.
    let l = limit("x/floor(y)", "oo", Direction::Both).unwrap();
    assert_ne!(l.subs(&y, &ctx.rational(1, 2)).eval(), ctx.infinity());
}

/// B-C07-16.  The antiderivative of `f(x)·δ(g(x))` counts every root of `g`, each with `1/|g′|`.
/// Before: `∫ x·δ(2x − 1) dx` was `H(2x − 1)/2` (the definite integral over `[0, 1]` is right,
/// `1/4`); `∫ x·δ(tan x − 1) dx` was `(π/4)·H(tan x − 1)`, one root of infinitely many.
/// Oracle: SymPy 1.14 `integrate(x*DiracDelta(2*x - 1), x)` = Heaviside(x - 1/2)/4; the roots of
/// `tan x = 1` in `[0, 4]` are `π/4`, `5π/4`, with `tan′ = 2`: `(π/4 + 5π/4)/2 = 3π/4`.
#[test]
fn the_antiderivative_with_a_dirac_delta_has_every_root_with_its_weight() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    for (f, hi, want) in [
        ("x*DiracDelta(2*x - 1)", 1, 0.25),
        ("x*DiracDelta(tan(x) - 1)", 4, 2.356_194_490_192_345),
    ] {
        if let Ok(g) = ctx.parse(f).unwrap().try_integrate(&x) {
            let v = (g.subs_i64(&x, hi) - g.subs_i64(&x, 0)).eval();
            let v = v.eval_complex64().unwrap();
            assert!(near(v, want, 0.0), "{f}: {g} gives {v}, not {want}");
        }
    }
}

/// B-C07-16, the class: the antiderivative of `f·δ(g)` steps upwards by `f(r)/|g′(r)|` at each root `r`.
/// Before: `H(1 − x)` for `δ(1 − x)` (downwards), `cos(0)·H(x/3)` for a step of 3, `cos(ln 2)·H(eˣ − 2)`
/// for one of `cos(ln 2)/2`, and `H(a·x + b)/|a|`, downwards for `a < 0`.
/// Oracle: the formula in mpmath 1.3, `cos(ln 2)/2` = 0.384619450681986, `1/|e^w·(1 + w)|` at `w = W(−1/10)`
/// = 1.25913824371972897 and at `W₋₁(−1/10)` = 13.8802522132297807; the integrals of
/// `f(x)·exp(−g²/2ε²)/(ε√(2π))` for `ε = 10⁻⁵` agree to 6 digits.
#[test]
fn a_dirac_delta_integrates_to_steps_of_the_right_height() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let integral = |f: &str| ctx.parse(f).unwrap().try_integrate(&x);
    for (f, steps) in [
        ("DiracDelta(1 - x)", vec![(1.0, 1.0)]),
        ("x*DiracDelta(1 - x)", vec![(1.0, 1.0)]),
        ("x^2*DiracDelta(3 - 2*x)", vec![(1.5, 1.125)]),
        ("cos(x)*DiracDelta(x/3)", vec![(0.0, 3.0)]),
        (
            "cos(x)*DiracDelta(exp(x) - 2)",
            vec![(std::f64::consts::LN_2, 0.384_619_450_681_986)],
        ),
        ("x*DiracDelta(x^2 - 1)", vec![(-1.0, -0.5), (1.0, 0.5)]),
        // Both real branches of `W`: the roots of `x·eˣ = −1/10`.
        (
            "DiracDelta(x*exp(x) + 1/10)",
            vec![
                (-3.577_152_063_957_297, 13.880_252_213_229_78),
                (-0.111_832_559_158_962_97, 1.259_138_243_719_729),
            ],
        ),
        ("x*DiracDelta(x^2 + 1)", vec![]),
        ("DiracDelta(cosh(x))", vec![]),
        ("(Heaviside(x) + 1)*DiracDelta(2*x)", vec![(0.0, 0.75)]),
    ] {
        let g = integral(f).unwrap();
        let at = |v: f64| {
            let v = ctx.from_f64(v).unwrap();
            g.subs(&x, &v).eval().eval_complex64().unwrap()
        };
        for &(r, height) in &steps {
            let step = at(r + 1e-6) - at(r - 1e-6);
            assert!(
                (step.re - height).abs() < 1e-7 && step.im == 0.0,
                "{f}: {g} at {r}: {step}"
            );
        }
        let total: f64 = steps.iter().map(|s| s.1).sum();
        let rise = at(50.0) - at(-50.0);
        assert!((rise.re - total).abs() < 1e-7, "{f}: {g} rises by {rise}");
    }
    // For a negative `a` too.
    let g = integral("x*DiracDelta(a*x + b)").unwrap();
    let g = g
        .subs(&ctx.symbol("a"), &ctx.int(-2))
        .subs(&ctx.symbol("b"), &ctx.int(1));
    let rise = (g.subs_i64(&x, 1) - g.subs_i64(&x, 0)).eval();
    assert_eq!(rise, ctx.rational(1, 4), "{g}");
    // Infinitely many roots, a double root, no value at the root.
    for f in [
        "x*DiracDelta(tan(x) - 1)",
        "DiracDelta(sin(x))",
        "x*DiracDelta(exp(I*x) - 1)",
        "DiracDelta(x^2)",
        "x*DiracDelta(exp(x) - x - 1)",
        "DiracDelta(x)/x",
        "x*DiracDelta(x + I)",
        // A weight where the argument has no value: `cot x = 1/tan x` at `π/2`, `x²·asinh(1/x)` and
        // `exp(1/x)` at 0.
        "DiracDelta(cos(x)/sin(x))",
        "DiracDelta(x^2*asinh(1/x))",
        "DiracDelta(exp(1/x))",
        // `f` jumps at the root, and its value there is not the mean of its sides.
        "DiracDelta(x)*floor(x)",
    ] {
        assert!(integral(f).is_err(), "{f}: {:?}", integral(f));
    }
}

/// B-C09-01.  The solution of an initial-value problem solves the equation at the initial point.
/// Before: `y^(3/4) − y′ = 0`, `y(0) = −1` was `(x/4 − (1 + i)/√2)⁴`, with `y′(0) = (1 − i)/√2`
/// where `y(0)^(3/4) = (−1 + i)/√2`; the same equation as `y′ − y^(3/4) = 0` is solved rightly.
/// The three cases of the row itself (`y(5/2) = 2/3`) are right on the interval of the solution.
/// Oracle: mpmath 1.3 `mpf(-1)**(mpf(3)/4)` = -0.70710678118654752440 + 0.70710678118654752440j.
#[test]
fn an_initial_value_problem_gets_the_branch_that_solves_it() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    let ode = y.pow(&ctx.rational(3, 4)) - y.formal_diff(&x);
    let start = InitialCondition {
        order: 0,
        x: ctx.int(0),
        value: ctx.int(-1),
    };
    if let Ok(s) = ode.solve_ode_ivp(&y, &x, &[start]) {
        let slope = s.diff(&x).subs_i64(&x, 0).eval().eval_complex64().unwrap();
        let half = std::f64::consts::FRAC_1_SQRT_2;
        assert!(near(slope, -half, half), "{s}: y'(0) = {slope}");
    }
}

/// B-C09-01, the class: `y′ = c·y^p` from a negative value, written both ways round.
/// Before: with `c·y^p − y′ = 0` the slope for `p` = 2/3, 3/4, 4/5 was that of another branch.
/// Oracle: `y′(0) = c·|y(0)|^p·e^(iπp)` (the principal power).
#[test]
fn the_slope_at_the_initial_point_is_that_of_the_equation() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    for (p, q) in [(2, 3), (3, 4), (4, 5), (1, 3), (3, 5)] {
        for (start, c) in [(-1i64, 1i64), (-16, -1)] {
            for flipped in [false, true] {
                let ode = c * y.pow(&ctx.rational(p, q)) - y.formal_diff(&x);
                let ode = if flipped { -ode } else { ode };
                let ic = InitialCondition {
                    order: 0,
                    x: ctx.int(0),
                    value: ctx.int(start),
                };
                let Ok(s) = ode.solve_ode_ivp(&y, &x, &[ic]) else {
                    continue;
                };
                let slope = s.diff(&x).subs_i64(&x, 0).eval().eval_complex64().unwrap();
                let e = p as f64 / q as f64;
                let size = c as f64 * (-start as f64).powf(e);
                let (sin, cos) = (std::f64::consts::PI * e).sin_cos();
                assert!(
                    near(slope, size * cos, size * sin),
                    "{p}/{q}, {start}: {s}: {slope}"
                );
            }
        }
    }
}

/// B-C10-04.  A shift beyond `2⁶³` is not wrapped around.
/// Before: the Z-transform of `δ[n − 10¹⁹]` was `z^8446744073709551616` (`2⁶⁴ − 10¹⁹`).
/// Oracle: the definition, `Σ δ[n − k]·z^(−n) = z^(−k)`.
#[test]
fn a_shift_beyond_an_i64_is_not_wrapped() {
    let ctx = Context::new();
    let n = ctx.symbol_with("n", &[Assumption::Integer]).unwrap();
    let z = ctx.symbol("z");
    let delta = ctx.parse("DiracDelta(n - 10000000000000000000)").unwrap();
    let t = delta.z_transform(&n, &z).unwrap();
    assert_eq!(t, ctx.parse("z^(-10000000000000000000)").unwrap());
    let step = ctx.parse("Heaviside(n - 10000000000000000000)").unwrap();
    let right = ctx.parse("z^(-9999999999999999999)/(z - 1)").unwrap();
    assert_eq!(step.z_transform(&n, &z).unwrap(), right);
}

/// B-C11-15.  Two blocks with one eigenvalue written in two forms.
/// Before: `exp [[x, 1], [0, ln eˣ]]` had the corner entry `0`; and `[[Γ(x+1), 1], [0, x·Γ(x)]]`
/// had two eigenvalues of multiplicity 1.
/// Oracle: at `x = 3/2` the first matrix is a Jordan block, corner `e^(3/2)` = 4.4816890703380648
/// (mpmath 1.3); `Γ(x + 1) = x·Γ(x)` (DLMF 5.5.1).
#[test]
fn an_eigenvalue_in_two_forms_is_one_eigenvalue() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    if let Ok(e) = matrix(&ctx, [["x", "1"], ["0", "ln(exp(x))"]]).matrix_exp() {
        let corner = e.get(0, 1).subs(&x, &ctx.rational(3, 2)).eval();
        let v = corner.eval_complex64();
        let right = v
            .as_ref()
            .is_ok_and(|v| near(*v, 4.481_689_070_338_065, 0.0));
        assert!(right, "{}: {v:?}", e.get(0, 1));
    }
    let m = matrix(&ctx, [["gamma(x + 1)", "1"], ["0", "x*gamma(x)"]]);
    if let Ok(v) = m.eigenvals_with_multiplicity() {
        assert_eq!(v.iter().map(|(_, k)| *k).collect::<Vec<_>>(), [2], "{v:?}");
    }
}

/// B-C11-15, the class: the exponential of `[[a, 1], [0, b]]` with `a = b` on a part of the real line.
/// Before: the corner was 0 for the first three pairs at `x = 3/2`; the last three are different and
/// keep their value.
/// Oracle: the corner is `e^a` where `a = b` and `(e^a − e^b)/(a − b)` elsewhere, in `f64`.
#[test]
fn the_exponential_of_a_block_with_one_eigenvalue_in_two_forms() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let at = |e: &Ex| {
        let v = e.subs(&x, &ctx.rational(3, 2)).eval();
        v.eval_complex64().unwrap()
    };
    for (a, b, answers) in [
        ("x", "ln(exp(x))", false),
        ("ln(x^2)", "2*ln(x)", false),
        ("ln(x^2 + 2*x + 1)", "2*ln(x + 1)", false),
        ("ln(x)", "x", true),
        ("sqrt(x)", "x", true),
        ("sqrt(x^2 + 1)", "x", true),
    ] {
        let e = matrix(&ctx, [[a, "1"], ["0", b]]).matrix_exp();
        assert!(e.is_ok() || !answers, "{a}, {b}: {:?}", e.err());
        let Ok(e) = e else { continue };
        let (u, v) = (at(&ctx.parse(a).unwrap()), at(&ctx.parse(b).unwrap()));
        let want = if (u - v).norm() < 1e-9 {
            exp(u)
        } else {
            (exp(u) - exp(v)) / (u - v)
        };
        let corner = at(e.get(0, 1));
        assert!(
            near(corner, want.re, want.im),
            "{a}, {b}: {corner}, not {want}"
        );
    }
}

/// B-C11-16.  A pivot that is 0 on the declared domain is no pivot.
/// Before: `[[1, 1], [sin(π(n² + n)/2), 2]]` with an integer `n` had, for the eigenvalue 1, a
/// vector divided by `sin(π(n² + n)/2)`, which is 0 for every integer.
/// Oracle: `n(n + 1)/2` is an integer, so the matrix is `[[1, 1], [0, 2]]` with the vector
/// `(1, 0)`; every entry has a value at `n = 3`.
#[test]
fn an_eigenvector_has_a_value_on_the_declared_domain() {
    let ctx = Context::new();
    let n = ctx.symbol_with("n", &[Assumption::Integer]).unwrap();
    let m = matrix(&ctx, [["1", "1"], ["sin(pi*(n^2 + n)/2)", "2"]]);
    for (l, _, vectors) in m.eigenvects().unwrap_or_default() {
        for v in &vectors {
            for e in v.iter() {
                let at = e.subs_i64(&n, 3).eval().eval_complex64();
                assert!(at.is_ok(), "eigenvalue {l}: {e} at n = 3: {at:?}");
            }
        }
    }
}

/// B-C11-16, its neighbours.  An eigenvector is not divided by a quantity that is 0 on a part of
/// the declared domain.
/// Before: the vectors of `[[1, 1], [z, 2]]` (and of `[[3, 1], [z, 5]]`) had no value at the points
/// given here, where `z` is 0.
/// Oracle: `A·v = λ·v` with a vector `v ≠ 0`, in `f64` at each point.
#[test]
fn an_eigenvector_has_a_value_on_every_part_of_the_domain() {
    let (integer, real) = (Assumption::Integer, Assumption::Real);
    let half = |ctx: &Context, k: i64| ctx.rational(k, 2);
    for (z, fact, twice) in [
        ("floor(t/2) + floor((t + 1)/2) - t", integer, [6, 8, -10]),
        ("sin(pi*(t^3 - t)/6)", integer, [6, 8, -10]),
        (
            "sqrt(t^2 - 2*t + 1) + t - 1",
            Assumption::Negative,
            [-6, -1, -14],
        ),
        ("abs(t) + t", real, [6, -1, -14]),
        ("log(exp(t)) - t", real, [6, 1, -14]),
    ] {
        for (a, d) in [("1", "2"), ("3", "5")] {
            let ctx = Context::new();
            let t = ctx.symbol_with("t", &[fact]).unwrap();
            let m = matrix(&ctx, [[a, "1"], [z, d]]);
            let spaces = m.eigenvects().unwrap();
            for k in twice {
                let at = |e: &Ex| {
                    let v = e.subs(&t, &half(&ctx, k)).eval().eval_complex64();
                    v.unwrap_or_else(|_| panic!("{z}: {e} at t = {k}/2"))
                };
                for (l, _, vectors) in &spaces {
                    for v in vectors {
                        let (l, x, y) = (at(l), at(&v[(0, 0)]), at(&v[(1, 0)]));
                        let first = at(&m[(0, 0)]) * x + y - l * x;
                        let second = at(&m[(1, 0)]) * x + at(&m[(1, 1)]) * y - l * y;
                        assert!(x.norm() + y.norm() > 1e-9, "{z}: zero vector at t = {k}/2");
                        assert!(first.norm() + second.norm() < 1e-9, "{z} at t = {k}/2");
                    }
                }
            }
        }
    }
}

/// B-C11-17.  A singular matrix has no logarithm.
/// Before: `ln [[ψ(x+1) − ψ(x) − 1/x, 1], [0, 2]]` was a matrix with the logarithm of its first
/// entry, which is 0; `[[xΓ(x), xΓ(x)], [Γ(x+1), Γ(x+1)]]` (two equal columns) had one as well.
/// Oracle: `ψ(x + 1) = ψ(x) + 1/x` (DLMF 5.5.2); the determinants are 0.
#[test]
fn a_singular_matrix_has_no_logarithm() {
    let ctx = Context::new();
    for rows in [
        [["digamma(x + 1) - digamma(x) - 1/x", "1"], ["0", "2"]],
        [
            ["x*gamma(x)", "x*gamma(x)"],
            ["gamma(x + 1)", "gamma(x + 1)"],
        ],
    ] {
        let l = matrix(&ctx, rows).matrix_log();
        assert!(l.is_err(), "{rows:?}: {}", l.unwrap());
    }
    // The square root and the power of a block with such an eigenvalue divide by it.
    let zero = "digamma(x + 1) - digamma(x) - 1/x";
    let block = matrix(&ctx, [[zero, "1"], ["0", zero]]);
    assert!(block.matrix_sqrt().is_err());
    assert!(block.matrix_pow_symbolic(&ctx.symbol("n")).is_err());
    // A symbol, and functions that are not 0, are answered as before.
    for entry in ["x", "gamma(x)", "erf(x)", "exp(x) + 1"] {
        assert!(
            matrix(&ctx, [[entry, "1"], ["0", "2"]])
                .matrix_log()
                .is_ok(),
            "{entry}"
        );
    }
}

// ── Confirmed: the program stops ───────────────────────────────────────────────────────────────

/// B-C04-12.  A conversion that is too large is refused before its tables are reserved.
/// Before: `fglm` on `x¹⁰⁰ − 1, y¹⁰⁰ − 1` (dimension 10,000) reserved more than 12 GB; with less
/// memory the process is killed ("memory allocation of 640000 bytes failed").
/// Oracle: its documentation, `None` for a conversion beyond the work budget.
#[test]
#[cfg(target_os = "linux")]
fn a_term_order_conversion_that_is_too_large_is_refused() {
    use symplex::groebner::{fglm, groebner_basis};
    use symplex::multipoly::{GrevLex, Lex, MultiPoly};
    if in_the_child() {
        let one = Rational::from(1);
        let p = |e: Vec<u32>| {
            let terms = vec![(e, one.clone()), (vec![0, 0], -one.clone())];
            MultiPoly::<GrevLex>::from_terms(2, terms).unwrap()
        };
        let basis = groebner_basis(&[p(vec![100, 0]), p(vec![0, 100])]);
        assert!(fglm::<GrevLex, Lex>(&basis).is_none());
        return;
    }
    let name = "a_term_order_conversion_that_is_too_large_is_refused";
    assert!(survives_in_a_child(name, "ulimit -v 4000000;"));
}

/// B-C14-12.  A bound of 0 for the denominator does not stop the program.
/// Before: "attempt to divide by zero" in a release build, a failed `debug_assert` otherwise.
/// Oracle: its neighbour, `f64_to_ratio_approx(0.5, 0)` = `None`.
#[test]
fn a_denominator_bound_of_zero_does_not_panic() {
    use symplex::numeric::{best_rational_approx, f64_to_ratio_approx};
    assert_eq!(f64_to_ratio_approx(0.5, 0), None);
    let half = Rational::new(1, 2).unwrap();
    let r = catch_unwind(AssertUnwindSafe(|| {
        best_rational_approx(&half, &Integer::from(0))
    }));
    assert!(r.is_ok());
}

/// B-C14-12, the class: a bound below 1 is read as 1, as `Rational::best_approximation` reads it.
/// Before: a panic for each.
/// Oracle: Python 3 `Fraction(355, 113).limit_denominator(1)` = 3, `Fraction(-7, 4)` gives -2,
/// `Fraction(1, 2)` gives 0.
#[test]
fn a_denominator_bound_below_one_gives_the_nearest_integer() {
    use symplex::numeric::best_rational_approx;
    for (n, d, want) in [(355, 113, 3), (3, 1, 3), (-7, 4, -2), (1, 2, 0), (0, 1, 0)] {
        for bound in [0, -1, -1_000_000, 1] {
            let q = Rational::new(Integer::from(n), Integer::from(d)).unwrap();
            let best = best_rational_approx(&q, &Integer::from(bound));
            assert_eq!(best, Rational::from(want), "{n}/{d}, {bound}");
        }
    }
}

/// B-C18-09.  A deep expression is turned into a tree and printed for debugging.
/// Before: a stack overflow ended the process on the main thread (8 MB): `to_tree` and `{:?}` at
/// 100,000 levels; both passed at 10,000.
/// Oracle: none needed; `clone`, `==`, `drop` and `from_tree` of such trees work.
#[test]
fn a_deep_tree_is_made_and_printed() {
    if in_the_child() {
        let ctx = Context::new();
        let mut e = ctx.symbol("x");
        for _ in 0..100_000 {
            e = (e + 1).sin();
        }
        let tree = e.to_tree().unwrap();
        assert!(format!("{tree:?}").len() > 100_000);
        assert_eq!(ctx.from_tree(&tree), e);
        return;
    }
    assert!(survives_in_a_child("a_deep_tree_is_made_and_printed", ""));
}

/// B-C18-09.  The debug text of a tree is the one that `#[derive(Debug)]` wrote.
/// Oracle: the output of 0.62.0.
#[test]
fn the_debug_text_of_a_tree_is_that_of_a_derived_implementation() {
    let ctx = Context::new();
    let tree = |s: &str| ctx.parse(s).unwrap().to_tree().unwrap();
    assert_eq!(
        format!("{:?}", tree("sin(x)^2")),
        "Pow { base: Sin { arg: Symbol { name: \"x\" } }, exp: Num { numer: \"2\", denom: \"1\" } }"
    );
    assert_eq!(
        format!("{:#?}", tree("besselj(0, pi)")),
        "Apply {\n    name: \"besselj\",\n    args: [\n        Num {\n            numer: \"0\",\n            \
         denom: \"1\",\n        },\n        Pi,\n    ],\n}"
    );
}

/// B-C18-12, the part of B-C18-09 that was left.  A deep formula is written as JSON.
/// Before: `to_json` of 1,000,000 levels overflowed a stack of 8 MB (a serializer of `serde` calls
/// itself for every level), and ended the process.
/// Oracle: `serde_json` for the text of the shallow ones; for the deep one its length.
#[test]
fn a_deep_tree_is_made_printed_and_written() {
    use symplex::tree::ExprTree;
    if in_the_child() {
        let ctx = Context::new();
        let mut e = ctx.symbol("x");
        for _ in 0..1_000_000 {
            e = e.sin();
        }
        let level = r#"{"type":"Sin","arg":}"#.len();
        let inside = r#"{"type":"Symbol","name":"x"}"#.len();
        assert_eq!(e.to_json().unwrap().len(), 1_000_000 * level + inside);
        // Through `serde` it is an error.
        let mut deeper = ctx.symbol("x").to_tree().unwrap();
        for _ in 0..1_000_000 {
            deeper = ExprTree::Sin {
                arg: Box::new(deeper),
            };
        }
        let refused = serde_json::to_string(&deeper).unwrap_err().to_string();
        assert!(refused.contains("more than 1000 levels"), "{refused}");
        return;
    }
    assert!(survives_in_a_child(
        "a_deep_tree_is_made_printed_and_written",
        ""
    ));
}

// ── Confirmed: a refusal, a slow call, words ───────────────────────────────────────────────────

/// B-C01-12.  A Gegenbauer polynomial of a finite argument that contains `∞` is written out.
/// Before: `im(gegenbauer(2, 1, atan2(oo, y)))` stayed `im(chebyshev_u(2, atan2(oo, y)))`; with
/// `atan2(1, y)` it is `4·im(atan2(1, y)²)`.
/// Oracle: `C₂⁽¹⁾(t) = U₂(t) = 4t² − 1` (DLMF 18.7.4).
#[test]
#[ignore = "B-C01-12: a polynomial is left unexpanded when its finite argument contains infinity"]
fn a_polynomial_of_a_finite_argument_with_infinity_is_expanded() {
    let ctx = Context::new();
    let e = |s: &str| ctx.parse(s).unwrap().eval();
    let left = e("im(gegenbauer(2, 1, atan2(oo, y)))");
    assert_eq!(left, e("im(4*atan2(oo, y)^2 - 1)"));
}

/// B-C01-35.  The compacted context has the settings of the original.
/// Before: with `max_evalf_precision` = 50 bits, 200 digits of `√2` are refused before `compact`
/// and given after it.
/// Oracle: the call before `compact`.
#[test]
#[ignore = "B-C01-35: compact gives the new context the standard limits"]
fn a_compacted_context_keeps_its_limits() {
    let config = EvalConfig {
        max_evalf_precision: 50,
        ..EvalConfig::default()
    };
    let ctx = Context::with_config(config);
    let e = ctx.int(2).sqrt();
    assert!(e.eval_decimal(200).is_err());
    let (_new, kept) = ctx.compact(&[e]);
    assert!(kept[0].eval_decimal(200).is_err());
}

/// B-C02-15.  A polylogarithm of high order far outside the unit circle.
/// Before: "precision exhausted: requested 20 digits, achieved 0".
/// Oracle: mpmath 1.3 `polylog(10000, -100)` = -100.0 at 30 and 60 digits.
#[test]
#[ignore = "B-C02-15: a polylogarithm of order 10000 at -100 is refused"]
fn a_polylogarithm_of_high_order_has_a_value() {
    let ctx = Context::new();
    let v = ctx.parse("polylog(10000, -100)").unwrap().eval_decimal(20);
    let v = v.unwrap().parse::<f64>().unwrap();
    assert!((v + 100.0).abs() < 1e-12, "{v}");
}

/// B-C02-16.  A Bessel function `Y` of a large order at three quarters of it.
/// Before: "not implemented: … (no uniform asymptotic expansion)", also for `Y₆₀₀₀₀(45000)`.
/// Oracle: the recurrence `Y₍ₙ₊₁₎ = (2n/x)·Yₙ − Y₍ₙ₋₁₎` upwards from mpmath 1.3 `bessely(0, x)`,
/// `bessely(1, x)` at 60 and 90 digits: -1.4048136401561528775e+11630.
#[test]
#[ignore = "B-C02-16: bessely of the order 200000 at 150000 is refused"]
fn a_bessel_function_of_a_large_order_below_it_has_a_value() {
    let ctx = Context::new();
    let v = ctx.parse("bessely(200000, 150000)").unwrap();
    let v = v.eval_decimal(15).unwrap();
    assert!(
        v.starts_with("-1.4048136401561") && v.ends_with("e11630"),
        "{v}"
    );
}

/// B-C15-21.  A probability far below the smallest double is 0.0 as a double.
/// Before: "precision exhausted" for the CDF of `Weibull(530, 34278473728)` at `2⁻³⁷`; with the
/// shape 10,000,000 it is 0.0.
/// Oracle: `1 − e^(−t)` ≤ `t` = `(2⁻³⁷/530)^34278473728`, whose log₁₀ is -4.75e11.
#[test]
#[ignore = "B-C15-21: a Weibull CDF far below the smallest double is refused in place of 0.0"]
fn a_weibull_probability_below_the_doubles_is_zero() {
    let ctx = Context::new();
    let d = Distribution::weibull(ctx.int(530), ctx.int(34_278_473_728));
    let v = d.cdf(&ctx.rational(1, 137_438_953_472)).eval_f64();
    assert_eq!(v.unwrap(), 0.0);
}

/// B-C02-22.  A Jacobi polynomial of degree 1000 is evaluated by its recurrence.
/// Before: 2.7 s in a release build (the polynomial is written out first).
/// Oracle: mpmath 1.3 `jacobi(1000, mpf(1)/3, mpf(1)/5, sqrt(2)/5)` = -0.011686883810928305701.
#[test]
#[ignore = "B-C02-22: a Jacobi polynomial of degree 1000 at a number takes 2.7 s"]
fn a_jacobi_polynomial_of_degree_1000_is_fast() {
    let ctx = Context::new();
    let e = ctx.parse("jacobi(1000, 1/3, 1/5, sqrt(2)/5)").unwrap();
    let v = assert_fast!(Duration::from_secs(2), e.eval_decimal(20));
    assert_eq!(v.unwrap(), "-0.011686883810928305701");
}

/// B-C17-02.  The compiled `ln Γ` is good to a few units in the last place.
/// Before: 89 units off at 1.517.
/// Oracle: mpmath 1.3 `loggamma(1.517)` = -0.12002750294299280872; SciPy `gammaln` is within one
/// unit.
#[test]
#[ignore = "B-C17-02: the compiled ln(gamma) is 89 units in the last place off at 1.517"]
fn the_compiled_log_gamma_is_accurate_near_its_minimum() {
    let ctx = Context::new();
    let f = ctx.parse("loggamma(x)").unwrap().compile(&["x"]).unwrap();
    let (v, want) = (f.try_call(&[1.517]).unwrap(), -0.120_027_502_942_992_8_f64);
    let unit = want.abs().next_up() - want.abs();
    assert!((v - want).abs() <= 8.0 * unit, "{v:e}, not {want:e}");
}

/// B-C03-02.  A constant that is 1 is shown as 1 by `eval`.
/// Before: `√2·√(2π)/(2√π)` stays as it is under `eval`; `simplify` gives 1.
/// Oracle: `√2·√2·√π = 2√π`.
#[test]
fn a_product_of_roots_that_is_one_is_shown_as_one() {
    let ctx = Context::new();
    let e = ctx.parse("sqrt(2)*sqrt(2*pi)/(2*sqrt(pi))").unwrap();
    assert_eq!(e.simplify(), ctx.int(1));
    assert_eq!(e.eval(), ctx.int(1));
}

// ── Right by now ───────────────────────────────────────────────────────────────────────────────

/// B-C01-31.  The derivative by something that is no symbol is left as it is.
/// Suspected: 0, from a routine that is not asked any more.
/// Oracle: the documentation of `Ex::diff` (a formal derivative).
#[test]
fn the_derivative_of_a_matrix_by_a_number_is_not_zero() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let m = matrix(&ctx, [["x^2", "x"], ["2*x", "x^3"]]);
    let q = Quaternion::new(x.clone(), x.powi(2), x.clone(), x.clone());
    for by in [ctx.int(2), &x * 2] {
        assert!(m.diff(&by).iter().all(Ex::has_unevaluated), "by {by}");
        assert!(q.diff(&by).w.has_unevaluated(), "by {by}");
    }
}

/// B-C05-03.  A factor that is infinite at the root of another is no solution.
/// Suspected: 0 times an unevaluated infinite function passes for 0.
/// Oracle: `csc 0`, `coth 0`, `cot 0` are poles; `x·cot x → 1` and `x·coth x → 1` at 0.
#[test]
fn a_root_at_a_pole_of_another_factor_is_no_root() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let solve = |s: &str| ctx.parse(s).unwrap().solve(&x);
    assert!(matches!(
        solve("x*csc(x)"),
        Err(SymplexError::NoSolution { .. })
    ));
    for f in ["x*cot(x)", "x*coth(x)"] {
        let roots = solve(f).unwrap();
        assert!(!roots.contains(&ctx.int(0)), "{f}: {roots:?}");
    }
    assert!(solve("betainc_regularized(1, 1, -1/5 - x, oo)*atan2(y - x, sqrt(2))").is_err());
}

/// B-C05-04.  The three wrong answers of the run on SymPy's solver tests in 0.47.
/// Before (0.47): solutions for `42 = 0` and `1 = 0, 2 = 0`, and `y = x + (x + ∛x)^(5/2)` for
/// `√(x + ∛x) + (x − y)^(1/5) = 0`, which solves it only where the root is 0.
/// Oracle: SymPy 1.14 `solve(42)` = [], `solve([1, 2])` = []; a principal fifth root is not a
/// negative number.
#[test]
fn the_solver_cases_that_were_wrong_in_0_47() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    assert!(ctx.int(42).solve(&x).is_err());
    let none = solve_system_ex(&[ctx.int(1), ctx.int(2)], std::slice::from_ref(&x));
    assert!(none.unwrap().is_empty());
    let e = ctx.parse("sqrt(x + cbrt(x)) + (x - y)^(1/5)").unwrap();
    assert!(e.solve(&y).is_err());
}

/// B-C05-15.  Two solves in one context do not share facts about a helper symbol.
/// Suspected: a result of an earlier call under other facts is used again (repaired in 0.60.1).
/// Oracle: the same calls in a context of their own.
#[test]
fn a_solve_does_not_depend_on_the_solve_before_it() {
    let facts: [(&str, &[Assumption]); 3] = [
        ("c", &[]),
        ("r", &[Assumption::Real]),
        ("p", &[Assumption::Positive]),
    ];
    let run = |ctx: &Context, f: &str, (name, facts): (&str, &[Assumption])| {
        let v = ctx.symbol_with(name, facts).unwrap();
        let roots = ctx.parse(&f.replace('V', name)).unwrap().solve(&v);
        format!("{roots:?}")
    };
    for f in ["exp(2*V + 1) + exp(4*V + 2) - 6", "cos(3*V) + cos(6*V)"] {
        let shared = Context::new();
        for fact in facts.into_iter().chain(facts.into_iter().rev()) {
            assert_eq!(run(&shared, f, fact), run(&Context::new(), f, fact), "{f}");
        }
    }
}

/// B-C06-08.  A limit at a branch point keeps the finite part next to the infinite one.
/// Reported: the real part of `atan` at `−i` is dropped.
/// Oracle: mpmath 1.3 `atan(mpc(1e-20, -1)) - 1j*log(mpf(1e-20))/2` =
/// 0.78539816339744830962 - 0.34657359027997265471j at 50 and 90 digits (`π/4 − i·ln(2)/2`).
#[test]
fn a_limit_at_a_branch_point_keeps_its_finite_part() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let e = ctx.parse("atan(x - I) - I*ln(x)/2").unwrap();
    let l = e.try_limit_right(&x, &ctx.int(0)).unwrap();
    let v = l.eval_complex64().unwrap();
    assert!(
        near(v, std::f64::consts::FRAC_PI_4, -0.346_573_590_279_972_65),
        "{l}"
    );
}

/// B-C06-10.  The series of `Y₀`, `K₀` and `J_{1/2}` at 0, where they are no power series.
/// Reported: infinite coefficients.  Now refused.
/// Oracle: DLMF 10.8.2 and 10.31.2 (a logarithm at 0); `J_{1/2}(x) = √(2/(πx))·sin x`.
#[test]
fn the_series_of_a_bessel_function_at_zero_has_no_infinite_coefficient() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    for (f, want) in [
        ("bessely(0, x)", -1.534_238_651_350_367),
        ("besselk(0, x)", 2.427_069_024_702_017),
        ("besselj(1/2, x)", 0.251_892_940_326_000_95),
    ] {
        if let Ok(s) = ctx.parse(f).unwrap().try_series(&x, &ctx.int(0), 4) {
            let v = s.subs(&x, &ctx.rational(1, 10)).eval().eval_f64().unwrap();
            assert!((v - want).abs() < 1e-3, "{f}: {s}");
        }
    }
}

/// B-C15-06.  Gigantic shapes are answered or refused, not computed until the memory is gone.
/// Before (up to wave 13): out of memory at 2 GB.
/// Oracle: exact, `E[X]` of `Beta(a, b)` is `a/(a + b)`.
#[test]
fn gigantic_shapes_are_answered_or_refused_at_once() {
    let ctx = Context::new();
    let w = Distribution::weibull(ctx.int(2).sqrt(), ctx.int(8_017_281_024));
    let t = ctx.int(-17_700_000_000);
    assert_fast!(Duration::from_secs(10), {
        let _ = w.mgf(&t).eval_f64();
    });
    let beta = Distribution::beta(ctx.int(2_048_458_752), ctx.int(8));
    let first = order_statistic(&beta, 1, 1).unwrap();
    assert_eq!(first.moment(1), ctx.rational(256_057_344, 256_057_345));
}

/// B-C20-02.  The scan for poles in a range with 10³⁰⁰ of them.
/// Before (0.47): "attempt to subtract with overflow" in the scan of `calculus_util.rs`.
/// Oracle: none needed, a call that returns.
#[test]
fn a_plot_over_a_huge_range_does_not_panic() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    for (f, end) in [("tan(x)", 1e300), ("1/sin(x)", 1e19)] {
        let e = ctx.parse(f).unwrap();
        assert_eq!(e.plot_data(&x, -end, end, 50).unwrap().len(), 50, "{f}");
        assert!(e.textplot(&x, -end, end).is_ok(), "{f}");
    }
}

/// B-C02-14, B-C02-18.  Values next to a number that swallows them.
/// Reported: refused.
/// Oracle: mpmath 1.3 `-erfc(38500)` = -2.3166974063904993613e-643733001;
/// `erfi(mpc(sqrt(2), 3000))` = 1.0j to 30 digits.
#[test]
fn the_error_functions_far_out_have_values() {
    let ctx = Context::new();
    let digits = |s: &str| ctx.parse(s).unwrap().eval_decimal(20).unwrap();
    assert_eq!(
        digits("erf(38500) - 1"),
        "-2.3166974063904993613e-643733001"
    );
    assert_eq!(digits("erfi(sqrt(2) + 3000*I)"), "i");
}

/// B-C02-21.  A fraction of 80,000 bits as decimals and as a double.
/// Reported: 8 s.
/// Oracle: Python `Fraction`, `3**50000 / 7**28500` = 5.8694252603139041149e-230.
#[test]
fn a_huge_fraction_is_printed_at_once() {
    let ctx = Context::new();
    let e = ctx.parse("3^50000/7^28500").unwrap();
    let v = assert_fast!(Duration::from_secs(2), (e.eval_decimal(20), e.eval_f64()));
    assert_eq!(v.0.unwrap(), "5.8694252603139041149e-230");
    assert_eq!(v.1.unwrap(), 5.869_425_260_313_904e-230);
}

/// B-C07-14.  An integral below the smallest double is 0.0 as a double.
/// Reported: refused (the value is about `8.7·10⁻⁴³²⁶⁷`).
/// Oracle: the integrand is at most `e^(−99000)`-small wherever it has mass; documented rule.
#[test]
fn a_numeric_integral_below_the_doubles_is_zero() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let e = ctx.parse("exp(3*x^(1/8) - x^(1/7) - 10^5)").unwrap();
    let v = e.integrate_numeric(&x, &ctx.int(0), &ctx.infinity());
    assert_eq!(v.unwrap(), 0.0);
}

/// B-C09-03.  A Riccati equation whose solution needs `Ei`.
/// Reported: refused.
/// Oracle: substitution, `y′ − y²/x − (3 − 2/x)·y − 1/x + 3 = 0` at `x = 13/10`, `C1 = 1/3`.
#[test]
fn a_riccati_equation_with_an_exponential_integral_is_solved() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    let rhs = ctx.parse("y^2/x + (3 - 2/x)*y + 1/x - 3").unwrap();
    let ode = y.formal_diff(&x) - &rhs;
    let s = ode.solve_riccati(&y, &x, &ctx.int(1)).unwrap();
    let s = s.subs(&ctx.symbol("C1"), &ctx.rational(1, 3));
    let gap = s.diff(&x) - rhs.subs(&y, &s);
    let gap = gap.subs(&x, &ctx.rational(13, 10)).eval();
    assert!(near(gap.eval_complex64().unwrap(), 0.0, 0.0), "{s}");
}

/// B-C15-26, B-C15-27, B-C15-66.  Slow calls of the statistics.
/// Reported: 7 s, 14 s, 5 s and more than 120 s.
/// Oracle: SciPy 1.16 `nbinom.ppf(.25, 994, .1)` = 8743, `hypergeom.ppf(.25, 90000, 8437, 85781)`
/// = 8029; exact factorial moments, `E[X⁵]` = 2.3882455352832875e20; a Student t law has no MGF.
#[test]
fn the_slow_statistics_are_fast() {
    let ctx = Context::new();
    let i = |k: i64| ctx.int(k);
    let limit = Duration::from_secs(5);
    let law = Distribution::negative_binomial(i(994), ctx.rational(1, 10));
    let q = assert_fast!(limit, law.quantile_f64(0.25));
    assert_eq!(q.unwrap(), 8743.0);
    let law = Distribution::hypergeometric(i(90_000), i(8437), i(85_781));
    let q = assert_fast!(limit, law.quantile_f64(0.25));
    assert_eq!(q.unwrap(), 8029.0);
    let law = Distribution::hypergeometric(i(50_000), i(19_531), i(30_468));
    let m = assert_fast!(limit, law.moment(5).eval_f64());
    assert_eq!(m.unwrap(), 2.388_245_535_283_287_5e20);
    let law = order_statistic(&Distribution::student_t(i(891)), 1, 1).unwrap();
    let m = assert_fast!(limit, law.mgf(&ctx.rational(1, 2)));
    assert_eq!(m, ctx.infinity());
}

/// B-C06-26, B-C11-04.  Numbers in a series and in eigenvectors are written in lowest terms.
/// Reported: `(−8)^(−3/2)` in the series of `asin(2x − 1)` at `−1`, nested fractions in vectors.
/// Oracle: `asin′(−3) = 1/√(−8) = −(√2/4)i`, times 2; `(A − λ)v = 0` by hand.
#[test]
fn numbers_in_series_and_eigenvectors_are_reduced() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let s = ctx.parse("asin(2*x - 1)").unwrap();
    let s = s.series(&x, &ctx.int(-1), 4).to_string();
    assert!(
        !s.contains("-8") && s.contains("1/2*sqrt(2)*(x + 1)*I"),
        "{s}"
    );
    let m = matrix(&ctx, [["1/2", "1/3"], ["0", "1/5"]]);
    let vectors = m.eigenvects().unwrap();
    let fifth = vectors.iter().find(|v| v.0 == ctx.rational(1, 5)).unwrap();
    assert_eq!(*fifth.2[0].get(0, 0), ctx.rational(-10, 9));
}
