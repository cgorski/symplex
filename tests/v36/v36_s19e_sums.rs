//! Tests of session 19, block 19 (0.61.0), lane A5: closed forms of sums at every pair of bounds, the check of an ODE solution, deep `ExprTree`s.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is the base of the block (the library code of 0.60.1), release build.
//!
//! The oracle of the sums is the sum itself: its terms added one by one in
//! exact arithmetic, an empty range being 0 and reversed limits read with
//! Karr's convention, `Σ_{a}^{b} = −Σ_{b+1}^{a−1}` for `b < a − 1`.

use std::time::Duration;

use symplex::prelude::*;
use symplex::tree::ExprTree;

use crate::perf_assert::CpuTimer;

/// `Σ_{k=lo}^{hi} body`, term by term (`None`: a term is undefined).
fn karr_sum(ctx: &Context, body: &Ex, k: &Ex, lo: i64, hi: i64) -> Option<Ex> {
    let (from, to, sign) = if hi >= lo {
        (lo, hi, 1)
    } else {
        (hi + 1, lo - 1, -1)
    };
    let mut total = ctx.int(0);
    for j in from..=to {
        let t = body.subs_i64(k, j).eval();
        t.as_rational()?;
        total = (&total + &t).eval();
    }
    Some((&total * sign).eval())
}

/// Every pair of integers from −6 to 6 put for `m` and `n` in the closed
/// form of `Σ_{k=lo}^{hi} body`, in both orders, against [`karr_sum`]; the
/// number of pairs where the sum is defined.
fn check_all_bounds(ctx: &Context, body: &str, lo: &str, hi: &str) -> usize {
    let k = ctx.symbol("k");
    let (m, n) = (ctx.symbol("m"), ctx.symbol("n"));
    let f = ctx.parse(body).unwrap();
    let (lo, hi) = (ctx.parse(lo).unwrap(), ctx.parse(hi).unwrap());
    let s = f.summation(&k, &lo, &hi);
    assert!(!s.to_string().starts_with("Sum("), "refused: {s}");
    let at = |e: &Ex, a: i64, b: i64| e.subs_i64(&m, a).subs_i64(&n, b).eval();
    let int = |e: &Ex| i64::try_from(e.as_rational().unwrap().to_integer()).unwrap();
    let mut defined = 0;
    for a in -6..=6 {
        for b in -6..=6 {
            let (l, h) = (int(&at(&lo, a, b)), int(&at(&hi, a, b)));
            let Some(want) = karr_sum(ctx, &f, &k, l, h) else {
                continue;
            };
            defined += 1;
            assert_eq!(at(&s, a, b), want, "{body}, k = {l}..{h}: {s}");
            let other = s.subs_i64(&n, b).subs_i64(&m, a).eval();
            assert_eq!(other, want, "{body}, k = {l}..{h}, n first: {s}");
        }
    }
    defined
}

/// B-C08-01.  `Σ_{k=m}^{n} C(k + 2, k)/2ᵏ` carried the condition `n ≥ m − 1`
/// only: `nan` at `m = −1` and `m = −2`, `n = 3`, where the sum is 21/4, and
/// `−8` at `m = −6, n = −1`, where it is 0 (`C(k + 2, k) = 0` for `k < 0`).
/// Oracle: the terms added in exact arithmetic (Python `Fraction`):
/// 21/4, 21/4, 0, and 139/32 for `m = 2, n = 5`.
#[test]
fn symbolic_start_where_the_certificate_has_a_pole() {
    let ctx = Context::new();
    let k = ctx.symbol("k");
    let (m, n) = (ctx.symbol("m"), ctx.symbol("n"));
    let body = ctx.parse("binomial(k + 2, k)/2^k").unwrap();
    let s = body.summation(&k, &m, &n);
    for (a, b, want) in [
        (-1, 3, "21/4"),
        (-2, 3, "21/4"),
        (-6, -1, "0"),
        (3, 1, "-3/2"),
        (2, 5, "139/32"),
    ] {
        let v = s.subs_i64(&m, a).subs_i64(&n, b).eval();
        assert_eq!(v.to_string(), want, "m = {a}, n = {b}: {s}");
    }
    assert!(s.to_string().starts_with("Piecewise("), "{s}");
    for (lo, hi) in [("m", "n"), ("m + 1", "n"), ("m", "n - 2"), ("n", "2*n")] {
        check_all_bounds(&ctx, "binomial(k + 2, k)/2^k", lo, hi);
    }
}

/// B-C08-02.  `Σ_{k=m}^{n} k·k! = (n + 1)! − m!` was returned without a
/// condition: `zoo` for the empty sum at `m = −3, n = −4`.  It holds for `m ≥
/// 0` and is the plain closed form when that is declared.  Oracle: an empty
/// sum is 0; `Σ_{k=2}^{5} k·k! = 718`, `−Σ_{k=2}^{2} k·k! = −4`.
#[test]
fn empty_sum_below_every_defined_term() {
    let ctx = Context::new();
    let k = ctx.symbol("k");
    let (m, n) = (ctx.symbol("m"), ctx.symbol("n"));
    let body = &k * &k.factorial();
    let s = body.summation(&k, &m, &n);
    for (a, b, want) in [(-3, -4, "0"), (0, -1, "0"), (2, 5, "718"), (3, 1, "-4")] {
        let v = s.subs_i64(&m, a).subs_i64(&n, b).eval();
        assert_eq!(v.to_string(), want, "m = {a}, n = {b}: {s}");
    }
    assert!(s.to_string().contains("if m >= 0"), "{s}");
    let p = ctx
        .symbol_with("p", &[Assumption::Integer, Assumption::NonNegative])
        .unwrap();
    assert_eq!(body.summation(&k, &p, &n).to_string(), "-p! + (n + 1)!");
}

/// The same defect in the sums of rational terms: `Σ_{k=m}^{n} 1/k = H(n) −
/// H(m − 1)` was `nan` at `m = −5, n = −2` (the sum is −77/60) and for the
/// empty sum at `m = 0, n = −1`; `Σ_{k=m}^{n} 1/(k(k + 1)) = 1/m − 1/(n + 1)`
/// for the empty sum at `m = 0, n = −1`; `Σ_{k=m}^{n} 1/(k(k + 5))` at `m =
/// −4, n = −1`, where it is −5/6.  Oracle: the terms added in exact
/// arithmetic.
#[test]
fn symbolic_start_of_rational_sums() {
    let ctx = Context::new();
    let k = ctx.symbol("k");
    let (m, n) = (ctx.symbol("m"), ctx.symbol("n"));
    let value = |body: &str, a: i64, b: i64| {
        let s = ctx.parse(body).unwrap().summation(&k, &m, &n);
        s.subs_i64(&m, a).subs_i64(&n, b).eval().to_string()
    };
    assert_eq!(value("1/k", -5, -2), "-77/60");
    assert_eq!(value("1/k", 0, -1), "0");
    assert_eq!(value("1/k", 1, 4), "25/12");
    assert_eq!(value("1/(k*(k + 1))", 0, -1), "0");
    assert_eq!(value("1/(k*(k + 1))", -5, -3), "3/10");
    assert_eq!(value("1/(k*(k + 5))", -4, -1), "-5/6");
    // The one exceptional start of a telescoped sum is all it excludes.
    let s = ctx.parse("1/(k*(k + 1))").unwrap().summation(&k, &m, &n);
    assert!(s.to_string().contains("if m != 0"), "{s}");
    // A declared start settles the condition.
    let q = ctx
        .symbol_with("q", &[Assumption::Integer, Assumption::Positive])
        .unwrap();
    let s = k.powi(-1).summation(&k, &q, &n);
    assert!(!s.has_unevaluated(), "{s}");
}

/// The class: 24 terms (rational, geometric, factorial, binomial, mixed) at
/// every pair of bounds from −6 to 6.  Before, 16 of them were wrong
/// somewhere.  Oracle: the terms added in exact arithmetic ([`karr_sum`]).
#[test]
fn closed_forms_at_every_pair_of_bounds() {
    let ctx = Context::new();
    let mut defined = 0;
    for body in [
        "k^3 - 2*k",
        "1/(k + 1)",
        "1/(k*(k + 2))",
        "1/k^2",
        "(k + 3)/(k*(k + 1))",
        "1/(k^2 - 4)",
        "k*2^k",
        "k^2/3^k",
        "(-1)^k*(2*k + 1)",
        "(k - 3)*factorial(k - 3)",
        "k/factorial(k + 1)",
        "(k - 1)/factorial(k)",
        "(2*k + 1)*2^k*factorial(k)",
        "factorial(k)/factorial(k + 2)",
        "binomial(k + 1, k)*2^k",
        "binomial(k + 3, k + 1)",
        "binomial(k - 1, k - 3)*2^k",
        "binomial(2*k, k)/4^k",
        "binomial(5, k)*(-1)^k",
        "1/binomial(k + 2, k)",
        "1/binomial(k + 2, 2)",
        "k*factorial(k) + k",
        "binomial(k + 2, k)/2^k + k",
        "1/k + k*factorial(k)",
    ] {
        defined += check_all_bounds(&ctx, body, "m", "n");
    }
    assert!(defined > 2_000, "{defined}");
}

/// A numeric start below the point where a binomial begins: `Σ_{k=−6}^{n}
/// C(k + 2, k)/2ᵏ` was 8 too small at `n = −1` (`−8`; 0) and `nan` at `n =
/// −2`; `Σ_{k=−6}^{n} 1/C(k + 2, 2)` was undefined at `n = −3`, where it is
/// 8/5.  Oracle: the terms added in exact arithmetic.
#[test]
fn numeric_start_below_the_support_of_a_binomial() {
    let ctx = Context::new();
    let k = ctx.symbol("k");
    let n = ctx.symbol("n");
    let s = ctx
        .parse("binomial(k + 2, k)/2^k")
        .unwrap()
        .summation(&k, &ctx.int(-6), &n);
    for (b, want) in [(-3, "0"), (-2, "0"), (-1, "0"), (0, "1"), (3, "21/4")] {
        assert_eq!(s.subs_i64(&n, b).eval().to_string(), want, "n = {b}: {s}");
    }
    let s = ctx
        .parse("1/binomial(k + 2, 2)")
        .unwrap()
        .summation(&k, &ctx.int(-6), &n);
    for (b, want) in [(-3, "8/5"), (-4, "3/5")] {
        assert_eq!(s.subs_i64(&n, b).eval().to_string(), want, "n = {b}: {s}");
    }
    // A start far below the support still has a closed form.
    let s = ctx
        .parse("binomial(k + 2, k)/2^k")
        .unwrap()
        .summation(&k, &ctx.int(-300), &n);
    assert!(!s.to_string().starts_with("Sum("), "{s}");
    for (b, want) in [(-1, "0"), (0, "1"), (3, "21/4")] {
        assert_eq!(s.subs_i64(&n, b).eval().to_string(), want, "n = {b}: {s}");
    }
}

/// A term that contains the upper limit: `Σ_{k=1}^{n} 1/(n + k) = H(2n) −
/// H(n)` was `nan` at `n = −3`, where Karr's convention gives `1/3 + 1/4 +
/// 1/5 = 47/60`.  Oracle: exact arithmetic; `n = 4`: 533/840.
#[test]
fn term_with_the_upper_limit_in_it() {
    let ctx = Context::new();
    let k = ctx.symbol("k");
    let n = ctx.symbol("n");
    let s = (&n + &k).powi(-1).summation(&k, &ctx.int(1), &n);
    for (b, want) in [(-3, "47/60"), (-1, "1"), (4, "533/840")] {
        assert_eq!(s.subs_i64(&n, b).eval().to_string(), want, "n = {b}: {s}");
    }
}

/// An infinite sum from a symbolic start, right before too (it stays a `Sum`
/// for a symbolic `m`): the condition on a start is new in this path, and
/// `Σ_{k=m}^{∞} C(k + 2, k)/2ᵏ` must keep its value at `m = −1` and `−2`,
/// where Gosper's form has a pole.  Oracle: the terms below 0 are 0 and
/// `Σ_{k≥0} C(k + 2, 2)·xᵏ = (1 − x)^(−3)`, 8 at `x = 1/2`.
#[test]
fn infinite_sum_from_a_symbolic_start() {
    let ctx = Context::new();
    let k = ctx.symbol("k");
    let m = ctx.symbol("m");
    let body = ctx.parse("binomial(k + 2, k)/2^k").unwrap();
    let s = body.summation(&k, &m, &ctx.infinity());
    for a in [-2, -1, 0] {
        assert_eq!(s.subs_i64(&m, a).eval().to_string(), "8", "m = {a}: {s}");
    }
}

/// B-C09-02.  The hunter's Bernoulli equation `y′ + y/(x + 1) = e⁻ˣ·y⁴`
/// (class `bern2`, seeds 40 and 49): the check of the solution with
/// `sin(x²)/7` added, which is none, did not return within 8 s up to 0.52 and
/// took 4.6 s before.  Oracle: the general solution `y⁻³ = (x + 1)³·(C − 3∫
/// e⁻ˣ/(x + 1)³ dx)` of the linear equation for `y⁻³`; the perturbed formula
/// has a residual certified nonzero at a point.
#[test]
fn check_of_a_wrong_bernoulli_solution_returns() {
    let ctx = Context::new();
    let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    let dy = y.formal_diff(&x);
    let ode = &dy + &(&y / &(&x + 1)) - &(&(-&x).exp() * &y.powi(4));
    let solutions = ode.solve_ode_all(&y, &x).unwrap();
    assert!(!solutions.is_empty());
    let bump = x.powi(2).sin() / 7;
    for s in &solutions {
        assert!(ode.check_ode_solution(s, &y, &x), "{s}");
        let t = CpuTimer::start();
        assert!(!ode.check_ode_solution(&(s + &bump), &y, &x), "{s}");
        t.assert_within(Duration::from_secs(10), "the check of a wrong solution");
    }
}

/// `sin(sin(…sin(x)…))`, `depth` levels.
fn deep_tree(depth: usize) -> ExprTree {
    let mut t = ExprTree::Symbol { name: "x".into() };
    for _ in 0..depth {
        t = ExprTree::Sin { arg: Box::new(t) };
    }
    t
}

/// B-C18-03.  `Clone`, `PartialEq` and `Drop` of `ExprTree` called themselves
/// once per level: a tree of 3 million levels aborted the process with a
/// stack overflow when it was dropped or cloned on a thread with the default
/// stack.  Oracle: a copy is equal to its original, and a tree one level
/// deeper, or with another leaf, is not.
#[test]
fn deep_trees_are_cloned_compared_and_dropped() {
    const DEPTH: usize = 3_000_000;
    std::thread::spawn(|| {
        let t = deep_tree(DEPTH);
        let copy = t.clone();
        assert!(copy == t);
        let deeper = ExprTree::Sin {
            arg: Box::new(copy),
        };
        assert!(deeper != t);
        drop(deeper);
        let mut other = ExprTree::Pi;
        for _ in 0..DEPTH {
            other = ExprTree::Sin {
                arg: Box::new(other),
            };
        }
        assert!(other != t);
    })
    .join()
    .unwrap();
}

/// The hand-written `Clone` and `PartialEq` on every shape of node: a copy
/// is equal, prints the same and has the same JSON; a change in one child, in
/// the data of a node or in the order of the children is seen.  Oracle: the
/// derived `Debug` and serde's JSON, which read every field.
#[test]
fn copies_of_every_shape_of_tree_are_equal() {
    let leaf = |name: &str| ExprTree::Symbol { name: name.into() };
    let b = |name: &str| Box::new(leaf(name));
    let trees = vec![
        ExprTree::Pi,
        ExprTree::NaN,
        leaf("a"),
        leaf("b"),
        ExprTree::Num {
            numer: "1".into(),
            denom: "2".into(),
        },
        ExprTree::Num {
            numer: "1".into(),
            denom: "3".into(),
        },
        ExprTree::PhysicalConstant {
            name: "c".into(),
            value: b("a"),
        },
        ExprTree::PhysicalConstant {
            name: "h".into(),
            value: b("a"),
        },
        ExprTree::Add { terms: vec![] },
        ExprTree::Add {
            terms: vec![leaf("a"), leaf("b")],
        },
        ExprTree::Add {
            terms: vec![leaf("b"), leaf("a")],
        },
        ExprTree::Mul {
            factors: vec![leaf("a"), leaf("b")],
        },
        ExprTree::Pow {
            base: b("a"),
            exp: b("b"),
        },
        ExprTree::Pow {
            base: b("b"),
            exp: b("a"),
        },
        ExprTree::Piecewise {
            pieces: vec![(leaf("a"), ExprTree::BoolTrue), (leaf("b"), leaf("c"))],
        },
        ExprTree::Piecewise {
            pieces: vec![(leaf("a"), ExprTree::BoolTrue), (leaf("c"), leaf("b"))],
        },
        ExprTree::Apply {
            name: "f".into(),
            args: vec![leaf("a"), leaf("b")],
        },
        ExprTree::Apply {
            name: "g".into(),
            args: vec![leaf("a"), leaf("b")],
        },
        ExprTree::Interval {
            start: b("a"),
            end: b("b"),
            flags: 0,
        },
        ExprTree::Interval {
            start: b("a"),
            end: b("b"),
            flags: 1,
        },
        ExprTree::RootOf {
            poly: b("a"),
            var: None,
            index: b("b"),
        },
        ExprTree::RootOf {
            poly: b("a"),
            var: Some(b("b")),
            index: b("c"),
        },
        ExprTree::Sum {
            body: b("a"),
            var: b("b"),
            lower: b("c"),
            upper: b("d"),
        },
        ExprTree::Sum {
            body: b("a"),
            var: b("b"),
            lower: b("d"),
            upper: b("c"),
        },
    ];
    for (i, t) in trees.iter().enumerate() {
        let copy = t.clone();
        assert_eq!(format!("{copy:?}"), format!("{t:?}"));
        assert_eq!(
            serde_json::to_string(&copy).unwrap(),
            serde_json::to_string(t).unwrap()
        );
        for (j, u) in trees.iter().enumerate() {
            assert_eq!(copy == *u, i == j, "{copy:?} and {u:?}");
        }
    }
    // All of them below one node.
    let all = ExprTree::Add { terms: trees };
    let copy = all.clone();
    assert!(copy == all);
    assert_eq!(format!("{copy:?}"), format!("{all:?}"));
}

/// `Π b^{f(k)} = b^{Σ f(k)}` takes over the condition of the sum in its
/// exponent: `Π_{k=m}^{n} 2^{1/(k(k + 1))}` was `nan` for the empty product at
/// `m = 0, n = −1`.  Oracle: an empty product is 1; `2^{1/3}` for `m = 2, n =
/// 5` (`Σ_{k=2}^{5} 1/(k(k + 1)) = 1/2 − 1/6`).
#[test]
fn product_with_a_conditional_sum_in_the_exponent() {
    let ctx = Context::new();
    let k = ctx.symbol("k");
    let (m, n) = (ctx.symbol("m"), ctx.symbol("n"));
    let body = ctx.parse("2^(1/(k*(k + 1)))").unwrap();
    let p = body.product_over(&k, &m, &n);
    let at = |a: i64, b: i64| p.subs_i64(&m, a).subs_i64(&n, b).eval();
    assert_eq!(at(0, -1).to_string(), "1", "{p}");
    assert_eq!(at(2, 5), ctx.parse("2^(1/3)").unwrap(), "{p}");
}

/// Products from a symbolic start had the same defect: `Π_{k=m}^{n} k =
/// n!/Γ(m)` was 0 at `m = n = −6`, where it is −6; `Π_{k=m}^{n} (k + 1)/k =
/// (n + 1)/m` was `zoo` for the empty product at `m = 0, n = −1`.  Every pair
/// of bounds from −6 to 6.  Oracle: the factors multiplied one by one in exact
/// arithmetic, an empty product being 1, reversed limits by Karr's convention
/// `Π_{a}^{b} = 1/Π_{b+1}^{a−1}`.
#[test]
fn products_from_a_symbolic_start_at_every_pair_of_bounds() {
    let ctx = Context::new();
    let k = ctx.symbol("k");
    let (m, n) = (ctx.symbol("m"), ctx.symbol("n"));
    let mut defined = 0;
    for body in [
        "k",
        "k^2",
        "1/k",
        "-k",
        "k + 3",
        "(k + 1)/k",
        "k/(k + 2)",
        "2*k + 1",
        "1 - 1/k^2",
        "3*k/(k + 1)",
        "k*(k + 1)",
        "2^k*k",
    ] {
        let f = ctx.parse(body).unwrap();
        let p = f.product_over(&k, &m, &n);
        assert!(!p.to_string().starts_with("Product("), "refused: {p}");
        for a in -6..=6 {
            for b in -6..=6 {
                let (lo, hi, e) = if b >= a - 1 {
                    (a, b, 1)
                } else {
                    (b + 1, a - 1, -1)
                };
                let factors: Vec<Ex> = (lo..=hi).map(|j| f.subs_i64(&k, j).eval()).collect();
                if factors.iter().any(|t| t.as_rational().is_none()) {
                    continue;
                }
                let want = factors.iter().fold(ctx.int(1), |acc, t| (&acc * t).eval());
                let want = want.powi(e).eval();
                if want.as_rational().is_none() {
                    continue;
                }
                defined += 1;
                let got = p.subs_i64(&m, a).subs_i64(&n, b).eval();
                assert_eq!(got, want, "{body}, k = {a}..{b}: {p}");
            }
        }
    }
    assert!(defined > 1_000, "{defined}");
}

/// The defect above with two numeric limits: beyond 1,000 terms a closed form
/// is used, and `Σ_{k=−100}^{5000} C(k + 2, k)·k³⁰/2ᵏ` was `−8.4·10⁻¹³⁸⁸`; it
/// is 2.5·10⁴⁰.  Oracle: the terms added in exact arithmetic (Python
/// `Fraction`): 2.5097985333045728575e40; `Σ_{k≥0} C(k + 2, 2)/2ᵏ = (1 −
/// 1/2)^(−3) = 8` (the terms beyond 5,000 are below `2⁻⁴⁹⁰⁰`).
#[test]
fn long_numeric_range_that_starts_below_the_support() {
    let ctx = Context::new();
    let k = ctx.symbol("k");
    for (body, want) in [
        ("binomial(k + 2, k)*k^30/2^k", 2.509_798_533_304_572_7e40),
        ("binomial(k + 2, k)/2^k", 8.0),
    ] {
        let s = ctx
            .parse(body)
            .unwrap()
            .summation(&k, &ctx.int(-100), &ctx.int(5000));
        let v = s.eval_f64().unwrap();
        assert!((v / want - 1.0).abs() < 1e-14, "{body}: {v}, want {want}");
    }
}

/// The value of an unevaluated integral is an estimate and decides no convergence.  `J` is the
/// integral of a pulse of area 2 at 1/3 plus `x/100` over `[0, 10]`, which has no closed form
/// here; 0.60.1 estimated it as 0.5 (the pulse was missed) and gave the divergent series
/// `Σ_{k≥0} J^k` the value `1/(1 − J)`.
///
/// Oracle: the pulse is the derivative of `tanh(10⁶(x − 1/3))`, whose change over the range is 2, and
/// `∫₀¹⁰ x/100 dx = 1/2`: `J = 5/2 > 1`.
#[test]
fn an_estimated_integral_does_not_decide_that_a_geometric_series_converges() {
    let ctx = Context::new();
    let k = ctx.symbol("k");
    let j = ctx
        .parse("Integral(10^6*(1 - tanh(10^6*(x - 1/3))^2) + x/100, x, 0, 10)")
        .unwrap();
    assert!(j.has_unevaluated(), "{j}");
    let s = j.pow(&k).summation(&k, &ctx.int(0), &ctx.infinity());
    assert!(s.to_string().starts_with("Sum("), "{s}");
    // A ratio that is a number still decides.
    let half = ctx.rational(1, 2);
    let s = half.pow(&k).summation(&k, &ctx.int(0), &ctx.infinity());
    assert_eq!(s.to_string(), "2");
}
