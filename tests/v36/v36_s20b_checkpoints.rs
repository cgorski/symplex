//! Tests of session 20, 0.62.0, lane B2a: the work budget stops numeric code.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.61.0, release build.
//!
//! Before, numeric code spent no work and never stopped: `eval_decimal(50)` of
//! `Γ(1/3)` under a budget of 5 units gave its 50 digits, and `hit()` was
//! `None`.  A checkpoint can make wrong answers in two ways: a zero test that
//! reads a stopped evaluation as "not zero", and a memo that keeps what a stop
//! cut short.  Most tests here are about those.  The oracle of a value is the
//! same call without a budget in a context of its own, whose value has its
//! tests elsewhere.

use std::time::Duration;

use crate::perf_assert::assert_fast;
use symplex::definite::QuadRule;
use symplex::errors::SymplexError;
use symplex::optimize;
use symplex::prelude::*;
use symplex::stats::data::from_i64;
use symplex::stats::hypothesis::{Alternative, RankMethod, mann_whitney_u, wilcoxon_signed_rank};
use symplex::stats::numdist;
use symplex::stats::{Distribution, Rng, Support};
use symplex::{Budget, BudgetHit, BudgetKind, CancelToken};

/// Is `r` the refusal of a call whose budget of work was spent?
fn refused<T>(r: &Result<T, SymplexError>) -> bool {
    matches!(
        r,
        Err(SymplexError::BudgetExhausted {
            kind: BudgetKind::Work,
            ..
        })
    )
}

/// `call` at rising budgets: the unlimited answer or the refusal, never
/// another value, and the unlimited answer again without a budget in the same
/// context.  Returns how many of the eleven budgets refused.
fn never_wrong<T: std::fmt::Debug>(
    what: &str,
    call: impl Fn(&Context) -> Result<T, SymplexError>,
) -> usize {
    let shown = |r: Result<T, SymplexError>| format!("{r:?}");
    let free = call(&Context::new());
    assert!(free.is_ok(), "{what}: {free:?}");
    let free = shown(free);
    let mut refusals = 0;
    for units in [0, 1, 3, 10, 30, 100, 300, 1_000, 3_000, 10_000, 100_000] {
        let ctx = Context::new();
        let run = Budget::work(units).run(|| call(&ctx));
        let hit = run.hit();
        let under = run.into_value();
        if refused(&under) {
            assert_eq!(hit, Some(BudgetHit::Work), "{what} at {units}");
            refusals += 1;
        } else {
            assert_eq!(shown(under), free, "{what} at {units}");
        }
        assert_eq!(
            shown(call(&ctx)),
            free,
            "{what}: afterwards; the budget was {units}"
        );
    }
    refusals
}

/// The three numeric evaluations stop, and what they refused is not kept.
/// Before, each gave its value under a budget of 1 unit.
#[test]
fn the_evaluator_stops() {
    for source in [
        "gamma(1/3)",
        "sin(1)^(1/7) + pi^E",
        "zeta(3) + erf(1/2)",
        "besselj(1/3, 5/2)",
        "polylog(3, 1/7)",
        "Sum(1/(k^2 + 1), k, 0, oo)",
        "Sum(ln(k)/k^2, k, 1, oo)",
        "Piecewise(sin(1) if pi > 3, cos(1) if True)",
        "Piecewise(1 if gamma(1/3) > 27/10, 2 if True)",
        "floor(exp(20) + zeta(3))",
        "sin(1)^2 + cos(1)^2 - 1 + exp(-100)",
    ] {
        let e = |ctx: &Context| ctx.parse(source).unwrap();
        for (op, refusals) in [
            ("eval_f64", never_wrong(source, |ctx| e(ctx).eval_f64())),
            (
                "eval_complex64",
                never_wrong(source, |ctx| e(ctx).eval_complex64()),
            ),
            (
                "eval_decimal",
                never_wrong(source, |ctx| e(ctx).eval_decimal(50)),
            ),
        ] {
            assert!(refusals >= 2, "{op} of {source}: {refusals} refusals");
        }
    }
}

/// The terms of a long series are counted where no node is evaluated: the
/// budget ends the loop, not the call after it.  Before, `hit()` was `None`
/// after the 60,000 steps of the first one.
#[test]
fn long_loops_are_counted() {
    let ctx = Context::new();
    for (source, least) in [
        ("lowergamma(20000 + 1/3, 20000)", 200),
        ("bessely(5000, 2/7)", 1_000),
        ("Sum(1/(k^2 + 1)^(3/2), k, 1, 3000)", 3_000),
    ] {
        let e = ctx.parse(source).unwrap();
        let run = Budget::work(least).run(|| e.eval_decimal(30));
        assert!(refused(&run.into_value()), "{source}");
    }
}

/// Numeric integrals stop in each of their routes: the `f64` quadrature, the
/// certified ones and the closed form.  Before, all four gave their values.
#[test]
fn quadrature_stops() {
    for (f, a, b) in [
        ("exp(-x^2)", "0", "oo"),
        ("abs(sin(7*x))", "0", "3"),
        ("x^(-9/10)*cos(x)", "0", "1"),
        ("1/(1000000*(x - 1/3)^2 + 1)", "0", "1"),
    ] {
        let parts = |ctx: &Context| {
            let p = |s: &str| ctx.parse(s).unwrap();
            (p(f), ctx.symbol("x"), p(a), p(b))
        };
        let what = format!("the integral of {f}");
        let counts = [
            never_wrong(&what, |ctx| {
                let (f, x, a, b) = parts(ctx);
                f.integrate_numeric(&x, &a, &b)
            }),
            never_wrong(&what, |ctx| {
                let (f, x, a, b) = parts(ctx);
                f.definite_integral_node(&x, &a, &b).eval_f64()
            }),
            never_wrong(&what, |ctx| {
                let (f, x, a, b) = parts(ctx);
                f.integrate_numeric_decimal(&x, &[&a, &b], 15, QuadRule::TanhSinh)
            }),
        ];
        assert!(counts.iter().all(|&n| n >= 2), "{what}: {counts:?}");
    }
    // An argument near 10^100: the quadrature refuses, the closed form answers.
    let n = never_wrong("a closed form", |ctx| {
        let x = ctx.symbol("x");
        let far = ctx.int(10).powi(100);
        let f = (&x / 3 + ctx.rational(1, 2)).sin().abs();
        f.definite_integral_node(&x, &(&far + ctx.rational(7, 10)), &(&far + 100))
            .eval_decimal(15)
    });
    assert!(n >= 2, "a closed form: {n}");
}

/// Quantiles and samplers stop, on every route (a kernel, a closed form, the
/// search on a density, a lattice, a table, an order statistic, a mixture),
/// with the budget as the reason and not "the distribution function is not a
/// number", which their searches make of a failed probe.  Before, they ran to
/// their end.
#[test]
fn quantiles_stop() {
    type Law = fn(&Context) -> Distribution;
    let laws: [(&str, Law); 7] = [
        ("Gamma(5/2, 3)", |c| {
            Distribution::gamma(c.rational(5, 2), c.int(3))
        }),
        ("Logistic(0, 1)", |c| {
            Distribution::logistic(c.int(0), c.int(1))
        }),
        ("3·T(3) + 1", |c| {
            Distribution::student_t(c.int(3))
                .affine(c.int(3), c.int(1))
                .unwrap()
        }),
        ("Poisson(9/2)", |c| Distribution::poisson(c.rational(9, 2))),
        ("Hypergeometric(50, 20, 10)", |c| {
            Distribution::hypergeometric(c.int(50), c.int(20), c.int(10))
        }),
        ("the 2nd of 3 of Beta(2, 3)", |c| {
            let d = Distribution::beta(c.int(2), c.int(3));
            symplex::stats::order::order_statistic(&d, 3, 2).unwrap()
        }),
        ("a mixture", |c| {
            Distribution::mixture(&[
                (c.rational(1, 3), Distribution::normal(c.int(0), c.int(1))),
                (c.rational(2, 3), Distribution::exponential(c.int(2))),
            ])
            .unwrap()
        }),
    ];
    for (name, law) in laws {
        let lower = never_wrong(name, |ctx| law(ctx).quantile_f64(0.3));
        let upper = never_wrong(name, |ctx| law(ctx).isf_f64(1e-9));
        assert!(lower >= 1 && upper >= 1, "{name}: {lower}, {upper}");
        never_wrong(name, |ctx| law(ctx).sample(3, &mut Rng::new(7)));
    }
    let direct = Budget::work(0).run(|| numdist::gamma::ppf(0.3, 2.5, 3.0));
    assert!(refused(&direct.into_value()));
}

/// The exact rank tests on tied data build a table of up to `10⁸` additions:
/// a budget refuses, and does not turn into "too large for the exact method".
/// Before, they ran to their end.
#[test]
fn exact_rank_tests_stop() {
    let x = from_i64(&(0..30).map(|k| k % 7).collect::<Vec<_>>());
    let y = from_i64(&(0..30).map(|k| (k * k) % 11).collect::<Vec<_>>());
    let n = never_wrong("mann_whitney_u", |ctx| {
        mann_whitney_u(ctx, &x, &y, Alternative::TwoSided, RankMethod::Exact)
            .map(|r| r.p_value_exact())
    });
    let m = never_wrong("wilcoxon_signed_rank", |ctx| {
        wilcoxon_signed_rank(ctx, &x, Some(&y), Alternative::TwoSided, RankMethod::Exact)
            .map(|r| r.p_value_exact())
    });
    assert!(n >= 1 && m >= 1, "{n}, {m}");
}

/// The root finders and minimizers stop, with the function of the caller
/// counted too.  A function that hides the refusal (`unwrap_or(NaN)`,
/// `unwrap_or(0.0)`) does not make a wrong root: the finder drops its result.
/// Before, only their own iteration caps ended them.
#[test]
fn root_finders_stop() {
    let f = |ctx: &Context, v: f64, hidden: f64| {
        let x = ctx.symbol("x");
        (x.gamma() - ctx.rational(3, 2))
            .subs(&x, &ctx.from_f64(v).unwrap())
            .eval_f64()
            .unwrap_or(hidden)
    };
    let opts = optimize::RootOpts::default();
    let min = optimize::MinimizeOpts::default();
    for hidden in [f64::NAN, 0.0, -1.0] {
        let counts = [
            never_wrong("brent_root", |c| {
                optimize::brent_root(|v| f(c, v, hidden), 2.0, 3.0, &opts)
            }),
            never_wrong("bisect", |c| {
                optimize::bisect(|v| f(c, v, hidden), 2.0, 3.0, &opts)
            }),
            never_wrong("newton_root", |c| {
                optimize::newton_root(|v| f(c, v, hidden), |_| 1.0, 2.5, &opts)
            }),
            never_wrong("minimize_scalar", |c| {
                optimize::minimize_scalar(|v| f(c, v, hidden), 1.0, 2.0, &min)
            }),
            never_wrong("golden_section", |c| {
                optimize::golden_section(|v| f(c, v, hidden), 1.0, 2.0, &min)
            }),
            never_wrong("nelder_mead", |c| {
                optimize::nelder_mead(|v| f(c, v[0].clamp(1.0, 2.0), hidden), &[1.5], &min)
            }),
        ];
        assert!(counts.iter().all(|&n| n >= 3), "{counts:?}");
    }
}

/// What the function given to a root finder decides is right even when the
/// finder is stopped: a zero test in it is not cut short.  Oracle: `sin²1 +
/// cos²1 = 1`.
#[test]
fn a_zero_test_in_the_callers_function_is_complete() {
    let ctx = Context::new();
    let zero = ctx.parse("sin(1)^2 + cos(1)^2 - 1").unwrap();
    let answers = std::cell::RefCell::new(Vec::new());
    let run = Budget::work(40).run(|| {
        optimize::bisect(
            |v| {
                answers.borrow_mut().push(zero.is_zero());
                v - 0.3
            },
            0.0,
            1.0,
            &optimize::RootOpts::default(),
        )
    });
    assert!(refused(&run.into_value()));
    let answers = answers.into_inner();
    assert!(!answers.is_empty() && answers.iter().all(|a| *a == Some(true)));
}

/// Zero tests, signs and what is built on them are the unlimited answers under
/// any budget: a stopped evaluation is never evidence.  (With a checkpoint
/// that stops every evaluation the rank of the matrix is 2 and the zero test
/// `None`.)  Oracles: the identities.
#[test]
fn decisions_are_not_cut_short() {
    for units in [0, 1, 10, 100, 1_000] {
        let ctx = Context::new();
        let p = |s: &str| ctx.parse(s).unwrap();
        let x = ctx.symbol("x");
        let run = Budget::work(units).run(|| {
            for zero in [
                "sin(1)^2 + cos(1)^2 - 1",
                "sqrt(5 + 2*sqrt(6)) - sqrt(2) - sqrt(3)",
                "atan(1/2) + atan(1/3) - pi/4",
                "cos(pi/7) - cos(2*pi/7) + cos(3*pi/7) - 1/2",
            ] {
                assert_eq!(p(zero).is_zero(), Some(true), "{zero} at {units}");
            }
            assert_eq!(p("zeta(3) - 6/5").is_positive(), Some(true));
            assert_eq!(
                p("exp(-1000) + sin(1)^2 + cos(1)^2 - 1").is_zero(),
                Some(false)
            );
            let m = Matrix::new(vec![
                vec![p("sin(1)^2 + cos(1)^2"), p("sqrt(6)")],
                vec![p("2"), p("2*sqrt(2)*sqrt(3)")],
            ])
            .unwrap();
            assert_eq!(m.rank(), 1, "at {units}");
            let l = ((x.exp() - 1 - &x) / x.powi(2)).limit(&x, &ctx.zero());
            assert_eq!(l, ctx.rational(1, 2), "at {units}");
            let e = p("(sin(1)^2 + cos(1)^2 - 1)*x + x");
            assert_eq!(e.simplify(), ctx.symbol("x"), "at {units}");
        });
        assert_eq!(run.hit(), Some(BudgetHit::Work), "at {units}");
    }
}

/// What orders by numbers orders the same under any budget.  With the
/// evaluator stopped for the sort of the singular values (this lane before its
/// last repair) they stayed in the order of the columns, and the condition
/// number of `diag(2, 3, 4)` was `1/2`; the principal components were refused
/// as "cannot order eigenvalue 5", and the expected sample size as a failed
/// bisection.  Oracles: `σ_max/σ_min = 4/2`; the characteristic polynomial
/// `(λ − 5)((λ − 6)² − 3)`; the same call without a budget.
#[test]
fn what_orders_by_numbers_is_not_cut_short() {
    let sample_size = || {
        let (p0, p1) = (symplex::linprog::q(1, 2), symplex::linprog::q(3, 5));
        symplex::stats::sequential::expected_sample_size_bernoulli(0.5, &p0, &p1, 0.05, 0.1)
    };
    let free = sample_size().unwrap();
    for units in [0, 1, 10, 100] {
        let ctx = Context::new();
        let run = Budget::work(units).run(|| {
            let m = matrix![ctx, [2, 0, 0], [0, 3, 0], [0, 0, 4]];
            let sigma = m.singular_values().unwrap();
            assert_eq!(sigma, [4, 3, 2].map(|v| ctx.int(v)), "at {units}");
            assert_eq!(m.condition_number().unwrap(), ctx.int(2), "at {units}");
            let cov = QMatrix::from_i64(&[&[5, 1, 0], &[1, 7, 1], &[0, 1, 5]]).unwrap();
            let p = symplex::stats::multivariate::pca(&ctx, &cov).unwrap();
            assert_eq!(p.eigenvalues[1], ctx.int(5), "at {units}");
            assert_eq!(sample_size().unwrap(), free, "at {units}");
        });
        assert_eq!(run.hit(), Some(BudgetHit::Work), "at {units}");
    }
}

/// The default budget of a context holds for each numeric call: one that is
/// refused leaves the next its whole allowance.  Before, no numeric call was
/// refused.
#[test]
fn the_default_budget_of_a_context_stops_a_numeric_call() {
    let ctx = Context::new();
    let g = ctx.parse("gamma(1/3)").unwrap();
    let half = ctx.rational(1, 2);
    let d = Distribution::student_t(ctx.int(3))
        .affine(ctx.int(3), ctx.int(1))
        .unwrap();
    ctx.set_budget(Budget::work(8));
    assert!(refused(&g.eval_decimal(50)));
    assert!(refused(&g.eval_f64()));
    assert_eq!(half.eval_f64().ok(), Some(0.5));
    assert!(refused(&d.quantile_f64(0.3)));
    assert_eq!(
        Budget::unlimited().run(|| g.eval_f64()).into_value().ok(),
        Some(2.678_938_534_707_747_5)
    );
    ctx.set_budget(Budget::unlimited());
    assert!(d.quantile_f64(0.3).is_ok());
}

/// A token cancelled from another thread stops a numeric call, which took no
/// notice before; the error says so.
#[test]
fn a_token_stops_a_numeric_call() {
    let token = CancelToken::new();
    let budget = Budget::unlimited().with_cancel(&token);
    let ctx = Context::new();
    let e = ctx.parse("gamma(1/3)*zeta(5/3)").unwrap();
    let canceller = {
        let token = token.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            token.cancel();
        })
    };
    // Works until it is told to stop.
    let last = budget
        .run(|| {
            loop {
                if let Err(e) = e.eval_decimal(200) {
                    break e;
                }
            }
        })
        .into_value();
    canceller.join().unwrap();
    assert!(
        matches!(&last, SymplexError::ComputationFailed { reason, .. } if reason.contains("cancelled")),
        "{last:?}"
    );
}

/// The root finders of `Ex` and the symbolic operations that ask them.
#[test]
fn the_methods_of_expressions_stop() {
    let n = never_wrong("find_root_bracket", |ctx| {
        let x = ctx.symbol("x");
        (x.cos() - &x).find_root_bracket(&x, 0.0, 1.0)
    });
    assert!(n >= 2, "{n}");
}

/// An integral whose denominator has degree 858 is not begun when the budget
/// cannot pay for its polynomials: the mean of a truncated Student t with 857
/// degrees of freedom is the formal integral.  Before (0.61.0, release build)
/// this call took more than 60 s under any budget of work: the integrator
/// looked at the budget between its nodes, and one of its steps built none.
#[test]
fn dense_polynomials_are_not_begun() {
    let ctx = Context::new();
    let range = Support::interval(ctx.int(-58), ctx.rational(-1, 4));
    let law = Distribution::student_t(ctx.int(857))
        .truncated(&range)
        .unwrap();
    let run = assert_fast!(Duration::from_secs(5), {
        Budget::work(100_000).run(|| law.mean())
    });
    assert_eq!(run.hit(), Some(BudgetHit::Work));
    assert!(run.into_value().has_unevaluated());
}
