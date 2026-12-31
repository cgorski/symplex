//! Tests of block 22 (0.64.0), lane LAWS: distributions whose parameters are proved invalid; the length of printed formulas.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.63.0, release build.

use symplex::codegen::CodegenOptions;
use symplex::errors::LimitKind;
use symplex::linprog::qi;
use symplex::prelude::*;
use symplex::stats::estimation::{credible_interval, log_likelihood};
use symplex::stats::hypothesis::{Alternative, ks_one_sample};
use symplex::stats::information::probability_vector;
use symplex::stats::multivariate::MultivariateNormal;
use symplex::stats::order::{maximum_of, minimum_of, order_statistic};
use symplex::stats::survival::{hazard_function, survival_function};
use symplex::stats::{self, Affine, Distribution, Kind, RandomVariable, Rng, Support};

// ═══════════════════════════════════════════════════════════════════════════
// B-C15-38: a law that does not exist gives no numbers
// ═══════════════════════════════════════════════════════════════════════════

/// A law of the plain constructor and what the `try_` constructor says to the same parameters.
type Law = (String, Distribution, Result<Distribution, SymplexError>);

/// The laws `$name(row)` for every row of parameters.
macro_rules! laws {
    ($ctx:expr, $out:expr, $plain:ident, $tried:ident, [$($i:tt),*], $rows:expr) => {
        for row in $rows {
            let p: Vec<Ex> = row.iter().map(|s: &&str| $ctx.parse(s).unwrap()).collect();
            $out.push((
                format!("{}({})", stringify!($plain), row.join(", ")),
                Distribution::$plain($(p[$i].clone()),*),
                Distribution::$tried($(p[$i].clone()),*),
            ));
        }
    };
}

/// Every law of the library with every parameter pushed outside its domain: 0, negative (a
/// rational and an irrational number), beyond 1, not an integer, infinite, not real, `nan`,
/// a symbol declared negative, ends in the wrong order.
fn impossible_laws(ctx: &Context) -> Vec<Law> {
    let _ = ctx.symbol_with("neg", &[Assumption::Negative]).unwrap();
    let one = [
        ["0"],
        ["-2"],
        ["1-sqrt(2)"],
        ["nan"],
        ["oo"],
        ["I"],
        ["neg"],
    ];
    let scale = [
        ["0", "0"],
        ["0", "-1"],
        ["1/3", "1-sqrt(2)"],
        ["0", "nan"],
        ["nan", "1"],
        ["0", "oo"],
        ["-oo", "1"],
        ["I", "1"],
        ["0", "neg"],
    ];
    let two = [
        ["0", "1"],
        ["1", "0"],
        ["-1", "2"],
        ["2", "-1"],
        ["-2", "-3"],
        ["1-sqrt(2)", "2"],
        ["2", "1-sqrt(2)"],
        ["2", "nan"],
        ["oo", "2"],
        ["2", "I"],
        ["neg", "2"],
    ];
    let probability = [["2"], ["-1/3"], ["sqrt(2)"], ["1-sqrt(2)"], ["nan"], ["I"]];
    let mut v: Vec<Law> = Vec::new();
    laws!(ctx, v, normal, try_normal, [0, 1], scale);
    laws!(ctx, v, cauchy, try_cauchy, [0, 1], scale);
    laws!(ctx, v, laplace, try_laplace, [0, 1], scale);
    laws!(ctx, v, logistic, try_logistic, [0, 1], scale);
    laws!(ctx, v, log_normal, try_log_normal, [0, 1], scale);
    laws!(ctx, v, exponential, try_exponential, [0], one);
    laws!(ctx, v, chi_squared, try_chi_squared, [0], one);
    laws!(ctx, v, student_t, try_student_t, [0], one);
    laws!(ctx, v, gamma, try_gamma, [0, 1], two);
    laws!(ctx, v, beta, try_beta, [0, 1], two);
    laws!(ctx, v, f_distribution, try_f_distribution, [0, 1], two);
    laws!(ctx, v, weibull, try_weibull, [0, 1], two);
    laws!(ctx, v, pareto, try_pareto, [0, 1], two);
    laws!(
        ctx,
        v,
        uniform,
        try_uniform,
        [0, 1],
        [
            ["3", "1"],
            ["1", "1"],
            ["sqrt(2)", "1"],
            ["0", "oo"],
            ["0", "neg"]
        ]
    );
    laws!(
        ctx,
        v,
        triangular,
        try_triangular,
        [0, 1, 2],
        [
            ["2", "0", "1"],
            ["1", "1", "1"],
            ["0", "2", "3"],
            ["0", "2", "-1"],
            ["0", "2", "sqrt(5)"]
        ]
    );
    laws!(ctx, v, bernoulli, try_bernoulli, [0], probability);
    laws!(ctx, v, geometric, try_geometric, [0], probability);
    laws!(ctx, v, geometric, try_geometric, [0], [["0"]]);
    laws!(
        ctx,
        v,
        binomial,
        try_binomial,
        [0, 1],
        [
            ["5", "2"],
            ["5", "-1/3"],
            ["5", "sqrt(2)"],
            ["-1", "1/3"],
            ["5/2", "1/3"],
            ["sqrt(2)", "1/3"]
        ]
    );
    laws!(ctx, v, poisson, try_poisson, [0], &one[1..]);
    laws!(
        ctx,
        v,
        negative_binomial,
        try_negative_binomial,
        [0, 1],
        [
            ["3", "0"],
            ["0", "1/3"],
            ["-2", "1/3"],
            ["3", "2"],
            ["3", "-1/3"]
        ]
    );
    laws!(
        ctx,
        v,
        hypergeometric,
        try_hypergeometric,
        [0, 1, 2],
        [
            ["10", "12", "3"],
            ["10", "4", "11"],
            ["-10", "4", "3"],
            ["10", "4", "-3"],
            ["10", "7/2", "3"]
        ]
    );
    laws!(
        ctx,
        v,
        discrete_uniform,
        try_discrete_uniform,
        [0, 1],
        [["3", "1"], ["0", "5/2"], ["1/2", "3"], ["0", "sqrt(2)"]]
    );
    laws!(
        ctx,
        v,
        die,
        try_die,
        [0],
        [["0"], ["-3"], ["5/2"], ["sqrt(2)"]]
    );
    let tables: [&[(&str, &str)]; 9] = [
        &[("0", "1/3"), ("1", "1/3")],
        &[("0", "3/2"), ("1", "-1/2")],
        &[("0", "1/2"), ("0", "1/2")],
        &[("sqrt(8)", "1/2"), ("2*sqrt(2)", "1/2")],
        &[("0", "sqrt(2)"), ("1", "1-sqrt(2)")],
        &[("0", "sqrt(2)/2"), ("1", "1/2")],
        &[("oo", "1/2"), ("1", "1/2")],
        &[("0", "2")],
        &[],
    ];
    for t in tables {
        let table: Vec<(Ex, Ex)> = t
            .iter()
            .map(|(a, p)| (ctx.parse(a).unwrap(), ctx.parse(p).unwrap()))
            .collect();
        v.push((
            format!("finite({t:?})"),
            Distribution::finite(ctx, table.clone()),
            Distribution::try_finite(ctx, table),
        ));
    }
    v
}

/// `B-C15-38`: the plain constructors evaluated the closed forms at parameters of no law.  In
/// 0.63.0 `normal(0, -1)` had the density −0.2420 at 1, total mass −1 and
/// `cdf(1)` = 0.1587 < `cdf(-1)` = 0.8413; `exponential(-2)` the mean −1/2; `uniform(3, 1)` the
/// density −1/2; `bernoulli(2)` the variance −2: of 270 such laws and 71 functions 13,798 calls
/// gave a number or a formula, and sampling the empty table panicked.  Now an expression is
/// `nan`, a `Result` the error of the `try_` constructor, a sum of two variables `None`.
///
/// Oracle: scipy 1.18.1 returns `nan` for each (`norm.pdf(1, 0, -1)`, `expon.mean(scale=-1/2)`,
/// `uniform.pdf(2, 3, -2)`, `bernoulli.var(2)`, `poisson.cdf(1, -2)`, `beta.cdf(1/2, 0, 1)`).
#[test]
fn no_function_of_an_impossible_law_gives_a_number() {
    let ctx = Context::new();
    let x = ctx.symbol_with("x", &[Assumption::Real]).unwrap();
    let i = |n: i64| ctx.int(n);
    let half = ctx.rational(1, 2);
    let laws = impossible_laws(&ctx);
    assert!(laws.len() > 150, "{} laws", laws.len());
    for (name, d, tried) in &laws {
        let refused = |what: &str, e: Option<SymplexError>| {
            assert!(
                matches!(e, Some(SymplexError::InvalidArgument { .. })),
                "{name}: {what}: {e:?}"
            );
        };
        refused("the try_ constructor", tried.clone().err());
        // Functions that return an expression.
        let g = &x.powi(2) + 1;
        let expressions = [
            ("density(1)", d.density(&i(1))),
            ("density(x)", d.density(&x)),
            ("density outside", d.density(&i(-7))),
            ("cdf(1)", d.cdf(&i(1))),
            ("cdf(x)", d.cdf(&x)),
            ("cdf(100)", d.cdf(&i(100))),
            ("sf(1)", d.sf(&i(1))),
            ("sf(-100)", d.sf(&i(-100))),
            ("mean", d.mean()),
            ("variance", d.variance()),
            ("std", d.std()),
            ("moment(0)", d.moment(0)),
            ("moment(3)", d.moment(3)),
            ("central_moment(0)", d.central_moment(0)),
            ("central_moment(2)", d.central_moment(2)),
            ("skewness", d.skewness()),
            ("kurtosis", d.kurtosis()),
            ("mgf(0)", d.mgf(&i(0))),
            ("mgf(1/2)", d.mgf(&half)),
            ("cf(0)", d.characteristic_function(&i(0))),
            ("cf(1)", d.characteristic_function(&i(1))),
            ("quantile", d.quantile(&half).unwrap()),
            ("median", d.median().unwrap()),
            ("entropy", d.entropy()),
            ("expectation(1)", d.expectation(&i(1), &x)),
            ("expectation(x^2+1)", d.expectation(&g, &x)),
            ("log_likelihood", log_likelihood(d, &[qi(1), qi(2)])),
            ("log_likelihood of nothing", log_likelihood(d, &[])),
            ("survival_function(1)", survival_function(d, &i(1))),
            ("survival_function(x)", survival_function(d, &x)),
            ("hazard_function(1)", hazard_function(d, &i(1))),
            ("hazard_function(x)", hazard_function(d, &x)),
        ];
        for (what, e) in expressions {
            assert_eq!(e, ctx.nan(), "{name}: {what}");
        }
        // Functions that return a `Result`.
        let discrete = d.kind() == Kind::Discrete;
        let (region, other) = if discrete {
            (
                Support::integers(&ctx, Some(i(0)), Some(i(2))),
                Distribution::die(i(6)),
            )
        } else {
            (
                Support::interval(i(0), i(2)),
                Distribution::normal(i(0), i(1)),
            )
        };
        refused("probability_of", d.probability_of(&region).err());
        refused(
            "expectation_over",
            d.expectation_over(&x, &x, &region).err(),
        );
        refused("quantile_f64", d.quantile_f64(0.3).err());
        refused("isf_f64", d.isf_f64(0.3).err());
        refused("sample", d.sample(3, &mut Rng::new(1)).err());
        refused("sample_one", d.sample_one(&mut Rng::new(1)).err());
        refused("sampler", d.sampler().err());
        refused("credible_interval", credible_interval(d, 0.9).err());
        refused("probability_vector", probability_vector(d).err());
        let sample = [qi(1), qi(2), qi(3)];
        refused(
            "ks_one_sample",
            ks_one_sample(&sample, d, Alternative::TwoSided).err(),
        );
        refused("truncated", d.truncated(&region).err());
        refused("affine", d.affine(i(-1), i(3)).err());
        refused("transformed", d.transformed(&x, &(&x * 2 + 1)).err());
        refused("transformed", d.transformed(&x, &x.exp()).err());
        let parts = [(half.clone(), other.clone()), (half.clone(), d.clone())];
        refused("mixture", Distribution::mixture(&parts).err());
        refused("order_statistic", order_statistic(d, 3, 2).err());
        refused("one draw", order_statistic(d, 1, 1).err());
        refused("minimum_of", minimum_of(d, 2).err());
        refused("maximum_of", maximum_of(d, 2).err());
        // Random variables, alone and beside a law that exists.
        refused(
            "try_new",
            RandomVariable::try_new(&ctx, "X", d.clone()).err(),
        );
        let a = RandomVariable::new(&ctx, "X", d.clone());
        let b = RandomVariable::new(&ctx, "Y", other);
        let (xs, ys) = (a.symbol(), b.symbol());
        assert_eq!(a.mean(), ctx.nan(), "{name}: mean of the variable");
        assert_eq!(stats::entropy(&a), ctx.nan(), "{name}: stats::entropy");
        let event = xs.gt(&i(0));
        refused("probability", a.probability(&event).err());
        refused("given", a.given(&event).err());
        refused("transform", a.transform("Z", &-xs).err());
        let vars = [&a, &b];
        refused("E[1]", stats::expectation(&vars, &i(1)).err());
        refused("E[XY]", stats::expectation(&vars, &(xs * ys)).err());
        refused("Var[X+Y]", stats::variance(&vars, &(xs + ys)).err());
        refused("Cov", stats::covariance(&vars, xs, ys).err());
        refused("Corr", stats::correlation(&vars, xs, ys).err());
        refused("P(Y < 2)", stats::probability(&vars, &ys.lt(&i(2))).err());
        refused(
            "E[X | X > 0]",
            stats::conditional_expectation(&a, xs, &event).err(),
        );
        refused(
            "P(X > 1 | X > 0)",
            stats::conditional_probability(&a, &xs.gt(&i(1)), &event).err(),
        );
        assert!(stats::sum_distribution(&a, &b).is_none(), "{name}: X + Y");
        assert!(stats::sum_distribution(&b, &a).is_none(), "{name}: Y + X");
    }
}

/// Parameters that are not proved impossible answer as before: a plain symbol, a symbol that
/// may be positive, an admissible number written so that its sign has to be evaluated
/// (`3 - 2*sqrt(2)` = 0.17157).
///
/// Oracle: the closed forms (mean `m`, variance `s²`); mpmath
/// `npdf(0, 0, 3 - 2*sqrt(2))` = 2.3252060082998106.
#[test]
fn a_law_that_may_exist_answers_as_before() {
    let ctx = Context::new();
    let (m, s) = (ctx.symbol("m"), ctx.symbol("s"));
    let d = Distribution::normal(m.clone(), s.clone());
    assert_eq!(d.mean(), m);
    assert_eq!(d.variance(), s.powi(2));
    assert_eq!(d.mgf(&ctx.int(0)), ctx.int(1));
    let r = ctx.symbol_with("r", &[Assumption::Real]).unwrap();
    assert_eq!(Distribution::exponential(r.clone()).mean(), ctx.int(1) / &r);
    let narrow = Distribution::normal(ctx.int(0), 3 - 2 * ctx.int(2).sqrt());
    let peak = narrow.density(&ctx.int(0)).eval_f64().unwrap();
    assert!(
        (peak / 2.325_206_008_299_810_6 - 1.0).abs() < 1e-14,
        "{peak}"
    );
}

/// Degenerate laws keep what the documentation and scipy say: `Poisson(0)` and
/// `NegativeBinomial(r, 1)` are the point mass at 0 (the `try_` constructors refuse them, as
/// documented), a normal law with σ = 0 is refused by both (0.63.0: density `nan`, mean 0).
///
/// Oracle: scipy 1.18.1 `poisson.pmf(0, 0)` = 1, `nbinom.pmf(0, 3, 1)` = 1,
/// `norm.cdf(1, 0, 0)` = nan, `binom.pmf(0, 0, 0.3)` = 1, `geom.pmf(1, 1)` = 1.
#[test]
fn degenerate_laws_are_what_the_documentation_says() {
    let ctx = Context::new();
    let (zero, one) = (ctx.int(0), ctx.int(1));
    for d in [
        Distribution::poisson(zero.clone()),
        Distribution::negative_binomial(ctx.int(3), one.clone()),
        Distribution::binomial(zero.clone(), ctx.rational(1, 3)),
    ] {
        assert_eq!(d.density(&zero).eval(), one, "{d}");
        assert_eq!(d.cdf(&one), one, "{d}");
        assert_eq!(d.mean().eval(), zero, "{d}");
    }
    assert!(Distribution::try_poisson(zero.clone()).is_err());
    assert!(Distribution::try_negative_binomial(ctx.int(3), one.clone()).is_err());
    let g = Distribution::geometric(one.clone());
    assert_eq!(g.density(&one).eval(), one);
    let point = Distribution::normal(zero.clone(), zero);
    assert_eq!(point.mean(), ctx.nan());
    assert_eq!(point.cdf(&one), ctx.nan());
}

/// A wrapper put together by hand around an impossible law is one itself (0.63.0: `2X` for
/// `X ~ Normal(0, -1)` had the density −0.1210 at 2); a marginal of a normal vector whose
/// "covariance" is indefinite is refused (0.63.0: `Normal(0, 1)` out of `[[1, 2], [2, 1]]`,
/// where no such vector exists).
///
/// Oracle: scipy `norm.pdf(2, 0, -2)` = nan; the eigenvalues 3 and −1 of `[[1, 2], [2, 1]]`
/// (`multivariate_normal` raises "The input matrix must be symmetric positive semidefinite").
#[test]
fn a_law_derived_from_an_impossible_one_is_refused() {
    let ctx = Context::new();
    let i = |n: i64| ctx.int(n);
    let good = Distribution::normal(i(0), i(1)).affine(i(2), i(0)).unwrap();
    let mut wrapper = good.downcast_ref::<Affine>().unwrap().clone();
    wrapper.inner = Distribution::normal(i(0), i(-1));
    let d = Distribution::from_family(wrapper);
    assert_eq!(d.density(&i(2)), ctx.nan());
    assert!(d.quantile_f64(0.5).is_err());
    let cov = Matrix::new(vec![vec![i(1), i(2)], vec![i(2), i(1)]]).unwrap();
    let v = MultivariateNormal::new(vec![i(0), i(0)], cov);
    assert!(v.density(&[i(0), i(0)]).is_err());
    assert!(v.marginal_1d(0).is_err());
    assert!(v.marginal(&[0]).is_err());
    assert!(v.conditional(&[(0, i(0))]).is_err());
}

// ═══════════════════════════════════════════════════════════════════════════
// B-C18-11: printing always ends
// ═══════════════════════════════════════════════════════════════════════════

/// `x`, then `steps` times `e -> sin(e) + cos(e)`: `3*steps + 1` nodes in memory, twice as
/// long in print with every step.
fn doubled(ctx: &Context, steps: usize) -> Ex {
    (0..steps).fold(ctx.symbol("x"), |e, _| e.sin() + e.cos())
}

/// `B-C18-11`: 60 steps have 181 nodes in memory and about 10^19 characters in print; in
/// 0.63.0 `format!("{e}")`, `{e:?}`, `to_latex`, `pretty`, `to_mathml`, `to_lean`, `to_json`
/// and the code generators without common subexpressions did not return (stopped after 40 s).
/// Now a text says that the formula is too large and how large it is, and a `Result` is the
/// size error.
///
/// Oracle: the nodes written out are `4*2^n - 3` (`T(n+1) = 2*T(n) + 3`, `T(0) = 1`):
/// 4611686018427387901 for n = 60.
#[test]
fn printing_a_formula_with_shared_parts_ends() {
    let ctx = Context::new();
    let e = doubled(&ctx, 60);
    let text = e.to_string();
    assert!(
        text.starts_with(
            "<formula too large to print: 4.6e18 nodes written out, the maximum is 10000000; \
             digest "
        ),
        "{text}"
    );
    assert!(text.contains("it begins sin(sin(sin("), "{text}");
    assert!(text.chars().count() < 250, "{text}");
    // It is no formula: neither alone nor inside another text.
    for t in [
        text.clone(),
        format!("{text} + 1"),
        format!("2*{text}"),
        format!("x {text}"),
        format!("({text})"),
    ] {
        assert!(ctx.parse(&t).is_err(), "{t}");
    }
    assert_eq!(format!("{e:?}"), format!("Ex({text})"));
    // Two such formulas are told apart; one formula has one text.
    assert_eq!(doubled(&Context::new(), 60).to_string(), text);
    assert_ne!((&e + 1).to_string(), text);
    assert_ne!(doubled(&ctx, 61).to_string(), text);
    assert!(
        doubled(&ctx, 300)
            .to_string()
            .contains("more than 1.8e19 nodes")
    );
    assert!(
        e.to_latex()
            .starts_with("\\text{formula too large to print: 4.6e18")
    );
    assert!(
        e.pretty()
            .starts_with("<formula too large to print: 4.6e18")
    );
    // Functions that return a `Result`.
    let inline = CodegenOptions {
        cse: false,
        ..CodegenOptions::default()
    };
    for (what, r) in [
        ("to_mathml", e.to_mathml()),
        ("to_json", e.to_json()),
        ("to_json_pretty", e.to_json_pretty()),
        ("to_lean", e.to_lean()),
        ("to_python", e.to_python()),
        ("rust", e.to_rust_fn_with_options("f", &["x"], &inline)),
        ("c", e.to_c_fn_with_options("f", &["x"], &inline)),
    ] {
        let limit = r.expect_err(what).limit().expect(what);
        assert_eq!(limit.kind(), LimitKind::ExpressionNodes, "{what}");
        assert_eq!(limit.max(), 10_000_000, "{what}");
        assert_eq!(limit.requested(), Some(4_611_686_018_427_387_901), "{what}");
    }
}

/// The code generators give a shared part a variable of its own: 60 steps are written in
/// full, as before (2,332 characters of Rust, 2,664 of C in 0.63.0).
///
/// Oracle: the lengths of 0.63.0.
#[test]
fn generated_code_of_a_formula_with_shared_parts_is_complete() {
    let ctx = Context::new();
    let e = doubled(&ctx, 60);
    assert_eq!(e.to_rust_fn("f", &["x"]).unwrap().chars().count(), 2_332);
    assert_eq!(e.to_c_fn("f", &["x"]).unwrap().chars().count(), 2_664);
}

/// Below the limit nothing changes: the texts of 12 steps (16,381 nodes written out) have the
/// lengths they had in 0.63.0, and so has a nest of sums with negative coefficients, whose
/// terms were rendered into strings of their own up to 0.63.
///
/// Oracle: the lengths printed by 0.63.0; the text parses back to the formula.
#[test]
fn a_text_within_the_limit_is_written_in_full() {
    let ctx = Context::new();
    let e = doubled(&ctx, 12);
    assert_eq!(e.to_string().chars().count(), 57_331);
    assert_eq!(e.to_latex().chars().count(), 155_611);
    assert_eq!(e.pretty().chars().count(), 57_331);
    assert_eq!(e.to_mathml().unwrap().chars().count(), 749_451);
    assert_eq!(e.to_lean().unwrap().chars().count(), 98_279);
    let nested = |steps: usize| (0..steps).fold(ctx.symbol("x"), |e, _| -2 * e.sin() - 3 * e.cos());
    assert_eq!(nested(1).to_string(), "-2*sin(x) - 3*cos(x)");
    assert_eq!(nested(8).to_string().chars().count(), 4_846);
    let e = nested(4);
    assert_eq!(ctx.parse(&e.to_string()).unwrap(), e);
}

/// An error message quotes at most 300 characters of an expression.  In 0.63.0 the refusal of
/// `affine` with a slope of 12 steps had 57,426 characters, and with 60 steps the call did not
/// return.
///
/// Oracle: the length of the message, counted.
#[test]
fn an_error_message_quotes_a_bounded_part_of_an_expression() {
    let ctx = Context::new();
    let d = Distribution::normal(ctx.int(0), ctx.int(1));
    for (steps, quoted) in [(12, "… (57331 characters)`"), (60, "nodes written out")] {
        let e = d.affine(doubled(&ctx, steps), ctx.int(0)).unwrap_err();
        let text = e.to_string();
        assert!(text.contains(quoted), "{steps} steps: {text}");
        assert!(text.chars().count() < 500, "{steps} steps: {text}");
        assert!(text.ends_with("(give the symbol an assumption)"), "{text}");
    }
    let short = d.affine(ctx.symbol("a"), ctx.int(0)).unwrap_err();
    assert!(short.to_string().contains("slope `a` must be known"));
}
