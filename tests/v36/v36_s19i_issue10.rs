//! Tests of session 19, block 19 (0.61.0), lane I10: definite integrals whose parameters have a declared sign (GitHub issue #10).
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is the base of the block (the library code of 0.60.1), release build.

use std::time::Duration;

use crate::perf_assert::CpuTimer;
use symplex::prelude::*;

/// Declarations (`a:positive,…`), integrand, bounds, and parameter values with the value of the
/// integral there.
type Row = (
    &'static str,
    &'static str,
    (&'static str, &'static str),
    &'static [(&'static str, f64)],
);

/// The symbols of a declaration list, `x` real first.
fn declare(ctx: &Context, decls: &str) -> Vec<(String, Ex)> {
    let mut out = vec![(
        "x".to_string(),
        ctx.symbol_with("x", &[Assumption::Real]).unwrap(),
    )];
    for d in decls.split(',') {
        let (name, kind) = d.split_once(':').unwrap();
        let kind = match kind {
            "positive" => Assumption::Positive,
            "negative" => Assumption::Negative,
            "nonnegative" => Assumption::NonNegative,
            "nonpositive" => Assumption::NonPositive,
            "real" => Assumption::Real,
            _ => Assumption::Complex,
        };
        out.push((name.to_string(), ctx.symbol_with(name, &[kind]).unwrap()));
    }
    out
}

/// `f` integrated, and each value of the result against the one listed.
fn check(rows: &[Row]) {
    for (decls, f, (lo, hi), points) in rows {
        let ctx = Context::new();
        let symbols = declare(&ctx, decls);
        let p = |s: &str| ctx.parse(s).unwrap();
        let v = p(f)
            .try_integrate_definite(&symbols[0].1, &p(lo), &p(hi))
            .unwrap_or_else(|e| panic!("{f} over [{lo}, {hi}], {decls}: {e}"));
        assert!(!v.has_unevaluated(), "{f}: {v}");
        for (point, expected) in *points {
            let mut at = v.clone();
            for binding in point.split(',') {
                let (name, value) = binding.split_once('=').unwrap();
                let s = &symbols.iter().find(|(n, _)| n == name).unwrap().1;
                at = at.subs(s, &p(value));
            }
            let got = at
                .eval_f64()
                .unwrap_or_else(|e| panic!("{f} at {point}: {v}: {e}"));
            assert!(
                (got - expected).abs() <= 1e-13 * expected.abs().max(1.0),
                "{f} over [{lo}, {hi}] at {point}: {got}, expected {expected}; {v}"
            );
        }
    }
}

/// The program of GitHub issue #10 with both parameters declared `Positive`, and both `Negative`.
/// Up to 0.60.1: `Integral((a*x + b*(-x + 1))^(-2), x, 0, 1)`, and from `try_integrate_definite`
/// "cannot decide whether the singular point -b/(a - b) lies inside the interval".
///
/// Oracle: `F(x) = x/(b·(ax + b(1 − x)))` has `F' = f` and `F(1) − F(0) = 1/(ab)`, without a
/// division by `a − b` (the issue; checked here); Mathematica 15.0.1 gives `1/(a*b)` under the
/// condition that the denominator has no zero on the segment.
#[test]
fn issue_10_both_parameters_of_one_sign() {
    for sign in [Assumption::Positive, Assumption::Negative] {
        let ctx = Context::new();
        let a = ctx.symbol_with("a", &[sign]).unwrap();
        let b = ctx.symbol_with("b", &[sign]).unwrap();
        let x = ctx.symbol_with("x", &[Assumption::Real]).unwrap();
        let line = &a * &x + &b * (ctx.int(1) - &x);
        let f = line.powi(-2);
        let (lo, hi) = (ctx.int(0), ctx.int(1));
        let value = f.integrate_definite(&x, &lo, &hi);
        assert_eq!(value, (&a * &b).powi(-1), "{value}");
        assert_eq!(f.try_integrate_definite(&x, &lo, &hi).unwrap(), value);

        let primitive = &x / (&b * &line);
        assert!((primitive.diff(&x) - &f).ratsimp().is_zero_structural());
        let difference = primitive.subs(&x, &hi) - primitive.subs(&x, &lo);
        assert!((difference - &value).ratsimp().is_zero_structural());
        // At a = b the integrand is the constant 1/b².
        assert_eq!(value.subs(&a, &b).eval(), b.powi(-2));
        // The other direction.
        let back = f.integrate_definite(&x, &hi, &lo);
        assert!((back + &value).ratsimp().is_zero_structural());
    }
}

/// The issue's own declarations (`Complex`), no declaration, `Real`, one sign each, and
/// `NonNegative`: the zero of the denominator may lie on `[0, 1]` (`a = 1, b = −1`), or at an end
/// (`b = 0`), where the integral diverges.  The bare `1/(a*b)` would be wrong there, so the
/// integral stays unevaluated, as up to 0.60.1.
///
/// Oracle: `∫₀¹ dx/(2x − 1)²` (`a = 1`, `b = −1`) and `∫₀¹ dx/x²` (`a = 1`, `b = 0`) diverge.
#[test]
fn issue_10_undecided_signs_stay_unevaluated() {
    use Assumption::{Complex, Negative, NonNegative, NonPositive, Positive, Real};
    let pairs: &[(&[Assumption], &[Assumption])] = &[
        (&[Complex], &[Complex]),
        (&[], &[]),
        (&[Real], &[Real]),
        (&[Positive], &[Negative]),
        (&[Positive], &[Real]),
        (&[Positive], &[NonNegative]),
        (&[NonNegative], &[Positive]),
        (&[NonPositive], &[Negative]),
    ];
    for (n, (of_a, of_b)) in (1..=4).cycle().zip(pairs.iter().chain(pairs)) {
        let ctx = Context::new();
        let a = ctx.symbol_with("a", of_a).unwrap();
        let b = ctx.symbol_with("b", of_b).unwrap();
        let x = ctx.symbol_with("x", &[Real]).unwrap();
        let f = (&a * &x + &b * (ctx.int(1) - &x)).powi(-n);
        let (lo, hi) = (ctx.int(0), ctx.int(1));
        let v = f.integrate_definite(&x, &lo, &hi);
        assert!(v.has_unevaluated(), "n = {n}, {of_a:?}, {of_b:?}: {v}");
        assert!(f.try_integrate_definite(&x, &lo, &hi).is_err());
    }
}

/// More integrals that the declared signs leave without a pole on the range and that diverge, or
/// have one, for some admissible value: never a value.
///
/// Oracle: at the values in the comments the integrals diverge (a pole on the closed range, or a
/// tail like `1/x`).
#[test]
fn a_possible_divergence_is_never_given_a_value() {
    for (decls, f, lo, hi) in [
        // b = 0: 1/(x + 1) at infinity.
        (
            "a:positive,b:nonnegative",
            "1/((b*x + a)*(x + 1))",
            "0",
            "oo",
        ),
        // The tail of 1/x for every a, b.
        ("a:positive,b:positive", "x/(a*x + b)^2", "0", "oo"),
        // k = 0 alone converges.
        (
            "a:positive,b:positive,k:real",
            "(k*x + 1)/(a*x + b)^2",
            "0",
            "oo",
        ),
        // c = 0.
        (
            "a:positive,c:nonnegative,d:positive",
            "1/((a - 1)*x + x)^2",
            "c",
            "d",
        ),
        // a = 1, c = 2, d = 0: the pole 1.
        (
            "a:positive,c:positive,d:nonnegative",
            "1/(x - a)^2",
            "c",
            "d",
        ),
        // The second factor vanishes at x = 1/2 for g = h.
        (
            "a:positive,b:positive,g:positive,h:positive",
            "1/((a*x + b*(1 - x))^2*(g*x - h*(1 - x))^2)",
            "0",
            "1",
        ),
    ] {
        let ctx = Context::new();
        let symbols = declare(&ctx, decls);
        let p = |s: &str| ctx.parse(s).unwrap();
        let v = p(f).integrate_definite(&symbols[0].1, &p(lo), &p(hi));
        assert!(v.has_unevaluated(), "{f} over [{lo}, {hi}], {decls}: {v}");
    }
}

/// One line in the denominator, orders 1 to 4, times a polynomial, on `[0, 1]` and between
/// parameters in either order.  With a logarithm in the value the slope stays in a denominator,
/// and slope 0 (`a = b`) has a branch of its own.  Up to 0.60.1 every row was refused.
///
/// Oracle: mpmath 1.3.0, `quad` at 40 digits, twice with different nodes, at each parameter value.
#[test]
fn one_line_of_one_sign() {
    check(ORDERS);
}

const ORDERS: &[Row] = &[
    (
        "a:positive,b:positive",
        "(a*x + b*(1 - x))^(-1)",
        ("0", "1"),
        &[
            ("a=3,b=2", 0.4054651081081644),
            ("a=2,b=2", 0.5),
            ("a=1/1000,b=5", 1.7037793941620798),
        ],
    ),
    (
        "a:negative,b:negative",
        "(a*x + b*(1 - x))^(-1)",
        ("0", "1"),
        &[("a=-3,b=-2", -0.4054651081081644), ("a=-2,b=-2", -0.5)],
    ),
    (
        "a:positive,b:positive",
        "(a*x + b*(1 - x))^(-3)",
        ("0", "1"),
        &[("a=3,b=2", 0.06944444444444445), ("a=2,b=2", 0.125)],
    ),
    (
        "a:negative,b:negative",
        "(a*x + b*(1 - x))^(-4)",
        ("0", "1"),
        &[("a=-3,b=-2", 0.029320987654320986), ("a=-2,b=-2", 0.0625)],
    ),
    (
        "a:positive,b:positive",
        "x^3*(a*x + b*(1 - x))^(-2)",
        ("0", "1"),
        &[("a=3,b=2", 0.03224796396463925), ("a=2,b=2", 0.0625)],
    ),
    (
        "a:positive,b:positive,k:complex",
        "(k*x - 2)*(a*(2 - x) + 3*b*x)^(-2)",
        ("0", "1"),
        &[
            ("a=3,b=2,k=5", 0.0030361711712024344),
            ("a=3,b=1,k=5", 0.013888888888888888),
            ("a=3,b=1,k=-7/2", -0.10416666666666667),
        ],
    ),
    (
        "a:positive,b:positive,c:positive,d:positive",
        "x*((a - b)*x + b*(c + d))^(-2)",
        ("0", "c"),
        &[
            ("a=3,b=2,c=1,d=4", 0.004401088895233951),
            ("a=2,b=2,c=1,d=4", 0.005),
            ("a=1,b=5,c=2,d=1/3", 0.06402283707044616),
        ],
    ),
    (
        "a:positive,b:positive,c:nonnegative,d:nonnegative",
        "((a^2 - 2*a*b + b^2)*x + a)^(-2)",
        ("c", "d"),
        &[
            ("a=3,b=2,c=1,d=4", 0.10714285714285714),
            ("a=2,b=2,c=1,d=4", 0.75),
            ("a=3,b=2,c=4,d=1", -0.10714285714285714),
            ("a=3,b=2,c=2,d=2", 0.0),
            ("a=3,b=2,c=0,d=1", 0.08333333333333333),
        ],
    ),
];

/// Two or three lines, which may be proportional (`a = b`, `a/b = g/h`), and on a half-line a
/// slope that may be 0.  Up to 0.60.1 the first four rows and the last were refused, and the other
/// two had the values divided by `b − g` and `b² − 3g²`: `nan` at `b = g`.
///
/// Oracle: as for [`one_line_of_one_sign`].
#[test]
fn products_of_lines_of_one_sign() {
    check(PAIRS);
}

const PAIRS: &[Row] = &[
    (
        "a:positive,b:positive",
        "1/((a*x + b*(1 - x))*(b*x + a*(1 - x)))",
        ("0", "1"),
        &[("a=3,b=2", 0.16218604324326574), ("a=2,b=2", 0.25)],
    ),
    (
        "a:positive,b:positive",
        "1/((a*x + b*(1 - x))^2*(x + 1))",
        ("0", "1"),
        &[
            ("a=3,b=2", 0.12101540578511426),
            ("a=2,b=2", 0.17328679513998632),
            ("a=4,b=2", 0.09375),
            ("a=1,b=2", 0.3206993734577656),
        ],
    ),
    (
        "a:positive,b:positive,g:positive,h:positive",
        "x^2/((a*x + b*(1 - x))*(g*x + h*(1 - x)))",
        ("0", "1"),
        &[
            ("a=3,b=2,g=5,h=1", 0.032675633870639105),
            ("a=2,b=2,g=5,h=1", 0.04382373369089141),
            ("a=3,b=2,g=1,h=1", 0.12186043243265753),
            ("a=3,b=2,g=6,h=4", 0.02240311711700457),
            ("a=2,b=2,g=3,h=3", 0.05555555555555555),
        ],
    ),
    (
        "a:positive,b:positive,g:positive,h:positive",
        "1/((a*x + b*(1 - x))*(g*x + h*(1 - x))*(x + 1))",
        ("0", "1"),
        &[
            ("a=3,b=2,g=5,h=1", 0.13343412905434654),
            ("a=2,b=2,g=5,h=1", 0.15271512197902584),
            ("a=4,b=2,g=5,h=1", 0.1202868293053678),
            ("a=3,b=2,g=6,h=4", 0.06050770289255713),
            ("a=4,b=2,g=6,h=3", 0.0625),
            ("a=2,b=2,g=3,h=3", 0.11552453009332422),
        ],
    ),
    (
        "b:positive,g:positive,h:positive,c:positive",
        "(g*x + h)^(-3)*(b*x/3 + h/3)^(-3)",
        ("c", "oo"),
        &[
            ("b=3,g=2,h=1,c=4", 1.488669365450345e-05),
            ("b=2,g=2,h=1,c=4", 4.5724737082761774e-05),
        ],
    ),
    (
        "b:positive,g:positive,c:positive",
        "(b*x/3 + g)^(-2)*(g*x + b)^(-1)",
        ("0", "c"),
        &[
            ("b=3,g=2,c=4", 0.06800805759096899),
            ("b=1,g=5,c=1/2", 0.009763793551997963),
        ],
    ),
    (
        "a:nonnegative,b:positive",
        "(a*x + b)^(-2)*(3*x + 2)^(-3)",
        ("0", "oo"),
        &[
            ("a=3,b=2", 0.005208333333333333),
            ("a=0,b=2", 0.010416666666666666),
            ("a=3/2,b=1", 0.020833333333333332),
        ],
    ),
];

/// Logarithms, fractional powers and other functions of such a line, and a rational term beside
/// another one: the same refusal up to 0.60.1.
///
/// Oracle: as for [`one_line_of_one_sign`].
#[test]
fn functions_of_a_line_of_one_sign() {
    check(FUNCTIONS);
}

const FUNCTIONS: &[Row] = &[
    (
        "a:positive,b:positive",
        "ln(a*x + b*(1 - x))",
        ("0", "1"),
        &[
            ("a=3,b=2", 0.9095425048844384),
            ("a=5,b=5", 1.6094379124341003),
        ],
    ),
    (
        "a:positive,b:positive",
        "(a*x + b*(1 - x))^(-1/2)",
        ("0", "1"),
        &[
            ("a=3,b=2", 0.6356744903915645),
            ("a=5,b=5", 0.4472135954999579),
        ],
    ),
    (
        "a:positive,b:positive",
        "x*(a*x + b*(1 - x))^(-3/2)",
        ("0", "1"),
        &[
            ("a=3,b=2", 0.11664844240387745),
            ("a=2,b=2", 0.1767766952966369),
        ],
    ),
    (
        "a:negative,b:negative",
        "exp(a*x + b*(1 - x))/(a*x + b*(1 - x))",
        ("0", "1"),
        &[
            ("a=-3,b=-2", -0.03585212961386408),
            ("a=-2,b=-2", -0.06766764161830635),
        ],
    ),
    (
        "a:positive,b:positive",
        "(a*x + b*(1 - x))^(-2) + exp(x)",
        ("0", "1"),
        &[
            ("a=3,b=2", 1.8849484951257118),
            ("a=2,b=2", 1.9682818284590453),
        ],
    ),
];

/// A value where no term needs the difference has none: polynomials in the end values.
///
/// Oracle: `∫₀¹ dx/(ax + b(1 − x))^n = (b^{1−n} − a^{1−n})/((n − 1)(a − b))`, divided out by hand
/// for `n = 3, 4`; `∫₀¹ x/(ax + b(1 − x))³ dx = 1/(2a²b)` (the Beta integral with a segment).
#[test]
fn a_rational_value_is_not_divided_by_the_difference() {
    let ctx = Context::new();
    let symbols = declare(&ctx, "a:positive,b:positive");
    let p = |s: &str| ctx.parse(s).unwrap();
    for (f, expected) in [
        ("(a*x + b*(1 - x))^(-3)", "(a + b)/(2*a^2*b^2)"),
        ("(a*x + b*(1 - x))^(-4)", "(a^2 + a*b + b^2)/(3*a^3*b^3)"),
        ("x*(a*x + b*(1 - x))^(-3)", "1/(2*a^2*b)"),
    ] {
        let v = p(f).integrate_definite(&symbols[0].1, &p("0"), &p("1"));
        assert!(
            (&v - p(expected)).ratsimp().is_zero_structural(),
            "{f}: {v}"
        );
        assert!(!v.to_string().contains("Piecewise"), "{f}: {v}");
    }
}

/// High orders come back at once, with the value or a refusal.  Up to 0.60.1 each was refused.
///
/// Oracle: with `y = ax + b(1 − x)`, `∫₀¹ y^{−n} dx = (b^{1−n} − a^{1−n})/((n − 1)(a − b))`, and
/// `b^{−n}` for `a = b`, in exact arithmetic for `n = 25`.
#[test]
fn a_high_order_returns_promptly() {
    let timer = CpuTimer::start();
    for n in ["25", "200", "1000000000"] {
        let ctx = Context::new();
        let symbols = declare(&ctx, "a:positive,b:positive");
        let p = |s: &str| ctx.parse(s).unwrap();
        let f = p(&format!("(a*x + b*(1 - x))^(-{n})"));
        let v = f.integrate_definite(&symbols[0].1, &p("0"), &p("1"));
        if n == "25" {
            let at = |b: &str| {
                v.subs(&symbols[1].1, &p("3"))
                    .subs(&symbols[2].1, &p(b))
                    .eval()
            };
            assert_eq!(at("2"), p("(2^(-24) - 3^(-24))/24").eval(), "{v}");
            assert_eq!(at("3"), p("3^(-25)").eval(), "{v}");
        }
    }
    timer.assert_within(Duration::from_secs(5), "orders 25 to 10^9");
}
