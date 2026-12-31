//! Tests of block 23 (0.65.0), lane S2: integrals and roots found beside the repairs of block 22.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.64.0, release build.

use symplex::prelude::*;

/// A context with the symbols `kinds` names declared (`"x:real,c:positive"`), and `x`.
fn declared(kinds: &str) -> (Context, Ex) {
    let ctx = Context::new();
    for (name, kind) in kinds.split(',').filter_map(|k| k.split_once(':')) {
        let kind = match kind {
            "real" => Assumption::Real,
            "positive" => Assumption::Positive,
            "negative" => Assumption::Negative,
            other => panic!("assumption {other}"),
        };
        ctx.symbol_with(name, &[kind]).unwrap();
    }
    let x = ctx.symbol("x");
    (ctx, x)
}

/// The roots `solve` returns, written and sorted.
fn roots(kinds: &str, equation: &str) -> Vec<String> {
    let (ctx, x) = declared(kinds);
    let mut out: Vec<String> = ctx
        .parse(equation)
        .unwrap()
        .solve(&x)
        .unwrap_or_else(|e| panic!("{equation} [{kinds}]: {e}"))
        .iter()
        .map(ToString::to_string)
        .collect();
    out.sort();
    out
}

/// Does `solve` say that there is no solution?
fn no_solution(kinds: &str, equation: &str) -> bool {
    let (ctx, x) = declared(kinds);
    matches!(
        ctx.parse(equation).unwrap().solve(&x),
        Err(SymplexError::NoSolution { .. })
    )
}

/// `exp(2*x) + (c+1)*exp(x) = 0` had two roots, `ln(-c/2 + sqrt(c^2 + 2*c + 1)/2 - 1/2)` and the right one: the first
/// is `ln(0)` for every positive `c`.  The quadratic in `t = exp(x)` has the root `t = 0`, written with a square root.
///
/// Oracle: mpmath at `c = 2`: `exp(2*x) + 3*exp(x)` is 0 at `log(-3) = 1.0986 + 3.1416j`, and `(-3 + sqrt(9))/2 = 0`.
#[test]
fn a_logarithm_of_zero_is_no_root() {
    assert_eq!(
        roots("c:positive", "exp(2*x) + (c+1)*exp(x)"),
        ["ln(-c - 1)"]
    );
    assert_eq!(roots("c:real", "exp(2*x) + (c+1)*exp(x)"), ["ln(-c - 1)"]);
    assert_eq!(
        roots("c:real", "exp(2*x) + (c^2+1)*exp(x)"),
        ["ln(-c^2 - 1)"]
    );
    assert_eq!(
        roots("c:positive,k:positive", "exp(2*x) + (c+k)*exp(x)"),
        ["ln(-c - k)"]
    );
    assert_eq!(roots("c:positive", "4^x + (c+1)*2^x"), ["ln(-c - 1)/ln(2)"]);
    // the root 0 itself is written 0 (before: `-c/2 + sqrt(c^2 + 2*c + 1)/2 - 1/2`)
    assert_eq!(roots("c:positive", "x^2 + (c+1)*x"), ["-c - 1", "0"]);
    assert_eq!(
        roots("c:positive", "ln(x)^2 + (c+1)*ln(x)"),
        ["1", "exp(-c - 1)"]
    );
}

/// What the repair must not touch: an equation without a root stays "no solution" (a wider repair in block 22 made
/// 117 golden results refusals), and a cubic in `exp(x)` keeps its short roots.
///
/// Oracle: `y^x` and `exp(x)*(c+1)` have no zero; `t^3 + (c+1)*t^2 + c*t = t*(t+1)*(t+c)`.
#[test]
fn no_solution_stays_no_solution() {
    assert!(no_solution("", "y^x"));
    assert!(no_solution("", "(y+1)^x"));
    assert!(no_solution("", "(y-oo)^x"));
    assert!(no_solution("c:positive", "exp(x)*(c+1)"));
    assert_eq!(
        roots("c:positive", "exp(3*x) + (c+1)*exp(2*x) + c*exp(x)"),
        ["ln(-c)", "pi*I"]
    );
}

/// `(x^2 - (1/a)^2)/(x - 1/a) = 0` for a real `a` had the roots `1/|a|` and `-1/|a|`: one of them is the pole `1/a`.
/// The common factor over the fractions in `a` was not seen.  The same for the four like it.
///
/// Oracle: exact, `x^2 - 1/a^2 = (x - 1/a)*(x + 1/a)`; `x^2 - (1/a + b)*x + b/a = (x - 1/a)*(x - b)`.
#[test]
fn a_zero_of_the_denominator_is_no_root() {
    for kinds in ["a:real", "a:positive", ""] {
        assert_eq!(roots(kinds, "(x^2-(1/a)^2)/(x-1/a)"), ["-1/a"], "[{kinds}]");
    }
    assert_eq!(roots("a:real", "(x^2-(1/a)^2)/(x^2-(1/a)*x)"), ["-1/a"]);
    for kinds in ["a:real,b:real", "a:positive,b:positive"] {
        assert_eq!(roots(kinds, "(x^2-((1/a)+b)*x+(1/a)*b)/(x-(1/a))"), ["b"]);
    }
    // the pole of one sign only: `a` is one for `a > 0` and a root for `a < 0`
    assert_eq!(roots("a:real", "(x^2-a^2)/(x-abs(a))"), ["-abs(a)"]);
    // a denominator with a parameter of its own is 0 at a single value of it only (`1/(2*a) +- 1/(2*|a|)` before)
    assert_eq!(roots("a:real,b:real", "(x^2-(1/a)*x)/(x-b)"), ["0", "1/a"]);
    // three roots before, the pole among them; the other two are not real
    let (ctx, x) = declared("c:real");
    let c = ctx.parse("c").unwrap();
    let equation = ctx.parse("(x^3-(1/c)^3)/(x-1/c)").unwrap();
    let found = equation.solve(&x).unwrap();
    assert_eq!(found.len(), 2);
    for at in [ctx.rational(7, 5), ctx.rational(-3, 2)] {
        for r in &found {
            let r = r.subs(&c, &at);
            assert!(r.eval_complex64().unwrap().im.abs() > 0.1);
            let left = equation.subs(&c, &at).subs(&x, &r);
            assert!(left.eval_complex64().unwrap().norm() < 1e-9);
        }
    }
}

/// The same poles where the parameters stand in a function (`x - exp(a)`), in one denominator of several, and where no
/// sign of `a` alone shows them: `sqrt(a^2 + 2*a + 1)` is a zero of `x - |a+1|` for every real `a`, and was a root.
/// A pole for one sign of the parameters only makes a root with a condition.
///
/// Oracle: exact factoring; mpmath at `a = 11/13`: `(x^2 - (a+1)^2)/(x - (a+1))` has the limit `2*(a+1)` at `a + 1`.
#[test]
fn a_pole_is_no_root_where_a_function_of_the_parameter_hides_it() {
    assert_eq!(
        roots("a:real", "(x^2-(a+1)^2)*(x-(a+1))^(-1)*(x-exp(a))^(-1)"),
        ["-a - 1"]
    );
    assert_eq!(
        roots("a:real", "(x^2-(exp(a)+1/a^2)*x+exp(a)/a^2)/(x-exp(a))"),
        ["a^(-2)"]
    );
    let refused = |kinds: &str, equation: &str| {
        let (ctx, x) = declared(kinds);
        match ctx.parse(equation).unwrap().solve(&x) {
            Err(e @ SymplexError::ComputationFailed { .. }) => e.to_string(),
            other => panic!("{equation} [{kinds}]: {other:?}"),
        }
    };
    let text = refused("a:real", "(x^2-(a+1)^2)/(x-abs(a+1))");
    assert!(
        text.contains("found the roots -sqrt(a^2 + 2*a + 1) but not necessarily all"),
        "{text}"
    );
    // `2*|a| - a` is `-3*a` for `a < 0`, a root; for `a > 0` it is the pole `a`
    let text = refused("a:real", "(x-a)/(x-sqrt(a^2))-2");
    assert!(text.contains("-a + 2*abs(a) only when 0 > a"), "{text}");
}

/// Refused in 0.64 although the real root was right: the two complex cube roots carried conditions on the parameters.
/// They are outside the domain of a real `x`, and for positive `c`, `d` the arguments of the logarithms add up to
/// `2*pi` there.
///
/// Oracle: mpmath, `2*log(x) + log((a^2+1)*x)` at `a = 2`, `x = 5^(-1/3)`: 0; the second equation at `c = 1`, `d = 3`,
/// `x = (e^2/6)^(1/3)*exp(2*pi*I/3)`: `6.2832j`.
#[test]
fn three_logarithms_have_one_root() {
    assert_eq!(
        roots("x:real,a:real", "2*ln(x) + ln((a^2+1)*x)"),
        ["(a^2 + 1)^(-1/3)"]
    );
    for kinds in ["c:positive,d:positive", "x:real,c:positive,d:positive"] {
        assert_eq!(
            roots(kinds, "ln((c+1)*x) + ln(d*x) + ln(x) - 2"),
            ["cbrt(exp(2)/(c*d + d))"]
        );
    }
}

/// `integral` from `lo` to `hi`, and its value at `a = at`.
fn definite(kinds: &str, f: &str, lo: &str, hi: &str, at: i64) -> (String, f64) {
    let (ctx, x) = declared(kinds);
    let p = |s: &str| ctx.parse(s).unwrap();
    let v = p(f).integrate_definite(&x, &p(lo), &p(hi));
    let number = v.subs(&p("a"), &ctx.int(at)).eval().eval_f64().unwrap();
    (v.to_string(), number)
}

/// `1/(x^2+a^2)^(3/2)` from 0 to 1 for a real `a` was refused (0.63: `a^(-2)/sqrt(a^2+1)` without a word about `a = 0`,
/// where the integral is infinite).  It is answered under its condition, and so are its neighbours.
///
/// Oracle: mpmath `quad` at `a = 2`: 0.111803398874989, at `a = -2` on `[-1, 1]`: 0.223606797749979, on `[0, oo)`: 0.25;
/// `1/(x^2+a^2)` on `[0, 1]`: 0.231823804500403.
#[test]
fn a_definite_integral_with_the_condition_of_its_parameter() {
    let f = "1/(x^2+a^2)^(3/2)";
    let (text, v) = definite("a:real", f, "0", "1", 2);
    assert_eq!(
        text,
        "Piecewise(a^(-2)/sqrt(a^2 + 1) if a != 0, Integral((a^2 + x^2)^(-3/2), x, 0, 1) if True)"
    );
    assert!((v - 0.111_803_398_874_989).abs() < 1e-14);
    let (_, v) = definite("a:real", f, "-1", "1", -2);
    assert!((v - 0.223_606_797_749_979).abs() < 1e-14);
    let (_, v) = definite("a:real", f, "0", "oo", 2);
    assert!((v - 0.25).abs() < 1e-14);
    let (_, v) = definite("a:real", "1/(x^2+a^2)", "0", "1", -2);
    assert!((v - 0.231_823_804_500_403).abs() < 1e-14);
    // declared signs settle it: the plain value, as before
    let (text, _) = definite("a:positive", f, "0", "1", 2);
    assert_eq!(text, "a^(-2)/sqrt(a^2 + 1)");
    // a divergent integral stays one, and `try_integrate_definite` still answers with a closed form or an error
    let (ctx, x) = declared("a:real");
    let (zero, one) = (ctx.int(0), ctx.int(1));
    let r = ctx
        .parse("a/x")
        .unwrap()
        .integrate_definite(&x, &zero, &one);
    assert!(r.is_definite_integral());
    assert!(
        ctx.parse(f)
            .unwrap()
            .try_integrate_definite(&x, &zero, &one)
            .is_err()
    );
}

/// Largest step of the antiderivative of `f` between neighbours of a grid over `[lo, hi]` (`n` to a unit), with `c` = 2.
fn largest_step(kinds: &str, f: &str, lo: i64, hi: i64, n: i64) -> f64 {
    let (ctx, x) = declared(kinds);
    let big_f = ctx.parse(f).unwrap().integrate(&x);
    assert!(!big_f.has_unevaluated(), "{f}");
    let big_f = big_f.subs(&ctx.parse("c").unwrap(), &ctx.int(2));
    let mut last = None;
    let mut step = 0.0_f64;
    for k in n * lo..=n * hi {
        // (off the zeros of the radicands)
        let at = &ctx.rational(k, n) + &ctx.rational(1, 1009);
        let v = big_f.subs(&x, &at).eval_complex64().unwrap();
        if let Some(w) = last.replace(v) {
            step = step.max((v - w).norm());
        }
    }
    step
}

/// `integrate(sqrt(1-x)*sqrt(1+x))` held `atan(sqrt(1+x)/sqrt(1-x))` and fell from `pi/2` to `-pi/2` at `x = 1`, where
/// the integrand is 0 and continuous; so did the products with `x^2`, `1/x^2`, and `sqrt(1-x)/sqrt(1+x)`.
///
/// Oracle: the integrands are at most 7 on the grids, so a continuous F moves by at most 0.11 between two points; the
/// steps were `pi/8 = 0.39` (`x^2*...`) to `2*pi` (`sqrt(1-x)/sqrt(1+x)`).
#[test]
fn no_step_where_a_square_root_ends() {
    for f in [
        "sqrt(1-x)*sqrt(1+x)",
        "x^2*sqrt(1-x)*sqrt(1+x)",
        "(1-x)^(3/2)*sqrt(1+x)",
        "sqrt(x-1)*sqrt(2-x)",
    ] {
        assert!(largest_step("", f, -1, 2, 64) < 0.2, "{f}");
    }
    for f in [
        "sqrt(1-x)/sqrt(1+x)",
        "sqrt(1-x)*sqrt(1+x)/x^2",
        "sqrt(1-x)*sqrt(1+x)/(x+2)",
        "sqrt(1-x^2)/(x+2)",
        "sqrt(4-x^2)/(x+3)",
    ] {
        assert!(largest_step("", f, 1, 3, 64) < 0.1, "{f}");
    }
}

/// `sqrt(x+c)/(1+x^2)`: a logarithm of the `RootSum`, `ln(sqrt(x+c) - t)`, crossed its cut at `x = -2.12` for `c = 2`
/// and F stepped by 4.7, where the integrand is imaginary and regular.  `ln(1 - sqrt(x+c)/t)` does not.
///
/// Oracle: mpmath on 3,200 points of `[-8, 8]`: largest difference 4.6977 for the old form, 0.0072 for the new one.
#[test]
fn no_step_in_the_logarithms_of_a_root_sum() {
    for f in [
        "sqrt(x+c)/(1+x^2)",
        "1/(sqrt(x+c)*(1+x^2))",
        "sqrt(c*x)/(1+x^2)",
    ] {
        assert!(largest_step("c:positive", f, -4, 3, 8) < 0.45, "{f}");
    }
}

/// `c^x = c^d` gave `ln(c^d)/ln(c)` alone, which for negative `c` and `d` is not real and not `d`: the real root was
/// missing without a word.  The same for `x^(3/2) = c^(3/2)` and a negative `c`, whose one root was `|c|*exp(-I*pi/3)`.
///
/// Oracle: mpmath at `c = -2`, `d = -1`: `log(c^d)/log(c) = 0.9072 + 0.4208j`; `x^(3/2) - c^(3/2)` is 0 at -2 and at
/// `2*exp(-I*pi/3) = 1 - 1.7321j`, and at no other point of the circle `|x| = 2`.
#[test]
fn the_root_written_in_the_equation_is_found() {
    for kinds in [
        "c:negative,d:negative",
        "x:real,c:negative,d:negative",
        "c:real,d:real",
        "",
    ] {
        assert_eq!(roots(kinds, "c^x - c^d"), ["d"], "[{kinds}]");
    }
    assert_eq!(roots("", "c^x - c^2"), ["2"]);
    // the power of a product is stored multiplied out: `4*c^2`
    for kinds in ["c:negative", "c:real", ""] {
        assert_eq!(roots(kinds, "(2*c)^x - (2*c)^2"), ["2"], "[{kinds}]");
        assert_eq!(roots(kinds, "(1/c)^(x+1) - (1/c)^3"), ["2"], "[{kinds}]");
    }
    for kinds in ["x:real,c:negative", "x:real,c:real", "c:positive"] {
        assert_eq!(roots(kinds, "x^(3/2) - c^(3/2)"), ["c"], "[{kinds}]");
    }
    assert_eq!(roots("", "x^(2/3) - c^(2/3)"), ["c"]);
    // both roots for a plain `x`, and for a `c` of unknown sign the refusal that names them
    let (ctx, x) = declared("c:negative");
    let c = ctx.parse("c").unwrap();
    let mut found: Vec<(f64, f64)> = ctx
        .parse("x^(3/2) - c^(3/2)")
        .unwrap()
        .solve(&x)
        .unwrap()
        .iter()
        .map(|r| r.subs(&c, &ctx.int(-2)).eval_complex64().unwrap())
        .map(|z| (z.re, z.im))
        .collect();
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    let want = [(-2.0, 0.0), (1.0, -1.732_050_807_568_877)];
    assert_eq!(found.len(), 2);
    for (f, w) in found.iter().zip(want) {
        assert!((f.0 - w.0).abs() < 1e-12 && (f.1 - w.1).abs() < 1e-12);
    }
    let (ctx, x) = declared("c:real");
    let e = ctx.parse("x^(3/2) - c^(3/2)").unwrap().solve(&x);
    let text = e.unwrap_err().to_string();
    assert!(
        text.contains("found the roots c but not necessarily all")
            && text.contains("only when 0 > c"),
        "{text}"
    );
}
