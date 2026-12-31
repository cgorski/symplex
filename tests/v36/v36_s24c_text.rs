//! Tests of block 24 (0.66.0), lane AUDIT-TEXT: the parser and the printers.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.65.0, release build.

use symplex::prelude::*;

/// The expression `text` is read as, in a context of its own.
fn read(text: &str) -> (Context, Ex) {
    let ctx = Context::new();
    let e = ctx.parse(text).unwrap_or_else(|e| panic!("{text}: {e}"));
    (ctx, e)
}

fn refused(text: &str, says: &str) {
    let e = Context::new().parse(text).expect_err(text).to_string();
    assert!(e.contains(says), "{text}: {e}");
}

/// Before: `i^2 + 1` in a symbol `i` read back as 0, and the same for 17
/// other names of constants, for `x y` (a product), `a+b`, `2x` and `-1`.
/// Oracle: the saved JSON of both.
#[test]
fn a_symbol_of_any_name_reads_back_in_every_context() {
    for name in [
        "i",
        "e",
        "E",
        "I",
        "pi",
        "Pi",
        "PI",
        "π",
        "oo",
        "inf",
        "Inf",
        "nan",
        "NaN",
        "Infinity",
        "zoo",
        "EulerGamma",
        "euler_gamma",
        "Catalan",
        "GoldenRatio",
        "golden_ratio",
        "x y",
        "a+b",
        "2x",
        "x-1",
        "f(x)",
        "-1",
        "3",
        "sin",
        "Log",
        "sqrt",
        "True",
        "not",
        "and",
        "OR",
        "if",
        "α",
        "x₁",
        "ħ",
        "x_1",
        "lambda",
        "gamma",
        "of",
        "a.b",
        "50%",
        "'",
        "2*'a'",
        "it's",
        " ",
        "d",
    ] {
        let ctx = Context::new();
        let s = ctx.symbol(name);
        let e = (&s.powi(2) + 1) * ctx.symbol("t") + 3 * &s;
        let text = e.to_string();
        assert_eq!(ctx.parse(&text).unwrap(), e, "{name}: {text}");
        let new = Context::new().parse(&text).unwrap();
        assert_eq!(
            new.to_json().unwrap(),
            e.to_json().unwrap(),
            "{name}: {text}"
        );
        let relation = s.gt(&ctx.int(0));
        let back = Context::new().parse_bool(&relation.to_string()).unwrap();
        assert_eq!(back.to_json().unwrap(), relation.to_json().unwrap());
    }
    // A name with a prime keeps its look and is refused, never misread.
    let ctx = Context::new();
    let e = ctx.symbol("x'") + ctx.symbol("y''");
    assert_eq!(e.to_string(), "x' + y''");
    assert!(ctx.parse(&e.to_string()).is_err());
}

/// The names are given bare to the functions that take names, also by the
/// library itself.  Oracle: the root of `i² = 2`.
#[test]
fn a_quoted_symbol_keeps_its_name() {
    let ctx = Context::new();
    let i = ctx.symbol("i");
    assert_eq!(i.to_string(), "'i'");
    assert_eq!(i.as_symbol().unwrap().name(), "i");
    let f = (&i.powi(2) - 2).compile(&["i"]).unwrap();
    assert_eq!(f.call(&[3.0]), 7.0);
    let root = (&i.powi(2) - 2).solve_numeric(&i, 1.0, 50, 1e-12).unwrap();
    assert!((root - 2f64.sqrt()).abs() < 1e-9, "{root}");
}

/// A typed name that is a constant and a symbol of the context is refused,
/// with both spellings.  Before: silently the constant.
#[test]
fn a_constant_that_is_also_a_symbol_is_not_guessed() {
    let ctx = Context::new();
    assert_eq!(ctx.parse("3 + 4i").unwrap(), 3 + 4 * ctx.i_unit());
    let i = ctx.symbol("i");
    let e = ctx.parse("3 + 4i").unwrap_err().to_string();
    assert!(e.contains("'i'") && e.contains("sqrt(-1)"), "{e}");
    assert_eq!(ctx.parse("3 + 4*'i'").unwrap(), 3 + 4 * &i);
    assert_eq!(ctx.parse("3 + 4I").unwrap(), 3 + 4 * ctx.i_unit());
    // The constant prints in its second form beside a symbol of its name.
    let big = ctx.symbol("I");
    let both = &big + ctx.i_unit();
    assert_eq!(ctx.parse(&both.to_string()).unwrap(), both);
}

/// Before: a physical constant `c` read back as a symbol without a value.
#[test]
fn a_physical_constant_reads_back_in_its_context() {
    let ctx = Context::new();
    let c = ctx.physical_constant("c", ctx.int(299_792_458));
    let e = ctx.symbol("m") * c.powi(2);
    assert_eq!(ctx.parse(&e.to_string()).unwrap(), e);
}

/// Before: `sin x` was `sin*x`, `sin^2(x)` was `x*sin^2`, in `parse_implicit`
/// a refusal.  Oracle: sin² + cos² = 1 at a point.
#[test]
fn a_function_name_is_not_a_factor() {
    refused("sin x", "sin(x)");
    refused("2 ln x", "ln(x)");
    refused("sin -x", "sin(x)");
    refused("1/sin x", "sin(x)");
    refused("sin^-1(x)", "asin");
    refused("sin of x", "sin(x)");
    for text in ["sin^2(x)", "sin**2(x)", "sin²(x)", "sin^(2)(x)"] {
        let (ctx, e) = read(text);
        assert_eq!(e, ctx.symbol("x").sin().powi(2), "{text}");
    }
    let ctx = Context::new();
    let x = ctx.symbol("x");
    for (text, want) in [
        ("sin^2 x", x.sin().powi(2)),
        ("sin^2 2x", (2 * &x).sin().powi(2)),
        ("x sin^2 x", &x * x.sin().powi(2)),
        ("sin^2(x) cos^2(x)", x.sin().powi(2) * x.cos().powi(2)),
        ("arcsec x", ctx.parse("asec(x)").unwrap()),
        ("gamma*x", ctx.symbol("gamma") * &x),
        ("2C(5, 2)", ctx.parse("2*binomial(5, 2)").unwrap()),
    ] {
        assert_eq!(ctx.parse_implicit(text).unwrap(), want, "{text}");
    }
    for text in ["log3(x)", "round(x)", "sin^-1 x", "sqrt of x"] {
        assert!(ctx.parse_implicit(text).is_err(), "{text}");
    }
    assert_eq!(ctx.parse_implicit("x(x+1)").unwrap(), &x * (&x + 1));
}

/// Before: `1 000 000` was 0, `2 1/2` was 1, `1_000` a symbol `_000`, `0x10`
/// 0, and `5!!` was `(5!)!` (the double factorial is 5·3·1 = 15).
#[test]
fn numbers_as_they_are_typed() {
    refused("1 000 000", "two numbers");
    refused("2 1/2", "2 + 1/2");
    refused("1_000", "without '_'");
    refused("0x10", "decimal");
    refused("3!!!", "factorial");
    for (text, want) in [
        ("5!!", 15),
        ("7!!", 105),
        ("(3!)!", 720),
        ("3! !", 720),
        ("+5", 5),
        ("5.", 5),
    ] {
        let (ctx, e) = read(text);
        assert_eq!(e.eval(), ctx.int(want), "{text}");
    }
    let (ctx, e) = read(".5x + 1.5e-3");
    assert_eq!(
        e,
        ctx.rational(1, 2) * ctx.symbol("x") + ctx.rational(3, 2000)
    );
}

/// Before: `derivative of x^2` was the product `derivative*of*x^2`, `x == 1
/// OR y > 0` compared with `OR*y`.
#[test]
fn words_are_not_multiplied() {
    for text in [
        "derivative of x^2",
        "integrate x^2 dx",
        "2 times x",
        "x squared",
        "10 mod 3",
        "max x y",
        "5 percent",
        "square root of x",
    ] {
        refused(text, "is a word");
    }
    refused("d/dx x^2", "Derivative(f, x)");
    // With a `*` they are names like any other.
    let (ctx, e) = read("of*x + sum + d/dx*y");
    assert!(e.free_symbols().contains(&ctx.symbol("of")));
    let ctx = Context::new();
    let p = ctx.parse_bool("x > 0 AND NOT y > 1 OR x == 5").unwrap();
    assert_eq!(p, ctx.parse_bool("x > 0 & !(y > 1) | x == 5").unwrap());
    assert!(ctx.parse_bool("x == 1 OR y").is_err());
}

/// Before: `w(x, t)` was Lambert's W, `b(x, y)` the beta function, `c(5, 2)`
/// a binomial, also in `Context::apply`; `Li(x)` was `li(x)` (they differ by
/// li(2) = 1.045…), `chi(x)` the hyperbolic cosine integral.
#[test]
fn lower_case_letters_are_the_users_functions() {
    let ctx = Context::new();
    let (x, t) = (ctx.symbol("x"), ctx.symbol("t"));
    assert!(ctx.parse("w(x, t)").is_err());
    let w = ctx.apply("w", &[&x, &t]).unwrap();
    assert_eq!(w.to_string(), "w(x, t)");
    assert_eq!(ctx.parse("w(x, t)").unwrap(), w);
    assert_eq!(ctx.parse("W(x)").unwrap(), x.lambertw());
    assert!(ctx.apply("c", &[&t]).is_ok());
    refused("Li(x)", "li(2)");
    refused("si(x)", "pi/2");
    refused("chi(x)", "Chi(x)");
}

/// Before: refused, `²` with a broken character in the message.
/// Oracle: the same formulas in ASCII.
#[test]
fn the_signs_of_print_are_read() {
    let ctx = Context::new();
    for (text, ascii) in [
        ("|x|", "abs(x)"),
        ("2|x|", "2*abs(x)"),
        ("|x||y|", "abs(x)*abs(y)"),
        ("||x| - 1|", "abs(abs(x) - 1)"),
        ("|x*|y - 1||", "abs(x*abs(y - 1))"),
        ("2π x", "2*pi*x"),
        ("x²y⁻¹", "x^2*y^(-1)"),
        ("-x²", "-(x^2)"),
        ("2·x × 3 ÷ y", "2*x*3/y"),
        ("x − 1", "x - 1"),
        ("√2x", "sqrt(2)*x"),
        ("√(x + 1)", "sqrt(x + 1)"),
        ("α + β₁", "'α' + 'β₁'"),
        ("∞", "oo"),
        ("log10(x)", "ln(x)/ln(10)"),
        ("log2(x)", "ln(x)/ln(2)"),
    ] {
        assert_eq!(
            ctx.parse(text).unwrap(),
            ctx.parse(ascii).unwrap(),
            "{text}"
        );
    }
    assert_eq!(
        ctx.parse_bool("x ≥ 0 ∧ |y| ≠ 1").unwrap(),
        ctx.parse_bool("x >= 0 & abs(y) != 1").unwrap()
    );
    refused("√x²", "√(x^2)");
    refused("|x|y|z|", "abs(y)");
    refused("2ⁿ", "'ⁿ'");
    refused("x½", "'½'");
    refused("Sin[x]", "round brackets");
    refused(r"\frac{1}{2}", "LaTeX");
    refused("x = 2", "equation");
    refused("Sum(i^2, i=1..3)", "'i'");
}

/// Before (each read by its rules): `23^{x}`; `\sum k + 1`, one more than
/// the sum; `\sum k^{2}` for the square of a sum; `a \lor b \land c`;
/// `-\frac{1}{2}!`; a comment behind `%`; no variables of a transform.
/// Oracle: a reader of our own (Python, 4,890 formulas compared as values).
#[test]
fn latex_brackets() {
    let ctx = Context::new();
    let tex = |s: &str| ctx.parse(s).unwrap().to_latex();
    for name in ["f", "g"] {
        ctx.apply(name, &[&ctx.symbol("x")]).unwrap();
    }
    for (text, want) in [
        ("2*3^x", r"2 \cdot 3^{x}"),
        ("Sum(k + 1, k=1..n)", r"\sum_{k=1}^{n} \left(k + 1\right)"),
        ("Sum(-k, k=1..n)", r"\sum_{k=1}^{n} \left(-k\right)"),
        ("Sum(k, k=1..n)^2", r"\left(\sum_{k=1}^{n} k\right)^{2}"),
        (
            "Integral(f(x), x)^2",
            r"\left(\int f\left(x\right)\, dx\right)^{2}",
        ),
        (
            "Derivative(f(x), x)^2",
            r"\left(\frac{d}{dx} f\left(x\right)\right)^{2}",
        ),
        (
            "Limit(f(x) + 1, x, 0)",
            r"\lim_{x \to 0} \left(f\left(x\right) + 1\right)",
        ),
        ("(-1/2)!", r"\left(-\frac{1}{2}\right)!"),
        ("x - 3/y", r"x - \frac{3}{y}"),
        ("3/2/x", r"\frac{3}{2x}"),
        ("(-oo)^x", r"\left(-\infty\right)^{x}"),
        ("-x^2", "-x^{2}"),
        ("(-x)^y", r"\left(-x\right)^{y}"),
        ("a/(b*c)", r"\frac{a}{b c}"),
    ] {
        assert_eq!(tex(text), want, "{text}");
    }
    let logic = |s: &str| ctx.parse_bool(s).unwrap().to_latex();
    assert_eq!(
        logic("(x > 0 | y > 0) & a > 0"),
        r"\left(x > 0 \lor y > 0\right) \land a > 0"
    );
    assert_eq!(
        logic("!(x > 0 & y > 0)"),
        r"\lnot \left(x > 0 \land y > 0\right)"
    );
    assert_eq!(ctx.symbol("a%b").to_latex(), r"a\%b");
    assert_eq!(ctx.symbol("v_a_b_c").to_latex(), r"v_{a_{b_c}}");
    let phi = ctx.apply("phi", &[&ctx.symbol("x")]).unwrap();
    assert_eq!(phi.to_latex(), r"\phi\left(x\right)");
}

/// Before: `2⁢3^x` with an invisible sign, a sum without its bracket, and a
/// one-sided limit that tended to an interval.
#[test]
fn mathml_brackets() {
    let ctx = Context::new();
    let mml = |s: &str| ctx.parse(s).unwrap().to_mathml().unwrap();
    assert!(mml("2*3^x").contains("<mn>2</mn><mo>&#x22C5;</mo>"));
    let bracket = "<mrow><mo>(</mo>";
    assert!(mml("Sum(k + 1, k=1..n)").contains(&format!("</munderover>{bracket}")));
    assert!(mml("Sum(k, k=1..n)^2").contains(&format!("<msup>{bracket}")));
    assert!(mml("(-1/2)!").contains(bracket));
    let limit = mml("Limit(1/x, x, 0, left)");
    assert!(
        limit.contains("<msup><mn>0</mn><mo>-</mo></msup>"),
        "{limit}"
    );
    let limit = mml("Limit(1/x, x, a + 1, right)");
    assert!(
        limit.contains("<mo>)</mo></mrow><mo>+</mo></msup>"),
        "{limit}"
    );
}

/// Before: `x - y*1 + z` for `x - y*(1 + z)`, `-1` with the exponent `n` for
/// `(-1)^n`, `lgamma(x)` and `psi(x)`, which the parser does not know, `∞` in
/// ASCII.  Oracle: the parser on the texts of one line.
#[test]
fn pretty_brackets() {
    let ctx = Context::new();
    for text in [
        "nan",
        "x - y*(1 + z)",
        "loggamma(x)",
        "digamma(x) + oo*y",
        "2*abs(x) - 1",
        "'i' - 1",
    ] {
        let e = ctx.parse(text).unwrap();
        assert_eq!(
            ctx.parse(&e.pretty_ascii()).unwrap(),
            e,
            "{}",
            e.pretty_ascii()
        );
    }
    assert!(ctx.parse("(-1)^n").unwrap().pretty_ascii().contains("(-1)"));
    assert!(
        ctx.parse("(1/2)!").unwrap().pretty_ascii().contains(")!") || {
            let shown = ctx.parse("(1/2)!").unwrap().pretty_ascii();
            shown.contains('\\') && shown.contains('!')
        }
    );
}

/// Before: `UniversalSet`, which holds every value, real or not
/// (`transforms/sets.rs`), was written as the set of the real numbers; and
/// `Symbol('a'')`.
#[test]
fn the_universal_set_and_srepr() {
    let ctx = Context::new();
    let all = ctx.universal_set();
    assert_eq!(all.to_latex(), r"\mathbb{U}");
    assert!(all.to_mathml().unwrap().contains(">U<"));
    assert_eq!(ctx.symbol("a'").to_srepr(), r"Symbol('a\'')");
}

/// Before: each refused.  Oracle: SymPy's meaning of the same text, written in
/// this library's form.
#[test]
fn sympy_spellings() {
    let ctx = Context::new();
    ctx.apply("f", &[&ctx.symbol("x")]).unwrap();
    for (text, ours) in [
        ("Rational(1, 2)*x", "x/2"),
        ("Integer(3) + Symbol('x')", "3 + x"),
        ("Sum(k**2, (k, 1, n))", "Sum(k^2, k=1..n)"),
        ("Product(k, (k, 1, 5))", "Product(k, k=1..5)"),
        (
            "Sum(j*k, (j, 1, k), (k, 1, n))",
            "Sum(Sum(j*k, j=1..k), k=1..n)",
        ),
        ("Integral(x**2, (x, 0, 1))", "Integral(x^2, x, 0, 1)"),
        (
            "Derivative(f(x), x, 2)",
            "Derivative(Derivative(f(x), x), x)",
        ),
        (
            "Derivative(f(x), (x, 2))",
            "Derivative(Derivative(f(x), x), x)",
        ),
        ("Limit(1/x, x, 0, '-')", "Limit(1/x, x, 0, left)"),
        (
            "Piecewise((x, x > 0), (0, True))",
            "Piecewise(x if x > 0, 0 if True)",
        ),
        (
            "Piecewise((max(x, 1), (x > 0)), ((x + 1), True))",
            "Piecewise(max(x, 1) if x > 0, x + 1 if True)",
        ),
        (
            "Piecewise((x + 1)*2 if x > 0, 0 if True)",
            "Piecewise(2*(x + 1) if x > 0, 0 if True)",
        ),
    ] {
        assert_eq!(ctx.parse(text).unwrap(), ctx.parse(ours).unwrap(), "{text}");
    }
    for text in [
        "Derivative(f(x), x, 1/2)",
        "Sum(k, (k, 1))",
        "Rational(1, 0)",
        "Integral(x, (2, 0, 1))",
    ] {
        assert!(ctx.parse(text).is_err(), "{text}");
    }
}

/// Before: `ComputationFailed` with the position in the words only.
#[test]
fn a_parse_error_has_its_position() {
    let ctx = Context::new();
    let e = ctx.parse("x + ").unwrap_err();
    assert_eq!(e.kind(), symplex::errors::ErrorKind::Syntax);
    assert_eq!(e.position(), Some(4));
    assert!(
        e.to_string().starts_with("parse error at position 4"),
        "{e}"
    );
    assert!(ctx.parse("√√").is_err() && ctx.parse("²").is_err());
}

/// Before: `to_latex` and `pretty` of 10,000 levels of `sin(· + 1)` ended the
/// program with a stack overflow (the main thread, 8 MB; a test thread has 2).
#[test]
fn deep_formulas_are_printed() {
    let ctx = Context::new();
    let mut e = ctx.symbol("x");
    for _ in 0..20_000 {
        e = 1 / ((&e + 1).sin() * 3 + 2);
    }
    let tex = e.to_latex();
    assert_eq!(tex.matches(r"\sin").count(), 20_000);
    assert_eq!(e.pretty_ascii(), e.to_string());
}

/// Before: `min(x)`, as `Arena::func` builds and prints it, was refused, and
/// `to_mathml` of an unevaluated series was an error.
#[test]
fn what_is_printed_has_every_form() {
    let ctx = Context::new();
    let e = ctx.parse("min(x) + max(x, 2)").unwrap();
    assert_eq!(ctx.parse(&e.to_string()).unwrap(), e);
    let s = ctx.parse("Series(sin(x), x, 0, 4)").unwrap();
    assert!(s.to_mathml().unwrap().contains("<mi>Series</mi>"));
}

/// Before: a sum was built term by term, every partial sum a node: 2,000 terms
/// took 1.6 s and 20,000 did not end (release build).  Oracle: the sum of the
/// terms made without the parser.
#[test]
fn a_long_sum_is_read_at_once() {
    let ctx = Context::new();
    let terms: Vec<Ex> = (1..=10_000)
        .map(|k| ctx.int(k) * ctx.symbol(&format!("x{}", k % 97)).powi(k % 89 + 1))
        .collect();
    let sum = ctx.sum(terms.iter());
    let text = sum.to_string();
    let back = crate::perf_assert::assert_fast!(
        std::time::Duration::from_secs(20),
        ctx.parse(&text),
        "10,000 terms"
    );
    assert_eq!(back.unwrap(), sum);
    // The same values as term by term.
    for (text, want) in [
        ("oo - 1 + x - oo", "nan"),
        ("x - x + 0", "0"),
        ("1 - 2 - 3 + 4", "0"),
    ] {
        assert_eq!(ctx.parse(text).unwrap().eval().to_string(), want, "{text}");
    }
}

/// `2πr` was refused up to 0.65 (`unexpected character 'π'`).  `π` is the constant wherever it stands, as `∞` is, and
/// a symbol with a `π` in its name has quotes.  Oracle: the same formula in ASCII.
#[test]
fn pi_is_a_sign_and_no_letter_of_a_name() {
    for (typed, ascii) in [
        ("2πr", "2*pi*r"),
        ("πr²", "pi*r^2"),
        ("πd", "pi*d"),
        ("4/3πr^3", "4/3*pi*r^3"),
        ("sin(2πft)", "sin(2*pi*ft)"),
        ("1/(2πfC)", "1/(2*pi*fC)"),
        ("e^(iπ)", "-1"),
        ("2πi", "2*pi*I"),
        ("x·π", "x*pi"),
        ("rπ", "r*pi"),
        ("ππ", "pi^2"),
        ("√π", "sqrt(pi)"),
    ] {
        let ctx = Context::new();
        let right = ctx.parse(ascii).unwrap();
        assert_eq!(ctx.parse(typed).unwrap(), right, "{typed}");
        assert_eq!(ctx.parse_implicit(typed).unwrap(), right, "{typed}");
    }
    let ctx = Context::new();
    // Before a bracket `parse` takes functions only, `pi(r + 1)` as `π(r + 1)`; `parse_implicit` reads the product.
    let right = ctx.parse("2*pi*(r + 1)").unwrap();
    assert_eq!(ctx.parse_implicit("2π(r + 1)").unwrap(), right);
    assert!(ctx.parse("2π(r + 1)").is_err() && ctx.parse("2pi(r + 1)").is_err());
    for name in ["πr", "rπ", "x_π", "π"] {
        let e = 2 * ctx.symbol(name);
        assert_eq!(e.to_string(), format!("2*'{name}'"));
        assert_eq!(
            Context::new().parse(&e.to_string()).unwrap().to_string(),
            e.to_string()
        );
    }
}

/// `pretty` writes the gamma, zeta and digamma functions as `Γ(x)`, `ζ(x)`, `ψ(x)`: typed, they are refused with what to
/// write, also by `parse_implicit`, which would read a product.  A symbol of that name is a factor as before.
#[test]
fn a_greek_function_of_print_is_no_product() {
    for (text, says) in [
        ("Γ(x)", "gamma(x)"),
        ("ζ(2)", "zeta(x)"),
        ("ψ(x + 1)", "digamma(x)"),
    ] {
        let ctx = Context::new();
        for e in [ctx.parse(text), ctx.parse_implicit(text)] {
            let e = e.unwrap_err().to_string();
            assert!(e.contains(says), "{text}: {e}");
        }
    }
    let ctx = Context::new();
    let (zeta, x) = (ctx.symbol("ζ"), ctx.symbol("x"));
    assert_eq!(ctx.parse_implicit("ζ(x + 1)").unwrap(), &zeta * (&x + 1));
    assert_eq!(ctx.parse("2ζ*x").unwrap(), 2 * &zeta * &x);
}
