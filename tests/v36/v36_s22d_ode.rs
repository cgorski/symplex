//! Tests of block 22 (0.64.0), lane ODE: the unknown of a differential equation may be written `y(x)`.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.63.0, release build.

use std::time::Duration;

use symplex::errors::ErrorKind;
use symplex::ode::{
    OdeType, solve_ode_system, solve_ode_system_ivp, solve_ode_system_nonhomogeneous,
};
use symplex::prelude::*;

use crate::perf_assert::assert_fast;

/// A context in which the parser reads `y(…)`, and `x`, `y`, `y(x)`.
fn setting() -> (Context, Ex, Ex, Ex) {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let y = ctx.symbol("y");
    let yx = ctx.function("y").unwrap().apply(&[&x]);
    (ctx, x, y, yx)
}

/// The equation `text`, written in `y(x)`, and the same with the symbol `y`.
fn both(ctx: &Context, text: &str) -> (Ex, Ex) {
    (
        ctx.parse(text).unwrap(),
        ctx.parse(&text.replace("y(x)", "y")).unwrap(),
    )
}

/// The reason for which `text` is refused, solved for `func` in `var`: it is
/// an invalid argument, not a failed computation.
fn refusal(ctx: &Context, text: &str, func: &Ex, var: &Ex) -> String {
    let equation = ctx.parse(text).unwrap();
    let error = equation.try_solve_ode(func, var).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidArgument, "{text}: {error}");
    assert!(equation.solve_ode(func, var).has_unevaluated(), "{text}");
    assert_eq!(equation.classify_ode(func, var), OdeType::Unknown, "{text}");
    assert!(
        !equation.check_ode_solution(&ctx.int(0), func, var),
        "{text}"
    );
    error.to_string()
}

const D1: &str = "Derivative(y(x), x)";
const D2: &str = "Derivative(Derivative(y(x), x), x)";

/// Row B-C09-06.  Before: every equation in `y(x)` was "could not solve ODE", and the same equation in
/// `y` was solved.  Oracle: the residual of the answer is proved 0 by `check_ode_solution`, in both
/// notations; SymPy 1.14 `dsolve(…, Function('y')(x))` solves each of them.
#[test]
fn the_textbook_form_has_the_answer_of_the_plain_one() {
    for text in [
        format!("{D1} + 2*y(x)"),
        format!("{D1} - x"),
        format!("{D1} - x*y(x)"),
        format!("{D1} + y(x)/x - x^2"),
        format!("{D1} - y(x)^3"),
        format!("{D1} - (1 + y(x)^2)*cos(x)"),
        format!("{D1} + y(x) - x*y(x)^2"),
        format!("{D1} - (x^2 + y(x)^2)/(x*y(x))"),
        format!("{D1} - (y(x) - x)^2"),
        format!("2*x*y(x) + (x^2 + cos(y(x)))*{D1}"),
        format!("{D2} + y(x)"),
        format!("{D2} - 3*{D1} + 2*y(x) - exp(3*x)"),
        format!("{D2} + 2*{D1} + y(x)"),
        format!("{D2} + 4*y(x) - sin(2*x)"),
        format!("x^2*{D2} + x*{D1} - y(x)"),
        format!("{D2} - {D1}^3"),
        format!("Derivative({D2}, x) - {D1}"),
        format!("y(x) - x*{D1} - {D1}^2"),
        format!("exp(x)*({D2} + y(x) - tan(x))"),
    ] {
        let (ctx, x, y, yx) = setting();
        let (book, plain) = both(&ctx, &text);
        let answer = book
            .try_solve_ode(&yx, &x)
            .unwrap_or_else(|e| panic!("{text}: {e}"));
        let same = plain.try_solve_ode(&y, &x).unwrap();
        // An implicit answer has the unknown as the caller writes it.
        assert_eq!(answer.subs(&yx, &y), same, "{text}");
        assert!(!answer.contains(&y), "{text}: {answer}");
        assert_eq!(book.classify_ode(&yx, &x), plain.classify_ode(&y, &x));
        let families = book.solve_ode_all(&yx, &x).unwrap();
        let plain_families = plain.solve_ode_all(&y, &x).unwrap();
        assert_eq!(families.len(), plain_families.len(), "{text}");
        for (a, b) in families.iter().zip(&plain_families) {
            assert_eq!(a.subs(&yx, &y), *b, "{text}");
            assert_eq!(
                book.check_ode_solution(a, &yx, &x),
                plain.check_ode_solution(b, &y, &x),
                "{text}"
            );
        }
        if !answer.contains(&yx) {
            assert!(
                book.check_ode_solution(&answer, &yx, &x),
                "{text}: {answer}"
            );
        }
    }
}

/// `y(x)` from `Context::apply`, from a `FunctionSymbol` and from the parser is one expression, and its
/// derivative by `diff` or by `formal_diff` is one, so every way of writing the equation is read.
/// Before: "could not solve ODE".  Oracle: `C1·e^{−2x}` has the residual 0.
#[test]
fn every_way_to_write_the_application_is_read() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let applied = ctx.apply("y", &[&x]).unwrap();
    let function = ctx.function("y").unwrap().apply(&[&x]);
    let parsed = ctx.parse("y(x)").unwrap();
    for yx in [&applied, &function, &parsed] {
        for equation in [
            yx.diff(&x) + yx * 2,
            yx.formal_diff(&x) + yx * 2,
            ctx.parse("Derivative(y(x), x) + 2*y(x)").unwrap(),
        ] {
            let answer = equation.try_solve_ode(yx, &x).unwrap();
            assert_eq!(answer.to_string(), "C1*exp(-2*x)");
        }
    }
}

/// Story 27 of the plan of the units: the motion `x(t)` of a mass on a spring, `M·x″ + k·x = 0`,
/// `x(0) = a`, `x′(0) = 0`.  Before: refused, with no word on the spelling that works.  Oracle: `a·cos(t·√(k/M))`
/// by hand; the difference is 0 at 7 points to 1e-12.
#[test]
fn a_mass_on_a_spring() {
    let ctx = Context::new();
    let t = ctx.symbol("t");
    let positive = |name: &str| ctx.symbol_with(name, &[Assumption::Positive]).unwrap();
    let (mass, k, a) = (positive("M"), positive("k"), ctx.symbol("a"));
    let xt = ctx.function("x").unwrap().apply(&[&t]);
    let equation = &mass * xt.diff(&t).diff(&t) + &k * &xt;
    let at_rest = [
        InitialCondition {
            order: 0,
            x: ctx.int(0),
            value: a.clone(),
        },
        InitialCondition {
            order: 1,
            x: ctx.int(0),
            value: ctx.int(0),
        },
    ];
    let motion = equation.solve_ode_ivp(&xt, &t, &at_rest).unwrap();
    assert!(equation.check_ode_solution(&motion, &xt, &t), "{motion}");
    let expected = &a * (&t * (&k / &mass).sqrt()).cos();
    for n in 0..7 {
        let point = |e: &Ex| {
            e.subs(&t, &ctx.rational(n, 3))
                .subs(&k, &ctx.int(5))
                .subs(&mass, &ctx.int(2))
                .subs(&a, &ctx.int(3))
                .eval_f64()
                .unwrap()
        };
        assert!(
            (point(&motion) - point(&expected)).abs() < 1e-12,
            "{motion}"
        );
    }
}

/// What was declared for `y` holds for `y(x)`: with a positive unknown `√(y²)` is `y` and the answer of
/// `y′ = √(y²)` is explicit, without the declaration it is implicit, `y·ln|y|/√(y²) − C1 − x = 0`, as for the
/// symbol.  Before: both refused in `y(x)`.  Oracle: `C1·eˣ` has the residual 0 where it is positive; the
/// implicit answer `F = 0` gives `y′ = −F_x/F_y`, which is `√(y²) = 2` at `y = 2` and at `y = −2`.
#[test]
fn a_declaration_goes_with_the_unknown() {
    let text = format!("{D1} - sqrt(y(x)^2)");
    let (ctx, x, y, yx) = setting();
    let (book, plain) = both(&ctx, &text);
    let relation = plain.try_solve_ode(&y, &x).unwrap();
    assert_eq!(book.try_solve_ode(&yx, &x).unwrap().subs(&yx, &y), relation);
    let slope = -relation.diff(&x) / relation.diff(&y);
    for at in [2, -2] {
        let value = slope.subs(&y, &ctx.int(at)).eval_f64().unwrap();
        assert!((value - 2.0).abs() < 1e-14, "y = {at}: {value}");
    }

    let ctx = Context::new();
    let x = ctx.symbol("x");
    let y = ctx.symbol_with("y", &[Assumption::Positive]).unwrap();
    let yx = ctx.apply("y", &[&x]).unwrap();
    let (book, plain) = both(&ctx, &text);
    let answer = book.try_solve_ode(&yx, &x).unwrap();
    assert_eq!(answer.to_string(), "C1*exp(x)");
    assert_eq!(plain.try_solve_ode(&y, &x).unwrap(), answer);
}

/// An equation with a root or an absolute value of the unknown, with an initial value: the branch is
/// the one of the equation on both sides of the point, also where a factor is 0 at the point itself.
/// Before: the first group was refused; on the way to 0.64.0 `y′ = x·y·|y|`, `y(0) = −1` had `1/(−x²/2 − 1)`,
/// which solves `y′ = −x·y·|y|`, and the second group, right in 0.63.0, was refused.
/// Oracle: the initial value, and the residual at `x₀ ± 1/8`.
#[test]
fn an_initial_value_takes_the_branch_of_the_equation() {
    for (rhs, x0, y0) in [
        ("x*y(x)*abs(y(x))", 0, -1),
        ("x*y(x)*abs(y(x))", 0, 1),
        ("x^2*y(x)*abs(y(x))", 0, -1),
        ("(x - 1)*y(x)*abs(y(x))", 1, -2),
        ("y(x)*sqrt(y(x)^2)", 0, -1),
        ("sqrt(y(x)^3)", 0, 1),
        ("sqrt(2*y(x)^3)", 0, 1),
        ("x*sqrt(y(x)^3)", 1, 2),
        ("sqrt(y(x))*sqrt(y(x)^2)", 0, 1),
        ("x*sqrt(y(x))", 0, 1),
    ] {
        let (ctx, x, _, yx) = setting();
        let rhs = ctx.parse(rhs).unwrap();
        let start = InitialCondition {
            order: 0,
            x: ctx.int(x0),
            value: ctx.int(y0),
        };
        let answer = (yx.diff(&x) - &rhs)
            .solve_ode_ivp(&yx, &x, &[start])
            .unwrap_or_else(|e| panic!("{rhs}: {e}"));
        let at = |e: &Ex, p: Ex| e.subs(&x, &p).eval_f64().unwrap();
        assert!(at(&(&answer - ctx.int(y0)), ctx.int(x0)).abs() < 1e-14);
        let residual = answer.diff(&x) - rhs.subs(&yx, &answer);
        for near in [ctx.rational(1, 8), ctx.rational(-1, 8)] {
            let r = at(&residual, ctx.int(x0) + near);
            assert!(r.abs() < 1e-12, "{rhs}: {answer}: {r}");
        }
    }
}

/// `y′ = rhs`, `y(x0) = y0` for `y(x)`, the letters of `declared` with their assumption.
fn initial_value_problem(
    rhs: &str,
    declared: &[(&str, Assumption)],
    x0: &str,
    y0: &str,
) -> (Context, Ex, Result<Ex, SymplexError>) {
    let (ctx, x, _, yx) = setting();
    for (name, assumption) in declared {
        ctx.symbol_with(name, &[*assumption]).unwrap();
    }
    let start = InitialCondition {
        order: 0,
        x: ctx.parse(x0).unwrap(),
        value: ctx.parse(y0).unwrap(),
    };
    let equation = yx.diff(&x) - ctx.parse(rhs).unwrap();
    let answer = equation.solve_ode_ivp(&yx, &x, &[start]);
    (ctx, x, answer)
}

/// `answer` has the value `y0` at `x0` and solves `y′ = rhs` at `x0 ± 1/50`, for each value of `k`.
fn assert_solves(ctx: &Context, answer: &Ex, rhs: &str, x0: &str, y0: &str, values: &[Ex]) {
    let (x, k) = (ctx.symbol("x"), ctx.parse("k").unwrap());
    let yx = ctx.parse("y(x)").unwrap();
    let x0 = ctx.parse(x0).unwrap();
    let miss = answer - ctx.parse(y0).unwrap();
    let residual = answer.diff(&x) - ctx.parse(rhs).unwrap().subs(&yx, answer);
    for value in values {
        let at = |e: &Ex, p: &Ex| e.subs(&x, p).subs(&k, value).eval_f64().unwrap();
        assert!(at(&miss, &x0).abs() < 1e-13, "{rhs}, {y0}: {answer}");
        for near in [ctx.rational(1, 50), ctx.rational(-1, 50)] {
            let r = at(&residual, &(&x0 + near));
            assert!(
                r.abs() < 1e-10,
                "{rhs}, y({x0}) = {y0}, k = {value}: {answer}: {r}"
            );
        }
    }
}

/// With a parameter in the equation the branch of a root or of an absolute value is still the one of
/// the equation.  In 0.63.0 no fit was checked when a parameter was left in it: `y′ = k·(y − √y)`,
/// `y(0) = 1` had `(1 − 2·e^{kx/2})²`, whose slope at 0 is `2k` where the equation has 0 (right: 1), and
/// `y′ = −k·y^(2/3)`, `y(1) = −1` a real cubic, where the right side is not real.  The equations with
/// `|y|` and `√(y²)` were refused there; quadratic drag, `v′ = −k·v·|v|`, is among them.
/// Oracle: the initial value, and the residual at `x₀ ± 1/50` for three values of `k`.
#[test]
fn a_parameter_does_not_hide_the_wrong_branch() {
    let starts = [
        ("0", "2"),
        ("0", "-2"),
        ("1", "3"),
        ("1", "-3"),
        ("-1", "-1/2"),
    ];
    for rhs in [
        "-k*y(x)*abs(y(x))",
        "k*y(x)*abs(y(x))",
        "-k*y(x)*abs(y(x))*x",
        "-k*(y(x) - 1)*abs(y(x) - 1)",
        "-k*y(x)*sqrt(y(x)^2)",
        "k*y(x)*(y(x)^2)^(1/3)",
        "-k*y(x)^2",
        "k*sqrt(y(x)^4)",
    ] {
        for (x0, y0) in starts {
            for declared in [&[("k", Assumption::Positive)][..], &[]] {
                let (ctx, _, answer) = initial_value_problem(rhs, declared, x0, y0);
                let answer = answer.unwrap_or_else(|e| panic!("{rhs}, y({x0}) = {y0}: {e}"));
                let values = [ctx.rational(1, 2), ctx.int(2), ctx.rational(17, 5)];
                assert_solves(&ctx, &answer, rhs, x0, y0, &values);
            }
        }
    }
    for (rhs, x0, y0) in [
        ("-k*sqrt(y(x))", "0", "4"),
        ("k*sqrt(y(x))", "1", "4"),
        ("-k*x*sqrt(y(x))", "0", "1"),
        ("k*(y(x) - sqrt(y(x)))", "0", "1"),
        ("k*(y(x) - sqrt(y(x)))", "0", "4"),
        ("-k*y(x)*abs(y(x))/x", "1", "-3"),
        ("-k*y(x)*abs(y(x))/x", "1", "3"),
    ] {
        let (ctx, _, answer) = initial_value_problem(rhs, &[("k", Assumption::Positive)], x0, y0);
        let answer = answer.unwrap_or_else(|e| panic!("{rhs}, y({x0}) = {y0}: {e}"));
        let values = [ctx.rational(1, 2), ctx.int(2), ctx.rational(17, 5)];
        assert_solves(&ctx, &answer, rhs, x0, y0, &values);
    }
    let (ctx, x, answer) = initial_value_problem(
        "-k*y(x)*abs(y(x))",
        &[("k", Assumption::Positive)],
        "0",
        "-2",
    );
    let expected = -(ctx.parse("k").unwrap() * &x + ctx.rational(1, 2)).powi(-1);
    assert!((answer.unwrap() - expected).simplify().is_zero_structural());
}

/// An initial value whose sign decides the branch needs its declaration; where the other sign has no
/// real solution, it does not.  In 0.63.0 `y′ = √(k − y)`, `y(0) = 1` had `1 − x·√(k − 1) − x²/4`, which
/// falls where the equation rises.  Oracle: `c/(1 − cx)` solves `y′ = y²`, `c/(1 + cx)` solves `y′ = −y²`;
/// the drain of a tank `h′ = −k·√(2gh)` has `(1 − kx·√(g/2))²`; the residuals at two points.
#[test]
fn the_sign_of_an_initial_value_is_asked_for_where_it_matters() {
    let (_, _, answer) = initial_value_problem("y(x)*abs(y(x))", &[], "0", "c");
    let error = answer.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Undetermined);
    let reason = error.to_string();
    assert!(
        reason.contains("does not satisfy the equation for c = "),
        "{reason}"
    );
    assert!(reason.contains("can be declared"), "{reason}");
    // The formula for `c > 0` is not real for `c < 0`, where the problem is; and the sign of `g - 1/2`
    // depends on the size of `g`.
    for (rhs, x0, y0) in [
        ("k*y(x)*sqrt(abs(y(x)))", "0", "c"),
        ("k*(y(x) + g)*abs(y(x) + g)", "2", "-1/2"),
    ] {
        let real = [
            ("c", Assumption::Real),
            ("g", Assumption::Real),
            ("k", Assumption::Real),
        ];
        let (_, _, answer) = initial_value_problem(rhs, &real, x0, y0);
        assert!(answer.is_err(), "{rhs}: {}", answer.unwrap());
    }
    for (sign, c, expected) in [
        (Assumption::Positive, 3, "c/(1 - c*x)"),
        (Assumption::Negative, -3, "c/(1 + c*x)"),
    ] {
        let (ctx, x, answer) = initial_value_problem("y(x)*abs(y(x))", &[("c", sign)], "0", "c");
        let off = answer.unwrap() - ctx.parse(expected).unwrap();
        for p in [ctx.rational(1, 10), ctx.rational(-1, 7)] {
            let at = off.subs(&x, &p).subs(&ctx.parse("c").unwrap(), &ctx.int(c));
            assert!(at.eval_f64().unwrap().abs() < 1e-13, "{expected}");
        }
    }

    let (ctx, x, tank) = initial_value_problem("-k*sqrt(2*g*y(x))", &[], "0", "1");
    let off = tank.unwrap() - ctx.parse("(1 - k*x*sqrt(g/2))^2").unwrap();
    let (k, g) = (ctx.parse("k").unwrap(), ctx.parse("g").unwrap());
    let at = off
        .subs(&x, &ctx.rational(1, 9))
        .subs(&k, &ctx.rational(1, 2));
    assert!(at.subs(&g, &ctx.int(10)).eval_f64().unwrap().abs() < 1e-13);

    let (ctx, _, answer) =
        initial_value_problem("sqrt(k - y(x))", &[("k", Assumption::Positive)], "0", "1");
    let values = [ctx.int(2), ctx.int(5)];
    assert_solves(&ctx, &answer.unwrap(), "sqrt(k - y(x))", "0", "1", &values);
}

/// A start where the right side is 0 has the constant solution.  In 0.63.0 it was refused where no
/// member of the general solution takes the value: `y′ = y²`, `y(0) = 0` is not among `−1/(C1 + x)`.
/// Oracle: the constant makes both sides 0, and SymPy 1.14 `checkodesol` has it.
#[test]
fn a_start_at_rest_stays_there() {
    for (rhs, y0) in [
        ("y(x)^2", "0"),
        ("y(x)*(3 - y(x))", "3"),
        ("1 - y(x)^2", "1"),
        ("y(x)*ln(y(x))", "1"),
        ("k*y(x)*ln(y(x))", "1"),
        ("k*y(x)*ln(c/y(x))", "c"),
        ("abs(y(x))", "0"),
        ("-k*y(x)*abs(y(x))", "0"),
    ] {
        let signs = [("k", Assumption::Positive), ("c", Assumption::Positive)];
        let (ctx, _, answer) = initial_value_problem(rhs, &signs, "0", y0);
        let answer = answer.unwrap_or_else(|e| panic!("{rhs}: {e}"));
        assert_eq!(answer, ctx.parse(y0).unwrap(), "{rhs}");
    }
}

/// The general solution of an equation with `|y|` or `√(y²)` holds for both signs of the unknown.
/// In 0.63.0 it was left with an unevaluated integral.  Each explicit formula holds for one sign, so
/// `solve_ode` has the implicit solution and `solve_ode_all` both formulas.
/// Oracle: along `F(x, y) = 0` the slope is `−F_x/F_y`, compared with the right side at `y = ±2`; the
/// residual of each formula where it has its sign.
#[test]
fn a_general_solution_holds_for_both_signs() {
    for text in [
        "y(x)*abs(y(x))",
        "-3*y(x)*abs(y(x))",
        "x*y(x)*abs(y(x))",
        "y(x)*sqrt(y(x)^2)",
        "k*y(x)*abs(y(x))",
    ] {
        let (ctx, x, y, yx) = setting();
        let k = ctx.symbol_with("k", &[Assumption::Positive]).unwrap();
        let rhs = ctx.parse(text).unwrap();
        let equation = yx.diff(&x) - &rhs;
        let implicit = equation.try_solve_ode(&yx, &x).unwrap();
        assert!(implicit.contains(&yx), "{text}: {implicit}");
        let f = implicit.subs(&yx, &y);
        let slope = -(f.diff(&x) / f.diff(&y)) - rhs.subs(&yx, &y);
        for value in [2, -2] {
            let at = slope.subs(&y, &ctx.int(value)).subs(&k, &ctx.int(3));
            let at = at.subs(&x, &ctx.rational(7, 5)).eval_f64().unwrap();
            assert!(at.abs() < 1e-12, "{text}, y = {value}: {implicit}: {at}");
        }

        let families = equation.solve_ode_all(&yx, &x).unwrap();
        assert_eq!(families.len(), 2, "{text}");
        let mut signs = Vec::new();
        for family in &families {
            let residual = family.diff(&x) - rhs.subs(&yx, family);
            for c in [-5, 5] {
                let at = |e: &Ex| {
                    e.subs(&ctx.symbol("C1"), &ctx.int(c))
                        .subs(&k, &ctx.int(3))
                        .subs(&x, &ctx.rational(3, 5))
                        .eval_f64()
                        .unwrap()
                };
                if at(&residual).abs() < 1e-12 {
                    signs.push(at(family) > 0.0);
                }
            }
        }
        signs.sort_unstable();
        assert_eq!(signs, [false, true], "{text}: {families:?}");
    }
    // A root of `y⁴` is `y²` for both signs: one formula.
    let (ctx, x, _, yx) = setting();
    let equation = yx.diff(&x) - ctx.parse("sqrt(y(x)^4)").unwrap();
    assert!(!equation.try_solve_ode(&yx, &x).unwrap().contains(&yx));
}

/// An implicit answer contains the unknown as the caller writes it, and a refusal of the initial-value
/// solver names it so.  Before: refused without a reason.  Oracle: differentiating
/// `y³/3 − cos y − x − C1 = 0` gives `(y² + sin y)·y′ = 1`, the equation.
#[test]
fn an_implicit_answer_has_the_unknown_as_it_was_written() {
    let (ctx, x, y, yx) = setting();
    let equation = ctx
        .parse(&format!("{D1} - 1/(y(x)^2 + sin(y(x)))"))
        .unwrap();
    let relation = equation.try_solve_ode(&yx, &x).unwrap();
    assert!(relation.contains(&yx) && !relation.contains(&y));
    let slope = -relation.diff(&x).subs(&yx.diff(&x), &ctx.int(0)) / relation.diff(&yx);
    let difference = slope - ctx.parse("1/(y(x)^2 + sin(y(x)))").unwrap();
    assert_eq!(difference.simplify(), ctx.int(0), "{relation}");

    let start = InitialCondition {
        order: 0,
        x: ctx.int(0),
        value: ctx.int(1),
    };
    let error = equation.solve_ode_ivp(&yx, &x, &[start]).unwrap_err();
    assert!(error.to_string().contains("implicit in y(x)"), "{error}");
}

/// The unknown in any other form is refused with a reason that says what to write.  Before: "could not
/// solve ODE" for all of them.  A convention (plan of block 22, lane ODE, item 2).  SymPy 1.14 refuses `y(x, t)` too ("only
/// work with functions of one variable"); its `dsolve(y(x).diff(x) - y(2*x))` is `C1 + Integral(y(2*x), x)`, the equation again.
#[test]
fn other_forms_of_the_unknown_are_refused_with_a_reason() {
    let (ctx, x, _, yx) = setting();
    let t = ctx.symbol("t");
    for (rest, reason) in [
        ("y(2*x)", "a delay or functional equation"),
        ("y(x - 1)", "a delay or functional equation"),
        ("y(0)*y(x)", "initial conditions"),
        ("y(t)", "write `y(x)`"),
        ("y(x, t)", "a function of one variable, `y(x)`"),
        ("y(x) - y", "both the symbol `y` and `y(x)`"),
        ("Derivative(y(x), t)", "with respect to `x` only"),
        ("Integral(y(x), x)", "an integral"),
        ("Subs(Derivative(y(x), x), x, 0)", "initial conditions"),
    ] {
        let text = refusal(&ctx, &format!("{D1} - ({rest})"), &yx, &x);
        assert!(text.contains(reason), "{rest}: {text}");
    }
    // The chain rule writes the derivative of `y(2x)` with a variable of its own; the reason names
    // the argument that the caller wrote.
    let double = ctx.apply("y", &[&x * 2]).unwrap();
    let error = (yx.diff(&x) - double.diff(&x))
        .try_solve_ode(&yx, &x)
        .unwrap_err();
    assert!(error.to_string().contains("`y(2*x)`"), "{error}");
    // The definite integral of the unknown over the variable itself.
    let mean = yx.definite_integral_node(&x, &ctx.int(0), &ctx.int(1));
    let error = (yx.diff(&x) - mean).try_solve_ode(&yx, &x).unwrap_err();
    assert!(error.to_string().contains("an integral"), "{error}");

    // The unknown itself.
    let two = ctx.apply("y", &[&x, &t]).unwrap();
    let text = refusal(&ctx, "Derivative(y(x, t), x) - y(x, t)", &two, &x);
    assert!(text.contains("partial differential equation"), "{text}");
    let text = refusal(&ctx, &format!("{D1} - y(x)"), &yx, &t);
    assert!(text.contains("write `y(t)`"), "{text}");
}

/// The plain symbol and `y(x)` do not mix the other way round either: `y` is asked for and the equation has
/// `y(x)`.  Before: `y′ = y·y(0)` was answered with `C1/exp(-x*y(0))`, as if `y(0)` had nothing to do with `y`;
/// the others were "could not solve ODE".  No oracle: a convention (plan of block 22, lane ODE, item 2).
#[test]
fn the_plain_symbol_does_not_mix_with_applications() {
    let (ctx, x, y, _) = setting();
    let plain = "Derivative(y, x)";
    for (rest, reason) in [
        ("y(x)", "both the symbol `y` and `y(x)`"),
        ("y*y(0)", "initial conditions"),
        ("y(2*x)", "a delay or functional equation"),
    ] {
        let text = refusal(&ctx, &format!("{plain} - {rest}"), &y, &x);
        assert!(text.contains(reason), "{rest}: {text}");
    }
    let text = refusal(&ctx, &format!("{D1} - y(x)"), &y, &x);
    assert!(text.contains("give `y(x)` as the unknown"), "{text}");
    // The message for an equation that no method solves is what it was.
    let hard = ctx.parse("Derivative(y, x) - sin(x*y) - y^5").unwrap();
    let error = hard.try_solve_ode(&y, &x).unwrap_err();
    assert_eq!(
        error.to_string(),
        "solve_ode could not be computed: could not solve ODE"
    );
}

/// A formal derivative of an expression in `y(x)` is taken by the product and the chain rule.  Before:
/// refused.  Oracle: `(x·y)′ = y` is `x·y′ = 0`, hence `y = C1`; `(y²)′ = 2x` is `y² = x² + C1`.
#[test]
fn a_derivative_of_a_product_with_the_unknown_is_taken() {
    let (ctx, x, _, yx) = setting();
    let equation = (&x * &yx).formal_diff(&x) - &yx;
    assert_eq!(equation.try_solve_ode(&yx, &x).unwrap().to_string(), "C1");
    let equation = yx.powi(2).formal_diff(&x) - &x * 2;
    let families = equation.solve_ode_all(&yx, &x).unwrap();
    assert!(!families.is_empty());
    let c1 = ctx.symbol("C1");
    for family in &families {
        assert!(equation.check_ode_solution(family, &yx, &x), "{family}");
        let constant = (family.powi(2) - x.powi(2)).expand();
        assert!(constant.diff(&x).simplify().is_zero_structural());
        assert!(constant.contains(&c1), "{family}");
    }
}

/// `y(0)` is a constant in a proposed solution and as an initial value; the unknown itself is not.
/// Before: the check was `false` and the problem refused.  Oracle: `y = y(0)·eˣ` for `y′ = y`.
#[test]
fn the_value_at_a_point_is_a_constant_of_the_solution() {
    let (ctx, x, y, yx) = setting();
    let equation = yx.diff(&x) - &yx;
    let start = ctx.apply("y", &[ctx.int(0)]).unwrap();
    assert!(equation.check_ode_solution(&(&start * x.exp()), &yx, &x));
    let given = |value: &Ex| {
        let condition = InitialCondition {
            order: 0,
            x: ctx.int(0),
            value: value.clone(),
        };
        equation.solve_ode_ivp(&yx, &x, &[condition])
    };
    assert_eq!(given(&start).unwrap(), &start * x.exp());
    for value in [&y, &yx] {
        let error = given(value).unwrap_err();
        assert!(
            error.to_string().contains("contains the unknown"),
            "{error}"
        );
    }
}

/// A parameter named like an integration constant stays apart from it.  Before, silently wrong: `y′ + C1·y = 0`
/// had `C1/exp(C1*x)`, one name for two things (so no solution but one passed through a given point), `y″ + C1·y = C2` had
/// `C2/C1 + C1*exp(…) + C2*exp(…)`; with `y′ = C1·y`, `y(0) = 3` the answer was `3*exp(3*x)`, and with `y′ = y`, `y(0) = 2·C1` it was
/// `0`.  Oracle: SymPy 1.14 `dsolve(y(x).diff(x) + C1*y(x))` is `C2*exp(-C1*x)`; the others by substitution.
#[test]
fn a_parameter_named_c1_is_not_the_constant() {
    let (ctx, x, y, yx) = setting();
    let (c1, c2, c3) = (ctx.symbol("C1"), ctx.symbol("C2"), ctx.symbol("C3"));
    for (equation, unknown) in [
        (yx.diff(&x) + &c1 * &yx, &yx),
        (y.formal_diff(&x) + &c1 * &y, &y),
    ] {
        let answer = equation.try_solve_ode(unknown, &x).unwrap();
        assert_eq!(answer.to_string(), "C2/exp(C1*x)");
        assert!(equation.check_ode_solution(&answer, unknown, &x));
        let condition = |value: Ex| InitialCondition {
            order: 0,
            x: ctx.int(0),
            value,
        };
        let fitted = equation.solve_ode_ivp(unknown, &x, &[condition(ctx.int(3))]);
        assert_eq!(fitted.unwrap().to_string(), "3*exp(-C1*x)");
        // The names that the initial values use count too.
        let free = equation - (&c1 - 1) * unknown;
        let fitted = free.solve_ode_ivp(unknown, &x, &[condition(&c1 * 2)]);
        assert_eq!(fitted.unwrap(), &c1 * 2 * (-&x).exp());
    }

    let equation = yx.diff(&x).diff(&x) + &c1 * &yx - &c2;
    let answer = equation.try_solve_ode(&yx, &x).unwrap();
    assert!(equation.check_ode_solution(&answer, &yx, &x), "{answer}");
    // C1 and C2 are the parameters, C3 and C4 the constants.
    let constants = answer.subs(&c1, &ctx.int(-1)).subs(&c2, &ctx.int(0));
    let names: Vec<String> = constants.free_symbols().iter().map(Ex::to_string).collect();
    assert!(names.contains(&"C3".to_owned()) && names.contains(&"C4".to_owned()));
    assert_eq!(names.len(), 3, "{answer}");

    // An unknown and a variable of that name.
    let unknown = ctx.apply("C1", &[&x]).unwrap();
    let equation = unknown.diff(&x) - &unknown;
    let answer = equation.try_solve_ode(&unknown, &x).unwrap();
    assert_eq!(answer, &c2 * x.exp());
    let equation = y.formal_diff(&c1) - &y;
    let answer = equation.try_solve_ode(&y, &c1).unwrap();
    assert_eq!(answer, &c2 * c1.exp());

    // A given particular solution: 1/x + C1·0 leaves the name free, C1 in the equation does not.
    let riccati = yx.diff(&x) - yx.powi(2) + ctx.int(2) / x.powi(2);
    let particular = ctx.int(1) / &x;
    let plain = riccati.solve_riccati(&yx, &x, &particular).unwrap();
    assert!(plain.contains(&c1));
    let shifted = yx.diff(&x) - (&yx - &c1).powi(2) + ctx.int(2) / x.powi(2);
    let answer = shifted
        .solve_riccati(&yx, &x, &(&particular + &c1))
        .unwrap();
    assert!(answer.contains(&c2) && !answer.contains(&c3), "{answer}");
    assert!(shifted.check_ode_solution(&answer, &yx, &x), "{answer}");
}

/// The same for systems.  Before, silently wrong: `x′ = C1·x`, `x(0) = 3` was `3*exp(3*t)`; the oscillator with
/// `x(0) = (C2, C1)` was `(C1*sin(t), C1*cos(t))`; `x′ = [[0, 1], [2, 1]]·x` with `x(0) = (C2, C1)` was `(0, 0)`.  Oracle: by substitution
/// into the system and the initial values.
#[test]
fn the_constants_of_a_system_are_not_its_parameters() {
    let ctx = Context::new();
    let t = ctx.symbol("t");
    let (c1, c2) = (ctx.symbol("C1"), ctx.symbol("C2"));
    let zero = ctx.int(0);

    let one = Matrix::new(vec![vec![c1.clone()]]).unwrap();
    let general = solve_ode_system(&one, &t).unwrap();
    assert_eq!(general[0], &c2 * (&c1 * &t).exp());
    let fitted = solve_ode_system_ivp(&one, &t, &[ctx.int(3)]).unwrap();
    assert_eq!(fitted[0], (&c1 * &t).exp() * 3);

    let start = [c2.clone(), c1.clone()];
    for rows in [[[0, 1], [-1, 0]], [[0, 1], [2, 1]], [[1, 1], [0, 1]]] {
        let a = Matrix::new(
            rows.iter()
                .map(|r| r.iter().map(|&n| ctx.int(n)).collect())
                .collect(),
        )
        .unwrap();
        let solution = solve_ode_system_ivp(&a, &t, &start).unwrap();
        for (i, row) in rows.iter().enumerate() {
            let at_zero = solution[i].subs(&t, &zero);
            assert_eq!((at_zero - &start[i]).simplify(), zero, "{rows:?}");
            let right = &solution[0] * row[0] + &solution[1] * row[1];
            let residual = solution[i].diff(&t) - right;
            assert_eq!(residual.simplify(), zero, "{rows:?}");
        }
        let forced = solve_ode_system_nonhomogeneous(&a, &[c1.clone(), zero.clone()], &t).unwrap();
        // The forcing `C1` is no constant of the answer: those are C2 and C3.
        assert!(forced[0].contains(&ctx.symbol("C3")), "{}", forced[0]);
    }
}

/// The rewriting walks an equation without recursion: `y(2x)` under 3,000 nested functions is found and named,
/// and the stack holds.  Before: "could not solve ODE".  No oracle: only the refusal is asserted.
#[test]
fn a_deep_equation_is_read_without_recursion() {
    let (ctx, x, _, yx) = setting();
    let nested = |bottom: Ex| (0..3000).fold(bottom, |e, _| ctx.apply("g", &[&e]).unwrap());
    let double = ctx.apply("y", &[&x * 2]).unwrap();
    let equation = yx.diff(&x) - nested(double);
    let error = assert_fast!(
        Duration::from_secs(5),
        equation.try_solve_ode(&yx, &x).unwrap_err()
    );
    assert!(error.to_string().contains("`y(2*x)`"), "{error}");
}

/// Row B-C09-07.  Before: `y′ = y²/2 − 1/x²` and `y′ = y² + 1/x²` were "could not solve ODE" (as was every equation
/// `y′ = b·x^(−m−2) + (c/x)·y + a·x^m·y²` without a rational solution).  Oracle: the residual is proved 0 by
/// `check_ode_solution`, and below 1e-12 at 6 points in double precision; SymPy 1.14 (`Riccati_special_minus2`) solves both with a tangent.
#[test]
fn a_riccati_equation_of_one_weight_is_solved() {
    for (text, shape) in [
        (format!("{D1} - y(x)^2/2 + 1/x^2"), "x^sqrt(3)"),
        (format!("{D1} - y(x)^2 - 1/x^2"), "tan("),
        (format!("x^2*{D1} - x^2*y(x)^2 - 1"), "tan("),
        (format!("{D1} - x*y(x)^2 - 5/x^3"), "tan("),
        (format!("{D1} - y(x)^2 - y(x)/x - 3/x^2"), "tan("),
        (
            format!("{D1} - y(x)^2/3 + 2*y(x)/x - 1/(7*x^2)"),
            "sqrt(357)",
        ),
        (format!("{D1} - sqrt(x)*y(x)^2 - 2*x^(-5/2)"), "tan("),
        (format!("{D1} - pi*y(x)^2 - 1/x^2"), "tan("),
        // The parameters decide the sign: the generic form.
        (format!("{D1} - a*y(x)^2 - b*y(x)/x - c/x^2"), "x^sqrt("),
        // The double root.
        (format!("{D1} - k*y(x)^2 - 1/(4*k*x^2)"), "ln(x)"),
    ] {
        let (ctx, x, y, yx) = setting();
        let (book, plain) = both(&ctx, &text);
        let answer = book
            .try_solve_ode(&yx, &x)
            .unwrap_or_else(|e| panic!("{text}: {e}"));
        assert!(
            book.check_ode_solution(&answer, &yx, &x),
            "{text}: {answer}"
        );
        assert!(answer.to_string().contains(shape), "{text}: {answer}");
        assert_eq!(plain.try_solve_ode(&y, &x).unwrap(), answer);
        let residual = book
            .subs(&yx.diff(&x), &answer.diff(&x))
            .subs(&yx, &answer)
            .subs(&ctx.symbol("C1"), &ctx.rational(3, 7))
            .subs(&ctx.symbol("a"), &ctx.int(2))
            .subs(&ctx.symbol("b"), &ctx.int(5))
            .subs(&ctx.symbol("c"), &ctx.int(1))
            .subs(&ctx.symbol("k"), &ctx.int(3));
        for n in 1..7 {
            let value = residual
                .subs(&x, &ctx.rational(n, 2))
                .eval_complex64()
                .unwrap();
            assert!(value.norm() < 1e-12, "{text} at {n}/2: {value}");
        }
    }
    // With an initial value: y(1) = 0 fixes the phase, tan(C1) = 1/√3.
    let (ctx, x, _, yx) = setting();
    let equation = ctx.parse(&format!("{D1} - y(x)^2 - 1/x^2")).unwrap();
    let start = InitialCondition {
        order: 0,
        x: ctx.int(1),
        value: ctx.int(0),
    };
    let answer = equation.solve_ode_ivp(&yx, &x, &[start]).unwrap();
    assert!(equation.check_ode_solution(&answer, &yx, &x), "{answer}");
    assert_eq!(answer.subs(&x, &ctx.int(1)).simplify(), ctx.int(0));
}
