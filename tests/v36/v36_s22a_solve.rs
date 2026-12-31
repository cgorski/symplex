//! Tests of block 22 (0.64.0), lane SOLVE: roots of equations with a parameter: none false, none lost without a word.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.63.0, release build.

use std::time::Duration;

use symplex::prelude::*;

use crate::perf_assert::assert_fast;

/// A context with `x` and the parameters `a`, `b` declared: `p` plain, `r` real, `+` positive, `-` negative.
fn declared(kinds: &str) -> (Context, Ex) {
    let ctx = Context::new();
    let mut symbols = Vec::new();
    for (name, kind) in ["x", "a", "b"].into_iter().zip(kinds.chars()) {
        symbols.push(match kind {
            'r' => ctx.symbol_with(name, &[Assumption::Real]).unwrap(),
            '+' => ctx.symbol_with(name, &[Assumption::Positive]).unwrap(),
            '-' => ctx.symbol_with(name, &[Assumption::Negative]).unwrap(),
            _ => ctx.symbol(name),
        });
    }
    let x = symbols.remove(0);
    (ctx, x)
}

/// The roots `solve` returns, written and sorted.
fn roots(kinds: &str, equation: &str) -> Vec<String> {
    let (ctx, x) = declared(kinds);
    let mut out: Vec<String> = ctx
        .parse(equation)
        .unwrap()
        .solve(&x)
        .unwrap_or_else(|e| panic!("{equation} ({kinds}): {e}"))
        .iter()
        .map(ToString::to_string)
        .collect();
    out.sort();
    out
}

/// The text of the refusal of `solve` (not "no solution").
fn refusal(kinds: &str, equation: &str) -> String {
    let (ctx, x) = declared(kinds);
    match ctx.parse(equation).unwrap().solve(&x) {
        Err(e @ SymplexError::ComputationFailed { .. }) => e.to_string(),
        other => panic!("{equation} ({kinds}): {other:?}"),
    }
}

/// Does `solve` say that there is no solution?
fn no_solution(kinds: &str, equation: &str) -> bool {
    let (ctx, x) = declared(kinds);
    matches!(
        ctx.parse(equation).unwrap().solve(&x),
        Err(SymplexError::NoSolution { .. })
    )
}

/// The solution set, written.
fn set(kinds: &str, equation: &str) -> String {
    let (ctx, x) = declared(kinds);
    ctx.parse(equation).unwrap().solve_as_set(&x).to_string()
}

/// Every root of `equation` at `a = a0`, `b = b0`, put back in, and its values.
fn values_at(kinds: &str, equation: &str, a0: &str, b0: &str) -> Vec<f64> {
    let (ctx, x) = declared(kinds);
    let eq = ctx.parse(equation).unwrap();
    let (a, b) = (ctx.parse("a").unwrap(), ctx.parse("b").unwrap());
    let (a0, b0) = (ctx.parse(a0).unwrap(), ctx.parse(b0).unwrap());
    let at = |e: &Ex| e.subs(&a, &a0).subs(&b, &b0);
    let mut out = Vec::new();
    for r in eq.solve(&x).unwrap() {
        let r = at(&r);
        let residual = at(&eq).subs(&x, &r).eval_complex64().unwrap();
        assert!(residual.norm() < 1e-9, "{equation}: {r} leaves {residual}");
        let z = r.eval_complex64().unwrap();
        if z.im.abs() < 1e-12 {
            out.push(z.re);
        }
    }
    out.sort_by(f64::total_cmp);
    out
}

/// `ln(a*x) + ln(x) = 1` for a positive `a` had the roots `sqrt(E/a)` and `-sqrt(E/a)`; at the second the left side is
/// `1 + 2*pi*I`.  So had every sum of two logarithms: the exponentiated equation has roots of its own, and with a
/// parameter in them none was checked.
///
/// Oracle: mpmath, `log(a*x) + log(x) - 1` at `a = 2`, `x = -1.1658`: `6.2832j`; at `x = 1.1658`: `0`.
#[test]
fn a_sum_of_logarithms_keeps_only_its_own_roots() {
    assert_eq!(roots("p+p", "ln(a*x) + ln(x) - 1"), ["sqrt(E/a)"]);
    assert_eq!(roots("r+p", "ln(a*x) + ln(x) - 1"), ["sqrt(E/a)"]);
    // 4 roots before, 2 of them false (with `I`)
    assert_eq!(
        roots("p+p", "ln(a*x^2) + ln(x^2) - 1"),
        ["-a^(-1/4)*exp(1/4)", "a^(-1/4)*exp(1/4)"]
    );
    assert_eq!(roots("prp", "ln(2*(a*x)^2) + ln(x^2) + 1").len(), 2);
    // a sum under the root: -a/2 - sqrt(a^2 + 4*b)/2 was the false one
    for (kinds, equation) in [
        ("p++", "ln(x) + ln(x + a) - ln(b)"),
        ("prp", "ln(x) + ln(x - a) - ln(2)"),
        ("p++", "ln(x + a) + ln(x - a) - b"),
        ("p+p", "2*ln(x) - ln(a*x + 3)"),
    ] {
        assert_eq!(roots(kinds, equation).len(), 1, "{equation}");
        let v = values_at(kinds, equation, "3/2", "7/3");
        assert!(v.len() == 1 && v[0] > 0.0, "{equation}: {v:?}");
    }
}

/// What must not be lost: `ln f - ln g = c` has every root of `f = e^c*g` (the two arguments differ by less than
/// `2*pi`), and `ln(a - x) + ln(x) = ln 3` has two roots for every positive `a`, also where they are not real (for
/// `a = -5` both logarithms are of negative numbers, and neither is a root).
///
/// Oracle: mpmath at `a = 5` (0.6972, 4.3028) and `a = 1/2` (`0.25 +- 1.714j`): the residuals are 0.
#[test]
fn right_roots_of_sums_of_logarithms_are_kept() {
    assert_eq!(roots("ppp", "ln(a*x + b) - ln(x) - 2").len(), 1);
    assert_eq!(roots("p+p", "ln(a - x) + ln(x) - ln(3)").len(), 2);
    let v = values_at("p+p", "ln(a - x) + ln(x) - ln(3)", "5", "1");
    assert!((v[0] - 0.697_224_362).abs() < 1e-8 && (v[1] - 4.302_775_638).abs() < 1e-8);
    assert!(values_at("p+p", "ln(a - x) + ln(x) - ln(3)", "1/2", "1").is_empty());
    refusal("prp", "ln(a - x) + ln(x) - ln(3)");
    assert_eq!(roots("prp", "ln(a/x) + ln(x^2) - 2"), ["exp(2)/a"]);
}

/// A root for some values of the parameter only is refused by `solve`, which names it with its condition, and the set
/// carries the condition: `2*ln(x) - ln(b*x) + 3 = 0` gave `b*exp(-3)` for every `b`; for `b < 0` it leaves `2*pi*I`.
///
/// Oracle: mpmath at `b = -1`, `x = -exp(-3)`: `6.2832j`; at `b = 1`: 0.
#[test]
fn a_root_for_some_parameters_carries_its_condition() {
    let text = refusal("ppr", "2*ln(x) - ln(b*x) + 3");
    assert!(text.contains("b*exp(-3) only when b > 0"), "{text}");
    assert_eq!(
        set("ppr", "2*ln(x) - ln(b*x) + 3"),
        "ConditionSet(x, b > 0) ∩ {b*exp(-3)}"
    );
    assert!(no_solution("pp-", "2*ln(x) - ln(b*x) + 3"));
    assert_eq!(roots("pp+", "2*ln(x) - ln(b*x) + 3"), ["b*exp(-3)"]);
    // both logarithms of negative numbers: 2*pi*I
    assert!(no_solution("+--", "ln(a*x) + ln(b*x) - 1"));
}

/// `|x| = a` for a real `x` gave `a` and `-a` for a real, and for a negative, `a`: the same mistake for the modulus.
///
/// Oracle: a modulus is not negative.
#[test]
fn an_absolute_value_is_not_negative() {
    assert!(refusal("rrp", "abs(x) - a").contains("only when a >= 0"));
    assert_eq!(
        set("rrp", "abs(x) - a"),
        "ConditionSet(x, a >= 0) ∩ {a, -a}"
    );
    assert!(no_solution("r-p", "abs(x) - a"));
    assert!(no_solution("r-p", "sqrt(x^2) - a"));
    assert!(no_solution("r++", "abs(x - a) + b"));
    assert_eq!(roots("r+p", "abs(x) - a"), ["-a", "a"]);
    assert_eq!(roots("r++", "abs(a*x + 2) - b").len(), 2);
}

/// Strategies that only imply the equation, without logarithms: squaring (`sqrt(x)*exp(x) = a` gave `W(2*a^2)/2` for
/// a negative `a` too).  `(x^2 - a*x)/sqrt(x) = 0` gave `a/2 +- |a|/2`, one of which is 0, where the denominator
/// vanishes; refused in 0.64, and since 0.65 the numerator has the roots `0` and `a`, of which `a` stays.
///
/// Oracle: mpmath at `a = -1`: `sqrt(x)*exp(x) = +1` at `x = W(2)/2`; `(1 - 1)/sqrt(-1) = 0` at `x = -1`.
#[test]
fn candidates_that_fail_for_some_parameters_are_not_roots() {
    let text = refusal("prp", "sqrt(x)*exp(x) - a");
    assert!(text.contains("only when a > 0"), "{text}");
    let text = refusal("ppp", "sqrt(x)*exp(x) - a");
    assert!(text.contains("not a root for every value"), "{text}");
    assert_eq!(roots("p+p", "sqrt(x)*exp(x) - a").len(), 1);
    assert_eq!(roots("prp", "(x^2 - a*x)/sqrt(x)"), ["a"]);
}

/// `x^2 = a*exp(x)` for a positive `a` gave `-2*W(+-sqrt(a)/2)` and no word about the third real root, on the branch
/// -1: at `a = 1/9` it is 5.6663 (given for the number, not for `a`).  The same for `x = a*exp(x)`,
/// `(x + a)^2 = exp(x)`.
///
/// Oracle: mpmath `findroot` of the equation at the value of the parameter.
#[test]
fn the_other_real_branch_of_lambert_w_is_returned() {
    for (equation, a, want) in [
        (
            "x^2 - a*exp(x)",
            "1/9",
            &[-0.288_549_901_442, 0.408_962_898_68, 5.666_295_784_1][..],
        ),
        (
            "x - a*exp(x)",
            "1/9",
            &[0.126_035_873_269, 3.429_696_289_16][..],
        ),
        (
            "(x + a)^2 - exp(x)",
            "4",
            &[-4.127_008_143_59, -3.854_448_334_69, 4.210_933_155_75][..],
        ),
    ] {
        let v = values_at("p+p", equation, a, "1");
        assert_eq!(v.len(), want.len(), "{equation}: {v:?}");
        for (v, w) in v.iter().zip(want) {
            assert!((v - w).abs() < 1e-9, "{equation}: {v} for {w}");
        }
    }
    // no second branch where the argument is positive
    assert_eq!(roots("p+p", "x*exp(x) - a"), ["W(a)"]);
    assert_eq!(roots("p-p", "x*exp(x) - a"), ["W(a)", "W(a, -1)"]);
    // a real unknown: real only for some values of `a`, which the set says
    refusal("r+p", "x - a*exp(x)");
    assert_eq!(
        set("r+p", "x^2 - a*exp(x)"),
        "{-2*W(1/2*sqrt(a))} ∪ ((-oo, oo) ∩ {-2*W(-1/2*sqrt(a), -1), -2*W(-1/2*sqrt(a))})"
    );
}

/// The parameter in a sum: `x*exp(x) = a - 3` has a second real root for `3 - 1/E < a < 3` only, a window that trials of
/// the parameter miss (in a state of this block, never released, it was left out without a word).
///
/// Oracle: mpmath at `a = 2782/1009`: -2.20717.
#[test]
fn a_narrow_window_of_the_other_branch_is_not_missed() {
    assert_eq!(
        roots("p+p", "x*exp(x) - (a - 3)"),
        ["W(a - 3)", "W(a - 3, -1)"]
    );
    assert_eq!(roots("prp", "x - (a - 1)*exp(x)").len(), 2);
    // (a principal square root is never negative: no fourth root)
    assert_eq!(roots("p+p", "x^2 - (a^2 - 1)*exp(x)").len(), 3);
    let v = values_at("p+p", "x*exp(x) - (a - 3)", "2782/1009", "1");
    assert!(v.iter().any(|v| (v + 2.207_17).abs() < 1e-5), "{v:?}");
    // real for no real `a`: `-1` stands under an even root
    assert_eq!(
        roots("ppp", "x^2*exp(x^2) - a"),
        ["-sqrt(W(a))", "sqrt(W(a))"]
    );
}

/// With a logarithm of the unknown the branch -1 is a root only below 0 (`ln(exp(w)) = w` needs `|im w| <= pi`), and
/// above there is no other real root: `x*ln(x) = a` gave `exp(W(a))` alone, also for `a = -1/10`, which has the two
/// roots 0.8942 and 0.0280.
///
/// Oracle: mpmath, `x*log(x) + 1/10` at both; `exp(W(1, -1))` leaves `2*pi*I*exp(W(1, -1))`.
#[test]
fn the_other_branch_with_a_logarithm_has_its_condition() {
    let v = values_at("p-p", "x*ln(x) - a", "-1/10", "1");
    assert!(
        v.len() == 2
            && (v[0] - 0.027_955_199_614_7).abs() < 1e-9
            && (v[1] - 0.894_193_969_556).abs() < 1e-9
    );
    assert_eq!(roots("p+p", "x*ln(x) - a"), ["exp(W(a))"]);
    let text = refusal("prp", "x*ln(x) - a");
    assert!(
        text.contains("exp(W(a))") && text.contains("exp(W(a, -1)) only when 0 > a"),
        "{text}"
    );
}

/// The principal branch has its condition too when the parameter may be non-real: `x + ln(x) = a` gave `W(exp(a))` for
/// every `a`; it is the root for a real `a`, not for `a = 4*I`.
///
/// Oracle: mpmath, `w + log(w) - 4j` at `w = W(exp(4j))`: `-6.2832j`.
#[test]
fn the_principal_branch_has_its_condition() {
    assert_eq!(roots("prp", "x + ln(x) - a"), ["W(exp(a))"]);
    let text = refusal("ppp", "x + ln(x) - a");
    assert!(text.contains("W(exp(a)) only when"), "{text}");
}

/// A function of the parameter that is slow to evaluate does not make the check of the candidates slow. (2.7 s in a
/// state of this block, never released; 0.05 s.)
#[test]
fn slow_functions_of_a_parameter_are_evaluated_a_few_times() {
    let (ctx, x) = declared("ppp");
    let e = ctx.parse("x - polylog(a, I)^x").unwrap();
    let found = assert_fast!(Duration::from_secs(20), e.solve(&x));
    assert!(found.unwrap().len() == 2);
}

/// `tan(a*x)/x = 0` had "no solution": the principal candidate 0 is a pole, and the other members of its family were
/// looked at only without a parameter.  `pi/a` is a root.
///
/// Oracle: `tan(pi) = 0`.
#[test]
fn a_pole_at_the_principal_root_is_not_a_proof() {
    assert!(refusal("p+p", "tan(a*x)/x").contains("other branches solve it"));
}

/// Roots with numbers are as before, and so are the textbook equations with a parameter.
///
/// Oracle: 0.63.0, and substitution.
#[test]
fn ordinary_equations_are_unchanged() {
    assert_eq!(roots("ppp", "ln(x) + ln(x + 1) - ln(6)"), ["2"]);
    assert_eq!(roots("ppp", "exp(a*x) - b"), ["ln(b)/a"]);
    assert_eq!(roots("ppp", "a*x^2 - b").len(), 2);
    assert_eq!(roots("p+p", "sqrt(x) - a"), ["a^2"]);
    assert_eq!(roots("ppp", "sin(x) - a"), ["-asin(a) + pi", "asin(a)"]);
    assert_eq!(roots("prp", "ln(x) - a"), ["exp(a)"]);
    assert_eq!(roots("rrp", "exp(x) - exp(a)"), ["a"]);
}

/// The search for values of the parameters at which a candidate fails is bounded: a quintic in a sum of logarithms has
/// five candidates.  (0.03 s in a release build.)
#[test]
fn the_check_of_candidates_with_parameters_is_quick() {
    let (ctx, x) = declared("p++");
    let e = ctx.parse("ln(5*a*x^2) + ln(x^3) - b").unwrap();
    let found = assert_fast!(Duration::from_secs(20), e.solve(&x));
    assert!(!found.unwrap().is_empty());
}

/// Two parameters, and radicals inside the operands: `ln(x - a) + ln(x - b) = 1` had both roots of the quadratic. For
/// all real `a`, `b` the larger one leaves both operands positive and the smaller one both negative
/// (`(a - b)^2/4 + E > ((a - b)/2)^2`).
///
/// Oracle: mpmath at `a = 2`, `b = 5`: roots 5.72896 (0) and 1.27104 (`2*pi*I`).
#[test]
fn a_larger_radical_decides_the_sign() {
    for kinds in ["prr", "p++"] {
        assert_eq!(
            roots(kinds, "ln(x - a) + ln(x - b) - 1").len(),
            1,
            "{kinds}"
        );
    }
    let v = values_at("p++", "ln(x - a) + ln(x - b) - 1", "2", "5");
    assert!((v[0] - 5.728_964_295).abs() < 1e-8, "{v:?}");
}

/// The signs of two parameters are taken in turn, each on its own (`a - b` is not 0 for two positive ones): the larger
/// root of `ln(x - a) + ln(b*x) = 1` for real `a` and positive `b` leaves both operands positive, the smaller one both
/// negative.
///
/// Oracle: mpmath at `a = -3`, `b = 2`: roots 0.3998 (0) and -3.3998 (`2*pi*I`).
#[test]
fn parameters_of_unknown_sign_are_independent() {
    assert_eq!(roots("pr+", "ln(x - a) + ln(b*x) - 1").len(), 1);
    let v = values_at("pr+", "ln(x - a) + ln(b*x) - 1", "-3", "2");
    assert!(v.len() == 1 && (v[0] - 0.399_8).abs() < 1e-4, "{v:?}");
    // for `a > 0 > b` the operands of the larger root are positive and negative, or complex conjugates
    let text = refusal("prr", "ln(a*x) + ln(b*x) - 1");
    assert!(text.contains("sqrt(E/(a*b)) only when"), "{text}");
}

/// The cube roots of `|x|^3 = a` that are not real, or negative, are no modulus for any positive `a`.
///
/// Oracle: 0.63.0, which gave these two for this equation.
#[test]
fn powers_of_an_absolute_value_keep_their_roots() {
    assert_eq!(roots("r+p", "abs(x)^3 - a"), ["-cbrt(a)", "cbrt(a)"]);
    assert_eq!(roots("r+p", "abs(x)^5 - a").len(), 2);
}

/// A solution set with conditions on the parameters keeps the declared domain of the unknown: `sqrt(x) = a` for a
/// real `x` and a plain `a` was `{a^2}` under the condition of the root alone, for `a = 1 + I/2` a number that is not
/// real.
///
/// Oracle: the declaration of `x`.
#[test]
fn sets_with_conditions_keep_the_domain_of_the_unknown() {
    let s = set("rpp", "sqrt(x) - a");
    assert!(s.contains("(-oo, oo)") && s.contains("ConditionSet"), "{s}");
    let s = set("rrp", "ln(x) - a*x^2");
    assert!(s.contains("(-oo, oo)"), "{s}");
    // in the domain for every value of the parameter: nothing to add
    assert_eq!(
        set("rpr", "2*ln(x) - ln(b*x) + 3"),
        "ConditionSet(x, b > 0) ∩ {b*exp(-3)}"
    );
}

/// A sum as a coefficient: the sign of the operands at the root was looked for in ever larger squares, and `solve` did
/// not come back (in a state of this block, never released).  (0.02 s in a release build.)
///
/// Oracle: mpmath at `a = 1`: `log(2*x + 1) + log(x) - 2` at `x = 1.6884`: 0.
#[test]
fn a_sum_as_a_coefficient_is_quick() {
    for (kinds, equation, count) in [
        ("p+p", "ln((a+1)*x + 1) + ln(x) - 2", 1),
        ("p+p", "ln((a+1)*x) + ln(x-3) - 2", 1),
        ("p++", "ln((a+b)*x + 1) + ln(x) - 1", 1),
        ("p+p", "2*ln(x) - ln((a+1)*x + 4)", 1),
    ] {
        let (ctx, x) = declared(kinds);
        let e = ctx.parse(equation).unwrap();
        let found = assert_fast!(Duration::from_secs(10), e.solve(&x));
        assert_eq!(found.unwrap().len(), count, "{equation}");
    }
    for (kinds, equation) in [
        ("prp", "ln((a+1)*x + 1) + ln(x) - 2"),
        ("prp", "2*ln(x) - ln((a-3)*(a-4)*x + 4)"),
        ("prr", "ln((a+b)*x + 1) + ln(x-a) - 1"),
    ] {
        let (ctx, x) = declared(kinds);
        let e = ctx.parse(equation).unwrap();
        let _ = assert_fast!(Duration::from_secs(10), e.solve(&x));
    }
}

/// `sqrt(x)*exp(x) = a + 100` was squared, and `W(2*(a + 100)^2)/2` is a root for `a > -100` only: a condition far from
/// ordinary values, which no trial of them finds.
///
/// Oracle: at `a = -101` the left side at the root 0.4263 is `+1`, the right side `-1`.
#[test]
fn a_squared_equation_carries_its_condition() {
    let text = refusal("prp", "sqrt(x)*exp(x) - (a + 100)");
    assert!(text.contains("only when a + 100 > 0"), "{text}");
    assert_eq!(roots("p+p", "sqrt(x)*exp(x) - (a + 100)").len(), 1);
    let (ctx, x) = declared("p-p");
    assert!(ctx.parse("sqrt(x)*exp(x) - a").unwrap().solve(&x).is_err());
}
