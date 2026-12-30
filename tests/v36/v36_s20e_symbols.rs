//! Tests of session 20, 0.62.0, lane E0: names in `expr!`, declarations of symbols, properties that nothing read.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.61.0, release build.

use symplex::prelude::*;

// ── Item 1: no reserved names in `expr!`, `eq!`, `matrix!` ──────────────────

/// `expr!` read `pi`, `Pi`, `PI`, `E`, `I`, `oo`, `inf` as constants although variables of
/// those names were in scope: with the variables below every row was the constant (the first
/// `pi + 1` with the π of the circle, not the symbol `v`).
///
/// Oracle: the same expression built with the operators from the same variables.
#[test]
#[allow(non_snake_case)]
fn every_name_in_expr_is_the_variable_in_scope() {
    let ctx = Context::new();
    let v = ctx.symbol("v");
    let (pi, Pi, PI, E, I, oo, inf) = (&v, &v, &v, &v, &v, &v, &v);
    let want = v.powi(2);
    assert_eq!(expr!(ctx, pi ^ 2), want);
    assert_eq!(expr!(ctx, Pi ^ 2), want);
    assert_eq!(expr!(ctx, PI ^ 2), want);
    assert_eq!(expr!(ctx, E ^ 2), want);
    assert_eq!(expr!(ctx, I ^ 2), want);
    assert_eq!(expr!(ctx, oo ^ 2), want);
    assert_eq!(expr!(ctx, inf ^ 2), want);
}

/// Ohm's law with a voltage `E` and a current `I`: `expr!(ctx, E - I*R)` was `e - i*R`,
/// `E - 3*I` at `E = 10, I = 2, R = 3`; the same in `eq!` and `matrix!`.
///
/// Oracle: `10 - 2*3 = 4`.
#[test]
#[allow(non_snake_case)]
fn a_voltage_and_a_current_are_not_e_and_i() {
    let ctx = Context::new();
    let (E, I, R) = (ctx.symbol("E"), ctx.symbol("I"), ctx.symbol("R"));
    let at = |e: &Ex| {
        e.subs(&E, &ctx.int(10))
            .subs(&I, &ctx.int(2))
            .subs(&R, &ctx.int(3))
            .eval()
    };
    assert_eq!(at(&expr!(ctx, E - I * R)), ctx.int(4));
    let law = eq!(ctx, E = I * R);
    assert_eq!(at(law.lhs()), ctx.int(10));
    assert_eq!(at(law.rhs()), ctx.int(6));
    let m = matrix![ctx, [E, 0], [0, I]];
    assert_eq!(at(m.get(0, 0)), ctx.int(10));
    assert_eq!(at(m.get(1, 1)), ctx.int(2));
}

/// How a constant is written since 0.62.0: bound to a variable of the caller's choice.
///
/// Oracle: Euler's identity; `exp(-oo) = 0`; `ln(e) = 1`.
#[test]
fn a_constant_is_bound_before_the_macro() {
    let ctx = Context::new();
    let (pi, e, i, oo) = (ctx.pi(), ctx.e(), ctx.i_unit(), ctx.infinity());
    assert_eq!(expr!(ctx, exp(i * pi) + 1).eval(), ctx.int(0));
    assert_eq!(expr!(ctx, exp(-oo)).eval(), ctx.int(0));
    assert_eq!(expr!(ctx, ln(e)).eval(), ctx.int(1));
}

// ── Item 2: a second declaration only adds facts ────────────────────────────

/// `symbol_with` on a declared name replaced its facts: after `[Integer]`, then `[Positive]`,
/// `n.is_integer()` was `None`.  It holds both, by whichever door the second one comes
/// (`symbol_with`, `Ex::assume`, `sym!`).
///
/// Oracle: the facts declared.
#[test]
fn a_second_declaration_adds_facts() -> Result<(), SymplexError> {
    let ctx = Context::new();
    let n = ctx.symbol_with("n", &[Assumption::Integer])?;
    assert_eq!(ctx.symbol_with("n", &[Assumption::Positive])?, n);
    assert_eq!((n.is_integer(), n.is_positive()), (Some(true), Some(true)));
    let _ = n.clone().assume(Assumption::Even)?;
    assert_eq!((n.is_even(), n.is_positive()), (Some(true), Some(true)));
    symplex::sym!(ctx; n, NotPrime);
    assert_eq!(n.is_prime(), Some(false));
    assert_eq!((n.is_even(), n.is_positive()), (Some(true), Some(true)));
    assert_eq!(n.is_composite(), None);
    Ok(())
}

/// Declaring fewer facts, or none, takes nothing away: after `[Integer, Positive]`, then
/// `[Real]` (or `[]`), `n.is_integer()` was `None` and `sqrt(n^2)`, built as `n` before, was
/// `sqrt(n^2)`.
///
/// Oracle: `Real` is true of a positive integer, so the declaration says nothing new.
#[test]
fn a_weaker_declaration_changes_nothing() {
    let ctx = Context::new();
    let n = ctx
        .symbol_with("n", &[Assumption::Integer, Assumption::Positive])
        .unwrap();
    let before = ctx.parse("sqrt(n^2) + cos(2*pi*n)").unwrap();
    assert_eq!(before, &n + 1);
    for weaker in [&[Assumption::Real][..], &[], &[Assumption::NonNegative]] {
        assert_eq!(ctx.symbol_with("n", weaker).unwrap(), n);
        assert_eq!((n.is_integer(), n.is_positive()), (Some(true), Some(true)));
        assert_eq!(ctx.parse("sqrt(n^2) + cos(2*pi*n)").unwrap(), before);
    }
    assert_eq!(ctx.symbol("n").is_integer(), Some(true));
}

/// A second declaration that contradicts the first is an error and changes nothing.
/// `[Negative]` on a positive symbol was accepted and made it negative; an expression built
/// before, `abs(p) = p`, was then `-3` at the admissible `p = -3`.
///
/// Oracle: no number is both; `|-3| = 3`.
#[test]
fn a_contradicting_declaration_is_refused() {
    let ctx = Context::new();
    let p = ctx.symbol_with("p", &[Assumption::Positive]).unwrap();
    let before = p.abs();
    for wrong in [
        &[Assumption::Negative][..],
        &[Assumption::Zero],
        &[Assumption::Imaginary],
        &[Assumption::Integer, Assumption::NonPositive],
        // A signed symbol is finite unless declared otherwise with the sign.
        &[Assumption::Infinite],
    ] {
        let err = ctx.symbol_with("p", wrong).unwrap_err();
        assert!(
            matches!(&err, SymplexError::ContradictoryAssumptions { symbol, .. } if symbol == "p"),
            "{wrong:?}: {err}"
        );
        assert_eq!((p.is_positive(), p.is_integer()), (Some(true), None));
        assert_eq!(p.abs(), before);
    }
    assert_eq!(
        ctx.symbol_with("p", &[Assumption::Negative])
            .unwrap_err()
            .to_string(),
        "contradictory assumptions for 'p': cannot be both positive and negative"
    );
    // `+oo` is declared in one step.
    let w = ctx
        .symbol_with("w", &[Assumption::Positive, Assumption::Infinite])
        .unwrap();
    assert_eq!((w.is_positive(), w.is_finite()), (Some(true), Some(false)));
}

/// What a query remembered before the second declaration is forgotten with it: `z + 1` was
/// asked first, when its sign was unknown.
///
/// Oracle: `z > 0` gives `z + 1 > 0`.
#[test]
fn an_added_fact_reaches_answers_remembered_before() {
    let ctx = Context::new();
    let z = ctx.symbol_with("z", &[Assumption::Real]).unwrap();
    let e = &z + 1;
    assert_eq!(e.is_positive(), None);
    ctx.symbol_with("z", &[Assumption::Positive]).unwrap();
    assert_eq!(e.is_positive(), Some(true));
    assert_eq!(ctx.query(&e, Props::POSITIVE), Some(true));
}

/// The library's own summation index `_k` took the place of a user's symbol of that name:
/// after `Distribution::entropy` of a binomial law a user's negative `_k` was a non-negative
/// integer.  Now a name that carries another fact is passed over (also an even one: a sum
/// over an even index would drop terms), and the value is that of a context without it.
///
/// Oracle: mpmath, `-sum(P(k)*ln P(k))` with `P(k) = binomial(100, k)/2^100`, at 30 and 60
/// digits: `3.02836794013716680749...`.
#[test]
fn a_users_symbol_named_like_an_index_keeps_its_facts() {
    let ctx = Context::new();
    let k = ctx.symbol_with("_k", &[Assumption::Negative]).unwrap();
    let even = ctx.symbol_with("_k1", &[Assumption::Even]).unwrap();
    let law = symplex::stats::Distribution::binomial(ctx.int(100), ctx.rational(1, 2));
    let entropy = law.entropy().eval_f64().unwrap();
    assert!((entropy - 3.028_367_940_137_167).abs() < 1e-12, "{entropy}");
    assert_eq!((k.is_negative(), k.is_integer()), (Some(true), None));
    assert_eq!((even.is_even(), even.is_nonnegative()), (Some(true), None));
}

/// The inverse Laplace and z transforms of a rational function are made in a scratch context
/// and copied back; the copy cleared the facts of a user's symbol with the name of the
/// scratch variable: `sqrt(v^2)` of the positive `v` below was `sqrt(v^2)` after either call.
///
/// Oracle: `sqrt(v^2) = v` for `v > 0`.  The transforms: mpmath at 30 digits, the residues
/// `sum(N(r)/D'(r)*exp(2*r))` over the roots of the cubic, `-1.13043865960023031...`; by the
/// power series in `1/z`, `1/4 - 1/6 + 1/9 = 7/36` at `n = 2`.
#[test]
fn a_transform_keeps_the_facts_of_a_users_symbol() {
    let ctx = Context::new();
    let (s, t) = (ctx.symbol("s"), ctx.symbol("t"));
    let v = ctx
        .symbol_with("__rational_inverse_var", &[Assumption::Positive])
        .unwrap();
    let two = ctx.int(2);
    let f = ctx.parse("(3*s + 1)/(s^3 + 2*s^2 + 3*s + 7)").unwrap();
    let at_two = f.inverse_laplace(&s, &t).subs(&t, &two).eval_f64().unwrap();
    assert!((at_two + 1.130_438_659_600_230_3).abs() < 1e-12, "{at_two}");
    assert_eq!(v.powi(2).sqrt(), v);
    let g = ctx.parse("s^2/((s - 1/2)*(s + 1/3))").unwrap();
    let x = g.inverse_z_transform(&s, &t).unwrap();
    assert_eq!(x.subs(&t, &two).eval(), ctx.rational(7, 36));
    assert_eq!(v.powi(2).sqrt(), v);
}

// ── Item 3: the properties that nothing read ────────────────────────────────

/// Six assumptions (`Commutative`, `Hermitian`, `AntiHermitian` and their negations) were
/// accepted and read by nothing: with `A` and `B` declared `NotCommutative`, `A*B - B*A` was
/// `0`.  They are gone (the `compile_fail` example of `Assumption`), the other properties
/// keep their bits, and what a declaration prints no longer starts with `commutative`.
///
/// Oracle: the list of the properties; the bits of 0.61.0.
#[test]
fn every_property_is_one_that_is_read() {
    assert_eq!(Props::all().iter().count(), 21);
    let all = Props::all().to_string();
    assert!(
        !all.contains("commutative") && !all.contains("hermitian"),
        "{all}"
    );
    assert_eq!(Props::COMPLEX.bits(), 1 << 1);
    assert_eq!(Props::INFINITE.bits(), 1 << 20);
    assert_eq!(Props::EXTENDED_REAL.bits(), 1 << 23);
    let mut real = Assumptions::default();
    real.assert_true(Props::REAL);
    assert_eq!(
        real.to_string(),
        "complex, real, finite, extended_real, !imaginary, !infinite"
    );
}
