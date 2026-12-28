//! Tests of session 19, block 19 (0.61.0), lane A4: inequalities with constants that are not real, `±∞` in the sign chart, `solve` at high degree.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is the base of the block (the library code of 0.60.1), release build.

use crate::perf_assert::CpuTimer;
use std::time::Duration;
use symplex::prelude::*;

/// `lhs rel rhs`, parsed.
fn relation(ctx: &Context, lhs: &str, rel: &str, rhs: &str) -> BoolEx {
    let (l, r) = (ctx.parse(lhs).unwrap(), ctx.parse(rhs).unwrap());
    match rel {
        ">" => l.gt(&r),
        ">=" => l.ge(&r),
        "<" => l.lt(&r),
        _ => l.le(&r),
    }
}

/// The solution set in `t`, printed, and whether the relation is satisfiable.
fn solved(lhs: &str, rel: &str, rhs: &str) -> (String, Option<bool>) {
    let ctx = Context::new();
    let t = ctx.symbol("t");
    let b = relation(&ctx, lhs, rel, rhs);
    let set = match b.solve_for(&t) {
        Ok(s) => s.to_string(),
        Err(e) => format!("Err({e})"),
    };
    (set, b.satisfiable())
}

/// An order relation holds only between real numbers, also when the constant
/// that is not real does not show it (B-C05-16).
///
/// Before: `t + acos(2) > 2t + acos(2)` was `(-oo, 0)` and `satisfiable`
/// `Some(true)`; the same with `asin(3)`, `atanh(2)`, `W(−1)`; `t + acos(2) <
/// oo` was `(-oo, oo)`; `t·acos(2) + acos(3) > t·acos(2) + acos(3) − 1` was
/// `UniversalSet`; `t + acos(2) > t` was refused.
///
/// Oracle: mpmath 1.3, `mp.dps = 60`: the imaginary parts of `acos(2)`,
/// `asin(3)`, `atanh(2)`, `lambertw(-1)`, `acosh(0.5)` are ±1.3169…, ±1.7627…,
/// ±1.5707…, 1.3372…, 1.0471…, so `im(lhs) ≠ 0` at every real `t`: the
/// relation holds nowhere.
#[test]
fn a_side_with_a_constant_that_is_not_real_holds_nowhere() {
    for c in [
        "acos(2)",
        "asin(3)",
        "atanh(2)",
        "LambertW(-1)",
        "acosh(1/2)",
        "log(-2)",
        "I",
    ] {
        for (lhs, rhs) in [
            (format!("t + {c}"), format!("2*t + {c}")),
            (format!("t + {c}"), format!("t^2 + {c}")),
            (format!("abs(t) + {c}"), format!("2*abs(t) + {c} - 3")),
            (format!("exp(t) + {c}"), format!("1 + {c}")),
            (format!("sqrt(t) + {c}"), format!("2 + {c}")),
            (format!("t + {c}"), "oo".to_string()),
            ("-oo".to_string(), format!("t + {c}")),
            (format!("t + {c}"), "t".to_string()),
        ] {
            for rel in [">", ">=", "<", "<="] {
                assert_eq!(
                    solved(&lhs, rel, &rhs),
                    ("EmptySet".to_string(), Some(false)),
                    "{lhs} {rel} {rhs}"
                );
            }
        }
    }
    assert_eq!(
        solved("t*acos(2) + acos(3)", ">", "t*acos(2) + acos(3) - 1").0,
        "{-acosh(3)/acosh(2)}",
        "real at one point only"
    );
}

/// A side whose imaginary part is a multiple of a polynomial is real at the
/// zeros of that polynomial, and the relation is decided there.
///
/// Before: `(t − 1)·acos(2) + t > 0` was `EmptySet` and not satisfiable (it
/// holds at `t = 1`, where it is `1 > 0`); `acos(2)·t > acos(2)·t − 1` was
/// `UniversalSet` (the sides are real at 0 only); `(t² − 3t + 2)·asin(3) > t −
/// 5` was `EmptySet`.
///
/// Oracle: substitution: the left sides are `1`, `0`, `0` and `0` at the
/// listed points, and `im = k·acosh(2)` or `k·acosh(3)` with the rational
/// `k ≠ 0` elsewhere.
#[test]
fn a_side_that_is_real_at_isolated_points_is_decided_there() {
    for (lhs, rel, rhs, expected) in [
        ("(t - 1)*acos(2) + t", ">", "0", "{1}"),
        ("(t - 1)*acos(2) + t", "<", "0", "EmptySet"),
        ("acos(2)*t", ">", "acos(2)*t - 1", "{0}"),
        ("acos(2)*t", "<", "acos(2)*t - 1", "EmptySet"),
        ("(t^2 - 3*t + 2)*asin(3)", ">", "t - 5", "{1, 2}"),
        ("acos(2)*t^2 - acos(2)", ">", "t - 1", "{-1}"),
        ("acos(2)*t^2 - acos(2)", ">=", "t - 1", "{-1, 1}"),
        ("abs(t)*acos(2)", ">=", "0", "{0}"),
        ("sqrt(2)*sqrt(t)", ">=", "acos(2)*log(t)", "{1}"),
    ] {
        let (set, satisfiable) = solved(lhs, rel, rhs);
        assert_eq!(set, expected, "{lhs} {rel} {rhs}");
        assert_eq!(
            satisfiable,
            Some(expected != "EmptySet"),
            "{lhs} {rel} {rhs}"
        );
    }
    let ctx = Context::new();
    let t = ctx.symbol("t");
    let e = ctx.parse("(t - 1)*acos(2) + t").unwrap();
    assert_eq!(e.try_solve_gt(&t).unwrap().to_string(), "{1}");
}

/// Two sides without the unknown, one of them not real; and a domain lost in
/// the difference next to an absolute value.
///
/// Before: `acosh(−2) + 1 ≤ acosh(−2) + 2` was `UniversalSet`; `|t − 1| +
/// ln(t) > ln(t)` was `(-oo, 1) ∪ (1, oo)`.
///
/// Oracle: `im acosh(−2) = π` (mpmath 1.3: `1.31695789692482 + 3.14159265358979j`);
/// `ln t` is real for `t > 0` only (the natural domain, as in the library's
/// `t + ln(t) > ln(t)`, which is `(0, oo)`).
#[test]
fn the_sides_decide_also_when_they_leave_the_difference() {
    assert_eq!(solved("acosh(-2) + 1", "<=", "acosh(-2) + 2").0, "EmptySet");
    assert_eq!(solved("t + log(t)", ">", "log(t)").0, "(0, oo)");
    assert_eq!(
        solved("abs(t - 1) + log(t)", ">", "log(t)").0,
        "(0, 1) ∪ (1, oo)"
    );
    // im = im(W(−1))·ln t vanishes at 1, where the right side is −∞
    let (set, satisfiable) = solved("t", ">", "LambertW(-1)*log(t) - oo*t");
    assert!(set.starts_with("Err(") || set == "{1}", "{set}");
    assert_ne!(satisfiable, Some(false));
}

/// Constants that are not real but whose imaginary parts cancel restrict
/// nothing, and a function with a natural domain is real on it.
///
/// Before: right for the first two (they must stay right), and `√(t + i) > 0`
/// was `EmptySet` only because no sample point was real.
///
/// Oracle: `acos(2) + acos(−2) = π` (mpmath 1.3: `3.14159265358979 + 0j`), so
/// the first is `t > 3 − π = −0.14159…`; `|acos 2| = acosh 2 > 0`; `t + i` is
/// real for no real `t`; at `t = −1` the last left side is `i√1·i√4 = −2`,
/// outside the natural domain of `√t`.
#[test]
fn imaginary_parts_that_cancel_do_not_restrict() {
    let ctx = Context::new();
    let t = ctx.symbol("t");
    let e = ctx.parse("t + acos(2) + acos(-2) - 3").unwrap();
    let set = e.try_solve_gt(&t).unwrap().to_string();
    assert_eq!(set, "(-acos(-2) - acos(2) + 3, oo)");
    let end = ctx.parse("-acos(-2) - acos(2) + 3").unwrap();
    let z = end.eval_complex64().unwrap();
    assert!(
        (z.re + 0.141592653589793).abs() < 1e-15 && z.im == 0.0,
        "{z}"
    );
    assert_eq!(
        solved("t + abs(acos(2))", ">", "2*t + abs(acos(2))").0,
        "(-oo, 0)"
    );
    assert_eq!(solved("sqrt(t + I)", ">", "0").0, "EmptySet");
    assert_eq!(
        solved("I*(t + 1) + sqrt(t)*sqrt(t - 3)", "<", "0").0,
        "EmptySet"
    );
}

/// Where the realness of a side is not decided, nothing is claimed.
///
/// Before: `e^(it) + t > e^(it)` was `(0, oo)` and satisfiable, and `t + ia −
/// ib > 0` was refused (it must stay so).  Oracle: the
/// sides are real only where `sin t = 0`, so `t = 1` is no solution (mpmath:
/// `im e^i = 0.841…`); the solution set is `{nπ : n ≥ 1}`.
#[test]
fn a_side_whose_realness_is_undecided_is_refused() {
    let (set, satisfiable) = solved("exp(I*t) + t", ">", "exp(I*t)");
    assert!(set.starts_with("Err("), "{set}");
    assert_eq!(satisfiable, None);
    // real only for a = b, which nothing declares
    let (set, _) = solved("t + I*a - I*b", ">", "0");
    assert!(set.starts_with("Err("), "{set}");
}

/// `±∞` has a sign; only an undefined value excludes a point (B-C05-17,
/// decision 27).
///
/// Before: `(|t| − ∞).try_solve_lt(t)` was `EmptySet`, as were `t² + ∞ ≥ 0`,
/// `t·∞ > 0` and `sin(t)·∞ > 0`; `t + ∞ > t` was refused.
///
/// Oracle: the order of the extended real numbers (`−∞ < 0`, IEEE 754 and
/// mpmath: `mpf('-inf') < 0` is `True`), with `0·∞` undefined; the library's
/// own `t < ∞` is `(-oo, oo)`.
#[test]
fn an_infinite_value_has_a_sign_in_an_inequality() {
    let ctx = Context::new();
    let t = ctx.symbol("t");
    let line = "(-oo, oo)";
    let e = ctx.parse("abs(t) - oo").unwrap();
    assert_eq!(e.try_solve_lt(&t).unwrap().to_string(), line);
    assert_eq!(e.try_solve_le(&t).unwrap().to_string(), line);
    assert_eq!(e.try_solve_gt(&t).unwrap().to_string(), "EmptySet");
    assert_eq!(e.try_solve_ge(&t).unwrap().to_string(), "EmptySet");
    let e = ctx.parse("t^2 + oo").unwrap();
    assert_eq!(e.try_solve_ge(&t).unwrap().to_string(), line);
    assert_eq!(e.try_solve_lt(&t).unwrap().to_string(), "EmptySet");
    assert_eq!(solved("t", "<", "oo").0, line);

    // undefined at a zero of the coefficient of ∞, and at a pole
    for (lhs, rel, expected) in [
        ("t*oo", ">", "(0, oo)"),
        ("t*oo", ">=", "(0, oo)"),
        ("t*oo", "<", "(-oo, 0)"),
        ("(t^2 - 1)*oo", "<", "(-1, 1)"),
        ("1/t + oo", ">", "(-oo, 0) ∪ (0, oo)"),
        ("sqrt(t) + oo", ">", "[0, oo)"),
        ("log(t) - oo", "<", "(0, oo)"),
    ] {
        assert_eq!(solved(lhs, rel, "0").0, expected, "{lhs} {rel} 0");
    }
    // both sides: the difference is infinite
    assert_eq!(solved("t + oo", ">", "t").1, Some(true));
    assert_eq!(solved("t", ">", "t + oo").0, "EmptySet");
    assert_eq!(solved("t - oo", "<", "t").1, Some(true));
    // sin(t)·∞ > 0 where sin t > 0
    let set = relation(&ctx, "sin(t)*oo", ">", "0").solve_for(&t).unwrap();
    assert_eq!(set.contains(&ctx.int(1)), Some(true));
    assert_eq!(set.contains(&ctx.int(4)), Some(false));
    assert_eq!(set.contains(&ctx.int(0)), Some(false));
}

/// Every root `solve` lists, each once (told apart by their hashes: printed,
/// 3,000 roots of a dense polynomial are 9 million terms).
fn roots_of(e: &Ex, x: &Ex) -> Vec<Ex> {
    use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
    let roots = e.solve(x).unwrap();
    let hasher = BuildHasherDefault::<DefaultHasher>::default();
    let distinct: std::collections::HashSet<u64> =
        roots.iter().map(|r| hasher.hash_one(r)).collect();
    assert_eq!(distinct.len(), roots.len(), "a root is listed twice");
    roots
}

/// `solve` of a polynomial of high degree returns, with every root once
/// (B-C05-24).
///
/// Before: `solve(x³⁰⁰⁰ + x + 1)` did not return in 600 s: the factorization
/// over ℤ, about `n³` operations modulo each of five primes, and then a lift
/// whose divisions let the coefficients grow by the size of the modulus at
/// each step.
///
/// Oracle: a square-free polynomial of degree `n` has `n` distinct roots; SymPy
/// 1.14: `gcd(Poly(f, x, modulus=1000003), Poly(f.diff(x), x, modulus=1000003))`
/// is 1 for `f = x³⁰⁰⁰ + x + 1`, `x²⁹⁹⁸ + x + 1` and `x³⁰⁰⁰ + x − 2`; `(±√2)² = 2`,
/// `1 + 1 − 2 = 0`; the last polynomial is `x²⁰⁰²·(x² − 2)`.
#[test]
fn solve_returns_every_root_at_high_degree() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let timer = CpuTimer::start();
    let sqrt_2 = ctx.int(2).sqrt();
    let roots = roots_of(&(x.powi(3000) + &x + 1), &x);
    assert_eq!(roots.len(), 3000);
    assert_eq!(roots[7].to_string(), "RootOf(x^3000 + x + 1, 7)");

    let roots = roots_of(&((x.powi(2998) + &x + 1) * (x.powi(2) - 2)), &x);
    assert_eq!(roots.len(), 3000);
    assert!(roots.contains(&sqrt_2) && roots.contains(&-&sqrt_2));

    let roots = roots_of(&(x.powi(3000) + &x - 2), &x);
    assert_eq!(roots.len(), 3000);
    assert!(roots.contains(&ctx.int(1)));

    let e = x.powi(2001) * (x.powi(3) - 2 * &x + 7) - x.powi(2001) * 7;
    let roots = roots_of(&e, &x);
    assert_eq!(roots.len(), 3);
    assert!(roots.contains(&sqrt_2) && roots.contains(&-&sqrt_2) && roots.contains(&ctx.int(0)));
    timer.assert_within(Duration::from_secs(60), "the roots at degree 3,000");
}

/// A polynomial in `x^m` is factored in `x^m`, and repeated roots are listed
/// once, beyond the degree that is factored over ℤ.
///
/// Before: neither returned within a minute.  Oracle: `y² − 3y + 2 = (y − 1)(y
/// − 2)`, so the roots are those of `x⁷⁰⁰ = 1` and `x⁷⁰⁰ = 2`, 1,400 in closed
/// form; the square of a square-free polynomial of degree 700 (SymPy 1.14, as
/// above, modulo 1,000,003) has 700 roots.
#[test]
fn polynomials_in_a_power_and_squares_at_high_degree() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let e = x.powi(1400) - 3 * x.powi(700) + 2;
    let roots = e.solve(&x).unwrap();
    assert_eq!(roots.len(), 1400);
    assert!(roots.iter().all(|r| !r.to_string().contains("RootOf")));

    let e = (x.powi(700) + &x + 1).powi(2).expand();
    let roots = e.solve(&x).unwrap();
    assert_eq!(roots.len(), 700);
}

/// Beyond the degree that is expanded the refusal says so, at once.
///
/// Before: a dense polynomial of degree 65,536 did not return within a
/// minute; a trinomial was refused with "its coefficients are not all in
/// ℚ(√p…, i), or it has an irreducible factor of degree above 4".
///
/// Oracle: the documented limit (10,000) of the degrees expanded.
#[test]
fn degrees_beyond_the_limit_are_refused_with_the_reason() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let e = x.powi(65_536) + &x + 1;
    let said = e.solve(&x).unwrap_err().to_string();
    assert!(said.contains("polynomial of degree 65536 in x"), "{said}");
    assert!(said.contains("up to degree 10000"), "{said}");
}

/// Numeric roots beyond the work bound of the iteration are refused, not
/// computed for minutes; below it nothing changes.
///
/// Before: `nroots` of `x³⁰⁰⁰ + x + 1` did not return within a minute.
///
/// Oracle: the bound counts `n²` pairs of roots; mpmath 1.3
/// `polyroots([1] + [0]*58 + [1, 1], maxsteps=500, extraprec=200)` has 60 values
/// of modulus 0.954343 to 1.01171.
#[test]
fn numeric_roots_at_high_degree_are_refused() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let e = x.powi(3000) + &x + 1;
    let said = e.nroots(&x, 15).unwrap_err().to_string();
    assert!(said.contains("degree 3000"), "{said}");
    let root = e.solve(&x).unwrap().swap_remove(5);
    assert!(root.eval_complex64().is_err());

    let roots = (x.powi(60) + &x + 1).nroots(&x, 15).unwrap();
    assert_eq!(roots.len(), 60);
    assert!(roots.iter().all(|z| (0.9543..1.0118).contains(&z.norm())));
}

/// The factorization over ℤ does not spend its time in the Hensel lift.
///
/// Before: `x³⁰⁰ + x + 1` took 3.1 s and `x⁶⁰⁰ + x + 1` more than a minute in a
/// release build (the lift of its four factors modulo 11 divided without
/// reducing); now 0.2 s and 2 s.
///
/// Oracle: E. S. Selmer, *On the irreducibility of certain trinomials* (Math.
/// Scand. 4, 1956): `xⁿ + x + 1` is irreducible exactly when `n ≢ 2 (mod 3)`,
/// and has the factor `x² + x + 1` otherwise.
#[test]
fn trinomials_factor_as_selmer_says() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let timer = CpuTimer::start();
    for n in [99, 120, 152, 300] {
        let roots = roots_of(&(x.powi(n) + &x + 1), &x);
        assert_eq!(roots.len(), n as usize);
        let closed = roots
            .iter()
            .filter(|r| !r.to_string().starts_with("RootOf"))
            .count();
        assert_eq!(closed, if n % 3 == 2 { 2 } else { 0 }, "degree {n}");
    }
    timer.assert_within(Duration::from_secs(60), "four trinomials");
}
