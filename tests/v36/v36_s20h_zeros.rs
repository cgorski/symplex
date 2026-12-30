//! Tests of session 20, 0.62.0, lane H: zero identities.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is 0.61.0, release build.  mpmath is 1.4 at 30 digits, `x = ±7/5` unless a test
//! says otherwise; SymPy is 1.14.0.

use std::time::Duration;

use crate::perf_assert::assert_fast;
use symplex::prelude::*;

/// A context with `p` positive, `n` negative, `r` real, `w ≥ 0` declared; every other name is
/// an unrestricted complex symbol.
fn context() -> Context {
    let ctx = Context::new();
    for (name, fact) in [
        ("p", Assumption::Positive),
        ("n", Assumption::Negative),
        ("r", Assumption::Real),
        ("w", Assumption::NonNegative),
    ] {
        let _ = ctx.symbol_with(name, &[fact]).unwrap();
    }
    ctx
}

fn parse(ctx: &Context, s: &str) -> Ex {
    ctx.parse(s).unwrap()
}

/// The four places where a zero is asked for, each in a context of its own: `simplify`,
/// `is_zero`, `equals(0)`, the rank of `[[e]]`.
fn assert_zero_everywhere(s: &str) {
    assert_eq!(
        parse(&context(), s).simplify().to_string(),
        "0",
        "simplify {s}"
    );
    assert_eq!(parse(&context(), s).is_zero(), Some(true), "is_zero {s}");
    let ctx = context();
    assert_eq!(parse(&ctx, s).equals(&ctx.int(0)), Some(true), "equals {s}");
    let m = Matrix::new(vec![vec![parse(&context(), s)]]).unwrap();
    assert_eq!(m.rank(), 0, "rank {s}");
}

/// No test says "zero".
fn assert_not_zero(s: &str) {
    assert_ne!(
        parse(&context(), s).simplify().to_string(),
        "0",
        "simplify {s}"
    );
    assert_ne!(parse(&context(), s).is_zero(), Some(true), "is_zero {s}");
    let ctx = context();
    assert_ne!(parse(&ctx, s).equals(&ctx.int(0)), Some(true), "equals {s}");
    let m = Matrix::new(vec![vec![parse(&context(), s)]]).unwrap();
    assert_eq!(m.rank(), 1, "rank {s}");
}

// ── B-C03-03: the four identities ───────────────────────────────────────────

/// B-C03-03.  `atan u + atan(1/u)` is `π/2` for `u > 0` and `−π/2` for `u < 0`; before, `simplify`
/// left the difference as it was, `is_zero` and `equals` were `None` and the rank of `[[·]]` 1.
///
/// Oracle: mpmath `atan(x) + atan(1/x)` = 1.5707963267948966192 at 7/5 and
/// −1.5707963267948966192 at −7/5 (DLMF 4.24(ii)).  SymPy's `simplify` leaves it too.
#[test]
fn arctangents_of_reciprocals() {
    for s in [
        "atan(p) + atan(1/p) - pi/2",
        "atan(n) + atan(1/n) + pi/2",
        "atan(3*p/7) + atan(7/(3*p)) - pi/2",
        "atan(p^2 + 2) + atan(1/(p^2 + 2)) - pi/2",
        "atan(exp(r)) + atan(exp(-r)) - pi/2",
        "y*atan(p) + y*atan(1/p) - y*pi/2",
        "atan(p) - atan(-1/p) - pi/2",
        // The sign as a value of its own, for a real symbol without one.
        "atan(r) + atan(1/r) - sign(r)*pi/2",
        // At w = 0 the expression has no value (`1/0`); elsewhere `w > 0`.
        "atan(w) + atan(1/w) - pi/2",
    ] {
        assert_zero_everywhere(s);
    }
    let ctx = context();
    let sum = parse(&ctx, "atan(p) + atan(1/p) + 5");
    assert_eq!(sum.simplify(), parse(&ctx, "pi/2 + 5"));
}

/// B-C03-03.  Where the sign is not declared, or is the other one, nothing is claimed: for a real
/// `r < 0` the difference is `−π`, and on the imaginary axis the sum depends on `|z|`.
///
/// Oracle: mpmath, `atan(x) + atan(1/x)` is 1.5707963267948966192 at `2i` and −1.5707963267948966192
/// at −7/5 and at `i/2`.
#[test]
fn arctangents_need_the_sign() {
    for s in [
        "atan(r) + atan(1/r) - pi/2",
        "atan(z) + atan(1/z) - pi/2",
        "atan(n) + atan(1/n) - pi/2",
        "atan(p) + atan(1/p) + pi/2",
        "atan(p) + atan(1/p) - pi/2 + 1/1000",
        "atan(p) + atan(1/(p + 1/1000)) - pi/2",
    ] {
        assert_not_zero(s);
    }
}

/// B-C03-03.  `Γ(x + n) = x(x + 1)⋯(x + n − 1)·Γ(x)`: before, unchanged by `simplify`, `None`, rank 1.
///
/// Oracle: mpmath `gamma(x+1) - x*gamma(x)` = 0 and `gamma(x+3) - x*(x+1)*(x+2)*gamma(x)` =
/// −4.7e−30 at 7/5 (DLMF 5.5.1); SymPy's `simplify` of the first is 0.
#[test]
fn gamma_functions_shifted_by_integers() {
    for s in [
        "gamma(x + 1) - x*gamma(x)",
        "gamma(x + 3) - x*(x + 1)*(x + 2)*gamma(x)",
        "gamma(x - 2) - gamma(x)/((x - 1)*(x - 2))",
        "gamma(x + 4/3) - (x + 1/3)*gamma(x + 1/3)",
        "gamma(x + y + 1) - (x + y)*gamma(x + y)",
        "gamma(2*x + 2)/gamma(2*x) - 2*x*(2*x + 1)",
        "factorial(x) - x*gamma(x)",
        "x*gamma(-x) + gamma(1 - x)",
        // Arguments that are equal, or an integer apart, once multiplied out.
        "gamma(x*(x + 1) + 1) - (x^2 + x)*gamma(x^2 + x)",
    ] {
        assert_zero_everywhere(s);
    }
    let ctx = context();
    let ratio = parse(&ctx, "gamma(x + 1)/gamma(x)");
    assert_eq!(ratio.simplify(), ctx.symbol("x"));
}

/// B-C03-03.  A shift that is not an integer, a factor or an argument that is off by a little.
///
/// Oracle: mpmath at 7/5: `gamma(x+1) - (x+1/1000)*gamma(x)` = −8.8726381750307528922e−4.
#[test]
fn gamma_near_misses() {
    for s in [
        "gamma(x + 1) - (x + 1/1000)*gamma(x)",
        "gamma(x + 1001/1000) - x*gamma(x)",
        "gamma(x + 2) - x*(x + 2)*gamma(x)",
        "gamma(x + 1/2) - x*gamma(x)",
        "gamma(x + 1) - x*gamma(x) - 1/7",
    ] {
        assert_not_zero(s);
    }
}

/// B-C03-03.  `asin x + acos x = π/2` for every complex `x`, on the cuts too: before, unchanged by
/// `simplify`, `None`, rank 1.
///
/// Oracle: mpmath at `7/5 − 2i` and on the cut at 2: 0 (DLMF 4.23(iii)).  SymPy's `simplify` leaves it.
#[test]
fn inverse_sine_and_cosine() {
    for s in [
        "asin(x) + acos(x) - pi/2",
        "asin(2*r/3) + acos(2*r/3) - pi/2",
        "asin(x*y + 1) + acos(x*y + 1) - pi/2",
        "acsc(x) + asec(x) - pi/2",
        "asin(x*(x + 1)) + acos(x^2 + x) - pi/2",
        "acos(x) + acos(-x) - pi",
    ] {
        assert_zero_everywhere(s);
    }
    assert_not_zero("asin(x) + acos(x + 1/1000) - pi/2");
    assert_not_zero("asin(x) + acos(x) - pi/2 - 1/7");
    assert_not_zero("asin(x) - acos(x) + pi/2");
    assert_eq!(
        parse(&context(), "asin(x) + acos(x)")
            .simplify()
            .to_string(),
        "1/2*pi"
    );
}

/// B-C03-03.  The Bessel functions of half-integer order are elementary: before, their differences
/// from `√(2/(πx))·sin x` and its relatives were unchanged by `simplify`, `None`, rank 1.
///
/// Oracle: mpmath at 7/5: `besselj(1/2,x)`, `besseli(3/2,x)` and `besselk(5/2,x)` minus these forms
/// are 0, 0 and −2e−31, `bessely(3/2,x)` 1e−31 (DLMF 10.49); SymPy's `simplify` gives 0 for the first.
#[test]
fn bessel_functions_of_half_integer_order() {
    for s in [
        "besselj(1/2, p) - sqrt(2/(pi*p))*sin(p)",
        "besselj(-1/2, p) - sqrt(2/(pi*p))*cos(p)",
        "besselj(5/2, p) - sqrt(2/(pi*p))*((3/p^2 - 1)*sin(p) - 3*cos(p)/p)",
        "bessely(3/2, p) + sqrt(2/(pi*p))*(cos(p)/p + sin(p))",
        "besseli(3/2, p) - sqrt(2/(pi*p))*(cosh(p) - sinh(p)/p)",
        "besselk(5/2, p) - sqrt(pi/(2*p))*exp(-p)*(1 + 3/p + 3/p^2)",
        "besselk(-1/2, p) - sqrt(pi/(2*p))*exp(-p)",
        "besselj(1/2, 2*p/3) - sqrt(3/(pi*p))*sin(2*p/3)",
        "besselj(1/2, p + 1) - sqrt(2/(pi*(p + 1)))*sin(p + 1)",
        // For every x: the principal power of x itself.
        "besselj(1/2, x) - sqrt(2/pi)*x^(-1/2)*sin(x)",
        // Between orders: J₃⸝₂ + J₋₁⸝₂ = J₁⸝₂/x.
        "besselj(3/2, x) + besselj(-1/2, x) - besselj(1/2, x)/x",
    ] {
        assert_zero_everywhere(s);
    }
}

/// B-C03-03.  `√(2/(πx))` is not `√(2/π)·x^{−1/2}` on the negative axis, so the formula for `x > 0`
/// is not claimed for a negative or a real `x`, nor for another order or argument.
///
/// Oracle: mpmath: `besselj(1/2,x) - sqrt(2/(pi*x))*sin(x)` at −7/5 is 1.3290475345705887329i, and at
/// 7/5 with `sin(x + 1/1000)` −1.1428260266034674542e−4.
#[test]
fn bessel_formula_needs_its_branch() {
    for s in [
        "besselj(1/2, n) - sqrt(2/(pi*n))*sin(n)",
        "besselj(1/2, r) - sqrt(2/(pi*r))*sin(r)",
        "besselj(1/2, p) - sqrt(2/(pi*p))*sin(p + 1/1000)",
        "besselj(1/2, p) - sqrt(2/(pi*p))*cos(p)",
        "besselj(3/2, p) - sqrt(2/(pi*p))*sin(p)",
        "besselj(1/3, p) - sqrt(2/(pi*p))*sin(p)",
    ] {
        assert_not_zero(s);
    }
    // With the sign of the branch it is one again.
    assert_zero_everywhere("besselj(1/2, n) + sqrt(2/(pi*n))*sin(n)");
}

/// A Bessel function at an infinite argument is not written in elementary functions: `simplify` keeps
/// `J_{3/2}(∞/x)`, which is 0 for `x = 1` (the elementary form is `nan`).
///
/// Oracle: DLMF 10.17.3, `J_ν(x) → 0` for `x → +∞`; 0.61.0 keeps the expression as well.
#[test]
fn bessel_functions_at_infinity_are_left_alone() {
    let ctx = context();
    let e = parse(&ctx, "besselj(3/2, oo/x)");
    assert_eq!(e.simplify(), e);
    let at_one = e.simplify().subs(&ctx.symbol("x"), &ctx.int(1));
    assert_eq!(at_one.eval().to_string(), "0");
    // The same when the infinity appears only on evaluation (`harmonic(-1)` is `zoo`).
    let hidden = parse(&ctx, "besselj(3/2, abs(harmonic(-1))/x)");
    assert_eq!(hidden.simplify(), e);
}

/// An argument that is 0 for every `x` without showing it: `simplify` keeps the values of 0.61.0
/// (`y`, and 1), where the elementary form of `J_{3/2}` is `0/0` and `a·Γ(a)` is `0·∞`.
///
/// Oracle: `sin²x + cos²x = 1`, so these are `J_{3/2}(0) = 0` (DLMF 10.7.3) and `Γ(1) + 1/Γ(0) = 1`.
#[test]
fn arguments_that_vanish_identically() {
    let ctx = context();
    let y = ctx.symbol("y");
    for zero in ["sin(x)^2 + cos(x)^2 - 1", "log(6) - log(2) - log(3)"] {
        let e = parse(&ctx, &format!("besselj(3/2, {zero}) + y"));
        assert_eq!(e.simplify(), y, "{zero}");
    }
    let e = parse(
        &ctx,
        "gamma(sin(x)^2 + cos(x)^2) + 1/gamma(sin(x)^2 + cos(x)^2 - 1)",
    );
    assert_eq!(e.simplify(), ctx.int(1));
    assert_ne!(e.is_zero(), Some(true));
}

/// B-C03-03.  Several identities of different families in one sum with symbols, and an identity of
/// constants beside one with symbols: before, `None` and rank 1.
///
/// Oracle: each part is 0 (the oracles above; `cos(π/7) + cos(3π/7) + cos(5π/7) − 1/2` is
/// 3.0e−31 in mpmath, and 0 by the minimal polynomial of `cos(π/7)`).
#[test]
fn identities_of_several_families() {
    assert_zero_everywhere("asin(x) + acos(x) - pi/2 + gamma(x + 1) - x*gamma(x)");
    assert_zero_everywhere("atan(p) + atan(1/p) + asin(p) + acos(p) - pi");
    let mixed = "asin(x) + acos(x) - pi/2 + cos(pi/7) + cos(3*pi/7) + cos(5*pi/7) - 1/2";
    let m = Matrix::new(vec![vec![parse(&context(), mixed)]]).unwrap();
    assert_eq!(m.rank(), 0);
}

/// B-C03-03.  A polynomial drops a coefficient that is proved 0: `sin(y·J_{−1/2}(π/2))·x` had degree 1.
///
/// Oracle: `J_{−1/2}(π/2) = √(2/(π·π/2))·cos(π/2) = 0` (DLMF 10.16.1), so the coefficient is `sin 0`.
#[test]
fn a_polynomial_with_a_vanishing_coefficient_is_zero() {
    let ctx = context();
    let x = ctx.symbol("x");
    for s in [
        "sin(y*besselj(-1/2, pi/2))*x",
        "(gamma(y + 1) - y*gamma(y))*x",
    ] {
        let p = Poly::try_new(&parse(&ctx, s), &[&x]).unwrap();
        assert!(p.is_zero(), "{s}: {p}");
    }
}

// ── B-C03-04: sums of identities between constants ─────────────────────────

/// B-C03-04.  A sum of identities between constants is 0 when each of them is; before, `is_zero` and
/// `equals` were `None` and the rank of `[[·]]` 1 for every sum of two (the parts were `Some(true)`).
///
/// Oracle: mpmath, 0 to 30 digits; each part is a classical identity (Machin's formula, `erfc = 1 −
/// erf`, the reflection of Γ, `ln 6 = ln 2 + ln 3`).
#[test]
fn sums_of_identities_of_constants() {
    for s in [
        "atan(1/2) + atan(1/3) - pi/4 + erf(1) + erfc(1) - 1",
        "erf(1) + erfc(1) - 1 + cos(pi/7) + cos(3*pi/7) + cos(5*pi/7) - 1/2",
        "log(6) - log(2) - log(3) + 2*(4*atan(1/5) - atan(1/239) - pi/4)",
        "log(6) - log(2) - log(3) + erf(1) + erfc(1) - 1 + atan(1/2) + atan(1/3) - pi/4",
    ] {
        assert_zero_everywhere(s);
    }
    // `simplify` does not know the reflection of Γ and the logarithmic form of `asinh`; the zero test does.
    for s in [
        "gamma(1/3)*gamma(2/3) - 2*pi/sqrt(3) + (erf(2/3) + erfc(2/3) - 1)/3",
        "asinh(2) - log(2 + sqrt(5)) - (atan(1/2) + atan(1/3) - pi/4)",
    ] {
        assert_eq!(parse(&context(), s).is_zero(), Some(true), "is_zero {s}");
        let ctx = context();
        assert_eq!(parse(&ctx, s).equals(&ctx.int(0)), Some(true), "equals {s}");
        let m = Matrix::new(vec![vec![parse(&context(), s)]]).unwrap();
        assert_eq!(m.rank(), 0, "rank {s}");
    }
}

/// B-C03-04.  A sum with one part that is not an identity is not 0, and parts whose errors cancel in
/// the digits shown do not count: every part has to be proved.
///
/// Oracle: mpmath, −1/1000, 1/7 and `e^{−60}` = 8.7565107626965203e−27.
#[test]
fn sums_with_a_part_that_is_no_identity() {
    for (s, zero) in [
        (
            "atan(1/2) + atan(1/3) - pi/4 + erf(1) + erfc(1) - 1001/1000",
            Some(false),
        ),
        (
            "atan(1/2) + atan(1/3) - pi/4 + log(6) - log(2) - log(3) + 1/7",
            Some(false),
        ),
        (
            "atan(1/2) + atan(1/3) - pi/4 + erf(1) + erfc(1) - 1 + exp(-60)",
            Some(false),
        ),
    ] {
        assert_eq!(parse(&context(), s).is_zero(), zero, "{s}");
        assert_ne!(parse(&context(), s).simplify().to_string(), "0", "{s}");
    }
}

/// B-C11-10, B-C03-04.  Two matrices of the hunt of 0.60.1 (cases 938 and 468) whose rank was one too
/// large, because an entry is a sum of two identities: 1 and 4 before.
///
/// Oracle: the rank over `ℚ(x)` of the matrix with each identity replaced by 0 (SymPy
/// `DomainMatrix.rank`): 0 and 3.
#[test]
fn ranks_of_matrices_with_sums_of_identities() {
    let cases = [
        (
            1,
            0,
            "(atan(1/2) + atan(1/3) - pi/4) + (erf(1) + erfc(1) - 1)",
        ),
        (
            4,
            3,
            "2*(2) + ((erf(1) + erfc(1) - 1) + (cos(pi/7) + cos(3*pi/7) + cos(5*pi/7) - 1/2));2*(3);\
             2*(0);2*(1);2 + (cosh(x)^2 - sinh(x)^2 - 1);3 + (exp(I*pi/5)^5 + 1);0;\
             1 + -2*(cosh(x)^2 - sinh(x)^2 - 1);0;1;-1;0;0;0;0;-1",
        ),
    ];
    for (size, rank, entries) in cases {
        let ctx = Context::new();
        let _ = ctx.symbol_with("x", &[Assumption::Positive]).unwrap();
        let cells: Vec<Ex> = entries.split(';').map(|s| ctx.parse(s).unwrap()).collect();
        let m = Matrix::new(cells.chunks(size).map(<[Ex]>::to_vec).collect()).unwrap();
        assert_eq!(m.rank(), rank, "{entries}");
        assert_eq!(m.nullspace().len(), size - rank, "{entries}");
    }
}

/// `eigenvects` simplified the discriminant of the characteristic cubic whatever its size, in search of
/// a perfect square: for this matrix of the hunt of 0.60.1 (case 123, three identities in its entries)
/// it had not returned after 60 s.
///
/// Oracle: mpmath `eig([[0, 2, -1], [1, 0, 1], [0, 2, 3]])`, the matrix with the identities replaced.
#[test]
fn eigenvectors_do_not_simplify_a_radicand_of_any_size() {
    let entries = "0;2;-1;1 + -2*(atan(1/2) + atan(1/3) - pi/4);0;1;0;\
                   2 + ((cos(2*x) - 2*cos(x)^2 + 1) + (exp(I*pi/5)^5 + 1));3";
    let ctx = Context::new();
    let x = ctx.symbol_with("x", &[Assumption::Positive]).unwrap();
    let cells: Vec<Ex> = entries.split(';').map(|s| ctx.parse(s).unwrap()).collect();
    let m = Matrix::new(cells.chunks(3).map(<[Ex]>::to_vec).collect()).unwrap();
    let spaces = assert_fast!(Duration::from_secs(60), m.eigenvects()).unwrap();
    let mut values: Vec<f64> = spaces
        .iter()
        .map(|(value, _, _)| {
            let z = value
                .subs(&x, &ctx.rational(7, 5))
                .eval_complex64()
                .unwrap();
            assert!(z.im.abs() < 1e-9, "{z}");
            z.re
        })
        .collect();
    values.sort_by(f64::total_cmp);
    assert_eq!(values.len(), 3);
    for (value, oracle) in values.into_iter().zip([
        -1.778_457_118_258_388_7,
        1.289_168_546_448_31,
        3.489_288_571_810_079,
    ]) {
        assert!((value - oracle).abs() < 1e-9, "{value} for {oracle}");
    }
}

/// B-C11-10.  The matrix functions that refuse an entry they cannot decide answer now: `inv` and
/// `lu` of `[[Γ(p + 1) − p·Γ(p) + 1, 0], [0, 2]]` said "cannot decide whether the entry … is zero" for
/// the eliminated entries of such matrices, and `[[Γ(p + 1) − p·Γ(p)]]` had rank 1.
///
/// Oracle: the matrix is `diag(1, 2)`, its inverse `diag(1, 1/2)`.
#[test]
fn inverse_with_an_identity_in_an_entry() {
    let ctx = context();
    let one = parse(&ctx, "gamma(p + 1) - p*gamma(p) + 1");
    let zero = parse(&ctx, "asin(p) + acos(p) - pi/2");
    let m = Matrix::new(vec![vec![one, zero.clone()], vec![zero, ctx.int(2)]]).unwrap();
    let inverse = m.inv().unwrap().simplify();
    let expected = Matrix::new(vec![
        vec![ctx.int(1), ctx.int(0)],
        vec![ctx.int(0), ctx.rational(1, 2)],
    ])
    .unwrap();
    assert_eq!(inverse.equals(&expected), Some(true));
}

// ── B-C03-01: multiple angles of tanh and coth ──────────────────────────────

/// B-C03-01.  `simplify` did not know the multiple angles of `tanh` and `coth`: every difference
/// below stayed as it was.
///
/// Oracle: DLMF 4.35(iii); mpmath at 7/5 and at `7/5 − 2i`, 0 to 28 digits.  SymPy's `simplify` returns
/// the first as a fraction with `tanh(2x)` in it.
#[test]
fn multiple_angles_of_tanh_and_coth() {
    for s in [
        "tanh(2*x) - 2*tanh(x)/(1 + tanh(x)^2)",
        "tanh(3*x) - (3*tanh(x) + tanh(x)^3)/(1 + 3*tanh(x)^2)",
        "coth(2*x) - (1 + coth(x)^2)/(2*coth(x))",
        "coth(3*x) - (coth(x)^3 + 3*coth(x))/(1 + 3*coth(x)^2)",
        "tanh(x) + coth(x) - 2*coth(2*x)",
        "tanh(x) - sinh(2*x)/(1 + cosh(2*x))",
        "sinh(3*x) - 3*sinh(x) - 4*sinh(x)^3",
    ] {
        let ctx = context();
        assert_eq!(parse(&ctx, s).simplify().to_string(), "0", "{s}");
        assert_eq!(parse(&ctx, s).equals(&ctx.int(0)), Some(true), "{s}");
    }
    for s in [
        "tanh(2*x) - 2*tanh(x)/(1 + tanh(x)^2) - 1/1000",
        "tanh(2*x) - 2*tanh(x)/(1 - tanh(x)^2)",
        "tanh(3*x) - (3*tanh(x) + tanh(x)^3)/(1 + 2*tanh(x)^2)",
    ] {
        assert_not_zero(s);
    }
}

/// B-C03-01.  The identity inside a longer expression: what is left is the rest.  Before, both stayed.
///
/// Oracle: the identities of the test above.
#[test]
fn multiple_angles_of_tanh_beside_other_terms() {
    let ctx = context();
    let e = parse(&ctx, "tanh(2*x) - 2*tanh(x)/(1 + tanh(x)^2) + y + 5");
    assert_eq!(e.simplify(), parse(&ctx, "y + 5"));
    let e = parse(&ctx, "tanh(2*x)*(1 + tanh(x)^2)");
    assert_eq!(e.simplify(), parse(&ctx, "2*tanh(x)"));
}
