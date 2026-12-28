//! Tests of session 19, block 19 (0.61.0), lane A7: eigenvectors, stability and diagonalizability within a work budget.
//! Every test says what was wrong before and names its oracle.
//!
//! "Before" is the base of the block (the library code of 0.60.1), release build.

use std::time::Duration;

use crate::perf_assert::CpuTimer;
use symplex::control::{StateSpace, is_routh_stable};
use symplex::prelude::*;

/// A matrix from the sources of its entries, separated by `;`, row by row.
fn mat(ctx: &Context, n: usize, entries: &str) -> Matrix {
    let e: Vec<Ex> = entries
        .split(';')
        .map(|s| ctx.parse(s.trim()).unwrap())
        .collect();
    assert_eq!(e.len(), n * n);
    Matrix::new(e.chunks(n).map(<[Ex]>::to_vec).collect()).unwrap()
}

/// `is_diagonalizable` of the matrix with `x` replaced by the integer `v`.
fn at(m: &Matrix, x: &Ex, v: i64) -> Option<bool> {
    m.subs(x, &x.context().int(v)).is_diagonalizable()
}

// ── B-C11-12: `Some(false)` holds for every value of the symbols ───────────────────────────────

/// B-C11-12.  `[[1, x], [0, 1]].is_diagonalizable()` was `Some(false)`, the answer for a generic
/// `x`; at `x = 0` the matrix is the identity.  It is `None`.
///
/// Oracle: SymPy `Matrix([[1, 0], [0, 1]]).is_diagonalizable()` = `True`, `Matrix([[1, 1], [0,
/// 1]]).is_diagonalizable()` = `False`.
#[test]
fn not_diagonalizable_is_claimed_only_for_every_value_of_the_symbols() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let m = mat(&ctx, 2, "1; x; 0; 1");
    assert_eq!(m.is_diagonalizable(), None);
    assert_eq!(at(&m, &x, 0), Some(true));
    assert_eq!(at(&m, &x, 1), Some(false));
    // The generic verdict stays with `diagonalize`, which documents it.
    assert!(matches!(
        m.diagonalize(),
        Err(SymplexError::NotDiagonalizable { .. })
    ));
}

/// B-C11-12, with a rank above 1: `[[x, −1, x], [0, 2x, x], [0, 0, x]]` was `Some(false)` (and
/// pinned so by a test of 0.38); at `x = −1` the double eigenvalue −1 has two eigenvectors.
///
/// Oracle: SymPy at `x = −1`: `(A + eye(3)).rank()` = 1, `A.is_diagonalizable()` = `True`; at
/// `x = 1` `False`; at `x = 0` (nilpotent, not 0) `False`.
#[test]
fn an_exceptional_value_behind_a_two_by_two_minor_is_not_missed() {
    let ctx = Context::new();
    let x = ctx.symbol("x");
    let m = mat(&ctx, 3, "x; -1; x; 0; 2*x; x; 0; 0; x");
    assert_eq!(m.is_diagonalizable(), None);
    assert_eq!(at(&m, &x, -1), Some(true));
    assert_eq!(at(&m, &x, 0), Some(false));
    assert_eq!(at(&m, &x, 1), Some(false));
}

/// B-C11-12: a "no" that holds for every value is still given: a pivot that is a number, a pivot
/// nonzero by the assumptions of its symbol, and entries without a common zero (`x` and `x + 1`).
///
/// Oracle: the definition — `A − λI` has rank `n − m + 1` or more at every value: `[[0, 1], [0,
/// 0]]` has rank 1; `[[0, q], [0, 0]]` has rank 1 for `q ≠ 0`; `[[0, x, x + 1], [0, 0, 0], [0,
/// 0, 0]]` has rank 1, because `x` and `x + 1` are never both 0.
#[test]
fn not_diagonalizable_is_still_proved_where_it_holds_everywhere() {
    let ctx = Context::new();
    ctx.symbol_with("q", &[Assumption::NonZero]).unwrap();
    ctx.symbol_with("p", &[Assumption::Positive]).unwrap();
    for (n, entries) in [
        (2, "x; 1; 0; x"),
        (2, "sin(x); 1; 0; sin(x)"),
        (2, "1; q; 0; 1"),
        (2, "x; p + 1; 0; x"),
        (3, "1; x; x + 1; 0; 1; 0; 0; 0; 1"),
        (3, "x; 1; y; 0; x; 1; 0; 0; x"),
    ] {
        let m = mat(&ctx, n, entries);
        assert_eq!(m.is_diagonalizable(), Some(false), "{entries}");
    }
}

// ── B-C11-07: eigenvectors and stability return ────────────────────────────────────────────────

/// The hunter's matrices of B-C11-07 (ids 173, 421, 501, 741 of family 5) and the number of
/// eigenvectors of each eigenvalue multiplicity they have: `(name, entries, [(multiplicity,
/// eigenvectors)])`, sorted.
type Hanging = (&'static str, &'static str, &'static [(usize, usize)]);

const HANGING: [Hanging; 4] = [
    (
        "173",
        "-2*pi^2 + 2*pi - 1; exp(1)^2 + pi^2 - 4*pi + 2; -2*exp(1)^2 - 2*exp(1) + 2*pi - 2; \
         exp(1)^2 + 6*exp(1) + 2; -6*exp(1) - 4; 2*exp(1) + 3; \
         -4*pi^2 + 4*pi - 1; 2*exp(1)^2 + 2*pi^2 - 8*pi + 2; -4*exp(1)^2 - 4*exp(1) + 4*pi - 3; \
         2*exp(1)^2 + 12*exp(1) + 4; -12*exp(1) - 8; 4*exp(1) + 6; \
         -4*pi^2 + 4*pi - 1; 2*pi^2 + 3*exp(1)^2 - 8*pi + 2; -6*exp(1)^2 - 6*exp(1) + 4*pi - 4; \
         3*exp(1)^2 + 18*exp(1) + 6; -18*exp(1) - 12; 6*exp(1) + 9; \
         -4*pi^2 + 4*pi - 1; 2*pi^2 + 4*exp(1)^2 - 8*pi + 2; -8*exp(1)^2 - 8*exp(1) + 4*pi - 4; \
         4*exp(1)^2 + 24*exp(1) + 6; -24*exp(1) - 15; 8*exp(1) + 12; \
         -4*pi^2 + 4*pi - 1; 2*pi^2 + 5*exp(1)^2 - 8*pi + 2; -10*exp(1)^2 - 10*exp(1) + 4*pi - 4; \
         5*exp(1)^2 + 30*exp(1) + 7; -30*exp(1) - 20; 10*exp(1) + 16; \
         -4*pi^2 + 4*pi - 1; 2*pi^2 + 6*exp(1)^2 - 8*pi + 2; -12*exp(1)^2 - 12*exp(1) + 4*pi - 4; \
         6*exp(1)^2 + 36*exp(1) + 8; -36*exp(1) - 24; 12*exp(1) + 19",
        &[(2, 1), (2, 1), (2, 1)],
    ),
    (
        "421",
        "ln(2) - 5; -ln(2) + 4; -ln(2) - 2; 2*ln(2) + 2; -2*ln(2) - 2; ln(2) + 1; \
         2*ln(2) - 9; -2*ln(2) + 6; -2*ln(2) - 3; 4*ln(2) + 4; -4*ln(2) - 4; 2*ln(2) + 2; \
         2*ln(2) - 9; -ln(2) + 6; -4*ln(2) - 4; 6*ln(2) + 6; -6*ln(2) - 6; 3*ln(2) + 3; \
         2*ln(2) - 9; 6; -6*ln(2) - 4; 8*ln(2) + 6; -8*ln(2) - 7; 4*ln(2) + 4; \
         2*ln(2) - 9; 6; -6*ln(2) - 4; 9*ln(2) + 6; -10*ln(2) - 8; 5*ln(2) + 5; \
         2*ln(2) - 9; 6; -6*ln(2) - 4; 10*ln(2) + 6; -12*ln(2) - 8; 6*ln(2) + 5",
        &[(1, 1), (1, 1), (2, 2), (2, 2)],
    ),
    (
        "501",
        "-2*exp(1) + 1; exp(1) - 3; ln(2) + 2; -2*ln(2) - 1; exp(1) + ln(2) + 2; -exp(1) - 1; \
         -4*exp(1) + 3; 2*exp(1) - 8; 2*ln(2) + 5; -4*ln(2) - 2; 2*exp(1) + 2*ln(2) + 4; \
         -2*exp(1) - 2; \
         -4*exp(1) + 3; 2*exp(1) - 9; 3*ln(2) + 6; -6*ln(2) - 3; 3*exp(1) + 3*ln(2) + 6; \
         -3*exp(1) - 3; \
         -4*exp(1) + 3; 2*exp(1) - 10; 4*ln(2) + 8; -8*ln(2) - 6; 4*exp(1) + 4*ln(2) + 9; \
         -4*exp(1) - 4; \
         -4*exp(1) + 3; 2*exp(1) - 10; 4*ln(2) + 8; -8*ln(2) - 8; 4*ln(2) + 5*exp(1) + 12; \
         -5*exp(1) - 5; \
         -4*exp(1) + 3; 2*exp(1) - 10; 4*ln(2) + 8; -8*ln(2) - 10; 4*ln(2) + 6*exp(1) + 16; \
         -6*exp(1) - 7",
        &[(1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1)],
    ),
    (
        "741",
        "-2*exp(1)^2 - 4*exp(1) - 1; exp(1)^2 + 10*exp(1) + 5; -8*exp(1) - 12; 2*exp(1) + 14; \
         -8 + pi; -pi + 2; \
         -4*exp(1)^2 - 8*exp(1) - 1; 2*exp(1)^2 + 20*exp(1) + 8; -16*exp(1) - 23; 4*exp(1) + 28; \
         2*pi - 16; -2*pi + 4; \
         -6*exp(1)^2 - 12*exp(1) - 1; 3*exp(1)^2 + 30*exp(1) + 12; -24*exp(1) - 36; \
         6*exp(1) + 43; 3*pi - 24; -3*pi + 6; \
         -8*exp(1)^2 - 16*exp(1) - 1; 4*exp(1)^2 + 40*exp(1) + 16; -32*exp(1) - 48; \
         8*exp(1) + 56; 4*pi - 31; -4*pi + 8; \
         -8*exp(1)^2 - 16*exp(1) - 1; 4*exp(1)^2 + 40*exp(1) + 16; -32*exp(1) - 48; \
         8*exp(1) + 57; 5*pi - 34; -5*pi + 10; \
         -8*exp(1)^2 - 16*exp(1) - 1; 4*exp(1)^2 + 40*exp(1) + 16; -32*exp(1) - 48; \
         8*exp(1) + 58; 6*pi - 36; -6*pi + 11",
        &[(1, 1), (1, 1), (2, 1), (2, 1)],
    ),
];

/// Largest `|A·v − λ·v|` of the eigenvectors of `m`, each vector scaled to a largest entry of 1.
fn residual(m: &Matrix, vects: &[(Ex, usize, Vec<Matrix>)]) -> f64 {
    let n = m.nrows();
    let c = |e: &Ex| e.eval_complex64().unwrap();
    let mut worst = 0.0f64;
    for (lam, _, vs) in vects {
        let lam = c(lam);
        for v in vs {
            let v: Vec<_> = (0..n).map(|i| c(v.get(i, 0))).collect();
            let size = v.iter().map(|x| x.norm()).fold(0.0, f64::max);
            assert!(size > 0.0, "a zero vector");
            for i in 0..n {
                let sum = (0..n).fold(-lam * v[i], |acc, j| acc + c(m.get(i, j)) * v[j]);
                worst = worst.max(sum.norm() / size);
            }
        }
    }
    worst
}

/// B-C11-07.  `eigenvects` and `diagonalize` of these four 6×6 matrices with `π`, `e` and `ln 2`
/// in their entries did not return (killed after 13 minutes; 421 was a refusal after 7 s): the
/// elimination of `A − λI` went on behind a pivot it could not decide — the last one, an exact
/// zero — and divided by it.  Now every eigenvector comes back, in under 2 s.
///
/// Oracle: mpmath at 60 digits (`oracle_vec.py` of the lane): `|A·v − λ·v| < 10⁻²²`, and as
/// many independent vectors as `A − λI` has singular values below `10⁻²⁰`.  The multiplicities
/// are those of the construction: 173 and 741 are built from the companion matrix of a square,
/// which has one Jordan block per eigenvalue.
#[test]
fn eigenvectors_of_matrices_with_transcendental_constants_return() {
    for (name, entries, expected) in HANGING {
        let ctx = Context::new();
        let m = mat(&ctx, 6, entries);
        let timer = CpuTimer::start();
        let vects = m.eigenvects().unwrap();
        timer.assert_within(Duration::from_secs(60), name);
        let mut found: Vec<(usize, usize)> =
            vects.iter().map(|(_, k, vs)| (*k, vs.len())).collect();
        found.sort_unstable();
        assert_eq!(found, expected, "{name}");
        let worst = residual(&m, &vects);
        assert!(worst < 1e-9, "{name}: {worst}");
        if name == "173" {
            assert!(matches!(
                m.diagonalize(),
                Err(SymplexError::NotDiagonalizable { .. })
            ));
        }
        if name == "421" {
            assert_eq!(m.is_diagonalizable(), Some(true));
        }
    }
}

/// B-C11-07, the class: eigenvalues `RootOf(…)` of a matrix with a symbol.  `eigenvects` was an
/// error after 5 s ("cannot decide whether the entry … is zero"), like the hunter's `spectrum` id
/// 398; larger ones (ids 1038, 1406) did not return.
///
/// Oracle: `A·v = λ·v` at `a = 3/7`; the five eigenvalues are simple (`λ³ + λ² − 3λ − 1` is
/// irreducible, `λ² − 2λ + a` has the discriminant `4 − 4a`), so each has one vector.
#[test]
fn eigenvectors_of_a_symbolic_matrix_with_a_rational_cubic_factor() {
    let ctx = Context::new();
    let blocks = [
        mat(&ctx, 3, "0; 1; 0; 0; 0; 1; 1; 3; -1"),
        mat(&ctx, 2, "0; 1; -a; 2"),
    ];
    let b = Matrix::block_diag(&blocks.iter().collect::<Vec<_>>()).unwrap();
    let m = conjugated(&ctx, &b);
    let vects = m.eigenvects().unwrap();
    assert_eq!(vects.len(), 5);
    assert!(vects.iter().all(|(_, k, vs)| *k == 1 && vs.len() == 1));
    let (a, value) = (ctx.symbol("a"), ctx.rational(3, 7));
    let there: Vec<(Ex, usize, Vec<Matrix>)> = vects
        .iter()
        .map(|(l, k, vs)| {
            let vs = vs.iter().map(|v| v.subs(&a, &value)).collect();
            (l.subs(&a, &value), *k, vs)
        })
        .collect();
    let worst = residual(&m.subs(&a, &value), &there);
    assert!(worst < 1e-9, "{worst}");
}

/// `b` conjugated by `L·Lᵀ` (`L` the lower triangular matrix of ones) into one block, as the
/// hunters build their matrices.
fn conjugated(ctx: &Context, b: &Matrix) -> Matrix {
    let n = b.nrows();
    let l = Matrix::from_fn(n, n, |i, j| ctx.int(i64::from(j <= i))).unwrap();
    let p = l.matmul(&l.transpose()).unwrap();
    let p_inv = p.inv().unwrap();
    p.matmul(b).unwrap().matmul(&p_inv).unwrap().expand()
}

/// The block-diagonal matrix of the pairs `x ± i·w`, conjugated into one block.
fn conjugated_pairs(ctx: &Context, pairs: &[(&str, &str)]) -> Matrix {
    let blocks: Vec<Matrix> = pairs
        .iter()
        .map(|(x, w)| mat(ctx, 2, &format!("{x}; {w}; -({w}); {x}")))
        .collect();
    let b = Matrix::block_diag(&blocks.iter().collect::<Vec<_>>()).unwrap();
    conjugated(ctx, &b)
}

/// The verdicts of `is_stable` and of `is_routh_stable` on the characteristic polynomial.
fn verdicts(ctx: &Context, a: Matrix) -> (Option<bool>, Option<bool>) {
    let n = a.nrows();
    let ones = |r: usize, c: usize| Matrix::from_fn(r, c, |_, _| ctx.one()).unwrap();
    let zero = Matrix::zeros(ctx, 1, 1).unwrap();
    let system = StateSpace::new(a, ones(n, 1), ones(1, n), zero).unwrap();
    let s = ctx.symbol("s");
    let mut c = system
        .try_char_poly(&s)
        .unwrap()
        .expand()
        .coeffs(&s)
        .unwrap();
    c.reverse();
    (system.is_stable(), is_routh_stable(&c))
}

/// B-C11-07, the system of the stability hunter's id 37: poles `10⁻⁴⁰⁰ ± 2i`, `−sin 10⁻³⁰ ± i/3`
/// and `±√2·i` (written with `√2 + √3 − √(5 + 2√6) = 0`), conjugated into one block of 6 states.
/// `is_routh_stable` of its characteristic polynomial did not return (killed after 5 minutes);
/// it is `Some(false)`, like `is_stable`.  The second system has the poles `−10⁻⁴⁰⁰ ± i`, `−sin
/// 10⁻³⁰ ± 2i`, `−√2 ± i/3`: `is_routh_stable` was `None` after 43 s and is `Some(true)`.
///
/// Oracle: the construction (a real part `10⁻⁴⁰⁰ > 0`; all real parts negative).
#[test]
fn routh_verdict_of_poles_close_to_the_axis_returns() {
    let ctx = Context::new();
    let timer = CpuTimer::start();
    let unstable = conjugated_pairs(
        &ctx,
        &[
            ("1/10^400", "2"),
            ("-sin(1/10^30)", "1/3"),
            ("sqrt(2) + sqrt(3) - sqrt(5 + 2*sqrt(6))", "sqrt(2)"),
        ],
    );
    assert_eq!(verdicts(&ctx, unstable), (Some(false), Some(false)));
    let stable = conjugated_pairs(
        &ctx,
        &[
            ("-1/10^400", "1"),
            ("-sin(1/10^30)", "2"),
            ("-sqrt(2)", "1/3"),
        ],
    );
    assert_eq!(verdicts(&ctx, stable), (Some(true), Some(true)));
    timer.assert_within(Duration::from_secs(120), "is_stable and is_routh_stable");
}

// ── B-C04-13: a refused determinant is no internal error ───────────────────────────────────────

/// B-C04-13.  `eigenvals` of the 4×4 matrix of hunt case 365 panicked in a debug build at
/// `debug_assert!(det.is_ok())` in the discriminant (the determinant is refused with
/// `ExpressionSwell`); a release build returned the error "could not solve the characteristic
/// polynomial".  Both return the error.
///
/// Oracle: the entries are `[[1, 0, −1, 2], [1, 3, 0, 1], [3, 0, 0, 3], [1, 0, 3, 0]]` in
/// disguise (each parenthesis is 0 by an identity), whose eigenvalues exist: a refusal is
/// admissible, a panic is not.
#[test]
fn a_refused_discriminant_is_a_refusal_in_a_debug_build_too() {
    let ctx = Context::new();
    let m = mat(
        &ctx,
        4,
        "1; (log(6) - log(2) - log(3)); -1 + (atan(x) + atan(1/x) - pi/2); \
         2 + (asin(x) + acos(x) - pi/2); \
         1 + (asin(x) + acos(x) - pi/2); 3; 0; 1; \
         3; 0; ((atan(x) + atan(1/x) - pi/2) + (atan(1/2) + atan(1/3) - pi/4)); 3; \
         1 + ((cosh(x)^2 - sinh(x)^2 - 1) + (sqrt(2)*sqrt(3) - sqrt(6))); \
         (cos(2*x) - 2*cos(x)^2 + 1); 3 + (tan(x) - sin(x)/cos(x)); 0",
    );
    // An answer would do as well, as long as it is all four eigenvalues.
    match m.eigenvals() {
        Ok(all) => assert_eq!(all.len(), 4),
        Err(e) => assert!(matches!(e, SymplexError::ComputationFailed { .. }), "{e}"),
    }
}
