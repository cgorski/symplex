//! Numerical optimisation and root bracketing.
//!
//! Plain `f64` routines that need nothing but a closure:
//!
//! | Task | Routines |
//! |------|----------|
//! | Bracketed root finding | [`brent_root`] (Brent–Dekker), [`bisect`] |
//! | Finding a bracket | [`grow_bracket`] (doubling outward within [`Bounds`]) |
//! | First integer with a monotone property | [`partition_point_by`] (galloping, then bisection) |
//! | Root polishing from a point | [`newton_root`] |
//! | Derivative-free local minimisation | [`nelder_mead`] |
//! | Bracketed scalar minimisation | [`minimize_scalar`] (Brent), [`golden_section`] → [`ScalarMinimum`] |
//! | Global minimisation in a box | [`differential_evolution`] (DE/rand/1/bin + Nelder–Mead polish) over `&[Interval<f64>]` |
//! | Least-squares fitting | [`poly_fit`], [`poly_fit_exact`], [`linear_fit`] → [`LinearFit`] |
//! | Helpers | [`trapezoid`], [`eval_poly`] |
//!
//! and convenience methods on [`Ex`] that compile an expression with
//! [`Ex::compile`] and hand the resulting closure to the matching routine:
//! [`Ex::find_root_bracket`], [`Ex::minimize_numeric`],
//! [`Ex::minimize_scalar_numeric`], [`Ex::minimize_global_numeric`] and
//! [`Ex::poly_fit_points`] (exact rational least squares).
//!
//! # Conventions
//!
//! * Every routine is deterministic — [`differential_evolution`] draws its
//!   random numbers from a local SplitMix64 generator seeded by
//!   [`DeOpts::seed`] — and bounded by an explicit iteration budget.
//! * Nothing panics.  Bad input (empty vectors, a bracket without a sign
//!   change, non-finite bounds, `degree ≥ len`, …) is reported as
//!   [`SymplexError::InvalidArgument`]; running out of iterations or hitting
//!   a non-finite function value is [`SymplexError::ComputationFailed`].
//!   The minimisers that return a [`MinimizeResult`] report an exhausted
//!   budget through [`MinimizeResult::converged`] instead of an error, so
//!   the best point found is never thrown away.
//! * Polynomial coefficients are always in **ascending** degree:
//!   `[c₀, c₁, …, c_d]` represents `c₀ + c₁·x + … + c_d·x^d`.
//! * Float evidence: the comparisons of `f64` values with `0.0` or a
//!   tolerance here are the routines' own (a root hit exactly, a sign
//!   change, a convergence test, a degenerate input); every result is an
//!   `f64` answer of an `f64` API, never an exact claim (reviewed in s15j4).
//!
//! ```
//! use symplex::optimize::{brent_root, nelder_mead, MinimizeOpts, RootOpts};
//!
//! // √2 as the root of x² − 2 on [0, 2].
//! let r = brent_root(|x| x * x - 2.0, 0.0, 2.0, &RootOpts::default()).unwrap();
//! assert!((r - 2f64.sqrt()).abs() < 1e-12);
//!
//! // Minimum of (x − 1)² + (y + 2)² by Nelder–Mead.
//! let bowl = |p: &[f64]| (p[0] - 1.0).powi(2) + (p[1] + 2.0).powi(2);
//! let m = nelder_mead(bowl, &[0.0, 0.0], &MinimizeOpts::default()).unwrap();
//! assert!(m.converged);
//! assert!((m.x[0] - 1.0).abs() < 1e-6 && (m.x[1] + 2.0).abs() < 1e-6);
//! ```

use crate::api::context::Context;
use crate::api::expr::Ex;
use crate::base::budget;
use crate::base::dense_f64;
use crate::base::errors::SymplexError;
use crate::base::interval::{Bounds, Interval, IntervalKind};
use crate::base::node::ExprNode;
use crate::base::rng::SplitMix64;
use crate::output::lambdify::CompiledFn;
use num_bigint::BigInt;
use num_rational::Ratio;
use num_traits::{One, Zero};

// ═══════════════════════════════════════════════════════════════════════════
// Shared helpers
// ═══════════════════════════════════════════════════════════════════════════

fn invalid(operation: &'static str, reason: String) -> SymplexError {
    SymplexError::invalid_argument(operation, reason)
}

fn failed(operation: &'static str, reason: String) -> SymplexError {
    SymplexError::computation_failed(operation, reason)
}

/// `NaN` objective values are treated as "worse than anything" so that a
/// minimiser steps away from them instead of propagating the NaN.
fn nan_to_inf(v: f64) -> f64 {
    if v.is_nan() { f64::INFINITY } else { v }
}

fn check_endpoints(op: &'static str, a: f64, b: f64) -> Result<(), SymplexError> {
    if !a.is_finite() || !b.is_finite() {
        return Err(invalid(
            op,
            format!("interval endpoints must be finite, got [{a}, {b}]"),
        ));
    }
    Ok(())
}

/// Validate an interval for the scalar minimisers: finite endpoints with
/// positive width.  A reversed interval is accepted and returned ordered.
fn check_interval(op: &'static str, a: f64, b: f64) -> Result<(f64, f64), SymplexError> {
    check_endpoints(op, a, b)?;
    if a == b {
        return Err(invalid(
            op,
            format!("interval must have positive width, got [{a}, {b}]"),
        ));
    }
    Ok(if a < b { (a, b) } else { (b, a) })
}

// ═══════════════════════════════════════════════════════════════════════════
// Root finding
// ═══════════════════════════════════════════════════════════════════════════

/// Options for the scalar root finders [`brent_root`], [`bisect`] and
/// [`newton_root`].
///
/// ```
/// use symplex::optimize::RootOpts;
///
/// let opts = RootOpts::default();
/// assert_eq!(opts.xtol, 2e-12);
/// assert_eq!(opts.rtol, 4.0 * f64::EPSILON);
/// assert_eq!(opts.max_iter, 100);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct RootOpts {
    /// Absolute tolerance on the root location (default `2e-12`).
    pub xtol: f64,
    /// Relative tolerance on the root location (default `4·ε`).
    ///
    /// The bracketing methods stop once the bracket width is at most
    /// `xtol + rtol·|x|`; Newton stops once the step is that small.
    pub rtol: f64,
    /// Maximum number of iterations (default `100`).  Each iteration costs
    /// one function evaluation (plus one derivative evaluation for Newton);
    /// the bracketing methods also evaluate the two endpoints up front.
    pub max_iter: usize,
}

impl Default for RootOpts {
    fn default() -> Self {
        Self {
            xtol: 2e-12,
            rtol: 4.0 * f64::EPSILON,
            max_iter: 100,
        }
    }
}

fn check_root_opts(op: &'static str, opts: &RootOpts) -> Result<(), SymplexError> {
    let bad = |t: f64| t < 0.0 || !t.is_finite();
    if bad(opts.xtol) || bad(opts.rtol) {
        return Err(invalid(
            op,
            format!(
                "tolerances must be finite and non-negative, got xtol = {}, rtol = {}",
                opts.xtol, opts.rtol
            ),
        ));
    }
    Ok(())
}

/// Position of a finite `x` in the ascending order of all finite `f64`
/// values (`−0.0` and `0.0` share position `0`), so that consecutive
/// floats have consecutive positions.
fn float_position(x: f64) -> i64 {
    // Reinterpreting the bits: the sign bit makes negative values negative.
    let bits = x.to_bits() as i64;
    if bits < 0 { -(bits & i64::MAX) } else { bits }
}

/// The `f64` at a position of [`float_position`].
fn float_at_position(k: i64) -> f64 {
    if k < 0 {
        f64::from_bits(k.unsigned_abs() | (1 << 63))
    } else {
        f64::from_bits(k.unsigned_abs())
    }
}

/// No `f64` lies strictly between `x` and `y`.
fn adjacent_floats(x: f64, y: f64) -> bool {
    (i128::from(float_position(x)) - i128::from(float_position(y))).abs() <= 1
}

/// The float halfway between `x` and `y` in the order of representable
/// numbers (not in value): bisecting with it splits the floats of the
/// bracket in two, so any finite bracket shrinks to two adjacent floats
/// within 64 steps, where halving the width would need over a thousand
/// for `[−10³⁰⁰, 10³⁰⁰]`.
fn float_midpoint(x: f64, y: f64) -> f64 {
    let (p, q) = (i128::from(float_position(x)), i128::from(float_position(y)));
    // |p − q| < 2⁶⁴, so the midpoint position is an i64.
    float_at_position(i64::try_from(p.min(q) + (p - q).abs() / 2).unwrap_or(0))
}

/// `x + (y − x)/2` — the arithmetic midpoint used by the bisection steps —
/// computed without overflowing when `y − x` exceeds `f64::MAX`.
fn arithmetic_midpoint(x: f64, y: f64) -> f64 {
    let m = x + 0.5 * (y - x);
    if m.is_finite() { m } else { 0.5 * x + 0.5 * y }
}

/// Can `steps` halvings bring `width` down to `tol`?  (`width·2^(−steps)
/// ≤ tol`, exact in binary.)
fn halvings_suffice(width: f64, tol: f64, steps: usize) -> bool {
    let steps = i32::try_from(steps.min(2_000)).unwrap_or(2_000);
    width * 0.5_f64.powi(steps) <= tol
}

/// The error for a bracket whose sign change is a pole or another
/// discontinuity: `|f|` near the sign change exceeds `|f|` at both ends of
/// the starting bracket, which no root of a continuous function allows
/// (`|f|` vanishes at the root and is at most `L·tol` within the final
/// bracket).  `tan x` on `[1, 2]` changes sign at `π/2` and has no root.
fn singular_sign_change(op: &'static str, x: f64, fx: f64, f_ends: f64) -> SymplexError {
    failed(
        op,
        format!(
            "f changes sign near x = {x} but |f| there ({:.3e}) exceeds |f| at both ends of the \
             bracket ({f_ends:.3e}): a pole or another discontinuity, not a root",
            fx.abs()
        ),
    )
}

/// What a bracketing method ends with: the answer `x`, the final bracket
/// around the sign change with the values at its ends, the starting bracket
/// and the larger `|f|` at the two ends of that.
struct SignChange {
    x: f64,
    ends: [(f64, f64); 2],
    start: (f64, f64),
    f_start: f64,
    /// Did `|f|` fall, on each side, when that end of the bracket was moved
    /// for the last time ([`Falls`])?
    fell: bool,
}

/// Whether the last move of each end of a bracket (the end where `f < 0`,
/// the one where `f > 0`) took `|f|` to three quarters or less of its value
/// at the end before.  A bisection step at a simple root halves it at least;
/// towards a pole it grows, along a step function it stays.
struct Falls([bool; 2]);

impl Falls {
    fn new() -> Self {
        Self([true; 2])
    }

    /// An end with the value `old` was replaced by one with the value `new`
    /// of the same sign.
    fn moved(&mut self, old: f64, new: f64) {
        self.0[usize::from(new > 0.0)] = new.abs() <= 0.75 * old.abs();
    }

    fn both(&self) -> bool {
        self.0 == [true; 2]
    }
}

impl SignChange {
    /// A point where `f` is exactly zero.
    fn exact(x: f64) -> Self {
        Self {
            x,
            ends: [(x, 0.0); 2],
            start: (x, x),
            f_start: 0.0,
            fell: true,
        }
    }

    /// The answer, when `f` has a zero at the sign change: `|f|` must fall
    /// towards it.  Towards a pole both sides grow, at a jump they stay.
    ///
    /// No evaluation is spent when `|f|` fell with the last moves of both
    /// ends and is at most `2⁻²⁶` (half the digits of an `f64`) of its size
    /// at the starting ends.  Else the final bracket is bisected on until the
    /// larger `|f|` is a sixteenth of what it was (four or five steps at a
    /// simple root), or no float is left between the ends and
    /// [`rises_from`](Self::rises_from) decides.
    fn confirm(self, op: &'static str, f: impl Fn(f64) -> f64) -> Result<f64, SymplexError> {
        const HALF_THE_DIGITS: f64 = 1.0 / (1u64 << 26) as f64;
        // Steps that halve the width; after them the floats are halved, which
        // ends within 64 steps for any bracket.
        const WIDTH_STEPS: usize = 8;
        let [(mut lo, mut flo), (mut hi, mut fhi)] = self.ends;
        let size = flo.abs().max(fhi.abs());
        if self.fell && size <= HALF_THE_DIGITS * self.f_start {
            return Ok(self.x);
        }
        for step in 0..WIDTH_STEPS + 64 {
            if adjacent_floats(lo, hi) {
                break;
            }
            budget::check_call(1, op)?;
            let mid = if step < WIDTH_STEPS {
                arithmetic_midpoint(lo, hi)
            } else {
                float_midpoint(lo, hi)
            };
            let fm = f(mid);
            if vanishes(fm) {
                return Ok(self.x);
            }
            if !fm.is_finite() {
                return Err(no_zero(op, mid, flo, fhi));
            }
            if (fm > 0.0) == (flo > 0.0) {
                (lo, flo) = (mid, fm);
            } else {
                (hi, fhi) = (mid, fm);
            }
            if flo.abs().max(fhi.abs()) <= size / 16.0 {
                return Ok(self.x);
            }
        }
        if self.rises_from([(lo, flo), (hi, fhi)], &f) {
            return Ok(self.x);
        }
        Err(no_zero(op, lo, flo, fhi))
    }

    /// Does `|f|` rise with the distance from two adjacent floats `ends`?
    /// It is read `2, 2⁴, …, 2²⁰` floats away on both sides, inside the
    /// starting bracket.  Yes, when it doubles somewhere (`|x|^(1/9)` still
    /// grows by 4.7 on that way), or when a value has the sign of the other
    /// side: then `f` is rounding noise around a zero, as `(x − 1)⁹`
    /// multiplied out is.  Where all these values are equal on a side (a
    /// step function, or a slope below the rounding of `f`), one more is
    /// read `2⁴⁰` floats away, a relative distance of `2⁻¹²`.
    fn rises_from(&self, ends: [(f64, f64); 2], f: &impl Fn(f64) -> f64) -> bool {
        const NEAR: [i64; 6] = [1 << 1, 1 << 4, 1 << 8, 1 << 12, 1 << 16, 1 << 20];
        const FAR: i64 = 1 << 40;
        let size = ends[0].1.abs().max(ends[1].1.abs());
        let (first, last) = (
            float_position(self.start.0.min(self.start.1)),
            float_position(self.start.0.max(self.start.1)),
        );
        let outward = if ends[0].0 < ends[1].0 {
            [-1, 1]
        } else {
            [1, -1]
        };
        for ((x, fx), direction) in ends.into_iter().zip(outward) {
            let at = |floats: i64| {
                let k = float_position(x).saturating_add(direction * floats);
                f(float_at_position(k.clamp(first, last)))
            };
            let mut level = true;
            for v in NEAR.map(at) {
                if v.is_finite() && ((v > 0.0) != (fx > 0.0) || v.abs() >= 2.0 * size) {
                    return true;
                }
                level &= v == fx;
            }
            if level && at(FAR).abs() >= 2.0 * size {
                return true;
            }
        }
        false
    }
}

/// The error for a sign change at which `|f|` does not fall.
fn no_zero(op: &'static str, x: f64, f_one: f64, f_other: f64) -> SymplexError {
    failed(
        op,
        format!(
            "sign change without a zero (a pole or a jump) at x = {x:?}: |f| does not fall \
             towards the point, f = {f_one:.3e} and {f_other:.3e} on its two sides"
        ),
    )
}

/// Is a point with the value `v` a zero of the f64 function?  (That function
/// is what the caller gave: no value stands behind it.)
fn vanishes(v: f64) -> bool {
    v == 0.0
}

/// Validate a root bracket.  `Ok(Some(x))` when an endpoint is an exact
/// zero, `Ok(None)` for a proper sign change.
fn check_bracket(
    op: &'static str,
    a: f64,
    b: f64,
    fa: f64,
    fb: f64,
) -> Result<Option<f64>, SymplexError> {
    if !fa.is_finite() || !fb.is_finite() {
        return Err(invalid(
            op,
            format!(
                "function is not finite at the bracket endpoints: f({a}) = {fa}, f({b}) = {fb}"
            ),
        ));
    }
    // Float evidence: an endpoint that is a root of the f64 function exactly.
    if fa == 0.0 {
        return Ok(Some(a));
    }
    if fb == 0.0 {
        return Ok(Some(b));
    }
    if (fa > 0.0) == (fb > 0.0) {
        return Err(invalid(
            op,
            format!("f(a) and f(b) must have opposite signs: f({a}) = {fa}, f({b}) = {fb}"),
        ));
    }
    Ok(None)
}

/// Find a root of `f` in the bracket `[a, b]` by the Brent–Dekker method.
///
/// Each step chooses between inverse quadratic interpolation, the secant
/// step and bisection, so convergence is superlinear on smooth functions
/// while never being slower than bisection.  The bracket must satisfy
/// `f(a)·f(b) < 0`; an exact zero at an endpoint is returned immediately.
/// The result is within `xtol + rtol·|x|` of a sign change of `f` (or one
/// of two adjacent floats enclosing it, when the tolerance is finer than
/// the float spacing, e.g. `xtol = rtol = 0`) at which `|f|` falls to a
/// zero.  A sign change where `|f|` grows is a pole and one where it stays
/// is a jump; neither is a root, and both are an error.  This last check
/// costs nothing when `|f|` has dropped to `2⁻²⁶` of its size at `a` and
/// `b`, as it has at a simple root with the default tolerances, and
/// otherwise four or five evaluations at a simple root and about fifteen at
/// a cube root (up to 86 before an error).  An `f` whose rounding makes it a
/// staircase with steps wider than `2⁻¹²·|x|` counts as a step function.  To
/// find where a step function switches, use [`partition_point_by`] on a grid.
///
/// When the remaining iterations would only just suffice for bisection —
/// a multiple root such as `(x − r)³`, on which interpolation creeps —
/// the method bisects, so such brackets still converge within
/// [`RootOpts::max_iter`]; when not even that can reach the tolerance (as
/// for `xtol = rtol = 0`) it splits the representable floats of the
/// bracket in half instead of its width, which ends at two adjacent floats
/// within 64 steps.
///
/// # Errors
///
/// * [`SymplexError::InvalidArgument`] if an endpoint or the function value
///   there is not finite, if `f(a)` and `f(b)` have the same sign, or if the
///   tolerances are negative.
/// * [`SymplexError::ComputationFailed`] if `f` returns a non-finite value
///   inside the bracket, if the sign change is a pole or a jump (`|f|` does
///   not fall towards it: `tan x` on `[1, 2]`), or if the tolerance is not
///   met within [`RootOpts::max_iter`] iterations.
///
/// # Examples
///
/// ```
/// use symplex::optimize::{brent_root, RootOpts};
///
/// let root = brent_root(|x| x.cos() - x, 0.0, 1.0, &RootOpts::default()).unwrap();
/// assert!((root.cos() - root).abs() < 1e-12);
///
/// // No sign change → error, not a bogus answer.
/// assert!(brent_root(|x| x * x + 1.0, -1.0, 1.0, &RootOpts::default()).is_err());
///
/// // tan changes sign at its pole π/2, which is not a root.
/// assert!(brent_root(f64::tan, 1.0, 2.0, &RootOpts::default()).is_err());
/// ```
pub fn brent_root(
    f: impl Fn(f64) -> f64,
    a: f64,
    b: f64,
    opts: &RootOpts,
) -> Result<f64, SymplexError> {
    budget::numeric("brent_root", || {
        let f = |x: f64| budget::of_user(|| f(x));
        brent_sign_change(f, a, b, opts)?.confirm("brent_root", f)
    })
}

/// The steps of [`brent_root`], each counted for the caller's budget, for a
/// place where `f` changes sign: a jump is an answer here (the quantile of
/// a law with an atom).
pub(crate) fn brent_root_steps(
    f: impl Fn(f64) -> f64,
    a: f64,
    b: f64,
    opts: &RootOpts,
) -> Result<f64, SymplexError> {
    Ok(brent_sign_change(f, a, b, opts)?.x)
}

fn brent_sign_change(
    f: impl Fn(f64) -> f64,
    a: f64,
    b: f64,
    opts: &RootOpts,
) -> Result<SignChange, SymplexError> {
    const OP: &str = "brent_root";
    check_root_opts(OP, opts)?;
    check_endpoints(OP, a, b)?;
    let start = (a, b);
    let mut falls = Falls::new();
    let (mut a, mut b) = (a, b);
    let (mut fa, mut fb) = (f(a), f(b));
    if let Some(root) = check_bracket(OP, a, b, fa, fb)? {
        return Ok(SignChange::exact(root));
    }
    let f_ends = fa.abs().max(fb.abs());
    // Invariant: `b` is the best iterate, `c` brackets the root with `b`,
    // `a` is the previous iterate; `d` is the last step, `e` the one before.
    let mut c = a;
    let mut fc = fa;
    let mut d = b - a;
    let mut e = d;
    // `max_iter` steps, each followed by the convergence test.
    for iteration in 0..=opts.max_iter {
        budget::check_call(1, OP)?;
        if (fb > 0.0) == (fc > 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol1 = 0.5 * (opts.xtol + opts.rtol * b.abs());
        let xm = {
            let h = 0.5 * (c - b);
            if h.is_finite() { h } else { 0.5 * c - 0.5 * b }
        };
        // Float evidence: Brent's convergence test (an exact f64 root ends it too).
        if xm.abs() <= tol1 || fb == 0.0 || adjacent_floats(b, c) {
            if fb.abs() > f_ends {
                return Err(singular_sign_change(OP, b, fb, f_ends));
            }
            return Ok(SignChange {
                x: b,
                ends: [(b, fb), (c, fc)],
                start,
                f_start: f_ends,
                fell: falls.both(),
            });
        }
        if iteration == opts.max_iter {
            break;
        }
        // Bisect when bisection alone would need about every remaining
        // iteration (interpolation creeps on multiple roots); split the
        // floats rather than the width when halving the width cannot
        // finish in time.
        let remaining = opts.max_iter - iteration;
        let width = 2.0 * xm.abs();
        let tol_far = opts.xtol + opts.rtol * b.abs().max(c.abs());
        let tol_near = opts.xtol + opts.rtol * b.abs().min(c.abs());
        // The next iterate when it is the float midpoint (set directly:
        // `b + (m − b)` loses `m` when `|m| ≪ |b|`).
        let mut float_step = None;
        if !halvings_suffice(width, tol_far, remaining.saturating_sub(2)) {
            if halvings_suffice(width, tol_near, remaining - 1) {
                d = xm;
            } else {
                let m = float_midpoint(b, c);
                float_step = Some(m);
                d = m - b;
            }
            e = d;
        } else if e.abs() >= tol1 && fa.abs() > fb.abs() {
            // Try interpolation: secant if only two points, else inverse
            // quadratic through (a, fa), (b, fb), (c, fc).
            let s = fb / fa;
            let (mut p, mut q) = if a == c {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0)),
                    (q - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            if p > 0.0 {
                q = -q;
            }
            p = p.abs();
            let min1 = 3.0 * xm * q - (tol1 * q).abs();
            let min2 = (e * q).abs();
            if 2.0 * p < min1.min(min2) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        let step = if d.abs() > tol1 { d } else { tol1.copysign(xm) };
        b = if let Some(m) = float_step {
            m
        } else if b + step == b {
            // A step below the float spacing (a tolerance finer than the
            // spacing at `b`): move to the neighbouring float towards `c`.
            let k = float_position(b);
            float_at_position(if c > b { k + 1 } else { k - 1 })
        } else {
            b + step
        };
        fb = f(b);
        if !fb.is_finite() {
            return Err(failed(OP, format!("f({b}) = {fb} is not finite")));
        }
        falls.moved(if (fb > 0.0) == (fa > 0.0) { fa } else { fc }, fb);
    }
    Err(failed(
        OP,
        format!(
            "did not converge within {} iterations; bracket [{}, {}] has width {:.3e}",
            opts.max_iter,
            b.min(c),
            b.max(c),
            (c - b).abs()
        ),
    ))
}

/// Find a root of `f` in the bracket `[a, b]` by bisection.
///
/// Linear convergence (one bit per iteration), but bullet-proof: only the
/// sign of `f` is used.  The same bracket rules, result guarantees and
/// error conditions as [`brent_root`] apply.  Each step halves the width,
/// unless halving cannot reach the tolerance within the remaining
/// iterations even at the larger end of the bracket (always the case for
/// `xtol = rtol = 0`): then it halves the *set of floats* in the bracket,
/// which ends at two adjacent floats within 64 steps.  Halving `[0, 2]`
/// down to the default tolerance takes 40 steps; a bracket spanning many
/// orders of magnitude around a small root (`[−10³⁰⁰, 10³⁰⁰]` for a
/// root at 3 takes ~1000 halvings) needs a larger [`RootOpts::max_iter`]
/// or [`brent_root`].
///
/// # Examples
///
/// ```
/// use symplex::optimize::{bisect, RootOpts};
///
/// let r = bisect(|x| x * x - 2.0, 0.0, 2.0, &RootOpts::default()).unwrap();
/// assert!((r - 2f64.sqrt()).abs() < 1e-11);
///
/// // The closest pair of floats around √2 (no tolerance).
/// let exact = RootOpts { xtol: 0.0, rtol: 0.0, ..RootOpts::default() };
/// let r = bisect(|x| x * x - 2.0, 0.0, 2.0, &exact).unwrap();
/// assert!((r - 2f64.sqrt()).abs() <= f64::EPSILON); // within one ulp
/// ```
pub fn bisect(
    f: impl Fn(f64) -> f64,
    a: f64,
    b: f64,
    opts: &RootOpts,
) -> Result<f64, SymplexError> {
    budget::numeric("bisect", || {
        let f = |x: f64| budget::of_user(|| f(x));
        bisect_sign_change(f, a, b, opts)?.confirm("bisect", f)
    })
}

/// The steps of [`bisect`], each counted for the caller's budget, for a
/// place where `f` changes sign (see [`brent_root_steps`]).
pub(crate) fn bisect_steps(
    f: impl Fn(f64) -> f64,
    a: f64,
    b: f64,
    opts: &RootOpts,
) -> Result<f64, SymplexError> {
    Ok(bisect_sign_change(f, a, b, opts)?.x)
}

fn bisect_sign_change(
    f: impl Fn(f64) -> f64,
    a: f64,
    b: f64,
    opts: &RootOpts,
) -> Result<SignChange, SymplexError> {
    const OP: &str = "bisect";
    check_root_opts(OP, opts)?;
    check_endpoints(OP, a, b)?;
    let (fa, fb) = (f(a), f(b));
    if let Some(root) = check_bracket(OP, a, b, fa, fb)? {
        return Ok(SignChange::exact(root));
    }
    let f_ends = fa.abs().max(fb.abs());
    let (mut lo, mut hi, mut flo, mut fhi) = (a, b, fa, fb);
    // Halve the width while that can still reach the tolerance, else split
    // the floats of the bracket.  Until the first float split the test is
    // the necessary condition for halving to succeed (so a bracket that
    // halving can resolve is halved throughout); after it, halving must
    // succeed with a step to spare even at the smaller end's tolerance.
    let mut splitting_floats = false;
    let mut falls = Falls::new();
    for iteration in 0..opts.max_iter {
        budget::check_call(1, OP)?;
        let remaining = opts.max_iter - iteration;
        let width = (hi - lo).abs();
        let halve = if splitting_floats {
            let tol_near = opts.xtol + opts.rtol * lo.abs().min(hi.abs());
            halvings_suffice(width, tol_near, remaining - 1)
        } else {
            // (slack for the rounding of the computed midpoints)
            let tol_far = (opts.xtol + opts.rtol * lo.abs().max(hi.abs())) * (1.0 + 1e-6);
            halvings_suffice(width, tol_far, remaining)
        };
        let mid = if halve {
            arithmetic_midpoint(lo, hi)
        } else {
            splitting_floats = true;
            float_midpoint(lo, hi)
        };
        let fm = f(mid);
        if !fm.is_finite() {
            return Err(failed(OP, format!("f({mid}) = {fm} is not finite")));
        }
        // Float evidence: bisection on the f64 signs (a midpoint root, the halving
        // side, the tolerance of the caller's `RootOpts`).
        if vanishes(fm) {
            return Ok(SignChange::exact(mid));
        }
        if (fm > 0.0) == (flo > 0.0) {
            falls.moved(flo, fm);
            lo = mid;
            flo = fm;
        } else {
            falls.moved(fhi, fm);
            hi = mid;
            fhi = fm;
        }
        let mid = arithmetic_midpoint(lo, hi);
        let within_tol = (hi - lo).abs() <= opts.xtol + opts.rtol * mid.abs();
        if within_tol || adjacent_floats(lo, hi) {
            if flo.abs().min(fhi.abs()) > f_ends {
                return Err(singular_sign_change(
                    OP,
                    mid,
                    flo.abs().min(fhi.abs()),
                    f_ends,
                ));
            }
            let x = if within_tol {
                mid
            } else if flo.abs() <= fhi.abs() {
                lo
            } else {
                hi
            };
            return Ok(SignChange {
                x,
                ends: [(lo, flo), (hi, fhi)],
                start: (a, b),
                f_start: f_ends,
                fell: falls.both(),
            });
        }
    }
    Err(failed(
        OP,
        format!(
            "did not converge within {} iterations; bracket [{}, {}] has width {:.3e}",
            opts.max_iter,
            lo.min(hi),
            lo.max(hi),
            (hi - lo).abs()
        ),
    ))
}

/// Newton's method for a root of `f` starting from `x0`, using the
/// derivative `df`.
///
/// Stops when the Newton step is smaller than `xtol + rtol·|x|` or `f(x)`
/// is exactly zero.  Divergence is detected and reported instead of
/// looping: a non-finite iterate or function value, a vanishing (or
/// non-finite) derivative, and exhaustion of the iteration budget all
/// yield [`SymplexError::ComputationFailed`].
///
/// # Errors
///
/// * [`SymplexError::InvalidArgument`] if `x0` is not finite or the
///   tolerances are negative.
/// * [`SymplexError::ComputationFailed`] on divergence or non-convergence.
///
/// # Examples
///
/// ```
/// use symplex::optimize::{newton_root, RootOpts};
///
/// let r = newton_root(|x| x * x * x - 2.0, |x| 3.0 * x * x, 1.0, &RootOpts::default()).unwrap();
/// assert!((r - 2f64.cbrt()).abs() < 1e-12);
///
/// // atan(x) from x₀ = 2 diverges: the iterates blow up and the call fails cleanly.
/// let d = newton_root(f64::atan, |x| 1.0 / (1.0 + x * x), 2.0, &RootOpts::default());
/// assert!(d.is_err());
/// ```
pub fn newton_root(
    f: impl Fn(f64) -> f64,
    df: impl Fn(f64) -> f64,
    x0: f64,
    opts: &RootOpts,
) -> Result<f64, SymplexError> {
    budget::numeric("newton_root", || {
        newton_root_steps(
            |x| budget::of_user(|| f(x)),
            |x| budget::of_user(|| df(x)),
            x0,
            opts,
        )
    })
}

/// The steps of [`newton_root`], each counted for the caller's budget.
fn newton_root_steps(
    f: impl Fn(f64) -> f64,
    df: impl Fn(f64) -> f64,
    x0: f64,
    opts: &RootOpts,
) -> Result<f64, SymplexError> {
    const OP: &str = "newton_root";
    check_root_opts(OP, opts)?;
    if !x0.is_finite() {
        return Err(invalid(
            OP,
            format!("initial guess must be finite, got {x0}"),
        ));
    }
    let mut x = x0;
    for _ in 0..opts.max_iter {
        budget::check_call(2, OP)?;
        let fx = f(x);
        if !fx.is_finite() {
            return Err(failed(
                OP,
                format!("f({x:e}) = {fx:e} is not finite; the iteration diverged"),
            ));
        }
        // Float evidence: Newton's iterate is an exact f64 root; a zero slope stops it.
        if fx == 0.0 {
            return Ok(x);
        }
        let dfx = df(x);
        if !dfx.is_finite() || dfx == 0.0 {
            return Err(failed(
                OP,
                format!("derivative f'({x:e}) = {dfx:e} vanishes or is not finite"),
            ));
        }
        let step = fx / dfx;
        let x_new = x - step;
        if !x_new.is_finite() {
            return Err(failed(
                OP,
                format!("iterate became non-finite after the step {step:e} from x = {x:e}"),
            ));
        }
        if step.abs() <= opts.xtol + opts.rtol * x_new.abs() {
            return Ok(x_new);
        }
        x = x_new;
    }
    Err(failed(
        OP,
        format!(
            "did not converge within {} iterations; last iterate x = {x}, |f(x)| = {:.3e}",
            opts.max_iter,
            f(x).abs()
        ),
    ))
}

// ═══════════════════════════════════════════════════════════════════════════
// Bracketing and integer search
// ═══════════════════════════════════════════════════════════════════════════

/// Grow the interval `[a, b]` outward until `f` changes sign across it,
/// staying within `bounds`.
///
/// `f(a)` and `f(b)` are evaluated first; if they already differ in sign
/// (or one is exactly zero) the interval is returned as it is.  Otherwise
/// the end where `|f|` is smaller — for a monotone `f`, the side the root
/// lies on — is moved away from the other end by the current width, so
/// the width doubles at each step (both ends move when `|f(a)| = |f(b)|`).
/// An end never passes its side of `bounds`; once it rests there the other
/// end grows instead, and when both are pinned there is no sign change
/// within `bounds`.  At most `max_doublings` growth steps are taken.
///
/// The result is a closed [`Interval`] ready for [`brent_root`] or
/// [`bisect`].  A reversed `[a, b]` is accepted and ordered.
///
/// # Errors
///
/// * [`SymplexError::InvalidArgument`] if an endpoint is not finite,
///   `a == b`, `[a, b]` is not inside `bounds`, or `f` is not finite at `a`
///   or `b`.
/// * [`SymplexError::ComputationFailed`] if `f` is not finite at a grown
///   endpoint, or no sign change is found within `bounds` or within
///   `max_doublings` steps.
///
/// # Examples
///
/// ```
/// use symplex::optimize::{brent_root, grow_bracket, RootOpts};
/// use symplex::Bounds;
///
/// // √500 lies well past the initial [0, 1]; with 0 as a bound only the
/// // upper end grows: 1, 2, 4, 8, 16, 32.
/// let f = |x: f64| x * x - 500.0;
/// let iv = grow_bracket(f, 0.0, 1.0, Bounds::at_least(0.0), 20)?;
/// assert_eq!((iv.lower, iv.upper), (0.0, 32.0));
/// let r = brent_root(f, iv.lower, iv.upper, &RootOpts::default())?;
/// assert!((r - 500f64.sqrt()).abs() < 1e-10);
///
/// // No sign change inside the bounds: an error, not a bogus bracket.
/// assert!(grow_bracket(|x| x * x + 1.0, 0.0, 1.0, Bounds::closed(0.0, 8.0), 10).is_err());
/// # Ok::<(), symplex::prelude::SymplexError>(())
/// ```
pub fn grow_bracket(
    f: impl Fn(f64) -> f64,
    a: f64,
    b: f64,
    bounds: Bounds<f64>,
    max_doublings: usize,
) -> Result<Interval<f64>, SymplexError> {
    budget::numeric("grow_bracket", || {
        grow_bracket_steps(|x| budget::of_user(|| f(x)), a, b, bounds, max_doublings)
    })
}

/// The steps of [`grow_bracket`], each counted for the caller's budget.
pub(crate) fn grow_bracket_steps(
    f: impl Fn(f64) -> f64,
    a: f64,
    b: f64,
    bounds: Bounds<f64>,
    max_doublings: usize,
) -> Result<Interval<f64>, SymplexError> {
    const OP: &str = "grow_bracket";
    let (mut a, mut b) = check_interval(OP, a, b)?;
    if !bounds.contains(&a) || !bounds.contains(&b) {
        return Err(invalid(
            OP,
            format!("the initial interval [{a}, {b}] must lie within the bounds {bounds}"),
        ));
    }
    let (mut fa, mut fb) = (f(a), f(b));
    if !fa.is_finite() || !fb.is_finite() {
        return Err(invalid(
            OP,
            format!(
                "function is not finite at the initial endpoints: f({a}) = {fa}, f({b}) = {fb}"
            ),
        ));
    }
    // Float evidence: a sign change (or an exact root) of the f64 function.
    let bracketed = |fa: f64, fb: f64| fa == 0.0 || fb == 0.0 || (fa > 0.0) != (fb > 0.0);
    for _ in 0..max_doublings {
        budget::check_call(1, OP)?;
        if bracketed(fa, fb) {
            return Ok(Interval::closed(a, b));
        }
        let width = b - a;
        let lower_free = bounds.lower.is_none_or(|lo| a > lo);
        let upper_free = bounds.upper.is_none_or(|hi| b < hi);
        let prefer_lower = fa.abs() <= fb.abs();
        let prefer_upper = fb.abs() <= fa.abs();
        let grow_lower = lower_free && (prefer_lower || !upper_free);
        let grow_upper = upper_free && (prefer_upper || !lower_free);
        if !grow_lower && !grow_upper {
            return Err(failed(
                OP,
                format!("no sign change within the bounds {bounds}: f({a}) = {fa}, f({b}) = {fb}"),
            ));
        }
        if grow_lower {
            a = match bounds.lower {
                Some(lo) => (a - width).max(lo),
                None => a - width,
            };
            fa = eval_finite(OP, &f, a)?;
        }
        if grow_upper {
            b = match bounds.upper {
                Some(hi) => (b + width).min(hi),
                None => b + width,
            };
            fb = eval_finite(OP, &f, b)?;
        }
        if !a.is_finite() || !b.is_finite() {
            return Err(failed(
                OP,
                format!("the bracket [{a}, {b}] grew beyond the finite range"),
            ));
        }
    }
    if bracketed(fa, fb) {
        return Ok(Interval::closed(a, b));
    }
    Err(failed(
        OP,
        format!("no sign change within {max_doublings} doublings: f({a}) = {fa}, f({b}) = {fb}"),
    ))
}

/// The first `n` in `lo..hi` with `pred(n)`, for a `pred` that is `false`
/// up to some point and `true` from there on; `hi` when there is none.
///
/// The search gallops from `lo` (`lo`, `lo + 1`, `lo + 2`, `lo + 4`, …)
/// until `pred` holds or `hi` is passed, then bisects the last step, so
/// the cost is `O(log(n − lo))` evaluations however large the cap `hi` is
/// — the pattern behind "the smallest sample size with power ≥ 0.8".  For a
/// slice, this is [`slice::partition_point`] with `lo` and `hi` as the
/// index range.
///
/// # Examples
///
/// ```
/// use symplex::optimize::partition_point_by;
///
/// // Smallest n with n² ≥ 1000.
/// assert_eq!(partition_point_by(1, usize::MAX / 2, |n| n * n >= 1000), 32);
/// // Nothing qualifies below the cap: the cap itself is returned.
/// assert_eq!(partition_point_by(0, 100, |n| n >= 500), 100);
/// assert_eq!(partition_point_by(7, 7, |_| true), 7);
/// ```
pub fn partition_point_by(lo: usize, hi: usize, mut pred: impl FnMut(usize) -> bool) -> usize {
    if lo >= hi {
        return hi;
    }
    // Gallop: `l` is the first untested index, `r` an index where `pred`
    // holds (or `hi`).
    let (mut l, mut r) = (lo, hi);
    let mut step = 1usize;
    let mut probe = lo;
    while probe < hi {
        if pred(probe) {
            r = probe;
            break;
        }
        l = probe + 1;
        probe = lo.saturating_add(step);
        step = step.saturating_mul(2);
    }
    // Bisect `l..r`: `pred` is false below `l` and true at `r`.
    while l < r {
        let mid = l + (r - l) / 2;
        if pred(mid) {
            r = mid;
        } else {
            l = mid + 1;
        }
    }
    r
}

// ═══════════════════════════════════════════════════════════════════════════
// Minimisation
// ═══════════════════════════════════════════════════════════════════════════

/// Options for [`nelder_mead`], [`minimize_scalar`] and [`golden_section`].
///
/// ```
/// use symplex::optimize::MinimizeOpts;
///
/// let opts = MinimizeOpts::default();
/// assert_eq!(opts.xtol, 1e-8);
/// assert_eq!(opts.ftol, 1e-12);
/// assert_eq!(opts.max_iter, 0);       // automatic: 600·n
/// assert_eq!(opts.initial_step, 0.0); // automatic: 5 % of |x₀ᵢ|, or 0.00025
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct MinimizeOpts {
    /// Absolute tolerance on the location of the minimum (default `1e-8`).
    ///
    /// Nelder–Mead stops when every simplex vertex is within `xtol` of the
    /// best one (in the max norm) *and* the `ftol` criterion holds.  The
    /// bracketed scalar minimisers stop when the bracket has shrunk to
    /// `xtol + √ε·|x|`; asking for more than `√ε·|x|` is pointless because
    /// the objective is flat to rounding on that scale.
    pub xtol: f64,
    /// Absolute tolerance on the objective value (default `1e-12`).
    ///
    /// Nelder–Mead requires every vertex value to be within `ftol` of the
    /// best one.  Not used by the bracketed scalar minimisers.
    pub ftol: f64,
    /// Maximum number of iterations.  `0` (the default) selects `600·n` for
    /// [`nelder_mead`], where `n` is the number of variables, and `200` for
    /// the scalar minimisers.  The final check of [`nelder_mead`] counts:
    /// it takes about half to once the iterations of the search before it.
    ///
    /// Reaching the budget is not an error for [`nelder_mead`] — the result
    /// carries [`MinimizeResult::converged`]` == false` — but it is for the
    /// scalar minimisers, which have no way to report partial success.
    pub max_iter: usize,
    /// Nelder–Mead initial simplex edge length.  `0.0` (the default) uses
    /// the SciPy convention: vertex `i` perturbs coordinate `i` of `x0` by
    /// 5 % of its value, or by `0.00025` when that coordinate is zero.  A
    /// positive value is used as an absolute perturbation for every
    /// coordinate.  Ignored by the scalar minimisers.
    pub initial_step: f64,
}

impl Default for MinimizeOpts {
    fn default() -> Self {
        Self {
            xtol: 1e-8,
            ftol: 1e-12,
            max_iter: 0,
            initial_step: 0.0,
        }
    }
}

impl MinimizeOpts {
    fn effective_max_iter(&self, per_variable: usize, n: usize) -> usize {
        if self.max_iter == 0 {
            per_variable.saturating_mul(n)
        } else {
            self.max_iter
        }
    }
}

fn check_minimize_opts(op: &'static str, opts: &MinimizeOpts) -> Result<(), SymplexError> {
    let bad = |t: f64| t < 0.0 || !t.is_finite();
    if bad(opts.xtol) || bad(opts.ftol) || bad(opts.initial_step) {
        return Err(invalid(
            op,
            format!(
                "xtol, ftol and initial_step must be finite and non-negative, got {}, {}, {}",
                opts.xtol, opts.ftol, opts.initial_step
            ),
        ));
    }
    Ok(())
}

/// Outcome of a multivariate minimisation ([`nelder_mead`],
/// [`differential_evolution`] and the `Ex` wrappers).
#[derive(Clone, Debug, PartialEq)]
pub struct MinimizeResult {
    /// Location of the best point found.
    pub x: Vec<f64>,
    /// Objective value at [`x`](Self::x).
    pub fun: f64,
    /// Iterations performed: Nelder–Mead steps, or generations for
    /// differential evolution.
    pub iterations: usize,
    /// Total number of objective evaluations (including any polishing).
    pub evaluations: usize,
    /// `true` if the stopping criterion was met before the iteration budget
    /// ran out; for [`nelder_mead`] also that a second search from `x` found
    /// nothing lower.  When `false`, `x` is still the best point seen.
    pub converged: bool,
}

/// Minimise `f` by the Nelder–Mead downhill-simplex method starting from `x0`.
///
/// Uses the standard reflect / expand / contract / shrink steps.  For `n ≤ 2`
/// the classic coefficients `(1, 2, ½, ½)` are used; for `n > 2` the
/// dimension-adaptive coefficients `(1, 1 + 2/n, ¾ − 1/(2n), 1 − 1/n)`
/// are used, which markedly improve behaviour in higher dimensions.  The
/// search stops when all vertices are within [`MinimizeOpts::xtol`] of
/// the best vertex and all objective values within [`MinimizeOpts::ftol`]
/// of the best value.  `NaN` objective values are treated as `+∞`, so the
/// simplex simply moves away from regions where `f` is undefined.
///
/// A simplex can collapse at a point that is no minimum, mostly on
/// objectives with kinks (sums of absolute values, a maximum).  So the
/// search starts once more from its answer with a simplex of fresh size:
/// [`MinimizeResult::converged`] says that this second search found nothing
/// lower (by more than `ftol` and the rounding of `f`).  When it does find a
/// lower point, that point is checked in the same way.  On a smooth
/// objective the check adds a half to four fifths to the evaluations.
///
/// Exhausting [`MinimizeOpts::max_iter`] is **not** an error: the best
/// vertex is returned with [`MinimizeResult::converged`]` == false`.
///
/// # Errors
///
/// * [`SymplexError::InvalidArgument`] if `x0` is empty or contains a
///   non-finite entry, if `f(x0)` is not finite, or if the options are
///   negative.
/// * [`SymplexError::ComputationFailed`] if `f` returns `−∞` (the objective
///   is unbounded below).
///
/// # Examples
///
/// ```
/// use symplex::optimize::{nelder_mead, MinimizeOpts};
///
/// // Rosenbrock's banana function; minimum f = 0 at (1, 1).
/// let rosen = |p: &[f64]| (1.0 - p[0]).powi(2) + 100.0 * (p[1] - p[0] * p[0]).powi(2);
/// let opts = MinimizeOpts { max_iter: 2000, ..MinimizeOpts::default() };
/// let r = nelder_mead(rosen, &[-1.2, 1.0], &opts).unwrap();
/// assert!(r.converged);
/// assert!((r.x[0] - 1.0).abs() < 1e-4 && (r.x[1] - 1.0).abs() < 1e-4);
/// assert!(r.fun < 1e-8);
/// ```
pub fn nelder_mead(
    mut f: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    opts: &MinimizeOpts,
) -> Result<MinimizeResult, SymplexError> {
    budget::numeric("nelder_mead", || {
        let mut f = |x: &[f64]| budget::of_user(|| f(x));
        let max_iter = opts.effective_max_iter(600, x0.len());
        let mut best = simplex_search(&mut f, x0, None, opts, max_iter)?;
        while best.converged {
            let steps: Vec<f64> = best
                .x
                .iter()
                .zip(x0)
                .map(|(x, start)| fresh_step(*x, *start))
                .collect();
            let left = max_iter - best.iterations;
            let again = simplex_search(&mut f, &best.x, Some(&steps), opts, left)?;
            // Float evidence: "lower" beyond `ftol` and 64 units of the
            // rounding of `f`, which a sum of many terms can reach.
            let lower = again.fun < best.fun - opts.ftol - 64.0 * f64::EPSILON * best.fun.abs();
            let better = again.fun < best.fun;
            best = MinimizeResult {
                iterations: best.iterations + again.iterations,
                evaluations: best.evaluations + again.evaluations,
                converged: again.converged,
                x: if better { again.x } else { best.x },
                fun: if better { again.fun } else { best.fun },
            };
            if !lower {
                break;
            }
        }
        Ok(best)
    })
}

/// The edge of the second simplex of [`nelder_mead`] along one coordinate:
/// the size of SciPy's first simplex (5 % of the coordinate, `0.00025` at
/// 0) or a tenth of the way come from the start, whichever is largest, and
/// on the other side than the first simplex has it.
fn fresh_step(x: f64, start: f64) -> f64 {
    let size = (0.05 * x.abs()).max(0.1 * (x - start).abs()).max(0.000_25);
    if x > 0.0 { -size } else { size }
}

/// One search of [`nelder_mead`] without its final check, with the budget
/// `200·n` for an automatic `max_iter`: for a caller that checks the point
/// itself.
pub(crate) fn nelder_mead_once(
    mut f: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    opts: &MinimizeOpts,
) -> Result<MinimizeResult, SymplexError> {
    budget::numeric("nelder_mead", || {
        let mut f = |x: &[f64]| budget::of_user(|| f(x));
        simplex_search(
            &mut f,
            x0,
            None,
            opts,
            opts.effective_max_iter(200, x0.len()),
        )
    })
}

/// The steps of one search of [`nelder_mead`], each counted for the caller's
/// budget: from `x0` with the edges `steps`, or those of `opts`.
fn simplex_search(
    f: &mut impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    steps: Option<&[f64]>,
    opts: &MinimizeOpts,
    max_iter: usize,
) -> Result<MinimizeResult, SymplexError> {
    const OP: &str = "nelder_mead";
    let n = x0.len();
    if n == 0 {
        return Err(invalid(OP, "initial point must not be empty".into()));
    }
    if x0.iter().any(|v| !v.is_finite()) {
        return Err(invalid(
            OP,
            format!("initial point must be finite, got {x0:?}"),
        ));
    }
    check_minimize_opts(OP, opts)?;

    let mut evaluations = 0usize;
    let mut eval = |x: &[f64]| -> f64 {
        evaluations += 1;
        nan_to_inf(f(x))
    };

    let f0 = eval(x0);
    if !f0.is_finite() {
        return Err(invalid(
            OP,
            format!("f(x0) = {f0} is not finite at x0 = {x0:?}"),
        ));
    }

    // Initial simplex: x0 plus one perturbed vertex per coordinate.
    let mut vertices: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n + 1);
    vertices.push((x0.to_vec(), f0));
    for i in 0..n {
        let mut p = x0.to_vec();
        // Float evidence: the size of the initial simplex (scipy's rule).
        p[i] = if let Some(steps) = steps {
            p[i] + steps[i]
        } else if opts.initial_step > 0.0 {
            p[i] + opts.initial_step
        } else if p[i] != 0.0 {
            p[i] * 1.05
        } else {
            0.000_25
        };
        let fp = eval(&p);
        vertices.push((p, fp));
    }

    let nf = n as f64;
    let (rho, chi, psi, sigma) = if n > 2 {
        (1.0, 1.0 + 2.0 / nf, 0.75 - 0.5 / nf, 1.0 - 1.0 / nf)
    } else {
        (1.0, 2.0, 0.5, 0.5)
    };

    // `(1 + t)·xbar − t·xw`: the point on the line through the centroid and
    // the worst vertex, parameterised so that t = rho is the reflection.
    let along = |xbar: &[f64], xw: &[f64], t: f64| -> Vec<f64> {
        xbar.iter()
            .zip(xw)
            .map(|(c, w)| (1.0 + t) * c - t * w)
            .collect()
    };

    let mut iterations = 0usize;
    let mut converged = false;
    loop {
        budget::check_call(2, OP)?;
        vertices.sort_by(|a, b| a.1.total_cmp(&b.1));
        if vertices[0].1 == f64::NEG_INFINITY {
            return Err(failed(
                OP,
                format!(
                    "objective is unbounded below: f = -inf at {:?}",
                    vertices[0].0
                ),
            ));
        }
        if simplex_converged(&vertices, opts.xtol, opts.ftol) {
            converged = true;
            break;
        }
        if iterations >= max_iter {
            break;
        }
        iterations += 1;

        let mut xbar = vec![0.0; n];
        for (v, _) in &vertices[..n] {
            for (c, xi) in xbar.iter_mut().zip(v) {
                *c += xi;
            }
        }
        for c in &mut xbar {
            *c /= nf;
        }
        let xw = vertices[n].0.clone();
        let fw = vertices[n].1;
        let f_best = vertices[0].1;
        let f_second_worst = vertices[n - 1].1;

        let xr = along(&xbar, &xw, rho);
        let fr = eval(&xr);
        if fr < f_best {
            let xe = along(&xbar, &xw, rho * chi);
            let fe = eval(&xe);
            vertices[n] = if fe < fr { (xe, fe) } else { (xr, fr) };
        } else if fr < f_second_worst {
            vertices[n] = (xr, fr);
        } else {
            let mut shrink = false;
            if fr < fw {
                // Outside contraction.
                let xc = along(&xbar, &xw, psi * rho);
                let fc = eval(&xc);
                if fc <= fr {
                    vertices[n] = (xc, fc);
                } else {
                    shrink = true;
                }
            } else {
                // Inside contraction.
                let xcc = along(&xbar, &xw, -psi);
                let fcc = eval(&xcc);
                if fcc < fw {
                    vertices[n] = (xcc, fcc);
                } else {
                    shrink = true;
                }
            }
            if shrink {
                let best = vertices[0].0.clone();
                for (v, fv) in vertices.iter_mut().skip(1) {
                    for (xj, bj) in v.iter_mut().zip(&best) {
                        *xj = bj + sigma * (*xj - bj);
                    }
                    *fv = eval(v);
                }
            }
        }
    }

    let (x, fun) = vertices.swap_remove(0);
    Ok(MinimizeResult {
        x,
        fun,
        iterations,
        evaluations,
        converged,
    })
}

/// Nelder–Mead stopping test on a simplex sorted by objective value.
fn simplex_converged(vertices: &[(Vec<f64>, f64)], xtol: f64, ftol: f64) -> bool {
    let Some(((x0, f0), rest)) = vertices.split_first() else {
        return true;
    };
    let dx = rest
        .iter()
        .flat_map(|(x, _)| x.iter().zip(x0).map(|(a, b)| (a - b).abs()))
        .fold(0.0_f64, f64::max);
    let df = rest
        .iter()
        .map(|(_, fv)| (fv - f0).abs())
        .fold(0.0_f64, f64::max);
    dx <= xtol && df <= ftol
}

/// Evaluate `f(x)` for a scalar minimiser, rejecting non-finite values.
fn eval_finite(op: &'static str, f: &impl Fn(f64) -> f64, x: f64) -> Result<f64, SymplexError> {
    let v = f(x);
    if v.is_finite() {
        Ok(v)
    } else {
        Err(failed(op, format!("f({x}) = {v} is not finite")))
    }
}

/// Outcome of a bracketed scalar minimisation ([`minimize_scalar`],
/// [`golden_section`], [`Ex::minimize_scalar_numeric`]): the minimiser and
/// the objective value there.
///
/// ```
/// use symplex::optimize::{minimize_scalar, MinimizeOpts, ScalarMinimum};
///
/// let m: ScalarMinimum = minimize_scalar(|x| (x - 2.0).powi(2), 0.0, 5.0, &MinimizeOpts::default()).unwrap();
/// assert!((m.x - 2.0).abs() < 1e-6 && m.value < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarMinimum {
    /// Location of the minimum.
    pub x: f64,
    /// Objective value at [`x`](Self::x).
    pub value: f64,
}

/// Minimise a scalar function on `[a, b]` by Brent's method.
///
/// Combines golden-section steps with successive parabolic interpolation
/// (Brent's `localmin`), giving superlinear convergence on smooth functions
/// and golden-section behaviour otherwise.  Returns the minimiser and the
/// value there as a [`ScalarMinimum`].  On a bracket containing several
/// local minima the method converges to one of them; which one depends on
/// the bracket.  A reversed interval is accepted.
///
/// # Errors
///
/// * [`SymplexError::InvalidArgument`] if an endpoint is not finite, the
///   interval has zero width, or the options are negative.
/// * [`SymplexError::ComputationFailed`] if `f` returns a non-finite value
///   or the tolerance is not met within the iteration budget (default
///   `200`).
///
/// # Examples
///
/// ```
/// use symplex::optimize::{minimize_scalar, MinimizeOpts};
///
/// let m = minimize_scalar(|x| (x - 1.0).powi(2) + 3.0, -5.0, 5.0, &MinimizeOpts::default()).unwrap();
/// assert!((m.x - 1.0).abs() < 1e-6);
/// assert!((m.value - 3.0).abs() < 1e-12);
/// ```
pub fn minimize_scalar(
    f: impl Fn(f64) -> f64,
    a: f64,
    b: f64,
    opts: &MinimizeOpts,
) -> Result<ScalarMinimum, SymplexError> {
    budget::numeric("minimize_scalar", || {
        minimize_scalar_steps(|x| budget::of_user(|| f(x)), a, b, opts)
    })
}

/// The steps of [`minimize_scalar`], each counted for the caller's budget.
fn minimize_scalar_steps(
    f: impl Fn(f64) -> f64,
    a: f64,
    b: f64,
    opts: &MinimizeOpts,
) -> Result<ScalarMinimum, SymplexError> {
    const OP: &str = "minimize_scalar";
    let (mut a, mut b) = check_interval(OP, a, b)?;
    check_minimize_opts(OP, opts)?;
    let max_iter = opts.effective_max_iter(200, 1);
    let cgold = 0.5 * (3.0 - 5.0_f64.sqrt());
    let sqrt_eps = f64::EPSILON.sqrt();

    // x: best point; w: second best; v: previous w.
    let mut x = a + cgold * (b - a);
    let mut w = x;
    let mut v = x;
    let mut fx = eval_finite(OP, &f, x)?;
    let mut fw = fx;
    let mut fv = fx;
    let mut d = 0.0_f64; // last step
    let mut e = 0.0_f64; // step before last

    for _ in 0..max_iter {
        budget::check_call(1, OP)?;
        let xm = 0.5 * (a + b);
        let tol1 = sqrt_eps * x.abs() + opts.xtol / 3.0;
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            return Ok(ScalarMinimum { x, value: fx });
        }
        let golden = if e.abs() > tol1 {
            // Parabola through (x, fx), (v, fv), (w, fw).
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let e_prev = e;
            e = d;
            if p.abs() >= (0.5 * q * e_prev).abs() || p <= q * (a - x) || p >= q * (b - x) {
                true
            } else {
                d = p / q;
                let u = x + d;
                if u - a < tol2 || b - u < tol2 {
                    d = tol1.copysign(xm - x);
                }
                false
            }
        } else {
            true
        };
        if golden {
            e = if x >= xm { a - x } else { b - x };
            d = cgold * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else {
            x + tol1.copysign(d)
        };
        let fu = eval_finite(OP, &f, u)?;
        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    Err(failed(
        OP,
        format!("did not converge within {max_iter} iterations; bracket [{a}, {b}], best x = {x}"),
    ))
}

/// Minimise a scalar function on `[a, b]` by golden-section search.
///
/// Shrinks the bracket by the golden ratio each iteration using only
/// function comparisons; linear convergence, but immune to the parabolic
/// mis-steps of [`minimize_scalar`] on badly behaved functions.  Returns a
/// [`ScalarMinimum`].  Same argument rules and errors as
/// [`minimize_scalar`].
///
/// # Examples
///
/// ```
/// use symplex::optimize::{golden_section, MinimizeOpts};
///
/// // x·ln x has its minimum at x = 1/e.
/// let m = golden_section(|x| x * x.ln(), 0.1, 2.0, &MinimizeOpts::default()).unwrap();
/// assert!((m.x - (-1.0f64).exp()).abs() < 1e-6);
/// assert!((m.value + (-1.0f64).exp()).abs() < 1e-12);
/// ```
pub fn golden_section(
    f: impl Fn(f64) -> f64,
    a: f64,
    b: f64,
    opts: &MinimizeOpts,
) -> Result<ScalarMinimum, SymplexError> {
    budget::numeric("golden_section", || {
        golden_section_steps(|x| budget::of_user(|| f(x)), a, b, opts)
    })
}

/// The steps of [`golden_section`], each counted for the caller's budget.
fn golden_section_steps(
    f: impl Fn(f64) -> f64,
    a: f64,
    b: f64,
    opts: &MinimizeOpts,
) -> Result<ScalarMinimum, SymplexError> {
    const OP: &str = "golden_section";
    let (mut a, mut b) = check_interval(OP, a, b)?;
    check_minimize_opts(OP, opts)?;
    let max_iter = opts.effective_max_iter(200, 1);
    let inv_phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let sqrt_eps = f64::EPSILON.sqrt();

    let mut x1 = b - inv_phi * (b - a);
    let mut x2 = a + inv_phi * (b - a);
    let mut f1 = eval_finite(OP, &f, x1)?;
    let mut f2 = eval_finite(OP, &f, x2)?;
    for _ in 0..max_iter {
        budget::check_call(1, OP)?;
        let mid = 0.5 * (a + b);
        if (b - a).abs() <= opts.xtol + sqrt_eps * mid.abs() {
            return Ok(if f1 <= f2 {
                ScalarMinimum { x: x1, value: f1 }
            } else {
                ScalarMinimum { x: x2, value: f2 }
            });
        }
        if f1 < f2 {
            b = x2;
            x2 = x1;
            f2 = f1;
            x1 = b - inv_phi * (b - a);
            f1 = eval_finite(OP, &f, x1)?;
        } else {
            a = x1;
            x1 = x2;
            f1 = f2;
            x2 = a + inv_phi * (b - a);
            f2 = eval_finite(OP, &f, x2)?;
        }
    }
    Err(failed(
        OP,
        format!("did not converge within {max_iter} iterations; bracket [{a}, {b}]"),
    ))
}

// ═══════════════════════════════════════════════════════════════════════════
// Differential evolution
// ═══════════════════════════════════════════════════════════════════════════

/// Options for [`differential_evolution`].
///
/// ```
/// use symplex::optimize::DeOpts;
///
/// let opts = DeOpts::default();
/// assert_eq!(opts.population, 0); // automatic: max(15·n, 8)
/// assert_eq!(opts.max_generations, 300);
/// assert_eq!(opts.crossover, 0.7);
/// assert_eq!(opts.differential_weight, 0.8);
/// assert_eq!(opts.tol, 1e-8);
/// assert_eq!(opts.seed, 0);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct DeOpts {
    /// Population size.  `0` (the default) selects `max(15·n, 8)` for `n`
    /// variables.  Explicit values must be at least `4`.
    pub population: usize,
    /// Maximum number of generations (default `300`).
    pub max_generations: usize,
    /// Crossover probability `CR ∈ [0, 1]` (default `0.7`): the chance that
    /// each coordinate of a trial vector is taken from the mutant rather
    /// than the parent.  One coordinate is always taken from the mutant.
    pub crossover: f64,
    /// Differential weight `F > 0` (default `0.8`) scaling the difference
    /// vector in `x_{r1} + F·(x_{r2} − x_{r3})`.
    pub differential_weight: f64,
    /// Convergence tolerance (default `1e-8`).  The run stops once the
    /// standard deviation of the population's objective values is at most
    /// `tol·(1 + |mean|)`.
    pub tol: f64,
    /// Seed of the internal SplitMix64 generator (default `0`).  Identical
    /// seeds and inputs give bit-identical results.
    pub seed: u64,
}

impl Default for DeOpts {
    fn default() -> Self {
        Self {
            population: 0,
            max_generations: 300,
            crossover: 0.7,
            differential_weight: 0.8,
            tol: 1e-8,
            seed: 0,
        }
    }
}

/// Population-convergence test for differential evolution.
fn population_converged(energies: &[f64], tol: f64) -> bool {
    let n = energies.len() as f64;
    // Float evidence: an empty population (a count, exact).
    if n == 0.0 {
        return true;
    }
    let mean = energies.iter().sum::<f64>() / n;
    let var = energies
        .iter()
        .map(|e| (e - mean) * (e - mean))
        .sum::<f64>()
        / n;
    var.sqrt() <= tol * (1.0 + mean.abs())
}

/// Global minimisation of `f` over the box `bounds` by differential
/// evolution (strategy `DE/rand/1/bin`), followed by a Nelder–Mead polish
/// of the best member.
///
/// `bounds[j]` is the **closed** interval `[lo, hi]` of coordinate `j`
/// (build it with [`Interval::closed`] or `(lo..=hi).into()`); trial points
/// are clamped onto its endpoints, so an open or half-open kind would
/// misdescribe the search box and is rejected as [`SymplexError::InvalidArgument`].
///
/// The population is initialised by Latin-hypercube sampling; each
/// generation builds one trial vector per member from three other distinct
/// members (`x_{r1} + F·(x_{r2} − x_{r3})`, binomial crossover), clips it
/// to the box, and replaces the member when the trial is no worse.  Every
/// point at which `f` is evaluated — including during the polish — lies
/// inside `bounds`.  The run is deterministic for a given
/// [`DeOpts::seed`].
///
/// [`MinimizeResult::iterations`] is the number of generations,
/// [`MinimizeResult::evaluations`] counts all objective calls including the
/// polish, and [`MinimizeResult::converged`] reports whether the
/// population-spread criterion ([`DeOpts::tol`]) was met before
/// [`DeOpts::max_generations`] ran out.
///
/// # Errors
///
/// * [`SymplexError::InvalidArgument`] if `bounds` is empty, a bound is not
///   finite, reversed or not [`IntervalKind::Closed`], the population is
///   smaller than 4, `crossover` is outside `[0, 1]`, or
///   `differential_weight`/`tol` are not positive and finite.
/// * [`SymplexError::ComputationFailed`] if `f` has no finite value
///   anywhere the search looked.
///
/// # Examples
///
/// ```
/// use symplex::optimize::{differential_evolution, DeOpts};
/// use symplex::Interval;
///
/// // Rastrigin's function: many local minima, global minimum 0 at the origin.
/// let rastrigin = |p: &[f64]| {
///     10.0 * p.len() as f64
///         + p.iter()
///             .map(|x| x * x - 10.0 * (2.0 * std::f64::consts::PI * x).cos())
///             .sum::<f64>()
/// };
/// let bounds = [Interval::closed(-5.12, 5.12), Interval::closed(-5.12, 5.12)];
/// let r = differential_evolution(rastrigin, &bounds, &DeOpts::default()).unwrap();
/// assert!(r.fun < 1e-6, "f = {}", r.fun);
/// assert!(r.x.iter().all(|x| x.abs() < 1e-3));
/// ```
pub fn differential_evolution(
    mut f: impl FnMut(&[f64]) -> f64,
    bounds: &[Interval<f64>],
    opts: &DeOpts,
) -> Result<MinimizeResult, SymplexError> {
    budget::numeric("differential_evolution", || {
        differential_evolution_steps(|x: &[f64]| budget::of_user(|| f(x)), bounds, opts)
    })
}

/// The steps of [`differential_evolution`], each counted for the caller's budget.
fn differential_evolution_steps(
    mut f: impl FnMut(&[f64]) -> f64,
    bounds: &[Interval<f64>],
    opts: &DeOpts,
) -> Result<MinimizeResult, SymplexError> {
    const OP: &str = "differential_evolution";
    let n = bounds.len();
    if n == 0 {
        return Err(invalid(OP, "bounds must not be empty".into()));
    }
    for iv in bounds {
        if !iv.lower.is_finite() || !iv.upper.is_finite() || iv.lower > iv.upper {
            return Err(invalid(
                OP,
                format!("each bound must be a finite interval with lower <= upper, got {iv}"),
            ));
        }
        if iv.kind != IntervalKind::Closed {
            return Err(invalid(
                OP,
                format!("each bound must be a closed interval [lower, upper], got {iv}"),
            ));
        }
    }
    if !(0.0..=1.0).contains(&opts.crossover) {
        return Err(invalid(
            OP,
            format!("crossover must lie in [0, 1], got {}", opts.crossover),
        ));
    }
    if !opts.differential_weight.is_finite() || opts.differential_weight <= 0.0 {
        return Err(invalid(
            OP,
            format!(
                "differential_weight must be positive and finite, got {}",
                opts.differential_weight
            ),
        ));
    }
    if !opts.tol.is_finite() || opts.tol < 0.0 {
        return Err(invalid(
            OP,
            format!("tol must be finite and non-negative, got {}", opts.tol),
        ));
    }
    let np = if opts.population == 0 {
        (15 * n).max(8)
    } else {
        opts.population
    };
    if np < 4 {
        return Err(invalid(
            OP,
            format!("population must be at least 4, got {np}"),
        ));
    }

    let mut rng = SplitMix64::new(opts.seed);
    let mut evaluations = 0usize;
    let mut eval = |x: &[f64]| -> f64 {
        evaluations += 1;
        nan_to_inf(f(x))
    };

    // Latin-hypercube initialisation: every coordinate is stratified into
    // `np` equal slices, each used exactly once.
    let mut pop = vec![vec![0.0; n]; np];
    let mut perm: Vec<usize> = (0..np).collect();
    for (j, iv) in bounds.iter().enumerate() {
        rng.shuffle(&mut perm);
        for (member, &slice) in pop.iter_mut().zip(&perm) {
            let u = (slice as f64 + rng.next_f64()) / np as f64;
            member[j] = iv.lower + u * (iv.upper - iv.lower);
        }
    }
    let mut energies: Vec<f64> = pop.iter().map(|m| eval(m)).collect();
    let mut best = argmin(&energies);

    let mut generations = 0usize;
    let mut converged = false;
    let mut trial = vec![0.0; n];
    loop {
        if population_converged(&energies, opts.tol) {
            converged = true;
            break;
        }
        if generations >= opts.max_generations {
            break;
        }
        generations += 1;
        budget::check_call(np as u64, OP)?;
        for i in 0..np {
            let r1 = rng.below_excluding(np, &mut [i]);
            let r2 = rng.below_excluding(np, &mut [i, r1]);
            let r3 = rng.below_excluding(np, &mut [i, r1, r2]);
            let j_rand = rng.below(n);
            for (j, iv) in bounds.iter().enumerate() {
                let v = if j == j_rand || rng.next_f64() < opts.crossover {
                    pop[r1][j] + opts.differential_weight * (pop[r2][j] - pop[r3][j])
                } else {
                    pop[i][j]
                };
                // Bounds were validated finite with lower <= upper, so clamp cannot panic.
                trial[j] = v.clamp(iv.lower, iv.upper);
            }
            let ft = eval(&trial);
            if ft <= energies[i] {
                pop[i].copy_from_slice(&trial);
                energies[i] = ft;
                if ft < energies[best] {
                    best = i;
                }
            }
        }
    }
    let de_evaluations = evaluations;

    let f_best = energies[best];
    if !f_best.is_finite() {
        return Err(failed(
            OP,
            format!("objective has no finite value in the box after {generations} generations"),
        ));
    }

    // Local polish, evaluating only inside the box.
    let mut clipped = vec![0.0; n];
    let polish = nelder_mead_once(
        |x: &[f64]| {
            for ((c, &xi), iv) in clipped.iter_mut().zip(x).zip(bounds) {
                *c = xi.clamp(iv.lower, iv.upper);
            }
            f(&clipped)
        },
        &pop[best],
        &MinimizeOpts::default(),
    )
    .map_err(|e| failed(OP, format!("Nelder–Mead polish failed: {e}")))?;

    let (x, fun) = if polish.fun < f_best {
        let x = polish
            .x
            .iter()
            .zip(bounds)
            .map(|(&xi, iv)| xi.clamp(iv.lower, iv.upper))
            .collect();
        (x, polish.fun)
    } else {
        (pop.swap_remove(best), f_best)
    };
    Ok(MinimizeResult {
        x,
        fun,
        iterations: generations,
        evaluations: de_evaluations + polish.evaluations,
        converged,
    })
}

/// Index of the smallest value (`0` for an empty slice).
fn argmin(values: &[f64]) -> usize {
    values.iter().enumerate().fold(
        0usize,
        |best, (i, &v)| {
            if v < values[best] { i } else { best }
        },
    )
}

// ═══════════════════════════════════════════════════════════════════════════
// Least-squares fitting
// ═══════════════════════════════════════════════════════════════════════════

/// Least-squares polynomial fit of degree `degree` to the samples
/// `(xs[i], ys[i])`.
///
/// Returns the coefficients in **ascending** degree, `[c₀, c₁, …, c_d]`,
/// so that `ys[i] ≈ c₀ + c₁·xs[i] + … + c_d·xs[i]^d` (evaluate with
/// [`eval_poly`]).  The abscissae are first mapped onto `[−1, 1]`
/// (`t = (x − centre)/half-width`), where the Vandermonde matrix is well
/// conditioned; it is column-scaled and factored by Householder QR, which
/// is backward stable (the normal equations are never formed), and the
/// polynomial in `t` is expanded back into powers of `x` exactly over ℚ
/// before rounding each coefficient once.  So data far from the origin —
/// timestamps, `x ≈ 10⁷ ± 1` — fit as accurately as the monomial
/// coefficients can be represented.  With `degree + 1 == xs.len()` the fit
/// interpolates.
///
/// # Errors
///
/// [`SymplexError::InvalidArgument`] if the slices differ in length,
/// `degree >= xs.len()`, or any sample is not finite;
/// [`SymplexError::ComputationFailed`] if the Vandermonde matrix is
/// numerically rank deficient (fewer than `degree + 1` distinct
/// abscissae, or a degree too high for their spacing), or a coefficient
/// overflows `f64`.
///
/// # Examples
///
/// ```
/// use symplex::optimize::{eval_poly, poly_fit};
///
/// let xs: Vec<f64> = (0..6).map(f64::from).collect();
/// let ys: Vec<f64> = xs.iter().map(|x| 1.0 + 2.0 * x + 3.0 * x * x).collect();
/// let c = poly_fit(&xs, &ys, 2).unwrap();
/// assert!((c[0] - 1.0).abs() < 1e-9 && (c[1] - 2.0).abs() < 1e-9 && (c[2] - 3.0).abs() < 1e-9);
/// assert!((eval_poly(&c, 10.0) - 321.0).abs() < 1e-7);
///
/// // Not enough points for the requested degree.
/// assert!(poly_fit(&[0.0, 1.0], &[0.0, 1.0], 2).is_err());
/// ```
pub fn poly_fit(xs: &[f64], ys: &[f64], degree: usize) -> Result<Vec<f64>, SymplexError> {
    const OP: &str = "poly_fit";
    let m = xs.len();
    if m != ys.len() {
        return Err(invalid(
            OP,
            format!(
                "xs and ys must have the same length, got {m} and {}",
                ys.len()
            ),
        ));
    }
    if degree >= m {
        return Err(invalid(
            OP,
            format!(
                "degree {degree} needs at least {} points, got {m}",
                degree + 1
            ),
        ));
    }
    if xs.iter().chain(ys).any(|v| !v.is_finite()) {
        return Err(invalid(OP, "all samples must be finite".into()));
    }
    let ncols = degree + 1;
    let rank_deficient = || {
        failed(
            OP,
            format!(
                "Vandermonde matrix is numerically rank deficient: fewer than {ncols} distinct \
                 abscissae, or degree {degree} is too high for their spacing"
            ),
        )
    };
    // Map the abscissae onto [−1, 1]: t = (x − centre) / half.  In the
    // powers of x itself the columns of an offset sample (x ≈ 10⁷ ± 1)
    // are nearly parallel, and the fitted values lost up to half their
    // digits.
    let (x_min, x_max) = xs
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| {
            (lo.min(x), hi.max(x))
        });
    let width = x_max - x_min;
    let (centre, half) = if width.is_finite() {
        // A subnormal width may halve to zero; then scale by the width.
        let half = if 0.5 * width > 0.0 {
            0.5 * width
        } else {
            width
        };
        (x_min + 0.5 * width, half)
    } else {
        (0.5 * x_min + 0.5 * x_max, 0.5 * x_max - 0.5 * x_min)
    };
    // Float evidence: all f64 abscissae equal (the data themselves, exact).
    if half == 0.0 {
        // One distinct abscissa carries only a constant.
        if degree > 0 {
            return Err(rank_deficient());
        }
        return Ok(vec![ys.iter().sum::<f64>() / m as f64]);
    }
    let ts: Vec<f64> = xs.iter().map(|&x| (x - centre) / half).collect();
    let mut a: Vec<Vec<f64>> = ts
        .iter()
        .map(|&x| {
            let mut p = 1.0;
            (0..ncols)
                .map(|_| {
                    let v = p;
                    p *= x;
                    v
                })
                .collect()
        })
        .collect();
    // Equilibrate the columns: brings the condition number within a
    // modest factor of the best diagonal scaling.
    let mut scale = vec![1.0; ncols];
    for (j, s) in scale.iter_mut().enumerate() {
        let norm = a.iter().map(|row| row[j] * row[j]).sum::<f64>().sqrt();
        if norm > 0.0 && norm.is_finite() {
            *s = norm;
            for row in &mut a {
                row[j] /= norm;
            }
        }
    }
    let q = dense_f64::lstsq_householder(&dense_f64::flatten(&a), m, ncols, ys)
        .ok_or_else(rank_deficient)?;
    let q: Vec<f64> = q.iter().zip(&scale).map(|(c, s)| c / s).collect();
    // Expand q((x − centre)/half) in powers of x exactly, then round once:
    // c_j = Σ_{k ≥ j} q_k·C(k, j)·(−centre)^(k−j) / half^k.
    let exact = |v: f64| Ratio::<BigInt>::from_float(v).unwrap_or_else(Ratio::zero);
    let (neg_centre, inv_half) = (-exact(centre), exact(half).recip());
    let mut coeffs = vec![Ratio::<BigInt>::zero(); ncols];
    let mut inv_half_k = Ratio::<BigInt>::one();
    for (k, &qk) in q.iter().enumerate() {
        // q_k·(x − centre)^k / half^k, by the binomial theorem.
        let lead = exact(qk) * &inv_half_k;
        let mut binom = BigInt::one();
        let mut centre_pow = Ratio::<BigInt>::one();
        for j in (0..=k).rev() {
            coeffs[j] += &lead * Ratio::from_integer(binom.clone()) * &centre_pow;
            // C(k, j−1) = C(k, j)·j / (k − j + 1)
            binom = binom * BigInt::from(j) / BigInt::from(k - j + 1);
            centre_pow *= &neg_centre;
        }
        inv_half_k *= &inv_half;
    }
    let out: Vec<f64> = coeffs
        .iter()
        .map(|c| num_traits::ToPrimitive::to_f64(c).unwrap_or(f64::NAN))
        .collect();
    if out.iter().any(|c| !c.is_finite()) {
        return Err(failed(
            OP,
            format!("a coefficient of the fitted polynomial overflows f64: {out:?}"),
        ));
    }
    Ok(out)
}

/// Exact least-squares polynomial fit over ℚ.
///
/// Solves the normal equations `AᵀA·c = Aᵀy` for the Vandermonde matrix
/// `A` with exact rational Gaussian elimination, so the returned
/// coefficients (in **ascending** degree) are the exact least-squares
/// solution — for consistent data, the exact interpolating polynomial.
///
/// # Errors
///
/// [`SymplexError::InvalidArgument`] if `degree >= points.len()`;
/// [`SymplexError::ComputationFailed`] if the normal matrix is singular
/// (fewer than `degree + 1` distinct abscissae).
///
/// # Examples
///
/// ```
/// use num_bigint::BigInt;
/// use num_rational::Ratio;
/// use symplex::optimize::poly_fit_exact;
///
/// let q = |p: i64, d: i64| Ratio::new(BigInt::from(p), BigInt::from(d));
/// // y = x²/3 − x/2 + 1/7 sampled at x = 0, 1, 2, 3, 4 (five points, degree 2).
/// let pts = [
///     (q(0, 1), q(1, 7)),
///     (q(1, 1), q(-1, 42)),
///     (q(2, 1), q(10, 21)),
///     (q(3, 1), q(23, 14)),
///     (q(4, 1), q(73, 21)),
/// ];
/// let c = poly_fit_exact(&pts, 2).unwrap();
/// assert_eq!(c, vec![q(1, 7), q(-1, 2), q(1, 3)]);
/// ```
pub fn poly_fit_exact(
    points: &[(Ratio<BigInt>, Ratio<BigInt>)],
    degree: usize,
) -> Result<Vec<Ratio<BigInt>>, SymplexError> {
    const OP: &str = "poly_fit_exact";
    let m = points.len();
    if degree >= m {
        return Err(invalid(
            OP,
            format!(
                "degree {degree} needs at least {} points, got {m}",
                degree + 1
            ),
        ));
    }
    let ncols = degree + 1;
    // Power sums S_p = Σ xᵖ (p ≤ 2d) and moments T_j = Σ xʲ·y (j ≤ d).
    let mut power_sums = vec![Ratio::<BigInt>::zero(); 2 * degree + 1];
    let mut moments = vec![Ratio::<BigInt>::zero(); ncols];
    for (x, y) in points {
        let mut pow = Ratio::<BigInt>::one();
        for (p, s) in power_sums.iter_mut().enumerate() {
            *s += &pow;
            if let Some(t) = moments.get_mut(p) {
                *t += &pow * y;
            }
            if p + 1 < 2 * degree + 1 {
                pow *= x;
            }
        }
    }
    let normal: Vec<Vec<Ratio<BigInt>>> = (0..ncols)
        .map(|j| (0..ncols).map(|k| power_sums[j + k].clone()).collect())
        .collect();
    solve_exact(normal, moments).ok_or_else(|| {
        failed(
            OP,
            format!("normal equations are singular: fewer than {ncols} distinct abscissae"),
        )
    })
}

/// Exact Gaussian elimination for the square system `a·x = b` over ℚ.
/// `None` if the matrix is singular.
fn solve_exact(
    mut a: Vec<Vec<Ratio<BigInt>>>,
    mut b: Vec<Ratio<BigInt>>,
) -> Option<Vec<Ratio<BigInt>>> {
    let n = b.len();
    if a.len() != n || a.iter().any(|row| row.len() != n) {
        return None;
    }
    for col in 0..n {
        let pivot = (col..n).find(|&r| !a[r][col].is_zero())?;
        a.swap(col, pivot);
        b.swap(col, pivot);
        let pivot_row = a[col].clone();
        let pivot_b = b[col].clone();
        for r in (col + 1)..n {
            if a[r][col].is_zero() {
                continue;
            }
            let factor = &a[r][col] / &pivot_row[col];
            for (entry, p) in a[r].iter_mut().zip(&pivot_row).skip(col) {
                *entry -= &factor * p;
            }
            b[r] -= &factor * &pivot_b;
        }
    }
    let mut x = vec![Ratio::<BigInt>::zero(); n];
    for r in (0..n).rev() {
        let mut s = b[r].clone();
        for c in (r + 1)..n {
            s -= &a[r][c] * &x[c];
        }
        x[r] = s / &a[r][r];
    }
    Some(x)
}

/// The straight line `y = slope·x + intercept` fitted by [`linear_fit`].
///
/// ```
/// use symplex::optimize::{linear_fit, LinearFit};
///
/// let LinearFit { slope, intercept } = linear_fit(&[0.0, 1.0, 2.0], &[1.0, 3.0, 5.0]).unwrap();
/// assert!((slope - 2.0).abs() < 1e-12 && (intercept - 1.0).abs() < 1e-12);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearFit {
    /// Coefficient of `x`.
    pub slope: f64,
    /// Value at `x = 0`.
    pub intercept: f64,
}

/// Least-squares straight line `y ≈ slope·x + intercept`.
///
/// Returns a [`LinearFit`].  Equivalent to [`poly_fit`] with `degree = 1`;
/// needs at least two samples with distinct abscissae.
///
/// # Examples
///
/// ```
/// use symplex::optimize::linear_fit;
///
/// let xs = [0.0, 1.0, 2.0, 3.0];
/// let ys = [1.0, 4.0, 7.0, 10.0]; // y = 3x + 1
/// let fit = linear_fit(&xs, &ys).unwrap();
/// assert!((fit.slope - 3.0).abs() < 1e-12 && (fit.intercept - 1.0).abs() < 1e-12);
/// ```
pub fn linear_fit(xs: &[f64], ys: &[f64]) -> Result<LinearFit, SymplexError> {
    let c = poly_fit(xs, ys, 1)?;
    match c.as_slice() {
        [intercept, slope] => Ok(LinearFit {
            slope: *slope,
            intercept: *intercept,
        }),
        _ => Err(failed(
            "linear_fit",
            format!("expected two coefficients, got {}", c.len()),
        )),
    }
}

/// Trapezoidal-rule integral of the samples `ys` at abscissae `xs`.
///
/// `Σ ½·(xs[i+1] − xs[i])·(ys[i] + ys[i+1])`; fewer than two samples give
/// `0`.  The abscissae need not be evenly spaced, and a repeated abscissa
/// is a jump of the sampled function (the zero-width panel adds nothing).
/// They must be sorted, ascending (the integral from the first to the last
/// abscissa) or descending (its negative, `∫_b^a = −∫_a^b`): for unsorted
/// abscissae the sum is the integral along a path that doubles back, not
/// the integral of the samples (`xs = [0, 2, 1]`, `ys = xs` gives `0.5`,
/// not `2`), so it is refused.
///
/// # Errors
///
/// [`SymplexError::InvalidArgument`] if the slices differ in length or the
/// abscissae are neither non-decreasing nor non-increasing (this includes
/// a `NaN` abscissa).
///
/// # Examples
///
/// ```
/// use symplex::optimize::trapezoid;
///
/// let xs: Vec<f64> = (0..=1000).map(|i| i as f64 / 1000.0).collect();
/// let ys: Vec<f64> = xs.iter().map(|x| x * x).collect();
/// assert!((trapezoid(&ys, &xs).unwrap() - 1.0 / 3.0).abs() < 1e-6);
///
/// // Unsorted samples are refused rather than integrated along a zigzag.
/// assert!(trapezoid(&[0.0, 2.0, 1.0], &[0.0, 2.0, 1.0]).is_err());
/// ```
pub fn trapezoid(ys: &[f64], xs: &[f64]) -> Result<f64, SymplexError> {
    let ascending = xs.windows(2).all(|w| w[0] <= w[1]);
    let descending = xs.windows(2).all(|w| w[0] >= w[1]);
    if !ascending && !descending {
        return Err(invalid(
            "trapezoid",
            "the abscissae must be sorted (ascending or descending) and not NaN".into(),
        ));
    }
    if ys.len() != xs.len() {
        return Err(invalid(
            "trapezoid",
            format!(
                "ys and xs must have the same length, got {} and {}",
                ys.len(),
                xs.len()
            ),
        ));
    }
    Ok(xs
        .windows(2)
        .zip(ys.windows(2))
        .map(|(x, y)| 0.5 * (x[1] - x[0]) * (y[0] + y[1]))
        .sum())
}

/// Evaluate a polynomial given by **ascending** coefficients at `x`
/// (Horner's rule).
///
/// ```
/// use symplex::optimize::eval_poly;
///
/// assert_eq!(eval_poly(&[1.0, 2.0, 3.0], 2.0), 17.0); // 1 + 2·2 + 3·4
/// assert_eq!(eval_poly(&[], 5.0), 0.0);
/// ```
#[must_use]
pub fn eval_poly(coeffs_ascending: &[f64], x: f64) -> f64 {
    coeffs_ascending
        .iter()
        .rev()
        .fold(0.0, |acc, &c| acc * x + c)
}

// ═══════════════════════════════════════════════════════════════════════════
// Ex conveniences
// ═══════════════════════════════════════════════════════════════════════════

/// Validate `vars` (same context, all symbols, covering every free symbol
/// of `expr`) and compile `expr` as a function of them, in order.
fn compile_in(
    expr: &Ex,
    vars: &[&Ex],
    operation: &'static str,
) -> Result<CompiledFn, SymplexError> {
    if vars.is_empty() {
        return Err(invalid(
            operation,
            "at least one variable is required".into(),
        ));
    }
    let ids: Vec<_> = vars.iter().map(|v| expr.checked_id(*v)).collect();
    let non_symbol = {
        let inner = expr.inner.read();
        ids.iter()
            .position(|&id| !matches!(inner.arena.node(id), ExprNode::Symbol(_)))
    };
    if let Some(i) = non_symbol {
        return Err(invalid(
            operation,
            format!("variables must be symbols, got `{}`", vars[i]),
        ));
    }
    if let Some(extra) = expr.free_symbols().into_iter().find(|s| !vars.contains(&s)) {
        return Err(SymplexError::free_symbol(format!("{extra}")));
    }
    let names: Vec<String> = vars.iter().map(|v| format!("{v}")).collect();
    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
    expr.compile(&name_refs)
}

impl Ex {
    /// Numerically find a root of this expression in `var` inside the
    /// bracket `[a, b]` by [`brent_root`] with default [`RootOpts`].
    ///
    /// The expression is compiled with [`compile`](Self::compile) first, so
    /// evaluation is fast and the usual compile-time checks apply.
    ///
    /// # Errors
    ///
    /// * [`SymplexError::InvalidArgument`] if `var` is not a symbol, or the
    ///   bracket is invalid (non-finite, or no sign change).
    /// * [`SymplexError::FreeSymbol`] if the expression contains a symbol
    ///   other than `var`.
    /// * [`SymplexError::NotImplemented`] if the expression cannot be
    ///   compiled to `f64` arithmetic.
    /// * [`SymplexError::ComputationFailed`] if the iteration does not
    ///   converge or meets a non-finite value.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// let r = (&x.powi(2) - 2).find_root_bracket(&x, 0.0, 2.0).unwrap();
    /// assert!((r - 2f64.sqrt()).abs() < 1e-12);
    ///
    /// // A transcendental equation: cos x = x.
    /// let r = (x.cos() - &x).find_root_bracket(&x, 0.0, 1.0).unwrap();
    /// assert!((r - 0.739_085_133_215_160_6).abs() < 1e-12);
    ///
    /// // Another free symbol → FreeSymbol, not a silent NaN.
    /// let a = ctx.symbol("a");
    /// assert!(matches!(
    ///     (&x.powi(2) - &a).find_root_bracket(&x, 0.0, 2.0),
    ///     Err(SymplexError::FreeSymbol { .. })
    /// ));
    /// ```
    pub fn find_root_bracket(&self, var: &Ex, a: f64, b: f64) -> Result<f64, SymplexError> {
        self.find_root_bracket_with(var, a, b, &RootOpts::default())
    }

    /// [`find_root_bracket`](Self::find_root_bracket) with explicit
    /// [`RootOpts`].
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::optimize::RootOpts;
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// let opts = RootOpts { xtol: 1e-6, ..RootOpts::default() };
    /// let r = (x.exp() - 3).find_root_bracket_with(&x, 0.0, 2.0, &opts).unwrap();
    /// assert!((r - 3f64.ln()).abs() < 1e-6);
    /// ```
    pub fn find_root_bracket_with(
        &self,
        var: &Ex,
        a: f64,
        b: f64,
        opts: &RootOpts,
    ) -> Result<f64, SymplexError> {
        let f = compile_in(self, &[var], "find_root_bracket")?;
        brent_root(|x| f.call(&[x]), a, b, opts)
    }

    /// Minimise this expression numerically over `vars` from the starting
    /// point `x0` by [`nelder_mead`] with default [`MinimizeOpts`].
    ///
    /// `x0[i]` is the initial value of `vars[i]`.
    ///
    /// # Errors
    ///
    /// * [`SymplexError::InvalidArgument`] if `vars` is empty, a variable is
    ///   not a symbol, or `x0.len() != vars.len()`.
    /// * [`SymplexError::FreeSymbol`] if the expression contains a symbol
    ///   not listed in `vars`.
    /// * [`SymplexError::NotImplemented`] if the expression cannot be
    ///   compiled to `f64` arithmetic.
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    /// let bowl = (&x - 1).powi(2) + (&y + 2).powi(2);
    /// let r = bowl.minimize_numeric(&[&x, &y], &[0.0, 0.0]).unwrap();
    /// assert!(r.converged);
    /// assert!((r.x[0] - 1.0).abs() < 1e-6 && (r.x[1] + 2.0).abs() < 1e-6);
    /// assert!(r.fun < 1e-12);
    /// ```
    pub fn minimize_numeric(
        &self,
        vars: &[&Ex],
        x0: &[f64],
    ) -> Result<MinimizeResult, SymplexError> {
        self.minimize_numeric_with(vars, x0, &MinimizeOpts::default())
    }

    /// [`minimize_numeric`](Self::minimize_numeric) with explicit
    /// [`MinimizeOpts`].
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::optimize::MinimizeOpts;
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    /// let rosen = (1 - &x).powi(2) + 100 * (&y - &x.powi(2)).powi(2);
    /// let opts = MinimizeOpts { max_iter: 2000, ..MinimizeOpts::default() };
    /// let r = rosen.minimize_numeric_with(&[&x, &y], &[-1.2, 1.0], &opts).unwrap();
    /// assert!((r.x[0] - 1.0).abs() < 1e-4 && (r.x[1] - 1.0).abs() < 1e-4);
    /// ```
    pub fn minimize_numeric_with(
        &self,
        vars: &[&Ex],
        x0: &[f64],
        opts: &MinimizeOpts,
    ) -> Result<MinimizeResult, SymplexError> {
        const OP: &str = "minimize_numeric";
        if x0.len() != vars.len() {
            return Err(invalid(
                OP,
                format!(
                    "initial point has {} entries, expected {}",
                    x0.len(),
                    vars.len()
                ),
            ));
        }
        let f = compile_in(self, vars, OP)?;
        nelder_mead(|x| f.call(x), x0, opts)
    }

    /// Minimise this expression in the single variable `var` over `[a, b]`
    /// by Brent's method ([`minimize_scalar`]) with default
    /// [`MinimizeOpts`].  Returns the minimiser and the value there as a
    /// [`ScalarMinimum`].
    ///
    /// # Errors
    ///
    /// As for [`find_root_bracket`](Self::find_root_bracket) plus the
    /// interval rules of [`minimize_scalar`].
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// // x·ln x has its minimum −1/e at x = 1/e.
    /// let m = (&x * x.ln()).minimize_scalar_numeric(&x, 0.1, 2.0).unwrap();
    /// assert!((m.x - (-1.0f64).exp()).abs() < 1e-6);
    /// assert!((m.value + (-1.0f64).exp()).abs() < 1e-12);
    /// ```
    pub fn minimize_scalar_numeric(
        &self,
        var: &Ex,
        a: f64,
        b: f64,
    ) -> Result<ScalarMinimum, SymplexError> {
        let f = compile_in(self, &[var], "minimize_scalar_numeric")?;
        minimize_scalar(|x| f.call(&[x]), a, b, &MinimizeOpts::default())
    }

    /// Globally minimise this expression over the box `bounds` (one closed
    /// [`Interval`] per entry of `vars`) by [`differential_evolution`].
    ///
    /// # Errors
    ///
    /// As for [`minimize_numeric`](Self::minimize_numeric), with
    /// `bounds.len()` playing the role of `x0.len()`, plus the option and
    /// bound rules of [`differential_evolution`].
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::optimize::DeOpts;
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
    /// // Himmelblau's function has four global minima with f = 0.
    /// let h = (&x.powi(2) + &y - 11).powi(2) + (&x + &y.powi(2) - 7).powi(2);
    /// let box_ = [Interval::closed(-5.0, 5.0), Interval::closed(-5.0, 5.0)];
    /// let r = h.minimize_global_numeric(&[&x, &y], &box_, &DeOpts::default()).unwrap();
    /// assert!(r.fun < 1e-8, "f = {}", r.fun);
    /// ```
    pub fn minimize_global_numeric(
        &self,
        vars: &[&Ex],
        bounds: &[Interval<f64>],
        opts: &DeOpts,
    ) -> Result<MinimizeResult, SymplexError> {
        const OP: &str = "minimize_global_numeric";
        if bounds.len() != vars.len() {
            return Err(invalid(
                OP,
                format!("got {} bounds for {} variables", bounds.len(), vars.len()),
            ));
        }
        let f = compile_in(self, vars, OP)?;
        differential_evolution(|x| f.call(x), bounds, opts)
    }

    /// Exact least-squares polynomial of degree `degree` in `var` through
    /// the rational points `(x, y)`.
    ///
    /// Each coordinate is constant-folded with [`eval`](Self::eval) and
    /// must then be a rational literal (`ctx.int`, `ctx.rational`,
    /// `sqrt(4)`, …).  The fit is computed by [`poly_fit_exact`], so the
    /// result is the exact least-squares polynomial — the interpolating
    /// polynomial when `degree + 1 == points.len()` or the data are
    /// consistent.
    ///
    /// # Errors
    ///
    /// * [`SymplexError::InvalidArgument`] if a coordinate is not a rational
    ///   literal after evaluation, or `degree >= points.len()`.
    /// * [`SymplexError::ComputationFailed`] if the normal equations are
    ///   singular (fewer than `degree + 1` distinct abscissae).
    ///
    /// # Panics
    ///
    /// Panics if `var` or a point belongs to a different context than
    /// `ctx` (the standard cross-context guard).
    ///
    /// # Examples
    ///
    /// ```
    /// use symplex::prelude::*;
    ///
    /// let ctx = Context::new();
    /// let x = ctx.symbol("x");
    /// // Five samples of x²/3 − x/2 + 1/7.
    /// let pts = [
    ///     (ctx.int(0), ctx.rational(1, 7)),
    ///     (ctx.int(1), ctx.rational(-1, 42)),
    ///     (ctx.int(2), ctx.rational(10, 21)),
    ///     (ctx.int(3), ctx.rational(23, 14)),
    ///     (ctx.int(4), ctx.rational(73, 21)),
    /// ];
    /// let p = Ex::poly_fit_points(&ctx, &pts, &x, 2).unwrap();
    /// let expected = &x.powi(2) * ctx.rational(1, 3) - &x * ctx.rational(1, 2) + ctx.rational(1, 7);
    /// assert!((&p - &expected).expand().is_zero_structural(), "{p}");
    ///
    /// // A symbolic coordinate is rejected.
    /// let a = ctx.symbol("a");
    /// assert!(Ex::poly_fit_points(&ctx, &[(ctx.int(0), a), (ctx.int(1), ctx.int(1))], &x, 1).is_err());
    /// ```
    pub fn poly_fit_points(
        ctx: &Context,
        points: &[(Ex, Ex)],
        var: &Ex,
        degree: usize,
    ) -> Result<Ex, SymplexError> {
        const OP: &str = "poly_fit_points";
        let _ = ctx.own_id(var);
        let to_ratio = |e: &Ex| -> Result<Ratio<BigInt>, SymplexError> {
            let _ = var.checked_id(e);
            e.eval().as_rational().ok_or_else(|| {
                invalid(
                    OP,
                    format!("point coordinate `{e}` is not a rational literal"),
                )
            })
        };
        let mut pts: Vec<(Ratio<BigInt>, Ratio<BigInt>)> = Vec::with_capacity(points.len());
        for (px, py) in points {
            pts.push((to_ratio(px)?, to_ratio(py)?));
        }
        let coeffs = poly_fit_exact(&pts, degree)?;
        let mut terms: Vec<Ex> = Vec::with_capacity(coeffs.len());
        for (i, c) in coeffs.into_iter().enumerate() {
            if c.is_zero() {
                continue;
            }
            let power =
                i64::try_from(i).map_err(|_| invalid(OP, format!("degree {i} is too large")))?;
            terms.push(ctx.from_ratio(c) * var.powi(power));
        }
        Ok(ctx.sum(&terms))
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn householder_solves_square_system() {
        let a = [2.0, 1.0, 1.0, 3.0];
        let x = dense_f64::lstsq_householder(&a, 2, 2, &[3.0, 5.0]).unwrap();
        assert!((x[0] - 0.8).abs() < 1e-12 && (x[1] - 1.4).abs() < 1e-12);
    }

    #[test]
    fn householder_detects_rank_deficiency() {
        let a = [1.0, 2.0, 2.0, 4.0, 3.0, 6.0];
        assert!(dense_f64::lstsq_householder(&a, 3, 2, &[1.0, 2.0, 3.0]).is_none());
    }

    #[test]
    fn exact_solver_basic_and_singular() {
        let q = |n: i64| Ratio::from_integer(BigInt::from(n));
        let a = vec![vec![q(2), q(1)], vec![q(1), q(3)]];
        let x = solve_exact(a, vec![q(3), q(5)]).unwrap();
        assert_eq!(x[0], Ratio::new(BigInt::from(4), BigInt::from(5)));
        assert_eq!(x[1], Ratio::new(BigInt::from(7), BigInt::from(5)));
        let s = vec![vec![q(1), q(2)], vec![q(2), q(4)]];
        assert!(solve_exact(s, vec![q(1), q(2)]).is_none());
    }

    #[test]
    fn argmin_picks_first_smallest() {
        assert_eq!(argmin(&[3.0, 1.0, 1.0, 2.0]), 1);
        assert_eq!(argmin(&[]), 0);
        assert_eq!(argmin(&[f64::INFINITY, f64::INFINITY]), 0);
    }
}
