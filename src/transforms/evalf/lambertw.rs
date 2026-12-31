//! Lambert W on every branch over ℂ: `W_k(z)`, the solution `w` of
//! `w·eʷ = z` on branch `k` (`ExprNode::LambertW(z)` is `k = 0`, the library
//! call `lambertw(z, k)` any other integer `k`).
//!
//! The algorithm is mpmath's `lambertw` (`mpmath/functions/functions.py`,
//! BSD licence; see THIRD-PARTY-NOTICES.md): a starting value — the series
//! in `p = ±√(2(e·z + 1))` at the branch point `−1/e` (Corless et al.,
//! coefficients by mpmath's recurrence), mpmath's piecewise `f64`
//! approximations of `W₀` and `W₋₁` for moderate `|z|`, or the asymptotic
//! series `L₁ − L₂ + L₂/L₁ + L₂(L₂ − 2)/(2L₁²)`, `L₁ = ln z + 2πik`,
//! `L₂ = ln L₁` — refined by Halley's iteration on `w·eʷ − z`.  The branch
//! cuts and the values on them follow mpmath and SymPy (counter-clockwise
//! continuity): the cut of `W₀` is `(−∞, −1/e]`, that of every other branch
//! `(−∞, 0]`, and an exactly real argument on a cut takes the limit from
//! above, so `W₀(x)` for `x < −1/e` is the value with positive imaginary
//! part and `W₋₁(x) = conj W₀(x)` there, while `W₋₁` is real on
//! `[−1/e, 0)`.
//!
//! Near the branch point the problem is ill-conditioned: with
//! `δ = z + 1/e`, `W′ ≈ e/√(2eδ)` and a residual computed to `2^−wp` moves
//! `w` by about `2^−wp/√δ`.  The offset `δ` is computed with as many more
//! bits as it cancels, and the iteration runs with half of them more
//! (before 0.30 the principal branch had only a real Halley iteration at
//! `prec + 32` bits and refused every `x < −1/e`, "outside principal
//! branch domain", although `W₀(−1) = −0.3181 + 1.3372i`).
//!
//! The propagated error ([`error_bound`]) is `|W′(z)|·r` with
//! `W′ = e^{−W}/(1 + W)`, bounded over the argument's error ball once the
//! first-order change is below a sixteenth of `min(1, |1 + W|)` (which keeps
//! the ball away from both singular points, `−1/e` and, for `k ≠ 0`, `0`);
//! an argument whose imaginary part is only within its error of 0 while its
//! real part may lie on the branch's cut has an undecidable side and no
//! bound.
//!
//! # The error of [`lambert_w`]
//!
//! A derivation a reader can check, not a machine-checked proof; what it
//! assumes of astro-float is said in `expint.rs`.  `u = 2^(−wp)`, `wp = prec +
//! 24 + bits(k) + c`, `c` the conditioning (`⌊cancel/2⌋ + 16` next to the branch
//! point, 0 elsewhere); `f(w) = w·eʷ − z`, `f′ = eʷ(1 + w)`, `f″ = eʷ(2 + w)`.
//!
//! * **How near a root comes to −1.**  With `w = −1 + s`, `e·δ = 1 + (s − 1)eˢ =
//!   Σ_(n≥2) (n − 1)sⁿ/n!`, so `e·abs(δ) ≤ 1 + (r − 1)e^r` for `r = abs(s)`: `r ≥
//!   0.445` where `abs(δ) ≥ 0.05`, and `r ≥ 2.002·√abs(δ) > 2^(−cancel/2)`
//!   otherwise (`r/√abs(δ)` falls with `r`; `z ≈ −1/e` has the exponent −1, so
//!   `abs(δ) ≥ 2^(−cancel−2)`).  This holds for every root, on any branch.
//! * **The iteration.**  A computed `w·eʷ` is within `11.3u` of itself (`exp`,
//!   `sin`, `cos` within `4u` and a product, `9u` for `eʷ`; `√5·u` for the complex
//!   product), so the last step is the exact one of an iterate `w` but for
//!   `11.4u·abs(w)/abs(1 + w)`, at most `26u·abs(w)`, or `2^(−prec−35)·abs(w)`
//!   next to the branch point.  It was below `2^(−prec−17−bits(k))·abs(w)`, and
//!   `abs(1 + w) ≥ 2^(−max(c, 2))` ([`halley`] asks: next to `−1` a step is small
//!   without a root), so the Newton–Kantorovich theorem gives a root within
//!   twice the step, and the new iterate is within `h` times the step of it:
//!   `h = abs(f/f′)·max abs(f″/f′) ≤ abs(step)·(1 + 2/abs(1 + w)) < 2^(−60)`, since
//!   `prec ≥ 128`, `abs(w) < 2^(32+bits(k))` in the exponent range, and `c ≤ 48 +
//!   prec/60` where the series below did not serve.  (On a branch that does not
//!   touch `−1/e` `c` may be larger; an iterate within 0.1 of −1 is refused
//!   there by its branch, below.)  With its own rounding: below `28u·abs(w)`,
//!   `2^(−prec−19)` relative.
//! * **The branch.**  `w + ln w = ln z + 2πik` for `w = W_k(z)`, except for real
//!   `w < −1`, which are `W₋₁` (Corless et al. 1996, §4; Jeffrey, Hare and
//!   Corless 1996): the root found is asked for its `k` ([`on_branch`]), whatever
//!   the starting value was.
//! * **The series** at the branch point (`abs(δ) < 0.05`, `abs(p) < 0.522`).  The
//!   coefficients alternate and fall up to `u₄₀₁` (computed); on `abs(s) = 2`
//!   `abs(2(1 + (s − 1)eˢ)) > 1.187`, which by Rouché's theorem leaves one `s` with
//!   `abs(s) < 2` to every `abs(p) < 1.089`, so `abs(u_l) ≤ 2·1.089^(−l)`
//!   (Cauchy).  Ended at a term below `2^(−tol−½)`, `l ≤ 63`, it leaves out
//!   less than `1.1` times that, `2^(−prec−19−c)` (beyond `u₄₀₁` by Cauchy,
//!   `abs(u₆₃) > 2^(−38)`).  `p` is within `(3.5·cancel + 30)·u` of itself and what
//!   `δ` has, `3.7·2^(cancel−bits)` for `1/e` to `bits ≥ cancel + prec + 32`; `Σ
//!   l·abs(u_l·p^(l−1)) < 1.55` and `abs(p) < 1.97·2^(−cancel/2)`: with 64 partial
//!   sums below 1.7 in all under `2^(−prec−30)`, where `abs(W) > 0.35`.  At the cap
//!   of `3·prec + 256` bits `δ` may have no digit right, or be 0: `cancel > 2·prec +
//!   224`, and `W = −1` to `2^(−prec−110)`.  (A real `z` of `prec` bits does not
//!   come so near: the partial quotients of `e` are below `2n`, so the sign of
//!   `δ`, which says whether `W` is real, is right.)
//!
//! Together below `2^(−prec−19)·abs(W)`, an eighth of what [`error_bound`]
//! takes, before the last rounding.

use super::wp::{RM, Wp};
use crate::base::bigfloat;
use astro_float::BigFloat;
use num_bigint::BigInt;
use num_complex::Complex64;
use num_traits::{ToPrimitive, Zero};

use super::accuracy::{self, Bound, ErrExp};
use crate::base::arena::Arena;
use crate::base::bigcomplex::{Complex, c_add, c_div, c_mul, c_sub, c_zero};
use crate::base::errors::SymplexError;
use crate::base::libfn::LibFn;
use crate::base::node::{ExprId, ExprNode};
use crate::base::numeric::Q;

/// `−1/e` rounded to `f64` (mpmath's `r` of the `f64` approximations).
const NEG_INV_E: f64 = -0.367_879_441_171_442_3;

/// The argument and branch of a Lambert W node: `(x, 0)` for
/// `ExprNode::LambertW(x)` and `lambertw(x)`, `(x, k)` for `lambertw(x, k)`
/// with an integer literal `k` (an error for any other branch index);
/// `None` for every other node.
pub(super) fn lambert_parts(
    arena: &Arena,
    node: &ExprNode,
) -> Option<Result<(ExprId, i64), SymplexError>> {
    match node {
        ExprNode::LambertW(x) => Some(Ok((*x, 0))),
        ExprNode::Lib(LibFn::LambertW, args) => Some(match args[..] {
            [x] => Ok((x, 0)),
            [x, k] => match arena.as_num(k) {
                Some(q) if q.is_integer() => {
                    q.to_integer().to_i64().map(|k| (x, k)).ok_or_else(|| {
                        SymplexError::unsupported(format!(
                            "evaluation of the Lambert W branch {q} (beyond 64 bits)"
                        ))
                    })
                }
                _ => Err(SymplexError::unevaluable(format!(
                    "LambertW(x, k) needs an integer branch index k, got {}",
                    arena.display(k)
                ))),
            },
            _ => Err(SymplexError::unevaluable(format!(
                "lambertw called with {} arguments",
                args.len()
            ))),
        }),
        _ => None,
    }
}

fn unevaluable(reason: impl Into<String>) -> SymplexError {
    SymplexError::unevaluable(reason)
}

fn is_zero(z: &Complex) -> bool {
    z.0.is_zero() && z.1.is_zero()
}

/// `x < 0` strictly (astro-float's sign bit is set for `−0` too).
fn neg(x: &BigFloat) -> bool {
    x.is_negative() && !x.is_zero()
}

fn to_f64(x: &BigFloat) -> f64 {
    super::f64_of(x).unwrap_or(f64::NAN)
}

fn from_c64(z: Complex64, prec: usize) -> Complex {
    // (A starting value: the certified iteration refines it.)
    let im = if z.im == 0.0 {
        BigFloat::new(prec)
    } else {
        bigfloat::from_f64(z.im, prec)
    };
    (bigfloat::from_f64(z.re, prec), im)
}

fn real(x: BigFloat, prec: usize) -> Complex {
    (x, BigFloat::new(prec))
}

fn int(n: i64, prec: usize) -> Complex {
    real(BigFloat::from_i64(n, prec), prec)
}

/// `W_k(z)` to `prec` bits (see the module documentation).
///
/// Bound: proved, `2^−(prec+19)·abs(W)` and the last rounding (the module
/// documentation, "The error of [`lambert_w`]").
///
/// # Errors
///
/// [`SymplexError::Unevaluable`] at the logarithmic singularity `z = 0` of
/// the branches `k ≠ 0` (`W_k(0) = −∞`) and for a non-finite `z`;
/// [`SymplexError::ComputationFailed`] if Halley's iteration does not
/// converge to the root on branch `k`.
pub(super) fn lambert_w(z: &Complex, k: i64, wpc: &mut Wp<'_>) -> Result<Complex, SymplexError> {
    let prec = wpc.bits();
    if [&z.0, &z.1].iter().any(|p| p.is_nan() || p.is_inf()) {
        return Err(unevaluable("LambertW of a non-finite argument"));
    }
    if is_zero(z) {
        return if k == 0 {
            Ok(c_zero(prec))
        } else {
            Err(unevaluable(format!(
                "LambertW(0, {k}) is -oo (logarithmic singularity of the branch k = {k})"
            )))
        };
    }
    let real_z = z.1.is_zero();
    let (delta, cancel) = branch_point_offset(z, wpc);
    // The two real branches on their real domains: `W₀` on `[−1/e, ∞)`,
    // `W₋₁` on `[−1/e, 0)` (`δ = z + 1/e` is never 0, `1/e` irrational).
    let real_value = real_z && (k == 0 || (k == -1 && neg(&z.0))) && !neg(&delta.0);
    let magz = accuracy::mag(z).unwrap_or(0);
    let near_bp = magz < 1 && accuracy::lg_abs(&delta) < (0.05f64).log2();
    let k_bits = 64 - k.unsigned_abs().leading_zeros() as usize;
    // Near the branch point `|1 + W| ≈ √(2e·|δ|)`, so `w·eʷ − z` resolves
    // `w` only to about `2^−wp/|1 + w|`: the extra working bits pay for
    // that conditioning, and Halley's steps cannot get below it.
    let conditioning = if near_bp { cancel / 2 + 16 } else { 0 };
    let wp = prec + 24 + k_bits + conditioning;
    let tol = (wp - 5) as i64;

    // The branch point is on the boundary of `W₀` (both sides), of `W₋₁`
    // from above and of `W₁` from below.
    let touches = k == 0 || (k == -1 && !neg(&z.1)) || (k == 1 && neg(&z.1));
    let start = if near_bp && touches {
        match branch_point_series(&delta, k != 0, cancel, tol, &mut wpc.at(wp)) {
            (w, true) => return Ok(finish(w, real_value, prec)),
            (w, false) => w,
        }
    } else if (k == 0 || k == -1) && (-9..900).contains(&magz) {
        let zf = Complex64::new(to_f64(&z.0), if real_z { 0.0 } else { to_f64(&z.1) });
        from_c64(hybrid_start(zf, real_z, k), wp)
    } else {
        asymptotic_start(z, k, magz, &mut wpc.at(wp))
    };
    // Up to 0.41 the iteration asked for steps below `2^−tol` including the
    // conditioning bits, which rounding noise near `−1/e` never allows:
    // `W(−1/e + 13/400000000)` to 60 digits did not converge (the series
    // alone settles it at fewer digits).
    let halley_tol = tol - conditioning as i64;
    let nearest = -(conditioning.max(2) as f64);
    let first = halley(z, start, halley_tol, nearest, &mut wpc.at(wp));
    if let Ok(w) = first
        && on_branch(z, &w, k, wpc)
    {
        return Ok(finish(w, real_value, prec));
    }
    let start = from_c64(logarithm_start(z, k, wpc), wp);
    let w = halley(z, start, halley_tol, nearest, &mut wpc.at(wp))?;
    if !on_branch(z, &w, k, wpc) {
        return Err(SymplexError::computation_failed(
            "evalf",
            format!("LambertW: no root found on the branch k = {k}"),
        ));
    }
    Ok(finish(w, real_value, prec))
}

/// `arg z` in `(−π, π]` as an `f64`, at any magnitude: the parts scaled
/// together, a part far below the other kept for its sign.
fn arg64(z: &Complex) -> f64 {
    let m = accuracy::mag(z).unwrap_or(0);
    let part = |x: &BigFloat| {
        let mut y = x.clone();
        match accuracy::part_mag(x) {
            Some(e) => y.set_exponent((e - m).max(-900) as i32),
            None => return 0.0,
        }
        to_f64(&y)
    };
    part(&z.1).atan2(part(&z.0))
}

/// `Im w + arg w − arg z − 2πk`: 0 for `w = W_k(z)` (not real below −1),
/// another multiple of `2π` for a root on another branch.
fn winding(z: &Complex, w: &Complex, k: i64, wpc: &mut Wp<'_>) -> f64 {
    let turns = wpc
        .cc
        .pi(192, RM)
        .mul(&BigFloat::from_i128(2 * i128::from(k), 192), 192, RM);
    to_f64(&w.1.sub(&turns, 192, RM)) + arg64(w) - arg64(z)
}

/// Is the root of `w·eʷ = z` that `w` approximates (to `2^(−40)` of `abs(1 +
/// w)`) the one on branch `k`?
///
/// Where the imaginary part of `w` may be rounding alone, next to the
/// negative axis, `arg w` has no sure sign.  There the root is `W₀` right of
/// −1 (the range of `W₀` is `Re w > −η·cot η`, `−1 + η²/3 + …`), and left of it
/// `Im z = e^ξ·η(1 + ξ)·(1 + O(η²))` has the opposite sign of `η`: `W₁` above the
/// axis, `W₋₁` on it and below.
fn on_branch(z: &Complex, w: &Complex, k: i64, wpc: &mut Wp<'_>) -> bool {
    let bits = w.0.mantissa_max_bit_len().unwrap_or(64) + 64;
    let from_minus_one = w.0.add(&BigFloat::from_i32(1, 64), bits, RM);
    let size = accuracy::lg_abs(&(from_minus_one.clone(), w.1.clone()));
    if neg(&w.0) && accuracy::part_lg(&w.1) < size - 40.0 {
        return match (neg(&from_minus_one), neg(&z.1)) {
            (false, _) => k == 0,
            (true, true) => k == 1,
            (true, false) => k == -1,
        };
    }
    // (A multiple of 2π to 2^(−39): is it the multiple 0?)
    winding(z, w, k, wpc).abs() < 1.0
}

/// A starting value on branch `k` from `w = ln z + 2πik − ln w`, whose
/// repetition contracts where `abs(w) > 1`: for an argument whose first
/// starting value led to another branch.
fn logarithm_start(z: &Complex, k: i64, wpc: &mut Wp<'_>) -> Complex64 {
    let ln_z = super::c_ln(z, &mut wpc.at(64));
    let target = Complex64::new(
        to_f64(&ln_z.0),
        to_f64(&ln_z.1) + 2.0 * std::f64::consts::PI * k as f64,
    );
    let mut w = target;
    for _ in 0..64 {
        w = target - w.ln();
    }
    w
}

/// Rounds `w` to `prec` bits, with an exactly zero imaginary part when the
/// value is real (`real`).
fn finish(w: Complex, real: bool, prec: usize) -> Complex {
    let re = super::round_to(w.0, prec);
    let im = if real {
        BigFloat::new(prec)
    } else {
        super::round_to(w.1, prec)
    };
    (re, im)
}

/// `δ = z + 1/e` and the bits it cancels (`log₂(|z|/|δ|)`, 0 when `|δ|`
/// is not small), computed with those bits more so that `δ` is accurate
/// relative to itself.
fn branch_point_offset(z: &Complex, w: &mut Wp<'_>) -> (Complex, usize) {
    let prec = w.bits();
    let cap = 3 * prec + 256;
    let mut p = prec + 64;
    loop {
        let inv_e = BigFloat::from_i32(1, p).div(&w.cc.e(p, RM), p, RM);
        let re = z.0.add(&inv_e, p, RM);
        let delta = (re, z.1.clone());
        let lost = match (accuracy::mag(z), accuracy::mag(&delta)) {
            (Some(a), Some(b)) => usize::try_from(a - b).unwrap_or(0),
            (Some(_), None) => p,
            _ => 0,
        };
        if p >= lost + prec + 32 || p >= cap {
            return (delta, lost);
        }
        p = (lost + prec + 64).min(cap);
    }
}

/// The coefficients `u_l` of `W = Σ u_l p^l` at the branch point
/// (Corless et al.; mpmath's recurrence): `−1, 1, −1/3, 11/72, −43/540, …`,
/// with the auxiliary sequence of the recurrence; extended on demand.
struct BranchPointCoefficients {
    u: Vec<Q>,
    a: Vec<Q>,
}

thread_local! {
    /// The coefficients computed so far (exact rationals, the same for
    /// every argument).  Up to 0.58 the first 64 were formed for every
    /// evaluation next to the branch point — 2,000 products of rationals with
    /// growing numerators, 22 ms — although a series whose terms fall by
    /// `abs(p)` takes a handful: `W(−1/e + 3·10⁻³⁰⁰)` at 16 digits (four
    /// evaluations, at 128 to 1,152 bits) spent 88 of its 89 ms there.
    static BRANCH_POINT: std::cell::RefCell<BranchPointCoefficients> =
        const { std::cell::RefCell::new(BranchPointCoefficients { u: Vec::new(), a: Vec::new() }) };
}

impl BranchPointCoefficients {
    /// `u_l`, extending the sequences up to it.
    fn get(&mut self, l: usize) -> Q {
        let q = |a: i64, b: i64| Q::new(BigInt::from(a), BigInt::from(b));
        if self.u.is_empty() {
            self.u = vec![q(-1, 1), q(1, 1)];
            self.a = vec![q(2, 1), q(-1, 1)];
        }
        while self.u.len() <= l {
            let (u, a) = (&self.u, &self.a);
            let l = u.len();
            let mut al = Q::zero();
            for j in 2..l {
                al += &u[j] * &u[l + 1 - j];
            }
            let li = i64::try_from(l).unwrap_or(i64::MAX);
            let ul = q(li - 1, li + 1) * (&u[l - 2] / q(2, 1) + &a[l - 2] / q(4, 1))
                - &al / q(2, 1)
                - &u[l - 1] / q(li + 1, 1);
            self.a.push(al);
            self.u.push(ul);
        }
        self.u[l].clone()
    }
}

/// `u_l` of [`BranchPointCoefficients`].
fn branch_point_coefficient(l: usize) -> Q {
    BRANCH_POINT.with(|c| c.borrow_mut().get(l))
}

/// The series `Σ u_l p^l` with `p = ±√(2e·δ)` (`−` on the branches other
/// than `W₀`): the value and whether its terms fell below `2^−tol` (then it
/// is the result; otherwise a starting value).
///
/// Bound: proved, `2^−(prec+19)` for a result (the module documentation).
fn branch_point_series(
    delta: &Complex,
    minus: bool,
    cancel: usize,
    tol: i64,
    w: &mut Wp<'_>,
) -> (Complex, bool) {
    let wp = w.bits();
    let two_e = real(w.cc.e(wp, RM).mul(&BigFloat::from_i32(2, wp), wp, RM), wp);
    let mut p = super::c_sqrt(&c_mul(&two_e, delta, wp, RM), w);
    if minus {
        p = (p.0.neg(), p.1.neg());
    }
    let n = cancel.clamp(2, 64);
    let mut s = c_zero(wp);
    let mut pl = int(1, wp);
    for l in 0..n {
        let u = &branch_point_coefficient(l);
        let term = c_mul(&real(super::ratio_to_bigfloat(u, wp), wp), &pl, wp, RM);
        s = c_add(&s, &term, wp, RM);
        if accuracy::mag(&term).is_none_or(|m| m < -tol) {
            return (s, true);
        }
        pl = c_mul(&pl, &p, wp, RM);
    }
    (s, false)
}

/// mpmath's `_lambertw_approx_hybrid`: a starting value for `W₀` and `W₋₁`
/// from `f64` pieces — Taylor polynomials in the half-planes and near `−1`,
/// the branch-point expansion near `−1/e`, and the asymptotic series.
/// `real` marks an exactly real argument (mpmath's real type), whose value
/// stays real where the branch is.  (The literals are mpmath's; `−0.318`
/// is `Re W₀(−1)` rounded, not `−1/π`.)
#[allow(clippy::approx_constant)]
fn hybrid_start(z: Complex64, real: bool, k: i64) -> Complex64 {
    let c = Complex64::new;
    let (x, y) = (z.re, if real { 0.0 } else { z.im });
    // (Chooses a starting value only.)
    let imag_sign = if real || y == 0.0 {
        0
    } else if y > 0.0 {
        1
    } else {
        -1
    };
    let r = NEG_INV_E;
    let sqrt_part = |s: f64| -> Complex64 {
        // `s·√(z − r)` with `√` real when `z` is real and above `r`.
        let d = c(x - r, y);
        let root = if imag_sign == 0 && x > r {
            c((x - r).sqrt(), 0.0)
        } else {
            d.sqrt()
        };
        c(-1.0, 0.0) + root * (s * 2.331_643_981_597_12) - d * 1.812_187_885_639_36
    };
    let (l1, l2) = if k == 0 {
        if -4.0 < y && y < 4.0 && -1.0 < x && x < 2.5 {
            if imag_sign != 0 {
                if y > 1.0 {
                    return c(0.876, 0.645) + c(0.118, -0.174) * (z - c(0.75, 2.5));
                }
                if y > 0.25 {
                    return c(0.505, 0.204) + c(0.375, -0.132) * (z - c(0.75, 0.5));
                }
                if y < -1.0 {
                    return c(0.876, -0.645) + c(0.118, 0.174) * (z - c(0.75, -2.5));
                }
                if y < -0.25 {
                    return c(0.505, -0.204) + c(0.375, 0.132) * (z - c(0.75, -0.5));
                }
            }
            if x < -0.5 {
                return if imag_sign >= 0 {
                    c(-0.318, 1.34) + c(-0.697, -0.593) * (c(x, y) + 1.0)
                } else {
                    c(-0.318, -1.34) + c(-0.697, 0.593) * (c(x, y) + 1.0)
                };
            }
            if x < -0.2 {
                return sqrt_part(1.0);
            }
            if x < 0.5 {
                return c(x, y);
            }
            return c(0.2, 0.0) + c(x, y) * 0.3;
        }
        if imag_sign == 0 && x > 0.0 {
            let l1 = x.ln();
            (c(l1, 0.0), c(l1.ln(), 0.0))
        } else {
            let l1 = c(x, y).ln();
            (l1, l1.ln())
        }
    } else {
        if imag_sign >= 0 && y < 0.1 && -0.6 < x && x < -0.2 {
            return sqrt_part(-1.0);
        }
        if imag_sign == 0 && (-0.2..0.0).contains(&x) {
            let l1 = (-x).ln();
            return c(l1 - (-l1).ln(), 0.0);
        }
        let l1 = c(x, y).ln() - c(0.0, 2.0 * std::f64::consts::PI);
        (l1, l1.ln())
    };
    l1 - l2 + l2 / l1 + l2 * (l2 - 2.0) / (l1 * l1 * 2.0)
}

/// mpmath's asymptotic starting values (`_lambertw_series`) at `wp` bits:
/// `z(1 − z)` for a small `z` on `W₀`, `L₁ − ln(−L₁)` with `L₁ = ln(−z)` for
/// `W₋₁` on `(−1/e, 0)`, otherwise `L₁ − L₂ + L₂/L₁ + L₂(L₂ − 2)/(2L₁²)`
/// with `L₁ = ln z + 2πik`, `L₂ = ln L₁` (relative error `O(1/ln z)` both as
/// `z → 0` and as `z → ∞`).
fn asymptotic_start(z: &Complex, k: i64, magz: i64, w: &mut Wp<'_>) -> Complex {
    let wp = w.bits();
    if k == 0 && magz < -1 {
        return c_mul(z, &c_sub(&int(1, wp), z, wp, RM), wp, RM);
    }
    if k == -1 && z.1.is_zero() && neg(&z.0) && to_f64(&z.0) > NEG_INV_E {
        let l1 = z.0.neg().ln(wp, RM, w.cc);
        let l2 = l1.neg().ln(wp, RM, w.cc);
        return real(l1.sub(&l2, wp, RM), wp);
    }
    let two_pi_k =
        w.cc.pi(wp, RM)
            .mul(&BigFloat::from_i128(2 * i128::from(k), wp.max(128)), wp, RM);
    let ln_z = super::c_ln(z, w);
    let l1 = (ln_z.0, ln_z.1.add(&two_pi_k, wp, RM));
    let l2 = super::c_ln(&l1, w);
    let two = int(2, wp);
    let a = c_sub(&l1, &l2, wp, RM);
    let b = c_div(&l2, &l1, wp, RM);
    let l1sq2 = c_mul(&c_mul(&l1, &l1, wp, RM), &two, wp, RM);
    let c = c_div(
        &c_mul(&l2, &c_sub(&l2, &two, wp, RM), wp, RM),
        &l1sq2,
        wp,
        RM,
    );
    c_add(&c_add(&a, &b, wp, RM), &c, wp, RM)
}

/// Halley's iteration on `w·eʷ − z` (mpmath's form) until a step is below
/// `2^−tol` relative to the iterate, from an iterate at least `2^nearest` away
/// from −1 (where the step vanishes with `f′`, root or not).
///
/// Bound: proved, `28·2^(−wp)` relative next to the branch point's
/// conditioning (the module documentation).
fn halley(
    z: &Complex,
    mut w: Complex,
    tol: i64,
    nearest: f64,
    wpc: &mut Wp<'_>,
) -> Result<Complex, SymplexError> {
    let wp = wpc.bits();
    let one = int(1, wp);
    let two = int(2, wp);
    for _ in 0..100 {
        let ew = super::c_exp(&w, wpc);
        let wew = c_mul(&w, &ew, wp, RM);
        let wewz = c_sub(&wew, z, wp, RM);
        let w1 = c_add(&w, &one, wp, RM);
        let apart = accuracy::lg_abs_low(&w1) >= nearest;
        if is_zero(&wewz) && apart {
            return Ok(w);
        }
        let w2 = c_mul(&w1, &two, wp, RM);
        if is_zero(&w2) {
            break;
        }
        let corr = c_div(&c_mul(&c_add(&w, &two, wp, RM), &wewz, wp, RM), &w2, wp, RM);
        let denom = c_sub(&c_add(&wew, &ew, wp, RM), &corr, wp, RM);
        if is_zero(&denom) {
            break;
        }
        let step = c_div(&wewz, &denom, wp, RM);
        let wn = c_sub(&w, &step, wp, RM);
        let done = match (accuracy::mag(&step), accuracy::mag(&wn)) {
            (None, _) => true,
            (Some(s), Some(m)) => s <= m - tol,
            (Some(_), None) => false,
        };
        w = wn;
        if done && apart {
            return Ok(w);
        }
    }
    Err(SymplexError::computation_failed(
        "evalf",
        "LambertW: Halley iteration did not converge",
    ))
}

/// `log₂` of the factor by which `|W′|` can grow over a ball on which `W`
/// moves by at most an eighth of `min(1, |1 + W|)`: `e^{1/8}·8/7`.
const GROWTH: f64 = 0.372_988_913_606_792_2;

/// The error bound of the value `w = W_k(z)` for an argument `z ± bz`,
/// without the rounding of `w` (the caller's `accuracy::reported` adds
/// it): the kernel's own error (it works with at least 24 bits more than
/// `prec`), plus `2·max|W′|·r` over the ball of radius `r = bz.joint()`
/// (see the module documentation).  Exactly real (an exact imaginary part)
/// where the branch is real on an exactly real argument.
pub(super) fn error_bound(z: &Complex, bz: Bound, w: &Complex, k: i64, prec: usize) -> Bound {
    if bz.is_unknown() {
        return Bound::UNKNOWN;
    }
    let real_arg = accuracy::exactly_real(z, bz);
    let real_value = real_arg && w.1.is_zero();
    let own = accuracy::lg_abs(w) - prec as f64 - 16.0;
    let bound = |e: ErrExp| {
        if real_value {
            Bound::real(e)
        } else {
            Bound::both(e)
        }
    };
    if bz.is_exact() {
        return bound(own);
    }
    // An imaginary part within its error of 0: the side of the cut is
    // undecidable where the real part may lie on it.
    if !real_arg && accuracy::part_contains_zero(&z.1, bz.im) {
        let lo = to_f64(&z.0) - bz.re.exp2();
        let cut_end = if k == 0 { NEG_INV_E + 1e-9 } else { 1e-300 };
        // (Only refuses, with a margin.)
        if lo.is_nan() || lo <= cut_end {
            return Bound::UNKNOWN;
        }
    }
    let r = bz.joint();
    let wp1 = w.0.add(
        &BigFloat::from_i32(1, 64),
        w.0.mantissa_max_bit_len().unwrap_or(64) + 64,
        RM,
    );
    let l1w = accuracy::lg_abs_low(&(wp1, w.1.clone()));
    // log₂|W′(z)| = −Re W·log₂ e − log₂|1 + W|.
    let lder = -to_f64(&w.0) * std::f64::consts::LOG2_E - l1w;
    if !lder.is_finite() || lder + r > l1w.min(0.0) - 4.0 {
        return Bound::UNKNOWN;
    }
    bound(accuracy::lsum(lder + GROWTH + r + 1.0, own))
}
