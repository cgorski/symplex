//! Symbolic limit computation — two-sided and one-sided.
//!
//! [`limit`] computes the two-sided limit `lim_{var → point} expr`;
//! [`limit_dir`] additionally takes a [`Direction`] for one-sided limits
//! `x → a⁺` / `x → a⁻`.
//!
//! # Algorithm
//!
//! 1. **Constant:** if `expr` does not depend on `var`, return `eval(expr)`.
//! 2. **Point at ±∞:** the `1^∞` heuristic for `Pow` nodes, then a
//!    compositional rule for an outer unary function (`atan(∞) = π/2`,
//!    `Γ(∞) = ∞`, …), then the Gruntz algorithm, then polynomial-degree
//!    analysis as a last resort.
//! 3. **Finite point:**
//!    - **Safe direct substitution.** Every `var`-dependent sub-expression is
//!      evaluated at the point bottom-up; if none is singular (`∞`, `zoo`,
//!      `NaN`, `ln 0`, `0^0`, a pole of `Γ`, …) and no discontinuous node
//!      (`sign`, `H`, `⌊·⌋`, `⌈·⌉`, `Piecewise`) sits exactly at its
//!      discontinuity, the substituted value *is* the limit.
//!    - **Compositional rule** for an outer continuous unary function.
//!    - **One-sided Gruntz.** `x = a ± 1/w` reduces `x → a^±` to
//!      `w → +∞`, which the Gruntz algorithm handles (with `Abs`, `Sign`,
//!      `Heaviside`, `Floor`, `Ceiling`, `Piecewise`, `Min`, `Max` resolved
//!      by their eventual sign as `w → ∞`). For [`Direction::Both`] both
//!      one-sided limits are computed and must agree.
//!    - **L'Hôpital + series fallback** for expressions without
//!      discontinuous nodes.
//!
//! Every candidate result is validated: it must be free of `var`, free of
//! internal dummy symbols, free of unevaluated nodes, and must not be `NaN` or
//! complex infinity. `+∞` and `−∞` are legitimate limit values, and so are
//! the infinities of complex-valued functions written as `subs` writes values
//! at infinities: `oo + I·b` (`Re f → ∞`, `Im f → b`: `ln(−x) → oo + I·π`),
//! `I·oo + a`, and `c·oo` for any other direction (`e^{x + 2i} → e^{2i}·oo`);
//! see [`LimVal`].
//!
//! # Termination
//!
//! Every recursion is depth-capped, and the Gruntz engine additionally
//! carries a work budget (see `gruntz::Budget`) that bounds the total number
//! of MRV rewrites, leading-term extractions and series terms, and refuses
//! to expand intermediate expressions above a fixed size. A pathological
//! input therefore returns an unevaluated `Limit` node quickly instead of
//! spinning.

use num_bigint::BigInt;
use num_rational::Ratio;
use num_traits::{Signed, Zero};
use rustc_hash::FxHashMap;

use crate::base::arena::Arena;
use crate::base::errors::SymplexError;
use crate::base::extended::Extended;
use crate::base::node::{ExprId, ExprNode};
use crate::base::numeric::Q;
use crate::base::truth::Truth;
use crate::base::value_class::{self, ValueClass};
use crate::calculus::calculus_util::{NonzeroExpr, ZeroDecision, div_by, hidden_zero, recip};

/// Maximum L'Hôpital iterations to prevent infinite loops.
const MAX_LHOPITAL: usize = 5;

/// Maximum nesting depth for the compositional rule.
const MAX_COMPOSE_DEPTH: usize = 48;

/// Name of the dummy used for the `x = a ± 1/w` substitution.
const LIM_DUMMY: &str = "__lim_w";

/// The direction from which a limit point is approached.
///
/// ```
/// use symplex::prelude::*;
///
/// let ctx = Context::new();
/// let x = ctx.symbol("x");
/// let f = 1 / &x;
/// assert_eq!(format!("{}", f.limit_right(&x, &ctx.int(0))), "oo");
/// assert_eq!(format!("{}", f.limit_left(&x, &ctx.int(0))), "-oo");
/// // The two-sided limit does not exist:
/// assert!(f.limit(&x, &ctx.int(0)).has_unevaluated());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Direction {
    /// Approach from below: `x → a⁻` (`x < a`).
    Left,
    /// Approach from above: `x → a⁺` (`x > a`).
    Right,
    /// Two-sided limit (the default). Both one-sided limits must exist and
    /// agree; otherwise the limit is reported as non-existent.
    #[default]
    Both,
}

/// The unevaluated limit of `expr` as `var → point` from the side `dir`.
///
/// The two-sided limit is `Limit(expr, var, point)`.  A one-sided limit at
/// a finite point is the same node with the open ray of approach in its
/// third slot instead of the point: `Limit(expr, var, (-oo, point))` from
/// the left, `Limit(expr, var, (point, oo))` from the right — the limit of
/// `expr` along that ray at its finite end.  So the three are different
/// nodes, and everything that treats the third slot as an expression of
/// the outer scope (substitution, differentiation under the limit, the
/// binder tables, the sort key, the JSON tree) keeps the side without
/// knowing of it.  [`limit_approach`] reads the slot; the printer writes
/// `Limit(expr, var, point, left)` / `…, right)` and the parser reads it.
/// No public point is an interval (a point is a numeric expression), so
/// the encoding takes no meaning away.  At `±∞` (and at `zoo`, `nan`)
/// there is one way of approach and the node is the two-sided one.
///
/// Up to 0.60.0 the node had nowhere to keep the side: where the engine
/// could not evaluate, `limit_left`, `limit_right` and `limit` returned
/// one and the same node, so `left == right` and `left − right` was `0`
/// (`abs(x)/x*Sum(1/k^(x + 2), k, 1, oo)` at 0: the values are `∓ζ(2)`).
pub(crate) fn unevaluated_limit(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    dir: Direction,
) -> ExprId {
    let slot = match dir {
        Direction::Both => point,
        // `±∞`, `zoo`, `nan`: one way of approach.
        _ if ValueClass::special_atom(arena, point).is_some() => point,
        Direction::Left => {
            let lo = arena.neg_infinity;
            arena.interval(lo, point, crate::base::interval::IntervalKind::Open)
        }
        Direction::Right => {
            let hi = arena.infinity;
            arena.interval(point, hi, crate::base::interval::IntervalKind::Open)
        }
    };
    arena.intern(ExprNode::Limit(expr, var, slot))
}

/// The point and the side that the third slot of a `Limit` node stands
/// for (see [`unevaluated_limit`]): `(point, Left)` for the ray `(-oo,
/// point)`, `(point, Right)` for `(point, oo)`, and `(slot, Both)` for
/// anything else.
pub(crate) fn limit_approach(arena: &Arena, slot: ExprId) -> (ExprId, Direction) {
    if let ExprNode::Interval(lo, hi, crate::base::interval::IntervalKind::Open) = *arena.node(slot)
    {
        let atom = |e: ExprId| ValueClass::special_atom(arena, e);
        if atom(lo) == Some(ValueClass::NegInf) && atom(hi).is_none() {
            return (hi, Direction::Left);
        }
        if atom(hi) == Some(ValueClass::PosInf) && atom(lo).is_none() {
            return (lo, Direction::Right);
        }
    }
    (slot, Direction::Both)
}

fn fail(reason: impl Into<String>) -> SymplexError {
    SymplexError::computation_failed("limit", reason)
}

// ═══════════════════════════════════════════════════════════════════════════
// Limit values: finite constants and infinities with a direction
// ═══════════════════════════════════════════════════════════════════════════
//
// An infinite limit of a complex-valued function is written as the values
// at infinities are (0.41): `±oo + i·b` when `Re f → ±∞` and `Im f → b`
// (`ln(−x) → oo + iπ`), `±I·oo + a` when `Im f → ±∞` and `Re f → a`, and
// `c·oo` for any other direction `c/|c|` of `f` (`e^{x + 2i} → e^{2i}·oo`),
// which claims nothing about a finite part.  A plain `±oo` (`±I·oo`) is
// also the value when the perpendicular component diverges more slowly
// than the parallel one (`x + i√x → oo`): such a value is *weak*, and
// the rules that need the perpendicular component (`exp`, `ln` at `−∞`)
// refuse it.  Up to 0.41 every infinite limit was `±oo`: `limit(x − i, x,
// ∞)` was `oo` while `subs` gave `oo − I`, `e^{x + 2i}` tended to `oo`.

/// A computed limit value; `weak` marks an infinity on an axis whose
/// perpendicular component is known to diverge (see above).
#[derive(Clone, Copy, Debug)]
struct LimVal {
    value: ExprId,
    weak: bool,
}

impl LimVal {
    fn exact(value: ExprId) -> Self {
        LimVal { value, weak: false }
    }
}

/// The direction of an infinite value `d·∞`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Axis {
    RealPos,
    RealNeg,
    ImagPos,
    ImagNeg,
    Other,
}

/// An infinite limit `d·∞ + o`: `|f| → ∞` and `f/|f| → d/|d|`; on an axis,
/// `offset` is a constant whose component perpendicular to the axis is the
/// limit of `f`'s (`None`: that component diverges, or off the axes).
#[derive(Clone, Copy, Debug)]
struct Infinite {
    dir: ExprId,
    axis: Axis,
    offset: Option<ExprId>,
}

enum Kind {
    Finite(ExprId),
    Infinite(Infinite),
}

/// The approach `var → point` (from `dir`).
#[derive(Clone, Copy)]
struct Approach {
    var: ExprId,
    point: ExprId,
    dir: Direction,
}

/// The direction factor of an infinite term `±oo`, `c·oo`, `c·(−oo)`.
fn infinite_term_dir(arena: &mut Arena, t: ExprId) -> Option<ExprId> {
    let (inf, ninf) = (arena.infinity(), arena.neg_infinity());
    if t == inf {
        return Some(arena.one());
    }
    if t == ninf {
        return Some(arena.neg_one());
    }
    match arena.node(t).clone() {
        ExprNode::Neg(a) => {
            let d = infinite_term_dir(arena, a)?;
            Some(arena.neg(d))
        }
        ExprNode::Mul(cs) => {
            let mut sign = 0;
            let mut others: Vec<ExprId> = Vec::with_capacity(cs.len());
            for c in cs {
                if c == inf || c == ninf {
                    if sign != 0 {
                        return None;
                    }
                    sign = if c == inf { 1 } else { -1 };
                } else if contains_singular_atom(arena, c) {
                    return None;
                } else {
                    others.push(c);
                }
            }
            if sign == 0 {
                return None;
            }
            let d = arena.mul(&others);
            Some(if sign > 0 { d } else { arena.neg(d) })
        }
        _ => None,
    }
}

/// `(d, o)` for a value `d·∞ + o`; `None` for a finite value (or a
/// malformed one).
fn split_infinite(arena: &mut Arena, v: ExprId) -> Option<(ExprId, ExprId)> {
    if let Some(d) = infinite_term_dir(arena, v) {
        return Some((d, arena.zero()));
    }
    let ExprNode::Add(cs) = arena.node(v).clone() else {
        return None;
    };
    let mut dir = None;
    let mut rest: Vec<ExprId> = Vec::with_capacity(cs.len());
    for c in cs {
        if let Some(d) = infinite_term_dir(arena, c) {
            if dir.is_some() {
                return None;
            }
            dir = Some(d);
        } else if contains_singular_atom(arena, c) {
            return None;
        } else {
            rest.push(c);
        }
    }
    let d = dir?;
    Some((d, arena.add(&rest)))
}

/// Is `v` an infinity written with a direction or a finite part (`oo + c`,
/// `c·oo`, `c·oo + d`, finite `c ≠ 0`, `d`)?  (The structural test of
/// [`split_infinite`], without building nodes.)
fn is_infinite_form(arena: &Arena, v: ExprId) -> bool {
    let (inf, ninf) = (arena.infinity(), arena.neg_infinity());
    let term = |t: ExprId| -> bool {
        let t = match arena.node(t) {
            ExprNode::Neg(a) => *a,
            _ => t,
        };
        if t == inf || t == ninf {
            return true;
        }
        let ExprNode::Mul(cs) = arena.node(t) else {
            return false;
        };
        let infinite = cs.iter().filter(|&&c| c == inf || c == ninf).count();
        infinite == 1
            && cs
                .iter()
                .all(|&c| c == inf || c == ninf || !contains_singular_atom(arena, c))
    };
    if term(v) {
        return true;
    }
    let ExprNode::Add(cs) = arena.node(v) else {
        return false;
    };
    let infinite = cs.iter().filter(|&&c| term(c)).count();
    infinite == 1
        && cs
            .iter()
            .all(|&c| term(c) || !contains_singular_atom(arena, c))
}

/// Real and imaginary parts of a constant, when exactly known.
fn const_parts(arena: &mut Arena, c: ExprId) -> Option<(ExprId, ExprId)> {
    if arena.as_num(c).is_some() {
        return Some((c, arena.zero()));
    }
    let p = crate::base::complex::decompose(arena, c);
    if !p.exact {
        // A real constant the decomposition does not see through
        // (`cosh(acos 4) = cos(acosh 4)`), certified numerically.
        let mut reals = crate::base::assumptions::AssumptionCache::new();
        return (Truth::from(crate::transforms::realness::constant_realness_as_declared(
            arena,
            c,
            NUMERIC_SIGN_DIGITS,
            &mut reals,
        ))
        .is_true())
        .then(|| (c, arena.zero()));
    }
    let re = crate::transforms::eval::eval(arena, p.re);
    let im = crate::transforms::eval::eval(arena, p.im);
    Some((re, im))
}

/// The axis of a direction constant `d`, from the signs of its parts.
fn direction_axis(arena: &mut Arena, d: ExprId) -> Option<Axis> {
    let (re, im) = const_parts(arena, d)?;
    let sr = const_sign(arena, re)?;
    let si = const_sign(arena, im)?;
    Some(match (sr, si) {
        (0, 0) => return None,
        (s, 0) => {
            if s > 0 {
                Axis::RealPos
            } else {
                Axis::RealNeg
            }
        }
        (0, s) => {
            if s > 0 {
                Axis::ImagPos
            } else {
                Axis::ImagNeg
            }
        }
        _ => Axis::Other,
    })
}

/// The signs (`−1`, `0`, `1`) of the real and imaginary parts of a
/// constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PartSigns {
    pub(crate) re: i32,
    pub(crate) im: i32,
}

/// The signs of the real and imaginary parts of a constant `d`, when both
/// are certified (the direction of Gruntz's directed infinities,
/// `gruntz::directed_infinity`).  A part whose sign is not decided is 0
/// when `eval`'s exact realness tests prove it ([`part_vanishes`]).
pub(crate) fn direction_signs(arena: &mut Arena, d: ExprId) -> Option<PartSigns> {
    if let Some((re, im)) = const_parts(arena, d) {
        let re = const_sign(arena, re).or_else(|| part_vanishes(arena, d, false).then_some(0));
        let im = const_sign(arena, im).or_else(|| part_vanishes(arena, d, true).then_some(0));
        if let (Some(re), Some(im)) = (re, im) {
            return Some(PartSigns { re, im });
        }
    }
    // Off both axes by its certified digits (`−(−1)^{4/3}`, which the exact
    // decomposition does not see through): both parts clearly non-zero (a
    // part negligible next to the other is `0.0` in `evalf_complex64`).
    if !crate::base::walk::free_symbols(arena, d).is_empty()
        || crate::base::walk::has_unevaluated(arena, d)
    {
        return None;
    }
    let z = crate::transforms::evalf::evalf_complex64(arena, d).ok()?;
    let tiny = 1e-12 * z.norm();
    let sign = |v: f64| if v > 0.0 { 1 } else { -1 };
    (z.norm().is_finite() && z.re.abs() > tiny && z.im.abs() > tiny).then(|| PartSigns {
        re: sign(z.re),
        im: sign(z.im),
    })
}

/// Is the imaginary part of the constant `d` (`imaginary`), or its real
/// part, exactly 0: `d` (or `i·d`) proved real by the exact tests of `eval`
/// ([`constant_facts`](crate::transforms::eval::constant_facts): the
/// conjugation test over radicals and roots of unity, the minimal
/// polynomial)?  The written-out part of a real radical constant cancels
/// only exactly, so its value is only zero to the precision reached, which
/// gives no sign ([`numeric_sign`]): the coefficient `−i·√(2i − 1)·√(2i +
/// 1) = √5` of `1/(acosh(2i + ix) − acosh(2i))` at `0⁺`.
fn part_vanishes(arena: &mut Arena, d: ExprId, imaginary: bool) -> bool {
    use crate::base::assumptions::Props;
    let target = if imaginary {
        d
    } else {
        let i = arena.i_unit();
        arena.mul(&[i, d])
    };
    Truth::from(crate::transforms::eval::constant_facts(arena, target).query(Props::REAL)).is_true()
}

/// The kind of a computed limit value (`None` for a malformed one).
fn kind_of(arena: &mut Arena, lv: LimVal) -> Option<Kind> {
    let v = lv.value;
    if !contains_singular_atom(arena, v) {
        return Some(Kind::Finite(v));
    }
    let (dir, offset) = split_infinite(arena, v)?;
    let axis = direction_axis(arena, dir)?;
    let offset = if lv.weak || axis == Axis::Other {
        None
    } else {
        Some(offset)
    };
    Some(Kind::Infinite(Infinite { dir, axis, offset }))
}

/// The value of an infinite limit (see the section comment); `None` when
/// it is not a valid limit value.
fn infinite_value(arena: &mut Arena, inf: Infinite, var: ExprId) -> Option<LimVal> {
    let oo = arena.infinity();
    let i = arena.i_unit();
    let base = match inf.axis {
        Axis::RealPos => oo,
        Axis::RealNeg => arena.neg_infinity(),
        Axis::ImagPos => arena.mul(&[i, oo]),
        Axis::ImagNeg => {
            let ni = arena.neg(i);
            arena.mul(&[ni, oo])
        }
        Axis::Other => arena.mul(&[inf.dir, oo]),
    };
    // Only the perpendicular component of the offset counts (`oo + c`
    // absorbs a real `c` itself, but not a real part it cannot see:
    // `ln(3 + i) − ln(3 − i)` is `2i·atan(1/3)`).
    let without_arg = |arena: &Arena, e: ExprId| {
        !crate::base::walk::post_order_ids(arena, e)
            .into_iter()
            .any(|id| {
                matches!(
                    arena.node(id),
                    ExprNode::Arg(_) | ExprNode::Re(_) | ExprNode::Im(_)
                )
            })
    };
    let value = match (inf.axis, inf.offset) {
        (Axis::Other, _) | (_, None) => base,
        (Axis::RealPos | Axis::RealNeg, Some(o)) => {
            let perp = match const_parts(arena, o) {
                Some((_, im)) if without_arg(arena, im) => {
                    let p = arena.mul(&[i, im]);
                    crate::transforms::eval::eval(arena, p)
                }
                _ => o,
            };
            // The shorter of the two spellings.
            let size = |arena: &Arena, e: ExprId| {
                crate::transforms::pattern::tree_size_capped(arena, e, MAX_EXPAND_SIZE)
            };
            let o = if size(arena, perp) <= size(arena, o) {
                perp
            } else {
                o
            };
            arena.add(&[base, o])
        }
        (_, Some(o)) => {
            let re = match const_parts(arena, o) {
                Some((re, _)) if without_arg(arena, re) => re,
                _ => o,
            };
            arena.add(&[base, re])
        }
    };
    let value = crate::transforms::eval::eval(arena, value);
    let weak = inf.offset.is_none() && inf.axis != Axis::Other;
    is_valid_limit_value(arena, value, var).then_some(LimVal { value, weak })
}

/// The principal argument of a direction constant, when known exactly
/// (`arg(e^{2i}) = 2`, `arg(1 + i) = π/4`).
fn const_arg(arena: &mut Arena, d: ExprId) -> Option<ExprId> {
    let a = arena.arg(d);
    let a = crate::transforms::eval::eval(arena, a);
    let opaque = crate::base::walk::post_order_ids(arena, a)
        .into_iter()
        .any(|id| matches!(arena.node(id), ExprNode::Arg(_)));
    if !opaque {
        return Some(a);
    }
    // `r·e^{iθ}` with `r > 0` and `−π < θ < π`.
    let factors: Vec<ExprId> = match arena.node(d) {
        ExprNode::Mul(cs) => cs.to_vec(),
        _ => vec![d],
    };
    let mut theta = None;
    for f in factors {
        match arena.node(f).clone() {
            ExprNode::Exp(w) if theta.is_none() => {
                let (re, im) = const_parts(arena, w)?;
                if !arena.is_zero_structural(re) {
                    return None;
                }
                theta = Some(im);
            }
            _ => {
                if const_sign(arena, f) != Some(1) {
                    return None;
                }
            }
        }
    }
    let theta = theta?;
    let v = crate::transforms::evalf::evalf_f64(arena, theta).ok()?;
    // Certified inside `(−π, π)` by a margin far above the error; nearer
    // `±π`, undecided.
    (v.abs() < std::f64::consts::PI - 1e-9).then_some(theta)
}

/// `d/|d|`, the value of `sign` at the infinity `d·∞`; `None` when `|d|`
/// is not shown nonzero (a direction that is 0 is no direction).
fn unit_direction(arena: &mut Arena, d: ExprId) -> Option<ExprId> {
    let a = arena.abs(d);
    let a = ZeroDecision::decide(arena, a).nonzero()?;
    let q = div_by(arena, d, a);
    Some(crate::transforms::eval::eval(arena, q))
}

/// Is `g` real for every `var` near the limit point along the approach?
/// (`x → ∞` along the positive reals, `a±` from the side; other symbols
/// keep their assumptions: an unassumed one is complex.)
fn eventually_real(arena: &mut Arena, g: ExprId, ap: &Approach) -> bool {
    if !crate::base::walk::contains(arena, g, ap.var) {
        let mut cache = crate::base::assumptions::AssumptionCache::new();
        return Truth::from(cache.query(arena, g, crate::base::assumptions::Props::REAL)).is_true();
    }
    let t = arena.positive_symbol("__lim_r");
    for &right in approach_sides(ap.dir) {
        let sub = approach_substitute(arena, ap, t, right);
        let e = crate::transforms::subs::subs(arena, g, ap.var, sub);
        let e = crate::transforms::eval::eval(arena, e);
        if !crate::calculus::gruntz::eventually_real_at_inf(arena, e, t) {
            return false;
        }
    }
    true
}

/// [`eventually_real`] with the parameters (symbols without declared
/// assumptions) read generically, as real: `⌊·⌋`, `⌈·⌉` and `H` have no
/// value off the reals, so `⌊1/2 + i·x⌋` has no limit at 0, while
/// `⌊1/2 + x·y⌋` is `0` for a generic `y`.
fn eventually_real_generic(arena: &mut Arena, g: ExprId, ap: &Approach) -> bool {
    let t = arena.positive_symbol("__lim_r");
    for &right in approach_sides(ap.dir) {
        let sub = approach_substitute(arena, ap, t, right);
        let e = crate::transforms::subs::subs(arena, g, ap.var, sub);
        let e = crate::transforms::eval::eval(arena, e);
        if !crate::calculus::gruntz::real_for_generic_parameters_at_inf(arena, e, t) {
            return false;
        }
    }
    true
}

/// The eventual sign of `g` near the limit point along the approach (the
/// same from every side approached), `None` when undecided.
fn eventual_sign_along(arena: &mut Arena, g: ExprId, ap: &Approach) -> Option<i32> {
    let t = arena.positive_symbol("__lim_r");
    let mut sign = None;
    for &right in approach_sides(ap.dir) {
        let sub = approach_substitute(arena, ap, t, right);
        let e = crate::transforms::subs::subs(arena, g, ap.var, sub);
        let e = crate::transforms::eval::eval(arena, e);
        let s = crate::calculus::gruntz::eventual_sign_at_inf(arena, e, t)?;
        if sign.is_some_and(|p| p != s) {
            return None;
        }
        sign = Some(s);
    }
    sign
}

/// The imaginary part of a constant offset, when exactly known.
fn offset_im(arena: &mut Arena, o: ExprId) -> Option<ExprId> {
    const_parts(arena, o).map(|(_, im)| im)
}

/// The eventual sign of `Im g` for an infinite `g` (`None`: unknown).
fn im_sign_of(arena: &mut Arena, inf: &Infinite) -> Option<i32> {
    match inf.axis {
        Axis::ImagPos => Some(1),
        Axis::ImagNeg => Some(-1),
        Axis::Other => {
            let (_, im) = const_parts(arena, inf.dir)?;
            const_sign(arena, im)
        }
        Axis::RealPos | Axis::RealNeg => {
            let b = offset_im(arena, inf.offset?)?;
            const_sign(arena, b).filter(|&s| s != 0)
        }
    }
}

/// The eventual sign of `Re g` for an infinite `g` (`None`: unknown).
fn re_sign_of(arena: &mut Arena, inf: &Infinite) -> Option<i32> {
    match inf.axis {
        Axis::RealPos => Some(1),
        Axis::RealNeg => Some(-1),
        Axis::Other => {
            let (re, _) = const_parts(arena, inf.dir)?;
            const_sign(arena, re)
        }
        Axis::ImagPos | Axis::ImagNeg => {
            let (a, _) = const_parts(arena, inf.offset?)?;
            const_sign(arena, a).filter(|&s| s != 0)
        }
    }
}

/// `var` near the limit point as an expression in the positive dummy `t →
/// ∞`: `t`, `−t`, or `a ± 1/t`.
fn approach_substitute(arena: &mut Arena, ap: &Approach, t: ExprId, right: bool) -> ExprId {
    if ValueClass::special_atom(arena, ap.point) == Some(ValueClass::PosInf) {
        t
    } else if ValueClass::special_atom(arena, ap.point) == Some(ValueClass::NegInf) {
        arena.neg(t)
    } else {
        // `1/t` of the dummy symbol: a function of it, not a value.
        let one = arena.one();
        let inv = arena.div(one, t);
        let shift = if right { inv } else { arena.neg(inv) };
        arena.add(&[ap.point, shift])
    }
}

/// The sides an approach comes from (`true`: from the right).
fn approach_sides(dir: Direction) -> &'static [bool] {
    match dir {
        Direction::Right => &[true],
        Direction::Left => &[false],
        Direction::Both => &[true, false],
    }
}

/// Is the real part of `g` identically zero near the limit point (`g =
/// i·h` with `h` real there)?
fn real_part_vanishes(arena: &mut Arena, g: ExprId, ap: &Approach) -> bool {
    let t = arena.positive_symbol("__lim_r");
    for &right in approach_sides(ap.dir) {
        let sub = approach_substitute(arena, ap, t, right);
        let e = crate::transforms::subs::subs(arena, g, ap.var, sub);
        let e = crate::transforms::eval::eval(arena, e);
        let p = crate::base::complex::decompose(arena, e);
        if !p.exact {
            return false;
        }
        let re = crate::transforms::eval::eval(arena, p.re);
        if !arena.is_zero_structural(re) {
            return false;
        }
    }
    true
}

// ═══════════════════════════════════════════════════════════════════════════
// Entry points
// ═══════════════════════════════════════════════════════════════════════════

/// Compute the two-sided limit of `expr` as `var` approaches `point`, for
/// generic values of any other symbols (see [`limit_dir_generic`]).
pub(crate) fn limit(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
) -> Result<ExprId, SymplexError> {
    limit_dir_generic(arena, expr, var, point, Direction::Both)
}

/// Compute the limit of `expr` as `var` approaches `point` from `dir`.
///
/// Returns `Err` when the limit does not exist (e.g. the one-sided limits
/// differ, or the expression oscillates) or cannot be determined.  With
/// one free parameter, the values of it that make a coefficient vanish are
/// checked and get their own `Piecewise` case when the limit differs there
/// ([`guard_degenerate_parameters`]); the internal callers use
/// [`limit_dir_generic`].
pub(crate) fn limit_dir(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    dir: Direction,
) -> Result<ExprId, SymplexError> {
    let generic = generic_limit(arena, expr, var, point, dir);
    // A constant power `0^e` of undecided sign is no generic constant: the
    // cases of `re e` confirm the generic limit or replace it.
    let confirmed = generic.as_ref().ok().copied();
    if let Some(r) = limit_by_zero_power_cases(arena, expr, var, point, dir, confirmed) {
        return r;
    }
    let (value, steps) = match generic {
        Ok(v) => (v, Vec::new()),
        Err(e) => generic_step_value(arena, expr, var, point, dir).ok_or(e)?,
    };
    let guarded = guard_degenerate_parameters(arena, expr, var, point, dir, value);
    Ok(with_step_conditions(arena, guarded, value, &steps))
}

/// The limit of `expr` where it is known for a part of the parameters only,
/// with the conditions:
///
/// * the value at the finite `point` when `expr` is continuous there
///   for generic values of its parameters, with `H` and `sign` read at an
///   argument nonzero for generic parameters ([`StepArguments::Generic`]),
///   and those arguments' values at the point: `H(x + y)` at `0` is `H(y)`
///   where `y ≠ 0` ([`with_step_conditions`]; the case `y = 0` is
///   [`guard_degenerate_parameters`]'s);
/// * the same with a function off its poles on a part of the parameters
///   only ([`TabulatedPole::Region`]): `Γ(⌊y⌋ − 3 + x)` at `0` is `Γ(⌊y⌋ − 3)`
///   where `⌊y⌋ − 3 > 0`;
/// * `c·g + d` for constants `c`, `d` that have a value there only
///   (`Γ(⌊y⌋)·sin(x)/x`), or a `c` that is 0 on a region and an infinite
///   limit of `g` (`x·⌊y⌋` at `∞` is `sign(⌊y⌋)·∞` where `⌊y⌋ ≠ 0`), from the
///   limit of `g`.
///
/// The generic engines read `H(y)` as
/// a coefficient that may vanish on a region (it is no leading term), so
/// up to 0.57 they refused such limits (0.55: `Piecewise((H(y), y ≠ 0))`);
/// a step is never read so for an internal limit (`limit_dir_generic`:
/// the Taylor coefficients of the differentiation fallback, a leading
/// term).
fn generic_step_value(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    dir: Direction,
) -> Option<(ExprId, Vec<PoleCondition>)> {
    // An expression holding an infinity is the generic engines'
    // (`infinite_constant_limit`).
    if crate::base::value_class::holds_special_atom(arena, expr) {
        return None;
    }
    let mut steps = Vec::new();
    if !valueless_parts(arena, expr, var, &mut steps) {
        return None;
    }
    let constants_conditional = !steps.is_empty();
    if !crate::base::value_class::holds_special_atom(arena, point) {
        let directional = has_directional_nodes(arena, expr, var);
        let value =
            substitute_continuous(arena, expr, var, point, StepArguments::Generic, &mut steps)
                .filter(|&v| !min_max_off_the_real_line(arena, v))
                .filter(|&v| is_finite_limit_value(arena, v, var));
        // (without a condition the value is one the generic engines refused)
        if let Some(v) = value
            && (directional || !steps.is_empty())
        {
            return Some((v, steps));
        }
    }
    // `c·g`, `g + d`: the constants taken off the outside.
    let mut g = expr;
    let mut outer: Vec<(bool, ExprId)> = Vec::new();
    while let ExprNode::Add(children) | ExprNode::Mul(children) = arena.node(g).clone() {
        let (consts, deps) = split_by_var(arena, &children, var);
        if consts.is_empty() || deps.is_empty() {
            break;
        }
        if matches!(arena.node(g), ExprNode::Add(_)) {
            outer.push((true, arena.add(&consts)));
            g = arena.add(&deps);
        } else {
            outer.push((false, arena.mul(&consts)));
            g = arena.mul(&deps);
        }
    }
    let mut stepped = false;
    for &(sum, c) in &outer {
        stepped |= !sum && place_may_be_zero(arena, c);
    }
    if outer.is_empty() || !(constants_conditional || stepped) {
        return None;
    }
    steps.clear();
    valueless_parts(arena, expr, var, &mut steps);
    let mut v = limit_val(arena, g, var, point, dir, 0).ok()?;
    for (sum, c) in outer.into_iter().rev() {
        v = match (sum, kind_of(arena, v)) {
            (true, Some(Kind::Finite(l))) => LimVal::exact(arena.add(&[c, l])),
            // (`c` is finite under the conditions; the canonical `0/⌊y⌋` is a
            // `Piecewise` of its own)
            (false, Some(Kind::Finite(l))) if arena.is_zero_structural(l) => LimVal::exact(l),
            (false, Some(Kind::Finite(l))) => LimVal::exact(arena.mul(&[c, l])),
            (true, Some(Kind::Infinite(inf))) => {
                let offset = inf.offset.map(|o| arena.add(&[o, c]));
                infinite_value(arena, Infinite { offset, ..inf }, var)?
            }
            (true, None) => parametric_plus(arena, v, c, var)?,
            // A factor 0 on a region of its parameters: `sign(c)·∞` off it
            // (`x·⌊y⌋` at `∞` where `⌊y⌋ ≠ 0`), and `c` times the
            // perpendicular part, whatever the axis of `c`.
            (false, Some(Kind::Infinite(inf))) => {
                if place_may_be_zero(arena, c) {
                    steps.extend(nonzero_conditions(arena, c)?);
                }
                let (unit, perp) = unit_and_perpendicular(arena, inf)?;
                LimVal::exact(scaled_direction(arena, unit, perp, c))
            }
            (false, None) => return None,
        };
    }
    let v = crate::transforms::eval::eval(arena, v.value);
    is_valid_limit_value(arena, v, var).then_some((v, steps))
}

/// Has `v` a `min` or `max` with an argument that is not real?  They have no
/// value there (`min(x + ln i, H(x − y), 1)` is undefined for every `x`).
fn min_max_off_the_real_line(arena: &Arena, v: ExprId) -> bool {
    crate::base::walk::post_order_ids(arena, v)
        .into_iter()
        .any(|id| match arena.node(id) {
            ExprNode::Min(args) | ExprNode::Max(args) => {
                args.iter().any(|&a| !inner_known_real(arena, a))
            }
            _ => false,
        })
}

/// The value `v` without the conditions of its factors and terms that hold on
/// a region of the parameters only, those added to `steps`: the canonical
/// `0/sin(max(0, y))` is `Piecewise((0, |sin(max(0, y))| > 0), (nan, True))`, and
/// the limit is 0 where `sin(max(0, y)) ≠ 0`.  `None` for a condition of
/// another form (a step itself: `x/max(x, y)`) or deeper inside `v`.
fn guards_as_conditions(
    arena: &mut Arena,
    v: ExprId,
    steps: &mut Vec<PoleCondition>,
) -> Option<ExprId> {
    use crate::base::canon::{defined_on_a_region, may_lack_value, without_guards};
    if !may_lack_value(arena, v) {
        return Some(v);
    }
    let plain = without_guards(arena, v);
    if may_lack_value(arena, plain) {
        return None;
    }
    for id in crate::base::walk::post_order_ids(arena, v) {
        let Some(p) = defined_on_a_region(arena, id) else {
            continue;
        };
        let parts: Vec<ExprId> = match arena.node(p.condition) {
            ExprNode::And(parts) => parts.to_vec(),
            _ => vec![p.condition],
        };
        for part in parts {
            let nonzero = match *arena.node(part) {
                ExprNode::Gt(m, zero) if arena.is_zero_structural(zero) => match *arena.node(m) {
                    ExprNode::Abs(u) => u,
                    _ => return None,
                },
                _ => return None,
            };
            // A step itself as a divisor stays refused: `x/min(y, x)` is 1 for
            // `y > 0`, and `min(y, 0) ≠ 0` may hold nowhere (`y > 1`).
            if crate::base::canon::may_vanish_on_a_region(arena, nonzero)
                || min_max_off_the_real_line(arena, nonzero)
            {
                return None;
            }
            let step = PoleCondition::Nonzero(nonzero);
            if !steps.contains(&step) {
                steps.push(step);
            }
        }
    }
    Some(plain)
}

/// `guarded` (the limit `value` after [`guard_degenerate_parameters`]) with
/// `value` claimed only where each of the `steps` holds (the arguments of `H`
/// and `sign` read by [`generic_step_value`], at the point, are nonzero, a
/// function is off its poles): the
/// condition of continuity, also where the guard does not look (two
/// parameters, `H(x + y)` at `1`, whose jump is at `y = −1`).  The guard's
/// own cases come first.
fn with_step_conditions(
    arena: &mut Arena,
    guarded: ExprId,
    value: ExprId,
    steps: &[PoleCondition],
) -> ExprId {
    if steps.is_empty() {
        return guarded;
    }
    let closed = whole_beta_integrals(arena, value, steps);
    // (without a guard of its own the limit is the value)
    let guarded = if guarded == value { closed } else { guarded };
    let zero = arena.zero;
    let mut conds: Vec<ExprId> = Vec::with_capacity(steps.len() + 1);
    for &step in steps {
        let a = match step {
            PoleCondition::Nonzero(a) => a,
            PoleCondition::Positive(a) => {
                conds.push(arena.gt(a, zero));
                continue;
            }
        };
        // `a ≠ 0` as one condition per factor that can vanish: numbers, the
        // named constants, exponentials and negative powers (nonzero where
        // defined) dropped, so `−y/π ≠ 0` is `y ≠ 0`.
        let factors: Vec<ExprId> = match arena.node(a) {
            ExprNode::Mul(fs) => fs.to_vec(),
            _ => vec![a],
        };
        for f in factors {
            let never_zero = NonzeroExpr::structural(arena, f).is_some()
                || match *arena.node(f) {
                    ExprNode::Exp(_) => true,
                    ExprNode::Pow(_, e) => arena.as_num(e).is_some_and(|r| r.is_negative()),
                    _ => false,
                };
            if !never_zero {
                conds.push(arena.ne_(f, zero));
            }
        }
    }
    let mut pairs: Vec<(ExprId, ExprId)> = match arena.node(guarded) {
        ExprNode::Piecewise(ps) if guarded != closed => ps.iter().copied().collect(),
        _ => Vec::new(),
    };
    if let Some(&(v, cond)) = pairs.last()
        && v == value
    {
        pairs.pop();
        match arena.node(cond) {
            ExprNode::And(cs) => conds.extend(cs.iter().copied()),
            _ if cond == arena.bool_true() => {}
            _ => conds.push(cond),
        }
    }
    // (`a > 0` says `a ≠ 0`)
    let positive: Vec<ExprId> = steps
        .iter()
        .filter_map(|s| match *s {
            PoleCondition::Positive(a) => Some(arena.ne_(a, zero)),
            PoleCondition::Nonzero(_) => None,
        })
        .collect();
    conds.retain(|c| !positive.contains(c));
    conds.sort_unstable_by(|&a, &b| arena.canonical_cmp(a, b));
    conds.dedup();
    let cond = arena.and(&conds);
    pairs.push((closed, cond));
    arena.piecewise(&pairs)
}

/// `value` with the closed forms that `eval` takes only for shapes known
/// positive and that the conditions `steps` allow: `B_(0, 1)(a, b)` is `B(a, b)`,
/// its regularised form 1, where each shape is a positive number or stands in
/// a condition `> 0`.
fn whole_beta_integrals(arena: &mut Arena, value: ExprId, steps: &[PoleCondition]) -> ExprId {
    use crate::base::libfn::LibFn;
    let mut result = value;
    for id in crate::base::walk::post_order_ids(arena, value) {
        let ExprNode::Lib(f @ (LibFn::BetaInc | LibFn::BetaIncRegularized), ref args) =
            *arena.node(id)
        else {
            continue;
        };
        let &[a, b, x1, x2] = args.as_slice() else {
            continue;
        };
        if x1 != arena.zero || x2 != arena.one() {
            continue;
        }
        let positive = |arena: &mut Arena, e: ExprId| {
            steps
                .iter()
                .any(|s| matches!(*s, PoleCondition::Positive(p) if p == e))
                || const_sign(arena, e) == Some(1)
        };
        if positive(arena, a) && positive(arena, b) {
            let closed = if f == LibFn::BetaInc {
                arena.beta(a, b)
            } else {
                arena.one()
            };
            result = crate::transforms::subs::subs(arena, result, id, closed);
        }
    }
    result
}

/// [`limit_dir`] for a generic value of every other symbol: a symbolic
/// coefficient is taken to be non-zero (`x²/(a + x²) → 0`), as the
/// definite integrator, the residue and transform code and the series
/// engine expect.  A power `0^e` of undecided sign is no such coefficient
/// (0, 1 or `zoo` by the sign of `re e`): the limit is refused unless every
/// case of it confirms the generic one ([`limit_by_zero_power_cases`]).  Up
/// to 0.61 the internal limit of `x·0^y` at 0 was 0, which holds for `re y >
/// 0` only.
pub(crate) fn limit_dir_generic(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    dir: Direction,
) -> Result<ExprId, SymplexError> {
    let value = generic_limit(arena, expr, var, point, dir)?;
    if crate::base::canon::holds_zero_power(arena, expr)
        && limit_by_zero_power_cases(arena, expr, var, point, dir, Some(value)).is_some()
    {
        return Err(fail("the limit depends on the sign of an exponent of 0"));
    }
    Ok(value)
}

/// [`limit_dir_generic`] with a constant power `0^e` read as a nonzero
/// coefficient too.
fn generic_limit(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    dir: Direction,
) -> Result<ExprId, SymplexError> {
    if !matches!(arena.node(var), ExprNode::Symbol(_)) {
        return Err(SymplexError::invalid_argument(
            "limit",
            "the limit variable must be a symbol",
        ));
    }
    limit_impl(arena, expr, var, point, dir, 0)
}

/// Most parameter values [`guard_degenerate_parameters`] re-examines.
const MAX_DEGENERATE_VALUES: usize = 4;

/// The limit `value` of `expr`, computed for a generic value of its one
/// free parameter `p` (every method treats a symbolic coefficient as
/// non-zero), checked at the values of `p` that make a coefficient vanish:
/// the zeros of the maximal `var`-free sub-expressions containing `p`, and
/// of the `var`-free part of every sum.  Where the limit there differs
/// from `value` evaluated there, the answer becomes a `Piecewise`
/// (`(Lᵥ, p = v)` for a limit found there, and `value` under `p ≠ v` for
/// one that does not exist or cannot be found).  Before, `x²/(a + x²)` at
/// `0` was `0` also for `a = 0` (the limit is `1`), and `(a·x + 1)/(a·x + 2)`
/// at `∞` was `1` also for `a = 0` (it is `1/2`).  A value that is
/// undefined at `p = v` (`1/a`) claims nothing there and is kept.
fn guard_degenerate_parameters(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    dir: Direction,
    value: ExprId,
) -> ExprId {
    let params: Vec<ExprId> = crate::base::walk::free_symbols(arena, expr)
        .into_iter()
        .filter(|&s| s != var)
        .filter(|&s| match arena.node(s) {
            ExprNode::Symbol(sid) => !arena.symbol_name(*sid).starts_with('_'),
            _ => false,
        })
        .collect();
    let [p] = params.as_slice() else {
        return value;
    };
    let p = *p;
    let p_sym = match arena.node(p) {
        ExprNode::Symbol(s) => *s,
        _ => return value,
    };
    // Coefficient-like sub-expressions: maximal var-free subtrees in p, and
    // the var-free part of each sum that depends on var.
    let mut candidates: Vec<ExprId> = Vec::new();
    for id in crate::base::walk::post_order_ids(arena, expr) {
        if !crate::base::walk::contains(arena, id, var) {
            continue;
        }
        let node = arena.node(id).clone();
        let mut free_part: Vec<ExprId> = Vec::new();
        node.for_each_child(|c| {
            if !crate::base::walk::contains(arena, c, var)
                && crate::base::walk::has_free_symbol(arena, c, p_sym)
            {
                candidates.push(c);
                if matches!(node, ExprNode::Add(_)) {
                    free_part.push(c);
                }
            }
        });
        if let ExprNode::Add(children) = &node {
            let constant: Vec<ExprId> = children
                .iter()
                .copied()
                .filter(|&c| !crate::base::walk::contains(arena, c, var))
                .collect();
            if free_part.len() < constant.len() && !free_part.is_empty() {
                let s = arena.add(&constant);
                candidates.push(s);
            }
        }
    }
    candidates.sort_unstable_by(|&a, &b| arena.canonical_cmp(a, b));
    candidates.dedup();
    let mut values: Vec<ExprId> = Vec::new();
    for c in candidates {
        for s in crate::transforms::solve::known_real_roots(arena, c, p) {
            let v = crate::transforms::eval::eval(arena, s);
            if crate::base::walk::free_symbols(arena, v).is_empty()
                && is_finite_limit_value(arena, v, var)
                && !values.contains(&v)
            {
                values.push(v);
            }
        }
        if values.len() >= MAX_DEGENERATE_VALUES {
            break;
        }
    }
    values.truncate(MAX_DEGENERATE_VALUES);
    let mut special: Vec<(ExprId, ExprId)> = Vec::new();
    let mut excluded: Vec<ExprId> = Vec::new();
    for v in values {
        // A value of p the assumptions exclude needs no case.
        let diff = arena.sub(p, v);
        let diff = crate::transforms::eval::eval(arena, diff);
        let mut cache = crate::base::assumptions::AssumptionCache::new();
        if Truth::from(cache.query(arena, diff, crate::base::assumptions::Props::NONZERO)).is_true()
        {
            continue;
        }
        let claimed = crate::transforms::subs::subs(arena, value, p, v);
        let claimed = crate::transforms::eval::eval(arena, claimed);
        if !is_valid_limit_value(arena, claimed, var) {
            continue;
        }
        let at_v = crate::transforms::subs::subs(arena, expr, p, v);
        let at_v = crate::transforms::eval::eval(arena, at_v);
        match limit_impl(arena, at_v, var, point, dir, 1) {
            Ok(actual) if same_value(arena, actual, claimed) => {}
            Ok(actual) => special.push((actual, v)),
            Err(_) => excluded.push(v),
        }
    }
    if special.is_empty() && excluded.is_empty() {
        return value;
    }
    let mut pairs: Vec<(ExprId, ExprId)> = Vec::with_capacity(special.len() + 1);
    for (actual, v) in special {
        let cond = arena.eq_(p, v);
        pairs.push((actual, cond));
    }
    let generic = if excluded.is_empty() {
        arena.bool_true()
    } else {
        let conds: Vec<ExprId> = excluded.iter().map(|&v| arena.ne_(p, v)).collect();
        arena.and(&conds)
    };
    pairs.push((value, generic));
    arena.piecewise(&pairs)
}

fn limit_impl(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    dir: Direction,
    depth: usize,
) -> Result<ExprId, SymplexError> {
    limit_val(arena, expr, var, point, dir, depth).map(|v| v.value)
}

/// [`limit_impl`] with what is known about an infinite value's
/// perpendicular component ([`LimVal`]).
fn limit_val(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    dir: Direction,
    depth: usize,
) -> Result<LimVal, SymplexError> {
    limit_val_parts(arena, expr, var, point, dir, depth, true)
}

/// [`limit_val`]; without `perpendicular`, an infinity on an axis found by
/// the Gruntz algorithm (or the polynomial-degree fallback at `±∞`) is
/// returned weak, without the search for its perpendicular component
/// ([`with_imaginary_part`]), for a caller that uses only its direction
/// (the factors of [`product_of_limits`]).
///
/// The value is checked here, whichever rule found it: one with a function
/// at a pole on a region of the parameters (`Γ(k)` for an integer `k`,
/// `1/(⌊y⌋ − 3)`) is not the limit there ([`holds_valueless_part`]), and is
/// refused.
fn limit_val_parts(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    dir: Direction,
    depth: usize,
    perpendicular: bool,
) -> Result<LimVal, SymplexError> {
    let v = limit_val_unchecked(arena, expr, var, point, dir, depth, perpendicular)?;
    if crate::base::walk::contains(arena, expr, var) && holds_valueless_part(arena, v.value, var) {
        return Err(fail(
            "the value found has a function at a pole for some values of the parameters",
        ));
    }
    Ok(v)
}

/// `expr` with each `Piecewise((v, c), (nan, True))` whose condition holds
/// all the way to the point replaced by `v`: `0·0^x`, `Piecewise((0, re(x) > 0 |
/// x = 0), (nan, True))`, is 0 on its way to `∞` and to 0 from the right.
/// Without it such a part has no value for the engines (a piece `nan`).  A
/// condition the sign of a leading term does not decide (it holds a step:
/// `0/⌊x⌋` is 0 where `⌊x⌋ ≠ 0`) is asked for by limits
/// ([`holds_near_the_point`]).
fn without_decided_guards(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    dir: Direction,
    depth: usize,
) -> ExprId {
    if !crate::base::canon::may_lack_value(arena, expr) {
        return expr;
    }
    let guards: Vec<(ExprId, ExprId, ExprId)> = crate::base::walk::post_order_ids(arena, expr)
        .into_iter()
        .filter_map(|id| {
            crate::base::canon::defined_on_a_region(arena, id).map(|p| (id, p.value, p.condition))
        })
        .filter(|&(_, _, c)| crate::base::walk::contains(arena, c, var))
        .collect();
    let mut result = expr;
    for (id, value, condition) in guards {
        let approach = Approach { var, point, dir };
        let holds = sides(arena, approach)
            .iter()
            .all(|&dir| leading_term_decides(arena, condition, Approach { dir, ..approach }))
            || holds_near_the_point(arena, condition, approach, depth);
        if holds {
            result = arena.subs_structural(result, id, value);
        }
    }
    result
}

/// The one-sided approaches an approach consists of.
fn sides(arena: &Arena, approach: Approach) -> &'static [Direction] {
    match (arena.node(approach.point), approach.dir) {
        (ExprNode::Infinity | ExprNode::NegInfinity, _) => &[Direction::Both],
        (_, Direction::Both) => &[Direction::Right, Direction::Left],
        (_, Direction::Right) => &[Direction::Right],
        (_, Direction::Left) => &[Direction::Left],
    }
}

/// Does `condition` hold all the way to the point from one side, by the signs
/// of leading terms ([`holds_eventually`](crate::calculus::gruntz::holds_eventually),
/// with `x = a ± 1/w`, `w → ∞`)?
fn leading_term_decides(arena: &mut Arena, condition: ExprId, side: Approach) -> bool {
    let w = arena.positive_symbol("__lim_guard");
    let Some(divisor) = NonzeroExpr::variable(arena, w) else {
        return false;
    };
    let small = recip(arena, divisor);
    let at = match (arena.node(side.point), side.dir) {
        (ExprNode::Infinity, _) => w,
        (ExprNode::NegInfinity, _) => arena.neg(w),
        (_, Direction::Left) => arena.sub(side.point, small),
        _ => arena.add(&[side.point, small]),
    };
    let c = crate::transforms::subs::subs(arena, condition, side.var, at);
    let c = crate::transforms::eval::eval(arena, c);
    crate::calculus::gruntz::holds_eventually(arena, c, w).is_true()
}

/// Does `condition`, on the variable alone, hold all the way to the point,
/// as limits prove it: a quantity whose limit is not 0 is not 0 near the
/// point, and one with a positive limit (`∞` included) is positive there.
/// `⌊x⌋ + 1 ≠ 0` holds near `∞` and, from the right, near 0; `⌊x⌋ ≠ 0` does
/// not near `0⁺`, where the limit of `⌊x⌋` is 0.  A conjunction part by part, a
/// disjunction when one of its parts holds; `false` when undecided.
///
/// The limits are those of parts of `condition`, itself a part of the
/// expression whose limit is taken, so the recursion ends.
fn holds_near_the_point(
    arena: &mut Arena,
    condition: ExprId,
    approach: Approach,
    depth: usize,
) -> bool {
    if crate::base::walk::free_symbols(arena, condition)
        .iter()
        .any(|&s| s != approach.var)
    {
        return false;
    }
    let parts: Vec<ExprId> = match arena.node(condition) {
        ExprNode::And(parts) => parts.to_vec(),
        _ => vec![condition],
    };
    sides(arena, approach).iter().all(|&dir| {
        let side = Approach { dir, ..approach };
        parts.iter().all(|&part| {
            let alternatives: Vec<ExprId> = match arena.node(part) {
                ExprNode::Or(alternatives) => alternatives.to_vec(),
                _ => vec![part],
            };
            alternatives
                .into_iter()
                .any(|c| relation_holds_near_the_point(arena, c, side, depth))
        })
    })
}

/// [`holds_near_the_point`] for one relation, from one side.
fn relation_holds_near_the_point(
    arena: &mut Arena,
    relation: ExprId,
    side: Approach,
    depth: usize,
) -> bool {
    let (a, b, order) = match *arena.node(relation) {
        ExprNode::Gt(a, b) | ExprNode::Ge(a, b) => (a, b, true),
        ExprNode::Ne(a, b) => (a, b, false),
        _ => return false,
    };
    // `|u| > 0` says `u ≠ 0`, and so does `|u|·|v| > 0` of both.
    let modulus = |arena: &Arena, e: ExprId| match *arena.node(e) {
        ExprNode::Abs(u) => Some(u),
        _ => None,
    };
    let moduli: Option<Vec<ExprId>> = match arena.node(a) {
        _ if !arena.is_zero_structural(b) => None,
        ExprNode::Mul(factors) => factors.iter().map(|&f| modulus(arena, f)).collect(),
        _ => modulus(arena, a).map(|u| vec![u]),
    };
    if order && moduli.is_none() {
        let d = arena.sub(a, b);
        // (`x + i ≥ 0` is false, whatever the limit)
        if !inner_known_real(arena, d) {
            return false;
        }
        return match one_sided_kind(arena, d, side, depth) {
            Some(Kind::Finite(l)) => const_sign(arena, l).is_some_and(i32::is_positive),
            Some(Kind::Infinite(inf)) => inf.axis == Axis::RealPos,
            None => false,
        };
    }
    // A product is not 0 where none of its factors is, whatever its own
    // limit (`⌊x⌋/x²` at `∞`).
    let mut factors: Vec<ExprId> = Vec::new();
    for u in moduli.unwrap_or_else(|| vec![arena.sub(a, b)]) {
        match arena.node(u) {
            ExprNode::Mul(parts) => factors.extend(parts.iter().copied()),
            _ => factors.push(u),
        }
    }
    let zero = arena.zero;
    factors.into_iter().all(|f| {
        // (`x` at `0⁻` in `x·⌊x⌋ ≠ 0`: a limit 0 that is not taken)
        let nonzero = arena.ne_(f, zero);
        leading_term_decides(arena, nonzero, side)
            || match one_sided_kind(arena, f, side, depth) {
                Some(Kind::Finite(l)) => {
                    Truth::from(crate::poly::algebraic::is_zero_checked(arena, l)).is_false()
                }
                Some(Kind::Infinite(_)) => true,
                None => false,
            }
    })
}

/// The kind of the limit of `e` from one side; `None` when it is not found.
fn one_sided_kind(arena: &mut Arena, e: ExprId, side: Approach, depth: usize) -> Option<Kind> {
    let v = limit_val(arena, e, side.var, side.point, side.dir, depth + 1).ok()?;
    kind_of(arena, v)
}

/// [`limit_val_parts`] before the check of its value.
fn limit_val_unchecked(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    dir: Direction,
    depth: usize,
    perpendicular: bool,
) -> Result<LimVal, SymplexError> {
    let expr = without_decided_guards(arena, expr, var, point, dir, depth);
    // ── Constant expression ─────────────────────────────────────────
    if !crate::base::walk::contains(arena, expr, var) {
        let v = crate::transforms::eval::eval(arena, expr);
        return if is_valid_limit_value(arena, v, var) {
            Ok(LimVal::exact(v))
        } else {
            Err(fail(
                "expression is a constant that is not a valid limit value",
            ))
        };
    }

    if matches!(
        ValueClass::special_atom(arena, point),
        Some(ValueClass::NaN | ValueClass::ComplexInf)
    ) {
        return Err(fail("limit point must be finite or ±∞"));
    }

    // A part without a value at any `x` (`γ(−n, u)`: a pole of `γ` in its
    // order whatever `u`) leaves the expression without one: up to 0.58
    // `limit(x − γ(0, 48), x, ∞)` was `−γ(0, 48) + ∞`.
    if holds_valueless_part(arena, expr, var) {
        return Err(fail("a part of the expression has no value at any point"));
    }

    // A directed infinity `d·∞` (`i·∞`): `var = d·t` with `t → +∞`, as
    // SymPy reads it.  Before, the point was taken for a finite one, and
    // `limit(besselj(1, x), x, i·∞)` failed.
    if ValueClass::special_atom(arena, point)
        .and_then(ValueClass::real_infinity)
        .is_none()
        && is_infinite_form(arena, point)
        && let Some((d, o)) = split_infinite(arena, point)
        && arena.is_zero_structural(o)
        && !crate::base::walk::contains(arena, d, var)
    {
        let t = arena.positive_symbol("__lim_dir_t");
        let dt = arena.mul(&[d, t]);
        let e = crate::transforms::subs::subs(arena, expr, var, dt);
        let e = crate::transforms::eval::eval(arena, e);
        let inf = arena.infinity();
        return limit_val_parts(arena, e, t, inf, Direction::Both, depth + 1, perpendicular);
    }

    if let Some(r) = infinite_constant_limit(arena, expr, var, point, dir) {
        return r.map(LimVal::exact);
    }

    if let Some(sign) = ValueClass::special_atom(arena, point).and_then(ValueClass::real_infinity) {
        let positive = sign == value_class::Sign::Positive;
        return limit_at_infinity_dir(arena, expr, var, positive, depth, perpendicular);
    }

    // ── Finite point ────────────────────────────────────────────────
    tracing::debug!(dir = ?dir, "limit: finite point");

    // (a) Safe direct substitution.
    if let Some(v) = try_direct_substitution(arena, expr, var, point) {
        tracing::debug!("limit: safe direct substitution succeeded");
        return Ok(LimVal::exact(v));
    }

    // (a′) `B(a, b)` at a pole, which the engines do not expand (its
    // derivative stays unevaluated): `Γ(a)·Γ(b)/Γ(a + b)`.
    if let Some(e) = beta_poles_as_gamma(arena, expr, var, point) {
        return limit_val_parts(arena, e, var, point, dir, depth + 1, perpendicular);
    }

    // (b) Compositional rule.
    if depth < MAX_COMPOSE_DEPTH
        && let Some(r) = try_compose(arena, expr, var, point, dir, depth)
    {
        return r;
    }

    // (c) One-sided Gruntz.
    let directional = has_directional_nodes(arena, expr, var);
    match dir {
        Direction::Right | Direction::Left => {
            let right = dir == Direction::Right;
            match one_sided_gruntz(arena, expr, var, point, right, depth, perpendicular) {
                Ok(v) => Ok(v),
                Err(e) => {
                    if directional {
                        return Err(e);
                    }
                    // One-sided fallback: L'Hôpital / series are two-sided
                    // tools, but for expressions built only from analytic
                    // functions a two-sided limit (when it exists) equals
                    // each one-sided limit.
                    analytic_fallback(arena, expr, var, point)
                        .map(LimVal::exact)
                        .map_err(|_| e)
                }
            }
        }
        Direction::Both => {
            let r = one_sided_gruntz(arena, expr, var, point, true, depth, perpendicular);
            let l = one_sided_gruntz(arena, expr, var, point, false, depth, perpendicular);
            match (r, l) {
                (Ok(r), Ok(l)) => {
                    if same_value(arena, r.value, l.value) {
                        if let Some(k) = parametric_direction(arena, r.value)
                            && !single_valued_in(arena, expr, var)
                        {
                            let ap = Approach { var, point, dir };
                            finite_parts_agree(arena, expr, &ap, k, depth)?;
                        }
                        Ok(LimVal {
                            value: r.value,
                            weak: r.weak || l.weak,
                        })
                    } else {
                        let rs = arena.display(r.value).to_string();
                        let ls = arena.display(l.value).to_string();
                        Err(fail(format!(
                            "left and right limits differ: left = {ls}, right = {rs}"
                        )))
                    }
                }
                (Ok(_), Err(e)) | (Err(e), Ok(_)) | (Err(e), Err(_)) => {
                    if directional {
                        return Err(e);
                    }
                    analytic_fallback(arena, expr, var, point)
                        .map(LimVal::exact)
                        .map_err(|_| e)
                }
            }
        }
    }
}

/// Most distinct exponent terms [`limit_by_zero_power_cases`] splits on.
const MAX_ZERO_POWER_TERMS: usize = 2;

/// Is `f` a power `0^e` of the base 0 with an exponent free of `var`?  Its
/// sign the constructors could not decide (they fold the others), so it is
/// 0 for `re e > 0`, 1 at `e = 0`, `zoo` for `re e < 0` and `nan` elsewhere:
/// piecewise in its parameter, not the generic finite nonzero constant the
/// engines take a `var`-free part for.
fn is_constant_zero_power(arena: &Arena, f: ExprId, var: ExprId) -> bool {
    matches!(*arena.node(f), ExprNode::Pow(b, e)
        if arena.is_zero_structural(b) && !crate::base::walk::contains(arena, e, var))
}

/// The limit of an `expr` that depends on `var` and has a constant power
/// `0^e` in it ([`is_constant_zero_power`]), case by case; `None` without
/// such a power, and when the cases confirm the `generic` limit (that of
/// the engines, which take the power for a finite nonzero constant).
///
/// The powers of the first exponent term `t` (`e = c·t` with a rational
/// `c`) take their three values together — `0^(c·t)` is 0, 1, `zoo` for `re
/// t > 0`, `t = 0`, `re t < 0` when `c > 0`, and the reciprocals when `c <
/// 0`; at `t = 0` a symbol `t` is replaced everywhere — and the limit of
/// each case is taken (a further term in the nested call).  A case where
/// the expression is `zoo` or `nan` at every `var` has no limit (`x·zoo`).
/// The generic limit `V` stands when it is the limit of every case (`V`
/// with the case's values is the case's limit, or `zoo`/`nan` where there
/// is none): `limit(sin(x)/x·0^y, x, 0) = 0^y`.  Otherwise the result is
/// `Piecewise((L₊, re(t) > 0), (L₀, Eq(t, 0)), (L₋, 0 > re(t)))` over the
/// cases with a limit, equal values merged; a case whose limit is not
/// found refuses a generic limit (it cannot be confirmed).  Up to 0.58 `limit(x/0^y, x, 0)` and
/// `limit(x·0^y, x, 0)` were 0 (`x·zoo` for `re y > 0`, resp. `< 0`, without
/// a limit), and `limit(x·0^y + 1, x, 0)` was 1.
fn limit_by_zero_power_cases(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    dir: Direction,
    generic: Option<ExprId>,
) -> Option<Result<ExprId, SymplexError>> {
    let zero = arena.zero;
    if !crate::base::walk::contains(arena, expr, zero)
        || !crate::base::walk::contains(arena, expr, var)
    {
        return None;
    }
    let constant_powers = |arena: &Arena, e: ExprId| -> Vec<ExprId> {
        crate::base::walk::post_order_ids(arena, e)
            .into_iter()
            .filter(|&id| is_constant_zero_power(arena, id, var))
            .collect()
    };
    let exponent = |arena: &Arena, power: ExprId| match *arena.node(power) {
        ExprNode::Pow(_, e) => e,
        _ => power,
    };
    let powers = constant_powers(arena, expr);
    let &first = powers.first()?;
    let first_exponent = exponent(arena, first);
    let (_, t) = arena.as_coeff_term(first_exponent);
    let mut terms: Vec<ExprId> = Vec::new();
    for &power in &powers {
        let e = exponent(arena, power);
        let (_, u) = arena.as_coeff_term(e);
        if !terms.contains(&u) {
            terms.push(u);
        }
    }
    // (three limits per term, nested)
    if terms.len() > MAX_ZERO_POWER_TERMS {
        return Some(Err(fail(
            "powers 0^e of several exponents of undecided sign",
        )));
    }
    let (one, zoo) = (arena.one, arena.complex_infinity);
    let symbol = matches!(arena.node(t), ExprNode::Symbol(_));
    // `e` in the case where `0^(c·t)` is `positive` for `c > 0` and
    // `negative` for `c < 0`.
    let in_case = |arena: &mut Arena, e: ExprId, positive: ExprId, negative: ExprId| {
        if symbol && positive == one {
            return crate::transforms::subs::subs(arena, e, t, zero);
        }
        let mut at = e;
        for power in constant_powers(arena, e) {
            let x = exponent(arena, power);
            let (c, u) = arena.as_coeff_term(x);
            if u == t {
                let value = if c.is_positive() { positive } else { negative };
                at = crate::transforms::subs::subs(arena, at, power, value);
            }
        }
        at
    };
    let without_value = |arena: &Arena, v: ExprId| {
        matches!(
            ValueClass::special_atom(arena, v),
            Some(ValueClass::NaN | ValueClass::ComplexInf)
        )
    };
    let re = arena.re(t);
    let cases = [
        (arena.gt(re, zero), zero, zoo),
        (arena.eq_(t, zero), one, one),
        (arena.gt(zero, re), zoo, zero),
    ];
    let mut confirmed = generic.is_some();
    let mut values: Vec<(ExprId, Vec<ExprId>)> = Vec::new();
    for (condition, positive, negative) in cases {
        let at = in_case(arena, expr, positive, negative);
        let limit = if crate::base::walk::contains(arena, at, var) {
            match limit_dir(arena, at, var, point, dir) {
                Ok(l) => Some(l),
                // (without a generic limit to check, the refusal is the
                // caller's)
                Err(e) => return generic.map(|_| Err(e)),
            }
        } else {
            let v = crate::transforms::eval::eval(arena, at);
            if without_value(arena, v) {
                None
            } else if is_valid_limit_value(arena, v, var) {
                Some(v)
            } else {
                return generic.map(|_| {
                    Err(fail(
                        "a case of a power 0^e is a constant that is not a valid limit value",
                    ))
                });
            }
        };
        if let Some(v) = generic
            && confirmed
        {
            let claimed = in_case(arena, v, positive, negative);
            let claimed = crate::transforms::eval::eval(arena, claimed);
            confirmed = match limit {
                Some(l) => same_value(arena, claimed, l),
                None => without_value(arena, claimed),
            };
        }
        let Some(limit) = limit else {
            continue;
        };
        match values.iter_mut().find(|(v, _)| *v == limit) {
            Some((_, conditions)) => conditions.push(condition),
            None => values.push((limit, vec![condition])),
        }
    }
    if confirmed {
        return None;
    }
    if values.is_empty() {
        return Some(Err(fail(
            "no limit for any sign of the exponent of a power 0^e",
        )));
    }
    let pairs: Vec<(ExprId, ExprId)> = values
        .into_iter()
        .map(|(v, mut conditions)| {
            conditions.sort_unstable_by(|&a, &b| arena.canonical_cmp(a, b));
            (v, arena.or(&conditions))
        })
        .collect();
    Some(Ok(arena.piecewise(&pairs)))
}

// ═══════════════════════════════════════════════════════════════════════════
// Infinite constants inside the expression
// ═══════════════════════════════════════════════════════════════════════════

/// `t = c·(±∞)` with `c` free of infinite constants: `Some(±c)`.
fn infinite_term_coefficient(arena: &mut Arena, t: ExprId) -> Option<ExprId> {
    if ValueClass::special_atom(arena, t) == Some(ValueClass::PosInf) {
        return Some(arena.one());
    }
    if ValueClass::special_atom(arena, t) == Some(ValueClass::NegInf) {
        return Some(arena.neg_one());
    }
    let ExprNode::Mul(factors) = arena.node(t).clone() else {
        return None;
    };
    let mut sign = 1i64;
    let mut rest = Vec::with_capacity(factors.len());
    let mut infinities = 0;
    for f in factors {
        if ValueClass::special_atom(arena, f) == Some(ValueClass::PosInf) {
            infinities += 1;
        } else if ValueClass::special_atom(arena, f) == Some(ValueClass::NegInf) {
            infinities += 1;
            sign = -sign;
        } else if crate::base::walk::contains_infinite_constant(arena, f) {
            return None;
        } else {
            rest.push(f);
        }
    }
    if infinities != 1 {
        return None;
    }
    rest.push(arena.int(sign));
    let c = arena.mul(&rest);
    Some(crate::transforms::eval::eval(arena, c))
}

/// The limit of an expression holding an infinite constant, taken
/// pointwise in the extended reals, `f(x)` being for each `x` near the
/// point the value of the expression there: `x − ∞ = −∞` for every `x`,
/// so its limit at `∞` is `−∞` (before: `∞`, from `∞ − ∞` read off the
/// leading terms); `(1 + x)^∞` is `∞` for `x > 0` and `0` for `−1 < x < 0`
/// (before: `1` from both sides).  SymPy leaves all of these unevaluated.
///
/// Handled: `F + c·∞` (`F` free of infinities, finite near the point:
/// `sign(c)·∞` by the eventual sign of `c`), `c·∞`, `b^{±∞}` for a real
/// `b` (by the eventual signs of `b − 1` and `b + 1`), `e^{c·∞}`.  Any
/// other place of an infinite constant is refused.  `None` when `expr` has
/// none.
fn infinite_constant_limit(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    dir: Direction,
) -> Option<Result<ExprId, SymplexError>> {
    if !crate::base::walk::contains_infinite_constant(arena, expr) {
        return None;
    }
    let ap = Approach { var, point, dir };
    let refuse = || Some(Err(fail("an infinite constant inside the expression")));
    // The eventual sign of a coefficient (constant or not).
    let sign_of = |arena: &mut Arena, c: ExprId| -> Option<i32> {
        if crate::base::walk::contains(arena, c, var) {
            if !eventually_real(arena, c, &ap) {
                return None;
            }
            eventual_sign_along(arena, c, &ap)
        } else {
            const_sign(arena, c)
        }
    };
    let signed_infinity = |arena: &mut Arena, s: Option<i32>| match s {
        Some(1) => Some(Ok(arena.infinity())),
        Some(-1) => Some(Ok(arena.neg_infinity())),
        _ => Some(Err(fail(
            "the sign of the coefficient of an infinite constant is unknown",
        ))),
    };
    let node = arena.node(expr).clone();
    match node {
        ExprNode::Add(terms) => {
            let mut coefficient = None;
            for t in terms {
                if !crate::base::walk::contains_infinite_constant(arena, t) {
                    continue;
                }
                if coefficient.is_some() {
                    return refuse();
                }
                match infinite_term_coefficient(arena, t) {
                    Some(c) => coefficient = Some(c),
                    None => return refuse(),
                }
            }
            let c = coefficient?;
            let s = sign_of(arena, c);
            signed_infinity(arena, s)
        }
        ExprNode::Mul(_) => match infinite_term_coefficient(arena, expr) {
            Some(c) => {
                let s = sign_of(arena, c);
                signed_infinity(arena, s)
            }
            None => refuse(),
        },
        ExprNode::Exp(a) => match infinite_term_coefficient(arena, a) {
            Some(c) => match sign_of(arena, c) {
                Some(1) => Some(Ok(arena.infinity())),
                Some(-1) => Some(Ok(arena.zero())),
                _ => refuse(),
            },
            None => refuse(),
        },
        ExprNode::Pow(b, e) if !crate::base::walk::contains_infinite_constant(arena, b) => {
            let up = match ValueClass::special_atom(arena, e).and_then(ValueClass::real_infinity) {
                Some(value_class::Sign::Positive) => true,
                Some(value_class::Sign::Negative) => false,
                None => return refuse(),
            };
            if !eventually_real(arena, b, &ap) {
                return refuse();
            }
            let one = arena.one();
            let bm1 = arena.sub(b, one);
            let bp1 = arena.add(&[b, one]);
            // b > 1: b^∞ = ∞, b^{−∞} = 0; |b| < 1: b^∞ = 0, and
            // b^{−∞} = ∞ for 0 < b < 1 (no direction for b < 0).
            let v = match (sign_of(arena, bm1), sign_of(arena, bp1)) {
                (Some(1), _) if up => arena.infinity(),
                (Some(1), _) => arena.zero(),
                (Some(-1), Some(1)) if up => arena.zero(),
                (Some(-1), Some(1)) if sign_of(arena, b) == Some(1) => arena.infinity(),
                _ => return refuse(),
            };
            Some(Ok(v))
        }
        _ => refuse(),
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Result validation
// ═══════════════════════════════════════════════════════════════════════════

/// A limit value is acceptable when it is a genuine constant: free of the
/// limit variable and of internal dummies, contains no unevaluated nodes,
/// and is neither `NaN` nor complex infinity. `±∞` on their own are fine,
/// and so are infinities with a direction or a finite part (`oo + I·π`,
/// `e^{2i}·oo`, `1 + I·oo`; see [`LimVal`]), but `∞` buried inside another
/// expression (`exp(oo)`, `atan(oo)`) is not.
pub(crate) fn is_valid_limit_value(arena: &Arena, id: ExprId, var: ExprId) -> bool {
    match ValueClass::special_atom(arena, id) {
        Some(ValueClass::NaN | ValueClass::ComplexInf) => return false,
        Some(ValueClass::PosInf | ValueClass::NegInf) => return true,
        _ => {}
    }
    if crate::base::walk::contains(arena, id, var) || contains_dummy(arena, id) {
        return false;
    }
    if crate::base::walk::has_unevaluated(arena, id) {
        return false;
    }
    (!contains_singular_atom(arena, id) || is_infinite_form(arena, id))
        && !contains_hidden_singularity(arena, id)
}

/// A valid limit value that is finite (no `±∞`, and no infinity with a
/// direction or finite part).
pub(crate) fn is_finite_limit_value(arena: &Arena, id: ExprId, var: ExprId) -> bool {
    is_valid_limit_value(arena, id, var) && !contains_singular_atom(arena, id)
}

/// Does `e` hold a part without a value at any value of `var`:
///
/// * `γ(−n, u)`, `n = 0, 1, …`, which has none for any `u` (see
///   [`contains_hidden_singularity`]);
/// * a constant (a part free of `var`) that is a function of the `funcs!`
///   table at a pole place of its [`Poles`](crate::base::func::Poles) facet
///   ([`constant_off_pole`]): `E₁(0)`, `Γ(0, 0)`, `γ(−1/2, 0)`, `K_y(0)`, also
///   on a region of the parameters only (`Γ(⌊y⌋ − 3)`; the public limit
///   then looks for a value with that condition: [`generic_step_value`]).
///
/// Such an expression has no value near any point, so it has no limit.  The
/// rules below multiply and add limits: up to 0.59 a factor tending to 0
/// annihilated such a constant before any rule looked at it (the canonical
/// `0·c = 0`), and `limit(x²·E₁(0), x, 0)` was `0`, as was the limit from the
/// right of `x²·E₁(KroneckerDelta(x + 1, −1))`, whose delta the assumption
/// `x > 0` folds to 0 (`E₁(0) = +∞`: mpmath `e1(0)`).
pub(crate) fn holds_valueless_part(arena: &mut Arena, e: ExprId, var: ExprId) -> bool {
    let mut conditions = Vec::new();
    !valueless_parts(arena, e, var, &mut conditions) || !conditions.is_empty()
}

/// Does `e` hold a part without a value at any value of `var`
/// ([`holds_valueless_part`]) whatever its parameters: `E₁(0)`, `K_y(0)`, not
/// `Γ(⌊y⌋)`, which has a value for `y ≥ 1`?  What the series engine refuses:
/// it carries a constant of the second kind of the input along unchanged
/// (`x·Γ(⌊y⌋)` is its own expansion).
pub(crate) fn never_has_a_value(arena: &mut Arena, e: ExprId, var: ExprId) -> bool {
    !valueless_parts(arena, e, var, &mut Vec::new())
}

/// The conditions on the parameters under which every constant part of `e`
/// has a value, pushed onto `conditions`; `false` when one has none (or it
/// is not known where it has).
fn valueless_parts(
    arena: &mut Arena,
    e: ExprId,
    var: ExprId,
    conditions: &mut Vec<PoleCondition>,
) -> bool {
    use crate::base::func::{Func, Poles};
    for id in crate::base::walk::post_order_ids(arena, e) {
        let node = arena.node(id);
        let constant = !crate::base::walk::contains(arena, id, var);
        if let ExprNode::Pow(b, n) = *node {
            // The reciprocal of a constant that is 0: always, by a pole of `Γ`
            // in its denominator (`1/B(−5/2, 1/2)`), or on a region of its
            // parameters because of a step (`1/(⌊y⌋ − 3)`).
            if constant
                && arena.as_num(n).is_some_and(Signed::is_negative)
                && zero_at_every_gamma_pole(arena, b)
            {
                return false;
            }
            if constant
                && !arena.is_symbol_free(b)
                && arena.as_num(n).is_some_and(Signed::is_negative)
                && let Some(region) = nonzero_conditions(arena, b)
            {
                conditions.extend(region);
            }
            continue;
        }
        let Some((f, _)) = node.func(arena) else {
            continue;
        };
        if matches!(f.spec().poles, Poles::None) {
            continue;
        }
        if matches!(f, Func::LowerGamma) && at_nonpositive_integer_pole(arena, node) {
            return false;
        }
        if constant && !constant_off_pole(arena, id, var, conditions) {
            return false;
        }
    }
    true
}

/// Is the constant `id` (free of `var`) off the poles of its function: not a
/// function of the `funcs!` table
/// with an argument where its [`Poles`](crate::base::func::Poles) facet puts
/// a pole ([`tabulated_pole`]: an integer `≤ 0`, or a `0`/`1` place that the
/// other argument does not make regular), or a value proved finite?  Where
/// it is so for a part of the parameters only, the conditions are pushed
/// onto `conditions`.
/// The constructors fold the finite values (`J₁(0) = 0`, `E₂(0) = 1`,
/// `Γ(1/2, 0) = √π`) and the signed infinities (`Ei(0) = −∞`); what is left
/// unevaluated at such a place (`E₁(0)`, `Γ(0, 0)`, `γ(−1/2, 0)`) or holds
/// a parameter (`K_y(0)`, infinite for every `y`; `J_y(0)`, 0 or infinite)
/// is no value.
///
/// A numeric `B(a, b)` with one argument an integer `≤ 0` is left to the
/// value its `Γ` ratio has where that pole cancels, as the constructors
/// leave it (`B(−1, 1) = −1`): `a + b` an integer `≤ 0` too (`B(−3, 1) =
/// Γ(−3)·Γ(1)/Γ(−2) = −1/3`, mpmath `beta(-3, 1)`).
fn constant_off_pole(
    arena: &mut Arena,
    id: ExprId,
    var: ExprId,
    conditions: &mut Vec<PoleCondition>,
) -> bool {
    let node = arena.node(id).clone();
    if let ExprNode::Beta(a, b) = node
        && let (Some(a), Some(b)) = (arena.as_num(a), arena.as_num(b))
    {
        let at_pole = |q: &Q| q.is_integer() && !q.is_positive();
        if at_pole(a) != at_pole(b) && at_pole(&(a + b)) {
            return true;
        }
    }
    match tabulated_pole(arena, &node, var, |_, c| c) {
        TabulatedPole::Off => true,
        TabulatedPole::Region(region) => {
            conditions.extend(region);
            true
        }
        TabulatedPole::Pole | TabulatedPole::Possible(_) => {
            arena.is_symbol_free(id) && ValueClass::of(arena, id).is_finite_proved()
        }
    }
}

/// Detect symbolic forms that `eval` leaves untouched but that denote
/// poles or undefined values: `ln 0`, `Γ(−n)`, `ψ(−n)`, `(−n)!`, `0^{−k}`,
/// `tan(π/2 + kπ)` is caught separately as `zoo`.
pub(crate) fn contains_hidden_singularity(arena: &Arena, root: ExprId) -> bool {
    let mut stack = vec![root];
    let mut visited = rustc_hash::FxHashSet::default();
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let node = arena.node(id);
        match node {
            ExprNode::Ln(a) | ExprNode::LogGamma(a) if arena.is_zero_structural(*a) => {
                return true;
            }
            ExprNode::Gamma(a) | ExprNode::Digamma(a) if is_nonpositive_integer(arena, *a) => {
                return true;
            }
            // A function with parameters at an integer `≤ 0` where its `Poles`
            // facet puts poles, infinite for every value of them (`B(0, y)`,
            // `γ(0, y)`, `ψ⁽ʸ⁾(0)`): up to 0.57 `limit(B(δ(x), y))` was `B(0, y)`.
            // (A constant is left to its value: `B(−1, 1) = −1`.)
            _ if !arena.is_symbol_free(id) && at_nonpositive_integer_pole(arena, node) => {
                return true;
            }
            // `γ(−n, c)` has no value for any `c`: `γ(s, c) = Γ(s)·cˢ·γ*(s, c)` with
            // `γ*(−n, c) = cⁿ` (DLMF 8.2.6–8.2.7), the pole of `Γ` stays.  Up
            // to 0.58 the constant `γ(−1, 1)` was a limit value.
            ExprNode::Lib(crate::base::libfn::LibFn::LowerGamma, _)
                if at_nonpositive_integer_pole(arena, node) =>
            {
                return true;
            }
            ExprNode::Factorial(a) => {
                if let Some(r) = arena.as_num(*a)
                    && r.is_integer()
                    && r.is_negative()
                {
                    return true;
                }
            }
            ExprNode::Pow(b, e) if arena.is_zero_structural(*b) => match arena.as_num(*e) {
                Some(r) if r.is_positive() => {}
                _ => return true,
            },
            // `Eₙ(0)` is infinite for `n ≤ 1` (`expint(1, 0)` was taken for
            // the finite limit of `expint(1, x)` at `0`).
            ExprNode::Lib(crate::base::libfn::LibFn::ExpInt, args)
                if args.len() == 2
                    && arena.is_zero_structural(args[1])
                    && arena
                        .as_num(args[0])
                        .is_some_and(|n| *n <= Q::from_integer(BigInt::from(1))) =>
            {
                return true;
            }
            _ => {}
        }
        node.for_each_child(|c| stack.push(c));
    }
    false
}

/// `true` if the expression contains `∞`, `−∞`, `zoo`, or `NaN` anywhere.
fn contains_singular_atom(arena: &Arena, id: ExprId) -> bool {
    value_class::holds_special_atom(arena, id)
}

/// `true` if `id` is `±∞`, `zoo`, or `NaN`, or contains one of them.
fn is_singular(arena: &Arena, id: ExprId) -> bool {
    contains_singular_atom(arena, id)
}

/// `true` if the expression contains an internal dummy symbol (`__gw…`,
/// `__lim…`, `__limit_t`) — a symbol of the library's own name space
/// (`Arena::internal_symbol`); a user's symbol of such a name is a symbol
/// like any other.
pub(crate) fn contains_dummy(arena: &Arena, root: ExprId) -> bool {
    let mut stack = vec![root];
    let mut visited = rustc_hash::FxHashSet::default();
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        if let ExprNode::Symbol(sid) = arena.node(id) {
            let name = arena.symbol_name(*sid);
            if arena.is_internal_symbol(*sid)
                && (name.starts_with("__gw") || name.starts_with("__lim"))
            {
                return true;
            }
        }
        arena.node(id).for_each_child(|c| stack.push(c));
    }
    false
}

/// Do two computed limit values agree, provably (structurally, or by an
/// exact or certified zero test of their difference, [`hidden_zero`])?
/// `false` when they differ or that is not proved.
fn same_value(arena: &mut Arena, a: ExprId, b: ExprId) -> bool {
    if a == b {
        return true;
    }
    let a_inf = ValueClass::special_atom(arena, a)
        .and_then(ValueClass::real_infinity)
        .is_some();
    let b_inf = ValueClass::special_atom(arena, b)
        .and_then(ValueClass::real_infinity)
        .is_some();
    if a_inf || b_inf {
        return false;
    }
    if let (Some(ra), Some(rb)) = (arena.as_num(a), arena.as_num(b)) {
        return ra == rb;
    }
    let proved_zero = |arena: &mut Arena, d: ExprId| {
        arena.is_zero_structural(d)
            || hidden_zero(arena, d)
                .truth_at_least(crate::base::truth::Evidence::Certified)
                .is_true()
    };
    let diff = arena.sub(a, b);
    let diff = crate::transforms::eval::eval(arena, diff);
    if proved_zero(arena, diff) {
        return true;
    }
    let simplified = crate::transforms::expand::expand(arena, diff);
    let simplified = crate::transforms::eval::eval(arena, simplified);
    proved_zero(arena, simplified)
}

// ═══════════════════════════════════════════════════════════════════════════
// Directional (discontinuous) node detection
// ═══════════════════════════════════════════════════════════════════════════

/// `true` if `expr` contains a node whose value or derivative is
/// discontinuous and whose argument depends on `var` (`Abs`, `Sign`,
/// `Heaviside`, `DiracDelta`, `KroneckerDelta`, `Floor`, `Ceiling`,
/// `Piecewise`, `Min`, `Max`).
///
/// For such expressions the two-sided L'Hôpital / series fallbacks are not
/// trustworthy, so only the one-sided Gruntz path is used.
pub(crate) fn has_directional_nodes(arena: &Arena, expr: ExprId, var: ExprId) -> bool {
    let mut stack = vec![expr];
    let mut visited = rustc_hash::FxHashSet::default();
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let node = arena.node(id);
        let directional = matches!(
            node,
            ExprNode::Abs(_)
                | ExprNode::Sign(_)
                | ExprNode::Heaviside(_)
                | ExprNode::DiracDelta(_)
                | ExprNode::KroneckerDelta(..)
                | ExprNode::Floor(_)
                | ExprNode::Ceiling(_)
                | ExprNode::Piecewise(_)
                | ExprNode::Min(_)
                | ExprNode::Max(_)
        );
        if directional && crate::base::walk::contains(arena, id, var) {
            return true;
        }
        node.for_each_child(|c| stack.push(c));
    }
    false
}

// ═══════════════════════════════════════════════════════════════════════════
// (a) Safe direct substitution
// ═══════════════════════════════════════════════════════════════════════════

/// Substitute `var = point` and evaluate, but only accept the result when the
/// substitution is provably continuous: every `var`-dependent sub-expression
/// is evaluated at the point and must be finite, and discontinuous functions
/// must not be evaluated exactly at their discontinuity.
///
/// This guards against canonicalization folding indeterminate forms
/// (e.g. `0 · 0⁻¹ → 0`) into plausible-looking finite numbers.
fn try_direct_substitution(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
) -> Option<ExprId> {
    let v = safe_substitute(arena, expr, var, point)?;
    is_finite_limit_value(arena, v, var).then_some(v)
}

/// Bottom-up substitution `var = point` that returns `None` as soon as any
/// `var`-dependent sub-expression is singular at the point (`∞`, `zoo`,
/// `NaN`, `ln 0`, `0^0`, a pole of `Γ`, a discontinuous node exactly at its
/// discontinuity, …).
///
/// Unlike a plain `subs` + `eval`, this never lets canonicalization fold an
/// indeterminate form (`0 · Γ(zoo) → 0`) into a plausible number. The value
/// returned may still contain other symbols (including internal dummies);
/// see [`try_direct_substitution`] for the fully validated variant.
pub(crate) fn safe_substitute(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
) -> Option<ExprId> {
    substitute_continuous(
        arena,
        expr,
        var,
        point,
        StepArguments::Numbers,
        &mut Vec::new(),
    )
}

/// Where [`substitute_continuous`] takes `H` and `sign` to be continuous.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepArguments {
    /// At an argument whose value at the point is a nonzero number.
    Numbers,
    /// Also at a value with parameters that is nonzero for generic values
    /// of them and not piecewise ([`is_zero_value`] `False`): `H(x + y)` at
    /// `0` is `H(y)` for every `y ≠ 0`.  Only the limit itself reads steps
    /// so ([`generic_step_value`]): a value there is no Taylor coefficient.
    Generic,
}

/// [`safe_substitute`], reading `H` and `sign` at their arguments as
/// `steps` says; the values of the arguments read generically go to
/// `generic`.
fn substitute_continuous(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    steps: StepArguments,
    generic: &mut Vec<PoleCondition>,
) -> Option<ExprId> {
    let post = crate::base::walk::post_order_ids(arena, expr);
    let mut values: FxHashMap<ExprId, ExprId> = FxHashMap::default();

    for &id in &post {
        if !crate::base::walk::contains(arena, id, var) {
            continue;
        }
        let node = arena.node(id).clone();

        // Value of a child at the point (constants are their own value).
        let val_of = |arena: &mut Arena, values: &FxHashMap<ExprId, ExprId>, c: ExprId| {
            if let Some(&v) = values.get(&c) {
                v
            } else {
                crate::transforms::eval::eval(arena, c)
            }
        };

        // A special function with a branch cut (`Ei`, `W`, `polylog`, `Kν`,
        // …) at a point of its cut is continuous there only along the cut;
        // `Ei(−2 + ix) → Ei(−2) + iπ` from `x > 0`.  (`ln`, powers and
        // the inverse functions are checked below.)
        if !matches!(
            node,
            ExprNode::Ln(_)
                | ExprNode::LogGamma(_)
                | ExprNode::Pow(..)
                | ExprNode::Asin(_)
                | ExprNode::Acos(_)
                | ExprNode::Acosh(_)
                | ExprNode::Atanh(_)
                | ExprNode::Asinh(_)
                | ExprNode::Atan(_)
        ) && let Some((a, cut)) = branch_cut_of(arena, id)
            && crate::base::walk::contains(arena, a, var)
        {
            let av = val_of(arena, &values, a);
            if on_branch_cut(arena, cut, av) && !inner_known_real(arena, a) {
                return None;
            }
        }

        // A function of the `funcs!` table with an argument where its
        // `Poles` facet puts a pole ([`tabulated_pole`]).
        let pole = tabulated_pole(arena, &node, var, |arena, c| val_of(arena, &values, c));
        match &pole {
            TabulatedPole::Pole => return None,
            TabulatedPole::Region(_) if steps == StepArguments::Numbers => return None,
            TabulatedPole::Region(region) => {
                // (on a cut or not, for the values of the parameters: along
                // the real line the principal values are continuous)
                if branch_cut_of(arena, id).is_some_and(|(a, _)| {
                    crate::base::walk::contains(arena, a, var) && !real_through_steps(arena, a)
                }) {
                    return None;
                }
                generic.extend(region.iter().copied());
            }
            TabulatedPole::Off | TabulatedPole::Possible(_) => {}
        }
        // Off the pole under the conditions recorded: the checks below that
        // ask for a pole have their answer.
        let off_pole = matches!(pole, TabulatedPole::Region(_));

        // Node-specific continuity checks on the *argument* values.
        match node {
            ExprNode::Piecewise(_) => return None,
            ExprNode::Ln(_)
            | ExprNode::LogGamma(_)
            | ExprNode::Atanh(_)
            | ExprNode::Tan(_)
            | ExprNode::Lib(crate::base::libfn::LibFn::ExpInt, _)
                if off_pole => {}
            ExprNode::Ln(a) | ExprNode::LogGamma(a) => {
                let av = val_of(arena, &values, a);
                // (a step known off 0, `⌊p⌋ + 1`, along the real line: its
                // logarithm is continuous whatever its sign)
                let definite = is_definite_constant(arena, av)
                    || (crate::calculus::calculus_util::step_part(arena, av, 0).is_some()
                        && real_through_steps(arena, a));
                if !is_zero_value(arena, av).is_false() || !definite {
                    return None;
                }
                if on_branch_cut(arena, BranchCut::NegativeReals, av) && !inner_known_real(arena, a)
                {
                    return None;
                }
            }
            ExprNode::Asin(a) | ExprNode::Acos(a) | ExprNode::Acosh(a) | ExprNode::Atanh(a) => {
                let av = val_of(arena, &values, a);
                let cut = if matches!(node, ExprNode::Acosh(_)) {
                    BranchCut::BelowOne
                } else {
                    BranchCut::BeyondOne
                };
                if on_branch_cut(arena, cut, av) && !inner_known_real(arena, a) {
                    return None;
                }
                if let ExprNode::Atanh(_) = node {
                    let one = arena.one();
                    let minus = arena.sub(av, one);
                    let plus = arena.add(&[av, one]);
                    let (minus, plus) = (
                        crate::transforms::eval::eval(arena, minus),
                        crate::transforms::eval::eval(arena, plus),
                    );
                    if !is_zero_value(arena, minus).is_false()
                        || !is_zero_value(arena, plus).is_false()
                    {
                        return None;
                    }
                }
            }
            ExprNode::Asinh(a) | ExprNode::Atan(a) => {
                let av = val_of(arena, &values, a);
                if on_branch_cut(arena, BranchCut::ImaginaryAxis, av) {
                    return None;
                }
            }
            // `li 0 = 0` is the limit only from the right: on the cut
            // `(−∞, 0)` `li` takes its values from above, `li(−ε) → iπ`
            // (mpmath).  Before, `li(−x)` at `0⁺` was `0`.
            ExprNode::Li(a) => {
                let av = val_of(arena, &values, a);
                if !is_zero_value(arena, av).is_false() {
                    return None;
                }
            }
            // `Eₙ(z)` at `z = 0`: a pole for `n ≤ 1` (logarithmic for `n = 1`).
            ExprNode::Lib(crate::base::libfn::LibFn::ExpInt, ref args) if args.len() == 2 => {
                let zv = val_of(arena, &values, args[1]);
                let nv = val_of(arena, &values, args[0]);
                if !is_zero_value(arena, zv).is_false()
                    && arena
                        .as_num(nv)
                        .is_none_or(|n| *n <= Q::from_integer(BigInt::from(1)))
                {
                    return None;
                }
            }
            ExprNode::Factorial(a) => {
                let av = val_of(arena, &values, a);
                if let Some(r) = arena.as_num(av)
                    && r.is_integer()
                    && r.is_negative()
                {
                    return None;
                }
            }
            ExprNode::Tan(a) => {
                let av = val_of(arena, &values, a);
                let c = arena.cos(av);
                let c = crate::transforms::eval::eval(arena, c);
                if !is_zero_value(arena, c).is_false() {
                    return None;
                }
            }
            ExprNode::Pow(b, e) => {
                let bv = val_of(arena, &values, b);
                let ev = val_of(arena, &values, e);
                if !is_zero_value(arena, bv).is_false() {
                    // 0^e is continuous only for a definite positive exponent
                    // (and so is b^e at a base not proved nonzero).
                    match arena.as_num(ev).map(Signed::is_positive) {
                        Some(true) => {}
                        Some(false) if steps == StepArguments::Generic => {
                            generic.extend(nonzero_conditions(arena, bv)?);
                        }
                        _ => return None,
                    }
                }
                // A fractional power at a point of its cut: continuous only
                // along the cut (a real base); `√(−1 − i·x)` at `x → 0⁺`
                // tends to `−i`, not to `√(−1) = i`.
                if arena.as_num(e).is_none_or(|r| !r.is_integer())
                    && on_branch_cut(arena, BranchCut::NegativeReals, bv)
                    && !inner_known_real(arena, b)
                {
                    return None;
                }
                // 1^∞ / ∞^0 forms are caught by the singular check below
                // because the offending sub-expression evaluates to ∞.
            }
            // `H`, `δ`, `⌊·⌋`, `⌈·⌉` have values on the reals only: an
            // argument real at the point need not be real near it
            // (`⌊1/2 + i·x⌋` at `0`, which was `0`).
            ExprNode::Sign(a) | ExprNode::Heaviside(a) | ExprNode::DiracDelta(a) => {
                let av = val_of(arena, &values, a);
                let number = arena.as_num(av).map(|r| !r.is_zero());
                match number {
                    Some(true) => {}
                    None if steps == StepArguments::Generic
                        && !matches!(node, ExprNode::DiracDelta(_))
                        && !arena.is_symbol_free(av)
                        && is_zero_value(arena, av).is_false() =>
                    {
                        generic.push(PoleCondition::Nonzero(av));
                    }
                    _ => return None,
                }
                if !matches!(node, ExprNode::Sign(_)) && !inner_known_real(arena, a) {
                    return None;
                }
            }
            ExprNode::Floor(a) | ExprNode::Ceiling(a) => {
                let av = val_of(arena, &values, a);
                match arena.as_num(av) {
                    Some(r) if !r.is_integer() => {}
                    _ => return None,
                }
                if !inner_known_real(arena, a) {
                    return None;
                }
            }
            // `KroneckerDelta(a, b)` is 1 where `a = b` and 0 elsewhere: its
            // value at the point is its value near the point only where `a −
            // b` is a nonzero number there (or nonzero for generic
            // parameters, with that condition).  Up to 0.58 the value was
            // substituted: `limit(KroneckerDelta(1, x + 1), x, 0)` was 1 (the
            // function is 0 at every `x ≠ 0`).
            ExprNode::KroneckerDelta(a, b) => {
                let (av, bv) = (val_of(arena, &values, a), val_of(arena, &values, b));
                let d = arena.sub(av, bv);
                let d = crate::transforms::eval::eval(arena, d);
                match arena.as_num(d).map(|r| !r.is_zero()) {
                    Some(true) => {}
                    None if steps == StepArguments::Generic
                        && !arena.is_symbol_free(d)
                        && is_zero_value(arena, d).is_false() =>
                    {
                        generic.push(PoleCondition::Nonzero(d));
                    }
                    _ => return None,
                }
            }
            _ => {}
        }

        let subst = crate::transforms::subs::subs(arena, id, var, point);
        let v = crate::transforms::eval::eval(arena, subst);
        let v = match steps {
            StepArguments::Generic => guards_as_conditions(arena, v, generic)?,
            StepArguments::Numbers => v,
        };
        if is_singular(arena, v) {
            return None;
        }
        // At a place where the facet has a pole for some values of the other
        // arguments, a value is taken only when the constructors fold it to
        // a constant proved finite and only the argument at that place
        // varies: `J₁(0) = 0`, `Li₂(1) = π²/6`, `Γ(2, 0) = 1`, but not
        // `K_y(0)`, `Γ(y, 0) = Γ(y)` (infinite for `re y < 0`), `Li_y(1) =
        // ζ(y)` (for `re y > 1` only), nor `J_x(0)` at `x = 0` (`J₀(0) = 1`,
        // the limit from the right is 0).
        if let TabulatedPole::Possible(slot) = pole {
            let others_fixed = node
                .children()
                .iter()
                .enumerate()
                .all(|(i, &c)| i == slot || !crate::base::walk::contains(arena, c, var));
            if !others_fixed
                || !arena.is_symbol_free(v)
                || !ValueClass::of(arena, v).is_finite_proved()
            {
                return None;
            }
        }
        values.insert(id, v);
    }

    values.get(&expr).copied()
}

/// `expr` with every `B(a, b)` whose `a` or `b` is an integer `≤ 0` at the
/// finite `point` written `Γ(a)·Γ(b)/Γ(a + b)`, the form the limit engines
/// expand (`B(x, y) ~ 1/x`, `x·B(x, y) → 1`, `B(x − 1, 1 + 2x) → −3` at
/// `0`); `None` when there is no such `B`.
fn beta_poles_as_gamma(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
) -> Option<ExprId> {
    let at_point = |arena: &mut Arena, c: ExprId| {
        let s = crate::transforms::subs::subs(arena, c, var, point);
        crate::transforms::eval::eval(arena, s)
    };
    let mut cache: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let mut changed = false;
    for id in crate::base::walk::post_order_ids(arena, expr) {
        if let ExprNode::Beta(a, b) = *arena.node(id)
            && crate::base::walk::contains(arena, id, var)
        {
            let (av, bv) = (at_point(arena, a), at_point(arena, b));
            if is_nonpositive_integer(arena, av) || is_nonpositive_integer(arena, bv) {
                let a = cache.get(&a).copied().unwrap_or(a);
                let b = cache.get(&b).copied().unwrap_or(b);
                let (ga, gb) = (arena.gamma(a), arena.gamma(b));
                let sum = arena.add(&[a, b]);
                let gs = arena.gamma(sum);
                let num = arena.mul(&[ga, gb]);
                // An identity of functions whose limit is taken next (`Γ`
                // has no zeros).
                let ratio = arena.div(num, gs);
                cache.insert(id, ratio);
                changed = true;
                continue;
            }
        }
        let rebuilt = crate::base::walk::rebuild_with_cache(arena, id, &cache);
        cache.insert(id, rebuilt);
    }
    if !changed {
        return None;
    }
    let out = cache.get(&expr).copied().unwrap_or(expr);
    Some(crate::transforms::eval::eval(arena, out))
}

/// Is `node` a function of the `funcs!` table with an integer `≤ 0` where
/// its [`Poles`](crate::base::func::Poles) facet has poles?
fn at_nonpositive_integer_pole(arena: &Arena, node: &ExprNode) -> bool {
    use crate::base::func::Poles;
    let Some((f, args)) = node.func(arena) else {
        return false;
    };
    let at = |i: u8| {
        args.get(usize::from(i))
            .is_some_and(|&a| is_nonpositive_integer(arena, a))
    };
    match f.spec().poles {
        Poles::NonPositiveIntegers(which) => which.iter().any(|&i| at(i)),
        Poles::NonPositiveIntegerOrZero { integer, .. } => at(integer),
        _ => false,
    }
}

/// Where a function of the `funcs!` table stands, at the values of its
/// arguments at the point, relative to the poles its
/// [`Poles`](crate::base::func::Poles) facet lists ([`tabulated_pole`]).
#[derive(Clone, Debug, PartialEq, Eq)]
enum TabulatedPole {
    /// No argument is where the facet puts a pole (or the node is no
    /// function of the table).
    Off,
    /// An argument is an integer `≤ 0` where the facet has poles there
    /// (`Γ`, `ln Γ`, `ψ`, `ψ⁽ᵐ⁾`, `B`, `γ(s, ·)`): a pole, or a finite value
    /// only by a cancellation of poles that another path through the point
    /// does not keep (`B(x − 1, 1 + 2x) → −3` at 0, where `B(−1, 1) = −1`).
    Pole,
    /// The argument in this slot (in node order) is where the facet's
    /// `Zero`/`One` puts a pole for some values of the others (`J_ν(0)`,
    /// `Γ(s, 0)`, `γ(s, 0)`, `Li_s(1)`, `Eₙ(0)`, `ln 0`), or may be.
    Possible(usize),
    /// An argument is at a pole on a region of the parameters and off the
    /// poles where every one of these conditions holds (`Γ(⌊y⌋ − 3)`: a pole
    /// for every `y < 4`; `E₁(⌊y⌋ − 3)`: for `3 ≤ y < 4`).
    Region(Vec<PoleCondition>),
}

/// A condition on the parameters under which a function is off its poles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PoleCondition {
    /// The quantity is not 0.
    Nonzero(ExprId),
    /// The quantity is positive.
    Positive(ExprId),
}

/// Where a value stands to the integers `≤ 0`
/// ([`nonpositive_integer_place`]).
#[derive(Clone, Debug, PartialEq, Eq)]
enum IntegerPlace {
    /// At none of them, for generic parameters.
    Off,
    /// At one of them wherever it has a value.
    Pole,
    /// At one of them on a region of the parameters, off all of them where
    /// these conditions hold.
    Region(Vec<PoleCondition>),
}

/// Is the value `v` of an argument an integer `≤ 0`: a number is or is not; a
/// symbol is a generic point (`Γ(y)` is off its poles), one declared an
/// integer is not (`Γ(k)`: half of the integers are poles); a value with
/// step-like parts ([`step_part`](crate::calculus::calculus_util::step_part))
/// is looked at with every part at each value it takes on a region (`⌊y⌋ −
/// 3` with `⌊y⌋` an integer of unknown sign, `max(y, −2)` at `−2` and `y`,
/// `⌊p⌋ + 1 > 0` for `p > 0`).  An integer-valued one that is not proved
/// positive is a region; so is a combination of integers with rational
/// coefficients that can be an integer (`N/2`, not `N + 1/2`).  The condition
/// is `v ≠ n` for each such number `n` (`H(y) ≠ 0`, `max(y, −2) ≠ −2`), and `v >
/// 0` where a combination of integers is one.
///
/// Up to 0.60 only a number and a value not proved nonzero counted, and
/// `limit(Γ(⌊y⌋ − 3 + x), x, 0)` was `Γ(⌊y⌋ − 3)`, a pole for every `y < 4`.
fn nonpositive_integer_place(arena: &mut Arena, v: ExprId) -> IntegerPlace {
    use crate::base::assumptions::{AssumptionCache, Props};
    use crate::calculus::calculus_util::{
        MAX_STEP_CASES, MAX_STEP_PARTS, StepValues, generic_groups, integer_combination,
        integer_symbols_only, step_part, vanishes_at_integers,
    };
    if arena.is_symbol_free(v) {
        return if is_nonpositive_integer(arena, v) || place_may_be_zero(arena, v) {
            IntegerPlace::Pole
        } else {
            IntegerPlace::Off
        };
    }
    let (mut on, mut off) = (false, false);
    // The numbers `≤ 0` met, `None` once a combination of integers is.
    let mut numbers: Option<Vec<ExprId>> = Some(Vec::new());
    let mut stack = vec![(v, 0usize)];
    let mut cases = 0usize;
    while let Some((e, fixed)) = stack.pop() {
        cases += 1;
        if cases > MAX_STEP_CASES {
            return IntegerPlace::Region(vec![PoleCondition::Positive(v)]);
        }
        if arena.is_symbol_free(e) {
            if is_nonpositive_integer(arena, e) || place_may_be_zero(arena, e) {
                on = true;
                if let Some(ns) = &mut numbers
                    && !ns.contains(&e)
                {
                    ns.push(e);
                }
            } else {
                off = true;
            }
            continue;
        }
        let part = if fixed < MAX_STEP_PARTS {
            step_part(arena, e, fixed)
        } else {
            None
        };
        if let Some((part, values)) = part {
            let values = match values {
                StepValues::Of(values) => values,
                StepValues::Integers(n) => vec![n],
            };
            for value in values {
                let w = crate::transforms::subs::subs(arena, e, part, value);
                let w = crate::transforms::eval::eval(arena, w);
                stack.push((w, fixed + 1));
            }
            continue;
        }
        off = true;
        if !integer_symbols_only(arena, e) {
            // (`z·N − 1` is −1 for every `z` where `N = 0`)
            if fixed > 0 {
                let (groups, _) = generic_groups(arena, e);
                if groups.into_iter().all(|c| vanishes_at_integers(arena, c)) {
                    (on, numbers) = (true, None);
                }
            }
            continue;
        }
        let mut cache = AssumptionCache::new();
        if Truth::from(cache.query(arena, e, Props::POSITIVE)).is_true() {
            continue;
        }
        // (a declared integer that is not negative, `m − 1` for `m ≥ 1`: 0 is
        // one of its values, no region)
        if fixed == 0 && Truth::from(cache.query(arena, e, Props::INTEGER)).is_true() {
            let one = arena.one();
            let next = arena.add(&[e, one]);
            let next = crate::transforms::eval::eval(arena, next);
            if Truth::from(cache.query(arena, next, Props::POSITIVE)).is_true() {
                continue;
            }
        }
        let integer = match integer_combination(arena, e) {
            // (`c₀ + g·ℤ` meets the integers exactly when the denominator of
            // the common divisor `g` of the coefficients clears `c₀`)
            Some((Some(c0), cs)) => {
                let denom = cs.iter().fold(BigInt::from(1), |l, c| {
                    num_integer::Integer::lcm(&l, c.denom())
                });
                (c0 * Q::from_integer(denom)).is_integer()
            }
            Some((None, _)) => false,
            None => true,
        };
        if integer {
            (on, numbers) = (true, None);
        }
    }
    match (on, off) {
        (true, true) => IntegerPlace::Region(match numbers {
            Some(mut ns) => {
                ns.sort_unstable_by(|&a, &b| arena.canonical_cmp(a, b));
                ns.into_iter()
                    .map(|n| {
                        let d = arena.sub(v, n);
                        PoleCondition::Nonzero(crate::transforms::eval::eval(arena, d))
                    })
                    .collect()
            }
            None => vec![PoleCondition::Positive(v)],
        }),
        (true, false) => IntegerPlace::Pole,
        // (a value 0 on a region that is no step above: `0^y`, `δ(1/2, y)`)
        _ if place_may_be_zero(arena, v) => IntegerPlace::Pole,
        _ => IntegerPlace::Off,
    }
}

/// [`inner_known_real`], a `Piecewise` of real pieces read as real (the
/// assumptions claim nothing about one).
fn real_through_steps(arena: &mut Arena, g: ExprId) -> bool {
    let pieces: Vec<(ExprId, Vec<ExprId>)> = crate::base::walk::post_order_ids(arena, g)
        .into_iter()
        .filter_map(|id| match arena.node(id) {
            ExprNode::Piecewise(pairs) => Some((id, pairs.iter().map(|&(v, _)| v).collect())),
            _ => None,
        })
        .collect();
    let mut g = g;
    for (id, values) in pieces {
        if !values.iter().all(|&v| inner_known_real(arena, v)) {
            return false;
        }
        let r = arena.internal_symbol("__lim_piece");
        g = crate::transforms::subs::subs(arena, g, id, r);
    }
    inner_known_real(arena, g)
}

/// Is a function of `expr` at a pole on a region of the parameters
/// ([`TabulatedPole::Region`]) at `var = point`?  Its expansion there has
/// one form off the pole and another at it.
pub(crate) fn meets_pole_region(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
) -> bool {
    for id in crate::base::walk::post_order_ids(arena, expr) {
        if !crate::base::walk::contains(arena, id, var) {
            continue;
        }
        let node = arena.node(id).clone();
        let at_point = |arena: &mut Arena, c: ExprId| {
            let v = crate::transforms::subs::subs(arena, c, var, point);
            crate::transforms::eval::eval(arena, v)
        };
        if matches!(
            tabulated_pole(arena, &node, var, at_point),
            TabulatedPole::Region(_)
        ) {
            return true;
        }
    }
    false
}

/// Does `expr` hold an incomplete beta function with a limit at a divergent
/// end point at `var = point` ([`other_pole`])?  No expansion of it there is
/// known, and a power of `var` does not change that.
pub(crate) fn meets_divergent_betainc(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
) -> bool {
    use crate::base::libfn::LibFn;
    for id in crate::base::walk::post_order_ids(arena, expr) {
        let node = arena.node(id).clone();
        if !matches!(
            node,
            ExprNode::Lib(LibFn::BetaInc | LibFn::BetaIncRegularized, _)
        ) || !crate::base::walk::contains(arena, id, var)
        {
            continue;
        }
        let at_point = |arena: &mut Arena, c: ExprId| {
            let v = crate::transforms::subs::subs(arena, c, var, point);
            crate::transforms::eval::eval(arena, v)
        };
        if tabulated_pole(arena, &node, var, at_point) == TabulatedPole::Pole {
            return true;
        }
    }
    false
}

/// Is the value `d` of an argument, measured from a pole place, 0 on a
/// region of the parameters only because of a step-like part of it (`⌊y⌋ −
/// 3`), so that `d ≠ 0` is a condition on the parameters?
fn zero_on_a_step(arena: &mut Arena, d: ExprId) -> bool {
    !arena.is_symbol_free(d)
        && !is_zero_value(arena, d).is_true()
        && crate::calculus::calculus_util::step_part(arena, d, 0).is_some()
}

/// Is the constant `d` 0 whatever its parameters, because an argument of a `Γ`
/// in its denominator is an integer `≤ 0` for all of them (`B(−5/2, 1/2)`,
/// `B(H(y) − 3/2, 1/2)`)?
fn zero_at_every_gamma_pole(arena: &mut Arena, d: ExprId) -> bool {
    let factors: Vec<ExprId> = match arena.node(d) {
        ExprNode::Mul(fs) => fs.to_vec(),
        _ => vec![d],
    };
    for f in factors {
        for u in crate::calculus::calculus_util::gamma_pole_arguments(arena, f) {
            if nonpositive_integer_place(arena, u) == IntegerPlace::Pole {
                return true;
            }
        }
    }
    false
}

/// The conditions on the parameters under which the constant `d`, 0 on a
/// region of them, is not 0: `f ≠ 0` for each factor `f` that a step makes 0
/// ([`zero_on_a_step`]), and for one that is 0 at the poles of a `Γ` in its
/// denominator the conditions that keep it off them (`B(⌊y⌋ + 1/2, 1/2)`:
/// `⌊y⌋ + 1 > 0`).  `None` when they are not known.
fn nonzero_conditions(arena: &mut Arena, d: ExprId) -> Option<Vec<PoleCondition>> {
    let mut conditions = Vec::new();
    let mut stack = vec![d];
    while let Some(f) = stack.pop() {
        if !place_may_be_zero(arena, f) {
            continue;
        }
        match arena.node(f).clone() {
            ExprNode::Mul(fs) => {
                stack.extend(fs.iter().rev().copied());
                continue;
            }
            ExprNode::Neg(g) => {
                stack.push(g);
                continue;
            }
            ExprNode::Pow(b, n) if arena.as_num(n).is_some_and(Signed::is_positive) => {
                stack.push(b);
                continue;
            }
            _ => {}
        }
        let arguments = crate::calculus::calculus_util::gamma_pole_arguments(arena, f);
        if arguments.is_empty() {
            if !zero_on_a_step(arena, f) {
                return None;
            }
            conditions.push(PoleCondition::Nonzero(f));
        }
        for u in arguments {
            match nonpositive_integer_place(arena, u) {
                IntegerPlace::Off => {}
                IntegerPlace::Pole => return None,
                IntegerPlace::Region(region) => conditions.extend(region),
            }
        }
    }
    (!conditions.is_empty()).then_some(conditions)
}

/// [`TabulatedPole`] of `node` whose children have the values `value_of`
/// gives at the point.  A `NonPositiveIntegers` place is read by
/// [`nonpositive_integer_place`]; `Zero`/`One` places are
/// possible wherever the argument is not proved to differ from `0`/`1`,
/// unless the other argument, free of the limit variable `var`, makes the
/// function finite and continuous there ([`regular_at_pole_place`]:
/// `J₁(min(y, 0))`).
///
/// Up to 0.57 direct substitution checked the poles of `Γ` and `ψ` only:
/// `limit(B(x, y), x, 0)` was the value `B(0, y)` at a pole (`B(x, y) ~
/// 1/x`), `limit(x·B(x, y))` and `limit(x·B(erf x, γ))` were 0 (`1` and
/// `√π/2`), `limit(γ(x, 1))` was `γ(0, 1)` (`γ(s, 1) ~ 1/s`),
/// `limit(K_y(x))` was `K_y(0)` (infinite for every `y`).
fn tabulated_pole(
    arena: &mut Arena,
    node: &ExprNode,
    var: ExprId,
    mut value_of: impl FnMut(&mut Arena, ExprId) -> ExprId,
) -> TabulatedPole {
    use crate::base::func::Poles;
    let Some((f, args)) = node.func(arena) else {
        return TabulatedPole::Off;
    };
    let at = |arena: &mut Arena,
              value_of: &mut dyn FnMut(&mut Arena, ExprId) -> ExprId,
              i: u8|
     -> Option<(usize, ExprId)> {
        let slot = usize::from(i);
        args.get(slot).map(|&a| (slot, value_of(arena, a)))
    };
    // The slots with poles at the integers `≤ 0`, and the slot with a place
    // at 0 or 1.
    let spec: &'static crate::base::func::FuncSpec = f.spec();
    let mut region: Vec<PoleCondition> = Vec::new();
    let (integers, place): (&[u8], Option<u8>) = match &spec.poles {
        Poles::None => return TabulatedPole::Off,
        Poles::Other => return other_pole(arena, f, &args, var, &mut value_of),
        Poles::NonPositiveIntegers(which) => (*which, None),
        Poles::Zero(i) | Poles::One(i) => (&[][..], Some(*i)),
        Poles::NonPositiveIntegerOrZero { integer, zero } => {
            (std::slice::from_ref(integer), Some(*zero))
        }
    };
    for &i in integers {
        if let Some((_, v)) = at(arena, &mut value_of, i) {
            match nonpositive_integer_place(arena, v) {
                IntegerPlace::Off => {}
                IntegerPlace::Pole => return TabulatedPole::Pole,
                IntegerPlace::Region(conditions) => region.extend(conditions),
            }
        }
    }
    match place {
        None if region.is_empty() => TabulatedPole::Off,
        None => TabulatedPole::Region(region),
        Some(i) => {
            let Some((slot, v)) = at(arena, &mut value_of, i) else {
                return TabulatedPole::Off;
            };
            let d = if matches!(f.spec().poles, Poles::One(_)) {
                let one = arena.one();
                let d = arena.sub(v, one);
                crate::transforms::eval::eval(arena, d)
            } else {
                v
            };
            if !place_may_be_zero(arena, d) {
                return if region.is_empty() {
                    TabulatedPole::Off
                } else {
                    TabulatedPole::Region(region)
                };
            }
            // (the parameter fixed: `J_x(0)` at `x = 0` is no `J₀(0) = 1`; the
            // incomplete gammas are continuous in both arguments at `(s₀, 0)`,
            // `s₀ > 0`: `|zˢ| = |z|^{re s}·e^{−im s·arg z} → 0`)
            let jointly = matches!(
                f,
                crate::base::func::Func::LowerGamma | crate::base::func::Func::UpperGamma
            );
            let parameter = match (slot, args.first()) {
                (1, Some(&p)) if jointly || !crate::base::walk::contains(arena, p, var) => {
                    Some(value_of(arena, p))
                }
                _ => None,
            };
            if parameter.is_some_and(|p| regular_at_pole_place(arena, f, p)) {
                TabulatedPole::Off
            } else if let Some(conditions) = nonzero_conditions(arena, d) {
                region.extend(conditions);
                TabulatedPole::Region(region)
            } else if matches!(f, crate::base::func::Func::PolyLog)
                && parameter.is_some_and(|p| arena.as_num(p).is_some())
            {
                // `Li_s(z)` is infinite as `z → 1` for `s ≤ 1` (up to 0.64 the
                // constructors gave `Li_s(1)` the continued value `ζ(s)`, and up
                // to 0.60 `limit(Li_{1/2}(x + 1), x, 0)` was `ζ(1/2)`; `Γ(1/2)·
                // (−ln z)^{−1/2}` is its leading term, DLMF 25.12.12).
                TabulatedPole::Pole
            } else {
                TabulatedPole::Possible(slot)
            }
        }
    }
}

/// Is the function `node` at a pole on a region of the parameters
/// ([`TabulatedPole::Region`]) where its argument `args[i]` (one with `var`)
/// has the limit `limits[i]`?  `Γ(k + 1/x)` as `x → ∞` for an integer `k`
/// expands as `Γ(k) + …` for `k > 0` only, with a term in `x` below.
pub(crate) fn at_pole_region(
    arena: &mut Arena,
    node: &ExprNode,
    var: ExprId,
    args: &[ExprId],
    limits: &[ExprId],
) -> bool {
    let value_of = |_: &mut Arena, c: ExprId| {
        args.iter()
            .position(|&a| a == c)
            .and_then(|i| limits.get(i).copied())
            .unwrap_or(c)
    };
    matches!(
        tabulated_pole(arena, node, var, value_of),
        TabulatedPole::Region(_)
    )
}

/// [`tabulated_pole`] for the functions whose poles the facet does not
/// describe (`Poles::Other`), as far as they are known here:
///
/// * `n!` and `Hₙ` at the negative integers (`Γ(n + 1)`, `ψ(n + 1) + γ`);
/// * `tan u` at `cos u = 0`, `atanh u` at `u = ±1`;
/// * the incomplete beta function of two limits, `∫ t^{a−1}(1 − t)^{b−1} dt`
///   from `x₁` to `x₂` (DLMF 8.17.1): the integral diverges with a limit at
///   0 unless `re a > 0`, and with one at 1 unless `re b > 0`.
///
/// Up to 0.60 none of them had a place here: `limit(betainc(−1, −1/2, y,
/// KroneckerDelta(3/2, x)), x, ∞)` was `betainc(−1, −1/2, y, 0)`, a divergent
/// integral, and `limit(x·betainc(−1, 1/2, 0, 1/3), x, 0)` was 0.
fn other_pole(
    arena: &mut Arena,
    f: crate::base::func::Func,
    args: &[ExprId],
    var: ExprId,
    value_of: &mut dyn FnMut(&mut Arena, ExprId) -> ExprId,
) -> TabulatedPole {
    use crate::base::func::Func;
    let one = arena.one();
    // The place `d = 0`: a pole, or off it under a condition.
    let zero_place = |arena: &mut Arena, d: ExprId| {
        let d = crate::transforms::eval::eval(arena, d);
        if !place_may_be_zero(arena, d) {
            TabulatedPole::Off
        } else if let Some(conditions) = nonzero_conditions(arena, d) {
            TabulatedPole::Region(conditions)
        } else {
            TabulatedPole::Pole
        }
    };
    match (f, args) {
        (Func::Factorial | Func::Harmonic, &[n]) => {
            let v = value_of(arena, n);
            let v = arena.add(&[v, one]);
            let v = crate::transforms::eval::eval(arena, v);
            match nonpositive_integer_place(arena, v) {
                IntegerPlace::Off => TabulatedPole::Off,
                IntegerPlace::Pole => TabulatedPole::Pole,
                IntegerPlace::Region(conditions) => TabulatedPole::Region(conditions),
            }
        }
        (Func::Tan, &[u]) => {
            let v = value_of(arena, u);
            let c = arena.cos(v);
            zero_place(arena, c)
        }
        (Func::Atanh, &[u]) => {
            let v = value_of(arena, u);
            let (down, up) = (arena.sub(v, one), arena.add(&[v, one]));
            let d = arena.mul(&[down, up]);
            zero_place(arena, d)
        }
        // (between equal limits it is 0, also at an end point)
        (Func::BetaInc | Func::BetaIncRegularized, &[_, _, x1, x2]) if x1 == x2 => {
            TabulatedPole::Off
        }
        (Func::BetaInc | Func::BetaIncRegularized, &[a, b, x1, x2]) => {
            let mut region: Vec<PoleCondition> = Vec::new();
            for x in [x1, x2] {
                let v = value_of(arena, x);
                let from_one = arena.sub(v, one);
                for (d, exponent) in [(v, a), (from_one, b)] {
                    let d = crate::transforms::eval::eval(arena, d);
                    if !place_may_be_zero(arena, d) {
                        continue;
                    }
                    let e = value_of(arena, exponent);
                    if const_sign(arena, e) == Some(1) {
                        continue;
                    }
                    if let Some(conditions) = nonzero_conditions(arena, d) {
                        region.extend(conditions);
                    } else if arena.is_symbol_free(e)
                        || crate::base::walk::contains(arena, exponent, var)
                    {
                        return TabulatedPole::Pole;
                    } else {
                        region.push(PoleCondition::Positive(e));
                    }
                }
            }
            if region.is_empty() {
                TabulatedPole::Off
            } else {
                TabulatedPole::Region(region)
            }
        }
        _ => TabulatedPole::Off,
    }
}

/// May the value `v` of an argument at a pole place be 0 there: a number
/// that is 0, or a value [`is_zero_value`] does not prove nonzero — a
/// constant, a value with symbols that vanishes on a region of them
/// (`max(0, y)`), or one identically 0 (`L_y(0) − 1`: `K(L_y(x))` at 0 is
/// `K(1) = ∞`).  A value with symbols nonzero for generic values of them
/// (`y`) is a generic point.
fn place_may_be_zero(arena: &mut Arena, v: ExprId) -> bool {
    if let Some(q) = arena.as_num(v) {
        return q.is_zero();
    }
    !is_zero_value(arena, v).is_false()
}

/// Is the function `f` finite and continuous at its `Poles` facet's place
/// in its second argument for the exact value `p` of its first: `J_ν`,
/// `I_ν` of an integer order (entire: DLMF 10.2.2, 10.25.2, `J_{−n} =
/// (−1)ⁿJₙ`) or of an order `ν > 0` (`(z/2)^ν` times an entire function);
/// `Γ(s, z)` and `γ(s, z)` at 0 for `s > 0` (`Γ(s) − γ(s, z)`, `γ(s, z) ~
/// zˢ/s`, DLMF 8.7.3: up to 0.58 `γ(s, 0)` had no place in the table, and
/// `limit(γ(−1/2, x), x, 0)` was the "value" `γ(−1/2, 0)`); `E_p(0)` for `p > 1` (`1/(p − 1)`, DLMF 8.19.6); `Li_s(1)` for `s >
/// 1` (`ζ(s)`, DLMF 25.12.10).
fn regular_at_pole_place(arena: &Arena, f: crate::base::func::Func, p: ExprId) -> bool {
    use crate::base::func::Func;
    let Some(p) = arena.as_num(p) else {
        return false;
    };
    let one = Q::from_integer(BigInt::from(1));
    match f {
        Func::BesselJ | Func::BesselI => p.is_integer() || p.is_positive(),
        Func::UpperGamma | Func::LowerGamma => p.is_positive(),
        Func::ExpInt | Func::PolyLog => *p > one,
        _ => false,
    }
}

/// Largest tree the one-sided Gruntz preprocessing expands.
const MAX_EXPAND_SIZE: usize = 400;

/// Largest [`expansion_cost_estimate`] the one-sided Gruntz preprocessing
/// expands.
const MAX_EXPANSION_COST: f64 = 4_000.0;

/// The number of terms `expand` would produce, summed over the nodes of
/// `e`: a sum has the terms of its children, a product their product, a
/// positive integer power `bⁿ` the `n`-th power of `b`'s (an upper bound
/// on the multinomial count), anything else one.  A small tree can expand
/// to an enormous one (`(1/w − 1/2)³⁰`).
fn expansion_cost_estimate(arena: &Arena, e: ExprId) -> f64 {
    let post = crate::base::walk::post_order_ids(arena, e);
    let mut terms: FxHashMap<ExprId, f64> = FxHashMap::default();
    let mut cost = 0.0;
    for &id in &post {
        let t = |c: ExprId| terms.get(&c).copied().unwrap_or(1.0);
        let v = match arena.node(id) {
            ExprNode::Add(cs) => cs.iter().map(|&c| t(c)).sum(),
            ExprNode::Mul(cs) => cs.iter().map(|&c| t(c)).product(),
            ExprNode::Pow(b, n) => match arena.as_num(*n) {
                Some(r) if r.is_integer() && r.is_positive() => {
                    let k = num_traits::ToPrimitive::to_f64(r).unwrap_or(f64::INFINITY);
                    t(*b).powf(k)
                }
                _ => 1.0,
            },
            _ => 1.0,
        };
        let v: f64 = v.min(1e12);
        cost += v;
        terms.insert(id, v);
    }
    cost
}

/// Is the value `v` zero, structurally or as a sum of constants that
/// cancels without canonical forms seeing it (`asinh 2 − ln(2 + √5)`)?  A
/// structural test let `x/(asinh(x + 2) − ln(2 + √5))` substitute to
/// `0·(1/0) = 0` at `x = 0`.  Also a constant that vanishes identically in
/// its parameters (`1 − sin²a − cos²a`) or a function value at a hidden
/// zero of the function (`cos(π/(24π − 2) − 12π²/(24π − 2))`, a
/// `cos(−π/2)`):
/// [`vanishes_identically`](crate::calculus::series::vanishes_identically).
/// Before, `z/(1 − sin²a − cos²a + z)` at `0` was `0` and `3·sec(x/3 −
/// 4πx)` at `3π/(24π − 2)` the finite `3/cos(…)`.
///
/// Three-valued: `Unknown` for a value that is 0 to the precision reached
/// but not proved either way.  A continuity guard reads it as "may be 0"
/// (`!is_false()`: no direct substitution), a claim of a zero needs
/// `is_true()`.  Decided by [`ZeroDecision::decide`], the zero test of the
/// divisors: a product with an undecided constant factor is `Unknown` (up to
/// 0.57 `y·besselj(−1/2, π/2)` was nonzero for a generic `y`, and
/// `limit((x + 1)/(y·besselj(−1/2, π/2 + x) + x), x, 0)` was the quotient
/// `1/(y·besselj(−1/2, π/2))` by that zero).
fn is_zero_value(arena: &mut Arena, v: ExprId) -> crate::base::truth::Truth {
    if arena.is_zero_structural(v) {
        return crate::base::truth::Truth::True;
    }
    ZeroDecision::decide(arena, v).is_zero()
}

/// A "definite" constant: numeric, or a symbolic constant with a known sign.
fn is_definite_constant(arena: &mut Arena, id: ExprId) -> bool {
    arena.as_num(id).is_some() || const_sign(arena, id).is_some()
}

fn is_nonpositive_integer(arena: &Arena, id: ExprId) -> bool {
    match arena.as_num(id) {
        Some(r) => r.is_integer() && !r.is_positive(),
        None => false,
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Sign of constants (with assumptions)
// ═══════════════════════════════════════════════════════════════════════════

/// Sign of a constant expression: `Some(1)`, `Some(-1)`, `Some(0)`, or
/// `None` if unknown. Consults symbol assumptions (`a > 0`).
pub(crate) fn const_sign(arena: &mut Arena, e: ExprId) -> Option<i32> {
    const_sign_depth(arena, e, 0)
}

fn const_sign_depth(arena: &mut Arena, e: ExprId, depth: usize) -> Option<i32> {
    if depth > 16 {
        return None;
    }
    if let Some(r) = arena.as_num(e) {
        return Some(sign_of_ratio(r));
    }
    match ValueClass::special_atom(arena, e) {
        Some(ValueClass::PosInf) => return Some(1),
        Some(ValueClass::NegInf) => return Some(-1),
        Some(ValueClass::NaN | ValueClass::ComplexInf) => return None,
        _ => {}
    }
    if e == arena.pi() || e == arena.e_const() {
        return Some(1);
    }
    if e == arena.i_unit() {
        return None;
    }
    let evaled = crate::transforms::eval::eval(arena, e);
    if evaled != e
        && let Some(r) = arena.as_num(evaled)
    {
        return Some(sign_of_ratio(r));
    }
    match arena.node(e).clone() {
        ExprNode::Neg(inner) => const_sign_depth(arena, inner, depth + 1).map(|s| -s),
        ExprNode::Mul(children) => {
            let mut result = 1;
            for c in children {
                let s = const_sign_depth(arena, c, depth + 1)?;
                if s == 0 {
                    return Some(0);
                }
                result *= s;
            }
            Some(result)
        }
        ExprNode::Add(children) => {
            // All terms share a sign → that sign.  A term of undecided sign
            // leaves it to the value of the sum: a term that is 0 but only
            // zero to the precision reached has no sign ([`numeric_sign`]),
            // and a sum with such a term may still have a certified sign
            // (the real part `√5`, written out with trigonometric terms of
            // `atan 2` that cancel, of the coefficient of
            // `1/(acosh(2i + ix) − acosh(2i))` at `0⁺`).
            let mut sign = 0;
            for c in children {
                let Some(s) = const_sign_depth(arena, c, depth + 1) else {
                    return assumption_sign(arena, e).or_else(|| numeric_sign(arena, e));
                };
                if s == 0 {
                    continue;
                }
                if sign == 0 {
                    sign = s;
                } else if sign != s {
                    return assumption_sign(arena, e).or_else(|| numeric_sign(arena, e));
                }
            }
            Some(sign)
        }
        // Positive for a real argument only: `cosh(acos 4) = cos(acosh 4)`
        // is −0.47, and `exp` of a non-real number is not positive either.
        // (Taking both for positive turned `lim_{x→−∞} (asinh x − 2x)·cosh(acos 4)`
        // into `+∞`.)  A constant with a known sign is real.
        ExprNode::Exp(a) | ExprNode::Cosh(a) => {
            if const_sign_depth(arena, a, depth + 1).is_some() {
                Some(1)
            } else {
                assumption_sign(arena, e).or_else(|| numeric_sign(arena, e))
            }
        }
        // `|z| > 0` for a non-real `z` proved nonzero too (`|ln(−2)|`, the
        // modulus of the rate of `ln(−2)^x`).
        ExprNode::Abs(inner) => match const_sign_depth(arena, inner, depth + 1) {
            Some(s) => Some(if s == 0 { 0 } else { 1 }),
            None => (crate::base::walk::free_symbols(arena, inner).is_empty()
                && hidden_zero(arena, inner).proven() == Some(crate::base::truth::Truth::False))
            .then_some(1),
        },
        ExprNode::Pow(base, exp) => {
            let bs = const_sign_depth(arena, base, depth + 1)?;
            if let Some(r) = arena.as_num(exp).cloned() {
                if r.is_integer() {
                    let odd = (r.to_integer() % BigInt::from(2)) != BigInt::zero();
                    if bs == 0 {
                        return if r.is_positive() { Some(0) } else { None };
                    }
                    return Some(if odd { bs } else { 1 });
                }
                if bs > 0 {
                    return Some(1);
                }
                if bs == 0 && r.is_positive() {
                    return Some(0);
                }
                return None;
            }
            // b^e > 0 for b > 0 needs a real exponent (`2^i` is not real).
            if bs > 0 && const_sign_depth(arena, exp, depth + 1).is_some() {
                Some(1)
            } else {
                assumption_sign(arena, e).or_else(|| numeric_sign(arena, e))
            }
        }
        ExprNode::Ln(inner) => {
            // `ln π + 1` was of unknown sign (the leading coefficient
            // `−1/(π^π·(ln π + 1)·sin π^π)` of `1/(cos xˣ − cos π^π)` at `π⁺`).
            let Some(r) = arena.as_num(inner).cloned() else {
                // `ln u` for a positive `u`: the sign of `u − 1` (`ln(c + 1)`
                // for a positive `c`, the rate of `(1 + c)^{−n}`: before,
                // "cannot determine the sign of −ln(c + 1)").
                if const_sign_depth(arena, inner, depth + 1) == Some(1) {
                    let one = arena.one();
                    let um1 = arena.sub(inner, one);
                    let um1 = crate::transforms::eval::eval(arena, um1);
                    if let Some(s) = const_sign_depth(arena, um1, depth + 1) {
                        return Some(s);
                    }
                }
                return assumption_sign(arena, e).or_else(|| numeric_sign(arena, e));
            };
            if !r.is_positive() {
                return None;
            }
            let one = Ratio::from_integer(BigInt::from(1));
            Some(if r > one {
                1
            } else if r == one {
                0
            } else {
                -1
            })
        }
        ExprNode::Lib(f, args) if args.len() == 2 => {
            match bessel_at_imaginary_argument(arena, f, args[0], args[1]) {
                Some(v) => const_sign_depth(arena, v, depth + 1),
                None => assumption_sign(arena, e).or_else(|| numeric_sign(arena, e)),
            }
        }
        _ => assumption_sign(arena, e).or_else(|| numeric_sign(arena, e)),
    }
}

/// Is the constant `c` a Bessel function `Jₙ` or `Iₙ` of an even order at
/// an imaginary argument ([`bessel_at_imaginary_argument`]), a real value
/// (`J₀(acos π) = I₀(ln(π + √(π² − 1)))`) that no evaluation shows real?
pub(crate) fn real_bessel_at_imaginary_argument(arena: &mut Arena, c: ExprId) -> bool {
    let ExprNode::Lib(f, args) = arena.node(c).clone() else {
        return false;
    };
    let [n, z] = args[..] else {
        return false;
    };
    arena
        .as_num(n)
        .is_some_and(|q| q.is_integer() && (q.to_integer() % BigInt::from(2)).is_zero())
        && bessel_at_imaginary_argument(arena, f, n, z).is_some()
}

/// `Jₙ(z) = iⁿ·Iₙ(b)` and `Iₙ(z) = iⁿ·Jₙ(b)` for an integer order `n`
/// and a symbol-free argument `z = i·b` with `b` real (DLMF 10.27.6, on
/// all of ℂ for an integer order; `z` read through
/// [`exact_rewrites`](crate::calculus::calculus_util::exact_rewrites), so
/// `acos π = i·ln(π + √(π² − 1))`): a real value for an even `n` whose
/// sign the real argument decides.  Up to 0.51 `J₀(acos π)` had no sign
/// (its value has no certified imaginary part 0) and `lim_{x→∞}
/// x·J₀(acos π)` was refused (0.48: `∞`).  `None` for any other function
/// or argument.
fn bessel_at_imaginary_argument(
    arena: &mut Arena,
    f: crate::base::libfn::LibFn,
    n: ExprId,
    z: ExprId,
) -> Option<ExprId> {
    use crate::base::assumptions::{AssumptionCache, Props};
    use crate::base::libfn::LibFn;
    use num_integer::Integer;
    use num_traits::ToPrimitive;
    let other = match f {
        LibFn::BesselJ => LibFn::BesselI,
        LibFn::BesselI => LibFn::BesselJ,
        _ => return None,
    };
    let k = arena
        .as_num(n)
        .filter(|q| q.is_integer())?
        .to_integer()
        .mod_floor(&BigInt::from(4))
        .to_i64()?;
    if !arena.is_symbol_free(z)
        || Truth::from(AssumptionCache::new().query(arena, z, Props::REAL)).is_true()
    {
        return None;
    }
    let z = crate::calculus::calculus_util::exact_rewrites(arena, z);
    let ni = arena.neg(arena.i_unit());
    let b = arena.mul(&[ni, z]);
    let b = crate::transforms::expand::expand(arena, b);
    let b = crate::transforms::eval::eval(arena, b);
    if !Truth::from(crate::transforms::eval::constant_facts(arena, b).query(Props::REAL)).is_true()
    {
        return None;
    }
    let i = arena.i_unit();
    let k = arena.int(k);
    let unit = arena.pow(i, k);
    let value = arena.lib_apply(other, &[n, b]);
    Some(arena.mul(&[unit, value]))
}

/// Sign of a constant free of symbols by certified evaluation: the value
/// must be real (see [`constant_realness`]), and then its certified digits
/// decide.  It is 0 only when proved so: a certified exact 0, the exact
/// zero tests of `eval` ([`constant_zero_decision`]), or the logarithm
/// identities ([`logarithms_cancel`]).  A value that is only zero to the
/// precision reached is pursued by the deep zero search first (a tiny value
/// hidden by cancellation).  `None` for a non-real or unevaluable constant,
/// and for one that stays zero to the precision reached without an exact
/// proof.
///
/// Up to 0.48 a value zero to the precision reached was 0, and
/// `c = e^{−10⁻¹⁵⁰} − 1` (`−10⁻¹⁵⁰`) made `lim_{x→∞} c·x² − 1` equal
/// `−1` (it is `−∞`).  A constant with a `δ` off the reals has no value
/// and so no sign ([`hidden_zero`]'s convention; up to 0.50 `evalf` took
/// `δ(i)` for 0, and `lim_{x→∞} x·(δ(1 + i) + 1)` was `∞`).
///
/// [`constant_realness`]: crate::transforms::realness::constant_realness
/// [`constant_zero_decision`]: crate::transforms::eval::constant_zero_decision
fn numeric_sign(arena: &mut Arena, e: ExprId) -> Option<i32> {
    use crate::transforms::evalf::{ZeroSearch, evalf_verdict};
    if !crate::base::walk::free_symbols(arena, e).is_empty()
        || crate::base::walk::has_unevaluated(arena, e)
        || crate::calculus::calculus_util::dirac_delta_off_reals(arena, e)
    {
        return None;
    }
    let cap = evalf_verdict(arena, e, NUMERIC_SIGN_DIGITS, ZeroSearch::Cap).ok()?;
    let z = match cap.proven() {
        Some(z) => z,
        None => match evalf_verdict(arena, e, NUMERIC_SIGN_DIGITS, ZeroSearch::Deep)
            .ok()
            .and_then(|deep| deep.proven())
        {
            Some(z) => z,
            None => {
                let zero = Truth::from(crate::transforms::eval::constant_zero_decision(arena, e))
                    .is_true()
                    || logarithms_cancel(arena, e);
                tracing::debug!(
                    constant = %arena.display(e),
                    zero,
                    "numeric_sign: zero to the precision reached; exact tests"
                );
                return zero.then_some(0);
            }
        },
    };
    if z.0.is_zero() && z.1.is_zero() {
        return Some(0);
    }
    let mut reals = crate::base::assumptions::AssumptionCache::new();
    let real =
        crate::transforms::realness::constant_realness(arena, e, NUMERIC_SIGN_DIGITS, &mut reals);
    if !Truth::from(real).is_true() {
        return None;
    }
    if crate::base::bigfloat::is_sign_positive(&z.0) {
        Some(1)
    } else if z.0.is_negative() {
        Some(-1)
    } else {
        None
    }
}

/// Digits at which [`numeric_sign`] evaluates a constant.
const NUMERIC_SIGN_DIGITS: u32 = 20;

/// Is the symbol-free constant `c` exactly 0 by the logarithm identities,
/// applied only where they hold (`log_combine` and `expand_log` without
/// `force`)?  The numerator over a common denominator proved nonzero is
/// tried, so `(ln(2/3) − ln(4/3))/ln 2 + 1` is 0: its numerator `ln(2/3) −
/// ln(4/3) + ln 2` combines to `ln 1`.  Gruntz's leading coefficients and
/// exponents are such sums (`ln 16 − 4·ln 2`, `½·ln(2π) − ½·ln 2 −
/// ½·ln π`), which no evaluation proves 0 ([`numeric_sign`]).
fn logarithms_cancel(arena: &mut Arena, c: ExprId) -> bool {
    use crate::transforms::evalf::{ZeroSearch, evalf_verdict};
    let has_ln = crate::base::walk::post_order_ids(arena, c)
        .iter()
        .any(|&id| matches!(arena.node(id), ExprNode::Ln(_)));
    if !has_ln {
        return false;
    }
    let (numerator, denominator) = arena.as_numer_denom_expr(c);
    if denominator != arena.one() {
        let nonzero = evalf_verdict(arena, denominator, 16, ZeroSearch::Cap)
            .ok()
            .and_then(|v| v.proven())
            .is_some_and(|z| !(z.0.is_zero() && z.1.is_zero()));
        if !nonzero {
            return false;
        }
    }
    let numerator = crate::transforms::expand::expand(arena, numerator);
    let numerator = crate::transforms::eval::eval(arena, numerator);
    let combined = crate::simplify::log_combine::log_combine(arena, numerator);
    let combined = crate::transforms::eval::eval(arena, combined);
    if arena.is_zero_structural(combined) {
        return true;
    }
    let expanded = crate::simplify::log_expand::expand_log(arena, numerator);
    let expanded = crate::transforms::eval::eval(arena, expanded);
    arena.is_zero_structural(expanded)
}

fn sign_of_ratio(r: &Q) -> i32 {
    if r.is_positive() {
        1
    } else if r.is_negative() {
        -1
    } else {
        0
    }
}

/// Sign of a symbolic constant via the assumption system.
fn assumption_sign(arena: &Arena, e: ExprId) -> Option<i32> {
    use crate::base::assumptions::{AssumptionCache, Props};
    let mut cache = AssumptionCache::new();
    if Truth::from(cache.query(arena, e, Props::POSITIVE)).is_true() {
        return Some(1);
    }
    if Truth::from(cache.query(arena, e, Props::NEGATIVE)).is_true() {
        return Some(-1);
    }
    if Truth::from(cache.query(arena, e, Props::ZERO)).is_true() {
        return Some(0);
    }
    None
}

// ═══════════════════════════════════════════════════════════════════════════
// (b) Compositional rule
// ═══════════════════════════════════════════════════════════════════════════

/// Wrap a finite candidate: evaluate and validate.
fn finite_candidate(arena: &mut Arena, v: ExprId, var: ExprId) -> Option<ExprId> {
    let v = crate::transforms::eval::eval(arena, v);
    is_finite_limit_value(arena, v, var).then_some(v)
}

/// A rule's result from a finite candidate ([`finite_candidate`]).
fn finite_result(
    arena: &mut Arena,
    v: ExprId,
    var: ExprId,
) -> Option<Result<LimVal, SymplexError>> {
    finite_candidate(arena, v, var).map(|v| Ok(LimVal::exact(v)))
}

/// A rule's result that is exactly `v`.
fn exact_result(v: ExprId) -> Option<Result<LimVal, SymplexError>> {
    Some(Ok(LimVal::exact(v)))
}

/// The rule proves that the limit does not exist.
fn no_limit() -> Option<Result<LimVal, SymplexError>> {
    Some(Err(fail(
        "the function oscillates or is undefined as its argument diverges",
    )))
}

/// `±oo + i·im` as a rule's result.
fn real_infinity_plus(
    arena: &mut Arena,
    positive: bool,
    im: ExprId,
    var: ExprId,
) -> Option<Result<LimVal, SymplexError>> {
    let (dir, axis) = if positive {
        (arena.one(), Axis::RealPos)
    } else {
        (arena.neg_one(), Axis::RealNeg)
    };
    let i = arena.i_unit();
    let offset = arena.mul(&[i, im]);
    let offset = crate::transforms::eval::eval(arena, offset);
    infinite_value(
        arena,
        Infinite {
            dir,
            axis,
            offset: Some(offset),
        },
        var,
    )
    .map(Ok)
}

/// `±I·oo + re` as a rule's result.
fn imaginary_infinity_plus(
    arena: &mut Arena,
    positive: bool,
    re: ExprId,
    var: ExprId,
) -> Option<Result<LimVal, SymplexError>> {
    let i = arena.i_unit();
    let (dir, axis) = if positive {
        (i, Axis::ImagPos)
    } else {
        (arena.neg(i), Axis::ImagNeg)
    };
    let re = crate::transforms::eval::eval(arena, re);
    infinite_value(
        arena,
        Infinite {
            dir,
            axis,
            offset: Some(re),
        },
        var,
    )
    .map(Ok)
}

/// `c·g` for a constant `c` and `g` tending to the infinity `inf`: the
/// direction turns by `arg c`, the perpendicular component scales with it
/// (and stays unknown when an off-axis direction turns onto an axis).
fn scale_inf(arena: &mut Arena, inf: Infinite, c: ExprId) -> Option<Infinite> {
    let d = arena.mul(&[c, inf.dir]);
    let d = crate::transforms::eval::eval(arena, d);
    let axis = direction_axis(arena, d)?;
    let offset = match (inf.axis, axis) {
        (_, Axis::Other) => None,
        (Axis::Other, _) => return None,
        _ => inf.offset.map(|o| {
            let p = arena.mul(&[c, o]);
            crate::transforms::eval::eval(arena, p)
        }),
    };
    Some(Infinite {
        dir: d,
        axis,
        offset,
    })
}

/// `c·g` for a constant `c` with parameters whose direction is not known
/// (`y − 1`: [`scale_inf`] declines) and `g` tending to an infinity on an
/// axis with a finite perpendicular part `p ≠ 0`: `sign(c·d)·∞ + c·p`, the
/// value [`scale_inf`] gives for every numeric `c` (`2·Γ(0, x) → ∞ − 2πi` at
/// `0⁻`), generic in the parameters as every limit here.  `None` when `p`
/// is 0 or not known: the Gruntz algorithm gives the direction `sign(c)·∞`.
///
/// Up to 0.58 the Gruntz algorithm's `sign(c)·∞` was the value whatever
/// `p`: `limit((y − 1)·Γ(0, x), x, 0, '−')` was `sign(y − 1)·∞` (`Γ(0, x) → ∞
/// − iπ` there), equal to the limit from the right, so that the two-sided
/// limit was claimed.
///
/// A `c` that is 0 on a region of its parameters has no direction there
/// (`⌊y⌋·E₁(x)` is 0 for `0 ≤ y < 1`): declined too.
fn parametric_scale(arena: &mut Arena, inf: Infinite, c: ExprId, var: ExprId) -> Option<LimVal> {
    if crate::base::walk::free_symbols(arena, c).is_empty() || contains_singular_atom(arena, c) {
        return None;
    }
    ZeroDecision::decide(arena, c).nonzero()?;
    let (unit, perp) = unit_and_perpendicular(arena, inf)?;
    if arena.is_zero_structural(perp) {
        return None;
    }
    let v = scaled_direction(arena, unit, perp, c);
    is_valid_limit_value(arena, v, var).then_some(LimVal::exact(v))
}

/// The unit of the axis of `inf` and its perpendicular part; `None` off the
/// axes and for a part that diverges or is not known.
fn unit_and_perpendicular(arena: &mut Arena, inf: Infinite) -> Option<(ExprId, ExprId)> {
    let o = inf.offset?;
    let i = arena.i_unit();
    let (unit, perp) = match inf.axis {
        Axis::RealPos | Axis::RealNeg => {
            let (_, im) = const_parts(arena, o)?;
            let unit = if inf.axis == Axis::RealPos {
                arena.one()
            } else {
                arena.neg_one()
            };
            (unit, arena.mul(&[i, im]))
        }
        Axis::ImagPos | Axis::ImagNeg => {
            let (re, _) = const_parts(arena, o)?;
            let unit = if inf.axis == Axis::ImagPos {
                i
            } else {
                arena.neg(i)
            };
            (unit, re)
        }
        Axis::Other => return None,
    };
    Some((unit, crate::transforms::eval::eval(arena, perp)))
}

/// `sign(c·unit)·∞ + c·perp`: `c` times an infinity on the axis of `unit` with
/// the perpendicular part `perp`, for a constant `c ≠ 0` (its condition on the
/// parameters is the caller's: a quotient `c/|c|` carries none here).
fn scaled_direction(arena: &mut Arena, unit: ExprId, perp: ExprId, c: ExprId) -> ExprId {
    let d = arena.mul(&[c, unit]);
    let d = crate::transforms::eval::eval(arena, d);
    let s = arena.sign(d);
    let oo = arena.infinity();
    let base = arena.mul(&[s, oo]);
    let shift = arena.mul(&[c, perp]);
    let v = arena.add(&[base, shift]);
    let v = crate::transforms::eval::eval(arena, v);
    crate::base::canon::without_guards(arena, v)
}

/// The parameters of a limit read as real: a real symbol for each symbol
/// without declared assumptions.
struct RealParameters {
    /// The real symbols.
    real: Vec<ExprId>,
    /// The symbols they stand for.
    symbols: Vec<ExprId>,
}

impl RealParameters {
    /// Those of the `exprs`, but for the variable `t`.
    fn of(arena: &mut Arena, exprs: &[ExprId], t: ExprId) -> Self {
        use crate::base::assumptions::{Assumptions, Props};
        let mut symbols: Vec<ExprId> = Vec::new();
        for &e in exprs {
            for s in crate::base::walk::free_symbols(arena, e) {
                if s != t
                    && !symbols.contains(&s)
                    && matches!(*arena.node(s), ExprNode::Symbol(sid)
                        if arena.symbol_assumptions(sid) == Assumptions::default())
                {
                    symbols.push(s);
                }
            }
        }
        let real = (0..symbols.len())
            .map(|i| {
                let r = arena.internal_symbol(&format!("__real_parameter{i}"));
                if let ExprNode::Symbol(sid) = *arena.node(r) {
                    let mut a = Assumptions::default();
                    a.assert_true(Props::REAL);
                    arena.set_symbol_assumptions(sid, a);
                }
                r
            })
            .collect();
        RealParameters { real, symbols }
    }

    fn replace(arena: &mut Arena, e: ExprId, from: &[ExprId], to: &[ExprId]) -> ExprId {
        let mut e = e;
        for (&f, &t) in from.iter().zip(to) {
            e = crate::transforms::subs::subs(arena, e, f, t);
        }
        crate::transforms::eval::eval(arena, e)
    }

    /// `e` with the real symbols.
    fn read(&self, arena: &mut Arena, e: ExprId) -> ExprId {
        Self::replace(arena, e, &self.symbols, &self.real)
    }

    /// `e` with the symbols it was given in.
    fn restore(&self, arena: &mut Arena, e: ExprId) -> ExprId {
        Self::replace(arena, e, &self.real, &self.symbols)
    }
}

/// The axis of the direction of a constant `k` with parameters read as
/// real.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParametricAxis {
    /// `k` is real.
    Real,
    /// `k` is `i` times this real quantity.
    Imaginary(ExprId),
    /// Both parts of `k` are proved nonzero.
    Off,
    /// The parts of `k` are not known, or not whether they are 0
    /// (`J_{−1/2}(k − 2)`, real or imaginary by the sign of `k − 2`).
    Unknown,
}

impl ParametricAxis {
    fn of(arena: &mut Arena, k: ExprId) -> Self {
        let Some((re, im)) = const_parts(arena, k) else {
            return ParametricAxis::Unknown;
        };
        let (re_zero, im_zero) = (is_zero_value(arena, re), is_zero_value(arena, im));
        if im_zero.is_true() {
            ParametricAxis::Real
        } else if re_zero.is_true() {
            ParametricAxis::Imaginary(im)
        } else if re_zero.is_false() && im_zero.is_false() {
            ParametricAxis::Off
        } else {
            ParametricAxis::Unknown
        }
    }

    /// Adds a constant `c` (its parameters read as real) to the finite part
    /// of an infinity in this direction: its perpendicular part, or `c` itself
    /// where that is not known (`x·y + Bi(i)` at `∞` is `sign(y)·∞ + Bi(i)`; the
    /// parallel part it may hold is absorbed).  `k` is the direction.
    fn add_constant(self, arena: &mut Arena, part: &mut FinitePart, c: ExprId, k: ExprId) {
        if self == ParametricAxis::Unknown
            && let Some(d) = ZeroDecision::decide(arena, k).nonzero()
        {
            // `Ci(k)` next to `sign(Ci(k))·∞` lies along it.
            let q = div_by(arena, c, d);
            let q = small_ratsimp(arena, q);
            if const_parts(arena, q).is_some_and(|(_, im)| arena.is_zero_structural(im)) {
                return;
            }
        }
        match (self, const_parts(arena, c)) {
            (ParametricAxis::Off, _) => {}
            (ParametricAxis::Real, Some((_, im))) => part.perpendicular.push(im),
            (ParametricAxis::Imaginary(_), Some((re, _))) => part.perpendicular.push(re),
            _ => part.whole.push(c),
        }
    }

    /// The finite part as one constant.
    fn finish(self, arena: &mut Arena, part: FinitePart) -> ExprId {
        let p = arena.add(&part.perpendicular);
        let p = crate::transforms::eval::eval(arena, p);
        let p = if let ParametricAxis::Imaginary(_) = self {
            p
        } else {
            let i = arena.i_unit();
            arena.mul(&[i, p])
        };
        let mut terms = part.whole;
        terms.push(p);
        let sum = arena.add(&terms);
        crate::transforms::eval::eval(arena, sum)
    }
}

/// The finite part next to an infinity in a direction with parameters.
#[derive(Default)]
struct FinitePart {
    /// Real quantities along the axis perpendicular to the direction.
    perpendicular: Vec<ExprId>,
    /// Constants as they are.
    whole: Vec<ExprId>,
}

/// `v + c` for the limit `v`, an infinity in a direction with parameters
/// ([`parametric_direction`]) next to its finite part, and a finite `c`;
/// `None` when `v` is no such value.
fn parametric_plus(arena: &mut Arena, v: LimVal, c: ExprId, var: ExprId) -> Option<LimVal> {
    let (d, _) = split_infinite(arena, v.value)?;
    let oo = arena.infinity();
    let bare = arena.mul(&[d, oo]);
    let k = parametric_direction(arena, bare)?;
    if v.weak || arena.is_zero_structural(c) {
        return Some(v);
    }
    let parameters = RealParameters::of(arena, &[k, c], var);
    let k_real = parameters.read(arena, k);
    let axis = ParametricAxis::of(arena, k_real);
    let c_real = parameters.read(arena, c);
    let terms: Vec<ExprId> = match arena.node(c_real) {
        ExprNode::Add(ts) => ts.to_vec(),
        _ => vec![c_real],
    };
    let mut part = FinitePart::default();
    for t in terms {
        axis.add_constant(arena, &mut part, t, k_real);
    }
    let shift = axis.finish(arena, part);
    let shift = parameters.restore(arena, shift);
    let value = arena.add(&[v.value, shift]);
    let value = crate::transforms::eval::eval(arena, value);
    is_valid_limit_value(arena, value, var).then_some(LimVal::exact(value))
}

/// The constant `k` of a limit value `±sign(k)·∞` whose direction holds
/// parameters (the Gruntz algorithm's value for a leading coefficient of
/// unknown direction), with nothing said about a finite part.
fn parametric_direction(arena: &mut Arena, value: ExprId) -> Option<ExprId> {
    if !is_infinite_form(arena, value) {
        return None;
    }
    let (d, o) = split_infinite(arena, value)?;
    if !arena.is_zero_structural(o) {
        return None;
    }
    let (negated, s) = match arena.node(d).clone() {
        ExprNode::Neg(a) => (true, a),
        ExprNode::Mul(cs) if cs.len() == 2 && cs[0] == arena.neg_one() => (true, cs[1]),
        _ => (false, d),
    };
    let ExprNode::Sign(k) = *arena.node(s) else {
        return None;
    };
    if crate::base::walk::free_symbols(arena, k).is_empty() {
        return None;
    }
    Some(if negated { arena.neg(k) } else { k })
}

/// Is `expr` built from functions of `var` without branch cuts or steps
/// (rational functions, `exp`, the trigonometric and hyperbolic functions,
/// `Γ`, …)?  Such a function is single-valued around a point, and its
/// behaviour there is the same from both sides: two equal one-sided
/// limits need no comparison of their finite parts
/// ([`finite_parts_agree`]).
fn single_valued_in(arena: &Arena, expr: ExprId, var: ExprId) -> bool {
    if has_directional_nodes(arena, expr, var) {
        return false;
    }
    !crate::base::walk::post_order_ids(arena, expr)
        .into_iter()
        .any(|id| {
            if !crate::base::walk::contains(arena, id, var) {
                return false;
            }
            match *arena.node(id) {
                ExprNode::Arg(_)
                | ExprNode::Re(_)
                | ExprNode::Im(_)
                | ExprNode::Conjugate(_)
                | ExprNode::Atan2(..) => true,
                // (a power of the variable with an exponent that is no integer)
                ExprNode::Pow(b, e) => {
                    crate::base::walk::contains(arena, b, var)
                        && arena.as_num(e).is_none_or(|r| !r.is_integer())
                }
                _ => branch_cut_of(arena, id)
                    .is_some_and(|(a, _)| crate::base::walk::contains(arena, a, var)),
            }
        })
}

/// Do the one-sided limits of `expr` at the finite `point`, both the
/// infinity `sign(k)·∞` in the direction of a constant `k` with parameters,
/// have the same component perpendicular to it?  The direction alone does
/// not say: `(y − 1)·Γ(0, x) + x` tends to `sign(y − 1)·∞` from both sides
/// of 0, with the finite part `−iπ·(y − 1)` from the left only.  Decided on
/// `expr/k` (`k ≠ 0` for generic parameters), which tends to `+∞`: both
/// sides with the same finite imaginary part, or both with a diverging
/// one.  `Err` when they differ or are not determined.
fn finite_parts_agree(
    arena: &mut Arena,
    expr: ExprId,
    ap: &Approach,
    k: ExprId,
    depth: usize,
) -> Result<(), SymplexError> {
    let undetermined = || {
        fail(
            "the finite parts of the one-sided limits, infinite in a direction with parameters, \
             could not be compared",
        )
    };
    let k = ZeroDecision::decide(arena, k)
        .nonzero()
        .ok_or_else(undetermined)?;
    let q = div_by(arena, expr, k);
    let q = crate::transforms::eval::eval(arena, q);
    // (`(y − 1)·ln x/(1 − y)` is `−ln x`)
    let q = if crate::transforms::pattern::tree_size_capped(arena, q, MAX_EXPAND_SIZE + 1)
        <= MAX_EXPAND_SIZE
    {
        crate::simplify::ratsimp::ratsimp(arena, q)
    } else {
        q
    };
    // `Some(b)`: the imaginary part tends to `b`; `None`: it diverges.
    let side = |arena: &mut Arena, dir: Direction| -> Result<Option<ExprId>, SymplexError> {
        let v = limit_val_parts(arena, q, ap.var, ap.point, dir, depth + 1, true)?;
        match kind_of(arena, v) {
            Some(Kind::Infinite(Infinite {
                axis: Axis::RealPos,
                offset,
                ..
            })) => match offset {
                Some(o) => {
                    let (_, im) = const_parts(arena, o).ok_or_else(undetermined)?;
                    Ok(Some(im))
                }
                None => Ok(None),
            },
            _ => Err(undetermined()),
        }
    };
    match (
        side(arena, Direction::Right)?,
        side(arena, Direction::Left)?,
    ) {
        (None, None) => Ok(()),
        (Some(a), Some(b)) if same_value(arena, a, b) => Ok(()),
        (Some(_), Some(_)) => Err(fail(
            "left and right limits differ in the finite part next to an infinity in a direction \
             with parameters",
        )),
        _ => Err(undetermined()),
    }
}

/// `e^g` for `g` tending to the infinity `inf`.
fn exp_of_infinite(
    arena: &mut Arena,
    inf: Infinite,
    g: ExprId,
    ap: &Approach,
) -> Option<Result<LimVal, SymplexError>> {
    match inf.axis {
        Axis::RealNeg => exact_result(arena.zero()),
        Axis::RealPos => {
            let Some(o) = inf.offset else {
                // |e^g| → ∞ while its argument `Im g` diverges.
                return no_limit();
            };
            if eventually_real(arena, g, ap) {
                return exact_result(arena.infinity());
            }
            let b = offset_im(arena, o)?;
            if const_sign(arena, b)? == 0 {
                // Direction 1, but the imaginary part `e^{Re g}·sin(Im g)`
                // is unknown: left to the Gruntz algorithm.
                return None;
            }
            let i = arena.i_unit();
            let ib = arena.mul(&[i, b]);
            let d = arena.exp(ib);
            let d = crate::transforms::eval::eval(arena, d);
            if direction_axis(arena, d)? != Axis::Other {
                return None;
            }
            infinite_value(
                arena,
                Infinite {
                    dir: d,
                    axis: Axis::Other,
                    offset: None,
                },
                ap.var,
            )
            .map(Ok)
        }
        // |e^g| → e^{Re g} while the argument `Im g` diverges.
        Axis::ImagPos | Axis::ImagNeg => inf.offset.and_then(|_| no_limit()),
        Axis::Other => match re_sign_of(arena, &inf)? {
            s if s > 0 => no_limit(),
            s if s < 0 => exact_result(arena.zero()),
            _ => None,
        },
    }
}

/// `ln g` for `g` tending to the infinity `inf`: `ln|g| + i·arg g` with
/// `arg g → arg d`, and `±π` along the negative axis by the side of the cut
/// `g` approaches from (`ln(−x) → oo + iπ`, `ln(2ix) → oo + iπ/2`).
fn ln_of_infinite(
    arena: &mut Arena,
    inf: Infinite,
    g: ExprId,
    ap: &Approach,
) -> Option<Result<LimVal, SymplexError>> {
    let pi = arena.pi();
    let half = arena.rational(1, 2);
    let im = match inf.axis {
        Axis::RealPos => arena.zero(),
        Axis::ImagPos => arena.mul(&[half, pi]),
        Axis::ImagNeg => {
            let h = arena.mul(&[half, pi]);
            arena.neg(h)
        }
        Axis::Other => const_arg(arena, inf.dir)?,
        Axis::RealNeg => {
            if eventually_real(arena, g, ap) || im_sign_of(arena, &inf)? > 0 {
                pi
            } else {
                arena.neg(pi)
            }
        }
    };
    real_infinity_plus(arena, true, im, ap.var)
}

/// `g^r` (constant rational `r`) for `g` tending to the infinity `inf`.
fn pow_of_infinite(
    arena: &mut Arena,
    inf: Infinite,
    base: ExprId,
    exp: ExprId,
    r: &Q,
    ap: &Approach,
) -> Option<Result<LimVal, SymplexError>> {
    if r.is_zero() {
        return exact_result(arena.one());
    }
    if r.is_negative() {
        return exact_result(arena.zero());
    }
    let one = Q::from_integer(BigInt::from(1));
    let weak_oo = |arena: &Arena| {
        Some(Ok(LimVal {
            value: arena.infinity(),
            weak: true,
        }))
    };
    match inf.axis {
        Axis::RealPos => {
            if eventually_real(arena, base, ap) {
                return exact_result(arena.infinity());
            }
            // `Im(g^r) ≈ r·Im g·(Re g)^{r−1}`: it tends to 0 for `r < 1`
            // and a bounded `Im g`, and diverges for `r > 1` when `Im g`
            // tends to `b ≠ 0` or diverges.
            match inf.offset {
                Some(_) if *r < one => exact_result(arena.infinity()),
                Some(o) => {
                    let b = offset_im(arena, o)?;
                    if const_sign(arena, b)? != 0 {
                        weak_oo(arena)
                    } else {
                        None
                    }
                }
                None if *r > one => weak_oo(arena),
                None => None,
            }
        }
        Axis::RealNeg => {
            if !eventually_real(arena, base, ap) {
                // The side of the cut decides: left to the Gruntz algorithm.
                return None;
            }
            // `g^r = |g|^r·e^{iπr}` exactly.
            let d = if r.is_integer() {
                let odd = (r.to_integer() % BigInt::from(2)) != BigInt::zero();
                if odd { arena.neg_one() } else { arena.one() }
            } else {
                let i = arena.i_unit();
                let pi = arena.pi();
                let ph = arena.mul(&[i, pi, exp]);
                let d = arena.exp(ph);
                crate::transforms::eval::eval(arena, d)
            };
            let axis = direction_axis(arena, d)?;
            let offset = (axis != Axis::Other).then(|| arena.zero());
            infinite_value(
                arena,
                Infinite {
                    dir: d,
                    axis,
                    offset,
                },
                ap.var,
            )
            .map(Ok)
        }
        _ => {
            // `arg g → arg d`, away from the cut: the direction is `d^r`.
            let d = arena.pow(inf.dir, exp);
            let d = crate::transforms::eval::eval(arena, d);
            if direction_axis(arena, d)? != Axis::Other {
                return None;
            }
            infinite_value(
                arena,
                Infinite {
                    dir: d,
                    axis: Axis::Other,
                    offset: None,
                },
                ap.var,
            )
            .map(Ok)
        }
    }
}

/// `Γ(g)` (or `g!`) for `g` tending to the infinity `inf`.  Off the
/// positive axis `|Γ(z)| → 0` (Stirling: `Re(z ln z − z) → −∞`); along it
/// a non-real `g` turns: `arg Γ(x + ib) ≈ b·ln x`, no limit.
fn gamma_of_infinite(
    arena: &mut Arena,
    inf: Infinite,
    g: ExprId,
    ap: &Approach,
    factorial: bool,
) -> Option<Result<LimVal, SymplexError>> {
    let real = eventually_real(arena, g, ap);
    match inf.axis {
        Axis::RealPos => {
            if real {
                return exact_result(arena.infinity());
            }
            let b = offset_im(arena, inf.offset?)?;
            if const_sign(arena, b)? != 0 {
                return no_limit();
            }
            None
        }
        Axis::RealNeg => {
            if real {
                return if factorial {
                    None
                } else {
                    Some(Err(fail("Γ(x) has no limit as x → −∞")))
                };
            }
            let b = offset_im(arena, inf.offset?)?;
            if const_sign(arena, b)? != 0 {
                return exact_result(arena.zero());
            }
            None
        }
        Axis::ImagPos | Axis::ImagNeg => inf.offset.and_then(|_| exact_result(arena.zero())),
        Axis::Other => match re_sign_of(arena, &inf)? {
            s if s < 0 => exact_result(arena.zero()),
            s if s > 0 => no_limit(),
            _ => None,
        },
    }
}

/// `F(g)` for a unary function `F` (the node `node`) and `g` tending to
/// the infinity `inf`: the asymptotic values of `F` in each direction
/// (checked against mpmath at `10²⁰` in the directions `±1`, `±i`, `±1 ± i`).
/// `None` when the rule does not decide.
fn unary_of_infinite(
    arena: &mut Arena,
    node: &ExprNode,
    g: ExprId,
    inf: Infinite,
    ap: &Approach,
) -> Option<Result<LimVal, SymplexError>> {
    let var = ap.var;
    let pi = arena.pi();
    let half = arena.rational(1, 2);
    let half_pi = arena.mul(&[half, pi]);
    let neg_half_pi = arena.neg(half_pi);
    let positive = matches!(inf.axis, Axis::RealPos);
    let negative = matches!(inf.axis, Axis::RealNeg);
    match node {
        // `atan z → ±π/2` with the sign of `Re z` (and on its cut, the
        // imaginary axis, `+π/2` above, `−π/2` below).
        ExprNode::Atan(_) => {
            let s = match re_sign_of(arena, &inf) {
                Some(s) if s != 0 => s,
                _ if matches!(inf.axis, Axis::ImagPos | Axis::ImagNeg)
                    && real_part_vanishes(arena, g, ap) =>
                {
                    if inf.axis == Axis::ImagPos {
                        1
                    } else {
                        -1
                    }
                }
                _ => return None,
            };
            exact_result(if s > 0 { half_pi } else { neg_half_pi })
        }
        // `tanh z → ±1` as `Re z → ±∞`.
        ExprNode::Tanh(_) => match re_sign_of(arena, &inf)? {
            s if s > 0 => exact_result(arena.one()),
            s if s < 0 => exact_result(arena.neg_one()),
            _ => None,
        },
        ExprNode::Erf(_) if positive => exact_result(arena.one()),
        ExprNode::Erf(_) if negative => exact_result(arena.neg_one()),
        ExprNode::Erfc(_) if positive => exact_result(arena.zero()),
        ExprNode::Erfc(_) if negative => exact_result(arena.int(2)),
        ExprNode::Abs(_) => exact_result(arena.infinity()),
        // `sinh g ≈ ±e^{±g}/2`, `cosh g ≈ e^{±g}/2` as `Re g → ±∞`.
        ExprNode::Sinh(_) | ExprNode::Cosh(_) => {
            let is_sinh = matches!(node, ExprNode::Sinh(_));
            match inf.axis {
                Axis::RealPos | Axis::RealNeg => {
                    let Some(o) = inf.offset else {
                        return no_limit();
                    };
                    if eventually_real(arena, g, ap) {
                        return exact_result(if positive || !is_sinh {
                            arena.infinity()
                        } else {
                            arena.neg_infinity()
                        });
                    }
                    let b = offset_im(arena, o)?;
                    if const_sign(arena, b)? == 0 {
                        return None;
                    }
                    let i = arena.i_unit();
                    let ib = arena.mul(&[i, b]);
                    let ib = if positive { ib } else { arena.neg(ib) };
                    let d = arena.exp(ib);
                    let d = if is_sinh && negative { arena.neg(d) } else { d };
                    let d = crate::transforms::eval::eval(arena, d);
                    if direction_axis(arena, d)? != Axis::Other {
                        return None;
                    }
                    infinite_value(
                        arena,
                        Infinite {
                            dir: d,
                            axis: Axis::Other,
                            offset: None,
                        },
                        var,
                    )
                    .map(Ok)
                }
                // A bounded oscillation (`Re g → a`).
                Axis::ImagPos | Axis::ImagNeg => inf.offset.and_then(|_| no_limit()),
                // `|F(g)| → ∞` while the argument `Im g` diverges.
                Axis::Other => no_limit(),
            }
        }
        // `sin`, `cos`: a bounded oscillation along the real axis, growth
        // with a turning argument off the axes; along the imaginary axis
        // `sin(±iy + a) ≈ ±(i/2)e^{y ∓ ia}`, `cos(±iy + a) ≈ e^{y ∓ ia}/2`.
        ExprNode::Sin(_) | ExprNode::Cos(_) => {
            let is_sin = matches!(node, ExprNode::Sin(_));
            match inf.axis {
                Axis::RealPos | Axis::RealNeg | Axis::Other => no_limit(),
                Axis::ImagPos | Axis::ImagNeg => {
                    let up = inf.axis == Axis::ImagPos;
                    if real_part_vanishes(arena, g, ap) {
                        // `cos(ih) = cosh h`, `sin(ih) = i·sinh h`.
                        return if is_sin {
                            imaginary_infinity_plus(arena, up, arena.zero(), var)
                        } else {
                            exact_result(arena.infinity())
                        };
                    }
                    let (a, _) = const_parts(arena, inf.offset?)?;
                    let i = arena.i_unit();
                    let ia = arena.mul(&[i, a]);
                    let ph = if up { arena.neg(ia) } else { ia };
                    let mut d = arena.exp(ph);
                    if is_sin {
                        let f = if up { i } else { arena.neg(i) };
                        d = arena.mul(&[f, d]);
                    }
                    let d = crate::transforms::eval::eval(arena, d);
                    if direction_axis(arena, d)? != Axis::Other {
                        return None;
                    }
                    infinite_value(
                        arena,
                        Infinite {
                            dir: d,
                            axis: Axis::Other,
                            offset: None,
                        },
                        var,
                    )
                    .map(Ok)
                }
            }
        }
        // `asinh z ≈ ln(2z)` for `Re z > 0`, `−ln(−2z)` for `Re z < 0`; on
        // its cut (`z = iy`) `±(ln 2|y|) ± iπ/2`.
        ExprNode::Asinh(_) => {
            let rs = match re_sign_of(arena, &inf) {
                Some(s) if s != 0 => s,
                _ if matches!(inf.axis, Axis::ImagPos | Axis::ImagNeg)
                    && real_part_vanishes(arena, g, ap) =>
                {
                    if inf.axis == Axis::ImagPos {
                        1
                    } else {
                        -1
                    }
                }
                _ => return None,
            };
            let im = match inf.axis {
                Axis::RealPos | Axis::RealNeg => arena.zero(),
                Axis::ImagPos => half_pi,
                Axis::ImagNeg => neg_half_pi,
                Axis::Other => {
                    let a = if rs > 0 {
                        const_arg(arena, inf.dir)?
                    } else {
                        let nd = arena.neg(inf.dir);
                        let a = const_arg(arena, nd)?;
                        arena.neg(a)
                    };
                    crate::transforms::eval::eval(arena, a)
                }
            };
            real_infinity_plus(arena, rs > 0, im, var)
        }
        // `acosh z ≈ ln(2z)` (on the cut below `−1`: `ln(2|z|) + iπ`).
        ExprNode::Acosh(_) => {
            let im = match inf.axis {
                Axis::RealPos => arena.zero(),
                Axis::ImagPos => half_pi,
                Axis::ImagNeg => neg_half_pi,
                Axis::Other => const_arg(arena, inf.dir)?,
                Axis::RealNeg => {
                    if eventually_real(arena, g, ap) || im_sign_of(arena, &inf)? > 0 {
                        pi
                    } else {
                        arena.neg(pi)
                    }
                }
            };
            real_infinity_plus(arena, true, im, var)
        }
        // `atanh z → ±iπ/2` with the sign of `Im z` (on the cut `−iπ/2`
        // beyond `1`, `+iπ/2` beyond `−1`).
        ExprNode::Atanh(_) => {
            let s = match im_sign_of(arena, &inf) {
                Some(s) if s != 0 => s,
                _ if (positive || negative) && eventually_real(arena, g, ap) => {
                    if positive {
                        -1
                    } else {
                        1
                    }
                }
                _ => return None,
            };
            let i = arena.i_unit();
            let v = arena.mul(&[i, if s > 0 { half_pi } else { neg_half_pi }]);
            finite_result(arena, v, var)
        }
        // `asin z ≈ −arg(−iz) + i·ln|2z|` for `Im z > 0`, `arg(iz) − i·ln|2z|`
        // for `Im z < 0` (on the cut: `π/2 − i∞` beyond `1`, `−π/2 + i∞`
        // beyond `−1`); `acos z = π/2 − asin z`.
        ExprNode::Asin(_) | ExprNode::Acos(_) => {
            let s = match im_sign_of(arena, &inf) {
                Some(s) if s != 0 => s,
                _ if (positive || negative) && eventually_real(arena, g, ap) => {
                    if positive {
                        -1
                    } else {
                        1
                    }
                }
                _ => return None,
            };
            let i = arena.i_unit();
            let re = if s > 0 {
                let ni = arena.neg(i);
                let w = arena.mul(&[ni, inf.dir]);
                let w = crate::transforms::eval::eval(arena, w);
                let a = const_arg(arena, w)?;
                arena.neg(a)
            } else {
                let w = arena.mul(&[i, inf.dir]);
                let w = crate::transforms::eval::eval(arena, w);
                const_arg(arena, w)?
            };
            if matches!(node, ExprNode::Asin(_)) {
                imaginary_infinity_plus(arena, s > 0, re, var)
            } else {
                let re = arena.sub(half_pi, re);
                imaginary_infinity_plus(arena, s < 0, re, var)
            }
        }
        _ => None,
    }
}

/// `lim F(g(x)) = F(lim g(x))` for an outer function `F` that is continuous
/// at the inner limit, extended to infinite inner limits via the
/// asymptotic values of `F` in their direction ([`unary_of_infinite`]).
/// Returns `None` when the rule does not apply (the caller then falls
/// through to the Gruntz algorithm); returns `Some(Err(_))` when the rule
/// proves the limit does not exist.
fn try_compose(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    dir: Direction,
    depth: usize,
) -> Option<Result<LimVal, SymplexError>> {
    let node = arena.node(expr).clone();
    let ap = Approach { var, point, dir };

    // Helper: limit of a sub-expression with the same direction.
    let inner_limit = |arena: &mut Arena, inner: ExprId| -> Option<LimVal> {
        limit_val(arena, inner, var, point, dir, depth + 1).ok()
    };
    // The limit of a factor of a product, an infinite one without its
    // perpendicular part (see `product_of_limits`).
    let factor_limit = |arena: &mut Arena, inner: ExprId| -> Option<LimVal> {
        limit_val_parts(arena, inner, var, point, dir, depth + 1, false).ok()
    };

    match node {
        // ── Linear combinations with a single var-dependent part ──
        // An infinite part keeps the constant's component perpendicular to
        // its direction: `x − i → oo − I` (it was `oo`).
        ExprNode::Add(ref children) => {
            let (consts, deps) = split_by_var(arena, children, var);
            if deps.len() > 1 {
                return sum_of_limits(arena, expr, &consts, &deps, &ap, &inner_limit);
            }
            if deps.len() != 1 || consts.is_empty() {
                return None;
            }
            let c = arena.add(&consts);
            let l = inner_limit(arena, deps[0])?;
            let Some(kind) = kind_of(arena, l) else {
                return parametric_plus(arena, l, c, var).map(Ok);
            };
            match kind {
                Kind::Finite(l) => {
                    let s = arena.add(&[c, l]);
                    finite_result(arena, s, var)
                }
                Kind::Infinite(inf) => {
                    let offset = inf.offset.map(|o| {
                        let s = arena.add(&[o, c]);
                        crate::transforms::eval::eval(arena, s)
                    });
                    infinite_value(arena, Infinite { offset, ..inf }, var).map(Ok)
                }
            }
        }
        ExprNode::Mul(ref children) => {
            let (consts, deps) = split_by_var(arena, children, var);
            if deps.len() > 1 {
                return product_of_limits(arena, expr, &consts, &deps, &ap, &factor_limit);
            }
            if deps.len() != 1 || consts.is_empty() {
                return None;
            }
            let c = arena.mul(&consts);
            let l = inner_limit(arena, deps[0])?;
            match kind_of(arena, l)? {
                Kind::Finite(l) => {
                    let p = arena.mul(&[c, l]);
                    finite_result(arena, p, var)
                }
                Kind::Infinite(inf) => match scale_inf(arena, inf, c) {
                    Some(scaled) => infinite_value(arena, scaled, var).map(Ok),
                    None => parametric_scale(arena, inf, c, var).map(Ok),
                },
            }
        }
        ExprNode::Neg(inner) => {
            let l = inner_limit(arena, inner)?;
            match kind_of(arena, l)? {
                Kind::Finite(l) => {
                    let n = arena.neg(l);
                    finite_result(arena, n, var)
                }
                Kind::Infinite(inf) => {
                    let m1 = arena.neg_one();
                    let scaled = scale_inf(arena, inf, m1)?;
                    infinite_value(arena, scaled, var).map(Ok)
                }
            }
        }

        // ── Powers with a constant exponent ──
        ExprNode::Pow(base, exp) if !crate::base::walk::contains(arena, exp, var) => {
            let k = arena.as_num(exp).cloned();
            let l = inner_limit(arena, base)?;
            match kind_of(arena, l)? {
                Kind::Finite(l) => {
                    // A zero in disguise counts (`−π/2 − asin(−2) + i·ln(2 + √3)`,
                    // the limit of `asin(−2 + ix) − asin(−2)` at `0⁺`: its
                    // reciprocal was a "finite" `1/0`).
                    match is_zero_value(arena, l) {
                        // 0^k: continuous only for definite positive k.
                        crate::base::truth::Truth::True => {
                            return match &k {
                                Some(r) if r.is_positive() => exact_result(arena.zero()),
                                _ => None,
                            };
                        }
                        crate::base::truth::Truth::Unknown => return None,
                        crate::base::truth::Truth::False => {}
                    }
                    let fractional = k.as_ref().is_none_or(|r| !r.is_integer());
                    let l_sign = const_sign(arena, l);
                    if l_sign.is_none() && fractional {
                        // Symbolic base of unknown sign with a non-integer
                        // exponent — could be complex; leave to Gruntz.
                        return None;
                    }
                    // A negative limit of the base lies on the cut of a
                    // fractional power: the principal value there is the
                    // limit only for a real base (see `limit_on_branch_cut`).
                    if l_sign == Some(-1) && fractional && !inner_known_real(arena, base) {
                        return None;
                    }
                    let p = arena.pow(l, exp);
                    finite_result(arena, p, var)
                }
                Kind::Infinite(inf) => pow_of_infinite(arena, inf, base, exp, &k?, &ap),
            }
        }

        // ── Constant base, variable exponent: c^g = e^{g·ln c} ──
        ExprNode::Pow(base, exp) if !crate::base::walk::contains(arena, base, var) => {
            let c = arena.as_num(base).cloned()?;
            if !c.is_positive() {
                return None;
            }
            let l = inner_limit(arena, exp)?;
            let one = Ratio::from_integer(BigInt::from(1));
            match kind_of(arena, l)? {
                Kind::Finite(l) => {
                    let p = arena.pow(base, l);
                    finite_result(arena, p, var)
                }
                Kind::Infinite(_) if c == one => exact_result(arena.one()),
                Kind::Infinite(inf) => {
                    let ln_c = arena.ln(base);
                    let ln_c = crate::transforms::eval::eval(arena, ln_c);
                    let scaled = scale_inf(arena, inf, ln_c)?;
                    exp_of_infinite(arena, scaled, exp, &ap)
                }
            }
        }

        // ── f^g with both parts variable: exp(g·ln f) ──
        // The principal power is `exp(g·Log f)` for every `f ≠ 0`; with a
        // positive (or `+∞`) limit of `f` the logarithm is continuous there,
        // so the limit is `exp` of the limit of `g·ln f`.  Handing the whole
        // power to Gruntz instead split `(sin x/x)^(1/x²)` into
        // `x^(−x⁻²)·sin(x)^(x⁻²)`, two exponentials of the same class whose
        // cancellation exhausted the recursion depth (`e^(−1/6)`).
        ExprNode::Pow(base, exp) => {
            let lb = inner_limit(arena, base)?;
            let positive = match kind_of(arena, lb)? {
                Kind::Finite(l) => const_sign(arena, l) == Some(1),
                Kind::Infinite(inf) => inf.axis == Axis::RealPos,
            };
            if !positive {
                return None;
            }
            let ln_b = arena.ln(base);
            let prod = arena.mul(&[exp, ln_b]);
            let l = inner_limit(arena, prod)?;
            match kind_of(arena, l)? {
                Kind::Finite(l) => {
                    let p = arena.exp(l);
                    finite_result(arena, p, var)
                }
                Kind::Infinite(inf) => exp_of_infinite(arena, inf, prod, &ap),
            }
        }

        // ── Min / Max: continuous, extended to ±∞ ──
        ExprNode::Min(ref args) | ExprNode::Max(ref args) => {
            let is_min = matches!(node, ExprNode::Min(_));
            let args = args.clone();
            let mut limits = Vec::with_capacity(args.len());
            for &a in &args {
                limits.push(inner_limit(arena, a)?.value);
            }
            // Exact if all are numbers or real infinities: then the values
            // are points of the extended line and `Extended`'s order decides.
            let mut best: Option<(ExprId, Extended<Q>)> = None;
            let mut all_ordered = true;
            let (inf, ninf) = (arena.infinity(), arena.neg_infinity());
            for &l in &limits {
                let value: Extended<Q> = if l == inf {
                    Extended::PosInf
                } else if l == ninf {
                    Extended::NegInf
                } else if contains_singular_atom(arena, l) {
                    return None;
                } else {
                    match arena.as_num(l) {
                        Some(r) => Extended::Finite(r.clone()),
                        None => {
                            all_ordered = false;
                            break;
                        }
                    }
                };
                let better = match &best {
                    None => true,
                    Some((_, bvalue)) => {
                        let ord = value.cmp(bvalue);
                        if is_min {
                            ord == std::cmp::Ordering::Less
                        } else {
                            ord == std::cmp::Ordering::Greater
                        }
                    }
                };
                if better {
                    best = Some((l, value));
                }
            }
            if all_ordered {
                return best.map(|(l, _)| Ok(LimVal::exact(l)));
            }
            // Symbolic finite limits: rebuild the node and evaluate.
            if limits.iter().any(|&l| contains_singular_atom(arena, l)) {
                return None;
            }
            let sv: smallvec::SmallVec<[ExprId; 4]> = limits.iter().copied().collect();
            let rebuilt = if is_min {
                arena.intern(ExprNode::Min(sv))
            } else {
                arena.intern(ExprNode::Max(sv))
            };
            finite_result(arena, rebuilt, var)
        }

        // ── Unary functions ──
        ExprNode::Exp(a) => {
            let l = inner_limit(arena, a)?;
            match kind_of(arena, l)? {
                Kind::Finite(l) => {
                    let v = arena.exp(l);
                    finite_result(arena, v, var)
                }
                Kind::Infinite(inf) => exp_of_infinite(arena, inf, a, &ap),
            }
        }
        ExprNode::Ln(a) => {
            let l = inner_limit(arena, a)?;
            match kind_of(arena, l)? {
                Kind::Finite(l) => {
                    if !is_zero_value(arena, l).is_false() {
                        return None; // ln 0: one-sided behaviour, leave to Gruntz
                    }
                    match const_sign(arena, l) {
                        Some(s) if s > 0 => {
                            let v = arena.ln(l);
                            finite_result(arena, v, var)
                        }
                        // (a step known off 0, along the real line)
                        None if crate::calculus::calculus_util::step_part(arena, l, 0)
                            .is_some()
                            && real_through_steps(arena, a) =>
                        {
                            let v = arena.ln(l);
                            finite_result(arena, v, var)
                        }
                        _ => None,
                    }
                }
                Kind::Infinite(inf) => ln_of_infinite(arena, inf, a, &ap),
            }
        }
        // `li` at its branch point `0`: `li u = Ei(ln u) → 0` from the
        // positive reals, `iπ` along the cut `(−∞, 0)`, where `li` takes
        // its values from above (mpmath `li(−10⁻⁴⁰) = 1.1·10⁻⁴² +
        // 3.14159i`).  A non-real approach is left to Gruntz.
        ExprNode::Li(a) => {
            let l = inner_limit(arena, a)?;
            let Kind::Finite(l) = kind_of(arena, l)? else {
                return None;
            };
            if !is_zero_value(arena, l).is_true() || !eventually_real(arena, a, &ap) {
                return None;
            }
            match eventual_sign_along(arena, a, &ap)? {
                1 => exact_result(arena.zero()),
                -1 => {
                    let v = arena.mul(&[arena.i_unit(), arena.pi()]);
                    exact_result(crate::transforms::eval::eval(arena, v))
                }
                _ => None,
            }
        }
        ExprNode::Atan(a) => unary_with_asymptotes(
            arena,
            &node,
            BranchCut::ImaginaryAxis,
            a,
            &ap,
            &inner_limit,
            |arena, l| arena.atan(l),
        ),
        ExprNode::Erf(a) => unary_with_asymptotes(
            arena,
            &node,
            BranchCut::None,
            a,
            &ap,
            &inner_limit,
            |arena, l| arena.erf(l),
        ),
        ExprNode::Erfc(a) => unary_with_asymptotes(
            arena,
            &node,
            BranchCut::None,
            a,
            &ap,
            &inner_limit,
            |arena, l| arena.erfc(l),
        ),
        ExprNode::Tanh(a) => unary_with_asymptotes(
            arena,
            &node,
            BranchCut::None,
            a,
            &ap,
            &inner_limit,
            |arena, l| arena.tanh(l),
        ),
        ExprNode::Sinh(a) => unary_with_asymptotes(
            arena,
            &node,
            BranchCut::None,
            a,
            &ap,
            &inner_limit,
            |arena, l| arena.sinh(l),
        ),
        ExprNode::Cosh(a) => unary_with_asymptotes(
            arena,
            &node,
            BranchCut::None,
            a,
            &ap,
            &inner_limit,
            |arena, l| arena.cosh(l),
        ),
        ExprNode::Asinh(a) => unary_with_asymptotes(
            arena,
            &node,
            BranchCut::ImaginaryAxis,
            a,
            &ap,
            &inner_limit,
            |arena, l| arena.asinh(l),
        ),
        ExprNode::Acosh(a) => unary_with_asymptotes(
            arena,
            &node,
            BranchCut::BelowOne,
            a,
            &ap,
            &inner_limit,
            |arena, l| arena.acosh(l),
        ),
        ExprNode::Atanh(a) => unary_with_asymptotes(
            arena,
            &node,
            BranchCut::BeyondOne,
            a,
            &ap,
            &inner_limit,
            |arena, l| arena.atanh(l),
        ),
        ExprNode::Abs(a) => unary_with_asymptotes(
            arena,
            &node,
            BranchCut::None,
            a,
            &ap,
            &inner_limit,
            |arena, l| arena.abs(l),
        ),
        ExprNode::Sin(a) => unary_with_asymptotes(
            arena,
            &node,
            BranchCut::None,
            a,
            &ap,
            &inner_limit,
            |arena, l| arena.sin(l),
        ),
        ExprNode::Cos(a) => unary_with_asymptotes(
            arena,
            &node,
            BranchCut::None,
            a,
            &ap,
            &inner_limit,
            |arena, l| arena.cos(l),
        ),
        ExprNode::Asin(a) => unary_with_asymptotes(
            arena,
            &node,
            BranchCut::BeyondOne,
            a,
            &ap,
            &inner_limit,
            |arena, l| arena.asin(l),
        ),
        ExprNode::Acos(a) => unary_with_asymptotes(
            arena,
            &node,
            BranchCut::BeyondOne,
            a,
            &ap,
            &inner_limit,
            |arena, l| arena.acos(l),
        ),
        ExprNode::Gamma(a) => {
            let l = inner_limit(arena, a)?;
            match kind_of(arena, l)? {
                Kind::Infinite(inf) => gamma_of_infinite(arena, inf, a, &ap, false),
                Kind::Finite(l) => {
                    // (also a limit 0 in disguise: `Γ(L_y(x) − 1)` at 0 was
                    // `Γ(L_y(0) − 1) = Γ(0)`)
                    if is_nonpositive_integer(arena, l) || place_may_be_zero(arena, l) {
                        return None;
                    }
                    let v = arena.gamma(l);
                    finite_result(arena, v, var)
                }
            }
        }
        ExprNode::LogGamma(a) | ExprNode::Digamma(a) | ExprNode::LambertW(a) => {
            let l = inner_limit(arena, a)?;
            match kind_of(arena, l)? {
                Kind::Infinite(inf) => match (&node, inf.axis) {
                    // `ln Γ(z) ≈ z ln z`: real for a real `g`; for `Im g → b ≠ 0`
                    // its imaginary part `≈ b·ln x` diverges more slowly.
                    (ExprNode::LogGamma(_), Axis::RealPos) => {
                        if eventually_real(arena, a, &ap) {
                            return exact_result(arena.infinity());
                        }
                        let b = offset_im(arena, inf.offset?)?;
                        (const_sign(arena, b)? != 0).then(|| {
                            Ok(LimVal {
                                value: arena.infinity(),
                                weak: true,
                            })
                        })
                    }
                    // `ψ(z) ≈ ln z` off the negative axis (poles on it).
                    (ExprNode::Digamma(_), Axis::RealNeg) => None,
                    (ExprNode::Digamma(_), _) => ln_of_infinite(arena, inf, a, &ap),
                    // `W(z) ≈ ln z − ln ln z`.
                    (ExprNode::LambertW(_), Axis::RealPos) => exact_result(arena.infinity()),
                    _ => None,
                },
                Kind::Finite(l) => {
                    if matches!(node, ExprNode::LogGamma(_) | ExprNode::Digamma(_))
                        && (is_nonpositive_integer(arena, l) || place_may_be_zero(arena, l))
                    {
                        return None;
                    }
                    // On the cut of `ln Γ` or `W` (see `limit_on_branch_cut`):
                    // `ln Γ(−5/2 − ix) → ln Γ(−5/2) + 6πi` from `x > 0`.
                    if let Some((_, cut)) = branch_cut_of(arena, expr)
                        && limit_on_branch_cut(arena, cut, l, a, &ap)
                    {
                        return None;
                    }
                    let v = match node {
                        ExprNode::LogGamma(_) => arena.log_gamma(l),
                        ExprNode::Digamma(_) => arena.digamma(l),
                        _ => arena.lambertw(l),
                    };
                    finite_result(arena, v, var)
                }
            }
        }
        ExprNode::Factorial(a) => {
            let l = inner_limit(arena, a)?;
            match kind_of(arena, l)? {
                Kind::Infinite(inf) => gamma_of_infinite(arena, inf, a, &ap, true),
                Kind::Finite(l) => {
                    // A pole of x! = Γ(x + 1): leave it to the one-sided
                    // analysis, as for Γ itself.
                    if arena
                        .as_num(l)
                        .is_some_and(|r| r.is_integer() && r.is_negative())
                    {
                        return None;
                    }
                    let v = arena.factorial(l);
                    finite_result(arena, v, var)
                }
            }
        }
        ExprNode::Sign(a) | ExprNode::Heaviside(a) => {
            let is_sign = matches!(node, ExprNode::Sign(_));
            let l = inner_limit(arena, a)?;
            let s = match kind_of(arena, l)? {
                // `sign z = z/|z|` tends to the direction of an infinite
                // `g`: `sign(cosh(ln x + i)) → e^i` (it was 1).
                Kind::Infinite(inf) if is_sign => {
                    let v = match inf.axis {
                        Axis::RealPos => arena.one(),
                        Axis::RealNeg => arena.neg_one(),
                        Axis::ImagPos => arena.i_unit(),
                        Axis::ImagNeg => {
                            let i = arena.i_unit();
                            arena.neg(i)
                        }
                        Axis::Other => unit_direction(arena, inf.dir)?,
                    };
                    return finite_result(arena, v, var);
                }
                // `H` of a real argument only.
                Kind::Infinite(inf) => {
                    if !eventually_real(arena, a, &ap) {
                        return None;
                    }
                    match inf.axis {
                        Axis::RealPos => 1,
                        Axis::RealNeg => -1,
                        _ => return None,
                    }
                }
                // `H` has no value off the reals (`H(1 + i·x)` near 0).
                Kind::Finite(l) => match arena.as_num(l).map(sign_of_ratio) {
                    Some(s) if s != 0 && (is_sign || eventually_real_generic(arena, a, &ap)) => s,
                    _ => return None,
                },
            };
            exact_result(if is_sign {
                arena.int(s as i64)
            } else if s > 0 {
                arena.one()
            } else {
                arena.zero()
            })
        }
        ExprNode::Si(a) | ExprNode::Ci(a) => {
            let l = inner_limit(arena, a)?;
            let Kind::Infinite(inf) = kind_of(arena, l)? else {
                return None;
            };
            sine_cosine_integral_at_infinity(arena, &node, a, inf, &ap)
        }
        ExprNode::Lib(lf, ref args) => {
            let (order, a) = match (lf, args.as_slice()) {
                (
                    crate::base::libfn::LibFn::FresnelS | crate::base::libfn::LibFn::FresnelC,
                    &[a],
                ) => (None, a),
                (
                    crate::base::libfn::LibFn::BesselJ
                    | crate::base::libfn::LibFn::BesselY
                    | crate::base::libfn::LibFn::BesselI
                    | crate::base::libfn::LibFn::BesselK,
                    &[nu, a],
                ) if !crate::base::walk::contains(arena, nu, var) => (Some(nu), a),
                _ => return None,
            };
            let l = inner_limit(arena, a)?;
            let Kind::Infinite(inf) = kind_of(arena, l)? else {
                return None;
            };
            special_at_infinity(arena, lf, order, a, inf, &ap)
        }
        ExprNode::Floor(a) | ExprNode::Ceiling(a) => {
            let is_floor = matches!(node, ExprNode::Floor(_));
            let l = inner_limit(arena, a)?;
            match kind_of(arena, l)? {
                Kind::Infinite(inf) => {
                    if !eventually_real(arena, a, &ap) {
                        return None;
                    }
                    match inf.axis {
                        Axis::RealPos => exact_result(arena.infinity()),
                        Axis::RealNeg => exact_result(arena.neg_infinity()),
                        _ => None,
                    }
                }
                // `⌊z⌋`, `⌈z⌉` have no value off the reals (`ceiling(1 +
                // i/2)` is an error): `⌊1/2 + i·x⌋` at `0` has no limit
                // (it was `0`).
                Kind::Finite(l) => {
                    let r = arena.as_num(l).cloned()?;
                    if r.is_integer() || !eventually_real_generic(arena, a, &ap) {
                        return None;
                    }
                    let v = if is_floor { r.floor() } else { r.ceil() };
                    let nid = arena.intern_num(v);
                    exact_result(arena.intern(ExprNode::Num(nid)))
                }
            }
        }
        _ => None,
    }
}

/// `Si g`, `Ci g` for `g` tending to the infinity `inf` along a horizontal
/// line (`Re g → ±∞` with `Im g` convergent, or real): `Si → ±π/2` and
/// `Ci → 0` as `Re g → +∞`; `Ci → ±iπ` as `Re g → −∞` with the side of
/// its cut `(−∞, 0]` (`+iπ` on it, from above, as SymPy's and mpmath's
/// principal value `Ci(−x) = Ci(x) + iπ`).  `Si z = π/2 − f(z)·cos z −
/// g(z)·sin z`, `Ci z = f(z)·sin z − g(z)·cos z` with `f, g = O(1/z)`
/// (DLMF 6.5.5–6, 6.12.3–4; `sin`, `cos` bounded on the line).  Before,
/// `Ci(x + i)`, `Si(x + i)` and `Ci(−x)` at `∞` were refused ("cannot
/// determine the leading behaviour").
fn sine_cosine_integral_at_infinity(
    arena: &mut Arena,
    node: &ExprNode,
    g: ExprId,
    inf: Infinite,
    ap: &Approach,
) -> Option<Result<LimVal, SymplexError>> {
    let positive = match inf.axis {
        Axis::RealPos => true,
        Axis::RealNeg => false,
        _ => return None,
    };
    // The imaginary part must stay bounded (converge).
    let real = eventually_real(arena, g, ap);
    let im = if real {
        arena.zero()
    } else {
        offset_im(arena, inf.offset?)?
    };
    let half_pi = {
        let h = arena.rational(1, 2);
        arena.mul(&[h, arena.pi()])
    };
    match node {
        ExprNode::Si(_) => exact_result(if positive {
            half_pi
        } else {
            arena.neg(half_pi)
        }),
        _ if positive => exact_result(arena.zero()),
        _ => {
            let side = if real { 1 } else { const_sign(arena, im)? };
            if side == 0 {
                return None;
            }
            let i_pi = arena.mul(&[arena.i_unit(), arena.pi()]);
            let v = if side > 0 { i_pi } else { arena.neg(i_pi) };
            finite_result(arena, v, ap.var)
        }
    }
}

/// The Fresnel integrals and the Bessel functions of a constant order for
/// an argument `g` tending to the infinity `inf`:
///
/// * `S, C → ±1/2` along the real axis (DLMF 7.12);
/// * `Jν, Yν → 0` along the real axis (`O(|z|^{−1/2})`, DLMF 10.17.3–4; on
///   the negative axis `Jν(−x) = e^{iπν}Jν(x)`, `Yν(−x) = e^{−iπν}Yν(x) +
///   2i·cos(πν)·Jν(x)`);
/// * `Iν(−x) = (−1)^ν·Iν(x) → (−1)^ν·∞` for an integer `ν`; along the
///   imaginary axis `Iν(±iy) = (±i)^ν Jν(y) → 0`, `Kν(±iy) → 0`,
///   `Jν(±iy) = (±i)^ν Iν(y) → (±i)^ν·∞` and `Yν(±iy) → i^{ν+1}·∞`,
///   `(−i)^{ν+1}·∞` (DLMF 10.27.6–8; integer `ν`).
///
/// Before, all of these were refused (SymPy answers them).
fn special_at_infinity(
    arena: &mut Arena,
    lf: crate::base::libfn::LibFn,
    order: Option<ExprId>,
    g: ExprId,
    inf: Infinite,
    ap: &Approach,
) -> Option<Result<LimVal, SymplexError>> {
    use crate::base::libfn::LibFn;
    let real = matches!(inf.axis, Axis::RealPos | Axis::RealNeg) && eventually_real(arena, g, ap);
    let imaginary =
        matches!(inf.axis, Axis::ImagPos | Axis::ImagNeg) && real_part_vanishes(arena, g, ap);
    let up = matches!(inf.axis, Axis::RealPos | Axis::ImagPos);
    let integer_order = order
        .and_then(|nu| arena.as_num(nu))
        .filter(|r| r.is_integer())
        .cloned();
    let directed = |arena: &mut Arena, d: ExprId| -> Option<Result<LimVal, SymplexError>> {
        let d = crate::transforms::eval::eval(arena, d);
        let axis = direction_axis(arena, d)?;
        let offset = (axis != Axis::Other).then(|| arena.zero());
        infinite_value(
            arena,
            Infinite {
                dir: d,
                axis,
                offset,
            },
            ap.var,
        )
        .map(Ok)
    };
    match lf {
        LibFn::FresnelS | LibFn::FresnelC if real => {
            exact_result(arena.rational(if up { 1 } else { -1 }, 2))
        }
        LibFn::BesselJ | LibFn::BesselY if real => exact_result(arena.zero()),
        LibFn::BesselI | LibFn::BesselK if imaginary => exact_result(arena.zero()),
        LibFn::BesselI if real && !up => {
            let n = integer_order?;
            let odd = (n.to_integer() % BigInt::from(2)) != BigInt::zero();
            exact_result(if odd {
                arena.neg_infinity()
            } else {
                arena.infinity()
            })
        }
        LibFn::BesselJ | LibFn::BesselY if imaginary => {
            let nu = order?;
            integer_order.as_ref()?;
            let i = arena.i_unit();
            let unit = if up { i } else { arena.neg(i) };
            let d = if lf == LibFn::BesselJ {
                arena.pow(unit, nu)
            } else {
                let one = arena.one();
                let nu1 = arena.add(&[nu, one]);
                arena.pow(unit, nu1)
            };
            directed(arena, d)
        }
        _ => None,
    }
}

/// A sum of several `var`-dependent terms that is not eventually real
/// (real ones are left to the Gruntz algorithm, which sees cancellations):
/// the sum of the terms' limits when at most one of them is infinite, or
/// all infinite ones lie on one axis with known perpendicular parts
/// (`e^{x² + 2i} − erf(ln((−2 − i)x)) → e^{2i}·oo`; it was `oo`).
fn sum_of_limits(
    arena: &mut Arena,
    expr: ExprId,
    consts: &[ExprId],
    deps: &[ExprId],
    ap: &Approach,
    inner_limit: &dyn Fn(&mut Arena, ExprId) -> Option<LimVal>,
) -> Option<Result<LimVal, SymplexError>> {
    if eventually_real(arena, expr, ap) {
        return None;
    }
    let mut finite: Vec<ExprId> = consts.to_vec();
    let mut infinite: Vec<Infinite> = Vec::new();
    let mut infinite_terms: Vec<ExprId> = Vec::new();
    // The term infinite in a direction with parameters.
    let mut parametric: Option<LimVal> = None;
    for &d in deps {
        let l = inner_limit(arena, d)?;
        match kind_of(arena, l) {
            Some(Kind::Finite(v)) => finite.push(v),
            Some(Kind::Infinite(inf)) => {
                infinite.push(inf);
                infinite_terms.push(d);
            }
            None if parametric.is_none() => parametric = Some(l),
            None => return None,
        }
        // Two infinities, one in a direction with parameters: the leading
        // term decides (the Gruntz algorithm).
        if parametric.is_some() && !infinite.is_empty() {
            return None;
        }
    }
    let c = arena.add(&finite);
    let c = crate::transforms::eval::eval(arena, c);
    if let Some(v) = parametric {
        // The only infinite term: its direction and finite part, and the
        // finite limits of the others.
        return parametric_plus(arena, v, c, ap.var).map(Ok);
    }
    tracing::debug!(
        finite = %arena.display(c).to_string(),
        infinite = infinite.len(),
        "limit: sum of the terms' limits"
    );
    let Some(&first) = infinite.first() else {
        return finite_result(arena, c, ap.var);
    };
    // Two infinities in different directions: one that dominates the other
    // (their ratio tends to `∞`) and lies off the axes gives the direction
    // (`acos(x/2) + e^{πx² + 1 − i} → e^{−i}·oo`; it was `oo`).
    if let ([a, b], [ta, tb]) = (infinite.as_slice(), infinite_terms.as_slice())
        && a.axis != b.axis
    {
        // `|a/b| → ∞` or `0`, tried both ways round (the quotient with the
        // dominant term below has a finite limit more often).  A quotient of
        // two infinite terms whose limit is taken next, not of values.
        let mut order = None;
        for (num, den, first) in [(*tb, *ta, false), (*ta, *tb, true)] {
            let q = arena.div(num, den);
            let Some(lq) = inner_limit(arena, q) else {
                continue;
            };
            order = match kind_of(arena, lq)? {
                Kind::Infinite(_) => Some(first),
                Kind::Finite(l) if is_zero_value(arena, l).is_true() => Some(!first),
                Kind::Finite(_) => return None,
            };
            break;
        }
        let (dominant, other) = if order? { (*a, *b) } else { (*b, *a) };
        let real_axis = |x: Axis| matches!(x, Axis::RealPos | Axis::RealNeg);
        let imag_axis = |x: Axis| matches!(x, Axis::ImagPos | Axis::ImagNeg);
        let offset = match (dominant.axis, dominant.offset, other.offset) {
            (Axis::Other, _, _) => None,
            // Opposite directions on one axis: the perpendicular parts add
            // (`√(x − i) − acosh(x − i) → oo`).
            (d, Some(od), Some(oo_))
                if (real_axis(d) && real_axis(other.axis))
                    || (imag_axis(d) && imag_axis(other.axis)) =>
            {
                let s = arena.add(&[od, oo_, c]);
                Some(crate::transforms::eval::eval(arena, s))
            }
            // The other one diverges across the dominant axis: so does the
            // perpendicular part of the sum (a weak value).
            (d, Some(_), _)
                if (real_axis(d) && !real_axis(other.axis))
                    || (imag_axis(d) && !imag_axis(other.axis)) =>
            {
                None
            }
            _ => return None,
        };
        return infinite_value(arena, Infinite { offset, ..dominant }, ap.var).map(Ok);
    }
    if infinite.len() > 1
        && (first.axis == Axis::Other
            || infinite
                .iter()
                .any(|i| i.axis != first.axis || i.offset.is_none()))
    {
        return None;
    }
    let offset = if infinite.len() > 1 {
        let mut parts: Vec<ExprId> = infinite.iter().filter_map(|i| i.offset).collect();
        parts.push(c);
        let s = arena.add(&parts);
        Some(crate::transforms::eval::eval(arena, s))
    } else {
        first.offset.map(|o| {
            let s = arena.add(&[o, c]);
            crate::transforms::eval::eval(arena, s)
        })
    };
    infinite_value(arena, Infinite { offset, ..first }, ap.var).map(Ok)
}

/// A product of several `var`-dependent factors that is not eventually
/// real: the product of their limits when none of them is 0 while another
/// is infinite, with the directions multiplied (`|1/(x − 1)|·sinh(1/(x − 1) +
/// i)` at `1⁻` tends to `−e^{−i}·oo`; it was `oo`).
///
/// The perpendicular part of an infinite factor is never used: `deps` has
/// two factors at least, so an infinite one meets another infinite one
/// (only the directions multiply) or a varying finite one (whose approach
/// leaves the perpendicular part unknown, see below).  So the factors'
/// limits come from `factor_limit`, which does not complete it
/// ([`limit_val_parts`]).  That search was paid for nothing, even where the
/// product is a `0·∞` left to the Gruntz algorithm: `x/(acosh(2i + ix) −
/// acosh(2i))` at `0⁺` spent minutes on `Im(1/(acosh(2i + ix) −
/// acosh(2i)))`, which vanishes identically (`acosh(iy) = asinh y + iπ/2`),
/// and `Γ(−2 + ix)·ix` 0.1 s on the imaginary part of `Γ(−2 + ix) → i·∞`.
fn product_of_limits(
    arena: &mut Arena,
    expr: ExprId,
    consts: &[ExprId],
    deps: &[ExprId],
    ap: &Approach,
    factor_limit: &dyn Fn(&mut Arena, ExprId) -> Option<LimVal>,
) -> Option<Result<LimVal, SymplexError>> {
    if eventually_real(arena, expr, ap) {
        return None;
    }
    let mut finite: Vec<ExprId> = consts.to_vec();
    let mut infinite: Vec<Infinite> = Vec::new();
    let mut varying = false;
    for &d in deps {
        let l = factor_limit(arena, d)?;
        match kind_of(arena, l)? {
            Kind::Finite(v) => {
                finite.push(v);
                varying = true;
            }
            Kind::Infinite(inf) => infinite.push(inf),
        }
    }
    let c = arena.mul(&finite);
    let c = crate::transforms::eval::eval(arena, c);
    let Some(&first) = infinite.first() else {
        return finite_result(arena, c, ap.var);
    };
    // `0·∞`, or a finite factor of unknown sign: undecided here.
    direction_axis(arena, c)?;
    if infinite.len() == 1 {
        let scaled = scale_inf(arena, first, c)?;
        // A factor `h → c` that is not constant adds `Re g·Im(h − c)` to the
        // perpendicular part (`x·e^{i/x} → oo + I`): unknown on an axis.
        if varying && scaled.axis != Axis::Other {
            return None;
        }
        return infinite_value(arena, scaled, ap.var).map(Ok);
    }
    let mut dirs: Vec<ExprId> = infinite.iter().map(|i| i.dir).collect();
    dirs.push(c);
    let d = arena.mul(&dirs);
    let d = crate::transforms::eval::eval(arena, d);
    if direction_axis(arena, d)? != Axis::Other {
        // The perpendicular part of a product of infinities is unknown.
        return None;
    }
    infinite_value(
        arena,
        Infinite {
            dir: d,
            axis: Axis::Other,
            offset: None,
        },
        ap.var,
    )
    .map(Ok)
}

/// Split n-ary children into (`var`-free, `var`-dependent).
fn split_by_var(arena: &Arena, children: &[ExprId], var: ExprId) -> (Vec<ExprId>, Vec<ExprId>) {
    let mut consts = Vec::new();
    let mut deps = Vec::new();
    for &c in children {
        if crate::base::walk::contains(arena, c, var) {
            deps.push(c);
        } else {
            consts.push(c);
        }
    }
    (consts, deps)
}

/// Compositional rule for a unary function `F` (the node `node`) that is
/// continuous on its domain off its branch cut `cut`, with `build`
/// constructing `F(l)`; an infinite inner limit goes to
/// [`unary_of_infinite`].
fn unary_with_asymptotes(
    arena: &mut Arena,
    node: &ExprNode,
    cut: BranchCut,
    inner: ExprId,
    ap: &Approach,
    inner_limit: &dyn Fn(&mut Arena, ExprId) -> Option<LimVal>,
    build: impl Fn(&mut Arena, ExprId) -> ExprId,
) -> Option<Result<LimVal, SymplexError>> {
    let l = inner_limit(arena, inner)?;
    match kind_of(arena, l)? {
        Kind::Finite(l) => {
            let v = build(arena, l);
            if limit_on_branch_cut(arena, cut, l, inner, ap) {
                return None;
            }
            finite_result(arena, v, ap.var)
        }
        Kind::Infinite(inf) => unary_of_infinite(arena, node, inner, inf, ap),
    }
}

/// Does the composition `f(g) → f(l)` (with `v = f(l)` built) take `f` at a
/// point `l` of its branch cut, where `f` is continuous only from one side?
/// `asinh` and `atan` have their cuts on the imaginary axis beyond `±i`,
/// `acosh` on `(−∞, 1)`, `asin`, `acos`, `atanh` beyond `±1`.  A real `g`
/// approaching a real point of a real-axis cut stays on the cut, where the
/// principal values are continuous along it; a non-real `g` may approach
/// from the other side: `atanh(1 − x) → iπ/2` from `Re < 0` as `x → ∞`,
/// and `lim asinh(atanh(1 − x))` is `−acosh(π/2) + iπ/2`, not the value
/// `asinh(iπ/2) = acosh(π/2) + iπ/2` on the cut.  Such limits are left to
/// the one-sided analysis.
///
/// Real near the point is enough (`xˣ` at `x = π` inside `atanh(xˣ)`, real
/// there although not for every real `x`): the one-sided analysis took 2 s
/// for `lim atanh(xˣ)` (a debug build), and `lim_{x→π} (atanh(xˣ) −
/// atanh(π^π))/(cos(xˣ) − cos(π^π))` exceeded its recursion depth.
fn limit_on_branch_cut(
    arena: &mut Arena,
    cut: BranchCut,
    l: ExprId,
    g: ExprId,
    ap: &Approach,
) -> bool {
    match cut {
        BranchCut::ImaginaryAxis => on_branch_cut(arena, cut, l),
        _ => {
            on_branch_cut(arena, cut, l)
                && !inner_known_real(arena, g)
                && !eventually_real(arena, g, ap)
        }
    }
}

/// Is the constant `l` on the branch cut `cut`?  (`NegativeReals` is the
/// cut of `ln` and of fractional powers.)
pub(crate) fn on_branch_cut(arena: &mut Arena, cut: BranchCut, l: ExprId) -> bool {
    if cut == BranchCut::None || !crate::base::walk::free_symbols(arena, l).is_empty() {
        return false;
    }
    let re = arena.re(l);
    let re = crate::transforms::eval::eval(arena, re);
    let im = arena.im(l);
    let im = crate::transforms::eval::eval(arena, im);
    let (Ok(re), Ok(im)) = (
        crate::transforms::evalf::evalf_complex(arena, re, 20),
        crate::transforms::evalf::evalf_complex(arena, im, 20),
    ) else {
        return false;
    };
    let is_zero = |x: &crate::base::bigcomplex::Complex| x.0.is_zero() && x.1.is_zero();
    let magnitude = |x: &crate::base::bigcomplex::Complex| {
        crate::transforms::evalf::abs_to_f64(x).unwrap_or(0.0)
    };
    match cut {
        BranchCut::None => false,
        BranchCut::ImaginaryAxis => is_zero(&re) && magnitude(&im) >= 1.0,
        BranchCut::NegativeReals => is_zero(&im) && re.0.is_negative(),
        BranchCut::BelowOne => is_zero(&im) && (re.0.is_negative() || magnitude(&re) < 1.0),
        BranchCut::BeyondOne => is_zero(&im) && magnitude(&re) > 1.0,
        BranchCut::AboveOne => {
            is_zero(&im)
                && crate::base::bigfloat::is_strictly_positive(&re.0)
                && magnitude(&re) > 1.0
        }
        BranchCut::BelowMinusInvE => {
            if !is_zero(&im) || !re.0.is_negative() {
                return false;
            }
            let inv_e = (-1.0f64).exp();
            let m = magnitude(&re);
            if (m - inv_e).abs() > 1e-9 {
                return m > inv_e;
            }
            // Next to the branch point `−1/e`: decide `l + 1/e < 0`
            // exactly; an undecided sign counts as on the cut.
            let re_l = arena.re(l);
            let m1 = arena.neg_one();
            let e_inv = arena.exp(m1);
            let d = arena.add(&[re_l, e_inv]);
            const_sign(arena, d).is_none_or(|s| s < 0)
        }
    }
}

/// The argument of node `id` and the branch cut of its function, for the
/// functions with one: `ln`, `ln Γ`, a fractional power, the inverse
/// trigonometric and hyperbolic functions, and (since 0.37) the special
/// functions with a cut — `Ei`, `Ci`, `Chi`, `Eₙ`, `Kν`, `Yν`, `Jν`/`Iν`
/// of a non-integer order and `Γ(s, ·)`, `γ(s, ·)` of an `s` other than a
/// positive integer on the negative reals, `li` and `acosh` on `(−∞, 1)`,
/// `polylog(s, ·)` and the complete elliptic integrals on `(1, ∞)`, and
/// `W` on `(−∞, −1/e)`.  Before, a limit there took the value on the cut
/// from both sides: `limit(Ei(−2 + ix), x, 0, '+')` was `Ei(−2)` (it is
/// `Ei(−2) + iπ`, mpmath), `limit(Ci(−2 + ix), x, 0, '-')` was
/// `Ci(−2) = Ci(2) + iπ` (it is `Ci(2) − iπ`).
pub(crate) fn branch_cut_of(arena: &Arena, id: ExprId) -> Option<(ExprId, BranchCut)> {
    use crate::base::libfn::LibFn;
    let not_positive_integer = |e: ExprId| {
        arena
            .as_num(e)
            .is_none_or(|r| !(r.is_integer() && r.is_positive()))
    };
    let not_integer = |e: ExprId| arena.as_num(e).is_none_or(|r| !r.is_integer());
    // `E₀`, `E₋ₙ` and `Li₋ₙ` are rational in `e^{−z}`, `z`: no cut.
    let not_nonpositive_integer = |e: ExprId| {
        arena
            .as_num(e)
            .is_none_or(|r| !(r.is_integer() && !r.is_positive()))
    };
    Some(match *arena.node(id) {
        ExprNode::Ln(a) | ExprNode::LogGamma(a) | ExprNode::Ei(a) | ExprNode::Ci(a) => {
            (a, BranchCut::NegativeReals)
        }
        ExprNode::Pow(b, e) if arena.as_num(e).is_some_and(|r| !r.is_integer()) => {
            (b, BranchCut::NegativeReals)
        }
        ExprNode::Asin(a) | ExprNode::Acos(a) | ExprNode::Atanh(a) => (a, BranchCut::BeyondOne),
        ExprNode::Acosh(a) | ExprNode::Li(a) => (a, BranchCut::BelowOne),
        ExprNode::Asinh(a) | ExprNode::Atan(a) => (a, BranchCut::ImaginaryAxis),
        ExprNode::LambertW(a) => (a, BranchCut::BelowMinusInvE),
        ExprNode::Lib(f, ref args) => match (f, args.as_slice()) {
            (LibFn::Chi, &[a]) => (a, BranchCut::NegativeReals),
            (LibFn::ExpInt, &[n, z]) if not_nonpositive_integer(n) => (z, BranchCut::NegativeReals),
            (LibFn::BesselK | LibFn::BesselY, &[_, z]) => (z, BranchCut::NegativeReals),
            (LibFn::BesselJ | LibFn::BesselI, &[nu, z]) if not_integer(nu) => {
                (z, BranchCut::NegativeReals)
            }
            (LibFn::UpperGamma | LibFn::LowerGamma, &[s, z]) if not_positive_integer(s) => {
                (z, BranchCut::NegativeReals)
            }
            (LibFn::PolyLog, &[s, z]) if not_nonpositive_integer(s) => (z, BranchCut::AboveOne),
            (LibFn::EllipticK | LibFn::EllipticE, &[m]) => (m, BranchCut::AboveOne),
            _ => return None,
        },
        _ => return None,
    })
}

/// `f(u)` for a node `id` with a branch cut ([`branch_cut_of`]) whose
/// argument `u` tends to the point `l` of the cut, as an expression in `u`
/// that is the principal `f(u)` on the side of the cut `u` approaches from
/// and is analytic at `l` (the continuation of `f` across the cut from that
/// side), so that the limit and series machinery may expand it there.
/// `side` is the eventual sign of `Im u` (of `Re u` for the cuts on the
/// imaginary axis), `0` when `u` moves along the cut, where the principal
/// value is the limit from one side.  `along` is the eventual sign of
/// `u − l` along the cut, needed only where `u` moves along the cut to the
/// branch point `−1` of `acosh` (`0`: unknown).
///
/// * `ln u = ln(−u) ± iπ`, `u^r = (−u)^r·e^{±iπr}` (`+` above or on the cut),
/// * `asin u = π/2 ± i·acosh u` (`l > 1`; `−` below or on the cut),
///   `−π/2 ± i·acosh(−u)` (`l < −1`; `+` above or on it), `acos u = π/2 − asin u`,
/// * `atanh u = atanh(1/u) ± iπ/2` (`+` above, `−` below; on the cut `−` for
///   `l > 1`, `+` for `l < −1`),
/// * `acosh u = ±i·acos u` (`−1 < l < 1`), `acosh(−u) ± iπ` (`l ≤ −1`; `+` above
///   or on the cut),
/// * `asinh u = iπ/2 ± acosh(−iu)` (`l = iy`, `y ≥ 1`; `+` for `Re u ≥ 0`),
///   `−iπ/2 ± acosh(iu)` (`y ≤ −1`; `+` for `Re u > 0`),
/// * `atan u = ±π/2 − atan(1/u)` (`+` for `Re u > 0`, and on the cut for `y > 1`).
///
/// These are SymPy's one-sided expansions at a branch cut in closed form
/// (`log._eval_nseries` adds `−2πi` below the negative axis,
/// `asin._eval_nseries` gives `π − asin` above `(1, ∞)` and `−π − asin`
/// below `(−∞, −1)`, `atanh`, `acosh`, `asinh`, `atan` likewise); each form
/// is the principal value on its whole open half-plane and on the part of
/// the cut the principal value is continuous with (checked against mpmath
/// at 3,960 points).  `None` for `ln Γ`, and at a branch point (`±i` for
/// `asinh`, `atan`; `−1` for `acosh`) reached along the cut.  `1/u` in the
/// forms of `atanh`, `atan` is of an argument near `l` with `|l| > 1`: a
/// function of the variable, not a division by a value.
pub(crate) fn continuation_across_cut(
    arena: &mut Arena,
    id: ExprId,
    l: ExprId,
    side: i32,
    along: i32,
) -> Option<ExprId> {
    let (u, _) = branch_cut_of(arena, id)?;
    let node = arena.node(id).clone();
    let i = arena.i_unit();
    let pi = arena.pi();
    let half = arena.rational(1, 2);
    let half_pi = arena.mul(&[half, pi]);
    let i_pi = arena.mul(&[i, pi]);
    let i_half_pi = arena.mul(&[i, half_pi]);
    let neg_u = arena.neg(u);
    let signed = |arena: &mut Arena, s: i32, v: ExprId| if s >= 0 { v } else { arena.neg(v) };
    // `+1` above (or right of) the cut, `−1` below; on the cut `on_cut`.
    let pick = |on_cut: i32| match side {
        s if s > 0 => 1,
        s if s < 0 => -1,
        _ => on_cut,
    };
    let re_l = arena.re(l);
    let re_l = crate::transforms::eval::eval(arena, re_l);
    let im_l = arena.im(l);
    let im_l = crate::transforms::eval::eval(arena, im_l);
    let g = match node {
        ExprNode::Ln(_) => {
            let ln = arena.ln(neg_u);
            let shift = signed(arena, pick(1), i_pi);
            arena.add(&[ln, shift])
        }
        ExprNode::Pow(_, r) => {
            let p = arena.pow(neg_u, r);
            let phase = arena.mul(&[i_pi, r]);
            let phase = signed(arena, pick(1), phase);
            let rot = arena.exp(phase);
            arena.mul(&[p, rot])
        }
        ExprNode::Asin(_) | ExprNode::Acos(_) => {
            let beyond = const_sign(arena, re_l)?;
            let (c, v, t) = if beyond > 0 {
                (half_pi, u, pick(-1))
            } else {
                (arena.neg(half_pi), neg_u, pick(1))
            };
            let ach = arena.acosh(v);
            let term = arena.mul(&[i, ach]);
            let term = signed(arena, t, term);
            let asin = arena.add(&[c, term]);
            if matches!(node, ExprNode::Asin(_)) {
                asin
            } else {
                arena.sub(half_pi, asin)
            }
        }
        ExprNode::Atanh(_) => {
            let below_minus_one = const_sign(arena, re_l)? < 0;
            let t = pick(if below_minus_one { 1 } else { -1 });
            let inv = arena.pow(u, arena.neg_one());
            let at = arena.atanh(inv);
            let shift = signed(arena, t, i_half_pi);
            arena.add(&[at, shift])
        }
        ExprNode::Acosh(_) => {
            let one = arena.one();
            let lp1 = arena.add(&[re_l, one]);
            let inside = const_sign(arena, lp1)?;
            let inside = if inside == 0 && side == 0 {
                along
            } else {
                inside
            };
            match inside {
                // −1 < l < 1 (or l = −1 reached from the right along the cut)
                s if s > 0 => {
                    let ac = arena.acos(u);
                    let iac = arena.mul(&[i, ac]);
                    signed(arena, pick(1), iac)
                }
                0 if side == 0 => return None,
                _ => {
                    let ach = arena.acosh(neg_u);
                    let shift = signed(arena, pick(1), i_pi);
                    arena.add(&[ach, shift])
                }
            }
        }
        ExprNode::Asinh(_) | ExprNode::Atan(_) => {
            let upper = const_sign(arena, im_l)?;
            let one = arena.one();
            let abs_y = if upper > 0 { im_l } else { arena.neg(im_l) };
            let beyond = arena.sub(abs_y, one);
            let beyond = const_sign(arena, beyond)?;
            if beyond < 0 || (beyond == 0 && side == 0) {
                return None;
            }
            if matches!(node, ExprNode::Atan(_)) {
                let t = pick(upper);
                let inv = arena.pow(u, arena.neg_one());
                let at = arena.atan(inv);
                let c = signed(arena, t, half_pi);
                arena.sub(c, at)
            } else if upper > 0 {
                let v = arena.mul(&[i, u]);
                let v = arena.neg(v);
                let ach = arena.acosh(v);
                let term = signed(arena, pick(1), ach);
                arena.add(&[i_half_pi, term])
            } else {
                let v = arena.mul(&[i, u]);
                let ach = arena.acosh(v);
                let term = signed(arena, pick(-1), ach);
                let c = arena.neg(i_half_pi);
                arena.add(&[c, term])
            }
        }
        // `Ei u = −E₁(−u) ± iπ` off the axis, `−E₁(−u)` on it (the principal
        // `Ei` of a negative real is real: the mean of its two sides).
        ExprNode::Ei(_) => {
            let one = arena.one();
            let e1 = arena.lib_apply(crate::base::libfn::LibFn::ExpInt, &[one, neg_u]);
            let ne1 = arena.neg(e1);
            match side.signum() {
                0 => ne1,
                s => {
                    let shift = signed(arena, s, i_pi);
                    arena.add(&[ne1, shift])
                }
            }
        }
        // `Ci u = Ci(−u) ± iπ`, `Chi u = Chi(−u) ± iπ` (`+` above or on the cut).
        ExprNode::Ci(_) => {
            let c = arena.ci(neg_u);
            let shift = signed(arena, pick(1), i_pi);
            arena.add(&[c, shift])
        }
        ExprNode::Lib(crate::base::libfn::LibFn::Chi, _) => {
            let c = arena.lib_apply(crate::base::libfn::LibFn::Chi, &[neg_u]);
            let shift = signed(arena, pick(1), i_pi);
            arena.add(&[c, shift])
        }
        // `ln Γ(u) = ln((−1)ⁿ⁺¹Γ(u)) ∓ (n + 1)iπ` for `−n − 1 < l < −n`
        // (`−` above or on the cut): `(−1)ⁿ⁺¹Γ(l) > 0` there.  At a pole
        // `l = −m` reached along the cut, `u` lies in `(−m − 1, −m)` from
        // below and in `(−m, −m + 1)` from above (`ln Γ(−x) → ∞ − iπ` at
        // `0⁺`; before, its imaginary part was not determined).
        ExprNode::LogGamma(_) => {
            let n = match floor_of_negated(arena, l) {
                Some(n) => n,
                None if side == 0 => {
                    use num_traits::ToPrimitive;
                    let m = arena
                        .as_num(l)
                        .filter(|r| r.is_integer() && !r.is_positive())?
                        .to_integer()
                        .to_i64()?;
                    match along {
                        a if a < 0 => -m,
                        a if a > 0 && m < 0 => -m - 1,
                        _ => return None,
                    }
                }
                None => return None,
            };
            let g = arena.gamma(u);
            let g = if n % 2 == 0 { arena.neg(g) } else { g };
            let ln = arena.ln(g);
            let k = arena.int(n + 1);
            let shift = arena.mul(&[k, i_pi]);
            let shift = signed(arena, -pick(1), shift);
            arena.add(&[ln, shift])
        }
        // `E₁(u) = −Ei(−u) ∓ iπ` (`−` above or on the cut; DLMF §6.2, with
        // `Ei` continuous across the positive reals): mpmath `e1(−1) =
        // −1.895 − iπ = −Ei(1) − iπ`.
        ExprNode::Lib(crate::base::libfn::LibFn::ExpInt, ref args)
            if args.len() == 2
                && arena
                    .as_num(args[0])
                    .is_some_and(|n| *n == Q::from_integer(BigInt::from(1))) =>
        {
            let ei = arena.ei(neg_u);
            let nei = arena.neg(ei);
            let shift = signed(arena, -pick(1), i_pi);
            arena.add(&[nei, shift])
        }
        _ => return None,
    };
    Some(g)
}

/// `⌊−l⌋` for a negative real constant `l` that is not an integer (`None`
/// for an integer, or a value too close to one to tell).
///
/// The floor and the ceiling of `−l` from `eval` (exact, or the integers
/// its certified value lies strictly between); `−l` is not an integer when
/// they differ.  Up to 0.52 the floor was that of a 16-digit `f64`, whose
/// last digit is a unit near `10¹⁵`.
pub(crate) fn floor_of_negated(arena: &mut Arena, l: ExprId) -> Option<i64> {
    use num_traits::ToPrimitive;
    if let Some(r) = arena.as_num(l) {
        if r.is_integer() {
            return None;
        }
        return (-r).floor().to_integer().to_i64();
    }
    let neg = arena.neg(l);
    let floor = arena.floor(neg);
    let floor = crate::transforms::eval::eval(arena, floor);
    let ceiling = arena.ceiling(neg);
    let ceiling = crate::transforms::eval::eval(arena, ceiling);
    let integer = |r: &crate::base::numeric::Q| r.is_integer().then(|| r.to_integer());
    let f = arena.as_num(floor).and_then(integer)?;
    let c = arena.as_num(ceiling).and_then(integer)?;
    if f == c {
        return None;
    }
    // Callers add 1.
    f.to_i64().filter(|n| n.checked_add(1).is_some())
}

/// Where a function composed in [`unary_with_asymptotes`] has its branch
/// cut (see [`limit_on_branch_cut`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BranchCut {
    /// Continuous everywhere it is finite.
    None,
    /// `iy` with `|y| ≥ 1` (`asinh`, `atan`).
    ImaginaryAxis,
    /// Negative reals (`ln`, fractional powers).
    NegativeReals,
    /// Reals below 1 (`acosh`).
    BelowOne,
    /// Reals beyond ±1 (`asin`, `acos`).
    BeyondOne,
    /// Reals above 1 (`polylog`, the complete elliptic integrals).
    AboveOne,
    /// Reals below `−1/e` (Lambert `W`).
    BelowMinusInvE,
}

/// Is `g` real for real values of its symbols (undeclared ones count as
/// real)?
pub(crate) fn inner_known_real(arena: &Arena, g: ExprId) -> bool {
    use crate::base::assumptions::{AssumptionCache, Assumptions, Props};
    let mut cache = AssumptionCache::new();
    for s in crate::base::walk::free_symbols(arena, g) {
        if let ExprNode::Symbol(sid) = *arena.node(s)
            && arena.symbol_assumptions(sid) == Assumptions::default()
        {
            let mut real = Assumptions::default();
            real.known_true |= Props::REAL;
            cache.set_symbol_assumptions(s, real);
        }
    }
    Truth::from(cache.query(arena, g, Props::REAL)).is_true()
}

// ═══════════════════════════════════════════════════════════════════════════
// (c) One-sided limits via Gruntz
// ═══════════════════════════════════════════════════════════════════════════

/// `lim_{x → a^±} f(x)` via the substitution `x = a ± 1/w`, `w → +∞`;
/// an infinity on an axis completed by its perpendicular part when
/// `perpendicular` (see [`limit_val_parts`]).
fn one_sided_gruntz(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
    right: bool,
    depth: usize,
    perpendicular: bool,
) -> Result<LimVal, SymplexError> {
    // w → +∞ along the reals: declared positive, like Gruntz's own variable.
    let w = arena.positive_symbol(LIM_DUMMY);
    let w_var = NonzeroExpr::variable(arena, w).ok_or_else(|| {
        SymplexError::computation_failed("limit", "the substitution dummy is not a symbol")
    })?;
    let inv_w = recip(arena, w_var);
    let shift = if right { inv_w } else { arena.neg(inv_w) };
    let sub_point = arena.add(&[point, shift]);
    let e = crate::transforms::subs::subs(arena, expr, var, sub_point);

    // Clear nested fractions and simplify (same preprocessing as `gruntz`).
    let e = crate::poly::polybridge::together(arena, e);
    let e = crate::poly::polybridge::cancel(arena, e, w);
    let e = crate::transforms::eval::eval(arena, e);
    // Expanding is a convenience, and on a large expression (a high
    // derivative from the series fallback: `acosh((x − 1/2)·sign x)`)
    // it multiplied out powers of sums for minutes.
    let e = if crate::transforms::pattern::tree_size_capped(arena, e, MAX_EXPAND_SIZE + 1)
        <= MAX_EXPAND_SIZE
        && expansion_cost_estimate(arena, e) <= MAX_EXPANSION_COST
    {
        let e = crate::transforms::expand::expand(arena, e);
        crate::transforms::eval::eval(arena, e)
    } else {
        e
    };

    let side = if right { "+" } else { "-" };
    tracing::debug!(side, expr = %arena.display(e).to_string(), "limit: one-sided Gruntz");

    let r = crate::calculus::gruntz::limit_pos_inf(arena, e, w)?;
    if is_valid_limit_value(arena, r, var) && !crate::base::walk::contains(arena, r, w) {
        if !perpendicular
            && (is_axis_infinity(arena, r) || parametric_direction(arena, r).is_some())
        {
            return Ok(LimVal {
                value: r,
                weak: true,
            });
        }
        with_imaginary_part(arena, e, w, r, depth)
    } else {
        Err(fail(format!(
            "could not determine the limit from the {side} side"
        )))
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// (d) L'Hôpital + series fallback (analytic expressions only)
// ═══════════════════════════════════════════════════════════════════════════

/// Does `expr` hold an unevaluated sum, product, integral, derivative or
/// limit that depends on `var` (in its body or its bounds)?  The
/// polynomial-degree and L'Hôpital fallbacks do not see through them.
fn has_varying_binder(arena: &Arena, expr: ExprId, var: ExprId) -> bool {
    crate::base::walk::post_order_ids(arena, expr)
        .into_iter()
        .any(|id| {
            matches!(
                arena.node(id),
                ExprNode::Sum(..)
                    | ExprNode::Product_(..)
                    | ExprNode::Integral(..)
                    | ExprNode::DefiniteIntegral(..)
                    | ExprNode::Derivative(..)
                    | ExprNode::Limit(..)
            ) && crate::base::walk::contains(arena, id, var)
        })
}

fn analytic_fallback(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    point: ExprId,
) -> Result<ExprId, SymplexError> {
    if has_varying_binder(arena, expr, var) {
        return Err(fail(
            "an unevaluated sum, product or integral of the limit variable",
        ));
    }
    if meets_pole_region(arena, expr, var, point) {
        return Err(fail(
            "a function is at a pole for some values of the parameters",
        ));
    }
    if meets_branch_cut_off_axis(arena, expr, var, point) {
        return Err(fail(
            "a non-real argument meets a branch cut at the point: the one-sided limits may differ",
        ));
    }
    let (numer, denom) = crate::poly::polybridge::as_numer_denom(arena, expr);
    if denom != arena.one()
        && let Some(r) = try_lhopital(arena, numer, denom, var, point, 0)
        && is_valid_limit_value(arena, r, var)
    {
        return Ok(r);
    }

    Err(fail(
        "could not determine the limit via substitution, the Gruntz algorithm, or L'Hôpital's rule",
    ))
}

/// Does a function of `expr` with a branch cut (`ln`, a fractional power,
/// the inverse trigonometric and hyperbolic functions) have an argument
/// that lies on its cut at `var = point` without being real for real
/// `var`?  Then the function is not analytic at the point along the
/// approach, and [`analytic_fallback`]'s premise — that a one-sided limit
/// equals the two-sided one — fails: `x/(ln(−2 + i·x) − ln(−2))` is `2i`
/// from the right and `0` from the left (`ln` jumps by `2πi` across the
/// cut; SymPy: `limit(…, x, 0, '-')` → `0`), and L'Hôpital's rule gave
/// `2i` from both sides.  An argument that is real for real `var` stays
/// on one side of the cut (`ln(x − 3)` at `x = 1`), and so does one real
/// near the point (`xˣ` at `x = π`).
fn meets_branch_cut_off_axis(arena: &mut Arena, expr: ExprId, var: ExprId, point: ExprId) -> bool {
    let ap = Approach {
        var,
        point,
        dir: Direction::Both,
    };
    for id in crate::base::walk::post_order_ids(arena, expr) {
        let Some((arg, cut)) = branch_cut_of(arena, id) else {
            continue;
        };
        if !crate::base::walk::contains(arena, arg, var) || inner_known_real(arena, arg) {
            continue;
        }
        let at = crate::transforms::subs::subs(arena, arg, var, point);
        let at = crate::transforms::eval::eval(arena, at);
        if on_branch_cut(arena, cut, at) && !eventually_real(arena, arg, &ap) {
            return true;
        }
    }
    false
}

/// Try L'Hôpital's rule: lim f/g = lim f'/g' when f(a)=g(a)=0 or both →∞.
fn try_lhopital(
    arena: &mut Arena,
    numer: ExprId,
    denom: ExprId,
    var: ExprId,
    point: ExprId,
    depth: usize,
) -> Option<ExprId> {
    if depth >= MAX_LHOPITAL {
        return None;
    }

    // Evaluate numerator and denominator at the point *separately*
    // to avoid premature cancellation in Mul canonicalization.
    let n_subst = crate::transforms::subs::subs(arena, numer, var, point);
    let n_at_point = crate::transforms::eval::eval(arena, n_subst);
    let d_subst = crate::transforms::subs::subs(arena, denom, var, point);
    let d_at_point = crate::transforms::eval::eval(arena, d_subst);

    let n_is_zero = arena.is_zero_structural(n_at_point);
    let d_is_zero = arena.is_zero_structural(d_at_point);

    let real_inf = |x| ValueClass::special_atom(arena, x).and_then(ValueClass::real_infinity);
    let n_is_inf = real_inf(n_at_point).is_some();
    let d_is_inf = real_inf(d_at_point).is_some();

    // Only apply L'Hôpital to genuine indeterminate forms: 0/0 or ∞/∞.
    if !((n_is_zero && d_is_zero) || (n_is_inf && d_is_inf)) {
        return None;
    }

    tracing::debug!(depth, "L'Hôpital: indeterminate form detected");

    let n_prime = crate::transforms::diff::diff(arena, numer, var);
    let d_prime = crate::transforms::diff::diff(arena, denom, var);

    // Evaluate the differentiated num/denom SEPARATELY first so we can
    // detect another 0/0 indeterminate form.
    let np_subst = crate::transforms::subs::subs(arena, n_prime, var, point);
    let np_val = crate::transforms::eval::eval(arena, np_subst);
    let dp_subst = crate::transforms::subs::subs(arena, d_prime, var, point);
    let dp_val = crate::transforms::eval::eval(arena, dp_subst);

    let np_zero = arena.is_zero_structural(np_val);
    let dp_zero = arena.is_zero_structural(dp_val);

    if np_zero && dp_zero {
        return try_lhopital(arena, n_prime, d_prime, var, point, depth + 1);
    }
    // `g′(a)` not proved nonzero (`besselj(−1/2, π/2)`, 0 to every digit) is
    // never divided by: up to 0.56 `f′(a)/g′(a)` was such a quotient by 0.
    let dp_nonzero = if dp_zero {
        None
    } else {
        match ZeroDecision::decide(arena, dp_val) {
            ZeroDecision::Nonzero(d) => Some(d),
            ZeroDecision::Zero | ZeroDecision::Undecided(_) => return None,
        }
    };

    if let Some(dp) = dp_nonzero
        && is_finite_constant(arena, np_val, var)
        && is_finite_constant(arena, dp_val, var)
    {
        let result_ratio = div_by(arena, np_val, dp);
        let result = crate::transforms::eval::eval(arena, result_ratio);
        if is_finite_constant(arena, result, var) {
            return Some(result);
        }
    }

    // Combined ratio as a fallback: a quotient of functions, whose value at
    // the point is `eval`'s (`c/0` is `zoo`, not finite).
    let ratio = arena.div(n_prime, d_prime);
    let subst = crate::transforms::subs::subs(arena, ratio, var, point);
    let evaled = crate::transforms::eval::eval(arena, subst);
    if is_finite_constant(arena, evaled, var) {
        return Some(evaled);
    }

    try_lhopital(arena, n_prime, d_prime, var, point, depth + 1)
}

/// A valid, finite limit value (excludes every infinity).
fn is_finite_constant(arena: &Arena, id: ExprId, var: ExprId) -> bool {
    is_finite_limit_value(arena, id, var)
}

// ═══════════════════════════════════════════════════════════════════════════
// Limits at ±∞
// ═══════════════════════════════════════════════════════════════════════════

fn limit_at_infinity_dir(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    positive: bool,
    depth: usize,
    perpendicular: bool,
) -> Result<LimVal, SymplexError> {
    let point = if positive {
        arena.infinity()
    } else {
        arena.neg_infinity()
    };

    // ── 1^∞ heuristic for Pow expressions ──────────────────────
    //
    // When expr = base^exp and the exponent depends on var, try the
    // rewrite  b^e → exp(e · (b − 1)).  This is mathematically exact
    // in the limit when b → 1:
    //
    //   b^e = exp(e·ln(b)) = exp(e·ln(1 + (b−1))) ≈ exp(e·(b−1))
    //
    // If the inner product e·(b−1) converges to a finite value L,
    // the answer is exp(L).  If it diverges or fails, we fall through
    // to the normal Gruntz path.
    if let ExprNode::Pow(base, exponent) = arena.node(expr).clone()
        && crate::base::walk::contains(arena, exponent, var)
    {
        let base_tends_to_one = if !crate::base::walk::contains(arena, base, var) {
            base == arena.one()
        } else {
            match crate::calculus::gruntz::gruntz(arena, base, var, point) {
                Ok(lim_base) => lim_base == arena.one(),
                Err(_) => false,
            }
        };

        if base_tends_to_one {
            tracing::debug!("limit: base → 1 confirmed, applying 1^∞ heuristic");
            let one = arena.one();
            let base_minus_1 = arena.sub(base, one);
            let product = arena.mul(&[exponent, base_minus_1]);
            if let Ok(inner_lim) = crate::calculus::gruntz::gruntz(arena, product, var, point)
                && is_finite_constant(arena, inner_lim, var)
            {
                let result = arena.exp(inner_lim);
                let result = crate::transforms::eval::eval(arena, result);
                if is_finite_limit_value(arena, result, var) {
                    return Ok(LimVal::exact(result));
                }
            }
        }
    }

    // ── Compositional rule ──
    if depth < MAX_COMPOSE_DEPTH
        && let Some(r) = try_compose(arena, expr, var, point, Direction::Both, depth)
    {
        return r;
    }

    // ── Gruntz ──
    // Its `±∞` comes from the leading term alone: the imaginary part is
    // completed by `with_imaginary_part` (in `x` declared positive, or
    // `−x` for `−∞`).
    tracing::debug!("limit: at infinity, trying Gruntz algorithm");
    let t = arena.positive_symbol("__lim_t");
    let along = if positive { t } else { arena.neg(t) };
    let weak = |arena: &mut Arena, value: ExprId| {
        (!perpendicular
            && (is_axis_infinity(arena, value) || parametric_direction(arena, value).is_some()))
        .then_some(LimVal { value, weak: true })
    };
    let gruntz_err = match crate::calculus::gruntz::gruntz(arena, expr, var, point) {
        Ok(result) if is_valid_limit_value(arena, result, var) => {
            if let Some(v) = weak(arena, result) {
                return Ok(v);
            }
            let e = crate::transforms::subs::subs(arena, expr, var, along);
            let e = crate::transforms::eval::eval(arena, e);
            return with_imaginary_part(arena, e, t, result, depth);
        }
        Ok(_) => fail("Gruntz algorithm produced an indeterminate result"),
        Err(e) => e,
    };

    // ── Polynomial-degree fallback ──
    // Not for an unevaluated sum, product or integral of `var`: the
    // fallback took `Σ_{k=1}^{n} k²·Σ_{m=1}^{k} 2^m/m/(2ⁿ·n)` for `0` (it is
    // `4`; SymPy `limit_seq`).
    if has_varying_binder(arena, expr, var) {
        return Err(gruntz_err);
    }
    tracing::debug!("limit: Gruntz failed, falling back to polynomial degree analysis");
    match limit_at_infinity(arena, expr, var, positive) {
        Ok(r) if is_valid_limit_value(arena, r, var) => {
            if let Some(v) = weak(arena, r) {
                return Ok(v);
            }
            let e = crate::transforms::subs::subs(arena, expr, var, along);
            let e = crate::transforms::eval::eval(arena, e);
            with_imaginary_part(arena, e, t, r, depth).map_err(|_| gruntz_err)
        }
        _ => Err(gruntz_err),
    }
}

/// The limit `value` of `e` as the positive variable `t → ∞`, found by the
/// Gruntz algorithm, with the imaginary part of an infinite one: Gruntz
/// decides `±∞` from the leading term `c₀·ω^{e₀}` alone (`c₀` real), and
/// `limit(ln(−x) + x, x, ∞)` was `oo` (it is `oo + iπ`).  `±oo + i·b` when
/// `Im e → b`, a weak `±oo` when `Im e` diverges (more slowly than `Re e`,
/// since `c₀` is real), `Err` when it is not determined.  A finite value,
/// and an eventually real `e`, pass unchanged.
fn with_imaginary_part(
    arena: &mut Arena,
    e: ExprId,
    t: ExprId,
    value: ExprId,
    depth: usize,
) -> Result<LimVal, SymplexError> {
    let undetermined = || fail("the imaginary part of an infinite limit could not be determined");
    if ValueClass::special_atom(arena, value)
        .and_then(ValueClass::real_infinity)
        .is_none()
    {
        if let Some(axis) = imaginary_axis_infinity(arena, value) {
            let up = axis == Axis::ImagPos;
            // `±i·∞` (an imaginary leading coefficient): `∓i·e → +∞`, whose
            // imaginary part is `∓Re e`; the value turned back by `±i`.
            if depth >= MAX_COMPOSE_DEPTH {
                return Err(undetermined());
            }
            let i = arena.i_unit();
            let ni = arena.neg(i);
            let (to_real, back) = if up { (ni, i) } else { (i, ni) };
            let turned = arena.mul(&[to_real, e]);
            let turned = crate::transforms::eval::eval(arena, turned);
            let oo = arena.infinity();
            let r = with_imaginary_part(arena, turned, t, oo, depth + 1)?;
            let Some(Kind::Infinite(inf)) = kind_of(arena, r) else {
                return Err(undetermined());
            };
            return scale_inf(arena, inf, back)
                .and_then(|inf| infinite_value(arena, inf, t))
                .ok_or_else(undetermined);
        }
        if let Some(k) = parametric_direction(arena, value) {
            return with_parametric_part(arena, e, t, value, k, depth);
        }
        // A directed infinity `d·∞`: its direction tidied.
        if is_infinite_form(arena, value)
            && let Some((d, o)) = split_infinite(arena, value)
            && arena.is_zero_structural(o)
        {
            let tidy = tidy_phases(arena, d);
            if tidy == d {
                return Ok(LimVal::exact(value));
            }
            let oo = arena.infinity();
            let v = arena.mul(&[tidy, oo]);
            return Ok(LimVal::exact(crate::transforms::eval::eval(arena, v)));
        }
        return Ok(LimVal::exact(tidy_phases(arena, value)));
    }
    if crate::calculus::gruntz::eventually_real_at_inf(arena, e, t) {
        return Ok(LimVal::exact(value));
    }
    if depth >= MAX_COMPOSE_DEPTH {
        return Err(undetermined());
    }
    let e = imaginary_arguments_as_real(arena, e, t);
    if crate::calculus::gruntz::eventually_real_at_inf(arena, e, t) {
        return Ok(LimVal::exact(value));
    }
    // Real arguments on a cut: their principal values written off the cut.
    let Some(e) = crate::calculus::gruntz::continue_real_on_cut_at_inf(arena, e, t) else {
        return Err(undetermined());
    };
    if crate::calculus::gruntz::eventually_real_at_inf(arena, e, t) {
        return Ok(LimVal::exact(value));
    }
    // `Im e` by the exact decomposition, by reflection, or by the
    // decomposition of `e` with the inverse functions written as
    // logarithms; a candidate much larger than `e` (the polar forms of
    // nested roots) is not tried.
    let decomposed = |arena: &mut Arena, e: ExprId| {
        let p = crate::base::complex::decompose(arena, e);
        p.exact.then(|| crate::transforms::eval::eval(arena, p.im))
    };
    let size = crate::transforms::pattern::tree_size_capped(arena, e, MAX_EXPAND_SIZE + 1);
    let cap = (4 * size).clamp(64, MAX_EXPAND_SIZE);
    let mut tried: Vec<ExprId> = Vec::with_capacity(3);
    for method in 0..3 {
        let im = match method {
            0 => decomposed(arena, e),
            1 => imaginary_part_by_reflection(arena, e, t),
            _ => {
                let r = inverse_functions_as_logs(arena, e);
                if r == e { None } else { decomposed(arena, r) }
            }
        };
        let Some(im) = im else {
            continue;
        };
        if tried.contains(&im)
            || crate::transforms::pattern::tree_size_capped(arena, im, cap + 1) > cap
        {
            continue;
        }
        tried.push(im);
        if arena.is_zero_structural(im) {
            return Ok(LimVal::exact(value));
        }
        // `Im e` is real: the Gruntz algorithm alone decides its limit
        // (finite or `±∞`), within its own work budget.
        let b = crate::calculus::gruntz::limit_pos_inf(arena, im, t);
        tracing::debug!(
            method,
            im = %arena.display(im).to_string(),
            ok = b.is_ok(),
            "limit: imaginary part of an infinite limit"
        );
        let Ok(b) = b else {
            continue;
        };
        if !is_valid_limit_value(arena, b, t) {
            continue;
        }
        match kind_of(arena, LimVal::exact(b)) {
            Some(Kind::Finite(b)) => {
                // A real constant written with complex logarithms
                // (`(ln(4i − 2) − ln(−4i − 2))/(2i)`): its real part.
                let b = match const_parts(arena, b) {
                    Some((re, im))
                        if crate::base::walk::contains(arena, b, arena.i_unit())
                            && is_zero_value(arena, im).is_true()
                            && !crate::base::walk::contains(arena, re, arena.i_unit()) =>
                    {
                        re
                    }
                    _ => b,
                };
                let i = arena.i_unit();
                let ib = arena.mul(&[i, b]);
                let v = arena.add(&[value, ib]);
                let v = crate::transforms::eval::eval(arena, v);
                if is_valid_limit_value(arena, v, t) {
                    return Ok(LimVal::exact(v));
                }
            }
            Some(Kind::Infinite(i)) if matches!(i.axis, Axis::RealPos | Axis::RealNeg) => {
                return Ok(LimVal { value, weak: true });
            }
            None if parametric_direction(arena, b).is_some() => {
                return Ok(LimVal { value, weak: true });
            }
            _ => {}
        }
    }
    Err(undetermined())
}

/// What the search for a finite part by the limit of `e/k` adds to the depth:
/// a third of [`MAX_COMPOSE_DEPTH`], so that it is nested twice at most.  An
/// `e/k` whose limit is again infinite in a direction with parameters (`k/k`
/// not seen to be 1) gives no finite part here, and the search in it was
/// repeated down to the last level: `series(acsc(asec(y^x)), x, 0, 4)` did
/// not end in 20 s.
const PARAMETRIC_DEPTH_STEP: usize = MAX_COMPOSE_DEPTH / 3 + 1;

/// Largest `e` whose finite part is searched where the parts of the direction
/// are not known ([`ParametricAxis::Unknown`]), the size up to which
/// [`with_imaginary_part`] always takes a candidate: the derivatives in a
/// series (hundreds of nodes) are refused at once.
const MAX_UNKNOWN_SIZE: usize = 64;

/// [`with_imaginary_part`] for the value `sign(k)·∞` of `e`, `k` with
/// parameters: `e/k → +∞`, and its imaginary part `b` gives `sign(k)·∞ +
/// i·b·k`, the form [`parametric_scale`] gives for a plain product.  The
/// parameters without declared assumptions are read as real, as the
/// direction reads them.  A direction proved off the axes claims nothing
/// about a finite part ([`LimVal`]) and passes unchanged; one whose parts are
/// not known has it all the same, or is refused
/// ([`ParametricAxis::Unknown`]).
///
/// Up to 0.60 only a plain product `k·g` had its finite part:
/// `limit((y − 1)·Γ(0, x) + x, x, 0, '−')` was `sign(y − 1)·∞`, without the
/// `−iπ·(y − 1)`.
fn with_parametric_part(
    arena: &mut Arena,
    e: ExprId,
    t: ExprId,
    value: ExprId,
    k: ExprId,
    depth: usize,
) -> Result<LimVal, SymplexError> {
    let undetermined = || {
        fail("the finite part next to an infinity in a direction with parameters is not determined")
    };
    // A coefficient that is 0 on a region has no direction there: up to 0.60
    // `limit(x·KroneckerDelta(5, y), x, ∞)` was `sign(KroneckerDelta(5, y))·∞`
    // (it is 0 for every `y ≠ 5`).
    let given = ZeroDecision::decide(arena, k)
        .nonzero()
        .ok_or_else(undetermined)?;
    let mut parameters = RealParameters::of(arena, &[e, k], t);
    let mut e_real = parameters.read(arena, e);
    let mut k_real = parameters.read(arena, k);
    let divisor = match ZeroDecision::decide(arena, k_real).nonzero() {
        Some(d) => d,
        // (`im(y)` is 0 for a real `y`: the direction is one of a complex `y`)
        None => {
            parameters.real.clear();
            parameters.symbols.clear();
            (e_real, k_real) = (e, k);
            given
        }
    };
    if crate::calculus::gruntz::real_for_generic_parameters_at_inf(arena, e_real, t) {
        return Ok(LimVal::exact(value));
    }
    let axis = ParametricAxis::of(arena, k_real);
    if axis == ParametricAxis::Off {
        return Ok(LimVal::exact(value));
    }
    if depth >= MAX_COMPOSE_DEPTH {
        return Err(undetermined());
    }
    let i = arena.i_unit();
    let oo = arena.infinity();
    if axis == ParametricAxis::Unknown && stays_on_an_axis(arena, e_real, t) {
        return Ok(LimVal::exact(value));
    }
    // The constant terms of `e` keep their own part.
    let e_real = expand_small(arena, e_real);
    let (consts, rest) = match arena.node(e_real).clone() {
        ExprNode::Add(ts) => split_by_var(arena, &ts, t),
        _ => (Vec::new(), vec![e_real]),
    };
    let rest = arena.add(&rest);
    let mut part = FinitePart::default();
    for c in consts {
        axis.add_constant(arena, &mut part, c, k_real);
    }
    // `Im` of the limit `∞ + i·b` of a quantity tending to `+∞`: `None` where
    // it is not determined, `Some(None)` where it diverges.
    let imaginary_part =
        |arena: &mut Arena, r: Result<LimVal, SymplexError>| match kind_of(arena, r.ok()?)? {
            Kind::Infinite(Infinite {
                axis: Axis::RealPos,
                offset,
                ..
            }) => match offset {
                Some(o) => const_parts(arena, o).map(|(_, b)| Some(b)),
                None => Some(None),
            },
            _ => None,
        };
    // The part of `e` itself: `Im e`, or `Re e = −Im(−i·e)`.
    let direct = match axis {
        ParametricAxis::Real => Some(rest),
        ParametricAxis::Imaginary(_) => {
            let ni = arena.neg(i);
            let turned = arena.mul(&[ni, rest]);
            Some(crate::transforms::eval::eval(arena, turned))
        }
        ParametricAxis::Off | ParametricAxis::Unknown => None,
    }
    .and_then(|turned| {
        let r = with_imaginary_part(arena, turned, t, oo, depth + 1);
        imaginary_part(arena, r)
    });
    // The perpendicular part of `rest`, along the real `k_axis`: `−π·y + π`
    // is written `−π·(y − 1)`, as for a plain product.
    let k_axis = match axis {
        ParametricAxis::Imaginary(im) => im,
        _ => k_real,
    };
    match direct {
        Some(Some(b)) => {
            let imaginary = axis != ParametricAxis::Real;
            let c = if imaginary { arena.mul(&[i, b]) } else { b };
            let c = div_by(arena, c, divisor);
            let c = small_ratsimp(arena, c);
            let b = if arena.is_symbol_free(c) {
                arena.mul(&[c, k_axis])
            } else {
                b
            };
            part.perpendicular
                .push(if imaginary { arena.neg(b) } else { b });
        }
        Some(None) => return Ok(LimVal { value, weak: true }),
        // `e/k = ∞ + i·b` by the rules of a limit (`E₁` on its cut, which the
        // decomposition does not see through): `e = sign(k)·∞ + i·b·k`,
        // whatever the parts of `k` are.
        //
        None if stays_on_an_axis(arena, rest, t) => {}
        // (Not tried where a function lies on its cut for one sign of a
        // parameter only: no rule finds one part for both.  `(p − 2)·E₁(y·x)
        // + …` took up to 1.4 s to be refused.)
        None if crate::calculus::gruntz::cut_by_a_parameter_at_inf(arena, rest, t) => {
            return Err(undetermined());
        }
        None => {
            if axis == ParametricAxis::Unknown
                && crate::transforms::pattern::tree_size_capped(arena, rest, MAX_UNKNOWN_SIZE + 1)
                    > MAX_UNKNOWN_SIZE
            {
                return Err(undetermined());
            }
            let q = divide_terms(arena, rest, divisor, t);
            let depth = depth + PARAMETRIC_DEPTH_STEP;
            let r = limit_val_parts(arena, q, t, oo, Direction::Both, depth, true);
            let Some(b) = imaginary_part(arena, r).ok_or_else(undetermined)? else {
                return Ok(LimVal { value, weak: true });
            };
            let bk = arena.mul(&[b, k_axis]);
            let bk = if arena.is_symbol_free(b) {
                bk
            } else {
                small_ratsimp(arena, bk)
            };
            match axis {
                ParametricAxis::Real => part.perpendicular.push(bk),
                ParametricAxis::Imaginary(_) => part.perpendicular.push(arena.neg(bk)),
                ParametricAxis::Off | ParametricAxis::Unknown => {
                    part.whole.push(arena.mul(&[i, bk]));
                }
            }
        }
    }
    let shift = axis.finish(arena, part);
    if arena.is_zero_structural(shift) {
        return Ok(LimVal::exact(value));
    }
    let shift = parameters.restore(arena, shift);
    let v = arena.add(&[value, shift]);
    let v = crate::transforms::eval::eval(arena, v);
    if is_valid_limit_value(arena, v, t) {
        Ok(LimVal::exact(v))
    } else {
        Err(undetermined())
    }
}

/// Does `e` stay on one axis as `t → ∞`, or off both, for generic values of
/// its parameters: `e = R·g(F(u))` with `R` real for all large `t`, `F` one
/// function whose branch cut lies on the real line at a real argument `u → u₀`,
/// `u₀` with parameters, and `g` a real function (`x²·K₁(k + 1/x)`, `x/J_ν(y +
/// 1/x)`, `x·(Ci(k + 1/x) + z)`)?  Then the infinity `sign(g(F(u₀)))·∞` has no
/// finite part perpendicular to an axis.
///
/// Along the real line, off the cut and inside it, `F` and with it `g(F)` are
/// real-analytic, so on an interval of `u₀` `g(F)` is on one axis throughout,
/// also at the `u` near `u₀` (real off the cut; `J_{−1/2}` imaginary on it), or
/// but at isolated points on none, where a direction claims nothing about a
/// finite part.  A power `u^r` of a real exponent needs no `u₀`: it stays on one
/// ray for each sign of `u` (`√(4x·y)` at `∞`).  A constant next to `F` that holds a function on its own cut
/// may break this (`K₁(y + 1/x) + iπ·I₁(−y)`): every constant is to be real.
fn stays_on_an_axis(arena: &mut Arena, e: ExprId, t: ExprId) -> bool {
    let mut function: Option<ExprId> = None;
    for id in crate::base::walk::post_order_ids(arena, e) {
        let Some((u, cut)) = branch_cut_of(arena, id) else {
            continue;
        };
        if !crate::base::walk::contains(arena, id, t)
            || crate::calculus::gruntz::real_for_generic_parameters_at_inf(arena, id, t)
        {
            continue;
        }
        let others_real = arena.children(id).into_iter().all(|c| {
            c == u || (!crate::base::walk::contains(arena, c, t) && inner_known_real(arena, c))
        });
        if function.is_some()
            || !others_real
            || matches!(cut, BranchCut::None | BranchCut::ImaginaryAxis)
            || !crate::base::walk::contains(arena, u, t)
            || !crate::calculus::gruntz::real_for_generic_parameters_at_inf(arena, u, t)
        {
            return false;
        }
        if !matches!(arena.node(id), ExprNode::Pow(..)) {
            match crate::calculus::gruntz::limit_pos_inf(arena, u, t) {
                Ok(l) if !contains_singular_atom(arena, l) && !arena.is_symbol_free(l) => {}
                _ => return false,
            }
        }
        function = Some(id);
    }
    let Some(f) = function else {
        return false;
    };
    // (a symbol without assumptions, which `inner_known_real` reads as real)
    let value = arena.internal_symbol("__cut_value");
    let h = crate::transforms::subs::subs(arena, e, f, value);
    // `R·g`, or a sum of such terms with the same `g`.
    let terms: Vec<ExprId> = match arena.node(h) {
        ExprNode::Add(ts) => ts.to_vec(),
        _ => vec![h],
    };
    let mut common: Option<ExprId> = None;
    for term in terms {
        let factors: Vec<ExprId> = match arena.node(term) {
            ExprNode::Mul(fs) => fs.to_vec(),
            ExprNode::Neg(u) => vec![*u],
            _ => vec![term],
        };
        let mut g: Vec<ExprId> = Vec::new();
        for c in factors {
            let varies = crate::base::walk::contains(arena, c, t);
            let real = if varies {
                crate::calculus::gruntz::real_for_generic_parameters_at_inf(arena, c, t)
            } else {
                inner_known_real(arena, c)
            };
            let holds_value = crate::base::walk::contains(arena, c, value);
            if !real || (varies && holds_value) {
                return false;
            }
            if holds_value {
                g.push(c);
            }
        }
        let g = arena.mul(&g);
        if !crate::base::walk::contains(arena, g, value) || common.is_some_and(|c| c != g) {
            return false;
        }
        common = Some(g);
    }
    common.is_some()
}

/// `e/k`, the terms of `e` with the same factor in `t` taken together: `(y −
/// 1)·g + h` over `k = y − 1` is `g + h/(y − 1)`, also after an expansion
/// (`y·g − g + h`).
fn divide_terms(arena: &mut Arena, e: ExprId, k: NonzeroExpr, t: ExprId) -> ExprId {
    let e = expand_small(arena, e);
    let terms: Vec<ExprId> = match arena.node(e) {
        ExprNode::Add(ts) => ts.to_vec(),
        _ => vec![e],
    };
    // (the factor in `t`, the sum of its coefficients), in the order met
    let mut groups: Vec<(ExprId, Vec<ExprId>)> = Vec::with_capacity(terms.len());
    for term in terms {
        let (term, sign) = match *arena.node(term) {
            ExprNode::Neg(u) => (u, arena.neg_one()),
            _ => (term, arena.one()),
        };
        let (mut consts, deps) = match arena.node(term).clone() {
            ExprNode::Mul(fs) => split_by_var(arena, &fs, t),
            _ => split_by_var(arena, &[term], t),
        };
        consts.push(sign);
        let c = arena.mul(&consts);
        let f = arena.mul(&deps);
        match groups.iter_mut().find(|(g, _)| *g == f) {
            Some((_, cs)) => cs.push(c),
            None => groups.push((f, vec![c])),
        }
    }
    let mut out: Vec<ExprId> = Vec::with_capacity(groups.len());
    for (f, cs) in groups {
        let c = arena.add(&cs);
        let c = div_by(arena, c, k);
        let c = small_ratsimp(arena, c);
        out.push(arena.mul(&[c, f]));
    }
    let q = arena.add(&out);
    crate::transforms::eval::eval(arena, q)
}

/// `e` expanded, a large one (or one with a large expansion) as it is.
fn expand_small(arena: &mut Arena, e: ExprId) -> ExprId {
    if crate::transforms::pattern::tree_size_capped(arena, e, MAX_EXPAND_SIZE + 1) > MAX_EXPAND_SIZE
        || expansion_cost_estimate(arena, e) > MAX_EXPANSION_COST
    {
        return e;
    }
    let x = crate::transforms::expand::expand(arena, e);
    crate::transforms::eval::eval(arena, x)
}

/// `q` simplified as a rational function, a large one only evaluated.
fn small_ratsimp(arena: &mut Arena, q: ExprId) -> ExprId {
    let q = crate::transforms::eval::eval(arena, q);
    if crate::transforms::pattern::tree_size_capped(arena, q, MAX_EXPAND_SIZE + 1)
        <= MAX_EXPAND_SIZE
    {
        crate::simplify::ratsimp::ratsimp(arena, q)
    } else {
        q
    }
}

/// `e` with the inverse functions of a purely imaginary argument `i·y` (`y`
/// real for all large `t`) written through real functions of `y`:
/// `acosh(iy) = asinh|y| + i·sign(y)·π/2` (by the eventual sign of `y`),
/// `asin(iy) = i·asinh y`, `acos(iy) = π/2 − i·asinh y`, `atanh(iy) =
/// i·atan y` (DLMF 4.23, 4.37; principal values).  The imaginary part of
/// `1/(acosh(2i − i/t) − acosh(2i))` vanishes identically, which only these
/// forms show: the search for it took 14 s of `limit(1/(acosh(2i + ix) −
/// acosh(2i)), x, 0, '−')` (it is now immediate; the `+` side was already).
fn imaginary_arguments_as_real(arena: &mut Arena, e: ExprId, t: ExprId) -> ExprId {
    let candidate = |arena: &Arena, id: ExprId| {
        matches!(
            arena.node(id),
            ExprNode::Acosh(_) | ExprNode::Asin(_) | ExprNode::Acos(_) | ExprNode::Atanh(_)
        )
    };
    let post = crate::base::walk::post_order_ids(arena, e);
    if !post.iter().any(|&id| candidate(arena, id)) {
        return e;
    }
    let mut cache: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let mut changed = false;
    for &id in &post {
        let r = crate::base::walk::rebuild_with_cache(arena, id, &cache);
        let arg = match *arena.node(r) {
            ExprNode::Acosh(a) | ExprNode::Asin(a) | ExprNode::Acos(a) | ExprNode::Atanh(a) => a,
            _ => {
                cache.insert(id, r);
                continue;
            }
        };
        let i = arena.i_unit();
        let ni = arena.neg(i);
        let y = arena.mul(&[ni, arg]);
        let y = crate::transforms::expand::expand(arena, y);
        let y = crate::transforms::eval::eval(arena, y);
        let real = if crate::base::walk::contains(arena, y, t) {
            crate::calculus::gruntz::eventually_real_at_inf(arena, y, t)
        } else {
            let mut cache = crate::base::assumptions::AssumptionCache::new();
            Truth::from(cache.query(arena, y, crate::base::assumptions::Props::REAL)).is_true()
        };
        if !real || arena.is_zero_structural(y) {
            cache.insert(id, r);
            continue;
        }
        let half = arena.rational(1, 2);
        let half_pi = arena.mul(&[half, arena.pi()]);
        let new = match *arena.node(r) {
            ExprNode::Acosh(_) => {
                let s = if crate::base::walk::contains(arena, y, t) {
                    crate::calculus::gruntz::eventual_sign_at_inf(arena, y, t)
                } else {
                    const_sign(arena, y)
                };
                match s {
                    Some(s) if s != 0 => {
                        let ay = if s > 0 { y } else { arena.neg(y) };
                        let re = arena.asinh(ay);
                        let sgn = arena.int(i64::from(s));
                        let ph = arena.mul(&[sgn, i, half_pi]);
                        arena.add(&[re, ph])
                    }
                    _ => r,
                }
            }
            ExprNode::Asin(_) => {
                let s = arena.asinh(y);
                arena.mul(&[i, s])
            }
            ExprNode::Acos(_) => {
                let s = arena.asinh(y);
                let is = arena.mul(&[i, s]);
                arena.sub(half_pi, is)
            }
            _ => {
                let a = arena.atan(y);
                arena.mul(&[i, a])
            }
        };
        changed |= new != r;
        cache.insert(id, new);
    }
    if !changed {
        return e;
    }
    let r = cache.get(&e).copied().unwrap_or(e);
    crate::transforms::eval::eval(arena, r)
}

/// Is `v` an infinity on an axis, `±∞` or `±i·∞` (whose perpendicular
/// part [`with_imaginary_part`] searches)?
fn is_axis_infinity(arena: &Arena, v: ExprId) -> bool {
    if ValueClass::special_atom(arena, v)
        .and_then(ValueClass::real_infinity)
        .is_some()
    {
        return true;
    }
    let i = arena.i_unit();
    let oo = arena.infinity();
    matches!(arena.node(v), ExprNode::Mul(cs)
        if cs.contains(&oo)
            && cs.contains(&i)
            && cs.iter().all(|&c| c == oo || c == i || c == arena.neg_one()))
}

/// `Some(Axis::ImagPos)` for an infinity `d·∞` along the positive imaginary
/// axis (`i·∞`), `Some(Axis::ImagNeg)` along the negative one, `None`
/// otherwise.  (An `Option<bool>` up to 0.49, whose `false` meant the
/// negative axis.)
fn imaginary_axis_infinity(arena: &mut Arena, v: ExprId) -> Option<Axis> {
    if !is_infinite_form(arena, v) {
        return None;
    }
    let (d, o) = split_infinite(arena, v)?;
    if !arena.is_zero_structural(o) {
        return None;
    }
    match direction_signs(arena, d)? {
        PartSigns { re: 0, im } if im > 0 => Some(Axis::ImagPos),
        PartSigns { re: 0, im } if im < 0 => Some(Axis::ImagNeg),
        _ => None,
    }
}

/// A finite value from the Gruntz algorithm with the phases `cos b + i·sin b`
/// of exponentials of non-real arguments written as `e^{ib}` again when that
/// is shorter (`coth(x + i) → 1`, not `(cos 2 + i·sin 2)/(cos 2 + i·sin 2)`).
fn tidy_phases(arena: &mut Arena, v: ExprId) -> ExprId {
    if !crate::base::walk::contains(arena, v, arena.i_unit()) {
        return v;
    }
    let trig = crate::base::walk::post_order_ids(arena, v)
        .into_iter()
        .any(|id| matches!(arena.node(id), ExprNode::Sin(_) | ExprNode::Cos(_)));
    if !trig {
        return v;
    }
    let r = crate::simplify::rewrite::rewrite_as_exp(arena, v);
    let r = crate::poly::polybridge::together(arena, r);
    let r = crate::transforms::eval::eval(arena, r);
    let size = |arena: &Arena, e: ExprId| {
        crate::transforms::pattern::tree_size_capped(arena, e, MAX_EXPAND_SIZE + 1)
    };
    if size(arena, r) < size(arena, v) && !contains_singular_atom(arena, r) {
        r
    } else {
        v
    }
}

/// `e` with the inverse trigonometric and hyperbolic functions written as
/// logarithms (SymPy's `rewrite(log)`, the principal values on all of ℂ
/// off the cuts): `asin z = −i·ln(iz + √(1 − z²))`, `acos z = π/2 − asin z`,
/// `atan z = (i/2)(ln(1 − iz) − ln(1 + iz))`, `asinh z = ln(z + √(z² + 1))`,
/// `acosh z = ln(z + √(z + 1)·√(z − 1))`, `atanh z = (ln(1 + z) − ln(1 −
/// z))/2` — forms the complex decomposition sees through, and the exact
/// zero test of [`hidden_zero`] (Gruntz's tractable rewrite spells them so).
pub(crate) fn inverse_functions_as_logs(arena: &mut Arena, e: ExprId) -> ExprId {
    let post = crate::base::walk::post_order_ids(arena, e);
    let mut cache: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let mut changed = false;
    for &id in &post {
        let r = crate::base::walk::rebuild_with_cache(arena, id, &cache);
        let (i, one, two) = (arena.i_unit(), arena.one(), arena.int(2));
        let half = arena.rational(1, 2);
        let asin = |arena: &mut Arena, z: ExprId| {
            let iz = arena.mul(&[i, z]);
            let z2 = arena.pow(z, two);
            let d = arena.sub(one, z2);
            let root = arena.sqrt(d);
            let s = arena.add(&[iz, root]);
            let l = arena.ln(s);
            let ni = arena.neg(i);
            arena.mul(&[ni, l])
        };
        let new = match arena.node(r).clone() {
            ExprNode::Asin(z) => asin(arena, z),
            ExprNode::Acos(z) => {
                let a = asin(arena, z);
                let pi = arena.pi();
                let hp = arena.mul(&[half, pi]);
                arena.sub(hp, a)
            }
            ExprNode::Atan(z) => {
                let iz = arena.mul(&[i, z]);
                let m = arena.sub(one, iz);
                let p = arena.add(&[one, iz]);
                let lm = arena.ln(m);
                let lp = arena.ln(p);
                let d = arena.sub(lm, lp);
                arena.mul(&[half, i, d])
            }
            ExprNode::Asinh(z) => {
                let z2 = arena.pow(z, two);
                let s = arena.add(&[z2, one]);
                let root = arena.sqrt(s);
                let a = arena.add(&[z, root]);
                arena.ln(a)
            }
            ExprNode::Acosh(z) => {
                let zp = arena.add(&[z, one]);
                let zm = arena.sub(z, one);
                let rp = arena.sqrt(zp);
                let rm = arena.sqrt(zm);
                let root = arena.mul(&[rp, rm]);
                let a = arena.add(&[z, root]);
                arena.ln(a)
            }
            ExprNode::Atanh(z) => {
                let p = arena.add(&[one, z]);
                let m = arena.sub(one, z);
                let lp = arena.ln(p);
                let lm = arena.ln(m);
                let d = arena.sub(lp, lm);
                arena.mul(&[half, d])
            }
            _ => r,
        };
        changed |= new != r;
        cache.insert(id, new);
    }
    if !changed {
        return e;
    }
    let r = cache.get(&e).copied().unwrap_or(e);
    crate::transforms::eval::eval(arena, r)
}

/// `Im e` for real `t → ∞`, as `(e − ē)/(2i)` with the reflection `ē` (`i`
/// replaced by `−i`), which is the conjugate of `e` where every function
/// with a branch cut has its argument off the cut (real arguments on a cut
/// were written by their principal value off it, `ln u = ln(−u) + iπ`):
/// every argument must be eventually real off the cut or have an eventually
/// non-zero component perpendicular to it.  The other symbols must be real.
/// `None` when the reflection is not known to be the conjugate.
fn imaginary_part_by_reflection(arena: &mut Arena, e: ExprId, t: ExprId) -> Option<ExprId> {
    use crate::base::assumptions::{AssumptionCache, Props};
    let mut cache = AssumptionCache::new();
    for s in crate::base::walk::free_symbols(arena, e) {
        if s != t && !Truth::from(cache.query(arena, s, Props::REAL)).is_true() {
            return None;
        }
    }
    for id in crate::base::walk::post_order_ids(arena, e) {
        let Some((arg, cut)) = branch_cut_of(arena, id) else {
            continue;
        };
        if !reflection_is_conjugate(arena, arg, cut, t) {
            return None;
        }
    }
    let i = arena.i_unit();
    let ni = arena.neg(i);
    let reflected = crate::transforms::subs::subs(arena, e, i, ni);
    let diff = arena.sub(e, reflected);
    let two = arena.int(2);
    let two_i = arena.mul(&[two, i]);
    let two_i = NonzeroExpr::structural(arena, two_i)?;
    let im = div_by(arena, diff, two_i);
    let im = crate::transforms::eval::eval(arena, im);
    // Over a common denominator the leading terms cancel exactly
    // (`e^t/(a + iπ) − e^t/(a − iπ)`), which the Gruntz algorithm cannot
    // always see.
    let combined = crate::poly::polybridge::together(arena, im);
    let combined = crate::transforms::eval::eval(arena, combined);
    let size = |arena: &Arena, e: ExprId| {
        crate::transforms::pattern::tree_size_capped(arena, e, MAX_EXPAND_SIZE + 1)
    };
    Some(if size(arena, combined) <= size(arena, im) + 16 {
        combined
    } else {
        im
    })
}

/// Does a function with the cut `cut` take its argument `u` off the cut
/// for all large `t` (so that it commutes with conjugation there)?
fn reflection_is_conjugate(arena: &mut Arena, u: ExprId, cut: BranchCut, t: ExprId) -> bool {
    if !crate::base::walk::contains(arena, u, t) {
        if crate::base::walk::free_symbols(arena, u).is_empty() {
            return !on_branch_cut(arena, cut, u);
        }
        let mut cache = crate::base::assumptions::AssumptionCache::new();
        return matches!(cut, BranchCut::None | BranchCut::NegativeReals)
            && Truth::from(cache.query(arena, u, crate::base::assumptions::Props::POSITIVE))
                .is_true();
    }
    let sign = |arena: &mut Arena, e: ExprId| {
        let e = crate::transforms::eval::eval(arena, e);
        crate::calculus::gruntz::eventual_sign_at_inf(arena, e, t)
    };
    if crate::calculus::gruntz::eventually_real_at_inf(arena, u, t) {
        let one = arena.one();
        return match cut {
            BranchCut::None | BranchCut::ImaginaryAxis => true,
            BranchCut::NegativeReals => sign(arena, u) == Some(1),
            BranchCut::BelowOne => {
                let d = arena.sub(u, one);
                sign(arena, d) == Some(1)
            }
            BranchCut::AboveOne => {
                let d = arena.sub(one, u);
                sign(arena, d) == Some(1)
            }
            BranchCut::BeyondOne => {
                let two = arena.int(2);
                let u2 = arena.pow(u, two);
                let d = arena.sub(one, u2);
                sign(arena, d) == Some(1)
            }
            BranchCut::BelowMinusInvE => {
                let m1 = arena.neg_one();
                let inv_e = arena.exp(m1);
                let d = arena.add(&[u, inv_e]);
                sign(arena, d) == Some(1)
            }
        };
    }
    let p = crate::base::complex::decompose(arena, u);
    if !p.exact {
        return false;
    }
    let perpendicular = if cut == BranchCut::ImaginaryAxis {
        p.re
    } else {
        p.im
    };
    sign(arena, perpendicular).is_some_and(|s| s != 0)
}

/// Compute lim(x→∞) expr or lim(x→-∞) expr by polynomial-degree analysis.
///
/// Strategies:
/// 0. Direct polynomial degree comparison on the original expression
/// 1. Substitution x = 1/t, together+cancel to clear nested fractions, lim(t→0)
/// 2. Polynomial degree analysis on the substituted form
/// 3. L'Hôpital on the substituted form
pub(crate) fn limit_at_infinity(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    positive: bool, // true for +∞, false for -∞
) -> Result<ExprId, SymplexError> {
    // ── Strategy 0: Direct polynomial degree comparison on original expr ──
    let (orig_numer, orig_denom) = crate::poly::polybridge::as_numer_denom(arena, expr);
    if orig_denom != arena.one() {
        let n_deg = crate::poly::polybridge::poly_degree(arena, orig_numer, var);
        let d_deg = crate::poly::polybridge::poly_degree(arena, orig_denom, var);

        // The degree of the denominator is that of a leading coefficient
        // shown nonzero: `H(y)·x² + 1` has degree 0 for `y < 0`.
        if let (Some(nd), Some(dd)) = (n_deg, d_deg)
            && let Some(d_lead) = crate::poly::polybridge::poly_coefficients(arena, orig_denom, var)
                .and_then(|dc| dc.last().copied())
                .and_then(|d| ZeroDecision::decide(arena, d).nonzero())
        {
            if nd < dd {
                return Ok(arena.zero());
            }
            if nd == dd {
                let n_coeffs = crate::poly::polybridge::poly_coefficients(arena, orig_numer, var);
                if let Some(nc) = n_coeffs
                    && let Some(n_lead) = nc.last()
                {
                    let ratio = div_by(arena, *n_lead, d_lead);
                    let result = crate::transforms::eval::eval(arena, ratio);
                    if is_finite_result(arena, result) {
                        return Ok(result);
                    }
                }
            }
            if nd > dd {
                let n_coeffs = crate::poly::polybridge::poly_coefficients(arena, orig_numer, var);
                if let Some(nc) = n_coeffs
                    && let Some(n_lead) = nc.last()
                    && let (Some(nr), Some(dr)) = (arena.as_num(*n_lead), arena.as_num(d_lead.id()))
                {
                    let ratio_positive = nr.is_positive() == dr.is_positive();
                    // For x → -∞, an odd degree difference flips the sign
                    let flip = !positive && ((nd - dd) % 2 == 1);
                    let result_positive = ratio_positive ^ flip;
                    if result_positive {
                        return Ok(arena.infinity());
                    } else {
                        return Ok(arena.neg_infinity());
                    }
                }
            }
        }
    } else {
        let deg = crate::poly::polybridge::poly_degree(arena, expr, var);
        if let Some(d) = deg
            && d == 0
        {
            let result = crate::transforms::eval::eval(arena, expr);
            if is_finite_result(arena, result) {
                return Ok(result);
            }
        }
    }

    // ── Strategy 1: Substitution x = 1/t, then together+cancel ──
    // x = ±1/t with t → 0⁺: t is positive.
    let t = arena.positive_symbol("__limit_t");
    let t_var = NonzeroExpr::variable(arena, t).ok_or_else(|| {
        SymplexError::computation_failed("limit", "the substitution dummy is not a symbol")
    })?;
    let t_inv = recip(arena, t_var);

    let sub_expr = if positive {
        arena.subs_structural(expr, var, t_inv)
    } else {
        let neg_t_inv = arena.neg(t_inv);
        arena.subs_structural(expr, var, neg_t_inv)
    };

    let together = crate::poly::polybridge::together(arena, sub_expr);
    let cancelled = crate::poly::polybridge::cancel(arena, together, t);
    let simplified = crate::transforms::eval::eval(arena, cancelled);
    let expanded = crate::transforms::expand::expand(arena, simplified);
    let evaled = crate::transforms::eval::eval(arena, expanded);

    // Only a *provably continuous* substitution `t = 0` is trusted: a raw
    // `subs` + `eval` folds forms such as `0·Γ(zoo)` into `0`.
    let zero = arena.zero();
    if let Some(at_zero) = try_direct_substitution(arena, evaled, t, zero)
        && is_finite_result(arena, at_zero)
    {
        return Ok(at_zero);
    }

    // ── Strategy 2: Polynomial degree analysis on the substituted form ──
    let (numer, denom) = crate::poly::polybridge::as_numer_denom(arena, evaled);
    if denom != arena.one() {
        let n_deg = crate::poly::polybridge::poly_degree(arena, numer, t);
        let d_deg = crate::poly::polybridge::poly_degree(arena, denom, t);

        if let (Some(nd), Some(dd)) = (n_deg, d_deg) {
            if nd < dd {
                return Ok(arena.zero());
            }
            if nd == dd {
                let cancelled = crate::poly::polybridge::cancel(arena, evaled, t);
                let result = arena.subs_structural(cancelled, t, zero);
                let result = crate::transforms::eval::eval(arena, result);
                if is_finite_result(arena, result) {
                    return Ok(result);
                }
            }
            if nd > dd {
                let n_coeffs = crate::poly::polybridge::poly_coefficients(arena, numer, t);
                let d_coeffs = crate::poly::polybridge::poly_coefficients(arena, denom, t);
                if let (Some(nc), Some(dc)) = (n_coeffs, d_coeffs)
                    && let (Some(n_lead), Some(d_lead)) = (nc.last(), dc.last())
                    && let (Some(nr), Some(dr)) = (arena.as_num(*n_lead), arena.as_num(*d_lead))
                {
                    let ratio_positive = nr.is_positive() == dr.is_positive();
                    if ratio_positive {
                        return Ok(arena.infinity());
                    } else {
                        return Ok(arena.neg_infinity());
                    }
                }
            }
        }
    }

    // Strategy 3: L'Hôpital on the substituted form (t → 0⁺ ≡ two-sided
    // for the analytic expressions this fallback is meant for).
    if has_directional_nodes(arena, evaled, t) {
        return Err(fail("could not compute limit at infinity"));
    }
    match analytic_fallback(arena, evaled, t, zero) {
        Ok(result) if is_valid_limit_value(arena, result, var) => Ok(result),
        _ => Err(fail("could not compute limit at infinity")),
    }
}

/// Check if a result is a finite number (not infinity, NaN, etc.)
fn is_finite_result(arena: &Arena, id: ExprId) -> bool {
    matches!(
        arena.node(id),
        ExprNode::Num(_) | ExprNode::Pi | ExprNode::E
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base::arena::Arena;

    fn sym(a: &mut Arena, name: &str) -> ExprId {
        a.symbol(name)
    }
    fn display(a: &Arena, id: ExprId) -> String {
        a.display(id).to_string()
    }

    #[test]
    fn limit_polynomial_direct_sub() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let two = a.int(2);
        // lim_{x→2} x^2 = 4
        let x2 = a.pow(x, two);
        let result = limit(&mut a, x2, x, two).unwrap();
        assert_eq!(display(&a, result), "4");
    }

    #[test]
    fn limit_sin_x_over_x() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let zero = a.zero;
        let sin_x = a.sin(x);
        let expr = a.div(sin_x, x);
        let result = limit(&mut a, expr, x, zero).unwrap();
        assert_eq!(display(&a, result), "1");
    }

    #[test]
    fn limit_constant() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let five = a.int(5);
        let zero = a.zero;
        let result = limit(&mut a, five, x, zero).unwrap();
        assert_eq!(display(&a, result), "5");
    }

    #[test]
    fn limit_symbolic_constant() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let c = sym(&mut a, "c");
        let zero = a.zero;
        let result = limit(&mut a, c, x, zero).unwrap();
        assert_eq!(result, c);
    }

    #[test]
    fn limit_x_squared_minus_one_over_x_minus_one() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let one = a.one;
        let two = a.int(2);
        let x2 = a.pow(x, two);
        let numer = a.sub(x2, one);
        let denom = a.sub(x, one);
        let expr = a.div(numer, denom);
        let result = limit(&mut a, expr, x, one).unwrap();
        assert_eq!(display(&a, result), "2");
    }

    #[test]
    fn limit_direct_sub_works() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let three = a.int(3);
        let expr = a.add(&[x, a.one]);
        let result = limit(&mut a, expr, x, three).unwrap();
        assert_eq!(display(&a, result), "4");
    }

    #[test]
    fn one_sided_reciprocal() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let zero = a.zero;
        let one = a.one;
        let expr = a.div(one, x);
        let r = limit_dir(&mut a, expr, x, zero, Direction::Right).unwrap();
        assert_eq!(r, a.infinity());
        let l = limit_dir(&mut a, expr, x, zero, Direction::Left).unwrap();
        assert_eq!(l, a.neg_infinity());
        assert!(limit(&mut a, expr, x, zero).is_err());
    }

    #[test]
    fn two_sided_differ_error_message() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let zero = a.zero;
        let abs_x = a.abs(x);
        let expr = a.div(abs_x, x);
        let err = limit(&mut a, expr, x, zero).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("differ"), "unexpected message: {msg}");
    }

    #[test]
    fn direct_substitution_rejects_folded_indeterminate() {
        let mut a = Arena::new();
        let x = sym(&mut a, "x");
        let one = a.one;
        let two = a.int(2);
        let x2 = a.pow(x, two);
        let numer = a.sub(x2, one);
        let denom = a.sub(x, one);
        let expr = a.div(numer, denom);
        // subs folds (0)·(0)⁻¹ → 0; direct substitution must refuse it.
        assert!(try_direct_substitution(&mut a, expr, x, one).is_none());
    }

    #[test]
    fn var_must_be_symbol() {
        let mut a = Arena::new();
        let two = a.int(2);
        let zero = a.zero;
        assert!(limit(&mut a, two, two, zero).is_err());
    }
}
