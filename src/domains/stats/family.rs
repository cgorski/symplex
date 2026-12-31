//! The [`Family`] trait every distribution implements, and
//! [`Distribution`], the handle that owns the generic exact machinery
//! (integrate or sum the density over a region, clamp a distribution
//! function to its support, fall back from a missing closed form).
//!
//! A family supplies what is *specific* to it — support, density, and the
//! closed forms it happens to have — and gets every query for free; a
//! family that wraps another ([`Truncated`](super::Truncated),
//! [`Affine`](super::Affine), [`Mixture`](super::Mixture)) composes by
//! calling the inner [`Distribution`]'s machinery.

use std::any::Any;
use std::cmp::Ordering;
use std::fmt;
use std::ops::Deref;
use std::sync::{Arc, OnceLock};

use crate::api::context::Context;
use crate::api::expr::{BoolEx, Ex};
use crate::api::poly_ex::Poly;
use crate::base::budget;
use crate::base::errors::SymplexError;
use crate::base::interval::Interval;
use crate::base::truth::{SignSet, Truth};

use super::sample::Rng;
use super::support::{Kind, Piece, Support, is_lattice_point, is_neg_inf, is_pos_inf};

/// A closure producing one `f64` sample per call.
pub type Sampler = Box<dyn FnMut(&mut Rng) -> f64 + Send>;

/// The orders of a distribution's heavy tails ([`Family::tail_orders`]):
/// `E[|X|ⁿ; X < 0]` is finite exactly for `n < left`, `E[|X|ⁿ; X > 0]`
/// exactly for `n < right` — a tail that decays like `|x|^{−r−1}` has
/// order `r`.  `None`: that tail has every moment (it is bounded, or
/// lighter than every power).
///
/// ```
/// use symplex::prelude::*;
/// use symplex::stats::Distribution;
///
/// let ctx = Context::new();
/// let p = Distribution::pareto(ctx.int(1), ctx.rational(3, 2));
/// let orders = p.family().tail_orders().unwrap();
/// assert_eq!(orders.left, None);
/// assert_eq!(orders.right, Some(ctx.rational(3, 2)));
/// assert_eq!(p.variance(), ctx.infinity()); // E[X²] diverges
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct TailOrders {
    /// The order of the tail towards `−∞`.
    pub left: Option<Ex>,
    /// The order of the tail towards `+∞`.
    pub right: Option<Ex>,
}

impl TailOrders {
    /// Both tails of order `r` (a symmetric family).
    pub fn both(r: Ex) -> Self {
        TailOrders {
            left: Some(r.clone()),
            right: Some(r),
        }
    }

    /// A right tail of order `r` (a family bounded below).
    pub fn right(r: Ex) -> Self {
        TailOrders {
            left: None,
            right: Some(r),
        }
    }
}

/// A condition on the parameters: decided when they are numeric, else a
/// relation to put in a `Piecewise`.
#[derive(Clone)]
enum Cond {
    Known(bool),
    Open(BoolEx),
}

impl Cond {
    fn and(self, other: Cond) -> Cond {
        match (self, other) {
            (Cond::Known(false), _) | (_, Cond::Known(false)) => Cond::Known(false),
            (Cond::Known(true), c) | (c, Cond::Known(true)) => c,
            (Cond::Open(a), Cond::Open(b)) if a == b => Cond::Open(a),
            (Cond::Open(a), Cond::Open(b)) => Cond::Open(a.and(&b)),
        }
    }

    fn or(self, other: Cond) -> Cond {
        match (self, other) {
            (Cond::Known(true), _) | (_, Cond::Known(true)) => Cond::Known(true),
            (Cond::Known(false), c) | (c, Cond::Known(false)) => c,
            (Cond::Open(a), Cond::Open(b)) if a == b => Cond::Open(a),
            (Cond::Open(a), Cond::Open(b)) => Cond::Open(a.or(&b)),
        }
    }

    fn not(self) -> Cond {
        match self {
            Cond::Known(b) => Cond::Known(!b),
            Cond::Open(c) => Cond::Open(c.not()),
        }
    }
}

/// A value computed only if its branch is taken.
type Lazy<'a> = Box<dyn FnOnce() -> Ex + 'a>;

/// The value of the first branch whose condition holds: the value itself
/// when the conditions decide, else the `Piecewise` over the undecided ones
/// (a condition already tried is dropped, as it cannot hold later).  The
/// last branch should be `Known(true)`; without one the remaining
/// undecided branches end in `otherwise`.
fn first_of(ctx: &Context, branches: Vec<(Cond, Lazy<'_>)>, otherwise: Ex) -> Ex {
    let mut open: Vec<(Ex, BoolEx)> = Vec::new();
    for (cond, value) in branches {
        match cond {
            Cond::Known(false) => {}
            Cond::Known(true) => {
                let v = value();
                if open.is_empty() {
                    return v;
                }
                open.push((v, ctx.bool_true()));
                return piecewise_of(&open);
            }
            Cond::Open(c) => {
                if open.iter().all(|(_, seen)| *seen != c) {
                    open.push((value(), c));
                }
            }
        }
    }
    if open.is_empty() {
        return otherwise;
    }
    open.push((otherwise, ctx.bool_true()));
    piecewise_of(&open)
}

fn piecewise_of(pairs: &[(Ex, BoolEx)]) -> Ex {
    let refs: Vec<(&Ex, &BoolEx)> = pairs.iter().map(|(v, c)| (v, c)).collect();
    Ex::piecewise(&refs)
}

/// `order > n` (`E|X|ⁿ` finite in a tail of that order; always, for a
/// tail with every moment).
fn order_exceeds(ctx: &Context, order: Option<&Ex>, n: u32) -> Cond {
    let Some(r) = order else {
        return Cond::Known(true);
    };
    let n_ex = ctx.int(i64::from(n));
    match sign_of(&(r - &n_ex)).to_ordering() {
        Some(Ordering::Greater) => Cond::Known(true),
        Some(_) => Cond::Known(false),
        None => Cond::Open(r.gt(&n_ex)),
    }
}

/// The degree of `g` as a polynomial in `x` (with `x`-free coefficients)
/// and its leading coefficient; `None` when `g` is not one.
fn polynomial_lead(g: &Ex, x: &Ex) -> Option<(u32, Ex)> {
    let poly = Poly::new(&g.expand(), &[x])?;
    let mut best: Option<(u32, Ex)> = None;
    for (exps, coeff) in poly.terms() {
        let n = *exps.first()?;
        if best.as_ref().is_none_or(|(d, _)| n > *d) {
            best = Some((n, coeff));
        }
    }
    best
}

/// Is `e` a known non-finite constant (`±∞`, `zoo`, NaN)?
fn is_non_finite(ctx: &Context, e: &Ex) -> bool {
    *e == ctx.infinity()
        || *e == ctx.neg_infinity()
        || *e == ctx.complex_infinity()
        || *e == ctx.nan()
}

/// A tail probability below this (`2⁻³²`) is far: see
/// [`Distribution::tail_of`].
const FAR_TAIL: f64 = 1.0 / 4_294_967_296.0;

/// Where a numeric point lies relative to a distribution's far tails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tail {
    Lower,
    Upper,
    Neither,
}

/// Relative half-width (`2⁻⁴⁴`) of the band around a quantile level
/// inside which an `f64` sum of masses does not decide on which side of
/// the level it lies: each mass carries a few ulps from its evaluation and
/// the compensated sum adds two more, so a sum outside the band is on the
/// side it shows with a margin of hundreds; inside, the exact sum decides.
/// (A band, not a tolerance: it never moves the answer.)
const TIE_BAND: f64 = 1.0 / 17_592_186_044_416.0;

/// Relative half-width (`2⁻³⁰`) of the band around a level within which a
/// lattice kernel's `f64` answer is decided again exactly
/// ([`Distribution::settle_kernel_tie`]): wider than [`TIE_BAND`], as the
/// kernel evaluates the distribution at the parameters rounded to doubles.
const KERNEL_TIE_BAND: f64 = 1.0 / 1_073_741_824.0;

/// A quantile level, named by the tail it bounds: `Lower(p)` asks for
/// the quantile at `p` ([`Distribution::quantile_f64`], the smallest atom
/// with `F(k) ≥ p`), `Upper(q)` for the upper-tail quantile at `q`
/// ([`Distribution::isf_f64`], the smallest atom with `S(k) ≤ q`).  The
/// search routes decide on the smaller tail ([`nearest`](Self::nearest),
/// as [`numdist`](super::numdist)'s lattice inversions do): `F(k) ≥ p`
/// and `S(k) ≤ 1 − p` are the same condition, but only the small tail has
/// digits left near its level.  `1 − v` is exact for `v ≥ ½` (Sterbenz),
/// so the swapped level is the exact complement of the double given.
#[derive(Clone, Copy, Debug)]
pub(super) enum Level {
    /// `F(k) ≥ p`.
    Lower(f64),
    /// `S(k) ≤ q`.
    Upper(f64),
}

impl Level {
    /// The same condition on the smaller tail: `Lower(p)` for `p ≤ ½`
    /// and `Upper(1 − p)` otherwise; `Upper(q)` for `q ≤ ½` and
    /// `Lower(1 − q)` otherwise.
    fn nearest(self) -> Self {
        match self {
            Level::Lower(p) if p > 0.5 => Level::Upper(1.0 - p),
            Level::Upper(q) if q > 0.5 => Level::Lower(1.0 - q),
            level => level,
        }
    }

    /// The level read from the other end of the line, for a decreasing
    /// map of a density: `P(−X ≤ x) = P(X ≥ −x)`, so the quantile at `p`
    /// of `−X` is minus the upper quantile at `p` of `X`.
    fn reflected(self) -> Self {
        match self {
            Level::Lower(p) => Level::Upper(p),
            Level::Upper(q) => Level::Lower(q),
        }
    }

    /// The lower-tail level `p` as the exact rational it names: the double
    /// `p` itself, or `1 − q` formed exactly (never the rounded double,
    /// which is `1` for `q ≤ 2⁻⁵⁴`).
    fn lower_ex(self, ctx: &Context) -> Result<Ex, SymplexError> {
        match self {
            Level::Lower(p) => ctx.from_f64(p),
            Level::Upper(q) => Ok(ctx.one() - ctx.from_f64(q)?),
        }
    }

    /// The lower-tail level as a (rounded) double, for starting estimates
    /// only.
    fn lower_f64(self) -> f64 {
        match self {
            Level::Lower(p) => p,
            Level::Upper(q) => 1.0 - q,
        }
    }

    /// `ppf(p)` for a lower level, `isf(q)` for an upper one.
    fn pick<R>(self, ppf: impl FnOnce(f64) -> R, isf: impl FnOnce(f64) -> R) -> R {
        match self {
            Level::Lower(p) => ppf(p),
            Level::Upper(q) => isf(q),
        }
    }

    /// Has the exact tail crossed the level?  The sign of
    /// `(tail − level)/level`, the level read as the exact binary number
    /// it is, evaluated in arbitrary precision; a tie (`F(k) = p`,
    /// `S(k) = q`) has crossed.  Relative to the level, so that the
    /// difference cannot underflow: next to a subnormal level `tail −
    /// level` is below the least double (`(2/3)¹⁸³⁶ − 2⁻¹⁰⁷⁴ = 3·10⁻³²⁶`
    /// read `0`, a tie, and put the geometric upper quantile at `5e-324`
    /// one atom low).
    fn crossed(self, tail: &Ex) -> Result<bool, SymplexError> {
        let (level, lower) = match self {
            Level::Lower(p) => (p, true),
            Level::Upper(q) => (q, false),
        };
        let at = tail.context().from_f64(level)?;
        let d = ((tail - &at) / &at).eval_f64()?;
        if d.is_nan() {
            return Err(SymplexError::computation_failed(
                "quantile_f64",
                "the distribution function is not a number",
            ));
        }
        Ok(if lower { d >= 0.0 } else { d <= 0.0 })
    }

    /// The same from an `f64` sum `t` of masses, when it lies outside
    /// [`TIE_BAND`] around the level; `None` inside it, for a `NaN`, or for
    /// a subnormal level (whose neighbourhood `f64` cannot resolve).
    fn crossed_f64(self, t: f64) -> Truth {
        let (level, lower) = match self {
            Level::Lower(p) => (p, true),
            Level::Upper(q) => (q, false),
        };
        if level.is_nan() || level < f64::MIN_POSITIVE || t.is_nan() {
            return Truth::Unknown;
        }
        if t > level * (1.0 + TIE_BAND) {
            Truth::from_bool(lower)
        } else if t < level * (1.0 - TIE_BAND) {
            Truth::from_bool(!lower)
        } else {
            Truth::Unknown
        }
    }
}

/// The most probes of the tail [`grow_bracket`] makes after its first one:
/// [`BRACKET_PLAIN_STEPS`] quadruplings of the step (a factor `2³²` in all,
/// from `2⁻²⁶` of the start to `2⁶` times it), then steps whose factor is
/// squared each time (`4, 16, 256, …, 2⁵¹²`), which carry any step past
/// the largest double within ten more.  A count of evaluations, never of
/// time: each probe is a certified evaluation of a distribution function.
const BRACKET_MAX_STEPS: usize = 28;

/// The quadruplings [`grow_bracket`] makes before it accelerates.  Up to
/// 0.60 it only quadrupled, at most 600 times: from a start without an
/// estimate (the middle of a hull, or 0) a level `10⁻³⁰⁰` of a heavy tail
/// lies 500 quadruplings away.
const BRACKET_PLAIN_STEPS: usize = 16;

/// The first step around the quantile of an order statistic's parent at the
/// transformed level, as a fraction of it: `4ε`, the relative tolerance of
/// the search.  That estimate comes from the parent's own quantile and is a
/// few units in the last place off (measured against mpmath, at worst
/// `8·10⁻¹⁴` at a level near `10⁻³⁰⁶`), so the second probe usually ends the
/// search, where one without an estimate made about forty.
const PARENT_FIRST_STEP: f64 = 4.0 * f64::EPSILON;

/// The most steps of Brent's method in a quantile search
/// ([`Distribution::continuous_quantile_f64`]), on a bracket that
/// [`narrow_bracket`] has brought within a factor 16: bisection alone
/// reaches the relative `4ε` asked for in 56 halvings of such a bracket,
/// and `brent_root` bisects when its remaining steps would only just
/// suffice for that, so the budget refuses no bracket.  Up to 0.60 the
/// budget was 1200 on the bracket as grown, and the width of
/// `[−1.2·10²⁹⁹, 0]` was halved a thousand times towards a root at `−1.17`
/// (the quartile of a Cauchy law truncated to `[−3.2·10²⁹⁹, 3.08]`).
const QUANTILE_ROOT_STEPS: usize = 128;

/// The most probes of [`narrow_bracket`]: the doubles lie at most `2⁶⁴`
/// floats apart, and each probe halves the floats between the ends until
/// at most `2⁵⁴` are left.
const NARROW_MAX_STEPS: usize = 12;

/// A bracket `g(a) ≤ 0 ≤ g(b)` of an increasing `g`, narrowed until its
/// ends lie within `2⁵⁴` floats of each other (the same sign and a factor
/// of at most 16 apart, or both next to 0) by probing the float halfway
/// between them *in the order of the floats* — a geometric mean of the
/// magnitudes rather than their mean, so that a bracket of 300 decades
/// takes ten probes, not a thousand halvings of its width.  A bracket that
/// is already that narrow is returned as it is.  At most
/// [`NARROW_MAX_STEPS`] probes.
fn narrow_bracket(
    g: &impl Fn(f64) -> f64,
    mut a: f64,
    mut b: f64,
) -> Result<(f64, f64), SymplexError> {
    use super::numdist::{float_key, key_float};
    const NARROW: i128 = 1 << 54;
    for _ in 0..NARROW_MAX_STEPS {
        let (ka, kb) = (float_key(a), float_key(b));
        if !(a.is_finite() && b.is_finite()) || kb - ka <= NARROW {
            break;
        }
        let m = key_float(ka + (kb - ka) / 2);
        let gm = g(m);
        if gm.is_nan() {
            return Err(SymplexError::computation_failed(
                "quantile_f64",
                format!("the distribution function is not a number at {m}"),
            ));
        }
        // An exact root becomes the lower end, which Brent's method returns.
        if gm <= 0.0 {
            a = m;
        } else {
            b = m;
        }
    }
    Ok((a, b))
}

/// A bracket `[a, b]` with `g(a) ≤ 0 ≤ g(b)` for an increasing `g` on the
/// hull `[lo, hi]` of a support (`g` is negative at `lo` and positive at
/// `hi`), grown geometrically outward from the point `s` inside the
/// hull — a first step of `first·|s|` (`first` from 0), quadrupling
/// `plain` times and then growing by a factor squared at each step.  A
/// step past an end of the hull probes that end, on an unbounded side the
/// largest double.  At most `most` probes after the first.
///
/// Around an estimate: `first = 2⁻²⁶` (or [`PARENT_FIRST_STEP`]),
/// [`BRACKET_PLAIN_STEPS`] and [`BRACKET_MAX_STEPS`].  Near the start of a search without one:
/// [`NEAR_FIRST_STEP`], [`NEAR_PLAIN_STEPS`], [`NEAR_MAX_STEPS`].
fn grow_bracket(
    g: &impl Fn(f64) -> f64,
    s: f64,
    lo: f64,
    hi: f64,
    first: f64,
    plain: usize,
    most: usize,
) -> Result<(f64, f64), SymplexError> {
    let fail = |why: String| SymplexError::computation_failed("quantile_f64", why);
    let gs = g(s);
    if gs.is_nan() {
        return Err(fail(format!(
            "the distribution function is not a number at {s}"
        )));
    }
    // Float evidence: an f64 root-bracketing search (a root hit exactly, the first
    // step's size from an f64 start of exactly 0).
    if gs == 0.0 {
        return Ok((s, s));
    }
    let up = gs < 0.0;
    let mut near = s;
    // At least the spacing of the subnormals, so that the steps grow.
    let mut d = (if s == 0.0 { 1.0 } else { s.abs() } * first).max(f64::from_bits(1));
    let mut factor = 4.0_f64;
    for step in 0..most {
        // The hull's end, or the largest double on an unbounded side.
        let far = if up {
            (s + d).min(hi).min(f64::MAX)
        } else {
            (s - d).max(lo).max(-f64::MAX)
        };
        let gf = g(far);
        if gf.is_nan() {
            return Err(fail(format!(
                "the distribution function is not a number at {far}"
            )));
        }
        if (gf >= 0.0) == up {
            return Ok(if up { (near, far) } else { (far, near) });
        }
        // Not crossed at the last double of an unbounded side: the
        // quantile is not a double.
        if far.abs() == f64::MAX {
            break;
        }
        near = far;
        d *= factor;
        if step + 1 >= plain {
            factor *= factor;
        }
    }
    Err(fail(format!(
        "no bracket found for the level starting from {s}"
    )))
}

/// The bracket of a search without a starting estimate: the hull `[lo,
/// hi]` itself, an unbounded side cut at the largest double and probed
/// there (a level not crossed at the largest double has no quantile among
/// the doubles).  [`narrow_bracket`] then reaches the root's binade in at
/// most twelve probes wherever it lies.  Up to 0.60 the bracket was grown
/// from the middle of a finite hull, from a unit inside a half-finite one
/// or from 0, by quadrupling a step of `2⁻²⁶`: 13 probes to reach a root of
/// size 1 from 0, 500 to reach one at `10²⁹⁹`.
fn hull_bracket(g: &impl Fn(f64) -> f64, lo: f64, hi: f64) -> Result<(f64, f64), SymplexError> {
    let fail = |why: String| SymplexError::computation_failed("quantile_f64", why);
    let (a, b) = (lo.max(-f64::MAX), hi.min(f64::MAX));
    for (end, cut, below) in [(a, lo, true), (b, hi, false)] {
        if cut.is_finite() {
            continue;
        }
        let ge = g(end);
        if ge.is_nan() {
            return Err(fail(format!(
                "the distribution function is not a number at {end}"
            )));
        }
        // The level is already crossed at the least double, or not yet at
        // the largest.
        let wrong_side = if below { ge > 0.0 } else { ge < 0.0 };
        if wrong_side {
            return Err(fail(format!(
                "no bracket found for the level: it is not crossed at {end}"
            )));
        }
    }
    Ok((a, b))
}

/// The first step of the probes near the start of a search without an
/// estimate ([`hull_start`]), as a fraction of the start: with
/// [`NEAR_PLAIN_STEPS`] quadrupling and [`NEAR_MAX_STEPS`] probes the
/// steps are `¼, 1, 16, 2¹², 2²⁸, 2⁶⁰, 2¹²⁴, 2²⁵², 2⁵⁰⁸, 2¹⁰²⁰` times the
/// start: a root at any distance is passed, the nearer the sooner.
///
/// The search over the hull ([`hull_bracket`], [`narrow_bracket`]) asks for
/// the sign of the miss at the largest double, next to a finite end and at
/// the floats halfway to them, where a certified evaluation of a tail that
/// is `10⁻⁴⁶⁰⁰`, or `1 −` such a number, costs a thousand times one near
/// the root (the first of five `χ²(60)` at the level `10⁻³⁰⁰`: 1.05 s at
/// the largest double, 0.4 ms at 1.5).  With a probe of each sign near the
/// start those signs are known without an evaluation, because the miss
/// increases with the point.  (Steps that stop at `2²²` starts left the
/// probe at the largest double to every root further away: the cube of a
/// `χ²(100000)` variable, whose quantiles are near `10¹⁵`, 0.35 s in 0.60
/// and 1 s with it.)
const NEAR_FIRST_STEP: f64 = 0.25;

/// The quadruplings of the probes near the start before they accelerate.
const NEAR_PLAIN_STEPS: usize = 1;

/// The most probes near the start after the first one.
const NEAR_MAX_STEPS: usize = 10;

/// Where a search without a starting estimate looks first (where 0.60
/// started it): the middle of a finite hull, a unit (or `|end|`) inside a
/// half-finite one, 0 on the whole line.  `None` when that is not a double
/// inside the hull.
fn hull_start(lo: f64, hi: f64) -> Option<f64> {
    let s = match (lo.is_finite(), hi.is_finite()) {
        (true, true) => lo + 0.5 * (hi - lo),
        (true, false) => lo + 1.0_f64.max(lo.abs()),
        (false, true) => hi - 1.0_f64.max(hi.abs()),
        (false, false) => 0.0,
    };
    (s.is_finite() && s > lo && s < hi).then_some(s)
}

/// A running sum with Neumaier's compensation (the improved Kahan–Babuška
/// algorithm, Neumaier 1974): its rounding error stays within a couple of
/// ulps however many terms are added.
#[derive(Default)]
struct CompensatedSum {
    sum: f64,
    carry: f64,
}

impl CompensatedSum {
    fn add(&mut self, x: f64) {
        let t = self.sum + x;
        self.carry += if self.sum.abs() >= x.abs() {
            (self.sum - t) + x
        } else {
            (x - t) + self.sum
        };
        self.sum = t;
    }

    fn value(&self) -> f64 {
        self.sum + self.carry
    }
}

/// The sign of `e`: the symbolic tests first, then, for a constant they
/// cannot decide (`3 − √2 − 10⁻¹⁰⁰`, `10¹⁰⁰ − √2`), the sign of its value —
/// which `evalf` gets right whenever the value is not `0` (the certified
/// sign of its real part, `evalf::const_value`, which does not underflow as
/// an `f64` would).
/// A single atom when decided; [`SignSet::UNKNOWN`] (nothing known, not
/// even realness) for a symbolic `e` of unknown sign, a non-real or
/// unevaluable constant, or a constant that evaluates to `0` without being
/// known to be `0`.  Up to 0.57 the sign was read from the first character
/// of the 5-digit printout, which shows the imaginary unit as `i`, not the
/// `I` it was searched for: a non-real constant read as the sign of its
/// real part (`2 + i` positive), or positive when purely imaginary (`2i`).
pub(crate) fn sign_of(e: &Ex) -> SignSet {
    if Truth::from(e.is_zero()).is_true() {
        return SignSet::ZERO;
    }
    if Truth::from(e.is_positive()).is_true() {
        return SignSet::POSITIVE;
    }
    if Truth::from(e.is_negative()).is_true() {
        return SignSet::NEGATIVE;
    }
    if !e.free_symbols().is_empty() {
        return SignSet::UNKNOWN;
    }
    let ev = e.eval();
    let guard = ev.inner.read();
    let Ok(value) = crate::transforms::evalf::const_value(&guard.arena, ev.raw_id(), 5) else {
        return SignSet::UNKNOWN;
    };
    if value.im_sign().is_nonzero().is_true() {
        return SignSet::UNKNOWN;
    }
    let re = value.re_sign();
    if re == SignSet::POSITIVE || re == SignSet::NEGATIVE {
        re
    } else {
        SignSet::UNKNOWN
    }
}

/// Does the interval contain the real number `t`?  Decided by
/// [`sign_of`] against each finite end; `None` when a comparison is not
/// (a symbolic `t` or end).
pub(crate) fn interval_contains(iv: &Interval<Ex>, t: &Ex) -> Truth {
    let side = |infinite: bool, diff: Ex, open: bool| -> Truth {
        if infinite {
            return Truth::True;
        }
        match sign_of(&diff).to_ordering() {
            Some(Ordering::Greater) => Truth::True,
            Some(Ordering::Equal) => Truth::from_bool(!open),
            Some(Ordering::Less) => Truth::False,
            None => Truth::Unknown,
        }
    };
    let lower = side(is_neg_inf(&iv.lower), t - &iv.lower, iv.kind.lower_open());
    let upper = side(is_pos_inf(&iv.upper), &iv.upper - t, iv.kind.upper_open());
    lower.and(upper)
}

/// `t ∈ iv` as a condition (`lo < t ∧ t < hi`, `≤` at a closed end, an
/// infinite end dropped).
pub(crate) fn interval_condition(
    iv: &Interval<Ex>,
    t: &Ex,
    ctx: &Context,
) -> crate::api::expr::BoolEx {
    if iv.kind == crate::base::interval::IntervalKind::Closed && iv.lower == iv.upper {
        return t.eq_expr(&iv.lower);
    }
    let lower = (!is_neg_inf(&iv.lower)).then(|| {
        if iv.kind.lower_open() {
            t.gt(&iv.lower)
        } else {
            t.ge(&iv.lower)
        }
    });
    let upper = (!is_pos_inf(&iv.upper)).then(|| {
        if iv.kind.upper_open() {
            t.lt(&iv.upper)
        } else {
            t.le(&iv.upper)
        }
    });
    match (lower, upper) {
        (Some(l), Some(u)) => l.and(&u),
        (Some(c), None) | (None, Some(c)) => c,
        (None, None) => ctx.bool_true(),
    }
}

/// The integers that `f64` holds exactly end here, `2⁵³`: beyond it the
/// lattice of a discrete law is read on the doubles.
const EXACT_F64_INTEGERS: f64 = 9_007_199_254_740_992.0;

/// The bound on the steps of one phase of a lattice search (the doubling,
/// the bisection).  Each doubling step doubles the stride and each
/// bisection step halves the bracket, between the least spacing of the
/// lattice (1) and the largest double (`2¹⁰²⁴`), or over the doubles of one
/// bracket (at most `2⁶⁴`): 1,024 steps at most, and twice that is allowed.
/// A search that reaches the bound refuses.
const LATTICE_SEARCH_STEPS: usize = 2048;

/// The lattice points `first..=last` between which a quantile is sought.
#[derive(Clone, Copy, Debug)]
struct LatticeBracket {
    /// The least candidate.
    first: f64,
    /// The greatest candidate.
    last: f64,
}

/// The distance from the lattice point `k` to the next one that `f64`
/// holds: 1 below `2⁵³`, the gap to the next double from there on.
fn lattice_spacing(k: f64) -> f64 {
    let a = k.abs();
    if a < EXACT_F64_INTEGERS {
        return 1.0;
    }
    let gap = f64::from_bits(a.to_bits().saturating_add(1)) - a;
    if gap.is_finite() && gap >= 1.0 {
        gap
    } else {
        1.0
    }
}

/// The smallest lattice point `k ∈ [kmin, kmax]` at which the monotone
/// predicate `done` holds (`false` below a threshold, `true` from it on),
/// from a guess `k0`: strides doubling away from the guess until the
/// threshold is bracketed, then bisection.  `done` returns `None` when the
/// distribution function is not a number.  As
/// [`numdist::discrete_search`](super::numdist::discrete_search), which
/// this replaces for the exact search, except that the first stride is the
/// spacing of the lattice at the guess ([`lattice_spacing`]) and not 1:
/// beyond `2⁵³` a stride of 1 does not move the point, and up to 0.60.1
/// the search probed the same double once per doubling until the stride
/// reached the spacing (by the arithmetic, not counted: the doubles next
/// to `k₀ ≈ 2·10¹⁸⁵`, the mean of `NegativeBinomial(21590,
/// 1/(1.25·10¹⁸¹))`, are `2⁵⁶²` apart, some 560 doublings of a stride of
/// 1).  Below `2⁵³` the probes are
/// the same.  The bisection ends when the midpoint no longer separates the
/// bracket (adjacent integers, or adjacent doubles beyond `2⁵³`): the upper
/// end is the smallest representable point at which `done` holds.  Each
/// phase is bounded by [`LATTICE_SEARCH_STEPS`]; at the bound the search
/// refuses.
fn lattice_bisect(
    done: impl Fn(f64) -> Option<bool>,
    k0: f64,
    kmin: f64,
    kmax: f64,
) -> Result<f64, SymplexError> {
    let nan = || {
        SymplexError::computation_failed(
            "quantile_f64",
            "the distribution function is not a number",
        )
    };
    let unbounded = || {
        SymplexError::computation_failed(
            "quantile_f64",
            "the lattice search did not end within its step bound",
        )
    };
    let k0 = k0.round().clamp(kmin, kmax);
    let d0 = done(k0).ok_or_else(nan)?;
    let mut step = lattice_spacing(k0);
    let mut lo;
    let mut hi;
    let mut bracketed = false;
    if d0 {
        hi = k0;
        lo = k0 - step;
        for _ in 0..LATTICE_SEARCH_STEPS {
            if lo < kmin {
                lo = kmin - 1.0;
                bracketed = true;
                break;
            }
            if !done(lo).ok_or_else(nan)? {
                bracketed = true;
                break;
            }
            hi = lo;
            lo -= step;
            step *= 2.0;
        }
    } else {
        lo = k0;
        hi = k0 + step;
        for _ in 0..LATTICE_SEARCH_STEPS {
            if hi >= kmax {
                hi = kmax;
                bracketed = true;
                break;
            }
            if done(hi).ok_or_else(nan)? {
                bracketed = true;
                break;
            }
            lo = hi;
            hi += step;
            step *= 2.0;
        }
    }
    if !bracketed {
        return Err(unbounded());
    }
    // !done(lo) and done(hi) (or lo is below the support).
    for _ in 0..LATTICE_SEARCH_STEPS {
        let mid = (0.5 * (lo + hi)).floor();
        if hi - lo <= 1.0 || mid <= lo || mid >= hi {
            return Ok(hi);
        }
        if done(mid).ok_or_else(nan)? {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Err(unbounded())
}

/// The masses of a lattice law as a recurrence: `f(k + 1)/f(k)` in `f64`,
/// with the mode and the standard deviation, for a guess of a quantile
/// that forms no mass itself ([`anchored_walk`]).  Binomial coefficients
/// of a large law overflow `f64` (`C(90000, 78750)` is `∞`); their ratios
/// do not.
#[derive(Clone, Copy, Debug)]
enum MassRatio {
    /// `C(m, k) C(N − m, n − k)/C(N, n)`:
    /// `f(k + 1)/f(k) = (m − k)(n − k)/((k + 1)(N − m − n + k + 1))`.
    Hypergeometric {
        /// The population `N`.
        population: f64,
        /// The successes `m` in it.
        successes: f64,
        /// The draws `n`.
        draws: f64,
    },
    /// `C(k + r − 1, k) pʳ (1 − p)ᵏ`: `f(k + 1)/f(k) = (k + r)(1 − p)/(k + 1)`.
    NegativeBinomial {
        /// The successes `r`.
        r: f64,
        /// The success probability `p`.
        p: f64,
        /// `1 − p`, from the exact parameter.
        fail: f64,
    },
    /// `e^{−λ} λᵏ/k!`: `f(k + 1)/f(k) = λ/(k + 1)`.
    Poisson {
        /// The rate `λ`.
        rate: f64,
    },
}

impl MassRatio {
    /// `f(k + 1)/f(k)`.
    fn up(self, k: f64) -> f64 {
        match self {
            MassRatio::Hypergeometric {
                population,
                successes,
                draws,
            } => {
                (successes - k) * (draws - k)
                    / ((k + 1.0) * (population - successes - draws + k + 1.0))
            }
            MassRatio::NegativeBinomial { r, fail, .. } => (k + r) / (k + 1.0) * fail,
            MassRatio::Poisson { rate } => rate / (k + 1.0),
        }
    }

    /// A mode (an anchor for the walk: any point near the largest mass).
    fn mode(self) -> f64 {
        match self {
            MassRatio::Hypergeometric {
                population,
                successes,
                draws,
            } => ((draws + 1.0) * (successes + 1.0) / (population + 2.0)).floor(),
            MassRatio::NegativeBinomial { r, p, fail } => {
                if r > 1.0 {
                    ((r - 1.0) * fail / p).floor()
                } else {
                    0.0
                }
            }
            MassRatio::Poisson { rate } => rate.floor(),
        }
    }

    /// The standard deviation.
    fn sd(self) -> f64 {
        match self {
            MassRatio::Hypergeometric {
                population,
                successes,
                draws,
            } => {
                let f = successes / population;
                (draws * f * (1.0 - f) * (population - draws) / (population - 1.0).max(1.0)).sqrt()
            }
            MassRatio::NegativeBinomial { r, p, fail } => (r * fail).sqrt() / p,
            MassRatio::Poisson { rate } => rate.sqrt(),
        }
    }
}

/// The ratios one [`anchored_walk`] may take: 2,000,000, a logarithm and an
/// exponential each — some tens of milliseconds, a tenth of the 0.3 s a
/// call may take.  A walk that reaches the bound gives no guess.
const ANCHORED_WALK_STEPS: usize = 2_000_000;

/// The atoms that 40 standard deviations may span for an [`anchored_walk`]
/// to be started: a quarter of [`ANCHORED_WALK_STEPS`], the walk passing
/// over a tail up to three times (the total, out, and back).
const ANCHORED_WALK_SPAN: f64 = 500_000.0;

/// `e⁻⁴⁵ < 2⁻⁶⁴`: a mass that far below a sum does not change its double.
const NEGLIGIBLE: f64 = 45.0;

/// A guess of the smallest point of the lattice `lo..=hi` whose tail has
/// crossed `level` (a level on the smaller tail), from the recurrence of
/// the masses alone: the logarithms of the masses relative to the one at
/// an anchor (the mode, moved into the lattice), summed away from the
/// anchor to the total, then the tail that `level` names summed towards
/// the anchor from where the masses are negligible against the level
/// (`e⁻⁴⁵` of it).  Nothing overflows and a mass of `10⁻³⁰⁰` of the total
/// is as good as any other.  `f64` and unproved, so only a guess: the
/// caller's search decides.
///
/// `None` when a ratio is not a positive number, or beyond the bound: the
/// walk takes [`ANCHORED_WALK_STEPS`] ratios at most and is not started
/// when 40 standard deviations (a level of `10⁻³⁰⁰` lies 37 from the mean
/// of a normal law) are more than [`ANCHORED_WALK_SPAN`] atoms.
fn anchored_walk(level: Level, ratio: MassRatio, lo: f64, hi: f64) -> Option<f64> {
    let anchor = ratio.mode().clamp(lo, hi);
    let sd = ratio.sd();
    if !(anchor.is_finite() && sd.is_finite() && 40.0 * sd <= ANCHORED_WALK_SPAN) {
        return None;
    }
    let left = std::cell::Cell::new(ANCHORED_WALK_STEPS);
    // ln(f(k + 1)/f(k)).
    let ln_up = |k: f64| -> Option<f64> {
        left.set(left.get().checked_sub(1)?);
        let r = ratio.up(k);
        (r.is_finite() && r > 0.0).then(|| r.ln())
    };
    let mut total = 1.0_f64;
    let (mut k, mut l) = (anchor, 0.0_f64);
    while k < hi {
        l += ln_up(k)?;
        k += 1.0;
        total += l.exp();
        if l < total.ln() - NEGLIGIBLE {
            break;
        }
    }
    (k, l) = (anchor, 0.0);
    while k > lo {
        l -= ln_up(k - 1.0)?;
        k -= 1.0;
        total += l.exp();
        if l < total.ln() - NEGLIGIBLE {
            break;
        }
    }
    let (Level::Lower(at) | Level::Upper(at)) = level;
    let ln_target = at.ln() + total.ln();
    (k, l) = (anchor, 0.0);
    let mut acc = 0.0_f64;
    match level {
        Level::Lower(_) => {
            while k > lo && l > ln_target - NEGLIGIBLE {
                l -= ln_up(k - 1.0)?;
                k -= 1.0;
            }
            // F(k) in units of the level.
            loop {
                acc += (l - ln_target).exp();
                if acc >= 1.0 || k >= hi {
                    return Some(k);
                }
                l += ln_up(k)?;
                k += 1.0;
            }
        }
        Level::Upper(_) => {
            while k < hi && l > ln_target - NEGLIGIBLE {
                l += ln_up(k)?;
                k += 1.0;
            }
            // S(k − 1) = S(k) + f(k) in units of the level.
            loop {
                acc += (l - ln_target).exp();
                if acc > 1.0 || k <= lo {
                    return Some(k);
                }
                l -= ln_up(k - 1.0)?;
                k -= 1.0;
            }
        }
    }
}

/// An end of a support piece as an `f64` (`±∞` for the infinities).
fn lattice_end(e: &Ex) -> Result<f64, SymplexError> {
    if is_neg_inf(e) {
        Ok(f64::NEG_INFINITY)
    } else if is_pos_inf(e) {
        Ok(f64::INFINITY)
    } else {
        crate::base::budget::deciding(|| e.eval_f64())
    }
}

/// A probability distribution family: its support and density, plus
/// whatever closed forms it has (each defaults to "none", which makes the
/// generic machinery in [`Distribution`] integrate or sum instead).
///
/// Implement this to add a family; wrap the value in
/// [`Distribution::from_family`].  Every closed form here is *on the
/// support*: `cdf(x)` is `P(X ≤ x)` for `x` inside the support only, and
/// [`Distribution::cdf`] clamps it to `0`/`1` outside.
///
/// The `Any` supertrait lets [`Distribution::downcast_ref`] recover the
/// concrete family (the closure results in `sum_distribution` need to know
/// they have two normals).
pub trait Family: Any + Send + Sync + fmt::Debug {
    /// The family's name (`"Normal"`, `"Binomial"`, …).
    fn name(&self) -> &str;

    /// The context the parameters live in (a cheap handle clone).
    fn context(&self) -> Context;

    /// Where the mass is.
    fn support(&self) -> Support;

    /// The density (continuous) or probability mass function (discrete) as
    /// an expression in `x`, valid on the support.
    fn density(&self, x: &Ex) -> Ex;

    /// The parameters, named, in the family's documented order.
    fn parameters(&self) -> Vec<(&'static str, Ex)>;

    /// Structural equality with another family (see [`same_family`]).
    fn eq_family(&self, other: &dyn Family) -> bool;

    /// Closed-form mean.
    fn mean(&self) -> Option<Ex> {
        None
    }

    /// Closed-form variance.
    fn variance(&self) -> Option<Ex> {
        None
    }

    /// Closed-form raw moment `E[Xⁿ]`, `n ≥ 1`.
    fn raw_moment(&self, _n: u32) -> Option<Ex> {
        None
    }

    /// The orders of the family's heavy tails, beyond which its moments
    /// do not exist: `ν` on both sides for a Student t, `1` on both sides
    /// for a Cauchy, `α` on the right for a Pareto, `d₂/2` on the right
    /// for an F.  The closed forms [`mean`](Family::mean),
    /// [`variance`](Family::variance) and [`raw_moment`](Family::raw_moment)
    /// of such a family are the formulas valid below the orders (`None`
    /// for numeric parameters beyond them); [`Distribution`]'s moments
    /// apply the orders.  `None` (the default): every moment exists.
    fn tail_orders(&self) -> Option<TailOrders> {
        None
    }

    /// Closed-form `P(X ≤ x)` for `x` in the support, in its classic form
    /// (`½ + ½ erf(z/√2)` for a normal): the form of a symbolic CDF and of
    /// the mass of an interval around the median.
    fn cdf(&self, _x: &Ex) -> Option<Ex> {
        None
    }

    /// `P(X ≤ x)` again, written so that it keeps its relative accuracy
    /// where it is small: `½ erfc(−z/√2)` for a normal, whose classic
    /// `½ + ½ erf(z/√2)` is the difference of two numbers within `10⁻³⁰⁰`
    /// of each other in a far tail and evaluates to `0`.  The expression
    /// must equal [`cdf`](Family::cdf) everywhere; the generic machinery
    /// uses it for a numeric `x` below the median.  `None` (the default):
    /// the classic form is already accurate in the lower tail.
    fn cdf_lower(&self, _x: &Ex) -> Option<Ex> {
        None
    }

    /// Closed-form survival function `P(X > x)` for `x` in the support,
    /// written so that it keeps its relative accuracy where it is small —
    /// `½ erfc(z/√2)`, `Γ(k, x)/Γ(k)`, `I_{1−x}(β, α)` — rather than as
    /// `1 − cdf`, which evaluates to `0` in a far tail.  On the lattice
    /// `P(X > x) = P(X > ⌊x⌋)`.  The generic machinery uses it for a
    /// numeric `x` above the median (and whenever there is no
    /// [`cdf`](Family::cdf)); `None` (the default) makes it use `1 − cdf`.
    fn sf(&self, _x: &Ex) -> Option<Ex> {
        None
    }

    /// Closed-form moment generating function `E[e^{tX}]`: the analytic
    /// expression, equal to the expectation for real `t` in
    /// [`mgf_domain`](Family::mgf_domain) (and, continued to the strip of
    /// complex `t` whose real part lies there, the characteristic function
    /// at `t = is`).  Outside the domain the expectation is `+∞` whatever
    /// the expression continues to: [`Distribution::mgf`] applies the
    /// domain.
    fn mgf(&self, _t: &Ex) -> Option<Ex> {
        None
    }

    /// The real `t` at which `E[e^{tX}]` is finite, with its ends'
    /// openness: `(−∞, λ)` for an exponential, `(−∞, 0]` for a log-normal
    /// (a right tail heavier than every exponential), `[0, 0]` for a
    /// Cauchy.  [`Distribution::mgf`] answers `+∞` outside it, where the
    /// closed form continues to a finite number (`λ/(λ − t)` is `−1` at
    /// `t = 2λ`) and the integral of a heavy tail evaluates by quadrature
    /// to a finite one.  `None` (the default): finite for every real `t`,
    /// or not known.
    fn mgf_domain(&self) -> Option<Interval<Ex>> {
        None
    }

    /// Closed-form characteristic function `E[e^{itX}]` for real `t`,
    /// for a family whose [`mgf`](Family::mgf) has no closed form to
    /// continue to the imaginary axis (`e^{ix₀t − γ|t|}` for a Cauchy).
    /// `None` (the default): [`Distribution::characteristic_function`]
    /// takes `mgf(it)` when there is a closed mgf, else the expectation.
    fn characteristic_function(&self, _t: &Ex) -> Option<Ex> {
        None
    }

    /// Closed-form quantile function (inverse CDF) at `p ∈ (0, 1)`.
    fn quantile(&self, _p: &Ex) -> Option<Ex> {
        None
    }

    /// Closed-form entropy (differential for a continuous family, Shannon
    /// for a discrete one), in nats.
    fn entropy(&self) -> Option<Ex> {
        None
    }

    /// `P(X ∈ region)` when the family can answer more directly than by
    /// integrating its density over `support ∩ region` (a mixture sums its
    /// components).  `None` leaves it to the generic route.
    fn probability_of(&self, _region: &Support) -> Option<Result<Ex, SymplexError>> {
        None
    }

    /// `E[g(X)·1_{X ∈ region}]` for `g` in the symbol `x`, when the family
    /// can answer directly.  `None` leaves it to the generic route.
    fn expectation_over(
        &self,
        _g: &Ex,
        _x: &Ex,
        _region: &Support,
    ) -> Option<Result<Ex, SymplexError>> {
        None
    }

    /// A sampler, when the family has a route of its own (a wrapper
    /// transforms its inner family's samples; `Gamma` and the families
    /// built on it, `Poisson`, `Geometric` and `NegativeBinomial` run exact
    /// algorithms of their own).  `None` leaves it to the generic route:
    /// inverse transform through the quantile, or cumulative sums of the
    /// mass function.  Convert the parameters once here (`eval_f64`) and
    /// return `Some(Err(_))` when one is symbolic, so the closure itself
    /// cannot fail.
    fn sampler(&self) -> Option<Result<Sampler, SymplexError>> {
        None
    }

    /// `Name(p₁, p₂, …)`.
    fn fmt_display(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}(", self.name())?;
        for (i, (_, p)) in self.parameters().iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{p}")?;
        }
        f.write_str(")")
    }
}

/// The equality every family's [`Family::eq_family`] delegates to: the
/// other family is the same concrete type and compares equal.
///
/// It cannot be the trait's default: a provided `eq_family` would need
/// `Self: PartialEq`, which is only expressible with `where Self: Sized`,
/// and that takes the method out of the vtable that `Distribution`'s
/// `PartialEq` dispatches through.  The crate-private `family_boilerplate!`
/// macro writes the delegation instead.
pub fn same_family<T: Family + PartialEq>(a: &T, other: &dyn Family) -> bool {
    (other as &dyn Any)
        .downcast_ref::<T>()
        .is_some_and(|b| a == b)
}

/// The items of an [`impl Family`](Family) that every family writes the
/// same way.  The three-argument form is for a struct whose parameters are
/// `Ex` fields: `name`, `context` (the first field's), `parameters` (the
/// fields, in order, named as written) and `eq_family` (through
/// [`same_family`]).  The two-argument form emits `name` and `eq_family`
/// only, for a family whose context and parameters are not plain fields
/// (a table, a wrapper around another distribution).  The type is named
/// first in both forms, as the call site reads.
///
/// ```ignore
/// impl Family for Normal {
///     family_boilerplate!(Normal, "Normal", [mean, std]);
///     // support, density, closed forms…
/// }
/// impl Family for Truncated {
///     family_boilerplate!(Truncated, "Truncated");
///     fn context(&self) -> Context { self.inner.context() }
///     // …
/// }
/// ```
macro_rules! family_boilerplate {
    ($ty:ident, $name:literal, [$first:ident $(, $field:ident)*]) => {
        fn name(&self) -> &str {
            $name
        }
        fn context(&self) -> $crate::api::context::Context {
            self.$first.context()
        }
        fn parameters(&self) -> Vec<(&'static str, $crate::api::expr::Ex)> {
            vec![(stringify!($first), self.$first.clone()) $(, (stringify!($field), self.$field.clone()))*]
        }
        fn eq_family(&self, other: &dyn $crate::stats::Family) -> bool {
            $crate::stats::same_family(self, other)
        }
    };
    ($ty:ident, $name:literal) => {
        fn name(&self) -> &str {
            $name
        }
        fn eq_family(&self, other: &dyn $crate::stats::Family) -> bool {
            $crate::stats::same_family(self, other)
        }
    };
}
pub(crate) use family_boilerplate;

/// A probability distribution: a shared handle to a [`Family`] with the
/// generic exact machinery on top.  Construct with the associated
/// functions (`Distribution::normal(…)`, `binomial(…)`, …, each with a
/// `try_` twin validating numeric parameters), with the wrapper
/// constructors ([`truncated`](Self::truncated), [`affine`](Self::affine),
/// [`transformed`](Self::transformed), [`mixture`](Self::mixture)), or from
/// your own family with [`from_family`](Self::from_family).
///
/// # Parameters that are those of no law
///
/// There is no normal law with a negative standard deviation.  The `try_`
/// constructors return an error where that is proved of the parameters (a
/// number, or a symbol whose assumptions exclude every admissible value).
/// The plain constructors return a distribution all the same, and nothing
/// computed from it is a number: a function that returns an expression
/// gives `nan` ([`quantile`](Self::quantile) `Some(nan)`), one that returns
/// a `Result` the error of the `try_` constructor.  Up to 0.63 the closed
/// forms were evaluated at such parameters (a negative density of total
/// mass −1).  Parameters that are not proved impossible (a plain symbol)
/// are taken as admissible; those of your own family are not checked.
///
/// ```
/// use symplex::prelude::*;
/// use symplex::stats::Distribution;
///
/// let ctx = Context::new();
/// let d = Distribution::normal(ctx.int(0), ctx.int(-1));
/// assert_eq!(d.density(&ctx.int(1)), ctx.nan());
/// assert_eq!(d.mean(), ctx.nan());
/// assert!(d.quantile_f64(0.5).is_err());
/// assert!(d.affine(ctx.int(2), ctx.int(0)).is_err());
/// ```
#[derive(Clone)]
pub struct Distribution(Arc<Law<dyn Family>>);

/// A family with the verdict on its parameters.
struct Law<F: ?Sized> {
    /// Why the parameters are those of no law, if that is proved
    /// ([`check_parameters`]): asked once, at the first question put to the
    /// law.
    refusal: OnceLock<Option<SymplexError>>,
    family: F,
}

impl Deref for Law<dyn Family> {
    type Target = dyn Family;

    fn deref(&self) -> &Self::Target {
        &self.family
    }
}

/// The verdict on the parameters of a family: the predicate of the family
/// itself (`check`), which its `try_` constructor returns too.  A family of
/// the user's is taken at its word.
fn check_parameters(family: &dyn Family) -> Result<(), SymplexError> {
    use super::{continuous as c, discrete as d, order::OrderStatistic, wrappers as w};
    let any = family as &dyn Any;
    macro_rules! ask {
        ($($ty:ty),* $(,)?) => {
            $(if let Some(f) = any.downcast_ref::<$ty>() {
                return f.check();
            })*
        };
    }
    ask!(
        c::Normal,
        c::Uniform,
        c::Exponential,
        c::Gamma,
        c::ChiSquared,
        c::Beta,
        c::Cauchy,
        c::Laplace,
        c::Logistic,
        c::LogNormal,
        c::StudentT,
        c::FDistribution,
        c::Weibull,
        c::Pareto,
        c::Triangular,
        d::Finite,
        d::Bernoulli,
        d::Binomial,
        d::Poisson,
        d::Geometric,
        d::NegativeBinomial,
        d::Hypergeometric,
        d::DiscreteUniform,
        w::Truncated,
        w::Affine,
        w::Transformed,
        w::Mixture,
        OrderStatistic,
    );
    Ok(())
}

impl PartialEq for Distribution {
    fn eq(&self, other: &Self) -> bool {
        self.0.eq_family(other.family())
    }
}

impl fmt::Debug for Distribution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.family(), f)
    }
}

impl fmt::Display for Distribution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt_display(f)
    }
}

/// A symbol named `_{prefix}` (or `_{prefix}1`, `_{prefix}2`, …) that
/// occurs in none of `avoid`, for use as a bound variable.
pub(crate) fn fresh_symbol(ctx: &Context, prefix: &str, avoid: &[&Ex]) -> Ex {
    let mut n = 0u32;
    loop {
        let name = if n == 0 {
            format!("_{prefix}")
        } else {
            format!("_{prefix}{n}")
        };
        let s = ctx.symbol(&name);
        if !avoid.iter().any(|e| e.contains(&s)) {
            return s;
        }
        n += 1;
    }
}

/// The `n`-th of the names `_{prefix}`, `_{prefix}1`, `_{prefix}2`, ….
pub(crate) fn numbered(prefix: &str, n: u32) -> String {
    if n == 0 {
        format!("_{prefix}")
    } else {
        format!("_{prefix}{n}")
    }
}

/// A summation index (`_k`, `_k1`, …; a non-negative integer and nothing
/// else) that occurs in none of `avoid`.
pub(crate) fn fresh_index(ctx: &Context, avoid: &[&Ex]) -> Ex {
    use crate::base::assumptions::Assumption;
    ctx.stand_in(
        |n| numbered("k", n),
        &[Assumption::Integer, Assumption::NonNegative],
        avoid,
    )
}

fn not_implemented(msg: impl Into<String>) -> SymplexError {
    SymplexError::unsupported(msg)
}

impl Distribution {
    /// A distribution from any [`Family`].
    pub fn from_family(family: impl Family) -> Self {
        Distribution(Arc::new(Law {
            refusal: OnceLock::new(),
            family,
        }))
    }

    /// A distribution whose parameters need no question: the library
    /// formed them from those of a law.
    pub(super) fn from_law(family: impl Family) -> Self {
        Distribution(Arc::new(Law {
            refusal: OnceLock::from(None),
            family,
        }))
    }

    /// The distribution of a family, or the reason why its parameters are
    /// those of no law.
    pub(super) fn checked(family: impl Family) -> Result<Self, SymplexError> {
        let law = Distribution::from_family(family);
        law.require_law()?;
        Ok(law)
    }

    /// Why the parameters are those of no law, if that is proved.  The
    /// verdict is kept, so the numbers it is decided by are evaluated to
    /// their end whatever call asks.
    fn refusal(&self) -> Option<&SymplexError> {
        self.0
            .refusal
            .get_or_init(|| budget::aside(|| check_parameters(self.family()).err()))
            .as_ref()
    }

    /// The error of a function that returns `Result`, when the parameters
    /// are proved to be those of no law.
    pub(crate) fn require_law(&self) -> Result<(), SymplexError> {
        match self.refusal() {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }

    /// The answer `nan` of a function that returns an expression, when the
    /// parameters are proved to be those of no law.
    pub(crate) fn no_law(&self) -> Option<Ex> {
        self.refusal().map(|_| self.context().nan())
    }

    /// The family behind the distribution.
    pub fn family(&self) -> &dyn Family {
        &self.0.family
    }

    /// The concrete family, when it is a `T`.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::stats::{Distribution, Normal};
    ///
    /// let ctx = Context::new();
    /// let d = Distribution::normal(ctx.int(0), ctx.int(2));
    /// let n = d.downcast_ref::<Normal>().unwrap();
    /// assert_eq!(n.std, ctx.int(2));
    /// ```
    pub fn downcast_ref<T: Family>(&self) -> Option<&T> {
        (self.family() as &dyn Any).downcast_ref::<T>()
    }

    /// The context the parameters live in.
    pub fn context(&self) -> Context {
        self.0.context()
    }

    /// The family's name (`"Normal"`, `"Binomial"`, `"Truncated"`, …).
    pub fn name(&self) -> &str {
        self.0.name()
    }

    /// The parameters, named.
    pub fn parameters(&self) -> Vec<(&'static str, Ex)> {
        self.0.parameters()
    }

    /// The support.
    pub fn support(&self) -> Support {
        self.0.support()
    }

    /// Continuous or discrete.
    pub fn kind(&self) -> Kind {
        self.0.support().kind()
    }

    /// `true` for a continuous family.
    pub fn is_continuous(&self) -> bool {
        self.kind() == Kind::Continuous
    }

    /// The density (continuous) or probability mass function (discrete) at
    /// `x`.  At a number outside the support (for a lattice, also between
    /// its integers) the value is `0`.  For an `x` with a symbol in it, and
    /// where the parameters leave open whether `x` lies in the support, the
    /// result is the formula that holds *on the support*, without the
    /// condition: integrate or sum it over [`support`](Self::support), and
    /// do not substitute a point outside.  SymPy: `density(X)(x)`.
    ///
    /// Up to 0.60.1 the formula was returned at every number:
    /// `Uniform(0, 1)` under `exp((x − 1/10)³)`, whose values are at least
    /// `e^(−1/1000)`, had the density `0.851` at `1/2`.
    ///
    /// At a finite end that belongs to a continuous support where the formula is
    /// undefined (`0/0`, `0^(−½)`) the value is the one-sided limit from
    /// inside the support, scipy's convention; up to 0.45 the log-normal
    /// and F densities at 0 were NaN and the Gamma/Beta/Weibull ones with
    /// shape below 1 were the complex infinity `zoo`.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::stats::Distribution;
    ///
    /// let ctx = Context::new();
    /// let zero = ctx.int(0);
    /// assert_eq!(Distribution::log_normal(ctx.int(0), ctx.int(1)).density(&zero), ctx.int(0));
    /// assert_eq!(Distribution::f_distribution(ctx.int(1), ctx.int(5)).density(&zero), ctx.infinity());
    /// let f2 = Distribution::f_distribution(ctx.int(2), ctx.int(5)).density(&zero);
    /// assert!((f2.eval_f64()? - 1.0).abs() < 1e-15);
    /// assert_eq!(Distribution::gamma(ctx.rational(1, 2), ctx.int(1)).density(&zero), ctx.infinity());
    /// // Outside the support:
    /// assert_eq!(Distribution::exponential(ctx.int(2)).density(&ctx.int(-1)), zero);
    /// # Ok::<(), SymplexError>(())
    /// ```
    pub fn density(&self, x: &Ex) -> Ex {
        if let Some(nan) = self.no_law() {
            return nan;
        }
        if self.proved_outside(x) {
            return self.context().zero();
        }
        let f = self.0.density(x);
        self.density_at_end(x, &f).unwrap_or(f)
    }

    /// Is the number `x` proved to lie outside the support?  `false` for an
    /// `x` with a symbol and where it is not decided.  A listed value is
    /// compared as a rational only: the mass function of a table is 0 off
    /// its values by itself.  For a table, or an affine image of one, it is
    /// not asked at all: the support is the list of the values, formed for
    /// every call (1,000 masses of a table of 3,000 values took 208 ms for
    /// 45 ms, and `transformed` asks once per value).
    fn proved_outside(&self, x: &Ex) -> bool {
        if !x.free_symbols().is_empty() {
            return false;
        }
        let mut law = self;
        while let Some(a) = law.downcast_ref::<super::wrappers::Affine>() {
            law = &a.inner;
        }
        if law.downcast_ref::<super::discrete::Finite>().is_some() {
            return false;
        }
        let support = self.support();
        let lattice = support.kind() == Kind::Discrete;
        let at = x.as_rational();
        // `d` is the distance inwards from an end, which may be excluded.
        let beyond = |d: Ex, open: bool| {
            Truth::from(d.is_negative()).is_true() || (open && Truth::from(d.is_zero()).is_true())
        };
        !support.is_empty()
            && support.pieces().iter().all(|piece| match piece {
                Piece::Interval(iv) => {
                    (lattice && is_lattice_point(x).is_false())
                        || (!is_neg_inf(&iv.lower) && beyond(x - &iv.lower, iv.kind.lower_open()))
                        || (!is_pos_inf(&iv.upper) && beyond(&iv.upper - x, iv.kind.upper_open()))
                }
                Piece::Point(v) => match (&at, v.as_rational()) {
                    (Some(a), Some(b)) => *a != b,
                    _ => false,
                },
            })
    }

    /// The one-sided limit of the density at `x` when `x` is a finite end
    /// of a continuous support and the formula `f` is undefined there.
    fn density_at_end(&self, x: &Ex, f: &Ex) -> Option<Ex> {
        if !self.is_continuous() || !x.free_symbols().is_empty() {
            return None;
        }
        let support = self.support();
        // A finite end equal to `x`: structurally, as rationals, else decided.
        let at = |end: &Ex| {
            if is_neg_inf(end) || is_pos_inf(end) {
                return false;
            }
            if end == x {
                return true;
            }
            match (end.as_rational(), x.as_rational()) {
                (Some(a), Some(b)) => a == b,
                _ => Truth::from((x - end).is_zero()).is_true(),
            }
        };
        let from_right = support.pieces().iter().find_map(|p| match p {
            Piece::Interval(iv) if at(&iv.lower) => Some(true),
            Piece::Interval(iv) if at(&iv.upper) => Some(false),
            _ => None,
        })?;
        let ctx = self.context();
        let value = f.eval();
        if value != ctx.nan() && value != ctx.complex_infinity() {
            return None;
        }
        let t = self.fresh_var("t", &[x]);
        let g = self.0.density(&t);
        let lim = if from_right {
            g.limit_right(&t, x)
        } else {
            g.limit_left(&t, x)
        };
        let defined = lim.free_symbols().is_empty()
            && !lim.has_unevaluated()
            && lim != ctx.nan()
            && lim != ctx.complex_infinity()
            && lim != ctx.neg_infinity();
        defined.then_some(lim)
    }

    /// The parameters' expressions (for symbol-avoidance).
    fn param_exprs(&self) -> Vec<Ex> {
        self.0.parameters().into_iter().map(|(_, e)| e).collect()
    }

    /// A bound variable that occurs in no parameter and in none of `also`.
    pub(crate) fn fresh_var(&self, prefix: &str, also: &[&Ex]) -> Ex {
        let params = self.param_exprs();
        let mut avoid: Vec<&Ex> = params.iter().collect();
        avoid.extend_from_slice(also);
        fresh_symbol(&self.context(), prefix, &avoid)
    }

    // ── Moments ────────────────────────────────────────────────────────

    // The moments below respect the family's [`Family::tail_orders`]: a
    // moment whose integral diverges is `+∞` or `−∞` when it diverges in
    // one tail, undefined (NaN) when an odd one diverges in both; a central
    // moment needs the mean, and is undefined when both tails lack it (a
    // Cauchy's variance) — but `+∞` when one tail makes the mean infinite
    // (a Pareto's variance for α ≤ 1, scipy's convention).  Parameters that
    // do not decide the orders get the `Piecewise` of the cases.  Up to
    // 0.39 the closed form answered for every symbolic parameter (the
    // variance of `StudentT(ν)` was `ν/(ν − 2)`, `−¼` at `ν = 2/5`), and a
    // numeric one beyond the order got the divergent integral, unevaluated.

    /// The tail orders, if any (both `None` taken as no order).
    fn orders(&self) -> Option<TailOrders> {
        self.0
            .tail_orders()
            .filter(|o| o.left.is_some() || o.right.is_some())
    }

    /// `E|X|ⁿ < ∞` in the left and in the right tail.
    fn finite_in_tails(&self, orders: &TailOrders, n: u32) -> (Cond, Cond) {
        let ctx = self.context();
        (
            order_exceeds(&ctx, orders.left.as_ref(), n),
            order_exceeds(&ctx, orders.right.as_ref(), n),
        )
    }

    /// `E[h(X)]` for an `h` of degree `n` whose leading coefficient has
    /// the sign `sign` (`±1`): `closed` where `E|X|ⁿ` is finite in both
    /// tails, else the divergence — `sign·∞` from the right tail alone,
    /// `sign·(−1)ⁿ·∞` from the left alone, and from both `sign·∞` for an
    /// even `n`, NaN for an odd one.
    fn by_tails(&self, n: u32, sign: i64, closed: Lazy<'_>) -> Ex {
        let Some(orders) = self.orders() else {
            return closed();
        };
        let (left, right) = self.finite_in_tails(&orders, n);
        let (mut branches, both) = self.divergence(&orders, n, sign);
        branches.insert(0, (left.and(right), closed));
        first_of(&self.context(), branches, both)
    }

    /// The branches of [`by_tails`](Self::by_tails) past the first: the
    /// value from the right tail alone (where the left is finite), from the
    /// left alone, and the value when both diverge.
    fn divergence(&self, orders: &TailOrders, n: u32, sign: i64) -> (Vec<(Cond, Lazy<'_>)>, Ex) {
        let ctx = self.context();
        let (left, right) = self.finite_in_tails(orders, n);
        let inf = |s: i64| {
            if s > 0 {
                ctx.infinity()
            } else {
                ctx.neg_infinity()
            }
        };
        let from_right = inf(sign);
        let from_left = inf(if n.is_multiple_of(2) { sign } else { -sign });
        let both = if n.is_multiple_of(2) {
            inf(sign)
        } else {
            ctx.nan()
        };
        let branches: Vec<(Cond, Lazy<'_>)> = vec![
            (left, Box::new(move || from_right)),
            (right, Box::new(move || from_left)),
        ];
        (branches, both)
    }

    /// `E[X]`: the closed form when the family has one, otherwise the
    /// integral / sum of `x·f(x)` over the support; `±∞` or undefined
    /// (NaN) beyond the family's [`tail_orders`](Family::tail_orders).
    /// SymPy: `E(X)` (which returns the integral beyond them, or raises).
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::stats::Distribution;
    ///
    /// let ctx = Context::new();
    /// assert_eq!(Distribution::pareto(ctx.int(1), ctx.rational(1, 2)).mean(), ctx.infinity());
    /// assert_eq!(Distribution::cauchy(ctx.int(0), ctx.int(1)).mean(), ctx.nan());
    /// let nu = ctx.symbol_with("nu", &[Assumption::Positive])?;
    /// let t = Distribution::student_t(nu.clone());
    /// assert_eq!(t.mean().subs(&nu, &ctx.rational(1, 2)).eval(), ctx.nan());
    /// assert_eq!(t.mean().subs(&nu, &ctx.int(3)).eval(), ctx.zero());
    /// # Ok::<(), SymplexError>(())
    /// ```
    pub fn mean(&self) -> Ex {
        if let Some(nan) = self.no_law() {
            return nan;
        }
        self.by_tails(1, 1, Box::new(|| self.mean_plain()))
    }

    /// The mean as the closed form or the expectation, the tails unchecked.
    fn mean_plain(&self) -> Ex {
        match self.0.mean() {
            Some(m) => m,
            None => {
                let x = self.fresh_var("x", &[]);
                self.expectation_plain(&x, &x)
            }
        }
    }

    /// `Var[X]`: the closed form, else `E[X²] − E[X]²`; `+∞` where `E[X²]`
    /// diverges, undefined (NaN) where the mean is (both tails of order at
    /// most 1).  SymPy: `variance(X)`.
    pub fn variance(&self) -> Ex {
        if let Some(nan) = self.no_law() {
            return nan;
        }
        let closed: Lazy<'_> = Box::new(|| self.variance_plain());
        let Some(orders) = self.orders() else {
            return closed();
        };
        let ctx = self.context();
        let (l2, r2) = self.finite_in_tails(&orders, 2);
        let (l1, r1) = self.finite_in_tails(&orders, 1);
        let inf = ctx.infinity();
        first_of(
            &ctx,
            vec![(l2.and(r2), closed), (l1.or(r1), Box::new(move || inf))],
            ctx.nan(),
        )
    }

    /// The variance, the tails unchecked.
    fn variance_plain(&self) -> Ex {
        match self.0.variance() {
            Some(v) => v,
            None => {
                let m = self.mean_plain();
                (self.moment_plain(2) - m.powi(2)).simplify()
            }
        }
    }

    /// Standard deviation `√Var[X]`.  SymPy: `std(X)`.
    pub fn std(&self) -> Ex {
        if let Some(nan) = self.no_law() {
            return nan;
        }
        self.variance().sqrt()
    }

    /// The `n`-th raw moment `E[Xⁿ]`: the closed form, else the
    /// expectation of `xⁿ`; `±∞` or undefined (NaN) beyond the family's
    /// [`tail_orders`](Family::tail_orders).  SymPy: `moment(X, n)`.
    pub fn moment(&self, n: u32) -> Ex {
        if let Some(nan) = self.no_law() {
            return nan;
        }
        if n == 0 {
            return self.context().one();
        }
        self.by_tails(n, 1, Box::new(move || self.moment_plain(n)))
    }

    /// The raw moment, the tails unchecked.
    fn moment_plain(&self, n: u32) -> Ex {
        match self.0.raw_moment(n) {
            Some(m) => m,
            None => {
                let x = self.fresh_var("x", &[]);
                let power = x.powi(i64::from(n));
                if let Some(m) = self.expectation_by_components(&power, &x) {
                    return m;
                }
                let integrand = power * self.0.density(&x);
                self.integrate_over(&integrand, &x, &self.support())
            }
        }
    }

    /// The `n`-th central moment `E[(X − μ)ⁿ]`; beyond the family's
    /// [`tail_orders`](Family::tail_orders) the divergence of `E[Xⁿ]`, or
    /// undefined (NaN) when the mean is.  SymPy: `cmoment(X, n)`.
    pub fn central_moment(&self, n: u32) -> Ex {
        if let Some(nan) = self.no_law() {
            return nan;
        }
        let ctx = self.context();
        if n == 0 {
            return ctx.one();
        }
        let closed: Lazy<'_> = Box::new(move || self.central_moment_plain(n));
        let Some(orders) = self.orders() else {
            return closed();
        };
        let (ln, rn) = self.finite_in_tails(&orders, n);
        let (l1, r1) = self.finite_in_tails(&orders, 1);
        let no_mean = l1.not().and(r1.not());
        if n == 1 {
            return first_of(&ctx, vec![(ln.and(rn), closed)], ctx.nan());
        }
        let nan = ctx.nan();
        let (divergent, both) = self.divergence(&orders, n, 1);
        let mut branches: Vec<(Cond, Lazy<'_>)> =
            vec![(ln.and(rn), closed), (no_mean, Box::new(move || nan))];
        branches.extend(divergent);
        first_of(&ctx, branches, both)
    }

    /// The central moment, the tails unchecked — except that a raw moment
    /// that evaluated to `±∞` or NaN (a mixture's, a transformed
    /// variable's) gives its divergence rather than `∞ − ∞`.
    fn central_moment_plain(&self, n: u32) -> Ex {
        let ctx = self.context();
        let mu = self.mean_plain();
        if is_non_finite(&ctx, &mu) {
            return ctx.nan();
        }
        if n >= 2 {
            let raw = self.moment_plain(n);
            if is_non_finite(&ctx, &raw) {
                return if n.is_multiple_of(2) && raw != ctx.nan() {
                    ctx.infinity()
                } else {
                    raw
                };
            }
        }
        let x = self.fresh_var("x", &[&mu]);
        self.expectation_plain(&(&x - mu).powi(i64::from(n)), &x)
    }

    /// Skewness `E[(X − μ)³] / σ³`: `±∞` where the third moment diverges
    /// in one tail and the variance is finite, undefined (NaN) otherwise
    /// beyond the tail orders.  SymPy: `skewness(X)`.
    pub fn skewness(&self) -> Ex {
        if let Some(nan) = self.no_law() {
            return nan;
        }
        let closed: Lazy<'_> = Box::new(|| {
            (self.central_moment_plain(3) / self.variance_plain().sqrt().powi(3)).simplify()
        });
        let Some(orders) = self.orders() else {
            return closed();
        };
        let ctx = self.context();
        let (l3, r3) = self.finite_in_tails(&orders, 3);
        let (l2, r2) = self.finite_in_tails(&orders, 2);
        let var_finite = l2.and(r2);
        let (inf, neg_inf) = (ctx.infinity(), ctx.neg_infinity());
        first_of(
            &ctx,
            vec![
                (l3.clone().and(r3.clone()), closed),
                (var_finite.clone().and(l3), Box::new(move || inf)),
                (var_finite.and(r3), Box::new(move || neg_inf)),
            ],
            ctx.nan(),
        )
    }

    /// Kurtosis `E[(X − μ)⁴] / σ⁴` (not excess): `+∞` where the fourth
    /// moment diverges and the variance is finite, undefined (NaN) where
    /// the variance diverges too.  SymPy: `kurtosis(X)`.
    pub fn kurtosis(&self) -> Ex {
        if let Some(nan) = self.no_law() {
            return nan;
        }
        let closed: Lazy<'_> =
            Box::new(|| (self.central_moment_plain(4) / self.variance_plain().powi(2)).simplify());
        let Some(orders) = self.orders() else {
            return closed();
        };
        let ctx = self.context();
        let (l4, r4) = self.finite_in_tails(&orders, 4);
        let (l2, r2) = self.finite_in_tails(&orders, 2);
        let inf = ctx.infinity();
        first_of(
            &ctx,
            vec![(l4.and(r4), closed), (l2.and(r2), Box::new(move || inf))],
            ctx.nan(),
        )
    }

    // ── Distribution functions ─────────────────────────────────────────

    /// Where `x` lies, when it and the parameters are numeric: in the far
    /// lower tail, the far upper tail, or neither — read off the classic
    /// closed-form `F(x)` (`classic`, the family's `cdf(x)`) in `f64`.  A far
    /// tail is beyond [`FAR_TAIL`]
    /// (`2⁻³²`): short of it the classic form loses at most 32 bits to
    /// cancellation, which `evalf` recovers at any precision, and it is
    /// kept (`P(−1 < N < 1)` stays `erf(√2/2)`); beyond it the classic
    /// form of that tail is a difference of two numbers that may agree to
    /// hundreds of digits, and the family's non-cancelling form is used.
    /// (A classic far lower tail may itself evaluate to `0.0`: still in the
    /// far lower tail.  One that cancels beyond `evalf`'s budget fails to
    /// evaluate — `1 − (3 − x)²/(3 − √2)²` at `x = √2 + 10⁻¹⁰⁰` — and the
    /// tail is then read off the non-cancelling forms themselves; 0.28 took
    /// such a point for a central one and kept the classic form.)
    fn tail_of(&self, x: &Ex, classic: &Ex) -> Tail {
        match crate::base::budget::deciding(|| classic.eval_f64()) {
            Ok(p) if p.is_finite() && p < FAR_TAIL => Tail::Lower,
            Ok(p) if p.is_finite() && p > 1.0 - FAR_TAIL => Tail::Upper,
            Ok(_) => Tail::Neither,
            Err(_) => {
                let far = |form: Option<Ex>| {
                    form.and_then(|f| crate::base::budget::deciding(|| f.eval_f64()).ok())
                        .is_some_and(|v| v.is_finite() && v < FAR_TAIL)
                };
                if far(self.0.cdf_lower(x)) {
                    Tail::Lower
                } else if far(self.0.sf(x)) {
                    Tail::Upper
                } else {
                    Tail::Neither
                }
            }
        }
    }

    /// Is the numeric `x` in the far tail `side` (`Tail::Lower`: `P(X ≤ x)
    /// < 2⁻³²`; `Tail::Upper`: `P(X > x) < 2⁻³²`), where a probability must
    /// be formed from the family's non-cancelling form of that tail?  The
    /// question is put to that form itself where the family has one
    /// ([`cdf_lower`](Family::cdf_lower), [`sf`](Family::sf)), else to the
    /// classic CDF ([`tail_of`](Self::tail_of)).  The classic form of a far
    /// tail agrees with 0 or 1 to as many digits as the tail is small, and
    /// its certified `f64` costs a working precision of that many: up to
    /// 0.57, when it was read first at every point, `F(x)` of a standard
    /// normal took 2 ms at `x = −37` (a tail of `10⁻³⁰⁰`), 10 ms at `−60`
    /// and 64 ms at `−91`, and the quantile of the mixture `½ N(−73, ½) +
    /// ½ N(0, 1)`, which probes both components at every step, 1.8 s at the
    /// level `10⁻³⁰` and 4.1 s at `10⁻³⁰⁰` (0.04 s now; `fuzz_stats`
    /// timeouts of 12 nightly runs).  `classic` is the family's `cdf(x)`,
    /// which every caller holds.
    fn in_far_tail(&self, x: &Ex, side: Tail, classic: &Ex) -> bool {
        if !x.free_symbols().is_empty() {
            return false;
        }
        let form = match side {
            Tail::Lower => self.0.cdf_lower(x),
            Tail::Upper => self.0.sf(x),
            Tail::Neither => return false,
        };
        if let Some(tail) = form
            .and_then(|f| crate::base::budget::deciding(|| f.eval_f64()).ok())
            .filter(|v| v.is_finite())
        {
            return tail < FAR_TAIL;
        }
        self.tail_of(x, classic) == side
    }

    /// Is the numeric `x` in the far upper tail (`P(X > x) < 2⁻³²`), where
    /// a probability must be formed from survival functions?  `false` for
    /// a family without a closed-form CDF.  See
    /// [`in_far_tail`](Self::in_far_tail).
    pub(crate) fn in_far_upper_tail(&self, x: &Ex) -> bool {
        self.0
            .cdf(x)
            .is_some_and(|classic| self.in_far_tail(x, Tail::Upper, &classic))
    }

    /// The closed-form CDF on the support, if the family has one, else
    /// the integral / sum of the density from the support's lower end.
    /// Nothing is clamped: `x` is taken to lie in the support (see
    /// [`cdf`](Self::cdf) for the whole line).  A numeric `x` in the far
    /// lower tail gets the family's [`cdf_lower`](Family::cdf_lower) when
    /// it has one (`½ erfc(−z/√2)` for a normal, whose classic `½ + ½ erf`
    /// evaluates to `0` there).
    pub(crate) fn cdf_on_support(&self, x: &Ex) -> Ex {
        if let Some(c) = self.0.cdf(x) {
            // The family's form of the lower tail first: without one there
            // is nothing to choose, and the question "is `x` in the far
            // tail?" costs a certified evaluation of the classic CDF (up to
            // 0.60 it was asked of every family at every numeric point: one
            // wasted evaluation of an incomplete beta or gamma function per
            // call for a Student t, F, beta, gamma or χ² law).
            if let Some(lower) = self.0.cdf_lower(x)
                && self.in_far_tail(x, Tail::Lower, &c)
            {
                return lower;
            }
            return c;
        }
        let support = self.support();
        let values = support.as_points().or_else(|| {
            // (integers of several finite intervals, a table beside some)
            (support.pieces().len() > 1)
                .then(|| self.enumerate_lattice())
                .flatten()
        });
        if let Some(values) = values {
            // Σ pᵢ · [vᵢ ≤ x]: decided where possible, else a Heaviside.
            // Rationals are compared as such and values that certified
            // `f64`s separate by those, before the sign of `x − vᵢ` (up to
            // 0.57 one interned difference and sign query per atom).  A
            // table's values are read from the `f64`s it formed once.
            let numeric = x.free_symbols().is_empty();
            let xq = x.as_rational();
            let table = self.downcast_ref::<super::discrete::Finite>();
            // A table whose values are in a proved order: the masses of the
            // values up to `x`, found by bisection (no value is evaluated).
            if numeric
                && let Some(t) = table
                && let Some((rank, _)) = t.locate(x)
                && let Some(below) = t.mass_between(0, rank)
            {
                return below;
            }
            let xf = if numeric {
                crate::base::budget::deciding(|| x.eval_f64()).ok()
            } else {
                None
            };
            let mut acc = self.context().zero();
            for v in &values {
                let p = self.0.density(v);
                let decided = match (&xq, v.as_rational()) {
                    (Some(a), Some(b)) => Some(b <= *a),
                    _ if numeric => {
                        let vf = table
                            .and_then(|t| t.atom_f64(v))
                            .or_else(|| crate::base::budget::deciding(|| v.eval_f64()).ok());
                        match (xf, vf) {
                            (Some(a), Some(b))
                                if super::wrappers::certified_apart(Some(a), Some(b)) =>
                            {
                                Some(b < a)
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let below = match decided {
                    Some(b) => Some(b),
                    None => (x - v).is_nonnegative(),
                };
                match below {
                    Some(true) => acc += p,
                    Some(false) => {}
                    None => acc += p * (x - v).heaviside(),
                }
            }
            return acc.simplify();
        }
        let t = self.fresh_var("t", &[x]);
        let dens = self.0.density(&t);
        let ctx = self.context();
        let lo = match support.as_interval() {
            Some(iv) => iv.lower.clone(),
            None => ctx.neg_infinity(),
        };
        // On the lattice `P(X ≤ x)` sums up to `⌊x⌋`, folded for a numeric
        // `x`: the summation takes an unevaluated `floor(4)` for a symbolic
        // bound and looks for a closed form (4.5 s for a hypergeometric
        // `P(X ≤ 4)`, against 0.6 ms for the five terms).
        let hi = match support.kind() {
            Kind::Continuous => x.clone(),
            Kind::Discrete => x.floor().eval(),
        };
        if let Some(complement) = self.long_lattice_sum_by_sf(x, &lo, &hi) {
            return complement;
        }
        support.accumulate(&dens, &t, &lo, &hi)
    }

    /// A lattice family with a closed survival function but no closed CDF
    /// (`NegativeBinomial`) gets `1 − S(x)` instead of the exact sum of its
    /// masses beyond 64 atoms when the masses are irrational (the sum grows
    /// by one irrational term per atom) and beyond 4096 when they are
    /// rational (a rational CDF, exact and fast up to there): up to 0.45
    /// `NegativeBinomial(1/593, 793/870)` took 0.5 s for `P(X ≤ 200)` and
    /// over 10 s for `P(X ≤ 1000)`, and a quantile past 10⁴ atoms was
    /// refused ("Sum range too large").  `None` otherwise.
    fn long_lattice_sum_by_sf(&self, x: &Ex, lo: &Ex, hi: &Ex) -> Option<Ex> {
        use crate::base::numeric::Q;
        if self.kind() != Kind::Discrete || !x.free_symbols().is_empty() {
            return None;
        }
        let atoms = (hi - lo).as_rational()?;
        if atoms < Q::from_integer(64.into()) {
            return None;
        }
        if atoms < Q::from_integer(4096.into())
            && Truth::from(self.0.density(lo).eval().is_rational()).is_true()
        {
            return None;
        }
        let sf = self.0.sf(x)?;
        Some(self.context().one() - sf)
    }

    /// `P(X < lo)` through the closed-form CDF, for the lower end `lo` of
    /// a region already clipped to the support: `0` at `−∞` and at the
    /// support's own lower end (where the closed form need not fold —
    /// `Φ(ln 0)` for a log-normal), else `F(lo)` for a density and
    /// `F(lo − 1)` on the integer lattice, whose atom at `lo` belongs to
    /// the region.  `None` when the family has no closed-form CDF.
    pub(crate) fn mass_below(&self, lo: &Ex) -> Option<Ex> {
        let ctx = self.context();
        if is_neg_inf(lo) {
            return Some(ctx.zero());
        }
        let support = self.support();
        if let Some(s) = support.as_interval()
            && !is_neg_inf(&s.lower)
            && Truth::from((lo - &s.lower).is_zero()).is_true()
        {
            return Some(ctx.zero());
        }
        // With values listed beside the lattice `P(X < lo)` is not
        // `F(lo − 1)`: ½ DiscreteUniform(1, 3) + ½ {5/2: 1} has 5/2 between.
        if support.lists_values() {
            self.0.cdf(lo)?;
            return Some(self.cdf_on_support(lo) - self.0.density(lo));
        }
        let at = match support.kind() {
            Kind::Continuous => lo.clone(),
            Kind::Discrete => lo - ctx.one(),
        };
        self.0.cdf(&at)?;
        Some(self.cdf_on_support(&at))
    }

    /// `P(X > x)` on the support: for a numeric `x` in the far upper tail
    /// the family's [`sf`](Family::sf) (the non-cancelling form),
    /// elsewhere `1 − F(x)` with the classic `F`; a family with a survival
    /// function but no CDF uses the survival function throughout.
    pub(crate) fn sf_on_support(&self, x: &Ex) -> Ex {
        let ctx = self.context();
        match self.0.cdf(x) {
            Some(c) => {
                // As in `cdf_on_support`: no question without a form to
                // switch to.
                if let Some(s) = self.0.sf(x)
                    && self.in_far_tail(x, Tail::Upper, &c)
                {
                    return s;
                }
                ctx.one() - c
            }
            None => self
                .0
                .sf(x)
                .unwrap_or_else(|| ctx.one() - self.cdf_on_support(x)),
        }
    }

    /// `P(X ≥ lo)` for the lower end `lo` of a region already clipped to
    /// the support, through the closed forms: `1` at `−∞` and at the
    /// support's own lower end, else `P(X > lo)` for a density and
    /// `P(X > lo − 1)` on the integer lattice ([`sf_on_support`]).  `None`
    /// when the family has neither a closed-form CDF nor a survival
    /// function.
    ///
    /// [`sf_on_support`]: Self::sf_on_support
    pub(crate) fn mass_above(&self, lo: &Ex) -> Option<Ex> {
        let ctx = self.context();
        if is_neg_inf(lo) {
            return Some(ctx.one());
        }
        let support = self.support();
        if let Some(s) = support.as_interval()
            && !is_neg_inf(&s.lower)
            && Truth::from((lo - &s.lower).is_zero()).is_true()
        {
            return Some(ctx.one());
        }
        if support.lists_values() {
            if self.0.cdf(lo).is_none() && self.0.sf(lo).is_none() {
                return None;
            }
            return Some(self.sf_on_support(lo) + self.0.density(lo));
        }
        let at = match support.kind() {
            Kind::Continuous => lo.clone(),
            Kind::Discrete => lo - ctx.one(),
        };
        if self.0.cdf(&at).is_none() && self.0.sf(&at).is_none() {
            return None;
        }
        Some(self.sf_on_support(&at))
    }

    /// Cumulative distribution function `P(X ≤ x)` as an expression in
    /// `x`, on the whole line: the family's closed form (else integration
    /// / summation from the support's lower end), clamped to `0` below the
    /// support and `1` above it.  A numeric `x` gets the branch decided;
    /// a symbolic one a `Piecewise`.  SymPy: `cdf(X)(x)`.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::stats::Distribution;
    ///
    /// let ctx = Context::new();
    /// let u = Distribution::uniform(ctx.int(0), ctx.int(1));
    /// assert_eq!(u.cdf(&ctx.rational(1, 3)), ctx.rational(1, 3));
    /// assert_eq!(u.cdf(&ctx.int(3)), ctx.int(1));
    /// assert_eq!(u.cdf(&ctx.int(-2)), ctx.int(0));
    /// ```
    pub fn cdf(&self, x: &Ex) -> Ex {
        if let Some(nan) = self.no_law() {
            return nan;
        }
        let ctx = self.context();
        let support = self.support();
        let Some(iv) = support.as_interval() else {
            // Points: the indicator sum is already total.
            return self.cdf_on_support(x);
        };
        let (lo, hi) = (&iv.lower, &iv.upper);
        let lo_finite = !is_neg_inf(lo);
        let hi_finite = !is_pos_inf(hi);
        // Decide the branch for a numeric argument (`sign_of`: on its value
        // where the symbolic test cannot, `3 − (√2 + 10⁻¹⁰⁰) > 0`, rather
        // than leave a `Piecewise` whose conditions `evalf` cannot decide).
        let from_lo = if lo_finite {
            sign_of(&(x - lo)).to_ordering()
        } else {
            None
        };
        let to_hi = if hi_finite {
            sign_of(&(hi - x)).to_ordering()
        } else {
            None
        };
        if from_lo == Some(Ordering::Less) {
            return ctx.zero();
        }
        // A density puts no mass on the lower end itself, and the closed
        // form need not fold there (`Φ(ln 0)` for a log-normal).
        if support.kind() == Kind::Continuous && from_lo == Some(Ordering::Equal) {
            return ctx.zero();
        }
        if matches!(to_hi, Some(Ordering::Less | Ordering::Equal)) {
            return ctx.one();
        }
        let on = self.cdf_on_support(x);
        if (!lo_finite || matches!(from_lo, Some(Ordering::Greater | Ordering::Equal)))
            && (!hi_finite || to_hi == Some(Ordering::Greater))
        {
            // A numeric argument: fold `floor(2)`, `(3/4)^2`, … so the
            // value reads as a number.
            return if x.free_symbols().is_empty() {
                on.eval()
            } else {
                on
            };
        }
        // Symbolic argument: a piecewise on the whole line.
        let mut pairs: Vec<(Ex, crate::api::expr::BoolEx)> = Vec::new();
        if lo_finite {
            pairs.push((ctx.zero(), x.lt(lo)));
        }
        if hi_finite {
            pairs.push((on, x.lt(hi)));
            pairs.push((ctx.one(), ctx.bool_true()));
        } else {
            pairs.push((on, ctx.bool_true()));
        }
        let refs: Vec<(&Ex, &crate::api::expr::BoolEx)> =
            pairs.iter().map(|(a, b)| (a, b)).collect();
        Ex::piecewise(&refs)
    }

    /// Survival function `P(X > x)` as an expression in `x`, on the whole
    /// line: `1` below the support, `0` at or above its upper end, and on
    /// the support the complement of the CDF — written, for a numeric `x`
    /// in the far upper tail, in the family's non-cancelling form
    /// ([`Family::sf`]: `½ erfc(z/√2)` for a normal, `Γ(k, x)/Γ(k)` for a
    /// gamma), so that it keeps its digits where `1 − F(x)` would evaluate
    /// to `0`.  A symbolic `x` gets a `Piecewise`.  `scipy.stats.<dist>.sf`.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::stats::Distribution;
    ///
    /// let ctx = Context::new();
    /// let n = Distribution::normal(ctx.int(0), ctx.int(1));
    /// let tail = n.sf(&ctx.int(20));
    /// assert_eq!(tail, ctx.rational(1, 2) * (ctx.int(10) * ctx.int(2).sqrt()).erfc());
    /// // mpmath: ncdf(-20) = 2.7536241186062336951e-89
    /// assert!((tail.eval_f64()? / 2.753_624_118_606_233_7e-89 - 1.0).abs() < 1e-14);
    /// # Ok::<(), SymplexError>(())
    /// ```
    pub fn sf(&self, x: &Ex) -> Ex {
        if let Some(nan) = self.no_law() {
            return nan;
        }
        let ctx = self.context();
        let support = self.support();
        let Some(iv) = support.as_interval() else {
            return self.sf_on_support(x);
        };
        let (lo, hi) = (&iv.lower, &iv.upper);
        let lo_finite = !is_neg_inf(lo);
        let hi_finite = !is_pos_inf(hi);
        let from_lo = if lo_finite {
            sign_of(&(x - lo)).to_ordering()
        } else {
            None
        };
        let to_hi = if hi_finite {
            sign_of(&(hi - x)).to_ordering()
        } else {
            None
        };
        if from_lo == Some(Ordering::Less) {
            return ctx.one();
        }
        if support.kind() == Kind::Continuous && from_lo == Some(Ordering::Equal) {
            return ctx.one();
        }
        if matches!(to_hi, Some(Ordering::Less | Ordering::Equal)) {
            return ctx.zero();
        }
        let on = self.sf_on_support(x);
        if (!lo_finite || matches!(from_lo, Some(Ordering::Greater | Ordering::Equal)))
            && (!hi_finite || to_hi == Some(Ordering::Greater))
        {
            return if x.free_symbols().is_empty() {
                on.eval()
            } else {
                on
            };
        }
        let mut pairs: Vec<(Ex, crate::api::expr::BoolEx)> = Vec::new();
        if lo_finite {
            pairs.push((ctx.one(), x.lt(lo)));
        }
        if hi_finite {
            pairs.push((on, x.lt(hi)));
            pairs.push((ctx.zero(), ctx.bool_true()));
        } else {
            pairs.push((on, ctx.bool_true()));
        }
        let refs: Vec<(&Ex, &crate::api::expr::BoolEx)> =
            pairs.iter().map(|(a, b)| (a, b)).collect();
        Ex::piecewise(&refs)
    }

    /// Moment generating function `E[e^{tX}]` in `t`: the closed form,
    /// else the expectation, on the family's
    /// [`mgf_domain`](Family::mgf_domain) — and `+∞` outside it, for a real
    /// `t` known to lie there.  A `t` whose place cannot be decided (a
    /// symbol, taken to be real) gets the `Piecewise` of both.  A numeric
    /// non-real `t` is placed by its real part: the closed form continued
    /// inside the strip, undefined (NaN) outside it, where the integral
    /// does not converge.  `E[e^{0·X}] = 1` (a uniform's closed form is
    /// `0/0` there).  SymPy: `moment_generating_function(X)(t)`, which
    /// returns the closed form alone.
    ///
    /// Up to 0.39 the closed form answered for every `t`: an exponential's
    /// `λ/(λ − t)` was `−1` at `t = 2λ`, and the integral of a log-normal's
    /// heavy right tail evaluated by quadrature to a finite number.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::stats::Distribution;
    ///
    /// let ctx = Context::new();
    /// let e = Distribution::exponential(ctx.int(1));
    /// assert_eq!(e.mgf(&ctx.rational(1, 2)), ctx.int(2));
    /// assert_eq!(e.mgf(&ctx.int(2)), ctx.infinity());           // E[e^{2X}] diverges
    /// let ln = Distribution::log_normal(ctx.int(0), ctx.int(1));
    /// assert_eq!(ln.mgf(&ctx.rational(1, 10)), ctx.infinity());
    /// ```
    pub fn mgf(&self, t: &Ex) -> Ex {
        if let Some(nan) = self.no_law() {
            return nan;
        }
        let ctx = self.context();
        if Truth::from(t.is_zero()).is_true() {
            return ctx.one();
        }
        let domain = self.0.mgf_domain();
        // The point that decides: `t`, or the real part of a numeric
        // non-real `t` (whose place outside the strip leaves the integral
        // without a value rather than infinite).
        let mut at = t.clone();
        let mut outside = ctx.infinity();
        if domain.is_some() && t.free_symbols().is_empty() && !Truth::from(t.is_real()).is_true() {
            let (re, im) = t.as_real_imag();
            if sign_of(&im).is_nonzero().is_true() {
                at = re;
                outside = ctx.nan();
            }
        }
        let inside = domain.as_ref().map(|d| interval_contains(d, &at));
        if inside.is_some_and(Truth::is_false) {
            return outside;
        }
        // A domain that is the point 0 alone (a Cauchy's) has the value 1
        // there and nothing to integrate.
        let only_zero = domain.as_ref().is_some_and(|d| {
            Truth::from(d.lower.is_zero()).is_true() && Truth::from(d.upper.is_zero()).is_true()
        });
        let value = if only_zero {
            ctx.one()
        } else {
            match self.0.mgf(t) {
                Some(m) => m,
                None => {
                    let x = self.fresh_var("x", &[t]);
                    self.expectation(&(t * &x).exp(), &x)
                }
            }
        };
        match domain {
            Some(d) if inside == Some(Truth::Unknown) => {
                let cond = interval_condition(&d, &at, &ctx);
                Ex::piecewise(&[(&value, &cond), (&outside, &ctx.bool_true())])
            }
            _ => value,
        }
    }

    /// Characteristic function `E[e^{itX}]` in `t`: the family's closed
    /// form ([`Family::characteristic_function`]), else its closed moment
    /// generating function continued to `it`, else the expectation — taken
    /// as `E[cos tX] + i·E[sin tX]` when `E[e^{itX}]` stays an integral, so
    /// that a numeric `t` evaluates by real quadrature (an integrand with
    /// `i` in it does not compile).  SymPy:
    /// `characteristic_function(X)(t)`.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::stats::Distribution;
    ///
    /// let ctx = Context::new();
    /// let c = Distribution::cauchy(ctx.int(0), ctx.int(1));
    /// // e^{−|t|}
    /// assert!((c.characteristic_function(&ctx.int(2)).eval_f64()? - (-2f64).exp()).abs() < 1e-15);
    /// # Ok::<(), SymplexError>(())
    /// ```
    pub fn characteristic_function(&self, t: &Ex) -> Ex {
        if let Some(nan) = self.no_law() {
            return nan;
        }
        let ctx = self.context();
        if Truth::from(t.is_zero()).is_true() {
            return ctx.one();
        }
        if let Some(c) = self.0.characteristic_function(t) {
            return c;
        }
        let it = ctx.i_unit() * t;
        if let Some(m) = self.0.mgf(&it) {
            return m;
        }
        let x = self.fresh_var("x", &[t]);
        let direct = self.expectation(&(&it * &x).exp(), &x);
        if !direct.has_unevaluated() {
            return direct;
        }
        let tx = t * &x;
        let re = self.expectation(&tx.cos(), &x);
        let im = self.expectation(&tx.sin(), &x);
        re + ctx.i_unit() * im
    }

    /// Quantile function (inverse CDF) at `p`, when the family has a
    /// closed form.  SymPy: `quantile(X)(p)`.
    pub fn quantile(&self, p: &Ex) -> Option<Ex> {
        if let Some(nan) = self.no_law() {
            return Some(nan);
        }
        self.0.quantile(p)
    }

    /// The median, when the quantile function has a closed form.  SymPy:
    /// `median(X)`.
    pub fn median(&self) -> Option<Ex> {
        self.quantile(&self.context().rational(1, 2))
    }

    /// The quantile at `p ∈ (0, 1)` as an `f64`.  `Normal`, `StudentT`,
    /// `ChiSquared`, `FDistribution`, `Beta`, `Gamma`, `Binomial` and
    /// `Poisson` with numeric parameters go through the `f64` kernel
    /// [`numdist`](super::numdist) (`scipy.stats.<dist>.ppf`, about
    /// `1e-15`, microseconds), and an affine map `aX + b` of a density
    /// carries the inner quantile at `p` (for `a < 0` the inner upper
    /// quantile at `p`, [`isf_f64`](Self::isf_f64)).  Otherwise a
    /// continuous distribution evaluates its closed form when it has one,
    /// else finds the root of `F(x) = p` (for `p > ½`, of `S(x) = 1 − p`)
    /// by Brent's method over a bracket grown from the support's ends.
    ///
    /// A discrete distribution returns the smallest atom `k` with
    /// `F(k) ≥ p`, `p` read as the exact binary number it is (a level that
    /// equals a jump of `F` only up to rounding is decided by that number:
    /// the double nearest `0.9` exceeds `9/10`).  For `p > ½` the same
    /// condition is decided on the smaller tail, `S(k) ≤ q` with `q = 1 − p`
    /// (exact in floating point), since `F(k)` next to `1` has no digits
    /// left to compare.  Each candidate is decided exactly — the sign of
    /// `F(k) − p` (or `S(k) − q`) through the family's non-cancelling
    /// closed forms ([`cdf`](Self::cdf), [`sf`](Self::sf)), in arbitrary
    /// precision — by a doubling search and bisection from a guess (the
    /// closed-form quantile, a walk of the compiled mass function, the
    /// mean).  A family without a closed form for that tail
    /// (`NegativeBinomial` has a survival function but no CDF,
    /// `Hypergeometric` neither) takes its guess from a walk of the
    /// compiled mass function accumulated from the end where the tail
    /// starts (upward from the lower end for `F(k) ≥ p`, downward from a
    /// finite upper end for `S(k) ≤ q`), and decides each probe on the
    /// exact sum of its masses (a hypergeometric law's by the recurrence
    /// of its integer terms, a rational of the size of `C(N, n)`).  A table
    /// of listed values is summed
    /// like a walk, exactly wherever the `f64` sum lies within `2⁻⁴⁴` of
    /// the level.  Parameters must evaluate numerically.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::stats::Distribution;
    ///
    /// let ctx = Context::new();
    /// // scipy: stats.t.ppf(0.975, 5) = 2.5705818356363146
    /// let t5 = Distribution::student_t(ctx.int(5));
    /// assert!((t5.quantile_f64(0.975)? - 2.570_581_835_636_314_6).abs() < 1e-14);
    /// // S(k) = (2/3)^k: S(90) = 1.42e-16 > 2⁻⁵³ ≥ S(91) = 9.46e-17
    /// // (mpmath; scipy's geom.ppf compares F(k) next to 1 and says 90).
    /// let g = Distribution::geometric(ctx.rational(1, 3));
    /// assert_eq!(g.quantile_f64(1.0 - f64::EPSILON / 2.0)?, 91.0);
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`SymplexError::InvalidArgument`] for `p` outside `(0, 1)` or an
    /// invalid numeric parameter; [`SymplexError::Unevaluable`] for
    /// symbolic parameters; [`SymplexError::ComputationFailed`] if no
    /// bracket is found.
    pub fn quantile_f64(&self, p: f64) -> Result<f64, SymplexError> {
        self.require_law()?;
        let ctx = self.context();
        let _call = ctx.inner.enter();
        budget::numeric("quantile_f64", || self.quantile_at(Level::Lower(p)))
    }

    /// The upper-tail quantile at `q ∈ (0, 1)` as an `f64`: the `x` with
    /// `P(X > x) = q`, and for a discrete distribution the smallest atom
    /// `k` with `P(X > k) ≤ q` (`scipy.stats.<dist>.isf(q)`).  The
    /// counterpart of [`quantile_f64`](Self::quantile_f64) on the same
    /// routes, with the level given as `q` itself rather than as the
    /// quantile at `1 − q` — which rounds: `1 − q` carries an absolute
    /// error of up to `2⁻⁵⁴`, a relative error of up to `6·10⁻⁵` in a `q`
    /// of `10⁻¹²`, and is `1` (no quantile at all) for `q ≤ 2⁻⁵⁴`.
    ///
    /// The eight [`numdist`](super::numdist) families use its `isf`; a
    /// closed-form quantile is evaluated at the exact rational `1 − q`; an
    /// affine map `aX + b` of a density takes the inner upper quantile
    /// (`a > 0`) or lower quantile (`a < 0`) at `q` itself; any other
    /// density solves `S(x) = q` (for `q ≤ ½`; `F(x) = 1 − q` otherwise,
    /// exact) through its non-cancelling forms, relative to the level; a
    /// lattice, a table of listed values, a mixture decides `S(k) ≤ q`
    /// exactly at each candidate, as the quantile does for `p > ½`.  (scipy
    /// forms `ppf(1 − q)` for the families without their own `isf`:
    /// `stats.geom.isf(2**-53, 1/3)` is `90`, whose tail `(2/3)⁹⁰ = 1.4·10⁻¹⁶`
    /// exceeds `q`, and `stats.geom.isf(2**-54, 1/3)` is `inf`.)
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::stats::Distribution;
    ///
    /// let ctx = Context::new();
    /// // scipy: stats.t.isf(1e-12, 5) = 393.9569595776037
    /// let t5 = Distribution::student_t(ctx.int(5));
    /// assert!((t5.isf_f64(1e-12)? / 393.956_959_577_603_7 - 1.0).abs() < 1e-14);
    /// // scipy: stats.expon.isf(5e-324) = 744.4400719213812 (= -ln q; a closed
    /// // quantile, evaluated at the exact 1 - q)
    /// let e = Distribution::exponential(ctx.int(1));
    /// assert!((e.isf_f64(5e-324)? / 744.440_071_921_381_2 - 1.0).abs() < 1e-15);
    /// // S(k) = (2/3)^k ≤ 2⁻⁵⁴ from k = 93 on (mpmath); 1 - 2⁻⁵⁴ rounds to 1.
    /// let g = Distribution::geometric(ctx.rational(1, 3));
    /// assert_eq!(g.isf_f64(f64::EPSILON / 4.0)?, 93.0);
    /// assert!(g.quantile_f64(1.0 - f64::EPSILON / 4.0).is_err());
    /// // scipy: stats.randint(1, 7).isf(0.25) = 5.0
    /// assert_eq!(Distribution::die(ctx.int(6)).isf_f64(0.25)?, 5.0);
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`quantile_f64`](Self::quantile_f64), for `q` outside `(0, 1)`.
    pub fn isf_f64(&self, q: f64) -> Result<f64, SymplexError> {
        self.require_law()?;
        let ctx = self.context();
        let _call = ctx.inner.enter();
        budget::numeric("isf_f64", || {
            self.quantile_at(Level::Upper(q)).map_err(|e| match e {
                SymplexError::ComputationFailed {
                    operation: "quantile_f64",
                    reason,
                } => SymplexError::computation_failed("isf_f64", reason),
                other => other,
            })
        })
    }

    /// [`quantile_f64`](Self::quantile_f64) (`Level::Lower(p)`) and
    /// [`isf_f64`](Self::isf_f64) (`Level::Upper(q)`): the kernels get the
    /// level as given (their `ppf` or `isf`), a closed quantile the exact
    /// lower level ([`Level::lower_ex`]), and the searches its smaller tail
    /// ([`Level::nearest`]).
    fn quantile_at(&self, level: Level) -> Result<f64, SymplexError> {
        let (op, name, v) = match level {
            Level::Lower(p) => ("quantile_f64", "p", p),
            Level::Upper(q) => ("isf_f64", "q", q),
        };
        if !(v > 0.0 && v < 1.0) {
            return Err(SymplexError::invalid_argument(
                op,
                format!("{name} must lie strictly between 0 and 1, got {v}"),
            ));
        }
        if let Some(x) = self.kernel_quantile_f64(level) {
            return x;
        }
        let support = self.support();
        if support.kind() == Kind::Discrete {
            return self.discrete_quantile_f64(level, &support);
        }
        let ctx = self.context();
        if let Some(x) = self.0.quantile(&level.lower_ex(&ctx)?) {
            return x.eval_f64();
        }
        self.continuous_quantile_f64(level.nearest(), &support)
    }

    /// [`quantile_f64`](Self::quantile_f64) / [`isf_f64`](Self::isf_f64)
    /// of a density without a closed quantile or an `f64` kernel: the root
    /// of the smaller tail against its level (`level` is already
    /// [`nearest`](Level::nearest)), `F(x) = p` or `S(x) = q`, compared
    /// relative to the level — `(F − p)/p`,
    /// `(q − S)/q` — and located to a relative `4ε` of `x` (no absolute
    /// floor above the subnormals).  At a subnormal level the miss is
    /// formed in arbitrary precision, since the tail as a double has as few
    /// bits as the level (the mixture `¼ Exp(1) + ¾ Exp(3)` reads its tail
    /// as `5e-324` anywhere in `(742.65, 743.75)`, and a draft of
    /// `isf_f64(5e-324)` answered `743.029` for `743.0538`).  A probe of the
    /// tail is
    /// [`cdf_on_support`](Self::cdf_on_support) /
    /// [`sf_on_support`](Self::sf_on_support) at the numeric point, which
    /// take the family's non-cancelling form in a far tail (not the
    /// whole-line forms, whose `eval` would fold the exact value).  The
    /// classic CDF, compiled to `f64` where every node has a kernel, only
    /// supplies a starting estimate; it is `1 − S` rounded next to 1 and
    /// `F` with an absolute error of order `ε` next to 0.
    ///
    /// 0.28 bracketed and solved `F_classic(x) − p` to an absolute `2·10⁻¹²`:
    /// near `p = 1` the rounded CDF put the root anywhere it reads 1
    /// (`2·T₃ + 1` at `1 − 2⁻⁵³`: `524287`, whose tail is `6.1·10⁻¹⁷`), and
    /// small quantiles were decided to that absolute width (the minimum of
    /// five `Exp(1)` at `10⁻¹²`: `0`, truly `2·10⁻¹³`).
    fn continuous_quantile_f64(
        &self,
        level: Level,
        support: &Support,
    ) -> Result<f64, SymplexError> {
        // A tail may still fold to a number at one point (`F(0) = ½` for a
        // Student t of any ν), but not along the search.  A transformed
        // law's map is an expression in its own (bound) variable: only a
        // second symbol in it is a parameter (up to 0.56 every `transformed`
        // distribution refused, "the parameter map is symbolic").
        if let Some((name, _)) = self.parameters().into_iter().find(|(name, e)| {
            let free = e.free_symbols().len();
            if *name == "map" { free > 1 } else { free > 0 }
        }) {
            return Err(SymplexError::unevaluable(format!(
                "quantile_f64: the parameter {name} is symbolic"
            )));
        }
        let ctx = self.context();
        // The hull of the pieces (one interval, or a mixture's several).
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for piece in support.pieces() {
            let (a, b) = match piece {
                Piece::Interval(iv) => (lattice_end(&iv.lower)?, lattice_end(&iv.upper)?),
                Piece::Point(v) => {
                    let v = v.eval_f64()?;
                    (v, v)
                }
            };
            lo = lo.min(a);
            hi = hi.max(b);
        }
        if support.is_empty() || lo.is_nan() || hi.is_nan() {
            return Err(SymplexError::computation_failed(
                "quantile_f64",
                "unsupported support shape",
            ));
        }
        // The level's tail at a numeric point, as a relative miss that
        // increases with `v`: `(F − p)/p` or `(q − S)/q`.  At or beyond an
        // end of the hull `F` is 0 or 1.  (Clamped to the finite doubles:
        // `1/q` overflows for a subnormal `q`.)
        let (lvl, sign) = match level {
            Level::Lower(p) => (p, 1.0),
            Level::Upper(q) => (q, -1.0),
        };
        let subnormal = lvl < f64::MIN_POSITIVE;
        let lvl_ex = ctx.from_f64(lvl)?;
        let g = |v: f64| -> f64 {
            let miss = if v.is_nan() {
                f64::NAN
            } else if v <= lo || v >= hi {
                let below = v <= lo;
                let t = match level {
                    Level::Lower(_) => f64::from(u8::from(!below)),
                    Level::Upper(_) => f64::from(u8::from(below)),
                };
                (t - lvl) / lvl
            } else {
                let Ok(at) = ctx.from_f64(v) else {
                    return f64::NAN;
                };
                let tail = match level {
                    Level::Lower(_) => self.cdf_on_support(&at),
                    Level::Upper(_) => self.sf_on_support(&at),
                };
                if subnormal {
                    ((tail - &lvl_ex) / &lvl_ex).eval_f64().unwrap_or(f64::NAN)
                } else {
                    (tail.eval_f64().unwrap_or(f64::NAN) - lvl) / lvl
                }
            };
            (sign * miss).clamp(-f64::MAX, f64::MAX)
        };
        // What the search has learnt of `g`: every probe inside the hull
        // and its value.  A point probed before is not evaluated again, and
        // because `g` increases with the point a probe also tells
        // - the value beyond a probe where the tail has vanished against
        //   the level (a miss of exactly −1: the tail only shrinks further),
        // - the sign beyond a probe that misses the level (a certified
        //   tail rounds in the order of its values), for the steps that
        //   use nothing but the sign.
        // (0.60.1 as first drafted evaluated every probe: the far probes of
        // the hull took seconds, see `NEAR_FIRST_STEP`.)
        let seen = std::cell::RefCell::new(Vec::<(f64, f64)>::new());
        let vanished = -sign;
        let recall = |v: f64, sign_only: bool| -> Option<f64> {
            let memo = seen.borrow();
            if let Some(&(_, gc)) = memo.iter().find(|(c, _)| *c == v) {
                return Some(gc);
            }
            memo.iter().find_map(|&(c, gc)| {
                let beyond = (gc < 0.0 && v < c) || (gc > 0.0 && v > c);
                if !beyond {
                    None
                } else if gc == vanished {
                    Some(gc)
                } else if sign_only {
                    Some(gc.signum())
                } else {
                    None
                }
            })
        };
        // The value of `g` (the ends of the hull and beyond cost nothing).
        let probe = |v: f64| -> f64 {
            if !(v > lo && v < hi) {
                return g(v);
            }
            if let Some(gv) = recall(v, false) {
                return gv;
            }
            let gv = g(v);
            if !gv.is_nan() {
                seen.borrow_mut().push((v, gv));
            }
            gv
        };
        // A number with the sign of `g` (its value where that is known).
        let side = |v: f64| -> f64 {
            if v > lo
                && v < hi
                && let Some(gv) = recall(v, true)
            {
                return gv;
            }
            probe(v)
        };
        // With an estimate (for an order statistic the parent's quantile at
        // the transformed level, else the root of the classic CDF in
        // doubles) the bracket is grown around it; without one it is the hull, after a
        // few probes near the start of 0.60 that spare the far ones.  As
        // in 0.60, a start at which the tail meets the level exactly is the
        // answer (the median 0 of a symmetric law: the search over the hull
        // ended at another float whose tail rounds to the level, `2·10⁻¹⁷`
        // for a Student t, `10³⁰⁷` for the cube of a wide triangular law).
        let inside = |v: &f64| v.is_finite() && *v > lo && *v < hi;
        let by_parent = self
            .downcast_ref::<super::order::OrderStatistic>()
            .and_then(|d| d.inner.quantile_at(d.parent_level(level)?).ok())
            .filter(inside)
            .map(|s| (s, PARENT_FIRST_STEP));
        let x0 = by_parent.or_else(|| {
            self.classic_quantile_estimate(level.lower_f64(), lo, hi)
                .filter(inside)
                .map(|s| (s, 2.0_f64.powi(-26)))
        });
        let (mut a, mut b) = match x0 {
            Some((s, first)) => grow_bracket(
                &probe,
                s,
                lo,
                hi,
                first,
                BRACKET_PLAIN_STEPS,
                BRACKET_MAX_STEPS,
            )?,
            None => {
                let near = hull_start(lo, hi).map(|s| {
                    grow_bracket(
                        &probe,
                        s,
                        lo,
                        hi,
                        NEAR_FIRST_STEP,
                        NEAR_PLAIN_STEPS,
                        NEAR_MAX_STEPS,
                    )
                });
                match near {
                    Some(Ok((a, b))) if a == b => (a, b),
                    _ => hull_bracket(&side, lo, hi)?,
                }
            }
        };
        if a == b {
            return Ok(a);
        }
        // A bracket that reaches an end of the hull: the level may be met
        // only within one float of that end (a truncation point whose own
        // tail is far below the level's resolution there), which a search
        // would find by fifty bisections.  One probe at the float next to
        // the end decides it; otherwise that float is the tighter end.
        if b == hi && hi.is_finite() && hi.next_down() > a {
            let inner = hi.next_down();
            let (gi, gh) = (side(inner), g(hi));
            if gi < 0.0 {
                return Ok(if gi.abs() < gh.abs() { inner } else { hi });
            }
            if !gi.is_nan() {
                b = inner;
            }
        }
        if a == lo && lo.is_finite() && lo.next_up() < b {
            let inner = lo.next_up();
            let (gi, gl) = (side(inner), g(lo));
            if gi > 0.0 {
                return Ok(if gi.abs() < gl.abs() { inner } else { lo });
            }
            if !gi.is_nan() {
                a = inner;
            }
        }
        let (a, b) = narrow_bracket(&side, a, b)?;
        // The absolute tolerance is the spacing of the subnormals: among the
        // smallest doubles the relative one is below it.  (Up to 0.60.1 it
        // was the least normal double, as wide as that whole range: quantiles
        // near `10⁻³⁰⁸` missed their level by 1 to 75 %.)
        let opts = crate::domains::optimize::RootOpts {
            xtol: f64::from_bits(1),
            rtol: 4.0 * f64::EPSILON,
            max_iter: QUANTILE_ROOT_STEPS,
        };
        crate::domains::optimize::brent_root_steps(probe, a, b, &opts)
            .map_err(|e| SymplexError::computation_failed("quantile_f64", e.to_string()))
    }

    /// A starting point for [`continuous_quantile_f64`]: the root of the
    /// classic CDF compiled to `f64`, when it compiles and brackets `p` on
    /// `[lo, hi]` (grown from a finite end, or from `±1`).  Only an
    /// estimate: see there.
    ///
    /// [`continuous_quantile_f64`]: Self::continuous_quantile_f64
    fn classic_quantile_estimate(&self, p: f64, lo: f64, hi: f64) -> Option<f64> {
        let x = self.fresh_var("x", &[]);
        let name = x.to_string();
        let compiled = self.cdf(&x).compile(&[name.as_str()]).ok()?;
        let g = |v: f64| compiled.call(&[v]) - p;
        let (mut a, mut b) = match (lo.is_finite(), hi.is_finite()) {
            (true, true) => (lo, hi),
            (true, false) => (lo, lo + 1.0),
            (false, true) => (hi - 1.0, hi),
            (false, false) => (-1.0, 1.0),
        };
        let mut step = 1.0;
        for _ in 0..1100 {
            let (ga, gb) = (g(a), g(b));
            if ga <= 0.0 && gb >= 0.0 {
                let opts = crate::domains::optimize::RootOpts {
                    xtol: f64::MIN_POSITIVE,
                    ..Default::default()
                };
                return crate::domains::optimize::brent_root_steps(g, a, b, &opts)
                    .ok()
                    .filter(|v| v.is_finite());
            }
            if (lo.is_finite() && ga > 0.0) || (hi.is_finite() && gb < 0.0) || ga.is_nan() {
                return None;
            }
            step *= 2.0;
            if ga > 0.0 {
                a -= step;
            }
            if gb < 0.0 {
                b += step;
            }
            if !(a.is_finite() && b.is_finite()) {
                return None;
            }
        }
        None
    }

    /// [`quantile_f64`](Self::quantile_f64) / [`isf_f64`](Self::isf_f64)
    /// through the `f64` kernel [`numdist`](super::numdist) for the eight
    /// families it covers (its `ppf` for `Level::Lower(p)`, its `isf` for
    /// `Level::Upper(q)`), when every parameter is numeric; `None` leaves
    /// it to the generic route.  The level goes to the lattice kernels as
    /// given: their inversion already decides `F(k) ≥ p` / `S(k) ≤ q` on
    /// the smaller tail.  (0.27 subtracted an
    /// absolute slack of `10⁻¹²` from `p`, which turned every level below
    /// `10⁻¹²` into the smallest normal double and every level within
    /// `10⁻¹²` of `1` into a smaller one: `poisson(10⁶)` at `10⁻¹³` gave
    /// 962716 and `poisson(7/3)` at `1 − 2⁻⁵³` gave 20, for 992660 and 24.)
    fn kernel_quantile_f64(&self, level: Level) -> Option<Result<f64, SymplexError>> {
        use super::continuous::{Beta, ChiSquared, FDistribution, Gamma, Normal, StudentT};
        use super::discrete::{Binomial, Poisson};
        use super::numdist;
        let num = |e: &Ex| -> Option<f64> {
            if e.free_symbols().is_empty() {
                crate::base::budget::deciding(|| e.eval_f64())
                    .ok()
                    .filter(|v| v.is_finite())
            } else {
                None
            }
        };
        if let Some(d) = self.downcast_ref::<Normal>() {
            let (mean, std) = (num(&d.mean)?, num(&d.std)?);
            if std <= 0.0 {
                return None;
            }
            let z = level.pick(numdist::norm::ppf, numdist::norm::isf);
            return Some(z.map(|z| mean + std * z));
        }
        if let Some(d) = self.downcast_ref::<StudentT>() {
            let dof = num(&d.dof)?;
            return Some(level.pick(|p| numdist::t::ppf(p, dof), |q| numdist::t::isf(q, dof)));
        }
        if let Some(d) = self.downcast_ref::<ChiSquared>() {
            let dof = num(&d.dof)?;
            return Some(level.pick(
                |p| numdist::chi2::ppf(p, dof),
                |q| numdist::chi2::isf(q, dof),
            ));
        }
        if let Some(d) = self.downcast_ref::<FDistribution>() {
            let (d1, d2) = (num(&d.d1)?, num(&d.d2)?);
            return Some(level.pick(
                |p| numdist::f::ppf(p, d1, d2),
                |q| numdist::f::isf(q, d1, d2),
            ));
        }
        if let Some(d) = self.downcast_ref::<Beta>() {
            let (a, b) = (num(&d.alpha)?, num(&d.beta)?);
            return Some(level.pick(
                |p| numdist::beta::ppf(p, a, b),
                |q| numdist::beta::isf(q, a, b),
            ));
        }
        if let Some(d) = self.downcast_ref::<Gamma>() {
            let (shape, scale) = (num(&d.shape)?, num(&d.scale)?);
            return Some(level.pick(
                |p| numdist::gamma::ppf(p, shape, scale),
                |q| numdist::gamma::isf(q, shape, scale),
            ));
        }
        if let Some(d) = self.downcast_ref::<Binomial>() {
            // `n` must be an integer, decided exactly: an `f64` reading takes
            // `10 + 10⁻²⁰` for `10` (up to 0.54 `n.fract() != 0.0` decided it).
            let exact_n = d.n.eval().as_rational().filter(|n| n.is_integer())?;
            let (n, prob) = (num(&d.n)?, num(&d.p)?);
            // Past 2⁵³ the double may not be `n` (`2⁵³ + 1` reads `2⁵³`, which the
            // kernel accepts): its own refusal, for every `n` it cannot represent.
            if super::data::Q::from_float(n).as_ref() != Some(&exact_n) {
                return Some(Err(SymplexError::invalid_argument(
                    "quantile_f64",
                    format!("n = {exact_n} is not exactly representable as f64 (above 2^53)"),
                )));
            }
            // A `p` next to 1 whose double has lost the digits of `1 − p`
            // (`1 − 10⁻¹⁸` rounds to `1.0`): the kernel would invert another
            // distribution, so the exact search decides (up to 0.56
            // `Binomial(10, 1 − 10⁻¹⁸).quantile_f64(1e-20)` was 10, truly 9).
            // Float evidence: an f64 comparison that only picks the route.
            let q_exact = (self.context().one() - &d.p).eval_f64().ok()?;
            if ((1.0 - prob) - q_exact).abs() > q_exact * KERNEL_TIE_BAND {
                return None;
            }
            let k = level.pick(
                |p| numdist::binom::ppf(p, n, prob),
                |q| numdist::binom::isf(q, n, prob),
            );
            return Some(k.and_then(|k| {
                self.settle_kernel_tie(
                    level,
                    k,
                    |j| numdist::binom::cdf(j, n, prob),
                    |j| numdist::binom::sf(j, n, prob),
                    n,
                )
            }));
        }
        if let Some(d) = self.downcast_ref::<Poisson>() {
            let rate = num(&d.rate)?;
            let k = level.pick(
                |p| numdist::poisson::ppf(p, rate),
                |q| numdist::poisson::isf(q, rate),
            );
            return Some(k.and_then(|k| {
                self.settle_kernel_tie(
                    level,
                    k,
                    |j| numdist::poisson::cdf(j, rate),
                    |j| numdist::poisson::sf(j, rate),
                    f64::INFINITY,
                )
            }));
        }
        // `aX + b` of a density: the inner quantile at the same level
        // (`a > 0`), or at the reflected one (`a < 0`: `P(aX + b ≤ x) =
        // P(X ≥ (x − b)/a)`, the inner upper quantile at `p`) — at the level
        // itself, never at the rounded `1 − p`.  A lattice reflection is
        // left to the lattice route (see `Affine::quantile`).
        if let Some(d) = self.downcast_ref::<super::wrappers::Affine>()
            && d.inner.kind() == Kind::Continuous
        {
            let (a, b) = (num(&d.a)?, num(&d.b)?);
            let at = if d.increasing {
                level
            } else {
                level.reflected()
            };
            return Some(d.inner.quantile_at(at).map(|x| a * x + b));
        }
        None
    }

    /// The answer `k` of a lattice kernel (`numdist`'s binomial and Poisson
    /// inversions on `0..=hi`), which decided the tails at `k` and `k − 1`
    /// in `f64`, for the parameters rounded to doubles: where either lies
    /// within `2⁻³⁰` of the level (the rounding of `p` moves `F` by about
    /// `n·ε`), the exact search from `k` decides instead (two exact probes
    /// when `k` is right).  Up to 0.56 a level that a jump of `F` matches to
    /// rounding was decided in `f64`: `Binomial(100, 999/1000)` has
    /// `F(0) = 10⁻³⁰⁰` exactly, the double nearest `1e-300` lies above it
    /// (the kernel's `F(0)`, for `p = 0.999` rounded, lies above both), and
    /// `quantile_f64(1e-300)` was `0`, not `1`.
    fn settle_kernel_tie(
        &self,
        level: Level,
        k: f64,
        cdf: impl Fn(f64) -> f64,
        sf: impl Fn(f64) -> f64,
        hi: f64,
    ) -> Result<f64, SymplexError> {
        let near = level.nearest();
        let tail = |j: f64| match near {
            Level::Lower(_) => cdf(j),
            Level::Upper(_) => sf(j),
        };
        let lvl = match near {
            Level::Lower(p) | Level::Upper(p) => p,
        };
        // Float evidence: an f64 band that only chooses between the kernel's
        // answer and the exact search, which agree whenever the kernel is right.
        let undecided = |j: f64| {
            j >= 0.0 && {
                let t = tail(j);
                !(t.is_finite() && lvl >= f64::MIN_POSITIVE)
                    || (t / lvl - 1.0).abs() <= KERNEL_TIE_BAND
            }
        };
        if undecided(k) || undecided(k - 1.0) {
            return self.lattice_search(near, k, 0.0, hi);
        }
        Ok(k)
    }

    /// [`quantile_f64`](Self::quantile_f64) / [`isf_f64`](Self::isf_f64)
    /// on a discrete support: the smallest atom whose tail has crossed the
    /// level (see there), decided on its [`nearest`](Level::nearest) tail.
    /// Nothing symbolic is built for the whole line: a CDF with a symbolic
    /// argument is a `Sum` for a family without a closed form, and closing
    /// it (`Hypergeometric`) took seconds.
    fn discrete_quantile_f64(&self, asked: Level, support: &Support) -> Result<f64, SymplexError> {
        let level = asked.nearest();
        if let Some(values) = support.as_points() {
            return self.table_quantile_f64(level, &values);
        }
        let lattice = support.normalize_lattice();
        let Some(iv) = lattice.as_interval() else {
            return self.pieces_quantile_f64(level, &lattice);
        };
        let (lo, hi) = (lattice_end(&iv.lower)?, lattice_end(&iv.upper)?);
        // A mixture: its tails are the weighted tails of its components at
        // each probe.  Up to 0.60.1 the question "is there a closed form?"
        // below built the mixture's CDF at a symbol first, a symbolic
        // summation per component without one (0.95 s of every quantile of
        // `½ Hypergeometric(10, 6, 4) + ½ NegativeBinomial(36, ½)`).
        if let Some(mixture) = self.downcast_ref::<super::wrappers::Mixture>() {
            return self.mixture_lattice_quantile(mixture, asked, level, lo, hi);
        }
        // A hypergeometric law within the bounds of its exact sums, itself
        // or truncated to `lo..=hi`: its integer terms decide in one or
        // two passes (see `exact_quantile`).
        let hypergeometric = self
            .downcast_ref::<super::discrete::Hypergeometric>()
            .or_else(|| {
                self.downcast_ref::<super::wrappers::Truncated>()
                    .and_then(|t| t.inner.downcast_ref::<super::discrete::Hypergeometric>())
            });
        if let Some(h) = hypergeometric {
            let (Level::Lower(at) | Level::Upper(at)) = level;
            if let Some(k) = h.exact_quantile(at, matches!(level, Level::Upper(_)), lo, hi) {
                return Ok(k);
            }
        }
        let probe = self.fresh_var("x", &[]);
        let closed = self.0.cdf(&probe).is_some()
            || (matches!(level, Level::Upper(_)) && self.0.sf(&probe).is_some());
        if closed {
            let k0 = self.lattice_guess(asked, level, lo, hi)?;
            return self.lattice_search(level, k0, lo, hi);
        }
        // The masses of the family by their recurrence, where it has one
        // (no overflow, no exact mass): see `family_guess`.
        if let Some(k0) = self.family_guess(level, lo, hi) {
            return self.lattice_search(level, k0, lo, hi);
        }
        // No closed form: the walk of the compiled mass function guesses,
        // and the search decides each probe on the summed CDF (exact; two
        // probes when the guess is right).  Up to 0.56 the walk decided
        // alone, in `f64`: the compiled masses of `Hypergeometric(10²⁰,
        // 5.6·10¹⁹, 17)` overflowed (`C(10²⁰, 17)` is `∞`, a mass `x/∞ = 0`),
        // the walk summed zeros to the end of the support, and the quantile
        // at `p = 3/998` was `17` (truly `4`).
        let k0 = match self.lattice_walk(level, lo, hi)? {
            Some(k) => k,
            None => self.mean_f64().unwrap_or(f64::NAN),
        };
        self.lattice_search(level, k0, lo, hi)
    }

    /// The closed-form mean as a finite `f64`.
    fn mean_f64(&self) -> Option<f64> {
        self.0
            .mean()
            .and_then(|m| crate::base::budget::deciding(|| m.eval_f64()).ok())
            .filter(|v| v.is_finite())
    }

    /// Has the tail that `level` names, at the atom `x` of the support,
    /// crossed the level?  `F(x) ≥ p` or `S(x) ≤ q`, from
    /// [`cdf_on_support`](Self::cdf_on_support) /
    /// [`sf_on_support`](Self::sf_on_support) (the non-cancelling form in a
    /// far tail) and [`Level::crossed`].  Not the whole-line `cdf`/`sf`:
    /// their `eval` of the numeric value would fold the exact form once
    /// more (`1 − (1 − 10⁻¹⁵)¹⁰⁰⁰` is a 15 000-digit rational).
    fn tail_crossed(&self, level: Level, x: &Ex) -> Result<bool, SymplexError> {
        let tail = match level {
            Level::Lower(_) => self.cdf_on_support(x),
            // A mixture's upper tail is the weighted upper tails of its
            // components, each in its own non-cancelling form: no CDF of
            // the mixture is formed to ask whether `x` is far out.
            Level::Upper(_) if self.downcast_ref::<super::wrappers::Mixture>().is_some() => {
                self.0.sf(x).unwrap_or_else(|| self.sf_on_support(x))
            }
            Level::Upper(_) => self.sf_on_support(x),
        };
        match level.crossed(&tail) {
            // A truncated law's tail is built from the inner closed forms
            // as they are, and the evaluator can refuse one that the fold
            // of a numeric value puts into a form it evaluates (the
            // Poisson `Γ(k + 1, λ)/k!` at `k ≈ 4·10⁹`: "factorial …
            // overflows"; folded, a regularized incomplete gamma function).
            // The whole-line `cdf`/`sf` fold every numeric value; here only
            // a refused one is, since folding costs where the form is an
            // exact power.  Up to 0.60.1 every quantile of `Poisson(3974955008)`
            // truncated to `[0, 3974720536]` below the truncation point
            // was that refusal.
            Err(refusal) if self.downcast_ref::<super::wrappers::Truncated>().is_some() => {
                level.crossed(&tail.eval()).map_err(|_| refusal)
            }
            decided => decided,
        }
    }

    /// A guess of the quantile of a law truncated to the lattice `lo..=hi`
    /// from the quantile of the inner law: with `F`, `S` its tails,
    /// `P(X ≤ k | lo ≤ X ≤ hi) ≥ p` reads `F(k) ≥ F(lo − 1) + p·(F(hi) −
    /// F(lo − 1))` and `S(k) ≤ S(hi) + (1 − p)·(S(lo − 1) − S(hi))`; the
    /// smaller of the two inner levels is formed in `f64` and the inner
    /// law asked.  The rounding of the level makes it a guess only.
    fn truncated_guess(
        &self,
        truncated: &super::wrappers::Truncated,
        level: Level,
        lo: f64,
        hi: f64,
    ) -> Option<f64> {
        if !lo.is_finite() {
            return None;
        }
        let ctx = self.context();
        let inner = &truncated.inner;
        let value = |e: Ex| {
            crate::base::budget::deciding(|| e.eval_f64())
                .ok()
                .filter(|v| v.is_finite())
        };
        let below = ctx.from_f64(lo - 1.0).ok()?;
        let top = if hi.is_finite() {
            Some(ctx.from_f64(hi).ok()?)
        } else {
            None
        };
        // The share of the truncated law at or below the quantile.
        let share = match level {
            Level::Lower(p) => p,
            Level::Upper(q) => 1.0 - q,
        };
        let f_lo = value(inner.cdf(&below))?;
        let f_hi = match &top {
            Some(t) => value(inner.cdf(t))?,
            None => 1.0,
        };
        let lower = f_lo + share * (f_hi - f_lo);
        let inner_level = if lower <= 0.5 {
            Level::Lower(lower)
        } else {
            let s_lo = value(inner.sf(&below))?;
            let s_hi = match &top {
                Some(t) => value(inner.sf(t))?,
                None => 0.0,
            };
            let rest = match level {
                Level::Lower(p) => 1.0 - p,
                Level::Upper(q) => q,
            };
            Level::Upper(s_hi + rest * (s_lo - s_hi))
        };
        let (Level::Lower(at) | Level::Upper(at)) = inner_level;
        if !(at > 0.0 && at < 1.0) {
            return None;
        }
        let k = inner.quantile_at(inner_level).ok()?;
        k.is_finite().then(|| k.clamp(lo, hi))
    }

    /// [`discrete_quantile_f64`](Self::discrete_quantile_f64) of a mixture
    /// on the integer lattice `lo..=hi`.  With `kᵢ` the quantile of
    /// component `i` at the level asked, the mixture's quantile lies in
    /// `min kᵢ ..= max kᵢ`: at `max kᵢ` every component's tail has crossed
    /// the level, so their weighted mean has, and below `min kᵢ` none has.
    ///
    /// * First the guess of the walk of the compiled mass function, as up
    ///   to 0.60.1, and the search from it: the answer of a mixture of a
    ///   law near 0 and one near `10⁹` that lies next to 0 is found in two
    ///   probes (bisecting down from `10⁹` takes thirty, each with one
    ///   component far out in its tail, and the components' quantiles
    ///   cost more than the walk).
    /// * When the walk has no guess (the answer is beyond its 100,000
    ///   atoms, a mass overflows), the components are asked and their
    ///   bracket is bisected ([`bracket_bisect`](Self::bracket_bisect)).
    ///   Up to 0.60.1 the search then started at the mean: 0.6 s for
    ///   `⅓ NegativeBinomial(3, ⅓) + ⅔ NegativeBinomial(1000, 10⁻⁶)` at
    ///   `p = ½`, now 0.1 s.
    /// * Without a bracket (a component refuses, an end does not hold, a
    ///   probe is refused), the search of the whole lattice from the
    ///   mean, as up to 0.60.1.
    ///
    /// Every answer is decided by probes of the mixture's own exact
    /// weighted tails ([`tail_crossed`](Self::tail_crossed)).
    fn mixture_lattice_quantile(
        &self,
        mixture: &super::wrappers::Mixture,
        asked: Level,
        level: Level,
        lo: f64,
        hi: f64,
    ) -> Result<f64, SymplexError> {
        if let Ok(Some(k0)) = self.lattice_walk(level, lo, hi) {
            return self.lattice_search(level, k0, lo, hi);
        }
        let mut ends: Option<LatticeBracket> = None;
        for (_, component) in &mixture.components {
            match component.quantile_at(asked) {
                Ok(k) if k.is_finite() => {
                    ends = Some(match ends {
                        Some(b) => LatticeBracket {
                            first: b.first.min(k),
                            last: b.last.max(k),
                        },
                        None => LatticeBracket { first: k, last: k },
                    });
                }
                _ => {
                    ends = None;
                    break;
                }
            }
        }
        if let Some(b) = ends
            && lo <= hi
            && let Ok(Some(k)) = self.bracket_bisect(level, b, lo, hi)
        {
            return Ok(k);
        }
        self.lattice_search(level, self.mean_f64().unwrap_or(f64::NAN), lo, hi)
    }

    /// The smallest point of the lattice `lo..=hi` (`lo ≤ hi`) whose tail
    /// has crossed `level`, sought in `bracket`: its two ends are probed
    /// first — crossed at the last point, not crossed before the first
    /// one (or the first one is `lo`) — and `None` is returned when either
    /// does not hold; then bisection, each probe exact
    /// ([`tail_crossed`](Self::tail_crossed)).  A refused probe is the
    /// error.
    fn bracket_bisect(
        &self,
        level: Level,
        bracket: LatticeBracket,
        lo: f64,
        hi: f64,
    ) -> Result<Option<f64>, SymplexError> {
        let ctx = self.context();
        let crossed = |k: f64| ctx.from_f64(k).and_then(|kx| self.tail_crossed(level, &kx));
        let (first, last) = (bracket.first.clamp(lo, hi), bracket.last.clamp(lo, hi));
        let before = first - lattice_spacing(first);
        if !(crossed(last)? && (before < lo || !crossed(before)?)) {
            return Ok(None);
        }
        // Not crossed at `below` (or `below` is under the lattice), crossed
        // at `at`.
        let (mut below, mut at) = (before, last);
        for _ in 0..LATTICE_SEARCH_STEPS {
            let mid = (0.5 * (below + at)).floor();
            if at - below <= 1.0 || mid <= below || mid >= at {
                return Ok(Some(at));
            }
            if crossed(mid)? {
                at = mid;
            } else {
                below = mid;
            }
        }
        Err(SymplexError::computation_failed(
            "quantile_f64",
            "the lattice search did not end within its step bound",
        ))
    }

    /// The smallest lattice point of `lo..=hi` whose tail has crossed
    /// `level`, each probe decided exactly ([`tail_crossed`]), by a
    /// doubling search and bisection ([`lattice_bisect`]) from the
    /// guess `k0` (the first finite one of `k0`, `lo`, `hi`, `0`).
    ///
    /// [`tail_crossed`]: Self::tail_crossed
    fn lattice_search(&self, level: Level, k0: f64, lo: f64, hi: f64) -> Result<f64, SymplexError> {
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(SymplexError::computation_failed(
                "quantile_f64",
                format!("empty lattice {lo}..={hi}"),
            ));
        }
        let ctx = self.context();
        let failure = std::cell::RefCell::new(None);
        let crossed = |k: f64| match ctx.from_f64(k).and_then(|kx| self.tail_crossed(level, &kx)) {
            Ok(c) => Some(c),
            Err(e) => {
                failure.borrow_mut().get_or_insert(e);
                None
            }
        };
        let k0 = [k0, lo, hi]
            .into_iter()
            .find(|v| v.is_finite())
            .unwrap_or(0.0);
        lattice_bisect(crossed, k0, lo, hi).map_err(|e| failure.into_inner().unwrap_or(e))
    }

    /// The masses of the law as a recurrence in `f64` ([`MassRatio`]), for
    /// numeric parameters: a hypergeometric, negative binomial, geometric
    /// or Poisson law, and any of
    /// them truncated (the masses of a truncated law are those of the inner
    /// one up to a constant).  `None` otherwise.
    fn mass_ratio(&self) -> Option<MassRatio> {
        use super::discrete::{Geometric, Hypergeometric, NegativeBinomial, Poisson};
        let num = |e: &Ex| -> Option<f64> {
            if e.free_symbols().is_empty() {
                crate::base::budget::deciding(|| e.eval_f64())
                    .ok()
                    .filter(|v| v.is_finite())
            } else {
                None
            }
        };
        let ctx = self.context();
        let mut law = self;
        while let Some(t) = law.downcast_ref::<super::wrappers::Truncated>() {
            law = &t.inner;
        }
        if let Some(d) = law.downcast_ref::<Hypergeometric>() {
            let (population, successes, draws) =
                (num(&d.population)?, num(&d.successes)?, num(&d.draws)?);
            // Beyond 2⁵³ the doubles are not the counts: good enough for
            // a guess.
            let counts = population >= 1.0
                && (0.0..=population).contains(&successes)
                && (0.0..=population).contains(&draws);
            return counts.then_some(MassRatio::Hypergeometric {
                population,
                successes,
                draws,
            });
        }
        if let Some(d) = law.downcast_ref::<NegativeBinomial>() {
            let (r, p, fail) = (num(&d.r)?, num(&d.p)?, num(&(ctx.one() - &d.p))?);
            return (r > 0.0 && p > 0.0 && fail > 0.0).then_some(MassRatio::NegativeBinomial {
                r,
                p,
                fail,
            });
        }
        if let Some(d) = law.downcast_ref::<Geometric>() {
            // The trials to the first success: the failures before it
            // (`NegativeBinomial(1, p)`) plus one, the same ratio.
            let (p, fail) = (num(&d.p)?, num(&(ctx.one() - &d.p))?);
            return (p > 0.0 && fail > 0.0).then_some(MassRatio::NegativeBinomial {
                r: 1.0,
                p,
                fail,
            });
        }
        if let Some(d) = law.downcast_ref::<Poisson>() {
            let rate = num(&d.rate)?;
            return (rate > 0.0).then_some(MassRatio::Poisson { rate });
        }
        None
    }

    /// A starting point for [`lattice_search`](Self::lattice_search) from
    /// what the family is, in `f64` (only a guess: the search decides each
    /// probe exactly, and from a right guess needs two probes).
    ///
    /// * `Geometric(π)`: the closed form `⌈ln(1 − p)/ln(1 − π)⌉` (lower
    ///   level `p`), `⌈ln q/ln(1 − π)⌉` (upper level `q`).  Up to 0.60.1 the
    ///   search started at the mean and stepped by 1: at `π = 1/(25·10²⁵⁰)`
    ///   0.78 s (see [`lattice_bisect`] for the stride).
    /// * a law with a mass recurrence ([`mass_ratio`](Self::mass_ratio)):
    ///   [`anchored_walk`].  Up to 0.60.1 the compiled mass function was
    ///   walked from the end of the support; for `Hypergeometric(90000,
    ///   36562, 78750)` its binomials overflow, 64 masses were formed
    ///   exactly, and the search started at the mean (1.2 s at `p = 0.3`,
    ///   8.5 s at `q = 10⁻³⁰⁰`).
    /// * `NegativeBinomial(r, π)` beyond the walk: the quantile of
    ///   `Gamma(r, (1 − π)/π)`, its limit as `π → 0` (relative error of
    ///   order `π`).  `NegativeBinomial(21590, 1/(1.25·10¹⁸¹))` took
    ///   11.7 s from its mean (the probes were not counted; see
    ///   [`lattice_bisect`] for those the stride of 1 wasted).
    fn family_guess(&self, level: Level, lo: f64, hi: f64) -> Option<f64> {
        use super::discrete::{Geometric, NegativeBinomial};
        // An empty lattice has no guess (and `clamp` needs `lo ≤ hi`).
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return None;
        }
        if let Some(g) = self.downcast_ref::<Geometric>() {
            let ln_fail = (self.context().one() - &g.p).ln().eval_f64().ok()?;
            let ln_tail = match level {
                Level::Lower(p) => (-p).ln_1p(),
                Level::Upper(q) => q.ln(),
            };
            let k = (ln_tail / ln_fail).ceil();
            return k.is_finite().then(|| k.clamp(lo, hi));
        }
        let truncated = self.downcast_ref::<super::wrappers::Truncated>();
        let Some(ratio) = self.mass_ratio() else {
            return truncated.and_then(|t| self.truncated_guess(t, level, lo, hi));
        };
        if let Some(k) = anchored_walk(level, ratio, lo, hi) {
            return Some(k);
        }
        if let Some(t) = truncated {
            return self.truncated_guess(t, level, lo, hi);
        }
        if let MassRatio::NegativeBinomial { r, p, fail } = ratio
            && self.downcast_ref::<NegativeBinomial>().is_some()
        {
            let scale = fail / p;
            let k = level
                .pick(
                    |p| super::numdist::gamma::ppf(p, r, scale),
                    |q| super::numdist::gamma::isf(q, r, scale),
                )
                .ok()?;
            return k.is_finite().then(|| k.round().clamp(lo, hi));
        }
        None
    }

    /// A starting point for [`lattice_search`](Self::lattice_search): the
    /// closed-form quantile (`DiscreteUniform`) at the exact level asked,
    /// else a walk of the compiled mass function on the nearest tail
    /// `level`, else the mean; `NaN` when there is none.
    fn lattice_guess(
        &self,
        asked: Level,
        level: Level,
        lo: f64,
        hi: f64,
    ) -> Result<f64, SymplexError> {
        let ctx = self.context();
        if let Some(q) = self.0.quantile(&asked.lower_ex(&ctx)?)
            && let Ok(v) = q.eval_f64()
            && v.is_finite()
        {
            return Ok(v);
        }
        if let Some(k) = self.family_guess(level, lo, hi) {
            return Ok(k);
        }
        if let Ok(Some(k)) = self.lattice_walk(level, lo, hi) {
            return Ok(k);
        }
        Ok(self.mean_f64().unwrap_or(f64::NAN))
    }

    /// A guess for [`lattice_search`](Self::lattice_search), which decides
    /// exactly: walk the lattice `lo..=hi` accumulating the mass function,
    /// compiled to `f64`, from the end where the tail named by `level`
    /// starts, to the first point where it crosses — upward from a finite
    /// `lo` for `F(k) ≥ p`, downward from a finite `hi` for `S(k) ≤ q`;
    /// an upper level on a lattice unbounded above upward comparing `F(k)`
    /// with `1 − q` (stopped at `1 − 4·2⁻⁵²`).  A compiled mass that is
    /// not finite is evaluated exactly, at most `LATTICE_WALK_EXACT` times.
    /// Only a guess: a compiled mass may have lost every digit to an
    /// overflow inside it (`C(10²⁰, 17)/C(10²⁰, 17)` compiles to `∞/∞`,
    /// one of `10³⁰⁰/∞` to `0`).  `None` when the mass function does not
    /// compile, no direction applies, or the walk exceeds
    /// `LATTICE_WALK_LIMIT` atoms or `LATTICE_WALK_EXACT` exact masses.
    fn lattice_walk(&self, level: Level, lo: f64, hi: f64) -> Result<Option<f64>, SymplexError> {
        const LATTICE_WALK_LIMIT: usize = 100_000;
        const LATTICE_WALK_EXACT: usize = 64;
        let ctx = self.context();
        let k_var = self.fresh_var("k", &[]);
        let Some(compiled) = self
            .0
            .density(&k_var)
            .compile(&[k_var.to_string().as_str()])
            .ok()
        else {
            return Ok(None);
        };
        let exact_left = std::cell::Cell::new(LATTICE_WALK_EXACT);
        // `None`: the exact masses are used up.
        let pmf = |k: f64| -> Result<Option<f64>, SymplexError> {
            let v = compiled.call(&[k]);
            if v.is_finite() {
                return Ok(Some(v));
            }
            if exact_left.get() == 0 {
                return Ok(None);
            }
            exact_left.set(exact_left.get() - 1);
            Ok(Some(self.0.density(&ctx.from_f64(k)?).eval().eval_f64()?))
        };
        let decide = |t: f64| match level {
            Level::Lower(p) => t >= p,
            Level::Upper(q) => t <= q,
        };
        let mut acc = CompensatedSum::default();
        match level {
            Level::Lower(_) if lo.is_finite() => {
                let mut k = lo;
                for _ in 0..LATTICE_WALK_LIMIT {
                    let Some(m) = pmf(k)? else {
                        return Ok(None);
                    };
                    acc.add(m);
                    if decide(acc.value()) || k >= hi {
                        return Ok(Some(k));
                    }
                    k += 1.0;
                }
                Ok(None)
            }
            Level::Upper(_) if hi.is_finite() => {
                // S(hi) = 0 ≤ q; going down, S(k − 1) = S(k) + f(k).
                let mut k = hi;
                for _ in 0..LATTICE_WALK_LIMIT {
                    if k <= lo {
                        return Ok(Some(k));
                    }
                    let Some(m) = pmf(k)? else {
                        return Ok(None);
                    };
                    acc.add(m);
                    if !decide(acc.value()) {
                        return Ok(Some(k));
                    }
                    k -= 1.0;
                }
                Ok(None)
            }
            Level::Upper(q) if lo.is_finite() => {
                let target = (1.0 - q).min(1.0 - 4.0 * f64::EPSILON);
                let mut k = lo;
                for _ in 0..LATTICE_WALK_LIMIT {
                    let Some(m) = pmf(k)? else {
                        return Ok(None);
                    };
                    acc.add(m);
                    if acc.value() >= target {
                        return Ok(Some(k));
                    }
                    k += 1.0;
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    /// A distribution on listed values (a table, a mixture of tables): the
    /// smallest value whose tail has crossed `level`, the masses summed in
    /// `f64` from the end where the tail starts (from the bottom for
    /// `F ≥ p`, from the top for `S ≤ q`) and exactly wherever the sum lies
    /// within [`TIE_BAND`] of the level.  A value listed twice (a mixture's
    /// shared atom) carries its whole mass once.  (0.27 compared the sum
    /// from the bottom with `p − 10⁻¹²`.)
    fn table_quantile_f64(&self, level: Level, values: &[Ex]) -> Result<f64, SymplexError> {
        let table = self.downcast_ref::<super::discrete::Finite>();
        if let Some(t) = table
            && let Some(masses) = t.masses_in_order()
        {
            return Self::ordered_table_quantile_f64(level, t, masses);
        }
        // A value listed twice is found by its node (up to 0.57 by a scan of
        // the values before it: quadratic).
        let mut seen = std::collections::HashSet::with_capacity(values.len());
        let mut pts: Vec<(f64, Ex, f64)> = Vec::with_capacity(values.len());
        for v in values {
            if !seen.insert((v.ctx_id(), v.id())) {
                continue;
            }
            let mass = self.0.density(v).eval();
            let m = mass.eval_f64()?;
            let at = match table.and_then(|t| t.atom_f64(v)) {
                Some(at) => at,
                None => v.eval_f64()?,
            };
            pts.push((at, mass, m));
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let ctx = self.context();
        let exact_sum = |range: &[(f64, Ex, f64)]| -> Ex {
            range
                .iter()
                .fold(ctx.zero(), |acc, (_, mass, _)| acc + mass)
        };
        let mut acc = CompensatedSum::default();
        match level {
            Level::Lower(_) => {
                for (i, (v, _, m)) in pts.iter().enumerate() {
                    acc.add(*m);
                    let crossed = match level.crossed_f64(acc.value()) {
                        Truth::True => true,
                        Truth::False => false,
                        Truth::Unknown => level.crossed(&exact_sum(&pts[..=i]))?,
                    };
                    if crossed {
                        return Ok(*v);
                    }
                }
                Err(SymplexError::computation_failed(
                    "quantile_f64",
                    "the masses do not reach p",
                ))
            }
            Level::Upper(_) => {
                // S(v_last) = 0 ≤ q; going down, S(vᵢ) = S(vᵢ₊₁) + mᵢ₊₁.
                let Some(&(mut answer, _, _)) = pts.last() else {
                    return Err(SymplexError::computation_failed(
                        "quantile_f64",
                        "no values listed",
                    ));
                };
                for i in (1..pts.len()).rev() {
                    acc.add(pts[i].2);
                    let crossed = match level.crossed_f64(acc.value()) {
                        Truth::True => true,
                        Truth::False => false,
                        Truth::Unknown => level.crossed(&exact_sum(&pts[i..]))?,
                    };
                    if !crossed {
                        break;
                    }
                    answer = pts[i - 1].0;
                }
                Ok(answer)
            }
        }
    }

    /// [`table_quantile_f64`](Self::table_quantile_f64) for a table whose
    /// values are in a proved order (`masses`: the `f64` of the masses, the
    /// values taken in increasing order): the same sums and the same exact
    /// decision inside [`TIE_BAND`], by position.  Only the value that is
    /// the answer is evaluated.
    fn ordered_table_quantile_f64(
        level: Level,
        t: &super::discrete::Finite,
        masses: &[f64],
    ) -> Result<f64, SymplexError> {
        let fail = |why: &str| SymplexError::computation_failed("quantile_f64", why.to_string());
        let value = |j: usize| -> Result<f64, SymplexError> {
            t.value_in_order(j)
                .ok_or_else(|| fail("no values listed"))?
                .eval_f64()
        };
        let exact = |from: usize, to: usize| -> Result<Ex, SymplexError> {
            t.mass_between(from, to)
                .ok_or_else(|| fail("the table changed during the search"))
        };
        let n = masses.len();
        let mut acc = CompensatedSum::default();
        match level {
            Level::Lower(_) => {
                for (j, m) in masses.iter().enumerate() {
                    acc.add(*m);
                    let crossed = match level.crossed_f64(acc.value()) {
                        Truth::True => true,
                        Truth::False => false,
                        Truth::Unknown => level.crossed(&exact(0, j + 1)?)?,
                    };
                    if crossed {
                        return value(j);
                    }
                }
                Err(fail("the masses do not reach p"))
            }
            Level::Upper(_) => {
                // S(v_last) = 0 ≤ q; going down, S(vⱼ₋₁) = S(vⱼ) + mⱼ.
                let mut answer = n.checked_sub(1).ok_or_else(|| fail("no values listed"))?;
                for j in (1..n).rev() {
                    acc.add(masses[j]);
                    let crossed = match level.crossed_f64(acc.value()) {
                        Truth::True => true,
                        Truth::False => false,
                        Truth::Unknown => level.crossed(&exact(j, n)?)?,
                    };
                    if !crossed {
                        break;
                    }
                    answer = j - 1;
                }
                value(answer)
            }
        }
    }

    /// A discrete support of several pieces (a mixture of a lattice family
    /// and a table): the smallest crossing atom of each piece — a lattice
    /// interval searched as in [`lattice_search`](Self::lattice_search), a
    /// listed value decided directly — and the least of those.
    fn pieces_quantile_f64(&self, level: Level, lattice: &Support) -> Result<f64, SymplexError> {
        let mut best: Option<f64> = None;
        for piece in lattice.pieces() {
            let found = match piece {
                Piece::Point(v) => {
                    if self.tail_crossed(level, v)? {
                        Some(v.eval_f64()?)
                    } else {
                        None
                    }
                }
                Piece::Interval(iv) => {
                    let (a, b) = (lattice_end(&iv.lower)?, lattice_end(&iv.upper)?);
                    if b.is_finite() && !self.tail_crossed(level, &iv.upper)? {
                        None
                    } else {
                        Some(self.lattice_search(level, f64::NAN, a, b)?)
                    }
                }
            };
            if let Some(k) = found {
                best = Some(best.map_or(k, |b| b.min(k)));
            }
        }
        best.ok_or_else(|| {
            SymplexError::computation_failed("quantile_f64", "the masses do not reach p")
        })
    }

    /// Entropy in nats — differential (`−E[ln f(X)]`) for a continuous
    /// family, Shannon (`−Σ p ln p`) for a discrete one — the family's
    /// closed form when it has one, else the expectation of `−ln f` with
    /// the logarithm expanded (`ln(ab) → ln a + ln b`, `ln eᵘ → u`; the
    /// density is positive on the support).  SymPy: `entropy(X)`.
    pub fn entropy(&self) -> Ex {
        if let Some(nan) = self.no_law() {
            return nan;
        }
        if let Some(h) = self.0.entropy() {
            return h;
        }
        // A listed value of mass 0 adds nothing (`p ln p → 0`); the
        // expectation below would read `0·∞` there, a `nan` up to 0.60.1.
        // So for a table beside the integers of finite intervals.
        let support = self.support();
        let mixed = support.lists_values() && support.as_points().is_none();
        let values = if mixed {
            self.enumerate_lattice()
        } else {
            support.as_points()
        };
        if let Some(values) = values {
            let masses: Vec<Ex> = values.iter().map(|v| self.0.density(v).eval()).collect();
            let empty = |p: &Ex| Truth::from(p.is_zero()).is_true();
            if mixed || masses.iter().any(empty) {
                let mut acc = self.context().zero();
                for p in masses.iter().filter(|p| !empty(p)) {
                    acc += -(p * p.ln());
                }
                return acc.simplify();
            }
        }
        let x = self.fresh_var("x", &[]);
        let neg_log_density = (-self.0.density(&x).ln().expand_log()).simplify();
        self.expectation(&neg_log_density, &x)
    }

    // ── Expectations and probabilities ─────────────────────────────────

    /// `E[g(X)]` for an expression `g` in the symbol `x`: a polynomial `g`
    /// with `x`-free coefficients goes through the family's closed-form raw
    /// moments (exact and cheap); anything else is `g·density` integrated
    /// (continuous) or summed (discrete) over the support.  The result may
    /// contain an unevaluated `Integral` or `Sum` when the crate's
    /// integrator cannot close the form — check with
    /// [`has_unevaluated`](Ex::has_unevaluated).  A polynomial whose
    /// degree reaches the family's [`tail_orders`](Family::tail_orders) has
    /// the divergence of its leading term (`E[X² − X] = +∞` for a Cauchy).
    /// SymPy: `E(expr)`.
    pub fn expectation(&self, g: &Ex, x: &Ex) -> Ex {
        if let Some(nan) = self.no_law() {
            return nan;
        }
        if let Some(orders) = self.orders()
            && let Some((degree, lead)) = polynomial_lead(g, x)
            && degree > 0
        {
            let (l, r) = self.finite_in_tails(&orders, degree);
            if !matches!(l.and(r), Cond::Known(true)) {
                return match sign_of(&lead).to_ordering() {
                    Some(Ordering::Greater) => {
                        self.by_tails(degree, 1, Box::new(|| self.expectation_plain(g, x)))
                    }
                    Some(Ordering::Less) => {
                        self.by_tails(degree, -1, Box::new(|| self.expectation_plain(g, x)))
                    }
                    // A coefficient of unknown sign: the integral itself.
                    _ => self.integrate_over(&(g * self.0.density(x)), x, &self.support()),
                };
            }
        }
        if let Some(divergent) = self.divergence_by_growth(g, x) {
            return divergent;
        }
        self.expectation_plain(g, x)
    }

    /// `±∞` or NaN when `g` is not a polynomial and grows in a heavy tail
    /// at least like `|x|^r`, `r` that tail's numeric order (`|g|/|x|^r`
    /// has a positive or infinite limit there): `E[g(X)]` diverges.  The
    /// sign is `g`'s at that end; two divergent tails of opposite signs give
    /// NaN.  `None` when no tail is decided divergent.  Up to 0.45 such an
    /// integral went to quadrature, which returned a finite number:
    /// `E|X|` was `225.93` for a standard Cauchy and `E[√(1 + X²)]` for a
    /// t(1) `226.37`.
    fn divergence_by_growth(&self, g: &Ex, x: &Ex) -> Option<Ex> {
        let orders = self.orders()?;
        if !g.contains(x) || polynomial_lead(g, x).is_some() {
            return None;
        }
        let ctx = self.context();
        let support = self.support();
        let iv = support.as_interval()?;
        // Per end: `Some(None)` converges (or no tail), `Some(Some(s))`
        // diverges with the sign `s` of `g` there (0: unknown), `None`
        // undecided.
        let tail = |order: Option<&Ex>, end: &Ex| -> Option<Option<i64>> {
            if !(is_pos_inf(end) || is_neg_inf(end)) {
                return Some(None);
            }
            // A tail with every moment: polynomial growth converges.
            let r = order.cloned().unwrap_or_else(|| ctx.int(64));
            if !r.free_symbols().is_empty() {
                return None;
            }
            let growth = (g.abs() / x.abs().pow(&r)).limit(x, end);
            if Truth::from(growth.is_zero()).is_true() {
                return Some(None);
            }
            let diverges = growth == ctx.infinity() || sign_of(&growth).is_positive().is_true();
            if !diverges || order.is_none() {
                return None;
            }
            let at_end = g.limit(x, end);
            Some(Some(if at_end == ctx.infinity() {
                1
            } else if at_end == ctx.neg_infinity() {
                -1
            } else {
                match sign_of(&at_end).to_ordering() {
                    Some(Ordering::Greater) => 1,
                    Some(Ordering::Less) => -1,
                    _ => 0,
                }
            }))
        };
        let left = tail(orders.left.as_ref(), &iv.lower)?;
        let right = tail(orders.right.as_ref(), &iv.upper)?;
        let value = |s: i64| match s {
            1 => ctx.infinity(),
            -1 => ctx.neg_infinity(),
            _ => ctx.nan(),
        };
        match (left, right) {
            (None, None) => None,
            (Some(s), None) | (None, Some(s)) => Some(value(s)),
            (Some(a), Some(b)) => Some(if a == b { value(a) } else { ctx.nan() }),
        }
    }

    /// `E[g(X)]`, the tails unchecked: through the raw moments for a
    /// polynomial, else the integral or sum.
    fn expectation_plain(&self, g: &Ex, x: &Ex) -> Ex {
        if let Some(by_moments) = self.expectation_by_moments(g, x) {
            return by_moments;
        }
        if let Some(e) = self.expectation_by_components(g, x) {
            return e;
        }
        let integrand = g * self.0.density(x);
        self.integrate_over(&integrand, x, &self.live(self.support()))
    }

    /// `E[g(X)] = Σ wᵢ Eᵢ[g(X)]`, each component over its own values, for a
    /// mixture with a table, itself or truncated; `None` for any other law.
    fn expectation_by_components(&self, g: &Ex, x: &Ex) -> Option<Ex> {
        let mut law = self;
        while let Some(t) = law.downcast_ref::<super::wrappers::Truncated>() {
            law = &t.inner;
        }
        if !law
            .downcast_ref::<super::wrappers::Mixture>()?
            .lists_values()
        {
            return None;
        }
        self.expectation_over(g, x, &Support::reals(&self.context()))
            .ok()
    }

    /// `E[g(X)]` through the raw moments, when `g` is a polynomial in `x`
    /// and every needed moment has a closed form.
    fn expectation_by_moments(&self, g: &Ex, x: &Ex) -> Option<Ex> {
        let poly = Poly::new(&g.expand(), &[x])?;
        let mut acc = self.context().zero();
        for (exps, coeff) in poly.terms() {
            let n = *exps.first()?;
            let m = if n == 0 {
                self.context().one()
            } else {
                self.0.raw_moment(n)?
            };
            acc += coeff * m;
        }
        Some(acc.simplify())
    }

    /// `P(X ∈ region)` for a region of the line (an event's set, from
    /// [`RandomVariable::probability`](super::RandomVariable::probability)
    /// or built directly with [`Support`]'s constructors): the region is
    /// clipped to the support piece by piece, and each piece is measured
    /// through the closed-form CDF when the family has one, else by exact
    /// integration / summation.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::stats::{Distribution, Support};
    ///
    /// let ctx = Context::new();
    /// let y = Distribution::binomial(ctx.int(5), ctx.rational(1, 3));
    /// // P(Y > 2) = P(Y ∈ (2, ∞)) = 17/81
    /// let region = Support::from_pieces(
    ///     symplex::stats::Kind::Continuous,
    ///     vec![symplex::stats::Piece::Interval(Interval::open(ctx.int(2), ctx.infinity()))],
    /// );
    /// assert_eq!(y.probability_of(&region)?, ctx.rational(17, 81));
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`SymplexError::NotImplemented`] when a point's membership in the
    /// support cannot be decided (symbolic table values).
    pub fn probability_of(&self, region: &Support) -> Result<Ex, SymplexError> {
        self.require_law()?;
        if let Some(direct) = self.0.probability_of(region) {
            return direct;
        }
        let ctx = self.context();
        let support = self.support();
        let clipped = support.intersect(region).ok_or_else(|| {
            not_implemented(format!(
                "probability on {support}: cannot decide which listed values lie in {region}"
            ))
        })?;
        let mut total = ctx.zero();
        // Beside listed values the tails at the ends of an interval count the
        // values inside it as well, which are pieces of their own: each
        // integer by its mass there.
        let mixed = support.lists_values();
        for piece in clipped.pieces() {
            total += match piece {
                Piece::Interval(iv) if mixed => self.interval_mass_beside(iv, &clipped)?,
                Piece::Interval(iv) => self.interval_mass(iv, &support),
                Piece::Point(v) => match support.kind() {
                    Kind::Continuous => ctx.zero(),
                    Kind::Discrete => self.0.density(v).eval(),
                },
            };
        }
        Ok(total.simplify())
    }

    /// The mass of the integers of `iv`, a piece of the clipped support
    /// `clipped` of a law that lists values beside the lattice: `P(lo ≤ X ≤
    /// hi)` from the tails, less the masses of the listed values between.  Up
    /// to 0.60.1 those were counted twice: `P(−3 ≤ −X ≤ −1)` was 11/12 for 3/4
    /// for the mixture ½ DiscreteUniform(1, 3) + ½ {5/2: ½, 8: ½}.
    fn interval_mass_beside(
        &self,
        iv: &Interval<Ex>,
        clipped: &Support,
    ) -> Result<Ex, SymplexError> {
        let (lo, hi) = (&iv.lower, &iv.upper);
        let mut mass = if is_pos_inf(hi) {
            self.mass_above(lo)
        } else {
            self.mass_below(lo)
                .map(|below| self.cdf_on_support(hi) - below)
        }
        .ok_or_else(|| {
            not_implemented(format!(
                "probability on {}: no closed distribution function",
                self.support()
            ))
        })?;
        for piece in clipped.pieces() {
            let Piece::Point(v) = piece else { continue };
            match interval_contains(iv, v) {
                Truth::True => mass -= self.0.density(v),
                Truth::False => {}
                Truth::Unknown => {
                    return Err(not_implemented(format!(
                        "probability on {}: cannot decide whether `{v}` lies between {lo} and {hi}",
                        self.support()
                    )));
                }
            }
        }
        Ok(mass.simplify())
    }

    /// `P(X ∈ iv)` for an interval already clipped to the support.  The
    /// interval's openness plays no part here: on the lattice it has been
    /// folded into integer ends by `normalize_lattice`, and a continuous
    /// distribution puts no mass on an endpoint.
    fn interval_mass(&self, iv: &Interval<Ex>, support: &Support) -> Ex {
        let ctx = self.context();
        let (lo, hi) = (&iv.lower, &iv.upper);
        // A density puts no mass on a single point (`X ≤ 0` clipped to
        // `[0, ∞)` is `[0, 0]`, where a closed form need not fold: `Φ(ln 0)`).
        if support.kind() == Kind::Continuous && Truth::from((hi - lo).is_zero()).is_true() {
            return ctx.zero();
        }
        // F at the support's own upper end is 1 by definition (the closed
        // form need not fold there); `mass_below` does the same at the
        // lower end.
        let at_upper_end = is_pos_inf(hi)
            || support
                .as_interval()
                .is_some_and(|s| Truth::from((hi - &s.upper).is_zero()).is_true());
        let probe = self.fresh_var("t", &[lo, hi]);
        let has_cdf = self.0.cdf(&probe).is_some();
        let has_sf = self.0.sf(&probe).is_some();
        // Up to the support's upper end: `P(X ≥ lo)` directly, the survival
        // function in the far upper tail (`1 − F` evaluates to `0` there).
        if at_upper_end
            && (has_cdf || has_sf)
            && let Some(above) = self.mass_above(lo)
        {
            return above.simplify();
        }
        if has_cdf {
            // An interval in the far upper tail: `P(X ≥ lo) − P(X > hi)`,
            // two survival functions, instead of `F(hi) − F(lo⁻)`, two
            // numbers next to `1`.  `hi` is an integer after lattice
            // normalisation, so on either kind `P(X > hi)` is `S(hi)`.
            if has_sf
                && self.in_far_upper_tail(lo)
                && let Some(above) = self.mass_above(lo)
            {
                return (above - self.sf_on_support(hi)).simplify();
            }
            // Otherwise `F(hi) − F(lo⁻)`, each in its non-cancelling form.
            if let Some(below) = self.mass_below(lo) {
                return (self.cdf_on_support(hi) - below).simplify();
            }
        }
        let t = probe;
        let dens = self.0.density(&t);
        support.accumulate(&dens, &t, lo, hi).simplify()
    }

    /// `E[g(X)·1_{X ∈ region}]` for `g` in the symbol `x`: `g·density`
    /// over the support clipped to the region — the numerator of a
    /// conditional expectation.
    ///
    /// # Errors
    ///
    /// As [`probability_of`](Self::probability_of).
    pub fn expectation_over(&self, g: &Ex, x: &Ex, region: &Support) -> Result<Ex, SymplexError> {
        self.require_law()?;
        if let Some(direct) = self.0.expectation_over(g, x, region) {
            return direct;
        }
        let support = self.support();
        let clipped = support.intersect(region).ok_or_else(|| {
            not_implemented(format!(
                "expectation on {support}: cannot decide which listed values lie in {region}"
            ))
        })?;
        let integrand = g * self.0.density(x);
        Ok(self.integrate_over(&integrand, x, &self.live(clipped)))
    }

    /// `region`, a part of the support, without the listed values of
    /// probability 0: they add nothing to an expectation, whatever `g` is
    /// there (`E[1/X]` of the table {0: 0, 1: 1} is 1; up to 0.60.1 `0·∞`, a
    /// `nan`).
    fn live(&self, region: Support) -> Support {
        if !region.lists_values() {
            return region;
        }
        let zero = self.context().zero();
        let pieces = region
            .pieces()
            .iter()
            .filter(|p| match p {
                Piece::Point(v) => self.0.density(v) != zero,
                Piece::Interval(_) => true,
            })
            .cloned()
            .collect();
        Support::from_pieces(region.kind(), pieces)
    }

    /// Integrate (continuous) or sum (discrete) an expression in `x` over
    /// every piece of `region`.  The integrand is simplified first so that
    /// products such as `eˣ · e^{−x²/2}` reach the integrator as one
    /// exponential; when that leaves an unevaluated `Integral`/`Sum` the
    /// expanded integrand is tried (`x·(1 − e^{−λx})·e^{−λx}`, the mean of
    /// a maximum of exponentials, closes term by term).
    pub(crate) fn integrate_over(&self, integrand: &Ex, x: &Ex, region: &Support) -> Ex {
        let ctx = self.context();
        let integrand = integrand.simplify();
        // Integer ends for a lattice region (open ends moved inwards).
        let region = region.normalize_lattice();
        let over = |iv: &Interval<Ex>, f: &Ex| region.accumulate(f, x, &iv.lower, &iv.upper);
        let mut acc = ctx.zero();
        for piece in region.pieces() {
            acc += match piece {
                Piece::Interval(iv) => {
                    let first = over(iv, &integrand);
                    if first.has_unevaluated() {
                        let expanded = integrand.expand();
                        if expanded != integrand {
                            let second = over(iv, &expanded);
                            if !second.has_unevaluated() {
                                acc += second;
                                continue;
                            }
                        }
                    }
                    first
                }
                // The integrand at a listed value: for a table the mass
                // function is a `Piecewise`, which `eval` resolves.
                Piece::Point(v) => integrand.subs(x, v).eval(),
            };
        }
        acc.simplify()
    }

    // ── Sampling ───────────────────────────────────────────────────────

    /// `n` samples as `f64`: the family's own route when it has one, else
    /// inverse transform sampling through the closed-form quantile
    /// (continuous) or the cumulative sums of the mass function over a
    /// finite support (discrete).  Every built-in family has a route, each
    /// exact in distribution (see the [module docs](super)); a custom
    /// [`Family`] on an infinite lattice or without a quantile needs its
    /// own [`Family::sampler`].  Parameters must evaluate numerically.
    /// SymPy: `sample(X, size=n)`.
    ///
    /// ```
    /// use symplex::prelude::*;
    /// use symplex::stats::{Distribution, Rng};
    ///
    /// let ctx = Context::new();
    /// let g = Distribution::gamma(ctx.int(3), ctx.int(2));   // mean 6
    /// let s = g.sample(4000, &mut Rng::new(1))?;
    /// let mean = s.iter().sum::<f64>() / 4000.0;
    /// assert!((mean - 6.0).abs() < 0.3);
    /// # Ok::<(), SymplexError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`SymplexError::NotImplemented`] if the family has no route;
    /// [`SymplexError::Unevaluable`] if a parameter is symbolic;
    /// [`SymplexError::InvalidArgument`] if a numeric parameter is outside
    /// the family's domain (an unchecked constructor accepted it), or if `n`
    /// samples cannot be allocated.
    pub fn sample(&self, n: usize, rng: &mut Rng) -> Result<Vec<f64>, SymplexError> {
        let mut sampler = self.sampler()?;
        let mut out = Vec::new();
        out.try_reserve_exact(n).map_err(|_| {
            SymplexError::invalid_argument("sample", format!("cannot allocate {n} samples"))
        })?;
        out.extend((0..n).map(|_| sampler(rng)));
        Ok(out)
    }

    /// One sample; see [`sample`](Self::sample).
    pub fn sample_one(&self, rng: &mut Rng) -> Result<f64, SymplexError> {
        Ok(self.sampler()?(rng))
    }

    /// A sampler for repeated draws (the quantile is compiled once).
    pub fn sampler(&self) -> Result<Sampler, SymplexError> {
        self.require_law()?;
        let ctx = self.context();
        let _call = ctx.inner.enter();
        budget::numeric("sampler", || self.new_sampler())
    }

    /// The sampler of the family, or one by its quantile or its table.
    fn new_sampler(&self) -> Result<Sampler, SymplexError> {
        if let Some(own) = self.0.sampler() {
            return own;
        }
        let ctx = self.context();
        let support = self.support();
        match support.kind() {
            Kind::Continuous => {
                let p = self.fresh_var("p", &[]);
                let q = self.0.quantile(&p).ok_or_else(|| {
                    not_implemented(format!(
                        "sampling {}: no closed-form quantile function",
                        self.name()
                    ))
                })?;
                let name = p.to_string();
                let q = q.compile(&[name.as_str()])?;
                Ok(Box::new(move |rng: &mut Rng| q.call(&[rng.next_f64()])))
            }
            Kind::Discrete => {
                if let Some(values) = support.as_points() {
                    let mut cumulative = Vec::with_capacity(values.len());
                    let mut points = Vec::with_capacity(values.len());
                    let mut acc = 0.0;
                    for v in &values {
                        acc += self.0.density(v).eval_f64()?;
                        cumulative.push(acc);
                        points.push(v.eval_f64()?);
                    }
                    return Ok(Box::new(move |rng: &mut Rng| {
                        let u = rng.next_f64() * acc;
                        let idx = cumulative.partition_point(|c| *c < u);
                        points[idx.min(points.len().saturating_sub(1))]
                    }));
                }
                let Some(iv) = support.as_interval() else {
                    return Err(not_implemented(format!(
                        "sampling {}: the support is not a single integer range",
                        self.name()
                    )));
                };
                let (lo, hi) = (&iv.lower, &iv.upper);
                if is_neg_inf(lo) || is_pos_inf(hi) {
                    return Err(not_implemented(format!(
                        "sampling {}: no sampling route for an infinite discrete support",
                        self.name()
                    )));
                }
                let lo_v = lo.eval_f64()?;
                let hi_v = hi.eval_f64()?;
                if !(lo_v.is_finite() && hi_v.is_finite() && hi_v >= lo_v) {
                    return Err(not_implemented(format!(
                        "sampling {}: the support is not a finite integer range",
                        self.name()
                    )));
                }
                let x = self.fresh_var("x", &[]);
                let name = x.to_string();
                let pmf = self.0.density(&x).compile(&[name.as_str()])?;
                let mut values = Vec::new();
                let mut k = lo_v;
                while k <= hi_v && values.len() < 1_000_000 {
                    values.push(k);
                    k += 1.0;
                }
                let mut cumulative = Vec::with_capacity(values.len());
                let mut acc = 0.0;
                for &k in &values {
                    acc += pmf.call(&[k]);
                    cumulative.push(acc);
                }
                let _ = ctx;
                Ok(Box::new(move |rng: &mut Rng| {
                    let u = rng.next_f64() * acc;
                    let idx = cumulative.partition_point(|c| *c < u);
                    values[idx.min(values.len().saturating_sub(1))]
                }))
            }
        }
    }
}
