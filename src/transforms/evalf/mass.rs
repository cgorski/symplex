//! Where the additive terms of an integrand keep their mass (part of
//! [`evalf`](super)).
//!
//! A quadrature knows its integrand at finitely many nodes.  Two rules on
//! nodes that all lie elsewhere agree on what they both miss: up to 0.60.1
//! the density of `1/2·Normal(−64, 1) + 1/2·Normal(0, 1)` over ℝ was `0.5`,
//! by `integrate_numeric` and with 12 digits, and that of `1/2·Gamma(5/2,
//! 10⁻²⁰) + 1/2·Normal(0, 1)` too.  What a node set cannot tell the formula
//! can: for a term `t = c·Π|p_j|^{e_j}·e^g` the mass per e-fold of the
//! distance `e^u` from an anchor `a` is `e^{M(u)}`, `M(u) = ln|t(a ± e^u)| +
//! u`, and with the anchors below `M` has one maximum per side for
//! `x^a·e^{−b·x^k}`, a log-normal, a Gaussian (from its centre or from
//! elsewhere), Student, Cauchy, F, Laplace and logistic laws: a search on a
//! unimodal function finds it.  Nothing underflows in `u` and `ln|t|`.
//!
//! The map only *locates*: the integrand is integrated whole, over pieces
//! cut at the places found (cutting is sound whatever the cuts are), and an
//! `f64` run that did not visit a place that matters is not served
//! ([`f64_run_trusted`]).  A term that cancels against another one, or
//! diverges, adds a useless cut and nothing worse.  For other integrands
//! (`exp(−10⁶(sin x − 1/2)²)`) the search finds the maxima its grid
//! separates; what it could not follow is reported ([`MassMap::complete`]).
//!
//! All numbers here are `f64` guide values; none enters a result.

use super::accuracy::{self, ErrExp};
use super::ball::CBall;
use super::f64_of;
use super::integral::compiled_function;
use super::quad::{self, End};
use super::wp::{RM, Wp};
use crate::base::arena::Arena;
use crate::base::bigcomplex::Complex;
use crate::base::budget::{BudgetKind, WorkScope};
use crate::base::func::LibFn;
use crate::base::node::{ExprId, ExprNode};
use crate::base::numeric::{Q, f64_to_ratio_exact, ratio_to_bigfloat, ratio_to_f64};
use crate::base::walk;
use astro_float::{BigFloat, Consts};
use num_bigint::BigInt;
use num_traits::{One, Zero};
use rustc_hash::{FxHashMap, FxHashSet};
use std::cell::{Cell, RefCell};
use std::cmp::Ordering;

use std::f64::consts::{LN_2, LOG2_E};
use tracing::debug;

/// Most additive terms followed.
const MAX_TERMS: usize = 64;
/// Most anchors of one term when the breakpoints of the range are added.
const MAX_ANCHORS: usize = 24;
/// Most anchors of its own (roots and vertices of its polynomials, zeros of
/// its inner sums) that one term may have.
const MAX_OWN: usize = 128;
/// Zeros of an inner sum on one side of an anchor beyond which the grid does
/// not separate them.
const MAX_ZEROS: usize = 8;
/// Most layers kept (the largest first).
const MAX_LAYERS: usize = 1024;
/// Most cuts handed to the quadrature, which has 64 pieces in all.
const MAX_CUTS: usize = 40;
/// Most cuts of a power tail up to a finite point, 8.3 nats apart: a tail
/// `x^−2` has fallen by the 61 nats of 128 bits at the eighth.
const TAIL_CUTS: u32 = 10;
/// Most node values computed for one map (a term, anchor and side take
/// about 400 evaluations of the term's nodes): about a second.
const MAX_STEPS: u32 = 1 << 26;
/// Nats of the distance from an anchor that are searched, either way
/// (`e^±5000 ≈ 10^±2171`: beyond every constant within `10^±1000` squared).
const SPAN: f64 = 5000.0;
/// The grid has `2·HALF_GRID + 1` values of `u`, spaced like `sinh` up to
/// `sinh 7`: 0.5 nats apart next to 0, 270 at the ends.
const HALF_GRID: i32 = 128;
const BEND: f64 = 7.0;
/// The nats of the last tanh-sinh node (`t = 12`) from an end of its piece,
/// `π·sinh 12`, rounded down.
const REACH: f64 = 255_000.0;
/// The largest degree of a polynomial whose roots are anchors.
const MAX_DEGREE: usize = 12;
/// Bits at which anchors are compared: two breakpoints `10⁻³⁰⁰` apart are
/// two anchors.
const ANCHOR_BITS: usize = 1088;
/// Bits at which constants are read.
const CONSTANT_BITS: usize = 192;
/// Nodes an `f64` run must have within two half-widths of a layer that
/// matters.  (Measured on 1,200 integrals: 3 let 4 wrong values pass, 5
/// none, and 5 refuse 1 right value of 728.)
const VISITS: usize = 5;
/// The distance from the last cut of an `f64` run at which its half-line in
/// the unit scale no longer resolves a layer: `x = t/(1 − t)` leaves
/// `10⁻⁶` of `t` beyond it.
const FAR: f64 = 1_048_576.0;
/// Nats by which an exponential of a wave changes over a period when its
/// peaks are too narrow to be met by nodes that do not know them: a peak of
/// `e^{40(cos x − 1)}` takes a tenth of its period.
const SWING: f64 = 80.0;
/// The constants of an integrand beyond `2^±this` leave the range of the
/// compiled body, or its full precision (`10⁻³²⁰` is a subnormal with four
/// digits): no `f64` run is served.
const F64_CONSTANTS: f64 = 900.0;

/// `log₂` of `|a|·x` beyond which level [`quad::GIVE_UP_LEVEL`] does not
/// resolve the wave `sin(ax + b)`: its nodes on an infinite piece are
/// `π·x·cosh t·2⁻⁶` apart at the distance `x`, more than half a period from
/// there on.  A piece that resolved nothing by that level is given up.
const WAVE_REACH: f64 = quad::GIVE_UP_LEVEL as f64;
/// The share of the mass of a wave's envelope beyond [`WAVE_REACH`] from
/// which the integral has no digit.  The nodes there see the wave at random
/// phases, so two levels differ by a tenth to a twentieth of that mass, and a
/// sum whose levels differ by `2⁻⁸` of the whole is refused as one without a
/// digit (`quad::BLIND_END_REFUSAL`).  Measured on 676 integrals (F, Student,
/// Pareto and log-normal tails, frequencies `10⁻²⁰` to `10⁶`): of the 99 with
/// a larger share none had a value to one digit, below it some have (at 0.28
/// `cos(x/10⁹ + 1/3)/(1 + x)^(21/20)` over `[0, ∞)`).
const UNRESOLVED_SHARE: f64 = 0.3;

/// Nats by which the parts of a sum cancel (`2^−20`) before what is left is
/// looked for otherwise than by subtracting them.
const CANCELLED: f64 = 20.0 * LN_2;
/// The expansion of a node whose parts cancel at an anchor: the exponents
/// below this one (`tan x − x` leaves `x³`, `1/(x − sin x) − 6/x³ − 3/(10x)`
/// leaves `x`), of a node with at most so many sub-expressions, within so many
/// expressions built and so much evaluation (those of the textbook integrals
/// take 0.1 to 0.5 ms, a tenth of these bounds), for so many nodes and sides
/// of one map.
const HEAD_ORDER: i64 = 12;
const HEAD_NODES: usize = 64;
const HEAD_WORK: u64 = 20_000;
const HEAD_EVALUATIONS: u64 = 100;
const MAX_HEADS: usize = 16;

/// A place where a term keeps mass: on the side `up` of `anchor`, at the
/// distance `e^peak`.
pub(super) struct Layer {
    anchor: ExprId,
    at: BigFloat,
    up: bool,
    peak: f64,
    /// Nats from the peak to where the mass per e-fold has fallen by the
    /// digits asked, inwards and outwards (`None`: beyond 11).
    inner: Option<f64>,
    outer: Option<f64>,
    /// Nats from the peak to a fall by 1, inwards and outwards.
    half: [f64; 2],
    /// `ln` of the mass, to a factor of about `e`.
    ln_mass: f64,
    /// `ln` of its width.
    spread: f64,
    /// The term is cut off by a condition.
    stepped: bool,
    /// Found on the whole integrand.
    whole: bool,
}

/// The mass map of an integrand.
pub(super) struct MassMap {
    layers: Vec<Layer>,
    /// Every term was followed everywhere.
    pub(super) complete: bool,
    /// A term keeps a part of its mass beyond every node's reach.
    pub(super) beyond_reach: bool,
    /// The terms are of one sign and none oscillates: the layers' masses
    /// are lower bounds of `∫|f|` (to a factor `e`).
    pub(super) one_signed: bool,
    /// One term, which does not oscillate: its layers' masses are lower
    /// bounds of `∫|f|` too, whatever its signs (`z·f(z)`).
    single: bool,
    /// `ln` of the largest mass of a layer by the integrand's values at nine
    /// points of it, for one term whose waves are those of a Bessel
    /// function: a lower bound of `∫|f|` as well, where the envelope's mass
    /// is none (a narrow peak at a zero of `J₀`).
    felt: Option<f64>,
    /// A limit on terms, anchors or evaluations was hit: places are missing.
    cut_short: bool,
    /// `ln` of the mass of the largest layer beyond [`MAX_LAYERS`].
    dropped: f64,
    /// Terms of both signs, and one of them has no end to its mass (`1/x` at
    /// 0): the integral converges only where they cancel.
    opposed: bool,
    /// A function in it has a logarithm at an anchor.
    logarithmic: bool,
    /// One term with a factor `J_ν` or `Y_ν` whose envelope falls no faster
    /// than `1/x` towards an infinite end.
    endless: bool,
    sizes: Option<Sizes>,
}

/// What the arbitrary-precision quadrature takes from the map.
pub(super) struct Guide {
    /// The points at which the range is split (the breakpoints included),
    /// increasing.
    pub(super) points: Vec<End>,
    /// `log₂` of the unit of the lower and the upper half-infinite piece.
    pub(super) scales: [i32; 2],
    /// `log₂` of the size of the largest layer, for terms of one sign.
    pub(super) size: Option<f64>,
    /// The anchors of the layers and the cuts next to them, with `log₂` of
    /// the distance of the nearest layer or of its width: Gauss–Legendre may
    /// have no node there.
    pub(super) layers: Vec<(End, f64)>,
    pub(super) beyond_reach: bool,
    /// The size of the integrand where it has no value of its own.
    pub(super) sizes: Option<Sizes>,
    /// Every term was followed everywhere.
    pub(super) complete: bool,
    /// The share of the integrand's mass that lies where no node resolves its
    /// wave, from [`UNRESOLVED_SHARE`] on: no digit is to be had.
    pub(super) unresolved: Option<f64>,
    /// The integral does not converge absolutely, and its waves are those of
    /// a Bessel function: no node resolves them ([`Fading`]).
    pub(super) endless: bool,
}

// ═══════════════════════════════════════════════════════════════════════════
// Signed logarithms
// ═══════════════════════════════════════════════════════════════════════════

/// The number `s·e^l`, `s = ±1`.
#[derive(Clone, Copy, Debug)]
struct Signed {
    s: f64,
    l: f64,
}

const NOTHING: Signed = Signed {
    s: 1.0,
    l: f64::NEG_INFINITY,
};
const UNREAD: Signed = Signed {
    s: 1.0,
    l: f64::NAN,
};

impl Signed {
    fn of(v: f64) -> Signed {
        Signed {
            s: if v < 0.0 { -1.0 } else { 1.0 },
            l: v.abs().ln(),
        }
    }

    /// The number, `±∞` beyond the range.
    fn value(self) -> f64 {
        self.s * self.l.exp()
    }

    /// The sum, relative to its largest term by `ln_1p`: `1 + x²/10²⁰`
    /// keeps `x²/10²⁰`.
    fn sum(terms: impl Iterator<Item = Signed> + Clone) -> Signed {
        let mut top = NOTHING;
        for t in terms.clone() {
            if t.l.is_nan() {
                return UNREAD;
            }
            if t.l > top.l {
                top = t;
            }
        }
        if top.l == f64::NEG_INFINITY {
            return NOTHING;
        }
        let mut rest = 0.0;
        let mut skipped = false;
        let mut others = 0usize;
        let mut gap = 0.0;
        for t in terms {
            if !skipped && t.l == top.l && t.s == top.s {
                skipped = true;
                continue;
            }
            if t.l == f64::INFINITY {
                if t.s != top.s {
                    return UNREAD;
                }
                continue;
            }
            rest += t.s * top.s * (t.l - top.l).exp();
            if t.l > f64::NEG_INFINITY {
                others += 1;
                gap = t.l - top.l;
            }
        }
        if others == 1 && rest < -0.5 {
            // `1 − e^{−y}` for a small `y`.
            return Signed {
                s: top.s,
                l: top.l + (-gap.exp_m1()).ln(),
            };
        }
        if rest > -1.0 {
            Signed {
                s: top.s,
                l: top.l + rest.ln_1p(),
            }
        } else {
            Signed {
                s: -top.s,
                l: top.l + (-1.0 - rest).ln(),
            }
        }
    }
}

/// `ln|q|`, exactly 0 for `±1`.
fn ln_rational(q: &Q) -> f64 {
    match ratio_to_f64(q) {
        Some(v) if v.is_normal() => v.abs().ln(),
        _ if q.is_zero() => f64::NEG_INFINITY,
        _ => accuracy::part_lg(&ratio_to_bigfloat(q, 64, RM)) * LN_2,
    }
}

fn signed_rational(q: &Q) -> Signed {
    Signed {
        s: if q < &Q::zero() { -1.0 } else { 1.0 },
        l: ln_rational(q),
    }
}

/// A `BigFloat` known to `2^err`: 0 when that covers it.
fn signed_big(x: &BigFloat, err: ErrExp) -> Signed {
    let lg = accuracy::part_lg(x);
    if x.is_zero() || lg <= err {
        return NOTHING;
    }
    let l = match f64_of(x) {
        Ok(v) if v.is_normal() => v.abs().ln(),
        _ => lg * LN_2,
    };
    Signed {
        s: if x.is_negative() { -1.0 } else { 1.0 },
        l,
    }
}

/// The value of a constant expression at `bits` bits and its error.
fn constant(pa: &Arena, id: ExprId, bits: usize, cc: &mut Consts) -> Option<(Complex, ErrExp)> {
    let CBall { mid, err } = super::integral::constant_ball(pa, id, &mut Wp::new(bits, cc)).ok()?;
    let finite = |x: &BigFloat| !x.is_nan() && !x.is_inf();
    (!err.is_unknown() && finite(&mid.0) && finite(&mid.1)).then(|| (mid, err.joint()))
}

/// [`constant`] at the bits that tell it from 0, up to 4096: `π` less its
/// first 70 decimals is no 0.
fn nonzero_constant(pa: &Arena, id: ExprId, cc: &mut Consts) -> Option<(Complex, ErrExp)> {
    let mut read = None;
    // (A constant that is a definite integral is a quadrature at every step:
    // at 1088 bits the variance of `sinh X` took 11 s.)
    let costly = super::integral::contains_definite_integral(pa, id);
    for bits in [CONSTANT_BITS, ANCHOR_BITS, 4096] {
        let (v, err) = constant(pa, id, bits, cc)?;
        let known = costly || accuracy::is_exact(err) || accuracy::lg_abs(&v) > err;
        read = Some((v, err));
        if known {
            break;
        }
    }
    read
}

/// The value of a real constant expression at `bits` bits.
fn real_constant(pa: &Arena, id: ExprId, bits: usize, cc: &mut Consts) -> Option<BigFloat> {
    if let Some(q) = pa.as_num(id) {
        return Some(ratio_to_bigfloat(q, bits, RM));
    }
    let (v, err) = constant(pa, id, bits, cc)?;
    // (Within its error of 0 it is 0: a mean that is an integral equal to 0
    // is no anchor `10⁻⁵⁰` from 0.)
    let zero = !accuracy::is_exact(err) && accuracy::part_lg(&v.0) <= err;
    (v.1.is_zero() || accuracy::part_lg(&v.1) <= err)
        .then(|| if zero { BigFloat::new(bits) } else { v.0 })
}

/// The place of an anchor, at [`ANCHOR_BITS`] bits; at [`CONSTANT_BITS`] when
/// it holds a definite integral.
fn place_of(pa: &Arena, id: ExprId, cc: &mut Consts) -> Option<BigFloat> {
    let costly = super::integral::contains_definite_integral(pa, id);
    let bits = if costly { CONSTANT_BITS } else { ANCHOR_BITS };
    real_constant(pa, id, bits, cc)
}

/// [`compiled_function`] of `id`, whose constants that hold a definite
/// integral are read as numbers (the compiler has no integrals): the density
/// of `sinh X`, standardized, is a function of `asinh(s·z + m)` with the
/// integrals `m` and `s`.
fn function_of(
    pa: &mut Arena,
    id: ExprId,
    var: ExprId,
    cc: &mut Consts,
) -> Option<Box<dyn Fn(f64) -> f64>> {
    if !super::integral::contains_definite_integral(pa, id) {
        return compiled_function(pa, id, var);
    }
    let mut numbers: Vec<(ExprId, ExprId)> = Vec::new();
    let mut seen: FxHashSet<ExprId> = FxHashSet::default();
    let mut stack = vec![id];
    while let Some(n) = stack.pop() {
        if !seen.insert(n) || !super::integral::contains_definite_integral(pa, n) {
            continue;
        }
        if walk::free_symbols(pa, n).is_empty() {
            let v = f64_of(&real_constant(pa, n, CONSTANT_BITS, cc)?).ok()?;
            numbers.push((n, pa.num_ratio(f64_to_ratio_exact(v)?)));
        } else if matches!(pa.node(n), ExprNode::DefiniteIntegral(..)) {
            return None;
        } else {
            stack.extend(pa.node(n).children());
        }
    }
    let read = crate::transforms::subs::subs_map(pa, id, &numbers);
    compiled_function(pa, read, var)
}

// ═══════════════════════════════════════════════════════════════════════════
// The terms, compiled
// ═══════════════════════════════════════════════════════════════════════════

/// A node of a term; operands are indices of earlier nodes.
enum Op {
    Const(Signed),
    /// A polynomial in the variable, read from its coefficients at the
    /// anchor.
    Leaf(usize),
    Add(Vec<usize>),
    Mul(Vec<usize>),
    /// A power with a constant exponent.
    Pow(usize, f64),
    /// A general power.
    PowOf(usize, usize),
    Exp(usize),
    Ln(usize),
    Abs(usize),
    Sinh(usize),
    Cosh(usize),
    Tanh(usize),
    /// `sin`, `cos`: counted as 1 (an envelope), `sin y` as `|y|` below 1.
    Oscillation(Option<usize>),
    /// `J_ν`, `Y_ν` as a factor: its value up to its first maximum, its
    /// envelope from there on.
    Fading(Box<Fading>),
    /// The first value whose condition holds.
    Branches(Vec<(usize, Option<usize>)>),
    /// Any other function of the variable: its `f64` value.  The nodes of
    /// its operands show where it may change.
    Call(Box<dyn Fn(f64) -> f64>, Vec<usize>, Option<Ends>),
    /// The largest (`true`) or the smallest of its operands: in logarithms,
    /// where `max(x, 0)` has a value at `x = e^5000`.
    Extreme(Vec<usize>, bool),
    /// `erfc`, by its asymptotic form for a large argument.
    Erfc(Box<dyn Fn(f64) -> f64>, usize),
    Unread,
}

/// A function of one operand where the `f64` value at the point `x` says
/// nothing: for a small operand, and where the value overflows.
///
/// `tan x` is 0 in `f64` at `x = e^−800`, and `tan(x − 1)` at `1 + e^−40`: in
/// a draft `x⁻³·tan x` had a peak at `e^−744`, its end at 0 was not seen, and
/// `x⁻³·(tan x − x)` over `[0, 1]` was refused as divergent.  `I₀(x)·e^−2x`
/// was `∞·0` beyond `x = 713`, and refused over `[0, ∞)`.
struct Ends {
    operand: usize,
    /// The function of the operand.
    of: Box<dyn Fn(f64) -> f64>,
    /// For a positive and a negative operand: `(ln t, k, value at t)`, the
    /// function being `value·(y/t)^k` for `|y| < t`.
    small: [Option<(f64, f64, Signed)>; 2],
    growth: Option<Growth>,
    branch: Option<Branch>,
}

/// A factor `J_ν(y)` or `Y_ν(y)` of a term, `ν ≥ 0` a number.
///
/// It fades like `y^(−1/2)` and has a zero in every stretch of `π`: read at
/// single points its maxima are chance ones.  From 0.61.0 to 0.63 the map of
/// `J₀` over `[0, ∞)` had 14 of them for layers, out to `e^669`, and the
/// quadrature took 25 to 44 s for the pieces cut there before it refused.
/// From the first maximum on it counts as its envelope (but for the places
/// next to an anchor within which it does not turn, [`turned`]),
/// `|J_ν(y)|, |Y_ν(y)| ≤ √(J_ν² + Y_ν²) ≤ √(2/π)·(y² − ν²)^(−1/4)` for `ν >
/// 1/2` and `≤ √(2/(πy))` for `ν ≤ 1/2`: both are limits that Nicholson's
/// integral (DLMF 10.9.30) shows to be approached from below (Watson, *Theory
/// of Bessel Functions*, §13.74).
struct Fading {
    operand: usize,
    /// The factor as a function of the variable.
    of: Box<dyn Fn(f64) -> f64>,
    ends: Option<Ends>,
    order: f64,
    /// `J_ν` of an integer order: a negative operand has the same envelope.
    even: bool,
    /// The first maximum of `abs(J_ν)` beyond `y = ν`, `ν + 0.8086·ν^(1/3)`,
    /// or of `abs(Y_ν)` beyond its first zero, `ν + 1.8211·ν^(1/3) +
    /// 0.94·ν^(−1/3)` (DLMF §10.21(vii), large orders); for small
    /// orders 1 and 2.2 (`Y₀` has it at 2.197).  The value is 0.01 to 0.14
    /// nats below the envelope there.
    turn: f64,
}

impl Fading {
    /// The envelope at the operand `y`; `None` before the first maximum.
    fn envelope(&self, y: Signed) -> Option<Signed> {
        let known = y.l >= self.turn.ln() && (y.s > 0.0 || self.even);
        let ratio = if self.order > 0.5 {
            (self.order.ln() - y.l).exp()
        } else {
            0.0
        };
        known.then(|| Signed {
            s: 1.0,
            l: 0.5 * (std::f64::consts::FRAC_2_PI.ln() - y.l) - 0.25 * (-ratio * ratio).ln_1p(),
        })
    }
}

/// The functions with a logarithm or a square root at an operand `±1`, read
/// there from what the operand deviates from it, as `ln` is: in `f64` the
/// operand is 1 from `1 − e^−37` on and `atanh` of it `∞`, so the map saw a
/// place without end there, and `atanh(x)/x` and `elliptic_k(x)` over
/// `[0, 1]` were refused.  (Not `li`: `li(x)` over `[0, 1]` has its value
/// without it, in a tenth of the time.)
#[derive(Clone, Copy)]
enum Branch {
    Atanh,
    /// `K(m) = ½·ln(16/(1 − m)) + O((1 − m)·ln(1 − m))` (DLMF 19.12.1).
    EllipticK,
    /// `acosh y = √(2(y − 1))·(1 + O(y − 1))`.
    Acosh,
    /// `acos y = √(2(1 − y))·(1 + O(1 − y))`.
    Acos,
}

impl Branch {
    fn of(node: &ExprNode) -> Option<Branch> {
        match node {
            ExprNode::Atanh(_) => Some(Branch::Atanh),
            ExprNode::Acosh(_) => Some(Branch::Acosh),
            ExprNode::Acos(_) => Some(Branch::Acos),
            ExprNode::Lib(LibFn::EllipticK, _) => Some(Branch::EllipticK),
            _ => None,
        }
    }

    /// The function of `base·(1 + d)` for a small `d`; `None` away from its
    /// branch point and beyond it, where it is complex.
    fn at(self, base: f64, d: Signed) -> Option<Signed> {
        let one = base.total_cmp(&1.0).is_eq();
        let odd = matches!(self, Branch::Atanh) && base.total_cmp(&-1.0).is_eq();
        if !(one || odd) || d.l > -7.0 || d.l == f64::NEG_INFINITY {
            return None;
        }
        let root = Signed {
            s: 1.0,
            l: 0.5 * (LN_2 + d.l),
        };
        match self {
            Branch::Atanh if d.s < 0.0 => Some(Signed {
                s: base,
                l: (0.5 * (LN_2 - d.l)).ln(),
            }),
            Branch::EllipticK if d.s < 0.0 => Some(Signed::of(0.5 * (4.0 * LN_2 - d.l))),
            Branch::Acosh if d.s > 0.0 => Some(root),
            Branch::Acos if d.s < 0.0 => Some(root),
            _ => None,
        }
    }
}

/// The parity of an integer order.
#[derive(Clone, Copy)]
enum Parity {
    Even,
    Odd,
}

/// The functions whose size has a closed form where `f64` has no value: the
/// leading term of the expansion for a large argument, an upper bound to a
/// factor of 2 from the arguments on at which it is used.
#[derive(Clone, Copy)]
enum Growth {
    /// `I_ν(y) ~ e^y/√(2πy)` (DLMF 10.40.1); the order, and its parity when
    /// it is an integer.
    BesselI(f64, Option<Parity>),
    /// `K_ν(y) ~ e^−y·√(π/(2y))` (DLMF 10.40.2); the order.
    BesselK(f64),
    /// `erfi y ~ e^{y²}/(y√π)`.
    Erfi,
    /// `Γ(y + s)` by Stirling's formula; `s`.
    Gamma(f64),
    /// `Ei y ~ e^y/y` (DLMF 6.12.2), and half of it for `Shi` and `Chi`; is
    /// the function odd?
    ExpInt { half: bool, odd: bool },
}

impl Growth {
    fn of(pa: &Arena, node: &ExprNode) -> Option<Growth> {
        let order = |id: ExprId| {
            pa.as_num(id)
                .and_then(ratio_to_f64)
                .filter(|n| (0.0..=1e6).contains(n))
        };
        match node {
            ExprNode::Gamma(_) => Some(Growth::Gamma(0.0)),
            ExprNode::Factorial(_) => Some(Growth::Gamma(1.0)),
            ExprNode::Ei(_) => Some(Growth::ExpInt {
                half: false,
                odd: false,
            }),
            ExprNode::Lib(f, args) => match (f, args.as_slice()) {
                (LibFn::BesselI, &[n, _]) => {
                    let parity = pa.as_num(n).filter(|q| q.is_integer()).map(|q| {
                        if q.numer().bit(0) {
                            Parity::Odd
                        } else {
                            Parity::Even
                        }
                    });
                    order(n).map(|n| Growth::BesselI(n, parity))
                }
                (LibFn::BesselK, &[n, _]) => order(n).map(Growth::BesselK),
                (LibFn::Erfi, _) => Some(Growth::Erfi),
                (LibFn::Shi, _) => Some(Growth::ExpInt {
                    half: true,
                    odd: true,
                }),
                (LibFn::Chi, _) => Some(Growth::ExpInt {
                    half: true,
                    odd: false,
                }),
                _ => None,
            },
            _ => None,
        }
    }

    /// The function of the operand `a`; `None` where the form does not hold.
    fn at(self, a: Signed) -> Option<Signed> {
        use std::f64::consts::PI;
        let y = a.value().abs();
        let signed = |odd: bool, l: f64| {
            Some(Signed {
                s: if odd { a.s } else { 1.0 },
                l,
            })
        };
        match self {
            Growth::BesselI(n, parity) if y >= 600.0 && y >= n * n => {
                if a.s < 0.0 && parity.is_none() {
                    return None;
                }
                signed(
                    matches!(parity, Some(Parity::Odd)),
                    y - 0.5 * (2.0 * PI * y).ln(),
                )
            }
            Growth::BesselK(n) if a.s > 0.0 && y >= 600.0 && y >= n * n => {
                signed(false, -y - 0.5 * (2.0 * y / PI).ln())
            }
            Growth::Erfi if y >= 20.0 => signed(true, y * y - (y * PI.sqrt()).ln()),
            Growth::Gamma(s) if a.s > 0.0 && y >= 100.0 => {
                let z = y + s;
                signed(false, (z - 0.5) * z.ln() - z + 0.5 * (2.0 * PI).ln())
            }
            Growth::ExpInt { half, odd } if y >= 600.0 && (a.s > 0.0 || odd) => {
                signed(odd, y - y.ln() - if half { LN_2 } else { 0.0 })
            }
            _ => None,
        }
    }
}

impl Ends {
    /// Of the function `id` of its one operand `child`, the node `operand`.
    fn new(
        pa: &mut Arena,
        id: ExprId,
        child: ExprId,
        operand: usize,
        cc: &mut Consts,
    ) -> Option<Ends> {
        // (A step has no order at 0, and the parts of a complex operand are
        // not read from its modulus.)
        if matches!(
            pa.node(id),
            ExprNode::Heaviside(_)
                | ExprNode::Sign(_)
                | ExprNode::Floor(_)
                | ExprNode::Ceiling(_)
                | ExprNode::Re(_)
                | ExprNode::Im(_)
                | ExprNode::Arg(_)
                | ExprNode::Conjugate(_)
                | ExprNode::DiracDelta(_)
        ) {
            return None;
        }
        let growth = Growth::of(pa, pa.node(id));
        let branch = Branch::of(pa.node(id));
        let stand = pa.symbol("_mass_operand");
        let inside = crate::transforms::subs::subs(pa, id, child, stand);
        let of = function_of(pa, inside, stand, cc)?;
        // The order at 0 from two values, at the smallest arguments where
        // both are normal numbers (`I₅(10⁻¹⁵⁰)` is none).
        let order = |sign: f64| {
            [-300, -150, -60, -30, -10].into_iter().find_map(|k: i32| {
                let (t, next) = (10f64.powi(k), 10f64.powi(k + 2));
                let (v, w) = (of(sign * t), of(sign * next));
                if !v.is_normal() || !w.is_normal() {
                    return None;
                }
                let slope = (w.abs().ln() - v.abs().ln()) / (next.ln() - t.ln());
                // (A logarithm counts as a constant.)
                let near = (2.0 * slope).round() / 2.0;
                let slope = if (slope - near).abs() < 0.03 {
                    near
                } else {
                    slope
                };
                Some((t.ln(), slope, Signed::of(v)))
            })
        };
        let small = [order(1.0), order(-1.0)];
        Some(Ends {
            operand,
            of,
            small,
            growth,
            branch,
        })
    }

    /// The value for the operand `a`, where the value `v` at the point itself
    /// is not to be used.
    fn read(&self, a: Signed, v: f64) -> Option<Signed> {
        if a.l < -7.0 {
            let side = self.small.get(usize::from(a.s < 0.0)).copied().flatten();
            return match side {
                Some((t, k, at)) if a.l < t => (a.l > f64::NEG_INFINITY).then_some(Signed {
                    s: at.s,
                    l: at.l + k * (a.l - t),
                }),
                Some(_) => Some(Signed::of((self.of)(a.value()))),
                None => None,
            };
        }
        if v.is_finite() && v.abs() > 0.0 {
            return None;
        }
        self.growth.and_then(|g| g.at(a))
    }
}

/// A node of a condition; operands are indices within the condition.
enum Test {
    Known(bool),
    /// Is the difference (a node of the table) positive, or also 0?
    Positive(usize, bool),
    /// Is the difference 0?
    Zero(usize),
    All(Vec<usize>),
    Any(Vec<usize>),
    Not(usize),
    /// Not followed: taken for true.
    Unread,
}

/// A polynomial of degree 1 to [`MAX_DEGREE`].
struct Leaf {
    /// Its rational coefficients, when they are.
    rational: Option<Vec<Q>>,
    /// `p^(k)/k!`, `k = 0, 1, …`.
    taylor: Vec<ExprId>,
}

/// A leaf at an anchor: the powers of the distance with their coefficients
/// (real and imaginary parts), those that are not 0.
#[derive(Clone, Default)]
struct Shifted {
    re: Vec<(f64, Signed)>,
    im: Vec<(f64, Signed)>,
}

impl Shifted {
    fn real(&self, u: f64) -> Signed {
        Signed::sum(self.re.iter().map(|(k, c)| Signed {
            s: c.s,
            l: c.l + k * u,
        }))
    }

    fn value(&self, u: f64) -> Signed {
        let re = self.real(u);
        if self.im.is_empty() {
            return re;
        }
        let im = Signed::sum(self.im.iter().map(|(k, c)| Signed {
            s: c.s,
            l: c.l + k * u,
        }));
        let top = re.l.max(im.l);
        if !top.is_finite() {
            return Signed { s: 1.0, l: top };
        }
        Signed {
            s: 1.0,
            l: top + 0.5 * ((2.0 * (re.l - top)).exp() + (2.0 * (im.l - top)).exp()).ln(),
        }
    }
}

/// What a side of an anchor is read from.
#[derive(Clone, Default)]
struct Side {
    leaves: Vec<Shifted>,
    /// The nodes whose parts cancel at the anchor.
    heads: FxHashMap<usize, Head>,
}

/// The first terms `Σ c·y^k` of a node in the distance `y = e^u` from an
/// anchor, for `u < below`: exact coefficients of its expansion, the first
/// proved to be no 0.
///
/// `1 − cos y` is 0 in `f64` below `y = 2^−26` and `ln(tan(y)/y)` the rounding
/// of `ln y`: `x²/(1 − cos x)` had an end without end at 0, `x⁻²·ln(tan(x)/x)`
/// a peak at `e^−2011`, and both were refused over `[0, 1]`.
#[derive(Clone)]
struct Head {
    sum: Shifted,
    below: f64,
}

impl Head {
    /// Of the expression `id`; `None` where the expansion has a logarithm or
    /// no term within its bounds.
    fn new(
        pa: &mut Arena,
        id: ExprId,
        var: ExprId,
        anchor: ExprId,
        up: bool,
        cc: &mut Consts,
    ) -> Option<Head> {
        if walk::post_order_ids(pa, id).len() > HEAD_NODES
            || super::integral::contains_definite_integral(pa, id)
            || super::integral::contains_definite_integral(pa, anchor)
        {
            return None;
        }
        let y = pa.symbol("_mass_distance");
        let log = pa.symbol("_mass_log");
        let step = if up { y } else { pa.neg(y) };
        let place = pa.add(&[anchor, step]);
        let inside = crate::transforms::subs::subs(pa, id, var, place);
        let (terms, mut known) = {
            let mut scope = WorkScope::enter(pa, BudgetKind::SeriesExpansion, HEAD_WORK);
            // (Its zero tests run to their end: a stop is no "not 0".)
            crate::base::budget::symbolic(|| {
                scope.leading_terms(inside, y, HEAD_ORDER, log, HEAD_EVALUATIONS)
            })
            .ok()?
        };
        let mut sum = Shifted::default();
        for (e, c) in terms {
            let value = if walk::free_symbols(pa, c).is_empty() {
                nonzero_constant(pa, c, cc)
            } else {
                None
            };
            let real = value
                .filter(|(v, err)| signed_big(&v.1, *err).l == f64::NEG_INFINITY)
                .map(|(v, err)| signed_big(&v.0, err))
                .filter(|c| c.l.is_finite());
            // (Not known to be a number other than 0: exact up to here.)
            let Some(c) = real else {
                known = e;
                break;
            };
            sum.re.push((e as f64, c));
        }
        // The terms left out, from `y^known` on, fall like those known: with
        // `(y·e^scale)^k` relative to the first.
        let &(first, lead) = sum.re.first()?;
        let scale = sum
            .re
            .iter()
            .skip(1)
            .map(|(k, c)| (c.l - lead.l) / (k - first))
            .chain((first > 0.0).then(|| lead.l / first))
            .fold(f64::NEG_INFINITY, f64::max);
        // (One term alone does not tell its scale: the unit's, or closer.)
        let scale = if sum.re.len() > 1 {
            scale
        } else {
            scale.max(0.0)
        };
        let below = -scale - CANCELLED / (known as f64 - first);
        Some(Head { sum, below })
    }

    fn at(&self, u: f64) -> Option<Signed> {
        (u < self.below).then(|| self.sum.real(u))
    }

    fn order(&self) -> Order {
        self.sum
            .re
            .first()
            .map_or(Order::Unknown, |&(e, _)| Order::Power { e, logs: 0.0 })
    }
}

/// The sides of the anchors, each computed once.
#[derive(Default)]
struct Sides {
    leaves: FxHashMap<(ExprId, bool), Vec<Option<Shifted>>>,
    heads: FxHashMap<(ExprId, bool, usize), Option<Head>>,
}

/// How a node behaves next to an anchor or far out.
#[derive(Clone, Copy, Debug)]
enum Order {
    /// Like `y^e` times `(ln y)^logs`.
    Power {
        e: f64,
        logs: f64,
    },
    /// Below every power.
    Falls,
    Unknown,
}

/// A term: the product of its factors where its conditions hold.
struct Term {
    factors: Vec<usize>,
    conditions: Vec<(usize, bool)>,
    /// The nodes it takes, operands first.
    nodes: Vec<usize>,
    oscillates: bool,
    /// The whole integrand, searched after its terms where they cancel.
    whole: bool,
}

/// The nodes of all terms.
#[derive(Default)]
struct Table {
    ops: Vec<Op>,
    /// A sum cancelled to its rounding since this was cleared.
    noise: Cell<bool>,
    /// A node was read from its expansion since this was cleared.
    headed: Cell<bool>,
    /// A function was read next to its logarithm ([`Branch`]).
    logarithmic: Cell<bool>,
    /// The nodes of the last evaluation next to their constant parts.
    near: RefCell<Vec<Near>>,
    /// `J_ν` and `Y_ν` count by their values, not by their envelopes.
    bare: Cell<bool>,
    memo: FxHashMap<ExprId, usize>,
    leaves: Vec<Leaf>,
    tests: Vec<Vec<Test>>,
    test_memo: FxHashMap<ExprId, usize>,
    /// The differences whose signs the conditions read.
    asked: FxHashSet<usize>,
    /// Some node could not be followed.
    opaque: bool,
    /// While it is asked for: the nodes whose parts cancel, with nothing to
    /// read them from.
    unsettled: RefCell<Option<Vec<usize>>>,
}

/// The degree in `var` of the polynomial nodes of a tree (`None` for the
/// others): 0 without `var`.
fn degrees(pa: &Arena, post: &[ExprId], var: ExprId) -> FxHashMap<ExprId, Option<usize>> {
    let mut out: FxHashMap<ExprId, Option<usize>> = FxHashMap::default();
    for &id in post {
        let of = |c: &ExprId| out.get(c).copied().flatten();
        let node = pa.node(id);
        let degree = if id == var {
            Some(1)
        } else if node.children().iter().all(|c| of(c) == Some(0)) {
            Some(0)
        } else {
            match node {
                ExprNode::Add(cs) => cs
                    .iter()
                    .map(of)
                    .try_fold(0, |m, d| d.map(|d: usize| m.max(d))),
                ExprNode::Mul(cs) => cs
                    .iter()
                    .map(of)
                    .try_fold(0usize, |m, d| d.map(|d| m.saturating_add(d))),
                ExprNode::Neg(c) => of(c),
                ExprNode::Pow(b, e) => pa.as_num(*e).and_then(|e| {
                    let n = usize::try_from(e.is_integer().then(|| e.to_integer())?).ok()?;
                    of(b).map(|d| d.saturating_mul(n))
                }),
                _ => None,
            }
        };
        out.insert(id, degree.filter(|&d| d <= MAX_DEGREE));
    }
    out
}

impl Table {
    fn push(&mut self, op: Op) -> usize {
        if matches!(op, Op::Unread) {
            self.opaque = true;
        }
        self.ops.push(op);
        self.ops.len() - 1
    }

    /// Is the node read as one polynomial?  (A product or a power of degree
    /// above 2 is kept as one: its factors show their roots.)
    fn is_leaf(pa: &Arena, id: ExprId, degree: Option<usize>) -> bool {
        match degree {
            Some(1 | 2) => true,
            Some(d) if d > 2 => matches!(pa.node(id), ExprNode::Add(_)),
            _ => false,
        }
    }

    fn leaf(&mut self, pa: &mut Arena, id: ExprId, var: ExprId, degree: usize) -> usize {
        let rational = crate::poly::polybridge::expr_to_poly(pa, id, var)
            .map(|p| p.coeffs().to_vec())
            .filter(|c| c.len() >= 2);
        let mut taylor = Vec::new();
        let mut d = id;
        let mut factorial = Q::one();
        for k in 0..=degree {
            if k > 0 {
                d = crate::transforms::diff::diff(pa, d, var);
                factorial *= Q::from_integer(BigInt::from(k));
            }
            let c = pa.num_ratio(factorial.recip());
            taylor.push(pa.mul(&[c, d]));
        }
        self.leaves.push(Leaf { rational, taylor });
        self.leaves.len() - 1
    }

    /// The conditions of the `Piecewise` nodes of the tree `root`.
    fn compile_tests(&mut self, pa: &mut Arena, root: ExprId, var: ExprId, cc: &mut Consts) {
        let mut conditions = Vec::new();
        for id in walk::post_order_ids(pa, root) {
            if let ExprNode::Piecewise(branches) = pa.node(id) {
                conditions.extend(branches.iter().map(|(_, c)| *c));
            }
        }
        for c in conditions {
            self.test(pa, c, var, cc);
        }
    }

    /// A condition, compiled once.
    fn test(&mut self, pa: &mut Arena, root: ExprId, var: ExprId, cc: &mut Consts) -> usize {
        if let Some(&i) = self.test_memo.get(&root) {
            return i;
        }
        let mut program: Vec<Test> = Vec::new();
        let mut index: FxHashMap<ExprId, usize> = FxHashMap::default();
        for id in walk::post_order_ids(pa, root) {
            let node = pa.node(id).clone();
            let all = |cs: &[ExprId]| -> Option<Vec<usize>> {
                cs.iter().map(|c| index.get(c).copied()).collect()
            };
            let test = match &node {
                ExprNode::BoolTrue => Test::Known(true),
                ExprNode::BoolFalse => Test::Known(false),
                ExprNode::Gt(a, b)
                | ExprNode::Ge(a, b)
                | ExprNode::Eq_(a, b)
                | ExprNode::Ne(a, b) => {
                    let d = pa.sub(*a, *b);
                    let d = self.compile(pa, d, var, false, cc);
                    self.asked.insert(d);
                    match &node {
                        ExprNode::Gt(..) => Test::Positive(d, false),
                        ExprNode::Ge(..) => Test::Positive(d, true),
                        ExprNode::Eq_(..) => Test::Zero(d),
                        _ => {
                            program.push(Test::Zero(d));
                            Test::Not(program.len() - 1)
                        }
                    }
                }
                ExprNode::And(cs) => all(cs).map_or(Test::Unread, Test::All),
                ExprNode::Or(cs) => all(cs).map_or(Test::Unread, Test::Any),
                ExprNode::Not(c) => index.get(c).map_or(Test::Unread, |&i| Test::Not(i)),
                // An operand of a relation.
                _ => continue,
            };
            program.push(test);
            index.insert(id, program.len() - 1);
        }
        if program.is_empty() || program.iter().any(|t| matches!(t, Test::Unread)) {
            self.opaque = true;
            program.push(Test::Unread);
        }
        self.tests.push(program);
        self.test_memo.insert(root, self.tests.len() - 1);
        self.tests.len() - 1
    }

    /// The expression `root` as nodes of the table; `branches`: with its
    /// `Piecewise` nodes, whose conditions are compiled.
    fn compile(
        &mut self,
        pa: &mut Arena,
        root: ExprId,
        var: ExprId,
        branches: bool,
        cc: &mut Consts,
    ) -> usize {
        if let Some(&i) = self.memo.get(&root) {
            return i;
        }
        let post = walk::post_order_ids(pa, root);
        let degree = degrees(pa, &post, var);
        let of = |id: ExprId| degree.get(&id).copied().flatten();
        // The nodes read one by one: not those below a polynomial, a
        // constant or a function taken whole.
        let mut wanted: FxHashSet<ExprId> = FxHashSet::default();
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            if !wanted.insert(id) || of(id) == Some(0) || Self::is_leaf(pa, id, of(id)) {
                continue;
            }
            match pa.node(id) {
                ExprNode::Add(cs) | ExprNode::Mul(cs) => stack.extend(cs.iter().copied()),
                ExprNode::Pow(a, b) => stack.extend([*a, *b]),
                ExprNode::Neg(a)
                | ExprNode::Exp(a)
                | ExprNode::Ln(a)
                | ExprNode::Abs(a)
                | ExprNode::Sinh(a)
                | ExprNode::Cosh(a)
                | ExprNode::Tanh(a) => stack.push(*a),
                ExprNode::Piecewise(bs) if branches => stack.extend(bs.iter().map(|(v, _)| *v)),
                ExprNode::Piecewise(_) => {}
                node => stack.extend(node.children().iter().copied()),
            }
        }
        let mut last = None;
        for id in post {
            if !wanted.contains(&id) {
                continue;
            }
            if let Some(&i) = self.memo.get(&id) {
                last = Some(i);
                continue;
            }
            let op = if of(id) == Some(0) {
                match pa.as_num(id) {
                    Some(q) => Op::Const(signed_rational(q)),
                    None => match nonzero_constant(pa, id, cc) {
                        Some((v, err)) => {
                            let im = signed_big(&v.1, err);
                            if im.l == f64::NEG_INFINITY {
                                Op::Const(signed_big(&v.0, err))
                            } else {
                                // A complex factor: its modulus.
                                self.opaque = true;
                                Op::Const(Signed {
                                    s: 1.0,
                                    l: accuracy::lg_abs(&v) * LN_2,
                                })
                            }
                        }
                        None => Op::Unread,
                    },
                }
            } else if let (true, Some(d)) = (Self::is_leaf(pa, id, of(id)), of(id)) {
                Op::Leaf(self.leaf(pa, id, var, d))
            } else {
                let node = pa.node(id).clone();
                let at = |c: &ExprId| self.memo.get(c).copied();
                let every = |cs: &[ExprId]| cs.iter().map(at).collect::<Option<Vec<usize>>>();
                let op = match &node {
                    ExprNode::Add(cs) => every(cs).map(Op::Add),
                    ExprNode::Mul(cs) => every(cs).map(Op::Mul),
                    ExprNode::Neg(c) => at(c).map(|i| Op::Mul(vec![i])),
                    ExprNode::Pow(b, e) => match (at(b), at(e)) {
                        (Some(b), Some(e)) => Some(match self.ops.get(e) {
                            Some(Op::Const(c)) => Op::Pow(b, c.value()),
                            _ => Op::PowOf(b, e),
                        }),
                        _ => None,
                    },
                    ExprNode::Exp(c) => at(c).map(Op::Exp),
                    ExprNode::Ln(c) => at(c).map(Op::Ln),
                    ExprNode::Abs(c) => at(c).map(Op::Abs),
                    ExprNode::Sinh(c) => at(c).map(Op::Sinh),
                    ExprNode::Cosh(c) => at(c).map(Op::Cosh),
                    ExprNode::Tanh(c) => at(c).map(Op::Tanh),
                    ExprNode::Max(cs) => every(cs).map(|cs| Op::Extreme(cs, true)),
                    ExprNode::Min(cs) => every(cs).map(|cs| Op::Extreme(cs, false)),
                    ExprNode::Piecewise(bs) if branches => bs
                        .iter()
                        .map(|(v, c)| Some((at(v)?, self.test_memo.get(c).copied())))
                        .collect::<Option<Vec<_>>>()
                        .map(Op::Branches),
                    _ => {
                        let children: Vec<ExprId> = node.children().to_vec();
                        let inside: Vec<usize> = children.iter().filter_map(at).collect();
                        let erfc = matches!(node, ExprNode::Erfc(_));
                        let mut moving = children.iter().copied().filter(|&c| of(c) != Some(0));
                        let ends = match (moving.next(), moving.next()) {
                            (Some(c), None) if !erfc => {
                                at(&c).and_then(|operand| Ends::new(pa, id, c, operand, cc))
                            }
                            _ => None,
                        };
                        function_of(pa, id, var, cc).map(|f| match inside.first() {
                            Some(&c) if erfc => Op::Erfc(f, c),
                            _ => Op::Call(f, inside, ends),
                        })
                    }
                };
                op.unwrap_or(Op::Unread)
            };
            let i = self.push(op);
            self.memo.insert(id, i);
            last = Some(i);
        }
        match last {
            Some(i) => i,
            None => self.push(Op::Unread),
        }
    }

    /// The factor `f` when it is `J_ν` or `Y_ν` with a numeric order `ν ≥ 0`
    /// of an argument in `var`, or such a function to a power up to the 8th:
    /// its node and its argument (`None` for a power).
    fn fading(
        &mut self,
        pa: &mut Arena,
        f: ExprId,
        var: ExprId,
        cc: &mut Consts,
    ) -> Option<(usize, Option<ExprId>)> {
        let (base, power) = wave_power(pa, f);
        let ExprNode::Lib(name @ (LibFn::BesselJ | LibFn::BesselY), args) = pa.node(base) else {
            return None;
        };
        let first = matches!(name, LibFn::BesselJ);
        let &[order, argument] = args.as_slice() else {
            return None;
        };
        let q = pa.as_num(order)?;
        let even = first && q.is_integer();
        let order = ratio_to_f64(q).filter(|n| (0.0..=1e6).contains(n))?;
        if !walk::contains(pa, argument, var) {
            return None;
        }
        let of = function_of(pa, base, var, cc)?;
        self.compile_tests(pa, argument, var, cc);
        let operand = self.compile(pa, argument, var, true, cc);
        let ends = Ends::new(pa, base, argument, operand, cc);
        let root = order.cbrt();
        let turn = if first {
            (order + 0.8086 * root).max(1.0)
        } else {
            (order + 1.8211 * root + 0.94 / root.max(1.0)).max(2.2)
        };
        let node = self.push(Op::Fading(Box::new(Fading {
            operand,
            of,
            ends,
            order,
            even,
            turn,
        })));
        Some(match power {
            Some(e) => (self.push(Op::Pow(node, e)), None),
            None => (node, Some(argument)),
        })
    }

    /// The nodes that `roots` take, operands first.
    fn reachable(&self, roots: impl Iterator<Item = usize>) -> Vec<usize> {
        let mut seen: FxHashSet<usize> = FxHashSet::default();
        let mut stack: Vec<usize> = roots.collect();
        while let Some(i) = stack.pop() {
            if !seen.insert(i) {
                continue;
            }
            match self.ops.get(i) {
                Some(Op::Add(cs) | Op::Mul(cs) | Op::Call(_, cs, _) | Op::Extreme(cs, _)) => {
                    stack.extend(cs);
                }
                Some(Op::PowOf(a, b)) => stack.extend([*a, *b]),
                Some(Op::Fading(f)) => stack.push(f.operand),
                Some(
                    Op::Pow(a, _)
                    | Op::Oscillation(Some(a))
                    | Op::Erfc(_, a)
                    | Op::Exp(a)
                    | Op::Ln(a)
                    | Op::Abs(a)
                    | Op::Sinh(a)
                    | Op::Cosh(a)
                    | Op::Tanh(a),
                ) => stack.push(*a),
                Some(Op::Branches(bs)) => {
                    for (v, c) in bs {
                        stack.push(*v);
                        stack.extend(c.iter().flat_map(|&c| self.test_nodes(c)));
                    }
                }
                _ => {}
            }
        }
        let mut out: Vec<usize> = seen.into_iter().collect();
        out.sort_unstable();
        out
    }

    /// The nodes whose signs a condition reads.
    fn test_nodes(&self, c: usize) -> Vec<usize> {
        self.tests.get(c).map_or_else(Vec::new, |t| {
            t.iter()
                .filter_map(|t| match t {
                    Test::Positive(d, _) | Test::Zero(d) => Some(*d),
                    _ => None,
                })
                .collect()
        })
    }

    /// Does the condition hold for the values `at`?  (One not followed
    /// counts as true.)
    fn holds(&self, c: usize, at: &[Signed]) -> bool {
        let Some(program) = self.tests.get(c) else {
            return true;
        };
        let mut out: Vec<bool> = Vec::with_capacity(program.len());
        let read = |d: usize| at.get(d).copied().unwrap_or(UNREAD);
        let known = |out: &[bool], i: usize| out.get(i).copied().unwrap_or(true);
        for t in program {
            let v = match t {
                Test::Known(b) => *b,
                Test::Positive(d, or_zero) => {
                    let v = read(*d);
                    if v.l == f64::NEG_INFINITY {
                        *or_zero
                    } else {
                        v.l.is_nan() || v.s > 0.0
                    }
                }
                Test::Zero(d) => read(*d).l == f64::NEG_INFINITY,
                Test::All(cs) => cs.iter().all(|&i| known(&out, i)),
                Test::Any(cs) => cs.iter().any(|&i| known(&out, i)),
                Test::Not(i) => !known(&out, *i),
                Test::Unread => true,
            };
            out.push(v);
        }
        out.last() != Some(&false)
    }

    /// The nodes `nodes` at the distance `e^u` from the anchor of `shifted`
    /// (`x`: the point itself, for the functions taken whole; `zero`: a node
    /// taken for 0).
    #[allow(clippy::too_many_arguments)]
    fn values(
        &self,
        nodes: &[usize],
        shifted: &Side,
        u: f64,
        x: f64,
        zero: Option<usize>,
        at: &mut [Signed],
    ) {
        crate::base::budget::charge(1 + nodes.len() as u64 / 16);
        let mut near = self.near.borrow_mut();
        near.clear();
        near.resize(self.ops.len(), None);
        for &i in nodes {
            let get = |k: usize| at.get(k).copied().unwrap_or(UNREAD);
            let v = match self.ops.get(i) {
                _ if zero == Some(i) => NOTHING,
                Some(Op::Const(c)) => *c,
                Some(Op::Leaf(k)) => shifted.leaves.get(*k).map_or(UNREAD, |s| s.value(u)),
                Some(Op::Add(cs)) => {
                    let mut v = Signed::sum(cs.iter().map(|&c| get(c)));
                    let mut top = cs
                        .iter()
                        .map(|&c| get(c).l)
                        .fold(f64::NEG_INFINITY, f64::max);
                    // (Constants that cancel leave what the terms deviate from
                    // them: `e^x − 1`.)
                    // (Not for the sign a condition asks: the cuts that its
                    // rounding makes serve Gauss–Legendre.)
                    if v.l < top - 20.0 * LN_2 && !self.asked.contains(&i) {
                        let (constant, (rest, largest), size) = self.parts(cs, &near, at);
                        if size > 0.0 && constant.abs() <= 0.0 {
                            (v, top) = (rest, largest);
                        } else if let Some(head) = self.head(i, shifted, u) {
                            (v, top) = (head, head.l);
                        }
                    }
                    // (Two terms are subtracted by `exp_m1` of the difference
                    // of their logarithms.)
                    let exact = cs.len() == 2 && top.abs() < 1.0;
                    if !exact && v.l < top - 46.0 * LN_2 + top.abs().ln_1p() {
                        self.noise.set(true);
                    }
                    v
                }
                Some(Op::Mul(cs)) => product(cs.iter().map(|&c| get(c))),
                Some(Op::Pow(b, e)) => power(get(*b), *e),
                Some(Op::PowOf(b, e)) => power(get(*b), get(*e).value()),
                Some(Op::Exp(c)) => Signed {
                    s: 1.0,
                    // A complex polynomial counts by its real part.
                    l: match self.ops.get(*c) {
                        Some(Op::Leaf(k)) => shifted
                            .leaves
                            .get(*k)
                            .map_or(f64::NAN, |s| s.real(u).value()),
                        _ => get(*c).value(),
                    },
                },
                Some(Op::Ln(c)) => match near.get(*c).copied().flatten() {
                    Some((base, d)) if base.total_cmp(&1.0).is_eq() => ln_1p(d),
                    // (The logarithm of a rounded 1.)
                    _ => Some(get(*c).l)
                        .filter(|l| l.abs() < (-CANCELLED).exp())
                        .and_then(|_| self.head(i, shifted, u))
                        .unwrap_or_else(|| Signed::of(get(*c).l)),
                },
                Some(Op::Abs(c)) => Signed { s: 1.0, ..get(*c) },
                Some(Op::Sinh(c)) => {
                    let v = get(*c);
                    let y = v.value().abs();
                    // `(1 − e^{−2y})·e^y/2`, and `y` where that underflows.
                    Signed {
                        s: v.s,
                        l: if v.l < -20.0 {
                            v.l
                        } else {
                            y - LN_2 + (-(-2.0 * y).exp_m1()).ln()
                        },
                    }
                }
                Some(Op::Cosh(c)) => {
                    let y = get(*c).value().abs();
                    Signed {
                        s: 1.0,
                        l: y - LN_2 + (-2.0 * y).exp().ln_1p(),
                    }
                }
                Some(Op::Tanh(c)) => {
                    let v = get(*c);
                    let y = v.value().abs();
                    Signed {
                        s: v.s,
                        l: if v.l < -20.0 {
                            v.l
                        } else {
                            (-(-2.0 * y).exp_m1()).ln() - (-2.0 * y).exp().ln_1p()
                        },
                    }
                }
                Some(Op::Oscillation(y)) => Signed {
                    s: 1.0,
                    l: y.map_or(0.0, |y| get(y).l.min(0.0)),
                },
                Some(Op::Branches(bs)) => bs
                    .iter()
                    .find(|(_, c)| c.is_none_or(|c| self.holds(c, at)))
                    .map_or(NOTHING, |(v, _)| get(*v)),
                Some(Op::Extreme(cs, largest)) => cs
                    .iter()
                    .map(|&c| get(c))
                    .reduce(|a, b| {
                        // `a` above `b`: by the signs, then by the sizes (an
                        // exact 0 counts as positive and least).
                        let above = if a.s * b.s < 0.0 {
                            a.s > 0.0
                        } else {
                            (a.l > b.l) == (a.s > 0.0)
                        };
                        if a.l.is_nan() || b.l.is_nan() {
                            UNREAD
                        } else if above == *largest {
                            a
                        } else {
                            b
                        }
                    })
                    .unwrap_or(UNREAD),
                Some(Op::Call(f, _, ends)) => self.call(f(x), ends.as_ref(), &near, at),
                Some(Op::Fading(f)) => f
                    .envelope(get(f.operand))
                    .filter(|_| !self.bare.get() && turned(near.get(f.operand)))
                    .unwrap_or_else(|| self.call((f.of)(x), f.ends.as_ref(), &near, at)),
                Some(Op::Erfc(f, c)) => {
                    let y = get(*c).value();
                    if y > 20.0 {
                        Signed {
                            s: 1.0,
                            l: -y * y - (y * std::f64::consts::PI.sqrt()).ln(),
                        }
                    } else {
                        Signed::of(f(x))
                    }
                }
                Some(Op::Unread) | None => UNREAD,
            };
            if let Some(slot) = at.get_mut(i) {
                *slot = v;
            }
            let there = self
                .near_of(i, shifted, u, &near, at)
                .filter(|_| zero != Some(i));
            if let Some(slot) = near.get_mut(i) {
                *slot = there;
            }
        }
    }

    /// A function taken whole, whose `f64` value at the point is `v`.
    fn call(&self, v: f64, ends: Option<&Ends>, near: &[Near], at: &[Signed]) -> Signed {
        let beside = |e: &Ends| {
            let (base, d) = near.get(e.operand).copied().flatten()?;
            let branch = e.branch?;
            let value = branch.at(base, d)?;
            if matches!(branch, Branch::Atanh | Branch::EllipticK) {
                self.logarithmic.set(true);
            }
            Some(value)
        };
        let operand = |e: &Ends| at.get(e.operand).copied().unwrap_or(UNREAD);
        ends.and_then(|e| beside(e).or_else(|| e.read(operand(e), v)))
            .unwrap_or_else(|| Signed::of(v))
    }

    /// The node `i`, whose parts cancel at the distance `e^u`, from its
    /// expansion.
    fn head(&self, i: usize, side: &Side, u: f64) -> Option<Signed> {
        let head = side.heads.get(&i);
        if head.is_none()
            && let Some(list) = self.unsettled.borrow_mut().as_mut()
            && !list.contains(&i)
        {
            list.push(i);
        }
        let value = head.and_then(|h| h.at(u))?;
        self.headed.set(true);
        Some(value)
    }

    /// What is read next is asked for cancellation.
    fn listen(&self) {
        self.noise.set(false);
        self.headed.set(false);
    }

    /// Did parts cancel since then, to their rounding or to an expansion?
    fn cancelled(&self) -> bool {
        self.noise.get() || self.headed.get()
    }

    /// The node `i` next to its constant part, from its operands' (`near`) and
    /// their values.  `ln(1 + x)` and `e^x − 1` are the deviations of their
    /// operands from 1, which `f64` has at every distance `e^u`; the sums
    /// themselves are 0 below `u = −745`, `ln(1 + x²)` below `−372`.  `1/x`
    /// had an edge there that is none, and `1/ln(1 + x) − 1/x` over `[0, 1]`
    /// was cut into 15 pieces next to `2⁻¹⁰⁷⁴`, evaluated at more than a
    /// thousand bits (31 s; 0.00 s in 0.60.1).
    fn near_of(&self, i: usize, shifted: &Side, u: f64, near: &[Near], at: &[Signed]) -> Near {
        let of = |k: usize| near.get(k).copied().flatten();
        let (base, d) = match self.ops.get(i)? {
            Op::Const(c) => (c.value(), NOTHING),
            Op::Leaf(k) => {
                let s = shifted.leaves.get(*k).filter(|s| s.im.is_empty())?;
                let (first, c) = s.re.first()?;
                if *first > 0.0 {
                    return None;
                }
                let rest = s.re.iter().skip(1).map(|(k, a)| Signed {
                    s: a.s * c.s,
                    l: a.l + k * u - c.l,
                });
                (c.value(), Signed::sum(rest))
            }
            Op::Mul(cs) => cs.iter().try_fold((1.0, NOTHING), |(b, d), &c| {
                let (base, e) = of(c)?;
                let both = product([d, e].into_iter());
                Some((b * base, Signed::sum([d, e, both].into_iter())))
            })?,
            Op::Pow(b, e) => {
                let (base, d) = of(*b).filter(|(base, _)| *base > 0.0)?;
                (base.powf(*e), exp_m1(times(ln_1p(d), *e)))
            }
            Op::Exp(c) => match of(*c) {
                Some((base, d)) => (base.exp(), exp_m1(times(d, base))),
                None => {
                    let y = at.get(*c).copied().filter(|y| y.l < 0.0)?;
                    (1.0, exp_m1(y))
                }
            },
            Op::Add(cs) => {
                let (constant, rest, size) = self.parts(cs, near, at);
                if constant.abs() <= 4.0 * f64::EPSILON * size {
                    return None;
                }
                (constant, times(rest.0, 1.0 / constant))
            }
            _ => return None,
        };
        (base.is_normal() && d.l < 0.0).then_some((base, d))
    }

    /// The sum of the constant parts of `cs`, the sum of what they deviate
    /// from them with the size of its largest part, and the size of the
    /// largest constant part.
    fn parts(&self, cs: &[usize], near: &[Near], at: &[Signed]) -> (f64, (Signed, f64), f64) {
        let of = |k: usize| near.get(k).copied().flatten();
        // (The largest first: `1 − 10⁻²⁰ − 1` is not 0.)
        let mut constants: Vec<f64> = cs.iter().filter_map(|&c| of(c)).map(|(b, _)| b).collect();
        constants.sort_by(|a, b| b.abs().total_cmp(&a.abs()));
        let rest = cs.iter().map(|&c| match of(c) {
            Some((b, d)) => times(d, b),
            None => at.get(c).copied().unwrap_or(UNREAD),
        });
        (
            constants.iter().sum(),
            (
                Signed::sum(rest.clone()),
                rest.map(|r| r.l).fold(f64::NEG_INFINITY, f64::max),
            ),
            constants.first().map_or(0.0, |c| c.abs()),
        )
    }

    /// The orders of `nodes` at the anchor of `shifted` (`far`: at infinity
    /// on that side), with the values `at` read there.
    fn orders(&self, nodes: &[usize], shifted: &Side, far: bool, at: &[Signed]) -> Vec<Order> {
        const FLAT: Order = Order::Power { e: 0.0, logs: 0.0 };
        let mut out = vec![Order::Unknown; self.ops.len()];
        // The order of `(ln y)^logs·y^e` with `e` the larger power.
        let lead = |parts: &[(f64, Signed)]| {
            let ks = parts.iter().map(|(k, _)| *k);
            if far {
                ks.fold(f64::NEG_INFINITY, f64::max)
            } else {
                ks.fold(f64::INFINITY, f64::min)
            }
        };
        // (`e^x − 1` next to 0 has not the order of its terms.)
        let cancelled = |i: usize, cs: &[usize]| {
            let l = |k: usize| at.get(k).map_or(f64::NAN, |v| v.l);
            let top = cs.iter().map(|&c| l(c)).fold(f64::NEG_INFINITY, f64::max);
            !far && l(i) < top - 20.0 * LN_2
        };
        for &i in nodes {
            let get = |k: usize| out.get(k).copied().unwrap_or(Order::Unknown);
            let v = match self.ops.get(i) {
                Some(Op::Add(cs)) if cancelled(i, cs) => {
                    shifted.heads.get(&i).map_or(Order::Unknown, Head::order)
                }
                Some(Op::Ln(_)) if !far && shifted.heads.contains_key(&i) => {
                    shifted.heads.get(&i).map_or(Order::Unknown, Head::order)
                }
                Some(Op::Const(_)) => FLAT,
                Some(Op::Leaf(k)) => match shifted.leaves.get(*k) {
                    Some(s) if s.im.is_empty() && !s.re.is_empty() => Order::Power {
                        e: lead(&s.re),
                        logs: 0.0,
                    },
                    _ => Order::Unknown,
                },
                Some(Op::Add(cs)) => cs
                    .iter()
                    .map(|&c| get(c))
                    .reduce(|a, b| match (a, b) {
                        (Order::Falls, o) | (o, Order::Falls) => o,
                        (Order::Power { e: x, logs: p }, Order::Power { e: y, logs: q }) => {
                            let first = if x == y { p >= q } else { (x > y) == far };
                            if first { a } else { b }
                        }
                        _ => Order::Unknown,
                    })
                    .unwrap_or(Order::Unknown),
                Some(Op::Mul(cs)) => cs.iter().map(|&c| get(c)).fold(FLAT, |a, b| match (a, b) {
                    (Order::Unknown, _) | (_, Order::Unknown) => Order::Unknown,
                    (Order::Falls, _) | (_, Order::Falls) => Order::Falls,
                    (Order::Power { e: x, logs: p }, Order::Power { e: y, logs: q }) => {
                        Order::Power {
                            e: x + y,
                            logs: p + q,
                        }
                    }
                }),
                Some(Op::Pow(b, e)) => match get(*b) {
                    Order::Power { e: x, logs } => Order::Power {
                        e: x * e,
                        logs: logs * e,
                    },
                    Order::Falls if *e > 0.0 => Order::Falls,
                    _ => Order::Unknown,
                },
                Some(Op::Exp(c)) => {
                    let falls = |v: Signed| {
                        if v.s < 0.0 {
                            Order::Falls
                        } else {
                            Order::Unknown
                        }
                    };
                    let value = at.get(*c).copied().unwrap_or(UNREAD);
                    match (self.ops.get(*c), get(*c)) {
                        (Some(Op::Leaf(k)), _) => match shifted.leaves.get(*k) {
                            Some(s) if !far && s.im.iter().all(|(k, _)| *k >= 0.0) => FLAT,
                            Some(s) => match (lead(&s.re), s.im.iter().any(|(k, _)| *k > 0.0)) {
                                (k, _) if k > 0.0 => falls(s.real(REACH)),
                                (_, false) => FLAT,
                                _ => Order::Unknown,
                            },
                            None => Order::Unknown,
                        },
                        (_, Order::Falls) => FLAT,
                        (_, Order::Power { e, logs }) => {
                            if e != 0.0 {
                                if (e > 0.0) == far { falls(value) } else { FLAT }
                            } else if logs >= 1.5 {
                                falls(value)
                            } else if logs == 0.0 {
                                FLAT
                            } else {
                                Order::Unknown
                            }
                        }
                        _ => Order::Unknown,
                    }
                }
                Some(Op::Ln(c)) => match get(*c) {
                    Order::Power { e, logs } if e != 0.0 && logs == 0.0 => {
                        Order::Power { e: 0.0, logs: 1.0 }
                    }
                    _ => Order::Unknown,
                },
                Some(Op::Abs(c)) => get(*c),
                Some(Op::Erfc(_, c)) => match get(*c) {
                    Order::Power { e, .. }
                        if (if far { e > 0.0 } else { e < 0.0 })
                            && at.get(*c).is_some_and(|v| v.s > 0.0) =>
                    {
                        Order::Falls
                    }
                    _ => Order::Unknown,
                },
                // (Waves count as their envelopes, far out alone.)
                Some(Op::Fading(f)) if far => match get(f.operand) {
                    Order::Power { e, logs }
                        if e > 0.0
                            && at.get(f.operand).is_some_and(|y| f.envelope(*y).is_some()) =>
                    {
                        Order::Power {
                            e: -0.5 * e,
                            logs: -0.5 * logs,
                        }
                    }
                    _ => Order::Unknown,
                },
                Some(Op::Oscillation(None)) if far => FLAT,
                Some(Op::Oscillation(Some(y))) if far => match get(*y) {
                    Order::Power { e, .. } if e > 0.0 => FLAT,
                    order => order,
                },
                Some(Op::Branches(bs)) => bs
                    .iter()
                    .find(|(_, c)| c.is_none_or(|c| self.holds(c, at)))
                    .map_or(Order::Falls, |(v, _)| get(*v)),
                _ => Order::Unknown,
            };
            if let Some(slot) = out.get_mut(i) {
                *slot = v;
            }
        }
        out
    }
}

fn product(factors: impl Iterator<Item = Signed>) -> Signed {
    factors.fold(Signed { s: 1.0, l: 0.0 }, |a, b| {
        // An exact 0 beats every finite factor; next to one beyond the range
        // the product is not known (`e^{−x}·e^{x²/10¹⁴⁰⁰}` far out).
        let l = a.l + b.l;
        Signed { s: a.s * b.s, l }
    })
}

/// A node that is `base·(1 + d)` next to an anchor: `base` its constant part.
type Near = Option<(f64, Signed)>;

/// `ln(1 + d)`.
fn ln_1p(d: Signed) -> Signed {
    if d.l < -37.0 {
        d
    } else {
        Signed::of(d.value().ln_1p())
    }
}

/// `e^y − 1`.
fn exp_m1(y: Signed) -> Signed {
    if y.l < -37.0 {
        y
    } else {
        Signed::of(y.value().exp_m1())
    }
}

fn times(a: Signed, k: f64) -> Signed {
    product([a, Signed::of(k)].into_iter())
}

/// `b^e` (its modulus for a negative `b` and a broken `e`).
fn power(b: Signed, e: f64) -> Signed {
    if e == 0.0 {
        return Signed { s: 1.0, l: 0.0 };
    }
    let odd = e.fract() == 0.0 && (e / 2.0).fract() != 0.0;
    Signed {
        s: if odd { b.s } else { 1.0 },
        l: b.l * e,
    }
}

/// The additive terms of `body` as lists of factors with the conditions
/// under which they count, by splitting its sums and `Piecewise` nodes, and
/// whether that was all of them.
#[allow(clippy::type_complexity)]
fn split_terms(
    pa: &mut Arena,
    body: ExprId,
    var: ExprId,
) -> (Vec<(Vec<ExprId>, Vec<(ExprId, bool)>)>, bool) {
    let post = walk::post_order_ids(pa, body);
    let degree = degrees(pa, &post, var);
    let polynomial = |id: ExprId| degree.get(&id).copied().flatten().is_some();
    let minus_one = pa.int(-1);
    let mut done = Vec::new();
    let mut work: Vec<(Vec<ExprId>, Vec<(ExprId, bool)>)> = vec![(vec![body], Vec::new())];
    while let Some((factors, conditions)) = work.pop() {
        if done.len() + work.len() > MAX_TERMS {
            return (done, false);
        }
        let split = factors.iter().position(|&f| {
            !polynomial(f)
                && matches!(
                    pa.node(f),
                    ExprNode::Add(_) | ExprNode::Mul(_) | ExprNode::Neg(_) | ExprNode::Piecewise(_)
                )
        });
        let Some((i, &f)) = split.and_then(|i| factors.get(i).map(|f| (i, f))) else {
            if !factors.iter().any(|&f| pa.is_zero_structural(f)) {
                done.push((factors, conditions));
            }
            continue;
        };
        let mut rest = factors.clone();
        rest.remove(i);
        let with = |more: &[ExprId]| {
            let mut all = rest.clone();
            all.extend_from_slice(more);
            all
        };
        match pa.node(f) {
            ExprNode::Add(cs) => {
                for &c in cs {
                    work.push((with(&[c]), conditions.clone()));
                }
            }
            ExprNode::Mul(cs) => work.push((with(cs), conditions)),
            ExprNode::Neg(c) => work.push((with(&[*c, minus_one]), conditions)),
            ExprNode::Piecewise(branches) => {
                let mut before = conditions;
                for &(v, c) in branches {
                    if done.len() + work.len() > MAX_TERMS {
                        return (done, false);
                    }
                    let mut now = before.clone();
                    now.push((c, true));
                    work.push((with(&[v]), now));
                    before.push((c, false));
                }
            }
            _ => done.push((factors, conditions)),
        }
    }
    (done, true)
}

// ═══════════════════════════════════════════════════════════════════════════
// The search
// ═══════════════════════════════════════════════════════════════════════════

#[derive(Clone)]
struct Anchor {
    id: ExprId,
    at: BigFloat,
}

/// `ln|a − b|` (`−∞` for equal numbers, to a relative `2⁻¹⁰⁰⁰`, or `2⁻¹⁰⁴`
/// for one known to [`CONSTANT_BITS`] only: 88 bits less than it has).
fn ln_gap(a: &BigFloat, b: &BigFloat) -> f64 {
    let gap = accuracy::part_lg(&a.sub(b, ANCHOR_BITS, RM));
    let size = accuracy::part_lg(a).max(accuracy::part_lg(b));
    let bits = |x: &BigFloat| x.mantissa_max_bit_len().unwrap_or(ANCHOR_BITS);
    let known = bits(a).min(bits(b)).min(ANCHOR_BITS) as f64 - 88.0;
    if gap <= size - known {
        f64::NEG_INFINITY
    } else {
        gap * LN_2
    }
}

/// The anchors a polynomial gives: its real roots and its vertex for degree
/// 1 and 2 (exact), the real parts of its roots for a higher one.
fn leaf_anchors(pa: &mut Arena, leaf: &Leaf, var: ExprId, cc: &mut Consts) -> Option<Vec<ExprId>> {
    let degree = leaf
        .rational
        .as_ref()
        .map_or(leaf.taylor.len(), Vec::len)
        .saturating_sub(1);
    if degree > 2 {
        let p = crate::poly::dense::Poly::from_coeffs(leaf.rational.clone()?);
        // (Fewer roots than the degree: two of them are closer than the
        // bits tell apart, `1 + 10⁸⁰·(x³ − 2)²`.)
        let roots = [64, 512, 2048]
            .into_iter()
            .map(|bits| crate::poly::roots::nroots_f64(&p, bits))
            .find(|roots| roots.len() >= degree)?;
        let mut out = Vec::new();
        for z in roots {
            out.push(pa.num_ratio(f64_to_ratio_exact(z.re)?));
        }
        return Some(out);
    }
    let zero = pa.zero;
    let mut at_zero = Vec::new();
    for &t in &leaf.taylor {
        at_zero.push(crate::transforms::subs::subs(pa, t, var, zero));
    }
    let c0 = *at_zero.first()?;
    let c1 = *at_zero.get(1)?;
    let Some(&c2) = at_zero.get(2) else {
        let r = pa.div(c0, c1);
        return Some(vec![pa.neg(r)]);
    };
    let two = pa.int(2);
    let twice = pa.mul(&[two, c2]);
    let half = pa.div(c1, twice);
    let vertex = pa.neg(half);
    let mut out = vec![vertex];
    // The discriminant over `(2·c₂)²`.
    let square = pa.pow(vertex, two);
    let ratio = pa.div(c0, c2);
    let disc = pa.sub(square, ratio);
    let v = match pa.as_num(disc) {
        Some(q) => signed_rational(q),
        None => {
            let (v, err) = constant(pa, disc, CONSTANT_BITS, cc)?;
            if signed_big(&v.1, err).l > f64::NEG_INFINITY {
                return Some(out);
            }
            signed_big(&v.0, err)
        }
    };
    if v.s > 0.0 && v.l > f64::NEG_INFINITY {
        let r = pa.sqrt(disc);
        out.push(pa.add(&[vertex, r]));
        out.push(pa.sub(vertex, r));
    }
    Some(out)
}

/// A leaf in the distance `y` from `anchor`: `p(anchor ± y)`.
fn shift_leaf(
    pa: &mut Arena,
    leaf: &Leaf,
    var: ExprId,
    anchor: ExprId,
    up: bool,
    cc: &mut Consts,
) -> Option<Shifted> {
    let side = |k: usize| {
        if up || k.is_multiple_of(2) { 1.0 } else { -1.0 }
    };
    let mut out = Shifted::default();
    if let (Some(c), Some(a)) = (&leaf.rational, pa.as_num(anchor).cloned()) {
        let mut c = c.clone();
        let n = c.len();
        if !a.is_zero() {
            for i in 0..n.saturating_sub(1) {
                for j in (i..n - 1).rev() {
                    let carried = c.get(j + 1)? * &a;
                    *c.get_mut(j)? += carried;
                }
            }
        }
        for (k, q) in c.iter().enumerate() {
            if !q.is_zero() {
                let v = signed_rational(q);
                out.re.push((
                    k as f64,
                    Signed {
                        s: v.s * side(k),
                        ..v
                    },
                ));
            }
        }
        return Some(out);
    }
    if leaf.taylor.is_empty() {
        return None;
    }
    for (k, &t) in leaf.taylor.iter().enumerate() {
        let c = crate::transforms::subs::subs(pa, t, var, anchor);
        let (v, err) = constant(pa, c, CONSTANT_BITS, cc)?;
        for (part, list) in [(&v.0, &mut out.re), (&v.1, &mut out.im)] {
            let v = signed_big(part, err);
            if v.l > f64::NEG_INFINITY {
                list.push((
                    k as f64,
                    Signed {
                        s: v.s * side(k),
                        ..v
                    },
                ));
            }
        }
    }
    Some(out)
}

/// What a term holds next to an anchor or far out, beyond the last node.
struct EndMass {
    place: (usize, bool, bool),
    /// `ln` of it, and the exponent `σ` of its decay per nat; `None` for a
    /// term whose order there is not known.
    held: Option<(f64, f64, f64)>,
}

/// The mass map of `body` in `var` over the range between the ends `lo` and
/// `hi` (`None`: infinite), with `also` as further anchors, for layers down
/// to `e^−fall` of the largest (or of 1, if that is smaller).  `None` for an
/// integrand without an exponential, a negative or broken power or a
/// `Piecewise` in `var`, or when no term has mass anywhere.
#[allow(clippy::too_many_arguments)]
pub(super) fn mass_map(
    pa: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: Option<ExprId>,
    hi: Option<ExprId>,
    also: &[ExprId],
    fall: f64,
    cc: &mut Consts,
) -> Option<MassMap> {
    if !concentrates(pa, body, var) {
        return None;
    }
    let end = |e: Option<ExprId>, cc: &mut Consts| match e {
        Some(id) => place_of(pa, id, cc).map(|at| Some(Anchor { id, at })),
        None => Some(None),
    };
    let lo = end(lo, cc)?;
    let hi = end(hi, cc)?;
    let mut table = Table::default();
    let (lists, mut complete) = split_terms(pa, body, var);
    // A limit was hit: places may be missing from the map.
    let mut cut_short = !complete;
    let mut terms = Vec::new();
    // `ln|a|` of every factor `sin(ax + b)`, `cos(ax + b)` (`None`: another
    // argument, or a power of a wave).
    let mut frequencies: Vec<Option<f64>> = Vec::new();
    let several = lists.len() > 1;
    let lists = lists.into_iter().map(|l| (l, false));
    let whole = several.then(|| ((vec![body], Vec::new()), true));
    for ((factors, conditions), whole) in lists.chain(whole) {
        let mut roots = Vec::new();
        for f in factors {
            // A factor `sin`, `cos` or a power of one counts as 1 (an
            // envelope); inside another function its values count.
            if !whole && is_wave_factor(pa, f, var) {
                let (wave, power) = match pa.node(f) {
                    ExprNode::Pow(b, e) => (*b, pa.as_num(*e).and_then(ratio_to_f64)),
                    _ => (f, None),
                };
                let (inner, argument) = match pa.node(wave) {
                    ExprNode::Sin(a) => (Some(*a), Some(*a)),
                    ExprNode::Cos(a) => (Some(*a), None),
                    _ => (None, None),
                };
                frequencies.push(match (inner, power) {
                    (Some(a), None) => ln_frequency(pa, a, var, cc),
                    _ => None,
                });
                let argument = argument.map(|a| {
                    table.compile_tests(pa, a, var, cc);
                    table.compile(pa, a, var, true, cc)
                });
                let envelope = table.push(Op::Oscillation(argument));
                roots.push(match power {
                    Some(e) => table.push(Op::Pow(envelope, e)),
                    None => envelope,
                });
                continue;
            }
            if !whole && let Some((node, argument)) = table.fading(pa, f, var, cc) {
                // (Beyond its first maxima a wave of the argument's frequency.)
                frequencies.push(argument.and_then(|a| ln_frequency(pa, a, var, cc)));
                roots.push(node);
                continue;
            }
            table.compile_tests(pa, f, var, cc);
            roots.push(table.compile(pa, f, var, true, cc));
        }
        let mut tests = Vec::new();
        for (c, wanted) in conditions {
            tests.push((table.test(pa, c, var, cc), wanted));
        }
        let nodes = table.reachable(
            roots
                .iter()
                .copied()
                .chain(tests.iter().flat_map(|(c, _)| table.test_nodes(*c))),
        );
        let oscillates = nodes
            .iter()
            .any(|&i| matches!(table.ops.get(i), Some(Op::Oscillation(_) | Op::Fading(_))));
        terms.push(Term {
            factors: roots,
            conditions: tests,
            nodes,
            oscillates,
            whole,
        });
    }
    complete &= !table.opaque;
    // The anchors the leaves give, and the common ones.
    let mut own: Vec<Vec<ExprId>> = Vec::new();
    let mut lost_roots = false;
    for leaf in &table.leaves {
        own.push(leaf_anchors(pa, leaf, var, cc).unwrap_or_else(|| {
            complete = false;
            lost_roots |= leaf.rational.as_ref().is_some_and(|c| c.len() > 3);
            Vec::new()
        }));
    }
    let zero = pa.zero;
    // A zero of an inner sum that `f64` does not resolve, or narrow peaks of
    // a function of `sin` or `cos` that were not all placed.
    let mut blurred = lost_roots;
    let mut endless = false;
    // Where a function of `sin` or `cos` has its peaks.
    let waves = wave_anchors(
        pa,
        body,
        var,
        lo.as_ref(),
        hi.as_ref(),
        &mut complete,
        &mut blurred,
        cc,
    );
    let mut positions: FxHashMap<ExprId, Option<BigFloat>> = FxHashMap::default();
    let mut shifts = Sides::default();
    let evaluations = Cell::new(0u32);
    // The largest mass per e-fold at an end of the span: a maximum beyond.
    let mut edge = f64::NEG_INFINITY;
    // The largest mass of a peak too narrow for `f64` at a zero of an inner
    // sum.
    let mut hidden = f64::NEG_INFINITY;
    let at = RefCell::new(vec![UNREAD; table.ops.len()]);
    let mut layers: Vec<Layer> = Vec::new();
    let mut felt = f64::NEG_INFINITY;
    let mut ends: Vec<EndMass> = Vec::new();
    let mut places: Vec<ExprId> = Vec::new();
    let mut signs = [false; 2];
    let inside = |x: &BigFloat| {
        lo.as_ref()
            .is_none_or(|l| x.cmp(&l.at).is_some_and(|c| c >= 0))
            && hi
                .as_ref()
                .is_none_or(|h| x.cmp(&h.at).is_some_and(|c| c <= 0))
    };
    for term in &terms {
        // The terms show every place but where they cancel, or where one of
        // them alone has no maximum (`1 − e^{−g(x)}`).
        if term.whole && complete && signs != [true, true] {
            continue;
        }
        let weight = u32::try_from(term.nodes.len()).unwrap_or(u32::MAX).max(1);
        let has = |wanted: fn(&Op) -> bool| {
            let mut ops = term.nodes.iter().filter_map(|&n| table.ops.get(n));
            ops.any(wanted)
        };
        let fades = has(|op| matches!(op, Op::Fading(_)));
        let waves_only_so = fades && !has(|op| matches!(op, Op::Oscillation(_)));
        let most = if term.whole {
            2 * MAX_ANCHORS
        } else {
            MAX_ANCHORS
        };
        let mut ids: Vec<ExprId> = Vec::new();
        ids.extend(lo.iter().chain(hi.iter()).map(|a| a.id));
        ids.push(zero);
        for &i in &term.nodes {
            if let Some(Op::Leaf(k)) = table.ops.get(i)
                && let Some(more) = own.get(*k)
            {
                ids.extend(more);
            }
        }
        ids.extend(&waves);
        ids.extend(also);
        let mut anchors: Vec<Anchor> = Vec::new();
        for id in ids {
            let at = positions.entry(id).or_insert_with(|| place_of(pa, id, cc));
            let Some(at) = at else { continue };
            if !inside(at)
                || anchors
                    .iter()
                    .any(|a| ln_gap(&a.at, at) == f64::NEG_INFINITY)
            {
                continue;
            }
            let limit = if also.contains(&id) { most } else { MAX_OWN };
            if anchors.len() >= limit {
                complete = false;
                // (A breakpoint left out moves no peak of the term.)
                cut_short |= limit == MAX_OWN;
                break;
            }
            anchors.push(Anchor { id, at: at.clone() });
        }
        anchors.sort_by(|a, b| a.at.cmp(&b.at).map_or(Ordering::Equal, |c| c.cmp(&0)));
        // The zeros of the sums and the functions inside the term: a power
        // or an exponential of one is narrow there (`exp(−10⁶(√x − 300)²)`),
        // while the sum itself changes sign once and the grid sees it.
        let mut sharpened: Vec<usize> = Vec::new();
        for &i in &term.nodes {
            match table.ops.get(i) {
                Some(Op::Exp(c) | Op::Sinh(c) | Op::Cosh(c) | Op::Tanh(c) | Op::Erfc(_, c)) => {
                    sharpened.push(*c)
                }
                Some(Op::Pow(c, e)) if !(0.0..=4.0).contains(e) => sharpened.push(*c),
                Some(Op::PowOf(b, e)) => sharpened.extend([*b, *e]),
                Some(Op::Call(_, cs, _) | Op::Extreme(cs, _)) => sharpened.extend(cs),
                Some(Op::Fading(f)) => sharpened.push(f.operand),
                _ => {}
            }
        }
        let inner = table.reachable(sharpened.into_iter());
        // A function that is not read, inside one of those: its peaks are
        // nowhere (`exp(−10¹²·Ai(−x)²)`).
        blurred |= inner
            .iter()
            .any(|&i| matches!(table.ops.get(i), Some(Op::Unread)));
        let zeros: Vec<usize> = inner
            .into_iter()
            .filter(|&i| {
                matches!(
                    table.ops.get(i),
                    Some(Op::Add(_) | Op::Call(..) | Op::Extreme(..))
                )
            })
            .collect();
        if !zeros.is_empty() {
            let mut more: Vec<(Anchor, usize)> = Vec::new();
            for (i, anchor) in anchors.iter().enumerate() {
                for up in [true, false] {
                    let (next, stop) = if up {
                        (anchors.get(i + 1), hi.as_ref())
                    } else {
                        (i.checked_sub(1).and_then(|j| anchors.get(j)), lo.as_ref())
                    };
                    let stop = stop.map_or(f64::INFINITY, |e| ln_gap(&e.at, &anchor.at));
                    let top = next
                        .map_or(f64::INFINITY, |n| ln_gap(&n.at, &anchor.at) - LN_2)
                        .min(stop);
                    if top == f64::NEG_INFINITY {
                        continue;
                    }
                    if evaluations.get() > MAX_STEPS {
                        complete = false;
                        cut_short = true;
                        continue;
                    }
                    let Some(shifted) =
                        shift_all(pa, &table, term, &mut shifts, anchor.id, up, var, cc)
                    else {
                        complete = false;
                        continue;
                    };
                    let near = f64_of(&anchor.at).unwrap_or(f64::NAN);
                    let read = |u: f64, k: usize| -> Vec<Signed> {
                        evaluations.set(evaluations.get().saturating_add(weight));
                        let mut at = at.borrow_mut();
                        let y = u.exp();
                        let x = if up { near + y } else { near - y };
                        table.values(&term.nodes, &shifted, u, x, None, &mut at);
                        zeros
                            .iter()
                            .skip(k)
                            .map(|&z| at.get(z).copied().unwrap_or(UNREAD))
                            .collect()
                    };
                    let one = |u: f64, k: usize| read(u, k).first().copied().unwrap_or(UNREAD);
                    let sign = |v: Signed| if v.l > f64::NEG_INFINITY { v.s } else { 0.0 };
                    let cross = |k: usize, mut a: f64, mut b: f64, before: f64| -> f64 {
                        for _ in 0..80 {
                            let m = 0.5 * (a + b);
                            if sign(one(m, k)) * before > 0.0 {
                                a = m;
                            } else {
                                b = m;
                            }
                        }
                        b
                    };
                    let points: Vec<(f64, Vec<Signed>)> =
                        grid(top).into_iter().map(|u| (u, read(u, 0))).collect();
                    let mut places: Vec<(f64, usize)> = Vec::new();
                    for (k, &z) in zeros.iter().enumerate() {
                        let known = places.len();
                        let of = |i: usize| {
                            let (u, v) = points.get(i)?;
                            Some((*u, *v.get(k)?))
                        };
                        for i in 1..points.len() {
                            let (Some((a, p)), Some((b, q))) = (of(i - 1), of(i)) else {
                                continue;
                            };
                            if sign(p) * sign(q) < 0.0 {
                                places.push((cross(k, a, b, sign(p)), z));
                            }
                            // Two zeros between neighbours of one sign: the sum
                            // has a turn towards 0 there.
                            let Some((c, r)) = of(i + 1) else { continue };
                            let turns = sign(p) * sign(q) > 0.0
                                && sign(q) * sign(r) > 0.0
                                && q.l < p.l
                                && q.l < r.l;
                            if !turns {
                                continue;
                            }
                            let (mut lo, mut hi, mut low) = (a, c, q);
                            let mut turn = b;
                            for _ in 0..70 {
                                let (x, y) = (lo + 0.382 * (hi - lo), hi - 0.382 * (hi - lo));
                                let (v, w) = (one(x, k), one(y, k));
                                let (at, least) = if v.l < w.l || sign(v) * sign(q) <= 0.0 {
                                    hi = y;
                                    (x, v)
                                } else {
                                    lo = x;
                                    (y, w)
                                };
                                if least.l < low.l || sign(least) * sign(q) <= 0.0 {
                                    (turn, low) = (at, least);
                                }
                                if sign(low) * sign(q) <= 0.0 {
                                    break;
                                }
                            }
                            if sign(low) * sign(q) < 0.0 {
                                places.push((cross(k, a, turn, sign(q)), z));
                                places.push((cross(k, c, turn, sign(q)), z));
                            } else if low.l < p.l.min(r.l) - 3.0 {
                                places.push((turn, z));
                            }
                        }
                        if places.len() - known > MAX_ZEROS {
                            complete = false;
                            cut_short = true;
                        }
                    }
                    for (u, z) in places {
                        if more.len() >= MAX_OWN {
                            complete = false;
                            cut_short = true;
                            break;
                        }
                        let Some(d) = dyadic_exp(u, 52) else { continue };
                        let d = pa.num_ratio(if up { d } else { -d });
                        let id = pa.add(&[anchor.id, d]);
                        if let Some(at) = place_of(pa, id, cc) {
                            more.push((Anchor { id, at }, z));
                        }
                    }
                }
            }
            for (a, z) in more {
                if anchors
                    .iter()
                    .any(|b| ln_gap(&b.at, &a.at) == f64::NEG_INFINITY)
                {
                    continue;
                }
                if anchors.len() >= MAX_OWN {
                    complete = false;
                    cut_short = true;
                    break;
                }
                // With the zero as `f64` has it, and as it is: a term that
                // tells them apart is narrower than `f64` resolves here.
                if let Some(shifted) = shift_all(pa, &table, term, &mut shifts, a.id, true, var, cc)
                {
                    let near = f64_of(&a.at).unwrap_or(f64::NAN);
                    let read = |zero: Option<usize>| {
                        let mut at = at.borrow_mut();
                        table.values(&term.nodes, &shifted, -1e4, near, zero, &mut at);
                        product(
                            term.factors
                                .iter()
                                .map(|&f| at.get(f).copied().unwrap_or(UNREAD)),
                        )
                        .l
                    };
                    let (here, there) = (read(None), read(Some(z)));
                    // (Higher at the zero than `f64` sees next to it: a peak
                    // within a few ulps of `x`, which holds at most
                    // `e^there·2⁻⁴⁵·|x|`.  A term that is lower there, or a
                    // peak too small to matter, is no peak that was lost.)
                    if there.is_finite() && there - here > 1.0 {
                        hidden = hidden.max(there + near.abs().ln() - 45.0 * LN_2);
                    }
                }
                anchors.push(a);
            }
            anchors.sort_by(|a, b| a.at.cmp(&b.at).map_or(Ordering::Equal, |c| c.cmp(&0)));
        }
        // The roots of a polynomial of degree above 2 are anchors to `f64`
        // only: the term with the polynomial taken for 0 there against its
        // value, as for the zeros of inner sums.
        for &n in &term.nodes {
            let Some(Op::Leaf(leaf_index)) = table.ops.get(n) else {
                continue;
            };
            let high = table
                .leaves
                .get(*leaf_index)
                .is_some_and(|l| l.taylor.len() > 3);
            let Some(roots) = own.get(*leaf_index).filter(|_| high) else {
                continue;
            };
            for a in anchors.iter().filter(|a| roots.contains(&a.id)) {
                let Some(shifted) = shift_all(pa, &table, term, &mut shifts, a.id, true, var, cc)
                else {
                    continue;
                };
                let near = f64_of(&a.at).unwrap_or(f64::NAN);
                let read = |zero: Option<usize>| {
                    let mut at = at.borrow_mut();
                    table.values(&term.nodes, &shifted, -1e4, near, zero, &mut at);
                    product(
                        term.factors
                            .iter()
                            .map(|&f| at.get(f).copied().unwrap_or(UNREAD)),
                    )
                    .l
                };
                let (here, there) = (read(None), read(Some(n)));
                if there.is_finite() && (there - here > 1.0 || here.is_nan()) {
                    hidden = hidden.max(there + near.abs().ln() - 45.0 * LN_2);
                }
                // A pole at a complex root next to the anchor (`1/(1 +
                // 10⁸⁰·(x³ − 2)²)`): the least value of `c₀ + c₁y + c₂y²` is
                // `c₀·(1 − r)`, `r = c₁²/(4c₀c₂)`, at a `y` that `f64` does not
                // resolve.
                if there == f64::INFINITY {
                    let c = |k: f64| {
                        shifted
                            .leaves
                            .get(*leaf_index)
                            .and_then(|s| s.re.iter().find(|(p, _)| p.total_cmp(&k).is_eq()))
                            .map_or(f64::NEG_INFINITY, |(_, c)| c.l)
                    };
                    let (c0, c1, c2) = (c(0.0), c(1.0), c(2.0));
                    let ratio = 2.0 * c1 - c0 - c2 - 2.0 * LN_2;
                    let place = c1 - c2 - LN_2;
                    debug!(
                        near,
                        c0, c1, c2, ratio, place, "evalf: a pole next to an anchor"
                    );
                    if ratio > -0.5 && place < near.abs().ln() - 45.0 * LN_2 {
                        hidden = f64::INFINITY;
                    }
                }
            }
        }
        for (i, anchor) in anchors.iter().enumerate() {
            for up in [true, false] {
                let (next, stop) = if up {
                    (anchors.get(i + 1), hi.as_ref())
                } else {
                    (i.checked_sub(1).and_then(|j| anchors.get(j)), lo.as_ref())
                };
                // The range ends here, or `stop` nats out.
                let stop = stop.map_or(f64::INFINITY, |e| ln_gap(&e.at, &anchor.at));
                if stop == f64::NEG_INFINITY {
                    continue;
                }
                let top = next.map(|n| ln_gap(&n.at, &anchor.at) - LN_2);
                let Some(shifted) =
                    shift_all(pa, &table, term, &mut shifts, anchor.id, up, var, cc)
                else {
                    complete = false;
                    continue;
                };
                let near = f64_of(&anchor.at).unwrap_or(f64::NAN);
                // A scale beyond the span is not found by the search.
                blurred |= term.nodes.iter().any(|&n| match table.ops.get(n) {
                    Some(Op::Leaf(k)) => shifted.leaves.get(*k).is_some_and(|s| {
                        s.re.iter().any(|(k, c)| *k > 0.0 && c.l.abs() > SPAN * k)
                    }),
                    _ => false,
                });
                // The term's value at the distance `e^u`.
                let value = |u: f64| -> Signed {
                    evaluations.set(evaluations.get().saturating_add(weight));
                    let mut at = at.borrow_mut();
                    let y = u.exp();
                    let x = if up { near + y } else { near - y };
                    table.values(&term.nodes, &shifted, u, x, None, &mut at);
                    if term
                        .conditions
                        .iter()
                        .any(|(c, wanted)| table.holds(*c, &at) != *wanted)
                    {
                        return NOTHING;
                    }
                    product(
                        term.factors
                            .iter()
                            .map(|&f| at.get(f).copied().unwrap_or(UNREAD)),
                    )
                };
                let mass = |u: f64| -> f64 {
                    if u > stop {
                        return f64::NEG_INFINITY;
                    }
                    let m = value(u).l + u;
                    // (Below `e^−600` an exponential of the distance is 1 in
                    // `f64`, and `1/(e^x − 1)` has no value.)
                    let blind = m == f64::INFINITY && u < -600.0;
                    if m.is_nan() || blind {
                        f64::NEG_INFINITY
                    } else {
                        m
                    }
                };
                // What lies beyond the last node.
                for far in [false, true] {
                    if term.whole || far && (next.is_some() || stop.is_finite()) {
                        continue;
                    }
                    let u = if far { REACH } else { -REACH };
                    let v = value(u);
                    if v.l == f64::NEG_INFINITY {
                        continue;
                    }
                    // A value at the anchor and none from the first point of
                    // the search on: the term's mass lies closer
                    // (`e^{−|x|·10³⁰⁰⁰}`).
                    if !far && v.l.is_finite() && stop > -SPAN {
                        blurred |= value(-SPAN).l == f64::NEG_INFINITY;
                    }
                    let place = places
                        .iter()
                        .position(|p| *p == anchor.id)
                        .unwrap_or_else(|| {
                            places.push(anchor.id);
                            places.len() - 1
                        });
                    let orders = table.orders(&term.nodes, &shifted, far, &at.borrow());
                    let order = term
                        .factors
                        .iter()
                        .map(|&f| orders.get(f).copied().unwrap_or(Order::Unknown))
                        .fold(Order::Power { e: 0.0, logs: 0.0 }, |a, b| match (a, b) {
                            (Order::Unknown, _) | (_, Order::Unknown) => Order::Unknown,
                            (Order::Falls, _) | (_, Order::Falls) => Order::Falls,
                            (Order::Power { e: x, logs: p }, Order::Power { e: y, logs: q }) => {
                                Order::Power {
                                    e: x + y,
                                    logs: p + q,
                                }
                            }
                        });
                    let held = match order {
                        Order::Falls => continue,
                        // (Two such terms may cancel: `J₀(x)·(1 − tanh x)`.)
                        Order::Power { e, logs } if term.oscillates => {
                            endless |= far && e >= -1.0 && logs >= -1.0 && !several && fades;
                            None
                        }
                        Order::Power { e, .. } if v.l.is_finite() => {
                            let sigma = if far { -(1.0 + e) } else { 1.0 + e };
                            let held = if sigma > 0.0 {
                                v.l + u - sigma.ln()
                            } else {
                                f64::INFINITY
                            };
                            Some((held, sigma, v.s))
                        }
                        _ => None,
                    };
                    ends.push(EndMass {
                        place: (place, up, far),
                        held,
                    });
                }
                if evaluations.get() > MAX_STEPS {
                    complete = false;
                    cut_short = true;
                    continue;
                }
                if term.whole {
                    // What the terms found counts by the whole integrand:
                    // two terms that cancel there leave nothing.
                    for l in layers
                        .iter_mut()
                        .filter(|l| !l.whole && l.anchor == anchor.id && l.up == up)
                    {
                        // (Where they cancel to their rounding the sum is not
                        // known, and the term's own mass stands.)
                        // Nor where a function in it has no value.
                        table.listen();
                        let w = value(l.peak).l;
                        if w.is_finite() && !table.cancelled() {
                            l.ln_mass = w + l.peak + l.spread;
                        }
                    }
                }
                // Steps: a function of a polynomial that is 0 at the anchor
                // (`erf(3·10⁵·(x − 7/3))`, `1/(1 + e^{10⁶(x − 7)})`) changes at
                // the distance where the polynomial is 1.  It holds little
                // mass, but rules without a node there agree on a wrong step.
                for &n in &term.nodes {
                    let operand = match table.ops.get(n) {
                        Some(
                            Op::Tanh(c) | Op::Erfc(_, c) | Op::Exp(c) | Op::Sinh(c) | Op::Cosh(c),
                        ) => Some(*c),
                        Some(Op::Call(_, cs, _)) => cs.first().copied(),
                        Some(Op::Fading(f)) => Some(f.operand),
                        _ => None,
                    };
                    let Some(Op::Leaf(k)) = operand.and_then(|c| table.ops.get(c)) else {
                        continue;
                    };
                    let Some((power, c)) = shifted.leaves.get(*k).and_then(|l| l.re.first()) else {
                        continue;
                    };
                    let peak = -c.l / power;
                    if !peak.is_finite() || peak >= top.unwrap_or(f64::INFINITY).min(stop) {
                        continue;
                    }
                    layers.push(Layer {
                        anchor: anchor.id,
                        at: anchor.at.clone(),
                        up,
                        peak,
                        inner: None,
                        outer: Some(4.1),
                        half: [1.0, 1.0],
                        ln_mass: mass(peak),
                        spread: 0.0,
                        stepped: false,
                        whole: true,
                    });
                }
                let mut lost = f64::NEG_INFINITY;
                // The whole integrand where its terms cancel to the rounding
                // of their logarithms is noise: no new place is read off it
                // (`ln cosh x − x + ln 2` beyond `x = 18`).  A term with a
                // place of its own there has it from its own search, with the
                // noise as its size (above).  Nor where an expansion tells
                // what is left: with it `(sin(x) − x)/x³ + 10⁻⁹/√x` over
                // `[0, 1]` was cut where those two are equal, at `10⁻¹⁷`, and
                // took 7 s instead of 0.1.
                let clear = |u: f64| -> f64 {
                    table.listen();
                    let m = mass(u);
                    if term.whole && table.cancelled() {
                        f64::NEG_INFINITY
                    } else {
                        m
                    }
                };
                search(
                    &clear,
                    top,
                    stop,
                    fall,
                    &mut lost,
                    &mut |peak, inner, outer, half, height, ln_mass| {
                        let negative = value(peak).s < 0.0;
                        if !several && waves_only_so {
                            table.bare.set(true);
                            let [below, above] = half;
                            let most = (-4..=4)
                                .map(|k| f64::from(k) / 4.0)
                                .map(|k| peak + k * if k < 0.0 { below } else { above })
                                .map(&mass)
                                .fold(f64::NEG_INFINITY, f64::max);
                            table.bare.set(false);
                            felt = felt.max(most + ln_mass - height);
                        }
                        layers.push(Layer {
                            anchor: anchor.id,
                            at: anchor.at.clone(),
                            up,
                            peak,
                            inner,
                            outer,
                            half,
                            ln_mass,
                            spread: ln_mass - height,
                            stepped: !term.conditions.is_empty(),
                            whole: term.whole,
                        });
                        if let Some(s) = signs.get_mut(usize::from(negative))
                            && !term.whole
                        {
                            *s = true;
                        }
                    },
                );
                if lost > f64::NEG_INFINITY {
                    complete = false;
                    if !term.whole {
                        edge = edge.max(lost);
                        // Its sign counts too: `e^{−1/x²} − 1` has two terms
                        // that tend to constants, and only their sum decays.
                        for u in [-SPAN, SPAN.min(stop)] {
                            let v = value(u);
                            if v.l > f64::NEG_INFINITY
                                && let Some(s) = signs.get_mut(usize::from(v.s < 0.0))
                            {
                                *s = true;
                            }
                        }
                    }
                }
            }
        }
    }
    let best = layers
        .iter()
        .map(|l| l.ln_mass)
        .fold(f64::NEG_INFINITY, f64::max);
    if best == f64::NEG_INFINITY && !blurred && !cut_short {
        return None;
    }
    let least = best.min(0.0) - fall;
    layers.retain(|l| l.ln_mass >= least);
    layers.sort_by(|a, b| b.ln_mass.partial_cmp(&a.ln_mass).unwrap_or(Ordering::Equal));
    let dropped = layers
        .get(MAX_LAYERS)
        .map_or(f64::NEG_INFINITY, |l| l.ln_mass);
    if layers.len() > MAX_LAYERS {
        layers.truncate(MAX_LAYERS);
        complete = false;
    }
    let one_signed = signs != [true, true] && !terms.iter().any(|t| t.oscillates);
    // A place that was not found, of a term that nothing cancels.
    let unfound = blurred || hidden >= least || (one_signed && edge >= least);
    // (A map cut short by a limit vouches for nothing either.)
    let beyond_reach = unfound || beyond(&ends, least);
    debug!(
        terms = terms.len(),
        layers = layers.len(),
        evaluations = evaluations.get(),
        complete,
        beyond_reach,
        blurred,
        one_signed,
        edge,
        best,
        "evalf: the mass map of an integrand"
    );
    let single = !several && !terms.iter().any(|t| t.oscillates);
    // (That of `sin` and `cos` is not asked for its values.)
    let felt = Some(felt).filter(|m| !several && m.is_finite());
    // One term that is one wave times an envelope followed everywhere, whose
    // mass ends.
    let wave = match frequencies.as_slice() {
        [Some(l)] if !several && complete && !beyond_reach && edge == f64::NEG_INFINITY => Some(*l),
        _ => None,
    };
    let near = |e: &Option<Anchor>| e.as_ref().and_then(|a| f64_of(&a.at).ok());
    let logarithmic = table.logarithmic.get();
    let sizes = Sizes::new(pa, table, terms, var, cc).map(|s| {
        let far = positions
            .values()
            .flatten()
            .map(accuracy::part_lg)
            .fold(0.0f64, f64::max);
        let mut s = Sizes {
            beyond: (far + 2.0) * LN_2,
            wave,
            range: [
                near(&lo).unwrap_or(f64::NEG_INFINITY),
                near(&hi).unwrap_or(f64::INFINITY),
            ],
            ..s
        };
        s.total = s.envelope_mass(&layers);
        s
    });
    Some(MassMap {
        layers,
        complete,
        beyond_reach,
        one_signed,
        single,
        felt,
        cut_short,
        dropped,
        // (Of any size: `10⁻³⁰/x` diverges.)
        opposed: signs == [true, true] && edge > f64::NEG_INFINITY,
        logarithmic,
        endless,
        sizes,
    })
}

/// The integrand's size far out, where `evalf` has no value for it: the
/// logistic density `e^{−z}/(1 + e^{−z})²` overflows in both parts for `z <
/// −2³¹`, and is `e^{z}` there.
pub(super) struct Sizes {
    table: Table,
    terms: Vec<Term>,
    /// The leaves in the distance from 0, upwards and downwards.
    shifted: [Side; 2],
    /// It holds functions taken whole.
    calls: bool,
    at: RefCell<Vec<Signed>>,
    /// `ln` of the distance from 0 beyond which a size is read: four times
    /// that of every anchor, so that no polynomial cancels there.
    beyond: f64,
    /// `ln|a|` when the integrand is one term, `sin(ax + b)` or `cos(ax + b)`
    /// times an envelope that does not oscillate.
    wave: Option<f64>,
    /// The ends of the range, and `ln` of the mass of that envelope over it.
    range: [f64; 2],
    total: f64,
}

impl Sizes {
    /// `None` when a node is not followed in logarithms.
    fn new(
        pa: &mut Arena,
        table: Table,
        terms: Vec<Term>,
        var: ExprId,
        cc: &mut Consts,
    ) -> Option<Sizes> {
        if table.opaque {
            return None;
        }
        let used = |i: usize| terms.iter().any(|t| !t.whole && t.nodes.contains(&i));
        let read = |(i, op): (usize, &Op)| match op {
            Op::Unread => !used(i),
            // (A function whose size is known where `f64` has none.)
            Op::Call(_, _, ends) => !used(i) || ends.as_ref().is_some_and(|e| e.growth.is_some()),
            _ => true,
        };
        if !table.ops.iter().enumerate().all(read) {
            return None;
        }
        let calls = table
            .ops
            .iter()
            .any(|op| matches!(op, Op::Call(..) | Op::Fading(_)));
        let zero = pa.zero;
        let mut side = |up: bool| {
            table
                .leaves
                .iter()
                .map(|l| shift_leaf(pa, l, var, zero, up, cc))
                .collect::<Option<Vec<Shifted>>>()
                .map(|leaves| Side {
                    leaves,
                    ..Side::default()
                })
        };
        let shifted = [side(true)?, side(false)?];
        // (A complex polynomial counts by its modulus: no operand.)
        if calls
            && shifted
                .iter()
                .flat_map(|s| &s.leaves)
                .any(|s| !s.im.is_empty())
        {
            return None;
        }
        let at = RefCell::new(vec![UNREAD; table.ops.len()]);
        Some(Sizes {
            table,
            terms,
            shifted,
            calls,
            at,
            beyond: f64::INFINITY,
            wave: None,
            range: [f64::NEG_INFINITY, f64::INFINITY],
            total: f64::NAN,
        })
    }

    /// `ln` of the mass per e-fold of the envelope of a wave at the distance
    /// `e^u` from 0 (`up`: above it); `−∞` when it is not read.
    fn envelope(&self, up: bool, u: f64) -> f64 {
        let term = self.terms.iter().find(|t| !t.whole);
        let (Some(term), Some(shifted)) = (term, self.shifted.get(usize::from(!up))) else {
            return f64::NEG_INFINITY;
        };
        let mut at = self.at.borrow_mut();
        let y = u.exp();
        let x = if up { y } else { -y };
        let [low, high] = self.range;
        if x < low || x > high {
            return f64::NEG_INFINITY;
        }
        self.table.values(&term.nodes, shifted, u, x, None, &mut at);
        if term
            .conditions
            .iter()
            .any(|(c, wanted)| self.table.holds(*c, &at) != *wanted)
        {
            return f64::NEG_INFINITY;
        }
        let size = product(
            term.factors
                .iter()
                .map(|&f| at.get(f).copied().unwrap_or(UNREAD)),
        );
        let m = size.l + u;
        if m.is_nan() { f64::NEG_INFINITY } else { m }
    }

    /// `ln` of the mass of the envelope from the distance `e^u` from 0
    /// outwards (`out`) or inwards, by the trapezoidal rule in `u` on steps
    /// that grow by an eighth: a power law and a log-normal fall to a few
    /// percent, out to where `f64` logarithms end.
    fn held(&self, up: bool, u: f64, out: bool) -> f64 {
        let mut sum = f64::NEG_INFINITY;
        let (mut far, mut last) = (0.0f64, self.envelope(up, u));
        let mut next = 0.0625f64;
        while (u.abs() + next) < REACH {
            let m = self.envelope(up, if out { u + next } else { u - next });
            sum = ln_add(sum, ln_add(last, m) + (0.5 * (next - far)).ln());
            (far, last) = (next, m);
            next *= 1.125;
        }
        sum
    }

    /// `ln` of the mass of the envelope: the sum of its layers, or the mass on
    /// both sides of the largest one when that is more (the width of a layer
    /// is not followed beyond 40 nats).
    fn envelope_mass(&self, layers: &[Layer]) -> f64 {
        let listed = layers
            .iter()
            .fold(f64::NEG_INFINITY, |s, l| ln_add(s, l.ln_mass));
        let around = layers.first().and_then(|l| {
            let y = ratio_to_bigfloat(&dyadic_exp(l.peak, 12)?, ANCHOR_BITS, RM);
            let x = if l.up {
                l.at.add(&y, ANCHOR_BITS, RM)
            } else {
                l.at.sub(&y, ANCHOR_BITS, RM)
            };
            let (up, u) = (!x.is_negative(), accuracy::part_lg(&x) * LN_2);
            u.is_finite()
                .then(|| ln_add(self.held(up, u, true), self.held(up, u, false)))
        });
        around.map_or(listed, |a| listed.max(a))
    }

    /// The share of the envelope's mass where the wave is not resolved, from
    /// [`UNRESOLVED_SHARE`] on: beyond `2^WAVE_REACH/|a|`, and beyond the
    /// starts `ends` (`log₂` of their distance from 0, below and above) that
    /// the infinite pieces have after the last split.
    fn unresolved(&self, ends: [Option<f64>; 2]) -> Option<f64> {
        let fine = WAVE_REACH * LN_2 - self.wave?;
        let beyond = [false, true]
            .into_iter()
            .zip(ends)
            .filter_map(|(up, start)| Some(self.held(up, (start? * LN_2).max(fine), true)))
            .fold(f64::NEG_INFINITY, ln_add);
        let share = (beyond - self.total).exp();
        (share >= UNRESOLVED_SHARE).then_some(share)
    }

    /// `log₂` of a bound on the integrand's size at `x`, from the sum of its
    /// terms' sizes, when that lies below the exponent range by its `f64`
    /// logarithm, or below `small` (`log₂` of what counts as nothing there:
    /// `I₀(x)·e^{−x − x/10⁶}` at `x = 10¹³`, whose first factor overflows).
    /// Every step is a sum, a product or a multiple of logarithms, each to a
    /// relative `2⁻⁵²`; the bound leaves a relative `10⁻⁹`, and `2⁻⁴⁸` of the
    /// largest logarithm on the way (`x − x·(1 + 10⁻⁶)`).
    pub(super) fn below(&self, x: &BigFloat, small: f64) -> Option<f64> {
        if x.is_zero() {
            return None;
        }
        let u = accuracy::part_lg(x) * LN_2;
        if u < self.beyond {
            return None;
        }
        let shifted = self.shifted.get(usize::from(x.is_negative()))?;
        let mut at = self.at.borrow_mut();
        let mut top = f64::NEG_INFINITY;
        let place = f64_of(x).unwrap_or(f64::NAN);
        for term in self.terms.iter().filter(|t| !t.whole) {
            self.table.noise.set(false);
            self.table
                .values(&term.nodes, shifted, u, place, None, &mut at);
            // (Terms that cancel to the rounding of their logarithms have no
            // size here: `√(x² + 1) − x` is no 0 at `x = 10¹⁰`.)
            if self.calls && self.table.noise.get() {
                return None;
            }
            if term
                .conditions
                .iter()
                .any(|(c, wanted)| self.table.holds(*c, &at) != *wanted)
            {
                continue;
            }
            let l = product(
                term.factors
                    .iter()
                    .map(|&f| at.get(f).copied().unwrap_or(UNREAD)),
            )
            .l;
            // (A function that is 0 in `f64` may have underflowed.)
            let unread = |&i: &usize| {
                matches!(self.table.ops.get(i), Some(Op::Call(..) | Op::Fading(_)))
                    && at.get(i).is_none_or(|v| !v.l.is_finite())
            };
            if l.is_nan() || term.nodes.iter().any(unread) {
                return None;
            }
            // (Each term with its own rounding: a Gaussian's `−10³³` is none
            // of `cosh⁻²`'s.)
            let rounded = term
                .nodes
                .iter()
                .filter_map(|&i| at.get(i))
                .map(|v| v.l.abs())
                .filter(|l| l.is_finite())
                .fold(0.0, f64::max);
            top = top.max(l + rounded * (-48f64).exp2());
        }
        let lg = (top * LOG2_E * (1.0 - 1e-9)).max(-1e300) + 8.0;
        (lg < (0.99 * accuracy::UNDERFLOW).max(small)).then_some(lg)
    }
}

/// `ln(e^a + e^b)`.
fn ln_add(a: f64, b: f64) -> f64 {
    let (top, low) = if a >= b { (a, b) } else { (b, a) };
    if low > f64::NEG_INFINITY && top < f64::INFINITY {
        top + (low - top).exp().ln_1p()
    } else {
        top
    }
}

/// `ln|a|` of the frequency of a wave whose argument `arg` is `a·var + b`;
/// `None` for another argument.
fn ln_frequency(pa: &mut Arena, arg: ExprId, var: ExprId, cc: &mut Consts) -> Option<f64> {
    let post = walk::post_order_ids(pa, arg);
    if degrees(pa, &post, var).get(&arg).copied().flatten() != Some(1) {
        return None;
    }
    let (zero, one) = (pa.zero, pa.int(1));
    let at_zero = crate::transforms::subs::subs(pa, arg, var, zero);
    let at_one = crate::transforms::subs::subs(pa, arg, var, one);
    let slope = pa.sub(at_one, at_zero);
    let l = accuracy::part_lg(&real_constant(pa, slope, CONSTANT_BITS, cc)?) * LN_2;
    l.is_finite().then_some(l)
}

/// The exponents in `body` that depend on `stand` alone.
fn exponents(pa: &Arena, body: ExprId, var: ExprId, stand: ExprId) -> Vec<ExprId> {
    walk::post_order_ids(pa, body)
        .into_iter()
        .filter_map(|id| match pa.node(id) {
            ExprNode::Exp(g) => Some(*g),
            _ => None,
        })
        .filter(|&g| walk::contains(pa, g, stand) && !walk::contains(pa, g, var))
        .collect()
}

/// Those of the `values` of the wave `stand` at which some exponential of it
/// is within `SWING/2` nats of its largest: the others hold no peak.  All of
/// them for a wave without an exponential.
fn near_peaks(
    pa: &mut Arena,
    body: ExprId,
    var: ExprId,
    stand: ExprId,
    values: Vec<ExprId>,
    cc: &mut Consts,
) -> Vec<ExprId> {
    let exponents = exponents(pa, body, var, stand);
    if exponents.is_empty() {
        return values;
    }
    let mut keep = vec![false; values.len()];
    for g in exponents {
        let mut read = Vec::new();
        for &r in &values {
            let inside = real_constant(pa, r, CONSTANT_BITS, cc)
                .and_then(|v| f64_of(&v).ok())
                .is_some_and(|v| v.abs() <= 1.0);
            let v = crate::transforms::subs::subs(pa, g, stand, r);
            read.push(
                real_constant(pa, v, CONSTANT_BITS, cc)
                    .filter(|_| inside)
                    .and_then(|v| f64_of(&v).ok())
                    .unwrap_or(f64::NEG_INFINITY),
            );
        }
        let most = read.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for (k, v) in keep.iter_mut().zip(&read) {
            *k |= *v > f64::NEG_INFINITY && most - v <= SWING / 2.0;
        }
    }
    values
        .into_iter()
        .zip(keep)
        .filter_map(|(r, k)| k.then_some(r))
        .collect()
}

/// Does an exponential in `body` whose exponent depends on `stand` (a wave,
/// between −1 and 1) alone change by more than [`SWING`] nats?
fn swings(pa: &mut Arena, body: ExprId, var: ExprId, stand: ExprId, cc: &mut Consts) -> bool {
    let ends = [pa.int(-1), pa.zero, pa.int(1)];
    let high = Q::from_integer(BigInt::from(1000));
    let power = walk::post_order_ids(pa, body).into_iter().any(|id| {
        matches!(pa.node(id), ExprNode::Pow(b, e)
            if walk::contains(pa, *b, stand)
                && !walk::contains(pa, *b, var)
                && pa.as_num(*e).is_some_and(|e| e > &high))
    });
    if power {
        return true;
    }
    for g in exponents(pa, body, var, stand) {
        let mut read = Vec::new();
        for e in ends {
            let v = crate::transforms::subs::subs(pa, g, stand, e);
            read.extend(real_constant(pa, v, CONSTANT_BITS, cc).and_then(|v| f64_of(&v).ok()));
        }
        let most = read.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let least = read.iter().copied().fold(f64::INFINITY, f64::min);
        if most - least > SWING {
            return true;
        }
    }
    false
}

/// The leaves of `term` in the distance from the anchor, computed once per
/// anchor and side (`None` when one cannot be read there).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn shift_all(
    pa: &mut Arena,
    table: &Table,
    term: &Term,
    shifts: &mut Sides,
    anchor: ExprId,
    up: bool,
    var: ExprId,
    cc: &mut Consts,
) -> Option<Side> {
    let shifted = shifts
        .leaves
        .entry((anchor, up))
        .or_insert_with(|| vec![None; table.leaves.len()]);
    for &n in &term.nodes {
        if let Some(Op::Leaf(k)) = table.ops.get(n)
            && let Some(slot) = shifted.get_mut(*k)
            && slot.is_none()
            && let Some(leaf) = table.leaves.get(*k)
        {
            *slot = Some(shift_leaf(pa, leaf, var, anchor, up, cc)?);
        }
    }
    let mut side = Side {
        leaves: shifted
            .iter()
            .map(|s| s.clone().unwrap_or_default())
            .collect(),
        heads: FxHashMap::default(),
    };
    // (A place read off `f64` values is no point where parts cancel exactly.)
    let exact = pa
        .as_num(anchor)
        .is_some_and(|q| q.numer().bits() <= 32 && q.denom().bits() <= 32);
    if !exact {
        return Some(side);
    }
    let near = pa.as_num(anchor).and_then(ratio_to_f64)?;
    let read = |u: f64, side: &Side| {
        let mut at = vec![UNREAD; table.ops.len()];
        let y = u.exp();
        let x = if up { near + y } else { near - y };
        table.values(&term.nodes, side, u, x, None, &mut at);
        at
    };
    // A sum that is its rounding at a distance of order 1 as well is not read
    // on this side, and its expansion at one anchor would be half a map:
    // `10³⁰·(ln(x + 10³⁰) − ln(10³⁰ + 1/3))` over `[−1, 1]`.
    let away = read(-1.0, &side);
    let lost = |i: usize| {
        let l = |k: usize| away.get(k).map_or(f64::NAN, |v| v.l);
        let top = match table.ops.get(i) {
            Some(Op::Add(cs)) => cs.iter().map(|&c| l(c)).fold(f64::NEG_INFINITY, f64::max),
            _ => 0.0,
        };
        l(i) < top - 46.0 * LN_2 + top.abs().ln_1p()
    };
    // (Again for a sum of sums that cancel.)
    for _ in 0..3 {
        *table.unsettled.borrow_mut() = Some(Vec::new());
        for u in [-30.0, -200.0, -1000.0, -4000.0] {
            read(u, &side);
        }
        let nodes = table.unsettled.borrow_mut().take().unwrap_or_default();
        let mut more = false;
        for i in nodes.into_iter().filter(|&i| !lost(i)) {
            let key = (anchor, up, i);
            if !shifts.heads.contains_key(&key) {
                let id = table.memo.iter().find(|(_, n)| **n == i).map(|(id, _)| *id);
                let head = match id {
                    Some(id) if shifts.heads.len() < MAX_HEADS => {
                        Head::new(pa, id, var, anchor, up, cc)
                    }
                    _ => None,
                };
                shifts.heads.insert(key, head);
            }
            if let Some(Some(head)) = shifts.heads.get(&key) {
                more |= side.heads.insert(i, head.clone()).is_none();
            }
        }
        if !more {
            break;
        }
    }
    Some(side)
}

/// The values of `u` below `limit` at which a side is read, and `limit`.
fn grid(limit: f64) -> Vec<f64> {
    let scale = BEND.sinh();
    let mut grid: Vec<f64> = (-HALF_GRID..=HALF_GRID)
        .map(|i| SPAN * (f64::from(i) / f64::from(HALF_GRID) * BEND).sinh() / scale)
        .filter(|&u| u < limit)
        .collect();
    if limit.is_finite() {
        grid.push(limit);
    }
    grid
}

/// Has an operand changed by 1 or more between the anchor and here?  (Within
/// less a Bessel function does not run through its wave, and its value tells
/// more than its envelope: a factor `10^−4` wide at a zero of `J₀`.)
fn turned(near: Option<&Near>) -> bool {
    near.copied()
        .flatten()
        .is_none_or(|(base, d)| base.abs().ln() + d.l >= 0.0)
}

/// The base and the exponent of `f` when it is a power up to the 8th, or `f`
/// itself.  (`cos^6000` is a row of narrow peaks, no wave.)
fn wave_power(pa: &Arena, f: ExprId) -> (ExprId, Option<f64>) {
    let most = Q::from_integer(BigInt::from(8));
    match pa.node(f) {
        ExprNode::Pow(b, e) => match pa.as_num(*e) {
            Some(q) if q > &Q::zero() && q <= &most => (*b, ratio_to_f64(q)),
            _ => (f, None),
        },
        _ => (f, None),
    }
}

/// Is `f` a `sin` or `cos` that depends on `var`, or a power of one up to
/// the 8th?
fn is_wave_factor(pa: &Arena, f: ExprId, var: ExprId) -> bool {
    let (base, _) = wave_power(pa, f);
    matches!(pa.node(base), ExprNode::Sin(_) | ExprNode::Cos(_)) && walk::contains(pa, base, var)
}

/// The points where `sin(ax + b)` or `cos(ax + b)`, inside another function
/// of the integrand, takes a value `r` at which that function may peak: the
/// roots and the vertices of the polynomials in it (degree 1 and 2), and
/// `±1`.  `exp(−10⁶(sin x − 1/2)²)` peaks where `sin x = 1/2`; up to 0.60.1
/// one of two such peaks was lost.  More than [`MAX_ANCHORS`] of them, an
/// argument that is not linear, or an infinite range: `complete` is cleared,
/// and `blurred` set when the wave decides a condition (its windows may be
/// narrow) or an exponential of it swings by more than [`SWING`] nats, whose
/// peaks are then too narrow to be met by chance.
#[allow(clippy::too_many_arguments)]
fn wave_anchors(
    pa: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: Option<&Anchor>,
    hi: Option<&Anchor>,
    complete: &mut bool,
    blurred: &mut bool,
    cc: &mut Consts,
) -> Vec<ExprId> {
    let post = walk::post_order_ids(pa, body);
    // The waves that are more than a factor of a term.
    let mut waves: Vec<ExprId> = Vec::new();
    for &id in &post {
        let inside: Vec<ExprId> = match pa.node(id) {
            ExprNode::Add(_) | ExprNode::Mul(_) | ExprNode::Neg(_) | ExprNode::Piecewise(_) => {
                continue;
            }
            ExprNode::Pow(b, e) if is_wave_factor(pa, id, var) => {
                let _ = b;
                vec![*e]
            }
            node => node.children().to_vec(),
        };
        for c in inside {
            for w in walk::post_order_ids(pa, c) {
                if matches!(pa.node(w), ExprNode::Sin(_) | ExprNode::Cos(_))
                    && is_wave_factor(pa, w, var)
                    && !waves.contains(&w)
                {
                    waves.push(w);
                }
            }
        }
    }
    let mut out: Vec<ExprId> = Vec::new();
    for wave in waves {
        let (argument, cosine) = match pa.node(wave) {
            ExprNode::Sin(a) => (*a, false),
            ExprNode::Cos(a) => (*a, true),
            _ => continue,
        };
        let inner = walk::post_order_ids(pa, argument);
        let linear = degrees(pa, &inner, var).get(&argument).copied().flatten() == Some(1);
        // (A symbol of its own stands for the wave.)
        let stand = pa.symbol("_mass_wave");
        let inside = crate::transforms::subs::subs(pa, body, wave, stand);
        let conditional = post
            .iter()
            .any(|&id| super::is_condition(pa.node(id)) && walk::contains(pa, id, wave));
        let sharp = conditional || swings(pa, inside, var, stand, cc);
        let (Some(lo), Some(hi), true) = (lo, hi, linear) else {
            *complete = false;
            *blurred |= sharp;
            continue;
        };
        let zero = pa.zero;
        let slope = crate::transforms::diff::diff(pa, argument, var);
        let offset = crate::transforms::subs::subs(pa, argument, var, zero);
        let read = |pa: &Arena, id: ExprId, cc: &mut Consts| {
            real_constant(pa, id, CONSTANT_BITS, cc).and_then(|v| f64_of(&v).ok())
        };
        let (Some(a), Some(b)) = (read(pa, slope, cc), read(pa, offset, cc)) else {
            *complete = false;
            continue;
        };
        let mut values = vec![pa.int(1), pa.int(-1)];
        let post = walk::post_order_ids(pa, inside);
        let degree = degrees(pa, &post, stand);
        for &id in &post {
            let d = degree.get(&id).copied().flatten();
            if matches!(pa.node(id), ExprNode::Add(_)) && matches!(d, Some(1 | 2)) {
                let mut t = Table::default();
                t.leaf(pa, id, stand, d.unwrap_or(1));
                if let Some(leaf) = t.leaves.first() {
                    values.extend(leaf_anchors(pa, leaf, stand, cc).unwrap_or_default());
                }
            }
        }
        values.push(zero);
        let ends = [f64_of(&lo.at), f64_of(&hi.at)].map(|e| a * e.unwrap_or(f64::NAN) + b);
        let (first, last) = (ends[0].min(ends[1]), ends[0].max(ends[1]));
        let turn = std::f64::consts::TAU;
        let turns = (last - first) / turn;
        // (Far from 0 the count of turns is rounded, and beyond `2^53` a next
        // turn is the same number: a draft did not end for `exp(sin(x +
        // 10¹⁷))`.)
        let far = first.abs().max(last.abs()) >= 40f64.exp2();
        if turns.is_nan() || turns >= MAX_ANCHORS as f64 || far {
            *complete = false;
            *blurred |= sharp;
            continue;
        }
        let pi = pa.pi();
        let values = near_peaks(pa, inside, var, stand, values, cc);
        for r in values {
            let Some(v) = read(pa, r, cc).filter(|v| v.abs() <= 1.0) else {
                continue;
            };
            // `sin θ = r` at `asin r` and `π − asin r`, `cos θ = r` at
            // `±acos r`, and full turns from there.
            let (angle, other, at, mirror) = if cosine {
                let t = pa.acos(r);
                (t, pa.neg(t), v.acos(), -v.acos())
            } else {
                let t = pa.asin(r);
                (t, pa.sub(pi, t), v.asin(), std::f64::consts::PI - v.asin())
            };
            for (angle, at) in [(angle, at), (other, mirror)] {
                let from = ((first - at) / turn).ceil();
                let to = ((last - at) / turn).floor();
                let count = crate::base::cast::f64_to_i64(to - from).unwrap_or(-1);
                let start = crate::base::cast::f64_to_i64(from).unwrap_or(0);
                for step in 0..=count.min(MAX_ANCHORS as i64) {
                    if out.len() >= MAX_ANCHORS {
                        *complete = false;
                        *blurred |= sharp;
                        return out;
                    }
                    let n = pa.int((start + step).saturating_mul(2));
                    let turns = pa.mul(&[n, pi]);
                    let shift = pa.neg(offset);
                    let theta = pa.add(&[angle, turns, shift]);
                    let x = pa.div(theta, slope);
                    if !out.contains(&x) {
                        out.push(x);
                    }
                }
            }
        }
    }
    out
}

/// Can the integrand concentrate anywhere: does it hold a function of `var`
/// other than `sin`, `cos`, `abs`, `ln` and powers up to the 16th
/// (`x^10000` has its mass within `10⁻⁴` of 1)?
fn concentrates(pa: &Arena, body: ExprId, var: ExprId) -> bool {
    let high = Q::from_integer(BigInt::from(16));
    let post = walk::post_order_ids(pa, body);
    let mut with: FxHashSet<ExprId> = FxHashSet::default();
    for id in post {
        let node = pa.node(id);
        if id != var && !node.children().iter().any(|c| with.contains(c)) {
            continue;
        }
        with.insert(id);
        // A list of what is harmless: any other function may hold a pulse
        // (`tanh(10⁶x + 1) − tanh(10⁶x − 1)`).
        let found = match node {
            ExprNode::Add(_)
            | ExprNode::Mul(_)
            | ExprNode::Neg(_)
            | ExprNode::Sin(_)
            | ExprNode::Cos(_)
            | ExprNode::Abs(_)
            | ExprNode::Ln(_) => false,
            ExprNode::Pow(_, e) => pa
                .as_num(*e)
                .is_none_or(|e| !e.is_integer() || e < &Q::zero() || e > &high),
            _ => id != var,
        };
        if found {
            return true;
        }
    }
    false
}

/// Does a term hold more than `e^least` beyond the last node at some end,
/// where no other term may cancel it: every term's order there is known,
/// and none of the opposite sign is as singular?  (`(e^{−x} − e^{−2x})/x` at
/// 0 has two divergent terms and converges.)
fn beyond(ends: &[EndMass], least: f64) -> bool {
    ends.iter().any(|e| {
        let Some((held, sigma, sign)) = e.held else {
            return false;
        };
        held >= least
            && ends.iter().filter(|o| o.place == e.place).all(|o| {
                o.held
                    .is_some_and(|(_, s, other)| other == sign || s > sigma + 1e-9)
            })
    })
}

/// The maxima of `mass` (`ln` of the mass per e-fold at the distance `e^u`)
/// for `u ≤ top`, each given to `found` with its edges, half-widths and
/// size.  `top` is half the distance to the next anchor (`None`: none), and
/// beyond `stop` the range has ended.  `lost` gets the mass per e-fold at
/// an end of the span where a maximum lies beyond it, or everywhere on it.
#[allow(clippy::type_complexity)]
fn search(
    mass: &dyn Fn(f64) -> f64,
    top: Option<f64>,
    stop: f64,
    fall: f64,
    lost: &mut f64,
    found: &mut dyn FnMut(f64, Option<f64>, Option<f64>, [f64; 2], f64, f64),
) {
    let limit = top.unwrap_or(f64::INFINITY).min(stop);
    let grid = grid(limit);
    // (To `2^−20`: on a plateau, `x⁻²·erf x` next to 0, the rounding made a
    // dozen maxima, each a cut.)
    let level = |m: f64| (m * 1_048_576.0).round() / 1_048_576.0;
    let values: Vec<f64> = grid.iter().map(|&u| level(mass(u))).collect();
    let low = f64::NEG_INFINITY;
    let get = |v: &[f64], i: Option<usize>| i.and_then(|i| v.get(i)).copied();
    for (i, (&u, &m)) in grid.iter().zip(&values).enumerate() {
        let before = get(&values, i.checked_sub(1)).unwrap_or(low);
        let after = get(&values, Some(i + 1)).unwrap_or(low);
        if m == before && m == after && m.is_finite() {
            // (As much on every scale within 40 nats, `1/x`: no place.)
            if [u - 40.0, u + 40.0].iter().all(|&v| level(mass(v)) == m) {
                *lost = lost.max(m);
            }
            continue;
        }
        if m == low || m < before || m < after || (m == before && m == after) {
            continue;
        }
        let last = i + 1 == grid.len();
        if i == 0 || (last && !limit.is_finite()) || !m.is_finite() {
            // (Still rising there: the maximum beyond may have any size, or
            // the integral diverges.)
            // (Not falling at `e^−5000`: `10⁻¹⁷⁵/x` diverges as well.  A size
            // of `e^−10²⁰⁰` does not tell the distance.)
            let next = if last { before } else { after };
            *lost = if m > next + 1.0 || (i == 0 && !last && m.abs() < 1e12) {
                f64::INFINITY
            } else {
                lost.max(m)
            };
            continue;
        }
        // The bracketing triple `a < peak < b`, by golden sections.
        let mut a = get(&grid, i.checked_sub(1)).unwrap_or(u);
        let mut b = get(&grid, Some(i + 1)).unwrap_or(u);
        let (mut peak, mut height) = (u, m);
        for step in 0..120 {
            let settled = if step < 60 {
                b - a < 1e-3
            } else {
                height - mass(a).min(mass(b)) < 0.05
            };
            if settled && step >= 60 {
                break;
            }
            if settled {
                // (A peak narrower than that takes more steps.)
                if height - mass(a).min(mass(b)) < 0.05 {
                    break;
                }
            }
            let p = if b - peak > peak - a {
                peak + 0.381_966 * (b - peak)
            } else {
                peak - 0.381_966 * (peak - a)
            };
            let q = mass(p);
            if q >= height {
                if p > peak {
                    a = peak;
                } else {
                    b = peak;
                }
                (peak, height) = (p, q);
            } else if p > peak {
                b = p;
            } else {
                a = p;
            }
        }
        // Nats from the peak to a fall by `drop`, within `window`.
        let edge = |up: bool, drop: f64, window: f64| -> Option<f64> {
            let at = |d: f64| mass(if up { peak + d } else { peak - d });
            let mut d = 1e-9;
            while d < window && at(d) > height - drop {
                d *= 4.0;
            }
            if d >= window {
                d = window;
                if at(d) > height - drop {
                    return None;
                }
            }
            let (mut inside, mut outside) = (d / 4.0, d);
            for _ in 0..12 {
                let h = 0.5 * (inside + outside);
                if at(h) > height - drop {
                    inside = h;
                } else {
                    outside = h;
                }
            }
            Some(outside)
        };
        let half = [
            edge(false, 1.0, 40.0).unwrap_or(40.0),
            edge(true, 1.0, 40.0).unwrap_or(40.0),
        ];
        let width = half.iter().sum::<f64>().min(60.0);
        if half.iter().all(|&h| h >= 40.0) {
            // As much on every scale (`1/x`): no place to cut at.
            *lost = lost.max(height);
            continue;
        }
        found(
            peak,
            edge(false, fall, 11.0),
            edge(true, fall, 11.0),
            half,
            height,
            height + width.ln(),
        );
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// The cuts of the arbitrary-precision quadrature
// ═══════════════════════════════════════════════════════════════════════════

/// `e^u` to `bits + 1` bits, exactly a dyadic rational.
fn dyadic_exp(u: f64, bits: u32) -> Option<Q> {
    let lg = u * LOG2_E;
    let k = crate::base::cast::f64_to_i64(lg.floor())?;
    let bits = bits.clamp(11, 52);
    let m = ((lg - lg.floor()).exp2() * f64::from(bits).exp2()).round();
    let m = crate::base::cast::f64_to_i64(m)?;
    let shift = k - i64::from(bits);
    let m = BigInt::from(m);
    let bits = usize::try_from(shift.unsigned_abs()).ok()?;
    Some(if shift >= 0 {
        Q::from_integer(m << bits)
    } else {
        Q::new(m, BigInt::one() << bits)
    })
}

/// A point of the split: its place, `log₂` of its distance from the peak it
/// belongs to and of the width of that peak (`−∞` for an anchor and a
/// breakpoint).
struct Cut {
    id: ExprId,
    at: BigFloat,
    lg: f64,
    width: f64,
    /// `log₂` of the gap to the next point below which the cut is left out:
    /// a 64th of the width of a peak for a cut at it, half the distance from
    /// the peak for one where it has fallen (31 terms `x^k·e^{−x}` have
    /// their edges close together, and 40 pieces for them took 12 s).
    apart: f64,
}

/// The pieces for the arbitrary-precision quadrature of `body` in `var`
/// between `lo` and `hi` (`None`: infinite) at `prec` bits, whose
/// breakpoints are `points`; `None` when nothing changes: the integrand
/// does not concentrate, or an end or a breakpoint is not an exact
/// expression.
#[allow(clippy::too_many_arguments)]
pub(super) fn guide(
    pa: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: Option<&End>,
    hi: Option<&End>,
    points: &[End],
    prec: usize,
    cc: &mut Consts,
) -> Option<Guide> {
    let mut exact = |e: Option<&End>| match e {
        Some(e) => e.exact(pa).map(Some),
        None => Some(None),
    };
    let (lo, hi) = (exact(lo)?, exact(hi)?);
    let also: Vec<ExprId> = points
        .iter()
        .map(|p| p.exact(pa))
        .collect::<Option<Vec<ExprId>>>()?;
    let fall = (prec.saturating_sub(40).max(40)) as f64 * LN_2;
    let map = mass_map(pa, body, var, lo, hi, &also, fall, cc)?;
    // Terms that leave `10⁻⁸⁰/x` at an end: no node's value shows that.
    let diverges = map.opposed && {
        let mut near = |p: ExprId| {
            real_constant(pa, p, 64, cc)
                .and_then(|v| f64_of(&v).ok())
                .unwrap_or(f64::NAN)
        };
        let low = lo.map_or(f64::NEG_INFINITY, &mut near);
        let high = hi.map_or(f64::INFINITY, &mut near);
        let mut points = vec![low, high];
        points.extend(also.iter().map(|&p| near(p)));
        let mut f = quad::Integrand::new(pa, body, var);
        head_persists(&mut f, &points, low, high, f64::INFINITY, 1e-6, cc)
    };
    // A breakpoint and the root of a polynomial may be one number in two
    // forms: the anchor of a layer there is the breakpoint.  In a draft both
    // stayed, `2^−190` apart by their roundings, and no node of the piece
    // between them told whether `s·z + m ≥ 0` holds there (`m` the mean of
    // `1/2·ChiSquared(8e/3) + 1/2·Normal(0, 1)`): the moments of the law
    // were refused.
    let marks: Vec<(ExprId, BigFloat)> = also
        .iter()
        .filter_map(|&p| place_of(pa, p, cc).map(|at| (p, at)))
        .collect();
    let anchor_of = |l: &Layer| {
        marks
            .iter()
            .find(|(p, at)| *p == l.anchor || ln_gap(at, &l.at) == f64::NEG_INFINITY)
            .map_or(l.anchor, |(p, _)| *p)
    };
    // The bits that tell the closest cut from its anchor.
    let mut deepest = 0.0f64;
    let mut placed: Vec<(ExprId, bool, f64, f64, f64)> = Vec::new();
    let mut anchors: Vec<(ExprId, f64)> = Vec::new();
    let edges: Vec<BigFloat> = map
        .layers
        .iter()
        .filter_map(|l| {
            let y = dyadic_exp(l.peak + l.outer.unwrap_or(0.0), 12)?;
            let y = ratio_to_bigfloat(&y, ANCHOR_BITS, RM);
            Some(if l.up {
                l.at.add(&y, ANCHOR_BITS, RM)
            } else {
                l.at.sub(&y, ANCHOR_BITS, RM)
            })
        })
        .collect();
    let bounds: Vec<BigFloat> = [lo, hi]
        .into_iter()
        .flatten()
        .filter_map(|p| place_of(pa, p, cc))
        .chain(marks.iter().map(|(_, at)| at.clone()))
        .chain(edges)
        .collect();
    for l in &map.layers {
        let near = l.peak * LOG2_E;
        let anchor = anchor_of(l);
        match anchors.iter_mut().find(|(a, _)| *a == anchor) {
            Some((_, nearest)) => *nearest = nearest.min(near),
            None => anchors.push((anchor, near)),
        }
        let mut offsets = Vec::new();
        if let Some(d) = l.inner.filter(|&d| d < 3.0) {
            offsets.push(l.peak - d);
            offsets.push(l.peak);
        }
        match l.outer {
            Some(d) => offsets.push(l.peak + d),
            // A power tail: an infinite piece beyond the peak has the unit of
            // its distance; up to a far breakpoint or end it is cut every 12
            // octaves (a finite piece of 50 decades has its mass next to one
            // end).
            None => {
                offsets.push(l.peak);
                let next = bounds
                    .iter()
                    .filter(|p| {
                        p.cmp(&l.at)
                            .is_some_and(|o| if l.up { o > 0 } else { o < 0 })
                    })
                    .map(|p| ln_gap(p, &l.at))
                    .filter(|&d| d > l.peak + 1.0)
                    .fold(f64::INFINITY, f64::min);
                if next.is_finite() {
                    offsets.extend(
                        (1..=TAIL_CUTS)
                            .map(|k| l.peak + 8.3 * f64::from(k))
                            .take_while(|&u| u < next - 2.0),
                    );
                }
            }
        }
        // The width of the peak, and the distance of a cut from it: `e^u`
        // and less where the peak is narrow at its distance from the anchor.
        let broad = l.half.iter().copied().fold(0.0f64, f64::max).min(1.0);
        let width = near + broad.log2();
        for u in offsets {
            if placed.len() < MAX_CUTS && u.is_finite() {
                let from = (u - l.peak).abs();
                let lg = if from > 0.0 {
                    u.max(l.peak) * LOG2_E + (-(-from).exp_m1()).log2()
                } else {
                    width
                };
                placed.push((anchor, l.up, u, lg, width));
                deepest = deepest.min(width);
            }
        }
    }
    let size = anchors
        .iter()
        .map(|(a, _)| a)
        .chain(&also)
        .filter_map(|&a| real_constant(pa, a, 64, cc))
        .map(|v| accuracy::part_lg(&v))
        .fold(0.0f64, f64::max);
    let bits = (128.0 + size - deepest).clamp(192.0, 20_000.0) as usize;
    let mut cuts: Vec<Cut> = Vec::new();
    for &id in also.iter().chain(anchors.iter().map(|(a, _)| a)) {
        cuts.push(Cut {
            id,
            at: real_constant(pa, id, bits, cc)?,
            lg: f64::NEG_INFINITY,
            width: f64::NEG_INFINITY,
            apart: f64::NEG_INFINITY,
        });
    }
    for (anchor, up, u, lg, width) in placed {
        // As many bits as tell the cuts of a narrow peak apart.
        let fine = (u * LOG2_E - width).clamp(0.0, 40.0) as u32;
        let q = dyadic_exp(u, 12 + fine)?;
        let offset = pa.num_ratio(if up { q } else { -q });
        let id = pa.add(&[anchor, offset]);
        cuts.push(Cut {
            id,
            at: real_constant(pa, id, bits, cc)?,
            lg,
            width,
            apart: if lg > width + 1.0 {
                lg - 1.0
            } else {
                width - 6.0
            },
        });
    }
    let ends = [lo, hi].map(|e| e.and_then(|e| real_constant(pa, e, bits, cc)));
    let [lo_at, hi_at] = &ends;
    // A cut next to an end of the range (within a 64th of the width of its
    // peak) would leave a sliver, as one next to another point does.
    let gap = |a: &BigFloat, b: &BigFloat| accuracy::part_lg(&a.sub(b, bits, RM));
    cuts.retain(|c| {
        let above = lo_at
            .as_ref()
            .is_none_or(|l| c.at.cmp(l).is_some_and(|o| o > 0) && gap(&c.at, l) >= c.width - 6.0);
        let below = hi_at
            .as_ref()
            .is_none_or(|h| c.at.cmp(h).is_some_and(|o| o < 0) && gap(&c.at, h) >= c.width - 6.0);
        above && below
    });
    cuts.sort_by(|a, b| a.at.cmp(&b.at).map_or(Ordering::Equal, |c| c.cmp(&0)));
    let mut kept: Vec<Cut> = Vec::new();
    for c in cuts {
        let Some(k) = kept.last() else {
            kept.push(c);
            continue;
        };
        let g = gap(&c.at, &k.at);
        if g == f64::NEG_INFINITY {
            // The same point: an anchor stays.
            if k.width > c.width {
                kept.pop();
                kept.push(c);
            }
        } else if g < c.apart {
            continue;
        } else if g < k.apart {
            kept.pop();
            kept.push(c);
        } else {
            kept.push(c);
        }
    }
    // The unit of an infinite piece: the distance of the last cut from its
    // anchor, or the extent of the cuts next to an anchor.
    let unit = |c: Option<&Cut>| -> i32 {
        let Some(c) = c else { return 0 };
        let lg = if c.lg.is_finite() {
            c.lg
        } else {
            match (kept.first(), kept.last()) {
                (Some(a), Some(b)) if kept.len() > 1 => gap(&a.at, &b.at),
                _ => 0.0,
            }
        };
        // (Up to `2^10` the unit scale resolves the tail as well, and its
        // nodes stay below `x ≈ 2·10⁸`, where `cosh x` still has a value.)
        crate::base::cast::f64_to_i64(lg.round())
            .and_then(|k| i32::try_from(k).ok())
            .filter(|k| !(0..=10).contains(k))
            .map_or(0, |k| k.clamp(-4000, 4000))
    };
    let scales = [unit(kept.first()), unit(kept.last())];
    let as_end = |id: ExprId| match pa.as_num(id) {
        Some(q) => End::Rational(q.clone()),
        None => End::Expr(id),
    };
    let best = map.layers.first().map(|l| l.ln_mass * LOG2_E);
    // Where the infinite pieces begin after their last split: each split at
    // most doubles the distance of the start (or the unit of the piece).
    let start = |outer: Option<&Cut>, end: Option<&BigFloat>, scale: i32| {
        let at = outer.map(|c| &c.at).or(end);
        let unit = if scale == 0 { 0.0 } else { f64::from(scale) };
        let lg = at.map_or(0.0, |x| accuracy::part_lg(x).max(0.0));
        lg.max(unit) + f64::from(quad::MAX_DEPTH) + 1.0
    };
    let [low, high] = scales;
    let starts = [
        lo.is_none()
            .then(|| start(kept.first(), hi_at.as_ref(), low)),
        hi.is_none()
            .then(|| start(kept.last(), lo_at.as_ref(), high)),
    ];
    let unresolved = map.sizes.as_ref().and_then(|s| s.unresolved(starts));
    Some(Guide {
        points: kept.iter().map(|c| as_end(c.id)).collect(),
        scales,
        size: if map.one_signed || map.single {
            best
        } else {
            map.felt.map(|m| m * LOG2_E)
        }
        .filter(|_| map.complete),
        layers: anchors
            .into_iter()
            .chain(
                kept.iter()
                    .filter(|c| c.width.is_finite())
                    .map(|c| (c.id, c.width)),
            )
            .map(|(a, lg)| (as_end(a), lg))
            .collect(),
        // (Gauss–Legendre does not converge at a logarithm: `elliptic_k(x) +
        // (10⁵ + 1)·x^(10⁵)` over `[0, 1]` took it 27 s to be refused.)
        beyond_reach: diverges
            || map.beyond_reach
            || map.cut_short
            || map.dropped.is_finite()
            || map.logarithmic && quad::gauss_legendre_rule(),
        sizes: map.sizes,
        complete: map.complete,
        unresolved,
        endless: map.endless,
    })
}

// ═══════════════════════════════════════════════════════════════════════════
// The check of an `f64` run
// ═══════════════════════════════════════════════════════════════════════════

/// Does every term of `body` (in `var`) fall faster than `1/|x|` towards
/// `+∞` (`upper`) or `−∞`, by its formula: an exponential whose exponent
/// goes to `−∞` (the sign of its leading coefficient), an `erfc` of an
/// argument that goes to `+∞`, or a power below `−1`?  Then `x·f(x)` tends
/// to 0 there.  `false` when a term is not of such a form.
pub(super) fn tail_falls(
    arena: &Arena,
    body: ExprId,
    var: ExprId,
    upper: bool,
    cc: &mut Consts,
) -> bool {
    let mut pa = Arena::with_config(arena.config.clone());
    let mut map: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let body = crate::base::compact::transfer_subtree(arena, &mut pa, body, &mut map);
    let var = crate::base::compact::transfer_subtree(arena, &mut pa, var, &mut map);
    let pa = &mut pa;
    let (lists, all) = split_terms(pa, body, var);
    if !all {
        return false;
    }
    let zero = pa.zero;
    let mut table = Table::default();
    let mut terms = Vec::new();
    for (factors, conditions) in lists {
        let mut roots = Vec::new();
        for f in factors {
            table.compile_tests(pa, f, var, cc);
            roots.push(table.compile(pa, f, var, true, cc));
        }
        let mut tests = Vec::new();
        for (c, wanted) in conditions {
            tests.push((table.test(pa, c, var, cc), wanted));
        }
        terms.push((roots, tests));
    }
    let mut shifted = Side::default();
    for leaf in &table.leaves {
        let Some(s) = shift_leaf(pa, leaf, var, zero, upper, cc) else {
            return false;
        };
        shifted.leaves.push(s);
    }
    let nodes: Vec<usize> = (0..table.ops.len()).collect();
    let mut at = vec![UNREAD; table.ops.len()];
    let end = if upper { f64::MAX } else { f64::MIN };
    table.values(&nodes, &shifted, REACH, end, None, &mut at);
    let orders = table.orders(&nodes, &shifted, true, &at);
    // A condition that is not followed, or read off a function at one point,
    // speaks for no tail; nor does the leading order of a sum whose leading
    // terms cancel (`√(x² + 1) − x`).
    let followed = !table.opaque
        && (0..table.tests.len())
            .flat_map(|c| table.reachable(table.test_nodes(c).into_iter()))
            .all(|i| !matches!(table.ops.get(i), Some(Op::Call(..) | Op::Unread)));
    let cancels = table.ops.iter().any(|op| {
        let Op::Add(cs) = op else { return false };
        let read = |c: &usize| match orders.get(*c) {
            Some(Order::Power { e, logs }) => Some((*e, *logs, at.get(*c)?.s)),
            _ => None,
        };
        cs.iter().filter_map(read).any(|(e, logs, sign)| {
            cs.iter().filter_map(read).any(|(d, more, other)| {
                sign * other < 0.0 && e.total_cmp(&d).is_eq() && logs.total_cmp(&more).is_eq()
            })
        })
    });
    if !followed || cancels {
        return false;
    }
    terms.iter().all(|(factors, tests)| {
        if tests
            .iter()
            .any(|(c, wanted)| table.holds(*c, &at) != *wanted)
        {
            return true;
        }
        let mut falls = false;
        let mut power = 0.0;
        for f in factors {
            match orders.get(*f) {
                Some(Order::Falls) => falls = true,
                Some(Order::Power { e, .. }) => power += e,
                _ => return false,
            }
        }
        falls || power < -1.0 - (-20f64).exp2()
    })
}

/// An end `x` of a range, moved outwards (`up`: upwards) by twice its
/// rounding error `err` when it has one: a layer at the end itself, `√2`,
/// is then seen next to its `f64`.
pub(super) fn widened(x: f64, err: f64, up: bool) -> f64 {
    if !x.is_finite() || err <= 0.0 {
        x
    } else if up {
        (x + 2.0 * err).next_up()
    } else {
        (x - 2.0 * err).next_down()
    }
}

/// Does the integrand hold a `sin`, `cos` or `tan` of a linear argument that
/// is beyond `2²⁰` on the whole range (at an infinite end: at 0), so that
/// its rounding to `f64` moves the value by more than `10⁻¹⁰`?  Up to 0.60.1
/// the integral of `e^{sin(x + 10¹⁷)}` over `[0, 10]` was `9.05420929724`
/// (it is `11.0856781229`).
fn far_wave(arena: &Arena, body: ExprId, var: ExprId, lo: f64, hi: f64, cc: &mut Consts) -> bool {
    let post = walk::post_order_ids(arena, body);
    let waves: Vec<ExprId> = post
        .iter()
        .filter_map(|&id| match arena.node(id) {
            ExprNode::Sin(a) | ExprNode::Cos(a) | ExprNode::Tan(a) => Some(*a),
            _ => None,
        })
        .filter(|&a| walk::contains(arena, a, var))
        .collect();
    if waves.is_empty() {
        return false;
    }
    let mut pa = Arena::with_config(arena.config.clone());
    let mut map: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let var = crate::base::compact::transfer_subtree(arena, &mut pa, var, &mut map);
    waves.into_iter().any(|a| {
        let a = crate::base::compact::transfer_subtree(arena, &mut pa, a, &mut map);
        let mut nearest = f64::INFINITY;
        for e in [lo, hi] {
            let at = f64_to_ratio_exact(if e.is_finite() { e } else { 0.0 });
            let Some(at) = at.map(|q| pa.num_ratio(q)) else {
                continue;
            };
            let v = crate::transforms::subs::subs(&mut pa, a, var, at);
            if let Some(v) = real_constant(&pa, v, CONSTANT_BITS, cc).and_then(|v| f64_of(&v).ok())
            {
                nearest = nearest.min(v.abs());
            }
        }
        nearest.is_finite() && nearest > 1_048_576.0
    })
}

/// Does the integrand hold a power whose exponent is so large (`2²⁰`) that
/// the rounding of its base to `f64` moves the power by more than `10⁻¹⁰`
/// of itself?
fn magnifies(pa: &Arena, body: ExprId, var: ExprId, cc: &mut Consts) -> bool {
    let most = 1_048_576.0;
    walk::post_order_ids(pa, body).into_iter().any(|id| {
        let ExprNode::Pow(b, e) = pa.node(id) else {
            return false;
        };
        walk::contains(pa, *b, var)
            && !walk::contains(pa, *e, var)
            && real_constant(pa, *e, 64, cc)
                .and_then(|e| f64_of(&e).ok())
                .is_none_or(|e| e.is_nan() || e.abs() > most)
    })
}

/// Can an `f64` quadrature of `body` (in `var`) from `lo` to `hi`, whose
/// nodes were `nodes` and whose cuts were `cuts`, its half-lines in the units
/// `2^units`, have seen the integral to within `allowed`?  Not when the integrand's constants leave the range of
/// `f64`, and not when fewer than [`VISITS`] nodes lie within two
/// half-widths of a place where a term keeps more than a sixteenth of
/// `allowed`, or a place is too narrow for `f64` positions.  Only positions
/// are compared, no values: a wide neighbour does not hide a narrow term.
/// Nor when `value`, the run's estimate, is far larger than all the terms
/// together: up to 0.60.1 the density of `FDistribution(2, 10²⁰)` over
/// `[0, ∞)` was `5551.1` (`1 + x/10²⁰` is 1 in `f64`), and that of
/// `Normal(10²⁰, 10⁻²⁰)` `6.5·10²³`.
#[allow(clippy::too_many_arguments)]
pub(super) fn f64_run_trusted(
    arena: &Arena,
    body: ExprId,
    var: ExprId,
    lo: f64,
    hi: f64,
    cuts: &[f64],
    units: [i32; 2],
    nodes: &[f64],
    value: f64,
    allowed: f64,
    cc: &mut Consts,
) -> bool {
    let scale = quad::Integrand::new(arena, body, var).constant_scale(&mut Wp::new(
        super::working_precision(super::F64_DIGITS),
        cc,
    ));
    if scale > F64_CONSTANTS {
        debug!(scale, "evalf: constants beyond the f64 range");
        return false;
    }
    if !concentrates(arena, body, var) {
        return true;
    }
    if far_wave(arena, body, var, lo, hi, cc) {
        debug!("evalf: a wave whose argument loses its fraction in f64");
        return false;
    }
    if magnifies(arena, body, var, cc) {
        debug!("evalf: a power of a sum magnifies its f64 rounding");
        return false;
    }
    let mut pa = Arena::with_config(arena.config.clone());
    let mut map: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let body = crate::base::compact::transfer_subtree(arena, &mut pa, body, &mut map);
    let var = crate::base::compact::transfer_subtree(arena, &mut pa, var, &mut map);
    let mut exact = |x: f64| f64_to_ratio_exact(x).map(|q| pa.num_ratio(q));
    let (low, high) = (exact(lo.min(hi)), exact(lo.max(hi)));
    let also: Vec<ExprId> = cuts.iter().filter_map(|&c| exact(c)).collect();
    let least = (allowed / 16.0).ln();
    // (Layers that matter are those above `least`, itself below the tolerance
    // of any value up to 1; the fall that keeps them for larger ones.)
    let fall = 61.0;
    let Some(map) = mass_map(&mut pa, body, var, low, high, &also, fall, cc) else {
        return true;
    };
    if map.beyond_reach {
        return false;
    }
    if map.opposed {
        let mut f = quad::Integrand::new(&pa, body, var);
        let mut points = vec![lo.min(hi), lo.max(hi)];
        points.extend(cuts);
        if head_persists(&mut f, &points, lo.min(hi), lo.max(hi), allowed, 0.01, cc) {
            debug!("evalf: terms that are not integrable by themselves do not cancel");
            return false;
        }
    }
    // The places the map left out were not checked: in a draft the sum of 30
    // Laplace densities far apart, more than its layers, lost seven of them.
    if map.cut_short {
        debug!("evalf: a mass map cut short vouches for no f64 run");
        return false;
    }
    // A wrong estimate sets no tolerance: the largest layers count whatever
    // it is (to `10⁻¹⁰` of them).
    let best = map.layers.first().map_or(f64::NEG_INFINITY, |l| l.ln_mass);
    let least = least.min(best - 23.0);
    if map.dropped >= least {
        debug!(map.dropped, "evalf: more layers that matter than are kept");
        return false;
    }
    let bounded = map.layers.iter().all(|l| l.half.iter().all(|&h| h < 40.0));
    let all = best + (map.layers.len().max(1) as f64).ln();
    if map.complete && bounded && value.abs().ln() > all + 3.0 {
        debug!(value, all, "evalf: an estimate larger than its terms");
        return false;
    }
    for l in map.layers.iter().filter(|l| l.ln_mass >= least) {
        let a = f64_of(&l.at).unwrap_or(f64::NAN);
        // Far out on a half-line in the unit scale the run may be two, the
        // second kept and its nodes elsewhere: up to a draft the density of
        // `1/10·Weibull(1/100, 1) + 9/10·Weibull(3·10¹⁰, 31/2)` was `0.1`.
        let place = if l.up {
            a + l.peak.exp()
        } else {
            a - l.peak.exp()
        };
        let outer = |c: Option<&f64>, end: f64| match c {
            Some(c) => *c,
            None if end.is_finite() => end,
            None => 0.0,
        };
        let (first, last) = (outer(cuts.first(), hi), outer(cuts.last(), lo));
        let [low, high] = units.map(|k| FAR * f64::from(k).exp2());
        let beyond = (hi == f64::INFINITY && place - last > high)
            || (lo == f64::NEG_INFINITY && first - place > low);
        if beyond {
            debug!(place, "evalf: a layer far out on a half-line of an f64 run");
            return false;
        }
        // The rounding of a step's place, times the term's size there.
        let misplaced = l.ln_mass - l.peak + (a.abs() * f64::EPSILON).ln();
        if l.stepped && misplaced > allowed.ln() {
            debug!(a, peak = l.peak, "evalf: a step too narrow for f64 cuts");
            return false;
        }
        if l.peak < a.abs().ln() - 40.0 * LN_2 {
            debug!(a, peak = l.peak, "evalf: a layer too narrow for f64 nodes");
            return false;
        }
        let [inwards, outwards] = l.half;
        let near = (l.peak - 2.0 * inwards).exp();
        let far = (l.peak + 2.0 * outwards).exp();
        let visits = nodes
            .iter()
            .filter(|&&x| {
                let d = if l.up { x - a } else { a - x };
                d > 0.0 && near <= d && d <= far
            })
            .take(VISITS)
            .count();
        debug!(
            a,
            up = l.up,
            peak = l.peak,
            ln_mass = l.ln_mass,
            near,
            far,
            visits,
            "evalf: f64 nodes at a place where a term has mass"
        );
        if visits < VISITS {
            return false;
        }
    }
    true
}

/// Does the integrand `f` keep more than `allowed` within `2⁻¹¹²` of one of
/// `points` (on the sides inside `[lo, hi]`), by two values there: terms that
/// were to cancel do not?  `f64` nodes stop short of it: in a draft
/// `x⁻²·(tan x − x·(1 + 10⁻²⁰))` over `[0, 1]`, which diverges, was
/// `0.213075905465` with 12 digits, as the same with `sin` was before.
fn head_persists(
    f: &mut quad::Integrand<'_>,
    points: &[f64],
    lo: f64,
    hi: f64,
    allowed: f64,
    slowest: f64,
    cc: &mut Consts,
) -> bool {
    // (At `2⁻¹²⁸` and `2⁻¹¹²`, and for a rest of `10⁻⁸⁰` at `2⁻⁵¹²` and
    // `2⁻⁴⁹⁶`; heads that cancel to the seventh power keep a value there.)
    let steps = [(1024, [-128, -112]), (4096, [-512, -496])];
    let places = points.iter().filter(|p| p.is_finite());
    places
        .flat_map(|&p| steps.map(|s| (p, s)))
        .any(|(p, (bits, steps))| {
            let x = crate::base::bigfloat::from_f64(p, bits);
            [true, false].into_iter().any(|above| {
                if (above && p >= hi) || (!above && p <= lo) {
                    return false;
                }
                let sizes: Vec<(f64, f64)> = steps
                    .into_iter()
                    .filter_map(|k| {
                        let h = quad::scale2(&quad::small(1), k);
                        let at = if above {
                            x.add(&h, bits, RM)
                        } else {
                            x.sub(&h, bits, RM)
                        };
                        let v = f.eval(&at, accuracy::EXACT, &mut Wp::new(bits, cc)).ok()?;
                        let size = accuracy::lg_abs(&v.mid);
                        (!v.err.is_unknown() && size > v.err.joint())
                            .then_some((f64::from(k), size))
                    })
                    .collect();
                // `h·|f(h)|` at the two smallest steps `h`, and by the power of
                // `h` between them the mass closer than the second.
                let [(h, a), (k, b), ..] = sizes.as_slice() else {
                    return false;
                };
                let (near, next) = (h + a, k + b);
                let sigma = (next - near) / (k - h);
                // (A power of `h` this small is `1/h` with something added.)
                near.is_finite()
                    && next.is_finite()
                    && (sigma <= slowest && next > -900.0 || next - sigma.log2() > allowed.log2())
            })
        })
}

/// The cuts of the map for a second `f64` run of `body` (in `var`) from `lo`
/// to `hi`, those of the first included, and `log₂` of the units of its
/// half-infinite pieces; `None` when the map is not complete, or two cuts
/// are one `f64`.
pub(super) fn f64_cuts(
    arena: &Arena,
    body: ExprId,
    var: ExprId,
    lo: f64,
    hi: f64,
    cuts: &[f64],
    cc: &mut Consts,
) -> Option<(Vec<f64>, [i32; 2])> {
    let mut pa = Arena::with_config(arena.config.clone());
    let mut map: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let body = crate::base::compact::transfer_subtree(arena, &mut pa, body, &mut map);
    let var = crate::base::compact::transfer_subtree(arena, &mut pa, var, &mut map);
    let end = |x: f64| f64_to_ratio_exact(x).map(End::Rational);
    let points: Vec<End> = cuts.iter().filter_map(|&c| end(c)).collect();
    let (low, high) = (end(lo), end(hi));
    let g = guide(
        &mut pa,
        body,
        var,
        low.as_ref(),
        high.as_ref(),
        &points,
        super::working_precision(super::F64_DIGITS),
        cc,
    )?;
    if g.beyond_reach || !g.complete {
        return None;
    }
    let mut out: Vec<f64> = Vec::new();
    for p in &g.points {
        let id = p.exact(&mut pa)?;
        let x = f64_of(&real_constant(&pa, id, CONSTANT_BITS, cc)?).ok()?;
        if !x.is_finite() || out.last().is_some_and(|l| *l >= x) || x <= lo || x >= hi {
            return None;
        }
        out.push(x);
    }
    let small = g.scales.iter().all(|k| k.abs() < 900);
    (small && !out.is_empty()).then_some((out, g.scales))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn num(pa: &mut Arena, p: i64, q: i64) -> ExprId {
        pa.rational(p, q)
    }

    /// `w·e^{−(x − m)²/(2s²)}`.
    fn gaussian(pa: &mut Arena, x: ExprId, m: ExprId, s: ExprId) -> ExprId {
        let two = pa.int(2);
        let d = pa.sub(x, m);
        let square = pa.pow(d, two);
        let v = pa.pow(s, two);
        let c = num(pa, -1, 2);
        let r = pa.div(square, v);
        let g = pa.mul(&[c, r]);
        pa.exp(g)
    }

    fn map_of(pa: &mut Arena, f: ExprId, x: ExprId, lo: Option<ExprId>) -> MassMap {
        crate::base::bigfloat::with_consts(192, |cc| mass_map(pa, f, x, lo, None, &[], 61.0, cc))
            .unwrap()
            .unwrap()
    }

    fn places(map: &MassMap) -> Vec<(f64, f64)> {
        map.layers
            .iter()
            .map(|l| (f64_of(&l.at).unwrap(), l.peak))
            .collect()
    }

    /// Both components of two Gaussians 64 apart are located, at their
    /// centres and at the distance `s/√…` where `u − e^{2u}/2` has its
    /// maximum, `u = 0`.
    ///
    /// Oracle: `d/du (u − e^{2u}/2) = 1 − e^{2u}`.
    #[test]
    fn two_gaussians_are_both_located() {
        let mut pa = Arena::new();
        let x = pa.symbol("x");
        let one = pa.int(1);
        let (m, zero) = (pa.int(-64), pa.int(0));
        let a = gaussian(&mut pa, x, m, one);
        let b = gaussian(&mut pa, x, zero, one);
        let f = pa.add(&[a, b]);
        let map = map_of(&mut pa, f, x, None);
        assert!(map.complete && map.one_signed && !map.beyond_reach);
        for c in [-64.0, 0.0] {
            assert!(
                places(&map).iter().any(|&(a, u)| a == c && u.abs() < 0.05),
                "{c}: {:?}",
                places(&map)
            );
        }
    }

    /// A centre and a width that are no rationals (`ln 2`) are read.
    #[test]
    fn a_gaussian_of_width_ln_2_is_located() {
        let mut pa = Arena::new();
        let x = pa.symbol("x");
        let two = pa.int(2);
        let s = pa.ln(two);
        let m = pa.int(-2805);
        let f = gaussian(&mut pa, x, m, s);
        let map = map_of(&mut pa, f, x, None);
        assert!(map.complete);
        let u = 2f64.ln().ln();
        assert!(
            places(&map)
                .iter()
                .any(|&(a, p)| a == -2805.0 && (p - u).abs() < 0.05),
            "{:?}",
            places(&map)
        );
    }

    /// `x^(3/2)·e^{−10²⁰x}` keeps its mass at `5/2·10⁻²⁰`.
    ///
    /// Oracle: `d/du (5u/2 − b·e^u) = 0`.
    #[test]
    fn a_gamma_layer_next_to_zero_is_located() {
        let mut pa = Arena::new();
        let x = pa.symbol("x");
        let b = num(&mut pa, -100_000_000_000_000_000, 1);
        let k = pa.int(1000);
        let bx = pa.mul(&[b, k, x]);
        let e = pa.exp(bx);
        let h = num(&mut pa, 3, 2);
        let p = pa.pow(x, h);
        let f = pa.mul(&[p, e]);
        let zero = pa.int(0);
        let map = map_of(&mut pa, f, x, Some(zero));
        let u = (2.5e-20f64).ln();
        assert!(map.complete);
        assert!(
            places(&map)
                .iter()
                .any(|&(a, p)| a == 0.0 && (p - u).abs() < 0.05),
            "{:?}",
            places(&map)
        );
    }

    /// `x^(−1 + 10⁻⁶)` on `[0, ∞)` next to `e^{−x}` keeps mass beyond every
    /// node; two terms that cancel at 0 are left to the quadrature.
    #[test]
    fn mass_beyond_the_reach_of_the_nodes_is_reported() {
        let mut pa = Arena::new();
        let x = pa.symbol("x");
        let nx = pa.neg(x);
        let decay = pa.exp(nx);
        let zero = pa.int(0);
        let e = num(&mut pa, -999_999, 1_000_000);
        let p = pa.pow(x, e);
        let f = pa.mul(&[p, decay]);
        assert!(map_of(&mut pa, f, x, Some(zero)).beyond_reach);
        let m2 = pa.int(-2);
        let twice = pa.mul(&[m2, x]);
        let faster = pa.exp(twice);
        let d = pa.sub(decay, faster);
        let g = pa.div(d, x);
        assert!(!map_of(&mut pa, g, x, Some(zero)).beyond_reach);
    }
}
