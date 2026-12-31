//! Arbitrary-precision quadrature of a `DefiniteIntegral` node, after
//! mpmath's `quad` (`mpmath/calculus/quadrature.py`, BSD licence:
//! `TanhSinh.calc_nodes`, `TanhSinh.sum_next`, `QuadratureRule.summation`
//! and `transform_nodes`, `GaussLegendre.calc_nodes`; adaptive bisection as
//! in its `quadsubdiv`).
//!
//! # Algorithm
//!
//! The default rule is tanh-sinh (double exponential): `x = tanh(π/2·sinh
//! t)` maps `t ∈ ℝ` onto `(−1, 1)` with weights `w = π/2·cosh t/cosh²(π/2·
//! sinh t)` that decay double exponentially, so an integrand with an
//! algebraic or logarithmic singularity at an endpoint becomes a rapidly
//! decaying function of `t` and the trapezoidal sum with step `h = 2⁻ᵏ`
//! (level `k`) converges about as fast as for an analytic one.  As in mpmath
//! level 1 has `h = ½` and the centre, and each further level adds the odd
//! multiples of `h`, reusing the previous sum.  An interval `[a, b]` is
//! mapped linearly; `[a, ∞)` by `x = a − u + 2u/(s + 1)` and `(−∞, b]` by
//! `x = b + u − 2u/(s + 1)` (mpmath's `transform_nodes`, `u = 1`), with
//! the unit `u = 2^k` of the layer next to `a` or `b` that the integrand's
//! formula shows (`mass`; since 0.61); `(−∞, ∞)` is
//! split at 0 (and at the breakpoints) so that each half must converge on
//! its own — mpmath folds it to `f(x) + f(−x)` on `[0, ∞)`, which gives a
//! finite "principal value" for `∫ x dx`.
//!
//! Unlike mpmath, the distance `δ = 1 − |s|` of a node to the nearer end of
//! `(−1, 1)` is computed directly (`2q/(1 + q)`, `q = e^{−π sinh t}`) rather
//! than as `1 − tanh(…)`, and a node is placed at its distance `Cδ` from its
//! nearer endpoint `e` (`C = (b − a)/2`): the caller supplies the body
//! shifted to each bound and breakpoint, `body(e ± x)`, evaluated at `x =
//! Cδ`, so that an algebraic or logarithmic singularity at `e` is seen
//! exactly however close the node (`(x − 1/3)^(−9/10)` shifted is
//! `x^(−9/10)`).  The walk outwards stops where the terms are negligible,
//! not where `1 − |s|` underflows the working precision: mpmath at 50
//! digits gets 28 digits of `∫₀¹ dx/√(1 − x)` and 6 of `∫₀¹ x^(−9/10) dx`
//! (with an error estimate of `10⁻⁵³` for the first).  Towards an infinite
//! end it does not stop before its nodes reach where the integrand's terms
//! cross over (`Integrand::crossover_reach`): within `2^(2S)`, where
//! `2^(±S)` holds the integrand's constants, for orders of growth at least
//! 1 apart, and near `2^(L/D)` for two terms whose orders differ by `D <
//! 1` and whose sizes at `x = 2` differ by `2^L`.  Up to 0.52 the walk
//! stopped at `x ≈ 10⁸` whatever they were (`∫₁^∞ x⁻²e^{x/10⁷⁰⁰} dx`,
//! which diverges, was `1`), and up to 0.53 at `2^(2S)` (`∫₁^∞
//! x⁻²e^{x^(1/1000)} dx`, which diverges, was `2.7210`); an integrand whose
//! terms cross over beyond the last node (`t = 12`, `x ≈ 2³⁶⁸⁸³⁶`) is
//! refused.
//!
//! A node whose value underflowed the exponent range (a 0 with an underflow
//! bound) is *blind*: it bounds the integrand at that node and says nothing
//! of its size next to it.  A rule none of whose nodes saw a value does not
//! converge (the other rule is tried; a value seen beats none), and a
//! quadrature none of whose pieces did is refused: the mass, if any, lies
//! between the nodes — the moment generating function of a Weibull
//! distribution of shape `31/2` and scale `6·10⁻⁶` has all its mass within
//! `10⁻⁶` of `6·10⁻⁶` and underflows at every node of `[0, 1]` and
//! `[1, ∞)`.  (Up to 0.52 such nodes had no bound at all, `exp` of a
//! ball beyond `2⁹` wide refusing even far below the exponent range.)
//!
//! The integrand is the symbolic body, evaluated at each node by `evalf`'s
//! own node evaluator with its error bounds (the nodes that do not depend on
//! the variable once per precision).  A node is evaluated at the working
//! precision first; when its error, weighted, exceeds its share of the
//! tolerance — a cancellation the shift did not remove, `1 − (1 − x)²` — it
//! is re-evaluated at more bits (with the node held to the precision that
//! keeps its distance to an endpoint without a shifted body), up to a cap.
//!
//! Interior points where the integrand is not smooth are split off first:
//! those of the definite integrator's breakpoint scanner (poles, branch
//! points, kinks of `|·|`, steps, `Piecewise` boundaries), its periodic
//! families enumerated between the exact bounds; the kinks and steps it
//! cannot place (`sign(cos x²)`, `floor(x³ − x)`) are located by sampling
//! their argument and narrowing each crossing between certified signs to
//! `2^−(p + 16)` of the range, and a family of more than 10,000 members, or
//! a crossing that cannot be located, refuses the integral.  A finite piece
//! on which tanh-sinh resolves nothing by level 6 (an oscillation its nodes,
//! crowded at the ends, do not resolve) is tried by Gauss–Legendre of
//! increasing degree, accepted on the same criterion; a piece that converges
//! by neither within its share of the work is bisected, as mpmath's
//! `quadsubdiv` does, and an infinite one loses a finite piece next to its
//! end (`[a, ∞)` at `max(a + 1, 2a)`) — the algebraic map converges slowly on
//! an exponentially decaying integrand, and the tail left is small.  A
//! finite piece over which a `sin`/`cos`/`tan` of a linear argument
//! oscillates more often than any bisection could resolve refuses the
//! integral at once (`Quad::unresolvable`) instead of spending the work
//! budget on it (and the closed form is sought next).  A piece whose mass
//! lies in a layer at one of its ends — the level-1 terms follow a power
//! law that does not decay as far as `2⁻¹²⁴` of the piece from the end (or
//! `2¹²⁴` out) and leave it within one step ([`end_layer`]) — on which
//! tanh-sinh did not converge, and whose layer no level before the last
//! resolves (the last takes more evaluations than the quadrature has), is
//! not bisected and not tried by
//! Gauss–Legendre: neither reaches the layer, and the piece has no bound
//! (since 0.60.1; up to 0.60 it was bisected to the last depth).  The rule
//! only refuses: such a piece has no bound, so the integral is not
//! certified, and a piece it does not apply to is integrated as before
//! (what the rule reads are the terms tanh-sinh sums anyway: no
//! evaluation is added).  A layer that an earlier level resolves is left
//! to the levels and the bisection whatever evaluations are left: the
//! level is an estimate for the piece's own tolerance, and the digits
//! asked are often reached a level earlier (a rule that compared the
//! level's evaluations with those left refused values 0.60 certifies).
//! That the rule as it stands refuses nothing 0.60 certified is
//! measured, not proved, on the test suite, the golden corpus and three
//! corpora of integrals with end layers of every depth (the lane's notes
//! of 0.60.1).
//! A piece integrated
//! after others needs only a share of their tolerance in absolute terms.
//!
//! # What is checked
//!
//! The value is an estimate with a checked error, not a proof.
//!
//! Where each additive term of the integrand keeps its mass is read off the
//! formula first (`mass`), and the range is cut there; a term whose mass
//! reaches beyond every node refuses the integral, and so does a sum
//! smaller than a term it must hold.  Up to 0.60.1 two rules whose nodes
//! all lay elsewhere agreed on what they both missed: the density of
//! `1/2·Normal(−64, 1) + 1/2·Normal(0, 1)` over ℝ was `0.5`.
//!
//! At working precision `p` a piece is accepted at level `k ≥ 4` when
//!
//! * the estimates of levels `k − 1` and `k` differ by at most `τ =
//!   max(2^−(p − 48)·Σ|w f|, 2·R)` (the trapezoidal error of tanh-sinh falls
//!   doubly exponentially in `1/h`: each level about doubles the correct
//!   digits, so the difference bounds the error of level `k − 1` and far
//!   exceeds that of level `k`); Gauss–Legendre likewise, two successive
//!   degrees from 24 points on,
//! * the terms at the two outermost nodes on each side, spaced `½` in `t`,
//!   are below `2^−(p + 24)·Σ|w f|` (the truncated tail), and
//! * `R`, the sum of the weighted error bounds of the integrand values plus
//!   the rounding of the weights and of the sum, is accounted for rigorously.
//!
//! The reported bound is the difference of the last two levels plus the tail
//! and `R`; `evalf` prints only the digits it covers, re-evaluates at a
//! higher precision otherwise, and refuses beyond its limit.  The first
//! criterion is mpmath's (its estimate is the same difference, extrapolated
//! more aggressively); it is a heuristic, not a proof: an integrand with a
//! feature narrower than the node spacing at level 4 that no node sees and
//! that its formula does not show, or
//! an unresolved interior singularity the scanner misses whose effect on two
//! successive levels happens to agree, can pass it (so can a pair of
//! crossings of a kink argument between two of its samples).  Up to 0.49 the
//! kinks the scanner could not place were not split off at all, and the
//! criterion passed across them: `∫₀³ sign(cos x² − 1/7) dx` was `0.5178`
//! (truly `0.5360`).  A piece that does not
//! meet it within the work limit reports the difference it reached — `evalf`
//! prints the digits that covers; a sum with no two digits is refused — and an integral whose terms do not
//! decay (a divergent or oscillatory infinite integral) is refused.
//!
//! # Cost
//!
//! A node is a handful of `BigFloat` operations (computed once per
//! quadrature and shared by all pieces) plus one evaluation of the
//! variable-dependent part of the body; level `k` has about `9·2^(k−1)`
//! nodes, at most [`MAX_EVALS`] evaluations in all per working precision
//! (a deterministic [`Work`] budget: up to 0.48 there was also a 20 s
//! wall-clock limit, so the answer depended on the speed of the machine).
//! A quadrature that ran out of nodes is remembered ([`recall`]): `evalf`'s
//! search at higher precisions gets its answer again at once.  Gauss–Legendre nodes (`O(n²)` operations
//! each set) are cached per thread.

use super::ball::CBall;
use super::wp::{Guard, RM, Wp};
use crate::base::bigfloat;
use astro_float::{BigFloat, Consts};
use num_bigint::BigInt;
use num_rational::Ratio;
use rustc_hash::{FxHashMap, FxHashSet};
use tracing::debug;

use super::accuracy::{self, Bound, ErrExp};
use super::{ErrMap, eval_node_with_error, exponent_range_error, is_condition, root_cause};
use crate::base::arena::Arena;
use crate::base::bigcomplex::{Complex, c_add, c_sub, c_zero};
use crate::base::budget::{BudgetKind, Work};
use crate::base::errors::SymplexError;
use crate::base::node::{ExprId, ExprNode};
use crate::base::numeric::Q;
use crate::base::walk;
use num_traits::{One, Zero};

/// Bits by which the tolerance at working precision `p` is wider than
/// `2⁻ᵖ` (relative to `Σ|w f|`): `evalf`'s first precision carries about 60
/// bits more than the digits need (`3.4d + 64` bits for `3.32d + 4`, and at
/// least 128 bits for at most 64), so `p − 48` leaves 12 to spare.
const TARGET_GUARD: usize = 48;
/// A layer next to an end of a finite piece is out of Gauss–Legendre's
/// sight when it takes less than `2^−this` of the piece: the first node of
/// the 192-point rule lies `2⁻¹⁴` of the piece from the end, that of the
/// 24-point rule, the first accepted, `2⁻⁹`.
const LAYER_WIDTH: f64 = 9.0;
/// Bits added to the working precision for the integrand's values.
const EVAL_GUARD: usize = 16;
/// Bits added to the evaluation precision for the nodes and weights.
const NODE_GUARD: usize = 24;
/// The sum's precision over the evaluation precision.
const SUM_GUARD: usize = 16;
/// The first level whose agreement with the level before is accepted.
const MIN_LEVEL: u32 = 4;
/// The deepest level (`h = 2⁻¹²`).
const MAX_LEVEL: u32 = 12;
/// The level by which a piece that has fewer than 8 correct bits is given up
/// ([`Quad::hopeless`]).
pub(super) const GIVE_UP_LEVEL: u32 = 6;
/// A side of the walk does not stop before `t = 5/2` (`δ ≈ 10⁻⁸`, `x ≈
/// 10⁸` on an infinite range), however small its terms — nor, towards an
/// infinite end, before its nodes reach where the integrand's terms cross
/// over (see [`Integrand::crossover_reach`]).
const T_MIN_HALVES: u64 = 5;
/// Nor does it go beyond `t = 12` (`δ ≈ 10⁻¹¹⁰⁰⁰⁰`): terms that have not
/// decayed by then belong to a divergent integral.
const T_MAX_HALVES: u64 = 24;

/// `log₂` of the distance from the centre of an infinite piece reached by
/// the level-1 node `t = j/2`: `2/δ ≈ e^{π·sinh t}` (`2³⁶⁸⁸³⁶` at `t = 12`).
fn walk_reach(j: u64) -> f64 {
    std::f64::consts::PI * (j as f64 / 2.0).sinh() * std::f64::consts::LOG2_E
}
/// Most integrand evaluations for one integral (all pieces, refinements
/// included): the [`Work`] budget of kind
/// [`BudgetKind::QuadratureEvaluations`].
const MAX_EVALS: u64 = 30_000;
/// Most pieces (breakpoints and bisections).
const MAX_PIECES: usize = 64;
/// Deepest bisection of a piece.
pub(super) const MAX_DEPTH: u32 = 8;
/// Periods of an oscillation beyond which a piece is not resolved: a
/// Gauss–Legendre rule of `n` points needs about `πP/2` of them for `P`
/// periods, and the highest degree has 192.
const MAX_PERIODS_PER_PIECE: f64 = 256.0;
/// The absolute tolerance a piece may stop at is `2^−FLOOR_SHARE` of the
/// tolerance of the pieces done before it (see `Quad::abs_floor`).
const FLOOR_SHARE: f64 = 6.0;
/// Bits two levels of a piece agree in for their difference to be its bound
/// when it stops at the absolute tolerance.
const OWN_DIGITS: f64 = 8.0;
/// A node's weighted error is accepted below `2^−NODE_SHARE` of the
/// tolerance (the tolerance covers 2¹⁴ such nodes four times over).
const NODE_SHARE: f64 = 18.0;
/// The highest Gauss–Legendre degree (`3·2^(m−1)` points: 192).
const MAX_GL_DEGREE: u32 = 7;
/// The first Gauss–Legendre degree whose agreement with the one before is
/// accepted (24 against 12 points).
const MIN_GL_DEGREE: u32 = 4;
/// A Gauss–Legendre node with fewer correct bits than this (half of the
/// lowest working precision) has cancelled ([`Quad::run`]).
const HALF_BITS: f64 = 64.0;
/// Gauss–Legendre node sets kept per thread.
const GL_CACHE: usize = 8;
/// Precisions kept in the integrand's constant cache.
const MAX_PRECISIONS: usize = 24;
/// The first level-1 node (`t = 4`, `2⁻¹²⁴` of the piece from its end, or
/// `2¹²⁴` out) at which a change of the integrand's order is an *end
/// layer* (see [`end_layer`]): bisection, [`MAX_DEPTH`] halvings, moves it 8
/// octaves.
const END_LAYER_MIN_NODE: usize = 8;
/// The local order (relative to `1/x`) up to which the terms before an end
/// layer count as not decaying: a layer `2⁻¹²⁴` of the piece then holds
/// `2⁻³¹` of its mass or more.
const END_LAYER_ORDER: f64 = 0.25;
/// The orders of three steps in a row agree to this (a power law).
const END_LAYER_SPREAD: f64 = 0.15;
/// The rise of the order within one step that ends the power law.
const END_LAYER_RISE: f64 = 0.5;

// ═══════════════════════════════════════════════════════════════════════════
// The integrand
// ═══════════════════════════════════════════════════════════════════════════

/// The integrand `root` as a function of `var`, evaluated at a `BigFloat`
/// node with `evalf`'s error bounds: the nodes that depend on `var` in
/// post-order by [`eval_node_with_error`] at every node, the others once per
/// precision by `evaluate_tree`.
pub(super) struct Integrand<'a> {
    arena: &'a Arena,
    root: ExprId,
    var: ExprId,
    /// The nodes that depend on `var`, in post-order, without `var` itself
    /// and without conditions (`Piecewise` reads their operands).
    dependent: Vec<ExprId>,
    /// The variable-free nodes the dependent ones read.
    frontier: Vec<ExprId>,
    /// The dependent sums and logarithms that have another form where their
    /// parts cancel ([`Uncancelled`]).
    uncancelled: FxHashMap<ExprId, Uncancelled>,
    /// Per precision: the values and bounds of the frontier, and the latest
    /// values of the dependent nodes.
    scratch: FxHashMap<usize, (FxHashMap<ExprId, Complex>, ErrMap)>,
}

impl<'a> Integrand<'a> {
    pub(super) fn new(arena: &'a Arena, root: ExprId, var: ExprId) -> Self {
        let post = walk::post_order_ids(arena, root);
        let mut dep: FxHashSet<ExprId> = FxHashSet::default();
        for &id in &post {
            if id == var || arena.node(id).children().iter().any(|c| dep.contains(c)) {
                dep.insert(id);
            }
        }
        let mut dependent = Vec::new();
        let mut frontier = Vec::new();
        let mut seen: FxHashSet<ExprId> = FxHashSet::default();
        if !dep.contains(&root) {
            frontier.push(root);
        }
        for &id in &post {
            if !dep.contains(&id) {
                continue;
            }
            let node = arena.node(id);
            if id != var && (id == root || !is_condition(node)) {
                dependent.push(id);
            }
            let mut stack: Vec<ExprId> = node.children().to_vec();
            while let Some(c) = stack.pop() {
                if dep.contains(&c) {
                    continue;
                }
                let child = arena.node(c);
                if is_condition(child) {
                    stack.extend(child.children());
                    continue;
                }
                if seen.insert(c) {
                    frontier.push(c);
                }
            }
        }
        let uncancelled = dependent
            .iter()
            .filter_map(|&id| Some((id, Uncancelled::of(arena, id, &dep)?)))
            .collect();
        Integrand {
            arena,
            root,
            var,
            dependent,
            frontier,
            uncancelled,
            scratch: FxHashMap::default(),
        }
    }

    /// The value and error bound of the integrand at `x ± 2^x_err`,
    /// evaluated at `prec` bits.
    pub(super) fn eval(
        &mut self,
        x: &BigFloat,
        x_err: ErrExp,
        w: &mut Wp<'_>,
    ) -> Result<CBall, SymplexError> {
        let prec = w.bits();
        self.eval_frontier(w);
        let Some((cache, errs)) = self.scratch.get_mut(&prec) else {
            return Err(internal("integrand cache"));
        };
        cache.insert(self.var, (x.clone(), BigFloat::new(prec)));
        errs.insert(self.var, Bound::real(x_err));
        let mut failed: FxHashMap<ExprId, SymplexError> = FxHashMap::default();
        for &id in &self.dependent {
            let evaluated = eval_node_with_error(self.arena, id, cache, errs, w).and_then(
                |CBall { mid: v, err: b }| match exponent_range_error(
                    self.arena, id, &v, cache, errs,
                ) {
                    Some(e) => Err(e),
                    None => Ok((v, b)),
                },
            );
            match evaluated {
                Ok((v, b)) => {
                    let other = self
                        .uncancelled
                        .get(&id)
                        .filter(|_| accuracy::contains_zero(&v, b.joint()))
                        .and_then(|form| form.value(cache, errs, prec))
                        .filter(|(_, e)| e.joint() < b.joint());
                    let (v, b) = other.unwrap_or((v, b));
                    cache.insert(id, v);
                    errs.insert(id, b);
                }
                Err(e) => {
                    cache.remove(&id);
                    errs.remove(&id);
                    let e = root_cause(self.arena.node(id), e, &failed);
                    if id == self.root {
                        return Err(e);
                    }
                    failed.insert(id, e);
                }
            }
        }
        let value = cache.get(&self.root).cloned().ok_or_else(|| {
            SymplexError::unevaluable("the integrand has no value at a quadrature node")
        })?;
        let bound = errs.get(&self.root).copied().unwrap_or(Bound::UNKNOWN);
        Ok(CBall::new(value, bound))
    }

    /// The scale of the integrand's constants: the largest `abs(log₂ abs(c))`
    /// over its variable-free parts `c` (evaluated at `w`'s precision; 0
    /// for none, `∞` for one without a finite value).  Where the terms of an
    /// integrand whose constants lie within `2^(±S)` cross over — the roots
    /// of `a·xᵐ = b·xⁿ` — lies within `2^(2S)`, so samples or nodes out to
    /// there see the integrand's features; `e^{x − 10¹⁰⁰⁰ − x²/10³⁰⁰⁰}`
    /// underflows out to `x ≈ 10¹⁰⁰⁰` and peaks at `10³⁰⁰⁰/2`.  For powers
    /// whose exponents differ by less than 1 that is not far enough
    /// (`x^(1/1000)` against `x^(1/999)` crosses at `2⁹⁹⁹⁰⁰⁰`): see
    /// [`Integrand::crossover_reach`].
    pub(super) fn constant_scale(&mut self, w: &mut Wp<'_>) -> f64 {
        self.eval_frontier(w);
        let Some((cache, _)) = self.scratch.get(&w.bits()) else {
            return f64::INFINITY;
        };
        let mut scale = 0.0f64;
        for c in &self.frontier {
            let Some(v) = cache.get(c) else {
                return f64::INFINITY;
            };
            for part in [&v.0, &v.1] {
                if !part.is_zero() {
                    scale = scale.max(accuracy::part_lg(part).abs());
                }
            }
        }
        scale
    }

    /// `log₂` of the distance from 0 within which the terms of the
    /// integrand cross over: `2S` for the [`constant_scale`](Integrand::constant_scale)
    /// `S` (terms `a·x^m`, `b·x^n` with constants within `2^(±S)` and orders
    /// at least 1 apart are equal within `2^(2S)`), or more for terms whose
    /// orders of growth differ by `D < 1` ([`close_reach`](Integrand::close_reach):
    /// `a·x^m = b·x^n` at `log₂|x| = log₂|b/a|/D`, read off the terms' sizes
    /// at `x = 2`).  The terms `2x^(1/1000)` and `x^(1/999)` of
    /// the exponent of `e^{2x^(1/1000) − x^(1/999) − 10⁵}` cross at
    /// `2⁹⁹⁹⁰⁰⁰`, where the integrand, below `e^{−10⁵}` at every point a
    /// sample or a node reaches, peaks at `e^{10²⁹⁷}`; up to 0.53 the scale
    /// of the constants alone (`2S`, 33 bits) was taken as that distance, and
    /// `integrate_numeric` of it over `[0, ∞)` was `0`.  `∞` for constants
    /// without a finite value.
    pub(super) fn crossover_reach(&mut self, w: &mut Wp<'_>) -> f64 {
        let twice = 2.0 * self.constant_scale(w);
        twice.max(self.close_reach(w))
    }

    /// The part of [`crossover_reach`](Integrand::crossover_reach) due to
    /// terms whose orders of growth differ by less than 1: `log₂|x|` of the
    /// farthest crossing at a large `|x|` ([`close_orders`](Integrand::close_orders)),
    /// `−∞` for none.  `a·x^m = b·x^n` (`m > n`) at `log₂|x| = log₂|b/a|/D`,
    /// read off the terms' sizes `t(2)` at `x = 2`: `(log₂|tₙ(2)| −
    /// log₂|tₘ(2)|)/D + 1`, a crossing at a small `|x|` when negative.  A
    /// logarithm `b·ln x` against a small power `a·x^D` meets it `log₂ ln
    /// x/D` farther out, and their rates of growth meet at `x^D = b/(aD)`,
    /// `log₂(1/D)/D` farther out (where `ln(x⁻²e^{5x^(1/100)})` turns from
    /// decreasing to increasing: at `2⁵³²`, although the power is the
    /// larger term from `x = 2` on).  Where a size is not known, `2S/D` in
    /// either direction.
    pub(super) fn close_reach(&mut self, w: &mut Wp<'_>) -> f64 {
        self.close_points(w)
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// `log₂|x|` of the points where terms of close orders of growth meet
    /// or where their rates do, the latter the extrema of a sum `a·x^m −
    /// b·x^n` (`m·a·x^m = n·b·x^n`, `log₂(n/m)/D` before they meet): the
    /// bump of `e^{1.5x^(1/30) − x^(1/29) − 500}`, `e^{1800}` high at
    /// `x ≈ 2⁴⁶⁶`, lies between the far-tail samples `2²⁵⁶` and `2⁵¹²`, where
    /// the integrand is below `e^{−400}`, and up to 0.53 `integrate_numeric`
    /// of it over `[0, ∞)` was `8.9·10⁻²¹⁵`.  See [`close_reach`](Integrand::close_reach).
    pub(super) fn close_points(&mut self, w: &mut Wp<'_>) -> Vec<f64> {
        let pairs = self.close_orders();
        if pairs.is_empty() {
            return Vec::new();
        }
        let twice = 2.0 * self.constant_scale(w);
        // The terms' sizes at `x = 2` (the nodes' values stay in the cache).
        let two = small(2);
        let _ = self.eval(&two, accuracy::EXACT, w);
        let ln2 = std::f64::consts::LN_2;
        let size = |cache: &FxHashMap<ExprId, Complex>, m: &Size| -> Option<f64> {
            let lg = |id: &ExprId| {
                cache
                    .get(id)
                    .map(accuracy::lg_abs)
                    .filter(|l| l.is_finite())
            };
            match m {
                Size::Of(id) => lg(id),
                // `|e·ln|b||` from `log₂|b|`.
                Size::LogOf(b, e) => {
                    let l = (lg(b)? * ln2 * e).abs().log2();
                    l.is_finite().then_some(l)
                }
            }
        };
        let mut points = Vec::new();
        let cache = self.scratch.get(&w.bits()).map(|s| &s.0);
        for p in &pairs {
            let sizes = cache.and_then(|c| Some((size(c, &p.top)?, size(c, &p.other)?)));
            // `log₂|b/a| = log₂|tₙ(2)/tₘ(2)| + D`, and `log₂|b| ≤
            // log₂|b·ln 2| + 0.53` for a logarithm.
            let slack = if p.logarithm { 0.6 } else { 0.0 };
            let lead = sizes.map_or(twice, |(top, other)| other - top + slack);
            if p.logarithm {
                // `a·x^D = b·ln x` at the larger root of `D·L = log₂|b/a| +
                // log₂(L·ln 2)`, `L = log₂ x` (the logarithm may overtake the
                // power first): the iteration from above converges to it.
                let mut l = (lead.max(0.0) + 64.0) / p.gap;
                for _ in 0..30 {
                    l = ((lead + (l.max(2.0) * ln2).log2()) / p.gap).max(1.0);
                }
                points.push(l + 1.0);
                points.push((lead - p.gap.log2()) / p.gap + 1.0);
            } else {
                let r = lead / p.gap + 1.0;
                points.push(r);
                // The rates: `log₂(n/m)/D` earlier, for a lesser order `n > 0`.
                if let Some(ratio) = p.ratio {
                    points.push(r + ratio.log2() / p.gap);
                }
            }
        }
        points.retain(|r| r.is_finite());
        points
    }

    /// The pairs of terms of the integrand that compete at infinity with
    /// orders of growth, as powers of the variable, less than 1 apart (`D =
    /// 1/999000` for `2x^(1/1000) − x^(1/999)`): in a sum the terms of the
    /// leading order against the others, in a product the `exp` factors with
    /// the leading order of exponent against the logarithms of the powers
    /// (`D = 1/1000` for `x⁻²·e^{x^(1/1000)}`, which decays as `x⁻²` out to
    /// `2¹⁴²⁰⁰`) and the other `exp` factors.  Orders are exact rationals:
    /// `x`, a power of a term with an order, a product, a sum, `ln` and the
    /// bounded functions (order 0); a factor `e^u` whose `u` grows has none,
    /// nor has any other function, and a sum or product with a term without
    /// an order is not compared.  At most [`MAX_PAIRS`] pairs (beyond, the
    /// first ones).
    fn close_orders(&self) -> Vec<Close> {
        use num_traits::Signed;
        let one = Q::one();
        let depends: FxHashSet<ExprId> = self.dependent.iter().copied().collect();
        let mut orders: FxHashMap<ExprId, Option<Q>> = FxHashMap::default();
        orders.insert(self.var, Some(Q::one()));
        let mut pairs: Vec<Close> = Vec::new();
        let mut note = |terms: &[(Size, Q, bool)]| {
            let Some(top) = terms.iter().map(|t| &t.1).max().cloned() else {
                return;
            };
            for (lead, _, _) in terms.iter().filter(|t| t.1 == top) {
                for (other, p, logarithm) in terms {
                    let gap = &top - p;
                    if gap.is_positive() && gap < one && pairs.len() < MAX_PAIRS {
                        pairs.push(Close {
                            top: lead.clone(),
                            other: other.clone(),
                            gap: crate::base::numeric::ratio_to_f64(&gap).unwrap_or(1.0),
                            logarithm: *logarithm,
                            ratio: (p.is_positive() && top.is_positive())
                                .then(|| crate::base::numeric::ratio_to_f64(&(p / &top)))
                                .flatten(),
                        });
                    }
                }
            }
        };
        for &id in &self.dependent {
            let order_of = |c: &ExprId| -> Option<Q> {
                match orders.get(c) {
                    Some(o) => o.clone(),
                    None if depends.contains(c) => None,
                    None => Some(Q::zero()),
                }
            };
            let dependent = |c: &ExprId| *c == self.var || depends.contains(c);
            let order = match self.arena.node(id) {
                ExprNode::Add(children) => {
                    // A term of order 0 that depends on `x` may grow as a
                    // logarithm.
                    let terms: Option<Vec<(Size, Q, bool)>> = children
                        .iter()
                        .map(|c| {
                            order_of(c)
                                .map(|q| (Size::Of(*c), q.clone(), dependent(c) && q.is_zero()))
                        })
                        .collect();
                    terms.and_then(|terms| {
                        note(&terms);
                        terms.into_iter().map(|t| t.1).max()
                    })
                }
                ExprNode::Mul(children) => {
                    // The exponents of the `exp` factors against each other
                    // and against the logarithms of the powers.
                    let logs: Option<Vec<(Size, Q, bool)>> = children
                        .iter()
                        .filter(|c| dependent(c))
                        .filter_map(|c| match self.arena.node(*c) {
                            ExprNode::Exp(u) => Some(order_of(u).map(|q| {
                                (
                                    Size::Of(*u),
                                    if q.is_positive() { q } else { Q::zero() },
                                    false,
                                )
                            })),
                            ExprNode::Pow(b, e) => {
                                let e = crate::base::numeric::ratio_to_f64(self.arena.as_num(*e)?)?;
                                Some(order_of(c).map(|_| (Size::LogOf(*b, e), Q::zero(), true)))
                            }
                            _ if *c == self.var => {
                                Some(Some((Size::LogOf(self.var, 1.0), Q::zero(), true)))
                            }
                            // Bounded or unknown factors: not compared.
                            _ => None,
                        })
                        .collect();
                    if let Some(logs) = logs
                        && logs.iter().any(|t| t.1.is_positive())
                    {
                        note(&logs);
                    }
                    children
                        .iter()
                        .map(order_of)
                        .try_fold(Q::zero(), |s, q| q.map(|q| s + q))
                }
                ExprNode::Pow(b, e) => match self.arena.as_num(*e) {
                    Some(e) => order_of(b).map(|q| q * e),
                    None => None,
                },
                ExprNode::Exp(u) => order_of(u).filter(|q| !q.is_positive()).map(|_| Q::zero()),
                ExprNode::Neg(u) | ExprNode::Abs(u) => order_of(u),
                ExprNode::Ln(u) => order_of(u).map(|_| Q::zero()),
                ExprNode::Sin(_)
                | ExprNode::Cos(_)
                | ExprNode::Atan(_)
                | ExprNode::Tanh(_)
                | ExprNode::Erf(_) => Some(Q::zero()),
                _ => None,
            };
            orders.insert(id, order);
        }
        pairs
    }

    /// The highest angular frequency `abs(a)` of a `sin`, `cos` or `tan` of
    /// a linear argument `a·x + b` in the integrand (0 for none): it
    /// oscillates `abs(a)·w/(2π)` times over a piece of width `w`.
    fn frequency(&self) -> f64 {
        let mut top = 0.0f64;
        for &id in &self.dependent {
            if let ExprNode::Sin(a) | ExprNode::Cos(a) | ExprNode::Tan(a) = self.arena.node(id)
                && let Some(c) = linear_coefficient(self.arena, *a, self.var)
            {
                top = top.max(c);
            }
        }
        top
    }

    /// The values of the variable-free parts at `w`'s precision, computed
    /// once ([`Integrand::eval`]).
    fn eval_frontier(&mut self, w: &mut Wp<'_>) {
        let prec = w.bits();
        if self.scratch.contains_key(&prec) {
            return;
        }
        if self.scratch.len() >= MAX_PRECISIONS {
            self.scratch.clear();
        }
        let mut cache: FxHashMap<ExprId, Complex> = FxHashMap::default();
        let mut errs = ErrMap::default();
        for c in &self.frontier {
            if let Ok(CBall { mid: v, err: b }) = super::integral::constant_ball(self.arena, *c, w)
            {
                cache.insert(*c, v);
                errs.insert(*c, b);
            }
        }
        self.scratch.insert(prec, (cache, errs));
    }
}

/// Most pairs of terms [`Integrand::close_orders`] reports.
const MAX_PAIRS: usize = 64;

/// The size of a term at `x = 2` for [`Integrand::crossover_reach`]: a node's
/// value, or `e·ln|b|` of a power `bᵉ` (a factor `e·ln b` of `ln|f|`).
#[derive(Clone, Debug)]
enum Size {
    Of(ExprId),
    LogOf(ExprId, f64),
}

/// Two terms whose orders of growth at infinity are `gap < 1` apart
/// ([`Integrand::close_orders`]); `logarithm` when the lesser one grows as
/// a logarithm; `ratio` the lesser order over the greater when both are
/// positive.
#[derive(Clone, Debug)]
struct Close {
    top: Size,
    other: Size,
    gap: f64,
    logarithm: bool,
    ratio: Option<f64>,
}

/// Another form of a node whose parts cancel where an operand is small: at
/// a far node of `∫ (1 − e^{−e^{−(x − 50)²}}) dx` over ℝ the exponent is
/// `−2^(−10⁶)`, the integrand was `0 ± 2^−p` at `p` bits, and its weight
/// made more of that than of the integral: refused, up to 0.63, for terms
/// that do not decay.
enum Uncancelled {
    /// `Σ q·e^g + Σ rest` with numbers `q`, one of them with `g = 0`, whose
    /// sum is exactly 0: `Σ q·(e^g − 1) + Σ rest`.
    Sum {
        powers: Vec<(Q, ExprId)>,
        rest: Vec<ExprId>,
    },
    /// `ln(1 + Σ rest)`.
    Ln(Vec<ExprId>),
}

impl Uncancelled {
    /// That of `id`; `dep` holds the nodes that depend on the variable.
    fn of(arena: &Arena, id: ExprId, dep: &FxHashSet<ExprId>) -> Option<Uncancelled> {
        let numbers = |cs: &[ExprId]| {
            let mut sum = Q::zero();
            let mut others = Vec::new();
            for &c in cs {
                match arena.as_num(c) {
                    Some(q) => sum += q,
                    None => others.push(c),
                }
            }
            (sum, others)
        };
        match arena.node(id) {
            ExprNode::Ln(c) => match arena.node(*c) {
                ExprNode::Add(cs) => {
                    let (sum, rest) = numbers(cs);
                    sum.is_one().then_some(Uncancelled::Ln(rest))
                }
                _ => None,
            },
            ExprNode::Add(cs) => {
                let (mut sum, others) = numbers(cs);
                let exponent = |c: ExprId| match arena.node(c) {
                    ExprNode::Exp(g) if dep.contains(g) => Some(*g),
                    _ => None,
                };
                let (mut powers, mut rest) = (Vec::new(), Vec::new());
                for c in others {
                    let power = match arena.node(c) {
                        ExprNode::Neg(e) => exponent(*e).map(|g| (-Q::one(), g)),
                        ExprNode::Mul(fs) => match fs.as_slice() {
                            &[a, b] => arena
                                .as_num(a)
                                .and_then(|q| Some((q.clone(), exponent(b)?))),
                            _ => None,
                        },
                        _ => exponent(c).map(|g| (Q::one(), g)),
                    };
                    match power {
                        Some((q, g)) => {
                            sum += &q;
                            powers.push((q, g));
                        }
                        None => rest.push(c),
                    }
                }
                (sum.is_zero() && !powers.is_empty()).then_some(Uncancelled::Sum { powers, rest })
            }
            _ => None,
        }
    }

    /// The value and its bound at `p` bits from the operands' in `cache` and
    /// `errs`; `None` where an operand is not small or not real.
    fn value(
        &self,
        cache: &FxHashMap<ExprId, Complex>,
        errs: &ErrMap,
        p: usize,
    ) -> Option<(Complex, Bound)> {
        let wide = p + SUM_GUARD;
        let read = |id: &ExprId| -> Option<(BigFloat, ErrExp)> {
            let (v, b) = (cache.get(id)?, *errs.get(id)?);
            (accuracy::exactly_real(v, b) && !b.is_unknown()).then(|| (v.0.clone(), b.re))
        };
        // The sum of `parts`, each with its bound.
        let add = |parts: Vec<(BigFloat, ErrExp)>| {
            let mut sum = BigFloat::new(wide);
            let (mut err, mut size) = (accuracy::EXACT, accuracy::EXACT);
            for (v, e) in parts {
                sum = sum.add(&v, wide, RM);
                err = accuracy::lsum(err, e);
                size = accuracy::lsum(size, lg(&v));
            }
            (sum, accuracy::lsum(err, accuracy::shift(size, -(p as f64))))
        };
        let (v, err) = match self {
            Uncancelled::Sum { powers, rest } => {
                let mut parts = Vec::with_capacity(powers.len() + rest.len());
                for (q, g) in powers {
                    let (g, e) = read(g)?;
                    let (m, e) = exp_m1(&g, e, p)?;
                    let q = crate::base::numeric::ratio_to_bigfloat(q, wide, RM);
                    let v = m.mul(&q, wide, RM);
                    let rounding = accuracy::shift(lg(&v), -(p as f64));
                    parts.push((v, accuracy::lsum(accuracy::shift(e, lg(&q)), rounding)));
                }
                for c in rest {
                    parts.push(read(c)?);
                }
                add(parts)
            }
            Uncancelled::Ln(rest) => {
                let (r, e) = add(rest.iter().map(read).collect::<Option<Vec<_>>>()?);
                ln_1p(&r, e, p)?
            }
        };
        Some(((v, BigFloat::new(p)), Bound::real(err)))
    }
}

/// `e^g − 1` for `g` known to `2^e`, by its series, with its bound; `None`
/// unless `abs(g) + 2^e < 1/2` (where the derivative is below 2).
fn exp_m1(g: &BigFloat, e: ErrExp, p: usize) -> Option<(BigFloat, ErrExp)> {
    if accuracy::lsum(lg(g), e) >= -1.0 {
        return None;
    }
    let wide = p + SUM_GUARD;
    let (mut sum, mut term) = (g.clone(), g.clone());
    for n in 2..=p as u64 {
        if term.is_zero() || lg(&term) < lg(g) - wide as f64 {
            break;
        }
        term = term.mul(g, wide, RM).div(&small(n), wide, RM);
        sum = sum.add(&term, wide, RM);
    }
    let rounding = accuracy::shift(lg(g), -(p as f64));
    Some((sum, accuracy::lsum(accuracy::shift(e, 1.0), rounding)))
}

/// `ln(1 + r)` for `r` known to `2^e` as `2·artanh(r/(2 + r))`, by its series,
/// with its bound; `None` unless `abs(r) + 2^e < 1/2`.
fn ln_1p(r: &BigFloat, e: ErrExp, p: usize) -> Option<(BigFloat, ErrExp)> {
    if accuracy::lsum(lg(r), e) >= -1.0 {
        return None;
    }
    let wide = p + SUM_GUARD;
    let z = r.div(&small(2).add(r, wide, RM), wide, RM);
    let square = z.mul(&z, wide, RM);
    let (mut sum, mut power) = (z.clone(), z.clone());
    for n in 1..=p as u64 {
        power = power.mul(&square, wide, RM);
        if power.is_zero() || lg(&power) < lg(&z) - wide as f64 {
            break;
        }
        sum = sum.add(&power.div(&small(2 * n + 1), wide, RM), wide, RM);
    }
    let rounding = accuracy::shift(lg(r), -(p as f64));
    Some((
        scale2(&sum, 1),
        accuracy::lsum(accuracy::shift(e, 1.0), rounding),
    ))
}

/// `ln cosh y = y − ln 2 + ln(1 + e^{−2y})` and `ln sinh y = y − ln 2 + ln(1
/// − e^{−2y})` in `body` over a range with one infinite end, `lo` or `hi`
/// (`None`), on which `y`, linear in `var` with rational coefficients, does
/// not change its sign: where the growing part cancels against the rest, so
/// that the body becomes shorter.  `None` otherwise.  Up to 0.63 `ln(cosh(x/30))
/// − x/30 + ln 2` over `[0, ∞)` was refused: `cosh` has no value at the far
/// nodes, and next to them the three terms are their rounding.
pub(super) fn without_growth(
    pa: &mut Arena,
    body: ExprId,
    var: ExprId,
    lo: Option<&End>,
    hi: Option<&End>,
) -> Option<ExprId> {
    let (end, up) = match (lo, hi) {
        (Some(End::Rational(q)), None) => (q.clone(), true),
        (None, Some(End::Rational(q))) => (q.clone(), false),
        _ => return None,
    };
    let post = walk::post_order_ids(pa, body);
    let mut out = body;
    for &id in &post {
        let ExprNode::Ln(c) = pa.node(id) else {
            continue;
        };
        let (y, even) = match pa.node(*c) {
            ExprNode::Cosh(y) => (*y, true),
            ExprNode::Sinh(y) => (*y, false),
            _ => continue,
        };
        if linear_coefficient(pa, y, var).is_none() {
            continue;
        }
        let (zero, one) = (pa.zero, pa.int(1));
        let at_zero = crate::transforms::subs::subs(pa, y, var, zero);
        let at_one = crate::transforms::subs::subs(pa, y, var, one);
        let (Some(b), Some(s)) = (pa.as_num(at_zero).cloned(), pa.as_num(at_one).cloned()) else {
            continue;
        };
        let slope = s - &b;
        let at_end = &slope * &end + b;
        // `y` grows towards the infinite end and is not negative before.
        let rises = (slope > Q::zero()) == up;
        let negative = if rises {
            at_end < Q::zero()
        } else {
            at_end > Q::zero()
        };
        if slope.is_zero() || negative || !(rises || even) {
            continue;
        }
        let y = if rises { y } else { pa.neg(y) };
        let two = pa.int(2);
        let ln_2 = pa.ln(two);
        let minus_two = pa.int(-2);
        let double = pa.mul(&[minus_two, y]);
        let falling = pa.exp(double);
        let falling = if even { falling } else { pa.neg(falling) };
        let near_one = pa.add(&[one, falling]);
        let small = pa.ln(near_one);
        let minus_ln_2 = pa.neg(ln_2);
        let form = pa.add(&[y, minus_ln_2, small]);
        out = crate::transforms::subs::subs(pa, out, id, form);
    }
    (out != body && walk::post_order_ids(pa, out).len() < post.len()).then_some(out)
}

/// `abs(a)` when `e` is `a·var + b` with a rational `a` and a `b` free of
/// `var` (`var`, `a·var`, or a sum of one such term and constants).
fn linear_coefficient(arena: &Arena, e: ExprId, var: ExprId) -> Option<f64> {
    let term = |t: ExprId| -> Option<f64> {
        if t == var {
            return Some(1.0);
        }
        let ExprNode::Mul(children) = arena.node(t) else {
            return None;
        };
        let mut coefficient = 1.0f64;
        let mut found = false;
        for &c in children.iter() {
            if c == var && !found {
                found = true;
            } else {
                coefficient *= crate::base::numeric::ratio_to_f64(arena.as_num(c)?)?.abs();
            }
        }
        found.then_some(coefficient)
    };
    if let ExprNode::Add(children) = arena.node(e) {
        let mut dependent = children.iter().filter(|&&c| walk::contains(arena, c, var));
        let (Some(&t), None) = (dependent.next(), dependent.next()) else {
            return None;
        };
        return term(t);
    }
    term(e)
}

/// Is `body` (in `var`, both in `arena`, no other free symbol) bounded away
/// from 0 on the closed interval `[lo, hi]` of the real line (`lo ≤ hi`)?
/// The body is evaluated as a quadrature node is, at the midpoint with the
/// half-width (and the midpoint's rounding) as the variable's error, which
/// encloses its values over the whole interval; `true` when the box of
/// that ball excludes 0 (its real or its imaginary part keeps a sign),
/// `false` when no bound shows it (a singularity, a zero or a step in the
/// interval, an interval too wide for the bound).
///
/// The definite integrator's proof that a pole of a rational factor is not
/// integrable rests on it: the other factors stay away from 0 next to the
/// pole, so they cannot cancel it.
pub(crate) fn nonzero_on(
    arena: &Arena,
    body: ExprId,
    var: ExprId,
    lo: &Ratio<BigInt>,
    hi: &Ratio<BigInt>,
) -> bool {
    /// The working precision of the evaluation.
    const PREC: usize = 128;
    if lo > hi {
        return false;
    }
    let Ok(mut cc) = Consts::new() else {
        return false;
    };
    let two = Ratio::from_integer(BigInt::from(2));
    let centre = (lo + hi) / &two;
    let Some(half) = crate::base::numeric::ratio_to_f64(&((hi - lo) / &two)) else {
        return false;
    };
    if !half.is_finite() {
        return false;
    }
    // The midpoint is within `2^(−PREC)` of `centre` relatively
    // (`ratio_to_bigfloat`); the half-width as an `f64` within a few ulps.
    let x = crate::base::numeric::ratio_to_bigfloat(&centre, PREC, RM);
    let rounding = ulp2(&x, PREC);
    let width = if half > 0.0 {
        half.log2() + 1e-9
    } else {
        accuracy::EXACT
    };
    let x_err = accuracy::lsum(width, rounding);
    let mut f = Integrand::new(arena, body, var);
    let Ok(CBall { mid: v, err: b }) = f.eval(&x, x_err, &mut Wp::new(PREC, &mut cc)) else {
        return false;
    };
    if b.is_unknown() || v.0.is_nan() || v.1.is_nan() || v.0.is_inf() || v.1.is_inf() {
        return false;
    }
    // `|part| ≥ 2^(mag − 1)`: clear of its error with a bit to spare.
    let clear = |part: &BigFloat, e: ErrExp| {
        accuracy::part_mag(part).is_some_and(|m| (m - 1) as f64 > e + 1.0)
    };
    clear(&v.0, b.re) || clear(&v.1, b.im)
}

fn internal(what: &str) -> SymplexError {
    SymplexError::computation_failed("evalf", format!("quadrature: missing {what}"))
}

// ═══════════════════════════════════════════════════════════════════════════
// Endpoints and pieces
// ═══════════════════════════════════════════════════════════════════════════

/// A finite endpoint of a piece, available at any precision.
#[derive(Clone, Debug)]
pub(super) enum End {
    /// An exact rational.
    Rational(Ratio<BigInt>),
    /// An exact binary number (a split point chosen by the bisection).
    Float(BigFloat),
    /// A real constant expression, evaluated at the precision a node needs.
    Expr(ExprId),
    /// A value known to a fixed precision (a bound that depends on an
    /// enclosing bound variable), with its error bound.
    Value(BigFloat, ErrExp),
}

impl End {
    /// The end as an exact expression in `pa` (a rational or a constant
    /// expression); `None` for a binary split point or a value known to a
    /// fixed precision.
    pub(super) fn exact(&self, pa: &mut Arena) -> Option<ExprId> {
        match self {
            End::Rational(q) => Some(pa.num_ratio(q.clone())),
            End::Expr(id) => Some(*id),
            End::Float(_) | End::Value(..) => None,
        }
    }

    /// Are `self` and `other` the same number by construction?
    fn same(&self, other: &End) -> bool {
        match (self, other) {
            (End::Rational(a), End::Rational(b)) => a == b,
            (End::Expr(a), End::Expr(b)) => a == b,
            (End::Float(a), End::Float(b)) => a.cmp(b) == Some(0),
            _ => false,
        }
    }
}

/// A piece of the integration range and its map from the tanh-sinh
/// variable `s ∈ (−1, 1)`.
#[derive(Clone, Debug)]
pub(super) enum Piece {
    /// `[a, b]`: `x = (a + b)/2 + C·s`, `C = (b − a)/2`.
    Finite(End, End),
    /// `[a, ∞)`: `x = a − u + 2u/(s + 1)` with the unit `u = 2^k`.
    Upper(End, i32),
    /// `(−∞, b]`: `x = b + u − 2u/(s + 1)`, likewise.
    Lower(End, i32),
}

impl Piece {
    /// `log₂` of the unit of a half-infinite piece (0 for a finite one).  Up
    /// to 0.60.1 it was always 0, and a tail on another scale had its mass
    /// where no node of a low level lies.
    fn scale(&self) -> i32 {
        match self {
            Piece::Finite(..) => 0,
            Piece::Upper(_, k) | Piece::Lower(_, k) => *k,
        }
    }
}

/// Which side of the centre a node lies on: towards the lower or the upper
/// limit of the piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Lo,
    Hi,
}

/// A tanh-sinh abscissa `t > 0`: the distance `δ = 1 − |s|` of its node to
/// the end of `(−1, 1)` and its weight `w`, with a bound on their relative
/// error (`log₂`).
struct TsNode {
    delta: BigFloat,
    w: BigFloat,
    rel: ErrExp,
}

/// A node placed in a piece: `x` (with the error bound of the endpoint it
/// was placed from and its rounding), its full weight `W` (step included)
/// with a bound on its relative error, and the precision at which `x` keeps
/// the working precision relative to its distance to that endpoint.
struct Placed {
    x: BigFloat,
    x_err: ErrExp,
    w: BigFloat,
    w_rel: ErrExp,
    need: usize,
    /// The shifted body to evaluate at `x` (an index into `variants`), or
    /// the body itself.
    which: Option<usize>,
}

/// The weighted value of a node: `W·f(x)`, a bound on its error, whether
/// `f(x)` was exactly real, and whether it was seen: not a 0 that
/// underflowed the exponent range ([`underflowed`]), which says nothing of
/// the integrand's size next to the node.
struct Term {
    value: Complex,
    err: ErrExp,
    real: bool,
    seen: bool,
}

/// The result of one piece.
struct PieceOut {
    value: Complex,
    /// Absolute error bound (`log₂`).
    err: ErrExp,
    /// `log₂ Σ|W f|` (with the values' error bounds).
    l1: ErrExp,
    converged: bool,
    /// The failure was the discretisation's (bisection may help), not the
    /// accuracy of the values.
    discretisation: bool,
    real: bool,
    /// The most bits two successive levels agreed to, relative to
    /// `Σ|W f|`.
    digits: f64,
    /// Some node was seen ([`Term::seen`]).  A piece where none was is
    /// blind: its sum is 0 and its bound that of the underflows, whatever
    /// lies between the nodes (see [`Quad::run`]).
    seen: bool,
    /// An end layer the level-1 walk crossed ([`end_layer`]); `None` for
    /// none (and for Gauss–Legendre).
    end_layer: Option<EndLayer>,
}

/// An end layer of a piece ([`end_layer`]) and what resolving it takes.
#[derive(Clone, Copy, Debug)]
struct EndLayer {
    /// `log₂` of its depth: octaves from the end of the piece, or out
    /// towards an infinite end (a lower bound: the last node before it).
    octaves: f64,
    /// The first level whose step resolves it for the piece's tolerance
    /// (`None` beyond every count).
    level: Option<u32>,
}

impl EndLayer {
    /// No level resolves the layer within the evaluations: it takes the
    /// last ([`MAX_LEVEL`]) or one beyond.  (Measured: a layer that level
    /// 11 resolves, 15,360 evaluations on its piece, takes 27,208 of the
    /// 30,000 — the piece and two halves are given up at level 6 or 7
    /// first — so one that needs level 12 is not reached.)  An earlier
    /// level does not count, whatever evaluations are left: the digits
    /// asked may be reached before the piece's tolerance is.
    fn out_of_reach(&self) -> bool {
        self.level.is_none_or(|k| k >= MAX_LEVEL)
    }
}

/// The end of a power law on one side of a piece, as the level-1 walk saw
/// it ([`end_layer`]): the last node `t = node/2` on the law, the law's
/// order `β`, `log₂` of that node's term, and the depth in nats of the last
/// node known to be on the law (that node's, until the nodes of the next
/// two levels between it and its neighbour are seen: [`LawEnd::see`]).
#[derive(Clone, Copy, Debug)]
struct LawEnd {
    node: usize,
    order: f64,
    size: ErrExp,
    nats: f64,
}

impl LawEnd {
    /// The term of the size `2^size` at `t = j·2⁻ᵏ` (level `k`, whose
    /// weights are `2^−(k − 1)` of level 1's): between the last node on the
    /// law and the next, it moves the law's end out when it lies within a
    /// factor `e` of what the law gives there (the order in excess of the
    /// law's, summed from that node, is below 1).
    fn see(&mut self, j: u64, k: u32, size: ErrExp) {
        let (t0, t) = (self.node as f64 / 2.0, j as f64 * (-f64::from(k)).exp2());
        if !(t > t0 && t < t0 + 0.5 && size.is_finite()) {
            return;
        }
        let depth = |t: f64| std::f64::consts::PI * t.sinh();
        let ln_term = (size + f64::from(k) - 1.0 - self.size) * std::f64::consts::LN_2;
        let law = t.cosh().ln() - t0.cosh().ln() - self.order * (depth(t) - depth(t0));
        if law - ln_term <= 1.0 {
            self.nats = self.nats.max(depth(t));
        }
    }
}

/// Where the level-1 terms `sizes` of one side of a piece (`log₂` of
/// `|W f|` at `t = j/2`, `j = 1, 2, …`) stop following a power law that
/// does not decay ([`LawEnd`]), or `None`.
///
/// At `t` the node lies `e^{−L}` of the piece from its end, `L = π sinh t`
/// (`e^{L}` out towards an infinite one), and an integrand of the order
/// `x^(−1 + β)` there (`x^(−1 − β)` at infinity) has terms `∝ cosh t·e^{−βL}`:
/// between two nodes `β = −Δ(ln|W f| − ln cosh t)/ΔL`.  Tanh-sinh sums such
/// terms well for any `β > 0` — they are smooth in `t` — but a change of
/// `β` at a depth `L*` takes a few units of `L`, that is `1/L*` in `t`
/// (`dL = π cosh t·dt ≈ L·dt`), and the trapezoidal sum of a function
/// analytic in a strip of half-width `d` has the error `e^{−2πd/h}`: with
/// `d = π/(2L*)` (a change like `1/(1 + e^{2L})`) the step that reaches the
/// tolerance `2^−T` is `h = π²/(L*·T·ln 2)`.  (Measured: a layer 332
/// octaves deep is resolved at level 11 at 20 digits, in 4 s and most of
/// the evaluations, one of 664 octaves by no level.)  A bisection moves
/// the change one octave.  So when the order stays at `β ≤`
/// [`END_LAYER_ORDER`] over three steps in a row (the same to
/// [`END_LAYER_SPREAD`]: a power law that does not decay, whose mass lies
/// where it ends) as far as node [`END_LAYER_MIN_NODE`] or beyond, and then
/// rises by [`END_LAYER_RISE`] or more within one step, at a node that
/// carries a part of the sum, the piece's mass lies in a layer that only
/// that step resolves — `∫₀^∞ x^(9/2)(1 + cx)^(−11/2 − ε) e^{−x/8} dx` with
/// `c = 5·10²⁵³` is `1/x` from `x = 2⁻⁸⁴⁴` to 1, and needs `h < 2⁻¹¹`, the
/// last level: 30,720 evaluations on its first piece alone, of 30,000.
fn end_layer(sizes: &[ErrExp], l1: ErrExp) -> Option<LawEnd> {
    let depth = |j: usize| std::f64::consts::PI * (j as f64 / 2.0).sinh();
    // The order between the nodes `j` and `j + 1` (`+∞` when the terms
    // vanish or underflow after a term that has a size).
    let order = |j: usize| -> Option<f64> {
        let (a, b) = (*sizes.get(j.checked_sub(1)?)?, *sizes.get(j)?);
        if !a.is_finite() {
            return None;
        }
        if !b.is_finite() {
            return (b < a).then_some(f64::INFINITY);
        }
        let cosh = ((j + 1) as f64 / 2.0).cosh().ln() - (j as f64 / 2.0).cosh().ln();
        Some(-((b - a) * std::f64::consts::LN_2 - cosh) / (depth(j + 1) - depth(j)))
    };
    (END_LAYER_MIN_NODE..sizes.len()).find_map(|j| {
        let before = [order(j - 3)?, order(j - 2)?, order(j - 1)?];
        let top = before.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let bottom = before.iter().copied().fold(f64::INFINITY, f64::min);
        let law = top <= END_LAYER_ORDER && top - bottom <= END_LAYER_SPREAD;
        let carries = sizes[j - 1] >= l1 - 16.0;
        (law && carries && order(j)? >= before[2] + END_LAYER_RISE).then(|| LawEnd {
            node: j,
            order: before[2],
            size: sizes[j - 1],
            nats: depth(j),
        })
    })
}

/// The result of a quadrature: the sum, its error bound (`log₂`), whether
/// every value was exactly real, whether every piece converged, and whether
/// the pieces that did not were limited by the discretisation (not by the
/// accuracy of the values, which a higher precision improves).
pub(super) struct RunOut {
    pub(super) value: Complex,
    pub(super) err: ErrExp,
    pub(super) real: bool,
    pub(super) converged: bool,
    pub(super) discretisation: bool,
}

/// Is the integrand's value `v ± b` at a node a 0 that underflowed the
/// exponent range (no measurement of its size, unlike an exact 0 or a 0
/// within a rounding error)?
fn underflowed(v: &Complex, b: Bound) -> bool {
    v.0.is_zero() && v.1.is_zero() && accuracy::is_underflow(b.joint())
}

/// `log₂|x|` (−∞ for 0).
fn lg(x: &BigFloat) -> f64 {
    accuracy::part_lg(x)
}

/// The bits a cancellation of `lost` bits takes, at most 10,000 (0 for none
/// or an unknown number).
fn more_bits(lost: f64) -> usize {
    crate::base::cast::f64_to_i64(lost.min(1e4).ceil())
        .and_then(|b| usize::try_from(b).ok())
        .unwrap_or(0)
}

/// Two units in the last place of `x` at `p` bits (`log₂`), exact for 0.
fn ulp2(x: &BigFloat, p: usize) -> ErrExp {
    accuracy::part_mag(x).map_or(accuracy::EXACT, |m| (m - p as i64 + 1) as f64)
}

/// `j·2⁻ᵏ`, exactly.
fn dyadic(j: u64, k: u32) -> BigFloat {
    let mut t = BigFloat::from_u64(j, 64);
    if let Some(e) = t.exponent() {
        t.set_exponent(e - k as i32);
    }
    t
}

/// `x·2^s` for an integer `s`, exactly.
pub(super) fn scale2(x: &BigFloat, s: i32) -> BigFloat {
    let mut y = x.clone();
    if !y.is_zero()
        && let Some(e) = y.exponent()
    {
        y.set_exponent(e + s);
    }
    y
}

pub(super) fn small(n: u64) -> BigFloat {
    BigFloat::from_u64(n, 64)
}

/// Round `p` up to a multiple of 32 bits (fewer distinct precisions for
/// the integrand's constant cache).
fn quantize(p: usize) -> usize {
    p.div_ceil(32) * 32
}

// ═══════════════════════════════════════════════════════════════════════════
// The quadrature
// ═══════════════════════════════════════════════════════════════════════════

/// The state of one integral's quadrature.
pub(super) struct Quad<'a> {
    f: Integrand<'a>,
    /// The body with the variable shifted to an anchor (a bound or a
    /// breakpoint `e`): `body(e + x)` (`true`) or `body(e − x)` (`false`),
    /// for the nodes next to `e`, placed at their distance from it.
    variants: Vec<(End, bool, Integrand<'a>)>,
    /// `evalf`'s working precision for the integral.
    prec: usize,
    /// The integrand's precision.
    pe: usize,
    /// The highest precision a node may be evaluated at.
    p_cap: usize,
    work: Work,
    ends: FxHashMap<(ExprId, usize), (BigFloat, ErrExp)>,
    /// The tanh-sinh abscissae computed so far, by level and index (shared
    /// by both sides and all pieces).
    nodes: FxHashMap<(u32, u64), std::rc::Rc<TsNode>>,
    /// An absolute tolerance every piece may stop at (`log₂`): a share of
    /// the tolerance of the pieces done so far, so that a piece far smaller
    /// than the integral (the tail of a split infinite range) is not held to
    /// its own relative accuracy.
    abs_floor: ErrExp,
    /// The absolute tolerance the size of the largest layer gives
    /// ([`Quad::follow`]), below which `abs_floor` does not fall.
    least_floor: ErrExp,
    /// `log₂` of the size of the largest layer the formula shows, for an
    /// integrand whose terms are of one sign: `∫|f|` is not below it by more
    /// than a factor `e²`.
    size: Option<f64>,
    /// The anchors of the layers with `log₂` of the distance of the nearest
    /// layer.
    layers: Vec<(End, f64)>,
    /// The integrand's size where `evalf` has no value for it.
    sizes: Option<super::mass::Sizes>,
    /// Where the integrand's terms cross over ([`Integrand::crossover_reach`]),
    /// once computed.
    reach: Option<f64>,
    /// The integrand's frequency ([`Integrand::frequency`]), once computed.
    frequency: Option<f64>,
    /// Evaluate a Gauss–Legendre node again at more bits while its error
    /// exceeds its share ([`Quad::run`]).
    refine: bool,
    /// A node with fewer than [`HALF_BITS`] was met.
    vague: bool,
}

impl<'a> Quad<'a> {
    /// A quadrature of `body` in `var` (both in `arena`) for `evalf`'s
    /// working precision `prec`.
    pub(super) fn new(
        arena: &'a Arena,
        body: ExprId,
        var: ExprId,
        variants: Vec<(End, bool, ExprId)>,
        prec: usize,
    ) -> Self {
        let pe = prec + EVAL_GUARD;
        let max = arena.config.max_evalf_precision as usize;
        Quad {
            f: Integrand::new(arena, body, var),
            variants: variants
                .into_iter()
                .map(|(e, plus, b)| (e, plus, Integrand::new(arena, b, var)))
                .collect(),
            prec,
            pe,
            p_cap: (12 * pe + 1024).min(max.max(pe)),
            work: Work::new(BudgetKind::QuadratureEvaluations, MAX_EVALS),
            ends: FxHashMap::default(),
            nodes: FxHashMap::default(),
            abs_floor: accuracy::EXACT,
            least_floor: accuracy::EXACT,
            size: None,
            layers: Vec::new(),
            sizes: None,
            reach: None,
            frequency: None,
            refine: false,
            vague: false,
        }
    }

    /// [`Integrand::crossover_reach`] of the body, computed once.
    fn reach(&mut self, cc: &mut Consts) -> f64 {
        if let Some(s) = self.reach {
            return s;
        }
        let s = self.f.crossover_reach(&mut Wp::new(self.pe, cc));
        self.reach = Some(s);
        s
    }

    /// Take from the mass map of the integrand (`mass::guide`) the size of
    /// its largest layer, where the layers lie, and the integrand's size
    /// where it has no value.
    pub(super) fn follow(
        &mut self,
        size: Option<f64>,
        layers: Vec<(End, f64)>,
        sizes: Option<super::mass::Sizes>,
    ) {
        self.sizes = sizes;
        if let Some(size) = size {
            let bits = (self.prec - TARGET_GUARD.min(self.prec)) as f64;
            self.least_floor = accuracy::shift(size, -bits - FLOOR_SHARE);
            self.abs_floor = self.least_floor;
        }
        self.size = size;
        self.layers = layers;
    }

    /// Does a finite piece from `a` to `b` end at the anchor of a layer that
    /// takes less than `2^−LAYER_WIDTH` of it?  Gauss–Legendre has no node
    /// there and agrees with itself on the rest.
    fn layered(&mut self, a: &End, b: &End, cc: &mut Consts) -> bool {
        let Some(near) = self
            .layers
            .iter()
            .filter(|(e, _)| e.same(a) || e.same(b))
            .map(|(_, lg)| *lg)
            .reduce(f64::min)
        else {
            return false;
        };
        let pw = self.pe + NODE_GUARD;
        let av = self.end_value(a, &mut Wp::new(pw, cc));
        let bv = self.end_value(b, &mut Wp::new(pw, cc));
        let (Ok((av, _)), Ok((bv, _))) = (av, bv) else {
            return true;
        };
        near < lg(&bv.sub(&av, pw, RM)) - LAYER_WIDTH
    }

    /// Half the width of the piece from `a` to `b`, with its error bound: at
    /// more bits where the ends agree in more than 16.  (A piece `10⁻³⁹`
    /// wide next to `1/3` had its width to 38 bits, so every node of it was
    /// evaluated again up to the highest precision, and no digit beyond
    /// the 11th came of it.)
    fn half_width(
        &mut self,
        a: &End,
        b: &End,
        cc: &mut Consts,
    ) -> Result<(BigFloat, ErrExp), SymplexError> {
        let base = self.pe + NODE_GUARD;
        let mut pw = base;
        loop {
            let (av, ae) = self.end_value(a, &mut Wp::new(pw, cc))?;
            let (bv, be) = self.end_value(b, &mut Wp::new(pw, cc))?;
            let c = scale2(&bv.sub(&av, pw, RM), -1);
            let lost = lg(&av).max(lg(&bv)) - lg(&c);
            if lost > 16.0 && pw == base {
                pw += more_bits(lost) + 8;
                continue;
            }
            let err = accuracy::lsum(accuracy::lsum(ae, be), ulp2(&c, pw));
            return Ok((c, err));
        }
    }

    /// A quarter of the evaluations: a first try that has a fallback.
    pub(super) fn lighten(&mut self) {
        self.work = Work::new(BudgetKind::QuadratureEvaluations, MAX_EVALS / 4);
    }

    /// The value of a finite endpoint at `p` bits and its error bound.
    pub(super) fn end_value(
        &mut self,
        e: &End,
        w: &mut Wp<'_>,
    ) -> Result<(BigFloat, ErrExp), SymplexError> {
        let p = w.bits();
        match e {
            End::Rational(q) => {
                let v = crate::base::numeric::ratio_to_bigfloat(q, p, RM);
                let err = accuracy::rational_part(q, &v, p);
                Ok((v, err))
            }
            End::Float(v) => Ok((v.clone(), accuracy::EXACT)),
            End::Value(v, err) => Ok((v.clone(), *err)),
            End::Expr(id) => {
                if let Some(hit) = self.ends.get(&(*id, p)) {
                    return Ok(hit.clone());
                }
                // (Not strict: an end may hold a definite integral, whose
                // own variable has no value.)
                let CBall { mid: v, err: b } =
                    super::integral::constant_ball(self.f.arena, *id, w)?;
                if !accuracy::exact_zero(&v.1, b.im) || b.is_unknown() {
                    return Err(SymplexError::unevaluable(
                        "integration bounds of a definite integral must be real",
                    ));
                }
                let out = (v.0, b.re);
                self.ends.insert((*id, p), out.clone());
                Ok(out)
            }
        }
    }

    /// The shifted body for the nodes next to `end` on its upper side
    /// (`plus`) or its lower side.
    fn variant(&self, end: &End, plus: bool) -> Option<usize> {
        self.variants
            .iter()
            .position(|(e, p, _)| *p == plus && e.same(end))
    }

    /// The tanh-sinh abscissa `t = j·2⁻ᵏ` at `pw` bits, computed once.
    fn ts_node(&mut self, j: u64, k: u32, w: &mut Wp<'_>) -> std::rc::Rc<TsNode> {
        if let Some(n) = self.nodes.get(&(k, j)) {
            return n.clone();
        }
        let n = std::rc::Rc::new(self.compute_ts_node(j, k, w));
        self.nodes.insert((k, j), n.clone());
        n
    }

    /// [`Quad::ts_node`], computed.
    fn compute_ts_node(&self, j: u64, k: u32, wpc: &mut Wp<'_>) -> TsNode {
        let pw = wpc.bits();
        let t = dyadic(j, k);
        let pi = wpc.cc.pi(pw, RM);
        let s = t.sinh(pw, RM, wpc.cc);
        let c = t.cosh(pw, RM, wpc.cc);
        let arg = pi.mul(&s, pw, RM); // π·sinh t = 2u
        let q = arg.neg().exp(pw, RM, wpc.cc); // e^{−2u}
        let opq = small(1).add(&q, pw, RM);
        let delta = scale2(&q, 1).div(&opq, pw, RM); // 2q/(1 + q) = 1 − tanh u
        let w = scale2(&pi.mul(&c, pw, RM).mul(&q, pw, RM), 1).div(&opq.mul(&opq, pw, RM), pw, RM);
        // `exp` of an argument known to a relative 2^−pw loses its magnitude.
        let a = (j as f64 * (-(k as f64)).exp2()).sinh() * std::f64::consts::PI;
        let rel = (1.0 + a).log2() + 4.0 - pw as f64;
        TsNode { delta, w, rel }
    }

    /// Place node `node` (or the centre, `None`) of level `k` in `piece` at
    /// `p` bits.  `half` is `C` of a finite piece.
    #[allow(clippy::too_many_arguments)]
    fn place(
        &mut self,
        piece: &Piece,
        half: &(BigFloat, ErrExp),
        side: Option<Side>,
        node: Option<&TsNode>,
        k: u32,
        wpc: &mut Wp<'_>,
    ) -> Result<Placed, SymplexError> {
        let p = wpc.bits();
        let pw = self.pe + NODE_GUARD;
        let step = -(k as i32);
        let (c, c_err) = half;
        let c_rel = if c.is_zero() {
            accuracy::EXACT
        } else {
            accuracy::shift(*c_err, -lg(c))
        };
        let need_for = |end: &BigFloat, dist: &BigFloat, pe: usize| -> usize {
            match (accuracy::part_mag(end), accuracy::part_mag(dist)) {
                (Some(me), Some(md)) if me > md => pe + (me - md) as usize + 8,
                _ => pe,
            }
        };
        let pe = self.pe;
        let one = small(1);
        let two = small(2);
        let scale = piece.scale();
        let unit = scale2(&one, scale);
        let need_far = |end: &BigFloat, dist: &BigFloat| {
            if scale == 0 {
                p
            } else {
                need_for(end, dist, pe)
            }
        };
        let (Some(node), Some(side)) = (node, side) else {
            // The centre: s = 0, w = π/2.
            let pi_half = scale2(&wpc.cc.pi(pw, RM), -1);
            return Ok(match piece {
                Piece::Finite(a, _) => {
                    let (av, ae) = self.end_value(a, wpc)?;
                    let x = av.add(c, p, RM);
                    Placed {
                        x_err: accuracy::lsum(accuracy::lsum(ae, *c_err), ulp2(&x, p)),
                        x,
                        w: scale2(&c.mul(&pi_half, pw, RM), step),
                        w_rel: accuracy::lsum(c_rel, 2.0 - pw as f64),
                        need: p,
                        which: None,
                    }
                }
                Piece::Upper(a, _) => {
                    let (av, ae) = self.end_value(a, wpc)?;
                    let x = av.add(&unit, p, RM);
                    Placed {
                        x_err: accuracy::lsum(ae, ulp2(&x, p)),
                        x,
                        w: scale2(&pi_half, step + 1 + scale),
                        w_rel: 2.0 - pw as f64,
                        need: need_far(&av, &unit),
                        which: None,
                    }
                }
                Piece::Lower(b, _) => {
                    let (bv, be) = self.end_value(b, wpc)?;
                    let x = bv.sub(&unit, p, RM);
                    Placed {
                        x_err: accuracy::lsum(be, ulp2(&x, p)),
                        x,
                        w: scale2(&pi_half, step + 1 + scale),
                        w_rel: 2.0 - pw as f64,
                        need: need_far(&bv, &unit),
                        which: None,
                    }
                }
            });
        };
        let d = &node.delta;
        let base_rel = node.rel + 3.0;
        Ok(match (piece, side) {
            (Piece::Finite(a, _), Side::Lo) | (Piece::Finite(_, a), Side::Hi) => {
                let dist = c.mul(d, pw, RM);
                if let Some(i) = self.variant(a, side == Side::Lo) {
                    return Ok(Placed {
                        x_err: ulp2(&dist, pw),
                        x: dist,
                        w: scale2(&c.mul(&node.w, pw, RM), step),
                        w_rel: accuracy::lsum(c_rel, base_rel),
                        need: p,
                        which: Some(i),
                    });
                }
                let (av, ae) = self.end_value(a, wpc)?;
                let x = if side == Side::Lo {
                    av.add(&dist, p, RM)
                } else {
                    av.sub(&dist, p, RM)
                };
                Placed {
                    x_err: accuracy::lsum(ae, ulp2(&x, p)),
                    need: need_for(&av, &dist, pe),
                    x,
                    w: scale2(&c.mul(&node.w, pw, RM), step),
                    w_rel: accuracy::lsum(c_rel, base_rel),
                    which: None,
                }
            }
            // The finite end of a half-infinite piece: x = a ± uδ/(2 − δ).
            (Piece::Upper(a, _), Side::Lo) | (Piece::Lower(a, _), Side::Hi) => {
                let tmd = two.sub(d, pw, RM);
                let dist = scale2(&d.div(&tmd, pw, RM), scale);
                let factor = scale2(&one.div(&tmd.mul(&tmd, pw, RM), pw, RM), 1 + scale);
                if let Some(i) = self.variant(a, side == Side::Lo) {
                    return Ok(Placed {
                        x_err: ulp2(&dist, pw),
                        x: dist,
                        w: scale2(&node.w.mul(&factor, pw, RM), step),
                        w_rel: base_rel + 1.0,
                        need: p,
                        which: Some(i),
                    });
                }
                let (av, ae) = self.end_value(a, wpc)?;
                let x = if side == Side::Lo {
                    av.add(&dist, p, RM)
                } else {
                    av.sub(&dist, p, RM)
                };
                Placed {
                    x_err: accuracy::lsum(ae, ulp2(&x, p)),
                    need: need_for(&av, &dist, pe),
                    x,
                    w: scale2(&node.w.mul(&factor, pw, RM), step),
                    w_rel: base_rel + 1.0,
                    which: None,
                }
            }
            // The infinite end: x = a − u + 2u/δ, x = b + u − 2u/δ.
            (Piece::Upper(a, _), Side::Hi) | (Piece::Lower(a, _), Side::Lo) => {
                let far = scale2(&one.div(d, pw, RM), 1 + scale);
                let (av, ae) = self.end_value(a, wpc)?;
                // (Two roundings, each of a number of the size of `a` or `x`.)
                let (near, x) = if side == Side::Hi {
                    let near = av.sub(&unit, p, RM);
                    let x = near.add(&far, p, RM);
                    (near, x)
                } else {
                    let near = av.add(&unit, p, RM);
                    let x = near.sub(&far, p, RM);
                    (near, x)
                };
                let rounding = if scale == 0 {
                    ulp2(&x, p)
                } else {
                    accuracy::lsum(ulp2(&x, p), ulp2(&near, p))
                };
                let factor = scale2(&one.div(&d.mul(d, pw, RM), pw, RM), 1 + scale);
                Placed {
                    x_err: accuracy::lsum(ae, rounding),
                    need: need_far(&av, &far),
                    x,
                    w: scale2(&node.w.mul(&factor, pw, RM), step),
                    w_rel: base_rel + 1.0,
                    which: None,
                }
            }
        })
    }

    /// The weighted value `W·f(x)` of a node, evaluated at the working
    /// precision first and, when its weighted error exceeds the larger of
    /// `budget` and its own size `·2^−(pe − 8)`, again with the node held to
    /// more bits, up to the cap.
    #[allow(clippy::too_many_arguments)]
    fn term(
        &mut self,
        piece: &Piece,
        half: &(BigFloat, ErrExp),
        side: Option<Side>,
        node: Option<&TsNode>,
        k: u32,
        budget: ErrExp,
        cc: &mut Consts,
    ) -> Result<Term, SymplexError> {
        let psum = self.pe + SUM_GUARD;
        let mut p = self.pe;
        // The bound of the node's value when it last underflowed.
        let mut underflow: Option<ErrExp> = None;
        loop {
            self.work.charge(1, "evalf")?;
            crate::base::budget::check(super::pace_units(p) / 32, "evalf")?;
            let placed = self.place(piece, half, side, node, k, &mut Wp::new(p, cc))?;
            let f = match placed.which.and_then(|i| self.variants.get_mut(i)) {
                Some((_, _, g)) => g,
                None => &mut self.f,
            };
            let evaluated = f.eval(&placed.x, placed.x_err, &mut Wp::new(p, cc));
            let next = match evaluated {
                Ok(CBall { mid: fv, err: fb })
                    if !fb.is_unknown()
                        && !(fv.0.is_nan() || fv.0.is_inf() || fv.1.is_nan() || fv.1.is_inf()) =>
                {
                    let value = (fv.0.mul(&placed.w, psum, RM), fv.1.mul(&placed.w, psum, RM));
                    let size = accuracy::lg_abs(&value);
                    let err = accuracy::lsum(
                        accuracy::lsum(
                            accuracy::shift(fb.joint(), lg(&placed.w)),
                            accuracy::shift(placed.w_rel, size),
                        ),
                        accuracy::shift(1.0 - psum as f64, size),
                    );
                    let target = budget.max(size - (self.pe as f64 - 8.0));
                    let real = accuracy::exactly_real(&fv, fb);
                    // A 0 that underflowed the exponent range with the
                    // bound it had at the precision before: more bits do
                    // not change an underflow, and the node is taken as it
                    // is (the value and bound the cap would give).  Up to
                    // 0.60.1 a walk that had seen nothing yet, whose budget
                    // is itself an underflow bound, evaluated every such
                    // node again at each precision up to the cap: eleven
                    // more times, at 960 to 2,752 bits, for each node of
                    // `cos(5·10¹⁵⁴x)·f(x)`, `f` the density of a gamma law of
                    // scale `4·10⁻¹⁵⁶`, over `[0, ∞)`.
                    let seen = !underflowed(&fv, fb);
                    let settled = !seen && underflow == Some(fb.joint());
                    if err <= target || p >= self.p_cap || settled {
                        return Ok(Term {
                            value,
                            err,
                            real,
                            seen,
                        });
                    }
                    underflow = (!seen).then(|| fb.joint());
                    let deficit = (err - target).clamp(0.0, 1e6).ceil() as usize;
                    placed.need.max(p + deficit + 16)
                }
                Ok(_) | Err(_) if p >= self.p_cap => {
                    // No value at the node, and by the logarithms of its terms
                    // the integrand lies below the exponent range there: an
                    // underflow (`e^{−z}/(1 + e^{−z})²` at `z = −10¹⁰`, whose
                    // parts overflow), or its weighted size below the error
                    // the node may have.  At the last precision only: there
                    // the node's place is known as well as it can be.
                    let small = budget - lg(&placed.w) - 1.0;
                    if placed.which.is_none()
                        && let Some(size) =
                            self.sizes.as_ref().and_then(|s| s.below(&placed.x, small))
                    {
                        return Ok(Term {
                            value: c_zero(psum),
                            err: accuracy::shift(size, lg(&placed.w)),
                            real: true,
                            seen: false,
                        });
                    }
                    let why = match evaluated {
                        Err(e) => format!(": {e}"),
                        Ok(_) => String::new(),
                    };
                    return Err(not_converged(&format!(
                        "the integrand has no error bound at a node (x ≈ {}) even at {} bits{why}",
                        super::f64_of(&placed.x)
                            .map_or_else(|_| "?".to_string(), |v| format!("{v:e}")),
                        self.p_cap
                    )));
                }
                _ => placed.need.max(2 * p),
            };
            p = quantize(next).max(p + 32).min(self.p_cap);
        }
    }

    /// Integrate one piece by tanh-sinh, levels 1 to at most [`MAX_LEVEL`].
    fn piece(&mut self, piece: &Piece, cc: &mut Consts) -> Result<PieceOut, QuadError> {
        let psum = self.pe + SUM_GUARD;
        let pw = self.pe + NODE_GUARD;
        let half = match piece {
            Piece::Finite(a, b) => self.half_width(a, b, cc)?,
            _ => (small(1), accuracy::EXACT),
        };
        // Level 1: the centre and the walk outwards on each side.
        let mut sum = c_zero(psum);
        let mut l1 = accuracy::EXACT; // log₂ Σ(|W f| + err)
        let mut rerr = accuracy::EXACT; // log₂ Σ err
        let mut real = true;
        let mut additions = 0usize;
        // What a node may be wrong by whatever the size of the piece: in one
        // far from the mass `1/2 + erf(s·z + m)/2` cancels to `2^−21000`, and
        // held to digits of that every node was evaluated up to the highest
        // precision, with the integrals `s` and `m`.
        let floor = accuracy::shift(self.abs_floor, -NODE_SHARE);
        let centre = self.term(piece, &half, None, None, 1, floor, cc)?;
        real &= centre.real;
        let mut seen = centre.seen;
        l1 = accuracy::lsum(
            l1,
            accuracy::lsum(accuracy::lg_abs(&centre.value), centre.err),
        );
        rerr = accuracy::lsum(rerr, centre.err);
        sum = c_add(&sum, &centre.value, psum, RM);
        additions += 1;
        // The walk outwards on each side: the level-1 terms' sizes, until
        // two in a row are negligible (and not before `t = 3`).
        let mut sizes: [Vec<ErrExp>; 2] = [Vec::new(), Vec::new()];
        // Whether each was negligible: also a term that is all error, within
        // the floor.
        let mut still: [Vec<bool>; 2] = [Vec::new(), Vec::new()];
        for (si, side) in [Side::Lo, Side::Hi].into_iter().enumerate() {
            // Towards an infinite end the walk does not stop before its
            // nodes reach where the integrand's terms cross over
            // ([`Integrand::crossover_reach`]): beyond `x ≈ 10⁸` (`t = 5/2`)
            // a growth set off by a large constant is not seen, and up to
            // 0.52 `∫₁^∞ x⁻²e^{x/10⁷⁰⁰} dx` was `1`; up to 0.53 the walk
            // stopped short of the crossing of close powers, and
            // `∫₁^∞ x⁻²e^{x^(1/1000)} dx`, which diverges, was `2.7210`.  Where
            // no node reaches, nothing is seen.
            let scale = f64::from(piece.scale());
            let reach_needed = match (piece, side) {
                (Piece::Upper(..), Side::Hi) | (Piece::Lower(..), Side::Lo) => self.reach(cc),
                _ => f64::NEG_INFINITY,
            };
            // Nor, towards an end next to which the formula shows a layer,
            // before it is as close as the layer: the terms on the way may
            // all be negligible (`1/y²` down to `y = 10⁻⁴⁰⁰`).
            let close_needed = match (piece, side) {
                (Piece::Finite(e, _), Side::Lo)
                | (Piece::Finite(_, e), Side::Hi)
                | (Piece::Upper(e, _), Side::Lo)
                | (Piece::Lower(e, _), Side::Hi) => self
                    .layers
                    .iter()
                    .filter(|(l, _)| l.same(e))
                    .map(|(_, near)| near - 2.0)
                    .fold(f64::INFINITY, f64::min),
                _ => f64::INFINITY,
            };
            let width = match piece {
                Piece::Finite(..) => lg(&half.0),
                _ => scale - 1.0,
            };
            if reach_needed > walk_reach(T_MAX_HALVES) + scale {
                debug!(
                    reach_needed,
                    "quadrature: the terms cross over beyond the nodes"
                );
                return Err(not_converged(&format!(
                    "the integrand's terms cross over near |x| = 2^{reach_needed:.0}, beyond the \
                     reach of the quadrature's nodes"
                ))
                .into());
            }
            let mut quiet = 0;
            let mut j = 1u64;
            loop {
                if j > T_MAX_HALVES {
                    debug!(
                        ?side,
                        sizes = ?sizes[si],
                        l1,
                        "quadrature: the walk found no negligible terms"
                    );
                    return Err(QuadError::NotDecaying);
                }
                let node = self.ts_node(j, 1, &mut Wp::new(pw, cc));
                let budget = accuracy::shift(l1, -((self.pe as f64) + 8.0)).max(floor);
                let t = self.term(piece, &half, Some(side), Some(node.as_ref()), 1, budget, cc)?;
                real &= t.real;
                seen |= t.seen;
                let size = accuracy::lsum(accuracy::lg_abs(&t.value), t.err);
                l1 = accuracy::lsum(l1, size);
                rerr = accuracy::lsum(rerr, t.err);
                sum = c_add(&sum, &t.value, psum, RM);
                additions += 1;
                sizes[si].push(size);
                let threshold = accuracy::shift(l1, -((self.pe as f64) + 8.0));
                let noise = t.seen && t.err <= floor && accuracy::lg_abs(&t.value) <= t.err;
                still[si].push(noise);
                if size <= threshold || accuracy::is_exact(size) || noise {
                    quiet += 1;
                } else {
                    quiet = 0;
                }
                // `log₂` of the distance of the node from the centre on an
                // infinite piece, `2u/δ`.
                let reach = 1.0 - lg(&node.delta) + scale;
                let close = width + lg(&node.delta) <= close_needed;
                if quiet >= 2
                    && (j >= T_MAX_HALVES || (j >= T_MIN_HALVES && reach >= reach_needed && close))
                {
                    break;
                }
                j += 1;
            }
            debug!(
                ?side,
                j,
                reach_needed,
                l1,
                last = ?sizes[si].last(),
                "quadrature: the walk ended"
            );
        }
        // The finer levels stop at the first level-1 node from which every
        // term was negligible (`cut`, in halves of `t`); the terms from there
        // on, and the omitted tail beyond them (below the last two), bound the
        // truncation.
        let threshold = accuracy::shift(l1, -((self.pe as f64) + 8.0));
        let mut cut = [0u64; 2];
        let mut tail = accuracy::EXACT;
        for (si, s) in sizes.iter().enumerate() {
            let mut first = s.len();
            while first > 0
                && (s[first - 1] <= threshold
                    || accuracy::is_exact(s[first - 1])
                    || still[si][first - 1])
            {
                first -= 1;
            }
            // `s[i]` is the node `j = i + 1`; the finer levels fill in up to
            // the first quiet one.
            cut[si] = (first as u64 + 1).min(s.len() as u64);
            for &v in &s[first.min(s.len())..] {
                tail = accuracy::lsum(tail, v);
            }
        }
        let ends = cut;
        // The end of a power law that does not decay, on either side (`l1`
        // is the level-1 sum's): the next two levels place it.
        let mut laws = [end_layer(&sizes[0], l1), end_layer(&sizes[1], l1)];
        let mut prev = sum.clone();
        let mut d_hist: Vec<ErrExp> = Vec::new();
        let mut out_err = accuracy::UNKNOWN;
        let mut converged = false;
        let mut discretisation = true;
        let mut digits = 0.0f64;
        for k in 2..=MAX_LEVEL {
            let new_nodes: u64 = ends.iter().map(|&e| e << (k - 2)).sum();
            if new_nodes > self.work.left() {
                debug!(
                    k,
                    "quadrature: the next level exceeds the evaluation budget"
                );
                break;
            }
            let budget = accuracy::shift(
                accuracy::shift(l1, -1.0),
                -((self.prec - TARGET_GUARD.min(self.prec)) as f64) - NODE_SHARE,
            )
            .max(accuracy::shift(self.abs_floor, -NODE_SHARE));
            let mut level = c_zero(psum);
            let mut level_l1 = accuracy::EXACT;
            let mut level_err = accuracy::EXACT;
            for (si, side) in [Side::Lo, Side::Hi].into_iter().enumerate() {
                let top = ends[si] << (k - 1);
                let mut j = 1u64;
                while j <= top {
                    let node = self.ts_node(j, k, &mut Wp::new(pw, cc));
                    let t =
                        self.term(piece, &half, Some(side), Some(node.as_ref()), k, budget, cc)?;
                    real &= t.real;
                    seen |= t.seen;
                    let size = accuracy::lsum(accuracy::lg_abs(&t.value), t.err);
                    if k <= 3
                        && let Some(law) = &mut laws[si]
                    {
                        law.see(j, k, size);
                    }
                    level_l1 = accuracy::lsum(level_l1, size);
                    level_err = accuracy::lsum(level_err, t.err);
                    level = c_add(&level, &t.value, psum, RM);
                    additions += 1;
                    j += 2;
                }
            }
            let halved = (scale2(&prev.0, -1), scale2(&prev.1, -1));
            sum = c_add(&halved, &level, psum, RM);
            additions += 1;
            l1 = accuracy::lsum(accuracy::shift(l1, -1.0), level_l1);
            rerr = accuracy::lsum(accuracy::shift(rerr, -1.0), level_err);
            let diff = accuracy::lg_abs(&c_sub(&sum, &prev, psum, RM));
            let rounding = accuracy::shift(l1, (additions as f64).log2() + 1.0 - psum as f64);
            let r = accuracy::lsum(rerr, rounding);
            let e = accuracy::lsum(accuracy::lsum(diff, r), tail);
            out_err = e;
            prev = sum.clone();
            let rel_own = accuracy::shift(l1, -((self.prec - TARGET_GUARD.min(self.prec)) as f64));
            let rel_tol = rel_own.max(self.abs_floor);
            let tol = rel_tol.max(accuracy::shift(r, 1.0));
            debug!(k, diff, tol, r, tail, "quadrature: level done");
            if k >= MIN_LEVEL && diff <= tol && tail <= tol - 2.0 {
                converged = true;
                digits = digits.max(l1 - diff);
                // A piece small enough to be left as it is, without a digit
                // of its own: the levels' difference is no bound, its size
                // is.  (The tail of a law truncated at `4·10⁹⁰`, `2^−97`, was
                // stated to `2^−99`, and the first standardized moment, 0,
                // was sought at five precisions and refused.)
                if diff > rel_own && l1 - diff < OWN_DIGITS {
                    out_err = accuracy::lsum(e, l1 + 3.0);
                }
                break;
            }
            if r > rel_tol && diff <= tol {
                // The values' error, not the discretisation, limits it.
                discretisation = false;
            }
            d_hist.push(diff - l1);
            digits = digits.max(l1 - diff);
            if self.hopeless(k, &d_hist, rel_tol - l1, &ends) {
                break;
            }
        }
        // The deeper end layer, and the level whose step, `π²/(L·T·ln 2)`
        // for the tolerance `2^−T`, resolves it (see [`end_layer`]).
        let end_layer = laws
            .iter()
            .flatten()
            .map(|law| law.nats)
            .reduce(f64::max)
            .map(|nats| {
                let bits = (self.prec - TARGET_GUARD.min(self.prec)) as f64;
                let pi = std::f64::consts::PI;
                let steps = nats * bits * std::f64::consts::LN_2 / (pi * pi);
                let level = match Guard::for_log2(steps.log2()) {
                    Guard::Bits(k) => Some(k),
                    _ => None,
                };
                EndLayer {
                    octaves: nats * std::f64::consts::LOG2_E,
                    level,
                }
            });
        Ok(PieceOut {
            value: sum,
            err: out_err,
            l1,
            converged,
            discretisation,
            real,
            digits,
            seen,
            end_layer,
        })
    }

    /// Is a piece unlikely to converge by the last level or within the
    /// budget?  `rel` holds `log₂` of the level differences relative to
    /// `Σ|W f|`, `target` the relative tolerance (both negative when small).
    /// Tanh-sinh about doubles the correct digits per level; from level 6 on
    /// fewer than 8 correct bits, a difference that falls slower than by a
    /// factor of `2^(1.3·digits)` (algebraic convergence: an unresolved
    /// singularity), or more levels than are left, give the piece up — to a
    /// bisection when it is finite.
    fn hopeless(&self, k: u32, rel: &[ErrExp], target: ErrExp, ends: &[u64; 2]) -> bool {
        let Some(&last) = rel.last() else {
            return false;
        };
        let next_cost: u64 = ends.iter().map(|&e| e << k.saturating_sub(1)).sum();
        if next_cost > self.work.left() {
            return true;
        }
        if k < GIVE_UP_LEVEL {
            return false;
        }
        let digits = -last;
        let needed = -target;
        if digits >= needed {
            return false;
        }
        // Nothing resolved by level 6 (an oscillation the step does not
        // resolve, a feature between the nodes): a bisection may.
        if digits < 8.0 {
            return true;
        }
        let levels = (needed / digits).log2().ceil().max(1.0) as u32;
        if levels > MAX_LEVEL.saturating_sub(k) {
            return true;
        }
        if rel.len() >= 2 {
            let before = -rel[rel.len() - 2];
            if before > 0.0 && digits < 1.3 * before {
                return true;
            }
        }
        false
    }

    /// The positive Gauss–Legendre abscissae of degree `m` (`n = 3·2^(m−1)`
    /// points, `m ≥ 2`) at `pw` bits with their weights, and a bound on their
    /// relative error.
    fn gl_nodes(&self, m: u32, pw: usize) -> GlNodes {
        let hit = GL_NODES.with(|c| {
            c.borrow()
                .iter()
                .find(|e| e.0 == (m, pw))
                .map(|e| e.1.clone())
        });
        if let Some(n) = hit {
            return n;
        }
        let nodes = std::rc::Rc::new(gauss_legendre(m, pw));
        GL_NODES.with(|c| {
            let mut c = c.borrow_mut();
            if c.len() >= GL_CACHE {
                c.remove(0);
            }
            c.push(((m, pw), nodes.clone()));
        });
        nodes
    }

    /// The point `x = centre ± …` of the Gauss–Legendre map of `piece` at `pw`
    /// bits, with its error bound: `x = centre + C·s` on a finite piece, on a
    /// half-infinite one `x = e ∓ u ± 2u/(s + 1)` with the weight factor
    /// `2u/(s + 1)²` (mpmath's `transform_nodes`, `u = 1`), `centre = e ∓ u`.
    fn gl_centre(
        &mut self,
        piece: &Piece,
        pw: usize,
        cc: &mut Consts,
    ) -> Result<(BigFloat, ErrExp), SymplexError> {
        let unit = scale2(&small(1), piece.scale());
        let (centre, end_err) = match piece {
            Piece::Finite(a, b) => {
                let (av, ae) = self.end_value(a, &mut Wp::new(pw, cc))?;
                let (bv, be) = self.end_value(b, &mut Wp::new(pw, cc))?;
                (scale2(&av.add(&bv, pw, RM), -1), accuracy::lsum(ae, be))
            }
            Piece::Upper(a, _) => {
                let (av, ae) = self.end_value(a, &mut Wp::new(pw, cc))?;
                (av.sub(&unit, pw, RM), ae)
            }
            Piece::Lower(b, _) => {
                let (bv, be) = self.end_value(b, &mut Wp::new(pw, cc))?;
                (bv.add(&unit, pw, RM), be)
            }
        };
        let err = accuracy::lsum(end_err, ulp2(&centre, pw));
        Ok((centre, err))
    }

    /// The weighted value of the Gauss–Legendre node `(s, w, rel)` (the
    /// abscissa, its weight and their relative error), evaluated at the
    /// working precision.  In a second run ([`Quad::run`]) it is evaluated
    /// again at more bits as a node of tanh-sinh is ([`Quad::term`]): while
    /// its error exceeds the larger of `budget` and its own size `·2^−(pe −
    /// 8)`, up to the cap.  It ends earlier where more bits do not help: the
    /// rounding of the abscissa is then what the value does not have.
    fn gl_term(
        &mut self,
        piece: &Piece,
        half: &(BigFloat, ErrExp),
        centre: &(BigFloat, ErrExp),
        node: (&BigFloat, &BigFloat, ErrExp),
        budget: ErrExp,
        cc: &mut Consts,
    ) -> Result<Term, SymplexError> {
        let psum = self.pe + SUM_GUARD;
        let pw = self.pe + NODE_GUARD;
        let (s, w, node_rel) = node;
        // The offset from the centre, its error, and the weight.
        let (offset, offset_err, weight) = match piece {
            Piece::Finite(..) => {
                let offset = half.0.mul(s, pw, RM);
                let err = accuracy::lsum(accuracy::shift(node_rel, lg(&offset)), half.1);
                (offset, err, half.0.mul(w, pw, RM))
            }
            Piece::Upper(..) | Piece::Lower(..) => {
                let one = small(1);
                let double = 1 + piece.scale();
                let sp1 = s.add(&one, pw, RM);
                let u = scale2(&one.div(&sp1, pw, RM), double);
                let square = sp1.mul(&sp1, pw, RM);
                let weight = scale2(&w.div(&square, pw, RM), double);
                let err = accuracy::shift(node_rel, lg(&u) - lg(&sp1));
                let up = matches!(piece, Piece::Upper(..));
                (if up { u } else { u.neg() }, err, weight)
            }
        };
        let mut p = self.pe;
        let mut last: Option<(Term, usize)> = None;
        loop {
            if let Err(e) = self.work.charge(1, "evalf") {
                return last.map(|(t, _)| t).ok_or(e);
            }
            let near = if p == self.pe {
                centre.clone()
            } else {
                crate::base::budget::check(super::pace_units(p) / 32, "evalf")?;
                self.gl_centre(piece, p + NODE_GUARD, cc)?
            };
            let x = near.0.add(&offset, p, RM);
            let x_err = accuracy::lsum(accuracy::lsum(near.1, offset_err), ulp2(&x, p));
            let evaluated = self.f.eval(&x, x_err, &mut Wp::new(p, cc));
            let CBall { mid: fv, err: fb } = match (evaluated, last.take()) {
                (Ok(ball), before) => {
                    let v = &ball.mid;
                    if ball.err.is_unknown()
                        || v.0.is_nan()
                        || v.0.is_inf()
                        || v.1.is_nan()
                        || v.1.is_inf()
                    {
                        return before.map(|(t, _)| t).ok_or_else(|| {
                            not_converged("the integrand has no error bound at a node")
                        });
                    }
                    last = before;
                    ball
                }
                (Err(_), Some((t, _))) => return Ok(t),
                (Err(e), None) => return Err(e),
            };
            let value = (fv.0.mul(&weight, psum, RM), fv.1.mul(&weight, psum, RM));
            let size = accuracy::lg_abs(&value);
            let err = accuracy::lsum(
                accuracy::lsum(
                    accuracy::shift(fb.joint(), lg(&weight)),
                    accuracy::shift(node_rel + 2.0, size),
                ),
                accuracy::shift(1.0 - psum as f64, size),
            );
            let seen = !underflowed(&fv, fb);
            let helped = last
                .as_ref()
                .is_none_or(|(t, q)| err <= t.err - ((p - q) / 2) as f64);
            let term = Term {
                value,
                err,
                real: accuracy::exactly_real(&fv, fb),
                seen,
            };
            let target = budget.max(size - (self.pe as f64 - 8.0));
            let fine = err <= target || !seen;
            self.vague |= !fine && size - err < HALF_BITS;
            if fine || !self.refine || p >= self.p_cap || !helped {
                return Ok(term);
            }
            last = Some((term, p));
            p = quantize(p + more_bits(err - target) + 16).min(self.p_cap);
        }
    }

    /// Integrate a finite piece by Gauss–Legendre quadrature of increasing
    /// degree, accepted when two successive degrees agree as tanh-sinh's
    /// levels must (mpmath's `GaussLegendre`): no node clusters at the ends,
    /// so a smooth oscillating integrand needs several times fewer nodes,
    /// while an endpoint singularity does not converge.
    fn gl_piece(&mut self, piece: &Piece, cc: &mut Consts) -> Result<PieceOut, SymplexError> {
        let pe = self.pe;
        let psum = pe + SUM_GUARD;
        let pw = pe + NODE_GUARD;
        let half = match piece {
            Piece::Finite(a, b) => self.half_width(a, b, cc)?,
            _ => (small(1), accuracy::EXACT),
        };
        let centre = self.gl_centre(piece, pw, cc)?;
        let floor = accuracy::shift(self.abs_floor, -NODE_SHARE);
        let rel_tol_bits = (self.prec - TARGET_GUARD.min(self.prec)) as f64;
        let mut prev: Option<Complex> = None;
        let mut out = PieceOut {
            value: c_zero(psum),
            err: accuracy::UNKNOWN,
            l1: accuracy::EXACT,
            converged: false,
            discretisation: true,
            real: true,
            digits: 0.0,
            seen: false,
            end_layer: None,
        };
        let mut rel_hist: Vec<ErrExp> = Vec::new();
        for m in 2..=MAX_GL_DEGREE {
            // The rule's nodes: `n/2` roots of a recurrence of `n` steps, each
            // by some five Newton steps (charged also when they are known).
            let n = 3u64 << m.saturating_sub(1);
            crate::base::budget::check(n * n / 48 * super::pace_units(pw) / 64, "evalf")?;
            let nodes = self.gl_nodes(m, pw);
            let (ref list, node_rel) = *nodes;
            if 2 * list.len() as u64 > self.work.left() {
                break;
            }
            let mut sum = c_zero(psum);
            let mut l1 = accuracy::EXACT;
            let mut rerr = accuracy::EXACT;
            let mut real = true;
            let mut seen = false;
            // What a node may be wrong by: as for tanh-sinh, by the sum so far
            // in the first degree and by the size of the last one from then on.
            let share = prev
                .is_some()
                .then(|| accuracy::shift(out.l1, -1.0 - rel_tol_bits - NODE_SHARE).max(floor));
            for (r, w) in list.iter() {
                for sign in [false, true] {
                    let s = if sign { r.neg() } else { r.clone() };
                    let budget =
                        share.unwrap_or_else(|| accuracy::shift(l1, -(pe as f64 + 8.0)).max(floor));
                    let t = self.gl_term(piece, &half, &centre, (&s, w, node_rel), budget, cc)?;
                    real &= t.real;
                    seen |= t.seen;
                    l1 = accuracy::lsum(l1, accuracy::lsum(accuracy::lg_abs(&t.value), t.err));
                    rerr = accuracy::lsum(rerr, t.err);
                    sum = c_add(&sum, &t.value, psum, RM);
                }
            }
            let rounding =
                accuracy::shift(l1, ((2 * list.len()) as f64).log2() + 1.0 - psum as f64);
            let r = accuracy::lsum(rerr, rounding);
            if let Some(p) = &prev {
                let diff = accuracy::lg_abs(&c_sub(&sum, p, psum, RM));
                let rel_tol = accuracy::shift(l1, -rel_tol_bits).max(self.abs_floor);
                let tol = rel_tol.max(accuracy::shift(r, 1.0));
                debug!(m, diff, tol, r, "quadrature: Gauss–Legendre degree done");
                out.err = accuracy::lsum(diff, r);
                out.converged = m >= MIN_GL_DEGREE && diff <= tol;
                // The values' error, not the discretisation, limits it.
                out.discretisation = r <= rel_tol || diff > tol;
                out.digits = out.digits.max(l1 - diff);
                rel_hist.push(diff - l1);
            }
            out.value = sum.clone();
            out.l1 = l1;
            out.real = real;
            out.seen = seen;
            if out.converged {
                break;
            }
            // Fewer than 2 correct bits at 96 points: give it up.
            if m >= 6 && rel_hist.last().is_some_and(|&v| v > -2.0) {
                break;
            }
            prev = Some(sum);
        }
        Ok(out)
    }

    /// Integrate over `pieces`.  A sum that is 0 within its bound, with
    /// Gauss–Legendre nodes that lost half of their bits, is computed again
    /// with the nodes at more bits, and a value that run finds is taken.
    ///
    /// Up to 0.63 the first stood.  An integrand that cancels below the
    /// working precision was 0 within its bound at every node, every degree
    /// agreed, and a sum 0 within `2⁻⁶⁰` is read as an integral equal to 0:
    /// `∫₀³ 10¹⁰⁰(atan(x + 10¹⁰⁰) − atan 10¹⁰⁰) dx`, `4.5·10⁻¹⁰⁰`, was `0` with
    /// Gauss–Legendre as the caller's rule, and so was by the default rule the
    /// same times `cos 500x`, whose pieces Gauss–Legendre takes.  (Not in every
    /// run: a far tail read as 0 was then held to digits of its own, and
    /// `(1 + erf(x/10))·e^{−x²/16}` over ℝ took a minute for a second.)
    pub(super) fn run(&mut self, pieces: Vec<Piece>, cc: &mut Consts) -> Result<RunOut, QuadError> {
        let again = pieces.clone();
        let out = self.run_once(pieces, cc)?;
        if !self.vague || !accuracy::contains_zero(&out.value, out.err) {
            return Ok(out);
        }
        debug!(
            err = out.err,
            "quadrature: 0 within its bound at unresolved nodes; again at more bits"
        );
        self.refine = true;
        self.work = Work::new(BudgetKind::QuadratureEvaluations, self.work.cap());
        self.abs_floor = self.least_floor;
        let finer = self.run_once(again, cc)?;
        // Still 0: nothing was found, and the first stands with its bound.
        // (A wide one is refused; in a draft `√(x + 10¹⁰⁰⁰) − 10⁵⁰⁰` over
        // `[1/2, 2]`, refused before, was 0.)
        Ok(if accuracy::contains_zero(&finer.value, finer.err) {
            out
        } else {
            finer
        })
    }

    /// Integrate over `pieces`, bisecting a finite piece that does not
    /// converge.
    fn run_once(&mut self, pieces: Vec<Piece>, cc: &mut Consts) -> Result<RunOut, QuadError> {
        let psum = self.pe + SUM_GUARD;
        let mut total = c_zero(psum);
        let mut err = accuracy::EXACT;
        let mut l1 = accuracy::EXACT;
        let mut real = true;
        let mut converged = true;
        let mut discretisation = true;
        let mut seen = false;
        // What the blind pieces may hold at their own ends
        // ([`Quad::blind_end_mass`]).
        let mut blind_end = accuracy::EXACT;
        let mut count = pieces.len();
        // A piece that holds a layer and oscillates beyond resolution: at
        // once, not after the others.
        for piece in &pieces {
            if let Piece::Finite(a, b) = piece
                && self.layers.iter().any(|(e, _)| e.same(a) || e.same(b))
                && let Some(periods) = self.unresolvable(piece, 0, cc)
            {
                debug!(periods, "quadrature: a layer oscillates beyond resolution");
                return Err(QuadError::Unresolvable(periods));
            }
        }
        // Pieces with their bisection depth, and whether to try
        // Gauss–Legendre first (a parent on which tanh-sinh resolved nothing).
        let mut queue: Vec<(Piece, u32, bool)> =
            pieces.into_iter().rev().map(|p| (p, 0, false)).collect();
        let gl_only = gauss_legendre_rule();
        while let Some((piece, depth, gl_first)) = queue.pop() {
            let finite = match &piece {
                Piece::Finite(a, b) => Some((a.clone(), b.clone())),
                _ => None,
            };
            let mut best: Option<PieceOut> = None;
            let mut ts_digits = f64::INFINITY;
            // An end layer on which tanh-sinh did not converge and that no
            // level within the evaluations resolves ([`end_layer`]).
            let mut layer: Option<EndLayer> = None;
            // Next to a narrow layer the formula shows, tanh-sinh alone
            // (see [`Quad::layered`]).  Up to 0.60.1 the density of
            // `1/2·Gamma(5/2, 10⁻²⁰) + 1/2·Normal(0, 1)` was `0.5`:
            // tanh-sinh saw the layer at 0 and did not converge, and
            // Gauss–Legendre, first on the half `[0, 1]`, agreed with itself
            // to 91 bits at degree 4 without it.
            let layered = match &finite {
                Some((a, b)) if !gl_only => self.layered(a, b, cc),
                _ => false,
            };
            let order: &[bool] = if gl_only {
                &[true]
            } else if layered {
                &[false]
            } else if gl_first {
                &[true, false]
            } else {
                &[false, true]
            };
            for &gl in order {
                let out = match (gl, gl_only) {
                    (true, true) => self.gl_piece(&piece, cc)?,
                    (true, false) => match self.gl_piece(&piece, cc) {
                        Ok(out) if finite.is_some() => out,
                        // A node Gauss–Legendre cannot use: tanh-sinh decides.
                        _ => continue,
                    },
                    (false, _) => self.piece(&piece, cc)?,
                };
                if !gl {
                    ts_digits = out.digits;
                    if !out.converged && out.seen {
                        layer = out.end_layer.filter(EndLayer::out_of_reach);
                    }
                }
                // A blind rule (no node had a value) converges on nothing
                // (its underflow bounds also pass for an accuracy limit):
                // the other rule, whose nodes lie elsewhere, may see the
                // integrand, and a value seen beats none.
                let done = (out.converged || !out.discretisation) && out.seen;
                if best.as_ref().is_none_or(|b| {
                    if out.seen == b.seen {
                        out.converged || out.err < b.err
                    } else {
                        out.seen
                    }
                }) {
                    if gl && out.converged {
                        debug!(depth, "quadrature: Gauss–Legendre converged");
                    }
                    best = Some(out);
                }
                // Gauss–Legendre has no node in an end layer: where it
                // agreed with itself it would have left the layer out.
                if done || layer.is_some() {
                    break;
                }
            }
            let Some(mut out) = best else {
                return Err(internal("piece result").into());
            };
            // Gauss–Legendre as the caller's rule, next to a layer it has no
            // node in: bisected towards the layer, and without a bound at
            // the last depth.
            if gl_only
                && let Some((a, b)) = &finite
                && self.layered(a, b, cc)
            {
                out.converged = false;
                out.discretisation = true;
                if depth >= MAX_DEPTH || count >= MAX_PIECES {
                    out.err = accuracy::UNKNOWN;
                }
            }
            // The mass of the piece lies in a layer at an end that no
            // bisection isolates, and the level that resolves it is the
            // last or beyond, more evaluations than the quadrature has:
            // the piece has no bound (the
            // levels agree on what they both miss; a bound of its own size
            // would read as an integral that is 0 to the digits), and it
            // is not bisected.  Up to 0.60 it was, to the last depth: the
            // moment generating function of `FDistribution(11, 2.3·10⁻²⁵³)`
            // at `−1/8`, `1/x` from `2⁻⁸⁴⁴` to 1, took 10,775 evaluations
            // (1.5 s) to be refused.
            if let Some(EndLayer { octaves, level }) = layer {
                debug!(
                    depth,
                    octaves,
                    level = level.unwrap_or(u32::MAX),
                    left = self.work.left(),
                    "quadrature: the mass lies in an end layer that no level within the evaluations resolves"
                );
                out.err = accuracy::UNKNOWN;
                out.converged = false;
            }
            let bisect = !out.converged
                && out.discretisation
                && layer.is_none()
                && depth < MAX_DEPTH
                && count < MAX_PIECES
                && self.work.left() > self.work.cap() / 8;
            if bisect && let Some(periods) = self.unresolvable(&piece, depth, cc) {
                debug!(
                    depth,
                    periods, "quadrature: a piece oscillates beyond resolution"
                );
                return Err(QuadError::Unresolvable(periods));
            }
            if bisect {
                let osc = ts_digits < 8.0;
                count += 1;
                // A finite piece is bisected; an infinite one loses a finite
                // piece next to its end (mpmath's `quadsubdiv`: `[a, ∞)` at
                // `max(a + 1, 2a)`), the tail coming after it.
                match &piece {
                    Piece::Finite(a, b) => {
                        let m = self.midpoint(a, b, cc)?;
                        debug!(depth, "quadrature: bisecting a piece that did not converge");
                        queue.push((Piece::Finite(m.clone(), b.clone()), depth + 1, osc));
                        queue.push((Piece::Finite(a.clone(), m), depth + 1, osc));
                    }
                    Piece::Upper(a, scale) => {
                        let m = self.step_out(a, true, *scale, cc)?;
                        debug!(
                            depth,
                            "quadrature: splitting an infinite piece that did not converge"
                        );
                        let next = scale + i32::from(*scale != 0);
                        queue.push((Piece::Upper(m.clone(), next), depth + 1, false));
                        queue.push((Piece::Finite(a.clone(), m), depth + 1, osc));
                    }
                    Piece::Lower(b, scale) => {
                        let m = self.step_out(b, false, *scale, cc)?;
                        debug!(
                            depth,
                            "quadrature: splitting an infinite piece that did not converge"
                        );
                        let next = scale + i32::from(*scale != 0);
                        queue.push((Piece::Lower(m.clone(), next), depth + 1, false));
                        queue.push((Piece::Finite(m, b.clone()), depth + 1, osc));
                    }
                }
                continue;
            }
            total = c_add(&total, &out.value, psum, RM);
            err = accuracy::lsum(err, out.err);
            l1 = accuracy::lsum(l1, out.l1);
            self.abs_floor = accuracy::shift(
                l1,
                -((self.prec - TARGET_GUARD.min(self.prec)) as f64) - FLOOR_SHARE,
            )
            .max(self.least_floor);
            real &= out.real;
            converged &= out.converged;
            discretisation &= out.converged || out.discretisation;
            seen |= out.seen;
            if !out.seen {
                blind_end = blind_end.max(self.blind_end_mass(&piece, cc));
            }
        }
        if !seen {
            debug!("quadrature: every node underflowed");
            return Err(not_converged(BLIND).into());
        }
        // A sum that did not converge and has no two digits of its own size
        // is no estimate: the difference of its last two levels says nothing
        // of what both missed.  It is refused, not given an unknown bound,
        // so that the closed form is asked next.  Up to 0.60.1 that
        // difference was the bound: over ℝ the density of `Normal(-2805,
        // ln 2)`, of which the nodes saw values near `2^-666967`, was a ball
        // of radius `2^-666967` around 0, read as an integral equal to 0.
        if !converged && err > accuracy::shift(l1, -BLIND_END_REFUSAL) {
            debug!(err, l1, "quadrature: no digit of the sum is resolved");
            return Err(if discretisation {
                no_digit()
            } else {
                not_converged(NO_DIGIT).into()
            });
        }
        // The formula shows a term with more mass than the nodes saw.
        if let Some(size) = self.size
            && l1 < size - 2.0 * std::f64::consts::LOG2_E
        {
            debug!(
                size,
                l1, "quadrature: a layer of the integrand was not seen"
            );
            return Err(not_converged(UNSEEN_LAYER).into());
        }
        // A blind piece counts as 0 next to pieces that were seen (a far
        // tail cut off by a breakpoint or a bisection), but for what it may
        // hold next to an end of its own at which the integrand has a
        // value: the integrand falls from there to below the exponent range
        // in a layer no node reached.  The first-order size of that layer
        // ([`Quad::blind_end_mass`]) is part of the bound, and a size that
        // leaves the sum no two digits is a refusal at once.  Up to 0.60.0
        // it was nothing: the integral of `e^{−x²/2}/(2√(2π)) + f(x)/2` over
        // `(−∞, 1]`, `f` the density of `FDistribution(10⁻²⁷⁰, 1)` (0 for
        // `x ≤ 0`; its formula has a pole at `−10²⁷⁰`, a breakpoint), was
        // certified as `0.170672373034`, the part on `[0, 1]`: the piece
        // `[−10²⁷⁰, 0]`, blind, lost `0.25`.
        if blind_end > accuracy::shift(l1, -BLIND_END_REFUSAL) {
            debug!(
                blind_end,
                l1, "quadrature: a blind piece with a value at its own end"
            );
            return Err(not_converged(BLIND_END).into());
        }
        err = accuracy::lsum(err, blind_end);
        debug!(
            pieces = count,
            evaluations = self.work.spent(),
            nodes = self.nodes.len(),
            "quadrature: done"
        );
        // The additions of the pieces.
        if count > 1 {
            err = accuracy::lsum(
                err,
                accuracy::shift(l1, (count as f64).log2() + 1.0 - psum as f64),
            );
        }
        Ok(RunOut {
            value: total,
            err,
            real,
            converged,
            discretisation,
        })
    }

    /// `log₂` of a bound on what a blind `piece` (no node saw a value) holds
    /// next to its finite ends: the largest [`blind_end_layer`] over them, with
    /// the width of a finite piece and 1 for an infinite one (whose centre
    /// is 1 from its end).  `EXACT` when the integrand has no value at a
    /// step from an end.
    fn blind_end_mass(&mut self, piece: &Piece, cc: &mut Consts) -> ErrExp {
        let pw = self.pe + NODE_GUARD;
        // The finite ends, and whether the piece lies above each.
        let (ends, width): (Vec<(&End, bool)>, f64) = match piece {
            Piece::Finite(a, b) => {
                let av = self.end_value(a, &mut Wp::new(pw, cc));
                let bv = self.end_value(b, &mut Wp::new(pw, cc));
                let (Ok((av, _)), Ok((bv, _))) = (av, bv) else {
                    return accuracy::EXACT;
                };
                (vec![(a, true), (b, false)], lg(&bv.sub(&av, pw, RM)))
            }
            Piece::Upper(a, k) => (vec![(a, true)], f64::from(*k)),
            Piece::Lower(b, k) => (vec![(b, false)], f64::from(*k)),
        };
        let mut mass = accuracy::EXACT;
        for (e, above) in ends {
            let Ok((x, x_err)) = self.end_value(e, &mut Wp::new(pw, cc)) else {
                continue;
            };
            let sizes = end_sizes(&mut self.f, &x, x_err, above, pw, cc);
            let layer = blind_end_layer(&sizes, width);
            mass = mass.max(layer);
        }
        mass
    }

    /// The number of times the integrand oscillates over `piece`, when no
    /// bisection from `depth` on could resolve it: more than
    /// [`MAX_PERIODS_PER_PIECE`] over each of the pieces of [`MAX_DEPTH`],
    /// or more than [`MAX_PIECES`] such pieces hold ([`Integrand::frequency`];
    /// `None` for an infinite piece or no oscillation known).  Up to 0.52
    /// such a piece was bisected until the evaluations ran out: `eval_f64` of
    /// the characteristic function of a Weibull distribution of shape `1/200`
    /// at `t = −5·10⁷` spent 11 s on `∫₀^∞ cos(5·10⁷x)·f(x) dx`.
    fn unresolvable(&mut self, piece: &Piece, depth: u32, cc: &mut Consts) -> Option<f64> {
        let Piece::Finite(a, b) = piece else {
            return None;
        };
        let frequency = *self.frequency.get_or_insert_with(|| self.f.frequency());
        if frequency <= 0.0 {
            return None;
        }
        let p = 64;
        let (av, _) = self.end_value(a, &mut Wp::new(p, cc)).ok()?;
        let (bv, _) = self.end_value(b, &mut Wp::new(p, cc)).ok()?;
        let width = super::f64_of(&bv.sub(&av, p, RM)).ok()?.abs();
        let periods = frequency * width / std::f64::consts::TAU;
        let finest = periods / f64::from(MAX_DEPTH.saturating_sub(depth)).exp2();
        let most = MAX_PERIODS_PER_PIECE * MAX_PIECES as f64;
        (finest > MAX_PERIODS_PER_PIECE || periods > most).then_some(periods)
    }

    /// The split point of an infinite piece from its finite end `e`:
    /// `max(e + 1, 2e)` upwards, `min(e − 1, 2e)` downwards, exact for a
    /// rational end; `e ± 2^scale` for a piece with a unit of its own.
    fn step_out(
        &mut self,
        e: &End,
        up: bool,
        scale: i32,
        cc: &mut Consts,
    ) -> Result<End, SymplexError> {
        use num_traits::Signed;
        if scale != 0 {
            let bits = scale.unsigned_abs() as usize;
            let power = BigInt::one() << bits;
            let step = if scale > 0 {
                Ratio::from_integer(power)
            } else {
                Ratio::new(BigInt::one(), power)
            };
            if let End::Rational(q) = e {
                return Ok(End::Rational(if up { q + step } else { q - step }));
            }
            let p = self.pe + NODE_GUARD;
            let (v, _) = self.end_value(e, &mut Wp::new(p, cc))?;
            let p = p + more_bits(lg(&v) - f64::from(scale));
            let (v, _) = self.end_value(e, &mut Wp::new(p, cc))?;
            let step = scale2(&small(1), scale);
            return Ok(End::Float(if up {
                v.add(&step, p, RM)
            } else {
                v.sub(&step, p, RM)
            }));
        }
        if let End::Rational(q) = e {
            let one = Ratio::from_integer(BigInt::from(1));
            let step = if q.abs() > one { q.abs() } else { one };
            return Ok(End::Rational(if up { q + step } else { q - step }));
        }
        let p = self.pe + NODE_GUARD;
        let (v, _) = self.end_value(e, &mut Wp::new(p, cc))?;
        let one = small(1);
        let step = if v.abs().cmp(&one).is_some_and(|c| c > 0) {
            v.abs()
        } else {
            one
        };
        Ok(End::Float(if up {
            v.add(&step, p, RM)
        } else {
            v.sub(&step, p, RM)
        }))
    }

    /// A split point of `[a, b]`: the exact midpoint of rationals, otherwise
    /// a binary number near it.
    fn midpoint(&mut self, a: &End, b: &End, cc: &mut Consts) -> Result<End, SymplexError> {
        if let (End::Rational(x), End::Rational(y)) = (a, b) {
            return Ok(End::Rational((x + y) / BigInt::from(2)));
        }
        let p = self.pe + NODE_GUARD;
        let (av, _) = self.end_value(a, &mut Wp::new(p, cc))?;
        let (bv, _) = self.end_value(b, &mut Wp::new(p, cc))?;
        // (Ends that agree in many bits: more bits, or the midpoint is one
        // of them.)
        let lost = lg(&av).max(lg(&bv)) - lg(&bv.sub(&av, p, RM));
        let p = if lost > 16.0 { p + more_bits(lost) } else { p };
        let (av, _) = self.end_value(a, &mut Wp::new(p, cc))?;
        let (bv, _) = self.end_value(b, &mut Wp::new(p, cc))?;
        Ok(End::Float(scale2(&av.add(&bv, p, RM), -1)))
    }
}

/// Why a quadrature none of whose nodes had a value is refused.
/// `log₂` of a bound on what a piece none of whose nodes saw a value holds
/// next to one of its ends, from the `sizes` that [`end_sizes`] read there,
/// for an integrand that falls from the end into the piece with a concave
/// logarithm (a density's tail beyond its mode).  With `f₁` its value at the
/// smallest step `h₁` that has one, and `δ` the fall of `ln|f|` from `h₁` to
/// the smallest step `h` over which a fall is resolved, the slope of `ln|f|`
/// is at most `ρ = δ/(h − h₁)` in size before `h₁` and at least that beyond
/// `h`, so the piece holds at most
///
/// `|f₁|·(h₁·(e^y − 1)/y + h + h·e^{−δ}/δ)`, `y = ρ·h₁`
///
/// (before `h₁`, between `h₁` and `h`, beyond `h`).  The bound is
///
/// * `2·|f₁|·h/δ` when `δ ≤ ln 2` (then `y ≤ 2⁻¹⁶·ln 2` and the sum is below
///   `1.2·|f₁|·h/δ`);
/// * twice the larger of `|f₁|·h` and `|f₁|·h₁·(e^y − 1)/y` when `δ > ln 2`:
///   `∞` when the integrand underflows at `h` (a layer narrower than the
///   smallest step is not measured by it);
/// * `|f|·2^width` when no step resolves a fall, with `|f|` the largest
///   value read;
/// * `∞` when the integrand is larger at a step than at `h₁` by more than a
///   bit: it rises into the piece (a density that is 0 at the end), and
///   nothing bounds it between the steps.
///
/// `EXACT` when the integrand has no value at a step (an exact 0 or an
/// underflow at each: nothing next to the end).
pub(super) fn blind_end_layer(sizes: &[(f64, f64)], width: f64) -> ErrExp {
    let largest = sizes
        .iter()
        .map(|&(_, size)| size)
        .filter(|size| size.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    // The value next to the end, and the larger steps.
    let Some(at) = sizes.iter().position(|&(_, size)| size.is_finite()) else {
        return accuracy::EXACT;
    };
    let Some(&(first, size)) = sizes.get(at) else {
        return accuracy::EXACT;
    };
    if largest > size + 1.0 {
        return f64::INFINITY;
    }
    // What a difference of two `log₂` sizes resolves.
    let noise = (-40f64).exp2() * size.abs().max(1.0);
    for &(step, there) in sizes.iter().skip(at + 1) {
        // `ln|f|` falls by `fall·ln 2` from the first step to `2^step` (all
        // of it where the integrand underflows).
        let fall = size - there;
        if fall.is_nan() || fall < -noise {
            break;
        }
        if fall < 16.0 * noise {
            continue;
        }
        if fall <= 1.0 {
            return size + step + 1.0 - (fall * std::f64::consts::LN_2).log2();
        }
        let y = fall * std::f64::consts::LN_2 * (first - step).exp2();
        let before = if y.is_finite() {
            // `(e^y − 1)/y`, 1 at `y = 0`.
            let ratio = y.exp_m1() / y;
            size + first + if ratio.is_nan() { 0.0 } else { ratio.log2() }
        } else {
            f64::INFINITY
        };
        return (size + step).max(before) + 1.0;
    }
    largest + width
}

/// `log₂|f|` of the integrand `f` next to the end `x ± 2^x_err` of a piece
/// lying above it (`above`) or below: at the steps `s·2^(−16j)` into the
/// piece, `j = 8, …, 1` (inwards first), with `s = 1` for an end at 0 or of
/// at least unit size and the power of two below a smaller end otherwise (a
/// cut next to a narrow peak close to 0), as `(log₂` of the step,
/// `log₂|f|)`; `−∞` for a value that underflowed the exponent range or is an
/// exact 0.  Not at the end itself: there the integrand may have no value
/// (a singular end) or that of the piece on the other side (the boundary of
/// a `Piecewise`: the density of `Exponential(1)` is 1 at 0 and 0 below).
/// A step without a value is left out, and so is one that the position's
/// `pw` bits do not tell from the end.
pub(super) fn end_sizes(
    f: &mut Integrand<'_>,
    x: &BigFloat,
    x_err: ErrExp,
    above: bool,
    pw: usize,
    cc: &mut Consts,
) -> Vec<(f64, f64)> {
    let mut sizes = Vec::new();
    let mut read = |at: &BigFloat, step: f64, sizes: &mut Vec<(f64, f64)>| {
        if let Ok(CBall { mid: v, err: b }) = f.eval(at, x_err, &mut Wp::new(pw, cc))
            && !b.is_unknown()
        {
            let size = if underflowed(&v, b) {
                f64::NEG_INFINITY
            } else {
                accuracy::lg_abs(&v)
            };
            if !size.is_nan() && size < f64::INFINITY {
                sizes.push((step, size));
            }
        }
    };
    // The scale of the steps: `2^scale ≤ |x| < 1`, or 1.
    let scale = crate::base::cast::f64_to_i64(lg(x).floor())
        .and_then(|k| i32::try_from(k).ok())
        .map_or(0, |k| k.min(0));
    for j in (1..=BLIND_END_PROBES).rev() {
        let step = scale.saturating_sub(16 * j);
        let h = scale2(&small(1), step);
        let at = if above {
            x.add(&h, pw, RM)
        } else {
            x.sub(&h, pw, RM)
        };
        if at.cmp(x) != Some(0) {
            read(&at, f64::from(step), &mut sizes);
        }
    }
    sizes
}

const BLIND: &str = "the integrand underflowed the exponent range at every node: its mass, \
                     if any, lies between them";

/// Why a quadrature whose terms do not decay is refused.
/// The steps `s·2^(−16j)`, `j = 1, …, 8`, from an end of a blind piece at
/// which [`end_sizes`] reads the integrand: down to `2⁻¹²⁸` of the end's size
/// `s` (1 for an end at 0), the resolution of a position at the lowest
/// working precision (128 bits).
const BLIND_END_PROBES: i32 = 8;

/// A blind piece's layer of more than `2⁻⁸` of the integral's `L¹` size
/// leaves the sum no two digits: refused at once ([`Quad::run`]).
const BLIND_END_REFUSAL: f64 = 8.0;

const BLIND_END: &str = "the integrand underflowed the exponent range at every node of a piece \
                         of the range and has a value at an end of that piece: what it holds \
                         next to that end lies in a layer the nodes did not reach";

const UNSEEN_LAYER: &str = "a term of the integrand has more mass, by its formula, than the \
                            quadrature's nodes saw";

const NO_DIGIT: &str = "the last two levels agree to no two digits of the integral's size, which \
                        does not show what the integral is";

const NOT_DECAYING: &str = "the integrand does not decay towards an end of the interval (the \
                            integral may diverge, or oscillate without decaying)";

fn not_converged(why: &str) -> SymplexError {
    SymplexError::computation_failed(
        "evalf",
        format!("quadrature of the definite integral did not converge: {why}"),
    )
}

/// The refusal of an integrand a term of which keeps a part of its mass
/// beyond the last node of every rule, or in a place narrower than can be
/// located (`mass::MassMap::beyond_reach`): no digit is known.
pub(super) fn beyond_reach() -> QuadError {
    debug!("quadrature: a term has mass beyond the reach of every node");
    no_digit()
}

/// The refusal of a wave that no node resolves over the `share` of the mass of
/// its envelope (`mass::Guide::unresolved`): no digit is known, at any
/// precision.  In 0.61.0 the infinite piece was split eight times first: the
/// characteristic function of `FDistribution(1/7, 1/7)`, a tail `x^(−15/14)`
/// against `cos x`, was refused in 6.6 s, by 0.60.1 in 0.2 s (at a node whose
/// `x` overflows).
pub(super) fn unresolved_wave(share: f64) -> QuadError {
    debug!(
        share,
        "quadrature: unresolved wave: no node resolves the oscillation of this share of the mass"
    );
    no_digit()
}

/// No digit of the integral is known (the caller knows how many were
/// asked): the documented refusal is `PrecisionExhausted`.
pub(super) fn no_digit() -> QuadError {
    QuadError::Failed(SymplexError::precision_exhausted(0, 0))
}

/// Split the range from `lo` to `hi` (`None`: infinite in its direction)
/// at the sorted interior points `points` into pieces; `(−∞, ∞)` without a
/// point is split at 0.  `scales`: `log₂` of the units of the lower and the
/// upper half-infinite piece.
pub(super) fn pieces(
    lo: Option<End>,
    hi: Option<End>,
    points: Vec<End>,
    scales: [i32; 2],
) -> Vec<Piece> {
    let [low, high] = scales;
    let mut cuts = points;
    if lo.is_none() && hi.is_none() && cuts.is_empty() {
        cuts.push(End::Rational(Ratio::from_integer(BigInt::from(0))));
    }
    let mut out = Vec::with_capacity(cuts.len() + 1);
    let mut left = lo;
    for c in cuts {
        out.push(match left {
            Some(a) => Piece::Finite(a, c.clone()),
            None => Piece::Lower(c.clone(), low),
        });
        left = Some(c);
    }
    out.push(match (left, hi) {
        (Some(a), Some(b)) => Piece::Finite(a, b),
        (Some(a), None) => Piece::Upper(a, high),
        (None, Some(b)) => Piece::Lower(b, low),
        (None, None) => Piece::Upper(End::Rational(Ratio::from_integer(BigInt::from(0))), high),
    });
    out
}

/// Are the finite ends `a` and `b` provably the same point?
pub(super) fn same_end(a: &End, b: &End) -> bool {
    a.same(b)
}

thread_local! {
    /// Gauss–Legendre on every piece instead of tanh-sinh (see [`RuleGuard`]).
    static GAUSS_LEGENDRE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Is Gauss–Legendre the rule of the quadratures on this thread?
pub(super) fn gauss_legendre_rule() -> bool {
    GAUSS_LEGENDRE.with(std::cell::Cell::get)
}

/// The rule of the quadratures on this thread while it lives:
/// Gauss–Legendre when set so (`Ex::integrate_numeric_decimal` with
/// `QuadRule::GaussLegendre`), restored on drop.
pub(super) struct RuleGuard {
    previous: bool,
}

impl RuleGuard {
    pub(super) fn set(gauss_legendre: bool) -> RuleGuard {
        RuleGuard {
            previous: GAUSS_LEGENDRE.with(|c| c.replace(gauss_legendre)),
        }
    }
}

impl Drop for RuleGuard {
    fn drop(&mut self) {
        GAUSS_LEGENDRE.with(|c| c.set(self.previous));
    }
}

/// The Gauss–Legendre node sets computed on this thread, by degree and
/// precision.
type GlNodes = std::rc::Rc<(Vec<(BigFloat, BigFloat)>, ErrExp)>;

thread_local! {
    static GL_NODES: std::cell::RefCell<Vec<((u32, usize), GlNodes)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `(P_n(r), P_{n−1}(r))` by the three-term recurrence, in `f64`.
fn legendre_f64(n: usize, r: f64) -> (f64, f64) {
    let (mut t1, mut t2) = (1.0, 0.0);
    for j in 1..=n {
        let jf = j as f64;
        let t3 = ((2.0 * jf - 1.0) * r * t1 - (jf - 1.0) * t2) / jf;
        t2 = t1;
        t1 = t3;
    }
    (t1, t2)
}

/// The positive roots of the Legendre polynomial `P_n`, `n = 3·2^(m−1)`
/// (`m ≥ 2`), with the Gauss–Legendre weights `2/((1 − r²)·P_n′(r)²)`, at
/// `pw` bits, and a bound on their relative error (`log₂`): as mpmath's
/// `GaussLegendre.calc_nodes`, from the asymptotic first guess
/// `cos(π(j − ¼)/(n + ½))` by Newton's iteration on the recurrence — in
/// `f64` first, then doubling the correct bits at `pw` bits.
fn gauss_legendre(m: u32, pw: usize) -> (Vec<(BigFloat, BigFloat)>, ErrExp) {
    let n: usize = 3 << m.saturating_sub(1);
    let nb = small(n as u64);
    let one = small(1);
    let mut out = Vec::with_capacity(n / 2);
    for j in 1..=n / 2 {
        let mut r = (std::f64::consts::PI * (j as f64 - 0.25) / (n as f64 + 0.5)).cos();
        for _ in 0..10 {
            let (t1, t2) = legendre_f64(n, r);
            let dp = n as f64 * (r * t1 - t2) / (r * r - 1.0);
            let a = t1 / dp;
            r -= a;
            if a.abs() < 1e-15 {
                break;
            }
        }
        let mut rb = bigfloat::from_f64(r, pw);
        // The correct bits of `rb` before a step.  The weight takes `P_n′` at
        // a root that has them all: up to 0.63 it was the slope one step
        // earlier, and a weight stated to `2⁻²⁹³` was wrong by `2⁻¹⁸⁸` (24
        // points, 304 bits), by `2⁻¹⁷⁷` with 96 points.
        let mut bits = 40usize;
        let t4 = loop {
            let (mut t1, mut t2) = (one.clone(), BigFloat::new(pw));
            for jj in 1..=n as u64 {
                let a = rb.mul(&t1, pw, RM).mul(&small(2 * jj - 1), pw, RM);
                let b = t2.mul(&small(jj - 1), pw, RM);
                let t3 = a.sub(&b, pw, RM).div(&small(jj), pw, RM);
                t2 = t1;
                t1 = t3;
            }
            let den = rb.mul(&rb, pw, RM).sub(&one, pw, RM);
            let t4 = nb
                .mul(&rb.mul(&t1, pw, RM).sub(&t2, pw, RM), pw, RM)
                .div(&den, pw, RM);
            rb = rb.sub(&t1.div(&t4, pw, RM), pw, RM);
            if bits >= pw + 16 {
                break t4;
            }
            bits *= 2;
        };
        let om = one.sub(&rb.mul(&rb, pw, RM), pw, RM);
        let w = scale2(&one, 1).div(&om.mul(&t4.mul(&t4, pw, RM), pw, RM), pw, RM);
        out.push((rb, w));
    }
    (out, (n as f64).log2() + 6.0 - pw as f64)
}

// ═══════════════════════════════════════════════════════════════════════════
// Failures remembered across precisions
// ═══════════════════════════════════════════════════════════════════════════

/// An integral by its arena ([`Arena::serial`]) and node ids.  Up to 0.48
/// the arena was named by its address and node count, which a later arena
/// on the same thread can have again (the golden harness's fresh context
/// per case did): it would have read the earlier arena's failure.
pub(super) type MemoKey = [u64; 5];

/// A quadrature that did not converge for want of nodes, not of precision
/// (see [`remember`]).
struct Failure {
    key: MemoKey,
    prec: usize,
    outcome: Result<(Complex, ErrExp, bool), QuadError>,
}

thread_local! {
    /// The latest quadratures that did not converge for want of nodes.
    static FAILURES: std::cell::RefCell<Vec<Failure>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Failures kept.
const MEMO_CAP: usize = 16;

/// The key of `∫_lo^hi body d(var)` in `arena` (nodes are only appended,
/// so the ids keep naming the same nodes) by the rule of the thread: what
/// one rule could not do says nothing of the other.
pub(super) fn memo_key(
    arena: &Arena,
    body: ExprId,
    var: ExprId,
    lo: ExprId,
    hi: ExprId,
) -> MemoKey {
    [
        arena.serial(),
        u64::from(body.index()),
        u64::from(var.index()) << 1 | u64::from(gauss_legendre_rule()),
        u64::from(lo.index()),
        u64::from(hi.index()),
    ]
}

/// The outcome of a quadrature of `key` at a precision up to `prec` that
/// did not converge for want of nodes: at `prec` it would not either (a
/// higher precision only tightens the tolerance), so `evalf`'s search for
/// more digits gets the same answer at once instead of the same work again.
pub(super) fn recall(
    key: &MemoKey,
    prec: usize,
) -> Option<Result<(Complex, ErrExp, bool), QuadError>> {
    FAILURES.with(|f| {
        f.borrow()
            .iter()
            .find(|e| e.key == *key && e.prec <= prec)
            .map(|e| e.outcome.clone())
    })
}

/// Remember a quadrature of `key` at `prec` that did not converge for want
/// of nodes.
pub(super) fn remember(
    key: MemoKey,
    prec: usize,
    outcome: Result<(Complex, ErrExp, bool), QuadError>,
) {
    if crate::base::budget::cut_short() {
        return;
    }
    FAILURES.with(|f| {
        let mut f = f.borrow_mut();
        f.retain(|e| e.key != key);
        if f.len() >= MEMO_CAP {
            f.remove(0);
        }
        f.push(Failure { key, prec, outcome });
    });
}

/// The closed form of an integral whose quadrature refused (`evalf`'s exact
/// route): the private arena and the value, the proof that it diverges, or
/// `Ok(None)` when there is none.
pub(super) type ClosedForm = std::rc::Rc<Result<Option<(Arena, ExprId)>, SymplexError>>;

thread_local! {
    /// The latest closed forms sought, by integral.
    static CLOSED_FORMS: std::cell::RefCell<Vec<(MemoKey, ClosedForm)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Is a closed form being sought on this thread?
    static SEEKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Clears [`SEEKING`] when the search ends, also by unwinding.
struct Seeking;

impl Drop for Seeking {
    fn drop(&mut self) {
        SEEKING.with(|s| s.set(false));
    }
}

/// The closed form of the integral `key` by `seek` (the definite
/// integrator), sought once per integral: `evalf`'s search for more digits
/// asks again at every precision, and the answer is the same.  `None`
/// while another closed form is being sought on this thread — the
/// integrator evaluating a bound or a breakpoint that holds a definite
/// integral does not start a search of its own.
pub(super) fn closed_form(
    key: MemoKey,
    seek: impl FnOnce() -> Result<Option<(Arena, ExprId)>, SymplexError>,
) -> Option<ClosedForm> {
    let known = recall_closed_form(&key);
    if known.is_some() {
        return known;
    }
    if SEEKING.with(std::cell::Cell::get) {
        return None;
    }
    SEEKING.with(|s| s.set(true));
    let found = {
        let _seeking = Seeking;
        std::rc::Rc::new(crate::base::budget::symbolic(seek))
    };
    if crate::base::budget::cut_short() {
        return Some(found);
    }
    CLOSED_FORMS.with(|m| {
        let mut m = m.borrow_mut();
        if m.len() >= CLOSED_FORM_CAP {
            m.remove(0);
        }
        m.push((key, found.clone()));
    });
    Some(found)
}

/// The closed form of the integral `key` when it has been sought
/// ([`closed_form`]).
pub(super) fn recall_closed_form(key: &MemoKey) -> Option<ClosedForm> {
    CLOSED_FORMS.with(|m| {
        m.borrow()
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, c)| c.clone())
    })
}

/// Closed forms kept.
const CLOSED_FORM_CAP: usize = 8;

/// Why a quadrature gave no value.  The two causes `evalf` acts on — terms
/// that do not decay, and a failure for want of nodes — are told apart by
/// kind; up to 0.48 they were found by searching the message for
/// [`NOT_DECAYING`], `"budget"` or `"time limit"`, so an integrand whose
/// own error message mentioned a budget counted as one.
#[derive(Clone, Debug)]
pub(super) enum QuadError {
    /// The terms do not decay towards an end of the range, or of a piece
    /// at a breakpoint ([`NOT_DECAYING`]).
    NotDecaying,
    /// Any other failure (the evaluation budget is
    /// [`SymplexError::BudgetExhausted`]).
    Failed(SymplexError),
    /// A finite piece over which the integrand oscillates this many times,
    /// more than any bisection resolves ([`Quad::unresolvable`]).  A
    /// failure for want of nodes: the count does not depend on the
    /// precision, so it is remembered ([`remember`]) and a second
    /// evaluation of the integral gets it at once.  Up to 0.60.1 it was
    /// one of the other failures, and `integrate_numeric`, which asks
    /// `eval_f64` for the integral after its own quadrature was refused,
    /// had the whole refusal computed twice.
    Unresolvable(f64),
}

impl From<SymplexError> for QuadError {
    fn from(e: SymplexError) -> Self {
        QuadError::Failed(e)
    }
}

impl From<QuadError> for SymplexError {
    fn from(e: QuadError) -> Self {
        match e {
            QuadError::NotDecaying => not_converged(NOT_DECAYING),
            QuadError::Unresolvable(periods) => not_converged(&format!(
                "the integrand oscillates about {periods:.3e} times over a piece of the range, \
                 more than the quadrature resolves"
            )),
            QuadError::Failed(e) => e,
        }
    }
}

impl QuadError {
    /// A failure for want of nodes (a higher precision fails too), or a
    /// proof of divergence?
    pub(super) fn is_node_failure(&self) -> bool {
        matches!(
            self,
            QuadError::NotDecaying
                | QuadError::Unresolvable(_)
                | QuadError::Failed(
                    SymplexError::Divergent { .. }
                        | SymplexError::PrecisionExhausted { requested: 0, .. }
                        | SymplexError::BudgetExhausted {
                            kind: BudgetKind::QuadratureEvaluations,
                            ..
                        }
                )
        )
    }

    /// A refusal for want of a value that a proof of divergence may
    /// replace (any but an evaluation error of the integrand)?
    pub(super) fn may_diverge(&self) -> bool {
        matches!(
            self,
            QuadError::NotDecaying
                | QuadError::Unresolvable(_)
                | QuadError::Failed(
                    SymplexError::ComputationFailed { .. }
                        | SymplexError::PrecisionExhausted { requested: 0, .. }
                        | SymplexError::BudgetExhausted { .. }
                )
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_f64(x: &BigFloat) -> f64 {
        super::super::f64_of(x).unwrap_or(f64::NAN)
    }

    /// The level-1 terms (`log₂`, at `t = j/2`, `j = 1 … n`) of an integrand of
    /// the order `x^(−1 + before)` down to `e^−cut` of the piece from its end
    /// and `x^(−1 + after)` below: `cosh t·e^{−βL}`, `L = π sinh t`.
    fn terms(before: f64, after: f64, cut: f64, n: usize) -> Vec<ErrExp> {
        (1..=n)
            .map(|j| {
                let t = j as f64 / 2.0;
                let l = std::f64::consts::PI * t.sinh();
                let decay = before * l.min(cut) + after * (l - cut).max(0.0);
                (t.cosh().ln() - decay) * std::f64::consts::LOG2_E
            })
            .collect()
    }

    /// [`end_layer`] finds where a power law that does not decay ends, when
    /// that is deep, and nothing in the terms tanh-sinh sums well.  The
    /// first case is the level-1 walk of the moment generating function of
    /// `FDistribution(11, 2.3·10⁻²⁵³)`: `1/x` down to `2⁻⁸⁴⁴ = e^−585`, `x^(9/2)`
    /// below.  Up to 0.60 nothing looked: the piece was bisected eight
    /// times (10,775 evaluations, 1.5 s) before the integral was refused.
    ///
    /// Oracle: the definition — `π sinh(11/2) = 384.4 < 585 < 633.6 =
    /// π sinh 6` (Python `math.pi*math.sinh(5.5)`, `math.pi*math.sinh(6)`), so
    /// the law ends between the nodes 11 and 12; `π sinh 4 = 85.7`.
    #[test]
    fn the_end_of_a_power_law_that_does_not_decay_is_found() {
        let l1 = |s: &[ErrExp]| s.iter().copied().fold(accuracy::EXACT, accuracy::lsum);
        // `1/x`, then `x^(9/2)`, from `e^−585` on: between the nodes 11 and 12.
        let s = terms(0.0, 5.5, 585.0, 14);
        let law = end_layer(&s, l1(&s)).unwrap();
        assert_eq!(law.node, 11);
        assert!(law.order.abs() < 1e-9);
        assert!((law.nats - std::f64::consts::PI * 5.5f64.sinh()).abs() < 1e-9);
        // The nodes of the next levels between the two place it: `t = 5.875`
        // (`e^−559`) is on the law, `t = 5.9375` (`e^−595`) is not.
        let mut law = law;
        let term = |t: f64, k: u32| {
            let l = std::f64::consts::PI * t.sinh();
            (t.cosh().ln() - 5.5 * (l - 585.0).max(0.0)) * std::f64::consts::LOG2_E - f64::from(k)
                + 1.0
        };
        law.see(47, 3, term(5.875, 3));
        law.see(95, 4, term(5.9375, 4));
        assert!((law.nats - std::f64::consts::PI * 5.875f64.sinh()).abs() < 1e-9);
        // A power that decays, however slowly, has no end layer: `x^(−9/10)`,
        // and `x^(−999/1000)`, whose terms grow as far as `t = 6.5`.
        for beta in [0.1, 0.001] {
            let s = terms(beta, beta, 0.0, 24);
            assert!(end_layer(&s, l1(&s)).is_none(), "{beta}");
        }
        // An end that is not deep (before node 8, `e^−86`): tanh-sinh's own
        // levels and the bisection deal with it.
        let s = terms(0.0, 5.5, 60.0, 12);
        assert!(end_layer(&s, l1(&s)).is_none());
        // An integrable order before the end (`x^(−1/2)`): the layer holds
        // nothing of the mass.
        let s = terms(0.5, 5.5, 585.0, 14);
        assert!(end_layer(&s, l1(&s)).is_none());
        // Terms that vanish after the law (an underflow, a cut-off): an end.
        let mut s = terms(0.0, 0.0, 0.0, 12);
        s.extend([accuracy::EXACT, accuracy::EXACT]);
        assert_eq!(end_layer(&s, l1(&s)).map(|law| law.node), Some(12));
    }

    /// The 12-point Gauss–Legendre rule (`m = 3`) integrates `x^22` exactly:
    /// `Σ w·(r²²·2) = 2/23`, and its weights sum to 2.
    #[test]
    fn gauss_legendre_nodes_are_exact_to_degree_2n_minus_1() {
        let p = 200;
        let (nodes, rel) = gauss_legendre(3, p);
        assert_eq!(nodes.len(), 6);
        assert!(rel < -180.0);
        let mut sum_w = BigFloat::new(p);
        let mut moment = BigFloat::new(p);
        for (r, w) in &nodes {
            sum_w = sum_w.add(&scale2(w, 1), p, RM);
            moment = moment.add(&scale2(&w.mul(&r.powi(22, p, RM), p, RM), 1), p, RM);
        }
        let two = small(2);
        let exact = two.div(&small(23), p, RM);
        assert!(lg(&sum_w.sub(&two, p, RM)) < -180.0, "{}", to_f64(&sum_w));
        assert!(
            lg(&moment.sub(&exact, p, RM)) < -180.0,
            "{}",
            to_f64(&moment)
        );
    }

    /// Abscissae and steps are exact binary numbers.
    #[test]
    fn dyadic_steps_are_exact() {
        assert_eq!(to_f64(&dyadic(3, 2)), 0.75);
        assert_eq!(to_f64(&scale2(&small(5), -3)), 0.625);
        assert_eq!(to_f64(&scale2(&BigFloat::new(64), 7)), 0.0);
        assert_eq!(quantize(129), 160);
    }

    /// `pieces` splits at the interior points and the whole line at 0.
    #[test]
    fn pieces_split_the_range() {
        let zero = || End::Rational(Ratio::from_integer(BigInt::from(0)));
        let p = pieces(None, None, Vec::new(), [0, 0]);
        assert!(matches!(
            &p[..],
            [
                Piece::Lower(End::Rational(_), 0),
                Piece::Upper(End::Rational(_), 0)
            ]
        ));
        let p = pieces(
            Some(zero()),
            None,
            vec![End::Rational(Ratio::from_integer(BigInt::from(1)))],
            [0, 5],
        );
        assert!(matches!(&p[..], [Piece::Finite(..), Piece::Upper(_, 5)]));
        assert!(same_end(&zero(), &zero()));
    }
}
