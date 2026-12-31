//! Roots with parameters: is a candidate a root for every value of the
//! parameters their assumptions allow, for none, or for some (part of
//! [`solve`](super))?
//!
//! A candidate without parameters is put back into the equation and
//! evaluated ([`residual_at`]).  With parameters left in
//! the residual that gives no number, and up to 0.63 such a candidate was
//! kept: `ln(a·x) + ln x = 1` for a positive `a` had the roots `±√(e/a)`,
//! at the second of which the left side is `1 + 2πi`.  Two questions are
//! asked now:
//!
//! - [`log_sum_root`] decides the roots of a sum of logarithms exactly, from
//!   the arguments of the logarithms at the root;
//! - [`failing_sample`] looks, for the candidates of every strategy, for
//!   values of the parameters at which the candidate certainly fails the
//!   equation.  One is a proof that the candidate is not a root for every
//!   value of the parameters, so that a list must not hold it; none is no
//!   proof, and the candidate is judged as before.

use num_complex::Complex64;

use super::*;
use crate::base::assumptions::{AssumptionCache, Assumptions, Props};
use crate::base::truth::{SignSet, Truth};

/// [`SolveCx::parameter_cache`] with the real symbols of `e` taken nonzero,
/// the generic convention (what fails where a parameter is 0 fails on a set
/// of measure zero): `b/a` is real for real `a` and `b`, `a²` positive.
fn generic_cache(arena: &Arena, e: ExprId, cx: &SolveCx) -> AssumptionCache {
    let mut declared = cx.parameter_cache(arena, e);
    let mut cache = cx.parameter_cache(arena, e);
    for s in crate::base::walk::free_symbols(arena, e) {
        if let ExprNode::Symbol(sid) = *arena.node(s)
            && known(&mut declared, arena, s, Props::REAL)
            && Truth::from(declared.query(arena, s, Props::ZERO)).is_unknown()
        {
            // (a plain symbol is real here when `cx` takes it so)
            let mut nonzero: Assumptions = arena.symbol_assumptions(sid);
            nonzero.assert_true(Props::REAL);
            nonzero.assert_true(Props::NONZERO);
            if !nonzero.is_contradictory() {
                cache.set_symbol_assumptions(s, nonzero);
            }
        }
    }
    cache
}

/// The sign of a value real by the assumptions of its symbols, when they
/// decide it (generically: [`generic_cache`]): by the assumption system, for
/// a product by its factors, for a sum of terms of one sign by them, and for
/// `A + C·√B` with real `A` and `B` by the sign of `A² − C²·B` (negative, so
/// that `B > 0`: the sign of `C`; positive, with `B ≥ 0`: that of `A`):
/// `a/2 − √(a² + 8)/2` is negative for every real `a`.
pub(super) fn sign_by_assumptions(arena: &mut Arena, value: ExprId, cx: &SolveCx) -> SignSet {
    let mut left = MAX_SIGN_STEPS;
    sign_within(arena, value, cx, MAX_SIGN_NESTING, &mut left)
}

/// Most values whose sign one [`sign_by_assumptions`] asks for (each a query
/// of the assumption system, some microseconds).  The operands of a sum of
/// two logarithms at a root of its quadratic take about a dozen.
const MAX_SIGN_STEPS: usize = 64;

/// Largest value, in nodes, that [`sign_by_assumptions`] squares and
/// expands or writes over one denominator: the squares grow with each
/// nested root.
const MAX_SIGN_NODES: usize = 80;

/// Radicals inside radicals that [`sign_by_assumptions`] compares (each
/// comparison removes one square root), and nesting of the products and
/// sums it looks into.
const MAX_SIGN_NESTING: usize = 5;

/// [`sign_by_assumptions`] to the depth `depth`: [`SignSet::POSITIVE`],
/// [`SignSet::NEGATIVE`], or [`SignSet::UNKNOWN`].
fn sign_within(
    arena: &mut Arena,
    value: ExprId,
    cx: &SolveCx,
    depth: usize,
    left: &mut usize,
) -> SignSet {
    if *left == 0 {
        return SignSet::UNKNOWN;
    }
    *left -= 1;
    if arena.is_symbol_free(value) {
        return match crate::poly::algebraic::sign_checked(arena, value) {
            Some(s) if s != 0 => SignSet::from_sign_i8(s),
            _ => SignSet::UNKNOWN,
        };
    }
    let mut cache = generic_cache(arena, value, cx);
    if known(&mut cache, arena, value, Props::POSITIVE) {
        return SignSet::POSITIVE;
    }
    if known(&mut cache, arena, value, Props::NEGATIVE) {
        return SignSet::NEGATIVE;
    }
    if depth == 0 {
        return SignSet::UNKNOWN;
    }
    match arena.node(value).clone() {
        ExprNode::Neg(inner) => strict(sign_within(arena, inner, cx, depth - 1, left).neg()),
        ExprNode::Mul(ch) => {
            let mut sign = SignSet::POSITIVE;
            for f in ch {
                sign = strict(sign.mul(sign_within(arena, f, cx, depth - 1, left)));
                if sign == SignSet::UNKNOWN {
                    break;
                }
            }
            sign
        }
        ExprNode::Pow(b, e) => {
            // (a real power of a positive base)
            if arena.as_num(e).is_some()
                && sign_within(arena, b, cx, depth - 1, left) == SignSet::POSITIVE
            {
                SignSet::POSITIVE
            } else {
                SignSet::UNKNOWN
            }
        }
        ExprNode::Add(terms) => {
            let mut all = SignSet::EMPTY;
            for &t in terms.iter() {
                all = all.union(sign_within(arena, t, cx, depth - 1, left));
            }
            if all == SignSet::POSITIVE || all == SignSet::NEGATIVE {
                return all;
            }
            if crate::base::walk::post_order_ids(arena, value).len() > MAX_SIGN_NODES {
                return SignSet::UNKNOWN;
            }
            // over one denominator: `(√(4·e²·(c + 1) + 1) − 1)/(2·(c + 1))`
            let together = polybridge::together(arena, value);
            let (num, den) = polybridge::as_numer_denom(arena, together);
            if !arena.is_symbol_free(den) {
                let sign_den = sign_within(arena, den, cx, depth - 1, left);
                if sign_den == SignSet::UNKNOWN {
                    return SignSet::UNKNOWN;
                }
                let num = crate::transforms::expand::expand(arena, num);
                let num = crate::transforms::eval::eval(arena, num);
                return strict(sign_den.mul(sign_within(arena, num, cx, depth - 1, left)));
            }
            // A + C·√B
            for (i, &t) in terms.iter().enumerate() {
                let Some((c, b)) = square_root_term(arena, t) else {
                    continue;
                };
                let rest: Vec<ExprId> = terms
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &u)| (j != i).then_some(u))
                    .collect();
                let a = arena.add(&rest);
                let mut cache = generic_cache(arena, value, cx);
                if !known(&mut cache, arena, a, Props::REAL)
                    || !known(&mut cache, arena, b, Props::REAL)
                {
                    continue;
                }
                let sign_c = sign_within(arena, c, cx, depth - 1, left);
                if sign_c == SignSet::UNKNOWN {
                    continue;
                }
                let two = arena.int(2);
                let a2 = arena.pow(a, two);
                let c2 = arena.pow(c, two);
                let c2b = arena.mul(&[c2, b]);
                let gap = arena.sub(a2, c2b);
                let gap = crate::transforms::expand::expand(arena, gap);
                let gap = crate::transforms::eval::eval(arena, gap);
                match sign_within(arena, gap, cx, depth - 1, left) {
                    // (`0 ≤ A² < C²·B`: then `B > 0`)
                    SignSet::NEGATIVE => return sign_c,
                    SignSet::POSITIVE if known(&mut cache, arena, b, Props::NONNEGATIVE) => {
                        return sign_within(arena, a, cx, depth - 1, left);
                    }
                    _ => {}
                }
            }
            SignSet::UNKNOWN
        }
        _ => SignSet::UNKNOWN,
    }
}

/// `s` when it is strictly positive or negative, else [`SignSet::UNKNOWN`].
fn strict(s: SignSet) -> SignSet {
    if s == SignSet::POSITIVE || s == SignSet::NEGATIVE {
        s
    } else {
        SignSet::UNKNOWN
    }
}

/// Is the property `p` of `e` proved?
fn known(cache: &mut AssumptionCache, arena: &Arena, e: ExprId, p: Props) -> bool {
    Truth::from(cache.query(arena, e, p)).is_true()
}

/// `C` and `B` of a term `C·√B` with parameters in `B`.
fn square_root_term(arena: &mut Arena, term: ExprId) -> Option<(ExprId, ExprId)> {
    let factors: Vec<ExprId> = match arena.node(term) {
        ExprNode::Mul(ch) => ch.to_vec(),
        _ => vec![term],
    };
    let half = Ratio::new(BigInt::one(), BigInt::from(2));
    let at = factors.iter().position(|&f| match *arena.node(f) {
        ExprNode::Pow(b, e) => {
            arena.as_num(e).is_some_and(|q| *q == half) && !arena.is_symbol_free(b)
        }
        _ => false,
    })?;
    let ExprNode::Pow(b, _) = *arena.node(factors[at]) else {
        return None;
    };
    let rest: Vec<ExprId> = factors
        .iter()
        .enumerate()
        .filter_map(|(j, &f)| (j != at).then_some(f))
        .collect();
    let c = arena.mul(&rest);
    Some((c, b))
}

/// Is `e` real for every value of its symbols, zeros of real ones aside
/// ([`generic_cache`])?
pub(super) fn is_real_generically(arena: &mut Arena, e: ExprId, cx: &SolveCx) -> bool {
    if let ExprNode::Ln(z) = *arena.node(e)
        && sign_by_assumptions(arena, z, cx) == SignSet::POSITIVE
    {
        return true;
    }
    known(&mut generic_cache(arena, e, cx), arena, e, Props::REAL)
}

/// Is `e` nonnegative for every value of its symbols, zeros of real ones
/// aside ([`generic_cache`])?
pub(super) fn is_nonnegative_generically(arena: &Arena, e: ExprId, cx: &SolveCx) -> bool {
    known(
        &mut generic_cache(arena, e, cx),
        arena,
        e,
        Props::NONNEGATIVE,
    )
}

/// For which values of the parameters a candidate is a root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RootFor {
    /// For every value their assumptions allow.
    Every,
    /// For none.
    None,
    /// Exactly when this condition on them holds.
    When(ExprId),
    /// Not decided.
    Undecided,
}

/// What is known of the argument (in `(−π, π]`) of a logarithm's operand at
/// a candidate.
enum Argument {
    /// `0` (`false`) or `π` (`true`) for every value of the parameters.
    OnAxis(bool),
    /// This angle, of a constant that is not real, for every value.
    Angle(f64),
    /// `0` or `π`: a real operand of unknown sign.
    SignUnknown,
    /// Nothing.
    Unknown,
}

/// Most operands of unknown sign whose signs [`log_sum_root`] enumerates.
const MAX_UNKNOWN_SIGNS: usize = 4;

/// An angle `exact·π + inexact`: the second part from the arguments of
/// constants that are not real, in `f64`.
#[derive(Clone)]
struct Angle {
    exact: Q,
    inexact: Option<f64>,
}

/// The integers that [`Angle`]s are compared with are taken this far (in
/// half turns) from an inexact one: far above the rounding of an `f64`.
const HALF_TURN_MARGIN: f64 = 1.0 / 64.0;

impl Angle {
    /// The number of whole turns this angle is, `None` when it is no
    /// multiple of `2π`.
    fn whole_turns(&self) -> Option<BigInt> {
        let half = Ratio::new(BigInt::one(), BigInt::from(2));
        let Some(inexact) = self.inexact else {
            let turns = &self.exact * half;
            return turns.is_integer().then(|| turns.to_integer());
        };
        let turns =
            (num_traits::ToPrimitive::to_f64(&self.exact)? + inexact / std::f64::consts::PI) / 2.0;
        let whole = turns.round();
        ((turns - whole).abs() < HALF_TURN_MARGIN)
            .then(|| num_traits::FromPrimitive::from_f64(whole))
            .flatten()
    }

    /// Is this angle (`plus` half turns added) below `2π`, or equal to it
    /// when `closed`?  `false` when it is too close to say.
    fn below_a_turn(&self, plus: &Q, closed: bool) -> bool {
        let two = Ratio::from_integer(BigInt::from(2));
        let exact = &self.exact + plus;
        match self.inexact {
            None => exact < two || (closed && exact == two),
            Some(inexact) => num_traits::ToPrimitive::to_f64(&exact)
                .is_some_and(|e| e + inexact / std::f64::consts::PI + HALF_TURN_MARGIN < 2.0),
        }
    }

    fn negated(&self) -> Angle {
        Angle {
            exact: -&self.exact,
            inexact: self.inexact.map(|t| -t),
        }
    }
}

/// Is `root`, a root of the exponentiated equation `∏ fᵢ^cᵢ = e^(−g)`, one
/// of `Σ cᵢ·ln fᵢ + g = 0`?  There `e^R = 1` for the residual `R`, so `R` is
/// `2πi·m` for an integer `m`, and `R = 0` exactly when its imaginary part
/// `Σ cᵢ·arg fᵢ + im g` is 0: a question about arguments only, which the
/// signs of the `fᵢ` settle in the ordinary cases (all positive: a root).
/// With `|im R| < 2π` whatever the arguments are (`ln f₁ − ln f₂`) it is
/// always one.  Otherwise the condition is returned, on the signs of real
/// parameters or `fᵢ`, or on the arguments.
pub(super) fn log_sum_root(
    arena: &mut Arena,
    logs: &[(Q, ExprId)],
    g: ExprId,
    var: ExprId,
    root: ExprId,
    cx: &SolveCx,
) -> RootFor {
    match log_sum_root_as_given(arena, logs, g, var, root, cx) {
        RootFor::When(cond) => {
            by_parameter_signs(arena, logs, g, var, root, cx).unwrap_or(RootFor::When(cond))
        }
        decided => decided,
    }
}

/// [`log_sum_root`] without the cases of [`by_parameter_signs`].
fn log_sum_root_as_given(
    arena: &mut Arena,
    logs: &[(Q, ExprId)],
    g: ExprId,
    var: ExprId,
    root: ExprId,
    cx: &SolveCx,
) -> RootFor {
    let at = |arena: &mut Arena, e: ExprId| {
        let v = crate::transforms::subs::subs(arena, e, var, root);
        let v = crate::transforms::eval::eval(arena, v);
        let v = crate::transforms::expand::expand(arena, v);
        crate::transforms::eval::eval(arena, v)
    };
    let g = at(arena, g);
    // im g + the known arguments
    let mut fixed = Angle {
        exact: Q::zero(),
        inexact: None,
    };
    let mut shift_known = true;
    if !is_real_generically(arena, g, cx) {
        let im = arena
            .is_symbol_free(g)
            .then(|| crate::transforms::evalf::evalf_complex64(arena, g).ok())
            .flatten();
        match im {
            Some(z) => fixed.inexact = Some(z.im),
            None => shift_known = false,
        }
    }
    // (cᵢ, fᵢ, real) of the operands whose argument is not known
    let mut open: Vec<(Q, ExprId, bool)> = Vec::new();
    let mut operands: Vec<(ExprId, ExprId)> = Vec::new();
    for (c, f) in logs {
        let as_given = crate::transforms::subs::subs(arena, *f, var, root);
        let as_given = crate::transforms::eval::eval(arena, as_given);
        let f = at(arena, *f);
        if arena.is_zero_structural(f) {
            return RootFor::None;
        }
        operands.push((arena.num_ratio(c.clone()), f));
        // (`(c + 1)·x` at a complex cube root: a positive factor beside a
        // constant angle, which the sum multiplied out does not show)
        let argument = match argument_of(arena, f, cx) {
            Argument::Unknown => argument_of(arena, as_given, cx),
            found => found,
        };
        match argument {
            Argument::OnAxis(false) => {}
            Argument::OnAxis(true) => fixed.exact += c,
            Argument::Angle(t) => {
                let Some(c) = num_traits::ToPrimitive::to_f64(c) else {
                    return RootFor::Undecided;
                };
                fixed.inexact = Some(fixed.inexact.unwrap_or_default() + c * t);
            }
            Argument::SignUnknown => open.push((c.clone(), f, true)),
            Argument::Unknown => open.push((c.clone(), f, false)),
        }
    }
    if shift_known {
        if open.is_empty() {
            return match fixed.whole_turns() {
                Some(m) if m.is_zero() => RootFor::Every,
                Some(_) => RootFor::None,
                None => RootFor::Undecided,
            };
        }
        // `c·arg f` is in `(−cπ, cπ]` for `c > 0` and in `[cπ, −cπ)` for
        // `c < 0`: the upper end is reached by a positive `c` only, the
        // lower one by a negative one
        let reach: Q = open.iter().fold(Q::zero(), |s, (c, ..)| s + c.abs());
        let hi_reached = open.iter().all(|(c, ..)| c.is_positive());
        let lo_reached = open.iter().all(|(c, ..)| c.is_negative());
        let above = fixed.negated().below_a_turn(&reach, !lo_reached);
        if above && fixed.below_a_turn(&reach, !hi_reached) {
            return RootFor::Every;
        }
        // `im R = 2π` only with every argument at its end `π`, all operands
        // negative, which a sum of them that is not negative excludes:
        // `ln(a − x) + ln x = ln 3` with the sum `a`
        if above && fixed.below_a_turn(&reach, true) {
            let operands: Vec<ExprId> = open.iter().map(|&(_, f, _)| f).collect();
            let sum = arena.add(&operands);
            let sum = crate::transforms::expand::expand(arena, sum);
            let sum = crate::transforms::eval::eval(arena, sum);
            let mut cache = generic_cache(arena, sum, cx);
            if known(&mut cache, arena, sum, Props::NONNEGATIVE)
                || sign_by_assumptions(arena, sum, cx) == SignSet::POSITIVE
            {
                return RootFor::Every;
            }
        }
        if open.iter().all(|&(_, _, real)| real) && open.len() <= MAX_UNKNOWN_SIGNS {
            return sign_condition(arena, &open, &fixed);
        }
    }
    // the condition itself
    if cx.period().is_some_and(|n| {
        crate::base::walk::contains(arena, root, n) || crate::base::walk::contains(arena, g, n)
    }) {
        return RootFor::Undecided;
    }
    let mut terms: Vec<ExprId> = Vec::with_capacity(operands.len() + 1);
    for (c, f) in operands {
        let arg = arena.arg(f);
        let arg = crate::transforms::eval::eval(arena, arg);
        terms.push(arena.mul(&[c, arg]));
    }
    let im = arena.im(g);
    terms.push(crate::transforms::eval::eval(arena, im));
    let sum = arena.add(&terms);
    let sum = crate::transforms::eval::eval(arena, sum);
    let zero = arena.zero;
    RootFor::When(arena.eq_(sum, zero))
}

/// The product `f` without its factors that are positive by the assumptions
/// (which do not change its argument).
fn without_positive_factors(arena: &mut Arena, f: ExprId, cx: &SolveCx) -> ExprId {
    let ExprNode::Mul(factors) = arena.node(f).clone() else {
        return f;
    };
    let kept: Vec<ExprId> = factors
        .iter()
        .copied()
        .filter(|&g| {
            arena.is_symbol_free(g) || sign_by_assumptions(arena, g, cx) != SignSet::POSITIVE
        })
        .collect();
    if kept.len() == factors.len() {
        f
    } else {
        arena.mul(&kept)
    }
}

/// The argument of `f` as far as the assumptions decide it.
fn argument_of(arena: &mut Arena, f: ExprId, cx: &SolveCx) -> Argument {
    match sign_by_assumptions(arena, f, cx) {
        SignSet::POSITIVE => return Argument::OnAxis(false),
        SignSet::NEGATIVE => return Argument::OnAxis(true),
        _ => {}
    }
    // a constant, or a positive value times a constant
    let f = without_positive_factors(arena, f, cx);
    let constant = if arena.is_symbol_free(f) {
        Some(f)
    } else {
        constant_phase(arena, f)
    };
    if let Some(w) = constant {
        // (certified signs: an angle at the cut is `π`, not `−π`)
        let signs = part_signs(arena, w);
        if !signs.certified() {
            return Argument::Unknown;
        }
        if signs.im.is_zero().is_true() {
            return Argument::OnAxis(signs.re.is_negative().is_true());
        }
        return match crate::transforms::evalf::evalf_complex64(arena, w) {
            Ok(z) => Argument::Angle(z.arg()),
            Err(_) => Argument::Unknown,
        };
    }
    let mut cache = generic_cache(arena, f, cx);
    // (a logarithm of 0 is excluded: `a²` for a real `a`)
    if known(&mut cache, arena, f, Props::NONNEGATIVE) {
        Argument::OnAxis(false)
    } else if known(&mut cache, arena, f, Props::NONPOSITIVE) {
        Argument::OnAxis(true)
    } else if known(&mut cache, arena, f, Props::REAL) {
        Argument::SignUnknown
    } else {
        Argument::Unknown
    }
}

/// Most real parameters of unknown sign that [`log_sum_root`] takes
/// positive and negative in turn (`2^k` cases).
const MAX_SPLIT_PARAMETERS: usize = 3;

/// [`log_sum_root`] for each choice of the signs of the real parameters of
/// unknown sign: `2·ln x − ln(b·x) = −3` at `x = b·e^(−3)` is solved for `b >
/// 0` and not for `b < 0`.  `None` without such a parameter, or when a case
/// is not decided.
fn by_parameter_signs(
    arena: &mut Arena,
    logs: &[(Q, ExprId)],
    g: ExprId,
    var: ExprId,
    root: ExprId,
    cx: &SolveCx,
) -> Option<RootFor> {
    let mut split: Vec<ExprId> = Vec::new();
    for s in crate::base::walk::free_symbols(arena, root) {
        if sign_unknown(arena, s, var, cx) {
            split.push(s);
        }
    }
    let mut avoid = vec![root, g, var];
    avoid.extend(logs.iter().map(|&(_, f)| f));
    by_signs(arena, &split, &avoid, |arena, case| {
        let logs: Vec<(Q, ExprId)> = logs
            .iter()
            .map(|(c, f)| (c.clone(), case.of(arena, *f)))
            .collect();
        let g = case.of(arena, g);
        let root = case.of(arena, root);
        match log_sum_root_as_given(arena, &logs, g, var, root, cx) {
            RootFor::Every => Some(true),
            RootFor::None => Some(false),
            RootFor::When(_) | RootFor::Undecided => None,
        }
    })
}

/// Is `s` a real parameter whose sign its assumptions leave open?
fn sign_unknown(arena: &mut Arena, s: ExprId, var: ExprId, cx: &SolveCx) -> bool {
    let mut cache = cx.parameter_cache(arena, s);
    s != var
        && Some(s) != cx.period()
        && known(&mut cache, arena, s, Props::REAL)
        && Truth::from(cache.query(arena, s, Props::NONNEGATIVE)).is_unknown()
        && Truth::from(cache.query(arena, s, Props::NONPOSITIVE)).is_unknown()
}

/// Choices of parameter values at which [`pole_on_a_region`] looks: four of
/// each kind (positive, negative, not real) of one parameter.
const POLE_SAMPLES: usize = 12;

/// Values of the parameters at which `candidate` is a pole of `expr`, when it
/// is one at two or more of the choices tried: a region then, not the single
/// values of the generic convention (`x − b` at `x = a`), in which the
/// parameters are taken at different magnitudes.  `√((1/a + 1)²)` is a zero of
/// `x − |1/a + 1|` for every real `a`, which the signs of `a` do not show.
/// Each zero is an exact one.
pub(super) fn pole_on_a_region(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    candidate: ExprId,
    cx: &SolveCx,
) -> Option<String> {
    if cx.conditional_roots_as_candidates() || arena.is_symbol_free(candidate) {
        return None;
    }
    let mut at_candidate: Vec<(ExprId, Option<FastValue>)> = Vec::new();
    let mut parameters: Vec<ExprId> = Vec::new();
    for base in parts_with_poles(arena, expr, var) {
        let v = crate::transforms::subs::subs(arena, base, var, candidate);
        let v = crate::transforms::eval::eval(arena, v);
        // (a polynomial or rational function is 0 on no region)
        let rational = crate::base::walk::post_order_ids(arena, v)
            .into_iter()
            .all(|id| {
                arena.is_symbol_free(id)
                    || match *arena.node(id) {
                        ExprNode::Symbol(_)
                        | ExprNode::Add(_)
                        | ExprNode::Mul(_)
                        | ExprNode::Neg(_)
                        | ExprNode::Exp(_) => true,
                        ExprNode::Pow(_, e) => arena.as_num(e).is_some_and(|q| q.is_integer()),
                        _ => false,
                    }
            });
        if rational {
            continue;
        }
        for s in crate::base::walk::free_symbols(arena, v) {
            if !parameters.contains(&s) {
                parameters.push(s);
            }
        }
        let fast = FastValue::of(arena, v, None).filter(|f| f.opaque.is_empty());
        at_candidate.push((v, fast));
    }
    if at_candidate.is_empty() || parameters.len() > MAX_SAMPLED_PARAMETERS {
        return None;
    }
    let mut pools: Vec<Vec<Vec<ExprId>>> = Vec::with_capacity(parameters.len());
    for (i, &p) in parameters.iter().enumerate() {
        let kinds = values_of_kinds(arena, p, i, cx);
        if kinds.is_empty() {
            return None;
        }
        pools.push(kinds);
    }
    let mut first: Option<Vec<ExprId>> = None;
    for k in 0..POLE_SAMPLES {
        let values = sample(&pools, k);
        let mut known: Vec<(ExprId, Complex64)> = Vec::with_capacity(values.len());
        for (&p, &v) in parameters.iter().zip(&values) {
            known.push((p, rational_complex(arena, v)?));
        }
        let pole = at_candidate.iter().any(|(v, fast)| {
            if let Some(f) = fast
                && f.at(arena, &known)
                    .is_none_or(|(z, size)| z.norm() * CANCELLATION > size)
            {
                return false;
            }
            let mut at = *v;
            for (&p, &value) in parameters.iter().zip(&values) {
                at = crate::transforms::subs::subs(arena, at, p, value);
            }
            let at = crate::transforms::eval::eval(arena, at);
            arena.is_zero_structural(at) || proved_zero_constant(arena, at)
        });
        if pole {
            match &first {
                None => first = Some(values),
                Some(at) if *at == values => {}
                Some(at) => return Some(shown_values(arena, &parameters, at)),
            }
        }
    }
    None
}

/// One choice of signs in [`by_signs`]: `(parameter, its stand-in)`.
struct SignCase(Vec<(ExprId, ExprId)>);

impl SignCase {
    /// `e` in this case, evaluated.
    fn of(&self, arena: &mut Arena, e: ExprId) -> ExprId {
        let mut e = e;
        for &(s, stand_in) in &self.0 {
            e = crate::transforms::subs::subs(arena, e, s, stand_in);
        }
        crate::transforms::eval::eval(arena, e)
    }
}

/// For which signs of the real parameters `split` is `holds` true?  `None`
/// without a parameter, with more than [`MAX_SPLIT_PARAMETERS`], or when a
/// case is not decided.  `avoid`: expressions whose symbols the stand-ins
/// must not meet.
fn by_signs(
    arena: &mut Arena,
    split: &[ExprId],
    avoid: &[ExprId],
    mut holds: impl FnMut(&mut Arena, &SignCase) -> Option<bool>,
) -> Option<RootFor> {
    if split.is_empty() || split.len() > MAX_SPLIT_PARAMETERS {
        return None;
    }
    // (a name for each parameter: two positive ones are not the same)
    let stand_ins: Vec<[ExprId; 2]> = (0..split.len())
        .map(|i| {
            [Props::POSITIVE, Props::NEGATIVE].map(|p| {
                let mut signed = Assumptions::default();
                signed.assert_true(p);
                arena.fresh_internal_symbol(&format!("__signed_{i}"), signed, avoid)
            })
        })
        .collect();
    let mut roots: Vec<usize> = Vec::new();
    let cases = 1usize << split.len();
    for mask in 0..cases {
        let case = SignCase(
            split
                .iter()
                .enumerate()
                .map(|(i, &s)| (s, stand_ins[i][(mask >> i) & 1]))
                .collect(),
        );
        if holds(arena, &case)? {
            roots.push(mask);
        }
    }
    if roots.len() == cases {
        return Some(RootFor::Every);
    }
    if roots.is_empty() {
        return Some(RootFor::None);
    }
    let zero = arena.zero;
    let has_sign = |arena: &mut Arena, i: usize, negative: bool| {
        if negative {
            arena.gt(zero, split[i])
        } else {
            arena.gt(split[i], zero)
        }
    };
    // the sign of one parameter, when it alone decides
    for i in 0..split.len() {
        for negative in [false, true] {
            if (0..cases).all(|m| roots.contains(&m) == ((m & (1 << i) != 0) == negative)) {
                return Some(RootFor::When(has_sign(arena, i, negative)));
            }
        }
    }
    let mut either: Vec<ExprId> = Vec::with_capacity(roots.len());
    for m in roots {
        let signs: Vec<ExprId> = (0..split.len())
            .map(|i| has_sign(arena, i, m & (1 << i) != 0))
            .collect();
        either.push(arena.and(&signs));
    }
    Some(RootFor::When(arena.or(&either)))
}

/// Is `candidate` off the poles of `expr` for every sign of the real
/// parameters?  `(x² − a²)/(x − |a|)` has the pole `a` for `a > 0` and the
/// root `a` for `a < 0`.  A denominator that is 0 at single values of the
/// parameters only (`x − b` at `x = a`) makes no pole: the generic
/// convention.  `Undecided` when there is nothing to ask.
pub(super) fn root_off_the_poles(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    candidate: ExprId,
    cx: &SolveCx,
) -> RootFor {
    if cx.conditional_roots_as_candidates() {
        return RootFor::Undecided;
    }
    let mut at_candidate: Vec<ExprId> = Vec::new();
    for base in parts_with_poles(arena, expr, var) {
        let v = crate::transforms::subs::subs(arena, base, var, candidate);
        let v = crate::transforms::eval::eval(arena, v);
        if !arena.is_symbol_free(v) {
            at_candidate.push(v);
        }
    }
    let mut split: Vec<ExprId> = Vec::new();
    if at_candidate.is_empty() {
        return RootFor::Undecided;
    }
    for &v in &at_candidate {
        for s in crate::base::walk::free_symbols(arena, v) {
            if !split.contains(&s) && sign_unknown(arena, s, var, cx) {
                split.push(s);
            }
        }
    }
    let mut avoid = at_candidate.clone();
    avoid.extend([candidate, var]);
    let off_the_poles = |arena: &mut Arena, case: &SignCase| {
        at_candidate.iter().all(|&v| {
            let v = case.of(arena, v);
            !arena.vanishes_identically(v)
        })
    };
    if split.is_empty() {
        return if off_the_poles(arena, &SignCase(Vec::new())) {
            RootFor::Every
        } else {
            RootFor::None
        };
    }
    by_signs(arena, &split, &avoid, |arena, case| {
        Some(off_the_poles(arena, case))
    })
    .unwrap_or(RootFor::Undecided)
}

/// The condition on the signs of the real operands `open` (`(c, f, _)`)
/// under which `fixed + π·Σ c·[f < 0] = 0`.  A choice of signs at which
/// that sum is no multiple of `2π` does not occur (see [`log_sum_root`]).
fn sign_condition(arena: &mut Arena, open: &[(Q, ExprId, bool)], fixed: &Angle) -> RootFor {
    let mut roots: Vec<usize> = Vec::new();
    let mut others: Vec<usize> = Vec::new();
    for mask in 0..(1usize << open.len()) {
        let mut sum = fixed.clone();
        for (i, (c, ..)) in open.iter().enumerate() {
            if mask & (1 << i) != 0 {
                sum.exact += c;
            }
        }
        match sum.whole_turns() {
            Some(m) if m.is_zero() => roots.push(mask),
            Some(_) => others.push(mask),
            None => {}
        }
    }
    if roots.is_empty() {
        return if others.is_empty() {
            RootFor::Undecided
        } else {
            RootFor::None
        };
    }
    if others.is_empty() {
        return RootFor::Every;
    }
    let zero = arena.zero;
    let has_sign = |arena: &mut Arena, i: usize, negative: bool| {
        let f = open[i].1;
        if negative {
            arena.gt(zero, f)
        } else {
            arena.gt(f, zero)
        }
    };
    // the sign of one operand, when it separates the two
    for i in 0..open.len() {
        for negative in [false, true] {
            let agrees = |m: &usize| (m & (1 << i) != 0) == negative;
            if roots.iter().all(agrees) && !others.iter().any(agrees) {
                return RootFor::When(has_sign(arena, i, negative));
            }
        }
    }
    let mut cases: Vec<ExprId> = Vec::with_capacity(roots.len());
    for m in roots {
        let signs: Vec<ExprId> = (0..open.len())
            .map(|i| has_sign(arena, i, m & (1 << i) != 0))
            .collect();
        cases.push(arena.and(&signs));
    }
    RootFor::When(arena.or(&cases))
}

/// For which values of its parameters is `rhs` a modulus, a nonnegative
/// real number (`|f| = rhs` has a solution)?
pub(super) fn modulus_condition(arena: &mut Arena, rhs: ExprId, cx: &SolveCx) -> RootFor {
    let mut cache = cx.parameter_cache(arena, rhs);
    if known(&mut cache, arena, rhs, Props::NONNEGATIVE) {
        return RootFor::Every;
    }
    match sign_by_assumptions(arena, rhs, cx) {
        SignSet::POSITIVE => return RootFor::Every,
        SignSet::NEGATIVE => return RootFor::None,
        _ => {}
    }
    // a positive value times a constant (`(−1 + i√3)·∛a/2` for `|x|³ = a`)
    if let Some(w) = constant_phase(arena, rhs) {
        let signs = part_signs(arena, w);
        if signs.certified() {
            return if signs.im.is_zero().is_true() && signs.re.is_positive().is_true() {
                RootFor::Every
            } else {
                RootFor::None
            };
        }
    }
    let zero = arena.zero;
    match Truth::from(cache.query(arena, rhs, Props::REAL)) {
        Truth::True => RootFor::When(arena.ge(rhs, zero)),
        Truth::False => RootFor::None,
        Truth::Unknown => {
            let re = arena.re(rhs);
            let re = crate::transforms::eval::eval(arena, re);
            let im = arena.im(rhs);
            let im = crate::transforms::eval::eval(arena, im);
            let real = arena.eq_(im, zero);
            let right = arena.ge(re, zero);
            RootFor::When(arena.and(&[real, right]))
        }
    }
}

/// Values tried for a parameter by [`failing_sample`]: `(numerator,
/// denominator)` of the magnitudes, small and large ones among ordinary
/// ones; the integers only for the parameters declared so (at an integer a
/// function of the parameter may have a pole or a zero: `Γ(y)`).
const MAGNITUDES: [(i64, i64); 14] = [
    (3, 7),
    (2, 1),
    (1, 40),
    (5, 1),
    (13, 9),
    (3, 1),
    (91, 3),
    (7, 8),
    (4, 1),
    (1, 5),
    (11, 2),
    (1, 1),
    (23, 10),
    (10, 1),
];

/// Arguments of the non-real values tried for a parameter that may be one:
/// `cos + i·sin` as Pythagorean pairs, one in each quadrant.
const DIRECTIONS: [(i64, i64, i64); 4] = [(4, 3, 5), (-5, 12, 13), (-8, -15, 17), (12, -5, 13)];

/// Non-real values tried for a parameter that may be one: each direction
/// at three magnitudes.
const NON_REAL_VALUES: usize = 12;

/// Most parameters for which [`failing_sample`] looks for values.
const MAX_SAMPLED_PARAMETERS: usize = 4;

/// Choices of values that [`failing_sample`] tries in `f64`: every
/// combination of the kinds (positive, negative, not real) of up to four
/// plain parameters (`3⁴ = 81`), and each of one with a dozen magnitudes.
/// One costs some microseconds.
const FAST_SAMPLES: usize = 96;

/// Choices tried where a part free of the unknown is a function that
/// [`fast_node`] does not know (`ζ(a)`): its value is taken from the
/// evaluator, some milliseconds each.
const OPAQUE_SAMPLES: usize = 8;

/// Choices tried where such a function holds the unknown: each is a
/// certified evaluation of the residual, which for a residual of 0 goes to
/// the full precision of the zero search (`polylog`: a tenth of a second).
const CERTIFIED_SAMPLES: usize = 4;

/// Certified evaluations spent on choices at which the `f64` residual is not
/// small without a proof that it is not 0 (a value on a branch cut).
const MAX_CONFIRMATIONS: usize = 4;

/// The terms of an `f64` residual may cancel to one in this many parts; a
/// larger residual is looked at with certified digits.  (The residuals of
/// false roots are of the size of the terms: another branch, another sign.)
const CANCELLATION: f64 = 1e6;

/// Values of the parameters, allowed by their assumptions, at which
/// `candidate` is in the domain of `var` and certainly fails `expr = 0`
/// ([`certainly_not_a_root`]), written for a message.  `None` when none of
/// the values tried is one, or there is nothing to ask: no parameter, or a
/// rational equation, whose roots solve it identically.
pub(super) fn failing_sample(
    arena: &mut Arena,
    expr: ExprId,
    var: ExprId,
    candidate: ExprId,
    cx: &SolveCx,
) -> Option<String> {
    if cx.conditional_roots_as_candidates() || is_rational_in(arena, expr, var) {
        return None;
    }
    let mut parameters: Vec<ExprId> = crate::base::walk::free_symbols(arena, expr);
    for s in crate::base::walk::free_symbols(arena, candidate) {
        if !parameters.contains(&s) {
            parameters.push(s);
        }
    }
    parameters.retain(|&s| s != var);
    if parameters.is_empty()
        || parameters.len() > MAX_SAMPLED_PARAMETERS
        || arena.facts(expr).has_binder()
        || arena.facts(candidate).has_binder()
    {
        return None;
    }
    // by kind: positive, negative, not real
    let mut pools: Vec<Vec<Vec<ExprId>>> = Vec::with_capacity(parameters.len());
    for (i, &p) in parameters.iter().enumerate() {
        let kinds = values_of_kinds(arena, p, i, cx);
        if kinds.is_empty() {
            return None;
        }
        pools.push(kinds);
    }
    let real_unknown = !cx.unknown_may_be_nonreal(arena, var);
    let fast = FastValue::of(arena, candidate, None).zip(FastValue::of(arena, expr, Some(var)));
    let samples = match &fast {
        Some((c, r)) if c.opaque.is_empty() && r.opaque.is_empty() => FAST_SAMPLES,
        Some(_) => OPAQUE_SAMPLES,
        None => CERTIFIED_SAMPLES,
    };
    // Infinite or undefined at the first choices, exactly: no root there
    // (`ln(−a/2 + √(a² + 2a + 1)/2 − 1/2)` is `ln 0` for every positive `a`,
    // and in `f64` the logarithm of a rounding error).  One with an infinity
    // in sight is dropped as such by `finalize_solutions`.
    if may_hide_an_infinity(arena, candidate) && !has_infinite_term(arena, candidate) {
        let valueless = (0..VALUELESS_SAMPLES).all(|k| {
            let mut at = candidate;
            for (&p, v) in parameters.iter().zip(sample(&pools, k)) {
                at = crate::transforms::subs::subs(arena, at, p, v);
            }
            let at = crate::transforms::eval::eval(arena, at);
            is_undefined_value(arena, at)
        });
        if valueless {
            return Some(shown_values(arena, &parameters, &sample(&pools, 0)));
        }
    }
    let mut confirmations = 0;
    for k in 0..samples {
        let values = sample(&pools, k);
        if let Some((candidate, residual)) = &fast {
            let mut known: Vec<(ExprId, Complex64)> = Vec::with_capacity(values.len() + 1);
            for (&p, &v) in parameters.iter().zip(&values) {
                known.push((p, rational_complex(arena, v)?));
            }
            let mut opaque_known = true;
            for &o in candidate.opaque.iter().chain(&residual.opaque) {
                if known.iter().any(|&(id, _)| id == o) {
                    continue;
                }
                let mut at = o;
                for (&p, &v) in parameters.iter().zip(&values) {
                    at = crate::transforms::subs::subs(arena, at, p, v);
                }
                let at = crate::transforms::eval::eval(arena, at);
                match crate::transforms::evalf::evalf_complex64(arena, at) {
                    Ok(z) => known.push((o, z)),
                    Err(_) => {
                        opaque_known = false;
                        break;
                    }
                }
            }
            if !opaque_known {
                continue;
            }
            // (no number: nothing to say)
            let Some((x, _)) = candidate.at(arena, &known) else {
                continue;
            };

            if real_unknown && !x.im.is_zero() {
                continue;
            }
            known.push((var, x));
            // (no number: an overflow, or a pole, where the candidate fails)
            if residual
                .at(arena, &known)
                .is_some_and(|(r, size)| r.norm() * CANCELLATION <= size)
            {
                continue;
            }
            if confirmations == MAX_CONFIRMATIONS {
                return None;
            }
            confirmations += 1;
        }
        let mut at_expr = expr;
        let mut at_candidate = candidate;
        for (&p, &v) in parameters.iter().zip(&values) {
            at_expr = crate::transforms::subs::subs(arena, at_expr, p, v);
            at_candidate = crate::transforms::subs::subs(arena, at_candidate, p, v);
        }
        let at_candidate = crate::transforms::eval::eval(arena, at_candidate);
        // (not in the domain of the unknown there: no root to refute)
        if is_undefined_value(arena, at_candidate)
            || Truth::from(assumptions_hold(arena, var, at_candidate)).is_false()
            || (real_unknown && part_signs(arena, at_candidate).nonreal())
        {
            continue;
        }
        if certainly_not_a_root(arena, at_expr, var, at_candidate) {
            return Some(shown_values(arena, &parameters, &values));
        }
    }
    None
}

/// Choices of parameter values at which [`failing_sample`] evaluates a
/// candidate exactly to see whether it is a number at all: a positive, a
/// negative and a complex parameter are among the first three.
const VALUELESS_SAMPLES: usize = 3;

/// Has `candidate` a logarithm, or a negative power, of a sum with
/// parameters and a root in it, which may be 0 without saying so?
fn may_hide_an_infinity(arena: &Arena, candidate: ExprId) -> bool {
    crate::base::walk::post_order_ids(arena, candidate)
        .into_iter()
        .any(|id| {
            let inner = match *arena.node(id) {
                ExprNode::Ln(b) => b,
                ExprNode::Pow(b, e) if arena.as_num(e).is_some_and(|q| q.is_negative()) => b,
                _ => return false,
            };
            let ids = crate::base::walk::post_order_ids(arena, inner);
            !arena.is_symbol_free(inner)
                && ids
                    .iter()
                    .any(|&i| matches!(arena.node(i), ExprNode::Add(_)))
                && ids.iter().any(|&i| match *arena.node(i) {
                    ExprNode::Abs(_) => true,
                    ExprNode::Pow(_, e) => arena.as_num(e).is_some_and(|q| !q.is_integer()),
                    _ => false,
                })
        })
}

/// `a = 3/7, b = -2/5`: values of the parameters for a message.
fn shown_values(arena: &Arena, parameters: &[ExprId], values: &[ExprId]) -> String {
    let shown: Vec<String> = parameters
        .iter()
        .zip(values)
        .map(|(&p, &v)| format!("{} = {}", arena.display(p), arena.display(v)))
        .collect();
    shown.join(", ")
}

/// Is `v` an integer?
fn is_integer(arena: &Arena, v: ExprId) -> bool {
    arena.as_num(v).is_some_and(|q| q.is_integer())
}

/// The `k`-th choice of values from `pools` (by parameter and kind): every
/// combination of kinds in turn, then the same with the next magnitudes (in
/// steps of another length for each parameter).
fn sample(pools: &[Vec<Vec<ExprId>>], k: usize) -> Vec<ExprId> {
    let combinations: usize = pools.iter().map(Vec::len).product();
    let round = k / combinations;
    let mut kind = k % combinations;
    pools
        .iter()
        .enumerate()
        .map(|(i, kinds)| {
            let pool = &kinds[kind % kinds.len()];
            kind /= kinds.len();
            pool[(round * (2 * i + 1) + round / pool.len() + i) % pool.len()]
        })
        .collect()
}

/// `v = p + q·i` (rational `p`, `q`, as [`values_of_kinds`] makes them) in `f64`.
fn rational_complex(arena: &Arena, v: ExprId) -> Option<Complex64> {
    crate::transforms::evalf::evalf_complex64(arena, v).ok()
}

/// An expression prepared for many evaluations in `f64` at values of its
/// symbols, without error bounds: [`failing_sample`] looks with it for the
/// values worth a certified evaluation, and nothing is decided by it.
struct FastValue {
    /// The nodes with symbols, children first, each with the places of its
    /// children in `order` or their values.
    order: Vec<(ExprId, Vec<Operand>)>,
    /// The nodes of functions [`fast_node`] does not know, whose values the
    /// caller gives like those of the symbols.
    opaque: Vec<ExprId>,
}

/// A child of a node of [`FastValue`].
enum Operand {
    /// The value of this node of the order.
    At(usize),
    /// A constant.
    Constant(Complex64),
}

impl FastValue {
    /// `None` when a function [`fast_node`] does not know holds `var`.
    fn of(arena: &Arena, e: ExprId, var: Option<ExprId>) -> Option<FastValue> {
        let mut place: rustc_hash::FxHashMap<ExprId, usize> = rustc_hash::FxHashMap::default();
        let mut order: Vec<(ExprId, Vec<Operand>)> = Vec::new();
        let mut opaque: Vec<ExprId> = Vec::new();
        if arena.is_symbol_free(e) {
            return None;
        }
        for id in crate::base::walk::post_order_ids(arena, e) {
            if arena.is_symbol_free(id) {
                continue;
            }
            if !fast_node_known(arena, id) {
                if var.is_some_and(|v| expr_contains_var(arena, id, v)) {
                    return None;
                }
                opaque.push(id);
                place.insert(id, order.len());
                order.push((id, Vec::new()));
                continue;
            }
            let mut operands = Vec::new();
            for c in arena.children(id) {
                operands.push(match place.get(&c) {
                    Some(&i) => Operand::At(i),
                    None => {
                        Operand::Constant(crate::transforms::evalf::evalf_complex64(arena, c).ok()?)
                    }
                });
            }
            place.insert(id, order.len());
            order.push((id, operands));
        }
        Some(FastValue { order, opaque })
    }

    /// The value at `known` (symbols and opaque nodes), and the size of its terms (the sum of their
    /// moduli for a sum, at least 1); `None` when it is not finite.
    fn at(&self, arena: &Arena, known: &[(ExprId, Complex64)]) -> Option<(Complex64, f64)> {
        let mut values: Vec<Complex64> = Vec::with_capacity(self.order.len());
        let mut size = 1.0;
        let mut args: Vec<Complex64> = Vec::new();
        for (id, operands) in &self.order {
            args.clear();
            args.extend(operands.iter().map(|o| match *o {
                Operand::At(i) => values[i],
                Operand::Constant(z) => z,
            }));
            let v = match arena.node(*id) {
                node if !args.is_empty() => fast_node(arena, node, &args)?,
                _ => known.iter().find(|(s, _)| s == id)?.1,
            };
            if !v.re.is_finite() || !v.im.is_finite() {
                return None;
            }
            size = if matches!(arena.node(*id), ExprNode::Add(_)) {
                args.iter().map(|z| z.norm()).sum::<f64>().max(1.0)
            } else {
                v.norm().max(1.0)
            };
            values.push(without_dust(v));
        }
        values.last().map(|&v| (v, size))
    }
}

/// `z` without a part that is rounding dust beside the other (an argument
/// on the negative axis is `π`, whatever the last bit of the imaginary part).
fn without_dust(z: Complex64) -> Complex64 {
    // (some hundred units of the last place)
    const PARTS: f64 = 1e13;
    let re = if z.re.abs() * PARTS <= z.im.abs() {
        0.0
    } else {
        z.re
    };
    let im = if z.im.abs() * PARTS <= z.re.abs() {
        0.0
    } else {
        z.im
    };
    // (`+ 0.0`: no negative zero)
    Complex64::new(re + 0.0, im + 0.0)
}

/// Does [`fast_node`] know the function of the node `id`?
fn fast_node_known(arena: &Arena, id: ExprId) -> bool {
    match arena.node(id) {
        ExprNode::Symbol(_)
        | ExprNode::Add(_)
        | ExprNode::Mul(_)
        | ExprNode::Neg(_)
        | ExprNode::Pow(..)
        | ExprNode::Exp(_)
        | ExprNode::Ln(_)
        | ExprNode::Sin(_)
        | ExprNode::Cos(_)
        | ExprNode::Tan(_)
        | ExprNode::Sinh(_)
        | ExprNode::Cosh(_)
        | ExprNode::Tanh(_)
        | ExprNode::Asin(_)
        | ExprNode::Acos(_)
        | ExprNode::Atan(_)
        | ExprNode::Asinh(_)
        | ExprNode::Acosh(_)
        | ExprNode::Atanh(_)
        | ExprNode::Abs(_)
        | ExprNode::LambertW(_) => true,
        ExprNode::Lib(crate::base::libfn::LibFn::LambertW, args) => match args[..] {
            [_] => true,
            [_, k] => k == arena.zero || k == arena.neg_one,
            _ => false,
        },
        _ => false,
    }
}

/// The value of a node at the values `z` of its children.
fn fast_node(arena: &Arena, node: &ExprNode, z: &[Complex64]) -> Option<Complex64> {
    let first = *z.first()?;
    Some(match node {
        ExprNode::Add(_) => z.iter().sum(),
        ExprNode::Mul(_) => z.iter().product(),
        ExprNode::Neg(_) => -first,
        ExprNode::Pow(_, e) => {
            let e_value = *z.get(1)?;
            match arena.as_num(*e).and_then(|q| {
                q.is_integer()
                    .then(|| num_traits::ToPrimitive::to_i32(&q.to_integer()))
                    .flatten()
            }) {
                Some(n) => first.powi(n),
                None if first.is_zero() => {
                    if e_value.re > 0.0 {
                        first
                    } else {
                        return None;
                    }
                }
                None => (first.ln() * e_value).exp(),
            }
        }
        ExprNode::Exp(_) => first.exp(),
        ExprNode::Ln(_) => first.ln(),
        ExprNode::Sin(_) => first.sin(),
        ExprNode::Cos(_) => first.cos(),
        ExprNode::Tan(_) => first.tan(),
        ExprNode::Sinh(_) => first.sinh(),
        ExprNode::Cosh(_) => first.cosh(),
        ExprNode::Tanh(_) => first.tanh(),
        ExprNode::Asin(_) => first.asin(),
        ExprNode::Acos(_) => first.acos(),
        ExprNode::Atan(_) => first.atan(),
        ExprNode::Asinh(_) => first.asinh(),
        ExprNode::Acosh(_) => first.acosh(),
        ExprNode::Atanh(_) => first.atanh(),
        ExprNode::Abs(_) => Complex64::new(first.norm(), 0.0),
        ExprNode::LambertW(_) => fast_lambert_w(first, false)?,
        ExprNode::Lib(crate::base::libfn::LibFn::LambertW, _) => {
            fast_lambert_w(first, z.get(1).is_some_and(|k| k.re < 0.0))?
        }
        _ => return None,
    })
}

/// `W₀(z)` or `W₋₁(z)` (`lower`) in `f64`: Halley's iteration from the
/// logarithms, or from the square root at the branch point (Corless et al.,
/// "On the Lambert W function", 1996, (4.20), (4.22), (5.9)).
fn fast_lambert_w(z: Complex64, lower: bool) -> Option<Complex64> {
    use std::f64::consts::{E, PI};
    // (cubic convergence: the last ones only move the last bits)
    const MAX_STEPS: usize = 12;
    if z.is_zero() {
        return (!lower).then_some(z);
    }
    let real_lower = lower && z.im.is_zero() && z.re < 0.0 && z.re >= -1.0 / E;
    let near_branch_point = (z + 1.0 / E).norm() < 0.3;
    let mut w = if near_branch_point && (!lower || z.im >= 0.0) {
        let p = (2.0 * (z * E + 1.0)).sqrt();
        if lower { -1.0 - p } else { -1.0 + p }
    } else if real_lower {
        let l = (-z.re).ln();
        Complex64::new(l - (-l).ln(), 0.0)
    } else if !lower && z.norm() < 1.0 {
        z / (1.0 + z)
    } else {
        let l = z.ln() - Complex64::new(0.0, if lower { 2.0 * PI } else { 0.0 });
        l - l.ln()
    };
    for _ in 0..MAX_STEPS {
        let e = w.exp();
        let f = w * e - z;
        let w1 = w + 1.0;
        if w1.is_zero() {
            break;
        }
        let next = w - f / (e * w1 - (w + 2.0) * f / (2.0 * w1));
        if !next.re.is_finite() || !next.im.is_finite() {
            return None;
        }
        if next == w {
            break;
        }
        w = next;
    }
    Some(w)
}

/// Fewest and most choices of values of [`parameter_samples`], and the
/// magnitudes for each combination of signs: a sum of a parameter and a number
/// changes its sign between a small and a large one (`|c + g|`); 32 are every
/// combination of the signs of five real ones.
const PARAMETER_SAMPLES: std::ops::RangeInclusive<usize> = 8..=32;
const MAGNITUDES_FOR_SIGNS: usize = 4;

/// Most parameters for which [`parameter_samples`] looks for values.
const MAX_VARIED_PARAMETERS: usize = 16;

/// Choices of values for `parameters` that their assumptions allow, from the
/// pools of [`failing_sample`]: every combination of signs in turn, a
/// parameter without assumptions taken real.  Empty when no value of the
/// pools is allowed for one of them, or there are more than
/// [`MAX_VARIED_PARAMETERS`].
pub(crate) fn parameter_samples(arena: &mut Arena, parameters: &[ExprId]) -> Vec<Vec<ExprId>> {
    if parameters.len() > MAX_VARIED_PARAMETERS {
        return Vec::new();
    }
    let cx = SolveCx::principal(Domain::Real);
    let mut pools: Vec<Vec<Vec<ExprId>>> = Vec::with_capacity(parameters.len());
    let mut combinations = 1usize;
    for (i, &p) in parameters.iter().enumerate() {
        let kinds = values_of_kinds(arena, p, i, &cx);
        if kinds.is_empty() {
            return Vec::new();
        }
        combinations = combinations.saturating_mul(kinds.len());
        pools.push(kinds);
    }
    let (fewest, most) = PARAMETER_SAMPLES.into_inner();
    let wanted = combinations.saturating_mul(MAGNITUDES_FOR_SIGNS);
    (0..wanted.clamp(fewest, most))
        .map(|k| sample(&pools, k))
        .collect()
}

/// The values [`failing_sample`] tries for the `i`-th parameter `p`, those
/// its assumptions allow, by kind (positive, negative, not real; kinds
/// without a value left out).  A parameter without assumptions is real
/// where the solve takes it so ([`Params::Real`]).
fn values_of_kinds(arena: &mut Arena, p: ExprId, i: usize, cx: &SolveCx) -> Vec<Vec<ExprId>> {
    let real = known(&mut cx.parameter_cache(arena, p), arena, p, Props::REAL);
    let mut kinds: Vec<Vec<ExprId>> = Vec::with_capacity(3);
    for negative in [false, true] {
        let mut pool = Vec::with_capacity(MAGNITUDES.len());
        for (n, d) in MAGNITUDES {
            let v = arena.rational(if negative { -n } else { n }, d);
            if Truth::from(assumptions_hold(arena, p, v)).is_true() {
                pool.push(v);
            }
        }
        if pool.iter().any(|&v| !is_integer(arena, v)) {
            pool.retain(|&v| !is_integer(arena, v));
        }
        // (the parameters start at different magnitudes: `a = b` is special)
        if !pool.is_empty() {
            let len = pool.len();
            pool.rotate_left((2 * i) % len);
            kinds.push(pool);
        }
    }
    if !real {
        let mut pool = Vec::with_capacity(NON_REAL_VALUES);
        for j in 0..NON_REAL_VALUES {
            let (c, s, r) = DIRECTIONS[j % DIRECTIONS.len()];
            // (steps of 5 through the 14 magnitudes)
            let (n, d) = MAGNITUDES[(5 * j + 2 * i) % MAGNITUDES.len()];
            let re = arena.rational(n * c, d * r);
            let im = arena.rational(n * s, d * r);
            let im = arena.mul(&[im, arena.i_unit]);
            let v = arena.add(&[re, im]);
            if Truth::from(assumptions_hold(arena, p, v)).is_true() {
                pool.push(v);
            }
        }
        if !pool.is_empty() {
            kinds.push(pool);
        }
    }
    kinds
}
