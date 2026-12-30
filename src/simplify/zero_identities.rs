//! Identities between values of functions, for the zero test and for
//! `simplify`: the one place that knows them.
//!
//! [`rewritten`] writes an expression with one representative of each
//! family of related values, so that the terms of an identity cancel as
//! polynomials and the exact tests of
//! [`identically_zero`](crate::simplify::identically_zero) see the zero:
//!
//! | Rewrite | Condition, proved before it is applied |
//! |---|---|
//! | `acos u = π/2 − asin u` (DLMF 4.23(iii)) | none: principal values on all of ℂ |
//! | `erfc u = 1 − erf u` (DLMF 7.2.2) | none |
//! | `f(−u) = −f(u)` for `asin`, `atan`, `erf` (DLMF 4.23.10, 4.23.12, 7.4.1) | none |
//! | `u! = Γ(u + 1)` | none (the definition) |
//! | `Γ(a + n) = a·(a + 1)⋯(a + n − 1)·Γ(a)` (DLMF 5.5.1) | `n` a positive integer: the difference of the two arguments, multiplied out; no factor `a + k` is 0 identically |
//! | `atan(1/u) = ±π/2 − atan u` (DLMF 4.24(ii)) | `u` (or its real part) proved positive, for `−` negative; `sign(u)·π/2 − atan u` for `u` proved real |
//! | `J`, `Y`, `I`, `K` of order `n + 1/2` in `sin`, `cos`, `sinh`, `cosh`, `exp` (DLMF 10.47(ii), 10.49, 10.2.3) | the order is such a number, and `u` is not 0 identically; the factor is `u^{−1/2}`, the principal power |
//! | `(p·w)^q = p^q·w^q` | `p` proved positive |
//!
//! Each is an identity wherever both sides have a value, so an expression
//! that becomes 0 is 0 at every point where it is defined: the reading of
//! [`Ex::query`](crate::api::expr::Ex::query) for expressions with symbols
//! (their *natural domain*).  `atan x + atan(1/x) − π/2` for `x ≥ 0` has no
//! value at 0 (`1/0`) and is 0 elsewhere; `Γ(x + 1) − x·Γ(x)` has none at
//! the poles.  Nothing is claimed from a number: where a condition is not
//! proved the values stay as they are, and a real `x` without a sign keeps
//! `atan x + atan(1/x) − π/2` undecided (it is `−π` for `x < 0`).
//!
//! `√(2/(πx))` is `√(2/π)·x^{−1/2}` for `x > 0` and its negative for `x < 0`:
//! the last rewrite of the table is what makes `J_{1/2}(x) − √(2/(πx))·sin
//! x` zero for a positive `x` and not for a real one.
//!
//! [`vanishes_by_parts`] is for sums of several identities between
//! constants: each part is a number (a rational multiple of `1`, `π` or
//! `π²`) that is read off its digits — a guess — and then **proved** by the
//! zero test of constants that the caller hands in.

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Signed, ToPrimitive, Zero};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::base::arena::Arena;
use crate::base::assumptions::{AssumptionCache, Props};
use crate::base::libfn::LibFn;
use crate::base::node::{ExprId, ExprNode};
use crate::base::numeric::Q;
use crate::base::truth::{SignSet, Truth};
use crate::base::walk;

/// Most distinct nodes of an expression that is looked at: the tests behind
/// it (`MAX_IDENTITY_SIZE`, `PROOF_NODES`) stop at 150 and 300.
const MAX_NODES: usize = 400;

/// Passes of [`rewritten`]: a pass applies the local rewrites or uses their
/// results (`x! → Γ(x + 1) → x·Γ(x)` takes two), and a value inside the
/// argument of another takes one more.
const MAX_PASSES: usize = 5;

/// Largest shift `n` of `Γ(a + n)` that is multiplied out: the product has
/// `n` factors, and with two symbols in `a` about `n²/2` terms.
const MAX_GAMMA_SHIFT: i64 = 32;

/// Largest `|n|` of a Bessel function of order `n + 1/2` that is written
/// out, as for the integer orders of the limit engine: `n + 1` terms.
const MAX_BESSEL_ORDER: i64 = 20;

/// Most distinct values of one family that are compared pair by pair.
const MAX_FAMILY: usize = 12;

/// Largest prime divided out of the radicand of a numeric radical; a
/// larger cofactor stays whole.
const MAX_RADICAL_PRIME: u64 = 1 << 10;

/// The order `n + 1/2` of a Bessel function as the odd number `2n + 1`.
fn half_integer_order(arena: &Arena, order: ExprId) -> Option<i64> {
    let q = arena.as_num(order)?;
    if *q.denom() != BigInt::from(2) {
        return None;
    }
    let k = q.numer().to_i64()?;
    (k.checked_abs()? <= 2 * MAX_BESSEL_ORDER + 1).then_some(k)
}

/// Is `id` a Bessel function of half-integer order that
/// [`half_integer_bessel`] writes out?
fn is_elementary_bessel(arena: &Arena, id: ExprId) -> bool {
    match arena.node(id) {
        ExprNode::Lib(LibFn::BesselJ | LibFn::BesselY | LibFn::BesselI | LibFn::BesselK, args) => {
            args.len() == 2 && half_integer_order(arena, args[0]).is_some()
        }
        _ => false,
    }
}

/// Could a rewrite of this module make terms of `e` cancel: two values of
/// one family in it, or a Bessel function of half-integer order?  One walk
/// that stops at [`MAX_NODES`] nodes (then `false`), so that a zero test may
/// ask it of every expression.  `false` too for an expression with an
/// infinity in it.
pub(crate) fn applies(arena: &Arena, e: ExprId) -> bool {
    let (mut acos, mut asin, mut atan, mut gamma, mut erf, mut erfc) = (0, 0, 0, 0, 0, 0);
    let mut bessel = false;
    let mut seen: FxHashSet<ExprId> = FxHashSet::default();
    let mut stack = vec![e];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if seen.len() > MAX_NODES {
            return false;
        }
        let node = arena.node(id);
        match node {
            ExprNode::Acos(_) => acos += 1,
            ExprNode::Asin(_) => asin += 1,
            ExprNode::Atan(_) => atan += 1,
            ExprNode::Gamma(_) | ExprNode::Factorial(_) => gamma += 1,
            ExprNode::Erf(_) => erf += 1,
            ExprNode::Erfc(_) => erfc += 1,
            ExprNode::Lib(..) => bessel |= is_elementary_bessel(arena, id),
            // The identities relate finite values: `J_{3/2}(∞/x)` is 0 for `x
            // > 0`, and its elementary form is `0·nan`.
            ExprNode::Infinity
            | ExprNode::NegInfinity
            | ExprNode::ComplexInfinity
            | ExprNode::NaN => return false,
            _ => {}
        }
        node.for_each_child(|c| stack.push(c));
    }
    bessel
        || atan >= 2
        || gamma >= 2
        || (acos >= 1 && acos + asin >= 2)
        || (erfc >= 1 && erf + erfc >= 2)
}

/// Could an identity of the hyperbolic functions make terms of `e` cancel:
/// two of them in it whose arguments share a symbol, and a power or a
/// product of them?  (Different `sinh(n·x)`, `cosh(n·x)`, `tanh(n·x)` are
/// linearly independent over the rational functions of `x`.)
pub(crate) fn has_hyperbolic_relation(arena: &Arena, e: ExprId) -> bool {
    let mut hyperbolic: FxHashSet<ExprId> = FxHashSet::default();
    let mut symbols: Vec<Vec<ExprId>> = Vec::new();
    let (mut pair, mut nonlinear) = (false, false);
    for id in walk::post_order_ids(arena, e) {
        let node = arena.node(id);
        if let ExprNode::Sinh(u) | ExprNode::Cosh(u) | ExprNode::Tanh(u) = node {
            let here = walk::free_symbols(arena, *u);
            pair |= symbols
                .iter()
                .any(|there| here.iter().any(|s| there.contains(s)));
            symbols.push(here);
            hyperbolic.insert(id);
            continue;
        }
        let mut held = 0usize;
        node.for_each_child(|c| held += usize::from(hyperbolic.contains(&c)));
        if held > 0 {
            hyperbolic.insert(id);
            nonlinear |= match node {
                ExprNode::Mul(_) => held >= 2,
                ExprNode::Pow(..) => true,
                _ => false,
            };
        }
    }
    pair && nonlinear
}

/// Could the symbol-free sum `e` be 0 by an identity that the exact tests
/// of [`constant_vanishes`](crate::simplify::identically_zero::constant_vanishes)
/// know: is there no value of a kind of its own in it?  One `polylog(3,
/// 1/2)`, one `erf 1` beside algebraic numbers cannot cancel; two values of
/// the same kind may.
pub(crate) fn may_cancel(arena: &Arena, e: ExprId) -> bool {
    let ExprNode::Add(terms) = arena.node(e) else {
        return false;
    };
    let mut kinds: FxHashMap<Kind, usize> = FxHashMap::default();
    for &t in terms {
        for (kind, _) in values_of_term(arena, t) {
            *kinds.entry(kind).or_default() += 1;
        }
    }
    !kinds.is_empty() && kinds.iter().all(|(&k, &n)| k != Kind::Other && n >= 2)
}

/// `e` with the rewrites of the module documentation applied wherever
/// their conditions are proved; `None` when nothing changes, when
/// [`applies`] says that nothing could cancel, or for an expression with an
/// unevaluated part.  Equal to `e` wherever both have a value.
///
/// `None` too unless each quantity that a rewrite takes for nonzero
/// ([`must_not_vanish`]) is proved not to be 0 for every value of the symbols,
/// by a certified value at a sample point.  `J_{3/2}(sin²x + cos²x − 1)` is 0
/// and its elementary form `0/0`; `Γ(a + 1) = 1` would become `0·Γ(a)`.
pub(crate) fn rewritten(arena: &mut Arena, e: ExprId) -> Option<ExprId> {
    if !applies(arena, e) || walk::has_unevaluated(arena, e) {
        return None;
    }
    // Only the elementary forms of the Bessel functions bring radicals that
    // must be compared with those of the expression.
    let radicals = walk::post_order_ids(arena, e)
        .into_iter()
        .any(|id| is_elementary_bessel(arena, id));
    let mut current = e;
    let mut nonzero: Vec<ExprId> = Vec::new();
    for _ in 0..MAX_PASSES {
        let order = walk::post_order_ids(arena, current);
        if order.len() > 4 * MAX_NODES {
            return None;
        }
        let mut related = shifted_gammas(arena, &order);
        for q in must_not_vanish(arena, &order, &related) {
            if !nonzero.contains(&q) {
                nonzero.push(q);
            }
        }
        related.extend(reciprocal_atans(arena, &order));
        let mut cache: FxHashMap<ExprId, ExprId> = FxHashMap::default();
        for &id in &order {
            let new = match related.get(&id) {
                Some(&r) => r,
                None => {
                    let node = walk::rebuild_with_cache(arena, id, &cache);
                    local_rewrite(arena, node, radicals).unwrap_or(node)
                }
            };
            cache.insert(id, new);
        }
        let next = cache.get(&current).copied().unwrap_or(current);
        if next == current {
            break;
        }
        current = next;
    }
    if current == e || !nonzero.into_iter().all(|q| not_identically_zero(arena, q)) {
        return None;
    }
    Some(current)
}

/// The quantities that the rewrites of a pass take for nonzero: the argument
/// of a Bessel function of `order` that is written out (divided by), and the
/// factors `a + k` of the `shifted` gamma functions.  Where one is 0 only at
/// some points, both sides are continuous there or have no value; where it is
/// 0 everywhere there are no points around to argue from.
fn must_not_vanish(
    arena: &Arena,
    order: &[ExprId],
    shifted: &FxHashMap<ExprId, ExprId>,
) -> Vec<ExprId> {
    let mut out: Vec<ExprId> = Vec::new();
    for &id in order {
        if let Some(&product) = shifted.get(&id) {
            if let ExprNode::Mul(factors) = arena.node(product) {
                out.extend(
                    factors
                        .iter()
                        .filter(|&&f| !matches!(arena.node(f), ExprNode::Gamma(_))),
                );
            }
        } else if is_elementary_bessel(arena, id)
            && let ExprNode::Lib(_, args) = arena.node(id)
        {
            out.extend(args.get(1));
        }
    }
    out
}

/// Is `q` proved not to be 0 for every value of its symbols (a constant: not
/// to be 0)?  A certified nonzero value at a sample point is such a proof.
fn not_identically_zero(arena: &mut Arena, q: ExprId) -> bool {
    if let Some(value) = arena.as_num(q) {
        return !value.is_zero();
    }
    matches!(arena.node(q), ExprNode::Symbol(..))
        || !crate::base::canon::costly_to_evaluate(arena, q)
            && crate::simplify::identically_zero::nonzero_at_a_sample(arena, q)
}

/// The rewrites that look at one node.
fn local_rewrite(arena: &mut Arena, id: ExprId, radicals: bool) -> Option<ExprId> {
    match arena.node(id).clone() {
        ExprNode::Acos(u) => {
            let u = crate::transforms::expand::expand(arena, u);
            let half = arena.rational(1, 2);
            let quarter_turn = arena.mul(&[half, arena.pi]);
            let asin = arena.asin(u);
            Some(arena.sub(quarter_turn, asin))
        }
        ExprNode::Erfc(u) => {
            let u = crate::transforms::expand::expand(arena, u);
            let erf = arena.erf(u);
            Some(arena.sub(arena.one, erf))
        }
        ExprNode::Asin(u) | ExprNode::Atan(u) | ExprNode::Erf(u) => {
            // One form for equal arguments: multiplied out, without a sign.
            let expanded = crate::transforms::expand::expand(arena, u);
            let (c, _) = arena.as_coeff_term(expanded);
            let negative = c.is_negative() && arena.as_num(expanded).is_none();
            if !negative && expanded == u {
                return None;
            }
            let u = if negative {
                arena.neg(expanded)
            } else {
                expanded
            };
            let value = match arena.node(id) {
                ExprNode::Asin(_) => arena.asin(u),
                ExprNode::Atan(_) => arena.atan(u),
                _ => arena.erf(u),
            };
            Some(if negative { arena.neg(value) } else { value })
        }
        ExprNode::Factorial(u) => {
            let next = arena.add(&[u, arena.one]);
            Some(arena.gamma(next))
        }
        ExprNode::Lib(f, args) if args.len() == 2 => {
            let k = half_integer_order(arena, args[0])?;
            half_integer_bessel(arena, f, k, args[1])
        }
        ExprNode::Pow(base, exponent) if radicals => {
            let q = arena.as_num(exponent)?.clone();
            if q.is_integer() {
                return None;
            }
            split_power(arena, base, &q)
        }
        _ => None,
    }
}

/// The distinct arguments of the nodes of `order` that `select` picks, with
/// those nodes; empty for fewer than two or more than [`MAX_FAMILY`].
fn family(
    arena: &Arena,
    order: &[ExprId],
    select: impl Fn(&ExprNode) -> Option<ExprId>,
) -> Vec<(ExprId, ExprId)> {
    let members: Vec<(ExprId, ExprId)> = order
        .iter()
        .filter_map(|&id| select(arena.node(id)).map(|a| (id, a)))
        .collect();
    if (2..=MAX_FAMILY).contains(&members.len()) {
        members
    } else {
        Vec::new()
    }
}

/// `Γ(a + n)` for the gamma functions among `order` whose arguments differ
/// from the smallest one `a` of their group by a positive integer `n ≤`
/// [`MAX_GAMMA_SHIFT`]: `a·(a + 1)⋯(a + n − 1)·Γ(a)`.
///
/// `Γ(a)` itself stands in the expression.  Where it has a pole the
/// expression has no value, or has it as a denominator (`1/Γ(a) = 0`), and
/// then the value is the limit of the values around it: both sides are
/// meromorphic, so the identity keeps every value there is.
fn shifted_gammas(arena: &mut Arena, order: &[ExprId]) -> FxHashMap<ExprId, ExprId> {
    let members = family(arena, order, |n| match n {
        ExprNode::Gamma(a) => Some(*a),
        _ => None,
    });
    // (an argument, the members with their arguments and distances from it).
    type Group = (ExprId, Vec<(ExprId, ExprId, i64)>);
    let mut groups: Vec<Group> = Vec::new();
    for (id, a) in members {
        let mut placed = false;
        for (first, group) in &mut groups {
            let d = arena.sub(a, *first);
            let d = crate::transforms::expand::expand(arena, d);
            let shift = arena
                .as_num(d)
                .filter(|q| q.is_integer())
                .and_then(|q| q.to_integer().to_i64())
                .filter(|n| n.abs() <= MAX_GAMMA_SHIFT);
            if let Some(n) = shift {
                group.push((id, a, n));
                placed = true;
                break;
            }
        }
        if !placed {
            groups.push((a, vec![(id, a, 0)]));
        }
    }
    let mut out = FxHashMap::default();
    for (_, group) in groups {
        let Some(&(kept, a, low)) = group.iter().min_by_key(|member| member.2) else {
            continue;
        };
        for (id, _, n) in group {
            let n = n - low;
            if id == kept || n > MAX_GAMMA_SHIFT {
                continue;
            }
            let mut factors = vec![kept];
            for k in 0..n {
                let k = arena.int(k);
                factors.push(arena.add(&[a, k]));
            }
            out.insert(id, arena.mul(&factors));
        }
    }
    out
}

/// `atan w` for the arctangents among `order` whose argument is `±1/v` for
/// the argument `v` of a simpler one: `±(s·π/2 − atan v)`, where `s` is the
/// proved sign of `v` ([`quarter_turns`]).  Nothing for a `v` whose sign is
/// open.
fn reciprocal_atans(arena: &mut Arena, order: &[ExprId]) -> FxHashMap<ExprId, ExprId> {
    let mut members = family(arena, order, |n| match n {
        ExprNode::Atan(a) => Some(*a),
        _ => None,
    });
    members.sort_by(|a, b| {
        let ops = |id| crate::simplify::simplify_engine::count_ops(arena, id);
        ops(a.1)
            .cmp(&ops(b.1))
            .then_with(|| arena.canonical_cmp(a.1, b.1))
    });
    let mut out: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    for (i, &(kept, v)) in members.iter().enumerate() {
        if out.contains_key(&kept) {
            continue;
        }
        let mut turns: Option<Option<ExprId>> = None;
        for &(id, w) in &members[i + 1..] {
            if out.contains_key(&id) {
                continue;
            }
            let product = arena.mul(&[v, w]);
            let negative = if differs_by_nothing(arena, product, arena.one) {
                false
            } else if differs_by_nothing(arena, product, arena.neg_one) {
                true
            } else {
                continue;
            };
            let Some(turn) = *turns.get_or_insert_with(|| quarter_turns(arena, v)) else {
                break;
            };
            let value = arena.sub(turn, kept);
            out.insert(id, if negative { arena.neg(value) } else { value });
        }
    }
    out
}

/// Is `a − b` zero as a rational function of its generators, with the
/// exponentials related (`e^x·e^{−x} = 1`)?
fn differs_by_nothing(arena: &mut Arena, a: ExprId, b: ExprId) -> bool {
    if a == b {
        return true;
    }
    let d = arena.sub(a, b);
    if arena.is_zero_structural(d) {
        return true;
    }
    if arena.as_num(d).is_some() {
        return false;
    }
    crate::simplify::ratsimp::vanishes_as_rational_function(arena, d)
        || crate::simplify::identically_zero::vanishes_in_exponentials(arena, d)
}

/// `atan v + atan(1/v)`: `π/2` for a `v` with a positive real part, `−π/2`
/// for a negative one, `sign(v)·π/2` for a real `v` (`v ≠ 0`, since `1/v` is
/// there); `None` when none of these is proved.  On the imaginary axis the
/// sum depends on `|v|`.
fn quarter_turns(arena: &mut Arena, v: ExprId) -> Option<ExprId> {
    let half = arena.rational(1, 2);
    let quarter_turn = arena.mul(&[half, arena.pi]);
    let sign = proved_sign(arena, v);
    // `v = 0` is outside the domain of `atan(1/v)`: `v ≥ 0` is `v > 0`.
    let sign = if sign.is_real().is_true() {
        sign.intersect(SignSet::NONZERO_REAL)
    } else {
        let re = arena.re(v);
        let re = crate::transforms::eval::eval(arena, re);
        let part = proved_sign(arena, re);
        if part.is_positive().is_true() || part.is_negative().is_true() {
            part
        } else {
            return None;
        }
    };
    if sign.is_positive().is_true() {
        Some(quarter_turn)
    } else if sign.is_negative().is_true() {
        Some(arena.neg(quarter_turn))
    } else {
        let s = arena.sign(v);
        Some(arena.mul(&[s, quarter_turn]))
    }
}

/// The signs that the declared facts (for a constant, its certified value)
/// leave to `v` where it is defined.
fn proved_sign(arena: &mut Arena, v: ExprId) -> SignSet {
    if let Some(q) = arena.as_num(v) {
        return if q.is_zero() {
            SignSet::ZERO
        } else if q.is_positive() {
            SignSet::POSITIVE
        } else {
            SignSet::NEGATIVE
        };
    }
    let constant = arena
        .is_symbol_free(v)
        .then(|| crate::transforms::eval::constant_facts(arena, v));
    let mut rules = AssumptionCache::new();
    let mut holds = |p: Props| {
        Truth::from(match &constant {
            Some(facts) => facts.query(p),
            None => rules.query(arena, v, p),
        })
        .is_true()
    };
    [
        (Props::POSITIVE, SignSet::POSITIVE),
        (Props::NEGATIVE, SignSet::NEGATIVE),
        (Props::NONNEGATIVE, SignSet::NONNEGATIVE),
        (Props::NONPOSITIVE, SignSet::NONPOSITIVE),
        (Props::REAL, SignSet::REAL),
    ]
    .into_iter()
    .find_map(|(p, s)| holds(p).then_some(s))
    .unwrap_or(SignSet::UNKNOWN)
}

/// A polynomial in `1/z` by its coefficients.
type InReciprocal = Vec<BigInt>;

/// `α·k·(1/z)·a + β·b` for the recurrences of the Bessel functions.
fn recurrence(a: &InReciprocal, alpha_k: i64, b: &InReciprocal, beta: i64) -> InReciprocal {
    let mut out = vec![BigInt::zero(); (a.len() + 1).max(b.len())];
    for (i, c) in a.iter().enumerate() {
        out[i + 1] += c * alpha_k;
    }
    for (i, c) in b.iter().enumerate() {
        out[i] += c * beta;
    }
    out
}

/// The coefficients `(S, C)` of the pair of functions that the orders `1/2`
/// and `−1/2` are, for the order `k/2` (`k` odd), by the recurrence
/// `F_{ν±1} = α·(2ν/z)·F_ν + β·F_{ν∓1}`, `(α, β)` given for each direction.
fn ladder(k: i64, up: (i64, i64), down: (i64, i64)) -> (InReciprocal, InReciprocal) {
    let first = (vec![BigInt::one()], vec![BigInt::zero()]);
    let second = (vec![BigInt::zero()], vec![BigInt::one()]);
    let (step, (alpha, beta), mut behind, mut here) = if k > 0 {
        (2, up, second, first)
    } else {
        (-2, down, first, second)
    };
    let mut j = k.signum();
    while j != k {
        let ahead = (
            recurrence(&here.0, alpha * j, &behind.0, beta),
            recurrence(&here.1, alpha * j, &behind.1, beta),
        );
        (behind, here) = (here, ahead);
        j += step;
    }
    here
}

/// The Bessel function `f` of order `k/2` (`k` odd) at `z` in elementary
/// functions.  With `t = 1/z` and `r = √(2/π)·z^{−1/2}` (the principal
/// power):
///
/// - `J_{1/2} = r·sin z`, `J_{−1/2} = r·cos z`, `J_{ν+1} = 2νt·J_ν − J_{ν−1}`
///   (DLMF 10.16.1, 10.6.1);
/// - `Y_{n+1/2} = (−1)^{n+1}·J_{−n−1/2}` (10.2.3 with `cos νπ = 0`);
/// - `I_{1/2} = r·sinh z`, `I_{−1/2} = r·cosh z`, `I_{ν+1} = I_{ν−1} −
///   2νt·I_ν` (10.39.1, 10.29.1);
/// - `K_{±1/2} = (π/2)·r·e^{−z}`, `K_{ν+1} = K_{ν−1} + 2νt·K_ν`, `K_{−ν} =
///   K_ν` (10.39.2, 10.29.1, 10.27.3).
///
/// All of them hold on the whole plane cut along `(−∞, 0]`, and on the cut
/// for the principal values: each side is `z^{−1/2}` times a function
/// without a branch.  `None` for another function.
fn half_integer_bessel(arena: &mut Arena, f: LibFn, k: i64, z: ExprId) -> Option<ExprId> {
    let two = arena.int(2);
    let (half, minus_half) = (arena.rational(1, 2), arena.rational(-1, 2));
    let mut front = vec![arena.pow(z, minus_half)];
    let (first, second, (s, c)) = match f {
        LibFn::BesselJ => (arena.sin(z), arena.cos(z), ladder(k, (1, -1), (1, -1))),
        LibFn::BesselY => {
            // k = 2n + 1: (−1)^{n+1} is −1 for an even n.
            let n = (k - 1) / 2;
            front.push(arena.int(if n.is_even() { -1 } else { 1 }));
            (arena.sin(z), arena.cos(z), ladder(-k, (1, -1), (1, -1)))
        }
        LibFn::BesselI => (arena.sinh(z), arena.cosh(z), ladder(k, (-1, 1), (1, 1))),
        LibFn::BesselK => {
            let m = arena.neg(z);
            let e = arena.exp(m);
            (e, e, ladder(k.abs(), (1, 1), (1, 1)))
        }
        _ => return None,
    };
    if f == LibFn::BesselK {
        front.push(arena.pow(arena.pi, half));
        front.push(arena.pow(two, minus_half));
    } else {
        front.push(arena.pow(two, half));
        front.push(arena.pow(arena.pi, minus_half));
    }
    let mut terms: Vec<ExprId> = Vec::new();
    for (function, coefficients) in [(first, s), (second, c)] {
        for (i, c) in coefficients.into_iter().enumerate() {
            if c.is_zero() {
                continue;
            }
            let c = arena.big_int(c);
            let power = arena.int(-i64::try_from(i).ok()?);
            let power = arena.pow(z, power);
            terms.push(arena.mul(&[c, power, function]));
        }
    }
    front.push(arena.add(&terms));
    Some(arena.mul(&front))
}

/// `base^q` for a `q` that is not an integer, with what is proved positive
/// or negative taken out of the base: `(p·w)^q = p^q·w^q` for `p > 0`, a
/// positive rational by its prime factors, `(p^n)^q = p^{nq}` for `p > 0`,
/// `b^q = (−1)^q·(−b)^q` for `b < 0`.  Identities of the principal power
/// (`arg` is unchanged by a positive factor, and is `π` for `b < 0`).
/// `None` when nothing comes out.
fn split_power(arena: &mut Arena, base: ExprId, q: &Q) -> Option<ExprId> {
    let factors: Vec<ExprId> = match arena.node(base) {
        ExprNode::Mul(fs) => fs.to_vec(),
        ExprNode::Neg(b) => vec![arena.neg_one, *b],
        _ => vec![base],
    };
    let mut out: Vec<ExprId> = Vec::new();
    let mut rest: Vec<ExprId> = Vec::new();
    let mut negative = false;
    for f in factors {
        // f = b^n: for an odd `n` of the sign of `b`.
        let (b, n) = match *arena.node(f) {
            ExprNode::Pow(b, n) if arena.as_num(n).is_some_and(Q::is_integer) => (b, n),
            _ => (f, arena.one),
        };
        let n = arena.as_num(n).cloned().unwrap_or_else(Q::one);
        let sign = proved_sign(arena, b);
        let magnitude = if sign.is_positive().is_true() {
            b
        } else if sign.is_negative().is_true() {
            negative ^= n.numer().is_odd();
            arena.neg(b)
        } else {
            // An even power of a real number is positive.
            if proved_sign(arena, f).is_positive().is_true() {
                let q = arena.num_ratio(q.clone());
                out.push(arena.pow(f, q));
            } else {
                rest.push(f);
            }
            continue;
        };
        out.push(positive_power(arena, magnitude, &(n * q)));
    }
    if out.is_empty() {
        return None;
    }
    if negative {
        rest.push(arena.neg_one);
    }
    if !rest.is_empty() {
        let rest = arena.mul(&rest);
        let q = arena.num_ratio(q.clone());
        out.push(arena.pow(rest, q));
    }
    Some(arena.mul(&out))
}

/// `p^q` for a `p` proved positive, a rational by its prime factors.
fn positive_power(arena: &mut Arena, p: ExprId, q: &Q) -> ExprId {
    let Some(value) = arena.as_num(p).cloned() else {
        let q = arena.num_ratio(q.clone());
        return arena.pow(p, q);
    };
    let mut factors: Vec<ExprId> = Vec::new();
    for (n, sign) in [(value.numer(), 1i64), (value.denom(), -1i64)] {
        for (prime, e) in small_primes(n) {
            let exponent = arena.num_ratio(q * Q::from_integer(BigInt::from(sign * e)));
            let prime = arena.big_int(prime);
            factors.push(arena.pow(prime, exponent));
        }
    }
    arena.mul(&factors)
}

/// The positive integer `n` as powers of primes up to
/// [`MAX_RADICAL_PRIME`] and one cofactor.
fn small_primes(n: &BigInt) -> Vec<(BigInt, i64)> {
    let mut out: Vec<(BigInt, i64)> = Vec::new();
    let mut n = n.clone();
    for d in 2..=MAX_RADICAL_PRIME {
        let d = BigInt::from(d);
        if &d * &d > n {
            break;
        }
        let mut e = 0;
        while n.is_multiple_of(&d) {
            n /= &d;
            e += 1;
        }
        if e > 0 {
            out.push((d, e));
        }
    }
    if !n.is_one() {
        out.push((n, 1));
    }
    out
}

/// Is `e`, a result of [`rewritten`], 0 by exact arithmetic: as a rational
/// function of its generators with the exponentials related, or — with a
/// radical in it — once its numerator is multiplied out (which joins the
/// powers of one radical: `x^{1/2}·x^{1/2}/x = 1`)?  `false` proves nothing.
pub(crate) fn reduces_to_zero(arena: &mut Arena, e: ExprId) -> bool {
    use crate::simplify::identically_zero::vanishes_in_exponentials;
    if arena.is_zero_structural(e) || vanishes_in_exponentials(arena, e) {
        return true;
    }
    let radical = walk::post_order_ids(arena, e).into_iter().any(|id| {
        matches!(arena.node(id), ExprNode::Pow(_, q)
            if arena.as_num(*q).is_some_and(|q| !q.is_integer()))
    });
    if !radical || arena.tree_size_capped(e, MAX_NODES) >= MAX_NODES {
        return false;
    }
    let (mut n, _) = crate::poly::polybridge::fraction_parts(arena, e);
    // A radicand that is a sum comes out of its radicals as a factor, to be
    // multiplied out in turn.
    for _ in 0..3 {
        let next = crate::transforms::expand::expand(arena, n);
        if arena.is_zero_structural(next) {
            return true;
        }
        if next == n {
            break;
        }
        n = next;
    }
    vanishes_in_exponentials(arena, n)
}

/// `e` with each `tanh(n·u)`, `2 ≤ n ≤ 6`, whose `tanh u` also stands in it
/// written as a rational function of `tanh u`, as one fraction:
/// `tanh((n + 1)u) = (tanh nu + tanh u)/(1 + tanh nu·tanh u)` (DLMF
/// 4.35.3), an identity on all of ℂ.  `None` when there is no such pair.
pub(crate) fn tanh_multiples_reduced(arena: &mut Arena, e: ExprId) -> Option<ExprId> {
    let order = walk::post_order_ids(arena, e);
    if order.len() > MAX_NODES {
        return None;
    }
    let members = family(arena, &order, |n| match n {
        ExprNode::Tanh(a) => Some(*a),
        _ => None,
    });
    let mut related: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    for &(id, a) in &members {
        for &(base, u) in &members {
            let ratio = arena.div(a, u);
            let multiple = arena
                .as_num(ratio)
                .filter(|q| q.is_integer())
                .and_then(|q| q.to_integer().to_i64())
                .filter(|n| (2..=6).contains(n));
            let Some(n) = multiple else { continue };
            // (P, Q) with tanh(nu) = P/Q: P' = P + tQ, Q' = Q + tP.
            let t = base;
            let (mut p, mut q) = (t, arena.one);
            for _ in 1..n {
                let (tq, tp) = (arena.mul(&[t, q]), arena.mul(&[t, p]));
                let (sum, den) = (arena.add(&[p, tq]), arena.add(&[q, tp]));
                p = crate::transforms::expand::expand(arena, sum);
                q = crate::transforms::expand::expand(arena, den);
            }
            related.insert(id, arena.div(p, q));
            break;
        }
    }
    if related.is_empty() {
        return None;
    }
    // A base that is itself a multiple (`tanh 4u` next to `tanh 2u`, `tanh
    // u`) is left to the next round of `simplify`.
    let mut cache: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    for &id in &order {
        let new = match related.get(&id) {
            Some(&r) => r,
            None => walk::rebuild_with_cache(arena, id, &cache),
        };
        cache.insert(id, new);
    }
    let r = cache.get(&e).copied()?;
    Some(crate::simplify::ratsimp::ratsimp(arena, r))
}

// ── Sums of identities between constants ──────────────────────────────────

/// Largest denominator of a rational number read off the digits of a
/// constant ([`rational_near`]).
const RECOGNISED_DENOMINATOR: i64 = 1_000;

/// Most terms of a sum that [`vanishes_by_parts`] divides.
const MAX_PART_TERMS: usize = 40;

/// Most distinct nodes of a constant with a nested radical that is asked of
/// the exact zero tests (`√(3 + 2√2) − 1 − √2` has 10).
const MAX_NESTED_RADICAL_NODES: usize = 24;

/// Is the constant `e` an algebraic number whose exact zero test may take
/// long: more than [`MAX_NESTED_RADICAL_NODES`] nodes with a radical of a
/// sum, a product or a radical in them?  The test works in a tower of
/// extensions of a cyclotomic field, and its cost is not bounded by the size
/// of the number: 30 s for a sum of the roots of a quartic over `ℚ(√2, √3,
/// i)`, which `simplify` meets inside the root formulas.
pub(crate) fn has_costly_radicals(arena: &Arena, e: ExprId) -> bool {
    let order = walk::post_order_ids(arena, e);
    order.len() > MAX_NESTED_RADICAL_NODES
        && order.into_iter().any(|id| match arena.node(id) {
            ExprNode::Pow(b, q) => {
                arena.as_num(*q).is_some_and(|q| !q.is_integer())
                    && matches!(
                        arena.node(*b),
                        ExprNode::Add(_) | ExprNode::Mul(_) | ExprNode::Pow(..)
                    )
            }
            _ => false,
        })
}

/// The rational `p/q` with the smallest `0 < q ≤` [`RECOGNISED_DENOMINATOR`]
/// that lies within `10⁻⁹` of `v`, when `|v| < 10⁹`: a guess at what a
/// constant is, to be proved by its caller.  Exact arithmetic: the simplest
/// number of the interval `[v − 10⁻⁹, v + 10⁻⁹]`, by its continued fraction
/// (a few steps; up to 0.61 every denominator was tried, 10 ms a guess).
pub(crate) fn rational_near(v: &Q) -> Option<Q> {
    let bound = Q::from_integer(BigInt::from(1_000_000_000));
    if v.abs() >= bound {
        return None;
    }
    let largest = BigInt::from(RECOGNISED_DENOMINATOR);
    let tolerance = bound.recip();
    let (mut low, mut high) = (v - &tolerance, v + &tolerance);
    // The convergents p/q of the partial quotients found so far.
    let (mut p, mut p_before) = (BigInt::one(), BigInt::zero());
    let (mut q, mut q_before) = (BigInt::zero(), BigInt::one());
    loop {
        // The smallest integer of the interval ends the fraction; without
        // one both ends have the same integer part, and what is left is the
        // interval of the reciprocals of their fractional parts.
        let ceiling = low.ceil();
        let last = ceiling <= high;
        let c = if last { ceiling } else { low.floor() };
        let next = c.to_integer() * &p + &p_before;
        (p_before, p) = (p, next);
        let next = c.to_integer() * &q + &q_before;
        (q_before, q) = (q, next);
        if q > largest {
            return None;
        }
        if last {
            return Some(Q::new(p, q));
        }
        (low, high) = ((high - &c).recip(), (low - &c).recip());
    }
}

/// The zero test of constants that the sums below are proved with: `true`
/// only for a proof.
pub(crate) type ProvedZero<'a> = &'a mut dyn FnMut(&mut Arena, ExprId) -> bool;

/// The number `r`, `r·π` or `r·π²` (`r` rational) that the symbol-free
/// constant `c` is **proved** to be: `r` is read off twelve certified digits
/// ([`rational_near`], a guess) and the difference is proved zero by `zero`.
fn recognised(arena: &mut Arena, c: ExprId, zero: ProvedZero) -> Option<ExprId> {
    if has_costly_radicals(arena, c) {
        return None;
    }
    let digits = crate::transforms::evalf::const_value(arena, c, 12)
        .ok()
        .and_then(|v| v.re_decimal())
        .and_then(|d| d.to_ratio(18))?;
    // π to 20 digits: beyond the tolerance of the guess.
    let pi = Q::new(
        BigInt::from(314_159_265_358_979_323_846_i128),
        BigInt::from(100_000_000_000_000_000_000_i128),
    );
    let mut scaled = digits;
    for power in 0..3i64 {
        if let Some(near) = rational_near(&scaled) {
            let number = arena.num_ratio(near);
            let power = arena.int(power);
            let unit = arena.pow(arena.pi, power);
            let value = arena.mul(&[number, unit]);
            let d = arena.sub(c, value);
            if arena.is_zero_structural(d) || zero(arena, d) {
                return Some(value);
            }
        }
        scaled /= &pi;
    }
    None
}

/// The kinds of values between which identities of constants hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    /// Radicals of rationals, `sin`, `cos`, `tan` at rational multiples of
    /// `π`, algebraic roots.
    Algebraic,
    /// `exp`, `e`, `sin`, `sinh`, … at any other argument, and the Bessel
    /// functions that are made of them.
    Exponential,
    InverseTrigonometric,
    /// `ln` and the inverse hyperbolic functions.
    Logarithmic,
    /// `Γ`, the factorial, the beta function, and the algebraic multiples
    /// of powers of `π` that their products are.
    Gamma,
    Error,
    Other,
}

/// The values in the term `t` that an identity could relate to those of
/// other terms: (kind, argument), the argument `one` where it does not
/// matter.  Empty for a rational multiple of `iᵃ·πᵇ`, which may belong to
/// any identity.  Algebraic factors beside another value are coefficients;
/// an algebraic multiple of a power of `π` goes with the gamma functions
/// (`Γ(1/3)·Γ(2/3) = 2π/√3`).
fn values_of_term(arena: &Arena, t: ExprId) -> Vec<(Kind, ExprId)> {
    let one = arena.one;
    let mut out: Vec<(Kind, ExprId)> = Vec::new();
    let mut with_pi = false;
    let mut stack = vec![t];
    while let Some(id) = stack.pop() {
        let value = match arena.node(id) {
            ExprNode::Num(_) | ExprNode::ImaginaryUnit => continue,
            ExprNode::Pi => {
                with_pi = true;
                continue;
            }
            ExprNode::Add(ch) | ExprNode::Mul(ch) => {
                stack.extend(ch.iter());
                continue;
            }
            ExprNode::Neg(c) => {
                stack.push(*c);
                continue;
            }
            ExprNode::Pow(b, x) if arena.as_num(*x).is_some() => {
                if arena.as_num(*b).is_some() {
                    (Kind::Algebraic, one)
                } else {
                    stack.push(*b);
                    continue;
                }
            }
            ExprNode::GoldenRatio | ExprNode::RootOf(..) => (Kind::Algebraic, one),
            ExprNode::E => (Kind::Exponential, one),
            ExprNode::Sin(u) | ExprNode::Cos(u) | ExprNode::Tan(u) => {
                if is_rational_turn(arena, *u) {
                    (Kind::Algebraic, *u)
                } else {
                    (Kind::Exponential, *u)
                }
            }
            ExprNode::Exp(u) | ExprNode::Sinh(u) | ExprNode::Cosh(u) | ExprNode::Tanh(u) => {
                (Kind::Exponential, *u)
            }
            ExprNode::Asin(u) | ExprNode::Acos(u) | ExprNode::Atan(u) => {
                (Kind::InverseTrigonometric, *u)
            }
            ExprNode::Ln(u) | ExprNode::Asinh(u) | ExprNode::Acosh(u) | ExprNode::Atanh(u) => {
                (Kind::Logarithmic, *u)
            }
            ExprNode::Gamma(u) | ExprNode::Factorial(u) | ExprNode::LogGamma(u) => {
                (Kind::Gamma, *u)
            }
            ExprNode::Beta(u, _) => (Kind::Gamma, *u),
            ExprNode::Erf(u) | ExprNode::Erfc(u) => (Kind::Error, *u),
            ExprNode::Lib(_, args) if is_elementary_bessel(arena, id) => {
                (Kind::Exponential, args[1])
            }
            _ => (Kind::Other, id),
        };
        out.push(value);
    }
    if out.iter().any(|v| v.0 != Kind::Algebraic) {
        out.retain(|v| v.0 != Kind::Algebraic);
    } else if with_pi && !out.is_empty() {
        out = vec![(Kind::Gamma, one)];
    }
    out
}

/// Is `u` a rational multiple of `π`?
fn is_rational_turn(arena: &Arena, u: ExprId) -> bool {
    match arena.node(u) {
        ExprNode::Pi => true,
        ExprNode::Mul(fs) => {
            fs.len() == 2 && fs.contains(&arena.pi) && fs.iter().any(|&f| arena.as_num(f).is_some())
        }
        _ => false,
    }
}

/// The terms divided into groups that share no value: by (kind, argument),
/// or by the kind alone.  `terms` in their order, so the division is the
/// same in every context.
fn groups_of(arena: &Arena, terms: &[ExprId], by_argument: bool) -> Vec<Vec<ExprId>> {
    let one = arena.one;
    // (the values in the terms, the terms).
    type Group = (Vec<(Kind, ExprId)>, Vec<ExprId>);
    let mut groups: Vec<Group> = Vec::new();
    for &t in terms {
        let mut keys = values_of_term(arena, t);
        if !by_argument {
            for k in &mut keys {
                k.1 = one;
            }
        }
        let mut members = vec![t];
        let (joined, apart): (Vec<_>, Vec<_>) = groups
            .into_iter()
            .partition(|(have, _)| have.iter().any(|k| keys.contains(k)));
        groups = apart;
        for (have, others) in joined {
            keys.extend(have);
            members.extend(others);
        }
        groups.push((keys, members));
    }
    groups.into_iter().map(|(_, members)| members).collect()
}

/// Is the symbol-free sum `e` 0 because it is a sum of several identities
/// that are proved one by one (`atan ½ + atan ⅓ − π/4 + erf 1 + erfc 1 −
/// 1`)?  The terms are divided by the values in them ([`groups_of`]: first
/// by kind and argument, then what is left by kind); a group that is proved
/// to be a rational multiple of `1`, `π` or `π²` ([`recognised`]) is replaced
/// by it, and what remains must be 0 — structurally, or by `zero` for a
/// shorter sum.  `false` proves nothing.
///
/// Each step is given a part of `e` with fewer terms with values than `e`
/// has, and a part of one group is not divided again, so a zero test that
/// asks this function does not come back here without end.
///
/// Up to 0.61 every sum of two such identities was undecided, though the
/// zero test proved each of them.
pub(crate) fn vanishes_by_parts(arena: &mut Arena, e: ExprId, zero: ProvedZero) -> bool {
    let e = crate::transforms::expand::expand(arena, e);
    let ExprNode::Add(terms) = arena.node(e).clone() else {
        return false;
    };
    if terms.len() > MAX_PART_TERMS {
        return false;
    }
    let (mut open, mut known): (Vec<ExprId>, Vec<ExprId>) = terms
        .iter()
        .copied()
        .partition(|&t| !values_of_term(arena, t).is_empty());
    let all = open.len();
    for by_argument in [true, false] {
        let mut left: Vec<ExprId> = Vec::new();
        for group in groups_of(arena, &open, by_argument) {
            if group.len() == all {
                return false;
            }
            let sum = arena.add(&group);
            match recognised(arena, sum, zero) {
                Some(value) => known.push(value),
                None => left.extend(group),
            }
        }
        open = left;
        if open.is_empty() {
            break;
        }
    }
    if open.len() == all {
        return false;
    }
    open.extend(known);
    let rest = arena.add(&open);
    arena.is_zero_structural(rest) || zero(arena, rest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::context::Context;
    use crate::base::assumptions::Assumption;

    fn rewrite(ctx: &Context, s: &str) -> Option<String> {
        let e = ctx.parse(s).unwrap();
        let mut inner = e.inner.write();
        let arena = &mut inner.arena;
        rewritten(arena, e.raw_id()).map(|r| arena.display(r).to_string())
    }

    /// The coefficients of DLMF 10.49.2 for `J_{5/2}`: `(3/z² − 1)·sin z −
    /// 3/z·cos z`, and 10.49.12 for `K_{5/2}`: `1 + 3/z + 3/z²`.
    #[test]
    fn ladders_match_the_tables() {
        let big = |v: &[i64]| v.iter().map(|&c| BigInt::from(c)).collect::<Vec<_>>();
        let trim = |mut v: InReciprocal| {
            while v.len() > 1 && v.last().is_some_and(Zero::is_zero) {
                v.pop();
            }
            v
        };
        let (s, c) = ladder(5, (1, -1), (1, -1));
        assert_eq!((trim(s), trim(c)), (big(&[-1, 0, 3]), big(&[0, -3])));
        let (s, c) = ladder(-3, (1, -1), (1, -1));
        assert_eq!((trim(s), trim(c)), (big(&[-1]), big(&[0, -1])));
        // `K`: both functions of the pair are `e^{−z}`.
        let (s, c) = ladder(5, (1, 1), (1, 1));
        let at = |v: &InReciprocal, i: usize| v.get(i).cloned().unwrap_or_default();
        let k: InReciprocal = (0..s.len().max(c.len()))
            .map(|i| at(&s, i) + at(&c, i))
            .collect();
        assert_eq!(trim(k), big(&[1, 3, 3]));
    }

    /// A condition that is not proved leaves the expression as it is.
    #[test]
    fn conditions_are_needed() {
        let ctx = Context::new();
        let _ = ctx.symbol_with("p", &[Assumption::Positive]).unwrap();
        let _ = ctx.symbol_with("r", &[Assumption::Real]).unwrap();
        assert_eq!(
            rewrite(&ctx, "atan(p) + atan(1/p)").as_deref(),
            Some("1/2*pi")
        );
        assert_eq!(
            rewrite(&ctx, "atan(r) + atan(1/r)").as_deref(),
            Some("1/2*sign(r)*pi")
        );
        assert_eq!(rewrite(&ctx, "atan(z) + atan(1/z)"), None);
        assert_eq!(rewrite(&ctx, "gamma(z) + gamma(z + 1/2)"), None);
        assert_eq!(rewrite(&ctx, "besselj(1/3, z)"), None);
        assert_eq!(rewrite(&ctx, "acos(z)"), None);
    }

    /// An argument that is 0 for every `x` without showing it: the elementary
    /// form divides by it, and `Γ(a + 1) = a·Γ(a)` is `1 = 0·∞` there.
    #[test]
    fn a_hidden_zero_is_not_divided_by() {
        let ctx = Context::new();
        for zero in [
            "(sin(x)^2 + cos(x)^2 - 1)",
            "(tanh(2*x) - 2*tanh(x)/(1 + tanh(x)^2))",
            "(asin(x) + acos(x) - pi/2)",
            "(atan(1/2) + atan(1/3) - pi/4)",
            "(log(6) - log(2) - log(3))",
        ] {
            for f in ["besselj(3/2, Z) + y", "gamma(Z + 1) + 1/gamma(Z)"] {
                let s = f.replace('Z', zero);
                assert_eq!(rewrite(&ctx, &s), None, "{s}");
            }
        }
        assert!(rewrite(&ctx, "gamma(x + 1) + 1/gamma(x)").is_some());
        assert!(rewrite(&ctx, "besselj(3/2, sin(x)) + y").is_some());
    }

    /// The guess at a rational is within its tolerance and has the smallest
    /// denominator; a number that is none has no guess.
    #[test]
    fn rational_guesses() {
        let q = |a: i64, b: i64| Q::new(BigInt::from(a), BigInt::from(b));
        assert_eq!(
            rational_near(&q(333_333_333_333, 1_000_000_000_000)),
            Some(q(1, 3))
        );
        assert_eq!(rational_near(&q(-5, 2)), Some(q(-5, 2)));
        assert_eq!(rational_near(&q(0, 1)), Some(q(0, 1)));
        assert_eq!(rational_near(&q(-1, 1_999_999_999)), Some(q(0, 1)));
        assert_eq!(rational_near(&q(997, 1000)), Some(q(997, 1000)));
        assert_eq!(rational_near(&q(1, 1001)), None);
        assert_eq!(rational_near(&q(141_421_356_237, 100_000_000_000)), None);
        assert_eq!(rational_near(&q(2_000_000_000, 1)), None);
    }
}
