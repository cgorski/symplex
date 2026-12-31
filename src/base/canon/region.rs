//! Quantities that are 0 on a region because step functions in them are
//! constant there (part of [`canon`](super)): the region rule for `H`, `⌊·⌋`,
//! `min`, `max`, `sign`, `|·|`, `arg`, the deltas and `Piecewise`.

use super::*;
use crate::num::Rational;

/// Most step-like parts [`vanishes_at_step_values`] fixes one inside the
/// other; an expression with more is taken for one that may vanish (its
/// condition is then correct, if perhaps idle).
const MAX_STEPS_FIXED: usize = 3;

/// Most expressions [`vanishes_at_step_values`] looks at: two integer-valued
/// parts at their six values each are 43.
const MAX_STEP_VALUES: usize = 64;

/// The integers tried for `⌊u⌋` and `⌈u⌉`, besides the root of an expression
/// linear in it.
const ROUNDED_VALUES: [i64; 5] = [0, 1, -1, 2, -2];

/// Is `e` 0 on a region of its symbols
/// because the step functions in it take constant values there: `H(y) − 1`
/// for `y > 0`, `⌊y⌋ + 1` on `[−1, 0)`, `|r| − r` for a real `r ≥ 0`, `arg(H(y) +
/// 1)`?  Each such part is replaced by each of the values it takes on a
/// region ([`step_values`]) and the rest is tested as a factor
/// ([`factor_vanishes`]): `H(y) + 1` (1 or 2) and `H(y) + x` (`x` or `x + 1`)
/// are 0 nowhere but at exceptional points.  Products and the steps
/// themselves are [`may_vanish_on_a_region`]'s.
///
/// Parts that depend on each other are fixed independently (`H(y) + H(−y)`
/// counts as 0): the condition built from the answer is `|e| > 0`, which
/// holds there.
pub(super) fn vanishes_at_step_values(arena: &mut Arena, e: ExprId) -> bool {
    let facts = arena.facts(e);
    if !facts.has_step() && !facts.has_zero_power() {
        return false;
    }
    // (a quotient built while a part is replaced asks again: read generically)
    let Some(_scope) = StepScope::enter() else {
        return false;
    };
    let mut stack: SmallVec<[(ExprId, usize); 8]> = smallvec![(e, 0)];
    let mut looked_at = 0usize;
    while let Some((v, fixed)) = stack.pop() {
        looked_at += 1;
        if looked_at > MAX_STEP_VALUES {
            return true;
        }
        if fixed > 0 && arena.is_zero_structural(v) {
            return true;
        }
        let Some(step) = step_values(arena, v) else {
            if fixed > 0 && factor_vanishes(arena, v) {
                return true;
            }
            continue;
        };
        if fixed == MAX_STEPS_FIXED || step.undecided {
            return true;
        }
        for value in step.values {
            let w = arena.subs_structural(v, step.part, value);
            stack.push((w, fixed + 1));
        }
    }
    false
}

thread_local! {
    /// Set while [`vanishes_at_step_values`] runs: without it an expression with
    /// nested quotients of steps would be searched again at every level.
    static IN_STEP_VALUES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Clears [`IN_STEP_VALUES`] when dropped (also on unwinding).
struct StepScope;

impl StepScope {
    /// `None` when a search is already running on this thread.
    fn enter() -> Option<Self> {
        match IN_STEP_VALUES.try_with(|active| active.replace(true)) {
            Ok(false) => Some(StepScope),
            Ok(true) | Err(_) => None,
        }
    }
}

impl Drop for StepScope {
    fn drop(&mut self) {
        let _ = IN_STEP_VALUES.try_with(|active| active.set(false));
    }
}

/// A step-like part of an expression ([`step_values`]).
struct StepPart {
    part: ExprId,
    /// The values it takes on regions of its symbols (integers: some of them).
    values: SmallVec<[ExprId; 6]>,
    /// May another integer make the expression 0 (`⌊y⌋² − 9`, `2^⌊y⌋ − 8`)?
    undecided: bool,
}

/// The first step-like part of `e` in post order (its arguments hold none)
/// and the values it takes on regions of its symbols: `H(u)` 0 and 1, `δ(u)`
/// and `KroneckerDelta(a, b)` 0, `max` and `min` their arguments, `⌊u⌋` and
/// `⌈u⌉` integers, a `Piecewise` its pieces, `0^u` 0 (elsewhere it is infinite,
/// but at `u = 0`), and for a real `u` `sign u` ±1, `|u|` `±u`, `arg u` 0 and `π`.
fn step_values(arena: &mut Arena, e: ExprId) -> Option<StepPart> {
    use crate::base::assumptions::{AssumptionCache, Props};
    use crate::base::truth::Truth;
    let facts = arena.facts(e);
    if !facts.has_step() && !facts.has_zero_power() {
        return None;
    }
    let mut cache = AssumptionCache::new();
    let part = crate::base::walk::post_order_ids(arena, e)
        .into_iter()
        .find(|&id| {
            !arena.is_symbol_free(id)
                && match *arena.node(id) {
                    ExprNode::Heaviside(_)
                    | ExprNode::DiracDelta(_)
                    | ExprNode::KroneckerDelta(..)
                    | ExprNode::Floor(_)
                    | ExprNode::Ceiling(_)
                    | ExprNode::Min(_)
                    | ExprNode::Max(_)
                    | ExprNode::Piecewise(_) => true,
                    ExprNode::Sign(u) | ExprNode::Abs(u) | ExprNode::Arg(u) => {
                        Truth::from(cache.query(arena, u, Props::REAL)).is_true()
                    }
                    ExprNode::Pow(base, _) => arena.is_zero_structural(base),
                    _ => false,
                }
        })?;
    let mut undecided = false;
    let values: SmallVec<[ExprId; 6]> = match arena.node(part).clone() {
        ExprNode::Heaviside(_) => smallvec![arena.zero, arena.one],
        ExprNode::DiracDelta(_) | ExprNode::KroneckerDelta(..) | ExprNode::Pow(..) => {
            smallvec![arena.zero]
        }
        ExprNode::Sign(_) => smallvec![arena.one, arena.neg_one],
        ExprNode::Arg(_) => smallvec![arena.zero, arena.pi],
        ExprNode::Abs(u) => smallvec![u, canon_neg(arena, u)],
        ExprNode::Min(args) | ExprNode::Max(args) => args.iter().copied().collect(),
        // (a piece at isolated points, or without a value, is no region)
        ExprNode::Piecewise(pairs) => pairs
            .iter()
            .filter(|&&(v, c)| {
                !matches!(arena.node(c), ExprNode::Eq_(..))
                    && !crate::base::value_class::holds_special_atom(arena, v)
            })
            .map(|&(v, _)| v)
            .collect(),
        ExprNode::Floor(u) | ExprNode::Ceiling(u) => {
            let nonnegative = Truth::from(cache.query(arena, u, Props::NONNEGATIVE)).is_true();
            let nonpositive = Truth::from(cache.query(arena, u, Props::NONPOSITIVE)).is_true();
            let mut values: SmallVec<[ExprId; 6]> = ROUNDED_VALUES
                .into_iter()
                .filter(|&k| !(nonnegative && k < 0 || nonpositive && k > 0))
                .map(|k| arena.int(k))
                .collect();
            // A sum in this part alone (its value at 0 is a constant), `c + d·n`
            // or not linear in it.
            let at_zero = arena.subs_structural(e, part, arena.zero);
            if matches!(arena.node(e), ExprNode::Add(_)) && arena.is_symbol_free(at_zero) {
                let two = arena.int(2);
                let at_one = arena.subs_structural(e, part, arena.one);
                let at_two = arena.subs_structural(e, part, two);
                let step = arena.sub(at_one, at_zero);
                if step == arena.sub(at_two, at_one) {
                    let root = arena.div(at_zero, step);
                    let root = canon_neg(arena, root);
                    if arena.as_num(root).is_some_and(Rational::is_integer)
                        && !values.contains(&root)
                    {
                        values.push(root);
                    }
                } else {
                    undecided = true;
                }
            }
            values
        }
        _ => return None,
    };
    Some(StepPart {
        part,
        values,
        undecided,
    })
}

/// Most conditions [`without_idle_guards`] tests in one result.
const MAX_IDLE_GUARDS: usize = 8;

/// The derivative or expansion `d` without the conditions that say nothing.
/// The chain and product rules meet `u/u` for a `u` that is 0 on a region of the
/// symbols (`sinh H(x)` in the derivative `1 − cosh²/sinh²` of `coth H(x)`), and
/// the canonical product is then `Piecewise((1, |u| > 0), (nan, True))`; terms
/// over `u` that cancel leave `Piecewise((0, |u| > 0), (nan, True))`.  Where the
/// rest of `d` has no finite value at `u = 0` anyway the condition is dropped;
/// where it has one (`ln(x/⌈y⌉)′ = 1/x`, of a function without a value for `⌈y⌉ =
/// 0`) it stays.
pub(crate) fn without_idle_guards(arena: &mut Arena, d: ExprId) -> ExprId {
    if !may_lack_value(arena, d) {
        return d;
    }
    let mut result = d;
    let mut tested = 0usize;
    let guards: Vec<ExprId> = crate::base::walk::post_order_ids(arena, d)
        .into_iter()
        .filter(|&id| {
            defined_on_a_region(arena, id)
                .is_some_and(|p| p.value == arena.one || p.value == arena.zero)
        })
        .collect();
    for guard in guards {
        let Some(p) = defined_on_a_region(arena, guard) else {
            continue;
        };
        let parts: Vec<ExprId> = match arena.node(p.condition) {
            ExprNode::And(parts) => parts.to_vec(),
            _ => vec![p.condition],
        };
        let mut current = guard;
        let mut kept = parts.clone();
        for part in parts {
            tested += 1;
            if tested > MAX_IDLE_GUARDS {
                return result;
            }
            let rest: Vec<ExprId> = kept.iter().copied().filter(|&c| c != part).collect();
            let weaker = if rest.is_empty() {
                p.value
            } else {
                let c = arena.and(&rest);
                let (nan, otherwise) = (arena.nan, arena.bool_true);
                arena.piecewise(&[(p.value, c), (nan, otherwise)])
            };
            let without = arena.subs_structural(result, current, weaker);
            let idle = has_no_finite_value(arena, without)
                || zero_under(arena, d, part).is_some_and(|u| {
                    let at_zero = arena.subs_structural(without, u, arena.zero);
                    has_no_finite_value(arena, at_zero)
                });
            if idle {
                result = without;
                current = weaker;
                kept = rest;
            }
        }
    }
    result
}

/// The part `u` of `e` that is 0 where the condition `part` fails: `|u| > 0`,
/// `a = b` for `KroneckerDelta(a, b)` and `δ(a)`, `a ≥ 0` for `H(a)`.
fn zero_under(arena: &Arena, e: ExprId, part: ExprId) -> Option<ExprId> {
    let (a, b) = match *arena.node(part) {
        ExprNode::Gt(m, zero) if arena.is_zero_structural(zero) => {
            return match *arena.node(m) {
                ExprNode::Abs(u) => Some(u),
                _ => None,
            };
        }
        ExprNode::Eq_(a, b) | ExprNode::Ge(a, b) => (a, b),
        _ => return None,
    };
    let equation = matches!(arena.node(part), ExprNode::Eq_(..));
    crate::base::walk::post_order_ids(arena, e)
        .into_iter()
        .find(|&id| match *arena.node(id) {
            ExprNode::KroneckerDelta(p, q) => equation && ((p, q) == (a, b) || (q, p) == (a, b)),
            ExprNode::DiracDelta(u) => equation && u == a && arena.is_zero_structural(b),
            ExprNode::Heaviside(u) => !equation && u == a && arena.is_zero_structural(b),
            _ => false,
        })
}

/// Is `e` `nan` or infinite wherever it is taken: such an atom, a `Piecewise`
/// of them, a product or sum with one of these?
fn has_no_finite_value(arena: &Arena, e: ExprId) -> bool {
    let valueless = |id: ExprId| match arena.node(id) {
        ExprNode::Piecewise(pairs) => pairs
            .iter()
            .all(|&(v, _)| crate::base::value_class::ValueClass::special_atom(arena, v).is_some()),
        _ => crate::base::value_class::ValueClass::special_atom(arena, id).is_some(),
    };
    let mut stack = vec![e];
    while let Some(id) = stack.pop() {
        if valueless(id) {
            return true;
        }
        if let ExprNode::Add(children) | ExprNode::Mul(children) = arena.node(id) {
            stack.extend(children.iter().copied());
        }
    }
    false
}
