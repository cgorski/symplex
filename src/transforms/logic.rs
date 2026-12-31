//! Boolean-logic simplification: flatten/absorb, CNF/DNF, satisfiability.
//!
//! Boolean expressions are built from `BoolTrue`/`BoolFalse`, the
//! relational nodes `Gt`/`Ge`/`Eq_`/`Ne` (there are no `Lt`/`Le` nodes —
//! `a < b` is stored as `Gt(b, a)`), the connectives `And`/`Or`/`Not`,
//! and opaque atoms (anything else, e.g. a symbol used as a proposition).
//!
//! # Relational atoms
//!
//! Every relational atom is normalised to a *pair* `(a, b)` (numeric
//! literals on the right, otherwise sort-key order) plus a *mask* over the
//! states of the pair: `a < b`, `a = b`, `a > b` for real sides, and "a side is
//! not real" with the sides different or equal, where every order relation is
//! false.  Negation is mask complement, conjunction of
//! two atoms on the same pair is mask intersection, disjunction is mask
//! union.  A pair has only the states its sides can take (`pair_states`):
//! the first three where both are real, or taken for real as a symbol without
//! a declaration is.  This gives `¬(a < b) = a ≥ b`, `(x > 0) ∧ (x ≥ 0) = x > 0`,
//! `(x > 0) ∨ (x = 0) = x ≥ 0`, `(x > 0) ∧ (x < 0) = false` and
//! `(x > 0) ∨ (x ≤ 0) = true` for free; for `√x` in place of `x`, only the
//! statements that hold at `x = −1` too.
//!
//! Atoms whose two sides can be ordered (both numeric, exact difference,
//! or well-separated constants) are folded to `true`/`false`.
//!
//! # Satisfiability
//!
//! [`BoolEx::is_tautology`](crate::expr::BoolEx::is_tautology),
//! [`BoolEx::is_contradiction`](crate::expr::BoolEx::is_contradiction) and
//! [`BoolEx::satisfiable`](crate::expr::BoolEx::satisfiable) first try a
//! propositional search (each relational pair is a 3-valued variable, each
//! opaque atom a 2-valued one; ≤ 24 variables, bounded budget).  A
//! propositional proof is always sound.  When the propositional answer is
//! inconclusive and every atom is a relational in one and the same free
//! symbol, the question is decided *exactly* through the inequality solver
//! and set algebra (`x > 1 → x > 0` is recognised as a tautology).
//! Otherwise the answer is `None` — never a guess.

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::base::arena::Arena;
use crate::base::assumptions::{AssumptionCache, Props};
use crate::base::errors::SymplexError;
use crate::base::node::{ExprId, ExprNode};
use crate::base::truth::Truth;

/// Trichotomy bit: `a < b`.
const LT: u8 = 0b001;
/// Trichotomy bit: `a = b`.
const EQ: u8 = 0b010;
/// Trichotomy bit: `a > b`.
const GT: u8 = 0b100;
/// The outcomes for real sides.
const ORDERED: u8 = LT | EQ | GT;
/// A side is not real, and the sides differ.
const APART: u8 = 0b0_1000;
/// A side is not real, and the sides are equal.
const SAME: u8 = 0b1_0000;
/// Every state.
const ALL: u8 = ORDERED | APART | SAME;

/// Maximum number of propositional variables for the SAT search.
const MAX_SAT_VARS: usize = 24;
/// Maximum number of partial evaluations in one SAT search.
const SAT_BUDGET: usize = 200_000;
/// Maximum number of clauses produced by CNF/DNF distribution.
const MAX_CLAUSES: usize = 4096;
/// Maximum total number of literals produced by CNF/DNF distribution.
const MAX_LITERALS: usize = 50_000;
/// Maximum number of variables for a truth table.
const MAX_TRUTH_TABLE_VARS: usize = 8;
/// Fixpoint iterations for `simplify_bool`.
const MAX_SIMPLIFY_PASSES: usize = 6;
/// Maximum number of dual children (terms/clauses) considered for
/// consensus / resolution in one connective.
const MAX_CONSENSUS_TERMS: usize = 32;
/// Maximum number of term-pair examinations in one consensus pass.
const MAX_CONSENSUS_STEPS: usize = 4096;

// ═══════════════════════════════════════════════════════════════════════════
// Relational atoms
// ═══════════════════════════════════════════════════════════════════════════

/// A relational atom in canonical orientation: a numeric literal goes on
/// the right; otherwise operands are ordered by sort key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rel {
    a: ExprId,
    b: ExprId,
    mask: u8,
}

fn mirror(mask: u8) -> u8 {
    let mut m = mask & (EQ | APART | SAME);
    if mask & LT != 0 {
        m |= GT;
    }
    if mask & GT != 0 {
        m |= LT;
    }
    m
}

/// Should the operands `(p, q)` be swapped into canonical orientation?
fn should_swap(arena: &Arena, p: ExprId, q: ExprId) -> bool {
    if p == q {
        return false;
    }
    let pn = matches!(arena.node(p), ExprNode::Num(_));
    let qn = matches!(arena.node(q), ExprNode::Num(_));
    match (pn, qn) {
        (true, false) => true,
        (false, true) => false,
        _ => arena.sort_key(p) > arena.sort_key(q),
    }
}

/// Decode a relational node into canonical pair + mask.
fn rel_of(arena: &Arena, id: ExprId) -> Option<Rel> {
    let (p, q, mask) = match arena.node(id) {
        ExprNode::Gt(p, q) => (*p, *q, GT),
        ExprNode::Ge(p, q) => (*p, *q, GT | EQ),
        ExprNode::Eq_(p, q) => (*p, *q, EQ | SAME),
        ExprNode::Ne(p, q) => (*p, *q, LT | GT | APART),
        _ => return None,
    };
    Some(if should_swap(arena, p, q) {
        Rel {
            a: q,
            b: p,
            mask: mirror(mask),
        }
    } else {
        Rel { a: p, b: q, mask }
    })
}

/// [`rel_of`] of a relational atom or of the negation of one.
fn literal_rel(arena: &Arena, id: ExprId) -> Option<Rel> {
    match *arena.node(id) {
        ExprNode::Not(x) => rel_of(arena, x).map(negated),
        _ => rel_of(arena, id),
    }
}

/// The complementary atom.
fn negated(rel: Rel) -> Rel {
    Rel {
        mask: ALL & !rel.mask,
        ..rel
    }
}

/// The trichotomy bit of the outcome `o`.
fn outcome_bit(o: std::cmp::Ordering) -> u8 {
    match o {
        std::cmp::Ordering::Less => LT,
        std::cmp::Ordering::Equal => EQ,
        std::cmp::Ordering::Greater => GT,
    }
}

/// The states the pair `(a, b)` can take: `<`, `=`, `>` where both sides are
/// real or taken for real, the two others where one is proved not to be
/// ([`order_side_not_real`]), and all where one [`may_be_nonreal`] (equal
/// sides that are not real only where both may be so).
fn pair_states(arena: &mut Arena, a: ExprId, b: ExprId) -> u8 {
    let mut cache = AssumptionCache::new();
    let (na, nb) = (
        may_be_nonreal(arena, &mut cache, a),
        may_be_nonreal(arena, &mut cache, b),
    );
    // (A side with symbols that is not among those is no number off the line.)
    let real = |arena: &Arena, side: ExprId, may: bool| {
        !may && (arena.as_num(side).is_some() || !arena.is_symbol_free(side))
    };
    if !(real(arena, a, na) && real(arena, b, nb)) && order_side_not_real(arena, a, b) {
        return APART | SAME;
    }
    match (na, nb) {
        (false, false) => ORDERED,
        (true, true) => ALL,
        _ => ORDERED | APART,
    }
}

/// The relation (or the negation of one) that is `mask` on the pair `(a, b)`
/// with the states `states`; `None` when none is.
fn relation_with(arena: &mut Arena, a: ExprId, b: ExprId, mask: u8, states: u8) -> Option<ExprId> {
    let same = |m: u8| m & states == mask & states;
    let id = if same(GT) {
        arena.gt(a, b)
    } else if same(LT) {
        arena.gt(b, a)
    } else if same(EQ | SAME) {
        arena.eq_(a, b)
    } else if same(GT | EQ) {
        arena.ge(a, b)
    } else if same(LT | EQ) {
        arena.ge(b, a)
    } else if same(LT | GT | APART) {
        arena.ne_(a, b)
    } else {
        let opposite = if same(ALL & !GT) {
            arena.gt(a, b)
        } else if same(ALL & !LT) {
            arena.gt(b, a)
        } else if same(ALL & !(GT | EQ)) {
            arena.ge(a, b)
        } else if same(ALL & !(LT | EQ)) {
            arena.ge(b, a)
        } else {
            return None;
        };
        arena.not(opposite)
    };
    Some(id)
}

/// Emit a relational atom, folding it to a constant when the order of
/// the operands is known; `None` for a mask that is no single relation
/// ([`relation_with`]: `a > b ∨ a < b` where a side may be not real).
///
/// The order the sides would have as real numbers leaves the states "that
/// order" and "not real": `z + 1 > z` stays for a `z` declared complex, `z + 1
/// < z` is false and `¬(z + 1 < z)` true.
fn fold_pair(arena: &mut Arena, rel: Rel) -> Option<ExprId> {
    let Rel { a, b, mask } = rel;
    if mask == 0 {
        return Some(arena.bool_false);
    }
    if mask == ALL {
        return Some(arena.bool_true);
    }
    // `nan` equals nothing, itself included, and has no order (SymPy 1.14:
    // `Eq(nan, nan)` is `False`, `nan < 1` raises).  Up to 0.41 `nan ==
    // nan` was folded `True` as a relation of a node with itself.
    if matches!(arena.node(a), ExprNode::NaN) || matches!(arena.node(b), ExprNode::NaN) {
        return Some(match mask & ORDERED {
            0 | EQ => arena.bool_false,
            ORDERED => arena.bool_true,
            m if m == LT | GT => arena.bool_true,
            _ => relation_with(arena, a, b, mask, ORDERED)?,
        });
    }
    // An equation asks nothing of the order.
    let equation = mask == EQ | SAME || mask == LT | GT | APART;
    let mut states = if equation {
        ALL
    } else {
        pair_states(arena, a, b)
    };
    let written = states;
    if let Some(o) = crate::transforms::sets::cmp_exprs(arena, a, b) {
        states &= match o {
            std::cmp::Ordering::Equal => EQ | SAME,
            o => outcome_bit(o) | APART,
        };
    }
    if mask & states == 0 {
        return Some(arena.bool_false);
    }
    if states & !mask == 0 {
        return Some(arena.bool_true);
    }
    relation_with(arena, a, b, mask, written)
}

/// [`fold_pair`] of the atom or negated atom `lit`, whose mask is one
/// relation.
fn fold_rel(arena: &mut Arena, lit: ExprId, rel: Rel) -> ExprId {
    fold_pair(arena, rel).unwrap_or(lit)
}

/// Is `e` known not to be an extended real number: by the assumptions
/// (`i·π`, `ln(−1)`), or for a constant by a certified evaluation whose
/// imaginary part is not 0 (`e^i`)?  `true` for `zoo`; `false` for `nan`,
/// which is no value.  An order relation with such a side is false
/// ([`order_side_not_real`]).  Asked only of a relation about to be decided
/// (here, and by the inequality solvers of a side or a bound they are about
/// to place on the real line).
pub(crate) fn known_nonreal(arena: &Arena, cache: &mut AssumptionCache, e: ExprId) -> bool {
    use crate::transforms::evalf::{Settled, ZeroSearch, evalf_settled};
    if Truth::from(cache.query(arena, e, Props::EXTENDED_REAL)).is_false()
        || Truth::from(cache.query(arena, e, Props::IMAGINARY)).is_true()
        || (Truth::from(cache.query(arena, e, Props::REAL)).is_false()
            && Truth::from(cache.query(arena, e, Props::FINITE)).is_true())
    {
        return true;
    }
    if Truth::from(cache.query(arena, e, Props::REAL)).is_true() {
        return false;
    }
    if one_nonreal_operand(arena, cache, e) {
        return true;
    }
    if !crate::base::walk::free_symbols(arena, e).is_empty() {
        return false;
    }
    matches!(
        evalf_settled(arena, e, 16, ZeroSearch::Cap),
        Ok((z, Settled::Certified)) if !z.1.is_zero()
    )
}

/// Is `e` a sum or a product with exactly one operand that is not real
/// (finite, by its assumptions) and every other one real (and not 0, in a
/// product)?  Its value is then not real: `t + i` for a declared real `t`,
/// `2n` and `n + 1` for a declared non-real `n`.  Two such operands may
/// cancel (`n + n̄`, `i·i`) and prove nothing.
fn one_nonreal_operand(arena: &Arena, cache: &mut AssumptionCache, e: ExprId) -> bool {
    let (operands, product) = match arena.node(e) {
        ExprNode::Add(ch) => (ch, false),
        ExprNode::Mul(ch) => (ch, true),
        _ => return false,
    };
    let mut nonreal = 0;
    for &c in operands {
        let mut truth = |p: Props| Truth::from(cache.query(arena, c, p));
        if truth(Props::REAL).is_false() && truth(Props::FINITE).is_true() {
            nonreal += 1;
        } else if !truth(Props::REAL).is_true() || (product && !truth(Props::NONZERO).is_true()) {
            return false;
        }
    }
    nonreal == 1
}

/// Is an order relation (`<`, `≤`, `>`, `≥`) between `a` and `b` false
/// because a side is proved not to be a real number ([`known_nonreal`])?
///
/// The comparison rule: an order relation holds only where both sides are
/// (extended) real.  `±∞` have a place in the order; a relation with `nan`
/// has no truth value and is not decided here; "not known to be real" is no
/// proof.  `=` and `≠` are not order relations.  (SymPy 1.14 raises "Invalid
/// comparison of non-real".)
///
/// Up to 0.41 `i·π > ln(−1)` was read off the real difference of its sides:
/// `False`, and `i·π ≥ ln(−1)`, `i·π < ln(−1) + 1` were `True`.  From then
/// to 0.61 such a relation stayed as it was.
///
/// The negation of a false order is true, and is not the opposite order
/// (`¬(i > 1)` holds, `i ≤ 1` does not): decide an atom before negating it
/// ([`negated_rel`]).
pub(crate) fn order_side_not_real(arena: &mut Arena, a: ExprId, b: ExprId) -> bool {
    if [a, b]
        .iter()
        .any(|&side| matches!(arena.node(side), ExprNode::NaN))
    {
        return false;
    }
    let mut cache = AssumptionCache::new();
    [a, b].into_iter().any(|side| {
        known_nonreal(arena, &mut cache, side) || imaginary_part_not_zero(arena, &mut cache, side)
    })
}

/// Is the imaginary part of `e`, a function of declared real symbols, proved
/// not 0: `√(−p)` and `ln(−p)` for a positive `p` (`√p`, `π`)?  Asked of real
/// symbols only: of others the parts are `re x`, `im x`, which prove nothing
/// and grow.  Up to 0.61 `√(−p) + 1 > √(−p)` was `True`.
fn imaginary_part_not_zero(arena: &mut Arena, cache: &mut AssumptionCache, e: ExprId) -> bool {
    if Truth::from(cache.query(arena, e, Props::REAL)).is_true() {
        return false;
    }
    let symbols = crate::base::walk::free_symbols(arena, e);
    if symbols.is_empty()
        || !symbols
            .into_iter()
            .all(|s| Truth::from(cache.query(arena, s, Props::REAL)).is_true())
    {
        return false;
    }
    let im = arena.im(e);
    Truth::from(cache.query(arena, im, Props::NONZERO)).is_true()
}

/// The negation of the relational atom `atom`: the complementary relation of
/// the same pair (`¬(a > b)` is `a ≤ b`) for real sides, `true` for an order
/// with a side proved not real, which is false both ways
/// ([`order_side_not_real`]), and `Not(atom)` for an order with a side that may
/// be not real.  Up to 0.63 `¬(exp(w) > 1)` became `1 ≥ exp(w)`: at `w = i` the
/// first is true and the second false.
fn negated_rel(arena: &mut Arena, atom: ExprId, rel: Rel) -> ExprId {
    let not = arena.not(atom);
    fold_rel(arena, not, negated(rel))
}

/// Is `atom`, as it stands (not the complement of a negated atom), an order
/// relation that fails for the order its sides have as real numbers?  It is
/// then false for sides that are not real as well: `exp(w) < −∞` for an
/// imaginary `w`.
fn order_fails_for_any_sides(arena: &mut Arena, atom: ExprId) -> bool {
    if !matches!(arena.node(atom), ExprNode::Gt(..) | ExprNode::Ge(..)) {
        return false;
    }
    let Some(rel) = rel_of(arena, atom) else {
        return false;
    };
    let is_nan = |side: ExprId| matches!(arena.node(side), ExprNode::NaN);
    if is_nan(rel.a) || is_nan(rel.b) {
        return false;
    }
    crate::transforms::sets::cmp_exprs(arena, rel.a, rel.b)
        .is_some_and(|o| rel.mask & outcome_bit(o) == 0)
}

/// Does an order relation take the symbol `s` for real: declared (extended)
/// real, or with no word about it?  `x + 1 > x` holds for a symbol without a
/// declaration, as the inequality solvers read it; not for one declared
/// `Complex` (`Imaginary`, `NotReal`).
fn taken_for_real(arena: &Arena, s: ExprId) -> bool {
    let ExprNode::Symbol(sid) = *arena.node(s) else {
        return false;
    };
    let a = arena.symbol_assumptions(sid);
    let is = |p: Props| Truth::from(a.query(p));
    is(Props::REAL).is_true()
        || is(Props::EXTENDED_REAL).is_true()
        || !(is(Props::REAL).is_false()
            || is(Props::EXTENDED_REAL).is_false()
            || is(Props::COMPLEX).is_true())
}

/// May the value of `e`, which has symbols, be a number that is not real: for
/// a symbol declared complex or not real, a constant that is not real (`t +
/// acos(2)`), or a function that leaves the real line (`√x`, `ln x`, `asin x` for
/// a real `x`)?  Its order against another value is no matter of their
/// difference: up to 0.60 `t + acos(2) < ∞` was `True` for `satisfiable` (it
/// holds for no real `t`), up to 0.61 `exp(w) > −∞` simplified to `True` (it
/// fails at `w = i`), and up to 0.63 `√x + 1 > √x` was `True` (it fails at `x =
/// −1`), and `z + 1 > z` for a complex `z`.  Points where `e` has no value do not
/// count (`1/x + 1 > 1/x`).  Real is also what equals its own conjugate or has
/// the imaginary part 0: `w²`, `n + n̄`, `(t + i)(t − i)`, `cos w`.
fn may_be_nonreal(arena: &mut Arena, cache: &mut AssumptionCache, e: ExprId) -> bool {
    let known_real = |arena: &Arena, cache: &mut AssumptionCache, e: ExprId| {
        Truth::from(cache.query(arena, e, Props::REAL)).is_true()
            || Truth::from(cache.query(arena, e, Props::EXTENDED_REAL)).is_true()
    };
    if matches!(arena.node(e), ExprNode::Symbol(_)) {
        return !taken_for_real(arena, e);
    }
    if arena.is_symbol_free(e) || known_real(arena, cache, e) {
        return false;
    }
    // Real stand-ins for the symbols taken for real: `√(x²)` is real.
    let mut stand_ins: Vec<(ExprId, ExprId)> = Vec::new();
    let mut taken = vec![e];
    for s in crate::base::walk::free_symbols(arena, e) {
        if known_real(arena, cache, s) || !taken_for_real(arena, s) {
            continue;
        }
        let ExprNode::Symbol(sid) = *arena.node(s) else {
            continue;
        };
        let mut real = arena.symbol_assumptions(sid);
        real.assert_true(Props::REAL);
        real.forward_chain();
        if !real.is_contradictory() {
            let t = arena.fresh_internal_symbol("__order_real", real, &taken);
            taken.push(t);
            stand_ins.push((s, t));
        }
    }
    let e = if stand_ins.is_empty() {
        e
    } else {
        arena.subs_map_structural(e, &stand_ins)
    };
    !real_where_defined(arena, cache, e) && arena.conjugate(e) != e && arena.im(e) != arena.zero
}

/// Is every value of `e` real, by its shape: sums, products and integer powers
/// of real values, powers of nonnegative ones, the functions that are real for
/// real arguments ([`RealOn`]), and pieces, sums, integrals and derivatives
/// of real expressions?  A constant counts as real unless it is known not to
/// be ([`known_nonreal`]).
///
/// [`RealOn`]: crate::base::func::RealOn
fn real_where_defined(arena: &Arena, cache: &mut AssumptionCache, e: ExprId) -> bool {
    use crate::base::func::{Func, RealOn};
    let mut real: FxHashSet<ExprId> = FxHashSet::default();
    for id in crate::base::walk::post_order_ids(arena, e) {
        let mut is = |p: Props, x: ExprId| Truth::from(cache.query(arena, x, p)).is_true();
        let holds = if arena.is_symbol_free(id) {
            // (Asked below, of the largest constants only.)
            continue;
        } else if is(Props::REAL, id) || is(Props::EXTENDED_REAL, id) {
            true
        } else {
            let mut all_real = |cs: &[ExprId]| {
                cs.iter().all(|&c| {
                    real.contains(&c)
                        || arena.is_symbol_free(c)
                            && (arena.as_num(c).is_some()
                                || !crate::base::walk::contains(arena, c, arena.i_unit)
                                    && !known_nonreal(arena, cache, c))
                })
            };
            match arena.node(id) {
                ExprNode::Symbol(_) => taken_for_real(arena, id),
                ExprNode::Add(ch) | ExprNode::Mul(ch) => all_real(ch),
                ExprNode::Neg(x) | ExprNode::Exp(x) => all_real(&[*x]),
                ExprNode::Pow(b, x) => {
                    all_real(&[*b, *x])
                        && (Truth::from(cache.query(arena, *x, Props::INTEGER)).is_true()
                            || Truth::from(cache.query(arena, *b, Props::NONNEGATIVE)).is_true())
                }
                ExprNode::Piecewise(pieces) => pieces.iter().all(|&(v, _)| all_real(&[v])),
                ExprNode::Sum(..)
                | ExprNode::Product_(..)
                | ExprNode::DefiniteIntegral(..)
                | ExprNode::Integral(..)
                | ExprNode::Derivative(..)
                | ExprNode::Apply(..) => {
                    let children: SmallVec<[ExprId; 4]> =
                        arena.node(id).children().into_iter().collect();
                    all_real(&children)
                }
                node => match node.func(arena) {
                    Some((f, args)) => {
                        let all = all_real(&args);
                        let last = args.last().copied();
                        let mut is = |p: Props, x: Option<ExprId>| {
                            x.is_some_and(|x| Truth::from(cache.query(arena, x, p)).is_true())
                        };
                        let claimed = match f.spec().real_on {
                            RealOn::Everywhere => true,
                            RealOn::Reals | RealOn::RealLine | RealOn::IntegerValued => all,
                            RealOn::PositiveReals => all && is(Props::POSITIVE, last),
                            // (`H_x = ψ(x + 1) + γ` is real on the whole line.)
                            RealOn::NonNegativeReals => {
                                all && (f == Func::Harmonic || is(Props::NONNEGATIVE, last))
                            }
                            _ => false,
                        };
                        // Schwarz reflection: `f(x̄)` is the conjugate of `f(x)`.
                        claimed
                            || all
                                && crate::base::complex::reflects(
                                    arena,
                                    f.spec().conj,
                                    &args,
                                    cache,
                                )
                    }
                    None => false,
                },
            }
        };
        if holds {
            real.insert(id);
        }
    }
    real.contains(&e)
}

/// Does the sign of `a − b` say how `a` and `b` are ordered?  Not when a side
/// is proved not real or may be so ([`may_be_nonreal`]): `(1 + i) − i` is 1
/// and orders nothing.
pub(crate) fn ordered_by_difference(arena: &mut Arena, a: ExprId, b: ExprId) -> bool {
    let mut cache = AssumptionCache::new();
    !order_side_not_real(arena, a, b)
        && ![a, b]
            .into_iter()
            .any(|side| may_be_nonreal(arena, &mut cache, side))
}

/// May an order relation of `a` and `b` be false both ways, because a side is
/// not real for some values of its symbols?
pub(crate) fn order_may_fail_both_ways(arena: &mut Arena, a: ExprId, b: ExprId) -> bool {
    let mut cache = AssumptionCache::new();
    [a, b]
        .into_iter()
        .any(|side| may_be_nonreal(arena, &mut cache, side))
}

/// Negate a literal (an atom or the negation of an atom).
fn neg_lit(arena: &mut Arena, lit: ExprId) -> ExprId {
    if lit == arena.bool_true {
        return arena.bool_false;
    }
    if lit == arena.bool_false {
        return arena.bool_true;
    }
    match *arena.node(lit) {
        ExprNode::Not(atom) => {
            if let Some(r) = rel_of(arena, atom) {
                return fold_rel(arena, atom, r);
            }
        }
        _ => {
            if let Some(r) = rel_of(arena, lit) {
                return negated_rel(arena, lit, r);
            }
        }
    }
    arena.not(lit)
}

fn is_connective(arena: &Arena, id: ExprId) -> bool {
    matches!(
        arena.node(id),
        ExprNode::And(_) | ExprNode::Or(_) | ExprNode::Not(_)
    )
}

/// Post-order over the boolean structure only (`And`/`Or`/`Not`).
fn bool_post_order(arena: &Arena, root: ExprId) -> Vec<ExprId> {
    let mut order = Vec::new();
    let mut visited: FxHashSet<ExprId> = FxHashSet::default();
    let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];
    while let Some((id, expanded)) = stack.pop() {
        if visited.contains(&id) {
            continue;
        }
        if expanded {
            visited.insert(id);
            order.push(id);
            continue;
        }
        stack.push((id, true));
        match arena.node(id) {
            ExprNode::And(ch) | ExprNode::Or(ch) => {
                for &c in ch.iter().rev() {
                    if !visited.contains(&c) {
                        stack.push((c, false));
                    }
                }
            }
            ExprNode::Not(x) if !visited.contains(x) => stack.push((*x, false)),
            _ => {}
        }
    }
    order
}

// ═══════════════════════════════════════════════════════════════════════════
// Negation normal form
// ═══════════════════════════════════════════════════════════════════════════

/// Push negations inward (De Morgan), negate relationals by mask
/// complement, and fold decidable relationals.
pub(crate) fn to_nnf(arena: &mut Arena, root: ExprId) -> ExprId {
    let mut memo: FxHashMap<(ExprId, bool), ExprId> = FxHashMap::default();
    let mut stack: Vec<(ExprId, bool, bool)> = vec![(root, true, false)];
    while let Some((id, pol, expanded)) = stack.pop() {
        if memo.contains_key(&(id, pol)) {
            continue;
        }
        if !expanded {
            stack.push((id, pol, true));
            match arena.node(id) {
                ExprNode::And(ch) | ExprNode::Or(ch) => {
                    for &c in ch.iter().rev() {
                        stack.push((c, pol, false));
                    }
                }
                ExprNode::Not(x) => stack.push((*x, !pol, false)),
                _ => {}
            }
            continue;
        }
        let result = match arena.node(id).clone() {
            ExprNode::BoolTrue => {
                if pol {
                    arena.bool_true
                } else {
                    arena.bool_false
                }
            }
            ExprNode::BoolFalse => {
                if pol {
                    arena.bool_false
                } else {
                    arena.bool_true
                }
            }
            ExprNode::Gt(..) | ExprNode::Ge(..) | ExprNode::Eq_(..) | ExprNode::Ne(..) => {
                let r = rel_of(arena, id).unwrap_or(Rel {
                    a: id,
                    b: id,
                    mask: ALL,
                });
                if pol {
                    fold_rel(arena, id, r)
                } else {
                    negated_rel(arena, id, r)
                }
            }
            ExprNode::And(ch) => {
                let kids: SmallVec<[ExprId; 6]> = ch
                    .iter()
                    .map(|c| memo.get(&(*c, pol)).copied().unwrap_or(*c))
                    .collect();
                if pol {
                    arena.and(&kids)
                } else {
                    arena.or(&kids)
                }
            }
            ExprNode::Or(ch) => {
                let kids: SmallVec<[ExprId; 6]> = ch
                    .iter()
                    .map(|c| memo.get(&(*c, pol)).copied().unwrap_or(*c))
                    .collect();
                if pol {
                    arena.or(&kids)
                } else {
                    arena.and(&kids)
                }
            }
            ExprNode::Not(x) => memo.get(&(x, !pol)).copied().unwrap_or(id),
            _ => {
                if pol {
                    id
                } else {
                    arena.not(id)
                }
            }
        };
        memo.insert((id, pol), result);
    }
    memo.get(&(root, true)).copied().unwrap_or(root)
}

// ═══════════════════════════════════════════════════════════════════════════
// Flatten / fold / absorb
// ═══════════════════════════════════════════════════════════════════════════

/// What a connective "knows" about its literals, for reducing dual
/// children in context.
#[derive(Default)]
struct Context {
    /// pair → mask of states known possible in this context
    pairs: FxHashMap<(ExprId, ExprId), u8>,
    /// opaque atom → known truth value
    atoms: FxHashMap<ExprId, bool>,
}

/// Simplify one flattened connective whose children are already
/// simplified.  `is_and` selects `And` (else `Or`).
fn simplify_connective(arena: &mut Arena, is_and: bool, children: &[ExprId]) -> ExprId {
    let identity = if is_and {
        arena.bool_true
    } else {
        arena.bool_false
    };
    let absorbing = if is_and {
        arena.bool_false
    } else {
        arena.bool_true
    };

    // 1. Flatten + constants + dedupe.
    let mut lits: Vec<ExprId> = Vec::new();
    let mut seen: FxHashSet<ExprId> = FxHashSet::default();
    let mut work: Vec<ExprId> = children.iter().rev().copied().collect();
    while let Some(c) = work.pop() {
        let same = match arena.node(c) {
            ExprNode::And(ch) if is_and => Some(ch.clone()),
            ExprNode::Or(ch) if !is_and => Some(ch.clone()),
            _ => None,
        };
        if let Some(ch) = same {
            for &k in ch.iter().rev() {
                work.push(k);
            }
            continue;
        }
        if c == identity {
            continue;
        }
        if c == absorbing {
            return absorbing;
        }
        if seen.insert(c) {
            lits.push(c);
        }
    }

    // 2. Merge relationals on the same pair; build the context.
    let mut ctx = Context::default();
    let mut pair_order: Vec<(ExprId, ExprId)> = Vec::new();
    let mut of_pair: FxHashMap<(ExprId, ExprId), SmallVec<[ExprId; 2]>> = FxHashMap::default();
    let mut others: Vec<ExprId> = Vec::new();
    for &l in &lits {
        if let Some(r) = literal_rel(arena, l) {
            let key = (r.a, r.b);
            of_pair.entry(key).or_default().push(l);
            let entry = ctx.pairs.entry(key).or_insert_with(|| {
                pair_order.push(key);
                if is_and { ALL } else { 0 }
            });
            if is_and {
                *entry &= r.mask;
            } else {
                *entry |= r.mask;
            }
        } else {
            others.push(l);
        }
    }
    let mut merged: Vec<ExprId> = Vec::new();
    for key in &pair_order {
        let mask = ctx.pairs[key];
        let states = pair_states(arena, key.0, key.1);
        // What the context says of the pair, among the states it can take.
        let known = if is_and { mask } else { ALL & !mask };
        ctx.pairs.insert(*key, known & states);
        let Some(e) = fold_pair(
            arena,
            Rel {
                a: key.0,
                b: key.1,
                mask,
            },
        ) else {
            // No single relation: the literals stay as they are.
            merged.extend(of_pair.remove(key).unwrap_or_default());
            continue;
        };
        if e == absorbing {
            return absorbing;
        }
        if e != identity {
            merged.push(e);
        }
    }
    // (In an `Or`, a pair with mask m means "the state is NOT in m" for the
    // purpose of reducing sibling `And`s: the complement is stored.)

    // 3. Opaque literals: complement detection + context.
    let mut opaque: Vec<ExprId> = Vec::new();
    let mut duals: Vec<ExprId> = Vec::new();
    for &l in &others {
        let is_dual = match arena.node(l) {
            ExprNode::Or(_) => is_and,
            ExprNode::And(_) => !is_and,
            _ => false,
        };
        if is_dual {
            duals.push(l);
            continue;
        }
        let (atom, val) = match arena.node(l) {
            ExprNode::Not(x) => (*x, false),
            _ => (l, true),
        };
        // In an `And` the literal is true; in an `Or` it is false.
        let known = if is_and { val } else { !val };
        if let Some(&prev) = ctx.atoms.get(&atom)
            && prev != known
        {
            return absorbing;
        }
        ctx.atoms.insert(atom, known);
        opaque.push(l);
    }

    // 4. Reduce dual children in context (absorption and its relatives).
    let mut reduced_duals: Vec<ExprId> = Vec::new();
    for &d in &duals {
        let kids: SmallVec<[ExprId; 6]> = match arena.node(d) {
            ExprNode::Or(ch) | ExprNode::And(ch) => ch.clone(),
            _ => SmallVec::new(),
        };
        // Inside the dual, a literal known TRUE (from context) makes the
        // whole dual equal to the outer identity (drop it); a literal
        // known FALSE is removed from the dual.
        let mut kept: SmallVec<[ExprId; 6]> = SmallVec::new();
        let mut drop_dual = false;
        for &k in &kids {
            let status: Option<bool> = if let Some(r) = literal_rel(arena, k) {
                match ctx.pairs.get(&(r.a, r.b)) {
                    Some(&known) => {
                        if known & !r.mask == 0 {
                            Some(true) // known ⊆ mask
                        } else if known & r.mask == 0 {
                            Some(false)
                        } else {
                            None
                        }
                    }
                    None => None,
                }
            } else {
                let (atom, val) = match arena.node(k) {
                    ExprNode::Not(x) => (*x, false),
                    _ => (k, true),
                };
                ctx.atoms.get(&atom).map(|&kn| kn == val)
            };
            // A literal inside the dual is "true for the dual" when the
            // dual is an Or and the literal holds, or when the dual is an
            // And and the literal fails (then the And collapses to false,
            // i.e. the outer Or's identity).
            match status {
                Some(true) => {
                    if is_and {
                        drop_dual = true; // Or child is true → identity for And
                        break;
                    } else {
                        // And child: literal true → remove from And
                        continue;
                    }
                }
                Some(false) => {
                    if is_and {
                        continue; // Or child: literal false → remove from Or
                    } else {
                        drop_dual = true; // And child false → identity for Or
                        break;
                    }
                }
                None => kept.push(k),
            }
        }
        if drop_dual {
            continue;
        }
        let rebuilt = if kept.len() == kids.len() {
            d
        } else if is_and {
            arena.or(&kept) // empty → false → absorbing for And
        } else {
            arena.and(&kept) // empty → true → absorbing for Or
        };
        if rebuilt == absorbing {
            return absorbing;
        }
        if rebuilt != identity {
            reduced_duals.push(rebuilt);
        }
    }

    // 4b. Consensus / resolution among the dual children:
    //   (C ∧ l) ∨ (C ∧ ¬l) → C          (C ∨ l) ∧ (C ∨ ¬l) → C
    // and the consensus theorem (a term implied by the resolvent of two
    // others is redundant).
    let reduced_duals = consensus(arena, is_and, reduced_duals);
    if reduced_duals.contains(&absorbing) {
        return absorbing;
    }

    // 5. Assemble deterministically.
    let mut out: Vec<ExprId> =
        Vec::with_capacity(merged.len() + opaque.len() + reduced_duals.len());
    out.extend(merged);
    out.extend(opaque);
    out.extend(reduced_duals);
    let mut seen2: FxHashSet<ExprId> = FxHashSet::default();
    out.retain(|c| seen2.insert(*c));
    out.sort_by(|&x, &y| arena.sort_key(x).cmp(arena.sort_key(y)));
    if out.is_empty() {
        identity
    } else if out.len() == 1 {
        out[0]
    } else if is_and {
        arena.and(&out)
    } else {
        arena.or(&out)
    }
}

/// Outcome of comparing two dual children in [`consensus`].
enum Resolution {
    /// Both terms are replaced by this one (they differed in a single
    /// literal position and the two literals combine).
    Merge(Vec<ExprId>),
    /// The two terms differ in one complementary literal (plus possibly
    /// others); any third term containing every literal of this resolvent
    /// is redundant.
    Redundant(Vec<ExprId>),
}

/// Compare two dual children (`And`-terms inside an `Or` when `is_and`
/// is `false`, `Or`-clauses inside an `And` when it is `true`) given as
/// sorted literal lists.
fn resolve(arena: &mut Arena, is_and: bool, t1: &[ExprId], t2: &[ExprId]) -> Option<Resolution> {
    let common: Vec<ExprId> = t1.iter().copied().filter(|l| t2.contains(l)).collect();
    let d1: Vec<ExprId> = t1.iter().copied().filter(|l| !t2.contains(l)).collect();
    let d2: Vec<ExprId> = t2.iter().copied().filter(|l| !t1.contains(l)).collect();
    if d1.is_empty() || d2.is_empty() {
        return None; // subsumption is handled by the fixpoint / absorption
    }

    // Two literals "combine" when they are relationals on the same pair
    // (the connective inside the dual merges their masks) or an opaque
    // atom and its negation.  `None` = do not combine; `Some(None)` =
    // the combination is the dual's identity (the position disappears);
    // `Some(Some(l))` = the combined literal.
    let combine = |arena: &mut Arena, l1: ExprId, l2: ExprId| -> Option<Option<ExprId>> {
        if let (Some(r1), Some(r2)) = (literal_rel(arena, l1), literal_rel(arena, l2))
            && (r1.a, r1.b) == (r2.a, r2.b)
        {
            // Inside an Or-term (`is_and == false`) the literals are
            // conjoined across terms as `l1 ∨ l2` (mask union); inside an
            // And-clause they combine as `l1 ∧ l2` (mask intersection).
            let mask = if is_and {
                r1.mask & r2.mask
            } else {
                r1.mask | r2.mask
            };
            let folded = fold_pair(arena, Rel { mask, ..r1 })?;
            let identity_inside = if is_and {
                arena.bool_false
            } else {
                arena.bool_true
            };
            return Some(if folded == identity_inside {
                None
            } else {
                Some(folded)
            });
        }
        if neg_lit(arena, l1) == l2 {
            return Some(None);
        }
        None
    };

    if d1.len() == 1 && d2.len() == 1 {
        if let Some(combined) = combine(arena, d1[0], d2[0]) {
            let mut term = common;
            if let Some(l) = combined {
                term.push(l);
                term.sort_by(|&x, &y| arena.sort_key(x).cmp(arena.sort_key(y)));
            }
            return Some(Resolution::Merge(term));
        }
        return None;
    }

    // Exactly one complementary pair across the differing literals → the
    // resolvent `(t1 \ l) ∪ (t2 \ ¬l)` is implied by `t1 ∨ t2` (resp.
    // implies `t1 ∧ t2`), so a third term containing it is redundant.
    let mut pair: Option<(ExprId, ExprId)> = None;
    for &l1 in &d1 {
        for &l2 in &d2 {
            if combine(arena, l1, l2) == Some(None) {
                if pair.is_some() {
                    return None; // two complementary positions: no consensus
                }
                pair = Some((l1, l2));
            }
        }
    }
    let (l1, l2) = pair?;
    let mut resolvent: Vec<ExprId> = t1.iter().copied().filter(|&l| l != l1).collect();
    for &l in t2 {
        if l != l2 && !resolvent.contains(&l) {
            resolvent.push(l);
        }
    }
    Some(Resolution::Redundant(resolvent))
}

/// Consensus / resolution among the dual children of a connective
/// (bounded by [`MAX_CONSENSUS_TERMS`] and [`MAX_CONSENSUS_STEPS`]).
///
/// * `(C ∧ l) ∨ (C ∧ ¬l) → C`, and more generally two terms differing in
///   one position whose literals combine (`x > 0` with `x = 0` → `x ≥ 0`);
/// * consensus theorem: with `(C₁ ∧ l) ∨ (C₂ ∧ ¬l)` present, a term that
///   contains every literal of `C₁ ∪ C₂` is dropped.
///
/// The dual statements hold for `Or`-clauses inside an `And`.
fn consensus(arena: &mut Arena, is_and: bool, duals: Vec<ExprId>) -> Vec<ExprId> {
    if duals.len() < 2 || duals.len() > MAX_CONSENSUS_TERMS {
        return duals;
    }
    // A clause reduced to one literal may be a connective of the outer kind
    // (`(p = u ∧ c) ∨ u > p` beside `p ≥ u` is `p = u ∧ c`): one literal, not the
    // clause of its parts, as it was read up to 0.63.
    let mut terms: Vec<Vec<ExprId>> = duals
        .iter()
        .map(|&d| match arena.node(d) {
            ExprNode::Or(ch) if is_and => ch.to_vec(),
            ExprNode::And(ch) if !is_and => ch.to_vec(),
            _ => vec![d],
        })
        .collect();
    let mut budget = MAX_CONSENSUS_STEPS;
    let mut changed = true;
    let mut any_change = false;
    'restart: while changed && budget > 0 {
        changed = false;
        for i in 0..terms.len() {
            for j in (i + 1)..terms.len() {
                budget -= 1;
                if budget == 0 {
                    break 'restart;
                }
                match resolve(arena, is_and, &terms[i], &terms[j]) {
                    Some(Resolution::Merge(term)) => {
                        tracing::trace!("consensus: merged two terms differing in one literal");
                        terms[i] = term;
                        terms.remove(j);
                        changed = true;
                        any_change = true;
                        continue 'restart;
                    }
                    Some(Resolution::Redundant(resolvent)) => {
                        let before = terms.len();
                        let (ti, tj) = (terms[i].clone(), terms[j].clone());
                        terms.retain(|t| {
                            *t == ti || *t == tj || !resolvent.iter().all(|l| t.contains(l))
                        });
                        if terms.len() != before {
                            tracing::trace!("consensus: dropped a term implied by a resolvent");
                            changed = true;
                            any_change = true;
                            continue 'restart;
                        }
                    }
                    None => {}
                }
            }
        }
    }
    if !any_change {
        return duals;
    }
    // An empty term is the dual's identity (`true` inside an `Or`, `false`
    // inside an `And`), i.e. the outer connective's absorbing element.
    if terms.iter().any(Vec::is_empty) {
        return vec![if is_and {
            arena.bool_false
        } else {
            arena.bool_true
        }];
    }
    terms
        .into_iter()
        .map(|t| {
            if t.len() == 1 {
                t[0]
            } else if is_and {
                arena.or(&t)
            } else {
                arena.and(&t)
            }
        })
        .collect()
}

/// One bottom-up pass over an NNF expression.
fn simplify_pass(arena: &mut Arena, root: ExprId) -> ExprId {
    let order = bool_post_order(arena, root);
    let mut cache: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    for &id in &order {
        let new = match arena.node(id).clone() {
            ExprNode::And(ch) => {
                let kids: SmallVec<[ExprId; 6]> = ch
                    .iter()
                    .map(|c| cache.get(c).copied().unwrap_or(*c))
                    .collect();
                simplify_connective(arena, true, &kids)
            }
            ExprNode::Or(ch) => {
                let kids: SmallVec<[ExprId; 6]> = ch
                    .iter()
                    .map(|c| cache.get(c).copied().unwrap_or(*c))
                    .collect();
                simplify_connective(arena, false, &kids)
            }
            ExprNode::Not(x) => {
                let nx = cache.get(&x).copied().unwrap_or(x);
                neg_lit(arena, nx)
            }
            ExprNode::Gt(..) | ExprNode::Ge(..) | ExprNode::Eq_(..) | ExprNode::Ne(..) => {
                match rel_of(arena, id) {
                    Some(r) => fold_rel(arena, id, r),
                    None => id,
                }
            }
            _ => id,
        };
        cache.insert(id, new);
    }
    cache.get(&root).copied().unwrap_or(root)
}

/// Simplify a boolean expression (see module docs).
pub(crate) fn simplify_bool(arena: &mut Arena, root: ExprId) -> ExprId {
    let mut cur = root;
    for _ in 0..MAX_SIMPLIFY_PASSES {
        let n = to_nnf(arena, cur);
        let s = simplify_pass(arena, n);
        if s == cur {
            break;
        }
        cur = s;
    }
    cur
}

/// Simplify the numeric operands of every relational atom with the
/// numeric simplification engine, then apply [`simplify_bool`].
///
/// Operands are simplified individually (memoised), which keeps the cost
/// linear in the number of atoms instead of running the whole engine over
/// a large boolean tree.
///
/// Every atom that `eval` decides is replaced by its truth value first,
/// by `eval`'s own decision ([`decide_relation`]: the rational difference,
/// the square-root tower, the minimal polynomial, the certified sign), and
/// again after its operands are simplified.  Up to 0.44 the two sides
/// were simplified separately and that decision never ran:
/// `Eq(cos(π/8), √(2 + √2)/2).simplify()` stayed a relation while
/// `eval` gave `True`.
///
/// [`decide_relation`]: crate::transforms::eval::decide_relation
pub(crate) fn simplify_bool_full(arena: &mut Arena, root: ExprId) -> ExprId {
    use crate::simplify::simplify_engine::{SimplifyOpts, unified_simplify};
    use crate::transforms::eval::decide_relation;

    let atoms_list = atoms(arena, root);
    let opts = SimplifyOpts::default();
    let mut operand_memo: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let mut pairs: Vec<(ExprId, ExprId)> = Vec::new();
    let truth = |arena: &Arena, t: bool| if t { arena.bool_true } else { arena.bool_false };
    for atom in atoms_list {
        let (a, b) = match arena.node(atom) {
            ExprNode::Gt(a, b) | ExprNode::Ge(a, b) | ExprNode::Eq_(a, b) | ExprNode::Ne(a, b) => {
                (*a, *b)
            }
            _ => continue,
        };
        if let Some(t) = decide_relation(arena, atom) {
            pairs.push((atom, truth(arena, t)));
            continue;
        }
        if order_fails_for_any_sides(arena, atom) {
            pairs.push((atom, truth(arena, false)));
            continue;
        }
        let mut simp = |arena: &mut Arena, e: ExprId| -> ExprId {
            if let Some(&s) = operand_memo.get(&e) {
                return s;
            }
            let s = unified_simplify(arena, e, &opts).expr;
            operand_memo.insert(e, s);
            s
        };
        let na = simp(arena, a);
        let nb = simp(arena, b);
        if na == a && nb == b {
            continue;
        }
        let new_atom = match arena.node(atom).clone() {
            ExprNode::Gt(..) => arena.gt(na, nb),
            ExprNode::Ge(..) => arena.ge(na, nb),
            ExprNode::Eq_(..) => arena.eq_(na, nb),
            _ => arena.ne_(na, nb),
        };
        let new_atom = match decide_relation(arena, new_atom) {
            Some(t) => truth(arena, t),
            None => new_atom,
        };
        pairs.push((atom, new_atom));
    }
    let rebuilt = if pairs.is_empty() {
        root
    } else {
        arena.subs_map_structural(root, &pairs)
    };
    simplify_bool(arena, rebuilt)
}

// ═══════════════════════════════════════════════════════════════════════════
// CNF / DNF
// ═══════════════════════════════════════════════════════════════════════════

/// A clause is a list of literals.  In CNF mode a clause is a disjunction
/// (and the list of clauses a conjunction); in DNF mode the roles swap.
type Clauses = Vec<Vec<ExprId>>;

/// Combine two clause lists by cross product (the "distributing" side).
fn cross(a: &Clauses, b: &Clauses) -> Option<Clauses> {
    if a.len().saturating_mul(b.len()) > MAX_CLAUSES {
        return None;
    }
    let la: usize = a.iter().map(Vec::len).sum();
    let lb: usize = b.iter().map(Vec::len).sum();
    if la
        .saturating_mul(b.len())
        .saturating_add(lb.saturating_mul(a.len()))
        > MAX_LITERALS
    {
        return None;
    }
    let mut out = Vec::with_capacity(a.len() * b.len());
    for x in a {
        for y in b {
            let mut c = x.clone();
            for &l in y {
                if !c.contains(&l) {
                    c.push(l);
                }
            }
            out.push(c);
        }
    }
    Some(out)
}

/// Simplify a clause: merge relationals on the same pair, detect
/// complementary literals.  Returns `None` if the clause is trivially
/// the absorbing element (a tautological disjunction / contradictory
/// conjunction).
fn clean_clause(arena: &mut Arena, clause: &[ExprId], cnf: bool) -> Option<Vec<ExprId>> {
    // In CNF a clause is an Or (merge masks by union); in DNF an And.
    let e = simplify_connective(arena, !cnf, clause);
    let absorbing = if cnf {
        arena.bool_true
    } else {
        arena.bool_false
    };
    let identity = if cnf {
        arena.bool_false
    } else {
        arena.bool_true
    };
    if e == absorbing {
        return None;
    }
    if e == identity {
        return Some(Vec::new());
    }
    match arena.node(e) {
        ExprNode::Or(ch) if cnf => Some(ch.iter().copied().collect()),
        ExprNode::And(ch) if !cnf => Some(ch.iter().copied().collect()),
        _ => Some(vec![e]),
    }
}

fn distribute(arena: &mut Arena, root: ExprId, cnf: bool) -> ExprId {
    let nnf = simplify_bool(arena, root);
    if nnf == arena.bool_true || nnf == arena.bool_false {
        return nnf;
    }
    let order = bool_post_order(arena, nnf);
    let mut memo: FxHashMap<ExprId, Clauses> = FxHashMap::default();
    for &id in &order {
        let clauses: Clauses = match arena.node(id).clone() {
            ExprNode::And(ch) | ExprNode::Or(ch) => {
                let is_and = matches!(arena.node(id), ExprNode::And(_));
                // "concat" side: And in CNF, Or in DNF.
                let concat = is_and == cnf;
                let mut acc: Clauses = if concat { Vec::new() } else { vec![Vec::new()] };
                for c in &ch {
                    let sub = memo.get(c).cloned().unwrap_or_else(|| vec![vec![*c]]);
                    if concat {
                        acc.extend(sub);
                    } else {
                        match cross(&acc, &sub) {
                            Some(x) => acc = x,
                            None => return nnf, // blow-up guard
                        }
                    }
                    if acc.len() > MAX_CLAUSES
                        || acc.iter().map(Vec::len).sum::<usize>() > MAX_LITERALS
                    {
                        return nnf;
                    }
                }
                acc
            }
            ExprNode::BoolTrue => {
                if cnf {
                    Vec::new()
                } else {
                    vec![Vec::new()]
                }
            }
            ExprNode::BoolFalse => {
                if cnf {
                    vec![Vec::new()]
                } else {
                    Vec::new()
                }
            }
            _ => vec![vec![id]],
        };
        memo.insert(id, clauses);
    }
    let raw = memo.remove(&nnf).unwrap_or_default();

    // Clean clauses and drop subsumed / duplicate ones.
    let mut cleaned: Vec<Vec<ExprId>> = Vec::new();
    for c in &raw {
        if let Some(cc) = clean_clause(arena, c, cnf) {
            if cc.is_empty() {
                // Empty clause: identity of the inner connective, i.e. the
                // absorbing element of the outer one.
                return if cnf {
                    arena.bool_false
                } else {
                    arena.bool_true
                };
            }
            cleaned.push(cc);
        }
    }
    cleaned.sort_by_key(Vec::len);
    // Subsumption is quadratic; only worth it for modest clause counts.
    let check_subsumption = cleaned.len() <= 512;
    let mut kept: Vec<Vec<ExprId>> = Vec::new();
    let mut seen: FxHashSet<Vec<ExprId>> = FxHashSet::default();
    for c in cleaned {
        if !seen.insert(c.clone()) {
            continue;
        }
        let subsumed = check_subsumption && kept.iter().any(|k| k.iter().all(|l| c.contains(l)));
        if !subsumed {
            kept.push(c);
        }
    }
    let inner: Vec<ExprId> = kept
        .iter()
        .map(|c| if cnf { arena.or(c) } else { arena.and(c) })
        .collect();
    let mut inner = inner;
    inner.sort_by(|&x, &y| arena.sort_key(x).cmp(arena.sort_key(y)));
    if cnf {
        arena.and(&inner)
    } else {
        arena.or(&inner)
    }
}

/// Conjunctive normal form.
pub(crate) fn to_cnf(arena: &mut Arena, root: ExprId) -> ExprId {
    distribute(arena, root, true)
}

/// Disjunctive normal form.
pub(crate) fn to_dnf(arena: &mut Arena, root: ExprId) -> ExprId {
    distribute(arena, root, false)
}

// ═══════════════════════════════════════════════════════════════════════════
// Atoms
// ═══════════════════════════════════════════════════════════════════════════

/// Distinct atomic sub-formulas (relationals and opaque propositions), in
/// post-order.  Constants are excluded.
pub(crate) fn atoms(arena: &Arena, root: ExprId) -> Vec<ExprId> {
    bool_post_order(arena, root)
        .into_iter()
        .filter(|&id| {
            !is_connective(arena, id)
                && !matches!(arena.node(id), ExprNode::BoolTrue | ExprNode::BoolFalse)
        })
        .collect()
}

// ═══════════════════════════════════════════════════════════════════════════
// Propositional search
// ═══════════════════════════════════════════════════════════════════════════

enum FNode {
    Const(bool),
    Rel(usize, u8),
    Atom(usize, bool),
    And(Vec<usize>),
    Or(Vec<usize>),
}

struct Formula {
    nodes: Vec<FNode>,
    root: usize,
    pair_keys: Vec<(ExprId, ExprId)>,
    /// The states each pair can take ([`pair_states`]).
    pair_states: Vec<u8>,
    atom_keys: Vec<ExprId>,
}

impl Formula {
    fn build(arena: &mut Arena, root: ExprId) -> Formula {
        let order = bool_post_order(arena, root);
        let mut index: FxHashMap<ExprId, usize> = FxHashMap::default();
        let mut pair_index: FxHashMap<(ExprId, ExprId), usize> = FxHashMap::default();
        let mut atom_index: FxHashMap<ExprId, usize> = FxHashMap::default();
        let mut nodes: Vec<FNode> = Vec::with_capacity(order.len());
        let mut pair_keys = Vec::new();
        let mut atom_keys = Vec::new();

        for &id in &order {
            let node = match arena.node(id) {
                ExprNode::BoolTrue => FNode::Const(true),
                ExprNode::BoolFalse => FNode::Const(false),
                ExprNode::And(ch) => {
                    FNode::And(ch.iter().filter_map(|c| index.get(c).copied()).collect())
                }
                ExprNode::Or(ch) => {
                    FNode::Or(ch.iter().filter_map(|c| index.get(c).copied()).collect())
                }
                ExprNode::Not(x) => {
                    // NNF guarantees `x` is an atom.
                    match rel_of(arena, *x) {
                        Some(r) => {
                            let p = *pair_index.entry((r.a, r.b)).or_insert_with(|| {
                                pair_keys.push((r.a, r.b));
                                pair_keys.len() - 1
                            });
                            FNode::Rel(p, ALL & !r.mask)
                        }
                        None => {
                            let a = *atom_index.entry(*x).or_insert_with(|| {
                                atom_keys.push(*x);
                                atom_keys.len() - 1
                            });
                            FNode::Atom(a, false)
                        }
                    }
                }
                _ => match rel_of(arena, id) {
                    Some(r) => {
                        let p = *pair_index.entry((r.a, r.b)).or_insert_with(|| {
                            pair_keys.push((r.a, r.b));
                            pair_keys.len() - 1
                        });
                        FNode::Rel(p, r.mask)
                    }
                    None => {
                        let a = *atom_index.entry(id).or_insert_with(|| {
                            atom_keys.push(id);
                            atom_keys.len() - 1
                        });
                        FNode::Atom(a, true)
                    }
                },
            };
            index.insert(id, nodes.len());
            nodes.push(node);
        }
        let root = index.get(&root).copied().unwrap_or(0);
        let pair_states = pair_keys
            .iter()
            .map(|&(a, b)| pair_states(arena, a, b))
            .collect();
        Formula {
            nodes,
            root,
            pair_keys,
            pair_states,
            atom_keys,
        }
    }

    fn var_count(&self) -> usize {
        self.pair_keys.len() + self.atom_keys.len()
    }
}

/// Outcome of one unit-propagation round.
enum Prop {
    /// The root is determined under the current assignment.
    Determined(bool),
    /// A forced literal contradicts the assignment.
    Conflict,
    /// Some variable was narrowed; propagate again.
    Changed,
    /// Nothing more can be inferred; branch.
    Stuck,
}

impl Formula {
    /// Bottom-up values of every node under a partial assignment.
    fn values(&self, pairs: &[u8], atoms: &[Option<bool>]) -> Vec<Option<bool>> {
        let mut vals: Vec<Option<bool>> = Vec::with_capacity(self.nodes.len());
        for n in &self.nodes {
            let v = match n {
                FNode::Const(b) => Some(*b),
                FNode::Rel(p, mask) => {
                    let s = pairs[*p];
                    if s & !mask == 0 {
                        Some(true)
                    } else if s & mask == 0 {
                        Some(false)
                    } else {
                        None
                    }
                }
                FNode::Atom(a, pos) => atoms[*a].map(|v| v == *pos),
                FNode::And(ch) => Truth::all(ch.iter().map(|&c| Truth::from(vals[c]))).known(),
                FNode::Or(ch) => Truth::any(ch.iter().map(|&c| Truth::from(vals[c]))).known(),
            };
            vals.push(v);
        }
        vals
    }

    /// Three-valued evaluation under a partial assignment.
    /// `pairs[i]` is the set of states still possible for pair `i`.
    fn eval(&self, pairs: &[u8], atoms: &[Option<bool>]) -> Truth {
        Truth::from(self.values(pairs, atoms)[self.root])
    }

    /// One round of unit propagation towards making the root `target`.
    fn propagate(&self, target: bool, pairs: &mut [u8], atoms: &mut [Option<bool>]) -> Prop {
        let vals = self.values(pairs, atoms);
        if let Some(v) = vals[self.root] {
            return Prop::Determined(v);
        }
        // Top-down wants (children have smaller indices than parents).
        let mut want: Vec<Option<bool>> = vec![None; self.nodes.len()];
        want[self.root] = Some(target);
        let mut changed = false;
        for i in (0..self.nodes.len()).rev() {
            let Some(w) = want[i] else { continue };
            if vals[i].is_some() {
                continue;
            }
            match &self.nodes[i] {
                FNode::Const(_) => {}
                FNode::Rel(p, mask) => {
                    let m = if w { *mask } else { ALL & !mask };
                    let new = pairs[*p] & m;
                    if new == 0 {
                        return Prop::Conflict;
                    }
                    if new != pairs[*p] {
                        pairs[*p] = new;
                        changed = true;
                    }
                }
                FNode::Atom(a, pos) => {
                    let v = w == *pos;
                    match atoms[*a] {
                        Some(cur) if cur != v => return Prop::Conflict,
                        Some(_) => {}
                        None => {
                            atoms[*a] = Some(v);
                            changed = true;
                        }
                    }
                }
                FNode::And(ch) | FNode::Or(ch) => {
                    let is_and = matches!(self.nodes[i], FNode::And(_));
                    // "All children forced" when (And wants true) or (Or wants false);
                    // "single undetermined child forced" otherwise.
                    let all = is_and == w;
                    let undetermined: Vec<usize> =
                        ch.iter().copied().filter(|&c| vals[c].is_none()).collect();
                    let forced: &[usize] = if all || undetermined.len() == 1 {
                        &undetermined
                    } else {
                        &[]
                    };
                    for &c in forced {
                        match want[c] {
                            Some(prev) if prev != w => return Prop::Conflict,
                            _ => want[c] = Some(w),
                        }
                    }
                }
            }
        }
        if changed { Prop::Changed } else { Prop::Stuck }
    }
}

/// Search for an assignment under which the formula evaluates to
/// `target`.  Returns `True` if one exists, `False` if none exists,
/// `Unknown` if the budget was exhausted.
fn search_for(f: &Formula, target: bool) -> Truth {
    if f.var_count() > MAX_SAT_VARS {
        return Truth::Unknown;
    }
    let pairs = f.pair_states.clone();
    let atoms = vec![None; f.atom_keys.len()];
    let mut budget = SAT_BUDGET;
    search_rec(f, target, pairs, atoms, &mut budget)
}

/// DPLL with unit propagation.  Recursion depth is bounded by the number
/// of variables (≤ 24), not by the size of the expression tree.
fn search_rec(
    f: &Formula,
    target: bool,
    mut pairs: Vec<u8>,
    mut atoms: Vec<Option<bool>>,
    budget: &mut usize,
) -> Truth {
    loop {
        if *budget == 0 {
            return Truth::Unknown;
        }
        *budget -= 1;
        match f.propagate(target, &mut pairs, &mut atoms) {
            Prop::Determined(v) => return Truth::from_bool(v == target),
            Prop::Conflict => return Truth::False,
            Prop::Changed => continue,
            Prop::Stuck => break,
        }
    }
    // Branch on the most constrained undecided pair first.
    let pick = pairs
        .iter()
        .enumerate()
        .filter(|(_, s)| s.count_ones() > 1)
        .min_by_key(|(_, s)| s.count_ones())
        .map(|(i, _)| i);
    if let Some(i) = pick {
        let allowed = pairs[i];
        for state in [LT, EQ, GT, APART, SAME] {
            if allowed & state == 0 {
                continue;
            }
            let mut p2 = pairs.clone();
            p2[i] = state;
            match search_rec(f, target, p2, atoms.clone(), budget) {
                Truth::True => return Truth::True,
                Truth::False => {}
                Truth::Unknown => return Truth::Unknown,
            }
        }
        return Truth::False;
    }
    if let Some(i) = atoms.iter().position(Option::is_none) {
        for v in [true, false] {
            let mut a2 = atoms.clone();
            a2[i] = Some(v);
            match search_rec(f, target, pairs.clone(), a2, budget) {
                Truth::True => return Truth::True,
                Truth::False => {}
                Truth::Unknown => return Truth::Unknown,
            }
        }
        return Truth::False;
    }
    // Fully assigned but undetermined cannot happen.
    Truth::Unknown
}

/// The assumptions that restrict a symbol's value on the real line (sign,
/// integrality, rationality, …), or that it is not a real variable at all
/// (imaginary, infinite).
const RESTRICTING: Props = Props::POSITIVE
    .union(Props::NEGATIVE)
    .union(Props::NONNEGATIVE)
    .union(Props::NONPOSITIVE)
    .union(Props::ZERO)
    .union(Props::NONZERO)
    .union(Props::INTEGER)
    .union(Props::RATIONAL)
    .union(Props::IRRATIONAL)
    .union(Props::ALGEBRAIC)
    .union(Props::TRANSCENDENTAL)
    .union(Props::EVEN)
    .union(Props::ODD)
    .union(Props::PRIME)
    .union(Props::COMPOSITE)
    .union(Props::IMAGINARY)
    .union(Props::INFINITE);

/// Does the symbol range over all of ℝ, i.e. carry no assumption that
/// restricts its value (sign, integrality, rationality, …)?  Not being
/// imaginary or infinite does not: those are what `Real` itself implies,
/// and up to 0.41 a symbol declared `Real` was taken for a restricted one
/// (`x > 1 → x > 0` was undecided for a real `x`, a tautology for a
/// symbol without assumptions).
fn symbol_is_free(arena: &Arena, sym: ExprId) -> bool {
    match arena.node(sym) {
        ExprNode::Symbol(sid) => {
            let a = arena.symbol_assumptions(*sid);
            !a.known_true.intersects(RESTRICTING)
                && !a
                    .known_false
                    .intersects(RESTRICTING - Props::IMAGINARY - Props::INFINITE)
                && !Truth::from(a.query(Props::REAL)).is_false()
        }
        _ => false,
    }
}

/// The values on the real line a symbol with restricting assumptions
/// takes, for the exact univariate decision ([`univariate_status`]).
enum Domain {
    /// A union of intervals (a half-line, `ℝ ∖ {0}`, `{0}`, …).
    Reals(ExprId),
    /// The integers in the set with every declared parity, primality and
    /// sign property ([`integer_admissible`]).
    Integers(ExprId, crate::base::assumptions::Assumptions),
}

/// The [`Domain`] of a symbol whose restricting assumptions are signs
/// (true or false), zero, nonzero, or integrality with parity and
/// primality; `None` for any other restriction (rational, irrational,
/// algebraic, …: not a union of intervals or of integers in one), for a
/// symbol that is not a real variable, and for a non-symbol.
fn restricted_domain(arena: &mut Arena, sym: ExprId) -> Option<Domain> {
    use crate::base::interval::IntervalKind;
    let ExprNode::Symbol(sid) = arena.node(sym) else {
        return None;
    };
    let a = arena.symbol_assumptions(*sid);
    if Truth::from(a.query(Props::REAL)).is_false()
        || a.known_true.intersects(Props::IMAGINARY | Props::INFINITE)
    {
        return None;
    }
    let parity = Props::EVEN | Props::ODD | Props::PRIME | Props::COMPOSITE;
    let kind = Props::RATIONAL | Props::IRRATIONAL | Props::ALGEBRAIC | Props::TRANSCENDENTAL;
    let integer = Truth::from(a.query(Props::INTEGER)).is_true();
    // An integer is rational and algebraic, which restricts it no further;
    // its parity and primality are decided per integer.
    let unsupported = if integer {
        a.known_true
            .intersects(Props::IRRATIONAL | Props::TRANSCENDENTAL)
            || a.known_false.intersects(Props::RATIONAL | Props::ALGEBRAIC)
    } else {
        a.known_true.intersects(kind | parity)
            || a.known_false.intersects(kind | parity | Props::INTEGER)
    };
    if unsupported {
        return None;
    }
    let (zero, inf, ninf) = (arena.zero, arena.infinity, arena.neg_infinity);
    let open = IntervalKind::Open;
    let holds = |p: Props| Truth::from(a.query(p)).is_true();
    let fails = |p: Props| Truth::from(a.query(p)).is_false();
    let mut parts: Vec<ExprId> = Vec::new();
    if holds(Props::POSITIVE) || fails(Props::NONPOSITIVE) {
        parts.push(arena.interval(zero, inf, open));
    }
    if holds(Props::NEGATIVE) || fails(Props::NONNEGATIVE) {
        parts.push(arena.interval(ninf, zero, open));
    }
    if holds(Props::NONNEGATIVE) || fails(Props::NEGATIVE) {
        parts.push(arena.interval(zero, inf, IntervalKind::RightOpen));
    }
    if holds(Props::NONPOSITIVE) || fails(Props::POSITIVE) {
        parts.push(arena.interval(ninf, zero, IntervalKind::LeftOpen));
    }
    if holds(Props::ZERO) || fails(Props::NONZERO) {
        parts.push(arena.finite_set(&[zero]));
    }
    if holds(Props::NONZERO) || fails(Props::ZERO) {
        let below = arena.interval(ninf, zero, open);
        let above = arena.interval(zero, inf, open);
        parts.push(arena.set_union(&[below, above]));
    }
    let set = match parts.len() {
        // the whole real line (the universal set is not it: the set
        // evaluator keeps `U \ A` as it is)
        0 => arena.interval(ninf, inf, open),
        _ => {
            let meet = arena.set_intersection(&parts);
            crate::transforms::sets::simplify_set(arena, meet)
        }
    };
    Some(if integer {
        Domain::Integers(set, a)
    } else {
        Domain::Reals(set)
    })
}

/// Is `n` a prime?
fn is_small_prime(n: i64) -> bool {
    n >= 2 && (2..).take_while(|d| d * d <= n).all(|d| n % d != 0)
}

/// Does the integer `n` have every property declared of the symbol (true
/// or false) that an integer decides: zero, sign, parity, prime, composite?
fn integer_admissible(a: &crate::base::assumptions::Assumptions, n: i64) -> bool {
    [
        (Props::ZERO, n == 0),
        (Props::NONZERO, n != 0),
        (Props::POSITIVE, n > 0),
        (Props::NEGATIVE, n < 0),
        (Props::NONNEGATIVE, n >= 0),
        (Props::NONPOSITIVE, n <= 0),
        (Props::EVEN, n % 2 == 0),
        (Props::ODD, n % 2 != 0),
        (Props::PRIME, is_small_prime(n)),
        (Props::COMPOSITE, n > 1 && !is_small_prime(n)),
    ]
    .into_iter()
    .all(|(p, holds)| a.query(p).is_none_or(|v| v == holds))
}

/// Largest magnitude of an interval end that [`holds_admissible_integer`]
/// takes.
const MAX_INTEGER_END: i64 = 1 << 40;
/// Largest number of integers of an interval it enumerates.
const MAX_INTEGERS_ENUMERATED: i64 = 4096;
/// Largest magnitude of the integers it tests for primality (by trial
/// division).
const MAX_PRIMALITY_TESTED: i64 = 1 << 20;

/// The integer of an interval end: the least integer in the interval for
/// its lower end, the largest for its upper end (`Ok(None)` for an
/// infinite end); `Err(())` when the end is not compared exactly with the
/// integers next to it, or is too large.
fn integer_end(arena: &mut Arena, end: ExprId, open: bool, upper: bool) -> Result<Option<i64>, ()> {
    use std::cmp::Ordering;
    if end == arena.infinity || end == arena.neg_infinity {
        return Ok(None);
    }
    let f = crate::transforms::evalf::eval_const_f64(arena, end).ok_or(())?;
    if !f.is_finite() || f.abs() > MAX_INTEGER_END as f64 {
        return Err(());
    }
    // `n = ⌊end⌋`, confirmed by exact comparisons with `n` and `n + 1`.
    let n = f.floor() as i64;
    let (n, at) = [n - 1, n, n + 1]
        .into_iter()
        .find_map(|n| {
            let lo = arena.int(n);
            let hi = arena.int(n + 1);
            let ge = crate::transforms::sets::cmp_exprs(arena, end, lo)?;
            let lt = crate::transforms::sets::cmp_exprs(arena, end, hi)?;
            (ge != Ordering::Less && lt == Ordering::Less).then_some((n, ge == Ordering::Equal))
        })
        .ok_or(())?;
    Ok(Some(match (upper, at, open) {
        // the largest integer `≤ end` (`< end` when open)
        (true, true, true) => n - 1,
        (true, _, _) => n,
        // the least integer `≥ end` (`> end` when open)
        (false, true, false) => n,
        (false, _, _) => n + 1,
    }))
}

/// Does the set (exact, as intervals) hold an integer with every declared
/// property of `a`?  `Unknown` when an end is not compared exactly, or an
/// interval holds too many integers to enumerate while a primality
/// property is declared.
fn holds_admissible_integer(
    arena: &mut Arena,
    set: ExprId,
    a: &crate::base::assumptions::Assumptions,
) -> Truth {
    let Some(intervals) = crate::transforms::sets::as_intervals(arena, set) else {
        return Truth::Unknown;
    };
    // The admissible integers are, above 2 and below −2, either none or
    // infinitely many (sign and parity are periodic there, and there are
    // infinitely many primes and composites of either parity but 2): a
    // window far out decides which.  1000003 is a prime.
    const FAR: i64 = 1_000_000;
    let unbounded_above = (FAR..FAR + 16).any(|n| integer_admissible(a, n));
    let unbounded_below = (-FAR - 16..-FAR).any(|n| integer_admissible(a, n));
    let primality = a.query(Props::PRIME).is_some() || a.query(Props::COMPOSITE).is_some();
    for iv in intervals {
        let Ok(lo) = integer_end(arena, iv.lower, iv.kind.lower_open(), false) else {
            return Truth::Unknown;
        };
        let Ok(hi) = integer_end(arena, iv.upper, iv.kind.upper_open(), true) else {
            return Truth::Unknown;
        };
        if (hi.is_none() && unbounded_above) || (lo.is_none() && unbounded_below) {
            return Truth::True;
        }
        // Every admissible integer of an unbounded end lies in a bounded
        // range: primes and composites above 1, a finite set within ±2.
        let lo = lo.unwrap_or(if unbounded_below {
            -MAX_INTEGER_END
        } else {
            -2
        });
        let hi = hi.unwrap_or(if unbounded_above { MAX_INTEGER_END } else { 2 });
        if lo > hi {
            continue;
        }
        if primality && lo.abs().max(hi.abs()) > MAX_PRIMALITY_TESTED {
            return Truth::Unknown;
        }
        if hi - lo >= MAX_INTEGERS_ENUMERATED {
            // Without primality, admissibility is a matter of sign and
            // parity: the ends of the range and the integers around 0 show
            // every admissible kind it holds.  Primes are not enumerated
            // that far.
            if primality {
                return Truth::Unknown;
            }
            let near_zero = (-2..=2).filter(|n| (lo..=hi).contains(n));
            if (lo..lo + 4)
                .chain(hi - 3..=hi)
                .chain(near_zero)
                .any(|n| integer_admissible(a, n))
            {
                return Truth::True;
            }
            continue;
        }
        if (lo..=hi).any(|n| integer_admissible(a, n)) {
            return Truth::True;
        }
    }
    Truth::False
}

/// Are the relational pairs mutually independent and unconstrained?
///
/// True when every pair `(a, b)` has `a - b` linear in a single free
/// symbol (no restricting assumptions) that occurs in no other pair, and
/// no side that is certainly not real or real at isolated values only.
/// Then every pair can realise each of `<`, `=`, `>` independently of the
/// others, and propositional answers are exact.
fn pairs_independent(arena: &mut Arena, f: &Formula) -> bool {
    let mut used: FxHashSet<ExprId> = FxHashSet::default();
    let mut cache = AssumptionCache::new();
    for (&(a, b), &states) in f.pair_keys.iter().zip(&f.pair_states) {
        // Equal sides that are not real: possible by their shape only.
        if states & SAME != 0 {
            return false;
        }
        // Only real sides realise `<` and `>`: a pair with a side that is
        // certainly not real is no free choice, whatever the difference is
        // (up to 0.59 `t + i > i` was satisfiable).
        if known_nonreal(arena, &mut cache, a) || known_nonreal(arena, &mut cache, b) {
            return false;
        }
        let d = arena.sub(a, b);
        let d = crate::transforms::eval::eval(arena, d);
        let syms = crate::base::walk::free_symbols(arena, d);
        if syms.len() != 1 || !symbol_is_free(arena, syms[0]) || !used.insert(syms[0]) {
            return false;
        }
        // Nor is one with a side that is real at isolated values of the
        // symbol only (`t + i > 2t + i`: nowhere).
        for side in [a, b] {
            if crate::transforms::inequalities::real_points(arena, side, syms[0]).is_some() {
                return false;
            }
        }
        match crate::poly::polybridge::expr_to_poly(arena, d, syms[0]) {
            Some(p) if p.degree() == Some(1) => {}
            _ => return false,
        }
    }
    true
}

/// If every relational atom of `root` is univariate in one common free
/// symbol that ranges over all of ℝ, return that symbol.
fn single_variable(arena: &Arena, root: ExprId) -> Option<ExprId> {
    let syms = crate::base::walk::free_symbols(arena, root);
    if syms.len() != 1 || !symbol_is_free(arena, syms[0]) {
        return None;
    }
    Some(syms[0])
}

/// `root` with every equation (`=`, `≠`) whose sides are equal as
/// polynomials (`(x + 1)² = x² + 2x + 1`) replaced by `True` (`False`);
/// `None` when the sides of one are equal as rational functions with a
/// denominator in the symbols (`(x² − 1)/(x − 1) = x + 1` fails at `x =
/// 1`, where it is not defined).  The inequality solver takes the solver's
/// "every value" of such an equation for "no root": the solution set of
/// `(x + 1)² = x² + 2x + 1` came out empty (SymPy 1.14: `Reals`), so up to
/// 0.41 the formula was decided a contradiction and not satisfiable.
fn without_identity_equations(arena: &mut Arena, root: ExprId) -> Option<ExprId> {
    let mut done: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    for id in bool_post_order(arena, root) {
        let get = |c: &ExprId| done.get(c).copied().unwrap_or(*c);
        let new = match arena.node(id).clone() {
            ExprNode::And(ch) => {
                let kids: SmallVec<[ExprId; 6]> = ch.iter().map(get).collect();
                if kids[..] == ch[..] {
                    id
                } else {
                    arena.and(&kids)
                }
            }
            ExprNode::Or(ch) => {
                let kids: SmallVec<[ExprId; 6]> = ch.iter().map(get).collect();
                if kids[..] == ch[..] {
                    id
                } else {
                    arena.or(&kids)
                }
            }
            ExprNode::Not(x) => {
                let k = get(&x);
                if k == x { id } else { arena.not(k) }
            }
            ExprNode::Eq_(a, b) | ExprNode::Ne(a, b) => {
                let equation = matches!(arena.node(id), ExprNode::Eq_(..));
                // The numerator multiplied out is 0.
                let d = arena.sub(a, b);
                let (n, den) = crate::poly::polybridge::fraction_parts(arena, d);
                let expanded = crate::transforms::expand::expand(arena, n);
                let expanded = crate::transforms::eval::eval(arena, expanded);
                if !arena.is_zero_structural(expanded) {
                    id
                } else if arena
                    .as_num(den)
                    .is_some_and(|q| !num_traits::Zero::is_zero(q))
                {
                    if equation {
                        arena.bool_true
                    } else {
                        arena.bool_false
                    }
                } else {
                    return None;
                }
            }
            _ => id,
        };
        done.insert(id, new);
    }
    Some(done.get(&root).copied().unwrap_or(root))
}

/// Exact decision via the inequality solver for univariate formulas.
/// Returns `(is_empty, is_full)` of the solution set, known when it is exact.
///
/// A symbol with restricting assumptions ranges over its [`Domain`]: the
/// solution set over ℝ is intersected with it (`is_empty`: no value of
/// the domain satisfies the formula; `is_full`: every value does).  Up to
/// 0.41 such a symbol was refused: `x > 1 → x > 0` for a positive or an
/// integer `x`, `x > 1/2 ∧ x < 3/2 ∧ x ≠ 1` (no integer) for an integer
/// one were undecided.
fn univariate_status(arena: &mut Arena, root: ExprId) -> (Truth, Truth) {
    let Some((empty, full)) = status_on_line(arena, root) else {
        return (Truth::Unknown, Truth::Unknown);
    };
    let syms = crate::base::walk::free_symbols(arena, root);
    if syms
        .iter()
        .all(|&s| taken_for_real(arena, s) || only_in_modulus(arena, root, s))
    {
        return (Truth::from_bool(empty), Truth::from_bool(full));
    }
    // A symbol declared complex has values off the line too: a real value
    // where the formula holds or fails is one of them, and "for every value"
    // needs its truth off the line.
    let off = truth_off_line(arena, root);
    (
        Truth::from_bool(empty).and(off.not()),
        Truth::from_bool(full).and(off),
    )
}

/// Does `s` occur in `root` as `|s|` only?  Then the real values of `s` give all
/// that `root` can be: `|s|` is `|r|` for the real `r = |s|`.
fn only_in_modulus(arena: &mut Arena, root: ExprId, s: ExprId) -> bool {
    let modulus = arena.abs(s);
    let stand_in = arena.fresh_internal_symbol(
        "__order_modulus",
        crate::base::assumptions::Assumptions::default(),
        &[root],
    );
    let without = arena.subs_map_structural(root, &[(modulus, stand_in)]);
    !crate::base::walk::contains(arena, without, s)
}

/// The truth of `root` where its one symbol, declared complex, is not real:
/// every order relation between the symbol, in a side of degree 1, and a real
/// constant is false there, and so is every such equation.  `Unknown` with
/// other atoms (`z² > 0` is true at `z = 2` and false at `z = i`).
fn truth_off_line(arena: &mut Arena, root: ExprId) -> Truth {
    let f = Formula::build(arena, root);
    if !f.atom_keys.is_empty() {
        return Truth::Unknown;
    }
    let mut pairs = Vec::with_capacity(f.pair_keys.len());
    for (&(a, b), &states) in f.pair_keys.iter().zip(&f.pair_states) {
        let side = if arena.is_symbol_free(a) { b } else { a };
        let linear = crate::base::walk::free_symbols(arena, side)
            .first()
            .and_then(|&var| crate::poly::polybridge::expr_to_poly(arena, side, var))
            .is_some_and(|p| p.degree() == Some(1));
        if states != ORDERED | APART || !linear {
            return Truth::Unknown;
        }
        pairs.push(APART);
    }
    f.eval(&pairs, &[])
}

/// [`univariate_status`] for the real values of the symbol.
fn status_on_line(arena: &mut Arena, root: ExprId) -> Option<(bool, bool)> {
    use crate::transforms::sets;
    let root = without_identity_equations(arena, root)?;
    let syms = crate::base::walk::free_symbols(arena, root);
    if syms.is_empty() {
        // Every atom was such an equation.
        let s = simplify_bool(arena, root);
        return (s == arena.bool_true || s == arena.bool_false)
            .then(|| (s == arena.bool_false, s == arena.bool_true));
    }
    if let Some(var) = single_variable(arena, root) {
        let set = sets::where_true(arena, &[root], var).ok()?;
        let empty = sets::is_empty(arena, set).known()?;
        let full = sets::is_full(arena, set).known()?;
        // Only trust the answer when the set is exactly known (intervals,
        // or the universal set of a formula that holds for every value).
        if !sets::is_exact(arena, set) {
            return None;
        }
        return Some((empty, full));
    }
    let [var] = syms[..] else {
        return None;
    };
    let domain = restricted_domain(arena, var)?;
    let set = sets::where_true(arena, &[root], var).ok()?;
    if !sets::is_exact(arena, set) {
        return None;
    }
    let (Domain::Reals(d) | Domain::Integers(d, _)) = domain;
    let meet = arena.set_intersection(&[d, set]);
    let inside = sets::simplify_set(arena, meet);
    let outside = sets::set_difference(arena, d, set);
    // Both exactly known as intervals.
    sets::as_intervals(arena, inside)?;
    sets::as_intervals(arena, outside)?;
    match domain {
        Domain::Reals(_) => Some((
            sets::is_empty(arena, inside).known()?,
            sets::is_empty(arena, outside).known()?,
        )),
        Domain::Integers(_, a) => {
            let some_inside = holds_admissible_integer(arena, inside, &a).known()?;
            let some_outside = holds_admissible_integer(arena, outside, &a).known()?;
            Some((!some_inside, !some_outside))
        }
    }
}

/// Is the formula true under every assignment?
pub(crate) fn is_tautology(arena: &mut Arena, root: ExprId) -> Truth {
    let s = simplify_bool(arena, root);
    if s == arena.bool_true {
        return Truth::True;
    }
    if s == arena.bool_false {
        return Truth::False;
    }
    let f = Formula::build(arena, s);
    match search_for(&f, false) {
        Truth::False => return Truth::True, // no falsifying assignment
        Truth::True if pairs_independent(arena, &f) => return Truth::False,
        _ => {}
    }
    univariate_status(arena, s).1
}

/// Is the formula false under every assignment?
pub(crate) fn is_contradiction(arena: &mut Arena, root: ExprId) -> Truth {
    let s = simplify_bool(arena, root);
    if s == arena.bool_false {
        return Truth::True;
    }
    if s == arena.bool_true {
        return Truth::False;
    }
    let f = Formula::build(arena, s);
    match search_for(&f, true) {
        Truth::False => return Truth::True, // no satisfying assignment
        Truth::True if pairs_independent(arena, &f) => return Truth::False,
        _ => {}
    }
    univariate_status(arena, s).0
}

/// Does some assignment make the formula true?
pub(crate) fn satisfiable(arena: &mut Arena, root: ExprId) -> Truth {
    is_contradiction(arena, root).not()
}

/// Truth table over the given variables (≤ 8).
///
/// Rows whose variable values are mutually inconsistent (e.g. `x > 0`
/// and `x < 0` both `true`) are omitted.
pub(crate) fn truth_table(
    arena: &mut Arena,
    root: ExprId,
    vars: &[ExprId],
) -> Result<Vec<(Vec<bool>, bool)>, SymplexError> {
    if vars.len() > MAX_TRUTH_TABLE_VARS {
        return Err(SymplexError::invalid_argument(
            "truth_table",
            format!(
                "at most {MAX_TRUTH_TABLE_VARS} variables supported, got {}",
                vars.len()
            ),
        ));
    }
    let s = simplify_bool(arena, root);
    let f = Formula::build(arena, s);

    enum VarRef {
        Pair(usize, u8),
        Atom(usize),
        Absent,
    }
    let mut refs: Vec<VarRef> = Vec::with_capacity(vars.len());
    for &v in vars {
        if v == arena.bool_true || v == arena.bool_false {
            return Err(SymplexError::invalid_argument(
                "truth_table",
                "constants are not variables",
            ));
        }
        let r = if let Some(rel) = rel_of(arena, v) {
            match f.pair_keys.iter().position(|k| *k == (rel.a, rel.b)) {
                Some(p) => VarRef::Pair(p, rel.mask),
                None => VarRef::Absent,
            }
        } else {
            let (atom, pos) = match arena.node(v) {
                ExprNode::Not(x) => (*x, false),
                _ => (v, true),
            };
            match f.atom_keys.iter().position(|k| *k == atom) {
                Some(a) if pos => VarRef::Atom(a),
                Some(_) => {
                    return Err(SymplexError::invalid_argument(
                        "truth_table",
                        "negated atoms are not variables",
                    ));
                }
                None => VarRef::Absent,
            }
        };
        refs.push(r);
    }

    let n = vars.len();
    let mut rows = Vec::with_capacity(1 << n);
    for bits in 0..(1usize << n) {
        let mut pairs = f.pair_states.clone();
        let mut atoms = vec![None; f.atom_keys.len()];
        let mut values = Vec::with_capacity(n);
        let mut consistent = true;
        for (i, r) in refs.iter().enumerate() {
            // Most significant variable first, like a textbook table.
            let val = (bits >> (n - 1 - i)) & 1 == 1;
            values.push(val);
            match r {
                VarRef::Pair(p, mask) => {
                    let m = if val { *mask } else { ALL & !mask };
                    pairs[*p] &= m;
                    if pairs[*p] == 0 {
                        consistent = false;
                    }
                }
                VarRef::Atom(a) => atoms[*a] = Some(val),
                VarRef::Absent => {}
            }
        }
        if !consistent {
            continue;
        }
        match f.eval(&pairs, &atoms) {
            Truth::True => rows.push((values, true)),
            Truth::False => rows.push((values, false)),
            Truth::Unknown => {
                return Err(SymplexError::computation_failed(
                    "truth_table",
                    "the formula is not determined by the given variables",
                ));
            }
        }
    }
    Ok(rows)
}

// ═══════════════════════════════════════════════════════════════════════════
// Assumption-aware evaluation
// ═══════════════════════════════════════════════════════════════════════════

/// Evaluate a boolean expression: exact numeric folding (via
/// [`eval`](crate::transforms::eval::eval)) followed by folding of
/// relationals whose truth follows from the assumption system
/// (`x > 0` is `true` when `x` is a positive symbol).
pub(crate) fn eval_bool(
    arena: &mut Arena,
    assumptions: &mut AssumptionCache,
    root: ExprId,
) -> ExprId {
    let e = crate::transforms::eval::eval(arena, root);
    let order = bool_post_order(arena, e);
    let mut cache: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let t = arena.bool_true;
    let f = arena.bool_false;

    for &id in &order {
        let new = match arena.node(id).clone() {
            ExprNode::Gt(a, b) | ExprNode::Ge(a, b) | ExprNode::Eq_(a, b) | ExprNode::Ne(a, b) => {
                let d = arena.sub(a, b);
                let d = crate::transforms::eval::eval(arena, d);
                let (yes, no) = match arena.node(id) {
                    ExprNode::Gt(..) => (Props::POSITIVE, Props::NONPOSITIVE),
                    ExprNode::Ge(..) => (Props::NONNEGATIVE, Props::NEGATIVE),
                    ExprNode::Eq_(..) => (Props::ZERO, Props::NONZERO),
                    _ => (Props::NONZERO, Props::ZERO),
                };
                let order = matches!(arena.node(id), ExprNode::Gt(..) | ExprNode::Ge(..));
                let decided = if Truth::from(assumptions.query(&*arena, d, yes)).is_true() {
                    Some(t)
                } else if Truth::from(assumptions.query(&*arena, d, no)).is_true() {
                    Some(f)
                } else {
                    None
                };
                match decided {
                    // The sign of the difference is no order of the sides
                    // unless both are real; an order that fails for real
                    // sides fails for others too.  (A side proved not real:
                    // `eval` above has made the relation false.)
                    Some(v)
                        if order
                            && v == t
                            && [a, b]
                                .into_iter()
                                .any(|side| may_be_nonreal(arena, assumptions, side)) =>
                    {
                        id
                    }
                    Some(v) => v,
                    None => id,
                }
            }
            ExprNode::And(ch) => {
                let mut kids: SmallVec<[ExprId; 6]> = SmallVec::new();
                let mut any_false = false;
                for c in &ch {
                    let k = cache.get(c).copied().unwrap_or(*c);
                    if k == f {
                        any_false = true;
                        break;
                    }
                    if k != t {
                        kids.push(k);
                    }
                }
                if any_false {
                    f
                } else if kids.len() == ch.len() && kids.iter().zip(ch.iter()).all(|(a, b)| a == b)
                {
                    id
                } else {
                    arena.and(&kids)
                }
            }
            ExprNode::Or(ch) => {
                let mut kids: SmallVec<[ExprId; 6]> = SmallVec::new();
                let mut any_true = false;
                for c in &ch {
                    let k = cache.get(c).copied().unwrap_or(*c);
                    if k == t {
                        any_true = true;
                        break;
                    }
                    if k != f {
                        kids.push(k);
                    }
                }
                if any_true {
                    t
                } else if kids.len() == ch.len() && kids.iter().zip(ch.iter()).all(|(a, b)| a == b)
                {
                    id
                } else {
                    arena.or(&kids)
                }
            }
            ExprNode::Not(x) => {
                let nx = cache.get(&x).copied().unwrap_or(x);
                if nx == x { id } else { arena.not(nx) }
            }
            _ => id,
        };
        cache.insert(id, new);
    }
    cache.get(&e).copied().unwrap_or(e)
}

// ═══════════════════════════════════════════════════════════════════════════
// Piecewise
// ═══════════════════════════════════════════════════════════════════════════

/// Simplify every `Piecewise` node in an expression:
///
/// * conditions are folded under the assumption system with [`eval_bool`]
///   (`x > 0` is `true` for a positive symbol) and then simplified with
///   [`simplify_bool`];
/// * branches with a `false` condition are dropped;
/// * evaluation stops at the first `true` condition;
/// * a branch whose condition repeats an earlier one is unreachable and
///   dropped;
/// * adjacent branches with identical values are merged (`c₁ ∨ c₂`);
/// * a single remaining branch with condition `true` collapses to its
///   value; no remaining branch collapses to `NaN`.
pub(crate) fn piecewise_simplify(arena: &mut Arena, root: ExprId) -> ExprId {
    let order = crate::base::walk::post_order_ids(arena, root);
    let mut cache: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let mut assumptions = AssumptionCache::new();
    for &id in &order {
        let new = match arena.node(id).clone() {
            ExprNode::Piecewise(pairs) => {
                let t = arena.bool_true;
                let f = arena.bool_false;
                let mut out: Vec<(ExprId, ExprId)> = Vec::new();
                let mut seen_conds: FxHashSet<ExprId> = FxHashSet::default();
                for &(v, c) in &pairs {
                    let nv = cache.get(&v).copied().unwrap_or(v);
                    let nc = cache.get(&c).copied().unwrap_or(c);
                    let nc = eval_bool(arena, &mut assumptions, nc);
                    let nc = simplify_bool(arena, nc);
                    if nc == f || !seen_conds.insert(nc) {
                        continue;
                    }
                    if let Some(last) = out.last_mut()
                        && last.0 == nv
                    {
                        let merged = arena.or(&[last.1, nc]);
                        last.1 = simplify_bool(arena, merged);
                        if last.1 == t {
                            break;
                        }
                        continue;
                    }
                    out.push((nv, nc));
                    if nc == t {
                        break;
                    }
                }
                if out.is_empty() {
                    arena.nan
                } else if out.len() == 1 && out[0].1 == t {
                    out[0].0
                } else if out.len() == pairs.len()
                    && out.iter().zip(pairs.iter()).all(|(a, b)| a == b)
                {
                    id
                } else {
                    arena.piecewise(&out)
                }
            }
            _ => {
                if arena.node(id).is_atom() {
                    id
                } else {
                    crate::base::walk::rebuild_with_cache(arena, id, &cache)
                }
            }
        };
        cache.insert(id, new);
    }
    cache.get(&root).copied().unwrap_or(root)
}

// ═══════════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    fn display(arena: &Arena, id: ExprId) -> String {
        arena.display(id).to_string()
    }

    struct Fx {
        arena: Arena,
        x: ExprId,
        y: ExprId,
        zero: ExprId,
        one: ExprId,
    }

    fn fx() -> Fx {
        let mut arena = Arena::new();
        let x = arena.symbol("x");
        let y = arena.symbol("y");
        let zero = arena.zero;
        let one = arena.one;
        Fx {
            arena,
            x,
            y,
            zero,
            one,
        }
    }

    #[test]
    fn relational_negation() {
        let mut f = fx();
        let gt = f.arena.gt(f.x, f.zero);
        let n = f.arena.not(gt);
        let s = simplify_bool(&mut f.arena, n);
        assert_eq!(display(&f.arena, s), "0 >= x");
        let ge = f.arena.ge(f.x, f.zero);
        let n = f.arena.not(ge);
        let s = simplify_bool(&mut f.arena, n);
        assert_eq!(display(&f.arena, s), "0 > x");
        let eq = f.arena.eq_(f.x, f.zero);
        let n = f.arena.not(eq);
        let s = simplify_bool(&mut f.arena, n);
        assert_eq!(display(&f.arena, s), "x != 0");
    }

    #[test]
    fn numeric_folding() {
        let mut f = fx();
        let two = f.arena.int(2);
        let g = f.arena.gt(two, f.one);
        assert_eq!(simplify_bool(&mut f.arena, g), f.arena.bool_true);
        let pi = f.arena.pi;
        let three = f.arena.int(3);
        let g = f.arena.gt(pi, three);
        assert_eq!(simplify_bool(&mut f.arena, g), f.arena.bool_true);
        // x + 1 > x  (exact difference)
        let xp1 = f.arena.add(&[f.x, f.one]);
        let g = f.arena.gt(xp1, f.x);
        assert_eq!(simplify_bool(&mut f.arena, g), f.arena.bool_true);
        // x > x is false, x >= x true
        let g = f.arena.gt(f.x, f.x);
        assert_eq!(simplify_bool(&mut f.arena, g), f.arena.bool_false);
        let g = f.arena.ge(f.x, f.x);
        assert_eq!(simplify_bool(&mut f.arena, g), f.arena.bool_true);
    }

    #[test]
    fn same_pair_merging() {
        let mut f = fx();
        let gt = f.arena.gt(f.x, f.zero);
        let ge = f.arena.ge(f.x, f.zero);
        let eq = f.arena.eq_(f.x, f.zero);
        let lt = f.arena.gt(f.zero, f.x);
        let le = f.arena.ge(f.zero, f.x);

        let a = f.arena.and(&[gt, ge]);
        assert_eq!(simplify_bool(&mut f.arena, a), gt);
        let o = f.arena.or(&[gt, eq]);
        assert_eq!(simplify_bool(&mut f.arena, o), ge);
        let a = f.arena.and(&[gt, lt]);
        assert_eq!(simplify_bool(&mut f.arena, a), f.arena.bool_false);
        let o = f.arena.or(&[gt, le]);
        assert_eq!(simplify_bool(&mut f.arena, o), f.arena.bool_true);
        let a = f.arena.and(&[ge, le]);
        assert_eq!(simplify_bool(&mut f.arena, a), eq);
    }

    #[test]
    fn flatten_dedupe_constants() {
        let mut f = fx();
        let p = f.arena.gt(f.x, f.zero);
        let q = f.arena.gt(f.y, f.zero);
        let inner = f.arena.and(&[p, q]);
        let t = f.arena.bool_true;
        let outer = f
            .arena
            .intern(ExprNode::And(smallvec::smallvec![inner, p, t]));
        let s = simplify_bool(&mut f.arena, outer);
        match f.arena.node(s) {
            ExprNode::And(ch) => assert_eq!(ch.len(), 2, "{}", display(&f.arena, s)),
            _ => panic!("expected And: {}", display(&f.arena, s)),
        }
        let fl = f.arena.bool_false;
        let dead = f.arena.intern(ExprNode::And(smallvec::smallvec![p, fl]));
        assert_eq!(simplify_bool(&mut f.arena, dead), fl);
        let o = f.arena.intern(ExprNode::Or(smallvec::smallvec![p, t]));
        assert_eq!(simplify_bool(&mut f.arena, o), t);
    }

    #[test]
    fn absorption_and_complement() {
        let mut f = fx();
        let p = f.arena.gt(f.x, f.zero);
        let q = f.arena.gt(f.y, f.zero);
        let pq = f.arena.or(&[p, q]);
        let a = f.arena.and(&[p, pq]);
        assert_eq!(simplify_bool(&mut f.arena, a), p, "A ∧ (A ∨ B) = A");
        let pq = f.arena.and(&[p, q]);
        let o = f.arena.or(&[p, pq]);
        assert_eq!(simplify_bool(&mut f.arena, o), p, "A ∨ (A ∧ B) = A");
        let np = f.arena.not(p);
        let a = f.arena.and(&[p, np]);
        assert_eq!(simplify_bool(&mut f.arena, a), f.arena.bool_false);
        let o = f.arena.or(&[p, np]);
        assert_eq!(simplify_bool(&mut f.arena, o), f.arena.bool_true);
        // A ∧ (¬A ∨ B) = A ∧ B
        let npq = f.arena.or(&[np, q]);
        let a = f.arena.and(&[p, npq]);
        let s = simplify_bool(&mut f.arena, a);
        let expected = simplify_bool(&mut f.arena, pq);
        assert_eq!(s, expected, "{}", display(&f.arena, s));
        // opaque atoms
        let s1 = f.arena.symbol("p");
        let ns1 = f.arena.not(s1);
        let a = f.arena.and(&[s1, ns1]);
        assert_eq!(simplify_bool(&mut f.arena, a), f.arena.bool_false);
    }

    #[test]
    fn de_morgan_and_double_negation() {
        let mut f = fx();
        let p = f.arena.gt(f.x, f.zero);
        let q = f.arena.gt(f.y, f.zero);
        let a = f.arena.and(&[p, q]);
        let n = f.arena.not(a);
        let s = simplify_bool(&mut f.arena, n);
        assert!(
            matches!(f.arena.node(s), ExprNode::Or(_)),
            "{}",
            display(&f.arena, s)
        );
        let d = display(&f.arena, s);
        assert!(d.contains("0 >= x") && d.contains("0 >= y"), "{d}");
        let n1 = f.arena.not(s);
        let nn = f.arena.not(n1);
        assert_eq!(simplify_bool(&mut f.arena, nn), s);
    }

    #[test]
    fn nnf_cnf_dnf() {
        let mut f = fx();
        let p = f.arena.symbol("p");
        let q = f.arena.symbol("q");
        let r = f.arena.symbol("r");
        // p ∨ (q ∧ r)  → CNF (p ∨ q) ∧ (p ∨ r)
        let qr = f.arena.and(&[q, r]);
        let e = f.arena.or(&[p, qr]);
        let c = to_cnf(&mut f.arena, e);
        match f.arena.node(c).clone() {
            ExprNode::And(ch) => {
                assert_eq!(ch.len(), 2);
                for k in ch {
                    assert!(matches!(f.arena.node(k), ExprNode::Or(_)));
                }
            }
            _ => panic!("expected CNF And: {}", display(&f.arena, c)),
        }
        assert_eq!(to_dnf(&mut f.arena, e), simplify_bool(&mut f.arena, e));
        // (p ∧ q) ∨ (p ∧ r) → DNF unchanged, CNF p ∧ (q ∨ r)
        let pq = f.arena.and(&[p, q]);
        let pr = f.arena.and(&[p, r]);
        let e2 = f.arena.or(&[pq, pr]);
        let c2 = to_cnf(&mut f.arena, e2);
        let qr_or = f.arena.or(&[q, r]);
        let expected = f.arena.and(&[p, qr_or]);
        let expected = simplify_bool(&mut f.arena, expected);
        assert_eq!(c2, expected, "{}", display(&f.arena, c2));
        // ¬(p ∧ q) NNF
        let n = f.arena.not(pq);
        let nnf = to_nnf(&mut f.arena, n);
        assert!(matches!(f.arena.node(nnf), ExprNode::Or(_)));
    }

    #[test]
    fn tautology_and_satisfiability() {
        let mut f = fx();
        let p = f.arena.symbol("p");
        let q = f.arena.symbol("q");
        let np = f.arena.not(p);
        let nq = f.arena.not(q);
        // (p → q) ∧ p → q
        let pq = f.arena.or(&[np, q]);
        let ante = f.arena.and(&[pq, p]);
        let nante = f.arena.not(ante);
        let mp = f.arena.or(&[nante, q]);
        assert_eq!(is_tautology(&mut f.arena, mp), Truth::True);
        assert_eq!(is_contradiction(&mut f.arena, mp), Truth::False);
        // p ∧ ¬p ∨ (q ∧ ¬q)
        let a = f.arena.and(&[p, np]);
        let b = f.arena.and(&[q, nq]);
        let c = f.arena.or(&[a, b]);
        assert_eq!(is_contradiction(&mut f.arena, c), Truth::True);
        assert_eq!(satisfiable(&mut f.arena, c), Truth::False);
        // p ∨ q : satisfiable, not a tautology
        let o = f.arena.or(&[p, q]);
        assert_eq!(satisfiable(&mut f.arena, o), Truth::True);
        assert_eq!(is_tautology(&mut f.arena, o), Truth::False);
        // relational: x > 1 → x > 0  (exact univariate route)
        let gt1 = f.arena.gt(f.x, f.one);
        let gt0 = f.arena.gt(f.x, f.zero);
        let ngt1 = f.arena.not(gt1);
        let imp = f.arena.or(&[ngt1, gt0]);
        assert_eq!(is_tautology(&mut f.arena, imp), Truth::True);
        // x > 1 ∧ x < 0 : contradiction (not propositionally!)
        let lt0 = f.arena.gt(f.zero, f.x);
        let both = f.arena.and(&[gt1, lt0]);
        assert_eq!(is_contradiction(&mut f.arena, both), Truth::True);
        assert_eq!(satisfiable(&mut f.arena, both), Truth::False);
        // x > 0 alone: satisfiable, not tautology
        assert_eq!(satisfiable(&mut f.arena, gt0), Truth::True);
        assert_eq!(is_tautology(&mut f.arena, gt0), Truth::False);
        // independent linear pairs in distinct symbols: propositional answer is exact
        let gy = f.arena.gt(f.y, f.zero);
        let both = f.arena.and(&[gt0, gy]);
        assert_eq!(satisfiable(&mut f.arena, both), Truth::True);
        assert_eq!(is_tautology(&mut f.arena, both), Truth::False);
        // dependent multivariate relationals: honest None
        let gxy = f.arena.gt(f.x, f.y);
        let dep = f.arena.and(&[gxy, gt0]);
        assert_eq!(satisfiable(&mut f.arena, dep), Truth::Unknown);
        assert_eq!(is_tautology(&mut f.arena, gxy), Truth::Unknown);
        // non-linear pair is not "free": x² > 0 is not a tautology propositionally
        // but x² ≥ 0 is decided exactly through the solver
        let two = f.arena.int(2);
        let x2 = f.arena.pow(f.x, two);
        let ge0 = f.arena.ge(x2, f.zero);
        assert_eq!(is_tautology(&mut f.arena, ge0), Truth::True);
        let lt0 = f.arena.gt(f.zero, x2);
        assert_eq!(satisfiable(&mut f.arena, lt0), Truth::False);
    }

    #[test]
    fn unit_propagation_solves_pigeonhole() {
        let mut f = fx();
        let p = |arena: &mut Arena, i: usize, j: usize| {
            let s = arena.symbol(&format!("p{i}{j}"));
            let zero = arena.zero;
            arena.gt(s, zero)
        };
        let mut clauses: Vec<ExprId> = Vec::new();
        for i in 0..4 {
            let a = p(&mut f.arena, i, 0);
            let b = p(&mut f.arena, i, 1);
            let c = p(&mut f.arena, i, 2);
            clauses.push(f.arena.or(&[a, b, c]));
        }
        for j in 0..3 {
            for i in 0..4 {
                for k in (i + 1)..4 {
                    let a = p(&mut f.arena, i, j);
                    let b = p(&mut f.arena, k, j);
                    let na = f.arena.not(a);
                    let nb = f.arena.not(b);
                    clauses.push(f.arena.or(&[na, nb]));
                }
            }
        }
        let php = f.arena.and(&clauses);
        assert_eq!(satisfiable(&mut f.arena, php), Truth::False);
        assert_eq!(is_contradiction(&mut f.arena, php), Truth::True);
    }

    #[test]
    fn truth_table_basic() {
        let mut f = fx();
        let p = f.arena.symbol("p");
        let q = f.arena.symbol("q");
        let e = f.arena.and(&[p, q]);
        let rows = truth_table(&mut f.arena, e, &[p, q]).unwrap();
        assert_eq!(
            rows,
            vec![
                (vec![false, false], false),
                (vec![false, true], false),
                (vec![true, false], false),
                (vec![true, true], true),
            ]
        );
        // relational var and its negation are the same variable
        let gt = f.arena.gt(f.x, f.zero);
        let le = f.arena.ge(f.zero, f.x);
        let e = f.arena.or(&[gt, le]);
        let rows = truth_table(&mut f.arena, e, &[gt]).unwrap();
        assert!(rows.iter().all(|(_, v)| *v));
        // undetermined
        let e = f.arena.and(&[p, q]);
        assert!(truth_table(&mut f.arena, e, &[p]).is_err());
        let many: Vec<ExprId> = (0..9).map(|i| f.arena.symbol(&format!("v{i}"))).collect();
        assert!(truth_table(&mut f.arena, e, &many).is_err());
    }

    #[test]
    fn atoms_list() {
        let mut f = fx();
        let p = f.arena.gt(f.x, f.zero);
        let q = f.arena.symbol("q");
        let nq = f.arena.not(q);
        let t = f.arena.bool_true;
        let e = f.arena.and(&[p, nq, t]);
        let a = atoms(&f.arena, e);
        assert_eq!(a.len(), 2);
        assert!(a.contains(&p) && a.contains(&q));
    }

    #[test]
    fn eval_with_assumptions() {
        let mut f = fx();
        let mut cache = AssumptionCache::new();
        let sid = match f.arena.node(f.x) {
            ExprNode::Symbol(s) => *s,
            _ => unreachable!(),
        };
        let mut a = f.arena.symbol_assumptions(sid);
        a.assert_true(Props::POSITIVE);
        f.arena.set_symbol_assumptions(sid, a);
        let gt = f.arena.gt(f.x, f.zero);
        assert_eq!(eval_bool(&mut f.arena, &mut cache, gt), f.arena.bool_true);
        let le = f.arena.ge(f.zero, f.x);
        assert_eq!(eval_bool(&mut f.arena, &mut cache, le), f.arena.bool_false);
        let ne = f.arena.ne_(f.x, f.zero);
        assert_eq!(eval_bool(&mut f.arena, &mut cache, ne), f.arena.bool_true);
        // y is unconstrained
        let gy = f.arena.gt(f.y, f.zero);
        assert_eq!(eval_bool(&mut f.arena, &mut cache, gy), gy);
        let both = f.arena.and(&[gt, gy]);
        assert_eq!(eval_bool(&mut f.arena, &mut cache, both), gy);
    }

    #[test]
    fn piecewise_simplification() {
        let mut f = fx();
        let t = f.arena.bool_true;
        let fl = f.arena.bool_false;
        let gt = f.arena.gt(f.x, f.zero);
        let le = f.arena.ge(f.zero, f.x);
        let negx = f.arena.neg(f.x);
        // (x, false), (x, x>0), (x, x<=0) → x   (adjacent merge: x>0 ∨ x<=0 = true)
        let pw = f.arena.piecewise(&[(f.x, fl), (f.x, gt), (f.x, le)]);
        assert_eq!(piecewise_simplify(&mut f.arena, pw), f.x);
        // (x, x>0), (-x, true), (1, x>0) → stops at true, third dropped
        let pw = f.arena.piecewise(&[(f.x, gt), (negx, t), (f.one, gt)]);
        let s = piecewise_simplify(&mut f.arena, pw);
        match f.arena.node(s) {
            ExprNode::Piecewise(p) => assert_eq!(p.len(), 2),
            _ => panic!("expected Piecewise: {}", display(&f.arena, s)),
        }
        // nested inside an Add
        let inner = f.arena.piecewise(&[(f.one, t)]);
        let sum = f.arena.add(&[inner, f.x]);
        let s = piecewise_simplify(&mut f.arena, sum);
        let expected = f.arena.add(&[f.one, f.x]);
        assert_eq!(s, expected);
        // all branches false → NaN
        let pw = f.arena.piecewise(&[(f.x, fl)]);
        assert_eq!(piecewise_simplify(&mut f.arena, pw), f.arena.nan);
    }

    #[test]
    fn simplify_is_idempotent_and_sorted() {
        let mut f = fx();
        let p = f.arena.gt(f.x, f.zero);
        let q = f.arena.gt(f.y, f.zero);
        let a = f.arena.and(&[q, p]);
        let b = f.arena.and(&[p, q]);
        let sa = simplify_bool(&mut f.arena, a);
        let sb = simplify_bool(&mut f.arena, b);
        assert_eq!(sa, sb, "order-independent normal form");
        assert_eq!(simplify_bool(&mut f.arena, sa), sa);
    }
}
